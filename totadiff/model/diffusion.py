import math
import torch
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any

from .config import TotaDiffConfig
from .architecture import SimpleDiffusionAttentionNetwork


def get_alpha_t(timesteps: torch.Tensor, schedule: str = "cosine") -> torch.Tensor:
    t = torch.clamp(timesteps, 0.0, 1.0)
    if schedule == "cosine":
        return torch.cos(0.5 * math.pi * t)
    elif schedule == "linear":
        return 1.0 - t
    elif schedule == "sqrt":
        return torch.sqrt(1.0 - t)
    elif schedule == "mutual_info":
        return 1.0 / (1.0 + torch.exp(4.0 * (t - 0.5)))
    return torch.cos(0.5 * math.pi * t)


def sample_infilling_noise(
    input_ids: torch.Tensor,
    mask_span_mask: torch.Tensor,
    timesteps: torch.Tensor,
    mask_token_id: int,
    schedule: str = "cosine",
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T = input_ids.shape
    alpha_t = get_alpha_t(timesteps, schedule).view(B, 1)
    rand_probs = torch.rand((B, T), device=input_ids.device)
    should_mask = (rand_probs > alpha_t) & mask_span_mask

    no_mask_in_batch = (should_mask.sum(dim=-1) == 0) & (timesteps > 0.01)
    if no_mask_in_batch.any():
        for b in torch.where(no_mask_in_batch)[0]:
            span_indices = torch.where(mask_span_mask[b])[0]
            if len(span_indices) > 0:
                random_idx = span_indices[torch.randint(0, len(span_indices), (1,))]
                should_mask[b, random_idx] = True

    noisy_ids = torch.where(should_mask, torch.tensor(mask_token_id, device=input_ids.device), input_ids)
    return noisy_ids, should_mask


def compute_infilling_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    masked_positions: torch.Tensor,
    pad_token_id: int = 0,
    confidence: Optional[torch.Tensor] = None,
    confidence_weight: float = 0.25,
) -> Dict[str, torch.Tensor]:
    valid_mask = masked_positions & (target_ids != pad_token_id)
    num_masked = valid_mask.sum().float()

    if num_masked == 0:
        zero_loss = logits.sum() * 0.0
        if confidence is not None:
            zero_loss = zero_loss + confidence.sum() * 0.0
        return {
            "loss": zero_loss,
            "ce_loss": zero_loss,
            "conf_loss": torch.tensor(0.0, device=logits.device),
            "token_accuracy": torch.tensor(1.0, device=logits.device),
            "num_masked": torch.tensor(0, device=logits.device),
        }

    flat_logits = logits[valid_mask]
    flat_targets = target_ids[valid_mask]
    ce_loss = F.cross_entropy(flat_logits, flat_targets, reduction="mean")

    with torch.no_grad():
        preds = flat_logits.argmax(dim=-1)
        correct = (preds == flat_targets).float()
        acc = correct.mean()

    total_loss = ce_loss
    conf_loss = torch.tensor(0.0, device=logits.device)

    if confidence is not None:
        flat_conf = confidence[valid_mask].float()
        conf_target = correct.detach().float()
        device_type = logits.device.type if logits.device.type in ("cuda", "cpu") else "cuda"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            conf_loss = F.binary_cross_entropy(
                torch.clamp(flat_conf, 1e-6, 1.0 - 1e-6),
                conf_target,
                reduction="mean",
            )
        total_loss = ce_loss + confidence_weight * conf_loss

    return {
        "loss": total_loss,
        "ce_loss": ce_loss,
        "conf_loss": conf_loss,
        "token_accuracy": acc,
        "num_masked": num_masked,
    }


class DiffusionInfiller:
    def __init__(self, model: SimpleDiffusionAttentionNetwork, config: TotaDiffConfig):
        self.model = model
        self.config = config

    @torch.no_grad()
    def complete(
        self,
        prefix_ids: torch.Tensor,
        suffix_ids: torch.Tensor,
        infill_len: int = 16,
        num_steps: int = 4,
        temperature: float = 0.0,
        return_trajectory: bool = False,
        refine: bool = True,
        early_stop_threshold: Optional[float] = None,
        repetition_penalty: float = 1.25,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> Dict[str, Any]:
        self.model.eval()
        device = prefix_ids.device
        B = prefix_ids.shape[0]
        P = prefix_ids.shape[1]
        S = suffix_ids.shape[1]

        threshold = early_stop_threshold if early_stop_threshold is not None else getattr(self.config, "early_stop_threshold", 0.95)

        masks = torch.full((B, infill_len), self.config.mask_token_id, dtype=torch.long, device=device)
        current_seq = torch.cat([prefix_ids, masks, suffix_ids], dim=1)

        infill_start = P
        infill_end = P + infill_len
        is_masked = torch.ones((B, infill_len), dtype=torch.bool, device=device)

        trajectory = []
        if return_trajectory:
            trajectory.append(current_seq[:, infill_start:infill_end].clone().cpu().tolist())

        timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        final_confidences = torch.zeros((B, infill_len), device=device)
        steps_executed = 0
        pos_decay = torch.linspace(1.4, 0.85, infill_len, device=device).unsqueeze(0)

        for step in range(num_steps):
            steps_executed += 1
            t_curr = timesteps[step]
            t_next = timesteps[step + 1]
            t_batch = torch.full((B,), t_curr, device=device)

            outputs = self.model(current_seq, timesteps=t_batch)
            logits = outputs["logits"][:, infill_start:infill_end].clone()
            token_conf = outputs["confidence"][:, infill_start:infill_end]

            # suppress control tokens
            suppress_ids = [
                self.config.pad_token_id,
                self.config.mask_token_id,
                self.config.bos_token_id,
                self.config.cursor_token_id,
                5, 6, 7
            ]
            for sp_id in suppress_ids:
                if sp_id < logits.size(-1):
                    logits[..., sp_id] = -float('inf')

            if repetition_penalty > 1.0:
                for b in range(B):
                    unmasked_infill = current_seq[b, infill_start:infill_end][~is_masked[b]]
                    unique_seen = unmasked_infill[unmasked_infill > 7].unique()
                    for u in unique_seen:
                        if u < logits.size(-1):
                            val = logits[b, :, u]
                            logits[b, :, u] = torch.where(val > 0, val / repetition_penalty, val * repetition_penalty)

            if temperature > 0.0:
                filtered_logits = logits / temperature
                if top_k > 0:
                    topk_vals, _ = torch.topk(filtered_logits, min(top_k, filtered_logits.size(-1)))
                    filtered_logits = torch.where(
                        filtered_logits < topk_vals[..., -1, None],
                        torch.full_like(filtered_logits, -float('inf')),
                        filtered_logits
                    )
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(filtered_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(-1, sorted_indices, sorted_indices_to_remove)
                    filtered_logits = filtered_logits.masked_fill(indices_to_remove, -float('inf'))

                probs = F.softmax(filtered_logits, dim=-1)
                predicted_tokens = torch.multinomial(probs.view(-1, self.config.vocab_size), 1).view(B, infill_len)
                token_probs = probs.gather(-1, predicted_tokens.unsqueeze(-1)).squeeze(-1)
            else:
                probs = F.softmax(logits, dim=-1)
                token_probs, predicted_tokens = probs.max(dim=-1)

            if refine and step > 0:
                for b in range(B):
                    unmasked_pos = torch.where(~is_masked[b])[0]
                    if len(unmasked_pos) > 0:
                        prev_conf = final_confidences[b, unmasked_pos]
                        new_prob = token_probs[b, unmasked_pos]
                        should_refine = (prev_conf < 0.35) & (new_prob > prev_conf * 1.5)
                        if should_refine.any():
                            refine_idx = unmasked_pos[should_refine]
                            current_seq[b, infill_start + refine_idx] = predicted_tokens[b, refine_idx]
                            final_confidences[b, refine_idx] = new_prob[should_refine]

            priority_score = token_probs * token_conf * pos_decay
            priority_score = torch.where(is_masked, priority_score, torch.full_like(priority_score, -1e9))

            alpha_next = get_alpha_t(t_next, self.config.noise_schedule)
            target_unmasked_count = int(math.ceil(infill_len * float(alpha_next)))
            if step == num_steps - 1:
                target_unmasked_count = infill_len

            current_unmasked_count = int((~is_masked).sum(dim=-1).max())
            num_to_unmask = max(1, target_unmasked_count - current_unmasked_count)

            for b in range(B):
                masked_indices = torch.where(is_masked[b])[0]
                if len(masked_indices) == 0:
                    continue

                if step == num_steps - 1 or len(masked_indices) <= num_to_unmask:
                    select_indices = masked_indices
                else:
                    scores = priority_score[b, masked_indices]
                    _, topk_local_idx = scores.topk(min(num_to_unmask, len(masked_indices)))
                    select_indices = masked_indices[topk_local_idx]

                select_indices = torch.sort(select_indices)[0]
                for idx in select_indices:
                    tok = logits[b, idx].argmax() if temperature == 0.0 else predicted_tokens[b, idx]
                    current_seq[b, infill_start + idx] = tok
                    is_masked[b, idx] = False
                    final_confidences[b, idx] = token_probs[b, idx]
                    if repetition_penalty > 1.0 and tok > 7 and tok < logits.size(-1):
                        val = logits[b, :, tok]
                        logits[b, :, tok] = torch.where(val > 0, val / (repetition_penalty * 1.2), val * (repetition_penalty * 1.2))

            if return_trajectory:
                trajectory.append(current_seq[:, infill_start:infill_end].clone().cpu().tolist())

            # bail early if confident
            if not is_masked.any() and threshold is not None:
                if final_confidences.mean() >= threshold and step < num_steps - 1:
                    break

        completion_ids = current_seq[:, infill_start:infill_end]
        overall_confidence = final_confidences.mean(dim=-1)

        return {
            "completion_ids": completion_ids,
            "confidence": overall_confidence,
            "token_confidences": final_confidences,
            "trajectory": trajectory if return_trajectory else None,
            "steps_taken": steps_executed,
        }
