import os
import re
import time
import torch
from typing import Optional, Dict, Any, List, Tuple

from ..model.config import TotaDiffConfig, PRESETS
from ..model.architecture import SimpleDiffusionAttentionNetwork
from ..model.diffusion import DiffusionInfiller
from ..model.tokenizer import TotaDiffTokenizer, get_default_tokenizer


class Completer:
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        config: Optional[TotaDiffConfig] = None,
        device: Optional[str] = None,
        tokenizer: Optional[TotaDiffTokenizer] = None,
    ):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = tokenizer or get_default_tokenizer()
        self.checkpoint_path = checkpoint_path

        if self.checkpoint_path is None and config is None:
            for candidate in ["checkpoints/best_model.pt", "checkpoints/final_model.pt", "checkpoints/totadiff.tota"]:
                if os.path.exists(candidate):
                    self.checkpoint_path = candidate
                    break

        self.is_quantized = False
        loaded_config = None
        state_dict_to_load = None

        if self.checkpoint_path and os.path.exists(self.checkpoint_path):
            if self.checkpoint_path.endswith(".tota"):
                from ..model.export import load_tota_checkpoint
                res = load_tota_checkpoint(self.checkpoint_path, device=self.device)
                loaded_config = res.get("config")
                state_dict_to_load = res.get("model_state_dict")
                self.is_quantized = True
            else:
                try:
                    ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
                except Exception:
                    ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
                if isinstance(ckpt, dict):
                    loaded_config = ckpt.get("config")
                    state_dict_to_load = ckpt.get("model_state_dict") or ckpt.get("params") or ckpt
                else:
                    state_dict_to_load = ckpt

        self.config = config or loaded_config or PRESETS["base"]
        if self.config.vocab_size < self.tokenizer.vocab_size:
            self.config.vocab_size = self.tokenizer.vocab_size

        self.model = SimpleDiffusionAttentionNetwork(self.config).to(self.device)
        if state_dict_to_load is not None:
            self.model.load_state_dict(state_dict_to_load)

        self.model.eval()
        self.infiller = DiffusionInfiller(self.model, self.config)

    def load_checkpoint(self, path: str):
        self.checkpoint_path = path
        if path.endswith(".tota"):
            from ..model.export import load_tota_checkpoint
            res = load_tota_checkpoint(path, device=self.device)
            if "config" in res and res["config"] is not None:
                self.config = res["config"]
                self.model = SimpleDiffusionAttentionNetwork(self.config).to(self.device)
            self.model.load_state_dict(res["model_state_dict"])
            self.is_quantized = True
        else:
            try:
                checkpoint = torch.load(path, map_location=self.device, weights_only=True)
            except Exception:
                checkpoint = torch.load(path, map_location=self.device, weights_only=False)
            if isinstance(checkpoint, dict) and "config" in checkpoint and checkpoint["config"] is not None:
                self.config = checkpoint["config"]
                self.model = SimpleDiffusionAttentionNetwork(self.config).to(self.device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            elif isinstance(checkpoint, dict) and "params" in checkpoint:
                self.model.load_state_dict(checkpoint["params"])
            else:
                self.model.load_state_dict(checkpoint)
            self.is_quantized = False
        self.model.eval()
        self.infiller = DiffusionInfiller(self.model, self.config)

    def complete(
        self,
        prefix: str,
        suffix: str = "",
        max_tokens: int = 24,
        num_steps: int = 4,
        temperature: float = 0.0,
        min_confidence: float = 0.60,
        return_trajectory: bool = False,
        stop_at_newline: bool = False,
        repetition_penalty: float = 1.25,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()

        had_trailing_space = prefix.endswith(" ")
        norm_prefix = prefix.rstrip(" ") if had_trailing_space else prefix
        if not norm_prefix:
            norm_prefix = prefix

        prefix_ids_list = self.tokenizer.encode(norm_prefix)
        suffix_ids_list = self.tokenizer.encode(suffix)

        max_context = self.config.max_seq_len - max_tokens - 4
        if len(prefix_ids_list) + len(suffix_ids_list) > max_context:
            max_pref = int(max_context * 0.75)
            max_suff = max_context - max_pref
            if len(prefix_ids_list) > max_pref:
                prefix_ids_list = prefix_ids_list[-max_pref:]
            if len(suffix_ids_list) > max_suff:
                suffix_ids_list = suffix_ids_list[:max_suff]

        if len(prefix_ids_list) == 0:
            prefix_ids_list = [self.tokenizer.bos_token_id]

        prefix_tensor = torch.tensor([prefix_ids_list], dtype=torch.long, device=self.device)
        suffix_tensor = torch.tensor([suffix_ids_list], dtype=torch.long, device=self.device) if suffix_ids_list else torch.empty((1, 0), dtype=torch.long, device=self.device)

        result = self.infiller.complete(
            prefix_ids=prefix_tensor,
            suffix_ids=suffix_tensor,
            infill_len=max_tokens,
            num_steps=num_steps,
            temperature=temperature,
            return_trajectory=return_trajectory,
            repetition_penalty=repetition_penalty,
            top_k=top_k,
            top_p=top_p,
        )

        elapsed_sec = time.perf_counter() - start_time
        latency_ms = elapsed_sec * 1000.0
        tps = (max_tokens / elapsed_sec) if elapsed_sec > 0 else 0.0

        completion_ids = result["completion_ids"][0].tolist()
        raw_completion = self.tokenizer.decode(completion_ids)
        confidence = float(result["confidence"][0].item())

        clean_completion = raw_completion
        if had_trailing_space and clean_completion.startswith(" "):
            clean_completion = clean_completion[1:]

        if stop_at_newline and "\n" in clean_completion:
            clean_completion = clean_completion.lstrip("\r\n").split("\n", 1)[0]

        if suffix:
            clean_suf = suffix.lstrip()
            closing_chars = [c for c in clean_suf[:3] if c in ")]}\"'"]
            for ch in closing_chars:
                if ch in clean_completion:
                    clean_completion = clean_completion.split(ch, 1)[0]

        if stop_at_newline:
            clean_completion = re.sub(r'[\s+\-*/=,&|:]+$', '', clean_completion)

        formatted_trajectory = []
        if return_trajectory and result["trajectory"]:
            for step_ids in result["trajectory"]:
                formatted_trajectory.append(self.tokenizer.decode(step_ids[0]))

        return {
            "completion": clean_completion,
            "raw_completion": raw_completion,
            "confidence": round(confidence, 4),
            "is_confident": confidence >= min_confidence,
            "latency_ms": round(latency_ms, 2),
            "tokens_per_sec": round(tps, 1),
            "num_tokens": max_tokens,
            "num_steps": num_steps,
            "trajectory": formatted_trajectory if return_trajectory else None,
        }

    def smart_compose(
        self,
        prefix: str,
        suffix: str = "",
        max_tokens: int = 16,
        num_steps: int = 4,
        temperature: float = 0.0,
        stop_at_sentence: bool = True,
        repetition_penalty: float = 1.3,
    ) -> Dict[str, Any]:
        res = self.complete(
            prefix=prefix,
            suffix=suffix,
            max_tokens=max_tokens,
            num_steps=num_steps,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
        )

        completion = res["completion"]
        if stop_at_sentence:
            match = re.search(r"([.!?\n])", completion)
            if match:
                terminal_pos = match.end()
                completion = completion[:terminal_pos]

        if prefix.endswith(" ") and completion.startswith(" "):
            completion = completion.lstrip(" ")

        res["completion"] = completion
        return res

    def fill_blanks(
        self,
        template: str,
        blank_marker: str = "[MASK]",
        tokens_per_blank: int = 8,
        num_steps: int = 4,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        if blank_marker not in template:
            for alt in ["___", "<blank>", "<MASK>"]:
                if alt in template:
                    blank_marker = alt
                    break

        if blank_marker not in template:
            return {
                "filled_text": template,
                "infilled_span": "",
                "confidence": 1.0,
                "latency_ms": 0.0,
            }

        prefix, suffix = template.split(blank_marker, 1)
        res = self.complete(
            prefix=prefix,
            suffix=suffix,
            max_tokens=tokens_per_blank,
            num_steps=num_steps,
            temperature=temperature,
        )

        infilled = res["completion"]
        filled_text = prefix + infilled + suffix

        return {
            "filled_text": filled_text,
            "infilled_span": infilled,
            "confidence": res["confidence"],
            "latency_ms": res["latency_ms"],
            "tokens_per_sec": res["tokens_per_sec"],
        }

    def denoise_text(
        self,
        text: str,
        noisy_spans: Optional[List[Tuple[int, int]]] = None,
        num_steps: int = 4,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        if noisy_spans:
            repaired_text = text
            spans_sorted = sorted(noisy_spans, key=lambda s: s[0], reverse=True)
            for start, end in spans_sorted:
                pref = repaired_text[:start]
                suff = repaired_text[end:]
                corrupted_len = end - start
                est_tokens = max(2, min(24, int(round(corrupted_len / 3.5))))
                res = self.complete(pref, suff, max_tokens=est_tokens, num_steps=num_steps, temperature=temperature)
                repaired_text = pref + res["completion"] + suff
            return {
                "denoised_text": repaired_text,
                "original_text": text,
                "spans_repaired": len(noisy_spans),
            }

        if "~" in text:
            pattern = re.compile(r"~(.*?)~")
            matches = list(pattern.finditer(text))
            if matches:
                clean_template = pattern.sub("[MASK]", text)
                return self.fill_blanks(clean_template, blank_marker="[MASK]", num_steps=num_steps)

        return self.fill_blanks(text, blank_marker="[MASK]", num_steps=num_steps)

    def get_model_info(self) -> Dict[str, Any]:
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        return {
            "checkpoint": self.checkpoint_path or "initialized_from_config",
            "is_quantized": self.is_quantized,
            "device": str(self.device),
            "parameters_total": total_params,
            "parameters_trainable": trainable_params,
            "size_mb": round((total_params * (4 if not self.is_quantized else 0.5)) / 1e6, 2),
            "config": {
                "d_model": self.config.d_model,
                "num_layers": self.config.num_layers,
                "num_heads": self.config.num_heads,
                "num_kv_heads": self.config.num_kv_heads,
                "vocab_size": self.config.vocab_size,
                "mlp_type": self.config.mlp_type,
                "max_seq_len": self.config.max_seq_len,
            },
        }
