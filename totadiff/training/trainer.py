import os
import math
import time
import torch
from torch.utils.data import DataLoader, random_split
from dataclasses import dataclass
from typing import Optional, Dict, Any

from ..model.architecture import SimpleDiffusionAttentionNetwork
from ..model.diffusion import compute_infilling_loss
from ..model.tokenizer import TotaDiffTokenizer, get_default_tokenizer
from .dataset import CodeInfillingDataset, InfillingDataCollator


@dataclass
class TrainerConfig:
    lr: float = 3e-4
    min_lr: float = 1e-5
    batch_size: int = 32
    epochs: int = 5
    weight_decay: float = 0.01
    warmup_steps: int = 100
    grad_clip: float = 1.0
    val_split: float = 0.1
    save_dir: str = "checkpoints"
    save_every_steps: int = 500
    eval_every_steps: int = 200
    device: Optional[str] = None
    mixed_precision: bool = True


class TotaDiffTrainer:
    def __init__(
        self,
        model: SimpleDiffusionAttentionNetwork,
        train_config: Optional[TrainerConfig] = None,
        dataset: Optional[CodeInfillingDataset] = None,
        tokenizer: Optional[TotaDiffTokenizer] = None,
    ):
        self.config = train_config or TrainerConfig()
        self.tokenizer = tokenizer or get_default_tokenizer()
        self.model = model
        self.device = torch.device(self.config.device if self.config.device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)

        self.dataset = dataset or CodeInfillingDataset([])
        self._prepare_dataloaders()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

        self.use_amp = self.config.mixed_precision and (self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        os.makedirs(self.config.save_dir, exist_ok=True)

    def _prepare_dataloaders(self):
        collator = InfillingDataCollator(
            tokenizer=self.tokenizer,
            max_seq_len=self.model.config.max_seq_len,
            min_mask_len=self.model.config.min_mask_len,
            max_mask_len=self.model.config.max_mask_len,
            noise_schedule=self.model.config.noise_schedule,
        )

        total_len = len(self.dataset)
        if total_len > 10 and self.config.val_split > 0:
            val_len = int(total_len * self.config.val_split)
            train_len = total_len - val_len
            train_set, val_set = random_split(self.dataset, [train_len, val_len])
        else:
            train_set, val_set = self.dataset, None

        self.train_loader = DataLoader(
            train_set,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=collator,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )

        self.val_loader = DataLoader(
            val_set,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
        ) if val_set is not None else None

    def _get_lr(self, step: int, total_steps: int) -> float:
        if step < self.config.warmup_steps:
            return self.config.lr * (step + 1) / max(1, self.config.warmup_steps)
        progress = (step - self.config.warmup_steps) / max(1, total_steps - self.config.warmup_steps)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.config.min_lr + (self.config.lr - self.config.min_lr) * cosine_decay

    def evaluate(self) -> Dict[str, float]:
        if self.val_loader is None:
            return {}

        self.model.eval()
        total_loss, total_acc, total_samples = 0.0, 0.0, 0

        with torch.no_grad():
            for batch in self.val_loader:
                input_ids = batch["input_ids"].to(self.device)
                target_ids = batch["target_ids"].to(self.device)
                masked_pos = batch["masked_positions"].to(self.device)
                timesteps = batch["timesteps"].to(self.device)

                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                    outputs = self.model(input_ids, timesteps=timesteps)
                    metrics = compute_infilling_loss(
                        outputs["logits"],
                        target_ids,
                        masked_pos,
                        self.tokenizer.pad_token_id,
                        confidence=outputs["confidence"],
                        confidence_weight=getattr(self.model.config, "confidence_loss_weight", 0.25),
                    )

                total_loss += float(metrics["loss"].item())
                total_acc += float(metrics["token_accuracy"].item())
                total_samples += 1

        self.model.train()
        return {
            "val_loss": total_loss / max(1, total_samples),
            "val_accuracy": total_acc / max(1, total_samples),
        }

    def train(self) -> Dict[str, Any]:
        self.model.train()
        total_steps = len(self.train_loader) * self.config.epochs
        global_step = 0
        start_time = time.time()

        print(f"Device: {self.device} | Total Steps: {total_steps} | Epochs: {self.config.epochs}")
        history = []

        for epoch in range(1, self.config.epochs + 1):
            epoch_loss = 0.0
            epoch_acc = 0.0
            steps_in_epoch = 0

            for batch_idx, batch in enumerate(self.train_loader):
                lr = self._get_lr(global_step, total_steps)
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = lr

                input_ids = batch["input_ids"].to(self.device)
                target_ids = batch["target_ids"].to(self.device)
                masked_pos = batch["masked_positions"].to(self.device)
                timesteps = batch["timesteps"].to(self.device)

                self.optimizer.zero_grad()
                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                    outputs = self.model(input_ids, timesteps=timesteps)
                    metrics = compute_infilling_loss(
                        outputs["logits"],
                        target_ids,
                        masked_pos,
                        self.tokenizer.pad_token_id,
                        confidence=outputs["confidence"],
                        confidence_weight=getattr(self.model.config, "confidence_loss_weight", 0.25),
                    )
                    loss = metrics["loss"]

                self.scaler.scale(loss).backward()
                if self.config.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)

                self.scaler.step(self.optimizer)
                self.scaler.update()

                epoch_loss += float(loss.item())
                epoch_acc += float(metrics["token_accuracy"].item())
                steps_in_epoch += 1
                global_step += 1

                if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == len(self.train_loader):
                    avg_loss = epoch_loss / steps_in_epoch
                    avg_acc = epoch_acc / steps_in_epoch
                    print(
                        f"Epoch [{epoch}/{self.config.epochs}] | Batch [{batch_idx+1}/{len(self.train_loader)}] "
                        f"| Loss: {avg_loss:.4f} | Infill Acc: {avg_acc*100:.1f}% | LR: {lr:.2e}"
                    )

                if global_step % self.config.save_every_steps == 0:
                    self.save_checkpoint(f"step_{global_step}.pt")

            val_metrics = self.evaluate()
            if val_metrics:
                print(f"Validation | Loss: {val_metrics['val_loss']:.4f} | Accuracy: {val_metrics['val_accuracy']*100:.1f}%")

            history.append({
                "epoch": epoch,
                "train_loss": epoch_loss / max(1, steps_in_epoch),
                "train_acc": epoch_acc / max(1, steps_in_epoch),
                **val_metrics,
            })

        elapsed = time.time() - start_time
        final_ckpt = os.path.join(self.config.save_dir, "totadiff_final.pt")
        self.save_checkpoint("totadiff_final.pt")
        print(f"done in {elapsed:.1f}s | saved to {final_ckpt}")
        return {"history": history, "elapsed_time": elapsed}

    def save_checkpoint(self, filename: str):
        path = os.path.join(self.config.save_dir, filename)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "config": self.model.config,
        }, path)
