import argparse
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torch.amp import GradScaler

sys.path.insert(0, str(Path(__file__).parent))

from totadiff.model.config import PRESETS
from totadiff.model.architecture import SimpleDiffusionAttentionNetwork
from totadiff.model.diffusion import compute_infilling_loss
from totadiff.model.tokenizer import get_default_tokenizer
from totadiff.model.export import export_to_tota, load_tota_checkpoint
from totadiff.training.dataset import CodeInfillingDataset, InfillingDataCollator


def detect_hardware():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
    cpu_count = os.cpu_count()
    ram_gb = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9
    return {
        "gpu": gpu_name,
        "gpu_mem_gb": gpu_mem_gb,
        "cpu_count": cpu_count,
        "ram_gb": ram_gb,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
    }


@dataclass
class TrainingConfig:
    preset: str = "tiny"
    data_paths: list = field(default_factory=list)
    max_seq_len: int = 512
    min_mask_len: int = 4
    max_mask_len: int = 32

    epochs: int = 10
    batch_size: int = 64
    gradient_accumulation: int = 1
    learning_rate: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_steps: int = 100
    grad_clip: float = 1.0
    val_split: float = 0.1

    device: str = "cuda"
    mixed_precision: bool = True
    gradient_checkpointing: bool = False
    dataloader_workers: int = 4
    pin_memory: bool = True

    save_dir: str = "checkpoints"
    export_bits: int = 4
    export_group_size: int = 128
    save_every_steps: int = 200
    eval_every_steps: int = 100
    log_every_steps: int = 20

    target_size_mb: float = 10.0
    target_latency_ms: float = 20.0


class TotaDiffTrainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")

        print(f"Device: {self.device}")
        print(f"Batch Size: {config.batch_size} x {config.gradient_accumulation}")

        self.model_config = PRESETS.get(config.preset, PRESETS["tiny"])
        self.model_config.max_seq_len = config.max_seq_len
        self.model_config.min_mask_len = config.min_mask_len
        self.model_config.max_mask_len = config.max_mask_len

        self.model = SimpleDiffusionAttentionNetwork(self.model_config).to(self.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Parameters: {total_params:,}")

        if config.gradient_checkpointing and hasattr(self.model, 'gradient_checkpointing_enable'):
            self.model.gradient_checkpointing_enable()

        self.tokenizer = get_default_tokenizer()
        self.dataset = self._build_dataset()
        self.train_loader, self.val_loader = self._build_dataloaders()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

        self.use_amp = config.mixed_precision and self.device.type == "cuda"
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

        os.makedirs(config.save_dir, exist_ok=True)
        self.global_step = 0
        self.best_val_loss = float("inf")

    def _build_dataset(self) -> CodeInfillingDataset:
        all_docs = []

        for path in self.config.data_paths:
            path = Path(path)
            if path.is_file():
                if path.suffix == ".jsonl":
                    import json
                    with open(path) as f:
                        for line in f:
                            data = json.loads(line)
                            text = data.get("content", data.get("text", data.get("code", "")))
                            if len(text) >= 50:
                                all_docs.append(text)
                else:
                    with open(path, errors="ignore") as f:
                        content = f.read()
                        if len(content) >= 50:
                            all_docs.append(content)
            elif path.is_dir():
                for ext in [".py", ".js", ".ts", ".rs", ".go", ".java", ".cpp", ".c"]:
                    for file_path in path.rglob(f"*{ext}"):
                        try:
                            with open(file_path, errors="ignore") as f:
                                content = f.read()
                                if len(content) >= 50:
                                    all_docs.append(content)
                        except Exception:
                            pass

        if not all_docs:
            all_docs = [
                "def add(a: int, b: int) -> int:\n    return a + b\n",
                "def quicksort(arr):\n    if len(arr) <= 1: return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + quicksort([x for x in arr if x == pivot]) + quicksort([x for x in arr if x > pivot])\n",
            ]

        print(f"Loaded {len(all_docs):,} documents")
        return CodeInfillingDataset(all_docs, tokenizer=self.tokenizer, max_seq_len=self.config.max_seq_len)

    def _build_dataloaders(self):
        collator = InfillingDataCollator(
            tokenizer=self.tokenizer,
            max_seq_len=self.model_config.max_seq_len,
            min_mask_len=self.config.min_mask_len,
            max_mask_len=self.config.max_mask_len,
            noise_schedule=self.model_config.noise_schedule,
        )

        total = len(self.dataset)
        if total > 10 and self.config.val_split > 0:
            val_size = int(total * self.config.val_split)
            train_size = total - val_size
            train_set, val_set = random_split(self.dataset, [train_size, val_size])
        else:
            train_set, val_set = self.dataset, None

        train_loader = DataLoader(
            train_set,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=collator,
            num_workers=self.config.dataloader_workers,
            pin_memory=self.config.pin_memory,
            prefetch_factor=2 if self.config.dataloader_workers > 0 else None,
            persistent_workers=self.config.dataloader_workers > 0,
        )

        val_loader = None
        if val_set:
            val_loader = DataLoader(
                val_set,
                batch_size=self.config.batch_size,
                shuffle=False,
                collate_fn=collator,
                num_workers=self.config.dataloader_workers,
                pin_memory=self.config.pin_memory,
            )

        return train_loader, val_loader

    def _get_lr(self, step: int, total_steps: int) -> float:
        if step < self.config.warmup_steps:
            return self.config.learning_rate * (step + 1) / max(1, self.config.warmup_steps)
        progress = (step - self.config.warmup_steps) / max(1, total_steps - self.config.warmup_steps)
        return self.config.min_lr + (self.config.learning_rate - self.config.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))

    @torch.no_grad()
    def evaluate(self) -> dict:
        if not self.val_loader:
            return {}

        self.model.eval()
        total_loss = 0.0
        total_acc = 0.0
        total_samples = 0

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
                    confidence_weight=getattr(self.model_config, "confidence_loss_weight", 0.25),
                )

            total_loss += metrics["loss"].item() * input_ids.size(0)
            total_acc += metrics["token_accuracy"].item() * input_ids.size(0)
            total_samples += input_ids.size(0)

        self.model.train()
        return {
            "val_loss": total_loss / total_samples,
            "val_accuracy": total_acc / total_samples,
        }

    def train(self):
        total_steps = len(self.train_loader) * self.config.epochs // self.config.gradient_accumulation
        start_time = time.time()

        for epoch in range(1, self.config.epochs + 1):
            epoch_loss = 0.0
            epoch_acc = 0.0
            epoch_steps = 0
            epoch_start = time.time()

            for batch_idx, batch in enumerate(self.train_loader):
                lr = self._get_lr(self.global_step, total_steps)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr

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
                        confidence_weight=getattr(self.model_config, "confidence_loss_weight", 0.25),
                    )
                    loss = metrics["loss"] / self.config.gradient_accumulation

                self.scaler.scale(loss).backward()

                # gradient accumulation
                if (batch_idx + 1) % self.config.gradient_accumulation == 0:
                    if self.config.grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)

                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    self.global_step += 1

                epoch_loss += metrics["loss"].item()
                epoch_acc += metrics["token_accuracy"].item()
                epoch_steps += 1

                if self.global_step % self.config.log_every_steps == 0:
                    elapsed = time.time() - start_time
                    steps_per_sec = self.global_step / elapsed if elapsed > 0 else 0
                    avg_loss = epoch_loss / max(1, epoch_steps)
                    avg_acc = epoch_acc / max(1, epoch_steps)
                    print(
                        f"Epoch [{epoch}/{self.config.epochs}] Step [{self.global_step:,}/{total_steps:,}] "
                        f"Loss: {avg_loss:.4f} Acc: {avg_acc*100:.1f}% LR: {lr:.2e} Speed: {steps_per_sec:.1f} steps/s"
                    )

                if self.config.eval_every_steps > 0 and self.global_step % self.config.eval_every_steps == 0:
                    val_metrics = self.evaluate()
                    if val_metrics:
                        print(f"Validation: Loss={val_metrics['val_loss']:.4f} Acc={val_metrics['val_accuracy']*100:.1f}%")

                if self.global_step > 0 and self.global_step % self.config.save_every_steps == 0:
                    self._save_checkpoint(f"step_{self.global_step}.pt")

            epoch_time = time.time() - epoch_start
            avg_loss = epoch_loss / max(1, epoch_steps)
            avg_acc = epoch_acc / max(1, epoch_steps)
            print(f"Epoch {epoch} complete in {epoch_time:.1f}s | Train Loss: {avg_loss:.4f}, Accuracy: {avg_acc*100:.1f}%")

            val_metrics = self.evaluate()
            if val_metrics:
                print(f"Val Loss: {val_metrics['val_loss']:.4f}, Accuracy: {val_metrics['val_accuracy']*100:.1f}%")
                if val_metrics['val_loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['val_loss']
                    self._save_checkpoint("best_model.pt")

        elapsed = time.time() - start_time
        print(f"Training complete in {elapsed:.1f}s")
        self._save_checkpoint("final_model.pt")
        self._export_to_tota()
        return {"elapsed_time": elapsed, "total_steps": self.global_step}

    def _save_checkpoint(self, filename: str):
        path = os.path.join(self.config.save_dir, filename)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "config": self.model.config,
            "global_step": self.global_step,
        }, path)

    def _export_to_tota(self):
        tota_path = os.path.join(self.config.save_dir, "totadiff.tota")
        export_to_tota(
            self.model,
            tota_path,
            bits=self.config.export_bits,
            group_size=self.config.export_group_size,
        )
        size_mb = os.path.getsize(tota_path) / 1e6
        print(f"Model size: {size_mb:.2f} MB")
        return tota_path


def benchmark_model(model_path: str, device: str = "cuda"):
    from totadiff.model.architecture import SimpleDiffusionAttentionNetwork
    from totadiff.model.diffusion import DiffusionInfiller

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    load_start = time.time()
    checkpoint = load_tota_checkpoint(model_path, device=device)
    config = checkpoint["config"]
    model = SimpleDiffusionAttentionNetwork(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded in {time.time() - load_start:.2f}s | Size: {os.path.getsize(model_path) / 1e6:.2f} MB")

    tokenizer = get_default_tokenizer()
    infiller = DiffusionInfiller(model, config)

    test_cases = [
        ("def add(a, b):\n    ", "\n    return c", 16, 4),
        ("async function fetch(url) {\n    ", "\n}", 24, 4),
        ("fn fibonacci(n: u32) -> u64 {\n    ", "\n}", 16, 4),
    ]

    total_latency = []
    for prefix_text, suffix_text, max_tokens, steps in test_cases:
        prefix_ids = torch.tensor([tokenizer.encode(prefix_text)], device=device)
        suffix_ids = torch.tensor([tokenizer.encode(suffix_text)], device=device) if suffix_text else torch.empty((1, 0), device=device)

        for _ in range(3):
            infiller.complete(prefix_ids, suffix_ids, infill_len=max_tokens, num_steps=steps)

        latencies = []
        for _ in range(10):
            start = time.perf_counter()
            infiller.complete(prefix_ids, suffix_ids, infill_len=max_tokens, num_steps=steps)
            latencies.append((time.perf_counter() - start) * 1000)

        avg_latency = sum(latencies) / len(latencies)
        total_latency.append(avg_latency)
        print(f"{max_tokens} tokens, {steps} steps: {avg_latency:.2f}ms avg")

    print(f"Overall average: {sum(total_latency) / len(total_latency):.2f}ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", type=str, default="tiny", choices=["tiny", "base", "large"])
    parser.add_argument(
        "--data",
        type=str,
        nargs="+",
        default=["data/train.jsonl"] if os.path.exists("data/train.jsonl") else ["data"],
    )
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-mixed-precision", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true", default=None)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--dataloader-workers", type=int, default=4)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--export-bits", type=int, default=4, choices=[2, 3, 4])
    parser.add_argument("--export-group-size", type=int, default=128)
    parser.add_argument("--benchmark", type=str, default=None)

    args = parser.parse_args()

    hw = detect_hardware()
    print(f"GPU: {hw['gpu']} | CPU: {hw['cpu_count']} cores | RAM: {hw['ram_gb']:.1f} GB")

    if args.benchmark:
        benchmark_model(args.benchmark, device=args.device)
        return

    if args.no_gradient_checkpointing:
        use_grad_ckpt = False
    elif args.gradient_checkpointing is not None:
        use_grad_ckpt = args.gradient_checkpointing
    else:
        use_grad_ckpt = args.preset in ("base", "large")

    config = TrainingConfig(
        preset=args.preset,
        data_paths=args.data,
        max_seq_len=args.max_seq_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        learning_rate=args.lr,
        grad_clip=args.grad_clip,
        val_split=args.val_split,
        device=args.device,
        mixed_precision=not args.no_mixed_precision,
        gradient_checkpointing=use_grad_ckpt,
        dataloader_workers=args.dataloader_workers,
        save_dir=args.save_dir,
        export_bits=args.export_bits,
        export_group_size=args.export_group_size,
    )

    trainer = TotaDiffTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
