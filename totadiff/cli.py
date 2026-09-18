import argparse
import sys
import os
import torch

from .model.config import PRESETS
from .model.architecture import SimpleDiffusionAttentionNetwork
from .model.export import export_to_tota
from .completer.engine import Completer
from .training.dataset import CodeInfillingDataset
from .training.trainer import TotaDiffTrainer, TrainerConfig


def main():
    parser = argparse.ArgumentParser(
        prog="totadiff",
        description="totadiff: on-device diffusion for code autocompletion",
    )
    subparsers = parser.add_subparsers(dest="command")

    p_comp = subparsers.add_parser("complete")
    p_comp.add_argument("--prefix", type=str, required=True)
    p_comp.add_argument("--suffix", type=str, default="")
    p_comp.add_argument("--checkpoint", type=str, default=None)
    p_comp.add_argument("--tokens", type=int, default=24)
    p_comp.add_argument("--steps", type=int, default=4)
    p_comp.add_argument("--temperature", type=float, default=0.0)
    p_comp.add_argument("--trajectory", action="store_true")
    p_comp.add_argument("--single-line", action="store_true")

    p_write = subparsers.add_parser("write")
    p_write.add_argument("--text", type=str, required=True)
    p_write.add_argument("--task", type=str, choices=["compose", "infill", "denoise"], default="compose")
    p_write.add_argument("--checkpoint", type=str, default=None)
    p_write.add_argument("--tokens", type=int, default=16)
    p_write.add_argument("--steps", type=int, default=4)

    p_train = subparsers.add_parser("train")
    p_train.add_argument("--data", type=str, default="data/train.jsonl" if os.path.exists("data/train.jsonl") else "data")
    p_train.add_argument("--epochs", type=int, default=5)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=3e-4)
    p_train.add_argument("--save-dir", type=str, default="checkpoints")
    p_train.add_argument("--preset", type=str, default="base", choices=["tiny", "base", "large"])
    p_train.add_argument("--device", type=str, default=None)

    p_serve = subparsers.add_parser("serve")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--checkpoint", type=str, default=None)

    p_play = subparsers.add_parser("playground")
    p_play.add_argument("--host", type=str, default="127.0.0.1")
    p_play.add_argument("--port", type=int, default=7860)
    p_play.add_argument("--checkpoint", type=str, default=None)

    p_export = subparsers.add_parser("export")
    p_export.add_argument("--checkpoint", type=str, required=True)
    p_export.add_argument("--out", type=str, required=True)
    p_export.add_argument("--bits", type=int, default=4, choices=[2, 4])

    p_prep = subparsers.add_parser("prepare-data")
    p_prep.add_argument("--source", type=str, choices=["huggingface", "local", "both"], default="huggingface")
    p_prep.add_argument("--repo", type=str, default="flytech/python-codes-25k")
    p_prep.add_argument("--dir", type=str, nargs="+", default=["/usr/lib/python3.12"])
    p_prep.add_argument("--max-samples", type=int, default=25000)
    p_prep.add_argument("--val-split", type=float, default=0.05)
    p_prep.add_argument("--out-dir", type=str, default="data")

    args = parser.parse_args()

    if args.command == "complete":
        completer = Completer(checkpoint_path=args.checkpoint)
        res = completer.complete(
            prefix=args.prefix,
            suffix=args.suffix,
            max_tokens=args.tokens,
            num_steps=args.steps,
            temperature=args.temperature,
            return_trajectory=args.trajectory,
            stop_at_newline=args.single_line,
        )
        print("\n--- Autocompletion Result ---")
        print(f"Prefix:     {args.prefix!r}")
        print(f"Completion: {res['completion']}")
        print(f"Suffix:     {args.suffix!r}")
        print("-----------------------------")
        print(f"Confidence: {res['confidence']*100:.1f}% | Latency: {res['latency_ms']}ms | Speed: {res['tokens_per_sec']} tok/s")
        if args.trajectory and res.get("trajectory"):
            print("\n--- Unmasking Stages ---")
            for i, step_text in enumerate(res["trajectory"]):
                print(f"Step {i}: {step_text!r}")

    elif args.command == "write":
        completer = Completer(checkpoint_path=args.checkpoint)
        if args.task == "compose":
            res = completer.smart_compose(args.text, max_tokens=args.tokens, num_steps=args.steps)
            print("\n--- Smart Compose ---")
            print(f"Input:      {args.text}")
            print(f"Continued:  \033[92m{res['completion']}\033[0m")
            print(f"Full Text:  {args.text}{res['completion']}")
            print(f"Confidence: {res['confidence']*100:.1f}% | Latency: {res['latency_ms']}ms")
        elif args.task == "infill":
            res = completer.fill_blanks(args.text, tokens_per_blank=args.tokens, num_steps=args.steps)
            print("\n--- Blank Infilling ---")
            print(f"Template:   {args.text}")
            print(f"Infilled:   \033[92m{res['infilled_span']}\033[0m")
            print(f"Result:     {res['filled_text']}")
            print(f"Confidence: {res['confidence']*100:.1f}% | Latency: {res['latency_ms']}ms")
        elif args.task == "denoise":
            res = completer.denoise_text(args.text, num_steps=args.steps)
            print("\n--- Denoised Output ---")
            print(f"Original:   {args.text}")
            print(f"Restored:   \033[92m{res.get('filled_text') or res.get('denoised_text')}\033[0m")

    elif args.command == "train":
        config = PRESETS[args.preset]
        dataset = CodeInfillingDataset(data_source=args.data, max_seq_len=config.max_seq_len)
        print(f"Loaded {len(dataset)} documents for training.")
        model = SimpleDiffusionAttentionNetwork(config)
        train_config = TrainerConfig(
            lr=args.lr,
            batch_size=args.batch_size,
            epochs=args.epochs,
            save_dir=args.save_dir,
            device=args.device,
        )
        trainer = TotaDiffTrainer(model=model, train_config=train_config, dataset=dataset)
        trainer.train()

    elif args.command == "serve":
        import uvicorn
        from .completer.server import app
        if args.checkpoint:
            os.environ["TOTADIFF_MODEL_PATH"] = args.checkpoint
        print(f"Serving at http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)

    elif args.command == "playground":
        from .playground.server import start_playground
        if args.checkpoint:
            os.environ["TOTADIFF_MODEL_PATH"] = args.checkpoint
        start_playground(host=args.host, port=args.port)

    elif args.command == "export":
        if not os.path.exists(args.checkpoint):
            print(f"Error: checkpoint {args.checkpoint} not found.")
            sys.exit(1)

        try:
            ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        except Exception:
            ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

        config = ckpt.get("config") if isinstance(ckpt, dict) else PRESETS["base"]
        if config is None:
            config = PRESETS["base"]

        model = SimpleDiffusionAttentionNetwork(config)
        state_dict = ckpt.get("model_state_dict") or ckpt.get("params") if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state_dict)
        export_to_tota(model, args.out, bits=args.bits)

    elif args.command == "prepare-data":
        from .training.prepare_data import fetch_huggingface_data, crawl_local_code, save_dataset_split
        docs = []
        if args.source in ("huggingface", "both"):
            docs.extend(fetch_huggingface_data(repo_id=args.repo, max_samples=args.max_samples))
        if args.source in ("local", "both"):
            docs.extend(crawl_local_code(directories=args.dir, max_files=args.max_samples))
        if not docs:
            print("Error: No documents found.")
            sys.exit(1)
        save_dataset_split(docs, out_dir=args.out_dir, val_ratio=args.val_split)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
