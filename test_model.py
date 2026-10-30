import sys
import os
import time
import statistics
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch

from totadiff.model.export import load_tota_checkpoint, export_to_tota
from totadiff.model.config import PRESETS
from totadiff.model.architecture import SimpleDiffusionAttentionNetwork
from totadiff.model.diffusion import DiffusionInfiller, get_alpha_t, sample_infilling_noise
from totadiff.model.quantize import quantize_state_dict, dequantize_weight
from totadiff.model.tokenizer import get_default_tokenizer
from totadiff.completer.engine import Completer

MODEL_PATH = "checkpoints/totadiff.tota"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def measure_time_ms(fn, iterations=20):
    if torch.cuda.is_available():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iterations
    else:
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        return ((time.perf_counter() - start) * 1000.0) / iterations


def test_model_load():
    start = time.time()
    ckpt = load_tota_checkpoint(MODEL_PATH, device=DEVICE)
    print(f"Loaded checkpoint in {time.time() - start:.2f}s")

    size_mb = os.path.getsize(MODEL_PATH) / 1e6
    print(f"Binary size: {size_mb:.2f} MB")

    config = ckpt['config']
    model = SimpleDiffusionAttentionNetwork(config)
    original_state = {k: v.clone() for k, v in model.state_dict().items()}
    quantized = quantize_state_dict(original_state, bits=4, group_size=64)
    total_err = 0
    n = 0
    for name, q in quantized['weights'].items():
        q['_device'] = 'cpu'
        deq = dequantize_weight(q).float()
        orig = original_state[name].float()
        err = (orig - deq).abs()
        total_err += err.sum().item()
        n += err.numel()
    mean_err = total_err / n
    print(f"Mean quantization error: {mean_err:.6f}")
    return ckpt


def test_benchmarks(ckpt):
    config = ckpt['config']
    model = SimpleDiffusionAttentionNetwork(config)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval().to(DEVICE)

    tok = get_default_tokenizer()
    inf = DiffusionInfiller(model, config)

    full_seq = torch.randint(0, config.vocab_size, (1, 64), device=DEVICE)
    timesteps = torch.tensor([0.5], device=DEVICE)
    for _ in range(5):
        with torch.no_grad():
            model(full_seq, timesteps=timesteps)

    def fwd():
        with torch.no_grad():
            model(full_seq, timesteps=timesteps)

    fwd_ms = measure_time_ms(fwd, iterations=20)
    print(f"Per forward pass: {fwd_ms:.2f}ms")

    test_cases = [
        ("4 steps, 8 tokens", 8, 4),
        ("4 steps, 16 tokens", 16, 4),
        ("4 steps, 24 tokens", 24, 4),
        ("2 steps, 16 tokens", 16, 2),
        ("8 steps, 16 tokens", 16, 8),
    ]
    prefix = "def add(a, b):\n    "
    prefix_ids = torch.tensor([tok.encode(prefix)], device=DEVICE)
    suffix_ids = torch.empty((1, 0), device=DEVICE, dtype=torch.long)

    for label, infill_len, steps in test_cases:
        for _ in range(2):
            inf.complete(prefix_ids, suffix_ids, infill_len=infill_len, num_steps=steps)

        def run_step():
            inf.complete(prefix_ids, suffix_ids, infill_len=infill_len, num_steps=steps)

        avg_ms = measure_time_ms(run_step, iterations=5)
        tps = infill_len / (avg_ms / 1000)
        print(f"  {label:<25} {avg_ms:<15.2f} {tps:<15.0f} tok/s")

    return model, tok, inf


def test_inference_quality(model, tok, inf):
    test_cases = [
        ("Simple addition", "def add(a, b):\n    ", ""),
        ("Quicksort", "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[0]\n    ", ""),
        ("Async fetch", "async function fetchData(url) {\n    ", "\n}"),
        ("For loop", "for i in range(10):\n    ", ""),
        ("Try-except", "try:\n    result = api.call()\n    ", "\nexcept"),
    ]

    confidences = []
    for name, prefix, suffix in test_cases:
        prefix_ids = torch.tensor([tok.encode(prefix)], device=DEVICE)
        suffix_ids = torch.tensor([tok.encode(suffix)], device=DEVICE) if suffix else torch.empty((1, 0), device=DEVICE, dtype=torch.long)
        res = inf.complete(prefix_ids, suffix_ids, infill_len=16, num_steps=4)
        completion = tok.decode(res['completion_ids'][0].tolist())
        conf = float(res['confidence'][0].item())
        confidences.append(conf)
        print(f"  {name:<20} {conf:<12.3f} {completion[:40]!r}")

    print(f"Mean confidence: {statistics.mean(confidences):.3f}")


def test_trajectory(inf, tok):
    prefix = "def fibonacci(n):\n    if n <= 1:\n        return n\n    "
    suffix = "\n    return fibonacci"
    prefix_ids = torch.tensor([tok.encode(prefix)], device=DEVICE)
    suffix_ids = torch.tensor([tok.encode(suffix)], device=DEVICE)

    res = inf.complete(prefix_ids, suffix_ids, infill_len=12, num_steps=4, return_trajectory=True)
    for i, step in enumerate(res['trajectory']):
        decoded = tok.decode(step[0])
        print(f"  Step {i}: {decoded!r}")


def test_edge_cases(model, tok, inf):
    prefix_ids = torch.tensor([[tok.bos_token_id]], device=DEVICE)
    suffix_ids = torch.empty((1, 0), device=DEVICE, dtype=torch.long)
    res = inf.complete(prefix_ids, suffix_ids, infill_len=8, num_steps=4)
    print(f"Empty prefix handled: {tok.decode(res['completion_ids'][0].tolist())!r}")

    long_code = "\n".join([f"def func_{i}(x): return x * {i}" for i in range(30)])
    prefix_ids = torch.tensor([tok.encode(long_code)], device=DEVICE)
    suffix_ids = torch.empty((1, 0), device=DEVICE, dtype=torch.long)
    res = inf.complete(prefix_ids, suffix_ids, infill_len=16, num_steps=4)
    print(f"Long context handled: {tok.decode(res['completion_ids'][0].tolist())!r}")


def test_completer_api():
    completer = Completer(checkpoint_path=MODEL_PATH, device=DEVICE)
    res = completer.complete(
        prefix="def factorial(n):\n    ",
        suffix="\n    return result",
        max_tokens=16,
        num_steps=4,
    )
    print(f"Completer latency: {res['latency_ms']}ms | Completion: {res['completion']!r}")


def test_diffusion_primitives():
    t = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    for schedule in ["cosine", "linear", "sqrt", "mutual_info"]:
        alpha = get_alpha_t(t, schedule)
        print(f"  {schedule:<12} t=0.0->{alpha[0]:.3f}, t=1.0->{alpha[4]:.3f}")

    B, T = 2, 20
    input_ids = torch.arange(10, 10 + T).repeat(B, 1)
    span_mask = torch.zeros(B, T, dtype=torch.bool)
    span_mask[:, 5:15] = True
    timesteps = torch.tensor([0.9, 0.9])
    noisy, is_masked = sample_infilling_noise(input_ids, span_mask, timesteps, mask_token_id=1, schedule="cosine")
    assert torch.equal(noisy[:, :5], input_ids[:, :5])
    assert torch.equal(noisy[:, 15:], input_ids[:, 15:])


def main():
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        baseline_cfg = PRESETS["tiny"]
        baseline_model = SimpleDiffusionAttentionNetwork(baseline_cfg)
        export_to_tota(baseline_model, MODEL_PATH, bits=4, group_size=64)

    ckpt = test_model_load()
    model, tok, inf = test_benchmarks(ckpt)
    test_inference_quality(model, tok, inf)
    test_trajectory(inf, tok)
    test_edge_cases(model, tok, inf)
    test_completer_api()
    test_diffusion_primitives()


if __name__ == "__main__":
    main()
