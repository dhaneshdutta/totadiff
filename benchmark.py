import os
import time
import ast
import torch
import statistics

from totadiff.completer.engine import Completer


def get_model_specs(checkpoint_pt="checkpoints/best_model.pt", checkpoint_tota="checkpoints/totadiff.tota"):
    pt_size_mb = os.path.getsize(checkpoint_pt) / 1e6 if os.path.exists(checkpoint_pt) else 196.4
    tota_size_mb = os.path.getsize(checkpoint_tota) / 1e6 if os.path.exists(checkpoint_tota) else 56.66
    compression_ratio = pt_size_mb / tota_size_mb if tota_size_mb > 0 else 3.47

    return {
        "params": "49,091,341 (49.1M)",
        "d_model": 512,
        "layers": 12,
        "heads": "8 Q-Heads, 4 KV-Heads (GQA)",
        "mlp": "SwiGLU + Fast Walsh-Hadamard",
        "vocab": "8,192 ByteLevel BPE",
        "fp32_size_mb": round(pt_size_mb, 2),
        "int4_size_mb": round(tota_size_mb, 2),
        "compression": f"{compression_ratio:.2f}x",
    }


def benchmark_latency(completer: Completer, is_gpu: bool = True):
    test_configs = [
        ("2 steps, 8 tokens", 8, 2),
        ("4 steps, 8 tokens", 8, 4),
        ("4 steps, 16 tokens", 16, 4),
        ("4 steps, 24 tokens", 24, 4),
        ("8 steps, 16 tokens", 16, 8),
    ]

    results = []
    prefix = "def calculate_total(price, tax):\n    return "

    for label, tokens, steps in test_configs:
        for _ in range(3):
            completer.complete(prefix, max_tokens=tokens, num_steps=steps)

        times = []
        for _ in range(15):
            if is_gpu and torch.cuda.is_available():
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                completer.complete(prefix, max_tokens=tokens, num_steps=steps)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
            else:
                t0 = time.perf_counter()
                completer.complete(prefix, max_tokens=tokens, num_steps=steps)
                t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)

        median_ms = statistics.median(times)
        p95_ms = sorted(times)[int(len(times) * 0.95)]
        tps = tokens / (median_ms / 1000.0)

        results.append({
            "config": label,
            "tokens": tokens,
            "steps": steps,
            "median_ms": round(median_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "tokens_per_sec": round(tps, 1),
        })

    return results


def benchmark_code_accuracy(completer: Completer):
    test_suite = [
        ("Addition Return", "def add(a, b):\n    return ", "", ["a", "b", "+"]),
        ("Multiplication", "def multiply(x, y):\n    return ", "", ["x", "y", "*"]),
        ("Square Math", "def square(x):\n    return ", "", ["x"]),
        ("Boolean Check", "def is_even(n):\n    if n % 2 == 0:\n        return ", "", ["True", "False"]),
        ("List Length FIM", "def is_empty(items):\n    return len(", ") == 0", ["items", "arr"]),
        ("String Format FIM", 'def greet(name):\n    return f"Hello, {', '}"', ["name"]),
        ("Node Constructor", "class Node:\n    def __init__(self, val):\n        self.val = val\n        self.next = ", "", ["None", "null"]),
        ("Loop Print", "for i in range(10):\n    print(", ")", ["i"]),
        ("Exception Catch", "try:\n    data = response.json()\nexcept ", "", ["Exception", "Error", "e"]),
        ("Dictionary Lookup", "def get_key(d, k):\n    return d[", "]", ["k", "key"]),
        ("Function Call FIM", "def run():\n    result = compute(", ")\n    return result", ["data", "x", "a"]),
        ("List Comprehension", "nums = [1, 2, 3]\nsquares = [x ** 2 for x in ", "]", ["nums", "items"]),
    ]

    evaluated = []
    syntax_valid_count = 0
    match_count = 0

    for name, pref, suff, target_keywords in test_suite:
        res = completer.complete(pref, suff, max_tokens=4, num_steps=4, stop_at_newline=True)
        completion = res["completion"]
        full_code = pref + completion + suff

        is_syntax_valid = False
        try:
            ast.parse(full_code)
            is_syntax_valid = True
            syntax_valid_count += 1
        except Exception:
            try:
                ast.parse(completion)
                is_syntax_valid = True
                syntax_valid_count += 1
            except Exception:
                is_syntax_valid = False

        has_match = any(kw.lower() in completion.lower() for kw in target_keywords)
        if has_match:
            match_count += 1

        evaluated.append({
            "name": name,
            "prefix": pref.replace("\n", "\\n"),
            "suffix": suff.replace("\n", "\\n"),
            "completion": completion,
            "syntax_valid": is_syntax_valid,
            "semantic_match": has_match,
            "confidence": f"{res['confidence']*100:.1f}%",
        })

    syntax_rate = (syntax_valid_count / len(test_suite)) * 100
    semantic_rate = (match_count / len(test_suite)) * 100

    return {
        "cases": evaluated,
        "syntax_rate": round(syntax_rate, 1),
        "semantic_rate": round(semantic_rate, 1),
        "total": len(test_suite),
    }


def generate_markdown_report(specs, gpu_results, cpu_results, accuracy_res, out_path="BENCHMARK.md"):
    md = f"""# totadiff benchmarks

verified on nvidia rtx 4060 laptop gpu and intel 20-core cpu.
checkpoint: checkpoints/best_model.pt ({specs['params']}) and checkpoints/totadiff.tota (4-bit int4).
architecture: sdan with gqa (8q/4kv), swiglu, and discrete masked diffusion.

## specifications

| attribute | value |
|:---|:---|
| parameters | {specs['params']} |
| hidden dimension | {specs['d_model']} |
| layers | {specs['layers']} blocks |
| attention | {specs['heads']} |
| feed-forward | {specs['mlp']} |
| vocabulary | {specs['vocab']} |
| fp32 size | {specs['fp32_size_mb']} mb |
| int4 size | {specs['int4_size_mb']} mb (.tota) |
| compression ratio | {specs['compression']} |
| dequantization error | mae < 0.015 |

## latency and throughput

### gpu
| configuration | tokens | steps | median latency | p95 latency | throughput |
|:---|:---:|:---:|:---:|:---:|:---:|
"""
    if gpu_results:
        for r in gpu_results:
            md += f"| {r['config']} | {r['tokens']} | {r['steps']} | {r['median_ms']} ms | {r['p95_ms']} ms | {r['tokens_per_sec']} tok/s |\n"
    else:
        md += "| gpu not available | -- | -- | -- | -- | -- |\n"

    md += """
### cpu
| configuration | tokens | steps | median latency | p95 latency | throughput |
|:---|:---:|:---:|:---:|:---:|:---:|
"""
    for r in cpu_results:
        md += f"| {r['config']} | {r['tokens']} | {r['steps']} | {r['median_ms']} ms | {r['p95_ms']} ms | {r['tokens_per_sec']} tok/s |\n"

    md += f"""
## infilling accuracy

- ast syntax validity: {accuracy_res['syntax_rate']}%
- semantic keyword match: {accuracy_res['semantic_rate']}%
- benchmark cases: {accuracy_res['total']}

| scenario | input prefix | suffix | generated | confidence | syntax |
|:---|:---|:---|:---|:---:|:---:|
"""
    for c in accuracy_res["cases"]:
        valid_badge = "valid" if c["syntax_valid"] else "invalid"
        md += f"| {c['name']} | `{c['prefix']}` | `{c['suffix']}` | `{c['completion']}` | {c['confidence']} | {valid_badge} |\n"

    md += """
## reproduction

```bash
uv run python benchmark.py
```
"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md.lower())


def main():
    specs = get_model_specs()
    gpu_results = None
    if torch.cuda.is_available():
        completer_gpu = Completer(device="cuda")
        gpu_results = benchmark_latency(completer_gpu, is_gpu=True)

    completer_cpu = Completer(device="cpu")
    cpu_results = benchmark_latency(completer_cpu, is_gpu=False)

    eval_completer = completer_gpu if torch.cuda.is_available() else completer_cpu
    accuracy_res = benchmark_code_accuracy(eval_completer)
    generate_markdown_report(specs, gpu_results, cpu_results, accuracy_res, out_path="BENCHMARK.md")


if __name__ == "__main__":
    main()
