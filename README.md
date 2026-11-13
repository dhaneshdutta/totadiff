# totadiff

on-device discrete masked diffusion language model for code and text infilling. generates multi-token suggestions in 2 to 4 parallel steps instead of sequential autoregressive passes.

## features

- parallel infilling: unmasks 16 to 32 tokens in 2 to 4 steps
- bidirectional context: attends to prefix and suffix simultaneously
- on-device: 4-bit grouped quantization in a 56.6 mb single-file binary (.tota)
- low latency: <35 ms on gpu, <100 ms on cpu
- sse streaming: openai-compatible /v1/completions endpoint for ide integrations
- calibrated confidence: auxiliary prediction head suppresses low-confidence tokens
- subword bpe: 8,192 bytelevel vocabulary

## benchmarks

full benchmark suite in benchmark.md.

### latency and throughput

| configuration | tokens | steps | gpu latency | cpu latency | throughput |
|:---|:---:|:---:|:---:|:---:|:---:|
| ultra fast | 8 | 2 | 16.3 ms | 26.3 ms | 490.8 tok/s |
| balanced | 8 | 4 | 31.9 ms | 88.6 ms | 250.9 tok/s |
| standard ghost text | 16 | 4 | 33.5 ms | 96.6 ms | 478.1 tok/s |
| deep infill | 24 | 4 | 34.8 ms | 108.5 ms | 689.8 tok/s |

### diffusion vs autoregressive

| metric | autoregressive (starcoder-1b) | totadiff (49m) |
|:---|:---:|:---:|
| passes (24 tokens) | 24 passes (sequential) | 4 passes (parallel) |
| fim context | scrambled prefix-suffix | native bidirectional |
| memory footprint | > 1,200 mb | 56.6 mb (.tota) |
| local cpu latency | 600 - 1,500 ms | < 60 ms |

## install

```bash
git clone https://github.com/dhaneshdutta/totadiff.git
cd totadiff
uv pip install -e .
```

## quickstart

### python

```python
import totadiff

engine = totadiff.completer()
res = engine.complete(
    prefix="def add(a, b):\n    return ",
    max_tokens=8,
    num_steps=4,
)
print(res["completion"])
```

### cli

```bash
# code autocompletion
totadiff complete --prefix "def add(a, b):\n    return " --tokens 8 --single-line

# smart writing infilling
totadiff write --text "please review the [mask] before deployment." --task infill

# interactive browser playground
totadiff playground
```

### server

```bash
totadiff serve --port 8080 --checkpoint checkpoints/totadiff.tota
```

test completion via curl:

```bash
curl http://127.0.0.1:8080/v1/completions \
  --header "content-type: application/json" \
  --data '{"prompt": "def add(a, b):", "max_tokens": 8}'
```

## training

```bash
# prepare syntax-aware fim dataset
totadiff prepare-data --source huggingface --repo flytech/python-codes-25k --out-dir data/

# train diffusion model
totadiff train --data data/train.jsonl --preset tiny --epochs 10 --batch-size 32
```

## export

```bash
totadiff export --checkpoint checkpoints/best_model.pt --out checkpoints/totadiff.tota --bits 4
```

## test

```bash
uv run pytest
uv run python benchmark.py
```

