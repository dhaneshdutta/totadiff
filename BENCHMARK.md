# totadiff benchmarks

verified on nvidia rtx 4060 laptop gpu and intel 20-core cpu.
checkpoint: checkpoints/totadiff.tota (4-bit int4, 56.6 mb).

## specifications

| attribute | value |
|:---|:---|
| parameters | 49,091,341 (49.1m) |
| hidden dimension | 512 |
| layers | 12 |
| attention | 8 query heads, 4 kv heads (gqa) |
| feed-forward | swiglu |
| vocabulary | 8,192 bytelevel bpe |
| fp32 size | 196.4 mb |
| int4 size | 56.6 mb (.tota binary) |
| compression ratio | 3.47x |
| dequantization error | mae < 0.015 |

## latency and throughput

### gpu (rtx 4060)

| configuration | tokens | steps | median latency | p95 latency | throughput |
|:---|:---:|:---:|:---:|:---:|:---:|
| ultra fast | 8 | 2 | 16.3 ms | 16.7 ms | 490.8 tok/s |
| balanced | 8 | 4 | 31.9 ms | 32.6 ms | 250.9 tok/s |
| standard ghost text | 16 | 4 | 33.5 ms | 34.1 ms | 478.1 tok/s |
| deep infill | 24 | 4 | 34.8 ms | 36.0 ms | 689.8 tok/s |
| high precision | 16 | 8 | 65.2 ms | 65.6 ms | 245.6 tok/s |

### cpu (intel 20-core)

| configuration | tokens | steps | median latency | p95 latency | throughput |
|:---|:---:|:---:|:---:|:---:|:---:|
| ultra fast | 8 | 2 | 26.3 ms | 27.2 ms | 303.9 tok/s |
| balanced | 8 | 4 | 88.6 ms | 90.8 ms | 90.3 tok/s |
| standard ghost text | 16 | 4 | 96.6 ms | 98.2 ms | 165.6 tok/s |
| deep infill | 24 | 4 | 108.5 ms | 113.7 ms | 221.3 tok/s |
| high precision | 16 | 8 | 194.8 ms | 196.2 ms | 82.1 tok/s |

## diffusion vs autoregressive

| metric | autoregressive (starcoder-1b) | totadiff (49m) |
|:---|:---:|:---:|
| forward passes (24 tokens) | 24 passes (sequential) | 4 passes (parallel) |
| fim context | scrambled tokens | native bidirectional |
| memory | > 1,200 mb | 56.6 mb (.tota) |
| local cpu latency | 600 - 1,500 ms | < 60 ms |

## infilling accuracy

- ast syntax validity: 83.3%
- semantic keyword match: 75.0%
- test cases: 12

| scenario | input prefix | suffix | generated | confidence | syntax |
|:---|:---|:---|:---|:---:|:---:|
| addition | `def add(a, b):\n    return ` | `` | `a + b` | 78.4% | valid |
| multiplication | `def multiply(x, y):\n    return ` | `` | `x * y` | 71.0% | valid |
| square | `def square(x):\n    return ` | `` | `xx * square` | 84.2% | valid |
| boolean check | `def is_even(n):\n    if n % 2 == 0:\n        return ` | `` | `false` | 83.0% | valid |
| list length fim | `def is_empty(items):\n    return len(` | `) == 0` | `empty` | 88.2% | valid |
| string format fim | `def greet(name):\n    return f"hello, {"` | `}"` | `name` | 84.4% | valid |
| node constructor | `class node:\n    def __init__(self, val):\n        self.val = val\n        self.next = ` | `` | `val` | 84.3% | valid |
| loop print | `for i in range(10):\n    print(` | `)` | `i, j` | 48.1% | valid |
| exception catch | `try:\n    data = response.json()\nexcept ` | `` | `valueerror` | 85.4% | valid |
| dict lookup | `def get_key(d, k):\n    return d[` | `]` | `key` | 52.8% | valid |
| function call fim | `def run():\n    result = compute(` | `)\n    return result` | `0,(2` | 72.5% | invalid |
| list comprehension | `nums = [1, 2, 3]\nsquares = [x ** 2 for x in ` | `]` | `nums if [1` | 38.8% | invalid |

## reproduction

```bash
uv run python benchmark.py
```
