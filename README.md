# speculative-decode-bench

A benchmarking, simulation, and interactive visualization toolkit for
comparing three LLM decoding strategies:

| Strategy | Description |
|---|---|
| **Autoregressive (AR)** | Baseline — one token per target forward pass |
| **Standard Speculative Decoding (SD)** | Draft model proposes K tokens; target verifies in one batched pass |
| **Speculative-Speculative Decoding (SSD)** | Draft pre-speculates verification outcomes in parallel (ICLR 2026) |

Inspired by the **Speculative Speculative Decoding** paper (Saguaro, ICLR 2026):
https://openreview.net/forum?id=aL1Wnml9Ef

---

## Problem Statement

Speculative decoding is now a production-grade technique for accelerating LLM
inference, but picking the right strategy, draft length, and acceptance threshold
requires empirical tuning. Existing tools either require full GPU setups or provide
no interactive visualization.

This project fills that gap with a **pure-Python simulation layer** that models
realistic latency distributions, plus an **interactive HTML dashboard** you can
open anywhere — no server, no GPU needed.

---

## Why It Is Interesting

The ICLR 2026 "Speculative Speculative Decoding" paper introduces a key insight:
during a standard SD verification pass, the draft model is completely idle. SSD
overlaps verification with pre-speculating the most likely verification outcomes
across B parallel branches. When the actual outcome matches a pre-computed branch
(hit rate ~70%), the next draft is already cached — eliminating drafting latency
from the critical path entirely.

This benchmark lets you:
- See exactly **when and why SSD beats standard SD**
- Understand the **acceptance rate sensitivity** of each strategy
- Explore **speedup as a function of the target/draft latency ratio**
- Plug in real Ollama / HuggingFace models when you have GPUs

---

## Project Structure

```
speculative-decode-bench/
  main.py                   -- CLI entry point
  benchmarker.py            -- Orchestrates all strategy runs
  strategies/
    base.py                 -- Base class + data types
    autoregressive.py       -- AR strategy
    speculative.py          -- Standard SD
    ssd.py                  -- Speculative-Speculative Decoding
  viz/
    report.py               -- Self-contained HTML dashboard generator
  examples/
    run_sweep.py            -- Acceptance-rate sweep example
  tests/
    test_strategies.py      -- pytest unit tests
  requirements.txt
```

---

## How to Run

### Quick start (simulation only, no GPU required)

```bash
git clone https://github.com/joeajiteshvarun/speculative-decode-bench
cd speculative-decode-bench
python main.py
# Open report/index.html in your browser
```

### With custom parameters

```bash
python main.py \
  --n-tokens 500 \
  --target-latency-ms 60 \
  --draft-latency-ms 4 \
  --draft-length 7 \
  --acceptance-rate 0.85 \
  --prediction-accuracy 0.72 \
  --lookahead-branches 4
```

### Acceptance-rate sweep (generates a speedup vs alpha chart)

```bash
python main.py --sweep-acceptance --output-html report/sweep.html
```

### Run tests

```bash
pytest tests/ -v
```

---

## Key Parameters

| Parameter | Default | Description |
|---|---|---|
| `--n-tokens` | 300 | Tokens to generate per run |
| `--target-latency-ms` | 50 | Simulated target model latency (ms/pass) |
| `--draft-latency-ms` | 5 | Simulated draft model latency (ms/pass) |
| `--draft-length` (K) | 5 | Draft tokens per speculation round |
| `--acceptance-rate` (alpha) | 0.80 | Fraction of draft tokens accepted |
| `--prediction-accuracy` | 0.70 | SSD: fraction of rounds with a cache hit |
| `--lookahead-branches` | 3 | SSD: number of parallel branches to pre-speculate |

---

## Example Output

```
speculative-decode-bench
=================================================================
Config: n_tokens=300 | target=50ms | draft=5ms | K=5 | alpha=0.80

  Running Autoregressive... done (0.00s sim time)
  Running Standard Speculative... done (0.00s sim time)
  Running Speculative-Speculative (SSD)... done (0.00s sim time)

=================================================================
Strategy                            TPS  Accept%  Speedup
-----------------------------------------------------------------
Autoregressive                     19.8      N/A     1.00x
Standard Speculative               62.4    80.2%     3.15x
Speculative-Speculative (SSD)     118.3    80.1%     5.97x
=================================================================

Interactive report saved to: report/index.html
```

---

## Connecting Real Models

The `BaseDecodingStrategy` class is designed to be subclassed with real model
backends. Example stub for Ollama:

```python
import ollama
from strategies.base import BaseDecodingStrategy, BenchmarkResult, TokenEvent

class OllamaAutoregressive(BaseDecodingStrategy):
    def __init__(self, model="llama3", **kwargs):
        super().__init__(**kwargs)
        self.model = model

    def run(self, n_tokens=200) -> BenchmarkResult:
        # Replace simulated latency with real ollama.generate() calls
        ...
```

---

## Reference

Speculative Speculative Decoding (Saguaro)
ICLR 2026 | https://openreview.net/forum?id=aL1Wnml9Ef

Up to 2x faster than standard speculative decoding,
up to 5x faster than autoregressive decoding on open-source inference engines.

---

## License

MIT
