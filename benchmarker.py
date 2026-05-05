"""
Core benchmarker: runs all strategies, computes relative speedups,
and returns structured results ready for reporting or visualization.
"""
from __future__ import annotations
import json
import time
from typing import List, Dict, Any
from strategies.base import BenchmarkResult
from strategies.autoregressive import AutoregressiveStrategy
from strategies.speculative import StandardSpeculativeStrategy
from strategies.ssd import SpeculativeSpeculativeStrategy


class Benchmarker:
    """
    Orchestrates benchmark runs across all three decoding strategies.

    Usage:
        bench = Benchmarker(n_tokens=300, target_latency_ms=50, draft_latency_ms=5)
        results = bench.run_all()
        bench.print_summary(results)
    """

    def __init__(
        self,
        n_tokens: int = 300,
        target_latency_ms: float = 50.0,
        draft_latency_ms: float = 5.0,
        draft_length: int = 5,
        acceptance_rate: float = 0.80,
        prediction_accuracy: float = 0.70,
        lookahead_branches: int = 3,
        seed: int = 42,
    ):
        self.n_tokens = n_tokens
        self.target_latency_ms = target_latency_ms
        self.draft_latency_ms = draft_latency_ms
        self.draft_length = draft_length
        self.acceptance_rate = acceptance_rate
        self.prediction_accuracy = prediction_accuracy
        self.lookahead_branches = lookahead_branches
        self.seed = seed

    def _make_strategies(self):
        common = dict(
            target_latency_ms=self.target_latency_ms,
            draft_latency_ms=self.draft_latency_ms,
            seed=self.seed,
        )
        return [
            AutoregressiveStrategy(**common),
            StandardSpeculativeStrategy(
                draft_length=self.draft_length,
                acceptance_rate=self.acceptance_rate,
                **common,
            ),
            SpeculativeSpeculativeStrategy(
                draft_length=self.draft_length,
                acceptance_rate=self.acceptance_rate,
                prediction_accuracy=self.prediction_accuracy,
                lookahead_branches=self.lookahead_branches,
                **common,
            ),
        ]

    def run_all(self) -> List[BenchmarkResult]:
        strategies = self._make_strategies()
        results: List[BenchmarkResult] = []
        ar_tps = None

        for strategy in strategies:
            print(f"  Running {strategy.name}...", end=" ", flush=True)
            t0 = time.perf_counter()
            result = strategy.run(n_tokens=self.n_tokens)
            elapsed = time.perf_counter() - t0
            print(f"done ({elapsed:.2f}s sim time)")

            if ar_tps is None:
                ar_tps = result.tokens_per_second
                result.speedup_vs_ar = 1.0
            else:
                result.speedup_vs_ar = result.tokens_per_second / ar_tps

            results.append(result)

        return results

    def to_json(self, results: List[BenchmarkResult]) -> str:
        data = {
            "config": {
                "n_tokens": self.n_tokens,
                "target_latency_ms": self.target_latency_ms,
                "draft_latency_ms": self.draft_latency_ms,
                "draft_length": self.draft_length,
                "acceptance_rate": self.acceptance_rate,
                "prediction_accuracy": self.prediction_accuracy,
                "lookahead_branches": self.lookahead_branches,
            },
            "results": [r.summary() for r in results],
            "token_traces": {
                r.strategy_name: [
                    {
                        "step": e.step,
                        "accepted": e.accepted,
                        "draft_step": e.draft_step,
                        "latency_ms": round(e.latency_ms, 3),
                    }
                    for e in r.token_events[:200]  # cap for JSON size
                ]
                for r in results
            },
        }
        return json.dumps(data, indent=2)

    def print_summary(self, results: List[BenchmarkResult]):
        print("\n" + "=" * 65)
        print(f"{'Strategy':<35} {'TPS':>7} {'Accept%':>8} {'Speedup':>8}")
        print("-" * 65)
        for r in results:
            acc = f"{r.acceptance_rate*100:.1f}%" if r.acceptance_rate else "  N/A"
            spd = f"{r.speedup_vs_ar:.2f}x" if r.speedup_vs_ar else "  N/A"
            print(f"{r.strategy_name:<35} {r.tokens_per_second:>7.1f} {acc:>8} {spd:>8}")
        print("=" * 65)
