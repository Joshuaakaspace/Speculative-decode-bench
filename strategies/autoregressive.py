"""
Autoregressive decoding: one token per target-model forward pass.
This is the baseline strategy. Every token costs one full forward pass
of the large target model (T_target ms each).
"""
from __future__ import annotations
import time
from .base import BaseDecodingStrategy, BenchmarkResult, TokenEvent


class AutoregressiveStrategy(BaseDecodingStrategy):
    """
    Standard autoregressive (AR) decoding.

    Each token requires exactly one target-model forward pass.
    No speculation, no parallelism — pure sequential decoding.

    Complexity: O(n) target-model calls for n tokens.
    """

    name = "Autoregressive"

    def run(self, n_tokens: int = 200) -> BenchmarkResult:
        events: list[TokenEvent] = []
        total_ms = 0.0

        for step in range(n_tokens):
            latency = self._jitter(self.target_latency_ms)
            total_ms += latency
            tid, text = self._sample_token()
            events.append(TokenEvent(
                token_id=tid,
                token_text=text,
                step=step,
                accepted=True,
                draft_step=0,
                latency_ms=latency,
                strategy=self.name,
            ))

        tps = (n_tokens / total_ms) * 1000.0
        return BenchmarkResult(
            strategy_name=self.name,
            total_tokens=n_tokens,
            total_time_ms=total_ms,
            tokens_per_second=tps,
            acceptance_rate=None,
            mean_draft_length=None,
            speedup_vs_ar=1.0,
            token_events=events,
        )
