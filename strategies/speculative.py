"""
Standard speculative decoding (Leviathan et al., 2023).

A small draft model generates K tokens cheaply, then the large target
model verifies them in a single batched forward pass.

Speedup comes from the fact that the target model's forward pass is
largely memory-bandwidth bound, so verifying K tokens costs barely
more than verifying 1.

Key parameters:
  draft_length (K)  : tokens drafted per round
  acceptance_rate   : probability each draft token is accepted by target
"""
from __future__ import annotations
import math
from .base import BaseDecodingStrategy, BenchmarkResult, TokenEvent


class StandardSpeculativeStrategy(BaseDecodingStrategy):
    """
    Standard speculative decoding.

    Per round:
      1. Draft model generates K tokens  →  K * T_draft ms
      2. Target model verifies all K+1   →  1 * T_target ms  (batched)
      3. Accept tokens up to first reject, then sample one bonus token.

    Expected tokens per round ≈ K * acceptance_rate + 1  (bonus token).
    Speedup vs AR ≈ (K*alpha + 1) / (1 + K * T_draft/T_target)
    """

    name = "Standard Speculative"

    def __init__(
        self,
        draft_length: int = 5,
        acceptance_rate: float = 0.80,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.draft_length = draft_length
        self.acceptance_rate = acceptance_rate

    def run(self, n_tokens: int = 200) -> BenchmarkResult:
        events: list[TokenEvent] = []
        rejection_positions: list[int] = []
        total_ms = 0.0
        generated = 0
        step = 0
        total_drafts = 0
        total_accepted = 0

        while generated < n_tokens:
            K = self.draft_length
            # 1. Draft phase
            draft_cost = sum(self._jitter(self.draft_latency_ms) for _ in range(K))
            # 2. Target verification (single batched pass — modestly more expensive)
            verify_cost = self._jitter(self.target_latency_ms * 1.1)
            round_cost = draft_cost + verify_cost

            # 3. Determine how many tokens are accepted
            accepted_this_round = 0
            for di in range(K):
                if self.rng.random() < self.acceptance_rate:
                    accepted_this_round += 1
                else:
                    rejection_positions.append(generated + di)
                    break

            # Always get +1 bonus token (resampled or from target)
            accepted_this_round += 1
            tokens_this_round = min(accepted_this_round, n_tokens - generated)

            per_token_cost = round_cost / max(accepted_this_round, 1)
            for i in range(tokens_this_round):
                tid, text = self._sample_token()
                is_accepted = i < accepted_this_round - 1  # last one is the bonus
                events.append(TokenEvent(
                    token_id=tid,
                    token_text=text,
                    step=step,
                    accepted=is_accepted,
                    draft_step=i,
                    latency_ms=per_token_cost,
                    strategy=self.name,
                ))
                step += 1

            total_ms += round_cost
            generated += tokens_this_round
            total_drafts += K
            total_accepted += accepted_this_round - 1  # exclude bonus

        tps = (n_tokens / total_ms) * 1000.0
        acc_rate = total_accepted / total_drafts if total_drafts > 0 else 0.0

        return BenchmarkResult(
            strategy_name=self.name,
            total_tokens=n_tokens,
            total_time_ms=total_ms,
            tokens_per_second=tps,
            acceptance_rate=acc_rate,
            mean_draft_length=float(self.draft_length),
            speedup_vs_ar=None,  # filled by benchmarker
            token_events=events,
            rejection_positions=rejection_positions,
        )
