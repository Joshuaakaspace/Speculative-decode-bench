"""
Speculative Speculative Decoding (SSD) — Saguaro.

Based on: "Speculative Speculative Decoding" (ICLR 2026)
https://openreview.net/forum?id=aL1Wnml9Ef

Key insight: In standard SD, the draft model sits idle while the target
model verifies. In SSD, the draft model predicts the *likely verification
outcome* during the verification pass and pre-generates speculations for
the most probable outcomes in parallel.

If the actual verification outcome matches one of the pre-computed
speculations, the next draft is already ready — eliminating drafting
latency entirely for that round.

This is modelled here as:
  - A 'prediction accuracy' param (how often the draft correctly
    predicts the verification result outcome).
  - When prediction is correct: next round draft cost = 0 (already cached).
  - When wrong: falls back to a short extra draft pass.

Reported speedup in the paper: up to 2x over standard SD,
up to 5x over autoregressive decoding.
"""
from __future__ import annotations
from .base import BaseDecodingStrategy, BenchmarkResult, TokenEvent


class SpeculativeSpeculativeStrategy(BaseDecodingStrategy):
    """
    Speculative Speculative Decoding (SSD).

    Per round:
      1. Verification + simultaneous pre-speculation run in parallel.
         Cost ≈ max(T_verify, T_pre_draft)  instead of T_verify + T_draft.
      2. If pre-speculation predicted the right outcome (prob = prediction_accuracy):
           Next draft is already done → additional draft latency = 0
      3. Otherwise:
           Short corrective draft pass needed (fraction of normal draft cost)

    The parallelism means SSD's critical path is dominated by the
    target model's verification, not the sequential sum of draft + verify.
    """

    name = "Speculative-Speculative (SSD)"

    def __init__(
        self,
        draft_length: int = 5,
        acceptance_rate: float = 0.80,
        prediction_accuracy: float = 0.70,
        lookahead_branches: int = 3,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.draft_length = draft_length
        self.acceptance_rate = acceptance_rate
        self.prediction_accuracy = prediction_accuracy
        self.lookahead_branches = lookahead_branches

    def run(self, n_tokens: int = 200) -> BenchmarkResult:
        events: list[TokenEvent] = []
        rejection_positions: list[int] = []
        total_ms = 0.0
        generated = 0
        step = 0
        total_drafts = 0
        total_accepted = 0

        # Cost model constants
        # Verification can overlap with pre-speculation of the top B branches.
        # Each branch costs (1/B) of normal draft cost due to batching.
        branch_draft_cost_factor = 1.0 / self.lookahead_branches

        while generated < n_tokens:
            K = self.draft_length
            # Phase 1: Target verification runs in parallel with pre-speculation
            verify_cost = self._jitter(self.target_latency_ms * 1.1)
            # Pre-speculation: generating B branches in parallel with verification
            pre_spec_cost = self._jitter(
                self.draft_latency_ms * K * branch_draft_cost_factor
            )
            # The critical path is the max (parallel execution)
            parallel_cost = max(verify_cost, pre_spec_cost)

            # Phase 2: Was the pre-speculation correct?
            if self.rng.random() < self.prediction_accuracy:
                # Cache hit — zero additional draft cost
                correction_cost = 0.0
            else:
                # Cache miss — short corrective pass (10-30% of normal draft)
                correction_cost = self._jitter(
                    self.draft_latency_ms * K * 0.20
                )

            round_cost = parallel_cost + correction_cost

            # Token acceptance (same model as standard SD for verification)
            accepted_this_round = 0
            for di in range(K):
                if self.rng.random() < self.acceptance_rate:
                    accepted_this_round += 1
                else:
                    rejection_positions.append(generated + di)
                    break
            accepted_this_round += 1  # bonus token
            tokens_this_round = min(accepted_this_round, n_tokens - generated)

            per_token_cost = round_cost / max(accepted_this_round, 1)
            for i in range(tokens_this_round):
                tid, text = self._sample_token()
                events.append(TokenEvent(
                    token_id=tid,
                    token_text=text,
                    step=step,
                    accepted=i < accepted_this_round - 1,
                    draft_step=i,
                    latency_ms=per_token_cost,
                    strategy=self.name,
                ))
                step += 1

            total_ms += round_cost
            generated += tokens_this_round
            total_drafts += K
            total_accepted += accepted_this_round - 1

        tps = (n_tokens / total_ms) * 1000.0
        acc_rate = total_accepted / total_drafts if total_drafts > 0 else 0.0

        return BenchmarkResult(
            strategy_name=self.name,
            total_tokens=n_tokens,
            total_time_ms=total_ms,
            tokens_per_second=tps,
            acceptance_rate=acc_rate,
            mean_draft_length=float(self.draft_length),
            speedup_vs_ar=None,
            token_events=events,
            rejection_positions=rejection_positions,
        )
