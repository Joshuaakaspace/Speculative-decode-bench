"""
Base class for all decoding strategies.
Each strategy simulates a decoding session and returns a BenchmarkResult.
"""
from __future__ import annotations
import time
import random
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TokenEvent:
    """Represents a single token generation event in the decoding trace."""
    token_id: int
    token_text: str
    step: int
    accepted: bool          # Was this token accepted (relevant for speculative methods)?
    draft_step: int         # Which draft position (0 = target model direct)
    latency_ms: float       # Wall-clock time for this token
    strategy: str


@dataclass
class BenchmarkResult:
    """Aggregated result from one benchmark run."""
    strategy_name: str
    total_tokens: int
    total_time_ms: float
    tokens_per_second: float
    acceptance_rate: Optional[float]      # None for autoregressive
    mean_draft_length: Optional[float]    # None for autoregressive
    speedup_vs_ar: Optional[float]        # Filled in after comparison
    token_events: List[TokenEvent] = field(default_factory=list)
    rejection_positions: List[int] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "strategy": self.strategy_name,
            "total_tokens": self.total_tokens,
            "total_time_ms": round(self.total_time_ms, 2),
            "tokens_per_second": round(self.tokens_per_second, 2),
            "acceptance_rate": round(self.acceptance_rate, 3) if self.acceptance_rate else None,
            "mean_draft_length": round(self.mean_draft_length, 2) if self.mean_draft_length else None,
            "speedup_vs_ar": round(self.speedup_vs_ar, 3) if self.speedup_vs_ar else None,
        }


class BaseDecodingStrategy:
    """
    Abstract base for decoding strategy simulators.

    In a real deployment this class wraps actual model inference calls.
    In simulation mode it uses configurable latency and acceptance
    distributions to produce realistic traces without GPU access.
    """

    name: str = "base"

    def __init__(
        self,
        target_latency_ms: float = 50.0,
        draft_latency_ms: float = 5.0,
        vocab_size: int = 32000,
        seed: int = 42,
    ):
        self.target_latency_ms = target_latency_ms
        self.draft_latency_ms = draft_latency_ms
        self.vocab_size = vocab_size
        self.rng = random.Random(seed)

    def _sample_token(self) -> tuple[int, str]:
        """Sample a fake token id and pseudo-text."""
        tid = self.rng.randint(0, self.vocab_size - 1)
        # Map to a plausible-looking sub-word token
        chars = "abcdefghijklmnopqrstuvwxyz "
        length = self.rng.randint(1, 6)
        text = "".join(self.rng.choices(chars, k=length))
        return tid, text

    def _jitter(self, base_ms: float, pct: float = 0.15) -> float:
        """Add ±pct% Gaussian-like jitter to simulate real latency variance."""
        deviation = base_ms * pct
        return max(0.1, base_ms + self.rng.gauss(0, deviation))

    def run(self, n_tokens: int = 200) -> BenchmarkResult:
        raise NotImplementedError
