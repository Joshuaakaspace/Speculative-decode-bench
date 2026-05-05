"""Basic unit tests for all three decoding strategies."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from strategies.autoregressive import AutoregressiveStrategy
from strategies.speculative import StandardSpeculativeStrategy
from strategies.ssd import SpeculativeSpeculativeStrategy


N = 50  # small for test speed


def test_autoregressive_token_count():
    s = AutoregressiveStrategy(seed=1)
    r = s.run(n_tokens=N)
    assert r.total_tokens == N
    assert len(r.token_events) == N
    assert r.speedup_vs_ar == 1.0
    assert r.acceptance_rate is None


def test_autoregressive_tps_positive():
    s = AutoregressiveStrategy(seed=2)
    r = s.run(n_tokens=N)
    assert r.tokens_per_second > 0


def test_standard_speculative_token_count():
    s = StandardSpeculativeStrategy(draft_length=4, acceptance_rate=0.8, seed=3)
    r = s.run(n_tokens=N)
    assert r.total_tokens == N


def test_standard_speculative_acceptance_rate_in_range():
    s = StandardSpeculativeStrategy(draft_length=5, acceptance_rate=0.75, seed=4)
    r = s.run(n_tokens=200)
    assert 0.0 <= r.acceptance_rate <= 1.0


def test_ssd_token_count():
    s = SpeculativeSpeculativeStrategy(draft_length=5, acceptance_rate=0.8,
                                        prediction_accuracy=0.7, seed=5)
    r = s.run(n_tokens=N)
    assert r.total_tokens == N


def test_ssd_faster_than_ar():
    """SSD should be strictly faster than AR for typical params."""
    ar = AutoregressiveStrategy(seed=42)
    ssd = SpeculativeSpeculativeStrategy(seed=42)
    ar_r = ar.run(n_tokens=200)
    ssd_r = ssd.run(n_tokens=200)
    # SSD tps should exceed AR tps
    assert ssd_r.tokens_per_second > ar_r.tokens_per_second


def test_benchmarker_speedup_ordering():
    """SSD speedup >= Standard SD speedup >= 1.0 (AR) for typical params."""
    from benchmarker import Benchmarker
    bench = Benchmarker(n_tokens=200, seed=99)
    results = bench.run_all()
    speedups = [r.speedup_vs_ar for r in results]
    # AR == 1.0
    assert abs(speedups[0] - 1.0) < 1e-9
    # SD > AR
    assert speedups[1] > 1.0
    # SSD > SD
    assert speedups[2] > speedups[1]
