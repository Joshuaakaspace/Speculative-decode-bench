"""
speculative-decode-bench
========================
CLI entry point. Runs the full benchmark suite and generates
an interactive HTML report in ./report/index.html.

Usage:
    python main.py
    python main.py --n-tokens 500 --acceptance-rate 0.85 --draft-length 7
    python main.py --sweep-acceptance   # sweep alpha from 0.5 to 0.95
    python main.py --output-json results.json
"""
from __future__ import annotations
import argparse
import json
import os
import sys

from benchmarker import Benchmarker
from viz.report import generate_html_report


def parse_args():
    p = argparse.ArgumentParser(description="Speculative Decoding Benchmarker")
    p.add_argument("--n-tokens", type=int, default=300, help="Tokens to generate per run")
    p.add_argument("--target-latency-ms", type=float, default=50.0,
                   help="Simulated target model latency per forward pass (ms)")
    p.add_argument("--draft-latency-ms", type=float, default=5.0,
                   help="Simulated draft model latency per forward pass (ms)")
    p.add_argument("--draft-length", type=int, default=5,
                   help="Draft tokens per speculation round (K)")
    p.add_argument("--acceptance-rate", type=float, default=0.80,
                   help="Fraction of draft tokens accepted by target model")
    p.add_argument("--prediction-accuracy", type=float, default=0.70,
                   help="SSD: fraction of rounds where pre-speculation is correct")
    p.add_argument("--lookahead-branches", type=int, default=3,
                   help="SSD: number of parallel lookahead branches")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", type=str, default=None,
                   help="Save raw results to JSON file")
    p.add_argument("--output-html", type=str, default="report/index.html",
                   help="Output path for interactive HTML report")
    p.add_argument("--sweep-acceptance", action="store_true",
                   help="Sweep acceptance_rate from 0.5 to 0.95 and show speedup curves")
    return p.parse_args()


def run_sweep(args) -> list[dict]:
    """Sweep acceptance_rate and collect speedups for all strategies."""
    alphas = [round(0.50 + i * 0.05, 2) for i in range(10)]
    sweep_data = []
    print("\nRunning acceptance-rate sweep...")
    for alpha in alphas:
        bench = Benchmarker(
            n_tokens=args.n_tokens,
            target_latency_ms=args.target_latency_ms,
            draft_latency_ms=args.draft_latency_ms,
            draft_length=args.draft_length,
            acceptance_rate=alpha,
            prediction_accuracy=args.prediction_accuracy,
            lookahead_branches=args.lookahead_branches,
            seed=args.seed,
        )
        results = bench.run_all()
        row = {"acceptance_rate": alpha}
        for r in results:
            row[r.strategy_name] = round(r.speedup_vs_ar or 1.0, 3)
        sweep_data.append(row)
        print(f"  alpha={alpha:.2f}  AR=1.00x  "
              f"SD={row.get('Standard Speculative', 0):.2f}x  "
              f"SSD={row.get('Speculative-Speculative (SSD)', 0):.2f}x")
    return sweep_data


def main():
    args = parse_args()

    print("\nspeculative-decode-bench")
    print("=" * 65)
    print(f"Config: n_tokens={args.n_tokens} | "
          f"target={args.target_latency_ms}ms | "
          f"draft={args.draft_latency_ms}ms | "
          f"K={args.draft_length} | "
          f"alpha={args.acceptance_rate}")
    print()

    bench = Benchmarker(
        n_tokens=args.n_tokens,
        target_latency_ms=args.target_latency_ms,
        draft_latency_ms=args.draft_latency_ms,
        draft_length=args.draft_length,
        acceptance_rate=args.acceptance_rate,
        prediction_accuracy=args.prediction_accuracy,
        lookahead_branches=args.lookahead_branches,
        seed=args.seed,
    )

    results = bench.run_all()
    bench.print_summary(results)

    sweep_data = None
    if args.sweep_acceptance:
        sweep_data = run_sweep(args)

    # Save JSON
    if args.output_json:
        raw = json.loads(bench.to_json(results))
        if sweep_data:
            raw["sweep"] = sweep_data
        with open(args.output_json, "w") as f:
            json.dump(raw, f, indent=2)
        print(f"\nJSON results saved to: {args.output_json}")

    # Generate HTML report
    os.makedirs(os.path.dirname(args.output_html) or ".", exist_ok=True)
    html_path = generate_html_report(results, sweep_data, args.output_html, bench)
    print(f"Interactive report saved to: {html_path}")
    print("\nOpen report/index.html in your browser to explore results.")


if __name__ == "__main__":
    main()
