"""
Example: Sweep acceptance rate from 0.5 to 0.95 and plot speedup curves.

Run from the project root:
    python examples/run_sweep.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from benchmarker import Benchmarker
from viz.report import generate_html_report

alphas = [round(0.50 + i * 0.05, 2) for i in range(10)]
sweep_data = []

for alpha in alphas:
    bench = Benchmarker(n_tokens=200, acceptance_rate=alpha, seed=0)
    results = bench.run_all()
    row = {"acceptance_rate": alpha}
    for r in results:
        row[r.strategy_name] = round(r.speedup_vs_ar or 1.0, 3)
    sweep_data.append(row)
    print(f"alpha={alpha:.2f}  "
          f"SD={row.get('Standard Speculative',1):.2f}x  "
          f"SSD={row.get('Speculative-Speculative (SSD)',1):.2f}x")

# Also run a default config for the main report
bench = Benchmarker(n_tokens=300, seed=42)
results = bench.run_all()
bench.print_summary(results)

os.makedirs("report", exist_ok=True)
generate_html_report(results, sweep_data, "report/sweep_report.html", bench)
print("\nReport saved to report/sweep_report.html")
