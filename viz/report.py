"""
HTML report generator — produces a self-contained interactive dashboard
using Chart.js (loaded from CDN). No server required; just open in browser.
"""
from __future__ import annotations
import json
import os
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from benchmarker import Benchmarker
    from strategies.base import BenchmarkResult

# Strategy color palette
COLORS = {
    "Autoregressive":               "#6366f1",  # indigo
    "Standard Speculative":         "#10b981",  # emerald
    "Speculative-Speculative (SSD)":"#f59e0b",  # amber
}

DEFAULT_COLOR = "#94a3b8"


def _color(name: str) -> str:
    for key, col in COLORS.items():
        if key in name:
            return col
    return DEFAULT_COLOR


def generate_html_report(
    results: "List[BenchmarkResult]",
    sweep_data: Optional[list],
    output_path: str,
    bench: "Benchmarker",
) -> str:
    """Build the full HTML page and write it to output_path."""

    # --- Prepare chart data ---
    strategy_names = [r.strategy_name for r in results]
    tps_values     = [round(r.tokens_per_second, 2) for r in results]
    speedup_values = [round(r.speedup_vs_ar or 1.0, 3) for r in results]
    accept_values  = [round(r.acceptance_rate * 100, 1) if r.acceptance_rate else 0 for r in results]
    colors         = [_color(n) for n in strategy_names]

    # Latency-per-token distribution (per strategy, first 200 events)
    latency_distributions = {}
    for r in results:
        latency_distributions[r.strategy_name] = [
            round(e.latency_ms, 2) for e in r.token_events[:200]
        ]

    # Cumulative tokens over time
    cumulative_traces = {}
    for r in results:
        cumulative = []
        total = 0.0
        for e in r.token_events[:200]:
            total += e.latency_ms
            cumulative.append(round(total, 1))
        cumulative_traces[r.strategy_name] = cumulative

    # Sweep data
    sweep_js = "null"
    if sweep_data:
        sweep_js = json.dumps(sweep_data)

    summary_rows = ""
    for r in results:
        s = r.summary()
        acc_str = f"{s['acceptance_rate']*100:.1f}%" if s['acceptance_rate'] else "N/A"
        spd_str = f"{s['speedup_vs_ar']:.2f}x" if s['speedup_vs_ar'] else "N/A"
        summary_rows += f"""
        <tr>
          <td style="color:{_color(r.strategy_name)};font-weight:600">{r.strategy_name}</td>
          <td>{s['tokens_per_second']:.1f}</td>
          <td>{s['total_time_ms']:.0f} ms</td>
          <td>{acc_str}</td>
          <td>{spd_str}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>speculative-decode-bench — Results</title>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0f172a;
      color: #e2e8f0;
      min-height: 100vh;
      padding: 2rem;
    }}
    h1 {{ font-size: 1.8rem; font-weight: 700; color: #f8fafc; margin-bottom: 0.25rem; }}
    .subtitle {{ color: #94a3b8; font-size: 0.9rem; margin-bottom: 2rem; }}
    .subtitle a {{ color: #60a5fa; text-decoration: none; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-bottom: 1.5rem; }}
    .grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 1.5rem; margin-bottom: 1.5rem; }}
    .card {{
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 12px;
      padding: 1.25rem 1.5rem;
    }}
    .card h2 {{ font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.08em;
                color: #94a3b8; margin-bottom: 1rem; }}
    canvas {{ max-height: 260px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th {{ color: #94a3b8; font-size: 0.75rem; text-transform: uppercase;
          letter-spacing: 0.06em; padding: 0.5rem 0.75rem; border-bottom: 1px solid #334155; text-align: left; }}
    td {{ padding: 0.6rem 0.75rem; border-bottom: 1px solid #1e293b; }}
    .badge {{
      display: inline-block; padding: 0.2rem 0.65rem; border-radius: 999px;
      font-size: 0.78rem; font-weight: 600; background: #f59e0b22; color: #f59e0b;
    }}
    .config-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; }}
    .config-item {{ background: #0f172a; border-radius: 8px; padding: 0.75rem 1rem; }}
    .config-item .label {{ color: #64748b; font-size: 0.75rem; margin-bottom: 0.25rem; }}
    .config-item .value {{ color: #f1f5f9; font-size: 1.1rem; font-weight: 600; }}
    .full {{ grid-column: 1 / -1; }}
    #sweep-section {{ display: none; }}
    .highlight {{ background: #f59e0b15; border-color: #f59e0b44; }}
  </style>
</head>
<body>
  <h1>speculative-decode-bench</h1>
  <p class="subtitle">
    Benchmarking autoregressive vs speculative vs
    <a href="https://openreview.net/forum?id=aL1Wnml9Ef" target="_blank">
      Speculative-Speculative Decoding (ICLR 2026)
    </a>
  </p>

  <!-- Config strip -->
  <div class="card" style="margin-bottom:1.5rem">
    <h2>Run Configuration</h2>
    <div class="config-grid">
      <div class="config-item"><div class="label">Tokens Generated</div><div class="value">{bench.n_tokens}</div></div>
      <div class="config-item"><div class="label">Target Latency</div><div class="value">{bench.target_latency_ms} ms</div></div>
      <div class="config-item"><div class="label">Draft Latency</div><div class="value">{bench.draft_latency_ms} ms</div></div>
      <div class="config-item"><div class="label">Draft Length (K)</div><div class="value">{bench.draft_length}</div></div>
      <div class="config-item"><div class="label">Acceptance Rate</div><div class="value">{bench.acceptance_rate}</div></div>
      <div class="config-item"><div class="label">SSD Prediction Acc.</div><div class="value">{bench.prediction_accuracy}</div></div>
      <div class="config-item"><div class="label">SSD Branches</div><div class="value">{bench.lookahead_branches}</div></div>
      <div class="config-item"><div class="label">Seed</div><div class="value">{bench.seed}</div></div>
    </div>
  </div>

  <!-- Summary table -->
  <div class="card" style="margin-bottom:1.5rem">
    <h2>Summary</h2>
    <table>
      <thead><tr>
        <th>Strategy</th><th>Tokens/sec</th><th>Total Time</th>
        <th>Accept Rate</th><th>Speedup vs AR</th>
      </tr></thead>
      <tbody>{summary_rows}</tbody>
    </table>
  </div>

  <!-- Charts row 1 -->
  <div class="grid">
    <div class="card">
      <h2>Tokens per Second</h2>
      <canvas id="tpsChart"></canvas>
    </div>
    <div class="card">
      <h2>Speedup vs Autoregressive</h2>
      <canvas id="speedupChart"></canvas>
    </div>
  </div>

  <!-- Charts row 2 -->
  <div class="grid">
    <div class="card">
      <h2>Cumulative Time to Generate First N Tokens</h2>
      <canvas id="cumulativeChart"></canvas>
    </div>
    <div class="card">
      <h2>Per-Token Latency Distribution</h2>
      <canvas id="latencyChart"></canvas>
    </div>
  </div>

  <!-- Sweep section (shown only if sweep data exists) -->
  <div id="sweep-section">
    <div class="card full" style="margin-bottom:1.5rem">
      <h2>Speedup vs Acceptance Rate (Sweep)</h2>
      <canvas id="sweepChart" style="max-height:300px"></canvas>
    </div>
  </div>

  <!-- How it works -->
  <div class="card">
    <h2>How Each Strategy Works</h2>
    <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:1rem;margin-top:0.5rem">
      <div>
        <div style="color:#6366f1;font-weight:700;margin-bottom:0.5rem">Autoregressive</div>
        <div style="color:#94a3b8;font-size:0.85rem;line-height:1.6">
          One token per target-model forward pass. Simple, sequential.
          No speculation overhead. Serves as the 1x baseline.
        </div>
      </div>
      <div>
        <div style="color:#10b981;font-weight:700;margin-bottom:0.5rem">Standard Speculative</div>
        <div style="color:#94a3b8;font-size:0.85rem;line-height:1.6">
          Draft model proposes K tokens cheaply. Target verifies all K in a
          single batched pass. Accepted tokens are free. Rejected tokens restart.
          Speedup depends on acceptance rate and latency ratio.
        </div>
      </div>
      <div>
        <div style="color:#f59e0b;font-weight:700;margin-bottom:0.5rem">Speculative-Speculative (SSD)</div>
        <div style="color:#94a3b8;font-size:0.85rem;line-height:1.6">
          While target verifies, draft model simultaneously pre-speculates
          likely verification outcomes in parallel (B branches). On a cache hit
          the next draft is already done — eliminating drafting latency.
          Reported 2x over SD, 5x over AR (ICLR 2026).
        </div>
      </div>
    </div>
  </div>

<script>
const names   = {json.dumps(strategy_names)};
const tps     = {json.dumps(tps_values)};
const speedup = {json.dumps(speedup_values)};
const accept  = {json.dumps(accept_values)};
const colors  = {json.dumps(colors)};
const latDist = {json.dumps(latency_distributions)};
const cumul   = {json.dumps(cumulative_traces)};
const sweep   = {sweep_js};

// Chart defaults
Chart.defaults.color = '#94a3b8';
Chart.defaults.borderColor = '#334155';

// TPS bar chart
new Chart(document.getElementById('tpsChart'), {{
  type: 'bar',
  data: {{
    labels: names,
    datasets: [{{ label: 'Tokens/sec', data: tps, backgroundColor: colors.map(c => c + 'bb'), borderColor: colors, borderWidth: 2, borderRadius: 6 }}]
  }},
  options: {{ plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ beginAtZero: true }} }} }}
}});

// Speedup bar
new Chart(document.getElementById('speedupChart'), {{
  type: 'bar',
  data: {{
    labels: names,
    datasets: [{{ label: 'Speedup', data: speedup, backgroundColor: colors.map(c => c + 'bb'), borderColor: colors, borderWidth: 2, borderRadius: 6 }}]
  }},
  options: {{
    plugins: {{ legend: {{ display: false }} }},
    scales: {{ y: {{ beginAtZero: true, title: {{ display: true, text: 'x faster than AR' }} }} }}
  }}
}});

// Cumulative time line chart
const cumulDatasets = names.map((n, i) => ({{
  label: n, data: cumul[n], borderColor: colors[i], backgroundColor: 'transparent',
  tension: 0.2, pointRadius: 0, borderWidth: 2
}}));
new Chart(document.getElementById('cumulativeChart'), {{
  type: 'line',
  data: {{ labels: Array.from({{length: Math.max(...names.map(n => (cumul[n]||[]).length))}}, (_, i) => i), datasets: cumulDatasets }},
  options: {{
    plugins: {{ legend: {{ position: 'bottom', labels: {{ boxWidth: 12 }} }} }},
    scales: {{
      x: {{ title: {{ display: true, text: 'Token index' }} }},
      y: {{ title: {{ display: true, text: 'Elapsed time (ms)' }} }}
    }}
  }}
}});

// Per-token latency as scatter/line
const latDatasets = names.map((n, i) => ({{
  label: n, data: (latDist[n]||[]).map((v,j) => ({{x:j,y:v}})),
  borderColor: colors[i], backgroundColor: 'transparent',
  tension: 0.1, pointRadius: 0, borderWidth: 1.5, showLine: true
}}));
new Chart(document.getElementById('latencyChart'), {{
  type: 'scatter',
  data: {{ datasets: latDatasets }},
  options: {{
    plugins: {{ legend: {{ position: 'bottom', labels: {{ boxWidth: 12 }} }} }},
    scales: {{
      x: {{ title: {{ display: true, text: 'Token index' }} }},
      y: {{ title: {{ display: true, text: 'Latency (ms)' }} }}
    }}
  }}
}});

// Sweep chart
if (sweep) {{
  document.getElementById('sweep-section').style.display = 'block';
  const alphas = sweep.map(r => r.acceptance_rate);
  const sweepStrategies = names.filter(n => n !== 'Autoregressive');
  const sweepDatasets = sweepStrategies.map((n, i) => ({{
    label: n,
    data: sweep.map(r => r[n] || 1.0),
    borderColor: colors[names.indexOf(n)],
    backgroundColor: 'transparent',
    tension: 0.3, borderWidth: 2, pointRadius: 3
  }}));
  new Chart(document.getElementById('sweepChart'), {{
    type: 'line',
    data: {{ labels: alphas, datasets: sweepDatasets }},
    options: {{
      plugins: {{ legend: {{ position: 'bottom' }} }},
      scales: {{
        x: {{ title: {{ display: true, text: 'Acceptance Rate (alpha)' }} }},
        y: {{ title: {{ display: true, text: 'Speedup vs AR' }}, beginAtZero: false }}
      }}
    }}
  }});
}}
</script>
</body>
</html>"""

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    return output_path
