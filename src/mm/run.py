"""Benchmark harness: ``python -m mm.run [--seeds N] [--steps N] [--eval-seed-base B]``

Methodology
-----------
* Seeds: evaluation seeds are ``EVAL_BASE .. EVAL_BASE+N-1`` (default 5000..); parameter
  tuning (``scripts/tune.py``) uses disjoint TRAIN/VALIDATION seed ranges (2000.. / 3000..).
  Every seed is reported - nothing is dropped.
* PnL: mark-to-market ``cash + inventory * fair_value`` at the final step, using the
  simulator's latent fair value (quote currency = ticks x lots).
* Sharpe: ``mean(dPnL) / std(dPnL) * sqrt(n_steps)`` over per-step MTM increments of one
  episode (i.e. an episode t-statistic, NOT annualised), averaged across seeds.
* Max drawdown: largest peak-to-trough fall of the MTM path, with the starting PnL of 0
  included as the first peak; averaged across seeds.
* Spread capture / adverse cost: per-fill edge vs. fair value at fill time,
  ``side * (px - v) * qty`` (maker view). Favourable edge sums to ``spread_capture`` (>= 0);
  unfavourable edge sums to ``adverse_cost`` (reported as a positive cost).
  Net edge = spread_capture - adverse_cost.
* Max inventory: worst |inventory| over ALL seeds. Breaches: steps ending above the limit.
* Throughput: median of 3 timed 20,000-step adaptive episodes.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time

import numpy as np

from .agents import AdaptiveMM, FixedSpreadMM, SkewOnlyMM
from .simulator import REGIMES, run_episode

EVAL_BASE = 5000


def sharpe(mtm: np.ndarray) -> float:
    d = np.diff(mtm)
    sd = d.std()
    return float(d.mean() / sd * np.sqrt(len(d))) if sd > 0 else 0.0


def max_drawdown(mtm: np.ndarray) -> float:
    path = np.concatenate(([0.0], mtm))
    return float((np.maximum.accumulate(path) - path).max())


AGENTS = {"fixed_spread": FixedSpreadMM, "skew_only": SkewOnlyMM, "adaptive": AdaptiveMM}


def summarize(rs) -> dict:
    pnl = np.array([r.pnl for r in rs])
    return dict(
        n_seeds=len(rs),
        pnl_mean=float(pnl.mean()), pnl_p5=float(np.percentile(pnl, 5)), pnl_std=float(pnl.std(ddof=1)),
        pnl_min=float(pnl.min()), win_rate=float((pnl > 0).mean()),
        sharpe=float(np.mean([sharpe(r.mtm_pnl_path) for r in rs])),
        max_dd=float(np.mean([max_drawdown(r.mtm_pnl_path) for r in rs])),
        max_abs_inv=int(max(r.max_abs_inv for r in rs)),
        fills=float(np.mean([r.n_fills for r in rs])),
        spread_capture=float(np.mean([r.spread_capture for r in rs])),
        adverse_cost=float(np.mean([r.adverse_cost for r in rs])),
        edge_noise=float(np.mean([r.edge_noise for r in rs])),
        edge_informed=float(np.mean([r.edge_informed for r in rs])),
        breaches=int(sum(r.inventory_breaches for r in rs)),
    )


def run_benchmark(seeds: int, steps: int, base: int, agents=None) -> dict:
    agents = agents or AGENTS
    report = {}
    for rg in REGIMES:
        for name, cls in agents.items():
            rs = [run_episode(cls(), rg, steps, seed=base + s) for s in range(seeds)]
            report[f"{rg}/{name}"] = summarize(rs)
    return report


def throughput(steps: int = 20000) -> float:
    rates = []
    for i in range(3):
        t = time.perf_counter()
        run_episode(AdaptiveMM(), "calm", steps, seed=1 + i)
        rates.append(steps / (time.perf_counter() - t))
    return statistics.median(rates)


COLS = [("pnl_mean", "PnL mean", 9, ".0f"), ("pnl_p5", "PnL p5", 8, ".0f"), ("pnl_std", "PnL std", 8, ".0f"),
        ("sharpe", "Sharpe", 7, ".2f"), ("max_dd", "MaxDD", 7, ".0f"), ("fills", "fills", 6, ".0f"),
        ("spread_capture", "spreadCap", 10, ".0f"), ("adverse_cost", "advCost", 8, ".0f"),
        ("max_abs_inv", "maxInv", 7, "d"), ("breaches", "breach", 7, "d")]


def render(report: dict) -> str:
    lines = [f"{'regime':<14}{'agent':<14}" + "".join(f"{h:>{w}}" for _, h, w, _ in COLS)]
    for key, row in report.items():
        if "/" not in key:
            continue
        rg, name = key.split("/")
        lines.append(f"{rg:<14}{name:<14}" + "".join(f"{row[k]:>{w}{f}}" for k, _, w, f in COLS))
    return "\n".join(lines)


def to_markdown(report: dict, meta: dict) -> str:
    out = [f"# Benchmark results\n", "```json", json.dumps(meta, indent=2), "```\n",
           "| regime | agent | PnL mean | PnL p5 | PnL std | Sharpe | MaxDD | fills | spread capture | adverse cost | max inv | breaches |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, r in report.items():
        if "/" not in key:
            continue
        rg, name = key.split("/")
        out.append(f"| {rg} | {name} | {r['pnl_mean']:.0f} | {r['pnl_p5']:.0f} | {r['pnl_std']:.0f} | "
                   f"{r['sharpe']:.2f} | {r['max_dd']:.0f} | {r['fills']:.0f} | {r['spread_capture']:.0f} | "
                   f"{r['adverse_cost']:.0f} | {r['max_abs_inv']} | {r['breaches']} |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--eval-seed-base", type=int, default=EVAL_BASE)
    ap.add_argument("--out", default="results/benchmark.json")
    a = ap.parse_args()

    t0 = time.time()
    report = run_benchmark(a.seeds, a.steps, a.eval_seed_base)
    print(render(report))
    tp = throughput()
    meta = dict(seeds=f"{a.eval_seed_base}..{a.eval_seed_base + a.seeds - 1}", steps_per_episode=a.steps,
                throughput_steps_per_s=round(tp), python=platform.python_version(),
                numpy=np.__version__, platform=platform.platform(), max_inv=50)
    report["meta"] = meta
    print(f"\nthroughput (median of 3): {tp:.0f} steps/s | wall {time.time() - t0:.1f}s | {meta['seeds']=}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=2)
    with open(os.path.splitext(a.out)[0] + ".md", "w") as fh:
        fh.write(to_markdown(report, meta))


if __name__ == "__main__":
    main()
