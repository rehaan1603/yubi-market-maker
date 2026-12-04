"""Benchmark harness: python -m mm.run [--seeds N] [--steps N]"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .agents import AdaptiveMM, FixedSpreadMM
from .simulator import REGIMES, run_episode


def sharpe(mtm: np.ndarray) -> float:
    d = np.diff(mtm)
    return float(d.mean() / d.std() * np.sqrt(len(d))) if d.std() > 0 else 0.0


def max_drawdown(mtm: np.ndarray) -> float:
    return float((np.maximum.accumulate(mtm) - mtm).max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--out", default="results/benchmark.json")
    a = ap.parse_args()

    agents = {"fixed_spread": FixedSpreadMM, "adaptive": AdaptiveMM}
    report = {}
    t0 = time.time()
    print(f"{'regime':<14}{'agent':<14}{'PnL mean':>10}{'PnL p5':>9}{'Sharpe':>8}{'MaxDD':>8}"
          f"{'maxInv':>8}{'fills':>7}{'spreadCap':>10}{'adverse':>9}")
    for rg in REGIMES:
        for name, cls in agents.items():
            rs = [run_episode(cls(), rg, a.steps, seed=1000 + s) for s in range(a.seeds)]
            pnl = np.array([r.pnl for r in rs])
            row = dict(
                pnl_mean=float(pnl.mean()), pnl_p5=float(np.percentile(pnl, 5)),
                pnl_std=float(pnl.std()),
                sharpe=float(np.mean([sharpe(r.mtm_pnl_path) for r in rs])),
                max_dd=float(np.mean([max_drawdown(r.mtm_pnl_path) for r in rs])),
                max_abs_inv=int(max(r.max_abs_inv for r in rs)),
                fills=float(np.mean([r.n_fills for r in rs])),
                spread_capture=float(np.mean([r.spread_capture for r in rs])),
                adverse_cost=float(np.mean([r.adverse_cost for r in rs])),
                breaches=int(sum(r.inventory_breaches for r in rs)),
            )
            report[f"{rg}/{name}"] = row
            print(f"{rg:<14}{name:<14}{row['pnl_mean']:>10.0f}{row['pnl_p5']:>9.0f}{row['sharpe']:>8.2f}"
                  f"{row['max_dd']:>8.0f}{row['max_abs_inv']:>8}{row['fills']:>7.0f}"
                  f"{row['spread_capture']:>10.0f}{row['adverse_cost']:>9.0f}")
    # throughput
    t1 = time.time()
    run_episode(AdaptiveMM(), "calm", 20000, seed=1)
    report["throughput_steps_per_s"] = 20000 / (time.time() - t1)
    print(f"\nthroughput: {report['throughput_steps_per_s']:.0f} steps/s; total {time.time()-t0:.1f}s")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
