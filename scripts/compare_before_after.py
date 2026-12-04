"""Before/after comparison against the previously submitted commit (8d0ded6).

    python scripts/compare_before_after.py [--seeds 20] [--base 5000]

Columns (all PnL, mean over the same fresh evaluation seeds):
  prev_reported : previous code in its OWN simulator (had the silent-fill accounting leak)
  prev_agent    : previous AdaptiveMM (inverted markout, trapping breaker) in the CORRECTED simulator
  fixed         : corrected AdaptiveMM in the corrected simulator
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
PREV = "8d0ded6"


def load_prev(tmp):
    """Load previous orderbook/simulator/agents as an isolated package ``prevmm``."""
    pkg = os.path.join(tmp, "prevmm")
    os.makedirs(pkg)
    for f in ("__init__", "orderbook", "simulator", "agents"):
        src = subprocess.run(["git", "show", f"{PREV}:src/mm/{f}.py"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout
        open(os.path.join(pkg, f + ".py"), "w").write(src)
    sys.path.insert(0, tmp)
    import prevmm.agents as pa
    import prevmm.simulator as ps
    return pa, ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--base", type=int, default=5000)
    a = ap.parse_args()
    from mm.agents import AdaptiveMM
    from mm.simulator import REGIMES, run_episode
    with tempfile.TemporaryDirectory() as tmp:
        pa, ps = load_prev(tmp)
        seeds = range(a.base, a.base + a.seeds)
        print(f"{'regime':<14}{'prev_reported':>14}{'prev_agent':>12}{'fixed':>8}")
        for rg in REGIMES:
            old = [ps.run_episode(pa.AdaptiveMM(), rg, 5000, seed=s) for s in seeds]
            mid = [run_episode(_Old(pa), rg, 5000, seed=s) for s in seeds]
            new = [run_episode(AdaptiveMM(), rg, 5000, seed=s) for s in seeds]
            print(f"{rg:<14}{np.mean([r.pnl for r in old]):>14.0f}{np.mean([r.pnl for r in mid]):>12.0f}"
                  f"{np.mean([r.pnl for r in new]):>8.0f}")


class _Old:
    """Adapter: previous agent driven by the corrected simulator's Obs/Quote types."""
    def __init__(self, pa):
        self.a = pa.AdaptiveMM()
    def reset(self):
        self.a.reset()
    def act(self, obs):
        from mm.simulator import Quote
        q = self.a.act(obs)
        return Quote(q.bid_px, q.bid_qty, q.ask_px, q.ask_qty)


if __name__ == "__main__":
    main()

