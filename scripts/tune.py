"""Reproducible hyper-parameter experiment (never touches the evaluation seeds).

    python scripts/tune.py [--samples 60] [--seed 0]

Protocol: random search on TRAIN seeds -> top-K re-scored on disjoint VALIDATION seeds ->
the validation winner is compared with the current defaults. A candidate is only reported
as "adopt" if it beats the defaults on validation by more than 1 standard error, in at
least 3 of the 4 regimes (so we do not optimise a single regime or noise).
Final evaluation happens separately via ``python -m mm.run`` on seeds 5000+.
"""
import argparse
import dataclasses
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mm.agents import AdaptiveMM, Params  # noqa: E402
from mm.simulator import REGIMES, run_episode  # noqa: E402

TRAIN = range(2000, 2008)
VALID = range(3000, 3012)
SPACE = dict(
    base_half=[0.5, 1.0, 1.5, 2.0], vol_mult=[0.8, 1.5, 2.5], tox_mult=[0.5, 1.0, 2.5, 4.0],
    skew=[0.05, 0.08, 0.15], flow_gain=[0.15, 0.3, 0.5], flow_decay=[0.8, 0.9, 0.95],
    jump_z=[3.0, 4.0, 5.0], pull_tox=[2.0, 3.0, 5.0], pull_cooldown=[4, 8, 15],
    markout_h=[3, 5, 8, 12], pull_widen=[1.5, 2.0, 3.0],
)


def per_regime(p, seeds, steps=3000):
    return {rg: np.array([run_episode(AdaptiveMM(p), rg, steps, seed=s).pnl for s in seeds])
            for rg in REGIMES}


def score(res):
    means = [v.mean() for v in res.values()]
    return float(np.mean(means) + 0.5 * min(means))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    default = Params()
    cands = [default] + [dataclasses.replace(default, **{k: rng.choice(v) for k, v in SPACE.items()})
                         for _ in range(a.samples)]
    train = sorted(((score(per_regime(p, TRAIN)), i) for i, p in enumerate(cands)), reverse=True)
    print("train score default:", round(next(s for s, i in train if i == 0)),
          "| best:", round(train[0][0]))
    top = [i for _, i in train[:5]]
    if 0 not in top:
        top.append(0)
    valid = {i: per_regime(cands[i], VALID) for i in top}
    best = max((i for i in top if i != 0), key=lambda i: score(valid[i]))
    for i in top:
        tag = "DEFAULT" if i == 0 else f"cand{i}"
        print(tag, "valid score", round(score(valid[i])),
              {rg: round(float(v.mean())) for rg, v in valid[i].items()})
    wins, margins = 0, []
    for rg in REGIMES:
        diff = valid[best][rg] - valid[0][rg]
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        margins.append((rg, round(float(diff.mean())), round(float(se))))
        wins += diff.mean() > se
    print("best candidate vs default (mean diff, s.e.):", margins)
    print("candidate params:", dataclasses.asdict(cands[best]))
    print("DECISION:", "adopt" if wins >= 3 else "KEEP DEFAULTS (no robust out-of-sample gain)")


if __name__ == "__main__":
    main()
