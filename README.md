# Yubi Challenge – Problem 3: Adversarial Market-Making Agent

## Run (about 30 s)
```
make run        # 84 invariant tests, THEN the 4-regime benchmark (writes results/)
make docker     # same inside the pinned container
```
Without make (PowerShell): `pip install -r requirements.txt; $env:PYTHONPATH='src'; python -m pytest -q; python -m mm.run --seeds 20`
(bash: `PYTHONPATH=src python -m pytest -q && PYTHONPATH=src python -m mm.run --seeds 20`).
All dependencies (including transitive) are pinned in `requirements.txt`; Python 3.12.10.

Other commands: `make tune` (train/validation parameter experiment, never touches eval seeds),
`make compare` (before/after vs. the previously submitted commit `8d0ded6`).

## Architecture
```
simulator.run_episode ──► OrderBook (price-time priority, integer ticks, self-trade prevention)
   │  hidden fair value v (diffusion + jumps, regime switching)
   │  stale background MMs  ◄── picked off by informed flow (sees v)
   │  noise flow
   ├─ Obs (touch excl. own quotes, tape, own fills, inventory) ──► Agent.act() -> Quote
   └─ venue risk check: clips qty to inventory headroom, post-only, rounds away from touch
```
- `src/mm/orderbook.py` matching engine · `src/mm/simulator.py` market, flows, venue risk check
- `src/mm/agents.py` `AdaptiveMM` (submission), `FixedSpreadMM` and `SkewOnlyMM` (baselines)
- `src/mm/run.py` benchmark (methodology documented in its docstring)
- `scripts/tune.py`, `scripts/compare_before_after.py` experiments · `tests/test_all.py` invariants

Sign conventions: `Fill.side` = taker side; maker markout = `side * (px - later_mid)` (positive favourable);
`adverse_cost` and `spread_capture` are both reported as non-negative sums of per-fill edge vs. fair value.
