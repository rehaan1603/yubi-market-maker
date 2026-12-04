# Yubi Challenge – Problem 3: Adversarial Market-Making Agent

## Run (one command, ~15 s)
```
make run            # pytest invariants + 4-regime benchmark vs. baseline
make docker         # same, inside pinned container
```
No-make (Windows PowerShell): `pip install -r requirements.txt; $env:PYTHONPATH='src'` then `python -m pytest -q` and `python -m mm.run --seeds 10`.
Dependencies pinned in `requirements.txt` (numpy 2.5.3, pytest 9.1.1), Python 3.12.10.

## Architecture
```
simulator.run_episode ──► OrderBook (price-time priority, integer ticks, self-trade prevention)
   │  hidden fair value v (diffusion + jumps, regime switching)
   │  stale background MMs  ◄── picked off by informed flow (sees v)
   │  noise flow
   ├─ Obs (book touch excl. own quotes, tape, own fills, inventory)  ──►  Agent.act() -> Quote
   └─ venue risk check: clips qty so |inventory| <= max_inv, post-only (no accidental crossing)
```
- `src/mm/orderbook.py` – matching engine.
- `src/mm/simulator.py` – market, flow generators, venue-side risk check.
- `src/mm/agents.py` – `AdaptiveMM` (submission) and `FixedSpreadMM` (baseline).
- `src/mm/run.py` – benchmark (Sharpe, drawdown, spread capture vs. adverse-selection cost).
- `tests/test_all.py` – invariants (see SUBMISSION.md §5).

The agent plugs into any venue that supplies `Obs` and accepts `Quote`; it never reads latent value.

