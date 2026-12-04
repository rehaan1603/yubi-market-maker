# Problem 3 – Adversarial Market-Making Agent

Candidate Name: Rehaan Siddiq Shaik
Institution & Roll Identifier: VIT-AP University | 23BCE8750
GitHub Repository Link: https://github.com/rehaan1603/yubi-market-maker
Target Commit Hash: 8028823b8f6d502c1204accd84cd517d9a1af5b9 (code-identical; the following commit only records this hash)

## 1. Problem Definition
Quote two-sided markets profitably while some counterparties know the true value (toxic flow) and the fair value jumps. Naive spread capture is erased by adverse selection, so the agent must price it, skew for inventory, and obey hard risk limits against unseen opponents.

## 2. Solution Approach with Use Case
1. Each step the agent sees the touch (excluding its own orders), the public tape and its own fills.
2. It estimates fair value, volatility and toxicity (realised adverse markout of its own fills).
3. It quotes `reservation ± half-spread`, sizes down near the inventory limit.
4. On extreme toxicity the circuit breaker stops adding risk but keeps a wide reducing-side quote.

Trade-offs: heuristic EWMA control instead of RL (deterministic, debuggable, less simulator-overfit); wider quotes cut toxic losses but lower fill rate.

## 3. User Interface
CLI table and `results/benchmark.{json,md}`.

## 4. System Architecture & Technical Approach
Model: `v_t = v_{t-1} + N(0,σ²) + jump`; informed traders hit the touch when `v` is beyond it by ε; background quotes lag `v` by 8 steps.
Sign convention: `Fill.side` is the taker side; maker markout = `side·(px − mid_later)`, positive favourable. Toxicity τ = EWMA of `max(0, −markout)` measured `markout_h=5` steps after each fill.
Quote: `r = fair + κ·flow − γ·q`; `half = h₀ + a·σ̂ + b·τ + c·|imbalance|`. Jump z-score >5 raises τ. Heap book (price-time priority, lazy cancel), integer ticks. ~53–56k steps/s (Docker and native, median of 3).
Edge accounting: per fill `side·(px−v)·qty`; favourable → `spread_capture`, unfavourable → `adverse_cost` (positive).

## 5. Invariants, Concurrency & Edge Conditions
84 tests: price-time priority; per-order quantity conservation (rested = filled + cancelled + resting) under fuzz; no overfill; no crossed book; cancelled orders never fill; no self-fill; `|inventory| ≤ limit` for three agents in all regimes, including hostile agents (huge, negative, float, inverted quotes); inventory and PnL reconcile exactly with the fill log; markout sign tests; breaker keeps reducing quotes; deterministic replay.

## 6. Empirical Benchmarks
Fresh seeds 5000–5019 (tuning used 2000–2007/3000–3011), 5,000 steps, `max_inv=50`, all 20 seeds reported.

| Regime | Agent | PnL mean | p5 | std | Sharpe | MaxDD | Max inv |
|---|---|---|---|---|---|---|---|
| calm | fixed | -87 | -943 | 707 | -0.17 | 755 | 50 |
| calm | skew-only | -76 | -469 | 243 | -0.19 | 380 | 17 |
| calm | adaptive | 147 | -110 | 176 | 0.95 | 164 | 17 |
| volatile | fixed | -2769 | -5136 | 1816 | -1.05 | 4244 | 50 |
| volatile | skew-only | -1794 | -3138 | 742 | -2.39 | 2001 | 17 |
| volatile | adaptive | 389 | -14 | 317 | 0.75 | 470 | 22 |
| toxic | fixed | -3286 | -6068 | 1674 | -1.71 | 3913 | 50 |
| toxic | skew-only | -1770 | -2437 | 390 | -3.07 | 1859 | 17 |
| toxic | adaptive | 346 | -384 | 609 | 0.66 | 463 | 32 |
| switch | fixed | -1556 | -3227 | 1624 | -0.90 | 2408 | 50 |
| switch | skew-only | -1038 | -1596 | 415 | -1.93 | 1194 | 17 |
| switch | adaptive | 344 | -165 | 327 | 0.79 | 366 | 26 |

Sharpe = episode t-statistic of per-step PnL (not annualised). Standard error of a 20-seed mean is std/4.5, so small differences are noise. A parameter search after the fixes found no robust out-of-sample gain, so defaults were kept.

## 7. Trade-Off Analysis & Scalability Limits
Tuned on one synthetic single-asset simulator; real markets need recalibration. Quote sizes shrink on both sides near limits (slows risk reduction). Toxicity is measured against a stale book mid, so it under-detects fast moves. At 10× scale the Python step loop is the bottleneck: move matching to Rust/C++, event-driven, sharded per instrument.

## 8. AI Assistance Audit Log
Tool: Antigravity assistant (Claude). Flaws found in its earlier output during audit:
1. Inverted markout: `max(0, side·(px−mid))` raised toxicity on favourable fills (my comment had the sign backwards).
2. Adverse accounting booked signed informed edge as "adverse" (negative = loss, confusing).
3. Silent-fill leak: refreshed background quotes crossed stale agent quotes and filled them with no inventory/cash update (about 1,600 lots over 10 volatile episodes); all earlier PnL was affected. Found via a hostile-agent test.
4. Breaker returned an empty quote, trapping inventory; markout due time was off by one step.
Earlier benchmarks and the previous tuning (done under bug 1) are superseded. Hyper-parameters were not retuned after the fixes.

