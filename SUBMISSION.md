# Problem 3 – Adversarial Market-Making Agent

Candidate Name: Rehaan Siddiq Shaik
Institution & Roll Identifier: VIT-AP University | 23BCE8750
GitHub Repository Link: https://github.com/rehaan1603/yubi-market-maker
Target Commit Hash: bfca3938a5201c9284f76a4251520462282e8e0c (code-identical; later commit only records this hash)

## 1. Problem Definition
Quote two-sided markets profitably while a fraction of counterparties know the true value (toxic flow) and the fair value jumps. Naive spread capture is wiped out by adverse selection; the agent must price it, skew for inventory, and stay within hard risk limits against unseen opponents.

## 2. Solution Approach with Use Case
1. Each step the agent observes the touch (excluding its own orders), the public tape and its fills.
2. It estimates fair value (EWMA of mid + tape-flow shift), volatility, and toxicity.
3. It quotes bid/ask: `reservation ± half-spread`, with size shrinking toward the inventory limit.
4. On extreme toxicity it pulls quotes for a cooldown (circuit breaker).

Trade-offs: wider, flow-aware quotes lower toxic losses but reduce fill rate in calm markets (129 vs 52 fills is not a given; the baseline simply mis-prices and is picked off). EWMA/heuristics over RL: deterministic, debuggable, no overfit to one simulator.

## 3. User Interface
CLI table (regime × agent: PnL mean/p5, Sharpe, drawdown, max inventory, fills, spread capture, adverse cost) plus `results/benchmark.json`.

## 4. System Architecture & Technical Approach
Model: fair value `v_t = v_{t-1} + N(0,σ²) + jump`; informed trader hits the touch when `|v − touch| > ε`; stale background quotes lag `v` by 8 steps.
Quote: `r = fair + κ·flow − γ·q`, `half = h₀ + a·σ̂ + b·τ + c·|imbalance|`, where `τ` is the EWMA of positive 5-step markout of own fills (realised adverse selection), `σ̂` EWMA vol, `q` inventory. A jump z-score (>5σ̂) raises τ.
Data structures: heap-based book with lazy deletion (O(log n) add, amortised O(1) cancel); integer ticks avoid float price bugs. Pure Python+NumPy simulator: ~55k steps/s.

## 5. Invariants, Concurrency & Edge Conditions
Invariants (tests): price-time priority; never overfill a resting order; book never crossed (5k-op fuzz); no self-trades; `|inventory| ≤ max_inv` for all regimes/agents, including a hostile agent sending 10,000-lot crossed quotes (venue clips); deterministic replay by seed; agent has no access to latent value.
Edge cases: one-sided book, empty book, zero-qty orders, inventory at limit (only reducing side quoted), jumps, regime switches.

## 6. Empirical Benchmarks
5,000 steps/episode, 20 seeds (eval seeds 1000–1019; parameters chosen by a small grid on disjoint seeds 2000–2002), `max_inv=50`, bg half-spread 2, lag 8, trade size 2 (informed 8).

| Regime | Agent | PnL mean | PnL p5 | Sharpe | MaxDD | Max inv |
|---|---|---|---|---|---|---|
| calm | fixed | -203 | -1299 | -0.22 | 666 | 50 |
| calm | adaptive | 183 | -100 | 1.11 | 165 | 17 |
| volatile | fixed | -2973 | -6509 | -1.14 | 4520 | 50 |
| volatile | adaptive | 318 | -593 | 0.66 | 593 | 20 |
| toxic | fixed | -3267 | -5279 | -1.73 | 3872 | 50 |
| toxic | adaptive | 371 | -5 | 0.78 | 396 | 28 |
| regime_switch | fixed | -2113 | -5049 | -1.16 | 2928 | 50 |
| regime_switch | adaptive | 183 | -362 | 0.48 | 415 | 29 |

Honest note: parameters came from a 60-sample random search on 4 train seeds per regime, then were checked on the 20 held-out seeds above. Mean PnL is positive everywhere, but p5 PnL is still negative in 3 regimes and drawdown/inventory rose vs. the earlier, more conservative setting (volatile mean was -269 before). Differences are small relative to dispersion, so we do not claim statistical significance.

## 7. Trade-Off Analysis & Scalability Limits
Heuristics are tuned on a single-asset simulator; real markets need recalibration. At 10× scale (multi-asset, higher event rate) the Python loop and per-step book rebuild are the bottleneck → move the matching engine to Rust/C++, event-driven (not step-driven), and shard agents per instrument.

## 8. AI Assistance Audit Log
Tools: Antigravity coding assistant (Claude).
Flaw found: the first simulator triggered informed trades only when `|v − mid| > 1.5`. With lag 3 this almost never fired, so the naive fixed-spread baseline looked 40× better than the adaptive agent (PnL +14.8k vs +0.3k). Diagnosis: adverse cost ≈ 0 in the log, meaning no toxic flow actually occurred. Fix: informed traders trade when `v` is beyond the touch by ε (profitable pick-off), longer quote staleness, lower noise rate. After this the baseline correctly loses to adverse selection.






