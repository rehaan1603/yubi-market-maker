"""Event-driven market simulator with hidden fair value, stale background liquidity,
noise flow and informed (toxic) flow with regime switching and jumps.

The agent NEVER observes the latent fair value; it sees only the book, the public
tape and its own fills. Informed traders do see it, so they pick off stale quotes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol

import numpy as np

from .orderbook import BUY, SELL, Fill, OrderBook

AGENT = "agent"


@dataclass
class Regime:
    name: str
    sigma: float          # fair value vol (ticks / step)
    jump_prob: float      # per-step jump probability
    jump_size: float      # jump std (ticks)
    informed_prob: float  # P(informed arrival) per step
    noise_rate: float     # expected noise orders per step
    informed_edge: float = 0.3  # min profit (ticks) vs touch before informed trades


REGIMES: Dict[str, Regime] = {
    "calm": Regime("calm", 0.6, 0.0, 0.0, 0.05, 0.3),
    "volatile": Regime("volatile", 1.2, 0.002, 8.0, 0.15, 0.35),
    "toxic": Regime("toxic", 0.8, 0.003, 6.0, 0.50, 0.25),
    "regime_switch": Regime("regime_switch", 0.0, 0.0, 0.0, 0.0, 0.0),  # cycles others
}


@dataclass
class Quote:
    bid_px: Optional[int] = None
    bid_qty: int = 0
    ask_px: Optional[int] = None
    ask_qty: int = 0


@dataclass
class Obs:
    t: int
    best_bid: Optional[int]
    best_ask: Optional[int]   # book excluding agent's own quotes
    last_px: Optional[int]
    tape: List[Fill]          # public fills during previous step
    my_fills: List[Fill]
    inventory: int
    cash: float


class Agent(Protocol):
    def reset(self) -> None: ...
    def act(self, obs: Obs) -> Quote: ...


@dataclass
class Result:
    pnl: float
    inventory_path: np.ndarray
    max_abs_inv: int
    n_fills: int
    volume: int
    mtm_pnl_path: np.ndarray
    spread_capture: float   # sum of favourable per-fill edge (>= 0), quote currency
    adverse_cost: float     # sum of unfavourable per-fill edge, as a POSITIVE cost (>= 0)
    inventory_breaches: int
    edge_noise: float = 0.0     # signed edge vs. fair value on noise-flow fills
    edge_informed: float = 0.0  # signed edge vs. fair value on informed-flow fills
    final_fair: float = 0.0
    fills: List[tuple] = field(default_factory=list)


def _regime_at(name: str, t: int, steps: int) -> Regime:
    if name != "regime_switch":
        return REGIMES[name]
    order = ["calm", "toxic", "volatile", "calm", "toxic"]
    return REGIMES[order[min(len(order) - 1, t * len(order) // steps)]]


def run_episode(agent: Agent, regime: str = "calm", steps: int = 5000, seed: int = 0,
                max_inv: int = 50, bg_half_spread: int = 2, bg_size: int = 5,
                bg_lag: int = 8, trade_size: int = 2) -> Result:
    rng = np.random.default_rng(seed)
    agent.reset()
    book = OrderBook()
    v = 10_000.0
    hist = [v] * (bg_lag + 1)
    inv, cash = 0, 0.0
    tape: List[Fill] = []
    my_fills: List[Fill] = []
    last_px: Optional[int] = None
    inv_path = np.zeros(steps, dtype=np.int64)
    mtm = np.zeros(steps)
    n_fills = vol = breaches = 0
    spread_cap = adverse = edge_noise = edge_inf = 0.0
    fills_log = []

    for t in range(steps):
        rg = _regime_at(regime, t, steps)
        v += rng.normal(0, rg.sigma)
        if rg.jump_prob and rng.random() < rg.jump_prob:
            v += rng.normal(0, rg.jump_size)
        hist.append(v)
        ref = int(round(hist[-1 - bg_lag]))  # stale public reference

        # background liquidity: refreshed around a stale reference price
        # The agent's stale quotes are pulled FIRST: otherwise a refreshed bg quote could cross and
        # silently fill them, leaving inventory/cash un-updated (accounting leak).
        book.cancel_owner(AGENT)
        book.cancel_owner("bg")
        for side, px, qty in ((BUY, ref - bg_half_spread, bg_size), (SELL, ref + bg_half_spread, bg_size),
                              (BUY, ref - bg_half_spread - 2, bg_size * 2),
                              (SELL, ref + bg_half_spread + 2, bg_size * 2)):
            _, bg_fills = book.add_limit("bg", side, px, qty)
            assert not bg_fills, "background liquidity must never trade on refresh"

        # agent acts on the book that excludes its own resting orders
        obs = Obs(t, book.best_bid(), book.best_ask(), last_px, tape, my_fills, inv, cash)
        q = agent.act(obs)
        tape, my_fills = [], []
        # hard exchange-side risk check (defence in depth, independent of the agent)
        bq = q.bid_qty if q.bid_px is not None else 0
        aq = q.ask_qty if q.ask_px is not None else 0
        bq = max(0, min(bq, max_inv - inv))
        aq = max(0, min(aq, max_inv + inv))
        for side, px, qty in ((BUY, q.bid_px, bq), (SELL, q.ask_px, aq)):
            if px is not None and qty > 0:
                # post-only: never cross the book (avoids paying spread by accident)
                if side == BUY and book.best_ask() is not None and px >= book.best_ask():
                    px = book.best_ask() - 1
                if side == SELL and book.best_bid() is not None and px <= book.best_bid():
                    px = book.best_bid() + 1
                # non-integer prices are rounded AWAY from the touch (bid down / ask up)
                px = math.floor(px) if side == BUY else math.ceil(px)
                book.add_limit(AGENT, side, int(px), int(qty))

        # arrivals
        orders = []
        for _ in range(rng.poisson(rg.noise_rate)):
            orders.append(("noise", int(rng.choice([BUY, SELL])), trade_size))
        if rng.random() < rg.informed_prob:
            bb, ba = book.best_bid(), book.best_ask()
            if ba is not None and v - ba > rg.informed_edge:
                orders.append(("informed", BUY, trade_size * 4))
            elif bb is not None and bb - v > rg.informed_edge:
                orders.append(("informed", SELL, trade_size * 4))
        rng.shuffle(orders)
        for kind, side, qty in orders:
            for f in book.market(kind, side, qty):
                tape.append(f)
                last_px = f.price
                if f.maker == AGENT:
                    signed = -f.side * f.qty  # agent position change
                    inv += signed
                    cash -= signed * f.price
                    n_fills += 1
                    vol += f.qty
                    my_fills.append(f)
                    # signed execution edge vs. the latent fair value at fill time, maker view:
                    # >0 we sold above / bought below fair; <0 we sold below / bought above fair.
                    edge = f.side * (f.price - v) * f.qty
                    if edge >= 0:
                        spread_cap += edge
                    else:
                        adverse += -edge
                    if kind == "informed":
                        edge_inf += edge
                    else:
                        edge_noise += edge
                    fills_log.append((t, f.side, f.price, f.qty, kind))
        if abs(inv) > max_inv:
            breaches += 1
        inv_path[t] = inv
        mtm[t] = cash + inv * v

    return Result(float(mtm[-1]), inv_path, int(np.abs(inv_path).max()), n_fills, vol, mtm,
                  spread_cap, adverse, breaches, edge_noise, edge_inf, float(v), fills_log)





