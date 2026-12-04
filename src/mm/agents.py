"""Market-making agents.

AdaptiveMM: Avellaneda-Stoikov style inventory-skewed quoting with online
adverse-selection control:
  * fair value = EWMA of microstructure mid (no access to latent value)
  * toxicity  = EWMA of realised markout of own fills (negative => being picked off)
                + tape order-flow imbalance + jump detector (|mid change| z-score)
  * quotes widen with toxicity/volatility, skew with inventory, shrink size near limits
  * circuit breaker: pull quotes for a cooldown on extreme toxicity or one-way flow
  * hard inventory limit enforced in the agent (and again by the venue)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

from .simulator import Obs, Quote


class FixedSpreadMM:
    """Naive baseline: constant spread around mid, constant size, no risk logic."""

    def __init__(self, half_spread: int = 2, size: int = 5) -> None:
        self.hs, self.size = half_spread, size
        self.mid: Optional[float] = None

    def reset(self) -> None:
        self.mid = None

    def act(self, obs: Obs) -> Quote:
        if obs.best_bid is not None and obs.best_ask is not None:
            self.mid = (obs.best_bid + obs.best_ask) / 2
        if self.mid is None:
            return Quote()
        m = int(round(self.mid))
        return Quote(m - self.hs, self.size, m + self.hs, self.size)


@dataclass
class Params:
    max_inv: int = 50
    base_half: float = 1.5
    vol_mult: float = 1.5
    tox_mult: float = 1.0
    skew: float = 0.05          # ticks of reservation shift per unit inventory
    base_size: int = 6
    markout_h: int = 5          # steps until a fill is marked out
    ewma_vol: float = 0.05
    ewma_tox: float = 0.1
    ewma_mid: float = 0.5
    pull_tox: float = 2.0       # toxicity (ticks) above which we pull quotes
    pull_cooldown: int = 15
    jump_z: float = 5.0
    imb_window: int = 20
    flow_gain: float = 0.5      # ticks of fair-value shift per unit signed tape volume
    flow_decay: float = 0.8


class AdaptiveMM:
    def __init__(self, p: Optional[Params] = None) -> None:
        self.p = p or Params()
        self.reset()

    def reset(self) -> None:
        self.fair: Optional[float] = None
        self.last_mid: Optional[float] = None
        self.var = 1.0
        self.tox = 0.0
        self.pending: Deque[Tuple[int, int, int]] = deque()  # (due_t, side_of_taker, px)
        self.imb: Deque[int] = deque(maxlen=self.p.imb_window)
        self.flow = 0.0
        self.cool = 0
        self.pulls = 0

    def act(self, obs: Obs) -> Quote:
        p = self.p
        if obs.best_bid is None or obs.best_ask is None:
            return Quote()
        mid = (obs.best_bid + obs.best_ask) / 2
        # --- update state
        if self.last_mid is not None:
            d = mid - self.last_mid
            z = abs(d) / max(self.var ** 0.5, 0.3)
            if z > p.jump_z:
                self.tox = max(self.tox, p.pull_tox * 0.8)  # regime-shift alarm
            self.var = (1 - p.ewma_vol) * self.var + p.ewma_vol * d * d
        self.last_mid = mid
        self.fair = mid if self.fair is None else (1 - p.ewma_mid) * self.fair + p.ewma_mid * mid

        for f in obs.my_fills:
            self.pending.append((obs.t + p.markout_h, f.side, f.price))
        while self.pending and self.pending[0][0] <= obs.t:
            _, side, px = self.pending.popleft()
            realised = side * (px - mid)  # >0 => we sold below / bought above later mid => adverse
            self.tox = (1 - p.ewma_tox) * self.tox + p.ewma_tox * max(0.0, realised)
        for f in obs.tape:
            self.imb.append(f.side * f.qty)
            self.flow += p.flow_gain * f.side * f.qty
        self.flow *= p.flow_decay
        self.tox *= 0.97  # decay
        imbalance = abs(sum(self.imb)) / (sum(abs(x) for x in self.imb) + 1e-9) if self.imb else 0.0

        # --- circuit breaker
        if self.cool > 0:
            self.cool -= 1
            return Quote()
        if self.tox > p.pull_tox:
            self.cool = p.pull_cooldown
            self.pulls += 1
            self.tox *= 0.5
            return Quote()

        # --- quote construction
        inv = obs.inventory
        sigma = self.var ** 0.5
        half = p.base_half + p.vol_mult * sigma + p.tox_mult * self.tox + 1.0 * imbalance
        reservation = self.fair + self.flow - p.skew * inv
        bid = reservation - half
        ask = reservation + half
        room = 1 - abs(inv) / p.max_inv
        size = max(1, int(round(p.base_size * max(room, 0.0))))
        bid_qty = min(size, p.max_inv - inv)
        ask_qty = min(size, p.max_inv + inv)
        # at/over the limit quote only the reducing side
        if inv >= p.max_inv:
            bid_qty = 0
        if inv <= -p.max_inv:
            ask_qty = 0
        # floor/ceil so rounding never tightens the spread
        import math
        return Quote(math.floor(bid), bid_qty, math.ceil(ask), ask_qty)



