"""Market-making agents.

Sign conventions (used consistently across the project)
-------------------------------------------------------
* ``Fill.side`` is the side of the TAKER: +1 = taker bought (we, the maker, sold),
  -1 = taker sold (we bought).
* Maker markout of a fill against a later reference mid ``m``::

      markout = f.side * (px - m)

  - taker bought (side=+1): we sold at ``px``; if the mid rose above ``px`` we are
    short into a rally -> ``px - m < 0`` -> negative markout (ADVERSE).
  - taker sold  (side=-1): we bought at ``px``; if the mid fell below ``px`` ->
    ``px - m > 0`` -> ``-(px - m) < 0`` -> negative markout (ADVERSE).
  Positive markout = favourable, negative = adverse. Toxicity is the EWMA of the
  adverse part only: ``max(0, -markout)`` (ticks).

AdaptiveMM: Avellaneda-Stoikov style inventory-skewed quoting with online
adverse-selection control:
  * fair value = EWMA of the visible mid plus a decaying signed tape-flow shift
    (no access to the latent value)
  * toxicity  = EWMA of adverse markout of own fills (+ jump-alarm injection)
  * quotes widen with volatility / toxicity / flow imbalance, skew with inventory,
    and shrink in size near the inventory limit
  * circuit breaker: on extreme toxicity the agent stops adding risk for a cooldown
    but keeps a wide, reducing-side-only quote so it can still work down inventory
  * hard inventory limit enforced in the agent (and again by the venue)
"""
from __future__ import annotations

import math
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


class SkewOnlyMM:
    """Stronger baseline: fixed half-spread with inventory skew and a hard limit, but no
    adverse-selection awareness (no toxicity, flow, volatility or circuit breaker)."""

    def __init__(self, half_spread: float = 2.0, size: int = 5, skew: float = 0.08,
                 max_inv: int = 50) -> None:
        self.hs, self.size, self.skew, self.max_inv = half_spread, size, skew, max_inv

    def reset(self) -> None:
        pass

    def act(self, obs: Obs) -> Quote:
        if obs.best_bid is None or obs.best_ask is None:
            return Quote()
        r = (obs.best_bid + obs.best_ask) / 2 - self.skew * obs.inventory
        inv = obs.inventory
        return Quote(math.floor(r - self.hs), max(0, min(self.size, self.max_inv - inv)),
                     math.ceil(r + self.hs), max(0, min(self.size, self.max_inv + inv)))


@dataclass
class Params:
    max_inv: int = 50
    base_half: float = 1.5
    vol_mult: float = 1.5
    tox_mult: float = 1.0
    skew: float = 0.05          # ticks of reservation shift per unit inventory
    base_size: int = 6
    markout_h: int = 5          # steps between a fill and its markout evaluation
    ewma_vol: float = 0.05
    ewma_tox: float = 0.1
    ewma_mid: float = 0.5
    tox_decay: float = 0.97     # per-step multiplicative decay of toxicity
    pull_tox: float = 2.0       # toxicity (ticks) above which the breaker trips
    pull_cooldown: int = 15
    pull_widen: float = 2.0     # half-spread multiplier for reducing quotes while tripped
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
        # (due_t, taker_side, fill_px); ordered by due_t because fills arrive in time order
        self.pending: Deque[Tuple[int, int, int]] = deque()
        self.imb: Deque[int] = deque(maxlen=self.p.imb_window)
        self.flow = 0.0
        self.cool = 0
        self.pulls = 0

    # ------------------------------------------------------------------ helpers
    def _reducing_quote(self, inv: int, reservation: float, half: float, size: int) -> Quote:
        """Breaker-mode quote: never add risk; offer to reduce inventory at a wide price."""
        p = self.p
        w = p.pull_widen * half
        if inv > 0:
            return Quote(None, 0, math.ceil(reservation + w), min(size, inv))
        if inv < 0:
            return Quote(math.floor(reservation - w), min(size, -inv), None, 0)
        return Quote()

    def act(self, obs: Obs) -> Quote:
        p = self.p
        if obs.best_bid is None or obs.best_ask is None:
            return Quote()
        mid = (obs.best_bid + obs.best_ask) / 2

        # --- volatility / jump detection (uses only past mids: no look-ahead)
        if self.last_mid is not None:
            d = mid - self.last_mid
            z = abs(d) / max(self.var ** 0.5, 0.3)  # z uses the PRE-update variance
            if z > p.jump_z:
                self.tox = max(self.tox, p.pull_tox * 0.8)  # regime-shift alarm (ticks)
            self.var = (1 - p.ewma_vol) * self.var + p.ewma_vol * d * d
        self.last_mid = mid
        self.fair = mid if self.fair is None else (1 - p.ewma_mid) * self.fair + p.ewma_mid * mid

        # --- adverse-selection estimate from matured markouts
        # obs.my_fills were executed during the PREVIOUS step (obs.t - 1).
        for f in obs.my_fills:
            self.pending.append((obs.t - 1 + p.markout_h, f.side, f.price))
        while self.pending and self.pending[0][0] <= obs.t:
            _, side, px = self.pending.popleft()
            markout = side * (px - mid)            # >0 favourable, <0 adverse (maker view)
            adverse = max(0.0, -markout)            # ticks lost vs. later mid
            self.tox = (1 - p.ewma_tox) * self.tox + p.ewma_tox * adverse
        for f in obs.tape:
            self.imb.append(f.side * f.qty)
            self.flow += p.flow_gain * f.side * f.qty
        self.flow *= p.flow_decay
        self.tox *= p.tox_decay
        imbalance = abs(sum(self.imb)) / (sum(abs(x) for x in self.imb) + 1e-9) if self.imb else 0.0

        # --- quote construction
        inv = obs.inventory
        sigma = self.var ** 0.5
        half = p.base_half + p.vol_mult * sigma + p.tox_mult * self.tox + 1.0 * imbalance
        reservation = self.fair + self.flow - p.skew * inv
        room = 1 - abs(inv) / p.max_inv
        size = max(1, int(round(p.base_size * max(room, 0.0))))

        # --- circuit breaker (never blocks risk-reducing quotes)
        if self.cool > 0:
            self.cool -= 1
            return self._reducing_quote(inv, reservation, half, size)
        if self.tox > p.pull_tox:
            self.cool = p.pull_cooldown
            self.pulls += 1
            self.tox *= 0.5
            return self._reducing_quote(inv, reservation, half, size)

        bid_qty = max(0, min(size, p.max_inv - inv))
        ask_qty = max(0, min(size, p.max_inv + inv))
        # floor/ceil so rounding never tightens the spread
        return Quote(math.floor(reservation - half), bid_qty,
                     math.ceil(reservation + half), ask_qty)
