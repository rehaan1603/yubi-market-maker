"""Limit order book with strict price-time priority on integer ticks.

Invariants (verified in tests/test_orderbook.py):
  * a resting order is never filled for more than its remaining quantity
  * every fill is reported exactly once (no double fills)
  * book is never crossed after any operation
  * total bought == total sold across all fills
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional

BUY, SELL = 1, -1


@dataclass
class Order:
    oid: int
    owner: str
    side: int
    price: int  # integer ticks
    qty: int
    seq: int = 0


@dataclass(frozen=True)
class Fill:
    maker_oid: int
    maker: str
    taker: str
    side: int  # side of the TAKER (+1 = taker buys)
    price: int
    qty: int


class OrderBook:
    def __init__(self) -> None:
        self._ids = itertools.count(1)
        self._seq = itertools.count()
        self._bids: List[tuple] = []  # (-price, seq, oid)
        self._asks: List[tuple] = []  # (price, seq, oid)
        self.orders: Dict[int, Order] = {}

    # ---- queries
    def _clean(self, heap: List[tuple]) -> None:
        while heap and heap[0][2] not in self.orders:
            heapq.heappop(heap)

    def best_bid(self) -> Optional[int]:
        self._clean(self._bids)
        return -self._bids[0][0] if self._bids else None

    def best_ask(self) -> Optional[int]:
        self._clean(self._asks)
        return self._asks[0][0] if self._asks else None

    # ---- mutation
    def cancel(self, oid: int) -> bool:
        return self.orders.pop(oid, None) is not None

    def cancel_owner(self, owner: str) -> int:
        ids = [o for o, od in self.orders.items() if od.owner == owner]
        for o in ids:
            del self.orders[o]
        return len(ids)

    def add_limit(self, owner: str, side: int, price: int, qty: int) -> tuple[int, List[Fill]]:
        """Add a limit order; marketable portion executes immediately."""
        if qty <= 0:
            raise ValueError("qty must be positive")
        fills = self._match(owner, side, qty, limit=price)
        filled = sum(f.qty for f in fills)
        oid = next(self._ids)
        rem = qty - filled
        if rem > 0:
            seq = next(self._seq)
            self.orders[oid] = Order(oid, owner, side, price, rem, seq)
            if side == BUY:
                heapq.heappush(self._bids, (-price, seq, oid))
            else:
                heapq.heappush(self._asks, (price, seq, oid))
        return oid, fills

    def market(self, owner: str, side: int, qty: int) -> List[Fill]:
        if qty <= 0:
            raise ValueError("qty must be positive")
        return self._match(owner, side, qty, limit=None)

    def _match(self, taker: str, side: int, qty: int, limit: Optional[int]) -> List[Fill]:
        fills: List[Fill] = []
        heap = self._asks if side == BUY else self._bids
        while qty > 0:
            self._clean(heap)
            if not heap:
                break
            key = heap[0]
            px = key[0] if side == BUY else -key[0]
            if limit is not None and ((side == BUY and px > limit) or (side == SELL and px < limit)):
                break
            maker = self.orders[key[2]]
            if maker.owner == taker:  # self-trade prevention: cancel resting
                del self.orders[maker.oid]
                continue
            q = min(qty, maker.qty)
            maker.qty -= q
            qty -= q
            fills.append(Fill(maker.oid, maker.owner, taker, side, px, q))
            if maker.qty == 0:
                del self.orders[maker.oid]
        return fills
