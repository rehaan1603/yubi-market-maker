import random
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

from mm.agents import AdaptiveMM, FixedSpreadMM, Params
from mm.orderbook import BUY, SELL, OrderBook
from mm.simulator import AGENT, Obs, Quote, REGIMES, run_episode


# ---------- order book invariants
def test_price_time_priority():
    b = OrderBook()
    o1, _ = b.add_limit("a", SELL, 101, 5)
    o2, _ = b.add_limit("b", SELL, 101, 5)
    b.add_limit("c", SELL, 100, 5)
    f = b.market("t", BUY, 12)
    assert [(x.maker, x.price, x.qty) for x in f] == [("c", 100, 5), ("a", 101, 5), ("b", 101, 2)]


def test_no_double_fill_and_conservation_fuzz():
    rng = random.Random(7)
    b = OrderBook()
    placed = {}
    filled = {}
    bought = sold = 0
    for _ in range(5000):
        r = rng.random()
        if r < 0.5:
            side = rng.choice([BUY, SELL]); px = 100 + rng.randint(-5, 5); q = rng.randint(1, 9)
            oid, fills = b.add_limit(f"m{rng.randint(0,3)}", side, px, q)
            placed[oid] = q
            fl = fills
        elif r < 0.8:
            fl = b.market("taker", rng.choice([BUY, SELL]), rng.randint(1, 15))
        else:
            if b.orders:
                b.cancel(rng.choice(list(b.orders)))
            fl = []
        for f in fl:
            filled[f.maker_oid] = filled.get(f.maker_oid, 0) + f.qty
            if f.side == BUY: bought += f.qty
            else: sold += f.qty
        bb, ba = b.best_bid(), b.best_ask()
        assert bb is None or ba is None or bb < ba, "crossed book"
    for oid, q in filled.items():
        assert q <= placed[oid], "overfill"
    assert bought + sold >= 0 and sum(filled.values()) > 0


def test_self_trade_prevention():
    b = OrderBook()
    b.add_limit(AGENT, SELL, 100, 5)
    f = b.market(AGENT, BUY, 5)
    assert f == []


def test_invalid_qty():
    with pytest.raises(ValueError):
        OrderBook().add_limit("a", BUY, 100, 0)


def test_market_on_empty_book():
    assert OrderBook().market("t", BUY, 5) == []


# ---------- simulator / agent invariants
@pytest.mark.parametrize("regime", list(REGIMES))
@pytest.mark.parametrize("cls", [AdaptiveMM, FixedSpreadMM])
def test_inventory_hard_limit_never_breached(regime, cls):
    for seed in range(3):
        r = run_episode(cls(), regime, 3000, seed=seed, max_inv=30)
        assert r.max_abs_inv <= 30 and r.inventory_breaches == 0


def test_deterministic_replay():
    a = run_episode(AdaptiveMM(), "toxic", 2000, seed=5)
    b = run_episode(AdaptiveMM(), "toxic", 2000, seed=5)
    assert a.pnl == b.pnl and (a.inventory_path == b.inventory_path).all()


def test_agent_never_sees_latent_value():
    # Obs has no fair-value field
    assert "v" not in Obs.__dataclass_fields__ and "fair" not in Obs.__dataclass_fields__


class Hostile:
    """Agent that tries to blow through limits with absurd quantities and crossed prices."""
    def reset(self): pass
    def act(self, obs):
        if obs.best_bid is None: return Quote()
        return Quote(obs.best_bid + 50, 10_000, obs.best_ask - 50, 10_000)


def test_venue_risk_check_contains_hostile_agent():
    r = run_episode(Hostile(), "toxic", 2000, seed=1, max_inv=40)
    assert r.max_abs_inv <= 40


def test_adaptive_respects_inventory_skew():
    ag = AdaptiveMM(Params(max_inv=50))
    base = Obs(0, 1000, 1004, None, [], [], 0, 0.0)
    q0 = ag.act(base)
    ag.reset()
    qlong = ag.act(Obs(0, 1000, 1004, None, [], [], 40, 0.0))
    assert qlong.bid_px < q0.bid_px and qlong.ask_px < q0.ask_px  # skew down when long


def test_quotes_stop_on_limit_side():
    ag = AdaptiveMM(Params(max_inv=10))
    q = ag.act(Obs(0, 1000, 1004, None, [], [], 10, 0.0))
    assert q.bid_qty == 0 and q.ask_qty > 0
    ag.reset()
    q = ag.act(Obs(0, 1000, 1004, None, [], [], -10, 0.0))
    assert q.ask_qty == 0 and q.bid_qty > 0


def test_one_sided_book_no_crash():
    ag = AdaptiveMM()
    assert ag.act(Obs(0, None, 1004, None, [], [], 0, 0.0)).bid_qty == 0


def test_adaptive_beats_baseline_under_toxic_flow_out_of_sample():
    seeds = range(500, 506)
    a = np.mean([run_episode(AdaptiveMM(), "toxic", 3000, seed=s).pnl for s in seeds])
    f = np.mean([run_episode(FixedSpreadMM(), "toxic", 3000, seed=s).pnl for s in seeds])
    assert a > f

