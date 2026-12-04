"""Invariant, regression and adversarial tests.

Run with ``python -m pytest -q`` (``pytest.ini`` puts ``src`` on the path).
"""
import random

import numpy as np
import pytest

from mm.agents import AdaptiveMM, FixedSpreadMM, Params, SkewOnlyMM
from mm.orderbook import BUY, SELL, Fill, OrderBook
from mm.simulator import AGENT, REGIMES, Obs, Quote, run_episode


# =========================================================== order book: matching
def test_price_time_priority():
    b = OrderBook()
    b.add_limit("a", SELL, 101, 5)
    b.add_limit("b", SELL, 101, 5)
    b.add_limit("c", SELL, 100, 5)
    f = b.market("t", BUY, 12)
    assert [(x.maker, x.price, x.qty) for x in f] == [("c", 100, 5), ("a", 101, 5), ("b", 101, 2)]


def test_time_priority_survives_partial_fill():
    b = OrderBook()
    b.add_limit("a", BUY, 100, 5)
    b.add_limit("b", BUY, 100, 5)
    assert [x.maker for x in b.market("t", SELL, 3)] == ["a"]       # a partially filled
    f = b.market("t", SELL, 4)
    assert [(x.maker, x.qty) for x in f] == [("a", 2), ("b", 2)]     # a keeps its place


def test_limit_order_respects_its_limit_and_rests_remainder():
    b = OrderBook()
    b.add_limit("m", SELL, 100, 3)
    b.add_limit("m2", SELL, 105, 3)
    oid, fills = b.add_limit("t", BUY, 101, 5)
    assert [(f.price, f.qty) for f in fills] == [(100, 3)]
    assert b.orders[oid].qty == 2 and b.best_bid() == 101 and b.best_ask() == 105


def test_cancelled_order_cannot_execute():
    b = OrderBook()
    oid, _ = b.add_limit("m", SELL, 100, 5)
    assert b.cancel(oid) is True
    assert b.cancel(oid) is False            # double cancel is a no-op
    assert b.cancel(9999) is False           # unknown id
    assert b.market("t", BUY, 5) == []
    assert b.best_ask() is None


def test_cancel_owner_removes_only_that_owner():
    b = OrderBook()
    b.add_limit("x", BUY, 99, 1)
    b.add_limit("y", BUY, 98, 1)
    assert b.cancel_owner("x") == 1 and b.best_bid() == 98


def test_self_trade_prevention_cancels_resting_and_never_fills_same_owner():
    b = OrderBook()
    b.add_limit(AGENT, SELL, 100, 5)
    b.add_limit("o", SELL, 101, 5)
    f = b.market(AGENT, BUY, 5)
    assert all(x.maker != AGENT for x in f)       # no self-fill
    assert [x.maker for x in f] == ["o"]          # own order was cancelled, next level taken
    assert not any(o.owner == AGENT for o in b.orders.values())


@pytest.mark.parametrize("qty", [0, -3])
def test_invalid_qty(qty):
    with pytest.raises(ValueError):
        OrderBook().add_limit("a", BUY, 100, qty)
    with pytest.raises(ValueError):
        OrderBook().market("a", BUY, qty)


def test_market_on_empty_book():
    assert OrderBook().market("t", BUY, 5) == []


def _fuzz(seed, unique_owners):
    """Randomised order flow; returns the model state needed for invariants."""
    rng = random.Random(seed)
    b = OrderBook()
    rested, maker_filled, cancelled_rem = {}, {}, {}
    taker_filled = total_requested = 0
    all_fills = []
    n = 0

    def owner():
        nonlocal n
        n += 1
        return f"o{n}" if unique_owners else f"o{rng.randint(0, 3)}"

    def record(fills):
        nonlocal taker_filled
        for f in fills:
            assert f.qty > 0
            maker_filled[f.maker_oid] = maker_filled.get(f.maker_oid, 0) + f.qty
            taker_filled += f.qty
            all_fills.append(f)

    for _ in range(4000):
        r = rng.random()
        if r < 0.5:
            side, px, q = rng.choice([BUY, SELL]), 100 + rng.randint(-5, 5), rng.randint(1, 9)
            oid, fills = b.add_limit(owner(), side, px, q)
            record(fills)
            rested[oid] = q - sum(f.qty for f in fills)
        elif r < 0.8:
            q = rng.randint(1, 15)
            total_requested += q
            record(b.market(owner(), rng.choice([BUY, SELL]), q))
        elif b.orders:
            oid = rng.choice(list(b.orders))
            cancelled_rem[oid] = b.orders[oid].qty
            assert b.cancel(oid)
        # structural invariants after EVERY operation
        bb, ba = b.best_bid(), b.best_ask()
        assert bb is None or ba is None or bb < ba, "crossed book"
        assert all(o.qty > 0 for o in b.orders.values()), "non-positive remaining qty"
    return b, rested, maker_filled, cancelled_rem, all_fills


def test_orderbook_quantity_conservation_fuzz():
    """For every resting order: rested qty == filled + cancelled remainder + still resting.
    Also: no overfill, no fill > 0 violation, price-time monotonicity per sweep."""
    b, rested, maker_filled, cancelled_rem, fills = _fuzz(7, unique_owners=True)
    assert fills, "fuzz produced no fills"
    for oid, q in rested.items():
        got = maker_filled.get(oid, 0) + cancelled_rem.get(oid, 0) + (b.orders[oid].qty if oid in b.orders else 0)
        assert got == q, f"order {oid}: rested {q} != accounted {got}"
    for oid, q in maker_filled.items():
        assert q <= rested[oid], "overfill"


def test_no_self_fill_with_shared_owners_fuzz():
    *_, fills = _fuzz(11, unique_owners=False)
    assert all(f.maker != f.taker for f in fills)


def test_sweep_prices_are_monotone_per_taker_order():
    b = OrderBook()
    for i, px in enumerate([103, 101, 102, 100]):
        b.add_limit(f"m{i}", SELL, px, 2)
    px = [f.price for f in b.market("t", BUY, 8)]
    assert px == sorted(px)


# =========================================================== simulator accounting
@pytest.mark.parametrize("regime", list(REGIMES))
def test_inventory_and_pnl_reconcile_with_fill_log(regime):
    r = run_episode(AdaptiveMM(), regime, 3000, seed=3)
    assert r.n_fills == len(r.fills) and r.volume == sum(f[3] for f in r.fills)
    inv = -sum(f[1] * f[3] for f in r.fills)                 # taker buys => agent sells
    assert inv == r.inventory_path[-1]
    pnl = sum(f[1] * f[3] * (f[2] - r.final_fair) for f in r.fills)  # cash + inv*v
    assert pnl == pytest.approx(r.pnl, rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("regime", list(REGIMES))
def test_edge_decomposition_consistency(regime):
    r = run_episode(AdaptiveMM(), regime, 3000, seed=4)
    assert r.spread_capture >= 0 and r.adverse_cost >= 0       # both reported as non-negative
    # total signed edge = favourable - adverse = noise-flow edge + informed-flow edge
    assert r.spread_capture - r.adverse_cost == pytest.approx(r.edge_noise + r.edge_informed, abs=1e-6)


def test_informed_edge_is_not_labelled_adverse_when_favourable():
    """Regression: previously `adverse += edge` booked favourable informed fills as 'adverse'."""
    class Wide:  # quotes far from the touch so informed flow rarely trades -> any fill is favourable
        def reset(self): pass
        def act(self, obs):
            return Quote(obs.best_bid - 1, 1, obs.best_ask + 1, 1) if obs.best_bid else Quote()
    r = run_episode(Wide(), "toxic", 2000, seed=2)
    assert r.adverse_cost >= 0 and r.spread_capture >= 0


def test_deterministic_replay():
    a = run_episode(AdaptiveMM(), "toxic", 2000, seed=5)
    b = run_episode(AdaptiveMM(), "toxic", 2000, seed=5)
    assert a.pnl == b.pnl and (a.inventory_path == b.inventory_path).all()


def test_agent_never_sees_latent_value():
    assert not {"v", "fair", "fair_value"} & set(Obs.__dataclass_fields__)


# =========================================================== toxicity / markout sign
def _fill(side, px, qty=1):
    return Fill(1, AGENT, "x", side, px, qty)


def _tox_after(side, fill_px, later_mid):
    """Feed one fill at t=0 and a later mid at its maturity; return resulting toxicity."""
    p = Params(markout_h=3, tox_decay=1.0, jump_z=1e9)
    ag = AdaptiveMM(p)
    b0 = (1000, 1002)  # mid 1001
    ag.act(Obs(0, *b0, None, [], [], 0, 0.0))
    ag.act(Obs(1, *b0, None, [], [_fill(side, fill_px)], 0, 0.0))   # fill happened at t=0
    ag.act(Obs(2, *b0, None, [], [], 0, 0.0))
    assert ag.tox == 0.0                                            # not matured yet
    ag.act(Obs(3, later_mid - 1, later_mid + 1, None, [], [], 0, 0.0))  # t=3 == fill_t(0)+h(3)
    return ag.tox


def test_markout_sign_adverse_taker_buy_then_price_rises():
    # we SOLD at 1001, mid later 1011: short into a rally -> adverse -> toxicity up
    assert _tox_after(+1, 1001, 1011) > 0


def test_markout_sign_adverse_taker_sell_then_price_falls():
    # we BOUGHT at 1001, mid later 991 -> adverse
    assert _tox_after(-1, 1001, 991) > 0


def test_markout_sign_favourable_does_not_raise_toxicity():
    # sold at 1001, mid later 991 (favourable) and bought at 1001, mid later 1011 (favourable)
    assert _tox_after(+1, 1001, 991) == 0.0
    assert _tox_after(-1, 1001, 1011) == 0.0


def test_toxicity_scales_with_adverse_magnitude():
    assert _tox_after(+1, 1001, 1021) > _tox_after(+1, 1001, 1011) > 0


def test_markout_matures_exactly_at_horizon():
    p = Params(markout_h=4, tox_decay=1.0, jump_z=1e9)
    ag = AdaptiveMM(p)
    ag.act(Obs(0, 1000, 1002, None, [], [], 0, 0.0))
    ag.act(Obs(5, 1000, 1002, None, [], [_fill(+1, 1001)], 0, 0.0))   # fill at t=4, due t=8
    for t in (6, 7):
        ag.act(Obs(t, 1010, 1012, None, [], [], 0, 0.0))
        assert ag.tox == 0.0
    ag.act(Obs(8, 1010, 1012, None, [], [], 0, 0.0))
    assert ag.tox > 0.0 and not ag.pending


# =========================================================== risk controls
def test_agent_quote_respects_limit_sides():
    ag = AdaptiveMM(Params(max_inv=10))
    q = ag.act(Obs(0, 1000, 1004, None, [], [], 10, 0.0))
    assert q.bid_qty == 0 and q.ask_qty > 0
    ag.reset()
    q = ag.act(Obs(0, 1000, 1004, None, [], [], -10, 0.0))
    assert q.ask_qty == 0 and q.bid_qty > 0


@pytest.mark.parametrize("inv", range(-12, 13))
def test_quote_size_never_exceeds_headroom(inv):
    ag = AdaptiveMM(Params(max_inv=12, base_size=50))
    q = ag.act(Obs(0, 1000, 1004, None, [], [], inv, 0.0))
    assert q.bid_qty <= 12 - inv and q.ask_qty <= 12 + inv
    assert q.bid_qty >= 0 and q.ask_qty >= 0


def test_inventory_skew_direction():
    ag = AdaptiveMM()
    q0 = ag.act(Obs(0, 1000, 1004, None, [], [], 0, 0.0))
    ag.reset()
    ql = ag.act(Obs(0, 1000, 1004, None, [], [], 40, 0.0))
    assert ql.bid_px < q0.bid_px and ql.ask_px < q0.ask_px          # long => shade down


def test_breaker_still_offers_to_reduce_long_inventory():
    """Regression: the breaker used to return an empty Quote(), trapping inventory."""
    ag = AdaptiveMM(Params(max_inv=50))
    ag.act(Obs(0, 1000, 1004, None, [], [], 20, 0.0))
    ag.tox = 100.0                                                  # force trip
    q = ag.act(Obs(1, 1000, 1004, None, [], [], 20, 0.0))
    assert ag.cool > 0
    assert q.bid_qty == 0 or q.bid_px is None                       # never adds risk
    assert q.ask_px is not None and 0 < q.ask_qty <= 20             # but offers to reduce
    assert q.ask_px > 1004                                          # at a widened price


def test_breaker_short_inventory_and_flat():
    ag = AdaptiveMM()
    ag.act(Obs(0, 1000, 1004, None, [], [], -15, 0.0))
    ag.tox = 100.0
    q = ag.act(Obs(1, 1000, 1004, None, [], [], -15, 0.0))
    assert q.ask_px is None and q.bid_px is not None and 0 < q.bid_qty <= 15
    ag.reset()
    ag.act(Obs(0, 1000, 1004, None, [], [], 0, 0.0))
    ag.tox = 100.0
    q = ag.act(Obs(1, 1000, 1004, None, [], [], 0, 0.0))
    assert q.bid_qty == 0 and q.ask_qty == 0                        # flat: stand aside


def test_breaker_cooldown_expires():
    ag = AdaptiveMM(Params(pull_cooldown=3))
    ag.act(Obs(0, 1000, 1004, None, [], [], 0, 0.0))
    ag.tox = 100.0
    ag.act(Obs(1, 1000, 1004, None, [], [], 0, 0.0))
    ag.tox = 0.0
    qs = [ag.act(Obs(t, 1000, 1004, None, [], [], 0, 0.0)) for t in range(2, 8)]
    assert qs[0].bid_qty == 0 and qs[-1].bid_qty > 0 and qs[-1].ask_qty > 0


def test_one_sided_or_empty_book_no_crash():
    ag = AdaptiveMM()
    assert ag.act(Obs(0, None, 1004, None, [], [], 0, 0.0)).bid_qty == 0
    assert ag.act(Obs(1, None, None, None, [], [], 0, 0.0)).ask_qty == 0


@pytest.mark.parametrize("regime", list(REGIMES))
@pytest.mark.parametrize("cls", [AdaptiveMM, FixedSpreadMM, SkewOnlyMM])
def test_inventory_hard_limit_never_breached(regime, cls):
    for seed in range(3):
        r = run_episode(cls(), regime, 3000, seed=seed, max_inv=30)
        assert r.max_abs_inv <= 30 and r.inventory_breaches == 0


@pytest.mark.parametrize("regime", list(REGIMES))
def test_adaptive_with_matching_limit_stays_within_limit_by_own_logic(regime):
    """Agent limit == venue limit; the agent alone (not just the venue clip) keeps headroom."""
    seen = []

    class Spy(AdaptiveMM):
        def act(self, obs):
            q = super().act(obs)
            seen.append((obs.inventory, q.bid_qty if q.bid_px is not None else 0,
                         q.ask_qty if q.ask_px is not None else 0))
            return q
    run_episode(Spy(Params(max_inv=25)), regime, 3000, seed=9, max_inv=25)
    assert all(b <= 25 - inv and a <= 25 + inv for inv, b, a in seen)


class Hostile:
    """Tries to bypass limits: huge sizes, crossed/aggressive prices, negative and float values."""
    def __init__(self, mode): self.mode = mode
    def reset(self): pass
    def act(self, obs):
        if obs.best_bid is None or obs.best_ask is None:
            return Quote()
        if self.mode == "huge":
            return Quote(obs.best_bid + 50, 10_000, obs.best_ask - 50, 10_000)
        if self.mode == "negative":
            return Quote(obs.best_bid, -5, obs.best_ask, -5)
        if self.mode == "float":
            return Quote(obs.best_bid + 0.9, 10.7, obs.best_ask - 0.9, 10.7)
        return Quote(obs.best_ask + 5, 10_000, obs.best_bid - 5, 10_000)   # "inverted"


@pytest.mark.parametrize("mode", ["huge", "negative", "float", "inverted"])
@pytest.mark.parametrize("regime", ["toxic", "volatile"])
def test_venue_risk_check_contains_hostile_agent(mode, regime):
    r = run_episode(Hostile(mode), regime, 2500, seed=1, max_inv=40)
    assert r.max_abs_inv <= 40 and r.inventory_breaches == 0


# =========================================================== end-to-end behaviour
def test_adaptive_beats_naive_baseline_under_toxic_flow_out_of_sample():
    seeds = range(500, 508)
    a = np.mean([run_episode(AdaptiveMM(), "toxic", 3000, seed=s).pnl for s in seeds])
    f = np.mean([run_episode(FixedSpreadMM(), "toxic", 3000, seed=s).pnl for s in seeds])
    assert a > f


