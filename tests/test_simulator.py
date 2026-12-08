"""Unit tests for PaperExchangeSimulator realism invariants including all Realism Auditor checks."""

from datetime import datetime, timedelta, timezone
import pytest

from quarterline.data.kalshi_client import ParsedOrderbook
from quarterline.sim.ledger import PaperLedger
from quarterline.sim.simulator import PaperExchangeSimulator


def _make_book(ts: datetime, yes_bids: list[tuple[float, float]], no_bids: list[tuple[float, float]]) -> ParsedOrderbook:
    return ParsedOrderbook(
        ticker="KXBTC15M-TEST",
        ts=ts,
        yes_bids=sorted(yes_bids, key=lambda x: x[0], reverse=True),
        no_bids=sorted(no_bids, key=lambda x: x[0], reverse=True),
    )


def test_taker_latency_and_walked_book() -> None:
    t0 = datetime(2026, 12, 8, 7, 0, 0, tzinfo=timezone.utc)
    ledger = PaperLedger(500.0)
    sim = PaperExchangeSimulator(ledger, latency_seconds=1.5)

    b0 = _make_book(t0, yes_bids=[(0.38, 100.0)], no_bids=[(0.60, 100.0)])
    sim.submit_order(
        decision_ts=t0,
        ticker="KXBTC15M-TEST",
        series_ticker="KXBTC15M",
        side="yes",
        action="buy",
        order_type="taker",
        contracts=30.0,
        decision_book=b0,
    )

    b1 = _make_book(t0 + timedelta(seconds=1.0), yes_bids=[(0.38, 100.0)], no_bids=[(0.60, 100.0)])
    assert sim.on_orderbook_snapshot(b1) == []

    b2 = _make_book(t0 + timedelta(seconds=2.0), yes_bids=[(0.42, 100.0)], no_bids=[(0.55, 10.0), (0.50, 20.0)])
    fills = sim.on_orderbook_snapshot(b2)
    assert len(fills) == 1
    f = fills[0]
    assert f.contracts == pytest.approx(30.0)
    expected_vwap = (10.0 * 0.45 + 20.0 * 0.50) / 30.0
    assert f.price == pytest.approx(expected_vwap)
    assert ledger.cash == pytest.approx(500.0 - 30.0 * expected_vwap - f.fee)


def test_same_snapshot_taker_orders_cannot_double_consume_depth() -> None:
    t0 = datetime(2026, 12, 8, 7, 0, 0, tzinfo=timezone.utc)
    ledger = PaperLedger(500.0)
    sim = PaperExchangeSimulator(ledger, latency_seconds=1.5)
    b0 = _make_book(t0, yes_bids=[(0.40, 100.0)], no_bids=[(0.50, 100.0)])

    # Two taker orders both maturing at t0 + 2.0s when only 15 contracts exist at 0.50
    sim.submit_order(decision_ts=t0, ticker="KXBTC15M-TEST", series_ticker="KXBTC15M", side="yes", action="buy", order_type="taker", contracts=10.0, decision_book=b0)
    sim.submit_order(decision_ts=t0, ticker="KXBTC15M-TEST", series_ticker="KXBTC15M", side="yes", action="buy", order_type="taker", contracts=10.0, decision_book=b0)

    b2 = _make_book(t0 + timedelta(seconds=2.0), yes_bids=[(0.40, 100.0)], no_bids=[(0.50, 15.0)])
    fills = sim.on_orderbook_snapshot(b2)
    assert sum(f.contracts for f in fills) == pytest.approx(15.0)


def test_maker_queue_priority_aggressor_filter_and_volume_conservation() -> None:
    t0 = datetime(2026, 12, 8, 7, 0, 0, tzinfo=timezone.utc)
    ledger = PaperLedger(500.0)
    sim = PaperExchangeSimulator(ledger, latency_seconds=1.5)

    oid1 = sim.submit_order(decision_ts=t0, ticker="KXBTC15M-TEST", series_ticker="KXBTC15M", side="yes", action="buy", order_type="maker", contracts=20.0, limit_price=0.40)
    oid2 = sim.submit_order(decision_ts=t0, ticker="KXBTC15M-TEST", series_ticker="KXBTC15M", side="yes", action="buy", order_type="maker", contracts=20.0, limit_price=0.40)

    b1 = _make_book(t0 + timedelta(seconds=2.0), yes_bids=[(0.40, 50.0)], no_bids=[(0.55, 100.0)])
    sim.on_orderbook_snapshot(b1)
    assert sim.resting_orders[oid1].queue_ahead == pytest.approx(50.0)

    # Opposite aggressor (taker_side='yes' lifting asks) at 0.40 must NOT fill YES buy bid
    tr_wrong = {"ticker": "KXBTC15M-TEST", "ts": t0 + timedelta(seconds=3.0), "yes_price": 0.40, "no_price": 0.60, "count": 100.0, "taker_side": "yes"}
    assert sim.on_public_trade(tr_wrong) == []
    assert sim.resting_orders[oid1].queue_ahead == pytest.approx(50.0)

    # Proper aggressor (taker_side='no' hitting YES bid) of 60 contracts: consumes 50 queue + fills 10 on oid1 ONLY (volume conservation!)
    tr_ok = {"ticker": "KXBTC15M-TEST", "ts": t0 + timedelta(seconds=3.5), "yes_price": 0.40, "no_price": 0.60, "count": 60.0, "taker_side": "no"}
    fills = sim.on_public_trade(tr_ok)
    assert len(fills) == 1
    assert fills[0].order_id == oid1
    assert fills[0].contracts == pytest.approx(10.0)

    # Cancel oid1 at t0+4.0s -> takes effect at t0+5.5s; adverse trade at t0+4.5s still fills stale quote!
    sim.request_cancel(oid1, t0 + timedelta(seconds=4.0))
    tr_adv = {"ticker": "KXBTC15M-TEST", "ts": t0 + timedelta(seconds=4.5), "yes_price": 0.40, "no_price": 0.60, "count": 10.0, "taker_side": "no"}
    fills2 = sim.on_public_trade(tr_adv)
    assert len(fills2) == 1
    assert fills2[0].order_id == oid1
    assert fills2[0].contracts == pytest.approx(10.0)


def test_float_complement_tick_accuracy_and_combo_cash_isolation() -> None:
    t0 = datetime(2026, 12, 8, 7, 0, 0, tzinfo=timezone.utc)
    ledger = PaperLedger(500.0)
    sim = PaperExchangeSimulator(ledger, latency_seconds=1.5)

    # Hold 50 YES, place maker SELL at 0.57 -> complement NO bid is 0.43 (1.0 - 0.57 IEEE float trap!)
    ledger.record_buy("KXBTC15M-TEST", "KXBTC15M", "yes", 50.0, 0.50, 0.88)
    oid = sim.submit_order(decision_ts=t0, ticker="KXBTC15M-TEST", series_ticker="KXBTC15M", side="yes", action="sell", order_type="maker", contracts=20.0, limit_price=0.57)
    b1 = _make_book(t0 + timedelta(seconds=2.0), yes_bids=[(0.52, 100.0)], no_bids=[(0.43, 77.0)])
    sim.on_orderbook_snapshot(b1)
    assert sim.resting_orders[oid].queue_ahead == pytest.approx(77.0)

    # Combo isolation: buying an estimated combo MUST NOT change single-market cash or equity_singles
    cash_before = ledger.cash
    eq_before = ledger.equity_summary({"KXBTC15M-TEST": b1})["total_equity_singles"]
    sim.execute_estimated_combo(
        decision_ts=t0,
        legs=[{"ticker": "A", "side": "yes"}, {"ticker": "B", "side": "yes"}],
        contracts=50.0,
        entry_price=0.30,
        markup_v=0.10,
    )
    assert ledger.cash == pytest.approx(cash_before)
    assert ledger.equity_summary({"KXBTC15M-TEST": b1})["total_equity_singles"] == pytest.approx(eq_before)


def test_bid_marking_and_official_settlement() -> None:
    t0 = datetime(2026, 12, 8, 7, 0, 0, tzinfo=timezone.utc)
    ledger = PaperLedger(500.0)
    ledger.record_buy("KXBTC15M-TEST", "KXBTC15M", "yes", 100.0, 0.50, 1.75)

    # Depth-walked bid marking: 60 @ 0.48 + 40 @ 0.45 = 46.80 (never mid 0.51!)
    b = _make_book(t0, yes_bids=[(0.48, 60.0), (0.45, 100.0)], no_bids=[(0.46, 100.0)])
    val, upnl, _ = ledger.mark_open_positions_at_bid({"KXBTC15M-TEST": b})
    assert val == pytest.approx(60.0 * 0.48 + 40.0 * 0.45)
    assert upnl == pytest.approx(val - 51.75)

    payout, pnl = ledger.settle_market("KXBTC15M-TEST", "yes")
    assert payout == pytest.approx(100.0)
    assert pnl == pytest.approx(100.0 - 51.75)
