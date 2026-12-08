"""Unit test verifying in-flight pending inventory prevents duplicate overlapping buys."""

from datetime import datetime, timedelta, timezone

from quarterline.brain.engine import MarketSnapshotContext, QuarterlineBrain
from quarterline.data.kalshi_client import ParsedOrderbook
from quarterline.sim.ledger import PaperLedger
from quarterline.sim.simulator import PendingOrder


def test_in_flight_pending_inventory_prevents_duplicate_buys() -> None:
    t0 = datetime(2026, 12, 8, 7, 25, 0, tzinfo=timezone.utc)
    brain = QuarterlineBrain(starting_bankroll=500.0, num_scenarios=2000)
    ledger = PaperLedger(500.0)
    ob = ParsedOrderbook(
        ticker="KXBTC15M-TEST",
        ts=t0,
        yes_bids=[(0.48, 200.0)],
        no_bids=[(0.50, 200.0)],
    )
    ctx = MarketSnapshotContext(
        ticker="KXBTC15M-TEST",
        series_ticker="KXBTC15M",
        coin="BTC",
        model_mode="settlement_kernel",
        open_time=t0 - timedelta(minutes=10),
        close_time=t0 + timedelta(minutes=5),
        target_k=50000.0,
        fee_type="quadratic",
        fee_multiplier=1.0,
        maker_multiplier=0.0,
        orderbook=ob,
        recent_trades=[],
        proxy_price=50250.0,
        proxy_staleness_s=0.1,
        observed_60s_avg=None,
        perp_price=50255.0,
        perp_ret5=0.0,
        perp_ret30=0.0,
        btc_ret5=0.0,
        btc_ret30=0.0,
    )

    d1 = brain.decide(now=t0, contexts=[ctx], ledger=ledger, resting_orders={}, pending_orders=[], seed=99)
    first_qty = sum(q for a, q in d1.optimizer_result.selected_actions if a.side == "yes" and a.action == "buy")
    assert first_qty > 5.0

    in_flight = [
        PendingOrder(
            order_id="ql_00000001",
            decision_ts=t0,
            effective_ts=t0 + timedelta(seconds=1.5),
            ticker="KXBTC15M-TEST",
            series_ticker="KXBTC15M",
            side="yes",
            action="buy",
            order_type="taker",
            contracts=first_qty,
            limit_price=0.50,
        )
    ]
    d2 = brain.decide(
        now=t0 + timedelta(seconds=0.5),
        contexts=[ctx],
        ledger=ledger,
        resting_orders={},
        pending_orders=in_flight,
        seed=99,
    )
    second_qty = sum(q for a, q in d2.optimizer_result.selected_actions if a.side == "yes" and a.action == "buy")
    assert second_qty < first_qty * 0.25
