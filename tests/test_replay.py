"""Acceptance check: replaying a recorded window reproduces the EXACT same fills every time."""

import json
from datetime import datetime, timedelta, timezone
import pytest

from quarterline.db.models import MarketRecord, OrderbookSnapshot, ProxyTick, SeriesMeta
from quarterline.db.session import get_engine, init_db, session_scope
from quarterline.replay.replayer import run_replay


@pytest.mark.asyncio
async def test_deterministic_replay_identical_fills(tmp_path) -> None:
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'replay_test.db'}"
    eng = get_engine(db_url)
    await init_db(eng)

    t0 = datetime(2026, 12, 8, 7, 0, 0, tzinfo=timezone.utc)
    t_close = t0 + timedelta(minutes=15)

    async with session_scope(eng) as session:
        session.add(
            SeriesMeta(
                series_ticker="KXBTC15M",
                title="BTC 15 min",
                underlying="BTC",
                settlement_index="BRTI",
                fee_type="quadratic",
                fee_multiplier=1.0,
                maker_multiplier=0.0,
                model_mode="settlement_kernel",
            )
        )
        session.add(
            MarketRecord(
                ticker="KXBTC15M-SYNTH-00",
                series_ticker="KXBTC15M",
                title="BTC price up in next 15 mins?",
                status="settled",
                open_time=t0,
                close_time=t_close,
                floor_strike=50000.0,
                result="yes",
                expiration_value=50250.0,
            )
        )
        # Synthetic clear mispricing: BTC jumps well above 50000 while Kalshi book lags at 0.50
        for sec in range(0, 60, 2):
            ts = t0 + timedelta(seconds=780 + sec)  # R from 120s down to 60s
            px = 50220.0 + sec * 0.5
            session.add(ProxyTick(coin="BTC", ts=ts, proxy_price=px, perp_price=px + 5.0, venues_used=4, staleness_s=0.1))
            session.add(
                OrderbookSnapshot(
                    ticker="KXBTC15M-SYNTH-00",
                    ts=ts,
                    yes_bids_json=json.dumps([[0.48, 200.0]]),
                    no_bids_json=json.dumps([[0.48, 200.0]]),  # YES ask = 0.52
                    yes_best_bid=0.48,
                    yes_best_ask=0.52,
                    no_best_bid=0.48,
                    no_best_ask=0.52,
                    spread=0.04,
                )
            )

    r1 = await run_replay(engine=eng, starting_bankroll=500.0, latency_seconds=1.5, num_scenarios=1000, seed=77)
    r2 = await run_replay(engine=eng, starting_bankroll=500.0, latency_seconds=1.5, num_scenarios=1000, seed=77)

    assert r1.num_fills == r2.num_fills
    assert r1.ending_equity_singles == pytest.approx(r2.ending_equity_singles)
    assert r1.fees_paid == pytest.approx(r2.fees_paid)
    assert [(f.ts, f.side, f.contracts, f.price, f.fee) for f in r1.fills] == [
        (f.ts, f.side, f.contracts, f.price, f.fee) for f in r2.fills
    ]
    await eng.dispose()
