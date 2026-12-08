"""Live recorder capture check (65s) + Gap audit + Exact Replay Backtest on recorded data."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone

from sqlalchemy import select

from quarterline.config import settings
from quarterline.data.kalshi_client import KalshiPublicClient
from quarterline.data.perp_feed import PerpLeadLagFeed
from quarterline.data.proxy_index import ProxyIndexFeed
from quarterline.data.recorder import MarketRecorder
from quarterline.db.models import MarketRecord, OrderbookSnapshot, ProxyTick, PublicTrade
from quarterline.db.session import get_engine, init_db, session_scope
from quarterline.replay.replayer import run_replay


async def main() -> None:
    db_url = "sqlite+aiosqlite:///./data/live_capture_verify.db"
    eng = get_engine(db_url)
    await init_db(eng)

    kalshi = KalshiPublicClient()
    proxy = ProxyIndexFeed()
    perp = PerpLeadLagFeed()
    rec = MarketRecorder(kalshi, proxy, perp, engine=eng)

    await kalshi.start()
    await proxy.start()
    await perp.start()
    await rec.refresh_universe(force=True)

    duration_s = 65.0
    t_start = time.monotonic()
    while (time.monotonic() - t_start) < duration_s:
        await rec.poll_due_markets()
        await rec.poll_settlements()
        await asyncio.sleep(0.4)

    await perp.stop()
    await proxy.stop()
    await kalshi.close()

    # Audit snapshot counts and max gaps per market
    gap_report = {}
    async with session_scope(eng) as session:
        mkts = (await session.execute(select(MarketRecord))).scalars().all()
        px_cnt = len((await session.execute(select(ProxyTick))).scalars().all())
        tr_cnt = len((await session.execute(select(PublicTrade))).scalars().all())
        for m in mkts:
            obs = (
                await session.execute(
                    select(OrderbookSnapshot)
                    .where(OrderbookSnapshot.ticker == m.ticker)
                    .order_by(OrderbookSnapshot.ts)
                )
            ).scalars().all()
            gaps = []
            for a, b in zip(obs, obs[1:]):
                gaps.append((b.ts - a.ts).total_seconds())
            gap_report[m.ticker] = {
                "snapshots": len(obs),
                "max_gap_s": round(max(gaps), 2) if gaps else 0.0,
                "median_gap_s": round(sorted(gaps)[len(gaps) // 2], 2) if gaps else 0.0,
            }

    # Run exact Replay Backtest on the recorded live data
    rep = await run_replay(
        engine=eng,
        starting_bankroll=settings.starting_bankroll,
        latency_seconds=settings.sim_latency_seconds,
        num_scenarios=2000,
        seed=42,
    )

    out = {
        "capture_duration_s": duration_s,
        "discovered_series": sorted(list(rec.series.keys())),
        "proxy_ticks_recorded": px_cnt,
        "public_trades_recorded": tr_cnt,
        "gap_audit": gap_report,
        "replay_backtest": {
            "windows_replayed": rep.windows_replayed,
            "starting_bankroll": rep.starting_bankroll,
            "ending_equity_singles": round(rep.ending_equity_singles, 2),
            "ending_equity_all": round(rep.ending_equity_all, 2),
            "total_log_growth_singles": round(rep.total_log_growth_singles, 6),
            "realized_pnl_singles": round(rep.realized_pnl_singles, 2),
            "fees_paid": round(rep.fees_paid, 4),
            "num_fills": rep.num_fills,
            "taker_fills": rep.taker_fills,
            "maker_fills": rep.maker_fills,
            "brier_model": rep.brier_model,
            "brier_mkt": rep.brier_mkt,
            "brier_star": rep.brier_star,
            "per_series": rep.per_series,
        },
    }
    print(json.dumps(out, indent=2))
    await eng.dispose()


if __name__ == "__main__":
    asyncio.run(main())
