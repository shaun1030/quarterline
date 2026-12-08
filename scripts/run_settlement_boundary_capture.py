"""Capture live 15m markets across a full close + official settlement boundary and run exact replay."""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime, timedelta, timezone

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
    db_path = "./data/settled_boundary_capture.db"
    if os.path.exists(db_path):
        os.remove(db_path)
    db_url = f"sqlite+aiosqlite:///{db_path}"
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

    # Identify earliest close_time among active markets
    now_utc = datetime.now(timezone.utc)
    close_times = [m["close_time"] for m in rec.active_markets.values() if m.get("close_time") and m["close_time"] > now_utc]
    target_close = min(close_times) if close_times else (now_utc + timedelta(minutes=3))
    target_tickers = {
        tkr for tkr, m in rec.active_markets.items() if m.get("close_time") == target_close
    }

    # Capture through target_close + wait up to 120s for official Kalshi settlements
    settled_seen: dict[str, dict] = {}
    hard_deadline = target_close + timedelta(seconds=120)

    while datetime.now(timezone.utc) < hard_deadline:
        await rec.poll_due_markets()
        newly_settled = await rec.poll_settlements()
        for sm in newly_settled:
            settled_seen[sm["ticker"]] = {
                "result": sm["result"],
                "expiration_value": sm["expiration_value"],
            }
        # Stop early once all target_tickers have officially settled
        if target_tickers and target_tickers.issubset(settled_seen.keys()):
            break
        await asyncio.sleep(0.35)

    await perp.stop()
    await proxy.stop()
    await kalshi.close()

    # Audit final-2-minute gaps (<5s acceptance check) and basis errors
    final_2m_gaps = {}
    async with session_scope(eng) as session:
        mkts = (await session.execute(select(MarketRecord))).scalars().all()
        px_cnt = len((await session.execute(select(ProxyTick))).scalars().all())
        tr_cnt = len((await session.execute(select(PublicTrade))).scalars().all())
        for m in mkts:
            if m.ticker not in target_tickers:
                continue
            ct = m.close_time if m.close_time.tzinfo else m.close_time.replace(tzinfo=timezone.utc)
            win_start = ct - timedelta(seconds=120)
            obs = (
                await session.execute(
                    select(OrderbookSnapshot)
                    .where(OrderbookSnapshot.ticker == m.ticker, OrderbookSnapshot.ts >= win_start, OrderbookSnapshot.ts <= ct)
                    .order_by(OrderbookSnapshot.ts)
                )
            ).scalars().all()
            gaps = [(b.ts - a.ts).total_seconds() for a, b in zip(obs, obs[1:])]
            final_2m_gaps[m.ticker] = {
                "final_2m_snapshots": len(obs),
                "max_gap_s": round(max(gaps), 2) if gaps else 0.0,
                "median_gap_s": round(sorted(gaps)[len(gaps) // 2], 2) if gaps else 0.0,
                "result": m.result,
                "expiration_value": m.expiration_value,
            }

    rep = await run_replay(
        engine=eng,
        starting_bankroll=settings.starting_bankroll,
        latency_seconds=settings.sim_latency_seconds,
        num_scenarios=2000,
        seed=42,
    )

    out = {
        "target_close_utc": target_close.isoformat(),
        "settled_count": len(settled_seen),
        "target_markets_count": len(target_tickers),
        "proxy_ticks_recorded": px_cnt,
        "public_trades_recorded": tr_cnt,
        "final_2m_gap_audit": final_2m_gaps,
        "replay_backtest": {
            "windows_replayed": rep.windows_replayed,
            "starting_bankroll": rep.starting_bankroll,
            "ending_equity_singles": round(rep.ending_equity_singles, 2),
            "ending_equity_all": round(rep.ending_equity_all, 2),
            "total_log_growth_singles": round(rep.total_log_growth_singles, 6),
            "realized_pnl_singles": round(rep.realized_pnl_singles, 2),
            "realized_pnl_combos": round(rep.realized_pnl_combos, 2),
            "fees_paid": round(rep.fees_paid, 4),
            "num_fills": rep.num_fills,
            "taker_fills": rep.taker_fills,
            "maker_fills": rep.maker_fills,
            "brier_model": round(rep.brier_model, 5) if rep.brier_model is not None else None,
            "brier_mkt": round(rep.brier_mkt, 5) if rep.brier_mkt is not None else None,
            "brier_star": round(rep.brier_star, 5) if rep.brier_star is not None else None,
            "per_series": rep.per_series,
        },
    }
    print(json.dumps(out, indent=2))
    await eng.dispose()


if __name__ == "__main__":
    asyncio.run(main())
