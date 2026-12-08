"""Storage hygiene retention job for free-tier PostgreSQL (Northflank Sandbox)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from quarterline.config import settings
from quarterline.db.models import OrderbookSnapshot, ProxyTick


async def run_retention_cleanup(
    session: AsyncSession,
    retention_days: int | None = None,
) -> dict[str, int]:
    """Delete raw 1s orderbook snapshots and proxy ticks older than retention_days.

    All trades, decisions, fills, settlements, model outputs, and portfolio snapshots
    are retained permanently.
    """
    days = retention_days if retention_days is not None else settings.raw_retention_days
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    res_ob = await session.execute(delete(OrderbookSnapshot).where(OrderbookSnapshot.ts < cutoff))
    res_px = await session.execute(delete(ProxyTick).where(ProxyTick.ts < cutoff))
    await session.commit()

    return {
        "orderbook_snapshots_deleted": res_ob.rowcount or 0,
        "proxy_ticks_deleted": res_px.rowcount or 0,
        "cutoff_utc": cutoff.isoformat(),
    }
