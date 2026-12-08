"""Section 4.2: Standalone nightly-review CLI.

Reads the day's recorded database metrics, diagnoses P&L and calibration, proposes up to 3
candidate challenger configs, runs each through the exact ReplayEngine, and registers ONLY
challengers that improve replay log growth into ModelRegistry (never edits champion directly).
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select

from quarterline.config import settings
from quarterline.db.models import DailyDigest, ModelRegistry, PaperFill, SettlementRecord
from quarterline.db.session import init_db, session_scope
from quarterline.llm.client import AsyncLLMHelper
from quarterline.replay.replayer import run_replay


async def run_nightly_review() -> dict[str, Any]:
    await init_db()
    since = datetime.now(timezone.utc) - timedelta(hours=24)

    async with session_scope() as session:
        fills = (await session.execute(select(PaperFill).where(PaperFill.ts >= since))).scalars().all()
        settlements = (await session.execute(select(SettlementRecord).where(SettlementRecord.settled_at >= since))).scalars().all()

    realized_pnl = sum(s.realized_pnl for s in settlements) + sum(f.realized_pnl for f in fills if f.action == "sell")
    fees_paid = sum(f.fee for f in fills)
    taker_fills = [f for f in fills if f.execution_type == "taker"]
    maker_fills = [f for f in fills if f.execution_type == "maker"]

    # Baseline replay of current champion at both standard L and 2x latency stress test (L_stress)
    baseline = await run_replay(
        starting_bankroll=settings.starting_bankroll,
        latency_seconds=settings.sim_latency_seconds,
        num_scenarios=1000,
        seed=42,
    )
    stress_lat = settings.sim_latency_seconds * 2.0
    baseline_stress = await run_replay(
        starting_bankroll=settings.starting_bankroll,
        latency_seconds=stress_lat,
        num_scenarios=1000,
        seed=42,
    )

    # Generate up to 3 structured candidate challenger parameter configs
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    candidates = [
        (f"challenger_{ts_tag}_conservative_kappa", {"kappa": 0.5, "adverse_selection_delta": 0.02}),
        (f"challenger_{ts_tag}_balanced_maker", {"kappa": 0.75, "adverse_selection_delta": 0.01}),
        (f"challenger_{ts_tag}_growth_kappa", {"kappa": 1.25, "adverse_selection_delta": 0.015}),
    ]

    evaluated: list[dict[str, Any]] = []
    registered: list[str] = []

    for ver, cfg in candidates:
        rep = await run_replay(
            starting_bankroll=settings.starting_bankroll,
            latency_seconds=settings.sim_latency_seconds,
            num_scenarios=1000,
            seed=42,
            brain_overrides=cfg,
        )
        rep_stress = await run_replay(
            starting_bankroll=settings.starting_bankroll,
            latency_seconds=stress_lat,
            num_scenarios=1000,
            seed=42,
            brain_overrides=cfg,
        )
        # Challenger must beat champion at BOTH standard L and 2x latency stress L to be registered
        improved = (
            rep.total_log_growth_singles > baseline.total_log_growth_singles + 1e-6
            and rep_stress.total_log_growth_singles > baseline_stress.total_log_growth_singles + 1e-6
        )
        evaluated.append(
            {
                "version": ver,
                "config": cfg,
                "replay_log_growth": round(rep.total_log_growth_singles, 6),
                "stress_2x_log_growth": round(rep_stress.total_log_growth_singles, 6),
                "baseline_log_growth": round(baseline.total_log_growth_singles, 6),
                "baseline_stress_2x_log_growth": round(baseline_stress.total_log_growth_singles, 6),
                "fees_paid": round(rep.fees_paid, 4),
                "num_fills": rep.num_fills,
                "registered_as_challenger": improved,
            }
        )
        if improved:
            registered.append(ver)
            async with session_scope() as session:
                existing = await session.get(ModelRegistry, ver)
                if existing is None:
                    session.add(
                        ModelRegistry(
                            version=ver,
                            role="challenger",  # NEVER edits champion directly!
                            config_json=json.dumps(cfg),
                            stats_json=json.dumps({"replay_log_growth": rep.total_log_growth_singles}),
                        )
                    )

    metrics = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "settled_count": len(settlements),
        "realized_pnl": round(realized_pnl, 4),
        "fees_paid": round(fees_paid, 4),
        "taker_fills": len(taker_fills),
        "maker_fills": len(maker_fills),
        "baseline_replay_log_growth": round(baseline.total_log_growth_singles, 6),
        "brier_model": baseline.brier_model,
        "brier_mkt": baseline.brier_mkt,
        "brier_star": baseline.brier_star,
        "candidates_evaluated": evaluated,
        "challengers_registered": registered,
    }

    llm = AsyncLLMHelper()
    digest_text = await llm.write_daily_digest(metrics)

    async with session_scope() as session:
        d_str = metrics["date"]
        existing_d = (await session.execute(select(DailyDigest).where(DailyDigest.date_str == d_str))).scalar_one_or_none()
        if existing_d is None:
            session.add(DailyDigest(date_str=d_str, summary_text=digest_text, metrics_json=json.dumps(metrics)))
        else:
            existing_d.summary_text = digest_text
            existing_d.metrics_json = json.dumps(metrics)

    return {"digest": digest_text, "metrics": metrics}


def main() -> None:
    res = asyncio.run(run_nightly_review())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
