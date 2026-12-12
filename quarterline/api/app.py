"""FastAPI + SSE dashboard backend with DASHBOARD_PASSWORD auth and static SPA serving."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import hmac
import io
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import desc, func, select

from quarterline.config import settings
from quarterline.db.models import (
    AnomalyLog,
    BotState,
    ComboQuoteInput,
    ComboRecord,
    DailyDigest,
    DecisionRecord,
    MarketRecord,
    ModelOutput,
    ModelRegistry,
    OrderbookSnapshot,
    PaperFill,
    PortfolioSnapshot,
    PromotionLog,
    ProxyTick,
    PublicTrade,
    SeriesMeta,
    SettlementRecord,
)
from quarterline.db.session import init_db, session_scope

app = FastAPI(title="QUARTERLINE Paper Trading Dashboard API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _auth_token() -> str:
    return hashlib.sha256(f"ql:{settings.dashboard_password}".encode()).hexdigest()


def verify_auth(
    request: Request,
    x_dashboard_password: str | None = Header(default=None),
    token: str | None = Query(default=None),
) -> None:
    if not settings.dashboard_password:
        return
    cookie_tok = request.cookies.get("ql_auth")
    expected = _auth_token()
    if cookie_tok and hmac.compare_digest(cookie_tok, expected):
        return
    if token and hmac.compare_digest(token, expected):
        return
    if x_dashboard_password and hmac.compare_digest(x_dashboard_password, settings.dashboard_password):
        return
    raise HTTPException(status_code=401, detail="Authentication required")


class LoginPayload(BaseModel):
    password: str


class ComboQuotePayload(BaseModel):
    legs: list[dict[str, str]]
    model_fair_prob: float
    observed_price: float


@app.on_event("startup")
async def _startup() -> None:
    await init_db()


@app.post("/api/auth/login")
async def login(payload: LoginPayload, response: Response) -> dict[str, Any]:
    if not hmac.compare_digest(payload.password, settings.dashboard_password):
        raise HTTPException(status_code=401, detail="Invalid password")
    tok = _auth_token()
    response.set_cookie(
        key="ql_auth",
        value=tok,
        httponly=True,
        samesite="lax",
        max_age=86400 * 14,
    )
    return {"ok": True, "token": tok}


@app.get("/api/auth/status")
async def auth_status(request: Request) -> dict[str, Any]:
    cookie_tok = request.cookies.get("ql_auth")
    authed = bool(
        not settings.dashboard_password
        or (cookie_tok and hmac.compare_digest(cookie_tok, _auth_token()))
    )
    return {"authenticated": authed, "paper_mode": True}


async def _load_bot_state(key: str) -> dict[str, Any]:
    async with session_scope() as session:
        row = await session.get(BotState, key)
        if row and row.value_json:
            return json.loads(row.value_json)
    return {}


@app.get("/api/portfolio", dependencies=[Depends(verify_auth)])
async def get_portfolio(
    range_key: str = Query(default="1D", pattern="^(LIVE|1H|1D|1W|1M|ALL)$"),
) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    deltas = {
        "LIVE": timedelta(minutes=10),
        "1H": timedelta(hours=1),
        "1D": timedelta(days=1),
        "1W": timedelta(weeks=1),
        "1M": timedelta(days=30),
        "ALL": timedelta(days=3650),
    }
    since = now - deltas[range_key]

    ledger_state = await _load_bot_state("ledger")
    brain_state = await _load_bot_state("brain")

    async with session_scope() as session:
        snaps = (
            await session.execute(
                select(PortfolioSnapshot)
                .where(PortfolioSnapshot.ts >= since)
                .order_by(PortfolioSnapshot.ts)
            )
        ).scalars().all()

        # Fetch latest orderbook & sparkline for each open position
        open_positions = []
        for pos in ledger_state.get("positions", []):
            tkr = pos["ticker"]
            mkt = await session.get(MarketRecord, tkr)
            obs = (
                await session.execute(
                    select(OrderbookSnapshot)
                    .where(OrderbookSnapshot.ticker == tkr)
                    .order_by(desc(OrderbookSnapshot.ts))
                    .limit(20)
                )
            ).scalars().all()
            latest_ob = obs[0] if obs else None
            raw_bid = (
                (latest_ob.yes_best_bid if pos["side"] == "yes" else latest_ob.no_best_bid)
                if latest_ob
                else None
            )
            opp_bid = (
                (latest_ob.no_best_bid if pos["side"] == "yes" else latest_ob.yes_best_bid)
                if latest_ob
                else None
            )
            contracts = float(pos["contracts"])
            avg_entry = float(pos["avg_entry"])
            fees = float(pos.get("fees_paid", 0.0))
            rem_s = 0.0
            if mkt and mkt.close_time:
                ct = mkt.close_time if mkt.close_time.tzinfo else mkt.close_time.replace(tzinfo=timezone.utc)
                rem_s = max(0.0, (ct - now).total_seconds())
            # Strict liquidation mark-to-market: if the latest orderbook (live OR closed awaiting
            # settlement) has active opposing bids while our side has $0.00 bid, mark at $0.00.
            # Otherwise prefer persisted last_known_bid before falling back to avg_entry.
            persisted_lkb = pos.get("last_known_bid")
            if raw_bid is not None and raw_bid > 0:
                bid = float(raw_bid)
            elif latest_ob is not None and opp_bid is not None and opp_bid > 0:
                bid = 0.0
            elif persisted_lkb is not None:
                bid = float(persisted_lkb)
            else:
                bid = avg_entry
            val = contracts * bid
            cost = contracts * avg_entry + fees
            upnl = val - cost
            upnl_pct = (upnl / cost) if cost > 0 else 0.0
            spark = [
                round((o.yes_best_bid if pos["side"] == "yes" else o.no_best_bid) or 0.0, 4)
                for o in reversed(obs)
            ]
            open_positions.append(
                {
                    "ticker": tkr,
                    "series_ticker": pos["series_ticker"],
                    "title": mkt.title if mkt else tkr,
                    "side": pos["side"],
                    "contracts": round(contracts, 2),
                    "avg_entry": round(avg_entry, 4),
                    "current_bid": round(bid, 4),
                    "value": round(val, 2),
                    "unrealized_pnl": round(upnl, 2),
                    "unrealized_pnl_pct": round(upnl_pct * 100.0, 2),
                    "seconds_remaining": round(rem_s, 1),
                    "sparkline": spark,
                }
            )

    starting_bankroll = float(ledger_state.get("starting_bankroll", settings.starting_bankroll))
    cash = float(ledger_state.get("cash", starting_bankroll))
    combo_cash_delta = float(ledger_state.get("combo_cash_delta", 0.0))
    open_val = sum(p["value"] for p in open_positions)
    realized_singles = float(ledger_state.get("realized_pnl_singles", 0.0))
    realized_combos = float(ledger_state.get("realized_pnl_combos", 0.0))
    fees_paid = float(ledger_state.get("fees_paid_singles", 0.0)) + float(ledger_state.get("fees_paid_combos", 0.0))
    wins = int(ledger_state.get("wins", 0))
    losses = int(ledger_state.get("losses", 0))
    win_rate = (wins / (wins + losses)) if (wins + losses) > 0 else 0.0
    kappa = float(brain_state.get("bandit", {}).get("active_kappa", 1.25))

    combos_val = sum(float(c["contracts"]) * float(c.get("current_exit_value", 0.0)) for c in ledger_state.get("combos", []))
    # Exact ledger parity: self.cash is strictly singles-only; combos live in combo_cash_delta + combos_val
    equity_singles = cash + open_val
    equity_all = cash + combo_cash_delta + open_val + combos_val

    def _clean_snap(s: PortfolioSnapshot) -> dict[str, Any]:
        eq_s = float(s.total_equity_singles)
        eq_a = float(s.total_equity_all)
        open_b = float(s.open_value_bid or 0.0)
        realized_s = float(s.realized_pnl_singles or 0.0)
        expected_flat = starting_bankroll + realized_s
        # Heal legacy pre-d76aa9f zombie-cash snapshots where open_value_bid == 0
        # but locked cash made equity_singles plummet way below starting_bankroll + realized_pnl.
        if open_b < 0.01 and abs(eq_s - expected_flat) > 5.0:
            delta_fix = expected_flat - eq_s
            eq_s = expected_flat
            eq_a = eq_a + delta_fix
        return {
            "ts": (s.ts if s.ts.tzinfo else s.ts.replace(tzinfo=timezone.utc)).isoformat(),
            "equity_singles": round(eq_s, 2),
            "equity_all": round(eq_a, 2),
            "cash": round(float(s.cash), 2),
        }

    raw_curve = [_clean_snap(s) for s in snaps]
    # Downsample long ranges smoothly (max 300 points) while always preserving endpoints
    if len(raw_curve) > 300:
        step = (len(raw_curve) - 1) / 298.0
        curve = [raw_curve[0]] + [raw_curve[int(round(i * step))] for i in range(1, 299)] + [raw_curve[-1]]
    else:
        curve = raw_curve

    # Always append the live current point so the chart right edge matches Portfolio Value exactly
    live_pt = {
        "ts": now.isoformat(),
        "equity_singles": round(equity_singles, 2),
        "equity_all": round(equity_all, 2),
        "cash": round(cash, 2),
    }
    if not curve:
        curve = [live_pt]
    elif curve[-1]["equity_singles"] != live_pt["equity_singles"] or curve[-1]["equity_all"] != live_pt["equity_all"]:
        curve.append(live_pt)

    # Deposit-adjusted window P&L: detect one-time capital deposits inside the selected range
    # (step equity jump >= $95 with negligible realized P&L / open-value change) so top-ups
    # never inflate day_change or day_change_pct as fake trading profit.
    in_window_deposits = 0.0
    for idx in range(1, len(snaps)):
        prev_s, cur_s = snaps[idx - 1], snaps[idx]
        d_eq = float(cur_s.total_equity_singles) - float(prev_s.total_equity_singles)
        d_real = float(cur_s.realized_pnl_singles or 0.0) - float(prev_s.realized_pnl_singles or 0.0)
        d_open = float(cur_s.open_value_bid or 0.0) - float(prev_s.open_value_bid or 0.0)
        if d_eq >= 95.0 and abs(d_real) < 50.0 and abs(d_open) < 50.0:
            in_window_deposits += round(d_eq - d_real, 2)

    start_ref_singles = float(curve[0]["equity_singles"]) if curve else starting_bankroll
    start_ref_all = float(curve[0]["equity_all"]) if curve else starting_bankroll
    adj_base_singles = start_ref_singles + in_window_deposits
    adj_base_all = start_ref_all + in_window_deposits
    day_change = equity_singles - adj_base_singles
    day_change_pct = (day_change / adj_base_singles * 100.0) if adj_base_singles > 0 else 0.0
    day_change_all = equity_all - adj_base_all
    day_change_all_pct = (day_change_all / adj_base_all * 100.0) if adj_base_all > 0 else 0.0

    return {
        "range_key": range_key,
        "starting_bankroll": starting_bankroll,
        "cash": round(cash, 2),
        "cash_all": round(cash + combo_cash_delta, 2),
        "open_positions_value": round(open_val, 2),
        "open_positions_value_all": round(open_val + combos_val, 2),
        "equity_singles": round(equity_singles, 2),
        "equity_all": round(equity_all, 2),
        "day_change": round(day_change, 2),
        "day_change_pct": round(day_change_pct, 2),
        "day_change_all": round(day_change_all, 2),
        "day_change_all_pct": round(day_change_all_pct, 2),
        "realized_pnl_singles": round(realized_singles, 2),
        "realized_pnl_all": round(realized_singles + realized_combos, 2),
        "fees_paid": round(fees_paid, 2),
        "win_rate": round(win_rate * 100.0, 1),
        "wins": wins,
        "losses": losses,
        "kappa": kappa,
        "open_positions": open_positions,
        "equity_curve": curve,
    }


CORE_CATEGORIES = ["Weather", "Sports", "Crypto (Hourly/Daily)", "Financials"]
CATEGORY_ORDER = ["Weather", "Sports", "Crypto (Hourly/Daily)", "Financials", "Crypto (15m)", "Other"]


def _classify_category(series_ticker: str, sm: SeriesMeta | None = None) -> str:
    """Classify a Kalshi series into a human-readable dashboard category."""
    mode = (sm.model_mode or "").lower() if sm else ""
    if mode == "weather_ensemble":
        return "Weather"
    if mode == "sports_consensus":
        return "Sports"
    if mode == "financials_horizon":
        return "Financials"
    if mode == "crypto_horizon":
        return "Crypto (Hourly/Daily)"
    if mode == "settlement_kernel":
        return "Crypto (15m)"

    st = (series_ticker or "").upper()
    sm_cat = (sm.category or "").lower() if sm else ""
    sm_und = (sm.underlying or "").upper() if sm else ""

    if (st.startswith(("KXHIGH", "KXLOW", "HIGH", "LOWT")) and "INFLATION" not in st) or sm_cat in (
        "weather",
        "climate",
        "climate and weather",
    ):
        return "Weather"
    if st.startswith(("KXNBA", "KXNFL", "KXNHL", "KXMLB", "KXMMA", "KXUFC", "KXNCAA", "KXPGA", "KXATP", "KXWTA", "KXMLS", "KXEPL")) or sm_cat == "sports":
        return "Sports"
    if (
        st.startswith(("KXINX", "KXNASDAQ", "KXNDX", "KXSPX", "KXDOW", "KXFED", "KXCPI", "KXPCE", "KXTNOTE", "KXUSD"))
        or sm_und in ("SPX", "NDX", "INX", "NASDAQ100")
        or sm_cat in ("financials", "economics")
    ):
        return "Financials"
    if st.endswith("15M"):
        return "Crypto (15m)"
    if st.startswith(("KXBTC", "KXETH", "KXSOL", "KXXRP", "KXDOGE", "KXADA", "KXBNB", "KXAVAX", "KXLINK")) or sm_cat == "crypto":
        return "Crypto (Hourly/Daily)"
    return "Other"


@app.get("/api/markets", dependencies=[Depends(verify_auth)])
async def list_markets_api(sort: str = Query(default="next_to_close")) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    ledger_state = await _load_bot_state("ledger")
    held_tickers = {p["ticker"] for p in ledger_state.get("positions", []) if float(p.get("contracts", 0)) > 0}

    async with session_scope() as session:
        series_rows = (await session.execute(select(SeriesMeta))).scalars().all()
        s_map = {s.series_ticker: s for s in series_rows}
        mkts = (
            await session.execute(select(MarketRecord).order_by(desc(MarketRecord.close_time)).limit(100))
        ).scalars().all()

        items = []
        for m in mkts:
            ob = (
                await session.execute(
                    select(OrderbookSnapshot)
                    .where(OrderbookSnapshot.ticker == m.ticker)
                    .order_by(desc(OrderbookSnapshot.ts))
                    .limit(1)
                )
            ).scalar_one_or_none()
            ct = m.close_time if m.close_time.tzinfo else m.close_time.replace(tzinfo=timezone.utc)
            rem = (ct - now).total_seconds()
            sm = s_map.get(m.series_ticker)
            yes_price = ob.yes_best_ask if (ob and ob.yes_best_ask is not None) else (ob.last_price if ob else None)
            items.append(
                {
                    "ticker": m.ticker,
                    "series_ticker": m.series_ticker,
                    "coin": sm.underlying if sm else m.series_ticker,
                    "category": _classify_category(m.series_ticker, sm),
                    "model_mode": sm.model_mode if sm else "unknown",
                    "title": m.title,
                    "status": m.status,
                    "result": m.result,
                    "floor_strike": m.floor_strike,
                    "open_time": m.open_time.isoformat(),
                    "close_time": ct.isoformat(),
                    "seconds_remaining": round(max(0.0, rem), 1),
                    "is_live": rem > 0 and m.result is None,
                    "yes_price": round(yes_price, 4) if yes_price is not None else None,
                    "yes_bid": round(ob.yes_best_bid, 4) if (ob and ob.yes_best_bid is not None) else None,
                    "yes_ask": round(ob.yes_best_ask, 4) if (ob and ob.yes_best_ask is not None) else None,
                    "volume": round(ob.volume_fp, 2) if ob else 0.0,
                    "bot_holds": m.ticker in held_tickers,
                }
            )

    if sort == "next_to_close":
        live = sorted([x for x in items if x["is_live"]], key=lambda x: x["seconds_remaining"])
        closed = [x for x in items if not x["is_live"]]
        items = live + closed

    return {"markets": items}


@app.get("/api/markets/{ticker}", dependencies=[Depends(verify_auth)])
async def get_market_detail(ticker: str) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    async with session_scope() as session:
        mkt = await session.get(MarketRecord, ticker)
        if mkt is None:
            raise HTTPException(status_code=404, detail="Market not found")
        sm = await session.get(SeriesMeta, mkt.series_ticker)
        obs = (
            await session.execute(
                select(OrderbookSnapshot)
                .where(OrderbookSnapshot.ticker == ticker)
                .order_by(OrderbookSnapshot.ts)
                .limit(500)
            )
        ).scalars().all()
        trades = (
            await session.execute(
                select(PublicTrade)
                .where(PublicTrade.ticker == ticker)
                .order_by(desc(PublicTrade.ts))
                .limit(50)
            )
        ).scalars().all()
        model_outs = (
            await session.execute(
                select(ModelOutput)
                .where(ModelOutput.ticker == ticker)
                .order_by(desc(ModelOutput.ts))
                .limit(1)
            )
        ).scalar_one_or_none()
        last_dec = (
            await session.execute(
                select(DecisionRecord)
                .where(DecisionRecord.ticker == ticker)
                .order_by(desc(DecisionRecord.ts))
                .limit(1)
            )
        ).scalar_one_or_none()
        fills = (
            await session.execute(
                select(PaperFill)
                .where(PaperFill.ticker == ticker)
                .order_by(PaperFill.ts)
            )
        ).scalars().all()
        settlement = (
            await session.execute(select(SettlementRecord).where(SettlementRecord.ticker == ticker))
        ).scalar_one_or_none()

        ot = mkt.open_time if mkt.open_time.tzinfo else mkt.open_time.replace(tzinfo=timezone.utc)
        ct = mkt.close_time if mkt.close_time.tzinfo else mkt.close_time.replace(tzinfo=timezone.utc)
        coin = sm.underlying if sm else None
        proxy_series = []
        if coin:
            px_rows = (
                await session.execute(
                    select(ProxyTick)
                    .where(ProxyTick.coin == coin, ProxyTick.ts >= ot - timedelta(minutes=2), ProxyTick.ts <= ct + timedelta(minutes=1))
                    .order_by(ProxyTick.ts)
                    .limit(600)
                )
            ).scalars().all()
            proxy_series = [
                {
                    "ts": (p.ts if p.ts.tzinfo else p.ts.replace(tzinfo=timezone.utc)).isoformat(),
                    "proxy_price": round(p.proxy_price, 4),
                    "perp_price": round(p.perp_price, 4) if p.perp_price else None,
                    "in_60s_window": (ct - timedelta(seconds=60)) <= (p.ts if p.ts.tzinfo else p.ts.replace(tzinfo=timezone.utc)) <= ct,
                }
                for p in px_rows
            ]

    latest_ob = obs[-1] if obs else None
    yes_bids = json.loads(latest_ob.yes_bids_json) if latest_ob else []
    no_bids = json.loads(latest_ob.no_bids_json) if latest_ob else []

    price_chart = [
        {
            "ts": (o.ts if o.ts.tzinfo else o.ts.replace(tzinfo=timezone.utc)).isoformat(),
            "yes_bid": o.yes_best_bid,
            "yes_ask": o.yes_best_ask,
            "yes_mid": (
                round(0.5 * (o.yes_best_bid + o.yes_best_ask), 4)
                if (o.yes_best_bid is not None and o.yes_best_ask is not None)
                else o.last_price
            ),
        }
        for o in obs
    ]

    bot_view = None
    if model_outs:
        p_s = model_outs.p_star
        ne = max(2.0, model_outs.n_eff)
        std_post = (p_s * (1.0 - p_s) / (ne + 1.0)) ** 0.5
        bot_view = {
            "p_model": round(model_outs.p_model, 4),
            "p_mkt": round(model_outs.p_mkt, 4),
            "p_star": round(p_s, 4),
            "posterior_low": round(max(0.0, p_s - 1.96 * std_post), 4),
            "posterior_high": round(min(1.0, p_s + 1.96 * std_post), 4),
            "n_eff": round(ne, 1),
            "expected_log_growth": round(model_outs.expected_log_growth, 6),
            "sigma": model_outs.sigma,
            "nu": round(model_outs.nu, 2),
            "reason": last_dec.reason if last_dec else "",
        }

    return {
        "market": {
            "ticker": mkt.ticker,
            "series_ticker": mkt.series_ticker,
            "coin": coin,
            "title": mkt.title,
            "status": mkt.status,
            "result": mkt.result,
            "expiration_value": mkt.expiration_value,
            "floor_strike": mkt.floor_strike,
            "open_time": ot.isoformat(),
            "close_time": ct.isoformat(),
            "window_60s_start": (ct - timedelta(seconds=60)).isoformat(),
            "seconds_remaining": round(max(0.0, (ct - now).total_seconds()), 1),
        },
        "orderbook": {
            "yes_bids": yes_bids[:10],
            "no_bids": no_bids[:10],
            "spread": latest_ob.spread if latest_ob else None,
        },
        "price_chart": price_chart,
        "underlying_chart": proxy_series,
        "trades": [
            {
                "trade_id": t.trade_id,
                "ts": (t.ts if t.ts.tzinfo else t.ts.replace(tzinfo=timezone.utc)).isoformat(),
                "yes_price": t.yes_price,
                "no_price": t.no_price,
                "count": t.count,
                "taker_side": t.taker_side,
            }
            for t in trades
        ],
        "bot_view": bot_view,
        "bot_fills": [
            {
                "ts": (f.ts if f.ts.tzinfo else f.ts.replace(tzinfo=timezone.utc)).isoformat(),
                "side": f.side,
                "action": f.action,
                "execution_type": f.execution_type,
                "contracts": round(f.contracts, 2),
                "price": round(f.price, 4),
                "fee": round(f.fee, 4),
                "realized_pnl": round(f.realized_pnl, 4),
                "reason": f.reason,
            }
            for f in fills
        ],
        "settlement": (
            {
                "result": settlement.result,
                "official_value": settlement.official_value,
                "proxy_60s_avg": settlement.proxy_60s_avg,
                "payout": round(settlement.payout, 2),
                "realized_pnl": round(settlement.realized_pnl, 2),
            }
            if settlement
            else None
        ),
    }


@app.get("/api/activity", dependencies=[Depends(verify_auth)])
async def get_activity(limit: int = Query(default=100, le=500)) -> dict[str, Any]:
    async with session_scope() as session:
        decs = (
            await session.execute(select(DecisionRecord).order_by(desc(DecisionRecord.ts)).limit(limit))
        ).scalars().all()
        fills = (
            await session.execute(select(PaperFill).order_by(desc(PaperFill.ts)).limit(limit))
        ).scalars().all()
        setts = (
            await session.execute(select(SettlementRecord).order_by(desc(SettlementRecord.settled_at)).limit(50))
        ).scalars().all()
        promos = (
            await session.execute(select(PromotionLog).order_by(desc(PromotionLog.ts)).limit(20))
        ).scalars().all()

    events: list[dict[str, Any]] = []
    for f in fills:
        events.append(
            {
                "ts": f.ts.isoformat(),
                "type": "fill",
                "ticker": f.ticker,
                "title": f"{f.execution_type.upper()} {f.action.upper()} {f.side.upper()} {f.contracts:.2f} @ ${f.price:.3f}",
                "detail": f.reason or f"Fee ${f.fee:.2f}",
                "estimated": f.estimated,
            }
        )
    for d in decs:
        if d.action_type == "hold":
            continue
        events.append(
            {
                "ts": d.ts.isoformat(),
                "type": "decision",
                "ticker": d.ticker,
                "title": f"{d.action_type} {d.contracts:.2f} (κ={d.kappa:.2f})",
                "detail": d.reason,
                "estimated": d.estimated,
            }
        )
    for s in setts:
        events.append(
            {
                "ts": s.settled_at.isoformat(),
                "type": "settlement",
                "ticker": s.ticker,
                "title": f"SETTLED {s.result.upper()} (P&L ${s.realized_pnl:+.2f})",
                "detail": f"Official: {s.official_value} | Payout: ${s.payout:.2f}",
                "estimated": s.estimated,
            }
        )
    for p in promos:
        events.append(
            {
                "ts": p.ts.isoformat(),
                "type": "promotion",
                "ticker": p.new_champion,
                "title": f"PROMOTED {p.new_champion} over {p.old_champion}",
                "detail": f"Shared windows: {p.shared_windows}, p={p.p_value:.4f}",
                "estimated": False,
            }
        )
    events.sort(key=lambda x: x["ts"], reverse=True)
    return {"events": events[:limit]}


@app.get("/api/history", dependencies=[Depends(verify_auth)])
async def get_history(series: str | None = None) -> dict[str, Any]:
    async with session_scope() as session:
        q = select(PaperFill).order_by(desc(PaperFill.ts)).limit(500)
        cnt_q = select(func.count(PaperFill.id))
        taker_q = select(func.count(PaperFill.id)).where(PaperFill.execution_type == "taker")
        maker_q = select(func.count(PaperFill.id)).where(PaperFill.execution_type == "maker")
        combo_q = select(func.count(PaperFill.id)).where(PaperFill.execution_type == "combo")
        if series:
            q = q.where(PaperFill.series_ticker == series)
            cnt_q = cnt_q.where(PaperFill.series_ticker == series)
            taker_q = taker_q.where(PaperFill.series_ticker == series)
            maker_q = maker_q.where(PaperFill.series_ticker == series)
            combo_q = combo_q.where(PaperFill.series_ticker == series)
        fills = (await session.execute(q)).scalars().all()
        total_trades = int((await session.execute(cnt_q)).scalar() or 0)
        taker_trades = int((await session.execute(taker_q)).scalar() or 0)
        maker_trades = int((await session.execute(maker_q)).scalar() or 0)
        combo_trades = int((await session.execute(combo_q)).scalar() or 0)
        setts = {
            s.ticker: s
            for s in (await session.execute(select(SettlementRecord))).scalars().all()
        }

    rows = []
    for f in fills:
        s = setts.get(f.ticker)
        rows.append(
            {
                "id": f.id,
                "ts": f.ts.isoformat(),
                "ticker": f.ticker,
                "series_ticker": f.series_ticker,
                "side": f.side,
                "action": f.action,
                "execution_type": f.execution_type,
                "contracts": round(f.contracts, 2),
                "price": round(f.price, 4),
                "fee": round(f.fee, 4),
                "realized_pnl": round(f.realized_pnl if f.action == "sell" else (s.realized_pnl if s else 0.0), 4),
                "result": s.result if s else "open",
                "estimated": f.estimated,
                "reason": f.reason,
            }
        )
    return {
        "total_trades": total_trades,
        "taker_trades": taker_trades,
        "maker_trades": maker_trades,
        "combo_trades": combo_trades,
        "rows": rows,
    }


@app.get("/api/history/export.csv", dependencies=[Depends(verify_auth)])
async def export_history_csv() -> StreamingResponse:
    data = await get_history()
    buf = io.StringIO()
    cols = ["id", "ts", "ticker", "series_ticker", "side", "action", "execution_type", "contracts", "price", "fee", "realized_pnl", "result", "estimated", "reason"]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for r in data["rows"]:
        writer.writerow(r)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=quarterline_history.csv"},
    )


@app.get("/api/combos", dependencies=[Depends(verify_auth)])
async def get_combos() -> dict[str, Any]:
    brain_state = await _load_bot_state("brain")
    ce = brain_state.get("combo_estimator", {"markup_v": settings.combo_initial_markup, "n_quotes": 0})
    async with session_scope() as session:
        combos = (await session.execute(select(ComboRecord).order_by(desc(ComboRecord.ts)).limit(100))).scalars().all()
        quotes = (await session.execute(select(ComboQuoteInput).order_by(desc(ComboQuoteInput.ts)).limit(50))).scalars().all()

    return {
        "markup_v": round(float(ce.get("markup_v", settings.combo_initial_markup)), 4),
        "n_quotes": int(ce.get("n_quotes", 0)),
        "combos": [
            {
                "id": c.id,
                "ts": c.ts.isoformat(),
                "legs": json.loads(c.legs_json),
                "contracts": round(c.contracts, 2),
                "entry_price": round(c.entry_price, 4),
                "current_exit_value": round(c.current_exit_value, 4),
                "markup_v": c.markup_v,
                "status": c.status,
                "realized_pnl": round(c.realized_pnl, 2),
                "estimated": True,
            }
            for c in combos
        ],
        "quote_inputs": [
            {
                "id": q.id,
                "ts": q.ts.isoformat(),
                "legs": json.loads(q.legs_json),
                "model_fair_prob": q.model_fair_prob,
                "observed_price": q.observed_price,
                "implied_v": round(q.implied_v, 4),
            }
            for q in quotes
        ],
    }


@app.post("/api/combos/quote", dependencies=[Depends(verify_auth)])
async def submit_combo_quote(payload: ComboQuotePayload) -> dict[str, Any]:
    if payload.model_fair_prob <= 0.001 or payload.observed_price <= 0:
        raise HTTPException(status_code=400, detail="Invalid quote values")
    implied_v = max(0.0, min(0.50, (payload.observed_price / payload.model_fair_prob) - 1.0))

    async with session_scope() as session:
        session.add(
            ComboQuoteInput(
                legs_json=json.dumps(payload.legs),
                model_fair_prob=payload.model_fair_prob,
                observed_price=payload.observed_price,
                implied_v=implied_v,
            )
        )
        brain_row = await session.get(BotState, "brain")
        if brain_row and brain_row.value_json:
            bs = json.loads(brain_row.value_json)
            ce = bs.setdefault("combo_estimator", {"markup_v": settings.combo_initial_markup, "n_quotes": 0})
            n_q = int(ce.get("n_quotes", 0))
            alpha = 0.25 if n_q > 3 else 0.50
            new_v = (1.0 - alpha) * float(ce.get("markup_v", settings.combo_initial_markup)) + alpha * implied_v
            ce["markup_v"] = new_v
            ce["n_quotes"] = n_q + 1
            brain_row.value_json = json.dumps(bs)
            brain_row.updated_at = datetime.now(timezone.utc)
        else:
            new_v = implied_v

    return {"ok": True, "implied_v": round(implied_v, 4), "updated_markup_v": round(new_v, 4)}


@app.get("/api/performance", dependencies=[Depends(verify_auth)])
async def get_performance() -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    ledger_state = await _load_bot_state("ledger")
    async with session_scope() as session:
        series_rows = (await session.execute(select(SeriesMeta))).scalars().all()
        s_map = {s.series_ticker: s for s in series_rows}
        live_mkts = (
            await session.execute(
                select(MarketRecord).where(MarketRecord.close_time > now, MarketRecord.result.is_(None))
            )
        ).scalars().all()
        fills = (await session.execute(select(PaperFill).where(PaperFill.estimated == False))).scalars().all()  # noqa: E712
        setts = (await session.execute(select(SettlementRecord).where(SettlementRecord.estimated == False))).scalars().all()  # noqa: E712

    by_series: dict[str, dict[str, float]] = {}
    by_category: dict[str, dict[str, float]] = {
        cat: {
            "active_markets": 0,
            "open_positions": 0,
            "fills": 0,
            "windows": 0,
            "wins": 0,
            "losses": 0,
            "pnl": 0.0,
            "fees": 0.0,
            "log_growth": 0.0,
        }
        for cat in CORE_CATEGORIES
    }

    def _cat_entry(series_ticker: str) -> dict[str, float]:
        cat = _classify_category(series_ticker, s_map.get(series_ticker))
        return by_category.setdefault(
            cat,
            {
                "active_markets": 0,
                "open_positions": 0,
                "fills": 0,
                "windows": 0,
                "wins": 0,
                "losses": 0,
                "pnl": 0.0,
                "fees": 0.0,
                "log_growth": 0.0,
            },
        )

    for m in live_mkts:
        _cat_entry(m.series_ticker)["active_markets"] += 1

    for pos in ledger_state.get("positions", []):
        if float(pos.get("contracts", 0)) > 0:
            _cat_entry(pos.get("series_ticker", ""))["open_positions"] += 1

    by_hour: dict[int, float] = {h: 0.0 for h in range(24)}
    taker_pnl, maker_pnl, taker_fees, maker_fees = 0.0, 0.0, 0.0, 0.0
    # Track taker vs maker entry volume per ticker so settlement P&L is attributed accurately
    entry_vol_by_ticker: dict[str, dict[str, float]] = {}

    for f in fills:
        entry = by_series.setdefault(f.series_ticker, {"pnl": 0.0, "log_growth": 0.0, "fees": 0.0, "windows": 0})
        entry["fees"] += f.fee
        ce = _cat_entry(f.series_ticker)
        ce["fills"] += 1
        ce["fees"] += f.fee
        if f.action == "buy":
            ev = entry_vol_by_ticker.setdefault(f.ticker, {"taker": 0.0, "maker": 0.0})
            if f.execution_type in ("taker", "maker"):
                ev[f.execution_type] += float(f.contracts or 0.0)
        if f.action == "sell" and f.realized_pnl:
            ce["pnl"] += f.realized_pnl
            entry["pnl"] += f.realized_pnl
        if f.execution_type == "taker":
            taker_pnl += f.realized_pnl
            taker_fees += f.fee
        elif f.execution_type == "maker":
            maker_pnl += f.realized_pnl
            maker_fees += f.fee

    for s in setts:
        st = s.series_ticker
        entry = by_series.setdefault(st, {"pnl": 0.0, "log_growth": 0.0, "fees": 0.0, "windows": 0})
        entry["pnl"] += s.realized_pnl
        entry["log_growth"] += s.window_log_return
        entry["windows"] += 1
        by_hour[s.settled_at.hour] += s.realized_pnl

        ce = _cat_entry(st)
        ce["pnl"] += s.realized_pnl
        ce["log_growth"] += s.window_log_return
        ce["windows"] += 1
        if s.realized_pnl > 0:
            ce["wins"] += 1
        elif s.realized_pnl < 0:
            ce["losses"] += 1

        ev = entry_vol_by_ticker.get(s.ticker)
        if ev and (ev["taker"] + ev["maker"]) > 0:
            tot_v = ev["taker"] + ev["maker"]
            taker_pnl += s.realized_pnl * (ev["taker"] / tot_v)
            maker_pnl += s.realized_pnl * (ev["maker"] / tot_v)
        elif s.realized_pnl != 0.0:
            taker_pnl += s.realized_pnl

    ordered_cats = [c for c in CATEGORY_ORDER if c in by_category] + [c for c in by_category if c not in CATEGORY_ORDER]
    by_category_list = []
    for cat in ordered_cats:
        v = by_category[cat]
        decided = int(v["wins"] + v["losses"])
        win_rate = round((v["wins"] / decided) * 100.0, 1) if decided > 0 else 0.0
        by_category_list.append(
            {
                "category": cat,
                "active_markets": int(v["active_markets"]),
                "open_positions": int(v["open_positions"]),
                "fills": int(v["fills"]),
                "windows": int(v["windows"]),
                "wins": int(v["wins"]),
                "losses": int(v["losses"]),
                "win_rate": win_rate,
                "pnl": round(v["pnl"], 2),
                "fees": round(v["fees"], 2),
                "log_growth": round(v["log_growth"], 5),
            }
        )

    return {
        "by_category": by_category_list,
        "by_series": [
            {
                "series": k,
                "category": _classify_category(k, s_map.get(k)),
                "pnl": round(v["pnl"], 2),
                "log_growth": round(v["log_growth"], 5),
                "fees": round(v["fees"], 2),
                "windows": int(v["windows"]),
            }
            for k, v in by_series.items()
        ],
        "by_hour": [{"hour": h, "pnl": round(p, 2)} for h, p in by_hour.items()],
        "execution_split": {
            "taker_pnl": round(taker_pnl, 2),
            "taker_fees": round(taker_fees, 2),
            "maker_pnl": round(maker_pnl, 2),
            "maker_fees": round(maker_fees, 2),
            "total_fees": round(taker_fees + maker_fees, 2),
        },
    }


@app.get("/api/calibration", dependencies=[Depends(verify_auth)])
async def get_calibration() -> dict[str, Any]:
    brain_state = await _load_bot_state("brain")
    posteriors = brain_state.get("posteriors", {})
    poolers = brain_state.get("poolers", {})

    # Compute calibration buckets from persisted posteriors
    from quarterline.brain.pooling import FTRLLogOddsPooler
    from quarterline.brain.posterior import ConfidencePosterior

    series_cal = {}
    for st, pd in posteriors.items():
        cp = ConfidencePosterior.from_dict(pd)
        series_cal[st] = {
            "n_eff": round(cp.n_eff, 1),
            "ece": round(cp.expected_calibration_error(), 4),
            "buckets": cp.calibration_buckets(10),
        }

    weights_by_series = {}
    for st, pld in poolers.items():
        pl = FTRLLogOddsPooler.from_dict(pld)
        weights_by_series[st] = {
            "windows_trained": pl.n_windows_trained,
            "weights": {k: round(v, 4) for k, v in pl.weights.items()},
        }

    return {"calibration": series_cal, "pooling_weights": weights_by_series}


@app.get("/api/bandit", dependencies=[Depends(verify_auth)])
async def get_bandit() -> dict[str, Any]:
    from quarterline.brain.desk import SeniorQuantDesk

    brain_state = await _load_bot_state("brain")
    bandit = brain_state.get("bandit", {"active_kappa": 0.75, "arms": {}})
    gov = brain_state.get("governance", {"champion_version": "champion_v1", "models": {}, "promotion_history": []})
    desk = SeniorQuantDesk.from_dict(brain_state["desk"]) if "desk" in brain_state else SeniorQuantDesk()

    async with session_scope() as session:
        reg = (await session.execute(select(ModelRegistry))).scalars().all()
        promos = (await session.execute(select(PromotionLog).order_by(desc(PromotionLog.ts)).limit(25))).scalars().all()

    return {
        "active_kappa": bandit.get("active_kappa", 0.75),
        "category_kappa": bandit.get("category_kappa", {}),
        "arms": bandit.get("arms", {}),
        "quant_desk": desk.global_summary(),
        "champion_version": gov.get("champion_version", "champion_v1"),
        "models": gov.get("models", {}),
        "registry": [
            {"version": r.version, "role": r.role, "config": json.loads(r.config_json), "stats": json.loads(r.stats_json)}
            for r in reg
        ],
        "promotions": [
            {
                "ts": p.ts.isoformat(),
                "old_champion": p.old_champion,
                "new_champion": p.new_champion,
                "shared_windows": p.shared_windows,
                "p_value": round(p.p_value, 4),
            }
            for p in promos
        ],
    }


@app.get("/api/health", dependencies=[Depends(verify_auth)])
async def get_health() -> dict[str, Any]:
    health = await _load_bot_state("health")
    brain_state = await _load_bot_state("brain")
    basis = brain_state.get("basis_trackers", {})

    async with session_scope() as session:
        ob_cnt = (await session.execute(select(func.count(OrderbookSnapshot.id)))).scalar() or 0
        px_cnt = (await session.execute(select(func.count(ProxyTick.id)))).scalar() or 0
        tr_cnt = (await session.execute(select(func.count(PublicTrade.trade_id)))).scalar() or 0
        anomalies = (
            await session.execute(select(AnomalyLog).order_by(desc(AnomalyLog.ts)).limit(20))
        ).scalars().all()

    return {
        "feed_health": health,
        "proxy_basis": basis,
        "storage": {
            "orderbook_snapshots": ob_cnt,
            "proxy_ticks": px_cnt,
            "public_trades": tr_cnt,
            "raw_retention_days": settings.raw_retention_days,
        },
        "anomalies": [
            {"ts": a.ts.isoformat(), "category": a.category, "severity": a.severity, "message": a.message}
            for a in anomalies
        ],
    }


@app.get("/api/digests", dependencies=[Depends(verify_auth)])
async def get_digests() -> dict[str, Any]:
    async with session_scope() as session:
        rows = (await session.execute(select(DailyDigest).order_by(desc(DailyDigest.date_str)).limit(30))).scalars().all()
    return {
        "digests": [
            {"date": r.date_str, "summary": r.summary_text, "metrics": json.loads(r.metrics_json)}
            for r in rows
        ]
    }


@app.get("/api/stream", dependencies=[Depends(verify_auth)])
async def stream_updates(
    request: Request,
    range_key: str = Query(default="1D", pattern="^(LIVE|1H|1D|1W|1M|ALL)$"),
) -> StreamingResponse:
    """Server-Sent Events (SSE) real-time push stream for live portfolio & markets."""

    async def event_gen():
        while True:
            if await request.is_disconnected():
                break
            try:
                port = await get_portfolio(range_key)
                mkts = await list_markets_api("next_to_close")
                payload = json.dumps({"portfolio": port, "markets": mkts["markets"][:60]})
                yield f"data: {payload}\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"
            await asyncio.sleep(1.0 if range_key == "LIVE" else 1.5)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# Serve built React frontend if present
FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str) -> FileResponse:
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("quarterline.api.app:app", host="0.0.0.0", port=port, reload=False)


if __name__ == "__main__":
    main()
