"""Replay Engine: replays recorded DB windows through the EXACT live QuarterlineBrain.decide().

Hardened per Realism Audit:
- Timestamped SettlementEvent (uses official `settled_at`, or conservative `close_time + 30s` lag).
- Multi-market joint context passed to `brain.decide()` on every tick (matches live copula optimization).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine

from quarterline.brain.engine import MarketSnapshotContext, QuarterlineBrain
from quarterline.data.kalshi_client import ParsedOrderbook
from quarterline.db.models import (
    MarketRecord,
    OrderbookSnapshot,
    ProxyTick,
    PublicTrade,
    SeriesMeta,
)
from quarterline.db.session import session_scope
from quarterline.sim.ledger import PaperLedger
from quarterline.sim.simulator import PaperExchangeSimulator, SimFill


@dataclass
class ReplayReport:
    windows_replayed: int
    starting_bankroll: float
    ending_equity_singles: float
    ending_equity_all: float
    total_log_growth_singles: float
    realized_pnl_singles: float
    realized_pnl_combos: float
    fees_paid: float
    num_fills: int
    taker_fills: int
    maker_fills: int
    brier_model: float | None
    brier_mkt: float | None
    brier_star: float | None
    per_series: dict[str, dict[str, Any]] = field(default_factory=dict)
    fills: list[SimFill] = field(default_factory=list)


async def run_replay(
    *,
    engine: AsyncEngine | None = None,
    starting_bankroll: float = 500.0,
    latency_seconds: float = 1.5,
    num_scenarios: int = 2000,
    seed: int = 42,
    brain_overrides: dict[str, Any] | None = None,
    only_settled: bool = False,
) -> ReplayReport:
    async with session_scope(engine) as session:
        series_rows = (await session.execute(select(SeriesMeta))).scalars().all()
        market_rows = (await session.execute(select(MarketRecord).order_by(MarketRecord.open_time))).scalars().all()
        ob_rows = (await session.execute(select(OrderbookSnapshot).order_by(OrderbookSnapshot.ts, OrderbookSnapshot.id))).scalars().all()
        trade_rows = (await session.execute(select(PublicTrade).order_by(PublicTrade.ts))).scalars().all()
        proxy_rows = (await session.execute(select(ProxyTick).order_by(ProxyTick.ts, ProxyTick.id))).scalars().all()

    series_map = {s.series_ticker: s for s in series_rows}
    markets_map = {m.ticker: m for m in market_rows if (not only_settled or m.result in ("yes", "no"))}
    if not markets_map or not ob_rows:
        return ReplayReport(0, starting_bankroll, starting_bankroll, starting_bankroll, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, None, None, None)

    ledger = PaperLedger(starting_bankroll=starting_bankroll)
    sim = PaperExchangeSimulator(ledger=ledger, latency_seconds=latency_seconds)
    brain = QuarterlineBrain(starting_bankroll=starting_bankroll, num_scenarios=num_scenarios)

    if brain_overrides:
        if "kappa" in brain_overrides:
            brain.bandit.active_kappa = float(brain_overrides["kappa"])
        if "adverse_selection_delta" in brain_overrides:
            brain.maker_model.adverse_selection_delta = float(brain_overrides["adverse_selection_delta"])
        if "combo_markup_v" in brain_overrides:
            brain.combo_estimator.markup_v = float(brain_overrides["combo_markup_v"])

    # Strictly causal merged event stream: 0=proxy, 1=trade, 2=orderbook, 3=settlement
    events: list[tuple[float, int, str, Any]] = []
    for px in proxy_rows:
        ts = px.ts if px.ts.tzinfo else px.ts.replace(tzinfo=timezone.utc)
        events.append((ts.timestamp(), 0, "proxy", (ts, px)))
    for tr in trade_rows:
        if tr.ticker not in markets_map:
            continue
        ts = tr.ts if tr.ts.tzinfo else tr.ts.replace(tzinfo=timezone.utc)
        events.append((ts.timestamp(), 1, "trade", (ts, tr)))
    for ob in ob_rows:
        if ob.ticker not in markets_map:
            continue
        ts = ob.ts if ob.ts.tzinfo else ob.ts.replace(tzinfo=timezone.utc)
        events.append((ts.timestamp(), 2, "ob", (ts, ob)))
    for m_tkr, m_obj in markets_map.items():
        if m_obj.result in ("yes", "no"):
            ct = m_obj.close_time if m_obj.close_time.tzinfo else m_obj.close_time.replace(tzinfo=timezone.utc)
            st_ts = m_obj.settled_at
            if st_ts is not None:
                st_ts = st_ts if st_ts.tzinfo else st_ts.replace(tzinfo=timezone.utc)
                pub_ts = max(st_ts, ct)
            else:
                # Conservative 30s official settlement publication lag when settled_at was not recorded
                pub_ts = ct + timedelta(seconds=30)
            events.append((pub_ts.timestamp(), 3, "settlement", (pub_ts, m_obj)))

    events.sort(key=lambda e: (e[0], e[1]))

    latest_proxy: dict[str, tuple[float, float, float | None]] = {}
    proxy_hist: dict[str, list[tuple[float, float]]] = {}
    perp_hist: dict[str, list[tuple[float, float]]] = {}
    recent_trades: dict[str, list[dict[str, Any]]] = {}
    latest_books: dict[str, ParsedOrderbook] = {}
    all_fills: list[SimFill] = []
    settled_tickers: set[str] = set()
    window_start_equity: dict[str, float] = {}

    brier_m, brier_k, brier_s = [], [], []
    last_pred_per_ticker: dict[str, tuple[float, float, float]] = {}

    def _hist_ret(hist: list[tuple[float, float]], now_e: float, lb: float) -> float:
        if len(hist) < 2:
            return 0.0
        curr = hist[-1][1]
        target = now_e - lb
        ref = None
        for t, p in reversed(hist):
            if t <= target:
                ref = p
                break
        if not ref or ref <= 0 or curr <= 0:
            return 0.0
        return math.log(curr / ref)

    step_idx = 0
    last_decision_epoch: float | None = None
    for ts_epoch, _, kind, payload in events:
        now_dt, obj = payload

        if kind == "proxy":
            coin = obj.coin.upper()
            latest_proxy[coin] = (ts_epoch, obj.proxy_price, obj.perp_price)
            proxy_hist.setdefault(coin, []).append((ts_epoch, obj.proxy_price))
            if obj.perp_price:
                perp_hist.setdefault(coin, []).append((ts_epoch, obj.perp_price))
            brain.on_proxy_tick(coin, obj.proxy_price, ts_epoch)
            continue

        if kind == "trade":
            tr_dict = {
                "trade_id": obj.trade_id,
                "ticker": obj.ticker,
                "ts": now_dt,
                "yes_price": obj.yes_price,
                "no_price": obj.no_price,
                "count": obj.count,
                "taker_side": obj.taker_side,
            }
            recent_trades.setdefault(obj.ticker, []).append(tr_dict)
            if len(recent_trades[obj.ticker]) > 200:
                recent_trades[obj.ticker] = recent_trades[obj.ticker][-200:]
            all_fills.extend(sim.on_public_trade(tr_dict))
            continue

        if kind == "settlement":
            m_obj = obj
            m_tkr = m_obj.ticker
            if m_tkr in settled_tickers:
                continue
            settled_tickers.add(m_tkr)
            sim.cancel_all_for_market(m_tkr)
            pre_eq = window_start_equity.get(m_tkr, ledger.equity_summary(latest_books)["total_equity_singles"])
            ledger.settle_market(m_tkr, m_obj.result)
            ledger.settle_combos({m_tkr: m_obj.result})
            post_eq = ledger.equity_summary(latest_books)["total_equity_singles"]
            w_lr = math.log(max(post_eq, 1e-6) / max(pre_eq, 1e-6))
            sm = series_map.get(m_obj.series_ticker)
            coin = sm.underlying if sm else None
            ct = m_obj.close_time if m_obj.close_time.tzinfo else m_obj.close_time.replace(tzinfo=timezone.utc)
            p_avg = None
            if coin and coin in proxy_hist:
                vals = [p for t, p in proxy_hist[coin] if ct.timestamp() - 60 <= t < ct.timestamp()]
                p_avg = (sum(vals) / len(vals)) if vals else None
            brain.on_market_settled(
                ticker=m_tkr,
                series_ticker=m_obj.series_ticker,
                coin=coin,
                official_result=m_obj.result,
                official_value=m_obj.expiration_value,
                proxy_60s_avg=p_avg,
                target_k=m_obj.floor_strike,
                window_log_return=w_lr,
            )
            if m_tkr in last_pred_per_ticker:
                y = 1.0 if m_obj.result == "yes" else 0.0
                pm, pk, ps = last_pred_per_ticker[m_tkr]
                brier_m.append((pm - y) ** 2)
                brier_k.append((pk - y) ** 2)
                brier_s.append((ps - y) ** 2)
            continue

        # Orderbook snapshot event
        tkr = obj.ticker
        yes_bids = [(float(p), float(q)) for p, q in json.loads(obj.yes_bids_json)]
        no_bids = [(float(p), float(q)) for p, q in json.loads(obj.no_bids_json)]
        ob = ParsedOrderbook(ticker=tkr, ts=now_dt, yes_bids=yes_bids, no_bids=no_bids)
        latest_books[tkr] = ob

        # Execute maturing latency-delayed orders & cancels
        all_fills.extend(sim.on_orderbook_snapshot(ob))

        # Build joint contexts across ALL currently active markets with fresh snapshots (<= 10s old)
        contexts: list[MarketSnapshotContext] = []
        for m_tkr, m_obj in markets_map.items():
            if m_tkr in settled_tickers:
                continue
            ct_m = m_obj.close_time if m_obj.close_time.tzinfo else m_obj.close_time.replace(tzinfo=timezone.utc)
            if now_dt >= ct_m:
                sim.cancel_all_for_market(m_tkr)
                continue
            ob_m = latest_books.get(m_tkr)
            if ob_m is None or (now_dt - ob_m.ts).total_seconds() > 10.0:
                continue
            window_start_equity.setdefault(m_tkr, ledger.equity_summary(latest_books)["total_equity_singles"])
            sm = series_map.get(m_obj.series_ticker)
            coin = sm.underlying if sm else None
            px_info = latest_proxy.get(coin) if coin else None
            px_price = px_info[1] if px_info else None
            perp_price = px_info[2] if px_info else None
            staleness = (ts_epoch - px_info[0]) if px_info else 60.0

            obs_avg = None
            if coin and (ct_m.timestamp() - ts_epoch) <= 60.0 and coin in proxy_hist:
                vals = [p for t, p in proxy_hist[coin] if (ct_m.timestamp() - 60.0) <= t <= ts_epoch]
                if vals:
                    obs_avg = sum(vals) / len(vals)

            contexts.append(
                MarketSnapshotContext(
                    ticker=m_tkr,
                    series_ticker=m_obj.series_ticker,
                    coin=coin,
                    model_mode=sm.model_mode if sm else "microstructure_only",
                    open_time=m_obj.open_time if m_obj.open_time.tzinfo else m_obj.open_time.replace(tzinfo=timezone.utc),
                    close_time=ct_m,
                    target_k=m_obj.floor_strike,
                    fee_type=sm.fee_type if sm else "quadratic",
                    fee_multiplier=sm.fee_multiplier if sm else 1.0,
                    maker_multiplier=sm.maker_multiplier if sm else 0.0,
                    orderbook=ob_m,
                    recent_trades=recent_trades.get(m_tkr, []),
                    proxy_price=px_price,
                    proxy_staleness_s=staleness,
                    observed_60s_avg=obs_avg,
                    perp_price=perp_price,
                    perp_ret5=_hist_ret(perp_hist.get(coin, []), ts_epoch, 5.0) if coin else 0.0,
                    perp_ret30=_hist_ret(perp_hist.get(coin, []), ts_epoch, 30.0) if coin else 0.0,
                    btc_ret5=_hist_ret(proxy_hist.get("BTC", []), ts_epoch, 5.0),
                    btc_ret30=_hist_ret(proxy_hist.get("BTC", []), ts_epoch, 30.0),
                )
            )

        if not contexts:
            continue

        # Match live bot_main.py 0.5s decision cadence so a single poll wave doesn't re-run 14 times in 50ms
        if last_decision_epoch is not None and (ts_epoch - last_decision_epoch) < 0.5:
            continue
        last_decision_epoch = ts_epoch

        step_idx += 1
        decision = brain.decide(
            now=now_dt,
            contexts=contexts,
            ledger=ledger,
            resting_orders=sim.resting_orders,
            pending_orders=sim.pending_orders,
            seed=seed + step_idx,
        )

        for d_tkr, d in decision.diagnostics.items():
            last_pred_per_ticker[d_tkr] = (d.p_model, d.p_mkt, d.p_star)

        for cid in decision.cancel_order_ids:
            sim.request_cancel(cid, now_dt)

        ctx_by_tkr = {c.ticker: c for c in contexts}
        for cand, qty in decision.optimizer_result.selected_actions:
            if cand.order_type == "combo":
                res_c = sim.execute_estimated_combo(
                    decision_ts=now_dt,
                    legs=cand.legs,
                    contracts=qty,
                    entry_price=cand.price,
                    markup_v=brain.combo_estimator.markup_v,
                    model_version=decision.model_version,
                )
                if res_c:
                    all_fills.append(res_c[1])
            else:
                c_ctx = ctx_by_tkr.get(cand.ticker)
                diag = decision.diagnostics.get(cand.ticker)
                p_s = diag.p_star if diag else 0.5
                if cand.order_type == "maker":
                    lim_p = cand.price
                else:
                    fair_side = p_s if cand.side == "yes" else (1.0 - p_s)
                    fee_est = (c_ctx.fee_multiplier if c_ctx else 1.0) * 0.07 * cand.price * (1.0 - cand.price)
                    if cand.action == "buy":
                        lim_p = round(min(0.999, cand.price + 0.01, max(cand.price, fair_side - fee_est)), 4)
                    else:
                        lim_p = round(max(0.001, cand.price - 0.02), 4)
                sim.submit_order(
                    decision_ts=now_dt,
                    ticker=cand.ticker,
                    series_ticker=cand.series_ticker,
                    side=cand.side,
                    action=cand.action,
                    order_type=cand.order_type,
                    contracts=qty,
                    limit_price=lim_p,
                    fee_type=c_ctx.fee_type if c_ctx else "quadratic",
                    fee_multiplier=c_ctx.fee_multiplier if c_ctx else 1.0,
                    maker_multiplier=c_ctx.maker_multiplier if c_ctx else 0.0,
                    model_version=decision.model_version,
                    decision_book=latest_books.get(cand.ticker),
                )

    eq = ledger.equity_summary(latest_books)
    taker_n = sum(1 for f in all_fills if f.execution_type == "taker")
    maker_n = sum(1 for f in all_fills if f.execution_type == "maker")

    per_series: dict[str, dict[str, Any]] = {}
    for st in set(list(ledger.realized_pnl_by_series.keys()) + list(ledger.fees_by_series.keys())):
        per_series[st] = {
            "realized_pnl": round(ledger.realized_pnl_by_series.get(st, 0.0), 4),
            "fees_paid": round(ledger.fees_by_series.get(st, 0.0), 4),
        }

    return ReplayReport(
        windows_replayed=len(markets_map),
        starting_bankroll=starting_bankroll,
        ending_equity_singles=eq["total_equity_singles"],
        ending_equity_all=eq["total_equity_all"],
        total_log_growth_singles=math.log(max(eq["total_equity_singles"], 1e-6) / starting_bankroll),
        realized_pnl_singles=ledger.realized_pnl_singles,
        realized_pnl_combos=ledger.realized_pnl_combos,
        fees_paid=eq["fees_paid"],
        num_fills=len(all_fills),
        taker_fills=taker_n,
        maker_fills=maker_n,
        brier_model=(sum(brier_m) / len(brier_m)) if brier_m else None,
        brier_mkt=(sum(brier_k) / len(brier_k)) if brier_k else None,
        brier_star=(sum(brier_s) / len(brier_s)) if brier_s else None,
        per_series=per_series,
        fills=all_fills,
    )
