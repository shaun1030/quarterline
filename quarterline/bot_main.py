"""24/7 QUARTERLINE autonomous paper-trading + recording loop (survives restarts via DB state)."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import math
import signal
import time
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from quarterline.brain.engine import MarketSnapshotContext, QuarterlineBrain
from quarterline.config import settings
from quarterline.data.financials_feed import FinancialsIndexFeed
from quarterline.data.kalshi_client import KalshiPublicClient
from quarterline.data.perp_feed import PerpLeadLagFeed
from quarterline.data.proxy_index import ProxyIndexFeed
from quarterline.data.recorder import MarketRecorder
from quarterline.data.sports_feed import SportsConsensusFeed
from quarterline.data.universe import is_mve_parlay_market
from quarterline.data.weather_feed import WeatherEnsembleFeed
from quarterline.db.models import (
    AnomalyLog,
    BotState,
    ComboRecord,
    DecisionRecord,
    ModelOutput,
    PaperFill,
    PortfolioSnapshot,
    PromotionLog,
    SettlementRecord,
)
from quarterline.db.session import init_db, session_scope
from quarterline.llm.client import AsyncLLMHelper
from quarterline.sim.ledger import PaperLedger
from quarterline.sim.simulator import PaperExchangeSimulator, SimFill

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("quarterline.bot")


class QuarterlineBot:
    def __init__(self) -> None:
        self.kalshi = KalshiPublicClient()
        self.proxy_feed = ProxyIndexFeed()
        self.perp_feed = PerpLeadLagFeed()
        self.weather_feed = WeatherEnsembleFeed()
        self.financials_feed = FinancialsIndexFeed()
        self.sports_feed = SportsConsensusFeed()
        self.recorder = MarketRecorder(self.kalshi, self.proxy_feed, self.perp_feed)
        self.ledger = PaperLedger(starting_bankroll=settings.starting_bankroll)
        self.sim = PaperExchangeSimulator(self.ledger, latency_seconds=settings.sim_latency_seconds)
        self.brain = QuarterlineBrain(
            starting_bankroll=settings.starting_bankroll,
            num_scenarios=settings.num_scenarios,
            combo_initial_markup=settings.combo_initial_markup,
        )
        self.llm = AsyncLLMHelper()
        self._running = False
        self._recent_trades_cache: dict[str, list[dict[str, Any]]] = {}
        self._window_start_equity: dict[str, float] = {}
        self._maker_meta: dict[str, dict[str, Any]] = {}  # order_id -> placement features for online π learning
        self._post_fill_watch: list[dict[str, Any]] = []  # filled maker orders awaiting 30s drift check for δ
        self._latest_p_star: dict[str, float] = {}
        self._last_snapshot_ts: float = 0.0
        self._last_state_save_ts: float = 0.0
        self._last_decision_ts: float = 0.0
        self._last_gc_ts: float = 0.0
        self._last_reconcile_ts: float = 0.0

    async def load_persisted_state(self) -> None:
        """Reload ledger, open positions, resting orders, and brain parameters on boot."""
        async with session_scope() as session:
            led_row = await session.get(BotState, "ledger")
            if led_row and led_row.value_json:
                self.ledger = PaperLedger.from_dict(json.loads(led_row.value_json))
                self.sim.ledger = self.ledger
                logger.info("Restored ledger: cash=$%.2f, open_positions=%d", self.ledger.cash, len(self.ledger.positions))

            sim_row = await session.get(BotState, "simulator")
            if sim_row and sim_row.value_json:
                self.sim.load_state(json.loads(sim_row.value_json))
                logger.info("Restored simulator: resting_orders=%d", len(self.sim.resting_orders))

            brain_row = await session.get(BotState, "brain")
            if brain_row and brain_row.value_json:
                self.brain.load_state(json.loads(brain_row.value_json))
                logger.info(
                    "Restored brain: champion=%s, kappa=%.2f",
                    self.brain.governance.champion_version,
                    self.brain.bandit.active_kappa,
                )

        # Idempotent one-time capital top-up requested by Shaun after Review #2 structural fixes
        if self.ledger.apply_deposit_once("topup_2026_12_10_400", 400.0):
            logger.info(
                "Applied one-time capital top-up +$400.00 -> cash=$%.2f (starting_bankroll=$%.2f)",
                self.ledger.cash,
                self.ledger.starting_bankroll,
            )
            await self.save_persisted_state()

    async def reconcile_state(self) -> None:
        """Heal orphaned/zombie positions from restarts and reconcile reserved_cash against live resting orders."""
        now = datetime.now(timezone.utc)
        active_tickers = set(self.recorder.active_markets.keys())

        # 1. Cancel resting orders on already-closed markets & recompute exact reserved_cash
        released = self.sim.reconcile_resting_orders(active_tickers)
        expired_pending = self.sim.expire_stale_pending_orders(now, max_age_s=20.0)
        if released or expired_pending:
            logger.info(
                "Reconciled orders: released=%d stale resting, expired=%d pending, available_cash=$%.2f",
                released,
                expired_pending,
                self.ledger.available_cash,
            )

        # 2. Queue ANY open ledger position whose market is no longer active into _pending_settlement
        #    so poll_settlements() immediately settles zombie markets from prior restarts and unlocks cash!
        orphan_tickers = {
            tkr
            for (tkr, _), pos in self.ledger.positions.items()
            if pos.contracts > 1e-6
            and tkr not in active_tickers
            and tkr not in self.recorder._pending_settlement
        }
        for tkr in orphan_tickers:
            try:
                raw = await self.kalshi.get_market(tkr)
                parsed = self.kalshi.parse_market_fields(raw)
                self.recorder._pending_settlement[tkr] = parsed
            except Exception as exc:
                logger.warning("Failed to fetch orphan position market %s for settlement: %s", tkr, exc)
        if orphan_tickers:
            logger.info("Queued %d orphaned/zombie positions for immediate settlement sweep", len(orphan_tickers))

        # 3. Also check active open positions whose orderbook went empty/halted or that belong to
        #    sports series (Kalshi settles sports games immediately after final whistle, days before
        #    nominal close_time), so settled positions never freeze capital.
        early_check_tickers = {
            tkr
            for (tkr, _), pos in self.ledger.positions.items()
            if pos.contracts > 1e-6
            and tkr in active_tickers
            and tkr not in self.recorder._pending_settlement
            and (
                (self.recorder.latest_books.get(tkr) is not None
                 and not self.recorder.latest_books[tkr].yes_bids
                 and not self.recorder.latest_books[tkr].no_bids)
                or pos.series_ticker.upper().startswith(("KXNBA", "KXNHL", "KXNFL", "KXMLB", "KXMMA", "KXNCAA"))
            )
        }
        early_settled_cnt = 0
        for tkr in early_check_tickers:
            try:
                raw = await self.kalshi.get_market(tkr)
                parsed = self.kalshi.parse_market_fields(raw)
                if parsed.get("result") in ("yes", "no"):
                    self.recorder._pending_settlement[tkr] = parsed
                    self.recorder.active_markets.pop(tkr, None)
                    early_settled_cnt += 1
            except Exception as exc:
                logger.warning("Early settlement check failed for %s: %s", tkr, exc)
        if early_settled_cnt:
            logger.info("Detected %d early-settled active positions and queued for settlement", early_settled_cnt)

    async def save_persisted_state(self) -> None:
        now = datetime.now(timezone.utc)
        payloads = {
            "ledger": self.ledger.to_dict(),
            "simulator": self.sim.to_dict(),
            "brain": self.brain.to_dict(),
            "health": {
                "kalshi_requests": self.kalshi.request_count,
                "kalshi_errors": self.kalshi.error_count,
                "kalshi_429s": self.kalshi.rate_limit_hits,
                "kalshi_rtt_ms": round(self.kalshi.last_rtt_ms, 1),
                "perp_venue": self.perp_feed.active_venue,
                "proxy_venues": dict(self.proxy_feed.latest_venues),
                "llm_status": self.llm.last_status,
                "active_markets": len(self.recorder.active_markets),
                "updated_at": now.isoformat(),
            },
        }
        async with session_scope() as session:
            for k, val in payloads.items():
                row = await session.get(BotState, k)
                if row is None:
                    row = BotState(key=k, value_json=json.dumps(val), updated_at=now)
                    session.add(row)
                else:
                    row.value_json = json.dumps(val)
                    row.updated_at = now

    async def _persist_fills(self, fills: list[SimFill]) -> None:
        if not fills:
            return
        async with session_scope() as session:
            for f in fills:
                session.add(
                    PaperFill(
                        order_id=f.order_id,
                        ts=f.ts,
                        decision_ts=f.decision_ts,
                        ticker=f.ticker,
                        series_ticker=f.series_ticker,
                        side=f.side,
                        action=f.action,
                        execution_type=f.execution_type,
                        contracts=f.contracts,
                        price=f.price,
                        fee=f.fee,
                        realized_pnl=f.realized_pnl,
                        estimated=f.estimated,
                        model_version=f.model_version,
                        reason=f.reason,
                    )
                )

    async def _narrate_and_update_decision(
        self,
        decision_id: int,
        ticker: str,
        action_desc: str,
        p_model: float,
        p_mkt: float,
        p_star: float,
        n_eff: float,
        contracts: float,
        price: float,
        elg: float,
    ) -> None:
        """Background non-blocking LLM trade narration (never delays trading)."""
        try:
            text = await self.llm.narrate_trade(
                ticker=ticker,
                action_desc=action_desc,
                p_model=p_model,
                p_mkt=p_mkt,
                p_star=p_star,
                n_eff=n_eff,
                contracts=contracts,
                price=price,
                expected_log_growth=elg,
            )
            async with session_scope() as session:
                row = await session.get(DecisionRecord, decision_id)
                if row is not None:
                    row.reason = text
        except Exception:
            pass

    async def step_once(self) -> None:
        now = datetime.now(timezone.utc)
        now_mono = time.monotonic()

        # 1. Refresh universe every 10 minutes (pruning stale non-held markets)
        held_tickers = {tkr for (tkr, _), p in self.ledger.positions.items() if p.contracts > 1e-6}
        await self.recorder.refresh_universe(held_tickers=held_tickers)

        # 1b. Refresh external free data feeds for active multi-category series (each feed is internally TTL-cached)
        for ds in list(self.recorder.series.values()):
            if ds.model_mode == "weather_ensemble" and ds.underlying:
                await self.weather_feed.refresh_city(ds.underlying)
            elif ds.model_mode == "horizon_kernel" and ds.underlying in ("SPX", "INX", "NDX", "NASDAQ100"):
                await self.financials_feed.refresh_index(ds.underlying)
            elif ds.model_mode == "sports_consensus" and ds.underlying:
                await self.sports_feed.refresh_league(ds.underlying)

        # 2. Update brain vol mixers from latest spot proxy ticks (fallback to Hyperliquid perp for coins without USD spot)
        seen_coins: set[str] = set()
        for coin, price in list(self.proxy_feed.latest_price.items()):
            ts = self.proxy_feed.latest_ts.get(coin, time.time())
            self.brain.on_proxy_tick(coin, price, ts)
            seen_coins.add(coin)
        for coin, price in list(self.perp_feed.latest_price.items()):
            if coin not in seen_coins:
                ts = self.perp_feed.latest_ts.get(coin, time.time())
                self.brain.on_proxy_tick(coin, price, ts)

        # 3. Poll due Kalshi markets & trades
        books, new_trades = await self.recorder.poll_due_markets()

        # 4. Feed public trades into simulator (advances maker queues)
        all_fills: list[SimFill] = []
        for tr in new_trades:
            tkr = tr["ticker"]
            self._recent_trades_cache.setdefault(tkr, []).append(tr)
            if len(self._recent_trades_cache[tkr]) > 200:
                self._recent_trades_cache[tkr] = self._recent_trades_cache[tkr][-200:]
            all_fills.extend(self.sim.on_public_trade(tr))

        # 5. Feed orderbook snapshots into simulator (executes latency-matured orders & cancels)
        for ob in books:
            all_fills.extend(self.sim.on_orderbook_snapshot(ob))

        # Online maker π & δ learning from real live fills and 30s post-fill drift
        for f in all_fills:
            if f.execution_type == "maker" and f.order_id in self._maker_meta:
                meta = self._maker_meta.pop(f.order_id)
                self.brain.maker_model.update_fill_outcome(filled=True, **meta)
                self._post_fill_watch.append(
                    {
                        "ticker": f.ticker,
                        "side": f.side,
                        "action": f.action,
                        "fill_p_star": self._latest_p_star.get(f.ticker, f.price),
                        "check_ts": now_mono + 30.0,
                    }
                )
        # Evaluate 30s post-fill adverse selection drift δ
        still_watching = []
        for w in self._post_fill_watch:
            if now_mono >= w["check_ts"]:
                cur_p = self._latest_p_star.get(w["ticker"])
                if cur_p is not None:
                    # Positive adverse move = true prob moved AGAINST our filled direction
                    is_long_yes = (w["side"] == "yes" and w["action"] == "buy") or (w["side"] == "no" and w["action"] == "sell")
                    adverse = (w["fill_p_star"] - cur_p) if is_long_yes else (cur_p - w["fill_p_star"])
                    self.brain.maker_model.update_adverse_selection(adverse)
            else:
                still_watching.append(w)
        self._post_fill_watch = still_watching[-100:]

        await self._persist_fills(all_fills)

        # 5b. Periodically reconcile zombie positions & leaked reserved_cash (every 60s)
        if (now_mono - self._last_reconcile_ts) >= 60.0:
            self._last_reconcile_ts = now_mono
            await self.reconcile_state()

        # 6. Poll & process official settlements
        settled_markets = await self.recorder.poll_settlements()
        settled_results_map: dict[str, str] = {}
        for sm in settled_markets:
            tkr = sm["ticker"]
            res = sm["result"]
            settled_results_map[tkr] = res
            self.sim.cancel_all_for_market(tkr)
            pre_eq = self._window_start_equity.pop(
                tkr, self.ledger.equity_summary(self.recorder.latest_books)["total_equity_singles"]
            )
            payout, pnl = self.ledger.settle_market(tkr, res)
            post_eq = self.ledger.equity_summary(self.recorder.latest_books)["total_equity_singles"]
            w_lr = math.log(max(post_eq, 1e-6) / max(pre_eq, 1e-6))

            ds = self.recorder.series.get(sm["series_ticker"])
            coin = ds.underlying if ds else None
            ct: datetime = sm["close_time"]
            proxy_avg = None
            if coin and ct:
                proxy_avg, _ = self.proxy_feed.get_window_average(coin, ct.timestamp() - 60.0, ct.timestamp())

            learn_out = self.brain.on_market_settled(
                ticker=tkr,
                series_ticker=sm["series_ticker"],
                coin=coin,
                official_result=res,
                official_value=sm["expiration_value"],
                proxy_60s_avg=proxy_avg,
                target_k=sm["floor_strike"],
                window_log_return=w_lr,
            )

            async with session_scope() as session:
                existing_s = (
                    await session.execute(select(SettlementRecord).where(SettlementRecord.ticker == tkr))
                ).scalar_one_or_none()
                if existing_s is None:
                    session.add(
                        SettlementRecord(
                            ticker=tkr,
                            series_ticker=sm["series_ticker"],
                            settled_at=now,
                            result=res,
                            official_value=sm["expiration_value"],
                            proxy_60s_avg=proxy_avg,
                            basis_error=learn_out["basis_error"],
                            payout=payout,
                            realized_pnl=pnl,
                            window_log_return=w_lr,
                            estimated=False,
                        )
                    )
                if learn_out["promotion"]:
                    p = learn_out["promotion"]
                    session.add(
                        PromotionLog(
                            old_champion=p["old_champion"],
                            new_champion=p["new_champion"],
                            shared_windows=p["shared_windows"],
                            p_value=p["p_value"],
                            before_stats_json=json.dumps(p["before_stats"]),
                            after_stats_json=json.dumps(p["after_stats"]),
                        )
                    )

        if settled_results_map:
            self.ledger.settle_combos(settled_results_map)

        # 7. Run unified QUARTERLINE Brain decision when new books arrived (throttled to fit 0.1 vCPU)
        if books and (now_mono - self._last_decision_ts) >= settings.decision_interval_seconds:
            self._last_decision_ts = now_mono
            contexts: list[MarketSnapshotContext] = []
            for tkr, m in list(self.recorder.active_markets.items()):
                if is_mve_parlay_market(m):
                    continue
                ob = self.recorder.latest_books.get(tkr)
                if ob is None:
                    continue
                ds = self.recorder.series.get(m["series_ticker"])
                coin = ds.underlying if ds else None
                mode = ds.model_mode if ds else "microstructure_only"
                ct: datetime = m["close_time"]
                rem = (ct - now).total_seconds()
                if rem <= 1.0:
                    continue
                # Horizon-aware orderbook freshness gate matching staggered adaptive polling
                ob_age_s = (now - ob.ts).total_seconds()
                if rem <= 900.0:
                    max_ob_age = 8.0
                elif rem <= 14400.0:
                    max_ob_age = 75.0
                else:
                    max_ob_age = 180.0
                if ob_age_s > max_ob_age:
                    continue
                self._window_start_equity.setdefault(
                    tkr, self.ledger.equity_summary(self.recorder.latest_books)["total_equity_singles"]
                )
                obs_avg = None
                if coin and mode == "settlement_kernel" and rem <= 60.0:
                    obs_avg, _ = self.proxy_feed.get_window_average(coin, ct.timestamp() - 60.0, now.timestamp())

                px_price = None
                px_stale = 0.0
                ext_p: float | None = None
                ext_n_eff: float | None = None
                ext_sigma: float | None = None

                if mode == "weather_ensemble":
                    w_est = self.weather_feed.estimate_market(
                        ticker=tkr,
                        series_ticker=m["series_ticker"],
                        strike_type=m.get("strike_type", "between"),
                        floor_strike=m.get("floor_strike"),
                        cap_strike=m.get("cap_strike"),
                        seconds_remaining=rem,
                    )
                    if w_est is not None:
                        ext_p = w_est.p_model
                        ext_n_eff = w_est.n_eff
                        px_price = w_est.ens_mean
                elif mode == "sports_consensus":
                    sp_est = self.sports_feed.estimate_market(tkr, m["series_ticker"])
                    if sp_est is not None:
                        ext_p, ext_n_eff, _ = sp_est
                elif mode == "horizon_kernel" and coin in ("SPX", "INX", "NDX", "NASDAQ100"):
                    iq = self.financials_feed.get_quote(coin)
                    if iq is not None:
                        px_price = iq.price
                        ext_sigma = iq.sigma_per_sqrt_s
                        px_stale = max(0.0, time.time() - iq.updated_ts)
                else:
                    px_price = self.proxy_feed.latest_price.get(coin) if coin else None
                    px_stale = self.proxy_feed.get_staleness(coin) if coin else 0.0
                    if px_price is None and coin and coin in self.perp_feed.latest_price:
                        px_price = self.perp_feed.latest_price[coin]
                        px_stale = max(0.0, time.time() - self.perp_feed.latest_ts.get(coin, time.time()))

                contexts.append(
                    MarketSnapshotContext(
                        ticker=tkr,
                        series_ticker=m["series_ticker"],
                        coin=coin,
                        model_mode=mode,
                        open_time=m["open_time"],
                        close_time=ct,
                        target_k=m.get("floor_strike"),
                        fee_type=ds.fee_type if ds else "quadratic",
                        fee_multiplier=ds.fee_multiplier if ds else 1.0,
                        maker_multiplier=ds.maker_multiplier if ds else 0.0,
                        orderbook=ob,
                        recent_trades=self._recent_trades_cache.get(tkr, []),
                        proxy_price=px_price,
                        proxy_staleness_s=px_stale,
                        observed_60s_avg=obs_avg,
                        perp_price=self.perp_feed.latest_price.get(coin) if coin else None,
                        perp_ret5=self.perp_feed.get_recent_return(coin, 5.0) if coin else 0.0,
                        perp_ret30=self.perp_feed.get_recent_return(coin, 30.0) if coin else 0.0,
                        btc_ret5=self.proxy_feed.get_recent_return("BTC", 5.0),
                        btc_ret30=self.proxy_feed.get_recent_return("BTC", 30.0),
                        event_ticker=m.get("event_ticker", ""),
                        cap_strike=m.get("cap_strike"),
                        strike_type=m.get("strike_type", "greater_or_equal"),
                        external_p_model=ext_p,
                        external_n_eff=ext_n_eff,
                        external_sigma=ext_sigma,
                    )
                )

            if contexts:
                decision = self.brain.decide(
                    now=now,
                    contexts=contexts,
                    ledger=self.ledger,
                    resting_orders=self.sim.resting_orders,
                    pending_orders=self.sim.pending_orders,
                )

                for d_tkr, diag in decision.diagnostics.items():
                    self._latest_p_star[d_tkr] = diag.p_star

                for cid in decision.cancel_order_ids:
                    self.sim.request_cancel(cid, now)
                    meta = self._maker_meta.pop(cid, None)
                    if meta is not None:
                        self.brain.maker_model.update_fill_outcome(filled=False, **meta)

                # Record model outputs and decisions (including holds)
                narration_tasks = []
                async with session_scope() as session:
                    for tkr, d in decision.diagnostics.items():
                        session.add(
                            ModelOutput(
                                ticker=tkr,
                                series_ticker=d.series_ticker,
                                ts=now,
                                seconds_remaining=d.seconds_remaining,
                                proxy_price=d.proxy_price,
                                target_k=d.target_k,
                                sigma=d.sigma,
                                mu=d.mu,
                                nu=d.nu,
                                p_model=d.p_model,
                                p_mkt=d.p_mkt,
                                p_star=d.p_star,
                                n_eff=d.n_eff,
                                imbalance=d.features.imbalance,
                                flow30=d.features.flow30,
                                flow120=d.features.flow120,
                                perp_basis=d.features.perp_basis,
                                perp_ret5=d.features.perp_ret5,
                                btc_ret5=d.features.btc_ret5,
                                btc_ret30=d.features.btc_ret30,
                                kappa=decision.kappa,
                                model_version=decision.model_version,
                                expected_log_growth=decision.optimizer_result.expected_log_growth_gain,
                            )
                        )

                    if not decision.optimizer_result.selected_actions:
                        for tkr in decision.diagnostics:
                            session.add(
                                DecisionRecord(
                                    ts=now,
                                    ticker=tkr,
                                    action_type="hold",
                                    side="",
                                    contracts=0.0,
                                    expected_log_growth=0.0,
                                    kappa=decision.kappa,
                                    model_version=decision.model_version,
                                    reason="Expected log-growth gain after fees is zero; holding.",
                                    estimated=False,
                                )
                            )
                    else:
                        for cand, qty in decision.optimizer_result.selected_actions:
                            diag = decision.diagnostics.get(cand.ticker)
                            p_m = diag.p_model if diag else 0.5
                            p_k = diag.p_mkt if diag else 0.5
                            p_s = diag.p_star if diag else 0.5
                            ne = diag.n_eff if diag else 10.0
                            quick_reason = (
                                f"{cand.kind} {qty:.2f} @ ${cand.price:.3f} "
                                f"(p*={p_s:.1%}, mkt={p_k:.1%}, ΔE[ln W]=+{decision.optimizer_result.expected_log_growth_gain*100:.3f}%)"
                            )
                            rec = DecisionRecord(
                                ts=now,
                                ticker=cand.ticker,
                                action_type=cand.kind,
                                side=cand.side,
                                contracts=qty,
                                limit_price=cand.price,
                                expected_log_growth=decision.optimizer_result.expected_log_growth_gain,
                                kappa=decision.kappa,
                                model_version=decision.model_version,
                                reason=quick_reason,
                                estimated=cand.estimated,
                            )
                            session.add(rec)
                            await session.flush()

                            if cand.order_type == "combo":
                                res_c = self.sim.execute_estimated_combo(
                                    decision_ts=now,
                                    legs=cand.legs,
                                    contracts=qty,
                                    entry_price=cand.price,
                                    markup_v=self.brain.combo_estimator.markup_v,
                                    model_version=decision.model_version,
                                    reason=quick_reason,
                                )
                                if res_c:
                                    combo_obj, c_fill = res_c
                                    session.add(
                                        ComboRecord(
                                            id=combo_obj.combo_id,
                                            ts=now,
                                            legs_json=json.dumps(combo_obj.legs),
                                            contracts=combo_obj.contracts,
                                            entry_price=combo_obj.entry_price,
                                            current_exit_value=combo_obj.current_exit_value,
                                            markup_v=combo_obj.markup_v,
                                            status="open",
                                            estimated=True,
                                        )
                                    )
                                    await self._persist_fills([c_fill])
                            else:
                                ds = self.recorder.series.get(cand.series_ticker)
                                if cand.order_type == "maker":
                                    lim_p = cand.price
                                else:
                                    # Marketable limit protection: never submit unprotected market orders!
                                    # Caps adverse slippage during 1.5s latency and refuses fills worse than fair value.
                                    fair_side = p_s if cand.side == "yes" else (1.0 - p_s)
                                    fee_est = (ds.fee_multiplier if ds else 1.0) * 0.07 * cand.price * (1.0 - cand.price)
                                    if cand.action == "buy":
                                        lim_p = round(min(0.999, cand.price + 0.01, max(cand.price, fair_side - fee_est)), 4)
                                    else:
                                        lim_p = round(max(0.001, cand.price - 0.02), 4)
                                oid = self.sim.submit_order(
                                    decision_ts=now,
                                    ticker=cand.ticker,
                                    series_ticker=cand.series_ticker,
                                    side=cand.side,
                                    action=cand.action,
                                    order_type=cand.order_type,
                                    contracts=qty,
                                    limit_price=lim_p,
                                    fee_type=ds.fee_type if ds else "quadratic",
                                    fee_multiplier=ds.fee_multiplier if ds else 1.0,
                                    maker_multiplier=ds.maker_multiplier if ds else 0.0,
                                    model_version=decision.model_version,
                                    reason=quick_reason,
                                    decision_book=self.recorder.latest_books.get(cand.ticker),
                                )
                                if cand.order_type == "maker" and diag is not None:
                                    ob_cur = self.recorder.latest_books.get(cand.ticker)
                                    ref_ask = (
                                        (ob_cur.yes_best_ask if cand.side == "yes" else ob_cur.no_best_ask)
                                        if cand.action == "buy"
                                        else (ob_cur.yes_best_bid if cand.side == "yes" else ob_cur.no_best_bid)
                                    ) if ob_cur else cand.price
                                    self._maker_meta[oid] = {
                                        "limit_price": cand.price,
                                        "best_ask": ref_ask or cand.price,
                                        "seconds_remaining": diag.seconds_remaining,
                                        "imbalance": diag.features.imbalance,
                                        "flow30": diag.features.flow30,
                                        "side": cand.side,
                                        "action": cand.action,
                                    }
                            narration_tasks.append(
                                (rec.id, cand.ticker, cand.kind, p_m, p_k, p_s, ne, qty, cand.price, decision.optimizer_result.expected_log_growth_gain)
                            )

                # Fire-and-forget async LLM narration (never blocks trading loop)
                for args in narration_tasks[:4]:
                    asyncio.create_task(self._narrate_and_update_decision(*args))

        # 8. Periodic PortfolioSnapshot (every 10s) & BotState persistence (every 15s)
        if (now_mono - self._last_snapshot_ts) >= 10.0:
            self._last_snapshot_ts = now_mono
            eq = self.ledger.equity_summary(self.recorder.latest_books)
            async with session_scope() as session:
                session.add(
                    PortfolioSnapshot(
                        ts=now,
                        cash=eq["cash"],
                        open_value_bid=eq["open_positions_value_bid"],
                        total_equity_singles=eq["total_equity_singles"],
                        total_equity_all=eq["total_equity_all"],
                        realized_pnl_singles=eq["realized_pnl_singles"],
                        realized_pnl_all=eq["realized_pnl_all"],
                        fees_paid=eq["fees_paid"],
                        kappa=self.brain.bandit.active_kappa,
                    )
                )

        if (now_mono - self._last_state_save_ts) >= 15.0:
            self._last_state_save_ts = now_mono
            await self.save_persisted_state()

        # 9. Evict expired market caches & run GC every 2 minutes to stay well under 256MB RAM
        if (now_mono - self._last_gc_ts) >= 120.0:
            self._last_gc_ts = now_mono
            keep_tickers = set(self.recorder.active_markets.keys()) | set(self.recorder._pending_settlement.keys()) | {k[0] for k in self.ledger.positions.keys()}
            for cache in (self._recent_trades_cache, self.recorder.latest_books, self.brain._prev_spread, self.brain._window_training_rows):
                for old_k in [k for k in list(cache.keys()) if k not in keep_tickers]:
                    cache.pop(old_k, None)
            gc.collect()

    async def run_forever(self) -> None:
        await init_db()
        await self.load_persisted_state()
        await self.kalshi.start()
        await self.proxy_feed.start()
        await self.perp_feed.start()
        await self.weather_feed.start()
        await self.financials_feed.start()
        await self.sports_feed.start()
        # Immediately discover active markets and settle any zombie positions left over from prior restarts
        try:
            held_tickers = {tkr for (tkr, _), p in self.ledger.positions.items() if p.contracts > 1e-6}
            await self.recorder.refresh_universe(force=True, held_tickers=held_tickers)
            await self.reconcile_state()
        except Exception as exc:
            logger.warning("Initial startup reconciliation warning: %s", exc)
        self._running = True
        logger.info(
            "QUARTERLINE Paper Bot started (cash=$%.2f, available=$%.2f, reserved=$%.2f, open_pos=%d, latency=%.1fs)",
            self.ledger.cash,
            self.ledger.available_cash,
            self.ledger.reserved_cash,
            len(self.ledger.positions),
            self.sim.latency_seconds,
        )

        try:
            while self._running:
                t0 = time.monotonic()
                try:
                    await self.step_once()
                except Exception as exc:
                    logger.exception("Step error: %s", exc)
                    try:
                        async with session_scope() as session:
                            session.add(AnomalyLog(category="bot_loop", severity="error", message=str(exc)[:400]))
                    except Exception:
                        pass
                dt = time.monotonic() - t0
                await asyncio.sleep(max(0.15, 0.5 - dt))
        finally:
            await self.save_persisted_state()
            await self.sports_feed.close()
            await self.financials_feed.close()
            await self.weather_feed.close()
            await self.perp_feed.stop()
            await self.proxy_feed.stop()
            await self.kalshi.close()
            logger.info("QUARTERLINE Paper Bot stopped cleanly.")


def main() -> None:
    bot = QuarterlineBot()

    def _stop(*_: Any) -> None:
        bot._running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    asyncio.run(bot.run_forever())


if __name__ == "__main__":
    main()
