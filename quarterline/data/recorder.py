"""Live market recorder with adaptive polling, trade deduplication, and settlement tracking."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncEngine

from quarterline.config import settings
from quarterline.data.kalshi_client import KalshiPublicClient, ParsedOrderbook
from quarterline.data.perp_feed import PerpLeadLagFeed
from quarterline.data.proxy_index import ProxyIndexFeed
from quarterline.data.universe import DiscoveredSeries, discover_multicategory_universe
from quarterline.db.models import (
    MarketRecord,
    OrderbookSnapshot,
    ProxyTick,
    PublicTrade,
    SeriesMeta,
)
from quarterline.db.retention import run_retention_cleanup
from quarterline.db.session import init_db, session_scope

logger = logging.getLogger("quarterline.recorder")


class MarketRecorder:
    """Records all live 15m Kalshi markets, orderbooks, trades, proxy ticks, and settlements."""

    def __init__(
        self,
        kalshi: KalshiPublicClient,
        proxy_feed: ProxyIndexFeed,
        perp_feed: PerpLeadLagFeed,
        engine: AsyncEngine | None = None,
    ) -> None:
        self.kalshi = kalshi
        self.proxy_feed = proxy_feed
        self.perp_feed = perp_feed
        self.engine = engine

        self.series: dict[str, DiscoveredSeries] = {}
        self.active_markets: dict[str, dict[str, Any]] = {}
        self.latest_books: dict[str, ParsedOrderbook] = {}
        self._last_poll_ts: dict[str, float] = {}
        self._poll_count: dict[str, int] = {}
        self._last_trade_ts: dict[str, int] = {}
        self._seen_trade_ids: set[str] = set()
        self._pending_settlement: dict[str, dict[str, Any]] = {}
        self._last_discovery_ts: float = 0.0
        self._last_retention_ts: float = 0.0

    async def refresh_universe(
        self,
        force: bool = False,
        held_tickers: set[str] | None = None,
    ) -> None:
        now = time.monotonic()
        if not force and (now - self._last_discovery_ts) < settings.discovery_interval_seconds:
            return
        self._last_discovery_ts = now
        series_map, markets = await discover_multicategory_universe(
            self.kalshi,
            enable_15m_crypto=settings.enable_15m_crypto,
            enable_weather=settings.enable_weather,
            enable_crypto_daily=settings.enable_crypto_daily,
            enable_financials=settings.enable_financials,
            enable_sports=settings.enable_sports,
            max_horizon_hours=settings.max_horizon_hours,
            max_active_markets=settings.max_active_markets,
        )
        self.series.update(series_map)

        _crypto_coins = {"BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "LTC", "SUI"}
        for ds in series_map.values():
            if ds.underlying and ds.underlying.upper() in _crypto_coins:
                self.proxy_feed.add_coin(ds.underlying)
                self.perp_feed.add_coin(ds.underlying)

        now_utc = datetime.now(timezone.utc)
        discovered_tickers: set[str] = set()
        for m in markets:
            tkr = m["ticker"]
            discovered_tickers.add(tkr)
            self.active_markets[tkr] = m

        # Prune stale non-held markets that dropped out of the top-N discovery set so active_markets
        # stays strictly bounded near max_active_markets on 0.1 vCPU / 256 MB RAM.
        keep_held = held_tickers or set()
        for tkr, m in list(self.active_markets.items()):
            if m["close_time"] and m["close_time"] <= now_utc:
                self._pending_settlement[tkr] = m
                self.active_markets.pop(tkr, None)
            elif discovered_tickers and tkr not in discovered_tickers and tkr not in keep_held:
                self.active_markets.pop(tkr, None)

        async with session_scope(self.engine) as session:
            for ds in series_map.values():
                obj = await session.get(SeriesMeta, ds.series_ticker)
                if obj is None:
                    obj = SeriesMeta(series_ticker=ds.series_ticker)
                    session.add(obj)
                obj.title = ds.title
                obj.category = ds.category
                obj.underlying = ds.underlying
                obj.settlement_index = ds.settlement_index
                obj.settlement_precision = ds.settlement_precision
                obj.target_rule = ds.target_rule
                obj.averaging_method = ds.averaging_method
                obj.tie_rule = ds.tie_rule
                obj.fee_type = ds.fee_type
                obj.fee_multiplier = ds.fee_multiplier
                obj.maker_multiplier = ds.maker_multiplier
                obj.model_mode = ds.model_mode
                obj.rules_json = json.dumps(ds.rules_json)
                obj.updated_at = now_utc

            for m in markets:
                obj = await session.get(MarketRecord, m["ticker"])
                if obj is None:
                    obj = MarketRecord(
                        ticker=m["ticker"],
                        series_ticker=m["series_ticker"],
                        event_ticker=m["event_ticker"],
                        title=m["title"],
                        status=m["status"],
                        open_time=m["open_time"],
                        close_time=m["close_time"],
                        floor_strike=m["floor_strike"],
                        strike_type=m["strike_type"],
                        rules_primary=m["rules_primary"],
                        rules_secondary=m["rules_secondary"],
                    )
                    session.add(obj)
                else:
                    obj.status = m["status"]
                    if m["floor_strike"] is not None:
                        obj.floor_strike = m["floor_strike"]

    async def poll_due_markets(self) -> tuple[list[ParsedOrderbook], list[dict[str, Any]]]:
        """Horizon-adaptive staggered polling to stay well under Kalshi public REST rate limits."""
        now_mono = time.monotonic()
        now_utc = datetime.now(timezone.utc)
        due_tickers: list[tuple[str, float]] = []

        active_items = list(self.active_markets.items())
        n_active = max(1, len(active_items))
        for idx, (tkr, m) in enumerate(active_items):
            close_dt: datetime = m["close_time"]
            rem = (close_dt - now_utc).total_seconds()
            if rem <= 0:
                self._pending_settlement[tkr] = m
                self.active_markets.pop(tkr, None)
                continue
            if rem <= settings.late_window_threshold_seconds:
                interval = max(1.5, settings.poll_interval_late_seconds)
            elif rem <= settings.long_window_threshold_seconds:
                interval = max(8.0, settings.poll_interval_early_seconds)
            elif rem <= 14400.0:
                interval = max(45.0, settings.poll_interval_long_seconds)
            else:
                # 4h–48h weather/financials markets: poll every 120s instead of 30s to eliminate 429 storms
                interval = max(120.0, settings.poll_interval_long_seconds * 4.0)

            # Stagger first poll of newly discovered long-horizon markets across the interval
            # so 57 markets never fire in a single synchronized thundering herd.
            if tkr not in self._last_poll_ts:
                if rem > settings.long_window_threshold_seconds:
                    stagger_offset = (idx / float(n_active)) * min(interval, 60.0)
                    self._last_poll_ts[tkr] = now_mono - interval + stagger_offset
                else:
                    self._last_poll_ts[tkr] = 0.0

            if (now_mono - self._last_poll_ts[tkr]) >= interval:
                due_tickers.append((tkr, rem))
                self._last_poll_ts[tkr] = now_mono

        if not due_tickers:
            return [], []

        async def _poll_one(tkr: str, rem: float) -> tuple[ParsedOrderbook | None, list[dict[str, Any]], dict[str, Any] | None]:
            try:
                cnt = self._poll_count.get(tkr, 0) + 1
                self._poll_count[tkr] = cnt
                # On quiet long-horizon markets (>30m left), fetch public trades every 3rd poll
                fetch_trades = (rem <= settings.long_window_threshold_seconds) or (cnt % 3 == 1)
                if fetch_trades:
                    min_ts = self._last_trade_ts.get(tkr)
                    ob, trades = await asyncio.gather(
                        self.kalshi.get_orderbook(tkr),
                        self.kalshi.get_trades(tkr, limit=50, min_ts=min_ts),
                    )
                else:
                    ob = await self.kalshi.get_orderbook(tkr)
                    trades = []
                return ob, trades, self.active_markets.get(tkr)
            except Exception as exc:
                logger.warning("Poll error for %s: %s", tkr, exc)
                return None, [], None

        results = await asyncio.gather(*[_poll_one(t, r) for t, r in due_tickers])

        books_out: list[ParsedOrderbook] = []
        new_trades_out: list[dict[str, Any]] = []

        async with session_scope(self.engine) as session:
            for ob, trades, parsed_mkt in results:
                if ob is not None:
                    self.latest_books[ob.ticker] = ob
                    books_out.append(ob)
                    if parsed_mkt:
                        self.active_markets[ob.ticker] = parsed_mkt
                    session.add(
                        OrderbookSnapshot(
                            ticker=ob.ticker,
                            ts=ob.ts,
                            yes_bids_json=json.dumps(ob.yes_bids[:15]),
                            no_bids_json=json.dumps(ob.no_bids[:15]),
                            yes_best_bid=ob.yes_best_bid,
                            yes_best_ask=ob.yes_best_ask,
                            no_best_bid=ob.no_best_bid,
                            no_best_ask=ob.no_best_ask,
                            spread=ob.spread,
                            last_price=parsed_mkt["last_price"] if parsed_mkt else None,
                            volume_fp=parsed_mkt["volume_fp"] if parsed_mkt else 0.0,
                        )
                    )
                for tr in trades:
                    tid = tr["trade_id"]
                    if tid in self._seen_trade_ids:
                        continue
                    self._seen_trade_ids.add(tid)
                    if len(self._seen_trade_ids) > 5000:
                        self._seen_trade_ids.clear()
                    new_trades_out.append(tr)
                    ts_sec = int(tr["ts"].timestamp())
                    if ts_sec > self._last_trade_ts.get(tr["ticker"], 0):
                        self._last_trade_ts[tr["ticker"]] = ts_sec
                    existing = await session.get(PublicTrade, tid)
                    if existing is None:
                        session.add(
                            PublicTrade(
                                trade_id=tid,
                                ticker=tr["ticker"],
                                ts=tr["ts"],
                                yes_price=tr["yes_price"],
                                no_price=tr["no_price"],
                                count=tr["count"],
                                taker_side=tr["taker_side"],
                            )
                        )

            # Record latest proxy & perp ticks
            for coin, p_price in list(self.proxy_feed.latest_price.items()):
                perp_p = self.perp_feed.latest_price.get(coin)
                basis = ((perp_p - p_price) / p_price) if (perp_p and p_price > 0) else 0.0
                session.add(
                    ProxyTick(
                        coin=coin,
                        ts=now_utc,
                        proxy_price=p_price,
                        perp_price=perp_p,
                        perp_venue=self.perp_feed.active_venue,
                        perp_basis=basis,
                        venues_used=self.proxy_feed.latest_venues.get(coin, 0),
                        staleness_s=self.proxy_feed.get_staleness(coin),
                    )
                )

        # Periodic 14-day retention cleanup (once every 6 hours)
        if (now_mono - self._last_retention_ts) > 21600:
            self._last_retention_ts = now_mono
            try:
                async with session_scope(self.engine) as session:
                    await run_retention_cleanup(session)
            except Exception as exc:
                logger.warning("Retention cleanup warning: %s", exc)

        return books_out, new_trades_out

    async def poll_settlements(self) -> list[dict[str, Any]]:
        """Poll closed markets until Kalshi publishes the official `result` field."""
        settled: list[dict[str, Any]] = []
        if not self._pending_settlement:
            return settled

        now_utc = datetime.now(timezone.utc)
        for tkr, m in list(self._pending_settlement.items()):
            try:
                raw = await self.kalshi.get_market(tkr)
                parsed = self.kalshi.parse_market_fields(raw)
                if parsed["result"] in ("yes", "no"):
                    settled.append(parsed)
                    self._pending_settlement.pop(tkr, None)
                    async with session_scope(self.engine) as session:
                        obj = await session.get(MarketRecord, tkr)
                        if obj is not None:
                            obj.status = parsed["status"]
                            obj.result = parsed["result"]
                            obj.expiration_value = parsed["expiration_value"]
                            obj.settled_at = now_utc
            except Exception as exc:
                logger.warning("Settlement poll failed for %s: %s", tkr, exc)
        return settled
