"""Unauthenticated public REST client for Kalshi market data (Ground Rule 1: NO auth, NO orders)."""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

from quarterline.config import settings


def _parse_float(val: Any, default: float | None = None) -> float | None:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_dt(val: str | None) -> datetime | None:
    if not val:
        return None
    try:
        return datetime.fromisoformat(val.replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass
class OrderbookLevel:
    price: float
    size: float


@dataclass
class ParsedOrderbook:
    ticker: str
    ts: datetime
    yes_bids: list[tuple[float, float]] = field(default_factory=list)  # sorted DESC (best bid first)
    no_bids: list[tuple[float, float]] = field(default_factory=list)   # sorted DESC (best bid first)

    @property
    def yes_asks(self) -> list[tuple[float, float]]:
        """Derived YES asks = 1.00 - NO bids, sorted ASC (best ask first)."""
        asks = [(round(1.0 - p, 4), q) for p, q in self.no_bids if 0.0 < p < 1.0 and q > 0]
        asks.sort(key=lambda x: x[0])
        return asks

    @property
    def no_asks(self) -> list[tuple[float, float]]:
        """Derived NO asks = 1.00 - YES bids, sorted ASC (best ask first)."""
        asks = [(round(1.0 - p, 4), q) for p, q in self.yes_bids if 0.0 < p < 1.0 and q > 0]
        asks.sort(key=lambda x: x[0])
        return asks

    @property
    def yes_best_bid(self) -> float | None:
        return self.yes_bids[0][0] if self.yes_bids else None

    @property
    def yes_best_ask(self) -> float | None:
        asks = self.yes_asks
        return asks[0][0] if asks else None

    @property
    def no_best_bid(self) -> float | None:
        return self.no_bids[0][0] if self.no_bids else None

    @property
    def no_best_ask(self) -> float | None:
        asks = self.no_asks
        return asks[0][0] if asks else None

    @property
    def yes_mid(self) -> float | None:
        bb, ba = self.yes_best_bid, self.yes_best_ask
        if bb is not None and ba is not None:
            return 0.5 * (bb + ba)
        if bb is not None:
            return bb
        if ba is not None:
            return ba
        return None

    @property
    def spread(self) -> float | None:
        bb, ba = self.yes_best_bid, self.yes_best_ask
        if bb is not None and ba is not None:
            return max(0.0, round(ba - bb, 4))
        return None


class KalshiPublicClient:
    """Strictly read-only, unauthenticated Kalshi REST v2 client."""

    def __init__(
        self,
        base_url: str | None = None,
        fallback_url: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.base_url = (base_url or settings.kalshi_base_url).rstrip("/")
        self.fallback_url = (fallback_url or settings.kalshi_fallback_url).rstrip("/")
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self.request_count: int = 0
        self.error_count: int = 0
        self.rate_limit_hits: int = 0
        self.last_rtt_ms: float = 0.0
        self._sem = asyncio.Semaphore(4)  # conservative concurrency cap to prevent 429 storms
        self._rate_lock = asyncio.Lock()
        self._min_request_interval = 0.125  # 8 req/s paced token bucket for unauthenticated public REST
        self._next_allowed_ts = 0.0

    async def _pace(self) -> None:
        async with self._rate_lock:
            now = time.monotonic()
            if now < self._next_allowed_ts:
                await asyncio.sleep(self._next_allowed_ts - now)
                now = time.monotonic()
            self._next_allowed_ts = now + self._min_request_interval

    async def __aenter__(self) -> KalshiPublicClient:
        await self.start()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                headers={"User-Agent": "QUARTERLINE-PaperBot/0.1 (public-market-data)"},
                limits=httpx.Limits(max_connections=12, max_keepalive_connections=6),
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._client is None:
            await self.start()
        assert self._client is not None

        bases = [self.base_url, self.fallback_url]
        last_err: Exception | None = None

        for attempt in range(4):
            base = bases[0] if attempt < 2 else bases[1]
            url = f"{base}{path}"
            await self._pace()
            async with self._sem:
                t0 = time.perf_counter()
                try:
                    self.request_count += 1
                    resp = await self._client.get(url, params=params)
                    self.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code == 200:
                        return resp.json()
                    if resp.status_code == 429:
                        self.rate_limit_hits += 1
                        self.error_count += 1
                        retry_after = _parse_float(resp.headers.get("Retry-After"))
                        delay = max(retry_after or 0.0, (0.75 * (2**attempt)) + random.uniform(0.1, 0.45))
                        async with self._rate_lock:
                            self._next_allowed_ts = max(self._next_allowed_ts, time.monotonic() + min(delay, 3.0))
                        await asyncio.sleep(delay)
                        continue
                    if resp.status_code >= 500:
                        self.error_count += 1
                        await asyncio.sleep(0.3 * (2**attempt) + random.uniform(0.0, 0.2))
                        continue
                    self.error_count += 1
                    resp.raise_for_status()
                except Exception as exc:
                    last_err = exc
                    self.error_count += 1
                    await asyncio.sleep(0.25 * (2**attempt) + random.uniform(0.0, 0.15))

        raise RuntimeError(f"Kalshi GET {path} failed after retries: {last_err}")

    async def get_series(self, series_ticker: str) -> dict[str, Any]:
        data = await self._get(f"/series/{series_ticker}")
        return data.get("series", data)

    async def list_markets(
        self,
        *,
        status: str | None = "open",
        series_ticker: str | None = None,
        max_close_ts: int | None = None,
        limit: int = 200,
        max_pages: int = 10,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(max_pages):
            params: dict[str, Any] = {"limit": limit}
            if status:
                params["status"] = status
            if series_ticker:
                params["series_ticker"] = series_ticker
            if max_close_ts is not None:
                params["max_close_ts"] = int(max_close_ts)
            if cursor:
                params["cursor"] = cursor
            data = await self._get("/markets", params=params)
            batch = data.get("markets", [])
            results.extend(batch)
            cursor = data.get("cursor")
            if not cursor or not batch:
                break
        return results

    async def get_market(self, ticker: str) -> dict[str, Any]:
        data = await self._get(f"/markets/{ticker}")
        return data.get("market", data)

    async def get_orderbook(self, ticker: str, depth: int = 0) -> ParsedOrderbook:
        params = {"depth": depth} if depth > 0 else None
        data = await self._get(f"/markets/{ticker}/orderbook", params=params)
        ts = datetime.now(timezone.utc)

        ob_fp = data.get("orderbook_fp")
        yes_bids: list[tuple[float, float]] = []
        no_bids: list[tuple[float, float]] = []

        if isinstance(ob_fp, dict):
            for row in ob_fp.get("yes_dollars") or []:
                p, q = _parse_float(row[0]), _parse_float(row[1])
                if p is not None and q is not None and 0.0 < p < 1.0 and q > 0:
                    yes_bids.append((round(p, 4), q))
            for row in ob_fp.get("no_dollars") or []:
                p, q = _parse_float(row[0]), _parse_float(row[1])
                if p is not None and q is not None and 0.0 < p < 1.0 and q > 0:
                    no_bids.append((round(p, 4), q))
        else:
            # Legacy fallback if integer cents are ever returned
            ob = data.get("orderbook", {})
            for row in ob.get("yes") or []:
                p, q = _parse_float(row[0]), _parse_float(row[1])
                if p is not None and q is not None and q > 0:
                    yes_bids.append((round(p / 100.0 if p > 1.0 else p, 4), q))
            for row in ob.get("no") or []:
                p, q = _parse_float(row[0]), _parse_float(row[1])
                if p is not None and q is not None and q > 0:
                    no_bids.append((round(p / 100.0 if p > 1.0 else p, 4), q))

        # Sort descending so index 0 is always the best bid
        yes_bids.sort(key=lambda x: x[0], reverse=True)
        no_bids.sort(key=lambda x: x[0], reverse=True)
        return ParsedOrderbook(ticker=ticker, ts=ts, yes_bids=yes_bids, no_bids=no_bids)

    async def get_trades(
        self,
        ticker: str,
        *,
        limit: int = 100,
        min_ts: int | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"ticker": ticker, "limit": limit}
        if min_ts is not None:
            params["min_ts"] = int(min_ts)
        data = await self._get("/markets/trades", params=params)
        parsed = []
        for tr in data.get("trades", []):
            yp = _parse_float(tr.get("yes_price_dollars"))
            if yp is None:
                raw_y = _parse_float(tr.get("yes_price"))
                yp = (raw_y / 100.0) if (raw_y is not None and raw_y > 1.0) else raw_y
            np_ = _parse_float(tr.get("no_price_dollars"))
            if np_ is None:
                raw_n = _parse_float(tr.get("no_price"))
                np_ = (raw_n / 100.0) if (raw_n is not None and raw_n > 1.0) else raw_n
            cnt = _parse_float(tr.get("count_fp"))
            if cnt is None:
                cnt = _parse_float(tr.get("count"), 0.0)
            ct = _parse_dt(tr.get("created_time"))
            if yp is None or ct is None or cnt is None or cnt <= 0:
                continue
            parsed.append(
                {
                    "trade_id": str(tr.get("trade_id")),
                    "ticker": str(tr.get("ticker", ticker)),
                    "ts": ct,
                    "yes_price": round(yp, 4),
                    "no_price": round(np_ if np_ is not None else (1.0 - yp), 4),
                    "count": float(cnt),
                    "taker_side": str(tr.get("taker_side", tr.get("taker_outcome_side", ""))).lower(),
                }
            )
        return parsed

    @staticmethod
    def parse_market_fields(m: dict[str, Any]) -> dict[str, Any]:
        ticker = str(m.get("ticker", ""))
        series_ticker = str(m.get("series_ticker") or ticker.split("-")[0])
        open_time = _parse_dt(m.get("open_time"))
        close_time = _parse_dt(m.get("close_time"))
        yes_bid = _parse_float(m.get("yes_bid_dollars"))
        yes_ask = _parse_float(m.get("yes_ask_dollars"))
        no_bid = _parse_float(m.get("no_bid_dollars"))
        no_ask = _parse_float(m.get("no_ask_dollars"))
        last_price = _parse_float(m.get("last_price_dollars"))
        volume = _parse_float(m.get("volume_fp"), 0.0) or 0.0
        floor_strike = _parse_float(m.get("floor_strike"))
        cap_strike = _parse_float(m.get("cap_strike"))
        exp_val = _parse_float(m.get("expiration_value"))
        result = m.get("result") or None
        if isinstance(result, str) and not result.strip():
            result = None
        return {
            "ticker": ticker,
            "series_ticker": series_ticker,
            "event_ticker": str(m.get("event_ticker", "")),
            "title": str(m.get("title", "")),
            "status": str(m.get("status", "open")),
            "open_time": open_time,
            "close_time": close_time,
            "floor_strike": floor_strike,
            "cap_strike": cap_strike,
            "strike_type": str(m.get("strike_type", "greater_or_equal")),
            "rules_primary": str(m.get("rules_primary", "")),
            "rules_secondary": str(m.get("rules_secondary", "")),
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "no_bid": no_bid,
            "no_ask": no_ask,
            "last_price": last_price,
            "volume_fp": volume,
            "result": result.lower() if isinstance(result, str) else None,
            "expiration_value": exp_val,
            "mve_collection_ticker": str(m.get("mve_collection_ticker") or ""),
            "mve_selected_legs": m.get("mve_selected_legs") or [],
        }
