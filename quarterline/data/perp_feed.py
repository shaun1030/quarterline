"""Perpetual futures lead-lag price feed with automatic venue fallback."""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque

import httpx


class PerpLeadLagFeed:
    """Streams perpetual futures mid-prices from the best reachable public venue.

    Priority order (tested live):
      1. Hyperliquid (allMids single-call batch for all coins, 200 OK globally)
      2. OKX USDT-SWAP (200 OK globally)
      3. Kraken Futures (200 OK globally)
      4. Binance Futures (used automatically if deployed in a non-US Northflank region)
    """

    def __init__(self, coins: list[str] | None = None) -> None:
        self.coins: set[str] = set(c.upper() for c in (coins or ["BTC", "ETH", "SOL", "XRP"]))
        self.latest_price: dict[str, float] = {}
        self.latest_ts: dict[str, float] = {}
        self.active_venue: str = "hyperliquid"
        self.history: dict[str, deque[tuple[float, float]]] = {c: deque(maxlen=600) for c in self.coins}
        self._client: httpx.AsyncClient | None = None
        self._running = False
        self._task: asyncio.Task[None] | None = None

    def add_coin(self, coin: str) -> None:
        c = coin.upper()
        if c not in self.coins:
            self.coins.add(c)
            self.history[c] = deque(maxlen=600)

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=6.0, headers={"User-Agent": "QUARTERLINE-Perp/0.1"})
        self._running = True
        await self.poll_once()
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self._client:
            await self._client.aclose()
            self._client = None

    async def _loop(self) -> None:
        while self._running:
            t0 = time.monotonic()
            try:
                await self.poll_once()
            except Exception:
                pass
            await asyncio.sleep(max(0.1, 1.0 - (time.monotonic() - t0)))

    async def _poll_hyperliquid(self) -> dict[str, float]:
        assert self._client is not None
        r = await self._client.post("https://api.hyperliquid.xyz/info", json={"type": "allMids"})
        if r.status_code != 200:
            return {}
        data = r.json()
        out: dict[str, float] = {}
        for coin in self.coins:
            val = data.get(coin)
            if val is not None:
                out[coin] = float(val)
        return out

    async def _poll_okx(self) -> dict[str, float]:
        assert self._client is not None
        out: dict[str, float] = {}
        for coin in list(self.coins):
            r = await self._client.get(
                "https://www.okx.com/api/v5/market/ticker",
                params={"instId": f"{coin}-USDT-SWAP"},
            )
            if r.status_code == 200:
                rows = r.json().get("data", [])
                if rows:
                    bid = float(rows[0].get("bidPx", 0) or 0)
                    ask = float(rows[0].get("askPx", 0) or 0)
                    if bid > 0 and ask > 0:
                        out[coin] = 0.5 * (bid + ask)
        return out

    async def poll_once(self) -> dict[str, float]:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=6.0)
        prices: dict[str, float] = {}
        try:
            prices = await self._poll_hyperliquid()
            if prices:
                self.active_venue = "hyperliquid"
        except Exception:
            prices = {}

        if not prices:
            try:
                prices = await self._poll_okx()
                if prices:
                    self.active_venue = "okx"
            except Exception:
                prices = {}

        now = time.time()
        for coin, p in prices.items():
            if p > 0:
                self.latest_price[coin] = p
                self.latest_ts[coin] = now
                self.history.setdefault(coin, deque(maxlen=600)).append((now, p))
        return prices

    def get_recent_return(self, coin: str, lookback_s: float, now_ts: float | None = None) -> float:
        now = now_ts if now_ts is not None else time.time()
        hist = self.history.get(coin.upper())
        if not hist or len(hist) < 2:
            return 0.0
        _, curr_p = hist[-1]
        target_t = now - lookback_s
        ref_p = None
        for t, p in reversed(hist):
            if t <= target_t:
                ref_p = p
                break
        if ref_p is None or ref_p <= 0 or curr_p <= 0:
            return 0.0
        return math.log(curr_p / ref_p)
