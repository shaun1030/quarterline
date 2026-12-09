"""Perpetual futures lead-lag price feed: free Hyperliquid WebSocket + automatic REST fallback."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections import deque

import httpx
import websockets


class PerpLeadLagFeed:
    """Streams real-time perpetual futures mids via free Hyperliquid WebSocket with OKX/REST fallback."""

    def __init__(self, coins: list[str] | None = None) -> None:
        default_coins = ["BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "HYPE", "NEAR", "ZEC"]
        self.coins: set[str] = set(c.upper() for c in (coins or default_coins))
        self.latest_price: dict[str, float] = {}
        self.latest_ts: dict[str, float] = {}
        self.active_venue: str = "hyperliquid_ws"
        self.history: dict[str, deque[tuple[float, float]]] = {c: deque(maxlen=600) for c in self.coins}
        self._client: httpx.AsyncClient | None = None
        self._running = False
        self._ws_task: asyncio.Task[None] | None = None
        self._rest_task: asyncio.Task[None] | None = None

    def add_coin(self, coin: str) -> None:
        c = coin.upper()
        if c not in self.coins:
            self.coins.add(c)
            self.history[c] = deque(maxlen=600)

    def _record_prices(self, prices: dict[str, float], venue: str) -> None:
        now = time.time()
        self.active_venue = venue
        for coin, p in prices.items():
            if p > 0:
                self.latest_price[coin] = p
                self.latest_ts[coin] = now
                self.history.setdefault(coin, deque(maxlen=600)).append((now, p))

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=6.0, headers={"User-Agent": "QUARTERLINE-Perp/0.2"})
        self._running = True
        await self.poll_once()
        self._ws_task = asyncio.create_task(self._hyperliquid_ws_loop())
        self._rest_task = asyncio.create_task(self._rest_fallback_loop())

    async def stop(self) -> None:
        self._running = False
        for t in (self._ws_task, self._rest_task):
            if t:
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        if self._client:
            await self._client.aclose()
            self._client = None

    async def _hyperliquid_ws_loop(self) -> None:
        """Free public Hyperliquid WebSocket streaming real-time allMids (<50ms latency)."""
        while self._running:
            try:
                async with websockets.connect(
                    "wss://api.hyperliquid.xyz/ws",
                    ping_interval=20,
                    ping_timeout=10,
                    open_timeout=10,
                ) as ws:
                    await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "allMids"}}))
                    async for raw in ws:
                        if not self._running:
                            break
                        msg = json.loads(raw)
                        if msg.get("channel") == "allMids":
                            mids = msg.get("data", {}).get("mids", {})
                            out = {}
                            for c in list(self.coins):
                                val = mids.get(c)
                                if val is not None:
                                    out[c] = float(val)
                            if out:
                                self._record_prices(out, "hyperliquid_ws")
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(3.0)

    async def _rest_fallback_loop(self) -> None:
        """Polls REST only when WebSocket hasn't pushed a fresh tick in >3s."""
        while self._running:
            await asyncio.sleep(2.0)
            now = time.time()
            any_fresh = any((now - ts) < 3.0 for ts in self.latest_ts.values())
            if not any_fresh:
                try:
                    await self.poll_once()
                except Exception:
                    pass

    async def _poll_hyperliquid(self) -> dict[str, float]:
        assert self._client is not None
        r = await self._client.post("https://api.hyperliquid.xyz/info", json={"type": "allMids"})
        if r.status_code != 200:
            return {}
        data = r.json()
        return {c: float(data[c]) for c in self.coins if c in data and data[c] is not None}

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
        venue = "hyperliquid_rest"
        try:
            prices = await self._poll_hyperliquid()
        except Exception:
            prices = {}

        if not prices:
            try:
                prices = await self._poll_okx()
                venue = "okx_rest"
            except Exception:
                prices = {}

        if prices:
            self._record_prices(prices, venue)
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
