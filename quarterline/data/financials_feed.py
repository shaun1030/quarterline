"""Free public equity index spot & realized-volatility feed for Kalshi S&P 500 / Nasdaq-100 markets.

Uses Yahoo Finance unauthenticated chart JSON (cached 60s, $0 cost, zero API keys) to obtain
live spot levels and 5-day 1-hour realized volatility for SPX (^GSPC) and NDX (^NDX).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import httpx
import numpy as np

logger = logging.getLogger("quarterline.financials")

INDEX_SYMBOLS: dict[str, str] = {
    "SPX": "^GSPC",
    "INX": "^GSPC",
    "NDX": "^NDX",
    "NASDAQ100": "^NDX",
}


@dataclass
class IndexQuote:
    symbol: str
    price: float
    sigma_per_sqrt_s: float
    updated_ts: float


class FinancialsIndexFeed:
    """Lightweight cached spot & vol feed for US equity indices."""

    def __init__(self, cache_ttl_seconds: float = 60.0) -> None:
        self.cache_ttl_seconds = cache_ttl_seconds
        self._quotes: dict[str, IndexQuote] = {}
        self._last_fetch: dict[str, float] = {}
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=10.0,
                headers={"User-Agent": "Mozilla/5.0 (QUARTERLINE-IndexFeed/0.1)"},
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def refresh_index(self, underlying: str, force: bool = False) -> None:
        key = underlying.upper()
        yf_sym = INDEX_SYMBOLS.get(key)
        if not yf_sym:
            return
        canonical = "SPX" if yf_sym == "^GSPC" else "NDX"
        now_m = time.monotonic()
        if not force and (now_m - self._last_fetch.get(canonical, 0.0)) < self.cache_ttl_seconds:
            return
        self._last_fetch[canonical] = now_m

        if self._client is None:
            await self.start()
        assert self._client is not None

        try:
            resp = await self._client.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{yf_sym}",
                params={"range": "5d", "interval": "1h"},
            )
            if resp.status_code != 200:
                return
            res = resp.json().get("chart", {}).get("result", [])
            if not res:
                return
            meta = res[0].get("meta", {})
            price = meta.get("regularMarketPrice")
            closes = res[0].get("indicators", {}).get("quote", [{}])[0].get("close", [])
            clean_closes = [float(c) for c in closes if c is not None and c > 0]
            if price is None and clean_closes:
                price = clean_closes[-1]
            if not price or price <= 0:
                return

            # Compute realized per-sqrt-second volatility from 1h bars (3600s per bar)
            # Default prior: ~16% annualized (~3.2e-5 per sqrt-sec) for SPX, ~21% for NDX
            default_sig = 3.2e-5 if canonical == "SPX" else 4.2e-5
            sigma_s = default_sig
            if len(clean_closes) >= 10:
                arr = np.array(clean_closes, dtype=float)
                rets = np.diff(np.log(arr))
                rets = rets[np.isfinite(rets)]
                if rets.size >= 8:
                    # 1h bar variance -> per-second variance; shrink 70/30 toward prior
                    obs_sig = float(np.std(rets)) / math.sqrt(3600.0)
                    sigma_s = max(1.0e-5, min(2.0e-4, 0.7 * obs_sig + 0.3 * default_sig))

            q = IndexQuote(symbol=canonical, price=float(price), sigma_per_sqrt_s=sigma_s, updated_ts=time.time())
            self._quotes[canonical] = q
            if canonical == "SPX":
                self._quotes["INX"] = q
            else:
                self._quotes["NASDAQ100"] = q
        except Exception as exc:
            logger.warning("Yahoo index fetch failed for %s: %s", canonical, exc)

    def get_quote(self, underlying: str) -> IndexQuote | None:
        return self._quotes.get(underlying.upper())
