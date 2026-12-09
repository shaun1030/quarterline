"""CF Benchmarks Real-Time Index (RTI v17.0) depth-weighted orderbook proxy & online basis tracker."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np
import websockets

# Per CF Benchmarks RTI Methodology v17.0 (Sept 21, 2026)
DEVIATION_FROM_MID = {
    "BTC": 0.005,  # 0.5%
    "ETH": 0.010,  # 1.0%
    "SOL": 0.010,  # 1.0%
    "XRP": 0.010,  # 1.0%
    "DOGE": 0.015,
    "NEAR": 0.015,
    "ZEC": 0.015,
    "BNB": 0.010,
    "HYPE": 0.015,
}
OUTLIER_THRESHOLD = {
    "BTC": 0.05,
    "ETH": 0.05,
    "SOL": 0.05,
    "XRP": 0.10,
    "DOGE": 0.10,
    "NEAR": 0.10,
    "ZEC": 0.10,
    "BNB": 0.10,
    "HYPE": 0.10,
}
RETRIEVAL_LAG_THRESHOLD_S = 10.0

COINBASE_PAIRS = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "SOL": "SOL-USD",
    "XRP": "XRP-USD",
    "DOGE": "DOGE-USD",
    "NEAR": "NEAR-USD",
    "ZEC": "ZEC-USD",
}
KRAKEN_PAIRS = {
    "BTC": "XBTUSD",
    "ETH": "ETHUSD",
    "SOL": "SOLUSD",
    "XRP": "XRPUSD",
    "DOGE": "XDGUSD",
    "NEAR": "NEARUSD",
    "ZEC": "ZECUSD",
}
BITSTAMP_PAIRS = {"BTC": "btcusd", "ETH": "ethusd", "SOL": "solusd", "XRP": "xrpusd", "DOGE": "dogeusd"}
GEMINI_PAIRS = {"BTC": "btcusd", "ETH": "ethusd", "SOL": "solusd", "DOGE": "dogeusd", "ZEC": "zecusd"}


@dataclass
class VenueOrderbook:
    venue: str
    coin: str
    bids: list[tuple[float, float]]  # descending price
    asks: list[tuple[float, float]]  # ascending price
    ts: float                        # unix epoch seconds

    @property
    def mid(self) -> float | None:
        if not self.bids or not self.asks:
            return None
        bb, ba = self.bids[0][0], self.asks[0][0]
        if bb <= 0 or ba <= 0 or bb >= ba:
            return None
        return 0.5 * (bb + ba)


def compute_cf_rti_proxy(
    coin: str,
    books: list[VenueOrderbook],
    now_ts: float | None = None,
) -> tuple[float | None, int, float]:
    """Compute CF Benchmarks RTI v17.0 depth-weighted mid-price curve from consolidated L2 books.

    Returns (proxy_price, valid_venues_count, min_staleness_s).
    Never uses last-traded prices; falls back to top-of-book midpoints only if depth fails.
    """
    now = now_ts if now_ts is not None else time.time()
    coin_u = coin.upper()
    outlier_tol = OUTLIER_THRESHOLD.get(coin_u, 0.05)
    dev_limit = DEVIATION_FROM_MID.get(coin_u, 0.01)

    # 1. Filter stale / invalid / crossed single-venue books
    valid: list[VenueOrderbook] = []
    staleness_list: list[float] = []
    for b in books:
        age = max(0.0, now - b.ts)
        if age > RETRIEVAL_LAG_THRESHOLD_S:
            continue
        if b.mid is None:
            continue
        valid.append(b)
        staleness_list.append(age)

    if not valid:
        return None, 0, float("inf")

    # 2. Outlier filter vs median venue mid
    mids = np.array([b.mid for b in valid], dtype=float)
    med_mid = float(np.median(mids))
    filtered = [b for b in valid if abs((b.mid or med_mid) - med_mid) / med_mid <= outlier_tol]
    if not filtered:
        filtered = valid

    min_staleness = min(max(0.0, now - b.ts) for b in filtered)

    # 3. Consolidate bids and asks across venues
    raw_bids: list[tuple[float, float]] = []
    raw_asks: list[tuple[float, float]] = []
    for b in filtered:
        raw_bids.extend([(p, q) for p, q in b.bids if p > 0 and q > 0])
        raw_asks.extend([(p, q) for p, q in b.asks if p > 0 and q > 0])

    if not raw_bids or not raw_asks:
        return float(np.median([b.mid for b in filtered if b.mid])), len(filtered), min_staleness

    raw_bids.sort(key=lambda x: x[0], reverse=True)
    raw_asks.sort(key=lambda x: x[0])

    # 4. Dynamic order size cap C_T = trimmed_mean_1% + 5 * winsorized_std_1%
    best_bid_raw = raw_bids[0][0]
    best_ask_raw = raw_asks[0][0]
    near_bids = [q for p, q in raw_bids if p >= best_bid_raw * 0.95]
    if len(near_bids) < min(len(raw_bids), 50):
        near_bids = [q for _, q in raw_bids[:50]]
    near_asks = [q for p, q in raw_asks if p <= best_ask_raw * 1.05]
    if len(near_asks) < min(len(raw_asks), 50):
        near_asks = [q for _, q in raw_asks[:50]]

    sample_sizes = np.sort(np.array(near_bids + near_asks, dtype=float))
    n_t = len(sample_sizes)
    if n_t >= 4:
        k = int(math.floor(0.01 * n_t))
        trimmed = sample_sizes[k : n_t - k] if k > 0 else sample_sizes
        winsor = sample_sizes.copy()
        if k > 0:
            winsor[:k] = sample_sizes[k]
            winsor[n_t - k :] = sample_sizes[n_t - k - 1]
        c_cap = float(np.mean(trimmed) + 5.0 * np.std(winsor, ddof=1))
    else:
        c_cap = float("inf")

    bids = [[p, min(q, c_cap)] for p, q in raw_bids]
    asks = [[p, min(q, c_cap)] for p, q in raw_asks]

    # 5. Uncross consolidated orderbook (CF Benchmarks Section 4.1.1)
    bi, ai = 0, 0
    while bi < len(bids) and ai < len(asks) and bids[bi][0] >= asks[ai][0]:
        rem = min(bids[bi][1], asks[ai][1])
        bids[bi][1] -= rem
        asks[ai][1] -= rem
        if bids[bi][1] <= 1e-12:
            bi += 1
        if asks[ai][1] <= 1e-12:
            ai += 1

    bids = [x for x in bids[bi:] if x[1] > 1e-12]
    asks = [x for x in asks[ai:] if x[1] > 1e-12]
    if not bids or not asks:
        # Fallback to top-of-book midpoints (never last trade)
        return float(np.median([b.mid for b in filtered if b.mid])), len(filtered), min_staleness

    # 6. Build cumulative volume curves & dynamic spacing s_T
    tot_bid_vol = sum(q for _, q in bids)
    tot_ask_vol = sum(q for _, q in asks)
    min_side_vol = min(tot_bid_vol, tot_ask_vol)
    if min_side_vol <= 1e-12:
        return 0.5 * (bids[0][0] + asks[0][0]), len(filtered), min_staleness

    s_t = min_side_vol / 100.0
    if s_t <= 0:
        return 0.5 * (bids[0][0] + asks[0][0]), len(filtered), min_staleness

    def _marginal_price(levels: list[list[float]], target_v: float) -> float:
        cum = 0.0
        for p, q in levels:
            cum += q
            if cum >= target_v:
                return p
        return levels[-1][0]

    grid_mids: list[float] = []
    grid_vols: list[float] = []
    for i in range(1, 101):
        v = i * s_t
        ap = _marginal_price(asks, v)
        bp = _marginal_price(bids, v)
        mp = 0.5 * (ap + bp)
        sv = (ap / mp) - 1.0 if mp > 0 else 1.0
        if i == 1 or sv <= dev_limit:
            grid_vols.append(v)
            grid_mids.append(mp)
        else:
            break

    v_t = grid_vols[-1]
    lam = 1.0 / (0.3 * v_t)
    weights = np.array([lam * math.exp(-lam * v) for v in grid_vols], dtype=float)
    w_sum = float(np.sum(weights))
    if w_sum <= 0:
        return 0.5 * (bids[0][0] + asks[0][0]), len(filtered), min_staleness

    index_val = float(np.sum(np.array(grid_mids) * weights) / w_sum)
    return index_val, len(filtered), min_staleness


@dataclass
class BasisTracker:
    """Online EWMA estimator of log-basis bias b and variance τ² per coin."""

    bias_b: float = 0.0
    var_tau2: float = 1e-8  # conservative prior ~1 bps std
    n_obs: int = 0
    alpha: float = 0.15

    def update(self, official_value: float, proxy_60s_avg: float) -> float:
        if official_value <= 0 or proxy_60s_avg <= 0:
            return 0.0
        err = math.log(official_value / proxy_60s_avg)
        if self.n_obs == 0:
            self.bias_b = err
            self.var_tau2 = max(1e-9, err * err)
        else:
            diff = err - self.bias_b
            self.bias_b += self.alpha * diff
            self.var_tau2 = max(1e-9, (1.0 - self.alpha) * (self.var_tau2 + self.alpha * diff * diff))
        self.n_obs += 1
        return err

    def to_dict(self) -> dict[str, Any]:
        return {"bias_b": self.bias_b, "var_tau2": self.var_tau2, "n_obs": self.n_obs, "alpha": self.alpha}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BasisTracker:
        return cls(
            bias_b=float(d.get("bias_b", 0.0)),
            var_tau2=float(d.get("var_tau2", 1e-8)),
            n_obs=int(d.get("n_obs", 0)),
            alpha=float(d.get("alpha", 0.15)),
        )


class ProxyIndexFeed:
    """Streams live L2 orderbooks from Coinbase, Kraken, Bitstamp, Gemini and computes CF RTI proxy."""

    def __init__(self, coins: list[str] | None = None) -> None:
        default_coins = ["BTC", "ETH", "SOL", "XRP", "DOGE", "NEAR", "ZEC"]
        self.coins: set[str] = set(c.upper() for c in (coins or default_coins))
        self._books: dict[tuple[str, str], VenueOrderbook] = {}
        self.latest_price: dict[str, float] = {}
        self.latest_ts: dict[str, float] = {}
        self.latest_venues: dict[str, int] = {}
        self.history: dict[str, deque[tuple[float, float]]] = {c: deque(maxlen=1200) for c in self.coins}
        self.basis: dict[str, BasisTracker] = {c: BasisTracker() for c in self.coins}
        self._client: httpx.AsyncClient | None = None
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._ws_task: asyncio.Task[None] | None = None
        self._kraken_ws_task: asyncio.Task[None] | None = None

    def add_coin(self, coin: str) -> None:
        c = coin.upper()
        if c not in self.coins:
            self.coins.add(c)
            self.history[c] = deque(maxlen=1200)
            self.basis[c] = BasisTracker()

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=6.0, headers={"User-Agent": "QUARTERLINE-Proxy/0.3"})
        self._running = True
        await self.poll_once()
        self._task = asyncio.create_task(self._loop())
        self._ws_task = asyncio.create_task(self._coinbase_ws_loop())
        self._kraken_ws_task = asyncio.create_task(self._kraken_ws_loop())

    async def stop(self) -> None:
        self._running = False
        for t in (self._task, self._ws_task, self._kraken_ws_task):
            if t:
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        if self._client:
            await self._client.aclose()
            self._client = None

    async def _kraken_ws_loop(self) -> None:
        """Free public Kraken WS v2 real-time ticker/best-bid-ask stream for all supported spot coins."""
        kraken_v2 = {
            "BTC": "BTC/USD",
            "ETH": "ETH/USD",
            "SOL": "SOL/USD",
            "XRP": "XRP/USD",
            "DOGE": "DOGE/USD",
            "NEAR": "NEAR/USD",
            "ZEC": "ZEC/USD",
        }
        rev_v2 = {v: k for k, v in kraken_v2.items()}
        while self._running:
            try:
                symbols = [kraken_v2[c] for c in self.coins if c in kraken_v2]
                if not symbols:
                    await asyncio.sleep(5.0)
                    continue
                async with websockets.connect(
                    "wss://ws.kraken.com/v2",
                    ping_interval=20,
                    ping_timeout=10,
                    open_timeout=10,
                ) as ws:
                    await ws.send(
                        json.dumps({"method": "subscribe", "params": {"channel": "ticker", "symbol": symbols}})
                    )
                    async for raw in ws:
                        if not self._running:
                            break
                        msg = json.loads(raw)
                        if msg.get("channel") != "ticker" or not isinstance(msg.get("data"), list):
                            continue
                        for row in msg["data"]:
                            coin = rev_v2.get(row.get("symbol", ""))
                            bb = float(row.get("bid") or 0)
                            ba = float(row.get("ask") or 0)
                            bbs = float(row.get("bid_qty") or 0.1)
                            bas = float(row.get("ask_qty") or 0.1)
                            if coin and bb > 0 and ba > bb:
                                now = time.time()
                                prev = self._books.get((coin, "kraken"))
                                bids = [(bb, bbs)] + ([lvl for lvl in prev.bids[1:20] if lvl[0] < bb] if prev else [])
                                asks = [(ba, bas)] + ([lvl for lvl in prev.asks[1:20] if lvl[0] > ba] if prev else [])
                                self._books[(coin, "kraken")] = VenueOrderbook("kraken", coin, bids, asks, now)
                                coin_books = [b for (c, _), b in self._books.items() if c == coin]
                                price, n_venues, _ = compute_cf_rti_proxy(coin, coin_books, now_ts=now)
                                if price is not None:
                                    self.latest_price[coin] = price
                                    self.latest_ts[coin] = now
                                    self.latest_venues[coin] = n_venues
                                    self.history.setdefault(coin, deque(maxlen=1200)).append((now, price))
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(3.0)

    async def _coinbase_ws_loop(self) -> None:
        """Free public Coinbase Exchange WebSocket for sub-100ms best bid/ask updates."""
        rev_pairs = {v: k for k, v in COINBASE_PAIRS.items()}
        while self._running:
            try:
                product_ids = [COINBASE_PAIRS[c] for c in self.coins if c in COINBASE_PAIRS]
                if not product_ids:
                    await asyncio.sleep(5.0)
                    continue
                async with websockets.connect(
                    "wss://ws-feed.exchange.coinbase.com",
                    ping_interval=20,
                    ping_timeout=10,
                    open_timeout=10,
                ) as ws:
                    await ws.send(
                        json.dumps({"type": "subscribe", "product_ids": product_ids, "channels": ["ticker"]})
                    )
                    async for raw in ws:
                        if not self._running:
                            break
                        msg = json.loads(raw)
                        if msg.get("type") != "ticker":
                            continue
                        coin = rev_pairs.get(msg.get("product_id", ""))
                        bb = float(msg.get("best_bid") or 0)
                        ba = float(msg.get("best_ask") or 0)
                        bbs = float(msg.get("best_bid_size") or 0.1)
                        bas = float(msg.get("best_ask_size") or 0.1)
                        if coin and bb > 0 and ba > bb:
                            now = time.time()
                            prev = self._books.get((coin, "coinbase"))
                            bids = [(bb, bbs)] + ([lvl for lvl in prev.bids[1:20] if lvl[0] < bb] if prev else [])
                            asks = [(ba, bas)] + ([lvl for lvl in prev.asks[1:20] if lvl[0] > ba] if prev else [])
                            self._books[(coin, "coinbase")] = VenueOrderbook("coinbase", coin, bids, asks, now)
                            coin_books = [b for (c, _), b in self._books.items() if c == coin]
                            price, n_venues, _ = compute_cf_rti_proxy(coin, coin_books, now_ts=now)
                            if price is not None:
                                self.latest_price[coin] = price
                                self.latest_ts[coin] = now
                                self.latest_venues[coin] = n_venues
                                self.history.setdefault(coin, deque(maxlen=1200)).append((now, price))
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(3.0)

    async def _loop(self) -> None:
        while self._running:
            t0 = time.monotonic()
            try:
                await self.poll_once()
            except Exception:
                pass
            dt = time.monotonic() - t0
            await asyncio.sleep(max(0.1, 1.0 - dt))

    async def _fetch_coinbase(self, coin: str) -> VenueOrderbook | None:
        pair = COINBASE_PAIRS.get(coin)
        if not pair or not self._client:
            return None
        try:
            r = await self._client.get(f"https://api.exchange.coinbase.com/products/{pair}/book", params={"level": 2})
            if r.status_code != 200:
                return None
            d = r.json()
            bids = [(float(x[0]), float(x[1])) for x in d.get("bids", [])[:25]]
            asks = [(float(x[0]), float(x[1])) for x in d.get("asks", [])[:25]]
            return VenueOrderbook("coinbase", coin, bids, asks, time.time())
        except Exception:
            return None

    async def _fetch_kraken(self, coin: str) -> VenueOrderbook | None:
        pair = KRAKEN_PAIRS.get(coin)
        if not pair or not self._client:
            return None
        try:
            r = await self._client.get("https://api.kraken.com/0/public/Depth", params={"pair": pair, "count": 25})
            if r.status_code != 200:
                return None
            res = r.json().get("result", {})
            if not res:
                return None
            book = next(iter(res.values()))
            bids = [(float(x[0]), float(x[1])) for x in book.get("bids", [])]
            asks = [(float(x[0]), float(x[1])) for x in book.get("asks", [])]
            return VenueOrderbook("kraken", coin, bids, asks, time.time())
        except Exception:
            return None

    async def _fetch_bitstamp(self, coin: str) -> VenueOrderbook | None:
        pair = BITSTAMP_PAIRS.get(coin)
        if not pair or not self._client:
            return None
        try:
            r = await self._client.get(f"https://www.bitstamp.net/api/v2/order_book/{pair}/")
            if r.status_code != 200:
                return None
            d = r.json()
            bids = [(float(x[0]), float(x[1])) for x in d.get("bids", [])[:25]]
            asks = [(float(x[0]), float(x[1])) for x in d.get("asks", [])[:25]]
            return VenueOrderbook("bitstamp", coin, bids, asks, time.time())
        except Exception:
            return None

    async def _fetch_gemini(self, coin: str) -> VenueOrderbook | None:
        pair = GEMINI_PAIRS.get(coin)
        if not pair or not self._client:
            return None
        try:
            r = await self._client.get(
                f"https://api.gemini.com/v1/book/{pair}",
                params={"limit_bids": 20, "limit_asks": 20},
            )
            if r.status_code != 200:
                return None
            d = r.json()
            bids = [(float(x["price"]), float(x["amount"])) for x in d.get("bids", [])]
            asks = [(float(x["price"]), float(x["amount"])) for x in d.get("asks", [])]
            return VenueOrderbook("gemini", coin, bids, asks, time.time())
        except Exception:
            return None

    async def poll_once(self) -> dict[str, tuple[float, int, float]]:
        tasks = []
        for coin in list(self.coins):
            tasks.extend(
                [
                    self._fetch_coinbase(coin),
                    self._fetch_kraken(coin),
                    self._fetch_bitstamp(coin),
                    self._fetch_gemini(coin),
                ]
            )
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for item in results:
            if isinstance(item, VenueOrderbook):
                self._books[(item.coin, item.venue)] = item

        now = time.time()
        snapshot: dict[str, tuple[float, int, float]] = {}
        for coin in list(self.coins):
            coin_books = [b for (c, _), b in self._books.items() if c == coin]
            price, n_venues, staleness = compute_cf_rti_proxy(coin, coin_books, now_ts=now)
            if price is not None:
                self.latest_price[coin] = price
                self.latest_ts[coin] = now
                self.latest_venues[coin] = n_venues
                self.history.setdefault(coin, deque(maxlen=4000)).append((now, price))
                snapshot[coin] = (price, n_venues, staleness)
        return snapshot

    def get_staleness(self, coin: str, now_ts: float | None = None) -> float:
        now = now_ts if now_ts is not None else time.time()
        last = self.latest_ts.get(coin.upper())
        if last is None:
            return 60.0
        return max(0.0, now - last)

    def get_window_average(self, coin: str, start_ts: float, end_ts: float) -> tuple[float | None, int]:
        """Compute observed arithmetic mean of proxy ticks within [start_ts, end_ts)."""
        hist = self.history.get(coin.upper())
        if not hist:
            return None, 0
        vals = [p for t, p in hist if start_ts <= t < end_ts]
        if not vals:
            return None, 0
        return float(sum(vals) / len(vals)), len(vals)

    def get_recent_return(self, coin: str, lookback_s: float, now_ts: float | None = None) -> float:
        now = now_ts if now_ts is not None else time.time()
        hist = self.history.get(coin.upper())
        if not hist or len(hist) < 2:
            return 0.0
        curr_t, curr_p = hist[-1]
        target_t = now - lookback_s
        ref_p = None
        for t, p in reversed(hist):
            if t <= target_t:
                ref_p = p
                break
        if ref_p is None or ref_p <= 0 or curr_p <= 0:
            return 0.0
        return math.log(curr_p / ref_p)
