"""Live API Scout probe for Kalshi public REST API, spot orderbooks, and perp venues."""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from datetime import datetime, timezone
from typing import Any

import httpx

KALSHI_BASES = [
    "https://api.elections.kalshi.com/trade-api/v2",
    "https://external-api.kalshi.com/trade-api/v2",
]


async def probe_kalshi(client: httpx.AsyncClient) -> dict[str, Any]:
    report: dict[str, Any] = {"bases": {}, "discovered_15m": [], "freshness_audit": {}}

    active_base = None
    for base in KALSHI_BASES:
        t0 = time.perf_counter()
        try:
            r = await client.get(f"{base}/exchange/status", timeout=10.0)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            report["bases"][base] = {
                "status": r.status_code,
                "latency_ms": ms,
                "body": r.json() if r.status_code == 200 else r.text[:200],
            }
            if r.status_code == 200 and active_base is None:
                active_base = base
        except Exception as e:
            report["bases"][base] = {"error": str(e)}

    if not active_base:
        return report

    report["active_base"] = active_base

    # 1. Discover 15-minute markets from open markets & known crypto series
    series_found: dict[str, dict[str, Any]] = {}
    cursor = None
    pages = 0
    while pages < 8:
        params: dict[str, Any] = {"status": "open", "limit": 200}
        if cursor:
            params["cursor"] = cursor
        r = await client.get(f"{active_base}/markets", params=params, timeout=15.0)
        if r.status_code != 200:
            report["markets_list_error"] = {"status": r.status_code, "body": r.text[:300]}
            break
        data = r.json()
        markets = data.get("markets", [])
        for m in markets:
            ot = m.get("open_time")
            ct = m.get("close_time")
            if ot and ct:
                try:
                    t_open = datetime.fromisoformat(ot.replace("Z", "+00:00"))
                    t_close = datetime.fromisoformat(ct.replace("Z", "+00:00"))
                    dur = (t_close - t_open).total_seconds()
                    if 840 <= dur <= 960:  # ~15 minutes
                        st = m.get("series_ticker") or m.get("ticker", "").split("-")[0]
                        if st not in series_found:
                            series_found[st] = {
                                "series_ticker": st,
                                "sample_ticker": m.get("ticker"),
                                "duration_s": dur,
                                "title": m.get("title"),
                                "keys": sorted(list(m.keys())),
                                "sample_market": {
                                    k: m.get(k)
                                    for k in [
                                        "ticker", "event_ticker", "series_ticker", "status",
                                        "open_time", "close_time", "expiration_time",
                                        "yes_bid", "yes_ask", "no_bid", "no_ask",
                                        "yes_bid_dollars", "yes_ask_dollars",
                                        "no_bid_dollars", "no_ask_dollars",
                                        "last_price", "last_price_dollars",
                                        "volume", "volume_fp", "liquidity_dollars",
                                        "floor_strike", "cap_strike", "strike_type",
                                        "rules_primary", "rules_secondary",
                                    ]
                                    if k in m
                                },
                            }
                except Exception:
                    pass
        cursor = data.get("cursor")
        pages += 1
        if not cursor or not markets:
            break

    # Also explicitly check KXBTC15M, KXETH15M, KXSOL15M, KXXRP15M in case pagination missed them
    for st in ["KXBTC15M", "KXETH15M", "KXSOL15M", "KXXRP15M"]:
        if st not in series_found:
            r = await client.get(
                f"{active_base}/markets",
                params={"series_ticker": st, "status": "open", "limit": 5},
                timeout=10.0,
            )
            if r.status_code == 200:
                ms = r.json().get("markets", [])
                if ms:
                    m = ms[0]
                    t_open = datetime.fromisoformat(m["open_time"].replace("Z", "+00:00"))
                    t_close = datetime.fromisoformat(m["close_time"].replace("Z", "+00:00"))
                    series_found[st] = {
                        "series_ticker": st,
                        "sample_ticker": m.get("ticker"),
                        "duration_s": (t_close - t_open).total_seconds(),
                        "title": m.get("title"),
                        "keys": sorted(list(m.keys())),
                        "sample_market": {
                            k: m.get(k)
                            for k in [
                                "ticker", "event_ticker", "series_ticker", "status",
                                "open_time", "close_time", "expiration_time",
                                "yes_bid", "yes_ask", "no_bid", "no_ask",
                                "yes_bid_dollars", "yes_ask_dollars",
                                "no_bid_dollars", "no_ask_dollars",
                                "last_price", "last_price_dollars",
                                "volume", "volume_fp", "liquidity_dollars",
                                "floor_strike", "cap_strike", "strike_type",
                                "rules_primary", "rules_secondary",
                            ]
                            if k in m
                        },
                    }

    # Fetch series metadata for each discovered series
    for st, info in series_found.items():
        r = await client.get(f"{active_base}/series/{st}", timeout=10.0)
        if r.status_code == 200:
            s_obj = r.json().get("series", r.json())
            info["series_meta"] = {
                k: s_obj.get(k)
                for k in ["ticker", "title", "category", "fee_type", "fee_multiplier", "frequency", "settlement_sources"]
                if k in s_obj
            }
            info["series_keys"] = sorted(list(s_obj.keys()))
        else:
            info["series_meta_error"] = r.status_code

    report["discovered_15m"] = list(series_found.values())

    # 2. Test orderbook, market detail, trades, candlesticks on first discovered ticker
    sample_ticker = None
    sample_series = None
    if series_found:
        first_key = "KXBTC15M" if "KXBTC15M" in series_found else next(iter(series_found))
        sample_series = first_key
        sample_ticker = series_found[first_key]["sample_ticker"]

    if sample_ticker:
        r_ob = await client.get(f"{active_base}/markets/{sample_ticker}/orderbook", timeout=10.0)
        report["orderbook_probe"] = {
            "ticker": sample_ticker,
            "status": r_ob.status_code,
            "headers": {k: v for k, v in r_ob.headers.items() if k.lower() in ("cache-control", "age", "x-cache", "date", "etag")},
            "body_preview": r_ob.json() if r_ob.status_code == 200 else r_ob.text[:300],
        }
        r_tr = await client.get(f"{active_base}/markets/trades", params={"ticker": sample_ticker, "limit": 10}, timeout=10.0)
        report["trades_probe"] = {
            "ticker": sample_ticker,
            "status": r_tr.status_code,
            "body_preview": r_tr.json() if r_tr.status_code == 200 else r_tr.text[:300],
        }
        # Freshness audit: 15 polls spaced 1.0s apart
        ob_latencies = []
        mkt_latencies = []
        tr_latencies = []
        trade_lags = []
        ob_changes = 0
        prev_ob_raw = None
        for _ in range(15):
            now_utc = datetime.now(timezone.utc)
            t0 = time.perf_counter()
            ro, rm, rt = await asyncio.gather(
                client.get(f"{active_base}/markets/{sample_ticker}/orderbook", timeout=10.0),
                client.get(f"{active_base}/markets/{sample_ticker}", timeout=10.0),
                client.get(f"{active_base}/markets/trades", params={"ticker": sample_ticker, "limit": 5}, timeout=10.0),
            )
            dt_ms = (time.perf_counter() - t0) * 1000
            ob_latencies.append(dt_ms)
            if ro.status_code == 200:
                raw = ro.text
                if prev_ob_raw is not None and raw != prev_ob_raw:
                    ob_changes += 1
                prev_ob_raw = raw
            if rt.status_code == 200:
                trades = rt.json().get("trades", [])
                if trades:
                    ct = trades[0].get("created_time")
                    if ct:
                        t_tr = datetime.fromisoformat(ct.replace("Z", "+00:00"))
                        trade_lags.append((now_utc - t_tr).total_seconds())
            await asyncio.sleep(1.0)

        report["freshness_audit"] = {
            "ticker": sample_ticker,
            "polls": 15,
            "ob_changes_in_15s": ob_changes,
            "rtt_ms_median": round(statistics.median(ob_latencies), 1) if ob_latencies else None,
            "rtt_ms_p95": round(sorted(ob_latencies)[int(0.95 * (len(ob_latencies) - 1))], 1) if ob_latencies else None,
            "latest_trade_age_s_min": round(min(trade_lags), 2) if trade_lags else None,
            "latest_trade_age_s_median": round(statistics.median(trade_lags), 2) if trade_lags else None,
        }

    return report


async def probe_venues(client: httpx.AsyncClient) -> dict[str, Any]:
    endpoints = {
        "spot_coinbase": ("GET", "https://api.exchange.coinbase.com/products/BTC-USD/book?level=2", None),
        "spot_kraken": ("GET", "https://api.kraken.com/0/public/Depth?pair=XBTUSD&count=10", None),
        "spot_bitstamp": ("GET", "https://www.bitstamp.net/api/v2/order_book/btcusd/", None),
        "spot_gemini": ("GET", "https://api.gemini.com/v1/book/btcusd?limit_bids=10&limit_asks=10", None),
        "perp_binance": ("GET", "https://fapi.binance.com/fapi/v1/ticker/bookTicker?symbol=BTCUSDT", None),
        "perp_bybit": ("GET", "https://api.bybit.com/v5/market/tickers?category=linear&symbol=BTCUSDT", None),
        "perp_okx": ("GET", "https://www.okx.com/api/v5/market/ticker?instId=BTC-USDT-SWAP", None),
        "perp_hyperliquid": ("POST", "https://api.hyperliquid.xyz/info", {"type": "l2Book", "coin": "BTC"}),
        "perp_kraken_futures": ("GET", "https://futures.kraken.com/derivatives/api/v3/tickers", None),
    }

    async def _check(name: str, method: str, url: str, body: Any) -> tuple[str, dict[str, Any]]:
        t0 = time.perf_counter()
        try:
            if method == "POST":
                r = await client.post(url, json=body, timeout=8.0)
            else:
                r = await client.get(url, timeout=8.0)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            ok = r.status_code == 200
            return name, {
                "reachable": ok,
                "status": r.status_code,
                "latency_ms": ms,
                "preview": r.text[:160],
            }
        except Exception as e:
            return name, {"reachable": False, "error": str(e)}

    results = await asyncio.gather(*[_check(n, m, u, b) for n, (m, u, b) in endpoints.items()])
    return dict(results)


async def main() -> None:
    async with httpx.AsyncClient(headers={"User-Agent": "QUARTERLINE-Scout/0.1"}) as client:
        kalshi_res, venue_res = await asyncio.gather(probe_kalshi(client), probe_venues(client))
    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "kalshi": kalshi_res,
        "venues": venue_res,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
