"""Dynamic universe discovery for all 15-minute Kalshi markets and series rules parsing."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from quarterline.data.kalshi_client import KalshiPublicClient


@dataclass
class DiscoveredSeries:
    series_ticker: str
    title: str
    category: str
    underlying: str | None
    settlement_index: str | None
    settlement_precision: int
    target_rule: str
    averaging_method: str
    tie_rule: str
    fee_type: str
    fee_multiplier: float
    maker_multiplier: float
    model_mode: str  # "settlement_kernel" or "microstructure_only"
    rules_json: dict[str, Any]


def parse_series_rules_deterministic(
    series_ticker: str,
    series_meta: dict[str, Any],
    sample_market: dict[str, Any],
) -> DiscoveredSeries:
    """Extract underlying, settlement index, averaging, tie rule, and fees from live API fields."""
    rules_primary = str(sample_market.get("rules_primary", ""))
    rules_secondary = str(sample_market.get("rules_secondary", ""))
    title = str(series_meta.get("title") or sample_market.get("title") or series_ticker)
    combined = f"{title} {rules_primary} {rules_secondary}"

    # Identify CF Benchmarks RTI index & underlying coin from rules text
    underlying: str | None = None
    settlement_index: str | None = None
    if re.search(r"\bBRTI\b", combined, re.I):
        underlying = "BTC"
        settlement_index = "BRTI"
    else:
        m_rti = re.search(r"\b([A-Z]{2,6})USDRTI\b", combined)
        if m_rti:
            underlying = m_rti.group(1).upper()
            settlement_index = f"{underlying}USDRTI"
        else:
            # Generic fallback regex on title e.g. "BTC price up in next 15 mins?"
            m_coin = re.search(r"\b(BTC|ETH|SOL|XRP|DOGE|ADA|AVAX|LINK|LTC|SUI)\b", title, re.I)
            if m_coin:
                underlying = m_coin.group(1).upper()

    # Precision from rules_secondary ("rounded to the nearest X decimal places")
    m_prec = re.search(r"nearest\s+(\d+)\s+decimal", rules_secondary, re.I)
    precision = int(m_prec.group(1)) if m_prec else (4 if underlying in ("SOL", "XRP", "DOGE") else 2)

    # Averaging method
    if re.search(r"simple average of the sixty seconds|60\s+RTI\s+prices", combined, re.I):
        averaging_method = "60s_simple_avg"
    else:
        averaging_method = "unknown"

    # Tie rule from strike_type and rules text
    strike_type = str(sample_market.get("strike_type") or "")
    if strike_type == "greater_or_equal" or re.search(r"\bat least\b", rules_primary, re.I):
        tie_rule = "greater_or_equal"
    elif strike_type == "greater":
        tie_rule = "greater"
    else:
        tie_rule = strike_type or "greater_or_equal"

    # Fees from series metadata
    fee_type = str(series_meta.get("fee_type") or "quadratic")
    fee_multiplier = float(series_meta.get("fee_multiplier") or 1.0)
    # 15m crypto series have maker_multiplier = 0.0 unless explicitly overridden
    maker_multiplier = 0.0

    # Can we run Section 3.1 Settlement Average Kernel?
    has_target = sample_market.get("floor_strike") is not None
    can_kernel = (
        underlying is not None
        and averaging_method == "60s_simple_avg"
        and has_target
    )
    model_mode = "settlement_kernel" if can_kernel else "microstructure_only"

    rules_dict = {
        "underlying": underlying,
        "settlement_index": settlement_index,
        "settlement_precision": precision,
        "averaging_method": averaging_method,
        "tie_rule": tie_rule,
        "target_field": "floor_strike",
        "model_mode": model_mode,
    }
    return DiscoveredSeries(
        series_ticker=series_ticker,
        title=title,
        category=str(series_meta.get("category") or ""),
        underlying=underlying,
        settlement_index=settlement_index,
        settlement_precision=precision,
        target_rule="60s simple average before open (floor_strike)" if has_target else "unparsed",
        averaging_method=averaging_method,
        tie_rule=tie_rule,
        fee_type=fee_type,
        fee_multiplier=fee_multiplier,
        maker_multiplier=maker_multiplier,
        model_mode=model_mode,
        rules_json=rules_dict,
    )


def is_mve_parlay_market(parsed: dict[str, Any]) -> bool:
    """Detect Kalshi MVE cross-category parlays or non-physics multi-asset leadership tournaments."""
    st = str(parsed.get("series_ticker") or "").upper()
    tkr = str(parsed.get("ticker") or "").upper()
    if st.startswith("KXMVE") or tkr.startswith("KXMVE"):
        return True
    # Multi-asset relative-return leadership tournaments (e.g. KXCRYPTOLEAD15M) have no single-coin
    # floor_strike or 60s settlement average physics and systematically bleed alpha.
    if st.startswith("KXCRYPTOLEAD") or tkr.startswith("KXCRYPTOLEAD"):
        return True
    if parsed.get("mve_collection_ticker"):
        return True
    legs = parsed.get("mve_selected_legs")
    if isinstance(legs, list) and len(legs) > 0:
        return True
    return False


async def discover_15m_universe(
    client: KalshiPublicClient,
    llm_rules_parser: Any | None = None,
) -> tuple[dict[str, DiscoveredSeries], list[dict[str, Any]]]:
    """Scan open markets and keep EVERY genuine 15-minute single-event market.

    Never relies on a hardcoded series list. Excludes multi-leg MVE cross-category parlays
    (e.g. KXMVECROSSCATEGORY) that occasionally have 15m close windows during live events
    but have zero spot/settlement pricing physics.
    """
    open_markets = await client.list_markets(status="open", limit=200, max_pages=10)
    matched_markets: dict[str, dict[str, Any]] = {}
    series_samples: dict[str, dict[str, Any]] = {}

    def _consider(raw_m: dict[str, Any]) -> None:
        parsed = client.parse_market_fields(raw_m)
        if is_mve_parlay_market(parsed):
            return
        ot, ct = parsed["open_time"], parsed["close_time"]
        if not ot or not ct:
            return
        dur = (ct - ot).total_seconds()
        if 840.0 <= dur <= 960.0:
            tkr = parsed["ticker"]
            matched_markets[tkr] = parsed
            st = parsed["series_ticker"]
            if st not in series_samples:
                series_samples[st] = parsed

    for m in open_markets:
        _consider(m)

    # Also scan GET /series for any series whose frequency == 'fifteen_min' so we never miss
    # a 15m series that wasn't in the first 2,000 open markets pagination window.
    try:
        series_resp = await client._get("/series", params={"category": "Crypto"})
        for s in series_resp.get("series", []):
            if str(s.get("frequency", "")).lower() == "fifteen_min":
                st = str(s.get("ticker", ""))
                if st and st not in series_samples:
                    ms = await client.list_markets(status="open", series_ticker=st, limit=20, max_pages=1)
                    for m in ms:
                        _consider(m)
    except Exception:
        pass

    discovered_series: dict[str, DiscoveredSeries] = {}
    for st, sample in series_samples.items():
        try:
            s_meta = await client.get_series(st)
        except Exception:
            s_meta = {"ticker": st}
        ds = parse_series_rules_deterministic(st, s_meta, sample)

        # If deterministic parser couldn't classify it and LLM parser is provided, try validated LLM parse
        if ds.model_mode == "microstructure_only" and llm_rules_parser is not None:
            try:
                llm_out = await llm_rules_parser(sample["rules_primary"], sample["rules_secondary"], sample)
                if llm_out and llm_out.get("validated") and llm_out.get("underlying"):
                    ds.underlying = str(llm_out["underlying"]).upper()
                    ds.settlement_index = llm_out.get("settlement_index")
                    ds.averaging_method = llm_out.get("averaging_method", ds.averaging_method)
                    ds.tie_rule = llm_out.get("tie_rule", ds.tie_rule)
                    if sample.get("floor_strike") is not None and ds.averaging_method == "60s_simple_avg":
                        ds.model_mode = "settlement_kernel"
                    ds.rules_json = llm_out
            except Exception:
                pass

        discovered_series[st] = ds

    return discovered_series, list(matched_markets.values())


# Core Multi-Category v1 curated high-edge series families (zero hardcoded trading limits)
_CRYPTO_DAILY_SERIES: dict[str, str] = {
    "KXBTC": "BTC",
    "KXBTCD": "BTC",
    "KXETH": "ETH",
    "KXETHD": "ETH",
    "KXSOL": "SOL",
    "KXSOLD": "SOL",
    "KXXRP": "XRP",
    "KXXRPD": "XRP",
}

_FINANCIALS_SERIES: dict[str, str] = {
    "KXINX": "SPX",
    "KXINXU": "SPX",
    "KXSPX": "SPX",
    "KXNASDAQ100": "NDX",
    "KXNASDAQ100U": "NDX",
    "KXNDX": "NDX",
}

_SPORTS_SERIES: dict[str, str] = {
    "KXNBAGAME": "NBA",
    "KXNFLGAME": "NFL",
    "KXNHLGAME": "NHL",
    "KXMLBGAME": "MLB",
}

_WEATHER_PREFERRED_SERIES: list[str] = [
    "KXHIGHNY", "KXLOWTNYC", "KXHIGHCHI", "KXLOWTCHI",
    "KXHIGHMIA", "KXLOWTMIA", "KXHIGHAUS", "KXLOWTAUS",
    "KXHIGHDEN", "KXLOWTDEN", "KXHIGHLAX", "KXLOWTLAX",
    "KXHIGHPHIL", "KXLOWTPHIL", "KXHIGHTDAL", "KXLOWTDAL",
    "KXHIGHTHOU", "KXLOWTHOU", "KXHIGHTATL", "KXLOWTATL",
    "KXHIGHTBOS", "KXLOWTBOS", "KXHIGHTSEA", "KXLOWTSEA",
    "KXHIGHTPHX", "KXLOWTPHX", "KXHIGHTSFO", "KXLOWTSFO",
    "KXHIGHTSAN", "KXLOWTSAN",
]


def _has_active_quote(parsed: dict[str, Any]) -> bool:
    """Return True if a market has a live tradable quote (not a dead 0c/100c empty shell)."""
    yb, ya = parsed.get("yes_bid"), parsed.get("yes_ask")
    nb, na = parsed.get("no_bid"), parsed.get("no_ask")
    if yb is not None and ya is not None and (0.01 <= yb <= 0.99 or 0.01 <= ya <= 0.99):
        return True
    if nb is not None and na is not None and (0.01 <= nb <= 0.99 or 0.01 <= na <= 0.99):
        return True
    return False


async def discover_multicategory_universe(
    client: KalshiPublicClient,
    *,
    enable_15m_crypto: bool = False,
    enable_weather: bool = True,
    enable_crypto_daily: bool = True,
    enable_financials: bool = True,
    enable_sports: bool = True,
    max_horizon_hours: float = 48.0,
    max_active_markets: int = 60,
    llm_rules_parser: Any | None = None,
) -> tuple[dict[str, DiscoveredSeries], list[dict[str, Any]]]:
    """Discover high-edge multi-category Kalshi markets across Weather, Hourly/Daily Crypto,
    S&P 500 / Nasdaq-100 Financials, Sports Single-Game outcomes, and optional 15m Crypto.

    Every market discovered belongs to a category with a real mathematical or data pricing model
    (and multi-bracket events automatically feed the universal structural arbitrage scanner).
    """
    from quarterline.data.weather_feed import parse_weather_series

    now_utc = datetime.now(timezone.utc)
    max_horizon_s = max(3600.0, float(max_horizon_hours) * 3600.0)

    discovered_series: dict[str, DiscoveredSeries] = {}
    matched_markets: dict[str, dict[str, Any]] = {}

    # 1. Optional 15-minute crypto (disabled by default in Multi-Category v1)
    if enable_15m_crypto:
        s15, m15 = await discover_15m_universe(client, llm_rules_parser=llm_rules_parser)
        discovered_series.update(s15)
        for m in m15:
            matched_markets[m["ticker"]] = m

    def _register_series(
        st: str,
        *,
        title: str,
        category: str,
        underlying: str | None,
        model_mode: str,
        fee_type: str = "quadratic",
        fee_multiplier: float = 1.0,
        maker_multiplier: float = 0.0,
    ) -> None:
        if st in discovered_series:
            return
        discovered_series[st] = DiscoveredSeries(
            series_ticker=st,
            title=title,
            category=category,
            underlying=underlying,
            settlement_index=underlying,
            settlement_precision=2,
            target_rule=model_mode,
            averaging_method="point_in_time",
            tie_rule="greater_or_equal",
            fee_type=fee_type,
            fee_multiplier=fee_multiplier,
            maker_multiplier=maker_multiplier,
            model_mode=model_mode,
            rules_json={"model_mode": model_mode, "underlying": underlying, "category": category},
        )

    def _admit_market(raw_m: dict[str, Any], *, max_rem_s: float) -> dict[str, Any] | None:
        parsed = client.parse_market_fields(raw_m)
        if is_mve_parlay_market(parsed):
            return None
        ct = parsed.get("close_time")
        if ct is None:
            return None
        rem = (ct - now_utc).total_seconds()
        if rem <= 60.0 or rem > max_rem_s:
            return None
        if not _has_active_quote(parsed):
            return None
        return parsed

    # 2. Daily Weather Ensembles (Climate and Weather: High/Low US Cities)
    max_close_ts_std = int(now_utc.timestamp() + max_horizon_s)
    max_close_ts_ext = int(now_utc.timestamp() + max(max_horizon_s, 96.0 * 3600.0))

    if enable_weather:
        weather_added = 0
        for st in _WEATHER_PREFERRED_SERIES:
            if weather_added >= 24:
                break
            parsed_w = parse_weather_series(st)
            if parsed_w is None:
                continue
            metric, city_code = parsed_w
            try:
                raw_ms = await client.list_markets(
                    status="open",
                    series_ticker=st,
                    max_close_ts=max_close_ts_std,
                    limit=40,
                    max_pages=1,
                )
            except Exception:
                continue
            admitted = []
            for rm in raw_ms:
                pm = _admit_market(rm, max_rem_s=max_horizon_s)
                if pm is not None:
                    admitted.append(pm)
            if not admitted:
                continue
            # Keep the soonest event_ticker's full bracket set so structural arb sees all brackets!
            admitted.sort(key=lambda x: x["close_time"])
            soonest_ev = admitted[0]["event_ticker"]
            ev_brackets = [m for m in admitted if m["event_ticker"] == soonest_ev][:8]
            _register_series(
                st,
                title=f"Weather {metric.title()} {city_code}",
                category="Climate and Weather",
                underlying=city_code,
                model_mode="weather_ensemble",
            )
            for pm in ev_brackets:
                matched_markets[pm["ticker"]] = pm
                weather_added += 1

    # 3. Hourly / Daily Crypto Brackets (BTC, ETH, SOL, XRP)
    # Pass max_close_ts + limit=200 so Kalshi returns near-term ATM strikes instead of next-week expiries!
    if enable_crypto_daily:
        crypto_added = 0
        for st, coin in _CRYPTO_DAILY_SERIES.items():
            if crypto_added >= 16:
                break
            try:
                raw_ms = await client.list_markets(
                    status="open",
                    series_ticker=st,
                    max_close_ts=max_close_ts_std,
                    limit=200,
                    max_pages=1,
                )
            except Exception:
                continue
            admitted = []
            for rm in raw_ms:
                pm = _admit_market(rm, max_rem_s=max_horizon_s)
                if pm is not None and (pm.get("floor_strike") is not None or pm.get("cap_strike") is not None):
                    yb, ya = pm.get("yes_bid") or 0.0, pm.get("yes_ask") or 1.0
                    mid = 0.5 * (yb + ya)
                    if 0.04 <= mid <= 0.96:
                        admitted.append(pm)
            if not admitted:
                continue
            admitted.sort(key=lambda x: (x["close_time"], abs(0.5 - 0.5 * ((x.get("yes_bid") or 0.0) + (x.get("yes_ask") or 1.0)))))
            soonest_ev = admitted[0]["event_ticker"]
            ev_mkts = [m for m in admitted if m["event_ticker"] == soonest_ev][:6]
            _register_series(
                st,
                title=f"{coin} Hourly/Daily Brackets",
                category="Crypto",
                underlying=coin,
                model_mode="horizon_kernel",
            )
            for pm in ev_mkts:
                matched_markets[pm["ticker"]] = pm
                crypto_added += 1

    # 4. Financials: S&P 500 & Nasdaq-100 Daily/Weekly Brackets
    if enable_financials:
        fin_added = 0
        for st, idx_sym in _FINANCIALS_SERIES.items():
            if fin_added >= 12:
                break
            try:
                raw_ms = await client.list_markets(
                    status="open",
                    series_ticker=st,
                    max_close_ts=max_close_ts_ext,
                    limit=100,
                    max_pages=1,
                )
            except Exception:
                continue
            admitted = []
            for rm in raw_ms:
                pm = _admit_market(rm, max_rem_s=max(max_horizon_s, 96.0 * 3600.0))
                if pm is not None and (pm.get("floor_strike") is not None or pm.get("cap_strike") is not None):
                    yb, ya = pm.get("yes_bid") or 0.0, pm.get("yes_ask") or 1.0
                    mid = 0.5 * (yb + ya)
                    if 0.04 <= mid <= 0.96:
                        admitted.append(pm)
            if not admitted:
                continue
            admitted.sort(key=lambda x: (x["close_time"], abs(0.5 - 0.5 * ((x.get("yes_bid") or 0.0) + (x.get("yes_ask") or 1.0)))))
            soonest_ev = admitted[0]["event_ticker"]
            ev_mkts = [m for m in admitted if m["event_ticker"] == soonest_ev][:6]
            _register_series(
                st,
                title=f"{idx_sym} Index Brackets",
                category="Financials",
                underlying=idx_sym,
                model_mode="horizon_kernel",
            )
            for pm in ev_mkts:
                matched_markets[pm["ticker"]] = pm
                fin_added += 1

    # 5. Sports Single-Game Outcomes (NBA, NFL, NHL, MLB)
    if enable_sports:
        sports_added = 0
        for st, league in _SPORTS_SERIES.items():
            if sports_added >= 12:
                break
            try:
                raw_ms = await client.list_markets(
                    status="open",
                    series_ticker=st,
                    max_close_ts=max_close_ts_ext,
                    limit=60,
                    max_pages=1,
                )
            except Exception:
                continue
            admitted = []
            for rm in raw_ms:
                pm = _admit_market(rm, max_rem_s=max(max_horizon_s, 96.0 * 3600.0))
                if pm is not None:
                    yb, ya = pm.get("yes_bid") or 0.0, pm.get("yes_ask") or 1.0
                    mid = 0.5 * (yb + ya)
                    if 0.05 <= mid <= 0.95:
                        admitted.append(pm)
            if not admitted:
                continue
            admitted.sort(key=lambda x: x["close_time"])
            _register_series(
                st,
                title=f"{league} Single-Game Outcomes",
                category="Sports",
                underlying=league,
                model_mode="sports_consensus",
            )
            for pm in admitted[:4]:
                matched_markets[pm["ticker"]] = pm
                sports_added += 1

    # Bound total active markets cleanly for Northflank 0.1 vCPU / 256 MB RAM
    all_mkts = list(matched_markets.values())
    if len(all_mkts) > max_active_markets:
        all_mkts.sort(key=lambda x: x["close_time"])
        all_mkts = all_mkts[:max_active_markets]

    return discovered_series, all_mkts

