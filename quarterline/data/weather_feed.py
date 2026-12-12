"""Free Open-Meteo 30-member GFS/ECMWF weather ensemble + AWC METAR observation feed.

Zero API key, $0 cost, lightweight per-city cache suitable for 0.1 vCPU / 256 MB RAM.
Maps Kalshi official NWS climate station cities to exact airport/station coordinates and ICAO
station codes, fetches live intraday METAR observations from Aviation Weather Center so already-
exceeded temperature brackets truncate cleanly to p ~ 0, and computes kernel-smoothed ensemble
probabilities for `between`, `greater`, and `less` temperature brackets.
"""

from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import numpy as np
from scipy import stats

logger = logging.getLogger("quarterline.weather")

OPEN_METEO_ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
AWC_METAR_URL = "https://aviationweather.gov/api/data/metar"

# Official NWS climate station coordinates used by Kalshi temperature settlements
# Maps normalized city suffix codes -> (lat, lon, iana_timezone, canonical_city)
WEATHER_CITY_COORDS: dict[str, tuple[float, float, str, str]] = {
    "NY": (40.7829, -73.9654, "America/New_York", "NYC"),       # Central Park KNYC
    "NYC": (40.7829, -73.9654, "America/New_York", "NYC"),
    "CHI": (41.7868, -87.7522, "America/Chicago", "CHI"),       # Chicago Midway KMDW
    "MIA": (25.7959, -80.2870, "America/New_York", "MIA"),      # Miami Intl KMIA
    "AUS": (30.1945, -97.6699, "America/Chicago", "AUS"),       # Austin-Bergstrom KAUS
    "DEN": (39.8561, -104.6737, "America/Denver", "DEN"),       # Denver Intl KDEN
    "LAX": (33.9425, -118.4081, "America/Los_Angeles", "LAX"),  # LAX
    "PHI": (39.8744, -75.2424, "America/New_York", "PHI"),      # Philadelphia Intl KPHL
    "PHIL": (39.8744, -75.2424, "America/New_York", "PHI"),
    "DAL": (32.8998, -97.0403, "America/Chicago", "DAL"),       # Dallas/Fort Worth KDFW
    "HOU": (29.6454, -95.2789, "America/Chicago", "HOU"),       # Houston Hobby KHOU
    "ATL": (33.6407, -84.4277, "America/New_York", "ATL"),      # Hartsfield-Jackson KATL
    "BOS": (42.3656, -71.0096, "America/New_York", "BOS"),      # Boston Logan KBOS
    "SEA": (47.4502, -122.3088, "America/Los_Angeles", "SEA"),  # Sea-Tac KSEA
    "PHX": (33.4343, -112.0116, "America/Phoenix", "PHX"),      # Phoenix Sky Harbor KPHX
    "DCA": (38.8512, -77.0402, "America/New_York", "DCA"),      # Reagan National KDCA
    "DC": (38.8512, -77.0402, "America/New_York", "DCA"),
    "LAS": (36.0840, -115.1537, "America/Los_Angeles", "LAS"),  # Harry Reid KLAS
    "SFO": (37.6213, -122.3790, "America/Los_Angeles", "SFO"),  # San Francisco Intl KSFO
    "SAN": (32.7338, -117.1933, "America/Los_Angeles", "SAN"),  # San Diego Intl KSAN
    "KSAN": (32.7338, -117.1933, "America/Los_Angeles", "SAN"),
    "MSP": (44.8848, -93.2223, "America/Chicago", "MSP"),       # Minneapolis KMSP
    "MIN": (44.8848, -93.2223, "America/Chicago", "MSP"),
    "DET": (42.2162, -83.3554, "America/Detroit", "DET"),       # Detroit KDTW
    "OKC": (35.3931, -97.6007, "America/Chicago", "OKC"),       # Will Rogers KOKC
    "SATX": (29.5337, -98.4698, "America/Chicago", "SATX"),     # San Antonio KSAT
    "NOLA": (29.9934, -90.2580, "America/Chicago", "NOLA"),     # New Orleans KMSY
}

CITY_ICAO_STATION: dict[str, str] = {
    "NYC": "KNYC",
    "CHI": "KMDW",
    "MIA": "KMIA",
    "AUS": "KAUS",
    "DEN": "KDEN",
    "LAX": "KLAX",
    "PHI": "KPHL",
    "DAL": "KDFW",
    "HOU": "KHOU",
    "ATL": "KATL",
    "BOS": "KBOS",
    "SEA": "KSEA",
    "PHX": "KPHX",
    "DCA": "KDCA",
    "LAS": "KLAS",
    "SFO": "KSFO",
    "SAN": "KSAN",
    "MSP": "KMSP",
    "DET": "KDTW",
    "OKC": "KOKC",
    "SATX": "KSAT",
    "NOLA": "KMSY",
}

_MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


@dataclass
class WeatherBracketEstimate:
    p_model: float
    n_eff: float
    ens_mean: float
    ens_std: float
    member_count: int
    city_code: str
    target_date: str
    metric: str  # "high" or "low"


def parse_weather_series(series_ticker: str) -> tuple[str, str] | None:
    """Parse a Kalshi temperature series ticker into (metric, canonical_city_code).

    Examples:
        KXHIGHMIA -> ("high", "MIA")
        KXLOWTNYC -> ("low", "NYC")
        KXHIGHTDAL -> ("high", "DAL")
        HIGHCHI -> ("high", "CHI")
        KXLOWTSATX -> ("low", "SATX")
    """
    st = series_ticker.upper().strip()
    metric: str | None = None
    rest = ""
    for prefix, m in (
        ("KXHIGHT", "high"),
        ("KXHIGH", "high"),
        ("KXLOWT", "low"),
        ("KXLOW", "low"),
        ("HIGH", "high"),
        ("LOW", "low"),
    ):
        if st.startswith(prefix):
            metric = m
            rest = st[len(prefix):]
            break
    if metric is None or not rest:
        return None
    # Strip optional leading "EMP" (e.g. KXHIGHTEMPDEN)
    if rest.startswith("EMP"):
        rest = rest[3:]
    # Reject hourly directional or non-daily series like KXHIGHNYD
    if rest in WEATHER_CITY_COORDS:
        return metric, WEATHER_CITY_COORDS[rest][3]
    return None


def parse_target_date_from_ticker(ticker: str) -> str | None:
    """Extract YYYY-MM-DD from Kalshi event/market ticker like KXHIGHMIA-26DEC11-B71.5."""
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})(?:-|$)", ticker.upper())
    if not m:
        return None
    yy, mon_s, dd = int(m.group(1)), m.group(2), int(m.group(3))
    mon = _MONTH_MAP.get(mon_s)
    if not mon:
        return None
    year = 2000 + yy
    try:
        dt = datetime(year, mon, dd)
        return dt.strftime("%Y-%m-%d")
    except ValueError:
        return None


def _interval_from_strike(
    strike_type: str,
    floor_strike: float | None,
    cap_strike: float | None,
) -> tuple[float, float] | None:
    """Map Kalshi integer-rounded NWS bracket into continuous interval (lo, hi)."""
    st = (strike_type or "between").lower()
    if st == "between" and floor_strike is not None and cap_strike is not None:
        return float(floor_strike) - 0.5, float(cap_strike) + 0.5
    if st == "greater" and floor_strike is not None:
        return float(floor_strike) + 0.5, float("inf")
    if st == "greater_or_equal" and floor_strike is not None:
        return float(floor_strike) - 0.5, float("inf")
    if st == "less" and cap_strike is not None:
        return float("-inf"), float(cap_strike) - 0.5
    if st == "less_or_equal" and cap_strike is not None:
        return float("-inf"), float(cap_strike) + 0.5
    return None


def ensemble_bracket_probability(
    members: list[float],
    *,
    strike_type: str,
    floor_strike: float | None,
    cap_strike: float | None,
    seconds_remaining: float = 43200.0,
    metric: str = "high",
    obs_max_f: float | None = None,
    obs_min_f: float | None = None,
    latest_temp_f: float | None = None,
    local_hour: int | None = None,
) -> tuple[float, float, float]:
    """Compute kernel-smoothed ensemble probability for an integer-rounded NWS temperature bracket.

    Conditioned on live intraday ASOS/METAR observations when available:
      - For `high` markets: daily max >= obs_max_f - 0.5°F (already-exceeded lower brackets -> ~0).
        In late afternoon/evening (local_hour >= 17) when temp has already fallen >= 1.5°F below
        obs_max_f, shrinks remaining spread toward NWS station measurement noise (0.85°F).
      - For `low` markets: daily min <= obs_min_f + 0.5°F (already-breached higher brackets -> ~0).
    """
    arr = np.array([x for x in members if math.isfinite(x)], dtype=float)
    if arr.size == 0:
        return 0.5, 0.0, 2.0

    # Apply live intraday observation floor/ceiling before computing kernel spread
    trunc_lo = float("-inf")
    trunc_hi = float("inf")
    post_peak_high = False

    if metric == "high" and obs_max_f is not None and math.isfinite(obs_max_f):
        trunc_lo = float(obs_max_f) - 0.5
        arr = np.maximum(arr, float(obs_max_f))
        if (
            local_hour is not None
            and local_hour >= 17
            and latest_temp_f is not None
            and (obs_max_f - latest_temp_f) >= 1.5
        ):
            # Afternoon peak has already passed and temps are falling; daily high is nearly locked in
            post_peak_high = True
            arr = 0.80 * float(obs_max_f) + 0.20 * arr
    elif metric == "low" and obs_min_f is not None and math.isfinite(obs_min_f):
        trunc_hi = float(obs_min_f) + 0.5
        arr = np.minimum(arr, float(obs_min_f))

    mean_t = float(np.mean(arr))
    std_t = float(np.std(arr))
    if post_peak_high:
        sigma_station = 0.85
    else:
        horizon_days = max(0.0, min(2.5, float(seconds_remaining) / 86400.0))
        sigma_station = math.sqrt(0.85 * 0.85 + 6.0 * horizon_days)
    bw = math.sqrt(sigma_station * sigma_station + (0.35 * std_t) ** 2)

    bounds = _interval_from_strike(strike_type, floor_strike, cap_strike)
    if bounds is None:
        return 0.5, mean_t, std_t

    lo, hi = bounds
    eff_lo = max(lo, trunc_lo)
    eff_hi = min(hi, trunc_hi)

    if eff_lo >= eff_hi:
        # Mathematically impossible given today's already-observed station extreme
        return 1e-3, mean_t, std_t

    def _cdf(bound: float) -> np.ndarray:
        if math.isinf(bound):
            return np.ones_like(arr) if bound > 0 else np.zeros_like(arr)
        return stats.norm.cdf((bound - arr) / bw)

    num = np.maximum(0.0, _cdf(eff_hi) - _cdf(eff_lo))
    denom = np.maximum(1e-9, _cdf(trunc_hi) - _cdf(trunc_lo))
    p = float(np.mean(num / denom))
    p = max(1e-3, min(1.0 - 1e-3, p))
    return p, mean_t, std_t


class WeatherEnsembleFeed:
    """Async cached Open-Meteo 30-member GFS ensemble + AWC METAR observation fetcher (zero API keys)."""

    def __init__(
        self,
        cache_ttl_seconds: float = 1800.0,
        obs_ttl_seconds: float = 600.0,
    ) -> None:
        self.cache_ttl_seconds = cache_ttl_seconds
        self.obs_ttl_seconds = obs_ttl_seconds
        # city_code -> (fetched_mono, {date_str: {"high": [...], "low": [...]}})
        self._cache: dict[str, tuple[float, dict[str, dict[str, list[float]]]]] = {}
        # city_code -> (fetched_mono, {local_date_str: {"obs_max_f", "obs_min_f", "latest_f", "local_hour"}})
        self._obs_cache: dict[str, tuple[float, dict[str, dict[str, float]]]] = {}
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=12.0,
                headers={"User-Agent": "QUARTERLINE-WeatherFeed/0.2"},
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _refresh_metar_obs(self, canonical: str, tz_name: str, force: bool = False) -> None:
        icao = CITY_ICAO_STATION.get(canonical)
        if not icao:
            return
        now_m = time.monotonic()
        cached_obs = self._obs_cache.get(canonical)
        if not force and cached_obs is not None and (now_m - cached_obs[0]) < self.obs_ttl_seconds:
            return
        if self._client is None:
            await self.start()
        assert self._client is not None

        try:
            resp = await self._client.get(
                AWC_METAR_URL,
                params={"ids": icao, "hours": 24, "format": "json"},
            )
            if resp.status_code != 200:
                return
            reports = resp.json()
            if not isinstance(reports, list):
                return
            tz = ZoneInfo(tz_name)
            now_local = datetime.now(timezone.utc).astimezone(tz)
            by_date: dict[str, dict[str, float]] = {}
            # Sort oldest -> newest so latest_f reflects the most recent METAR observation
            parsed_rows: list[tuple[datetime, float]] = []
            for row in reports:
                temp_c = row.get("temp")
                rt = row.get("reportTime")
                if temp_c is None or not rt:
                    continue
                try:
                    dt_utc = datetime.fromisoformat(str(rt).replace("Z", "+00:00"))
                    dt_loc = dt_utc.astimezone(tz)
                    temp_f = float(temp_c) * 9.0 / 5.0 + 32.0
                    parsed_rows.append((dt_loc, temp_f))
                except (TypeError, ValueError):
                    continue
            parsed_rows.sort(key=lambda x: x[0])
            for dt_loc, temp_f in parsed_rows:
                d_str = dt_loc.strftime("%Y-%m-%d")
                entry = by_date.get(d_str)
                if entry is None:
                    by_date[d_str] = {
                        "obs_max_f": temp_f,
                        "obs_min_f": temp_f,
                        "latest_f": temp_f,
                        "local_hour": float(now_local.hour),
                    }
                else:
                    entry["obs_max_f"] = max(entry["obs_max_f"], temp_f)
                    entry["obs_min_f"] = min(entry["obs_min_f"], temp_f)
                    entry["latest_f"] = temp_f
                    entry["local_hour"] = float(now_local.hour)
            if by_date:
                self._obs_cache[canonical] = (now_m, by_date)
        except Exception as exc:
            logger.debug("AWC METAR fetch failed for %s (%s): %s", canonical, icao, exc)

    async def refresh_city(self, city_code: str, force: bool = False) -> None:
        info = WEATHER_CITY_COORDS.get(city_code.upper())
        if not info:
            return
        lat, lon, tz, canonical = info
        now_m = time.monotonic()

        # Always check 10-min live METAR station observations (even when 30-min ensemble is cached)
        await self._refresh_metar_obs(canonical, tz, force=force)

        cached = self._cache.get(canonical)
        if not force and cached is not None and (now_m - cached[0]) < self.cache_ttl_seconds:
            return

        if self._client is None:
            await self.start()
        assert self._client is not None

        try:
            resp = await self._client.get(
                OPEN_METEO_ENSEMBLE_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "daily": "temperature_2m_max,temperature_2m_min",
                    "temperature_unit": "fahrenheit",
                    "models": "gfs_seamless",
                    "forecast_days": 3,
                    "timezone": tz,
                },
            )
            if resp.status_code != 200:
                logger.warning("Open-Meteo HTTP %d for %s", resp.status_code, canonical)
                return
            data = resp.json()
            daily = data.get("daily", {})
            dates = daily.get("time", [])
            by_date: dict[str, dict[str, list[float]]] = {d: {"high": [], "low": []} for d in dates}
            for k, vals in daily.items():
                if not isinstance(vals, list):
                    continue
                if k.startswith("temperature_2m_max_member"):
                    for i, d in enumerate(dates):
                        if i < len(vals) and vals[i] is not None:
                            by_date[d]["high"].append(float(vals[i]))
                elif k.startswith("temperature_2m_min_member"):
                    for i, d in enumerate(dates):
                        if i < len(vals) and vals[i] is not None:
                            by_date[d]["low"].append(float(vals[i]))
            self._cache[canonical] = (now_m, by_date)
        except Exception as exc:
            logger.warning("Open-Meteo fetch failed for %s: %s", canonical, exc)

    def estimate_market(
        self,
        *,
        ticker: str,
        series_ticker: str,
        strike_type: str,
        floor_strike: float | None,
        cap_strike: float | None,
        seconds_remaining: float = 43200.0,
    ) -> WeatherBracketEstimate | None:
        parsed = parse_weather_series(series_ticker)
        if parsed is None:
            return None
        metric, city_code = parsed
        target_date = parse_target_date_from_ticker(ticker)
        if target_date is None:
            return None
        cached = self._cache.get(city_code)
        if cached is None:
            return None
        day_data = cached[1].get(target_date)
        if not day_data:
            return None
        members = day_data.get(metric, [])
        if len(members) < 5:
            return None

        obs_day: dict[str, float] | None = None
        cached_obs = self._obs_cache.get(city_code)
        if cached_obs is not None:
            obs_day = cached_obs[1].get(target_date)

        p, mean_t, std_t = ensemble_bracket_probability(
            members,
            strike_type=strike_type,
            floor_strike=floor_strike,
            cap_strike=cap_strike,
            seconds_remaining=seconds_remaining,
            metric=metric,
            obs_max_f=obs_day["obs_max_f"] if obs_day else None,
            obs_min_f=obs_day["obs_min_f"] if obs_day else None,
            latest_temp_f=obs_day["latest_f"] if obs_day else None,
            local_hour=int(obs_day["local_hour"]) if obs_day else None,
        )
        # Horizon-calibrated effective sample size: reflects real station forecast uncertainty
        horizon_days = max(0.0, min(2.5, float(seconds_remaining) / 86400.0))
        sigma_station = math.sqrt(0.85 * 0.85 + 6.0 * horizon_days)
        total_std = math.sqrt(std_t * std_t + sigma_station * sigma_station)
        n_eff = float(min(30.0, max(8.0, len(members) * (1.2 / max(1.2, total_std)))))
        return WeatherBracketEstimate(
            p_model=p,
            n_eff=n_eff,
            ens_mean=mean_t,
            ens_std=std_t,
            member_count=len(members),
            city_code=city_code,
            target_date=target_date,
            metric=metric,
        )
