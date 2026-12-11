"""Free Open-Meteo 30-member GFS/ECMWF weather ensemble feed for Kalshi daily temperature markets.

Zero API key, $0 cost, lightweight 30-minute per-city cache suitable for 0.1 vCPU / 256 MB RAM.
Maps Kalshi official NWS climate station cities to exact airport/station coordinates and computes
kernel-smoothed ensemble probabilities for `between`, `greater`, and `less` temperature brackets.
"""

from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx
import numpy as np
from scipy import stats

logger = logging.getLogger("quarterline.weather")

OPEN_METEO_ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"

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


def ensemble_bracket_probability(
    members: list[float],
    *,
    strike_type: str,
    floor_strike: float | None,
    cap_strike: float | None,
    seconds_remaining: float = 43200.0,
) -> tuple[float, float, float]:
    """Compute kernel-smoothed ensemble probability for an integer-rounded NWS temperature bracket.

    NWS climate reports round daily high/low temperatures to whole integers (°F).
    Therefore:
      - `between` [a, b] covers integer values a..b -> continuous interval [a - 0.5, b + 0.5]
      - `greater` > a covers integer values >= a + 1 -> continuous [a + 0.5, +inf)
      - `greater_or_equal` >= a -> [a - 0.5, +inf)
      - `less` < b covers integer values <= b - 1 -> (-inf, b - 0.5]
      - `less_or_equal` <= b -> (-inf, b + 0.5]

    Convolves the 30-member GFS ensemble with horizon-scaled NWS station RMSE
    sigma_station(tau) = sqrt(0.85^2 + 6.0 * min(2.5, tau / 86400)) (~2.6°F at 24h out,
    shrinking to 0.85°F near settlement) so underdispersed ensemble runs never emit
    extreme 99.6%/0.4% logits that hijack the market prior.
    """
    arr = np.array([x for x in members if math.isfinite(x)], dtype=float)
    if arr.size == 0:
        return 0.5, 0.0, 2.0

    mean_t = float(np.mean(arr))
    std_t = float(np.std(arr))
    horizon_days = max(0.0, min(2.5, float(seconds_remaining) / 86400.0))
    sigma_station = math.sqrt(0.85 * 0.85 + 6.0 * horizon_days)
    bw = math.sqrt(sigma_station * sigma_station + (0.35 * std_t) ** 2)

    st = (strike_type or "between").lower()
    if st == "between" and floor_strike is not None and cap_strike is not None:
        lo = float(floor_strike) - 0.5
        hi = float(cap_strike) + 0.5
        p = float(np.mean(stats.norm.cdf((hi - arr) / bw) - stats.norm.cdf((lo - arr) / bw)))
    elif st == "greater" and floor_strike is not None:
        lo = float(floor_strike) + 0.5
        p = float(np.mean(1.0 - stats.norm.cdf((lo - arr) / bw)))
    elif st == "greater_or_equal" and floor_strike is not None:
        lo = float(floor_strike) - 0.5
        p = float(np.mean(1.0 - stats.norm.cdf((lo - arr) / bw)))
    elif st == "less" and cap_strike is not None:
        hi = float(cap_strike) - 0.5
        p = float(np.mean(stats.norm.cdf((hi - arr) / bw)))
    elif st == "less_or_equal" and cap_strike is not None:
        hi = float(cap_strike) + 0.5
        p = float(np.mean(stats.norm.cdf((hi - arr) / bw)))
    else:
        p = 0.5

    p = max(1e-3, min(1.0 - 1e-3, p))
    return p, mean_t, std_t


class WeatherEnsembleFeed:
    """Async cached Open-Meteo 30-member GFS ensemble fetcher (zero API keys)."""

    def __init__(self, cache_ttl_seconds: float = 1800.0) -> None:
        self.cache_ttl_seconds = cache_ttl_seconds
        # city_code -> (fetched_mono, {date_str: {"high": [...], "low": [...]}})
        self._cache: dict[str, tuple[float, dict[str, dict[str, list[float]]]]] = {}
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=12.0,
                headers={"User-Agent": "QUARTERLINE-WeatherFeed/0.1"},
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def refresh_city(self, city_code: str, force: bool = False) -> None:
        info = WEATHER_CITY_COORDS.get(city_code.upper())
        if not info:
            return
        lat, lon, tz, canonical = info
        now_m = time.monotonic()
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

        p, mean_t, std_t = ensemble_bracket_probability(
            members,
            strike_type=strike_type,
            floor_strike=floor_strike,
            cap_strike=cap_strike,
            seconds_remaining=seconds_remaining,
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
