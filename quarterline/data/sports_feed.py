"""Free public ESPN sportsbook consensus & live win-probability feed for Kalshi sports markets.

Zero API keys, $0 cost. Uses ESPN's public scoreboard + game summary endpoints:
- Pre-game: devigs DraftKings/ESPN pickcenter American moneylines (multiplicative power devig)
  to obtain sharp sportsbook consensus win probabilities.
- In-game: reads ESPN's live play-by-play win probability (`winprobability[-1]`).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger("quarterline.sports")

LEAGUE_PATHS: dict[str, str] = {
    "NBA": "basketball/nba",
    "NFL": "football/nfl",
    "NHL": "hockey/nhl",
    "MLB": "baseball/mlb",
}

SERIES_TO_LEAGUE: dict[str, str] = {
    "KXNBAGAME": "NBA",
    "KXNFLGAME": "NFL",
    "KXNHLGAME": "NHL",
    "KXMLBGAME": "MLB",
}

# Normalize ESPN <-> Kalshi team abbreviation differences
TEAM_ALIASES: dict[str, str] = {
    "NY": "NYK",
    "GS": "GSW",
    "SA": "SAS",
    "NO": "NOP",
    "WSH": "WAS",
    "UTAH": "UTA",
    "PHO": "PHX",
    "BKN": "BKN",
    "BRK": "BKN",
    "LA": "LAR",
    "JAC": "JAX",
    "TB": "TB",
    "KC": "KC",
    "SF": "SF",
    "GB": "GB",
    "NE": "NE",
    "LV": "LV",
    "SJ": "SJS",
    "NJ": "NJD",
    "VGK": "VGK",
    "UTA": "UTA",
    "MON": "MTL",
    "CAL": "CGY",
    "WIN": "WPG",
}


def normalize_team(code: str) -> str:
    c = code.upper().strip()
    return TEAM_ALIASES.get(c, c)


def american_to_implied_prob(ml: float) -> float:
    """Convert American moneyline odds (e.g. -180, +151) to raw implied probability."""
    if ml < 0:
        return (-ml) / (-ml + 100.0)
    if ml > 0:
        return 100.0 / (ml + 100.0)
    return 0.5


def devig_two_way_moneyline(home_ml: float, away_ml: float) -> tuple[float, float]:
    """Remove sportsbook vig from a two-way moneyline using multiplicative normalization."""
    p_h = american_to_implied_prob(home_ml)
    p_a = american_to_implied_prob(away_ml)
    total = p_h + p_a
    if total <= 0:
        return 0.5, 0.5
    return max(1e-3, min(1.0 - 1e-3, p_h / total)), max(1e-3, min(1.0 - 1e-3, p_a / total))


@dataclass
class SportsGameProb:
    league: str
    event_id: str
    home_team: str
    away_team: str
    p_home: float
    p_away: float
    source: str  # "espn_live_wp", "draftkings_devig", "espn_predictor"
    state: str   # "pre", "in", "post"
    n_eff: float
    updated_ts: float


def parse_kalshi_sports_ticker(ticker: str, series_ticker: str) -> tuple[str, str, str] | None:
    """Parse Kalshi single-game ticker like KXNBAGAME-26DEC15DENPOR-POR -> (league, matchup_str, target_team)."""
    league = SERIES_TO_LEAGUE.get(series_ticker.upper())
    if not league:
        return None
    parts = ticker.upper().split("-")
    if len(parts) < 3:
        return None
    event_part = parts[1]
    target_team = normalize_team(parts[-1])
    # Event part is e.g. 26DEC15DENPOR -> strip leading 7 chars (YYMONDD)
    m = re.match(r"^\d{2}[A-Z]{3}\d{2}([A-Z]+)$", event_part)
    matchup = m.group(1) if m else event_part
    return league, matchup, target_team


class SportsConsensusFeed:
    """Lightweight cached ESPN public sportsbook/live-win-prob feed."""

    def __init__(self, cache_ttl_seconds: float = 90.0) -> None:
        self.cache_ttl_seconds = cache_ttl_seconds
        # (league, home_norm, away_norm) -> SportsGameProb
        self._games: dict[tuple[str, str, str], SportsGameProb] = {}
        self._last_league_fetch: dict[str, float] = {}
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=10.0,
                headers={"User-Agent": "QUARTERLINE-SportsFeed/0.1"},
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def refresh_league(self, league: str, force: bool = False) -> None:
        lg = league.upper()
        path = LEAGUE_PATHS.get(lg)
        if not path:
            return
        now_m = time.monotonic()
        if not force and (now_m - self._last_league_fetch.get(lg, 0.0)) < self.cache_ttl_seconds:
            return
        self._last_league_fetch[lg] = now_m

        if self._client is None:
            await self.start()
        assert self._client is not None

        try:
            from datetime import datetime, timedelta, timezone
            now_utc = datetime.now(timezone.utc)
            date_strs = [
                (now_utc + timedelta(days=d)).strftime("%Y%m%d")
                for d in (0, 1)
            ]
            events: list[dict[str, Any]] = []
            seen_eids: set[str] = set()
            for ds in date_strs:
                sb_resp = await self._client.get(
                    f"https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard",
                    params={"dates": ds},
                )
                if sb_resp.status_code != 200:
                    continue
                for ev in sb_resp.json().get("events", []):
                    eid = str(ev.get("id", ""))
                    if eid and eid not in seen_eids:
                        seen_eids.add(eid)
                        events.append(ev)
            # Cap per-refresh summary fetches to 20 games to keep Northflank 0.1 vCPU light
            for ev in events[:20]:
                state = str(ev.get("status", {}).get("type", {}).get("state", ""))
                if state == "post":
                    continue
                comps = ev.get("competitions", [])
                if not comps:
                    continue
                comp = comps[0]
                competitors = comp.get("competitors", [])
                home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
                away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
                if not home_c or not away_c:
                    continue
                home_t = normalize_team(str(home_c.get("team", {}).get("abbreviation", "")))
                away_t = normalize_team(str(away_c.get("team", {}).get("abbreviation", "")))
                if not home_t or not away_t:
                    continue

                eid = str(ev.get("id", ""))
                if not eid:
                    continue
                summ_resp = await self._client.get(
                    f"https://site.api.espn.com/apis/site/v2/sports/{path}/summary",
                    params={"event": eid},
                )
                if summ_resp.status_code != 200:
                    continue
                summ = summ_resp.json()

                p_home: float | None = None
                source = ""
                n_eff = 25.0

                # 1. Live in-game play-by-play win probability
                if state == "in":
                    wp = summ.get("winprobability") or []
                    if wp:
                        val = wp[-1].get("homeWinPercentage")
                        if val is not None:
                            p_home = max(0.01, min(0.99, float(val)))
                            source = "espn_live_wp"
                            n_eff = 30.0

                # 2. Pre-game DraftKings / ESPN pickcenter sharp moneyline devig
                if p_home is None:
                    pickcenter = summ.get("pickcenter") or []
                    for pc in pickcenter:
                        h_ml = pc.get("homeTeamOdds", {}).get("moneyLine")
                        a_ml = pc.get("awayTeamOdds", {}).get("moneyLine")
                        if h_ml is not None and a_ml is not None:
                            try:
                                p_h, _ = devig_two_way_moneyline(float(h_ml), float(a_ml))
                                p_home = p_h
                                source = "draftkings_devig"
                                n_eff = 35.0
                                break
                            except (TypeError, ValueError):
                                continue

                # 3. Fallback: ESPN BPI/FPI predictor gameProjection
                if p_home is None:
                    pred = summ.get("predictor") or {}
                    gp = pred.get("homeTeam", {}).get("gameProjection")
                    if gp is not None:
                        try:
                            p_home = max(0.02, min(0.98, float(gp) / 100.0))
                            source = "espn_predictor"
                            n_eff = 20.0
                        except (TypeError, ValueError):
                            pass

                if p_home is not None:
                    self._games[(lg, home_t, away_t)] = SportsGameProb(
                        league=lg,
                        event_id=eid,
                        home_team=home_t,
                        away_team=away_t,
                        p_home=p_home,
                        p_away=1.0 - p_home,
                        source=source,
                        state=state,
                        n_eff=n_eff,
                        updated_ts=time.time(),
                    )
        except Exception as exc:
            logger.warning("ESPN sports refresh failed for %s: %s", lg, exc)

    def estimate_market(self, ticker: str, series_ticker: str) -> tuple[float, float, str] | None:
        """Return (p_model, n_eff, source) for a Kalshi single-game sports ticker if matched."""
        parsed = parse_kalshi_sports_ticker(ticker, series_ticker)
        if parsed is None:
            return None
        league, matchup, target_team = parsed
        for (lg, home_t, away_t), gp in self._games.items():
            if lg != league:
                continue
            if target_team not in (home_t, away_t):
                continue
            # Verify both teams appear in the Kalshi matchup string (e.g. DENPOR contains DEN and POR)
            # Check both normalized and common raw prefixes
            if (home_t[:2] in matchup and away_t[:2] in matchup):
                p = gp.p_home if target_team == home_t else gp.p_away
                return p, gp.n_eff, gp.source
        return None
