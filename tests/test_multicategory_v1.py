"""Unit tests for QUARTERLINE Core Multi-Category v1:
- Daily Weather Ensembles (Open-Meteo 30-member bracket probability)
- Universal Structural Arbitrage (mutually exclusive sum & PAVA ladder monotonicity)
- Hourly/Daily Crypto & Equity Index Horizon Kernel (`between`, `greater`, `less`)
- Sports Consensus Moneyline Devigging & Ticker Matching
- Time-Adjusted Kelly Sizing & Cross-Category Correlation Independence
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from quarterline.brain.engine import MarketSnapshotContext, QuarterlineBrain
from quarterline.brain.kernel import horizon_bracket_probability
from quarterline.brain.optimizer import MarketInput, horizon_velocity_multiplier, solve_joint_log_growth
from quarterline.brain.structural_arb import analyze_structural_arbitrage, pava_nonincreasing
from quarterline.data.kalshi_client import ParsedOrderbook
from quarterline.data.sports_feed import (
    SportsConsensusFeed,
    SportsGameProb,
    devig_two_way_moneyline,
    parse_kalshi_sports_ticker,
)
from quarterline.data.weather_feed import (
    ensemble_bracket_probability,
    parse_target_date_from_ticker,
    parse_weather_series,
)
from quarterline.sim.ledger import PaperLedger


def test_weather_series_and_date_parsing():
    assert parse_weather_series("KXHIGHMIA") == ("high", "MIA")
    assert parse_weather_series("KXLOWTNYC") == ("low", "NYC")
    assert parse_weather_series("KXHIGHTDAL") == ("high", "DAL")
    assert parse_weather_series("HIGHCHI") == ("high", "CHI")
    assert parse_weather_series("KXHIGHINFLATION") is None
    assert parse_target_date_from_ticker("KXHIGHMIA-26DEC11-B71.5") == "2026-12-11"
    assert parse_target_date_from_ticker("KXLOWTSAN-26DEC12-T54") == "2026-12-12"


def test_weather_ensemble_partition_sums_to_one():
    members = [70.2 + 0.15 * i for i in range(30)]  # 30 members spanning ~70.2..74.5°F
    brackets = [
        ("less", None, 69.0),
        ("between", 69.0, 70.0),
        ("between", 71.0, 72.0),
        ("between", 73.0, 74.0),
        ("greater", 74.0, None),
    ]
    probs = [
        ensemble_bracket_probability(members, strike_type=st, floor_strike=fl, cap_strike=cp)[0]
        for st, fl, cp in brackets
    ]
    assert abs(sum(probs) - 1.0) < 0.02
    # Center brackets 71-72 and 73-74 should hold the majority of probability mass (accounting for 12h station RMSE)
    assert probs[2] + probs[3] > 0.55


def test_structural_arb_mutually_exclusive_sum():
    # Underpriced 4-bracket weather event: sum(yes_ask) = 0.84 < 1.00
    rows = [
        {"ticker": "W-1", "event_ticker": "EV-W", "strike_type": "less", "floor_strike": None, "cap_strike": 67, "yes_bid": 0.08, "yes_ask": 0.10, "no_bid": 0.90, "no_ask": 0.92, "yes_mid": 0.09},
        {"ticker": "W-2", "event_ticker": "EV-W", "strike_type": "between", "floor_strike": 67, "cap_strike": 68, "yes_bid": 0.28, "yes_ask": 0.30, "no_bid": 0.70, "no_ask": 0.72, "yes_mid": 0.29},
        {"ticker": "W-3", "event_ticker": "EV-W", "strike_type": "between", "floor_strike": 69, "cap_strike": 70, "yes_bid": 0.32, "yes_ask": 0.34, "no_bid": 0.66, "no_ask": 0.68, "yes_mid": 0.33},
        {"ticker": "W-4", "event_ticker": "EV-W", "strike_type": "greater", "floor_strike": 70, "cap_strike": None, "yes_bid": 0.08, "yes_ask": 0.10, "no_bid": 0.90, "no_ask": 0.92, "yes_mid": 0.09},
    ]
    sigs = analyze_structural_arbitrage(rows)
    assert len(sigs) == 4
    assert all(s.arb_kind == "mutually_exclusive_sum" for s in sigs.values())
    assert abs(sum(s.p_fair for s in sigs.values()) - 1.0) < 1e-3
    assert all(s.n_eff >= 75.0 for s in sigs.values())


def test_structural_arb_ladder_monotonicity_pava():
    iso = pava_nonincreasing([0.70, 0.50, 0.60, 0.20])
    assert iso[0] >= iso[1] >= iso[2] >= iso[3]
    assert abs(iso[1] - 0.55) < 1e-6 and abs(iso[2] - 0.55) < 1e-6

    # Inverted threshold ladder: K=96000 trades higher (0.62) than K=95000 (0.50)
    rows = [
        {"ticker": "BTC-95K", "event_ticker": "EV-BTC", "strike_type": "greater", "floor_strike": 95000, "cap_strike": None, "yes_bid": 0.49, "yes_ask": 0.51, "no_bid": 0.49, "no_ask": 0.51, "yes_mid": 0.50},
        {"ticker": "BTC-96K", "event_ticker": "EV-BTC", "strike_type": "greater", "floor_strike": 96000, "cap_strike": None, "yes_bid": 0.61, "yes_ask": 0.63, "no_bid": 0.37, "no_ask": 0.39, "yes_mid": 0.62},
    ]
    sigs = analyze_structural_arbitrage(rows)
    assert "BTC-95K" in sigs and "BTC-96K" in sigs
    assert sigs["BTC-95K"].arb_kind == "ladder_monotonicity"
    assert sigs["BTC-95K"].p_fair > 0.55
    assert sigs["BTC-96K"].p_fair < 0.57


def test_horizon_bracket_probability_conserves_mass():
    spot = 7000.0
    sig = 3.2e-5  # SPX ~16% ann vol
    rem = 86400.0
    p_less = horizon_bracket_probability(spot_price=spot, floor_strike=None, cap_strike=6950.0, strike_type="less", seconds_remaining=rem, sigma_per_sqrt_s=sig).p_model
    p_mid = horizon_bracket_probability(spot_price=spot, floor_strike=6950.0, cap_strike=7050.0, strike_type="between", seconds_remaining=rem, sigma_per_sqrt_s=sig).p_model
    p_gt = horizon_bracket_probability(spot_price=spot, floor_strike=7050.0, cap_strike=None, strike_type="greater", seconds_remaining=rem, sigma_per_sqrt_s=sig).p_model
    assert abs((p_less + p_mid + p_gt) - 1.0) < 1e-3
    assert 0.20 < p_mid < 0.80


def test_sports_devig_and_ticker_matching():
    p_h, p_a = devig_two_way_moneyline(-180, +151)
    assert abs((p_h + p_a) - 1.0) < 1e-6
    assert 0.60 < p_h < 0.64

    parsed = parse_kalshi_sports_ticker("KXNBAGAME-26DEC15DENPOR-POR", "KXNBAGAME")
    assert parsed == ("NBA", "DENPOR", "POR")

    feed = SportsConsensusFeed()
    feed._games[("NBA", "POR", "DEN")] = SportsGameProb(
        league="NBA",
        event_id="123",
        home_team="POR",
        away_team="DEN",
        p_home=0.61,
        p_away=0.39,
        source="draftkings_devig",
        state="pre",
        n_eff=35.0,
        updated_ts=0.0,
    )
    est = feed.estimate_market("KXNBAGAME-26DEC15DENPOR-POR", "KXNBAGAME")
    assert est is not None
    assert abs(est[0] - 0.61) < 1e-6


def test_time_adjusted_kelly_prefers_faster_capital_velocity():
    assert horizon_velocity_multiplier(3600.0) == 1.0
    assert horizon_velocity_multiplier(86400.0) == 1.0
    assert horizon_velocity_multiplier(4 * 86400.0) == pytest.approx(0.5, rel=1e-4)

    # Two identical-edge markets: one settles in 12 hours, one in 9 days
    m_fast = MarketInput(
        ticker="FAST-12H",
        series_ticker="KXHIGHMIA",
        coin="MIA",
        p_star=0.72,
        n_eff=40.0,
        yes_ask=0.52,
        yes_ask_depth=500.0,
        no_ask=0.50,
        no_ask_depth=500.0,
        yes_bid=0.50,
        yes_bid_depth=500.0,
        no_bid=0.48,
        no_bid_depth=500.0,
        seconds_remaining=12 * 3600.0,
    )
    m_slow = MarketInput(
        ticker="SLOW-9D",
        series_ticker="KXNBAGAME",
        coin="NBA",
        p_star=0.72,
        n_eff=40.0,
        yes_ask=0.52,
        yes_ask_depth=500.0,
        no_ask=0.50,
        no_ask_depth=500.0,
        yes_bid=0.50,
        yes_bid_depth=500.0,
        no_bid=0.48,
        no_bid_depth=500.0,
        seconds_remaining=9 * 86400.0,
    )
    res = solve_joint_log_growth(
        cash=500.0,
        markets=[m_fast, m_slow],
        corr_matrix=np.eye(2),
        kappa=0.5,
        num_scenarios=600,
        seed=42,
    )
    qty_by_tkr = {a.ticker: q for a, q in res.selected_actions if a.action == "buy"}
    assert "FAST-12H" in qty_by_tkr and "SLOW-9D" in qty_by_tkr
    # 9-day lockup scales by 1/sqrt(9) = 1/3 compared to 12h market
    assert qty_by_tkr["FAST-12H"] > qty_by_tkr["SLOW-9D"] * 2.5


def test_brain_multicategory_correlation_and_decide():
    brain = QuarterlineBrain(starting_bankroll=500.0, num_scenarios=400)
    corr = brain.estimate_coin_correlation_matrix(["BTC", "ETH", "MIA", "NBA", "SPX"])
    # Crypto-to-crypto keeps 0.65 prior; Weather/Sports/Cross-category are near-independent (0.05)
    assert corr[0, 1] == pytest.approx(0.65)
    assert corr[0, 2] == pytest.approx(0.05)
    assert corr[2, 3] == pytest.approx(0.05)
    assert corr[0, 4] == pytest.approx(0.25)

    now = datetime.now(timezone.utc)
    ob = ParsedOrderbook(
        ticker="KXHIGHMIA-26DEC11-B71.5",
        ts=now,
        yes_bids=[(0.48, 100.0)],
        no_bids=[(0.50, 100.0)],  # yes_ask = 0.50
    )
    ctx = MarketSnapshotContext(
        ticker="KXHIGHMIA-26DEC11-B71.5",
        series_ticker="KXHIGHMIA",
        coin="MIA",
        model_mode="weather_ensemble",
        open_time=now - timedelta(hours=2),
        close_time=now + timedelta(hours=14),
        target_k=71.0,
        cap_strike=72.0,
        strike_type="between",
        event_ticker="KXHIGHMIA-26DEC11",
        fee_type="quadratic",
        fee_multiplier=1.0,
        maker_multiplier=0.0,
        orderbook=ob,
        recent_trades=[],
        proxy_price=71.6,
        proxy_staleness_s=0.0,
        observed_60s_avg=None,
        perp_price=None,
        perp_ret5=0.0,
        perp_ret30=0.0,
        btc_ret5=0.0,
        btc_ret30=0.0,
        external_p_model=0.74,
        external_n_eff=35.0,
    )
    ledger = PaperLedger(starting_bankroll=500.0)
    dec = brain.decide(now=now, contexts=[ctx], ledger=ledger, resting_orders={}, seed=42)
    diag = dec.diagnostics["KXHIGHMIA-26DEC11-B71.5"]
    assert diag.p_model == pytest.approx(0.74)
    assert diag.p_star > 0.55
    assert len(dec.optimizer_result.selected_actions) >= 1


def test_api_category_classification():
    from quarterline.api.app import _classify_category
    from quarterline.db.models import SeriesMeta

    assert _classify_category("KXHIGHMIA") == "Weather"
    assert _classify_category("KXLOWTNYC") == "Weather"
    assert _classify_category("KXNBAGAME") == "Sports"
    assert _classify_category("KXNHLGAME") == "Sports"
    assert _classify_category("KXINXU") == "Financials"
    assert _classify_category("KXNASDAQ100U") == "Financials"
    assert _classify_category("KXBTCD") == "Crypto (Hourly/Daily)"
    assert _classify_category("KXBTC15M") == "Crypto (15m)"
    assert _classify_category("KXETH15M") == "Crypto (15m)"
    sm = SeriesMeta(series_ticker="CUSTOM1", model_mode="weather_ensemble")
    assert _classify_category("CUSTOM1", sm) == "Weather"


def test_weather_horizon_station_rmse_prevents_extreme_logits():
    # Tightly clustered GFS ensemble at 33°F 24h before settlement should NOT emit 99.6% for >30°F
    members = [33.0 + 0.05 * (i - 15) for i in range(30)]
    p_24h, _, _ = ensemble_bracket_probability(
        members, strike_type="greater", floor_strike=30.0, cap_strike=None, seconds_remaining=86400.0
    )
    p_1h, _, _ = ensemble_bracket_probability(
        members, strike_type="greater", floor_strike=30.0, cap_strike=None, seconds_remaining=3600.0
    )
    # 24h out has ~2.6°F station RMSE so P(>30) is realistic (~0.75-0.90), NOT 0.996
    assert 0.70 < p_24h < 0.92
    # Closer to settlement (1h out), certainty increases naturally
    assert p_1h > p_24h


def test_mutually_exclusive_same_event_correlation_is_negative():
    brain = QuarterlineBrain(starting_bankroll=500.0, num_scenarios=400)
    m1 = MarketInput(
        ticker="KXHIGHCHI-26DEC11-B41.5",
        series_ticker="KXHIGHCHI",
        coin="CHI",
        p_star=0.30,
        n_eff=20.0,
        yes_ask=0.25, yes_ask_depth=100, no_ask=0.77, no_ask_depth=100,
        yes_bid=0.23, yes_bid_depth=100, no_bid=0.75, no_bid_depth=100,
        event_ticker="KXHIGHCHI-26DEC11",
        strike_type="between",
    )
    m2 = MarketInput(
        ticker="KXHIGHCHI-26DEC11-B45.5",
        series_ticker="KXHIGHCHI",
        coin="CHI",
        p_star=0.25,
        n_eff=20.0,
        yes_ask=0.20, yes_ask_depth=100, no_ask=0.82, no_ask_depth=100,
        yes_bid=0.18, yes_bid_depth=100, no_bid=0.80, no_bid_depth=100,
        event_ticker="KXHIGHCHI-26DEC11",
        strike_type="between",
    )
    m3 = MarketInput(
        ticker="KXLOWTCHI-26DEC11-B29.5",
        series_ticker="KXLOWTCHI",
        coin="CHI",
        p_star=0.35,
        n_eff=20.0,
        yes_ask=0.35, yes_ask_depth=100, no_ask=0.67, no_ask_depth=100,
        yes_bid=0.33, yes_bid_depth=100, no_bid=0.65, no_bid_depth=100,
        event_ticker="KXLOWTCHI-26DEC11",
        strike_type="between",
    )
    corr = brain.estimate_market_correlation_matrix([m1, m2, m3])
    # Same-event mutually exclusive brackets MUST have negative correlation (fixes fake-hedge bug)
    assert corr[0, 1] < -0.10
    # Same-city high vs low temp is moderately positive (0.50), not +0.99
    assert corr[0, 2] == pytest.approx(0.50)


def test_pooler_upgrades_from_cold_start_microstructure_only():
    brain = QuarterlineBrain(starting_bankroll=500.0, num_scenarios=400)
    # Tick 1: external sports feed temporarily missing -> initialized microstructure_only=True
    p1 = brain._get_pooler("KXNBAGAME", microstructure_only=True)
    assert p1.microstructure_only is True
    assert p1.weights["logit_model"] == pytest.approx(0.0)
    # Tick 2: external sports feed comes online -> upgrades in-place to w_model=0.40
    p2 = brain._get_pooler("KXNBAGAME", microstructure_only=False)
    assert p2 is p1
    assert p2.microstructure_only is False
    assert p2.weights["logit_model"] == pytest.approx(0.40)


def test_bandit_category_isolation_and_integer_contracts():
    from quarterline.brain.bandit import AppetiteBandit

    bandit = AppetiteBandit(starting_bankroll=500.0)
    # Legacy 15m crypto wins must NOT push Weather above warmup kappa=0.25
    for _ in range(15):
        bandit.update_all_shadows(0.04, 0.25, category="Crypto (15m)")
    bandit.choose_kappa(category="Crypto (15m)")
    assert bandit.get_kappa_for_series("KXBTC15M") >= 0.50
    assert bandit.get_kappa_for_series("KXHIGHCHI") == pytest.approx(0.25)
    assert bandit.get_kappa_for_series("KXNBAGAME") == pytest.approx(0.25)

    # Optimizer must output discrete integer contracts (>= 1)
    mk = MarketInput(
        ticker="KXHIGHCHI-26DEC11-B41.5",
        series_ticker="KXHIGHCHI",
        coin="CHI",
        p_star=0.72,
        n_eff=25.0,
        yes_ask=0.52, yes_ask_depth=100, no_ask=0.50, no_ask_depth=100,
        yes_bid=0.50, yes_bid_depth=100, no_bid=0.48, no_bid_depth=100,
        kappa=0.25,
    )
    res = solve_joint_log_growth(cash=500.0, markets=[mk], corr_matrix=np.eye(1), kappa=1.0, num_scenarios=400, seed=7)
    assert len(res.selected_actions) >= 1
    for _, qty in res.selected_actions:
        assert qty >= 1.0 and qty == int(qty)


