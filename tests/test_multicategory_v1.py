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


def test_weather_metar_observation_truncates_impossible_brackets():
    # Forecast ensemble centered at 42°F, but live ASOS METAR already observed a 44.0°F high today!
    members = [41.5 + 0.05 * i for i in range(30)]
    # Impossible lower high bracket 41-42°F ([40.5, 42.5]) MUST collapse to ~0 (1e-3 clamp)
    p_dead_high, _, _ = ensemble_bracket_probability(
        members,
        strike_type="between",
        floor_strike=41.0,
        cap_strike=42.0,
        seconds_remaining=20000.0,
        metric="high",
        obs_max_f=44.0,
        latest_temp_f=39.5,
        local_hour=18,
    )
    assert p_dead_high <= 0.005

    # Post-peak evening (local_hour=18, temp already fell 4.5°F below 44.0°F): 43-44°F bracket dominates
    p_live_high, _, _ = ensemble_bracket_probability(
        members,
        strike_type="between",
        floor_strike=43.0,
        cap_strike=44.0,
        seconds_remaining=20000.0,
        metric="high",
        obs_max_f=44.0,
        latest_temp_f=39.5,
        local_hour=18,
    )
    assert p_live_high > 0.55

    p_center_high, _, _ = ensemble_bracket_probability(
        members,
        strike_type="between",
        floor_strike=43.0,
        cap_strike=44.0,
        seconds_remaining=20000.0,
        metric="high",
        obs_max_f=43.5,
        latest_temp_f=39.5,
        local_hour=18,
    )
    assert p_center_high > 0.75

    # Morning low already hit 27.5°F -> impossible >30°F low bracket ([30.5, +inf)) MUST collapse to ~0
    low_members = [30.0 + 0.05 * i for i in range(30)]
    p_dead_low, _, _ = ensemble_bracket_probability(
        low_members,
        strike_type="greater",
        floor_strike=30.0,
        cap_strike=None,
        seconds_remaining=20000.0,
        metric="low",
        obs_min_f=27.5,
        latest_temp_f=38.0,
        local_hour=18,
    )
    assert p_dead_low <= 0.005


def test_zero_bid_live_book_marks_at_zero_not_cost_basis():
    now = datetime.now(timezone.utc)
    ledger = PaperLedger(starting_bankroll=500.0)
    ledger.record_buy("KXHIGHCHI-DEAD", "KXHIGHCHI", "no", 100.0, 0.15, 0.50)

    # Fresh unpolled position (last_known_bid is None) falls back to cost basis before first book
    val_unpolled, _, _ = ledger.mark_open_positions_at_bid({})
    assert val_unpolled == pytest.approx(15.0)

    # Live orderbook where YES has active bids ($0.99) and NO has ZERO bids -> mark at $0.00!
    live_dead_ob = ParsedOrderbook(ticker="KXHIGHCHI-DEAD", ts=now, yes_bids=[(0.99, 500.0)], no_bids=[])
    val_live, upnl_live, marks_live = ledger.mark_open_positions_at_bid({"KXHIGHCHI-DEAD": live_dead_ob})
    assert val_live == pytest.approx(0.0)
    assert marks_live[("KXHIGHCHI-DEAD", "no")]["bid"] == pytest.approx(0.0)
    assert upnl_live == pytest.approx(-15.50)

    # Once closed (ob is None), preserve last_known_bid=$0.00 instead of bouncing back up to $15.00!
    val_closed, _, _ = ledger.mark_open_positions_at_bid({})
    assert val_closed == pytest.approx(0.0)


def test_same_ticker_yes_no_buy_nets_immediately():
    ledger = PaperLedger(starting_bankroll=500.0)
    ledger.record_buy("KXLOWTNYC-B43.5", "KXLOWTNYC", "no", 10.0, 0.80, 0.0)
    # Buying 25 YES on the same ticker must net 10 pairs at $1.00 payout and leave ONLY YES 15
    ledger.record_buy("KXLOWTNYC-B43.5", "KXLOWTNYC", "yes", 25.0, 0.10, 0.0)
    assert ledger.held_contracts("KXLOWTNYC-B43.5", "no") == pytest.approx(0.0)
    assert ledger.held_contracts("KXLOWTNYC-B43.5", "yes") == pytest.approx(15.0)
    # Realized P&L on netted 10 pairs: 10 * (1.00 - 0.80 - 0.10) = +$1.00
    assert ledger.realized_pnl_singles == pytest.approx(1.0)


def test_same_event_sports_correlation_is_negative_and_kxinxu_pooler_upgrades():
    brain = QuarterlineBrain(starting_bankroll=500.0, num_scenarios=400)
    m_min = MarketInput(
        ticker="KXNBAGAME-26DEC12MINPHX-MIN",
        series_ticker="KXNBAGAME",
        coin="NBA",
        p_star=0.58,
        n_eff=30.0,
        yes_ask=0.58, yes_ask_depth=100, no_ask=0.43, no_ask_depth=100,
        yes_bid=0.57, yes_bid_depth=100, no_bid=0.42, no_bid_depth=100,
        event_ticker="KXNBAGAME-26DEC12MINPHX",
        strike_type="greater_or_equal",
    )
    m_phx = MarketInput(
        ticker="KXNBAGAME-26DEC12MINPHX-PHX",
        series_ticker="KXNBAGAME",
        coin="NBA",
        p_star=0.42,
        n_eff=30.0,
        yes_ask=0.43, yes_ask_depth=100, no_ask=0.58, no_ask_depth=100,
        yes_bid=0.42, yes_bid_depth=100, no_bid=0.57, no_bid_depth=100,
        event_ticker="KXNBAGAME-26DEC12MINPHX",
        strike_type="greater_or_equal",
    )
    corr = brain.estimate_market_correlation_matrix([m_min, m_phx])
    # Opposing teams in the same NBA game must be strongly negatively correlated, NOT +0.95!
    assert corr[0, 1] < -0.50

    # Trained microstructure_only pooler (like KXINXU with 10 windows) must still upgrade cleanly
    pl = brain._get_pooler("KXINXU", microstructure_only=True)
    pl.n_windows_trained = 10
    pl.z[2] = -2.0
    pl_up = brain._get_pooler("KXINXU", microstructure_only=False)
    assert pl_up.microstructure_only is False
    assert pl_up.weights["logit_model"] == pytest.approx(0.40)
    assert pl_up.weights["logit_mkt"] == pytest.approx(0.60)


def test_maker_buy_enforces_integer_clearing_no_fractional_dust():
    from quarterline.sim.simulator import PaperExchangeSimulator

    now = datetime.now(timezone.utc)
    ledger = PaperLedger(starting_bankroll=500.0)
    sim = PaperExchangeSimulator(ledger, latency_seconds=0.0)
    ob = ParsedOrderbook(ticker="T-INT", ts=now, yes_bids=[(0.40, 10.0)], no_bids=[(0.58, 10.0)])
    sim.submit_order(
        decision_ts=now, ticker="T-INT", series_ticker="KXHIGHCHI",
        side="yes", action="buy", order_type="maker", contracts=5.0, limit_price=0.41,
    )
    sim.on_orderbook_snapshot(ob)
    # Fractional public trade of 0.43 contracts must NOT create a 0.43 dust fill
    fills_dust = sim.on_public_trade({"ticker": "T-INT", "ts": now, "yes_price": 0.40, "no_price": 0.60, "count": 0.43, "taker_side": "no"})
    assert len(fills_dust) == 0
    # Trade of 2.43 contracts fills exact integer 2.0 contracts
    fills_int = sim.on_public_trade({"ticker": "T-INT", "ts": now, "yes_price": 0.40, "no_price": 0.60, "count": 2.43, "taker_side": "no"})
    assert len(fills_int) == 1 and fills_int[0].contracts == pytest.approx(2.0)


def test_ftrl_pooler_simplex_projection_prevents_over_sharpening():
    from quarterline.brain.pooling import FTRLLogOddsPooler

    pl = FTRLLogOddsPooler("KXBTCD", microstructure_only=False)
    # Simulate corrupted unconstrained FTRL state that previously caused w_model + w_mkt = 1.430
    pl.z[1] = -3.0
    pl.z[2] = -4.0
    w = pl.weights
    assert w["logit_model"] >= 0.0 and w["logit_mkt"] >= 0.0
    assert (w["logit_model"] + w["logit_mkt"]) == pytest.approx(1.0, abs=1e-6)

    # Exact KXBTCD-26DEC1202-T47399.99 reproduction: model=83.5%, mkt=84.5% must NEVER extrapolate to 91.8%!
    x = pl.build_vector(p_model=0.835, p_mkt=0.845, seconds_remaining=900.0)
    p_pooled = pl.predict(x)
    assert 0.835 <= p_pooled <= 0.845


def test_taker_buy_enforces_integer_clearing_no_fractional_contracts():
    from quarterline.sim.simulator import PaperExchangeSimulator

    now = datetime.now(timezone.utc)
    ledger = PaperLedger(starting_bankroll=500.0)
    sim = PaperExchangeSimulator(ledger, latency_seconds=0.0)
    # Fractional available depth (43.25) on best ask must clear strictly integer 43.0 contracts
    ob = ParsedOrderbook(ticker="KXHIGHCHI-INT", ts=now, yes_bids=[(0.41, 100.0)], no_bids=[(0.58, 43.25)])
    sim.submit_order(
        decision_ts=now, ticker="KXHIGHCHI-INT", series_ticker="KXHIGHCHI",
        side="yes", action="buy", order_type="taker", contracts=50.0, limit_price=0.45,
        decision_book=ob,
    )
    fills = sim.on_orderbook_snapshot(ob)
    assert len(fills) == 1
    assert fills[0].contracts == pytest.approx(43.0)
    assert ledger.held_contracts("KXHIGHCHI-INT", "yes") == pytest.approx(43.0)


def test_zero_bid_tail_taker_blocked_by_logit_lcb_and_spread():
    # Reproduces KXHIGHCHI-26DEC12-T53: ask=$0.01, bid=$0.00 (None), p*=4.6%, n_eff=25
    mk = MarketInput(
        ticker="KXHIGHCHI-26DEC12-T53",
        series_ticker="KXHIGHCHI",
        coin="CHI",
        p_star=0.046,
        n_eff=25.0,
        yes_ask=0.01,
        yes_ask_depth=200.0,
        no_ask=1.00,
        no_ask_depth=0.0,
        yes_bid=None,
        yes_bid_depth=0.0,
        no_bid=0.99,
        no_bid_depth=200.0,
        seconds_remaining=83574.0,
        kappa=0.10,
    )
    res = solve_joint_log_growth(cash=150.0, markets=[mk], corr_matrix=np.eye(1), kappa=0.10, num_scenarios=600, seed=42)
    taker_buys = [a for a, _ in res.selected_actions if a.kind == "taker_buy_yes"]
    assert len(taker_buys) == 0


def test_fractional_kappa_stops_at_target_no_incremental_stacking():
    # Repeated ticks at kappa=0.10 must converge to 0.10 * Full_Kelly, NOT stack to 1.0 * Full_Kelly!
    held = 0.0
    cash = 500.0
    ask = 0.50
    for tick in range(5):
        mk = MarketInput(
            ticker="KXHIGHCHI-26DEC12-B57.5",
            series_ticker="KXHIGHCHI",
            coin="CHI",
            p_star=0.72,
            n_eff=40.0,
            yes_ask=ask, yes_ask_depth=500.0,
            no_ask=0.52, no_ask_depth=500.0,
            yes_bid=0.48, yes_bid_depth=500.0,
            no_bid=0.50, no_bid_depth=500.0,
            held_yes=held,
            kappa=0.10,
        )
        res = solve_joint_log_growth(cash=cash, markets=[mk], corr_matrix=np.eye(1), kappa=0.10, num_scenarios=600, seed=42)
        buy_qty = sum(q for a, q in res.selected_actions if a.action == "buy")
        if tick == 0:
            assert buy_qty >= 5.0
            first_buy = buy_qty
        else:
            # Subsequent ticks must NOT keep stacking up another 10% of the gap
            assert buy_qty <= 1.0
        held += buy_qty
        cash -= buy_qty * ask
    # Total position stays disciplined near initial 0.10 * Full_Kelly (far below full Kelly ~200+ shares)
    assert held <= first_buy + 1.0


def test_ftrl_pooler_zero_locks_bias_on_one_sided_otm_sample():
    from quarterline.brain.pooling import FTRLLogOddsPooler

    pl = FTRLLogOddsPooler("KXSOLD", microstructure_only=False)
    # Reproduce KXSOLD's 82 consecutive OTM 0-YES windows
    for _ in range(82):
        x = pl.build_vector(p_model=0.12, p_mkt=0.10, seconds_remaining=900.0, imbalance=0.8)
        pl.update_window([x], outcome=0)

    w = pl.weights
    assert w["bias"] == pytest.approx(0.0)
    assert abs(w["imbalance"]) <= 0.25 + 1e-9

    # Evaluating a 98% ITM contract must NOT be dragged down to 86% by OTM sample bias
    x_itm = pl.build_vector(p_model=0.98, p_mkt=0.98, seconds_remaining=900.0, imbalance=0.0)
    assert pl.predict(x_itm) >= 0.975


def test_posterior_decile_support_prevents_out_of_support_platt_extrapolation():
    from quarterline.brain.posterior import ConfidencePosterior

    post = ConfidencePosterior("KXSOLD")
    for _ in range(60):
        post.record(0.08, 0)
    for _ in range(22):
        post.record(0.25, 0)

    # Out-of-support 98% ITM strike has 0 observations -> n_eff falls back to base_n_eff & no Platt distortion
    assert post.n_eff_at(0.98) == pytest.approx(post.base_n_eff)
    assert post.calibrate(0.98) == pytest.approx(0.98)
    # In-support OTM region retains higher precision and still applies Platt compression
    assert post.n_eff_at(0.08) > post.base_n_eff + 5.0
    assert post.calibrate(0.08) < 0.08


def test_maker_buy_respects_logit_lcb_and_maker_sell_blocks_zero_edge():
    # Thin-edge sub-15c maker buy with n_eff=20 must be rejected by 0.5-sigma logit LCB + adverse selection
    mk_buy = MarketInput(
        ticker="KXBTC-TAIL-MAKER",
        series_ticker="KXBTC",
        coin="BTC",
        p_star=0.12,
        n_eff=20.0,
        yes_ask=0.12, yes_ask_depth=100.0,
        no_ask=0.90, no_ask_depth=100.0,
        yes_bid=0.10, yes_bid_depth=100.0,
        no_bid=0.88, no_bid_depth=100.0,
        maker_yes_price=0.105,
        maker_yes_fill_prob=0.50,
        adverse_selection_delta=0.015,
        kappa=0.10,
    )
    res_buy = solve_joint_log_growth(cash=200.0, markets=[mk_buy], corr_matrix=np.eye(1), kappa=0.10, num_scenarios=600, seed=42)
    assert not any(a.kind == "maker_buy_yes" for a, _ in res_buy.selected_actions)

    # Zero-edge maker sell (p* = 0.895, sell quote = 0.900, delta = 0.015) must NOT be posted
    mk_sell = MarketInput(
        ticker="KXHIGHNY-ZERO-SELL",
        series_ticker="KXHIGHNY",
        coin="NYC",
        p_star=0.895,
        n_eff=30.0,
        yes_ask=0.90, yes_ask_depth=100.0,
        no_ask=0.11, no_ask_depth=100.0,
        yes_bid=0.89, yes_bid_depth=100.0,
        no_bid=0.10, no_bid_depth=100.0,
        held_yes=20.0,
        sellable_yes=20.0,
        maker_sell_yes_price=0.90,
        maker_sell_yes_fill_prob=0.50,
        adverse_selection_delta=0.015,
        kappa=0.10,
    )
    res_sell = solve_joint_log_growth(cash=200.0, markets=[mk_sell], corr_matrix=np.eye(1), kappa=0.10, num_scenarios=600, seed=42)
    assert not any(a.kind == "maker_sell_yes" for a, _ in res_sell.selected_actions)





