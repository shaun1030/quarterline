"""Unit tests for the 5-Pod Senior Quant Desk + Head-of-Desk Hedge Meta-Allocator."""

from __future__ import annotations

from quarterline.brain.desk import POD_IDS, SeniorQuantDesk


def test_desk_evaluates_all_five_pods_and_blends() -> None:
    desk = SeniorQuantDesk()
    ev = desk.evaluate(
        series_ticker="KXBTC15M",
        p_model=0.62,
        p_mkt=0.52,
        p_ftrl=0.55,
        n_eff_cal=30.0,
        seconds_remaining=240.0,
        microstructure_only=False,
        proxy_price=100000.0,
        proxy_staleness_s=0.4,
        imbalance=0.30,
        flow30=0.25,
        flow120=0.10,
        spread=0.02,
        spread_change=-0.005,
        perp_basis=0.0005,
        perp_ret5=0.0010,
        perp_ret30=0.0015,
        btc_ret5=0.0010,
        btc_ret30=0.0015,
        jump_ratio=0.4,
        adverse_selection_delta=0.01,
        coin="BTC",
    )
    assert set(ev.pod_estimates.keys()) == set(POD_IDS)
    assert all(ev.pod_estimates[pid].active for pid in POD_IDS)
    assert 0.52 < ev.p_desk < 0.70
    assert abs(sum(ev.pod_weights_used.values()) - 1.0) < 1e-6


def test_disagreement_widens_posterior_uncertainty() -> None:
    desk = SeniorQuantDesk()
    # Aligned pods (all near 0.52) -> high n_eff
    aligned = desk.evaluate(
        series_ticker="KXETH15M",
        p_model=0.53,
        p_mkt=0.52,
        p_ftrl=0.525,
        n_eff_cal=50.0,
        seconds_remaining=300.0,
        microstructure_only=False,
        proxy_price=3500.0,
        proxy_staleness_s=0.3,
        imbalance=0.02,
        flow30=0.02,
        flow120=0.01,
        spread=0.02,
        spread_change=0.0,
        perp_basis=0.0,
        perp_ret5=0.0,
        perp_ret30=0.0,
        btc_ret5=0.0,
        btc_ret30=0.0,
        jump_ratio=0.2,
        adverse_selection_delta=0.01,
        coin="ETH",
    )
    # Conflicting pods (settlement says 0.85 while perp/flow say bearish) -> much lower n_eff
    conflicting = desk.evaluate(
        series_ticker="KXETH15M",
        p_model=0.85,
        p_mkt=0.50,
        p_ftrl=0.52,
        n_eff_cal=50.0,
        seconds_remaining=180.0,
        microstructure_only=False,
        proxy_price=3500.0,
        proxy_staleness_s=0.3,
        imbalance=-0.80,
        flow30=-0.80,
        flow120=-0.50,
        spread=0.02,
        spread_change=0.0,
        perp_basis=-0.002,
        perp_ret5=-0.004,
        perp_ret30=-0.005,
        btc_ret5=-0.003,
        btc_ret30=-0.004,
        jump_ratio=0.2,
        adverse_selection_delta=0.01,
        coin="ETH",
    )
    assert conflicting.disagreement_var > aligned.disagreement_var * 10.0
    assert conflicting.n_eff_adjusted < aligned.n_eff_adjusted


def test_hedge_promotes_winning_pod_and_mutes_losing_pod() -> None:
    desk = SeniorQuantDesk()
    for i in range(25):
        outcome = 1 if i % 2 == 0 else 0
        good_p = 0.82 if outcome == 1 else 0.18
        bad_p = 0.25 if outcome == 1 else 0.75
        desk.update_on_settlement(
            series_ticker="KXSOL15M",
            pod_probs={
                "settlement_physics": good_p,
                "lead_lag_perp": bad_p,
                "microstructure_flow": 0.50,
                "tail_reversion": 0.50,
                "liquidity_maker": 0.50,
            },
            p_mkt=0.50,
            outcome=outcome,
        )
    w = desk._get_series_desk("KXSOL15M").normalized_weights()
    assert w["settlement_physics"] > 0.75
    assert w["lead_lag_perp"] < 0.08


def test_settlement_physics_abstains_on_stale_or_missing_proxy() -> None:
    desk = SeniorQuantDesk()
    ev = desk.evaluate(
        series_ticker="KXCRYPTOLEAD15M",
        p_model=0.90,
        p_mkt=0.50,
        p_ftrl=0.50,
        n_eff_cal=20.0,
        seconds_remaining=300.0,
        microstructure_only=True,
        proxy_price=None,
        proxy_staleness_s=60.0,
        imbalance=0.1,
        flow30=0.1,
        flow120=0.0,
        spread=0.02,
        spread_change=0.0,
        perp_basis=0.0,
        perp_ret5=0.0,
        perp_ret30=0.0,
        btc_ret5=0.0,
        btc_ret30=0.0,
        jump_ratio=0.0,
        adverse_selection_delta=0.01,
        coin=None,
    )
    assert not ev.pod_estimates["settlement_physics"].active
    assert "settlement_physics" not in ev.pod_weights_used


def test_desk_serialization_roundtrip() -> None:
    desk = SeniorQuantDesk()
    desk.update_on_settlement(
        series_ticker="KXBTC15M",
        pod_probs={"settlement_physics": 0.75, "liquidity_maker": 0.50},
        p_mkt=0.50,
        outcome=1,
    )
    restored = SeniorQuantDesk.from_dict(desk.to_dict())
    s1 = desk.global_summary()
    s2 = restored.global_summary()
    assert s1["pods"]["settlement_physics"]["weight"] == s2["pods"]["settlement_physics"]["weight"]
    assert s1["pods"]["settlement_physics"]["windows"] == 1


def test_early_cashout_not_throttled_by_low_kappa_or_zero_cash() -> None:
    import numpy as np
    from quarterline.brain.optimizer import MarketInput, solve_joint_log_growth

    # Holding 100 YES contracts that rallied to 80c bid, while Senior Quant Desk sees a reversal to 62%
    # Even with cash=0.0 (100% deployed) and cautious kappa=0.25, optimizer must cash out 100% immediately!
    mk = MarketInput(
        ticker="KXBTC15M-TEST",
        series_ticker="KXBTC15M",
        coin="BTC",
        p_star=0.62,
        n_eff=40.0,
        yes_ask=0.82,
        yes_ask_depth=500.0,
        no_ask=0.20,
        no_ask_depth=500.0,
        yes_bid=0.80,
        yes_bid_depth=500.0,
        no_bid=0.18,
        no_bid_depth=500.0,
        held_yes=100.0,
    )
    res = solve_joint_log_growth(
        cash=0.0,
        markets=[mk],
        corr_matrix=np.ones((1, 1)),
        kappa=0.25,
        num_scenarios=1000,
        seed=42,
    )
    sells = [(a, q) for a, q in res.selected_actions if a.kind == "taker_sell_yes"]
    assert len(sells) == 1
    assert sells[0][1] >= 99.0  # Full cash-out, NOT throttled to 25 contracts by kappa=0.25!


def test_physical_netting_prevents_synthetic_boxing() -> None:
    import numpy as np
    from quarterline.brain.optimizer import MarketInput, solve_joint_log_growth

    # Holding 50 NO contracts when true prob flips sharply bullish (p_star = 0.70 vs yes_ask = 0.50 / no_bid = 0.50)
    # Optimizer MUST close held NO via taker_sell_no and NEVER simultaneously fire taker_buy_yes (synthetic box).
    mk = MarketInput(
        ticker="KXBTC15M-BOX",
        series_ticker="KXBTC15M",
        coin="BTC",
        p_star=0.70,
        n_eff=50.0,
        yes_ask=0.50,
        yes_ask_depth=500.0,
        no_ask=0.52,
        no_ask_depth=500.0,
        yes_bid=0.48,
        yes_bid_depth=500.0,
        no_bid=0.50,
        no_bid_depth=500.0,
        held_no=50.0,
        sellable_no=50.0,
    )
    res = solve_joint_log_growth(
        cash=400.0,
        markets=[mk],
        corr_matrix=np.ones((1, 1)),
        kappa=1.0,
        num_scenarios=1000,
        seed=42,
    )
    kinds = {a.kind for a, _ in res.selected_actions}
    assert "taker_sell_no" in kinds
    assert "taker_buy_yes" not in kinds
    assert "maker_buy_yes" not in kinds


def test_in_flight_taker_guard_and_latency_slippage_stop_noise_churn() -> None:
    import numpy as np
    from quarterline.brain.optimizer import MarketInput, solve_joint_log_growth

    # 1. Tiny 0.5c noise flicker at 50/50 must NOT cross the spread as a taker
    noise_mk = MarketInput(
        ticker="KXBTC15M-NOISE",
        series_ticker="KXBTC15M",
        coin="BTC",
        p_star=0.525,
        n_eff=50.0,
        yes_ask=0.50,
        yes_ask_depth=500.0,
        no_ask=0.52,
        no_ask_depth=500.0,
        yes_bid=0.48,
        yes_bid_depth=500.0,
        no_bid=0.50,
        no_bid_depth=500.0,
    )
    res_noise = solve_joint_log_growth(
        cash=500.0,
        markets=[noise_mk],
        corr_matrix=np.ones((1, 1)),
        kappa=1.0,
        num_scenarios=1000,
        seed=42,
    )
    assert all(a.order_type != "taker" for a, _ in res_noise.selected_actions)

    # 2. In-flight taker order prevents firing overlapping/reversing taker orders before confirmation
    pending_mk = MarketInput(
        ticker="KXBTC15M-PENDING",
        series_ticker="KXBTC15M",
        coin="BTC",
        p_star=0.75,
        n_eff=50.0,
        yes_ask=0.50,
        yes_ask_depth=500.0,
        no_ask=0.52,
        no_ask_depth=500.0,
        yes_bid=0.48,
        yes_bid_depth=500.0,
        no_bid=0.50,
        no_bid_depth=500.0,
        held_no=50.0,
        sellable_no=0.0,  # unconfirmed in-flight buy
        has_pending_taker=True,
    )
    res_pending = solve_joint_log_growth(
        cash=400.0,
        markets=[pending_mk],
        corr_matrix=np.ones((1, 1)),
        kappa=1.0,
        num_scenarios=1000,
        seed=42,
    )
    assert all(a.order_type != "taker" for a, _ in res_pending.selected_actions)


def test_reconcile_resting_orders_and_marketable_limit_protection() -> None:
    from datetime import datetime, timedelta, timezone
    from quarterline.data.kalshi_client import ParsedOrderbook
    from quarterline.sim.ledger import PaperLedger
    from quarterline.sim.simulator import PaperExchangeSimulator

    t0 = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
    ledger = PaperLedger(500.0)
    sim = PaperExchangeSimulator(ledger=ledger, latency_seconds=1.5)

    # 1. Place a resting maker order on a market that later closes while bot restarts
    sim.submit_order(
        decision_ts=t0,
        ticker="KXOLD-00",
        series_ticker="KXBTC15M",
        side="yes",
        action="buy",
        order_type="maker",
        contracts=200.0,
        limit_price=0.41,
    )
    sim.on_orderbook_snapshot(ParsedOrderbook(ticker="KXOLD-00", ts=t0 + timedelta(seconds=2), yes_bids=[(0.40, 100.0)], no_bids=[(0.55, 100.0)]))
    assert ledger.reserved_cash > 80.0

    # After restart, KXOLD-00 is no longer in active_tickers -> reconcile must unlock 100% of reserved cash!
    released = sim.reconcile_resting_orders(active_tickers={"KXNEW-15"})
    assert released == 1
    assert ledger.reserved_cash == 0.0
    assert ledger.available_cash == 500.0

    # 2. Marketable limit protection prevents +50c slippage fills (e.g. dec=0.30 -> book jumps to 0.99)
    sim.submit_order(
        decision_ts=t0,
        ticker="KXNEW-15",
        series_ticker="KXBTC15M",
        side="yes",
        action="buy",
        order_type="taker",
        contracts=10.0,
        limit_price=0.31,
    )
    # Book jumps to 0.99 ask (no_bid=0.01) during latency -> must NOT fill at 0.99!
    fills = sim.on_orderbook_snapshot(
        ParsedOrderbook(ticker="KXNEW-15", ts=t0 + timedelta(seconds=2), yes_bids=[(0.98, 100.0)], no_bids=[(0.01, 100.0)])
    )
    assert fills == []
    assert ledger.cash == 500.0


def test_mve_parlay_exclusion_and_bandit_regime_adaptation_and_late_window_clt() -> None:
    from quarterline.brain.bandit import AppetiteBandit
    from quarterline.brain.kernel import settlement_average_probability
    from quarterline.data.universe import is_mve_parlay_market

    # 1. MVE cross-category parlays & non-physics KXCRYPTOLEAD tournaments must be excluded; genuine 15m crypto passes
    assert is_mve_parlay_market({"series_ticker": "KXMVECROSSCATEGORY", "ticker": "KXMVECROSSCATEGORY-S2026-ABC"})
    assert is_mve_parlay_market({"series_ticker": "KXCRYPTOLEAD15M", "ticker": "KXCRYPTOLEAD15M-26DEC10-BTC"})
    assert is_mve_parlay_market({"series_ticker": "KXOTHER", "ticker": "KXOTHER-1", "mve_collection_ticker": "KXMVE-1"})
    assert is_mve_parlay_market({"series_ticker": "KXOTHER", "ticker": "KXOTHER-1", "mve_selected_legs": [{"ticker": "A"}]})
    assert not is_mve_parlay_market({"series_ticker": "KXSOL15M", "ticker": "KXSOL15M-26DEC09-15"})

    # 2. Sub-Kelly LCB bandit resets legacy over-Kelly (v2) state, drops to <=0.20x on bleed, and climbs on clean gains
    legacy_state = {
        "schema_version": 2,
        "active_kappa": 2.0,
        "arms": {
            str(k): {
                "kappa": k,
                "shadow_equity": 1e-12,
                "n_windows": 200,
                "mean_log_ret": 0.02 * k,
                "m2": 0.05 * k,
                "equity_curve": [500.0, 1.0],
            }
            for k in [0.75, 1.0, 1.25, 1.5, 2.0, 2.5]
        },
    }
    bandit = AppetiteBandit.from_dict(legacy_state)
    # Legacy schema v2/v3 state cleanly resets to sub-Kelly arms starting at 0.25x (no over-Kelly 2.0x)
    assert bandit.active_kappa == 0.25
    assert all(k <= 1.0 for k in bandit.arms)
    assert bandit.arms[0.25].eff_n == 0.0
    # Feed 15 noisy/losing windows -> LCB must shift down to conservative sub-Kelly (<= 0.20)
    for i in range(15):
        bandit.update_all_shadows(-0.02 if i % 2 == 0 else 0.005, live_kappa_used=0.25)
    assert bandit.choose_kappa() <= 0.20

    # Fresh bandit fed 25 consistently profitable windows -> LCB climbs to >= 0.75 (never > 1.0)
    bandit_win = AppetiteBandit()
    for _ in range(25):
        bandit_win.update_all_shadows(0.015, live_kappa_used=0.25)
    assert bandit_win.choose_kappa() >= 0.75
    assert bandit_win.choose_kappa() <= 1.0

    # 3. Empirical-Bayes per-series skill shrinkage collapses edge toward p_mkt on persistently losing series
    losing_desk = SeniorQuantDesk()
    for i in range(25):
        outcome = 1 if i % 2 == 0 else 0
        wrong_p = 0.25 if outcome == 1 else 0.75
        losing_desk.update_on_settlement(
            series_ticker="KXZEC15M",
            pod_probs={pid: wrong_p for pid in POD_IDS},
            p_mkt=0.50,
            outcome=outcome,
        )
    assert losing_desk._get_series_desk("KXZEC15M").series_skill_multiplier() < 0.1
    ev_shrunk = losing_desk.evaluate(
        series_ticker="KXZEC15M",
        p_model=0.80,
        p_mkt=0.50,
        p_ftrl=0.75,
        n_eff_cal=20.0,
        seconds_remaining=300.0,
        microstructure_only=False,
        proxy_price=50.0,
        proxy_staleness_s=0.5,
        imbalance=0.3,
        flow30=0.3,
        flow120=0.1,
        spread=0.02,
        spread_change=0.0,
        perp_basis=0.0,
        perp_ret5=0.0,
        perp_ret30=0.0,
        btc_ret5=0.0,
        btc_ret30=0.0,
        jump_ratio=0.5,
        adverse_selection_delta=0.01,
        coin="ZEC",
    )
    assert abs(ev_shrunk.p_desk - 0.50) < 0.03

    # 4. Late-window 60s average CLT dilution: 5-sigma ITM with 20s left must NOT have phantom >1% reversal odds
    out = settlement_average_probability(
        spot_price=3015.0,
        target_k=3000.0,
        seconds_remaining=20.0,
        sigma=0.00015,  # ~5-sigma above strike over 20s average
        nu=4.5,
        observed_avg_m=3014.0,
    )
    assert out.in_averaging_window
    assert out.nu > 8.0
    assert out.p_model > 0.995


def test_review2_platt_recalibration_maker_dominance_and_idempotent_deposit() -> None:
    import numpy as np
    from quarterline.brain.optimizer import MarketInput, solve_joint_log_growth
    from quarterline.brain.posterior import ConfidencePosterior
    from quarterline.sim.ledger import PaperLedger

    # 1. Online Platt recalibrator compresses systematically overconfident <10c tail forecasts
    post = ConfidencePosterior("KXDOGE15M")
    for _ in range(35):
        post.record(0.15, 0)  # predicted 15%, actual 0%
    assert post.calibrate(0.15) < 0.13

    # 2. Fee-aware maker-vs-taker routing: marginal 3c edge at 50c routes to $0-fee maker, NOT taker
    mk = MarketInput(
        ticker="KXBTC15M-MKR",
        series_ticker="KXBTC15M",
        coin="BTC",
        p_star=0.56,
        n_eff=100.0,
        yes_ask=0.51,
        yes_ask_depth=200.0,
        no_ask=0.51,
        no_ask_depth=200.0,
        yes_bid=0.49,
        yes_bid_depth=200.0,
        no_bid=0.49,
        no_bid_depth=200.0,
        maker_yes_price=0.495,
        maker_yes_fill_prob=0.55,
    )
    res = solve_joint_log_growth(
        cash=500.0,
        markets=[mk],
        corr_matrix=np.ones((1, 1)),
        kappa=0.25,
        num_scenarios=1000,
        seed=42,
    )
    kinds = {a.kind for a, _ in res.selected_actions}
    assert "taker_buy_yes" not in kinds
    assert "maker_buy_yes" in kinds

    # 3. Idempotent one-time $400 capital top-up survives restart serialization without double-crediting
    led = PaperLedger(500.0)
    led.cash = 83.94
    assert led.apply_deposit_once("topup_2026_12_10_400", 400.0) is True
    assert round(led.cash, 2) == 483.94
    assert round(led.starting_bankroll, 2) == 900.0
    restored = PaperLedger.from_dict(led.to_dict())
    assert restored.apply_deposit_once("topup_2026_12_10_400", 400.0) is False
    assert round(restored.cash, 2) == 483.94




