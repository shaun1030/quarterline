"""Unit tests for QUARTERLINE Section 3 Brain: kernel, volatility, copula, optimizer, governance."""

import math
import numpy as np
import pytest

from quarterline.brain.governance import ModelGovernance
from quarterline.brain.kernel import estimate_student_t_nu, settlement_average_probability
from quarterline.brain.optimizer import (
    MarketInput,
    draw_gaussian_copula_scenarios,
    solve_joint_log_growth,
)
from quarterline.brain.volatility import MultiHorizonVolatilityMixer


def test_settlement_kernel_variance_derivation_and_staleness() -> None:
    # Case R > 60: var = sigma^2 * (R - 40) + tau^2 + sigma^2 * g
    sigma = 0.0005
    r = 300.0
    tau2 = 1e-8
    out_fresh = settlement_average_probability(
        spot_price=50000.0,
        target_k=50000.0,
        seconds_remaining=r,
        sigma=sigma,
        mu=0.0,
        basis_b=0.0,
        basis_var_tau2=tau2,
        nu=6.0,
        staleness_g=0.0,
    )
    expected_std = math.sqrt((sigma**2) * (r - 40.0) + tau2)
    assert out_fresh.std_target_space == pytest.approx(expected_std, rel=1e-6)
    assert out_fresh.p_model == pytest.approx(0.5, abs=1e-4)

    # Staleness g=120s widens std and pulls a skewed probability closer to 0.5
    out_in_money_fresh = settlement_average_probability(
        spot_price=50200.0, target_k=50000.0, seconds_remaining=120.0, sigma=sigma, nu=6.0, staleness_g=0.0
    )
    out_in_money_stale = settlement_average_probability(
        spot_price=50200.0, target_k=50000.0, seconds_remaining=120.0, sigma=sigma, nu=6.0, staleness_g=600.0
    )
    assert out_in_money_stale.std_target_space > out_in_money_fresh.std_target_space
    assert out_in_money_stale.p_model < out_in_money_fresh.p_model


def test_settlement_kernel_late_window_r_le_60() -> None:
    # With 55s already observed well above K and only 5s left, probability approaches 1
    out = settlement_average_probability(
        spot_price=50500.0,
        target_k=50000.0,
        seconds_remaining=5.0,
        sigma=0.0003,
        nu=6.0,
        observed_avg_m=50450.0,
    )
    assert out.in_averaging_window is True
    assert out.p_model > 0.99


def test_student_t_fat_tails() -> None:
    assert estimate_student_t_nu(3.0) == pytest.approx(6.0)
    assert estimate_student_t_nu(1000.0) >= 2.1

    # Fat tails (nu=3) assign higher probability to extreme 3-sigma move than near-Gaussian (nu=30)
    p_fat = settlement_average_probability(
        spot_price=49000.0, target_k=50000.0, seconds_remaining=120.0, sigma=0.0005, nu=3.0
    ).p_model
    p_thin = settlement_average_probability(
        spot_price=49000.0, target_k=50000.0, seconds_remaining=120.0, sigma=0.0005, nu=30.0
    ).p_model
    assert p_fat > p_thin


def test_volatility_jump_detector_spikes_immediately() -> None:
    vm = MultiHorizonVolatilityMixer("BTC")
    vm.jump_g = 0.5
    p = 50000.0
    for t in range(1, 40):
        vm.update(p + (t % 2) * 2.0, float(t))
    sig_calm = vm.get_sigma(40.0)

    # Sudden 1% liquidation wick in 2 seconds
    vm.update(49500.0, 41.0)
    vm.update(49400.0, 42.0)
    sig_shock = vm.get_sigma(42.0)
    assert sig_shock > sig_calm * 1.8


def test_gaussian_copula_induces_correlation() -> None:
    m1 = MarketInput("A", "S1", "BTC", 0.5, 50.0, 0.52, 100.0, 0.52, 100.0, 0.48, 100.0, 0.48, 100.0)
    m2 = MarketInput("B", "S2", "ETH", 0.5, 50.0, 0.52, 100.0, 0.52, 100.0, 0.48, 100.0, 0.48, 100.0)
    corr = np.array([[1.0, 0.85], [0.85, 1.0]])
    _, outcomes = draw_gaussian_copula_scenarios([m1, m2], corr, num_scenarios=4000, seed=42)
    emp_corr = float(np.corrcoef(outcomes[:, 0], outcomes[:, 1])[0, 1])
    assert emp_corr > 0.50


def test_optimizer_zero_trades_at_fair_value_and_trades_on_clear_edge() -> None:
    # 1. Fair market after fees -> optimizer MUST return ZERO trades
    m_fair = MarketInput(
        ticker="KXBTC15M-FAIR",
        series_ticker="KXBTC15M",
        coin="BTC",
        p_star=0.50,
        n_eff=100.0,
        yes_ask=0.50,
        yes_ask_depth=500.0,
        no_ask=0.50,
        no_ask_depth=500.0,
        yes_bid=0.49,
        yes_bid_depth=500.0,
        no_bid=0.49,
        no_bid_depth=500.0,
    )
    res_fair = solve_joint_log_growth(
        cash=500.0,
        markets=[m_fair],
        corr_matrix=np.array([[1.0]]),
        kappa=1.0,
        num_scenarios=4000,
        seed=123,
    )
    assert res_fair.selected_actions == []
    assert res_fair.expected_log_growth_gain == pytest.approx(0.0)

    # 2. Clear positive edge (p_star = 0.72 vs yes_ask = 0.50) -> optimizer MUST buy YES
    m_edge = MarketInput(
        ticker="KXBTC15M-EDGE",
        series_ticker="KXBTC15M",
        coin="BTC",
        p_star=0.72,
        n_eff=120.0,
        yes_ask=0.50,
        yes_ask_depth=500.0,
        no_ask=0.52,
        no_ask_depth=500.0,
        yes_bid=0.48,
        yes_bid_depth=500.0,
        no_bid=0.50,
        no_bid_depth=500.0,
    )
    res_edge = solve_joint_log_growth(
        cash=500.0,
        markets=[m_edge],
        corr_matrix=np.array([[1.0]]),
        kappa=1.0,
        num_scenarios=4000,
        seed=123,
    )
    assert len(res_edge.selected_actions) >= 1
    action, qty = res_edge.selected_actions[0]
    assert action.side == "yes"
    assert action.action == "buy"
    assert qty > 10.0
    assert res_edge.expected_log_growth_gain > 0.01


def test_champion_challenger_200_window_paired_ttest() -> None:
    gov = ModelGovernance(min_shared_windows=200, p_threshold=0.05)
    gov.register_challenger("challenger_v2", {"alpha": 0.12})

    # Under 200 shared windows -> never promotes
    for i in range(150):
        gov.record_window_return("champion_v1", f"M{i}", 0.001)
        gov.record_window_return("challenger_v2", f"M{i}", 0.010)
    assert gov.evaluate_promotions() is None

    # Reach 200 shared windows with statistically significant outperformance -> promotes!
    for i in range(150, 205):
        gov.record_window_return("champion_v1", f"M{i}", 0.001 + (i % 3) * 0.0005)
        gov.record_window_return("challenger_v2", f"M{i}", 0.012 + (i % 3) * 0.0005)
    promo = gov.evaluate_promotions()
    assert promo is not None
    assert promo["new_champion"] == "challenger_v2"
    assert promo["p_value"] < 0.05
    assert gov.champion_version == "challenger_v2"
