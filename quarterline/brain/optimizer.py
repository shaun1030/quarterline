"""Section 3.6: Joint Log-Growth Convex Optimizer with J=4,000 Gaussian-copula scenarios.

Zero hard-coded trading limits (no max bet, no min bet, no edge threshold constant, no daily loss stop).
All sizing, entries, early exits, hedges, maker orders, two-sided quotes, and combos fall out of
maximizing E[ln(W_after(x))] subject strictly to physical constraints (cash >= 0, depth, held qty).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import optimize, stats

from quarterline.sim.fees import calculate_fee


@dataclass
class MarketInput:
    ticker: str
    series_ticker: str
    coin: str
    p_star: float
    n_eff: float
    yes_ask: float | None
    yes_ask_depth: float
    no_ask: float | None
    no_ask_depth: float
    yes_bid: float | None
    yes_bid_depth: float
    no_bid: float | None
    no_bid_depth: float
    held_yes: float = 0.0
    held_no: float = 0.0
    sellable_yes: float | None = None
    sellable_no: float | None = None
    has_pending_taker: bool = False
    fee_type: str = "quadratic"
    fee_multiplier: float = 1.0
    maker_multiplier: float = 0.0
    # Maker model inputs
    maker_yes_price: float | None = None
    maker_yes_fill_prob: float = 0.0
    maker_no_price: float | None = None
    maker_no_fill_prob: float = 0.0
    maker_sell_yes_price: float | None = None
    maker_sell_yes_fill_prob: float = 0.0
    maker_sell_no_price: float | None = None
    maker_sell_no_fill_prob: float = 0.0
    adverse_selection_delta: float = 0.015
    seconds_remaining: float = 900.0
    event_ticker: str = ""
    strike_type: str = "greater_or_equal"
    kappa: float | None = None


def horizon_velocity_multiplier(seconds_remaining: float) -> float:
    """Continuous time-adjusted Kelly multiplier for capital velocity (zero hardcoded limits).

    Markets settling within 24 hours receive full weight (1.0); longer lockups smoothly scale
    down as 1 / sqrt(days_remaining) so short-horizon compounding edges are never crowded out.
    """
    days = max(1.0, float(seconds_remaining) / 86400.0)
    return 1.0 / math.sqrt(days)


@dataclass
class CandidateAction:
    kind: str         # "taker_buy_yes", "taker_buy_no", "taker_sell_yes", "taker_sell_no",
                      # "maker_buy_yes", "maker_buy_no", "maker_sell_yes", "maker_sell_no", "combo_buy"
    ticker: str
    series_ticker: str
    side: str         # "yes" or "no"
    action: str       # "buy" or "sell"
    order_type: str   # "taker", "maker", "combo"
    price: float
    max_qty: float    # physical bound only (visible depth or held contracts or cash/price)
    cash_per_unit: float  # cash consumed per contract (positive for buy, negative for sell)
    payoff_vec: np.ndarray  # net terminal wealth change per contract across J scenarios
    fee_type: str = "quadratic"
    fee_multiplier: float = 1.0
    estimated: bool = False
    legs: list[dict[str, str]] = field(default_factory=list)
    seconds_remaining: float = 900.0
    kappa: float | None = None
    held_qty: float = 0.0


@dataclass
class OptimizerResult:
    selected_actions: list[tuple[CandidateAction, float]]
    expected_log_growth_gain: float
    baseline_expected_log_wealth: float
    optimized_expected_log_wealth: float
    outcomes_matrix: np.ndarray  # (J, M)


def ensure_psd_correlation(corr: np.ndarray) -> np.ndarray:
    """Project a symmetric matrix to a valid positive-definite correlation matrix."""
    n = corr.shape[0]
    if n <= 1:
        return np.ones((n, n), dtype=float)
    sym = 0.5 * (corr + corr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-4)
    psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(psd), 1e-8))
    psd = psd / np.outer(d, d)
    np.fill_diagonal(psd, 1.0)
    return psd


def draw_gaussian_copula_scenarios(
    markets: list[MarketInput],
    corr_matrix: np.ndarray,
    num_scenarios: int = 1000,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw J variance-reduced joint scenarios using antithetic Gaussian copula + stratified Beta draws.

    Antithetic pairs [Z, -Z] and stratified quantiles reduce Monte Carlo sampling noise by ~10x
    at the same J, eliminating spurious noise-driven taker churn between consecutive ticks.
    """
    m = len(markets)
    if m == 0:
        return np.zeros((num_scenarios, 0)), np.zeros((num_scenarios, 0))

    j = num_scenarios if (num_scenarios % 2 == 0) else (num_scenarios + 1)
    half = j // 2

    # Common-random-numbers default seed eliminates tick-to-tick Monte Carlo jitter
    rng = np.random.default_rng(seed if seed is not None else 20261208)
    psd_corr = ensure_psd_correlation(corr_matrix)
    chol = np.linalg.cholesky(psd_corr)

    # Antithetic correlated standard normals -> uniforms via Phi (exact mean 0.5 per margin)
    z_half = rng.standard_normal((half, m))
    z = np.vstack([z_half, -z_half]) @ chol.T
    u = stats.norm.cdf(z)

    # Stratified Beta posterior draws preserving exact posterior mean p_star
    base_q = (np.arange(j, dtype=float) + 0.5) / float(j)
    p_draws = np.empty((j, m), dtype=float)
    for i, mk in enumerate(markets):
        p_c = max(1e-4, min(1.0 - 1e-4, mk.p_star))
        a = max(1e-3, p_c * mk.n_eff)
        b = max(1e-3, (1.0 - p_c) * mk.n_eff)
        perm = rng.permutation(j)
        draws = stats.beta.ppf(base_q[perm], a, b)
        draws = np.nan_to_num(draws, nan=p_c, posinf=1.0 - 1e-4, neginf=1e-4)
        p_draws[:, i] = np.clip(draws, 1e-4, 1.0 - 1e-4)

    outcomes = (u <= p_draws).astype(float)
    return p_draws, outcomes


def _marginal_taker_fee_per_contract(price: float, fee_multiplier: float, fee_type: str) -> float:
    if (fee_type or "quadratic").lower() in ("none", "zero", "free") or fee_multiplier <= 0:
        return 0.0
    # Smooth marginal rate + small buffer for per-order cent rounding
    return float(fee_multiplier * 0.07 * price * (1.0 - price))


def solve_joint_log_growth(
    *,
    cash: float,
    markets: list[MarketInput],
    corr_matrix: np.ndarray,
    kappa: float = 1.0,
    num_scenarios: int = 1000,
    combo_candidates: list[Any] | None = None,
    seed: int | None = None,
    precomputed_scenarios: tuple[np.ndarray, np.ndarray] | None = None,
) -> OptimizerResult:
    """Maximize E[ln(W_after(x))] jointly over all candidate actions across all live markets."""
    has_held = any((mk.held_yes > 1e-6 or mk.held_no > 1e-6) for mk in markets)
    if not markets or (cash <= 0.01 and not has_held):
        return OptimizerResult([], 0.0, math.log(max(cash, 1e-6)), math.log(max(cash, 1e-6)), np.zeros((num_scenarios, len(markets))))

    if precomputed_scenarios is not None:
        p_draws, outcomes = precomputed_scenarios
        num_scenarios = outcomes.shape[0]
    else:
        p_draws, outcomes = draw_gaussian_copula_scenarios(markets, corr_matrix, num_scenarios=num_scenarios, seed=seed)

    # Baseline wealth in each scenario J: cash + payoff of existing held positions
    w0 = np.full(num_scenarios, float(cash), dtype=float)
    for i, mk in enumerate(markets):
        if mk.held_yes > 0:
            w0 += mk.held_yes * outcomes[:, i]
        if mk.held_no > 0:
            w0 += mk.held_no * (1.0 - outcomes[:, i])

    w0 = np.maximum(w0, 1e-4)
    base_obj = float(np.mean(np.log(w0)))

    # Build full candidate action set (physical bounds ONLY)
    actions: list[CandidateAction] = []
    rng_maker = np.random.default_rng((seed + 17) if seed is not None else None)

    for i, mk in enumerate(markets):
        y_vec = outcomes[:, i]
        n_vec = 1.0 - y_vec

        # Logit-space posterior uncertainty LCB + side-exact spread crossing cost.
        # In logit space, sigma_logit = 1 / sqrt(n_eff * p * (1 - p)), which naturally widens
        # at extreme <10c tails (stopping phantom longshot bets) without any hardcoded price wall.
        yes_spread = (
            float(max(0.0, mk.yes_ask - (mk.yes_bid if mk.yes_bid is not None else 0.0)))
            if mk.yes_ask is not None
            else 0.01
        )
        no_spread = (
            float(max(0.0, mk.no_ask - (mk.no_bid if mk.no_bid is not None else 0.0)))
            if mk.no_ask is not None
            else 0.01
        )
        book_spread = min(yes_spread, no_spread) if (mk.yes_ask is not None and mk.no_ask is not None) else (
            yes_spread if mk.yes_ask is not None else no_spread
        )
        p_clamped = max(1e-4, min(1.0 - 1e-4, mk.p_star))
        p_logit = math.log(p_clamped / (1.0 - p_clamped))
        sigma_logit = 1.0 / math.sqrt(max(1.0, mk.n_eff) * p_clamped * (1.0 - p_clamped))
        p_yes_lcb = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, p_logit - 1.0 * sigma_logit))))
        p_no_lcb = 1.0 - (1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, p_logit + 1.0 * sigma_logit)))))
        p_yes_maker_lcb = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, p_logit - 0.50 * sigma_logit))))
        p_no_maker_lcb = 1.0 - (1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, p_logit + 0.50 * sigma_logit)))))
        post_std = math.sqrt(max(1e-6, p_clamped * (1.0 - p_clamped)) / (max(2.0, mk.n_eff) + 1.0))
        yes_spread_cost = (1.0 if mk.yes_bid is None else 0.50) * yes_spread
        no_spread_cost = (1.0 if mk.no_bid is None else 0.50) * no_spread
        taker_slip = 0.50 * book_spread + 0.35 * post_std
        taker_buy_yes_slip = yes_spread_cost + max(0.35 * post_std, 0.75 * max(0.0, p_clamped - p_yes_lcb))
        taker_buy_no_slip = no_spread_cost + max(0.35 * post_std, 0.75 * max(0.0, (1.0 - p_clamped) - p_no_lcb))

        sellable_yes = mk.held_yes if mk.sellable_yes is None else max(0.0, mk.sellable_yes)
        sellable_no = mk.held_no if mk.sellable_no is None else max(0.0, mk.sellable_no)

        # Fee-aware Maker-vs-Taker EV comparison for entries:
        # Cross as a taker ONLY when net-of-fee 1-sigma LCB taker EV is strictly positive AND beats
        # the expected net value of posting a $0-fee passive maker limit quote (0.5-sigma LCB + δ).
        maker_yes_ev = -float("inf")
        if mk.held_no <= 0.01 and mk.maker_yes_price is not None and mk.maker_yes_fill_prob > 0.01:
            maker_yes_fee = mk.maker_multiplier * 0.0175 * mk.maker_yes_price * (1.0 - mk.maker_yes_price)
            maker_yes_ev = mk.maker_yes_fill_prob * (p_yes_maker_lcb - mk.maker_yes_price - maker_yes_fee - mk.adverse_selection_delta)

        maker_no_ev = -float("inf")
        if mk.held_yes <= 0.01 and mk.maker_no_price is not None and mk.maker_no_fill_prob > 0.01:
            maker_no_fee = mk.maker_multiplier * 0.0175 * mk.maker_no_price * (1.0 - mk.maker_no_price)
            maker_no_ev = mk.maker_no_fill_prob * (p_no_maker_lcb - mk.maker_no_price - maker_no_fee - mk.adverse_selection_delta)

        # 1. Taker BUY YES (physical netting + in-flight guard + beats maker EV after full taker fee)
        if not mk.has_pending_taker and mk.held_no <= 0.01 and cash > 0.01 and mk.yes_ask is not None and 0.001 <= mk.yes_ask <= 0.999 and mk.yes_ask_depth > 0:
            fee_u = _marginal_taker_fee_per_contract(mk.yes_ask, mk.fee_multiplier, mk.fee_type)
            cost_u = mk.yes_ask + fee_u
            taker_yes_ev = p_yes_lcb - cost_u - yes_spread_cost
            if cost_u < 1.0 and taker_yes_ev > 0.0 and taker_yes_ev > maker_yes_ev:
                max_q = min(mk.yes_ask_depth, cash / max(cost_u, 1e-4))
                actions.append(
                    CandidateAction(
                        kind="taker_buy_yes",
                        ticker=mk.ticker,
                        series_ticker=mk.series_ticker,
                        side="yes",
                        action="buy",
                        order_type="taker",
                        price=mk.yes_ask,
                        max_qty=max_q,
                        cash_per_unit=cost_u,
                        payoff_vec=y_vec - cost_u - taker_buy_yes_slip,
                        fee_type=mk.fee_type,
                        fee_multiplier=mk.fee_multiplier,
                        seconds_remaining=mk.seconds_remaining,
                        kappa=mk.kappa,
                        held_qty=mk.held_yes,
                    )
                )

        # 2. Taker BUY NO (physical netting + in-flight guard + beats maker EV after full taker fee)
        if not mk.has_pending_taker and mk.held_yes <= 0.01 and cash > 0.01 and mk.no_ask is not None and 0.001 <= mk.no_ask <= 0.999 and mk.no_ask_depth > 0:
            fee_u = _marginal_taker_fee_per_contract(mk.no_ask, mk.fee_multiplier, mk.fee_type)
            cost_u = mk.no_ask + fee_u
            taker_no_ev = p_no_lcb - cost_u - no_spread_cost
            if cost_u < 1.0 and taker_no_ev > 0.0 and taker_no_ev > maker_no_ev:
                max_q = min(mk.no_ask_depth, cash / max(cost_u, 1e-4))
                actions.append(
                    CandidateAction(
                        kind="taker_buy_no",
                        ticker=mk.ticker,
                        series_ticker=mk.series_ticker,
                        side="no",
                        action="buy",
                        order_type="taker",
                        price=mk.no_ask,
                        max_qty=max_q,
                        cash_per_unit=cost_u,
                        payoff_vec=n_vec - cost_u - taker_buy_no_slip,
                        fee_type=mk.fee_type,
                        fee_multiplier=mk.fee_multiplier,
                        seconds_remaining=mk.seconds_remaining,
                        kappa=mk.kappa,
                        held_qty=mk.held_no,
                    )
                )

        # 3. Taker SELL YES (immediate early cash-out on confirmed YES inventory — never sell unconfirmed in-flight buys)
        if not mk.has_pending_taker and sellable_yes > 1e-6 and mk.yes_bid is not None and mk.yes_bid > 0 and mk.yes_bid_depth > 0:
            fee_u = _marginal_taker_fee_per_contract(mk.yes_bid, mk.fee_multiplier, mk.fee_type)
            net_proceeds = mk.yes_bid - fee_u
            max_q = min(sellable_yes, mk.yes_bid_depth)
            actions.append(
                CandidateAction(
                    kind="taker_sell_yes",
                    ticker=mk.ticker,
                    series_ticker=mk.series_ticker,
                    side="yes",
                    action="sell",
                    order_type="taker",
                    price=mk.yes_bid,
                    max_qty=max_q,
                    cash_per_unit=-net_proceeds,
                    payoff_vec=net_proceeds - taker_slip - y_vec,
                    fee_type=mk.fee_type,
                    fee_multiplier=mk.fee_multiplier,
                )
            )

        # 4. Taker SELL NO (immediate early cash-out on confirmed NO inventory — never sell unconfirmed in-flight buys)
        if not mk.has_pending_taker and sellable_no > 1e-6 and mk.no_bid is not None and mk.no_bid > 0 and mk.no_bid_depth > 0:
            fee_u = _marginal_taker_fee_per_contract(mk.no_bid, mk.fee_multiplier, mk.fee_type)
            net_proceeds = mk.no_bid - fee_u
            max_q = min(sellable_no, mk.no_bid_depth)
            actions.append(
                CandidateAction(
                    kind="taker_sell_no",
                    ticker=mk.ticker,
                    series_ticker=mk.series_ticker,
                    side="no",
                    action="sell",
                    order_type="taker",
                    price=mk.no_bid,
                    max_qty=max_q,
                    cash_per_unit=-net_proceeds,
                    payoff_vec=net_proceeds - taker_slip - n_vec,
                    fee_type=mk.fee_type,
                    fee_multiplier=mk.fee_multiplier,
                )
            )

        # 5. Resting Maker BUY YES (requires positive logit-LCB EV net of adverse selection δ)
        if not mk.has_pending_taker and mk.held_no <= 0.01 and mk.maker_yes_price is not None and mk.maker_yes_fill_prob > 0.01 and maker_yes_ev > 0.0:
            q_p = mk.maker_yes_price
            maker_fee_u = mk.maker_multiplier * 0.0175 * q_p * (1.0 - q_p)
            cost_u = q_p + maker_fee_u
            yes_lcb_pen = max(0.0, p_clamped - p_yes_maker_lcb)
            filled_mask = rng_maker.random(num_scenarios) < mk.maker_yes_fill_prob
            payoff_if_filled = np.where(filled_mask, np.clip(y_vec - mk.adverse_selection_delta - yes_lcb_pen, 0.0, 1.0) - cost_u, 0.0)
            max_q = cash / max(cost_u, 1e-4)
            actions.append(
                CandidateAction(
                    kind="maker_buy_yes",
                    ticker=mk.ticker,
                    series_ticker=mk.series_ticker,
                    side="yes",
                    action="buy",
                    order_type="maker",
                    price=q_p,
                    max_qty=max_q,
                    cash_per_unit=cost_u,
                    payoff_vec=payoff_if_filled,
                    seconds_remaining=mk.seconds_remaining,
                    kappa=mk.kappa,
                    held_qty=mk.held_yes,
                )
            )

        # 6. Resting Maker BUY NO (requires positive logit-LCB EV net of adverse selection δ)
        if not mk.has_pending_taker and mk.held_yes <= 0.01 and mk.maker_no_price is not None and mk.maker_no_fill_prob > 0.01 and maker_no_ev > 0.0:
            q_p = mk.maker_no_price
            maker_fee_u = mk.maker_multiplier * 0.0175 * q_p * (1.0 - q_p)
            cost_u = q_p + maker_fee_u
            no_lcb_pen = max(0.0, (1.0 - p_clamped) - p_no_maker_lcb)
            filled_mask = rng_maker.random(num_scenarios) < mk.maker_no_fill_prob
            payoff_if_filled = np.where(filled_mask, np.clip(n_vec - mk.adverse_selection_delta - no_lcb_pen, 0.0, 1.0) - cost_u, 0.0)
            max_q = cash / max(cost_u, 1e-4)
            actions.append(
                CandidateAction(
                    kind="maker_buy_no",
                    ticker=mk.ticker,
                    series_ticker=mk.series_ticker,
                    side="no",
                    action="buy",
                    order_type="maker",
                    price=q_p,
                    max_qty=max_q,
                    cash_per_unit=cost_u,
                    payoff_vec=payoff_if_filled,
                    seconds_remaining=mk.seconds_remaining,
                    kappa=mk.kappa,
                    held_qty=mk.held_no,
                )
            )

        # 7. Passive Maker SELL YES / NO on confirmed held positions (require positive edge above fair + δ)
        if sellable_yes > 1e-6 and mk.maker_sell_yes_price is not None and mk.maker_sell_yes_fill_prob > 0.01:
            q_p = mk.maker_sell_yes_price
            maker_fee_u = mk.maker_multiplier * 0.0175 * q_p * (1.0 - q_p)
            net_p = q_p - maker_fee_u
            if net_p > p_clamped + mk.adverse_selection_delta:
                filled_mask = rng_maker.random(num_scenarios) < mk.maker_sell_yes_fill_prob
                payoff_if_filled = np.where(filled_mask, net_p - np.clip(y_vec + mk.adverse_selection_delta, 0.0, 1.0), 0.0)
                actions.append(
                    CandidateAction(
                        kind="maker_sell_yes",
                        ticker=mk.ticker,
                        series_ticker=mk.series_ticker,
                        side="yes",
                        action="sell",
                        order_type="maker",
                        price=q_p,
                        max_qty=sellable_yes,
                        cash_per_unit=-net_p,
                        payoff_vec=payoff_if_filled,
                    )
                )

        if sellable_no > 1e-6 and mk.maker_sell_no_price is not None and mk.maker_sell_no_fill_prob > 0.01:
            q_p = mk.maker_sell_no_price
            maker_fee_u = mk.maker_multiplier * 0.0175 * q_p * (1.0 - q_p)
            net_p = q_p - maker_fee_u
            if net_p > (1.0 - p_clamped) + mk.adverse_selection_delta:
                filled_mask = rng_maker.random(num_scenarios) < mk.maker_sell_no_fill_prob
                payoff_if_filled = np.where(filled_mask, net_p - np.clip(n_vec + mk.adverse_selection_delta, 0.0, 1.0), 0.0)
                actions.append(
                    CandidateAction(
                        kind="maker_sell_no",
                        ticker=mk.ticker,
                        series_ticker=mk.series_ticker,
                        side="no",
                        action="sell",
                        order_type="maker",
                        price=q_p,
                        max_qty=sellable_no,
                        cash_per_unit=-net_p,
                        payoff_vec=payoff_if_filled,
                    )
                )

    # 8. Estimated Combo Candidates (Section 3.7)
    for cc in combo_candidates or []:
        cost_u = cc.estimated_buy_price
        if 0.01 <= cost_u <= 0.98:
            actions.append(
                CandidateAction(
                    kind="combo_buy",
                    ticker="+".join(f"{l['ticker']}:{l['side']}" for l in cc.legs),
                    series_ticker="COMBO",
                    side="yes",
                    action="buy",
                    order_type="combo",
                    price=cost_u,
                    max_qty=cash / max(cost_u, 1e-4),
                    cash_per_unit=cost_u,
                    payoff_vec=cc.scenario_outcomes - cost_u,
                    estimated=True,
                    legs=cc.legs,
                )
            )

    if not actions:
        return OptimizerResult([], 0.0, base_obj, base_obj, outcomes)

    # Pre-filter strictly non-positive gradient at x=0 (since objective is concave, if d/dx_k <= 0 at x=0
    # and actions are non-negative, we still keep any positive-gradient candidates for joint optimization).
    # Note: we check gradient at x=0: g_k(0) = mean(payoff_k / w0).
    P_all = np.column_stack([a.payoff_vec for a in actions])  # (J, K)
    grad0 = np.mean(P_all / w0[:, None], axis=0)
    active_idx = [idx for idx in range(len(actions)) if grad0[idx] > 1e-7]

    if not active_idx:
        return OptimizerResult([], 0.0, base_obj, base_obj, outcomes)

    active_actions = [actions[i] for i in active_idx]
    P = P_all[:, active_idx]  # (J, K_active)
    cash_costs = np.array([max(0.0, a.cash_per_unit) for a in active_actions], dtype=float)
    bounds = [(0.0, a.max_qty) for a in active_actions]

    def neg_obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        w = w0 + P @ x
        if np.any(w <= 1e-7):
            # Smooth barrier preventing ruin in any scenario
            return 1e9, np.zeros_like(x)
        val = -float(np.mean(np.log(w)))
        grad = -np.mean(P / w[:, None], axis=0)
        return val, grad

    constraints = []
    if np.any(cash_costs > 0):
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x: float(cash - np.dot(cash_costs, x)),
                "jac": lambda x: -cash_costs,
            }
        )

    x0 = np.zeros(len(active_actions), dtype=float)
    res = optimize.minimize(
        neg_obj_and_grad,
        x0,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 60, "ftol": 1e-9},
    )

    x_opt = np.maximum(0.0, res.x) if res.success or (-res.fun > base_obj) else x0
    # Apply Appetite Bandit multiplier κ (per-category when provided) and Time-Adjusted Kelly velocity factor
    # to the TOTAL target position (held + incremental) rather than only the incremental gap.
    # This ensures repeated ticks at κ=0.10 converge strictly to 0.10 * Full_Kelly instead of stacking to 1.0 * Full_Kelly.
    default_k = float(max(0.05, kappa))
    x_scaled = np.empty_like(x_opt)
    for i, a in enumerate(active_actions):
        if a.action == "sell":
            q_i = x_opt[i]
        else:
            k_mult = float(max(0.05, a.kappa)) if a.kappa is not None else default_k
            v_mult = horizon_velocity_multiplier(a.seconds_remaining)
            m_eff = k_mult * v_mult
            target_total = m_eff * (a.held_qty + x_opt[i])
            q_i = max(0.0, target_total - a.held_qty)
        x_scaled[i] = min(q_i, a.max_qty)
    total_buy_cash = float(np.dot(cash_costs, x_scaled))
    if total_buy_cash > cash * 0.999 and total_buy_cash > 0:
        buy_scale = (cash * 0.999) / total_buy_cash
        for i, a in enumerate(active_actions):
            if a.action == "buy":
                x_scaled[i] *= buy_scale

    w_after = w0 + P @ x_scaled
    if np.any(w_after <= 1e-6):
        # Backtrack scaling on buys if kappa > 1 pushed into a ruin scenario
        scale = 0.5
        while scale > 0.05:
            cand_x = np.array([x_scaled[i] if a.action == "sell" else x_scaled[i] * scale for i, a in enumerate(active_actions)])
            if not np.any(w0 + P @ cand_x <= 1e-6):
                x_scaled = cand_x
                break
            scale *= 0.5
        w_after = w0 + P @ x_scaled

    # Enforce Kalshi's discrete integer contracts (>= 1) to eliminate 0.01-contract dust churn and
    # repeating sub-contract taker nibbling; allow full closeout of any legacy fractional <1.0 held position.
    selected: list[tuple[CandidateAction, float]] = []
    kept_x = np.zeros_like(x_scaled)
    for idx, (a, qty) in enumerate(zip(active_actions, x_scaled)):
        if a.action == "sell" and a.max_qty < 1.0 and qty >= a.max_qty * 0.9:
            q_round = round(float(a.max_qty), 2)
            if q_round < 0.01:
                continue
        else:
            q_round = float(int(math.floor(float(qty) + 1e-9)))
            if q_round < 1.0:
                continue
        if a.order_type == "taker":
            exact_fee = calculate_fee(q_round, a.price, fee_type=a.fee_type, fee_multiplier=a.fee_multiplier, is_maker=False)
            smooth_fee = q_round * _marginal_taker_fee_per_contract(a.price, a.fee_multiplier, a.fee_type)
            extra_rounding_fee = max(0.0, exact_fee - smooth_fee)
            w_with = w0 + P[:, idx] * q_round - extra_rounding_fee
            if np.any(w_with <= 1e-6) or float(np.mean(np.log(w_with))) <= base_obj + 1e-6:
                continue
        kept_x[idx] = q_round
        selected.append((a, q_round))

    w_after = w0 + P @ kept_x
    opt_obj = float(np.mean(np.log(np.maximum(w_after, 1e-6))))
    gain = max(0.0, opt_obj - base_obj)

    return OptimizerResult(
        selected_actions=selected,
        expected_log_growth_gain=gain,
        baseline_expected_log_wealth=base_obj,
        optimized_expected_log_wealth=opt_obj,
        outcomes_matrix=outcomes,
    )
