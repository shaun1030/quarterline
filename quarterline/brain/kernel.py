"""Section 3.1: Settlement Average Kernel with Student-t fat tails and staleness-as-variance."""

from __future__ import annotations

import math
from dataclasses import dataclass
from scipy import stats


@dataclass
class KernelOutput:
    p_model: float
    mean_target_space: float
    std_target_space: float
    nu: float
    in_averaging_window: bool


def estimate_student_t_nu(excess_kurtosis: float) -> float:
    """Method-of-moments Student-t degrees of freedom: nu = 4 + 6 / excess_kurtosis, nu > 2."""
    if not math.isfinite(excess_kurtosis) or excess_kurtosis <= 0.2:
        return 30.0  # near-Gaussian when tails are light
    nu = 4.0 + 6.0 / excess_kurtosis
    return float(max(2.1, min(30.0, nu)))


def settlement_average_probability(
    *,
    spot_price: float,
    target_k: float,
    seconds_remaining: float,
    sigma: float,
    mu: float = 0.0,
    basis_b: float = 0.0,
    basis_var_tau2: float = 1e-8,
    nu: float = 6.0,
    staleness_g: float = 0.0,
    observed_avg_m: float | None = None,
) -> KernelOutput:
    """Compute fair probability P(A >= K) for a 60-second settlement-average binary market.

    Implements Section 3.1 verbatim:
    - Case R > 60 (averaging window not started):
        m = ln(S_t) + mu * (R - 30) + b
        s^2 = sigma^2 * (R - 40) + tau^2 + sigma^2 * g
    - Case R <= 60 (averaging window in progress):
        k = 60 - R, A = (k * M_obs + R * F) / 60
        mean_A = (k * M_obs + R * S_t * exp(mu * R / 2)) / 60
        std_A = sqrt(((R/60) * S_t * sigma * sqrt(R/3))^2 + ((R/60) * S_t * sigma * sqrt(g))^2 + (S_t * sqrt(tau^2))^2)
    - Fat tails: Student-t rescaled to unit variance by sqrt((nu - 2) / nu).
    - Ties resolve YES (A >= K).
    """
    if spot_price <= 0 or target_k <= 0:
        return KernelOutput(0.5, 0.0, 1.0, max(2.1, nu), seconds_remaining <= 60.0)

    r = max(0.0, float(seconds_remaining))
    sig = max(1e-7, float(sigma))
    g = max(0.0, float(staleness_g))
    tau2 = max(0.0, float(basis_var_tau2))
    df = max(2.1, float(nu))
    t_scale_factor = math.sqrt((df - 2.0) / df)

    if r > 60.0:
        m = math.log(spot_price) + mu * (r - 30.0) + basis_b
        # Brownian path averaged over 60s window starting R-60s ahead: var = sigma^2 * ((R-60) + 60/3) = sigma^2 * (R - 40)
        s2 = (sig * sig) * (r - 40.0) + tau2 + (sig * sig) * g
        s = math.sqrt(max(1e-12, s2))
        z = (math.log(target_k) - m) / (s * t_scale_factor)
        # P(A >= K) = 1 - T_nu(z) = sf(z)
        p = float(stats.t.sf(z, df=df))
        p = max(1e-5, min(1.0 - 1e-5, p))
        return KernelOutput(p_model=p, mean_target_space=m, std_target_space=s, nu=df, in_averaging_window=False)

    # Case R <= 60: averaging window [C-60, C) is in progress
    k_obs = max(0.0, 60.0 - r)
    m_obs = observed_avg_m if (observed_avg_m is not None and observed_avg_m > 0) else spot_price
    # Apply basis adjustment to current/future proxy
    s_adj = spot_price * math.exp(basis_b)
    m_obs_adj = m_obs * math.exp(basis_b)

    mean_f = s_adj * math.exp(mu * r / 2.0)
    mean_a = (k_obs * m_obs_adj + r * mean_f) / 60.0

    # Variance of A in price space: future average + staleness + basis uncertainty
    std_future = (r / 60.0) * s_adj * sig * math.sqrt(max(0.0, r) / 3.0)
    std_stale = (r / 60.0) * s_adj * sig * math.sqrt(g)
    std_basis = s_adj * math.sqrt(tau2)
    std_a = math.sqrt(std_future * std_future + std_stale * std_stale + std_basis * std_basis)

    # CLT kurtosis dilution: the 60-second settlement average sums 60 prices (and k_obs of them
    # are already realized constants), diluting raw 1-second return excess kurtosis so fat 1s
    # Student-t tails do not manufacture phantom 2-3% reversal odds on 1c late-window tickets.
    clt_factor = max(4.0, min(14.0, 4.0 + k_obs / 6.0))
    df_avg = min(30.0, 4.0 + (df - 4.0) * clt_factor) if df > 4.0 else min(30.0, df * 3.0)
    t_scale_avg = math.sqrt((df_avg - 2.0) / df_avg)

    if std_a <= 1e-12:
        p = 1.0 if mean_a >= target_k else 0.0
        return KernelOutput(
            p_model=max(1e-5, min(1.0 - 1e-5, p)),
            mean_target_space=mean_a,
            std_target_space=0.0,
            nu=df_avg,
            in_averaging_window=True,
        )

    z = (target_k - mean_a) / (std_a * t_scale_avg)
    p = float(stats.t.sf(z, df=df_avg))
    p = max(1e-5, min(1.0 - 1e-5, p))
    return KernelOutput(p_model=p, mean_target_space=mean_a, std_target_space=std_a, nu=df_avg, in_averaging_window=True)


def horizon_bracket_probability(
    *,
    spot_price: float,
    floor_strike: float | None,
    cap_strike: float | None,
    strike_type: str,
    seconds_remaining: float,
    sigma_per_sqrt_s: float,
    mu_per_s: float = 0.0,
    nu: float = 8.0,
) -> KernelOutput:
    """Compute fair probability for hourly/daily Crypto or Equity Index bracket/threshold markets.

    Supports Kalshi's `between` [floor, cap], `greater` / `greater_or_equal` (>= floor),
    and `less` / `less_or_equal` (<= cap) using Student-t log-price diffusion over horizon R.
    """
    r = max(1.0, float(seconds_remaining))
    sig = max(1e-7, float(sigma_per_sqrt_s))
    df = max(2.5, float(nu))
    t_scale = math.sqrt((df - 2.0) / df)

    if spot_price <= 0:
        return KernelOutput(0.5, 0.0, 1.0, df, False)

    # Log-price terminal distribution: ln(S_T) ~ mean m, std s
    # Ito convexity adjustment -0.5 * sig^2 * r keeps E[S_T] = S_0 * exp(mu * r)
    s = sig * math.sqrt(r)
    m = math.log(spot_price) + (mu_per_s - 0.5 * sig * sig) * r

    def _cdf(level: float) -> float:
        if level <= 0:
            return 0.0
        z = (math.log(level) - m) / max(1e-12, s * t_scale)
        return float(stats.t.cdf(z, df=df))

    st = (strike_type or "greater_or_equal").lower()
    if st == "between" and floor_strike is not None and cap_strike is not None and cap_strike > floor_strike:
        p = _cdf(cap_strike) - _cdf(floor_strike)
    elif st in ("less", "less_or_equal") and cap_strike is not None:
        p = _cdf(cap_strike)
    elif st in ("less", "less_or_equal") and floor_strike is not None:
        p = _cdf(floor_strike)
    elif floor_strike is not None:
        p = 1.0 - _cdf(floor_strike)
    elif cap_strike is not None:
        p = _cdf(cap_strike)
    else:
        p = 0.5

    p = max(1e-4, min(1.0 - 1e-4, p))
    return KernelOutput(p_model=p, mean_target_space=m, std_target_space=s, nu=df, in_averaging_window=False)

