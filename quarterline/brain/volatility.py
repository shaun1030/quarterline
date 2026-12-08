"""Section 3.2: Multi-Horizon EWMA Volatility Mixer, 5-second Jump Detector, Seasonality, and Drift."""

from __future__ import annotations

import math
from collections import deque
from datetime import datetime, timezone
from typing import Any

import numpy as np

from quarterline.brain.kernel import estimate_student_t_nu


def _softmax3(logits: list[float]) -> tuple[float, float, float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return exps[0] / s, exps[1] / s, exps[2] / s


class MultiHorizonVolatilityMixer:
    """Per-coin online volatility, jump detector, seasonality, kurtosis (nu), and shrunk drift."""

    def __init__(self, coin: str) -> None:
        self.coin = coin.upper()
        # Three EWMA variances of 1-second log returns (half-lives: 30s, 5m, 1h)
        # Prior ~ 60% annualized vol -> per-second variance ~ (0.60^2) / (365*86400) ~ 1.14e-8
        prior_v = 1.2e-8
        self.v_30s: float = prior_v
        self.v_5m: float = prior_v
        self.v_1h: float = prior_v

        # Softmax logits for mixture weights (learned online from settlement log loss)
        self.weight_logits: list[float] = [0.2, 0.3, 0.0]
        # Jump multiplier parameter g (starts near zero, learned online)
        self.jump_g: float = 0.05
        # Drift shrinkage parameter (0 = zero drift, small positive = shrunk drift)
        self.drift_shrinkage: float = 0.02
        self.perp_drift_weight: float = 0.05

        # Rolling 1s returns for 5s jump detector & excess kurtosis (Student-t nu)
        self._last_price: float | None = None
        self._last_ts: float | None = None
        self._recent_returns: deque[float] = deque(maxlen=600)
        self._recent_prices_5s: deque[tuple[float, float]] = deque(maxlen=15)
        self._ewma_ret: float = 0.0

        # Seasonality z(hour_of_week): 168 hourly bins, initialized to 1.0
        self.seasonality_bins: list[float] = [1.0] * 168
        self._seasonality_counts: list[int] = [0] * 168
        self._global_var_ema: float = prior_v

    def update(self, price: float, ts: float) -> None:
        if price <= 0:
            return
        self._recent_prices_5s.append((ts, price))
        while self._recent_prices_5s and (ts - self._recent_prices_5s[0][0]) > 5.5:
            self._recent_prices_5s.popleft()

        if self._last_price is not None and self._last_ts is not None and ts > self._last_ts:
            dt = max(0.25, min(30.0, ts - self._last_ts))
            ret = math.log(price / self._last_price)
            # Normalize squared return to per-second variance
            r2_per_sec = (ret * ret) / dt
            r_per_sec = ret / dt

            # EWMA decay factors for half-lives 30s, 300s, 3600s
            a_30 = 1.0 - math.exp(-math.log(2.0) * dt / 30.0)
            a_5m = 1.0 - math.exp(-math.log(2.0) * dt / 300.0)
            a_1h = 1.0 - math.exp(-math.log(2.0) * dt / 3600.0)

            self.v_30s = (1.0 - a_30) * self.v_30s + a_30 * r2_per_sec
            self.v_5m = (1.0 - a_5m) * self.v_5m + a_5m * r2_per_sec
            self.v_1h = (1.0 - a_1h) * self.v_1h + a_1h * r2_per_sec
            self._ewma_ret = (1.0 - a_30) * self._ewma_ret + a_30 * r_per_sec

            self._recent_returns.append(ret / math.sqrt(dt))

            # Update seasonality bin
            dt_utc = datetime.fromtimestamp(ts, tz=timezone.utc)
            how = dt_utc.weekday() * 24 + dt_utc.hour
            self._global_var_ema = 0.999 * self._global_var_ema + 0.001 * r2_per_sec
            if self._global_var_ema > 1e-12:
                ratio = max(0.3, min(3.0, r2_per_sec / self._global_var_ema))
                self._seasonality_counts[how] += 1
                alpha_s = min(0.05, 1.0 / (20.0 + self._seasonality_counts[how]))
                self.seasonality_bins[how] = (1.0 - alpha_s) * self.seasonality_bins[how] + alpha_s * ratio

        self._last_price = price
        self._last_ts = ts

    def jump_ratio(self) -> float:
        """Fast 5-second realized-range / bipower jump ratio J >= 0."""
        if len(self._recent_prices_5s) < 3:
            return 0.0
        prices = [p for _, p in self._recent_prices_5s]
        p_hi, p_lo = max(prices), min(prices)
        if p_lo <= 0 or p_hi <= p_lo:
            return 0.0
        # Parkinson range variance per second over 5s
        log_range = math.log(p_hi / p_lo)
        dt = max(1.0, self._recent_prices_5s[-1][0] - self._recent_prices_5s[0][0])
        range_var = (log_range * log_range) / (4.0 * math.log(2.0) * dt)

        # Bipower variation over recent 1s returns
        if len(self._recent_returns) >= 10:
            arr = np.abs(np.array(list(self._recent_returns)[-20:], dtype=float))
            bv = float((math.pi / 2.0) * np.mean(arr[1:] * arr[:-1]))
        else:
            bv = self.v_30s
        denom = max(bv, self.v_5m * 0.25, 1e-10)
        ratio = max(0.0, (range_var / denom) - 1.0)
        return min(25.0, ratio)

    def get_sigma(self, ts: float | None = None) -> float:
        w1, w2, w3 = _softmax3(self.weight_logits)
        base_var = w1 * self.v_30s + w2 * self.v_5m + w3 * self.v_1h

        # Seasonality factor z(minute-of-week)
        if ts is not None:
            dt_utc = datetime.fromtimestamp(ts, tz=timezone.utc)
            how = dt_utc.weekday() * 24 + dt_utc.hour
            z_seas = self.seasonality_bins[how]
        else:
            z_seas = 1.0

        j_val = self.jump_ratio()
        g_mult = max(0.0, self.jump_g) * j_val
        total_var = max(1e-11, base_var * z_seas * (1.0 + g_mult))
        return math.sqrt(total_var)

    def get_mu(self, perp_ret5: float = 0.0) -> float:
        """Heavily shrunk per-second drift informed by recent returns and perp_ret5."""
        return self.drift_shrinkage * self._ewma_ret + self.perp_drift_weight * (perp_ret5 / 5.0)

    def get_nu(self) -> float:
        """Estimate Student-t degrees of freedom from excess kurtosis of recent 1s returns."""
        if len(self._recent_returns) < 30:
            return 6.0  # fat-tailed prior before sufficient 1s history
        arr = np.array(self._recent_returns, dtype=float)
        std = float(np.std(arr))
        if std <= 1e-10:
            return 10.0
        z = (arr - np.mean(arr)) / std
        excess_kurt = float(np.mean(z**4) - 3.0)
        return estimate_student_t_nu(excess_kurt)

    def online_update_from_settlement(
        self,
        *,
        p_model: float,
        outcome: int,
        spot: float,
        target_k: float,
        r_seconds: float,
        lr: float = 0.02,
    ) -> None:
        """Online gradient step on softmax mixture weights & jump_g minimizing settlement log loss."""
        # Numerical finite-difference direction on variance scale to calibrate sharpness
        p = max(1e-5, min(1.0 - 1e-5, p_model))
        # If model was overconfident (high loss when wrong, pushing p toward 0.5 helps -> increase vol)
        # d(log_loss)/d(logit_p) = (p - outcome)
        err = p - float(outcome)
        signed_dist = math.log(max(spot, 1e-9) / max(target_k, 1e-9))
        # Increasing variance pulls p toward 0.5: sign of dp/dsigma is -sign(signed_dist)
        grad_sigma = -err * (1.0 if signed_dist >= 0 else -1.0)

        # Nudge mixture weights toward whichever horizon (30s, 5m, 1h) moves sigma in the desired direction
        horizons = [self.v_30s, self.v_5m, self.v_1h]
        mean_h = sum(horizons) / 3.0
        for i in range(3):
            diff_h = (horizons[i] - mean_h) / max(mean_h, 1e-10)
            self.weight_logits[i] -= lr * grad_sigma * max(-2.0, min(2.0, diff_h))
            self.weight_logits[i] = max(-3.0, min(3.0, self.weight_logits[i]))

        j_val = self.jump_ratio()
        if j_val > 0.5:
            self.jump_g = max(0.0, min(2.0, self.jump_g - lr * grad_sigma * min(j_val, 5.0) * 0.2))

    def to_dict(self) -> dict[str, Any]:
        return {
            "coin": self.coin,
            "v_30s": self.v_30s,
            "v_5m": self.v_5m,
            "v_1h": self.v_1h,
            "weight_logits": self.weight_logits,
            "jump_g": self.jump_g,
            "drift_shrinkage": self.drift_shrinkage,
            "perp_drift_weight": self.perp_drift_weight,
            "seasonality_bins": self.seasonality_bins,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MultiHorizonVolatilityMixer:
        m = cls(str(d["coin"]))
        m.v_30s = float(d.get("v_30s", m.v_30s))
        m.v_5m = float(d.get("v_5m", m.v_5m))
        m.v_1h = float(d.get("v_1h", m.v_1h))
        m.weight_logits = [float(x) for x in d.get("weight_logits", m.weight_logits)]
        m.jump_g = float(d.get("jump_g", m.jump_g))
        m.drift_shrinkage = float(d.get("drift_shrinkage", m.drift_shrinkage))
        m.perp_drift_weight = float(d.get("perp_drift_weight", m.perp_drift_weight))
        bins = d.get("seasonality_bins")
        if isinstance(bins, list) and len(bins) == 168:
            m.seasonality_bins = [float(x) for x in bins]
        return m
