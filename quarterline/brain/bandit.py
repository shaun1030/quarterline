"""Section 3.6: Appetite Bandit (Thompson sampling over parallel κ shadow ledgers)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

KAPPA_ARMS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


@dataclass
class KappaArmState:
    kappa: float
    shadow_equity: float = 500.0
    n_windows: int = 0
    eff_n: float = 0.0  # exponentially decayed effective sample count (Discounted Thompson Sampling)
    mean_log_ret: float = 0.0
    m2: float = 0.0  # exponentially weighted sum of squared deviations
    decay: float = 0.94  # ~16.7-window (~4h) effective memory so regime shifts adapt naturally
    equity_curve: list[float] = field(default_factory=list)

    def record_window_return(self, log_return: float) -> None:
        r = max(-2.0, min(2.0, float(log_return)))
        self.shadow_equity *= math.exp(r)
        self.n_windows += 1

        # Discounted online mean & variance (West 1979 / Discounted Thompson Sampling)
        d = self.decay
        eff_prev = self.eff_n
        eff_new = d * eff_prev + 1.0
        prev_mean = self.mean_log_ret
        new_mean = (d * eff_prev * prev_mean + r) / eff_new
        self.m2 = d * self.m2 + (r - prev_mean) * (r - new_mean)
        self.mean_log_ret = new_mean
        self.eff_n = eff_new

        self.equity_curve.append(round(self.shadow_equity, 2))
        if len(self.equity_curve) > 500:
            self.equity_curve = self.equity_curve[-500:]

    def sample_thompson(self, rng: np.random.Generator) -> float:
        """Sample posterior mean from Normal-Inverse-Gamma conjugate prior using decayed eff_n."""
        prior_n = 12.0
        prior_var = 0.0010
        n_obs = self.eff_n
        post_n = prior_n + n_obs
        post_mean = (n_obs * self.mean_log_ret) / post_n
        ss = prior_n * prior_var + max(0.0, self.m2)
        alpha = 0.5 * post_n
        beta = 0.5 * ss
        sigma2 = 1.0 / max(1e-9, float(rng.gamma(alpha, 1.0 / max(beta, 1e-9))))
        return float(rng.normal(post_mean, math.sqrt(sigma2 / post_n)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kappa": self.kappa,
            "shadow_equity": self.shadow_equity,
            "n_windows": self.n_windows,
            "eff_n": self.eff_n,
            "mean_log_ret": self.mean_log_ret,
            "m2": self.m2,
            "decay": self.decay,
            "equity_curve": self.equity_curve[-200:],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> KappaArmState:
        n_win = int(d.get("n_windows", 0))
        raw_m2 = float(d.get("m2", 0.0))
        if "eff_n" in d:
            eff_n = float(d["eff_n"])
            m2 = raw_m2
        else:
            # Smooth migration from pre-discounting cumulative Welford state: cap stale regime
            # weight to 6.0 so fresh profitable post-fix windows lift kappa off 0.25x naturally.
            eff_n = min(float(n_win), 6.0)
            scale = (eff_n / float(n_win)) if n_win > 0 else 1.0
            m2 = raw_m2 * scale
        return cls(
            kappa=float(d["kappa"]),
            shadow_equity=float(d.get("shadow_equity", 500.0)),
            n_windows=n_win,
            eff_n=eff_n,
            mean_log_ret=float(d.get("mean_log_ret", 0.0)),
            m2=m2,
            decay=float(d.get("decay", 0.94)),
            equity_curve=[float(x) for x in d.get("equity_curve", [])],
        )


class AppetiteBandit:
    """Chooses live κ each window via Thompson sampling on shadow ledger log returns."""

    def __init__(self, starting_bankroll: float = 500.0) -> None:
        self.arms: dict[float, KappaArmState] = {
            k: KappaArmState(kappa=k, shadow_equity=starting_bankroll, equity_curve=[starting_bankroll])
            for k in KAPPA_ARMS
        }
        self.active_kappa: float = 0.75  # sensible starting arm before first window settles

    def choose_kappa(self, seed: int | None = None) -> float:
        rng = np.random.default_rng(seed)
        best_k = self.active_kappa
        best_draw = -float("inf")
        for k, arm in self.arms.items():
            draw = arm.sample_thompson(rng)
            if draw > best_draw:
                best_draw = draw
                best_k = k
        self.active_kappa = best_k
        return best_k

    def update_all_shadows(self, base_unit_window_return: float, live_kappa_used: float) -> None:
        """Update all parallel κ shadow ledgers from a settled window's return."""
        # Convert live window return back to unit-appetite (κ=1) return and evaluate each shadow arm
        if live_kappa_used <= 1e-6:
            return
        unit_simple_ret = (math.exp(base_unit_window_return) - 1.0) / live_kappa_used
        for k, arm in self.arms.items():
            arm_simple = max(-0.95, unit_simple_ret * k)
            arm.record_window_return(math.log1p(arm_simple))

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_kappa": self.active_kappa,
            "arms": {str(k): v.to_dict() for k, v in self.arms.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AppetiteBandit:
        obj = cls()
        obj.active_kappa = float(d.get("active_kappa", 0.75))
        arms_raw = d.get("arms", {})
        if arms_raw:
            obj.arms = {float(k): KappaArmState.from_dict(v) for k, v in arms_raw.items()}
        return obj
