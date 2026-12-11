"""Section 3.6: Appetite Bandit (Thompson sampling over parallel κ shadow ledgers)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

KAPPA_ARMS = [0.10, 0.20, 0.25, 0.35, 0.50, 0.75, 1.0]
BANDIT_SCHEMA_VERSION = 5


def classify_series_category(series_ticker: str) -> str:
    """Partition Kalshi series into regime-isolated categories for Kelly bandit sizing."""
    st = (series_ticker or "").upper().strip()
    if st.startswith(("KXHIGH", "KXLOW", "HIGH", "LOWT")) and "INFLATION" not in st:
        return "Weather"
    if st.startswith(("KXNBA", "KXNFL", "KXNHL", "KXMLB", "KXMMA", "KXUFC", "KXNCAA", "KXPGA", "KXATP", "KXWTA", "KXMLS", "KXEPL")):
        return "Sports"
    if st.startswith(("KXINX", "KXNASDAQ", "KXNDX", "KXSPX", "KXDOW", "KXFED", "KXCPI", "KXPCE", "KXTNOTE", "KXUSD")):
        return "Financials"
    if st.endswith("15M"):
        return "Crypto (15m)"
    if st.startswith(("KXBTC", "KXETH", "KXSOL", "KXXRP", "KXDOGE", "KXADA", "KXBNB", "KXAVAX", "KXLINK")):
        return "Crypto (Hourly/Daily)"
    return "Other"


@dataclass
class KappaArmState:
    kappa: float
    shadow_equity: float = 500.0
    n_windows: int = 0
    eff_n: float = 0.0  # exponentially decayed effective sample count
    mean_log_ret: float = 0.0
    m2: float = 0.0  # exponentially weighted sum of squared deviations
    decay: float = 0.985  # ~67-window (~16h) effective memory so short streaks cannot hijack sizing
    equity_curve: list[float] = field(default_factory=list)

    def record_window_return(self, log_return: float) -> None:
        r = max(-2.0, min(2.0, float(log_return)))
        self.shadow_equity *= math.exp(r)
        self.n_windows += 1

        # Discounted online mean & variance (West 1979)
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

    def lcb_score(self, z: float = 1.0) -> float:
        """Lower Confidence Bound on discounted log-return (variance-penalized Kelly selection).

        Variance scales with kappa^2 while mean scales with kappa, so LCB naturally shifts
        down to conservative sub-Kelly arms when edge is noisy or negative, and scales up
        toward full Kelly (1.0) only when realized log-growth is statistically positive.
        """
        prior_n = 10.0
        prior_var = 0.0012
        n_obs = self.eff_n
        post_n = prior_n + n_obs
        post_mean = (n_obs * self.mean_log_ret) / post_n
        post_var = (prior_n * prior_var + max(0.0, self.m2)) / post_n
        se = math.sqrt(max(1e-12, post_var / post_n))
        return float(post_mean - z * se)

    def sample_thompson(self, rng: np.random.Generator) -> float:
        """Sample posterior mean from Normal-Inverse-Gamma conjugate prior using decayed eff_n."""
        prior_n = 10.0
        prior_var = 0.0012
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
            eff_n = min(float(n_win), 4.0)
            scale = (eff_n / float(n_win)) if n_win > 0 else 1.0
            m2 = raw_m2 * scale
        return cls(
            kappa=float(d["kappa"]),
            shadow_equity=float(d.get("shadow_equity", 500.0)),
            n_windows=n_win,
            eff_n=eff_n,
            mean_log_ret=float(d.get("mean_log_ret", 0.0)),
            m2=m2,
            decay=float(d.get("decay", 0.985)),
            equity_curve=[float(x) for x in d.get("equity_curve", [])],
        )


class AppetiteBandit:
    """Chooses live κ per category via LCB on discounted shadow ledger log returns.

    Regime-isolated by category (Weather, Sports, Crypto (Hourly/Daily), Financials, etc.)
    so settled windows from one regime never hijack Kelly sizing in an untested category.
    """

    def __init__(self, starting_bankroll: float = 500.0) -> None:
        self.starting_bankroll = starting_bankroll
        self.arms: dict[float, KappaArmState] = {
            k: KappaArmState(kappa=k, shadow_equity=starting_bankroll, equity_curve=[starting_bankroll])
            for k in KAPPA_ARMS
        }
        self.active_kappa: float = 0.25  # disciplined sub-Kelly warmup default (no over-Kelly ruin)
        self.category_arms: dict[str, dict[float, KappaArmState]] = {}
        self.category_kappa: dict[str, float] = {}

    def _ensure_category(self, category: str) -> dict[float, KappaArmState]:
        if category not in self.category_arms:
            self.category_arms[category] = {
                k: KappaArmState(kappa=k, shadow_equity=self.starting_bankroll, equity_curve=[self.starting_bankroll])
                for k in KAPPA_ARMS
            }
            self.category_kappa[category] = 0.25
        return self.category_arms[category]

    def get_kappa_for_series(self, series_ticker: str) -> float:
        cat = classify_series_category(series_ticker)
        return self.category_kappa.get(cat, 0.25)

    def choose_kappa(self, seed: int | None = None, category: str | None = None) -> float:
        if category is not None:
            cat_arms = self._ensure_category(category)
            max_eff = max((arm.eff_n for arm in cat_arms.values()), default=0.0)
            if max_eff < 3.0:
                return self.category_kappa.get(category, 0.25)
            best_k = self.category_kappa.get(category, 0.25)
            best_score = -float("inf")
            for k, arm in cat_arms.items():
                score = arm.lcb_score(z=1.0)
                if score > best_score:
                    best_score = score
                    best_k = k
            self.category_kappa[category] = best_k
            # Keep global active_kappa synced with global arms as well
            self.choose_kappa(seed=seed, category=None)
            return best_k

        max_eff = max((arm.eff_n for arm in self.arms.values()), default=0.0)
        if max_eff < 3.0:
            return self.active_kappa
        best_k = self.active_kappa
        best_score = -float("inf")
        for k, arm in self.arms.items():
            score = arm.lcb_score(z=1.0)
            if score > best_score:
                best_score = score
                best_k = k
        self.active_kappa = best_k
        return best_k

    def update_all_shadows(
        self,
        base_unit_window_return: float,
        live_kappa_used: float,
        category: str | None = None,
    ) -> None:
        """Update all parallel κ shadow ledgers (both global and category-isolated) from a settled window."""
        if live_kappa_used <= 1e-6:
            return
        unit_simple_ret = (math.exp(base_unit_window_return) - 1.0) / live_kappa_used
        for k, arm in self.arms.items():
            arm_simple = max(-0.95, unit_simple_ret * k)
            arm.record_window_return(math.log1p(arm_simple))
        if category is not None:
            cat_arms = self._ensure_category(category)
            for k, arm in cat_arms.items():
                arm_simple = max(-0.95, unit_simple_ret * k)
                arm.record_window_return(math.log1p(arm_simple))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": BANDIT_SCHEMA_VERSION,
            "active_kappa": self.active_kappa,
            "arms": {str(k): v.to_dict() for k, v in self.arms.items()},
            "category_kappa": dict(self.category_kappa),
            "category_arms": {
                cat: {str(k): v.to_dict() for k, v in arms.items()}
                for cat, arms in self.category_arms.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AppetiteBandit:
        # Cleanly upgrade legacy pre-v5 (global 15m-contaminated) state to category-isolated sub-Kelly warmup
        if int(d.get("schema_version", 1)) < BANDIT_SCHEMA_VERSION:
            return cls()
        obj = cls()
        obj.active_kappa = float(d.get("active_kappa", 0.25))
        arms_raw = d.get("arms", {})
        if arms_raw:
            obj.arms = {float(k): KappaArmState.from_dict(v) for k, v in arms_raw.items()}
        obj.category_kappa = {str(c): float(v) for c, v in d.get("category_kappa", {}).items()}
        for cat, carms in d.get("category_arms", {}).items():
            obj.category_arms[str(cat)] = {float(k): KappaArmState.from_dict(v) for k, v in carms.items()}
        return obj
