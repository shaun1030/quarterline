"""Section 3.4: Online FTRL-Proximal Log-Odds Pooling per series family."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

FEATURE_NAMES = [
    "bias",          # a0
    "logit_model",   # a1
    "logit_mkt",     # a2
    "imbalance",     # a3
    "flow30",        # a4
    "flow120",       # a5
    "f_R",           # a6 = (900 - R) / 900 * (logit_model - logit_mkt)
    "perp_basis",    # a7
    "perp_ret5",     # a8
    "btc_ret5",      # a9 (non-BTC series only)
    "btc_ret30",     # a10 (non-BTC series only)
    "spread_change", # a11
]


def logit(p: float) -> float:
    pc = max(1e-5, min(1.0 - 1e-5, float(p)))
    return math.log(pc / (1.0 - pc))


def sigmoid(x: float) -> float:
    xc = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


class FTRLLogOddsPooler:
    """FTRL-Proximal online logistic regression combining model, market, microstructure & lead-lag."""

    def __init__(
        self,
        series_family: str,
        *,
        microstructure_only: bool = False,
        alpha: float = 0.08,
        beta: float = 1.0,
        l1: float = 0.01,
        l2: float = 0.5,
    ) -> None:
        self.series_family = series_family
        self.microstructure_only = microstructure_only
        self.alpha = alpha
        self.beta = beta
        self.l1 = l1
        self.l2 = l2

        d = len(FEATURE_NAMES)
        # Balanced warm-start prior weights: 40% physics model / 60% Kalshi market so real edges
        # clear Kalshi's spread + fee while still respecting market liquidity on cold-start.
        self.w_prior = np.zeros(d, dtype=float)
        if microstructure_only:
            self.w_prior[2] = 1.0
        else:
            self.w_prior[1] = 0.40
            self.w_prior[2] = 0.60

        # FTRL-Proximal state (learning delta_w around w_prior so regularization shrinks toward prior!)
        self.z = np.zeros(d, dtype=float)
        self.n = np.zeros(d, dtype=float)
        self.n_windows_trained: int = 0

    def _current_weights(self) -> np.ndarray:
        d = len(FEATURE_NAMES)
        delta = np.zeros(d, dtype=float)
        for i in range(d):
            if abs(self.z[i]) > self.l1:
                sign = 1.0 if self.z[i] > 0 else -1.0
                denom = (self.beta + math.sqrt(self.n[i])) / self.alpha + self.l2
                delta[i] = -(self.z[i] - sign * self.l1) / denom
        w = self.w_prior + delta

        # Zero-lock global logit intercept (bias): prevents one-sided OTM strike samples
        # (e.g. 0/82 YES on KXSOLD) from learning a negative bias that corrupts ITM contracts.
        w[0] = 0.0

        # Simplex projection on (logit_model, logit_mkt):
        # Prevents unconstrained FTRL weights from summing > 1.0 (e.g. 0.598 + 0.832 = 1.430)
        # and artificially over-sharpening logits outside [min(p_model, p_mkt), max(p_model, p_mkt)].
        if self.microstructure_only:
            w[1] = 0.0
            w[2] = float(max(0.0, min(1.0, w[2])))
        else:
            w_m = max(0.0, float(w[1]))
            w_k = max(0.0, float(w[2]))
            total = w_m + w_k
            if total > 1e-6:
                w[1] = w_m / total
                w[2] = w_k / total
            else:
                w[1] = 0.40
                w[2] = 0.60

        # Regularization bound on secondary microstructure/lead-lag features so one-sided samples
        # cannot blow up imbalance/flow weights.
        w[3:] = np.clip(w[3:], -0.25, 0.25)
        return w

    @property
    def weights(self) -> dict[str, float]:
        w = self._current_weights()
        return {name: float(w[i]) for i, name in enumerate(FEATURE_NAMES)}

    def enable_model_prior(self) -> None:
        """Upgrade a microstructure_only pooler when its external model feed comes online."""
        if not self.microstructure_only:
            return
        self.microstructure_only = False
        self.w_prior[1] = 0.40
        self.w_prior[2] = 0.60
        # Reset FTRL accumulators on logit_model and logit_mkt so previously deadlocked series
        # (e.g. KXINXU with w_model=0.0, w_mkt=1.103) start cleanly at the balanced 40/60 prior.
        self.z[1] = 0.0
        self.n[1] = 0.0
        self.z[2] = 0.0
        self.n[2] = 0.0

    def build_vector(
        self,
        *,
        p_model: float,
        p_mkt: float,
        seconds_remaining: float,
        imbalance: float = 0.0,
        flow30: float = 0.0,
        flow120: float = 0.0,
        perp_basis: float = 0.0,
        perp_ret5: float = 0.0,
        btc_ret5: float = 0.0,
        btc_ret30: float = 0.0,
        spread_change: float = 0.0,
        use_model: bool | None = None,
    ) -> np.ndarray:
        model_active = (not self.microstructure_only) if use_model is None else bool(use_model)
        lk = logit(p_mkt)
        lm = logit(p_model) if model_active else (0.0 if self.microstructure_only else lk)
        age_frac = max(0.0, min(1.0, (900.0 - seconds_remaining) / 900.0))
        f_r = age_frac * (lm - lk)
        return np.array(
            [
                1.0,
                lm,
                lk,
                imbalance,
                flow30,
                flow120,
                f_r,
                perp_basis * 100.0,   # scaled to percentage points for conditioning
                perp_ret5 * 100.0,
                btc_ret5 * 100.0,
                btc_ret30 * 100.0,
                spread_change * 10.0,
            ],
            dtype=float,
        )

    def predict(self, x: np.ndarray) -> float:
        w = self._current_weights()
        return sigmoid(float(np.dot(w, x)))

    def update_window(self, feature_rows: list[np.ndarray], outcome: int) -> None:
        """Update FTRL weights on multiple snapshots from one settled window.

        Each row is weighted by 1 / len(feature_rows) so each window counts once in total.
        """
        if not feature_rows:
            return
        row_weight = 1.0 / float(len(feature_rows))
        y = float(outcome)
        for x in feature_rows:
            w = self._current_weights()
            delta_w = w - self.w_prior
            p = sigmoid(float(np.dot(w, x)))
            g = row_weight * (p - y) * x
            g[0] = 0.0
            sigma = (np.sqrt(self.n + g * g) - np.sqrt(self.n)) / self.alpha
            self.z += g - sigma * delta_w
            self.n += g * g
        self.n_windows_trained += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "series_family": self.series_family,
            "microstructure_only": self.microstructure_only,
            "alpha": self.alpha,
            "beta": self.beta,
            "l1": self.l1,
            "l2": self.l2,
            "z": self.z.tolist(),
            "n": self.n.tolist(),
            "n_windows_trained": self.n_windows_trained,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FTRLLogOddsPooler:
        obj = cls(
            series_family=str(d["series_family"]),
            microstructure_only=bool(d.get("microstructure_only", False)),
            alpha=float(d.get("alpha", 0.08)),
            beta=float(d.get("beta", 1.0)),
            l1=float(d.get("l1", 0.01)),
            l2=float(d.get("l2", 0.5)),
        )
        obj.z = np.array(d.get("z", obj.z.tolist()), dtype=float)
        obj.n = np.array(d.get("n", obj.n.tolist()), dtype=float)
        obj.n_windows_trained = int(d.get("n_windows_trained", 0))
        return obj
