"""Section 3.6: Learned maker fill probability π and adverse selection δ models."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from quarterline.brain.pooling import sigmoid


class MakerExecutionModel:
    """Online logistic fill-probability model π(q, R, imbalance, flow) and adverse selection δ."""

    def __init__(self) -> None:
        # Logistic weights for [bias, distance_from_best_ask_ticks, log_R_norm, signed_imbalance, signed_flow]
        # Warm-start: realistic conservative fill probability prior
        self.w = np.array([-0.4, -0.35, 0.25, -0.4, -0.4], dtype=float)
        self.lr: float = 0.03
        # Online EWMA adverse selection δ (how much true prob moves against a filled maker order)
        self.adverse_selection_delta: float = 0.015  # conservative 1.5% initial prior
        self.n_fill_obs: int = 0

    def _features(
        self,
        *,
        limit_price: float,
        best_ask: float,
        seconds_remaining: float,
        imbalance: float,
        flow30: float,
        side: str,
        action: str,
    ) -> np.ndarray:
        # Positive sign means pressure toward filling our resting order
        dir_sign = 1.0 if (side == "yes" and action == "buy") or (side == "no" and action == "sell") else -1.0
        dist_cents = max(0.0, (best_ask - limit_price) * 100.0) if action == "buy" else max(0.0, (limit_price - best_ask) * 100.0)
        r_norm = math.log1p(max(0.0, seconds_remaining)) / math.log1p(900.0)
        return np.array(
            [1.0, dist_cents, r_norm, dir_sign * imbalance, dir_sign * flow30],
            dtype=float,
        )

    def predict_fill_prob(
        self,
        *,
        limit_price: float,
        best_ask: float,
        seconds_remaining: float,
        imbalance: float,
        flow30: float,
        side: str,
        action: str,
    ) -> float:
        x = self._features(
            limit_price=limit_price,
            best_ask=best_ask,
            seconds_remaining=seconds_remaining,
            imbalance=imbalance,
            flow30=flow30,
            side=side,
            action=action,
        )
        return float(max(0.02, min(0.95, sigmoid(float(np.dot(self.w, x))))))

    def update_fill_outcome(
        self,
        *,
        filled: bool,
        limit_price: float,
        best_ask: float,
        seconds_remaining: float,
        imbalance: float,
        flow30: float,
        side: str,
        action: str,
    ) -> None:
        x = self._features(
            limit_price=limit_price,
            best_ask=best_ask,
            seconds_remaining=seconds_remaining,
            imbalance=imbalance,
            flow30=flow30,
            side=side,
            action=action,
        )
        p = sigmoid(float(np.dot(self.w, x)))
        y = 1.0 if filled else 0.0
        self.w -= self.lr * (p - y) * x

    def update_adverse_selection(self, post_fill_adverse_move: float) -> None:
        """Update δ from observed post-fill adverse probability drift (>= 0 when moving against us)."""
        alpha = 0.1 if self.n_fill_obs > 5 else 0.25
        clamped = max(-0.05, min(0.20, float(post_fill_adverse_move)))
        self.adverse_selection_delta = max(0.0, (1.0 - alpha) * self.adverse_selection_delta + alpha * clamped)
        self.n_fill_obs += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "w": self.w.tolist(),
            "adverse_selection_delta": self.adverse_selection_delta,
            "n_fill_obs": self.n_fill_obs,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MakerExecutionModel:
        obj = cls()
        if "w" in d:
            obj.w = np.array(d["w"], dtype=float)
        obj.adverse_selection_delta = float(d.get("adverse_selection_delta", 0.015))
        obj.n_fill_obs = int(d.get("n_fill_obs", 0))
        return obj
