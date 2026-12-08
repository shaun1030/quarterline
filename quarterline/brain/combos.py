"""Section 3.7: Gaussian-copula Combo Estimator and real-quote markup calibrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ComboCandidate:
    legs: list[dict[str, str]]  # [{"ticker": ..., "side": "yes"|"no"}, ...]
    joint_fair_prob: float
    estimated_buy_price: float
    estimated_exit_value: float
    markup_v: float
    scenario_outcomes: np.ndarray  # binary (J,) array from shared Gaussian copula


class ComboEstimator:
    """Estimates combo prices from the shared Gaussian copula and tracks market-maker markup v."""

    def __init__(self, initial_v: float = 0.10) -> None:
        self.markup_v: float = float(initial_v)
        self.n_quotes: int = 0
        self.quote_history: list[dict[str, Any]] = []

    def estimate_combo(
        self,
        legs: list[dict[str, str]],
        ticker_to_idx: dict[str, int],
        outcomes_matrix: np.ndarray,  # shape (J, M), 1 if YES wins else 0
    ) -> ComboCandidate | None:
        """Compute joint fair probability directly from the Gaussian copula scenarios."""
        if len(legs) < 2:
            return None
        joint_hit = np.ones(outcomes_matrix.shape[0], dtype=bool)
        for leg in legs:
            idx = ticker_to_idx.get(leg["ticker"])
            if idx is None:
                return None
            if leg["side"].lower() == "yes":
                joint_hit &= outcomes_matrix[:, idx] > 0.5
            else:
                joint_hit &= outcomes_matrix[:, idx] < 0.5

        fair_p = float(np.mean(joint_hit))
        if fair_p <= 0.01 or fair_p >= 0.99:
            return None
        buy_p = min(0.99, fair_p * (1.0 + self.markup_v))
        exit_v = max(0.01, fair_p * (1.0 - self.markup_v))
        return ComboCandidate(
            legs=legs,
            joint_fair_prob=fair_p,
            estimated_buy_price=buy_p,
            estimated_exit_value=exit_v,
            markup_v=self.markup_v,
            scenario_outcomes=joint_hit.astype(float),
        )

    def record_real_quote(self, legs: list[dict[str, str]], model_fair_prob: float, observed_price: float) -> float:
        """Update running estimate of markup v from a user-entered real Kalshi app combo quote."""
        if model_fair_prob <= 1e-4 or observed_price <= 0:
            return self.markup_v
        implied_v = max(0.0, min(0.50, (observed_price / model_fair_prob) - 1.0))
        alpha = 0.25 if self.n_quotes > 3 else 0.50
        self.markup_v = (1.0 - alpha) * self.markup_v + alpha * implied_v
        self.n_quotes += 1
        self.quote_history.append(
            {
                "legs": legs,
                "model_fair_prob": model_fair_prob,
                "observed_price": observed_price,
                "implied_v": implied_v,
            }
        )
        return implied_v

    def to_dict(self) -> dict[str, Any]:
        return {
            "markup_v": self.markup_v,
            "n_quotes": self.n_quotes,
            "quote_history": self.quote_history[-50:],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ComboEstimator:
        obj = cls(initial_v=float(d.get("markup_v", 0.10)))
        obj.n_quotes = int(d.get("n_quotes", 0))
        obj.quote_history = list(d.get("quote_history", []))
        return obj
