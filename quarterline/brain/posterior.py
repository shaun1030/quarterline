"""Section 3.5: Calibration tracker and Beta confidence posterior."""

from __future__ import annotations

import math
from collections import deque
from typing import Any


class ConfidencePosterior:
    """Tracks calibration buckets and converts recent calibration quality into n_eff.

    Belief about true probability: p ~ Beta(p* * n_eff, (1 - p*) * n_eff).
    New series start with small n_eff, naturally widening posterior uncertainty.
    """

    def __init__(self, series_family: str, *, base_n_eff: float = 15.0, max_n_eff: float = 150.0) -> None:
        self.series_family = series_family
        self.base_n_eff = base_n_eff
        self.max_n_eff = max_n_eff
        # Rolling (p_star, outcome) pairs for calibration tracking
        self.history: deque[tuple[float, int]] = deque(maxlen=500)
        # Lightweight 2-parameter online Platt recalibrator: p_cal = sigmoid(a * logit(p) + b)
        self.platt_a: float = 1.0
        self.platt_b: float = 0.0

    def _platt_step(self, p_raw: float, outcome: int) -> None:
        p = max(1e-4, min(1.0 - 1e-4, float(p_raw)))
        x = math.log(p / (1.0 - p))
        z = max(-12.0, min(12.0, self.platt_a * x + self.platt_b))
        p_hat = 1.0 / (1.0 + math.exp(-z))
        err = p_hat - float(outcome)
        lr = 0.02
        l2 = 0.05
        # L2-regularized SGD toward identity (a=1.0, b=0.0)
        self.platt_a -= lr * (err * x + l2 * (self.platt_a - 1.0))
        self.platt_b -= lr * (err + l2 * self.platt_b)
        self.platt_a = max(0.55, min(1.25, self.platt_a))
        self.platt_b = max(-0.50, min(0.50, self.platt_b))

    def record(self, p_star: float, outcome: int) -> None:
        p = max(1e-4, min(1.0 - 1e-4, float(p_star)))
        y = int(outcome)
        self.history.append((p, y))
        self._platt_step(p, y)

    def local_decile_count(self, p: float, num_bins: int = 10) -> float:
        """Weighted observation count in p's price decile (full weight) + adjacent deciles (0.5 weight)."""
        if not self.history:
            return 0.0
        p_c = max(1e-4, min(1.0 - 1e-4, float(p)))
        target_bin = min(num_bins - 1, int(p_c * num_bins))
        count = 0.0
        for hp, _ in self.history:
            b = min(num_bins - 1, int(hp * num_bins))
            if b == target_bin:
                count += 1.0
            elif abs(b - target_bin) == 1:
                count += 0.5
        return count

    def calibrate(self, p_raw: float) -> float:
        """Apply online Platt logit recalibration only when >= 20 windows and local decile support exist."""
        p = max(0.002, min(0.998, float(p_raw)))
        if len(self.history) < 20:
            return p
        if self.local_decile_count(p) < 3.0:
            return p
        x = math.log(p / (1.0 - p))
        z = max(-12.0, min(12.0, self.platt_a * x + self.platt_b))
        return max(0.002, min(0.998, 1.0 / (1.0 + math.exp(-z))))

    def calibration_buckets(self, num_bins: int = 10) -> list[dict[str, float | int]]:
        bins: list[list[tuple[float, int]]] = [[] for _ in range(num_bins)]
        for p, y in self.history:
            idx = min(num_bins - 1, int(p * num_bins))
            bins[idx].append((p, y))
        out = []
        for i, rows in enumerate(bins):
            if not rows:
                continue
            avg_p = sum(p for p, _ in rows) / len(rows)
            avg_y = sum(y for _, y in rows) / len(rows)
            out.append(
                {
                    "bin_low": round(i / num_bins, 2),
                    "bin_high": round((i + 1) / num_bins, 2),
                    "count": len(rows),
                    "predicted": round(avg_p, 4),
                    "actual": round(avg_y, 4),
                    "abs_err": round(abs(avg_p - avg_y), 4),
                }
            )
        return out

    def expected_calibration_error(self) -> float:
        if not self.history:
            return 0.08
        buckets = self.calibration_buckets(10)
        n = len(self.history)
        return sum((int(b["count"]) / n) * float(b["abs_err"]) for b in buckets)

    @property
    def n_eff(self) -> float:
        """Effective sample size growing with settled count and scaling smoothly with calibration."""
        n = len(self.history)
        if n == 0:
            return self.base_n_eff
        ece = self.expected_calibration_error()
        quality_factor = 1.0 / (1.0 + (ece / 0.05) ** 2)
        raw = self.base_n_eff + n * quality_factor
        return float(max(self.base_n_eff, min(self.max_n_eff, raw)))

    def n_eff_at(self, p: float) -> float:
        """Decile-support-aware n_eff: falls back to base_n_eff in uncalibrated price regions."""
        if not self.history:
            return self.base_n_eff
        local_n = self.local_decile_count(p)
        if local_n <= 0.0:
            return self.base_n_eff
        ece = self.expected_calibration_error()
        quality_factor = 1.0 / (1.0 + (ece / 0.05) ** 2)
        local_eff = self.base_n_eff + local_n * quality_factor
        return float(max(self.base_n_eff, min(self.n_eff, local_eff)))

    def beta_params(self, p_star: float) -> tuple[float, float]:
        p = max(1e-4, min(1.0 - 1e-4, float(p_star)))
        ne = self.n_eff
        return max(1e-3, p * ne), max(1e-3, (1.0 - p) * ne)

    def to_dict(self) -> dict[str, Any]:
        return {
            "series_family": self.series_family,
            "base_n_eff": self.base_n_eff,
            "max_n_eff": self.max_n_eff,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ConfidencePosterior:
        obj = cls(
            series_family=str(d["series_family"]),
            base_n_eff=15.0,
            max_n_eff=150.0,
        )
        has_platt = "platt_a" in d and "platt_b" in d
        if has_platt:
            obj.platt_a = max(0.55, min(1.25, float(d["platt_a"])))
            obj.platt_b = max(-0.50, min(0.50, float(d["platt_b"])))
        for p, y in d.get("history", []):
            pf, yi = float(p), int(y)
            obj.history.append((pf, yi))
            if not has_platt:
                obj._platt_step(pf, yi)
        return obj
