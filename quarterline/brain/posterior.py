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

    def __init__(self, series_family: str, *, base_n_eff: float = 8.0, max_n_eff: float = 200.0) -> None:
        self.series_family = series_family
        self.base_n_eff = base_n_eff
        self.max_n_eff = max_n_eff
        # Rolling (p_star, outcome) pairs for calibration tracking
        self.history: deque[tuple[float, int]] = deque(maxlen=500)

    def record(self, p_star: float, outcome: int) -> None:
        self.history.append((max(1e-4, min(1.0 - 1e-4, float(p_star))), int(outcome)))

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
            return 0.15  # conservative prior ECE before any settled windows
        buckets = self.calibration_buckets(10)
        n = len(self.history)
        return sum((int(b["count"]) / n) * float(b["abs_err"]) for b in buckets)

    @property
    def n_eff(self) -> float:
        """Effective sample size growing with settled count and shrinking with calibration error."""
        n = len(self.history)
        if n == 0:
            return self.base_n_eff
        ece = self.expected_calibration_error()
        # High calibration quality (low ECE) lets n_eff grow smoothly up to max_n_eff
        quality_factor = 1.0 / (1.0 + (ece / 0.03) ** 2)
        raw = self.base_n_eff + n * quality_factor
        return float(max(self.base_n_eff, min(self.max_n_eff, raw)))

    def beta_params(self, p_star: float) -> tuple[float, float]:
        p = max(1e-4, min(1.0 - 1e-4, float(p_star)))
        ne = self.n_eff
        return max(1e-3, p * ne), max(1e-3, (1.0 - p) * ne)

    def to_dict(self) -> dict[str, Any]:
        return {
            "series_family": self.series_family,
            "base_n_eff": self.base_n_eff,
            "max_n_eff": self.max_n_eff,
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ConfidencePosterior:
        obj = cls(
            series_family=str(d["series_family"]),
            base_n_eff=float(d.get("base_n_eff", 8.0)),
            max_n_eff=float(d.get("max_n_eff", 200.0)),
        )
        for p, y in d.get("history", []):
            obj.history.append((float(p), int(y)))
        return obj
