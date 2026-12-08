"""Section 3.8: Champion/Challenger model governance with 200-window paired t-test."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy import stats


@dataclass
class ModelCandidate:
    version: str
    role: str  # "champion", "challenger", "retired"
    config: dict[str, Any] = field(default_factory=dict)
    window_returns: dict[str, float] = field(default_factory=dict)  # ticker -> log_return

    def mean_log_return(self) -> float:
        if not self.window_returns:
            return 0.0
        return float(np.mean(list(self.window_returns.values())))

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "role": self.role,
            "config": self.config,
            "window_returns": self.window_returns,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModelCandidate:
        return cls(
            version=str(d["version"]),
            role=str(d.get("role", "challenger")),
            config=dict(d.get("config", {})),
            window_returns={k: float(v) for k, v in d.get("window_returns", {}).items()},
        )


class ModelGovernance:
    """Promotes a challenger ONLY when it beats the champion over >= 200 shared windows (paired t-test p < 0.05)."""

    def __init__(self, min_shared_windows: int = 200, p_threshold: float = 0.05) -> None:
        self.min_shared_windows = min_shared_windows
        self.p_threshold = p_threshold
        self.champion_version: str = "champion_v1"
        self.models: dict[str, ModelCandidate] = {
            "champion_v1": ModelCandidate(version="champion_v1", role="champion", config={})
        }
        self.promotion_history: list[dict[str, Any]] = []

    def register_challenger(self, version: str, config: dict[str, Any]) -> None:
        if version not in self.models:
            self.models[version] = ModelCandidate(version=version, role="challenger", config=config)

    def record_window_return(self, version: str, ticker: str, log_return: float) -> None:
        if version in self.models:
            self.models[version].window_returns[ticker] = float(log_return)

    def evaluate_promotions(self) -> dict[str, Any] | None:
        """Check all active challengers against the champion using one-sided paired t-test."""
        champ = self.models[self.champion_version]
        champ_keys = set(champ.window_returns.keys())

        best_promo: dict[str, Any] | None = None
        for ver, cand in self.models.items():
            if cand.role != "challenger":
                continue
            shared = sorted(champ_keys & set(cand.window_returns.keys()))
            if len(shared) < self.min_shared_windows:
                continue
            c_arr = np.array([champ.window_returns[t] for t in shared], dtype=float)
            ch_arr = np.array([cand.window_returns[t] for t in shared], dtype=float)
            diff = ch_arr - c_arr
            if float(np.mean(diff)) <= 0 or float(np.std(diff, ddof=1)) <= 1e-12:
                continue
            res = stats.ttest_rel(ch_arr, c_arr, alternative="greater")
            p_val = float(res.pvalue)
            if p_val < self.p_threshold:
                if best_promo is None or p_val < best_promo["p_value"]:
                    best_promo = {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "old_champion": champ.version,
                        "new_champion": ver,
                        "shared_windows": len(shared),
                        "p_value": p_val,
                        "before_stats": {"mean_log_return": float(np.mean(c_arr)), "n": len(shared)},
                        "after_stats": {"mean_log_return": float(np.mean(ch_arr)), "n": len(shared)},
                    }

        if best_promo is not None:
            old_v = best_promo["old_champion"]
            new_v = best_promo["new_champion"]
            self.models[old_v].role = "retired"
            self.models[new_v].role = "champion"
            self.champion_version = new_v
            self.promotion_history.append(best_promo)

        return best_promo

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_shared_windows": self.min_shared_windows,
            "p_threshold": self.p_threshold,
            "champion_version": self.champion_version,
            "models": {k: v.to_dict() for k, v in self.models.items()},
            "promotion_history": self.promotion_history,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModelGovernance:
        obj = cls(
            min_shared_windows=int(d.get("min_shared_windows", 200)),
            p_threshold=float(d.get("p_threshold", 0.05)),
        )
        obj.champion_version = str(d.get("champion_version", "champion_v1"))
        if "models" in d:
            obj.models = {k: ModelCandidate.from_dict(v) for k, v in d["models"].items()}
        obj.promotion_history = list(d.get("promotion_history", []))
        return obj
