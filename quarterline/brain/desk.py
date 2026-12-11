"""Multi-Pod Senior Quant Desk + Head-of-Desk Online Hedge (Multiplicative Weights) Meta-Allocator.

Pure Python/NumPy (<1ms per tick, $0 cost, zero hardcoded trading limits):
- 5 independent specialist quant pods produce orthogonal probability views per market.
- Signals are variance-normalized by local probability sensitivity 4*p*(1-p) so tick-to-tick
  microstructure flicker at extreme 1c/99c tails never manufactures phantom lottery-ticket EV.
- Head-of-Desk blends active pods in log-odds space using per-series Exponentially Weighted
  Aggregation (Hedge), automatically promoting pods that beat p_mkt on settled windows
  and muting losing pods.
- Epistemic disagreement variance across pods widens the Beta posterior (lowers n_eff in
  precision space), so the joint log-growth optimizer naturally sizes down or sits in cash
  when senior pods disagree, and sizes up with conviction when they align.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from quarterline.brain.pooling import logit, sigmoid

POD_IDS = (
    "settlement_physics",
    "lead_lag_perp",
    "microstructure_flow",
    "tail_reversion",
    "liquidity_maker",
)

POD_METADATA: dict[str, dict[str, str]] = {
    "settlement_physics": {
        "name": "Settlement Physics",
        "role": "60s Average Kernel & Basis Quant",
        "strategy": "Student-t jump-adjusted settlement average dynamics + live 60s window tracking",
    },
    "lead_lag_perp": {
        "name": "Lead-Lag Perp",
        "role": "Cross-Exchange Perp & Beta Spillover Quant",
        "strategy": "Hyperliquid/OKX perp basis, 5s/30s momentum & BTC-to-altcoin beta impulse",
    },
    "microstructure_flow": {
        "name": "Microstructure Flow",
        "role": "Orderbook & Signed Tape Specialist",
        "strategy": "Kalshi L2 depth imbalance, 30s/120s signed taker flow & spread dynamics",
    },
    "tail_reversion": {
        "name": "Tail & Regime",
        "role": "Volatility Regime & Overreaction Fader",
        "strategy": "Fades calm-regime retail overshoots; injects fat-tail humility during 5s jumps",
    },
    "liquidity_maker": {
        "name": "Market Anchor & MM",
        "role": "Liquidity, FTRL Anchor & Adverse-Selection Quant",
        "strategy": "Market-anchored FTRL fair value with adverse-selection & spread protection",
    },
}

# Balanced alpha-first cold-start prior weights (sum = 1.0): 80% across the 4 alpha pods and 20% market anchor,
# dynamically reallocated via online Hedge to whichever specialist pods beat p_mkt on settled windows.
DEFAULT_POD_PRIOR_WEIGHTS: dict[str, float] = {
    "settlement_physics": 0.38,
    "lead_lag_perp": 0.18,
    "microstructure_flow": 0.14,
    "tail_reversion": 0.10,
    "liquidity_maker": 0.20,
}


def _clamp_prob(p: float) -> float:
    return max(0.002, min(0.998, float(p)))


def _log_loss(p: float, outcome: int) -> float:
    pc = max(1e-5, min(1.0 - 1e-5, float(p)))
    return -math.log(pc) if outcome == 1 else -math.log(1.0 - pc)


@dataclass
class PodEstimate:
    pod_id: str
    p_est: float
    active: bool
    confidence: float  # [0, 1] signal quality multiplier for this tick
    rationale: str


@dataclass
class DeskEvaluation:
    p_desk: float
    disagreement_var: float
    disagreement_std: float
    n_eff_adjusted: float
    pod_estimates: dict[str, PodEstimate]
    pod_weights_used: dict[str, float]


@dataclass
class PodScorecard:
    log_weight: float
    windows: int = 0
    cum_log_loss: float = 0.0
    cum_brier: float = 0.0
    cum_mkt_log_loss: float = 0.0
    beat_mkt_windows: int = 0

    @property
    def avg_log_loss(self) -> float:
        return self.cum_log_loss / self.windows if self.windows > 0 else 0.0

    @property
    def avg_brier(self) -> float:
        return self.cum_brier / self.windows if self.windows > 0 else 0.0

    @property
    def edge_vs_mkt(self) -> float:
        """Positive = this pod has lower log-loss than Kalshi market mid."""
        if self.windows == 0:
            return 0.0
        return (self.cum_mkt_log_loss - self.cum_log_loss) / self.windows

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_weight": self.log_weight,
            "windows": self.windows,
            "cum_log_loss": self.cum_log_loss,
            "cum_brier": self.cum_brier,
            "cum_mkt_log_loss": self.cum_mkt_log_loss,
            "beat_mkt_windows": self.beat_mkt_windows,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PodScorecard:
        return cls(
            log_weight=float(d.get("log_weight", 0.0)),
            windows=int(d.get("windows", 0)),
            cum_log_loss=float(d.get("cum_log_loss", 0.0)),
            cum_brier=float(d.get("cum_brier", 0.0)),
            cum_mkt_log_loss=float(d.get("cum_mkt_log_loss", 0.0)),
            beat_mkt_windows=int(d.get("beat_mkt_windows", 0)),
        )


class SeriesQuantDesk:
    """Per-series skill-aware Hedge allocator across the 5 senior quant pods."""

    def __init__(self, series_ticker: str, eta: float = 0.60, min_weight: float = 0.01) -> None:
        self.series_ticker = series_ticker
        self.eta = eta
        self.min_weight = min_weight
        self.desk_windows: int = 0
        self.desk_ewm_edge: float = 0.0  # EWMA of (mkt_ll - desk_ll); positive = desk beats market
        self.scorecards: dict[str, PodScorecard] = {
            pid: PodScorecard(log_weight=math.log(DEFAULT_POD_PRIOR_WEIGHTS[pid]))
            for pid in POD_IDS
        }

    def series_skill_multiplier(self) -> float:
        """Empirical-Bayes shrinkage s_c in [0, 1] collapsing edge toward p_mkt on losing series."""
        if self.desk_windows < 20:
            return 1.0
        if self.desk_ewm_edge >= 0.0:
            return 1.0
        # Smoothly shrink to 0 as EWMA log-loss deficit reaches -0.015 nats vs market
        return max(0.0, min(1.0, 1.0 + self.desk_ewm_edge / 0.015))

    def normalized_weights(self, active_pods: list[str] | None = None) -> dict[str, float]:
        keys = active_pods if active_pods is not None else list(POD_IDS)
        if not keys:
            return {}
        # Zero-floor pods with >=20 matched windows and strictly non-positive edge vs market
        # (retaining only min_weight=0.01 strictly for shadow tracking), so losing pods like
        # settlement_physics (-0.0040 over 1,535w) cannot dilute positive-edge pods.
        positive_keys = [
            k for k in keys
            if self.scorecards[k].windows < 20 or self.scorecards[k].edge_vs_mkt > 0.0
        ]
        if not positive_keys:
            positive_keys = list(keys)

        max_lw = max(self.scorecards[k].log_weight for k in positive_keys)
        raw: dict[str, float] = {}
        for k in keys:
            if k not in positive_keys:
                raw[k] = 0.0
            else:
                sc = self.scorecards[k]
                skill_boost = 1.0 + max(0.0, sc.edge_vs_mkt) * 200.0 if sc.windows >= 20 else 1.0
                raw[k] = math.exp(sc.log_weight - max_lw) * skill_boost

        tot = sum(raw.values())
        if tot <= 0:
            eq = 1.0 / len(keys)
            return {k: eq for k in keys}
        floor = min(self.min_weight, 0.5 / len(keys))
        rem = 1.0 - floor * len(keys)
        return {k: floor + rem * (raw[k] / tot) for k in keys}

    def update(self, pod_probs: dict[str, float], p_mkt: float, outcome: int) -> None:
        if not pod_probs:
            return
        mkt_ll = _log_loss(p_mkt, outcome)
        active_keys = [pid for pid in pod_probs if pid in self.scorecards]
        if active_keys:
            w_before = self.normalized_weights(active_keys)
            desk_logit = sum(w_before[pid] * logit(_clamp_prob(pod_probs[pid])) for pid in active_keys)
            p_desk_est = _clamp_prob(sigmoid(desk_logit))
            desk_ll = _log_loss(p_desk_est, outcome)
            edge_obs = mkt_ll - desk_ll
            self.desk_windows += 1
            alpha = max(0.03, 1.0 / self.desk_windows)
            self.desk_ewm_edge = (1.0 - alpha) * self.desk_ewm_edge + alpha * edge_obs

        losses: dict[str, float] = {}
        for pid, p in pod_probs.items():
            if pid not in self.scorecards:
                continue
            ll = _log_loss(p, outcome)
            brier = (float(p) - float(outcome)) ** 2
            losses[pid] = ll
            sc = self.scorecards[pid]
            sc.windows += 1
            sc.cum_log_loss += ll
            sc.cum_brier += brier
            sc.cum_mkt_log_loss += mkt_ll
            if ll < mkt_ll - 1e-6:
                sc.beat_mkt_windows += 1

        if not losses:
            return
        min_ll = min(losses.values())
        for pid, ll in losses.items():
            self.scorecards[pid].log_weight -= self.eta * (ll - min_ll)

        max_lw = max(sc.log_weight for sc in self.scorecards.values())
        for sc in self.scorecards.values():
            sc.log_weight = max(-12.0, sc.log_weight - max_lw)

    def summary(self) -> dict[str, Any]:
        weights = self.normalized_weights()
        return {
            pid: {
                "name": POD_METADATA[pid]["name"],
                "role": POD_METADATA[pid]["role"],
                "strategy": POD_METADATA[pid]["strategy"],
                "weight": round(weights[pid], 4),
                "windows": self.scorecards[pid].windows,
                "avg_log_loss": round(self.scorecards[pid].avg_log_loss, 4),
                "avg_brier": round(self.scorecards[pid].avg_brier, 4),
                "edge_vs_mkt": round(self.scorecards[pid].edge_vs_mkt, 4),
                "beat_mkt_rate": round(
                    self.scorecards[pid].beat_mkt_windows / self.scorecards[pid].windows * 100.0, 1
                )
                if self.scorecards[pid].windows > 0
                else 0.0,
            }
            for pid in POD_IDS
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "series_ticker": self.series_ticker,
            "eta": self.eta,
            "min_weight": self.min_weight,
            "desk_windows": self.desk_windows,
            "desk_ewm_edge": self.desk_ewm_edge,
            "scorecards": {k: v.to_dict() for k, v in self.scorecards.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SeriesQuantDesk:
        obj = cls(
            series_ticker=str(d["series_ticker"]),
            eta=max(0.60, float(d.get("eta", 0.60))),
            min_weight=min(0.01, float(d.get("min_weight", 0.01))),
        )
        obj.desk_windows = int(d.get("desk_windows", 0))
        obj.desk_ewm_edge = float(d.get("desk_ewm_edge", 0.0))
        raw_scs = d.get("scorecards", {})
        any_trained = any(int(sc_d.get("windows", 0)) > 0 for sc_d in raw_scs.values())
        if any_trained:
            for pid, sc_d in raw_scs.items():
                if pid in obj.scorecards:
                    obj.scorecards[pid] = PodScorecard.from_dict(sc_d)
        return obj


class SeniorQuantDesk:
    """Multi-pod senior quant firm desk managing all active Kalshi 15m series."""

    def __init__(self) -> None:
        self.series_desks: dict[str, SeriesQuantDesk] = {}

    def _get_series_desk(self, series_ticker: str) -> SeriesQuantDesk:
        if series_ticker not in self.series_desks:
            self.series_desks[series_ticker] = SeriesQuantDesk(series_ticker)
        return self.series_desks[series_ticker]

    def evaluate(
        self,
        *,
        series_ticker: str,
        p_model: float,
        p_mkt: float,
        p_ftrl: float,
        n_eff_cal: float,
        seconds_remaining: float,
        microstructure_only: bool,
        proxy_price: float | None,
        proxy_staleness_s: float,
        imbalance: float,
        flow30: float,
        flow120: float,
        spread: float,
        spread_change: float,
        perp_basis: float,
        perp_ret5: float,
        perp_ret30: float,
        btc_ret5: float,
        btc_ret30: float,
        jump_ratio: float,
        adverse_selection_delta: float,
        coin: str | None = None,
    ) -> DeskEvaluation:
        lk = logit(p_mkt)
        lm = logit(p_model)
        lf = logit(p_ftrl)
        # Local Fisher information / probability variance scale: 1.0 at 50c, ~0.04 at 1c/99c
        # Prevents small signal noise at extreme tails from manufacturing phantom 30% EV lottery buys
        tail_info_scale = max(0.02, min(1.0, 4.0 * p_mkt * (1.0 - p_mkt)))
        pods: dict[str, PodEstimate] = {}

        # --- Pod 1: Settlement Physics ---
        fresh_proxy = (not microstructure_only) and (proxy_price is not None) and (proxy_staleness_s <= 12.0)
        if fresh_proxy:
            # Full authority when live WS spot feed is fresh (<5s); decays smoothly only if feed lags
            stale_pen = 1.0 if proxy_staleness_s <= 5.0 else max(0.35, 1.0 - (proxy_staleness_s - 5.0) / 10.0)
            conf1 = stale_pen
            p1 = _clamp_prob(sigmoid(lk + conf1 * (lm - lk)))
            pods["settlement_physics"] = PodEstimate(
                pod_id="settlement_physics",
                p_est=p1,
                active=True,
                confidence=conf1,
                rationale=f"Kernel {p_model:.1%} vs mkt {p_mkt:.1%} (R={seconds_remaining:.0f}s, stale={proxy_staleness_s:.1f}s)",
            )
        else:
            pods["settlement_physics"] = PodEstimate(
                pod_id="settlement_physics",
                p_est=_clamp_prob(p_mkt),
                active=False,
                confidence=0.0,
                rationale="Abstained (no fresh spot proxy)",
            )

        # --- Pod 2: Lead-Lag Perp & Cross-Coin Beta ---
        has_perp = abs(perp_basis) > 1e-8 or abs(perp_ret5) > 1e-8 or abs(perp_ret30) > 1e-8
        has_btc_spill = (coin is not None and coin.upper() != "BTC") and (abs(btc_ret5) > 1e-8 or abs(btc_ret30) > 1e-8)
        if has_perp or has_btc_spill:
            horizon_scale = min(2.0, max(0.6, math.sqrt(180.0 / max(25.0, seconds_remaining))))
            raw_signal = (
                35.0 * perp_basis
                + 55.0 * perp_ret5
                + 18.0 * perp_ret30
                + (30.0 * btc_ret5 + 10.0 * btc_ret30 if has_btc_spill else 0.0)
            )
            delta_logit2 = max(-0.70, min(0.70, raw_signal * horizon_scale * tail_info_scale))
            p2 = _clamp_prob(sigmoid(lk + delta_logit2))
            pods["lead_lag_perp"] = PodEstimate(
                pod_id="lead_lag_perp",
                p_est=p2,
                active=True,
                confidence=min(1.0, 0.45 + 0.55 * abs(delta_logit2)),
                rationale=f"Perp Δlogit={delta_logit2:+.2f} (ret5={perp_ret5*1e4:+.1f}bp, basis={perp_basis*1e4:+.1f}bp)",
            )
        else:
            pods["lead_lag_perp"] = PodEstimate(
                pod_id="lead_lag_perp",
                p_est=_clamp_prob(p_mkt),
                active=False,
                confidence=0.0,
                rationale="Abstained (no perp/BTC impulse)",
            )

        # --- Pod 3: Microstructure Flow ---
        # Variance-scaled by tail_info_scale so 1c/99c book flicker does not churn taker fees
        spread_damp = max(0.35, min(1.15, 1.0 - 4.0 * max(0.0, spread_change)))
        raw_flow = 0.16 * imbalance + 0.20 * flow30 + 0.08 * flow120
        delta_logit3 = max(-0.50, min(0.50, raw_flow * spread_damp * tail_info_scale))
        p3 = _clamp_prob(sigmoid(lk + delta_logit3))
        pods["microstructure_flow"] = PodEstimate(
            pod_id="microstructure_flow",
            p_est=p3,
            active=True,
            confidence=min(1.0, 0.4 + 0.6 * abs(raw_flow)),
            rationale=f"Flow Δlogit={delta_logit3:+.2f} (imb={imbalance:+.2f}, f30={flow30:+.2f})",
        )

        # --- Pod 4: Tail & Volatility Regime ---
        if jump_ratio >= 3.0 and 0.05 <= p_mkt <= 0.95:
            # Genuine 5s jump shock on live non-degenerate contract: inject fat-tail humility
            damp = max(0.80, 1.0 - 0.02 * min(jump_ratio, 10.0))
            p4 = _clamp_prob(sigmoid(lk * damp))
            rat4 = f"Jump regime (J={jump_ratio:.1f}): fat-tail shrinkage x{damp:.2f}"
        elif fresh_proxy and jump_ratio < 1.5 and abs(lm - lk) > 0.20 and abs(flow30) < 0.35:
            # Calm regime retail overshoot: fade market back toward physics fair value
            fade = max(-0.50, min(0.50, 0.45 * (lm - lk))) * tail_info_scale
            p4 = _clamp_prob(sigmoid(lk + fade))
            rat4 = f"Calm overshoot fade Δlogit={fade:+.2f} (J={jump_ratio:.2f})"
        else:
            # Neutral regime: respect market pricing (never manufacture fake edge on 1c lottery tickets)
            p4 = _clamp_prob(p_mkt)
            rat4 = f"Neutral regime (J={jump_ratio:.2f}): aligned with market"
        pods["tail_reversion"] = PodEstimate(
            pod_id="tail_reversion",
            p_est=p4,
            active=True,
            confidence=0.65 if jump_ratio >= 3.0 else 0.45,
            rationale=rat4,
        )

        # --- Pod 5: Market Anchor & Liquidity Maker ---
        # Uses online-learned FTRL estimate without redundant double-shrinkage when adverse selection is normal
        adverse_caution = max(0.35, min(0.95, 1.0 - 6.0 * adverse_selection_delta))
        p5 = _clamp_prob(sigmoid(lk + adverse_caution * (lf - lk)))
        pods["liquidity_maker"] = PodEstimate(
            pod_id="liquidity_maker",
            p_est=p5,
            active=True,
            confidence=0.90,
            rationale=f"FTRL-anchored {p5:.1%} (mkt={p_mkt:.1%}, δ={adverse_selection_delta:.3f}, sp={spread:.3f})",
        )

        # --- Head-of-Desk Hedge Aggregation + Empirical-Bayes Per-Series Skill Shrinkage ---
        s_desk = self._get_series_desk(series_ticker)
        active_ids = [pid for pid, est in pods.items() if est.active]
        weights = s_desk.normalized_weights(active_ids)

        agg_logit = sum(weights[pid] * logit(pods[pid].p_est) for pid in active_ids)
        skill_mult = s_desk.series_skill_multiplier()
        p_desk = _clamp_prob(sigmoid(lk + skill_mult * (agg_logit - lk)))

        # Ensemble epistemic disagreement variance across active pods
        dis_var = sum(weights[pid] * ((pods[pid].p_est - p_desk) ** 2) for pid in active_ids)
        dis_std = math.sqrt(max(0.0, dis_var))

        # Combine calibration n_eff and ensemble disagreement variance in precision space (zero hardcoded limits)
        if dis_var > 1e-6:
            n_eff_dis = max(2.0, (p_desk * (1.0 - p_desk)) / dis_var)
            n_eff_adj = 1.0 / ((1.0 / max(2.0, n_eff_cal)) + (1.0 / n_eff_dis))
        else:
            n_eff_adj = max(2.0, n_eff_cal)

        return DeskEvaluation(
            p_desk=p_desk,
            disagreement_var=dis_var,
            disagreement_std=dis_std,
            n_eff_adjusted=max(2.0, n_eff_adj),
            pod_estimates=pods,
            pod_weights_used=weights,
        )

    def update_on_settlement(
        self,
        *,
        series_ticker: str,
        pod_probs: dict[str, float],
        p_mkt: float,
        outcome: int,
    ) -> None:
        self._get_series_desk(series_ticker).update(pod_probs, p_mkt, outcome)

    def global_summary(self) -> dict[str, Any]:
        """Aggregated desk scorecard across all series + per-series breakdown for dashboard."""
        per_series = {st: sd.summary() for st, sd in self.series_desks.items()}
        agg: dict[str, dict[str, Any]] = {}
        for pid in POD_IDS:
            tot_w = 0.0
            tot_win = 0
            tot_ll = 0.0
            tot_brier = 0.0
            tot_mkt_ll = 0.0
            tot_beat = 0
            n_series = len(self.series_desks)
            for sd in self.series_desks.values():
                w_map = sd.normalized_weights()
                tot_w += w_map.get(pid, 0.0)
                sc = sd.scorecards[pid]
                tot_win += sc.windows
                tot_ll += sc.cum_log_loss
                tot_brier += sc.cum_brier
                tot_mkt_ll += sc.cum_mkt_log_loss
                tot_beat += sc.beat_mkt_windows
            avg_weight = (tot_w / n_series) if n_series > 0 else DEFAULT_POD_PRIOR_WEIGHTS[pid]
            agg[pid] = {
                "name": POD_METADATA[pid]["name"],
                "role": POD_METADATA[pid]["role"],
                "strategy": POD_METADATA[pid]["strategy"],
                "weight": round(avg_weight, 4),
                "windows": tot_win,
                "avg_log_loss": round(tot_ll / tot_win, 4) if tot_win > 0 else 0.0,
                "avg_brier": round(tot_brier / tot_win, 4) if tot_win > 0 else 0.0,
                "edge_vs_mkt": round((tot_mkt_ll - tot_ll) / tot_win, 4) if tot_win > 0 else 0.0,
                "beat_mkt_rate": round(tot_beat / tot_win * 100.0, 1) if tot_win > 0 else 0.0,
            }
        return {"pods": agg, "by_series": per_series}

    def to_dict(self) -> dict[str, Any]:
        return {"series_desks": {k: v.to_dict() for k, v in self.series_desks.items()}}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SeniorQuantDesk:
        obj = cls()
        for k, v in d.get("series_desks", {}).items():
            obj.series_desks[k] = SeriesQuantDesk.from_dict(v)
        return obj
