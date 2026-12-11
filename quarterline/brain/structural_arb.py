"""Universal Structural Arbitrage & Cross-Market Consistency Analyzer.

Detects two classes of pure mathematical mispricings across ANY Kalshi event:
1. Mutually Exclusive Bracket Sum Violations:
   When an event has N >= 3 mutually exclusive brackets covering the outcome space
   (e.g., daily temperature brackets, price range brackets, or categorical winners):
   - Underpriced basket: sum(yes_ask) < 1.0 - fees  -> guaranteed positive EV buying YES basket.
   - Overpriced basket: sum(no_ask) < (N - 1) - fees -> guaranteed positive EV buying NO / selling YES.
2. Threshold Ladder Monotonicity Violations (Pool Adjacent Violators Algorithm / Isotonic Regression):
   When an event has multiple `greater` / `greater_or_equal` thresholds K_1 < K_2 < ... < K_m:
   True probabilities MUST satisfy P(S >= K_1) >= P(S >= K_2) >= ... >= P(S >= K_m).
   If a higher strike trades above a lower strike, isotonic projection yields the exact arbitrage fair values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class StructuralArbSignal:
    ticker: str
    event_ticker: str
    arb_kind: str  # "mutually_exclusive_sum" or "ladder_monotonicity"
    p_fair: float
    n_eff: float
    violation_magnitude: float


def pava_nonincreasing(values: list[float], weights: list[float] | None = None) -> list[float]:
    """Pool Adjacent Violators Algorithm (PAVA) for non-increasing isotonic regression.

    Returns the L2-closest vector y such that y[0] >= y[1] >= ... >= y[n-1].
    """
    n = len(values)
    if n <= 1:
        return list(values)
    w = list(weights) if weights is not None else [1.0] * n

    # Blocks stored as [sum_wy, sum_w, count]
    blocks: list[list[float]] = []
    for v, wt in zip(values, w):
        blocks.append([v * wt, wt, 1.0])
        # Merge while previous block mean < current block mean (violates non-increasing)
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) < (blocks[-1][0] / blocks[-1][1]):
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]
            blocks[-1][2] += b_last[2]

    out: list[float] = []
    for s_wy, s_w, cnt in blocks:
        mean_v = s_wy / max(1e-12, s_w)
        out.extend([mean_v] * int(cnt))
    return out


def analyze_structural_arbitrage(
    market_rows: list[dict[str, Any]],
    *,
    min_sum_violation: float = 0.025,
    min_mono_violation: float = 0.015,
) -> dict[str, StructuralArbSignal]:
    """Scan all active markets grouped by event_ticker for structural arbitrage violations.

    Each item in `market_rows` should contain:
        ticker, event_ticker, strike_type, floor_strike, cap_strike,
        yes_bid, yes_ask, no_bid, no_ask, yes_mid
    """
    by_event: dict[str, list[dict[str, Any]]] = {}
    for row in market_rows:
        et = str(row.get("event_ticker") or "")
        if et:
            by_event.setdefault(et, []).append(row)

    signals: dict[str, StructuralArbSignal] = {}

    for et, rows in by_event.items():
        if len(rows) < 2:
            continue

        # ------------------------------------------------------------------
        # Check 1: Mutually Exclusive Partition (has >= 3 brackets covering line)
        # ------------------------------------------------------------------
        strike_types = {str(r.get("strike_type") or "").lower() for r in rows}
        has_partition = (
            len(rows) >= 3
            and ("between" in strike_types)
            and any(r.get("yes_mid") is not None for r in rows)
        )
        if has_partition:
            valid = [r for r in rows if r.get("yes_mid") is not None]
            if len(valid) == len(rows):
                mids = [float(r["yes_mid"]) for r in valid]
                s_mid = sum(mids)
                yes_asks = [float(r["yes_ask"]) for r in valid if r.get("yes_ask") is not None]
                no_asks = [float(r["no_ask"]) for r in valid if r.get("no_ask") is not None]
                s_yes_ask = sum(yes_asks) if len(yes_asks) == len(valid) else None
                s_no_ask = sum(no_asks) if len(no_asks) == len(valid) else None

                under_viol = (1.0 - s_yes_ask) if (s_yes_ask is not None and s_yes_ask < 1.0 - min_sum_violation) else 0.0
                over_viol = ((len(valid) - 1.0) - s_no_ask) if (s_no_ask is not None and s_no_ask < (len(valid) - 1.0) - min_sum_violation) else 0.0
                mid_viol = abs(s_mid - 1.0)

                if under_viol > 0.0 or over_viol > 0.0 or mid_viol >= min_sum_violation * 1.5:
                    if s_mid > 1e-6:
                        mag = max(under_viol, over_viol, mid_viol)
                        # Higher confidence when strict ask-side arbitrage exists
                        n_eff_arb = 80.0 if (under_viol > 0.0 or over_viol > 0.0) else 35.0
                        for r, m_val in zip(valid, mids):
                            p_norm = max(1e-3, min(1.0 - 1e-3, m_val / s_mid))
                            signals[r["ticker"]] = StructuralArbSignal(
                                ticker=r["ticker"],
                                event_ticker=et,
                                arb_kind="mutually_exclusive_sum",
                                p_fair=p_norm,
                                n_eff=n_eff_arb,
                                violation_magnitude=mag,
                            )

        # ------------------------------------------------------------------
        # Check 2: Threshold Ladder Monotonicity (greater / greater_or_equal)
        # ------------------------------------------------------------------
        ladder = [
            r
            for r in rows
            if str(r.get("strike_type") or "").lower() in ("greater", "greater_or_equal")
            and r.get("floor_strike") is not None
            and r.get("yes_mid") is not None
        ]
        if len(ladder) >= 2:
            ladder.sort(key=lambda r: float(r["floor_strike"]))
            mids = [float(r["yes_mid"]) for r in ladder]
            iso = pava_nonincreasing(mids)
            max_diff = max(abs(a - b) for a, b in zip(mids, iso))
            if max_diff >= min_mono_violation:
                for r, m_val, p_iso in zip(ladder, mids, iso):
                    diff = abs(p_iso - m_val)
                    if diff >= min_mono_violation * 0.5:
                        p_clamped = max(1e-3, min(1.0 - 1e-3, p_iso))
                        # Only overwrite if stronger than any existing signal
                        prev = signals.get(r["ticker"])
                        if prev is None or diff > prev.violation_magnitude:
                            signals[r["ticker"]] = StructuralArbSignal(
                                ticker=r["ticker"],
                                event_ticker=et,
                                arb_kind="ladder_monotonicity",
                                p_fair=p_clamped,
                                n_eff=65.0,
                                violation_magnitude=diff,
                            )

    return signals
