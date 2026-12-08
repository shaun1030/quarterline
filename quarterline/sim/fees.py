"""Official Kalshi fee schedule calculation and exact rounding."""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING

TAKER_RATE = Decimal("0.07")
MAKER_RATE = Decimal("0.0175")
CENT = Decimal("0.01")
CENTICENT = Decimal("0.0001")


def calculate_fee(
    contracts: float | Decimal,
    price: float | Decimal,
    *,
    is_maker: bool = False,
    fee_multiplier: float | Decimal = 1.0,
    fee_type: str = "quadratic",
    maker_multiplier: float | Decimal = 0.0,
    rounding_precision: Decimal = CENT,
) -> float:
    """Calculate Kalshi trading fee per order using exact Decimal arithmetic.

    Standard quadratic taker formula (July 7, 2026 Fee Schedule):
        fee = ceil_to_precision(M * 0.07 * C * P * (1 - P))
    Standard maker formula:
        fee = ceil_to_precision(M_maker * 0.0175 * C * P * (1 - P))
        (M_maker = 0 for KXBTC15M, KXETH15M, KXSOL15M, KXXRP15M -> $0.00)
    """
    c = Decimal(str(contracts))
    p = Decimal(str(price))
    if c <= 0 or p <= 0 or p >= 1:
        return 0.0

    ft = (fee_type or "quadratic").lower()
    if ft in ("none", "zero", "free"):
        return 0.0

    if is_maker:
        m = Decimal(str(maker_multiplier))
        if m <= 0:
            return 0.0
        raw = m * MAKER_RATE * c * p * (Decimal("1") - p)
    else:
        m = Decimal(str(fee_multiplier))
        if m <= 0:
            return 0.0
        raw = m * TAKER_RATE * c * p * (Decimal("1") - p)

    if raw <= 0:
        return 0.0

    # Round up per order to the target precision ($0.01 conservative table, $0.0001 direct)
    rounded = (raw / rounding_precision).to_integral_value(rounding=ROUND_CEILING) * rounding_precision
    return float(rounded)


def calculate_multi_level_taker_fee(
    fills: list[tuple[float, float]],
    *,
    fee_multiplier: float = 1.0,
    fee_type: str = "quadratic",
    rounding_precision: Decimal = CENT,
) -> float:
    """Compute per-order fee for a taker order walking multiple book levels.

    Per Kalshi's order-level fee accumulator, partial fills across levels converge to
    a single per-order rounding on the sum of raw model fees.
    """
    if not fills or (fee_type or "quadratic").lower() in ("none", "zero", "free"):
        return 0.0
    m = Decimal(str(fee_multiplier))
    if m <= 0:
        return 0.0
    raw_total = Decimal("0")
    for price, qty in fills:
        c = Decimal(str(qty))
        p = Decimal(str(price))
        if c > 0 and 0 < p < 1:
            raw_total += m * TAKER_RATE * c * p * (Decimal("1") - p)
    if raw_total <= 0:
        return 0.0
    rounded = (raw_total / rounding_precision).to_integral_value(rounding=ROUND_CEILING) * rounding_precision
    return float(rounded)
