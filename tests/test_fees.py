"""Unit tests verifying Kalshi fee calculations against the July 7, 2026 published fee table."""

from decimal import Decimal
import pytest

from quarterline.sim.fees import CENT, CENTICENT, calculate_fee, calculate_multi_level_taker_fee

# Exact rows from Kalshi Fee Schedule PDF (July 7, 2026, Pages 4-5, Taker M=1, whole-cent ceil)
PUBLISHED_FEE_TABLE = [
    # (price, fee_1_contract, fee_100_contracts)
    (0.01, 0.01, 0.07),
    (0.05, 0.01, 0.34),
    (0.10, 0.01, 0.63),
    (0.15, 0.01, 0.90),
    (0.20, 0.02, 1.12),
    (0.25, 0.02, 1.32),
    (0.30, 0.02, 1.47),
    (0.35, 0.02, 1.60),
    (0.40, 0.02, 1.68),
    (0.45, 0.02, 1.74),
    (0.50, 0.02, 1.75),
    (0.55, 0.02, 1.74),
    (0.60, 0.02, 1.68),
    (0.65, 0.02, 1.60),
    (0.70, 0.02, 1.47),
    (0.75, 0.02, 1.32),
    (0.80, 0.02, 1.12),
    (0.85, 0.01, 0.90),
    (0.90, 0.01, 0.63),
    (0.95, 0.01, 0.34),
    (0.99, 0.01, 0.07),
]


@pytest.mark.parametrize("price,expected_1,expected_100", PUBLISHED_FEE_TABLE)
def test_published_taker_fee_table(price: float, expected_1: float, expected_100: float) -> None:
    assert calculate_fee(1, price, is_maker=False, rounding_precision=CENT) == pytest.approx(expected_1)
    assert calculate_fee(100, price, is_maker=False, rounding_precision=CENT) == pytest.approx(expected_100)


def test_maker_fee_zero_for_15m_crypto() -> None:
    assert calculate_fee(100, 0.50, is_maker=True, maker_multiplier=0.0) == 0.0
    # Non-standard maker fee when multiplier=1.0
    assert calculate_fee(100, 0.50, is_maker=True, maker_multiplier=1.0) == pytest.approx(0.44)


def test_centicent_direct_rounding() -> None:
    # 0.07 * 1 * 0.50 * 0.50 = 0.0175 exactly
    assert calculate_fee(1, 0.50, rounding_precision=CENTICENT) == pytest.approx(0.0175)
    # 0.07 * 1 * 0.01 * 0.99 = 0.000693 -> ceil to 0.0007
    assert calculate_fee(1, 0.01, rounding_precision=CENTICENT) == pytest.approx(0.0007)


def test_multi_level_order_fee_accumulator() -> None:
    # 50 @ 0.40 (raw 0.84) + 50 @ 0.50 (raw 0.875) = 1.715 -> ceil to 1.72
    fee = calculate_multi_level_taker_fee([(0.40, 50.0), (0.50, 50.0)])
    assert fee == pytest.approx(1.72)
