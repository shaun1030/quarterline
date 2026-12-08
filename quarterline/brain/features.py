"""Section 3.3: Microstructure and cross-asset lead-lag feature extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from quarterline.data.kalshi_client import ParsedOrderbook


@dataclass
class MarketFeatures:
    imbalance: float = 0.0
    flow30: float = 0.0
    flow120: float = 0.0
    spread: float = 0.02
    spread_change: float = 0.0
    perp_basis: float = 0.0
    perp_ret5: float = 0.0
    perp_ret30: float = 0.0
    btc_ret5: float = 0.0
    btc_ret30: float = 0.0


def compute_book_imbalance(ob: ParsedOrderbook, top_n: int = 3) -> float:
    """(yes_bid_depth - no_bid_depth) / total within top N levels."""
    y_depth = sum(q for _, q in ob.yes_bids[:top_n])
    n_depth = sum(q for _, q in ob.no_bids[:top_n])
    tot = y_depth + n_depth
    if tot <= 1e-9:
        return 0.0
    return float((y_depth - n_depth) / tot)


def compute_signed_trade_flow(
    trades: list[dict[str, Any]],
    now_ts: datetime,
    window_s: float,
) -> float:
    """Normalized signed trade flow in [-1, 1] over the last `window_s` seconds."""
    buy_yes = 0.0
    buy_no = 0.0
    now_epoch = now_ts.timestamp()
    for tr in trades:
        tr_ts = tr["ts"].timestamp() if isinstance(tr["ts"], datetime) else float(tr["ts"])
        if now_epoch - tr_ts > window_s or tr_ts > now_epoch:
            continue
        qty = float(tr.get("count", 0.0))
        side = str(tr.get("taker_side", "")).lower()
        if side == "yes":
            buy_yes += qty
        elif side == "no":
            buy_no += qty
    tot = buy_yes + buy_no
    if tot <= 1e-9:
        return 0.0
    return float((buy_yes - buy_no) / tot)


def extract_market_features(
    *,
    ob: ParsedOrderbook,
    recent_trades: list[dict[str, Any]],
    prev_spread: float | None = None,
    coin: str | None = None,
    proxy_price: float | None = None,
    perp_price: float | None = None,
    perp_ret5: float = 0.0,
    perp_ret30: float = 0.0,
    btc_ret5: float = 0.0,
    btc_ret30: float = 0.0,
) -> MarketFeatures:
    imbalance = compute_book_imbalance(ob, top_n=3)
    flow30 = compute_signed_trade_flow(recent_trades, ob.ts, 30.0)
    flow120 = compute_signed_trade_flow(recent_trades, ob.ts, 120.0)
    spread = ob.spread if ob.spread is not None else 0.02
    spread_change = (spread - prev_spread) if prev_spread is not None else 0.0

    perp_basis = 0.0
    if proxy_price and perp_price and proxy_price > 0 and perp_price > 0:
        perp_basis = math.log(perp_price / proxy_price)

    is_non_btc = coin is not None and coin.upper() != "BTC"
    return MarketFeatures(
        imbalance=imbalance,
        flow30=flow30,
        flow120=flow120,
        spread=spread,
        spread_change=spread_change,
        perp_basis=perp_basis,
        perp_ret5=perp_ret5,
        perp_ret30=perp_ret30,
        btc_ret5=btc_ret5 if is_non_btc else 0.0,
        btc_ret30=btc_ret30 if is_non_btc else 0.0,
    )
