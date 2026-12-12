"""Hardened paper exchange simulator addressing all Realism Auditor findings.

Invariants enforced:
1. Latency L on all taker orders, maker placements, and cancels (`t + L`).
2. Working copy of orderbook mutated per maturing taker order (zero phantom double-depth consumption).
3. Public trade volume conservation (`remaining_tr_qty`) + price-time priority across resting orders.
4. Aggressor-side (`taker_side`) filtering on maker fills at exact price level.
5. Integer ten-thousandth price ticks (`_to_ticks`) eliminating IEEE-754 float complement bugs.
6. Adverse book sweeps during cancel latency window fill stale quotes before cancel completes.
7. Strictly isolated estimated-combo accounting (`estimated=True`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from quarterline.config import settings
from quarterline.data.kalshi_client import ParsedOrderbook
from quarterline.sim.fees import CENT, calculate_fee, calculate_multi_level_taker_fee
from quarterline.sim.ledger import ComboPosition, PaperLedger


def _to_ticks(price: float) -> int:
    """Convert dollar price in (0, 1) to exact integer ten-thousandths (1..9999)."""
    return int(round(float(price) * 10000))


def _from_ticks(ticks: int) -> float:
    return round(ticks / 10000.0, 4)


@dataclass
class PendingOrder:
    order_id: str
    decision_ts: datetime
    effective_ts: datetime
    ticker: str
    series_ticker: str
    side: str
    action: str
    order_type: str  # "taker" or "maker"
    contracts: float
    limit_price: float | None = None
    fee_type: str = "quadratic"
    fee_multiplier: float = 1.0
    maker_multiplier: float = 0.0
    model_version: str = "champion_v1"
    reason: str = ""
    max_visible_depth_at_decision: float = float("inf")


@dataclass
class RestingOrder:
    order_id: str
    decision_ts: datetime
    placed_ts: datetime
    ticker: str
    series_ticker: str
    side: str
    action: str
    price: float
    remaining_contracts: float
    queue_ahead: float
    reserved_cash: float = 0.0
    fee_type: str = "quadratic"
    maker_multiplier: float = 0.0
    model_version: str = "champion_v1"
    reason: str = ""
    cancel_effective_ts: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "decision_ts": self.decision_ts.isoformat(),
            "placed_ts": self.placed_ts.isoformat(),
            "ticker": self.ticker,
            "series_ticker": self.series_ticker,
            "side": self.side,
            "action": self.action,
            "price": self.price,
            "remaining_contracts": self.remaining_contracts,
            "queue_ahead": self.queue_ahead,
            "reserved_cash": self.reserved_cash,
            "fee_type": self.fee_type,
            "maker_multiplier": self.maker_multiplier,
            "model_version": self.model_version,
            "reason": self.reason,
            "cancel_effective_ts": self.cancel_effective_ts.isoformat() if self.cancel_effective_ts else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RestingOrder:
        return cls(
            order_id=str(d["order_id"]),
            decision_ts=datetime.fromisoformat(d["decision_ts"]),
            placed_ts=datetime.fromisoformat(d["placed_ts"]),
            ticker=str(d["ticker"]),
            series_ticker=str(d["series_ticker"]),
            side=str(d["side"]),
            action=str(d["action"]),
            price=float(d["price"]),
            remaining_contracts=float(d["remaining_contracts"]),
            queue_ahead=float(d["queue_ahead"]),
            reserved_cash=float(d.get("reserved_cash", 0.0)),
            fee_type=str(d.get("fee_type", "quadratic")),
            maker_multiplier=float(d.get("maker_multiplier", 0.0)),
            model_version=str(d.get("model_version", "champion_v1")),
            reason=str(d.get("reason", "")),
            cancel_effective_ts=(
                datetime.fromisoformat(d["cancel_effective_ts"]) if d.get("cancel_effective_ts") else None
            ),
        )


@dataclass
class SimFill:
    order_id: str
    ts: datetime
    decision_ts: datetime
    ticker: str
    series_ticker: str
    side: str
    action: str
    execution_type: str  # "taker", "maker", "combo"
    contracts: float
    price: float
    fee: float
    realized_pnl: float = 0.0
    estimated: bool = False
    model_version: str = "champion_v1"
    reason: str = ""


def walk_mutable_levels(
    levels: list[list[float]],
    desired_contracts: float,
    *,
    is_buy: bool,
    limit_price: float | None = None,
    mutate: bool = True,
) -> tuple[list[tuple[float, float]], float, float]:
    """Walk book levels sequentially and mutate remaining depth so concurrent orders cannot double-consume."""
    if desired_contracts <= 0 or not levels:
        return [], 0.0, 0.0

    fills: list[tuple[float, float]] = []
    remaining = desired_contracts
    notional = 0.0
    filled = 0.0
    lim_ticks = _to_ticks(limit_price) if limit_price is not None else None

    for lvl in levels:
        price, avail = lvl[0], lvl[1]
        if avail <= 1e-9:
            continue
        p_ticks = _to_ticks(price)
        if lim_ticks is not None:
            if is_buy and p_ticks > lim_ticks:
                break
            if not is_buy and p_ticks < lim_ticks:
                break
        take = min(remaining, avail)
        if take <= 1e-9:
            break
        fills.append((price, take))
        notional += price * take
        filled += take
        remaining -= take
        if mutate:
            lvl[1] = max(0.0, avail - take)
        if remaining <= 1e-9:
            break

    vwap = (notional / filled) if filled > 0 else 0.0
    return fills, filled, vwap


class PaperExchangeSimulator:
    """Deterministic paper exchange used identically in live trading and historical replay."""

    def __init__(
        self,
        ledger: PaperLedger,
        latency_seconds: float | None = None,
        rounding_precision: Decimal = CENT,
    ) -> None:
        self.ledger = ledger
        self.latency_seconds = (
            float(latency_seconds) if latency_seconds is not None else settings.sim_latency_seconds
        )
        self.rounding_precision = rounding_precision
        self.pending_orders: list[PendingOrder] = []
        self.resting_orders: dict[str, RestingOrder] = {}
        self._order_seq: int = 0

    def _next_order_id(self) -> str:
        self._order_seq += 1
        return f"ql_{self._order_seq:08d}"

    def submit_order(
        self,
        *,
        decision_ts: datetime,
        ticker: str,
        series_ticker: str,
        side: str,
        action: str,
        order_type: str,
        contracts: float,
        limit_price: float | None = None,
        fee_type: str = "quadratic",
        fee_multiplier: float = 1.0,
        maker_multiplier: float = 0.0,
        model_version: str = "champion_v1",
        reason: str = "",
        decision_book: ParsedOrderbook | None = None,
    ) -> str:
        side = side.lower()
        action = action.lower()
        order_type = order_type.lower()

        max_depth = float("inf")
        if order_type == "taker" and decision_book is not None:
            levels = (
                (decision_book.yes_asks if side == "yes" else decision_book.no_asks)
                if action == "buy"
                else (decision_book.yes_bids if side == "yes" else decision_book.no_bids)
            )
            lim_t = _to_ticks(limit_price) if limit_price is not None else None
            if lim_t is None:
                max_depth = sum(q for _, q in levels)
            elif action == "buy":
                max_depth = sum(q for p, q in levels if _to_ticks(p) <= lim_t)
            else:
                max_depth = sum(q for p, q in levels if _to_ticks(p) >= lim_t)

        oid = self._next_order_id()
        effective_ts = decision_ts + timedelta(seconds=self.latency_seconds)
        self.pending_orders.append(
            PendingOrder(
                order_id=oid,
                decision_ts=decision_ts,
                effective_ts=effective_ts,
                ticker=ticker,
                series_ticker=series_ticker,
                side=side,
                action=action,
                order_type=order_type,
                contracts=float(contracts),
                limit_price=limit_price,
                fee_type=fee_type,
                fee_multiplier=fee_multiplier,
                maker_multiplier=maker_multiplier,
                model_version=model_version,
                reason=reason,
                max_visible_depth_at_decision=max_depth,
            )
        )
        return oid

    def request_cancel(self, order_id: str, request_ts: datetime) -> bool:
        """Cancel a resting order with simulated latency L."""
        ro = self.resting_orders.get(order_id)
        if ro is None or ro.cancel_effective_ts is not None:
            return False
        ro.cancel_effective_ts = request_ts + timedelta(seconds=self.latency_seconds)
        return True

    def cancel_all_for_market(self, ticker: str) -> int:
        cancelled = 0
        for oid, ro in list(self.resting_orders.items()):
            if ro.ticker == ticker:
                self._release_resting_order(oid)
                cancelled += 1
        self.pending_orders = [p for p in self.pending_orders if p.ticker != ticker]
        return cancelled

    def expire_stale_pending_orders(self, now: datetime, max_age_s: float = 20.0) -> int:
        """Drop pending orders stuck past effective_ts + max_age_s so they never freeze cash or block tickers."""
        before = len(self.pending_orders)
        self.pending_orders = [
            po for po in self.pending_orders
            if (now - po.effective_ts).total_seconds() <= max_age_s
        ]
        return before - len(self.pending_orders)

    def reconcile_resting_orders(self, active_tickers: set[str]) -> int:
        """Cancel resting orders for closed/inactive markets and recompute exact ledger.reserved_cash."""
        cancelled = 0
        for oid, ro in list(self.resting_orders.items()):
            if ro.ticker not in active_tickers:
                self._release_resting_order(oid)
                cancelled += 1
        # Recompute exact reserved_cash from live resting orders so cash can never leak across restarts
        self.ledger.reserved_cash = round(
            sum(max(0.0, ro.reserved_cash) for ro in self.resting_orders.values()), 6
        )
        return cancelled

    def _release_resting_order(self, order_id: str) -> None:
        ro = self.resting_orders.pop(order_id, None)
        if ro is not None and ro.reserved_cash > 0:
            self.ledger.reserved_cash = max(0.0, self.ledger.reserved_cash - ro.reserved_cash)

    def _available_unreserved_contracts(self, ticker: str, side: str) -> float:
        held = self.ledger.held_contracts(ticker, side)
        reserved_sell = sum(
            ro.remaining_contracts
            for ro in self.resting_orders.values()
            if ro.ticker == ticker and ro.side == side and ro.action == "sell"
        )
        return max(0.0, held - reserved_sell)

    def on_orderbook_snapshot(self, ob: ParsedOrderbook) -> list[SimFill]:
        """Process adverse sweeps, in-flight cancels, and maturing orders against a mutable copy of `ob`."""
        fills_out: list[SimFill] = []
        now = ob.ts

        # Working mutable copies so multiple taker orders on the same snapshot cannot double-consume depth
        work_yes_bids = [[p, q] for p, q in ob.yes_bids]
        work_no_bids = [[p, q] for p, q in ob.no_bids]
        work_yes_asks = [[p, q] for p, q in ob.yes_asks]
        work_no_asks = [[p, q] for p, q in ob.no_asks]

        # 1. Check resting orders: finalize cancels strictly AFTER checking if a live quote was swept
        for oid, ro in list(self.resting_orders.items()):
            if ro.ticker != ob.ticker:
                continue
            # If cancel already completed strictly before this snapshot, release cleanly
            if ro.cancel_effective_ts is not None and now > ro.cancel_effective_ts:
                self._release_resting_order(oid)
                continue

            # Realism Audit Finding #10: if the opposing book strictly crossed our resting price
            # while the order is still live (including during cancel latency), force adverse fill!
            ro_ticks = _to_ticks(ro.price)
            swept = False
            if ro.action == "buy":
                best_ask = ob.yes_best_ask if ro.side == "yes" else ob.no_best_ask
                if best_ask is not None and _to_ticks(best_ask) < ro_ticks:
                    swept = True
            else:
                best_bid = ob.yes_best_bid if ro.side == "yes" else ob.no_best_bid
                if best_bid is not None and _to_ticks(best_bid) > ro_ticks:
                    swept = True

            if swept:
                fill = self._fill_resting_order(oid, ro, ro.remaining_contracts, now)
                if fill is not None:
                    fills_out.append(fill)
                continue

            if ro.cancel_effective_ts is not None and now >= ro.cancel_effective_ts:
                self._release_resting_order(oid)

        # 2. Process maturing pending orders in strict (effective_ts, order_id) order
        matured = [po for po in self.pending_orders if po.ticker == ob.ticker and po.effective_ts <= now]
        matured.sort(key=lambda p: (p.effective_ts, p.order_id))
        still_pending = [po for po in self.pending_orders if not (po.ticker == ob.ticker and po.effective_ts <= now)]

        for po in matured:
            if po.order_type == "taker":
                if po.action == "buy":
                    levels = work_yes_asks if po.side == "yes" else work_no_asks
                else:
                    levels = work_yes_bids if po.side == "yes" else work_no_bids
                fill = self._execute_taker(po, ob.ts, levels)
                if fill is not None:
                    fills_out.append(fill)
            elif po.order_type == "maker":
                self._place_resting(po, ob, work_yes_bids, work_no_bids)

        self.pending_orders = still_pending
        return fills_out

    def _execute_taker(
        self,
        po: PendingOrder,
        fill_ts: datetime,
        mutable_levels: list[list[float]],
    ) -> SimFill | None:
        desired = min(po.contracts, po.max_visible_depth_at_decision)

        if po.action == "sell":
            desired = min(desired, self._available_unreserved_contracts(po.ticker, po.side))
            if desired <= 1e-6:
                return None
            level_fills, filled_qty, vwap = walk_mutable_levels(
                mutable_levels, desired, is_buy=False, limit_price=po.limit_price, mutate=True
            )
            if filled_qty <= 1e-6:
                return None
            fee = calculate_multi_level_taker_fee(
                level_fills,
                fee_multiplier=po.fee_multiplier,
                fee_type=po.fee_type,
                rounding_precision=self.rounding_precision,
            )
            if self.ledger.available_cash + filled_qty * vwap - fee < 0:
                return None
            pnl = self.ledger.record_sell(po.ticker, po.series_ticker, po.side, filled_qty, vwap, fee)
            return SimFill(
                order_id=po.order_id,
                ts=fill_ts,
                decision_ts=po.decision_ts,
                ticker=po.ticker,
                series_ticker=po.series_ticker,
                side=po.side,
                action="sell",
                execution_type="taker",
                contracts=filled_qty,
                price=vwap,
                fee=fee,
                realized_pnl=pnl,
                estimated=False,
                model_version=po.model_version,
                reason=po.reason,
            )

        # Taker BUY: enforce Kalshi integer-contract clearing (>= 1) and preview collateral first
        avail_cash = self.ledger.available_cash
        if avail_cash <= 0.01:
            return None

        desired_int = float(int(desired + 1e-9))
        if desired_int < 1.0:
            return None

        preview_fills, preview_qty, preview_vwap = walk_mutable_levels(
            mutable_levels, desired_int, is_buy=True, limit_price=po.limit_price, mutate=False
        )
        preview_qty_int = float(int(preview_qty + 1e-9))
        if preview_qty_int < 1.0:
            return None
        if preview_qty_int < preview_qty - 1e-6:
            preview_fills, preview_qty, preview_vwap = walk_mutable_levels(
                mutable_levels, preview_qty_int, is_buy=True, limit_price=po.limit_price, mutate=False
            )
            if preview_qty < 1.0 - 1e-6:
                return None

        fee = calculate_multi_level_taker_fee(
            preview_fills,
            fee_multiplier=po.fee_multiplier,
            fee_type=po.fee_type,
            rounding_precision=self.rounding_precision,
        )
        # Realism Audit Finding #9: reject if order exceeds available collateral rather than silently resizing
        if preview_qty * preview_vwap + fee > avail_cash + 1e-9:
            return None

        level_fills, filled_qty, vwap = walk_mutable_levels(
            mutable_levels, preview_qty, is_buy=True, limit_price=po.limit_price, mutate=True
        )
        self.ledger.record_buy(po.ticker, po.series_ticker, po.side, filled_qty, vwap, fee)
        return SimFill(
            order_id=po.order_id,
            ts=fill_ts,
            decision_ts=po.decision_ts,
            ticker=po.ticker,
            series_ticker=po.series_ticker,
            side=po.side,
            action="buy",
            execution_type="taker",
            contracts=filled_qty,
            price=vwap,
            fee=fee,
            realized_pnl=0.0,
            estimated=False,
            model_version=po.model_version,
            reason=po.reason,
        )

    def _place_resting(
        self,
        po: PendingOrder,
        ob: ParsedOrderbook,
        work_yes_bids: list[list[float]],
        work_no_bids: list[list[float]],
    ) -> None:
        if po.limit_price is None or not (0.001 <= po.limit_price <= 0.999):
            return
        p_ticks = _to_ticks(po.limit_price)
        price = _from_ticks(p_ticks)

        if po.action == "buy":
            best_ask = ob.yes_best_ask if po.side == "yes" else ob.no_best_ask
            if best_ask is not None and p_ticks >= _to_ticks(best_ask):
                return  # post_only reject: never simulate a crossing order as $0 maker
            max_fee = calculate_fee(
                po.contracts,
                price,
                is_maker=True,
                fee_type=po.fee_type,
                maker_multiplier=po.maker_multiplier,
                rounding_precision=self.rounding_precision,
            )
            needed = po.contracts * price + max_fee
            if needed > self.ledger.available_cash + 1e-9:
                return

            same_bids = work_yes_bids if po.side == "yes" else work_no_bids
            queue_ahead = sum(q for p, q in same_bids if _to_ticks(p) == p_ticks)
            self.ledger.reserved_cash += needed
            self.resting_orders[po.order_id] = RestingOrder(
                order_id=po.order_id,
                decision_ts=po.decision_ts,
                placed_ts=ob.ts,
                ticker=po.ticker,
                series_ticker=po.series_ticker,
                side=po.side,
                action="buy",
                price=price,
                remaining_contracts=po.contracts,
                queue_ahead=queue_ahead,
                reserved_cash=needed,
                fee_type=po.fee_type,
                maker_multiplier=po.maker_multiplier,
                model_version=po.model_version,
                reason=po.reason,
            )
        else:
            best_bid = ob.yes_best_bid if po.side == "yes" else ob.no_best_bid
            if best_bid is not None and p_ticks <= _to_ticks(best_bid):
                return
            avail_c = self._available_unreserved_contracts(po.ticker, po.side)
            qty = min(po.contracts, avail_c)
            if qty <= 0.01:
                return
            # Exact integer-tick complement (10000 - p_ticks) eliminates float 1.0 - 0.57 bug!
            opp_ticks = 10000 - p_ticks
            opp_bids = work_no_bids if po.side == "yes" else work_yes_bids
            queue_ahead = sum(q for p, q in opp_bids if _to_ticks(p) == opp_ticks)
            self.resting_orders[po.order_id] = RestingOrder(
                order_id=po.order_id,
                decision_ts=po.decision_ts,
                placed_ts=ob.ts,
                ticker=po.ticker,
                series_ticker=po.series_ticker,
                side=po.side,
                action="sell",
                price=price,
                remaining_contracts=qty,
                queue_ahead=queue_ahead,
                reserved_cash=0.0,
                fee_type=po.fee_type,
                maker_multiplier=po.maker_multiplier,
                model_version=po.model_version,
                reason=po.reason,
            )

    def _fill_resting_order(
        self,
        oid: str,
        ro: RestingOrder,
        fill_qty: float,
        fill_ts: datetime,
    ) -> SimFill | None:
        fill_qty = min(ro.remaining_contracts, fill_qty)
        if ro.action == "buy":
            # Enforce Kalshi integer-contract clearing on maker buys (no 0.43 or 0.01 dust fills)
            fill_qty = float(int(fill_qty + 1e-9))
            if fill_qty < 1.0:
                return None
        elif fill_qty <= 1e-6:
            return None

        fee = calculate_fee(
            fill_qty,
            ro.price,
            is_maker=True,
            fee_type=ro.fee_type,
            maker_multiplier=ro.maker_multiplier,
            rounding_precision=self.rounding_precision,
        )
        pnl = 0.0
        if ro.action == "buy":
            prop_res = ro.reserved_cash * (fill_qty / ro.remaining_contracts)
            self.ledger.reserved_cash = max(0.0, self.ledger.reserved_cash - prop_res)
            ro.reserved_cash = max(0.0, ro.reserved_cash - prop_res)
            if fill_qty * ro.price + fee > self.ledger.available_cash + 1e-9:
                return None
            self.ledger.record_buy(ro.ticker, ro.series_ticker, ro.side, fill_qty, ro.price, fee)
        else:
            held = self.ledger.held_contracts(ro.ticker, ro.side)
            fill_qty = min(fill_qty, held)
            if fill_qty <= 1e-6:
                self._release_resting_order(oid)
                return None
            pnl = self.ledger.record_sell(ro.ticker, ro.series_ticker, ro.side, fill_qty, ro.price, fee)

        ro.remaining_contracts -= fill_qty
        if ro.remaining_contracts <= 1e-6:
            self._release_resting_order(oid)

        return SimFill(
            order_id=oid,
            ts=fill_ts,
            decision_ts=ro.decision_ts,
            ticker=ro.ticker,
            series_ticker=ro.series_ticker,
            side=ro.side,
            action=ro.action,
            execution_type="maker",
            contracts=fill_qty,
            price=ro.price,
            fee=fee,
            realized_pnl=pnl,
            estimated=False,
            model_version=ro.model_version,
            reason=ro.reason,
        )

    def on_public_trade(self, trade: dict[str, Any]) -> list[SimFill]:
        """Advance resting maker order queues with strict volume conservation and aggressor-side filter."""
        fills_out: list[SimFill] = []
        ticker = trade["ticker"]
        tr_ts: datetime = trade["ts"]
        remaining_tr_qty = float(trade["count"])
        tr_yes_ticks = _to_ticks(float(trade["yes_price"]))
        tr_no_ticks = _to_ticks(float(trade["no_price"]))
        taker_side = str(trade.get("taker_side", "")).lower()

        # Sort resting orders on this ticker by strict price-time priority
        candidates = [
            (oid, ro)
            for oid, ro in list(self.resting_orders.items())
            if ro.ticker == ticker and tr_ts >= ro.placed_ts
        ]
        candidates.sort(
            key=lambda item: (
                -item[1].price if item[1].action == "buy" else item[1].price,
                item[1].placed_ts,
                item[0],
            )
        )

        for oid, ro in candidates:
            if remaining_tr_qty <= 1e-9:
                break
            # Tie-break favors adverse fill (tr_ts > cancel_effective_ts)
            if ro.cancel_effective_ts is not None and tr_ts > ro.cancel_effective_ts:
                self._release_resting_order(oid)
                continue

            ro_ticks = _to_ticks(ro.price)
            trade_ticks = tr_yes_ticks if ro.side == "yes" else tr_no_ticks

            if ro.action == "buy":
                if trade_ticks > ro_ticks:
                    continue
                traded_through = trade_ticks < ro_ticks
                # At exact price, require aggressor hitting our bid (NO taker hits YES bid; YES taker hits NO bid)
                required_aggressor = "no" if ro.side == "yes" else "yes"
                if not traded_through and taker_side and taker_side != required_aggressor:
                    continue
            else:
                if trade_ticks < ro_ticks:
                    continue
                traded_through = trade_ticks > ro_ticks
                # At exact price, require aggressor lifting our offer (YES taker lifts YES ask; NO taker lifts NO ask)
                required_aggressor = "yes" if ro.side == "yes" else "no"
                if not traded_through and taker_side and taker_side != required_aggressor:
                    continue

            if traded_through:
                ro.queue_ahead = 0.0
                avail_for_us = remaining_tr_qty
            else:
                if remaining_tr_qty <= ro.queue_ahead:
                    ro.queue_ahead -= remaining_tr_qty
                    remaining_tr_qty = 0.0
                    break
                remaining_tr_qty -= ro.queue_ahead
                ro.queue_ahead = 0.0
                avail_for_us = remaining_tr_qty

            fill_qty = min(ro.remaining_contracts, avail_for_us)
            if fill_qty <= 1e-6:
                continue

            fill = self._fill_resting_order(oid, ro, fill_qty, tr_ts)
            if fill is not None:
                remaining_tr_qty = max(0.0, remaining_tr_qty - fill.contracts)
                fills_out.append(fill)

        return fills_out

    def execute_estimated_combo(
        self,
        *,
        decision_ts: datetime,
        legs: list[dict[str, str]],
        contracts: float,
        entry_price: float,
        markup_v: float,
        model_version: str = "champion_v1",
        reason: str = "",
    ) -> tuple[ComboPosition, SimFill] | None:
        """Execute an estimated combo trade in isolated shadow accounting (always estimated=True)."""
        if contracts <= 0 or not (0.01 <= entry_price <= 0.99):
            return None
        cost = contracts * entry_price
        if cost > self.ledger.available_cash_with_combos + 1e-9:
            return None

        cid = f"combo_{self._next_order_id()}"
        combo = ComboPosition(
            combo_id=cid,
            legs=legs,
            contracts=contracts,
            entry_price=entry_price,
            markup_v=markup_v,
            current_exit_value=entry_price * (1.0 - markup_v) / max(1.0 + markup_v, 1e-6),
            estimated=True,
        )
        self.ledger.record_combo_buy(combo)
        fill = SimFill(
            order_id=cid,
            ts=decision_ts + timedelta(seconds=self.latency_seconds),
            decision_ts=decision_ts,
            ticker="+".join(f"{l['ticker']}:{l['side']}" for l in legs),
            series_ticker="COMBO",
            side="yes",
            action="buy",
            execution_type="combo",
            contracts=contracts,
            price=entry_price,
            fee=0.0,
            realized_pnl=0.0,
            estimated=True,
            model_version=model_version,
            reason=reason,
        )
        return combo, fill

    def to_dict(self) -> dict[str, Any]:
        return {
            "latency_seconds": self.latency_seconds,
            "order_seq": self._order_seq,
            "resting_orders": [ro.to_dict() for ro in self.resting_orders.values()],
        }

    def load_state(self, d: dict[str, Any]) -> None:
        self._order_seq = int(d.get("order_seq", 0))
        self.resting_orders = {}
        for item in d.get("resting_orders", []):
            ro = RestingOrder.from_dict(item)
            self.resting_orders[ro.order_id] = ro
