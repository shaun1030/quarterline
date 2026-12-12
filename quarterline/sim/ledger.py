"""Bid-marked paper trading ledger with strict singles vs. isolated estimated-combos accounting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from quarterline.data.kalshi_client import ParsedOrderbook


@dataclass
class Position:
    ticker: str
    series_ticker: str
    side: str  # "yes" or "no"
    contracts: float = 0.0
    avg_entry: float = 0.0
    fees_paid: float = 0.0
    last_known_bid: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "series_ticker": self.series_ticker,
            "side": self.side,
            "contracts": self.contracts,
            "avg_entry": self.avg_entry,
            "fees_paid": self.fees_paid,
            "last_known_bid": self.last_known_bid,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Position:
        lkb = d.get("last_known_bid")
        return cls(
            ticker=str(d["ticker"]),
            series_ticker=str(d["series_ticker"]),
            side=str(d["side"]),
            contracts=float(d["contracts"]),
            avg_entry=float(d["avg_entry"]),
            fees_paid=float(d.get("fees_paid", 0.0)),
            last_known_bid=float(lkb) if lkb is not None else None,
        )


@dataclass
class ComboPosition:
    combo_id: str
    legs: list[dict[str, str]]
    contracts: float
    entry_price: float
    markup_v: float
    current_exit_value: float = 0.0
    estimated: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "combo_id": self.combo_id,
            "legs": self.legs,
            "contracts": self.contracts,
            "entry_price": self.entry_price,
            "markup_v": self.markup_v,
            "current_exit_value": self.current_exit_value,
            "estimated": True,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ComboPosition:
        return cls(
            combo_id=str(d["combo_id"]),
            legs=list(d["legs"]),
            contracts=float(d["contracts"]),
            entry_price=float(d["entry_price"]),
            markup_v=float(d.get("markup_v", 0.10)),
            current_exit_value=float(d.get("current_exit_value", 0.0)),
            estimated=True,
        )


class PaperLedger:
    """Paper portfolio ledger: cash >= 0, bid-marked open value, combos strictly cash-isolated.

    Per Realism Audit Finding #4: estimated combos NEVER alter single-market `cash` or `available_cash`.
    Combo cash outlays and combo payouts are tracked in `combo_cash_delta` so single-market sizing
    and P&L are 100% invariant to whether estimated combos are enabled.
    """

    def __init__(self, starting_bankroll: float = 500.0) -> None:
        self.starting_bankroll: float = float(starting_bankroll)
        self.cash: float = float(starting_bankroll)
        self.reserved_cash: float = 0.0
        self.positions: dict[tuple[str, str], Position] = {}

        # Isolated estimated-combo shadow tracking
        self.combos: dict[str, ComboPosition] = {}
        self.combo_cash_delta: float = 0.0  # net cash delta from estimated combos only

        self.realized_pnl_singles: float = 0.0
        self.realized_pnl_combos: float = 0.0
        self.fees_paid_singles: float = 0.0
        self.fees_paid_combos: float = 0.0
        self.realized_pnl_by_series: dict[str, float] = {}
        self.fees_by_series: dict[str, float] = {}
        self.wins: int = 0
        self.losses: int = 0
        self.applied_deposits: list[str] = []

    def apply_deposit_once(self, deposit_id: str, amount: float) -> bool:
        """Idempotently credit a one-time capital deposit (never double-credits on restart)."""
        if deposit_id in self.applied_deposits or amount <= 0:
            return False
        self.cash += float(amount)
        self.starting_bankroll += float(amount)
        self.applied_deposits.append(deposit_id)
        return True

    @property
    def available_cash(self) -> float:
        return max(0.0, self.cash - self.reserved_cash)

    @property
    def available_cash_with_combos(self) -> float:
        return max(0.0, self.cash + self.combo_cash_delta - self.reserved_cash)

    def get_position(self, ticker: str, side: str) -> Position | None:
        return self.positions.get((ticker, side.lower()))

    def held_contracts(self, ticker: str, side: str) -> float:
        pos = self.positions.get((ticker, side.lower()))
        return pos.contracts if pos else 0.0

    def record_buy(
        self,
        ticker: str,
        series_ticker: str,
        side: str,
        contracts: float,
        price: float,
        fee: float,
    ) -> None:
        side = side.lower()
        cost = contracts * price + fee
        if cost > self.available_cash + 1e-9:
            raise ValueError(f"Insufficient available cash: need {cost:.4f}, have {self.available_cash:.4f}")
        self.cash = max(0.0, self.cash - cost)
        self.fees_paid_singles += fee
        self.fees_by_series[series_ticker] = self.fees_by_series.get(series_ticker, 0.0) + fee

        # Kalshi clearinghouse netting: buying YES while holding NO (or vice versa) on the same
        # ticker immediately nets matched pairs at $1.00 payout, eliminating simultaneous YES+NO dust.
        opp_side = "no" if side == "yes" else "yes"
        opp_key = (ticker, opp_side)
        opp_pos = self.positions.get(opp_key)
        rem_contracts = contracts
        rem_fee = fee
        if opp_pos is not None and opp_pos.contracts > 1e-9:
            matched = min(rem_contracts, opp_pos.contracts)
            prop_new_fee = fee * (matched / contracts) if contracts > 0 else 0.0
            prop_opp_fee = opp_pos.fees_paid * (matched / opp_pos.contracts) if opp_pos.contracts > 0 else 0.0
            payout = matched * 1.0
            pnl = payout - matched * (price + opp_pos.avg_entry) - prop_new_fee - prop_opp_fee
            self.cash += payout
            self.realized_pnl_singles += pnl
            self.realized_pnl_by_series[series_ticker] = (
                self.realized_pnl_by_series.get(series_ticker, 0.0) + pnl
            )
            if pnl >= 0:
                self.wins += 1
            else:
                self.losses += 1
            opp_pos.contracts -= matched
            opp_pos.fees_paid = max(0.0, opp_pos.fees_paid - prop_opp_fee)
            if opp_pos.contracts <= 1e-9:
                self.positions.pop(opp_key, None)
            rem_contracts -= matched
            rem_fee = max(0.0, fee - prop_new_fee)

        if rem_contracts <= 1e-9:
            return

        key = (ticker, side)
        pos = self.positions.get(key)
        if pos is None:
            self.positions[key] = Position(
                ticker=ticker,
                series_ticker=series_ticker,
                side=side,
                contracts=rem_contracts,
                avg_entry=price,
                fees_paid=rem_fee,
            )
        else:
            total_c = pos.contracts + rem_contracts
            pos.avg_entry = ((pos.avg_entry * pos.contracts) + (price * rem_contracts)) / total_c
            pos.contracts = total_c
            pos.fees_paid += rem_fee

    def record_sell(
        self,
        ticker: str,
        series_ticker: str,
        side: str,
        contracts: float,
        price: float,
        fee: float,
    ) -> float:
        side = side.lower()
        key = (ticker, side)
        pos = self.positions.get(key)
        if pos is None or contracts > pos.contracts + 1e-9:
            raise ValueError(f"Cannot sell {contracts} {side} of {ticker}: not held")

        sell_qty = min(contracts, pos.contracts)
        proceeds = sell_qty * price - fee
        if self.available_cash + proceeds < 0:
            raise ValueError("Sell fee exceeds available cash + proceeds")
        self.cash += proceeds
        self.fees_paid_singles += fee
        self.fees_by_series[series_ticker] = self.fees_by_series.get(series_ticker, 0.0) + fee

        prop_entry_fee = pos.fees_paid * (sell_qty / pos.contracts) if pos.contracts > 0 else 0.0
        pnl = (price - pos.avg_entry) * sell_qty - fee - prop_entry_fee
        self.realized_pnl_singles += pnl
        self.realized_pnl_by_series[series_ticker] = self.realized_pnl_by_series.get(series_ticker, 0.0) + pnl
        if pnl >= 0:
            self.wins += 1
        else:
            self.losses += 1

        pos.contracts -= sell_qty
        pos.fees_paid = max(0.0, pos.fees_paid - prop_entry_fee)
        if pos.contracts <= 1e-9:
            self.positions.pop(key, None)
        return pnl

    def settle_market(self, ticker: str, official_result: str) -> tuple[float, float]:
        res = official_result.lower()
        if res not in ("yes", "no"):
            raise ValueError(f"Invalid official result: {official_result}")

        total_payout = 0.0
        total_pnl = 0.0
        for side in ("yes", "no"):
            key = (ticker, side)
            pos = self.positions.pop(key, None)
            if pos is None or pos.contracts <= 1e-9:
                continue
            payout = pos.contracts * (1.0 if side == res else 0.0)
            cost_basis = pos.contracts * pos.avg_entry + pos.fees_paid
            pnl = payout - cost_basis
            self.cash += payout
            self.realized_pnl_singles += pnl
            self.realized_pnl_by_series[pos.series_ticker] = (
                self.realized_pnl_by_series.get(pos.series_ticker, 0.0) + pnl
            )
            if pnl >= 0:
                self.wins += 1
            else:
                self.losses += 1
            total_payout += payout
            total_pnl += pnl

        return total_payout, total_pnl

    def record_combo_buy(self, combo: ComboPosition) -> None:
        """Isolated estimated-combo buy: never mutates single-market `self.cash`."""
        cost = combo.contracts * combo.entry_price
        if cost > self.available_cash_with_combos + 1e-9:
            raise ValueError("Insufficient available cash for combo")
        self.combo_cash_delta -= cost
        self.combos[combo.combo_id] = combo

    def settle_combos(self, settled_results: dict[str, str]) -> list[tuple[str, float, float]]:
        settled_out: list[tuple[str, float, float]] = []
        for cid, combo in list(self.combos.items()):
            leg_outcomes = []
            all_done = True
            for leg in combo.legs:
                res = settled_results.get(leg["ticker"])
                if res is None:
                    all_done = False
                    break
                leg_outcomes.append(res.lower() == leg["side"].lower())
            if not all_done:
                continue
            won = all(leg_outcomes)
            payout = combo.contracts * (1.0 if won else 0.0)
            pnl = payout - combo.contracts * combo.entry_price
            self.combo_cash_delta += payout
            self.realized_pnl_combos += pnl
            self.combos.pop(cid, None)
            settled_out.append((cid, payout, pnl))
        return settled_out

    def mark_open_positions_at_bid(
        self,
        books: dict[str, ParsedOrderbook],
    ) -> tuple[float, float, dict[tuple[str, str], dict[str, float]]]:
        """Mark open single positions strictly by walking the current BID depth (never mid)."""
        total_val = 0.0
        total_upnl = 0.0
        marks: dict[tuple[str, str], dict[str, float]] = {}
        for key, pos in self.positions.items():
            ob = books.get(pos.ticker)
            if ob is None:
                # Market is closed/awaiting settlement or not yet polled: preserve last_known_bid
                # (so a $0.00-bid closed market never snaps back up to phantom avg_entry cost basis).
                eff_bid = pos.last_known_bid if pos.last_known_bid is not None else pos.avg_entry
                val = pos.contracts * eff_bid
            else:
                levels = ob.yes_bids if pos.side == "yes" else ob.no_bids
                opp_levels = ob.no_bids if pos.side == "yes" else ob.yes_bids
                if not levels:
                    if opp_levels:
                        # Live orderbook has active opposing bids and $0.00 bid on our side:
                        # mark strictly at $0.00 liquidation value (never phantom cost basis!).
                        eff_bid = 0.0
                        val = 0.0
                        pos.last_known_bid = 0.0
                    else:
                        # Both sides empty (halted/closed book awaiting official settlement)
                        eff_bid = pos.last_known_bid if pos.last_known_bid is not None else pos.avg_entry
                        val = pos.contracts * eff_bid
                else:
                    rem = pos.contracts
                    val = 0.0
                    for p, q in levels:
                        take = min(rem, q)
                        if take <= 0:
                            break
                        val += take * p
                        rem -= take
                        if rem <= 1e-9:
                            break
                    eff_bid = (val / pos.contracts) if pos.contracts > 0 else 0.0
                    pos.last_known_bid = eff_bid
            cost_basis = pos.contracts * pos.avg_entry + pos.fees_paid
            upnl = val - cost_basis
            total_val += val
            total_upnl += upnl
            marks[key] = {"bid": eff_bid, "value": val, "unrealized_pnl": upnl}
        return total_val, total_upnl, marks

    def equity_summary(self, books: dict[str, ParsedOrderbook]) -> dict[str, Any]:
        open_val, open_upnl, _ = self.mark_open_positions_at_bid(books)
        combos_val = sum(c.contracts * c.current_exit_value for c in self.combos.values())

        # Singles-only equity is 100% isolated from combos
        total_equity_singles = self.cash + open_val
        total_equity_all = self.cash + self.combo_cash_delta + open_val + combos_val
        total_closed = self.wins + self.losses
        win_rate = (self.wins / total_closed) if total_closed > 0 else 0.0
        return {
            "cash": self.cash,
            "available_cash": self.available_cash,
            "reserved_cash": self.reserved_cash,
            "open_positions_value_bid": open_val,
            "unrealized_pnl_singles": open_upnl,
            "realized_pnl_singles": self.realized_pnl_singles,
            "realized_pnl_combos": self.realized_pnl_combos,
            "realized_pnl_all": self.realized_pnl_singles + self.realized_pnl_combos,
            "fees_paid": self.fees_paid_singles + self.fees_paid_combos,
            "total_equity_singles": total_equity_singles,
            "total_equity_all": total_equity_all,
            "combos_open_value": combos_val,
            "win_rate": win_rate,
            "wins": self.wins,
            "losses": self.losses,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "starting_bankroll": self.starting_bankroll,
            "cash": self.cash,
            "reserved_cash": self.reserved_cash,
            "combo_cash_delta": self.combo_cash_delta,
            "positions": [p.to_dict() for p in self.positions.values()],
            "combos": [c.to_dict() for c in self.combos.values()],
            "realized_pnl_singles": self.realized_pnl_singles,
            "realized_pnl_combos": self.realized_pnl_combos,
            "fees_paid_singles": self.fees_paid_singles,
            "fees_paid_combos": self.fees_paid_combos,
            "realized_pnl_by_series": self.realized_pnl_by_series,
            "fees_by_series": self.fees_by_series,
            "wins": self.wins,
            "losses": self.losses,
            "applied_deposits": list(self.applied_deposits),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PaperLedger:
        led = cls(starting_bankroll=float(d.get("starting_bankroll", 500.0)))
        led.cash = float(d.get("cash", led.starting_bankroll))
        led.reserved_cash = float(d.get("reserved_cash", 0.0))
        led.combo_cash_delta = float(d.get("combo_cash_delta", 0.0))
        for p in d.get("positions", []):
            pos = Position.from_dict(p)
            led.positions[(pos.ticker, pos.side)] = pos
        for c in d.get("combos", []):
            cp = ComboPosition.from_dict(c)
            led.combos[cp.combo_id] = cp
        led.realized_pnl_singles = float(d.get("realized_pnl_singles", 0.0))
        led.realized_pnl_combos = float(d.get("realized_pnl_combos", 0.0))
        led.fees_paid_singles = float(d.get("fees_paid_singles", 0.0))
        led.fees_paid_combos = float(d.get("fees_paid_combos", 0.0))
        led.realized_pnl_by_series = {k: float(v) for k, v in d.get("realized_pnl_by_series", {}).items()}
        led.fees_by_series = {k: float(v) for k, v in d.get("fees_by_series", {}).items()}
        led.wins = int(d.get("wins", 0))
        led.losses = int(d.get("losses", 0))
        led.applied_deposits = [str(x) for x in d.get("applied_deposits", [])]
        return led
