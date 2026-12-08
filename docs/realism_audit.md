# QUARTERLINE Adversarial Realism Audit & Sign-Off

*Independent adversarial audit conducted by a separate subagent (`Adversarial Realism Auditor`) against `quarterline/sim/fees.py`, `quarterline/sim/ledger.py`, `quarterline/sim/simulator.py`, and `quarterline/replay/replayer.py`, followed by remediation and regression test verification on 2026-12-08.*

## 1. Audit Findings & Remediation Status

| # | Failure Mode | Initial Audit | Remediation Applied | Post-Fix Status |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Lookahead bias** | **FINDING**: Replay passed single-market `contexts=[ctx]` and settled at `close_time` instead of official publication timestamp. | Added timestamped `SettlementEvent` (`settled_at` or conservative `close_time + 30s` lag) and full multi-market fresh `contexts` in `replayer.py`. | **PASS** |
| 2 | **Unavailable prices / depth** | **FINDING**: Same-snapshot taker orders reused unmutated `ob`; insufficient cash silently downsized orders. | `on_orderbook_snapshot` now mutates working copies of bid/ask ladders per maturing order in `(effective_ts, order_id)` order; insufficient `available_cash` rejects orders cleanly. | **PASS** |
| 3 | **Fee formula & rounding** | **PASS (with note)**: Exact `Decimal` `ROUND_CEILING` to `$0.01` matches all 21 rows of Kalshi's July 7, 2026 published fee table (`tests/test_fees.py`). | Series `fee_type` and `fee_multiplier` loaded dynamically from `GET /series/{ticker}`. | **PASS** |
| 4 | **Marking at mid vs bid** | **FINDING**: Top-of-book bid marking ignored deeper bid slippage for larger positions. | `PaperLedger.mark_open_positions_at_bid` now walks the full bid ladder level-by-level (valuing any unfillable remainder at `$0.00`). | **PASS** |
| 5 | **Early settlement** | **FINDING**: Replay settled immediately at `close_time` rather than official publication time. | Replay enforces explicit `SettlementEvent` strictly at `max(settled_at, close_time)` (or `close_time + 30s` fallback); live bot settles ONLY after Kalshi API publishes `result in ('yes', 'no')`. | **PASS** |
| 6 | **Maker queue-skipping / $0 cross** | **FINDING**: `on_public_trade` lacked `remaining_tr_qty` conservation, lacked `taker_side` aggressor filter, and used IEEE-754 float `1.0 - price` for maker SELL queue lookup. | Implemented strict price-time priority with `remaining_tr_qty` conservation, `taker_side` aggressor filtering, `post_only` crossing rejection, and exact integer ten-thousandth tick arithmetic (`_to_ticks`, `10000 - p_ticks`). | **PASS** |
| 7 | **Zero latency / stale snapshots** | **PASS (for singles)**: `L = 1.5s` applied to all taker/maker orders based on live freshness audit (35.2ms RTT + 1s poll + margin). | Enforced `<= 10s` freshness gate on replay contexts; combo fills remain flagged `estimated=True` with `t + L` timestamp. | **PASS** |
| 8 | **Impossible quote cancels** | **FINDING**: Book sweeps during `[request_ts, cancel_effective_ts)` without a trade print allowed free cancels; tie-break favored cancel. | `on_orderbook_snapshot` now forces adverse fills when opposing top-of-book strictly crosses a live resting price (including during cancel latency), and tie-breaks favor adverse fills (`tr_ts > cancel_effective_ts`). | **PASS** |
| 9 | **Combo leakage into singles P&L** | **FINDING**: Combos shared `self.cash` with single-market trades. | Isolated all combo outlays and payouts into `combo_cash_delta`; `cash`, `available_cash`, `realized_pnl_singles`, and `total_equity_singles` are bit-for-bit invariant to combos. | **PASS** |

## 2. Verification Evidence & Sign-Off
- `tests/test_fees.py`: 24/24 tests pass (exact match on all 21 published Kalshi fee table rows, maker $0 fee, centicent rounding, multi-level accumulator).
- `tests/test_simulator.py`: Verified taker latency `t + L`, walked book, same-snapshot depth mutation, trade volume conservation, `taker_side` aggressor filter, cancel-latency adverse fill, integer-tick `1.0 - 0.57` complement queue lookup, depth-walked bid marking, and strict combo cash isolation.
- `tests/test_replay.py`: Verified deterministic replay reproduces bit-for-bit identical fills and equity across repeated runs using the exact live `QuarterlineBrain.decide()` function.

**Final Audit Sign-Off:** **APPROVED** for paper-trading deployment on Northflank Sandbox.
