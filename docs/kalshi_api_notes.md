# Kalshi API, Fee Schedule, Freshness & Market Data Notes

*Verified live on 2026-12-08 UTC against `https://docs.kalshi.com`, Kalshi's July 7, 2026 Fee Schedule PDF, CF Benchmarks RTI Methodology v17.0, and live unauthenticated HTTP probes from this machine.*

## 1. Kalshi Public REST API v2 (No Authentication)

- **Recommended Base URL:** `https://external-api.kalshi.com/trade-api/v2` (measured `62.3 ms` RTT on `/exchange/status`)
- **Legacy Fallback Base URL:** `https://api.elections.kalshi.com/trade-api/v2` (measured `211.2 ms` RTT)
- **Authentication:** All market data endpoints used by QUARTERLINE—including `GET /markets/{ticker}/orderbook`—return `200 OK` without any API key or signed headers. No Kalshi API key is used anywhere in this repository.
- **Endpoints verified:**
  - `GET /series`, `GET /series/{series_ticker}` — returns `fee_type`, `fee_multiplier`, `frequency`, `settlement_sources`.
  - `GET /events` — supports `status`, `series_ticker`, `with_nested_markets`, `limit`, `cursor`.
  - `GET /markets` — supports `status=open`, `series_ticker`, `limit` (up to 1000), `cursor`.
  - `GET /markets/{ticker}` — returns single market object with `floor_strike`, `strike_type`, `open_time`, `close_time`, `rules_primary`, `rules_secondary`, `result`, `expiration_value`, `price_ranges`, and `*_dollars` / `*_fp` fields.
  - `GET /markets/{ticker}/orderbook` — returns `orderbook_fp: { "yes_dollars": [[price_str, qty_str], ...], "no_dollars": [[price_str, qty_str], ...] }`. Bids only on both sides, sorted ascending (best bid is `[-1]`). Implied asks: `YES_ask = 1.00 - NO_bid`, `NO_ask = 1.00 - YES_bid`.
  - `GET /markets/trades` — returns `trades[]` with `trade_id`, `ticker`, `count_fp`, `yes_price_dollars`, `no_price_dollars`, `taker_side`, `taker_book_side`, `taker_outcome_side`, `created_time`.
  - `GET /series/{series_ticker}/markets/{ticker}/candlesticks` — `start_ts`, `end_ts` (Unix seconds), `period_interval` (`1`, `60`, `1440`).
- **Live Fixed-Point Schema Notes:**
  - Kalshi migrated to fixed-point dollar strings (`*_dollars`, 4 decimal places, supporting sub-cent `$0.0010` ticks near edges) and fractional contract counts (`*_fp`, 2 decimal places).
  - Integer-cent fields (`yes_bid`, `yes_ask`) are no longer returned on live 15-minute crypto markets; QUARTERLINE parses `*_dollars` and `*_fp` as `Decimal` / `float` with legacy fallback only if needed.
- **Rate Limits:**
  - Documented Basic tier Read budget is 200 tokens/s (`20 req/s` at 10 tokens/req); unauthenticated IP-based limits apply separately. `429 Too Many Requests` omits `Retry-After`, so QUARTERLINE uses exponential backoff with jitter and adaptive polling (`5s` early, `1s` in final 2 minutes).

## 2. Discovered 15-Minute Series (Live Scan)

All four active 15-minute crypto series were discovered dynamically (`close_time - open_time == 900s`):

| Series | Underlying | Settlement Index | Precision | `fee_type` | `fee_multiplier` | Tie Rule |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `KXBTC15M` | BTC | CF Benchmarks `BRTI` | 2 decimals | `quadratic` | `1` | `greater_or_equal` (tie → YES) |
| `KXETH15M` | ETH | CF Benchmarks `ETHUSDRTI` | 2 decimals | `quadratic` | `1` | `greater_or_equal` (tie → YES) |
| `KXSOL15M` | SOL | CF Benchmarks `SOLUSDRTI` | 4 decimals | `quadratic` | `1` | `greater_or_equal` (tie → YES) |
| `KXXRP15M` | XRP | CF Benchmarks `XRPUSDRTI` | 4 decimals | `quadratic` | `1` | `greater_or_equal` (tie → YES) |

## 3. Freshness Audit (Live Measurement)

Measured over 15 consecutive 1-second polls of `KXBTC15M-26DEC080200-00` (`GET /orderbook`, `GET /markets/{ticker}`, `GET /markets/trades`):
- **CloudFront cache header:** `x-cache: Miss from cloudfront`
- **Orderbook changes observed in 15s:** `14 / 15` polls returned fresh book mutations
- **Combined poll RTT:** median `35.2 ms`, p95 `53.6 ms`
- **Latest trade age at poll time:** min `0.01 s`, median `0.07 s`
- **Simulator latency parameter `L`:** Set default `L = 1.5 s` (poll interval `1.0 s` + network/processing `0.1 s` + pessimistic `0.4 s` safety margin) so fills and cancels always execute against the first snapshot at or after `t + L`.

## 4. Official Kalshi Fee Schedule (Effective July 7, 2026)

- **Taker fee:** `round_up(M_taker * 0.07 * C * P * (1 - P))` with `M_taker = 1` for `quadratic` (`fee_multiplier = 1`).
- **Maker fee:** `round_up(M_maker * 0.0175 * C * P * (1 - P))` with `M_maker = 0` (`$0.00`) for `KXBTC15M`, `KXETH15M`, `KXSOL15M`, `KXXRP15M` (verified not in Non-Standard Fees overrides; series metadata checked dynamically).
- **Rounding rule:** Per-order `ceil` to whole cent (`$0.01`) matching Kalshi's published General Trading Fees Table (conservative for paper simulation; direct-member centicent `$0.0001` rounding also supported via config). Unit-tested against all 21 published price points in `tests/test_fees.py`.
- **Settlement & Cancel fees:** `$0.00`.

## 5. CF Benchmarks Real-Time Index (RTI) Proxy & Venue Reachability

Per CF Benchmarks RTI Methodology v17.0 (Sept 21, 2026) and Constituent Exchanges v13.7 (Aug 24, 2026):
- **Constituent exchanges:** Coinbase, Kraken, Bitstamp, Gemini, Bullish, Crypto.com, LMAX Digital (itBit suspended Jul 27, 2026).
- **Proxy implementation:** Streams live L2 orderbooks (never last trade) from all reachable public unauthenticated constituent exchanges (**Coinbase**, **Kraken**, **Bitstamp**, **Gemini**), applies:
  1. 10-second staleness filter per venue,
  2. 5% (BTC/ETH/SOL) or 10% (XRP) median-deviation outlier filter,
  3. Dynamic order size cap `C_T = trimmed_mean_1% + 5 * winsorized_std_1%` on top levels within ±5% of best bid/ask,
  4. Consolidated book uncrossing,
  5. Price-volume curve `midPV(v)` and spread-volume curve `midSV(v)` capped at `D = 0.5%` (BTC) / `1.0%` (ETH/SOL/XRP),
  6. Exponential decay weighting (`lambda = 1 / (0.3 * v_T)`).
- **Proxy gap vs official RTI:** Bullish, Crypto.com, and LMAX Digital are omitted where public unauthenticated L2 feeds are unavailable or restricted; residual difference is tracked online via per-coin basis bias `b` and basis variance `τ²` updated after every official settlement.

### Live Venue Reachability Audit (2026-12-08 UTC)

| Venue | Role | Reachable Locally | HTTP Status | RTT |
| :--- | :--- | :--- | :--- | :--- |
| Coinbase Exchange | Spot L2 (RTI) | Yes | 200 | 172.4 ms |
| Kraken | Spot L2 (RTI) | Yes | 200 | 159.6 ms |
| Bitstamp | Spot L2 (RTI) | Yes | 200 | 404.1 ms |
| Gemini | Spot L2 (RTI) | Yes | 200 | 225.9 ms |
| Hyperliquid | Perp Lead-Lag | Yes | 200 | 179.1 ms |
| OKX | Perp Lead-Lag | Yes | 200 | 199.5 ms |
| Kraken Futures | Perp Lead-Lag | Yes | 200 | 214.7 ms |
| Binance Futures | Perp Lead-Lag | No (US geo-block) | 451 | 153.5 ms |
| Bybit | Perp Lead-Lag | No (US geo-block) | 403 | 144.7 ms |

QUARTERLINE automatically prioritizes reachable perp venues (Hyperliquid → OKX → Kraken Futures → Binance/Bybit if deployed in a non-restricted Northflank region).
