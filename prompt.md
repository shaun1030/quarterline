# QUARTERLINE: Paper Trading Bot for Kalshi 15-Minute Markets

You are building QUARTERLINE, an autonomous paper-money trading bot for every Kalshi market that runs on a 15-minute window (Bitcoin, Ethereum, Solana, XRP and any other 15-minute series that is open). It trades simulated money only. Its single objective is to grow a $500 paper bankroll as fast as possible over the long run, using smart, calculated risk.

Project folder: `~/kalshi-15m-bot` (a new, separate project. Do not touch `~/trading-bot` or `~/sports-betting-bot`).

Before writing code, read this whole prompt, then show me a build plan of no more than 30 lines and wait for me to say "go".

---

## 0. Ground rules (these are not trading limits, they define what "paper" means)

1. **No real orders, ever.** The bot never authenticates to Kalshi and contains no order placement code. It only calls Kalshi's public, unauthenticated market data endpoints. No Kalshi API key goes in this project.
2. **The simulation must be honest.** Every paper fill must be something that could really have happened: buys fill at the ask, sells fill at the bid, size walks the real order book level by level, fees are charged exactly, and cash cannot go below zero. These are the physics of the simulation, not limits on the brain.
3. **No hard-coded trading limits.** No max bet, no min bet, no max position, no daily loss stop, no per-trade cap, no edge threshold constant. Every sizing, entry, exit and hedge decision comes out of the math in Section 3. If the math says bet big, it bets big. If it says sit out, it sits out. Risk control lives inside the objective function, not in `if` statements.
4. **Same code path live and in replay.** The decision function that trades live must be the exact function the backtester calls. No separate "backtest version" of the strategy.

---

## 1. Data layer

### 1.1 Kalshi (public REST, no auth)
- Base URL: `https://external-api.kalshi.com/trade-api/v2`. Confirm against `https://docs.kalshi.com` before building, and write what you verify to `docs/kalshi_api_notes.md`.
- Endpoints to use: `GET /series`, `GET /events`, `GET /markets` (filter by `series_ticker`, `status`), `GET /markets/{ticker}`, `GET /markets/{ticker}/orderbook`, `GET /markets/trades`, candlestick endpoints for history.
- Field names have changed over time (for example `_fp` suffixed fields). Inspect live JSON responses and code to what the API actually returns. Do not trust field names from memory.
- The order book returns **bids only** on both sides. Derive asks: YES ask = $1.00 minus best NO bid, NO ask = $1.00 minus best YES bid. Same for deeper levels.
- **Universe discovery:** every 10 minutes, scan open markets and keep any market whose trading window (open to close) is 15 minutes. Do not hardcode the series list. `KXBTC15M` is the known Bitcoin series. Find the others from the data.
- For each discovered series, read the rules text and the market fields to extract: underlying asset, settlement index, how the target is set, settlement averaging method, tie rule, fee type and fee multiplier. Store per series. If a series cannot be parsed into a model the bot understands, it is still tradable through the microstructure-only model in 3.3, and its uncertainty will be naturally wider.
- **Adaptive polling:** poll each live market's order book and trades faster as close approaches (for example every 5s early, every 1s in the last 2 minutes). Respect Kalshi's documented rate limits. Back off on 429s with jitter.
- **Settlement truth:** after close, poll the market until Kalshi publishes its result field. That result, and only that, settles paper positions. Record the official settlement value when available.
- **Freshness audit (before anything else is trusted):** public REST responses may be cached or delayed by several seconds. Measure it: compare the timestamps and contents of `GET /markets/{ticker}/orderbook` and `GET /markets/{ticker}` against `GET /markets/trades` over many windows and record the real lag distribution in `docs/kalshi_api_notes.md`. Everything downstream (simulator latency, polling rate) uses the measured numbers.
- **Auth contingency:** sources disagree on whether the orderbook endpoints work without authentication. If they do not, do not add a key on your own. Fall back to the best bid and ask fields from the public market endpoints plus the trade tape, keep Rule 1 intact, and ask me whether to allow a read-only key (never one with trading permission). WebSocket feeds from Kalshi require signed headers, so assume REST polling only.

### 1.2 Underlying price feeds
- Kalshi crypto 15-minute markets settle on CF Benchmarks real-time indexes (for Bitcoin, the CF Bitcoin Real-Time Index, BRTI), averaged over the final 60 seconds versus the 60 seconds before the window opened. Verify the exact wording in each series' rules.
- The BRTI itself is not free in real time, so build a **proxy index** per coin. The BRTI is computed from the consolidated **order books** of its constituent exchanges (a depth-weighted mid-price curve with an order size cap), not from last-traded prices, so the proxy must do the same: stream order book data (not trade prints) from every constituent exchange you can reach without keys (check CF Benchmarks' published list, for example Coinbase, Kraken, Bitstamp, Gemini), merge the books, cap oversized orders, and compute the depth-weighted mid. Fall back to top-of-book midpoints if depth is unavailable, and never to last trade. Read CF Benchmarks' published index methodology and record in `docs/kalshi_api_notes.md` how closely your proxy can follow it. Use WebSockets where available, REST fallback.
- Track the **proxy basis**: after every settlement, compare Kalshi's official value to the proxy's 60-second average for the same seconds. Maintain an online estimate of basis bias `b` and basis variance `τ²` per coin. Both feed into the model.
- **Lead-lag feeds:** also stream the perpetual futures for each coin from a liquid perp venue's public WebSocket (for example Binance USDT perps, or Bybit, OKX, Hyperliquid, or Kraken and Coinbase derivatives). Some exchanges refuse connections from certain IPs or countries, so test which venues are reachable locally and from Northflank's deployment region, and use the best one that is, with automatic fallbacks. Perp prices often move before USD spot during sharp moves. This is a hypothesis for the model to test, so record these feeds and let the pooling weights in 3.4 decide whether they matter.

### 1.3 Recorder
- Record everything to a database: every order book snapshot, every public trade, every proxy tick, every discovered market, every model output, every decision (including decisions to do nothing), every paper fill, every settlement.
- Use Postgres on Northflank Sandbox (SQLite is acceptable for local dev). This recording is what makes replay, calibration and nightly research possible.
- **Storage hygiene for free-tier Postgres:** include a configurable retention job (default: keep raw 1-second orderbook snapshots and proxy ticks for 14 days, while keeping all trades, decisions, fills, settlements, and window summaries permanently) so the database stays comfortably within Northflank Sandbox's free storage quota.

---

## 2. Paper exchange simulator

- **Taker fills:** walk the order book. Price = volume-weighted average across levels consumed. Size can never exceed visible depth at decision time.
- **Latency:** a decision made on the snapshot taken at time t fills against the first snapshot taken at or after `t + L`, where `L` is the measured end-to-end delay (data freshness lag, poll interval, processing) plus a pessimistic margin. If the book moved, the fill happens at the worse price or not at all. Cancels use the same delay. Replay uses the exact same rule, so no result may come from trading on a quote that was already gone.
- **Fees:** use Kalshi's official fee schedule, read the current formula from Kalshi's fee schedule document and each series' `fee_type` and multiplier from the API. The standard taker formula is `fee = roundup(M x 0.07 x C x P x (1 - P))`. Check whether these series charge maker fees. Verify the rounding rule (per order, to the cent or centicent) from the official schedule and unit-test it against Kalshi's published fee table.
- **Maker fills (resting limit orders):** a resting paper order is placed at the back of the queue (behind all size visible at that price when placed). It fills only when public trades at that price or through it exceed the queue ahead of it. Partial fills allowed. Resting orders are cancelled at close.
- **Early exit:** any position can be sold at any time at the walked bid minus fees. Partial exits allowed.
- **Combos:** see 3.7. Combo fills are estimates and every combo record is flagged `estimated=true`.
- **Ledger:** cash, open positions, realized P&L, unrealized P&L marked at the bid (not the mid), fees paid, all per series and total.

---

## 3. The brain: QUARTERLINE math

Everything below was designed for this bot specifically. Implement it as written, then let the learning loops tune it.

### 3.1 Settlement Average Kernel (fair probability for "price up" markets)

Notation for a market at time t:
- `C` = close time, `R` = seconds remaining (`C - t`).
- `K` = the target (the 60-second average before open, taken from the market's own fields).
- `S_t` = current proxy price. `σ` = per-second log volatility (from 3.2). `μ` = per-second drift (from 3.2).
- Settlement value `A` = mean of the index over the final 60 seconds `[C - 60, C)`.

**Case R > 60** (averaging window not started):
- Mean of ln A: `m = ln S_t + μ x (R - 30) + b`
- Variance of ln A: `s² = σ² x (R - 40) + τ²`
- (Derivation: the average of a Brownian path over a 60s window that starts `R - 60` seconds from now has variance `σ² x ((R - 60) + 60/3)`.)

**Case R ≤ 60** (averaging window in progress):
- Let `k = 60 - R` seconds already observed, with observed mean `M_obs`.
- `A = (k x M_obs + R x F) / 60`, where F is the future average over the remaining R seconds.
- Mean of F ≈ `S_t x exp(μ x R/2)`. Relative variance of F ≈ `σ² x R / 3`.
- So mean of A ≈ `(k x M_obs + R x S_t x exp(μR/2)) / 60`, and the standard deviation of A ≈ `(R / 60) x S_t x σ x sqrt(R / 3)`, plus the basis term `τ` scaled to price.
- As R goes to 0, the outcome becomes nearly known, which is exactly when the late-window mispricings live.

**Fat tails:** do not use a normal distribution. Use a Student-t with degrees of freedom `ν` estimated from the kurtosis of recent 1-second returns (method of moments: `ν = 4 + 6 / excess_kurtosis`, numerically required to stay above 2), rescaled to unit variance by `sqrt((ν - 2) / ν)`.

`p_model = P(A ≥ K) = 1 - T_ν((ln K - m) / (s x sqrt((ν - 2)/ν)))` (with the price-space version for R ≤ 60). Ties resolve YES, so use ≥.

**Staleness is variance, not a rule:** if the proxy feed has been silent for g seconds, add `σ² x g` to `s²`. A dead feed automatically widens uncertainty until the optimizer stops wanting to trade. No hard "feed down" switch.

### 3.2 Multi-Horizon Volatility Mixer
- Maintain three EWMA estimates of squared 1-second log returns with half-lives of 30 seconds, 5 minutes and 1 hour.
- `σ² = w1 x v_30s + w2 x v_5m + w3 x v_1h`, times a **seasonality factor** `z(minute-of-week)` learned from recorded data (crypto vol has strong time-of-day and weekday patterns).
- The weights `w` (kept positive via softmax) are learned online by minimizing the log loss of `p_model` against actual settlements.
- **Jump detector:** the 30-second EWMA lags during sudden moves such as liquidation wicks, which would make the bot treat a tail as cheap right as volatility explodes. Add a fast 5-second component: a realized-range or bipower-variation jump ratio `J` (large when recent movement is jumpy rather than diffusive), and set `σ² = (mixture above) x (1 + g(J))` with `g` learned online from settlement log loss, starting near zero. Volatility must be able to spike within one or two seconds of a shock.
- Drift `μ`: a heavily shrunk estimate from recent returns. Shrinkage strength is learned the same way. Start near zero.

### 3.3 Microstructure features
From Kalshi's own book and tape, per market:
- Order book imbalance: `(yes_bid_depth - no_bid_depth) / total` within the top 3 levels.
- Signed trade flow over the last 30 and 120 seconds.
- Spread and its recent change.
- **Lead-lag features:**
  - `perp_basis` = perp mid minus proxy mid (as a return), and the perp's own 5-second and 30-second returns.
  - For every non-Bitcoin series, Bitcoin's 5-second and 30-second returns. In these windows Bitcoin often moves first while altcoin Kalshi books are thinner and slower to reprice. Use the 15-minute series you actually discover, not an assumed list of tickers.
- For series where 3.1 does not apply, these features plus the market price are the entire model.

### 3.4 Log-Odds Pooling (combining the model with the market)
The market price contains information the model lacks. Combine them in log-odds space:

`logit(p*) = a0 + a1 x logit(p_model) + a2 x logit(p_mkt) + a3 x imbalance + a4 x flow30 + a5 x flow120 + a6 x f(R)`

- `p_mkt` = the mid price.
- `f(R)` lets the weights shift as the window ages.
- Add the lead-lag features from 3.3 as extra terms (`a7 x perp_basis + a8 x perp_ret5 + a9 x btc_ret5 + a10 x btc_ret30`, the last two for non-Bitcoin series only). They start at zero and earn weight only if they predict settlements. Also let `perp_ret5` inform the drift `μ` in 3.1.
- Fit online with FTRL-Proximal logistic regression per series family, trained on settled outcomes. Sample training rows at several timestamps per window, and weight them so each window counts once in total (rows within a window are correlated).
- Warm-start `a1 = a2 = 0.5`, others 0. On day one the bot leans half on itself and half on the market, then learns who is right.

### 3.5 Confidence Posterior (how sure is the brain?)
- Track calibration: bucket past `p*` predictions and compare to actual frequencies.
- Convert recent calibration quality into an effective sample size `n_eff` per series family (higher when calibration error is small and the sample is large).
- Belief about the true probability: `p ~ Beta(p* x n_eff, (1 - p*) x n_eff)`.
- A new series with no history gets a small `n_eff`, so the optimizer naturally bets less on it until it earns trust. This replaces any "min sample" rule.

### 3.6 Joint Log-Growth Optimizer (the decision engine)
Every decision tick, build the full set of candidate actions across all live markets:
- Buy YES or NO as taker (at walked book prices with fees)
- Place a resting maker order at any price level (see below)
- Sell all or part of any held position
- Buy the opposite side of a held position (hedge or flip)
- Enter or exit a combo (3.7)
- Do nothing

Then choose quantities `x` for all actions at once to maximize:

`E[ ln(W_after(x)) ]`

where the expectation is over **J joint scenarios** (start with J = 4,000):
1. Draw each market's true probability from its Beta posterior (3.5).
2. Draw correlated outcomes across markets with a **Gaussian copula** whose correlation matrix comes from the rolling correlation of the underlying coins' returns (BTC, ETH and SOL windows tend to resolve together, and the copula makes the brain see that).
3. Compute final wealth in each scenario including all fees, existing positions and cash.

Properties of this objective:
- It is concave in `x`, so solve it reliably with projected gradient ascent or a convex solver (cvxpy or scipy).
- It automatically sizes bets by edge and confidence, never bets an amount that could wipe out the bankroll in plausible scenarios, spreads across uncorrelated markets, and avoids stacking correlated ones. Nothing is capped. The math simply finds ruin unattractive.
- Entries, adds, early exits, partial cash-outs and hedges all fall out of the same optimization. An early exit happens when selling at the bid increases expected log wealth more than holding.
- The only constraints are physical: cash ≥ 0, quantity ≤ visible depth, can only sell what is held.

**Maker actions:** a resting order at price q is modeled with:
- fill probability `π(q, R, imbalance, flow)`, learned from the recorded public tape with a logistic model, and
- adverse selection `δ`: how much the true probability moves against you given that you got filled, learned from recorded post-fill drift.
The optimizer values a maker order as `π x (value if filled at q with p shifted by δ) + (1 - π) x (value of no fill)`.

**Passive exits, quote management and two-sided quoting (same optimizer, same π and δ model):**
- Resting maker **sells** on held positions, and resting buys of the opposite side to lock in a gain, are candidate actions, so an early exit can avoid the taker fee and the spread.
- Every resting order is re-evaluated each decision tick. Cancel and replace whenever the best quote has moved enough that keeping the old one (and its queue position) is worth less than repricing. Cancels are free but take simulated latency, so a fast jump can still fill a stale quote against the bot, and the simulator must let that happen.
- The candidate set includes a resting YES bid and a resting NO bid at the same time. If both fill for less than $1.00 combined, the difference is locked in. If only one fills, it is a directional position the joint objective already prices. The optimizer takes this only when the learned π and δ say it pays, because resting orders are where adverse selection hurts most.

**Appetite Bandit (the bot chooses its own aggression):** the optimizer output is scaled by an appetite multiplier `κ`. Run shadow ledgers in parallel at `κ ∈ {0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0}` on the same live data. Choose the live `κ` each window by Thompson sampling, where the reward is each shadow ledger's per-window log return. The bot is free to discover that more aggression pays, or that it does not. This is not a limit. It is the brain choosing its own risk level from evidence.

### 3.7 Combo Estimator
- Kalshi allows 15-minute markets in combos, but real combo prices come from RFQ quotes that require an authenticated account. This bot has no account, so combo prices are estimated.
- Fair joint probability: computed from the same Gaussian copula and Beta posteriors (never as a product of independent legs).
- Estimated buy price = `joint_fair x (1 + v)`, estimated exit value = `joint_fair x (1 - v)`, where `v` is the assumed market maker markup. Start `v` pessimistic (for example 0.10) and expose it on the dashboard.
- Add a dashboard form where I can type a real combo quote I see in the Kalshi app (legs, price). Each entry updates `v` with a running estimate.
- Combos share the same bankroll and the same optimizer, but every combo record is flagged `estimated`, and the dashboard shows results with and without combos so estimated profits never hide inside real ones.

### 3.8 Champion/Challenger model governance
- Every parameter set or model change is a versioned "model". The live model is the champion.
- New models run as challengers on shadow ledgers using live data.
- A challenger is promoted only when its per-window log return beats the champion's over at least 200 shared windows, using a one-sided paired t-test at p < 0.05. That is a statistical decision rule, not a trading limit.
- Every promotion is logged with before and after stats.

---

## 4. Runtime LLM layer & Nightly Research

**Real-time decisions never call any LLM.** The math in Section 3 makes every live trading decision in milliseconds.

### 4.1 LLM API (light, non-decision tasks)
I will provide my own LLM API key directly in `.env` (using an OpenAI-compatible client so I can plug in any provider). Read from env only and never print or commit the key:
- `LLM_API_KEY`
- `LLM_BASE_URL` (optional, defaults to provider standard)
- `LLM_MODEL` (configurable default)

Use it for:
1. **Trade Narrator:** turns each decision's numbers (p_model, p_mkt, p*, posterior width, chosen size, expected log-growth gain) into a 1 to 2 sentence plain-English reason shown on the dashboard.
2. **Daily Digest Writer:** a short end-of-day summary of P&L, best and worst series, calibration, maker vs taker results and any promotions.
3. **Rules Parser:** reads the rules text of newly discovered series and extracts underlying, settlement method, target rule and tie rule into JSON. Its output is validated against a schema and against the market's own API fields. If validation fails, the series falls back to the microstructure-only model.
4. **Anomaly Summarizer:** groups error logs, feed outages and settlement delays into short readable notes.

All LLM calls must be async, have timeouts, and fall back gracefully to a templated sentence if `LLM_API_KEY` is missing or the API fails. Trading never waits on it.

### 4.2 Nightly Research CLI
- Build a standalone CLI command (`nightly-review`) that reads the day's recorded database metrics, diagnoses where the model lost money or was miscalibrated, and outputs a structured report + up to 3 candidate challenger parameter configs.
- It automatically runs each candidate challenger through the replay engine first. Only challengers that improve replay log growth are registered as live shadow challengers (3.8).
- It never edits the champion directly.

---

## 5. Agents & Subagents

**Use agents and subagents throughout the build** to parallelize work, isolate concerns, and produce the highest-quality bot possible. You are encouraged to spin up **additional specialized subagents not explicitly listed below** (for example, a WebSocket/feed resilience specialist, a test-suite writer, or a frontend QA reviewer) whenever they will improve code quality, speed, or reliability.

Core specialist subagents to use:
1. **API Scout:** verifies every Kalshi endpoint, field name, rate limit and fee rule against live responses and official docs, measures REST data freshness, and tests which perp and spot venues are reachable. Owns `docs/kalshi_api_notes.md`. Runs first.
2. **Quant Engineer:** implements Section 3 with unit tests (including the variance derivation, Student-t pricing, Gaussian copula, and optimizer concavity).
3. **Realism Auditor (must be a separate, adversarial subagent from the one that wrote the code):** its only job is to find ways paper results could be flattering—lookahead bias, fills at prices that were not available, wrong fee rounding, marking at mid instead of bid, settling before the official result, maker fills that skip the queue, fills with zero latency or against stale snapshots, quotes that could not have been cancelled in time, combos leaking into real P&L. Writes findings and sign-off to `docs/realism_audit.md` before deployment.
4. **Data Engineer:** recorder, Postgres/SQLite schema, retention job, and replay engine calling the exact live decision function.
5. **Dashboard Builder:** Section 6.
6. **Deployer:** Northflank Sandbox deployment config, Dockerfiles, and verification (Section 7).

---

## 6. Dashboard (phone and laptop): a Kalshi-style paper portfolio

Build the dashboard to feel like a Kalshi account with live trading, so I can watch the bot like a real portfolio. Make it polished, fast, and mobile-first (bottom tab bar on phone, sidebar on laptop).

**Look and feel (inspired by Kalshi, not a copy):**
- Clean fintech style: white or near-black theme with a light/dark toggle, Kalshi-like green for YES and gains and red/orange for NO and losses, rounded cards, tabular numerals, thin dividers.
- Use your own wordmark ("QUARTERLINE") and never Kalshi's logo, name as a brand, or any asset from their site. Put a permanent "PAPER TRADING, NOT REAL MONEY" badge in the header so it can never be mistaken for a real account.
- Live ticking numbers, smooth chart animation, and a green/red flash when a price or P&L changes.

**Live streaming:** push updates to the browser over WebSocket or Server-Sent Events (polling fallback). Every price, position, chart and P&L updates in real time with no page refresh.

**Portfolio home (the first screen):**
- Big portfolio value (cash + open positions marked at the bid), today's change in $ and %, and an all-time line chart with range buttons (1H, 1D, 1W, 1M, ALL) and a hover crosshair.
- Cards for cash, open positions value, realized P&L, fees paid, win rate and current appetite κ.
- A toggle for "singles only" vs "singles + combos" so estimated combo P&L never hides inside real results.
- Open positions list: market title, side (YES/NO pill), contracts, average entry, current bid, unrealized P&L in $ and %, seconds to close countdown, and a tiny live sparkline. Tap a row to open that market.

**Live market screen (one per 15-minute market, opens from any position or the market list):**
- Live price chart for the market's YES price, with the target line `K` drawn on it.
- Live underlying chart: the proxy index price for that coin with the 60-second settlement window shaded when it begins, the target line, and a countdown clock.
- Order book ladder (YES and NO sides with depth bars), spread, and a recent trades tape.
- The bot's view in plain sight: `p_model`, `p_mkt`, `p*`, posterior band, expected log-growth of the best action, and the narrator's reason.
- Markers on the chart for every bot buy, sell, hedge and maker order, with fill price and size.
- Resolved markets keep their charts, showing the official result and the bot's P&L.

**Markets browser:** all discovered 15-minute markets grouped by coin, with live YES price, volume, time left and whether the bot holds a position. Include a "next to close" sort.

**Activity feed:** a live, scrolling stream of every bot action (entries, exits, fills, rests, cancels, settlements, promotions) with timestamps and reasons, like an account activity page.

**History:** every settled position with entry, exit or settlement, fees, P&L and the bot's reasoning. Sortable, filterable, and exportable to CSV.

**Combos:** the combo ledger and the real-quote entry form described in 3.7.

**Other views/tabs:**
- **Performance:** P&L and log growth by series, by time of day, by seconds-remaining-at-entry, by taker vs maker. Fees paid total.
- **Calibration:** predicted vs actual chart for `p_model`, `p_mkt` and `p*`, and the pooling weights over time (shows whether the bot is beating the market or just following it).
- **Bandit and models:** shadow ledger curves for each `κ`, challenger vs champion results, promotion history.
- **Health:** feed status, proxy basis stats, API error rates, LLM API status, database storage usage.
- **Daily digests** archive.

---

## 7. Deployment (Northflank Sandbox — Free Tier)

- Design for **Northflank Sandbox** (always-on free tier: 2 services + 1 Postgres addon):
  - Service 1: `bot` (the 24/7 trading + recording loop, built from `Dockerfile.bot`)
  - Service 2: `web` (the mobile-first dashboard, built from `Dockerfile.web`, exposed on a public HTTPS URL)
  - Addon: `Postgres` (linked to both services via `DATABASE_URL`)
- Also include a `docker-compose.yml` for one-command local testing.
- Environment variables: `DATABASE_URL`, `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, `STARTING_BANKROLL=500`, `DASHBOARD_PASSWORD`. Read secrets from env only and never print or commit them. Include `.env.example`.
- The bot must survive restarts: on boot it reloads the ledger, open positions, resting orders and model state from the database.
- The dashboard must open on my phone from a public Northflank URL (not localhost), protected by `DASHBOARD_PASSWORD`.
- Write `docs/northflank_deploy.md` with exact step-by-step instructions (and a Northflank template JSON if helpful) to connect the GitHub repo and launch both services + Postgres.

---

## 8. Build order and acceptance checks

1. **API Scout** verifies the API and fees. Check: `docs/kalshi_api_notes.md` exists, fee unit tests match Kalshi's published table, and the measured data-freshness lag and reachable feed venues are written down.
2. **Recorder** runs locally capturing live 15-minute markets. Check: no gaps over 5 seconds in book snapshots during the final 2 minutes of any window.
3. **Simulator** with **Realism Audit** (`docs/realism_audit.md`). Check: replaying a recorded window reproduces the exact same fills every time.
4. **Brain** (Section 3) with unit tests. Check: optimizer returns zero trades when `p*` equals the market price after fees, and returns trades when edge is clear in a synthetic test.
5. **Replay backtest** on the recorded data using the live decision function. Report log growth, calibration and fee drag honestly, even if it loses.
6. **Dashboard**, then **Docker + Northflank deployment prep**, then **nightly-review CLI**.
7. Final report to me: what is built, what the first replay showed, and the exact steps to push live to Northflank Sandbox.

Work through this without asking me questions unless something is genuinely blocked. When something in this prompt conflicts with what Kalshi's live API actually does, follow the live API and tell me what you changed.