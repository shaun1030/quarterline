"""Unified QUARTERLINE Brain Engine: EXACT same decision function called live and in replay."""

from __future__ import annotations

import itertools
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from quarterline.brain.bandit import AppetiteBandit, classify_series_category
from quarterline.brain.combos import ComboEstimator
from quarterline.brain.desk import DeskEvaluation, SeniorQuantDesk
from quarterline.brain.features import MarketFeatures, extract_market_features
from quarterline.brain.governance import ModelGovernance
from quarterline.brain.kernel import horizon_bracket_probability, settlement_average_probability
from quarterline.brain.maker_model import MakerExecutionModel
from quarterline.brain.optimizer import MarketInput, OptimizerResult, solve_joint_log_growth
from quarterline.brain.pooling import FTRLLogOddsPooler
from quarterline.brain.posterior import ConfidencePosterior
from quarterline.brain.structural_arb import analyze_structural_arbitrage
from quarterline.brain.volatility import MultiHorizonVolatilityMixer
from quarterline.data.kalshi_client import ParsedOrderbook
from quarterline.data.proxy_index import BasisTracker
from quarterline.sim.ledger import PaperLedger
from quarterline.sim.simulator import PendingOrder, RestingOrder

_CRYPTO_ASSETS = {"BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "LTC", "SUI"}
_INDEX_ASSETS = {"SPX", "INX", "NDX", "NASDAQ100"}


@dataclass
class MarketSnapshotContext:
    ticker: str
    series_ticker: str
    coin: str | None
    model_mode: str  # "settlement_kernel", "horizon_kernel", "weather_ensemble", "sports_consensus", "microstructure_only"
    open_time: datetime
    close_time: datetime
    target_k: float | None
    fee_type: str
    fee_multiplier: float
    maker_multiplier: float
    orderbook: ParsedOrderbook
    recent_trades: list[dict[str, Any]]
    proxy_price: float | None
    proxy_staleness_s: float
    observed_60s_avg: float | None
    perp_price: float | None
    perp_ret5: float
    perp_ret30: float
    btc_ret5: float
    btc_ret30: float
    event_ticker: str = ""
    cap_strike: float | None = None
    strike_type: str = "greater_or_equal"
    external_p_model: float | None = None
    external_n_eff: float | None = None
    external_sigma: float | None = None


@dataclass
class MarketModelDiagnostics:
    ticker: str
    series_ticker: str
    seconds_remaining: float
    proxy_price: float | None
    target_k: float | None
    sigma: float
    mu: float
    nu: float
    p_model: float
    p_mkt: float
    p_star: float
    n_eff: float
    features: MarketFeatures
    feature_vector: np.ndarray
    desk_eval: DeskEvaluation | None = None


@dataclass
class BrainDecision:
    ts: datetime
    kappa: float
    model_version: str
    diagnostics: dict[str, MarketModelDiagnostics]
    optimizer_result: OptimizerResult
    cancel_order_ids: list[str] = field(default_factory=list)


class QuarterlineBrain:
    """Single source-of-truth trading brain shared identically by live bot and replay engine."""

    def __init__(
        self,
        starting_bankroll: float = 500.0,
        num_scenarios: int = 4000,
        combo_initial_markup: float = 0.10,
    ) -> None:
        self.num_scenarios = num_scenarios
        self.vol_mixers: dict[str, MultiHorizonVolatilityMixer] = {}
        self.basis_trackers: dict[str, BasisTracker] = {}
        self.poolers: dict[str, FTRLLogOddsPooler] = {}
        self.posteriors: dict[str, ConfidencePosterior] = {}
        self.maker_model = MakerExecutionModel()
        self.combo_estimator = ComboEstimator(initial_v=combo_initial_markup)
        self.bandit = AppetiteBandit(starting_bankroll=starting_bankroll)
        self.governance = ModelGovernance()
        self.desk = SeniorQuantDesk()

        # Rolling per-coin returns for Gaussian copula correlation matrix
        self._coin_returns: dict[str, deque[tuple[int, float]]] = {}
        self._prev_spread: dict[str, float] = {}
        # Training buffer per active market: stores sampled feature vectors + pod views for online settlement updates
        self._window_training_rows: dict[str, list[tuple[np.ndarray, float, float, float, float, float, dict[str, float]]]] = {}

    def _get_vol(self, coin: str) -> MultiHorizonVolatilityMixer:
        c = coin.upper()
        if c not in self.vol_mixers:
            self.vol_mixers[c] = MultiHorizonVolatilityMixer(c)
        return self.vol_mixers[c]

    def _get_basis(self, coin: str) -> BasisTracker:
        c = coin.upper()
        if c not in self.basis_trackers:
            self.basis_trackers[c] = BasisTracker()
        return self.basis_trackers[c]

    def _get_pooler(self, series_ticker: str, microstructure_only: bool) -> FTRLLogOddsPooler:
        if series_ticker not in self.poolers:
            self.poolers[series_ticker] = FTRLLogOddsPooler(
                series_ticker, microstructure_only=microstructure_only
            )
        else:
            pooler = self.poolers[series_ticker]
            # Fix bootstrap deadlock: if external feed was missing earlier (even across prior
            # microstructure-only windows like KXINXU) and is now online, upgrade the pooler
            # so w_model is never permanently stuck at 0.0.
            if not microstructure_only and pooler.microstructure_only:
                pooler.enable_model_prior()
        return self.poolers[series_ticker]

    def _get_posterior(self, series_ticker: str) -> ConfidencePosterior:
        if series_ticker not in self.posteriors:
            self.posteriors[series_ticker] = ConfidencePosterior(series_ticker)
        return self.posteriors[series_ticker]

    def on_proxy_tick(self, coin: str, price: float, ts: float) -> None:
        c = coin.upper()
        vol = self._get_vol(c)
        prev_p = vol._last_price
        vol.update(price, ts)
        if prev_p and prev_p > 0 and price > 0:
            sec_bucket = int(ts)
            ret = math.log(price / prev_p)
            self._coin_returns.setdefault(c, deque(maxlen=600)).append((sec_bucket, ret))

    def estimate_coin_correlation_matrix(self, coins: list[str]) -> np.ndarray:
        """Rolling empirical correlation matrix across coins (default 0.65 crypto prior when sparse)."""
        m = len(coins)
        corr = np.eye(m, dtype=float)
        if m <= 1:
            return corr

        # Align by integer second buckets
        maps = []
        for c in coins:
            dq = self._coin_returns.get(c.upper(), deque())
            maps.append({sec: r for sec, r in dq})

        for i in range(m):
            for j in range(i + 1, m):
                if coins[i] == coins[j]:
                    corr[i, j] = corr[j, i] = 0.99
                    continue
                common = sorted(set(maps[i].keys()) & set(maps[j].keys()))
                if len(common) >= 25:
                    a = np.array([maps[i][t] for t in common], dtype=float)
                    b = np.array([maps[j][t] for t in common], dtype=float)
                    if np.std(a) > 1e-10 and np.std(b) > 1e-10:
                        r = float(np.corrcoef(a, b)[0, 1])
                        if math.isfinite(r):
                            r_shrunk = 0.7 * r + 0.3 * 0.65
                            corr[i, j] = corr[j, i] = max(-0.95, min(0.95, r_shrunk))
                            continue
                ci, cj = coins[i].upper(), coins[j].upper()
                if ci in _CRYPTO_ASSETS and cj in _CRYPTO_ASSETS:
                    prior = 0.65
                elif ci in _INDEX_ASSETS and cj in _INDEX_ASSETS:
                    prior = 0.75
                elif (ci in _CRYPTO_ASSETS and cj in _INDEX_ASSETS) or (ci in _INDEX_ASSETS and cj in _CRYPTO_ASSETS):
                    prior = 0.25
                else:
                    # Distinct weather cities, sports games, or cross-category events are near-independent
                    prior = 0.05
                corr[i, j] = corr[j, i] = prior
        return corr

    def estimate_market_correlation_matrix(self, opt_markets: list[MarketInput]) -> np.ndarray:
        """Market-level correlation matrix respecting mutually exclusive brackets & threshold ladders.

        Fixes the Gaussian copula fake-hedge bug where mutually exclusive temperature brackets
        (e.g. KXHIGHCHI B41.5, B43.5, B45.5) were given +0.99 correlation instead of their true
        negative mutually-exclusive correlation -sqrt(p_i*p_j / ((1-p_i)*(1-p_j))).
        """
        m = len(opt_markets)
        if m <= 1:
            return np.eye(m, dtype=float)
        base_corr = self.estimate_coin_correlation_matrix([mk.coin for mk in opt_markets])
        corr = base_corr.copy()
        for i in range(m):
            mi = opt_markets[i]
            sti = (mi.strike_type or "greater_or_equal").lower()
            for j in range(i + 1, m):
                mj = opt_markets[j]
                stj = (mj.strike_type or "greater_or_equal").lower()
                if mi.event_ticker and mi.event_ticker == mj.event_ticker:
                    same_event_sports = classify_series_category(mi.series_ticker) == "Sports"
                    if same_event_sports or (sti == "between" and stj == "between"):
                        # Mutually exclusive outcomes in the same event (weather brackets or
                        # opposing teams in the same sports game) can NEVER both settle YES.
                        pi = max(0.01, min(0.99, mi.p_star))
                        pj = max(0.01, min(0.99, mj.p_star))
                        rho = -math.sqrt((pi * pj) / max(1e-6, (1.0 - pi) * (1.0 - pj)))
                        floor_rho = -0.98 if same_event_sports else -0.90
                        corr[i, j] = corr[j, i] = max(floor_rho, min(-0.05, rho))
                    elif (sti in ("greater", "greater_or_equal") and stj in ("greater", "greater_or_equal")) or (
                        sti in ("less", "less_or_equal") and stj in ("less", "less_or_equal")
                    ):
                        # Comonotonic threshold ladder on the same underlying
                        corr[i, j] = corr[j, i] = 0.95
                    else:
                        # Mixed bracket vs tail threshold in the same event
                        corr[i, j] = corr[j, i] = -0.35
                elif mi.coin.upper() == mj.coin.upper() and mi.coin.upper() not in _CRYPTO_ASSETS and mi.coin.upper() not in _INDEX_ASSETS:
                    # Same weather city (e.g. KXHIGHCHI vs KXLOWTCHI) or same sports league:
                    # moderately correlated daily weather rather than +0.99 identical
                    corr[i, j] = corr[j, i] = 0.50
        return corr

    def decide(
        self,
        *,
        now: datetime,
        contexts: list[MarketSnapshotContext],
        ledger: PaperLedger,
        resting_orders: dict[str, RestingOrder],
        pending_orders: list[PendingOrder] | None = None,
        seed: int | None = None,
    ) -> BrainDecision:
        """Exact decision function called identically in live trading and historical replay."""
        diagnostics: dict[str, MarketModelDiagnostics] = {}
        opt_markets: list[MarketInput] = []
        coins_for_corr: list[str] = []
        cancel_ids: list[str] = []
        pending_list = pending_orders or []

        # Account for cash already committed to in-flight pending buy orders (physics, not a limit)
        in_flight_cash_committed = 0.0
        pending_by_tkr: dict[str, list[PendingOrder]] = {}
        for po in pending_list:
            pending_by_tkr.setdefault(po.ticker, []).append(po)
            if po.action == "buy":
                est_p = po.limit_price if po.limit_price is not None else 0.55
                in_flight_cash_committed += po.contracts * est_p * 1.02

        effective_cash = max(0.0, ledger.available_cash - in_flight_cash_committed)

        # Universal Structural Arbitrage scan across all active multi-bracket & threshold-ladder events
        arb_rows = []
        for ctx in contexts:
            ob = ctx.orderbook
            if ob.yes_mid is not None and ctx.event_ticker:
                arb_rows.append(
                    {
                        "ticker": ctx.ticker,
                        "event_ticker": ctx.event_ticker,
                        "strike_type": ctx.strike_type,
                        "floor_strike": ctx.target_k,
                        "cap_strike": ctx.cap_strike,
                        "yes_bid": ob.yes_best_bid,
                        "yes_ask": ob.yes_best_ask,
                        "no_bid": ob.no_best_bid,
                        "no_ask": ob.no_best_ask,
                        "yes_mid": ob.yes_mid,
                    }
                )
        arb_signals = analyze_structural_arbitrage(arb_rows) if arb_rows else {}

        for ctx in contexts:
            rem = (ctx.close_time - now).total_seconds()
            if rem <= 1.0:
                continue
            ob = ctx.orderbook
            p_mkt = ob.yes_mid
            if p_mkt is None or not (0.001 <= p_mkt <= 0.999):
                continue

            jump_ratio = 0.0
            sigma, mu, nu = 0.0, 0.0, 6.0
            model_n_eff_override: float | None = None

            if ctx.model_mode in ("weather_ensemble", "sports_consensus"):
                if ctx.external_p_model is not None and 0.001 <= ctx.external_p_model <= 0.999:
                    p_model = float(ctx.external_p_model)
                    model_n_eff_override = ctx.external_n_eff
                    micro_only = False
                else:
                    p_model = p_mkt
                    micro_only = True
            elif ctx.model_mode == "horizon_kernel" and ctx.coin and ctx.proxy_price and (ctx.target_k is not None or ctx.cap_strike is not None):
                if ctx.external_sigma is not None and ctx.external_sigma > 0:
                    sigma = float(ctx.external_sigma)
                    mu = 0.0
                    nu = 8.0
                else:
                    vol = self._get_vol(ctx.coin)
                    sigma = vol.get_sigma(now.timestamp())
                    mu = 0.0
                    nu = max(6.0, vol.get_nu())
                    jump_ratio = vol.jump_ratio()
                k_out = horizon_bracket_probability(
                    spot_price=ctx.proxy_price,
                    floor_strike=ctx.target_k,
                    cap_strike=ctx.cap_strike,
                    strike_type=ctx.strike_type,
                    seconds_remaining=rem,
                    sigma_per_sqrt_s=sigma,
                    mu_per_s=mu,
                    nu=nu,
                )
                p_model = k_out.p_model
                micro_only = False
            elif ctx.model_mode == "settlement_kernel" and ctx.coin and ctx.proxy_price and ctx.target_k:
                vol = self._get_vol(ctx.coin)
                basis = self._get_basis(ctx.coin)
                sigma = vol.get_sigma(now.timestamp())
                mu = vol.get_mu(perp_ret5=ctx.perp_ret5)
                nu = vol.get_nu()
                jump_ratio = vol.jump_ratio()
                k_out = settlement_average_probability(
                    spot_price=ctx.proxy_price,
                    target_k=ctx.target_k,
                    seconds_remaining=rem,
                    sigma=sigma,
                    mu=mu,
                    basis_b=basis.bias_b,
                    basis_var_tau2=basis.var_tau2,
                    nu=nu,
                    staleness_g=ctx.proxy_staleness_s,
                    observed_avg_m=ctx.observed_60s_avg,
                )
                p_model = k_out.p_model
                micro_only = False
            else:
                p_model = p_mkt
                micro_only = True

            # Fuse Universal Structural Arbitrage signal if a genuine sum or monotonicity violation exists
            arb_sig = arb_signals.get(ctx.ticker)
            if arb_sig is not None:
                if micro_only:
                    p_model = arb_sig.p_fair
                    model_n_eff_override = arb_sig.n_eff
                    micro_only = False
                else:
                    p_model = max(0.001, min(0.999, 0.55 * p_model + 0.45 * arb_sig.p_fair))
                    model_n_eff_override = max(model_n_eff_override or 0.0, arb_sig.n_eff)

            prev_sp = self._prev_spread.get(ctx.ticker)
            feats = extract_market_features(
                ob=ob,
                recent_trades=ctx.recent_trades,
                prev_spread=prev_sp,
                coin=ctx.coin,
                proxy_price=ctx.proxy_price,
                perp_price=ctx.perp_price,
                perp_ret5=ctx.perp_ret5,
                perp_ret30=ctx.perp_ret30,
                btc_ret5=ctx.btc_ret5,
                btc_ret30=ctx.btc_ret30,
            )
            self._prev_spread[ctx.ticker] = feats.spread

            pooler = self._get_pooler(ctx.series_ticker, microstructure_only=micro_only)
            x_vec = pooler.build_vector(
                p_model=p_model,
                p_mkt=p_mkt,
                seconds_remaining=rem,
                imbalance=feats.imbalance,
                flow30=feats.flow30,
                flow120=feats.flow120,
                perp_basis=feats.perp_basis,
                perp_ret5=feats.perp_ret5,
                btc_ret5=feats.btc_ret5,
                btc_ret30=feats.btc_ret30,
                spread_change=feats.spread_change,
                use_model=not micro_only,
            )
            p_ftrl = pooler.predict(x_vec)

            post = self._get_posterior(ctx.series_ticker)
            desk_eval = self.desk.evaluate(
                series_ticker=ctx.series_ticker,
                p_model=p_model,
                p_mkt=p_mkt,
                p_ftrl=p_ftrl,
                n_eff_cal=post.n_eff_at(p_mkt),
                seconds_remaining=rem,
                microstructure_only=micro_only,
                proxy_price=ctx.proxy_price,
                proxy_staleness_s=ctx.proxy_staleness_s,
                imbalance=feats.imbalance,
                flow30=feats.flow30,
                flow120=feats.flow120,
                spread=feats.spread,
                spread_change=feats.spread_change,
                perp_basis=feats.perp_basis,
                perp_ret5=feats.perp_ret5,
                perp_ret30=feats.perp_ret30,
                btc_ret5=feats.btc_ret5,
                btc_ret30=feats.btc_ret30,
                jump_ratio=jump_ratio,
                adverse_selection_delta=self.maker_model.adverse_selection_delta,
                coin=ctx.coin,
            )
            p_desk_raw = desk_eval.p_desk
            p_star = post.calibrate(p_desk_raw)
            n_eff = max(desk_eval.n_eff_adjusted, model_n_eff_override) if model_n_eff_override is not None else desk_eval.n_eff_adjusted

            # Sample up to 6 training snapshots per window for online FTRL + Senior Quant Desk updates on settlement
            # Store raw p_desk_raw for Platt calibration so recalibration never self-compounds
            buf = self._window_training_rows.setdefault(ctx.ticker, [])
            if len(buf) < 6 and (not buf or abs(buf[-1][4] - rem) >= 120.0):
                active_pod_probs = {pid: est.p_est for pid, est in desk_eval.pod_estimates.items() if est.active}
                buf.append((x_vec, p_model, p_desk_raw, ctx.proxy_price or 0.0, rem, p_mkt, active_pod_probs))

            diagnostics[ctx.ticker] = MarketModelDiagnostics(
                ticker=ctx.ticker,
                series_ticker=ctx.series_ticker,
                seconds_remaining=rem,
                proxy_price=ctx.proxy_price,
                target_k=ctx.target_k,
                sigma=sigma,
                mu=mu,
                nu=nu,
                p_model=p_model,
                p_mkt=p_mkt,
                p_star=p_star,
                n_eff=n_eff,
                features=feats,
                feature_vector=x_vec,
                desk_eval=desk_eval,
            )

            # Re-evaluate existing resting orders: cancel if stale or moved away from best quote
            for oid, ro in resting_orders.items():
                if ro.ticker != ctx.ticker or ro.cancel_effective_ts is not None:
                    continue
                if ro.action == "buy":
                    best_bid = ob.yes_best_bid if ro.side == "yes" else ob.no_best_bid
                    fair_side = p_star if ro.side == "yes" else (1.0 - p_star)
                    # Cancel if resting bid is now above fair minus full adverse selection, or >2c behind best bid
                    if ro.price > fair_side - self.maker_model.adverse_selection_delta:
                        cancel_ids.append(oid)
                    elif best_bid is not None and (best_bid - ro.price) >= 0.02:
                        cancel_ids.append(oid)
                else:
                    best_ask = ob.yes_best_ask if ro.side == "yes" else ob.no_best_ask
                    fair_side = p_star if ro.side == "yes" else (1.0 - p_star)
                    if ro.price < fair_side + self.maker_model.adverse_selection_delta:
                        cancel_ids.append(oid)
                    elif best_ask is not None and (ro.price - best_ask) >= 0.02:
                        cancel_ids.append(oid)

            # Prepare candidate maker quote prices (join or improve best bid without crossing)
            yes_asks = ob.yes_asks
            no_asks = ob.no_asks
            yes_best_ask = yes_asks[0][0] if yes_asks else None
            no_best_ask = no_asks[0][0] if no_asks else None
            yes_best_bid = ob.yes_best_bid
            no_best_bid = ob.no_best_bid

            maker_yes_p = None
            maker_yes_pi = 0.0
            if yes_best_bid is not None and yes_best_ask is not None and yes_best_ask > yes_best_bid:
                if (yes_best_ask - yes_best_bid) >= 0.01:
                    maker_yes_p = round(min(yes_best_bid + 0.005, yes_best_ask - 0.005), 4)
                else:
                    maker_yes_p = round(yes_best_bid, 4)
                if maker_yes_p < yes_best_ask:
                    maker_yes_pi = self.maker_model.predict_fill_prob(
                        limit_price=maker_yes_p,
                        best_ask=yes_best_ask,
                        seconds_remaining=rem,
                        imbalance=feats.imbalance,
                        flow30=feats.flow30,
                        side="yes",
                        action="buy",
                    )

            maker_no_p = None
            maker_no_pi = 0.0
            if no_best_bid is not None and no_best_ask is not None and no_best_ask > no_best_bid:
                if (no_best_ask - no_best_bid) >= 0.01:
                    maker_no_p = round(min(no_best_bid + 0.005, no_best_ask - 0.005), 4)
                else:
                    maker_no_p = round(no_best_bid, 4)
                if maker_no_p < no_best_ask:
                    maker_no_pi = self.maker_model.predict_fill_prob(
                        limit_price=maker_no_p,
                        best_ask=no_best_ask,
                        seconds_remaining=rem,
                        imbalance=feats.imbalance,
                        flow30=feats.flow30,
                        side="no",
                        action="buy",
                    )

            # Track confirmed vs in-flight inventory:
            # - held_yes/held_no include pending buys so copula risk accounts for in-flight exposure
            # - sellable_yes/sellable_no include ONLY confirmed ledger inventory minus pending sells
            # - has_pending_taker prevents firing overlapping/reversing taker orders before an in-flight taker confirms
            tkr_pending = pending_by_tkr.get(ctx.ticker, [])
            in_flight_yes = sum(
                po.contracts if po.action == "buy" else -po.contracts
                for po in tkr_pending
                if po.side == "yes"
            )
            in_flight_no = sum(
                po.contracts if po.action == "buy" else -po.contracts
                for po in tkr_pending
                if po.side == "no"
            )
            confirmed_yes = ledger.held_contracts(ctx.ticker, "yes")
            confirmed_no = ledger.held_contracts(ctx.ticker, "no")
            pending_sell_yes = sum(po.contracts for po in tkr_pending if po.side == "yes" and po.action == "sell")
            pending_sell_no = sum(po.contracts for po in tkr_pending if po.side == "no" and po.action == "sell")
            held_yes = max(0.0, confirmed_yes + in_flight_yes)
            held_no = max(0.0, confirmed_no + in_flight_no)
            sellable_yes = max(0.0, confirmed_yes - pending_sell_yes)
            sellable_no = max(0.0, confirmed_no - pending_sell_no)
            has_pending_taker = any(po.order_type == "taker" for po in tkr_pending)

            # Avoid stacking duplicate resting maker quotes on the same (ticker, side, action)
            active_maker_keys = {
                (ro.side, ro.action)
                for ro in resting_orders.values()
                if ro.ticker == ctx.ticker and ro.cancel_effective_ts is None
            } | {
                (po.side, po.action)
                for po in tkr_pending
                if po.order_type == "maker"
            }
            if ("yes", "buy") in active_maker_keys:
                maker_yes_p, maker_yes_pi = None, 0.0
            if ("no", "buy") in active_maker_keys:
                maker_no_p, maker_no_pi = None, 0.0

            maker_sell_yes_p = None
            maker_sell_yes_pi = 0.0
            if (
                sellable_yes > 0.01
                and ("yes", "sell") not in active_maker_keys
                and yes_best_bid is not None
                and yes_best_ask is not None
                and yes_best_ask > yes_best_bid
            ):
                if (yes_best_ask - yes_best_bid) >= 0.01:
                    maker_sell_yes_p = round(max(yes_best_ask - 0.005, yes_best_bid + 0.005), 4)
                else:
                    maker_sell_yes_p = round(yes_best_ask, 4)
                maker_sell_yes_pi = self.maker_model.predict_fill_prob(
                    limit_price=maker_sell_yes_p,
                    best_ask=yes_best_bid,
                    seconds_remaining=rem,
                    imbalance=feats.imbalance,
                    flow30=feats.flow30,
                    side="yes",
                    action="sell",
                )

            maker_sell_no_p = None
            maker_sell_no_pi = 0.0
            if (
                sellable_no > 0.01
                and ("no", "sell") not in active_maker_keys
                and no_best_bid is not None
                and no_best_ask is not None
                and no_best_ask > no_best_bid
            ):
                if (no_best_ask - no_best_bid) >= 0.01:
                    maker_sell_no_p = round(max(no_best_ask - 0.005, no_best_bid + 0.005), 4)
                else:
                    maker_sell_no_p = round(no_best_ask, 4)
                maker_sell_no_pi = self.maker_model.predict_fill_prob(
                    limit_price=maker_sell_no_p,
                    best_ask=no_best_bid,
                    seconds_remaining=rem,
                    imbalance=feats.imbalance,
                    flow30=feats.flow30,
                    side="no",
                    action="sell",
                )

            opt_markets.append(
                MarketInput(
                    ticker=ctx.ticker,
                    series_ticker=ctx.series_ticker,
                    coin=ctx.coin or ctx.series_ticker,
                    p_star=p_star,
                    n_eff=n_eff,
                    yes_ask=yes_best_ask,
                    yes_ask_depth=yes_asks[0][1] if yes_asks else 0.0,
                    no_ask=no_best_ask,
                    no_ask_depth=no_asks[0][1] if no_asks else 0.0,
                    yes_bid=yes_best_bid,
                    yes_bid_depth=ob.yes_bids[0][1] if ob.yes_bids else 0.0,
                    no_bid=no_best_bid,
                    no_bid_depth=ob.no_bids[0][1] if ob.no_bids else 0.0,
                    held_yes=held_yes,
                    held_no=held_no,
                    sellable_yes=sellable_yes,
                    sellable_no=sellable_no,
                    has_pending_taker=has_pending_taker,
                    fee_type=ctx.fee_type,
                    fee_multiplier=ctx.fee_multiplier,
                    maker_multiplier=ctx.maker_multiplier,
                    maker_yes_price=maker_yes_p,
                    maker_yes_fill_prob=maker_yes_pi,
                    maker_no_price=maker_no_p,
                    maker_no_fill_prob=maker_no_pi,
                    maker_sell_yes_price=maker_sell_yes_p,
                    maker_sell_yes_fill_prob=maker_sell_yes_pi,
                    maker_sell_no_price=maker_sell_no_p,
                    maker_sell_no_fill_prob=maker_sell_no_pi,
                    adverse_selection_delta=self.maker_model.adverse_selection_delta,
                    seconds_remaining=rem,
                    event_ticker=ctx.event_ticker,
                    strike_type=ctx.strike_type,
                    kappa=self.bandit.get_kappa_for_series(ctx.series_ticker),
                )
            )
            coins_for_corr.append(ctx.coin or ctx.series_ticker)

        corr = self.estimate_market_correlation_matrix(opt_markets)

        # Draw Gaussian copula scenarios ONCE and share between combo pricing and joint optimizer
        from quarterline.brain.optimizer import draw_gaussian_copula_scenarios

        precomp = None
        combo_cands = []
        if opt_markets:
            p_draws, outcomes = draw_gaussian_copula_scenarios(
                opt_markets, corr, num_scenarios=self.num_scenarios, seed=seed
            )
            precomp = (p_draws, outcomes)
            if len(opt_markets) >= 2:
                tkr_idx = {m.ticker: i for i, m in enumerate(opt_markets)}
                for m1, m2 in list(itertools.combinations(opt_markets[:4], 2))[:3]:
                    s1 = "yes" if m1.p_star >= 0.5 else "no"
                    s2 = "yes" if m2.p_star >= 0.5 else "no"
                    cc = self.combo_estimator.estimate_combo(
                        [{"ticker": m1.ticker, "side": s1}, {"ticker": m2.ticker, "side": s2}],
                        tkr_idx,
                        outcomes,
                    )
                    if cc is not None:
                        combo_cands.append(cc)

        opt_res = solve_joint_log_growth(
            cash=effective_cash,
            markets=opt_markets,
            corr_matrix=corr,
            kappa=self.bandit.active_kappa,
            num_scenarios=self.num_scenarios,
            combo_candidates=combo_cands,
            seed=seed,
            precomputed_scenarios=precomp,
        )

        return BrainDecision(
            ts=now,
            kappa=self.bandit.active_kappa,
            model_version=self.governance.champion_version,
            diagnostics=diagnostics,
            optimizer_result=opt_res,
            cancel_order_ids=cancel_ids,
        )

    def on_market_settled(
        self,
        *,
        ticker: str,
        series_ticker: str,
        coin: str | None,
        official_result: str,
        official_value: float | None,
        proxy_60s_avg: float | None,
        target_k: float | None,
        window_log_return: float,
    ) -> dict[str, Any]:
        """Online learning update after Kalshi publishes official settlement."""
        outcome = 1 if official_result.lower() == "yes" else 0

        # 1. Update proxy basis (b, tau^2)
        basis_err = None
        if coin and official_value and proxy_60s_avg:
            basis_err = self._get_basis(coin).update(official_value, proxy_60s_avg)

        # 2. Update FTRL pooling weights, Senior Quant Desk Hedge weights, Beta calibration posterior, and Vol mixer
        rows = self._window_training_rows.pop(ticker, [])
        if rows:
            pooler = self._get_pooler(series_ticker, microstructure_only=(coin is None))
            pooler.update_window([r[0] for r in rows], outcome)

            mid_row = rows[len(rows) // 2]
            post = self._get_posterior(series_ticker)
            # Record mid-window representative prediction for calibration
            rep_p_star = mid_row[2]
            post.record(rep_p_star, outcome)

            # Update Head-of-Desk Hedge weights & pod scorecards on settled window
            if len(mid_row) >= 7 and mid_row[6]:
                self.desk.update_on_settlement(
                    series_ticker=series_ticker,
                    pod_probs=mid_row[6],
                    p_mkt=mid_row[5],
                    outcome=outcome,
                )

            if coin and target_k:
                vol = self._get_vol(coin)
                rep_p_model = mid_row[1]
                rep_spot = mid_row[3]
                rep_rem = mid_row[4]
                if rep_spot > 0:
                    vol.online_update_from_settlement(
                        p_model=rep_p_model,
                        outcome=outcome,
                        spot=rep_spot,
                        target_k=target_k,
                        r_seconds=rep_rem,
                    )

        # 3. Update category-isolated Appetite Bandit shadows & choose next window's κ
        cat = classify_series_category(series_ticker)
        if abs(window_log_return) > 1e-9:
            used_k = self.bandit.get_kappa_for_series(series_ticker)
            self.bandit.update_all_shadows(window_log_return, used_k, category=cat)
        next_kappa = self.bandit.choose_kappa(category=cat)

        # 4. Record champion return & check Champion/Challenger promotions
        self.governance.record_window_return(self.governance.champion_version, ticker, window_log_return)
        promo = self.governance.evaluate_promotions()

        return {"basis_error": basis_err, "next_kappa": next_kappa, "promotion": promo}

    def to_dict(self) -> dict[str, Any]:
        return {
            "vol_mixers": {k: v.to_dict() for k, v in self.vol_mixers.items()},
            "basis_trackers": {k: v.to_dict() for k, v in self.basis_trackers.items()},
            "poolers": {k: v.to_dict() for k, v in self.poolers.items()},
            "posteriors": {k: v.to_dict() for k, v in self.posteriors.items()},
            "maker_model": self.maker_model.to_dict(),
            "combo_estimator": self.combo_estimator.to_dict(),
            "bandit": self.bandit.to_dict(),
            "governance": self.governance.to_dict(),
            "desk": self.desk.to_dict(),
        }

    def load_state(self, d: dict[str, Any]) -> None:
        self.vol_mixers = {k: MultiHorizonVolatilityMixer.from_dict(v) for k, v in d.get("vol_mixers", {}).items()}
        self.basis_trackers = {k: BasisTracker.from_dict(v) for k, v in d.get("basis_trackers", {}).items()}
        self.poolers = {k: FTRLLogOddsPooler.from_dict(v) for k, v in d.get("poolers", {}).items()}
        self.posteriors = {k: ConfidencePosterior.from_dict(v) for k, v in d.get("posteriors", {}).items()}
        if "maker_model" in d:
            self.maker_model = MakerExecutionModel.from_dict(d["maker_model"])
        if "combo_estimator" in d:
            self.combo_estimator = ComboEstimator.from_dict(d["combo_estimator"])
        if "bandit" in d:
            self.bandit = AppetiteBandit.from_dict(d["bandit"])
        if "governance" in d:
            self.governance = ModelGovernance.from_dict(d["governance"])
        if "desk" in d:
            self.desk = SeniorQuantDesk.from_dict(d["desk"])
