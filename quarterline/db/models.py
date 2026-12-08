"""SQLAlchemy 2.0 ORM models compatible with PostgreSQL (Northflank) and SQLite (local)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class SeriesMeta(Base):
    __tablename__ = "series_meta"

    series_ticker: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(256), default="")
    category: Mapped[str] = mapped_column(String(64), default="")
    underlying: Mapped[str | None] = mapped_column(String(32), nullable=True)
    settlement_index: Mapped[str | None] = mapped_column(String(64), nullable=True)
    settlement_precision: Mapped[int] = mapped_column(Integer, default=2)
    target_rule: Mapped[str] = mapped_column(Text, default="")
    averaging_method: Mapped[str] = mapped_column(String(64), default="60s_simple_avg")
    tie_rule: Mapped[str] = mapped_column(String(32), default="greater_or_equal")
    fee_type: Mapped[str] = mapped_column(String(32), default="quadratic")
    fee_multiplier: Mapped[float] = mapped_column(Float, default=1.0)
    maker_multiplier: Mapped[float] = mapped_column(Float, default=0.0)
    model_mode: Mapped[str] = mapped_column(String(32), default="settlement_kernel")
    rules_json: Mapped[str] = mapped_column(Text, default="{}")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class MarketRecord(Base):
    __tablename__ = "markets"

    ticker: Mapped[str] = mapped_column(String(128), primary_key=True)
    series_ticker: Mapped[str] = mapped_column(String(64), index=True)
    event_ticker: Mapped[str] = mapped_column(String(128), default="")
    title: Mapped[str] = mapped_column(String(512), default="")
    status: Mapped[str] = mapped_column(String(32), default="open", index=True)
    open_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    close_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    floor_strike: Mapped[float | None] = mapped_column(Float, nullable=True)
    strike_type: Mapped[str] = mapped_column(String(32), default="greater_or_equal")
    rules_primary: Mapped[str] = mapped_column(Text, default="")
    rules_secondary: Mapped[str] = mapped_column(Text, default="")
    result: Mapped[str | None] = mapped_column(String(16), nullable=True)
    expiration_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class OrderbookSnapshot(Base):
    """Raw 1s-5s orderbook snapshots (subject to configurable 14-day retention)."""

    __tablename__ = "orderbook_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(128), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    yes_bids_json: Mapped[str] = mapped_column(Text, default="[]")
    no_bids_json: Mapped[str] = mapped_column(Text, default="[]")
    yes_best_bid: Mapped[float | None] = mapped_column(Float, nullable=True)
    yes_best_ask: Mapped[float | None] = mapped_column(Float, nullable=True)
    no_best_bid: Mapped[float | None] = mapped_column(Float, nullable=True)
    no_best_ask: Mapped[float | None] = mapped_column(Float, nullable=True)
    spread: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    volume_fp: Mapped[float] = mapped_column(Float, default=0.0)

    __table_args__ = (Index("ix_ob_ticker_ts", "ticker", "ts"),)


class PublicTrade(Base):
    """Permanent public trade tape."""

    __tablename__ = "public_trades"

    trade_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    ticker: Mapped[str] = mapped_column(String(128), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    yes_price: Mapped[float] = mapped_column(Float)
    no_price: Mapped[float] = mapped_column(Float)
    count: Mapped[float] = mapped_column(Float)
    taker_side: Mapped[str] = mapped_column(String(16), default="")

    __table_args__ = (Index("ix_trades_ticker_ts", "ticker", "ts"),)


class ProxyTick(Base):
    """Raw 1s underlying proxy index + perp feed ticks (subject to 14-day retention)."""

    __tablename__ = "proxy_ticks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    coin: Mapped[str] = mapped_column(String(32), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    proxy_price: Mapped[float] = mapped_column(Float)
    perp_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    perp_venue: Mapped[str] = mapped_column(String(32), default="")
    perp_basis: Mapped[float] = mapped_column(Float, default=0.0)
    venues_used: Mapped[int] = mapped_column(Integer, default=0)
    staleness_s: Mapped[float] = mapped_column(Float, default=0.0)

    __table_args__ = (Index("ix_proxy_coin_ts", "coin", "ts"),)


class ModelOutput(Base):
    __tablename__ = "model_outputs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(128), index=True)
    series_ticker: Mapped[str] = mapped_column(String(64), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    seconds_remaining: Mapped[float] = mapped_column(Float)
    proxy_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    target_k: Mapped[float | None] = mapped_column(Float, nullable=True)
    sigma: Mapped[float] = mapped_column(Float, default=0.0)
    mu: Mapped[float] = mapped_column(Float, default=0.0)
    nu: Mapped[float] = mapped_column(Float, default=6.0)
    p_model: Mapped[float] = mapped_column(Float)
    p_mkt: Mapped[float] = mapped_column(Float)
    p_star: Mapped[float] = mapped_column(Float)
    n_eff: Mapped[float] = mapped_column(Float, default=10.0)
    imbalance: Mapped[float] = mapped_column(Float, default=0.0)
    flow30: Mapped[float] = mapped_column(Float, default=0.0)
    flow120: Mapped[float] = mapped_column(Float, default=0.0)
    perp_basis: Mapped[float] = mapped_column(Float, default=0.0)
    perp_ret5: Mapped[float] = mapped_column(Float, default=0.0)
    btc_ret5: Mapped[float] = mapped_column(Float, default=0.0)
    btc_ret30: Mapped[float] = mapped_column(Float, default=0.0)
    kappa: Mapped[float] = mapped_column(Float, default=1.0)
    model_version: Mapped[str] = mapped_column(String(64), default="champion_v1")
    expected_log_growth: Mapped[float] = mapped_column(Float, default=0.0)


class DecisionRecord(Base):
    __tablename__ = "decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    ticker: Mapped[str] = mapped_column(String(128), index=True)
    action_type: Mapped[str] = mapped_column(String(32))
    side: Mapped[str] = mapped_column(String(16), default="")
    contracts: Mapped[float] = mapped_column(Float, default=0.0)
    limit_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    expected_log_growth: Mapped[float] = mapped_column(Float, default=0.0)
    kappa: Mapped[float] = mapped_column(Float, default=1.0)
    model_version: Mapped[str] = mapped_column(String(64), default="champion_v1")
    reason: Mapped[str] = mapped_column(Text, default="")
    estimated: Mapped[bool] = mapped_column(Boolean, default=False)
    details_json: Mapped[str] = mapped_column(Text, default="{}")


class PaperFill(Base):
    __tablename__ = "paper_fills"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[str] = mapped_column(String(64), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    decision_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ticker: Mapped[str] = mapped_column(String(128), index=True)
    series_ticker: Mapped[str] = mapped_column(String(64), index=True)
    side: Mapped[str] = mapped_column(String(16))
    action: Mapped[str] = mapped_column(String(16))  # buy / sell
    execution_type: Mapped[str] = mapped_column(String(16))  # taker / maker / combo
    contracts: Mapped[float] = mapped_column(Float)
    price: Mapped[float] = mapped_column(Float)
    fee: Mapped[float] = mapped_column(Float, default=0.0)
    realized_pnl: Mapped[float] = mapped_column(Float, default=0.0)
    estimated: Mapped[bool] = mapped_column(Boolean, default=False)
    model_version: Mapped[str] = mapped_column(String(64), default="champion_v1")
    reason: Mapped[str] = mapped_column(Text, default="")


class SettlementRecord(Base):
    __tablename__ = "settlements"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    series_ticker: Mapped[str] = mapped_column(String(64), index=True)
    settled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    result: Mapped[str] = mapped_column(String(16))  # yes / no
    official_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    proxy_60s_avg: Mapped[float | None] = mapped_column(Float, nullable=True)
    basis_error: Mapped[float | None] = mapped_column(Float, nullable=True)
    payout: Mapped[float] = mapped_column(Float, default=0.0)
    realized_pnl: Mapped[float] = mapped_column(Float, default=0.0)
    window_log_return: Mapped[float] = mapped_column(Float, default=0.0)
    estimated: Mapped[bool] = mapped_column(Boolean, default=False)


class ComboRecord(Base):
    __tablename__ = "combos"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    legs_json: Mapped[str] = mapped_column(Text)
    contracts: Mapped[float] = mapped_column(Float)
    entry_price: Mapped[float] = mapped_column(Float)
    current_exit_value: Mapped[float] = mapped_column(Float, default=0.0)
    markup_v: Mapped[float] = mapped_column(Float, default=0.10)
    status: Mapped[str] = mapped_column(String(16), default="open")
    payout: Mapped[float] = mapped_column(Float, default=0.0)
    realized_pnl: Mapped[float] = mapped_column(Float, default=0.0)
    estimated: Mapped[bool] = mapped_column(Boolean, default=True)


class ComboQuoteInput(Base):
    __tablename__ = "combo_quote_inputs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    legs_json: Mapped[str] = mapped_column(Text)
    model_fair_prob: Mapped[float] = mapped_column(Float)
    observed_price: Mapped[float] = mapped_column(Float)
    implied_v: Mapped[float] = mapped_column(Float)


class PortfolioSnapshot(Base):
    __tablename__ = "portfolio_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    cash: Mapped[float] = mapped_column(Float)
    open_value_bid: Mapped[float] = mapped_column(Float)
    total_equity_singles: Mapped[float] = mapped_column(Float)
    total_equity_all: Mapped[float] = mapped_column(Float)
    realized_pnl_singles: Mapped[float] = mapped_column(Float)
    realized_pnl_all: Mapped[float] = mapped_column(Float)
    fees_paid: Mapped[float] = mapped_column(Float)
    kappa: Mapped[float] = mapped_column(Float, default=1.0)


class BotState(Base):
    __tablename__ = "bot_state"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value_json: Mapped[str] = mapped_column(Text, default="{}")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ModelRegistry(Base):
    __tablename__ = "model_registry"

    version: Mapped[str] = mapped_column(String(64), primary_key=True)
    role: Mapped[str] = mapped_column(String(32), default="challenger")  # champion / challenger / retired
    config_json: Mapped[str] = mapped_column(Text, default="{}")
    stats_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class PromotionLog(Base):
    __tablename__ = "promotion_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    old_champion: Mapped[str] = mapped_column(String(64))
    new_champion: Mapped[str] = mapped_column(String(64))
    shared_windows: Mapped[int] = mapped_column(Integer)
    p_value: Mapped[float] = mapped_column(Float)
    before_stats_json: Mapped[str] = mapped_column(Text, default="{}")
    after_stats_json: Mapped[str] = mapped_column(Text, default="{}")


class DailyDigest(Base):
    __tablename__ = "daily_digests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    date_str: Mapped[str] = mapped_column(String(16), unique=True, index=True)
    summary_text: Mapped[str] = mapped_column(Text)
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AnomalyLog(Base):
    __tablename__ = "anomaly_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    category: Mapped[str] = mapped_column(String(64))
    severity: Mapped[str] = mapped_column(String(16), default="warning")
    message: Mapped[str] = mapped_column(Text)
    summary: Mapped[str] = mapped_column(Text, default="")
