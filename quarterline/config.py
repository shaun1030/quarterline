"""Application configuration loaded exclusively from environment variables."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "sqlite+aiosqlite:///./data/quarterline.db"
    starting_bankroll: float = 500.0
    dashboard_password: str = "quarterline"

    # Kalshi public REST (no auth key is ever used)
    kalshi_base_url: str = "https://external-api.kalshi.com/trade-api/v2"
    kalshi_fallback_url: str = "https://api.elections.kalshi.com/trade-api/v2"

    # Simulator latency in seconds (measured RTT ~0.04s + 1s poll + 0.46s pessimistic margin)
    sim_latency_seconds: float = 1.5
    fee_rounding_precision: float = 0.01  # $0.01 conservative whole-cent ceil (matches published table)

    # Retention for raw 1s snapshots and proxy ticks (compact for 256 MB Northflank Sandbox)
    raw_retention_days: int = 3

    # Optional LLM API (non-decision tasks only)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    # Optimizer & governance (1000 scenarios default fits comfortably in 0.1 vCPU / 256MB Free Sandbox)
    num_scenarios: int = 1000
    decision_interval_seconds: float = 2.0
    combo_initial_markup: float = 0.10
    promotion_min_windows: int = 200
    promotion_p_value: float = 0.05

    # Discovery & polling intervals
    discovery_interval_seconds: int = 600
    poll_interval_long_seconds: float = 30.0
    poll_interval_early_seconds: float = 5.0
    poll_interval_late_seconds: float = 1.0
    long_window_threshold_seconds: float = 1800.0
    late_window_threshold_seconds: float = 120.0

    # Multi-Category Universe toggles (v1: focus on high-edge categories, retire 15m crypto churn by default)
    enable_15m_crypto: bool = False
    enable_weather: bool = True
    enable_crypto_daily: bool = True
    enable_financials: bool = True
    enable_sports: bool = True
    enable_structural_arb: bool = True
    max_horizon_hours: float = 48.0
    max_active_markets: int = 60

    @property
    def async_database_url(self) -> str:
        url = self.database_url.strip()
        if url.startswith("postgres://"):
            return url.replace("postgres://", "postgresql+psycopg://", 1)
        if url.startswith("postgresql://") and "+asyncpg" not in url and "+psycopg" not in url:
            return url.replace("postgresql://", "postgresql+psycopg://", 1)
        if url.startswith("postgresql+asyncpg://") and "sslmode=" in url:
            return url.replace("postgresql+asyncpg://", "postgresql+psycopg://", 1)
        return url


settings = Settings()
