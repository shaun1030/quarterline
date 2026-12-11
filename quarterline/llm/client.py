"""Section 4.1: Async OpenAI-compatible LLM helper with timeouts and graceful template fallbacks.

Real-time trading decisions NEVER wait on or call any LLM.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from quarterline.config import settings


class AsyncLLMHelper:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 8.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.base_url = base_url if base_url is not None else settings.llm_base_url
        self.model = model if model is not None else settings.llm_model
        self.timeout_s = timeout_s
        self.last_status: str = "unconfigured" if not self.api_key else "ready"
        self._client: Any = None
        self._auth_disabled: bool = False

    def _get_client(self) -> Any:
        if not self.api_key or self._auth_disabled:
            return None
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url or None,
                timeout=self.timeout_s,
            )
        return self._client

    async def _complete(self, system: str, user: str, max_tokens: int = 180) -> str | None:
        if self._auth_disabled:
            self.last_status = "disabled_auth_error"
            return None
        client = self._get_client()
        if client is None:
            self.last_status = "fallback_no_key"
            return None
        try:
            resp = await asyncio.wait_for(
                client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_tokens=max_tokens,
                    temperature=0.2,
                ),
                timeout=self.timeout_s,
            )
            self.last_status = "ok"
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            err_name = type(exc).__name__
            if err_name in ("AuthenticationError", "PermissionDeniedError"):
                self._auth_disabled = True
                self.last_status = "disabled_auth_error"
            else:
                self.last_status = f"error:{err_name}"
            return None

    async def narrate_trade(
        self,
        *,
        ticker: str,
        action_desc: str,
        p_model: float,
        p_mkt: float,
        p_star: float,
        n_eff: float,
        contracts: float,
        price: float,
        expected_log_growth: float,
    ) -> str:
        fallback = (
            f"{action_desc} {contracts:.2f} contracts of {ticker} at ${price:.3f}: "
            f"pooled p*={p_star:.1%} (model {p_model:.1%}, mkt {p_mkt:.1%}, n_eff={n_eff:.0f}) "
            f"for +{expected_log_growth * 100:.3f}% expected log growth."
        )
        text = await self._complete(
            "You are QUARTERLINE's concise quantitative trade narrator. Explain the trade in 1-2 plain-English sentences using the exact numbers provided.",
            f"Ticker: {ticker}, Action: {action_desc}, Contracts: {contracts:.2f}, Price: {price:.4f}, "
            f"p_model: {p_model:.4f}, p_mkt: {p_mkt:.4f}, p_star: {p_star:.4f}, n_eff: {n_eff:.1f}, "
            f"expected_log_growth: {expected_log_growth:.6f}.",
            max_tokens=110,
        )
        return text or fallback

    async def write_daily_digest(self, metrics: dict[str, Any]) -> str:
        fallback = (
            f"Daily Digest ({metrics.get('date', 'today')}): Realized P&L ${metrics.get('realized_pnl', 0.0):+.2f}, "
            f"Fees ${metrics.get('fees_paid', 0.0):.2f}, Settled windows {metrics.get('settled_count', 0)}, "
            f"Win rate {metrics.get('win_rate', 0.0):.1%}, Active κ={metrics.get('kappa', 1.0):.2f}."
        )
        text = await self._complete(
            "You are QUARTERLINE's daily portfolio digest writer. Summarize P&L, best/worst series, calibration, maker vs taker performance, and promotions in 4-6 crisp sentences.",
            json.dumps(metrics, default=str),
            max_tokens=260,
        )
        return text or fallback

    async def parse_series_rules(
        self,
        rules_primary: str,
        rules_secondary: str,
        market_fields: dict[str, Any],
    ) -> dict[str, Any]:
        """Parse novel series rules into validated JSON; returns validated=False on any mismatch."""
        text = await self._complete(
            "Extract Kalshi 15m series rules into strict JSON with keys: underlying (string|null), "
            "settlement_index (string|null), averaging_method (string), tie_rule ('greater_or_equal'|'greater'). Return JSON only.",
            f"rules_primary: {rules_primary}\nrules_secondary: {rules_secondary}\nstrike_type: {market_fields.get('strike_type')}",
            max_tokens=160,
        )
        if not text:
            return {"validated": False}
        try:
            cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            parsed = json.loads(cleaned)
            required = {"underlying", "settlement_index", "averaging_method", "tie_rule"}
            if not required.issubset(parsed.keys()):
                return {"validated": False}
            # Cross-validate tie rule against API strike_type when present
            api_st = market_fields.get("strike_type")
            if api_st and parsed["tie_rule"] != api_st:
                return {"validated": False}
            parsed["validated"] = True
            return parsed
        except Exception:
            return {"validated": False}

    async def summarize_anomalies(self, logs: list[dict[str, Any]]) -> str:
        if not logs:
            return "No feed outages, API errors, or settlement delays recorded."
        fallback = f"{len(logs)} operational events logged (latest: {logs[-1].get('category')}: {logs[-1].get('message')})."
        text = await self._complete(
            "Group and summarize these operational error/outage logs into 2-3 concise bullet points.",
            json.dumps(logs[-30:], default=str),
            max_tokens=160,
        )
        return text or fallback
