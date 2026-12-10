"""Fetch live QUARTERLINE performance, health, calibration, and trade diagnostics from Northflank."""

from __future__ import annotations

import json
import os
import ssl
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        cleaned = v.strip().strip("\"'‘’“”")
        os.environ.setdefault(k.strip(), cleaned)


def _login_token(base_url: str, password: str, ctx: ssl.SSLContext) -> str:
    if not password:
        return ""
    url = f"{base_url.rstrip('/')}/api/auth/login"
    body = json.dumps({"password": password}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=20, context=ctx) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
        return str(payload.get("token", ""))


def _get_json(base_url: str, endpoint: str, token: str, password: str, ctx: ssl.SSLContext) -> Any:
    sep = "&" if "?" in endpoint else "?"
    url = f"{base_url.rstrip('/')}{endpoint}" + (f"{sep}token={token}" if token else "")
    req = urllib.request.Request(url)
    if not token and password:
        req.add_header("X-Dashboard-Password", password)
    with urllib.request.urlopen(req, timeout=20, context=ctx) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_iso(ts: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def main() -> int:
    _load_env_file(ROOT / ".env.reviewer")
    _load_env_file(ROOT / ".env")

    base_url = os.environ.get("QUARTERLINE_DASHBOARD_URL", "").strip()
    password = os.environ.get("QUARTERLINE_DASHBOARD_PASSWORD", os.environ.get("DASHBOARD_PASSWORD", "")).strip()

    if not base_url:
        print(
            json.dumps(
                {
                    "error": "QUARTERLINE_DASHBOARD_URL is not configured.",
                    "hint": "Create .env.reviewer with QUARTERLINE_DASHBOARD_URL and QUARTERLINE_DASHBOARD_PASSWORD.",
                },
                indent=2,
            )
        )
        return 2

    endpoints = {
        "portfolio_1d": "/api/portfolio?range_key=1D",
        "portfolio_all": "/api/portfolio?range_key=ALL",
        "history": "/api/history",
        "performance": "/api/performance",
        "calibration": "/api/calibration",
        "bandit": "/api/bandit",
        "health": "/api/health",
        "activity": "/api/activity?limit=50",
    }

    ctx = _ssl_context()
    data: dict[str, Any] = {}
    errors: dict[str, str] = {}
    token = ""
    try:
        token = _login_token(base_url, password, ctx)
    except Exception as exc:
        errors["login"] = str(exc)

    for key, ep in endpoints.items():
        try:
            data[key] = _get_json(base_url, ep, token, password, ctx)
        except urllib.error.HTTPError as exc:
            errors[key] = f"HTTP {exc.code}: {exc.reason}"
        except Exception as exc:
            errors[key] = str(exc)

    now = datetime.now(timezone.utc)
    hist_rows = data.get("history", {}).get("rows", [])

    def _window_stats(hours: float) -> dict[str, Any]:
        cutoff = now - timedelta(hours=hours)
        by_series: dict[str, dict[str, float]] = defaultdict(lambda: {"fills": 0, "fees": 0.0, "pnl": 0.0})
        by_price_bucket: dict[str, dict[str, float]] = defaultdict(lambda: {"fills": 0, "fees": 0.0, "pnl": 0.0})
        seen_settled_tickers: set[str] = set()
        total_fills = 0
        total_fees = 0.0
        total_pnl = 0.0
        wins = 0
        losses = 0

        for r in hist_rows:
            dt = _parse_iso(str(r.get("ts", "")))
            if not dt or dt < cutoff:
                continue
            total_fills += 1
            fee = float(r.get("fee", 0.0) or 0.0)
            total_fees += fee
            st = str(r.get("series_ticker", "UNKNOWN"))
            by_series[st]["fills"] += 1
            by_series[st]["fees"] += fee

            price = float(r.get("price", 0.5) or 0.5)
            bucket = "<10c" if price < 0.10 else "10-30c" if price < 0.30 else "30-70c" if price <= 0.70 else "70-90c" if price <= 0.90 else ">90c"
            by_price_bucket[bucket]["fills"] += 1
            by_price_bucket[bucket]["fees"] += fee

            tkr = str(r.get("ticker", ""))
            action = str(r.get("action", ""))
            pnl = float(r.get("realized_pnl", 0.0) or 0.0)
            if action == "sell":
                total_pnl += pnl
                by_series[st]["pnl"] += pnl
                by_price_bucket[bucket]["pnl"] += pnl
            elif r.get("result") not in (None, "", "open") and tkr not in seen_settled_tickers:
                seen_settled_tickers.add(tkr)
                total_pnl += pnl
                by_series[st]["pnl"] += pnl
                by_price_bucket[bucket]["pnl"] += pnl
                if pnl > 0:
                    wins += 1
                elif pnl < 0:
                    losses += 1

        return {
            "hours": hours,
            "fills": total_fills,
            "settled_markets": len(seen_settled_tickers),
            "wins": wins,
            "losses": losses,
            "net_pnl": round(total_pnl, 2),
            "fees": round(total_fees, 2),
            "by_series": {k: {mk: round(mv, 2) for mk, mv in v.items()} for k, v in by_series.items()},
            "by_price_bucket": {k: {mk: round(mv, 2) for mk, mv in v.items()} for k, v in by_price_bucket.items()},
        }

    port = data.get("portfolio_1d", {})
    port_all = data.get("portfolio_all", {})
    bandit = data.get("bandit", {})
    health = data.get("health", {})
    cal = data.get("calibration", {})

    summary = {
        "fetched_at_utc": now.isoformat(),
        "dashboard_url": base_url,
        "fetch_errors": errors,
        "portfolio": {
            "equity_singles": port.get("equity_singles"),
            "cash": port.get("cash"),
            "open_positions_value": port.get("open_positions_value"),
            "day_change": port.get("day_change"),
            "day_change_pct": port.get("day_change_pct"),
            "all_time_change": port_all.get("day_change"),
            "realized_pnl_singles": port.get("realized_pnl_singles"),
            "fees_paid": port.get("fees_paid"),
            "win_rate": port.get("win_rate"),
            "wins": port.get("wins"),
            "losses": port.get("losses"),
            "active_kappa": port.get("kappa"),
            "open_positions_count": len(port.get("open_positions", [])),
            "open_positions": port.get("open_positions", []),
            "equity_curve_1d_points": len(port.get("equity_curve", [])),
        },
        "history_totals": {
            "total_trades": data.get("history", {}).get("total_trades"),
            "taker_trades": data.get("history", {}).get("taker_trades"),
            "maker_trades": data.get("history", {}).get("maker_trades"),
            "combo_trades": data.get("history", {}).get("combo_trades"),
        },
        "recent_6h": _window_stats(6.0),
        "recent_24h": _window_stats(24.0),
        "performance": data.get("performance", {}),
        "bandit": {
            "active_kappa": bandit.get("active_kappa"),
            "champion_version": bandit.get("champion_version"),
            "arms": bandit.get("arms"),
            "quant_desk": bandit.get("quant_desk"),
        },
        "calibration": cal,
        "health": health,
        "recent_activity_sample": data.get("activity", {}).get("events", [])[:15],
    }

    print(json.dumps(summary, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
