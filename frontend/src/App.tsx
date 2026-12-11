import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowLeft,
  BarChart3,
  BookOpen,
  Download,
  Gauge,
  HeartPulse,
  Layers,
  ListChecks,
  Lock,
  Moon,
  Radio,
  Sun,
  TrendingUp,
  Wallet,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiFetch, fmtCents, fmtCountdown, fmtUsd } from "./api";
import LiveEquityChart, { LivePoint } from "./LiveEquityChart";

type TabKey =
  | "portfolio"
  | "markets"
  | "activity"
  | "history"
  | "combos"
  | "performance"
  | "calibration"
  | "bandit"
  | "health"
  | "digests";

function Sparkline({ data, positive }: { data: number[]; positive: boolean }) {
  if (!data || data.length < 2) return <div className="w-16 h-6 opacity-30 text-[10px]">—</div>;
  const min = Math.min(...data);
  const max = Math.max(...data);
  const span = Math.max(max - min, 0.001);
  const pts = data
    .map((v, i) => `${(i / (data.length - 1)) * 64},${22 - ((v - min) / span) * 18}`)
    .join(" ");
  return (
    <svg width="64" height="24" className="overflow-visible">
      <polyline
        fill="none"
        stroke={positive ? "#00C853" : "#FF5252"}
        strokeWidth="1.8"
        points={pts}
      />
    </svg>
  );
}

export default function App() {
  const [dark, setDark] = useState(true);
  const [authed, setAuthed] = useState<boolean | null>(null);
  const [password, setPassword] = useState("");
  const [authError, setAuthError] = useState("");

  const [tab, setTab] = useState<TabKey>("portfolio");
  const [selectedTicker, setSelectedTicker] = useState<string | null>(null);
  const [rangeKey, setRangeKey] = useState<"LIVE" | "1H" | "1D" | "1W" | "1M" | "ALL">("1D");
  const [includeCombos, setIncludeCombos] = useState(false);
  const [liveConnected, setLiveConnected] = useState(false);
  const [flashClass, setFlashClass] = useState("");
  const prevEquityRef = useRef<number | null>(null);

  // Continuous 60 FPS canvas LIVE chart buffer (2-minute rolling window)
  const LIVE_WINDOW_MS = 2 * 60 * 1000;
  const [livePoints, setLivePoints] = useState<LivePoint[]>([]);
  const liveSeededRef = useRef<boolean>(false);

  const [portfolio, setPortfolio] = useState<any>(null);
  const [markets, setMarkets] = useState<any[]>([]);
  const [marketDetail, setMarketDetail] = useState<any>(null);
  const [activity, setActivity] = useState<any[]>([]);
  const [historyRows, setHistoryRows] = useState<any[]>([]);
  const [historyStats, setHistoryStats] = useState<{ total_trades: number; taker_trades: number; maker_trades: number; combo_trades: number }>({
    total_trades: 0,
    taker_trades: 0,
    maker_trades: 0,
    combo_trades: 0,
  });
  const [historyFilter, setHistoryFilter] = useState("");
  const [marketCatFilter, setMarketCatFilter] = useState<string>("All");
  const [combosData, setCombosData] = useState<any>(null);
  const [perfData, setPerfData] = useState<any>(null);
  const [calData, setCalData] = useState<any>(null);
  const [banditData, setBanditData] = useState<any>(null);
  const [healthData, setHealthData] = useState<any>(null);
  const [digestsData, setDigestsData] = useState<any[]>([]);

  // Combo real-quote form state
  const [qLeg1, setQLeg1] = useState("");
  const [qLeg2, setQLeg2] = useState("");
  const [qFair, setQFair] = useState("0.25");
  const [qObs, setQObs] = useState("0.28");
  const [qMsg, setQMsg] = useState("");

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  useEffect(() => {
    apiFetch<{ authenticated: boolean }>("/api/auth/status")
      .then((r) => setAuthed(r.authenticated))
      .catch(() => setAuthed(false));
  }, []);

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError("");
    try {
      await apiFetch("/api/auth/login", { method: "POST", body: JSON.stringify({ password }) });
      setAuthed(true);
    } catch {
      setAuthError("Invalid dashboard password.");
    }
  };

  const seedLiveBuffer = (p: any) => {
    const now = Date.now();
    const cutoff = now - LIVE_WINDOW_MS;
    const raw: any[] = p?.equity_curve || [];
    const parsed: LivePoint[] = raw
      .map((pt) => ({
        tsMs: new Date(pt.ts).getTime(),
        equity_singles: Number(pt.equity_singles),
        equity_all: Number(pt.equity_all),
      }))
      .filter((pt) => !Number.isNaN(pt.tsMs))
      .sort((a, b) => a.tsMs - b.tsMs);

    const eqS = Number(p.equity_singles);
    const eqA = Number(p.equity_all);
    const seeded: LivePoint[] = [];

    const prior = parsed.filter((pt) => pt.tsMs <= cutoff);
    const inWindow = parsed.filter((pt) => pt.tsMs > cutoff && pt.tsMs <= now);
    const anchorEqS = prior.length > 0 ? prior[prior.length - 1].equity_singles : inWindow.length > 0 ? inWindow[0].equity_singles : eqS;
    const anchorEqA = prior.length > 0 ? prior[prior.length - 1].equity_all : inWindow.length > 0 ? inWindow[0].equity_all : eqA;

    seeded.push({ tsMs: cutoff, equity_singles: anchorEqS, equity_all: anchorEqA });
    for (const pt of inWindow) seeded.push(pt);
    seeded.push({ tsMs: now, equity_singles: eqS, equity_all: eqA });

    setLivePoints(seeded);
    liveSeededRef.current = true;
  };

  // Live SSE stream with automatic polling fallback
  useEffect(() => {
    if (!authed) return;
    let es: EventSource | null = null;
    let pollTimer: any = null;
    if (rangeKey === "LIVE") {
      liveSeededRef.current = false;
    }

    const handlePortfolioUpdate = (p: any) => {
      const nextEq = p.equity_singles;
      if (prevEquityRef.current !== null && nextEq !== prevEquityRef.current) {
        setFlashClass(nextEq > prevEquityRef.current ? "flash-up" : "flash-down");
        setTimeout(() => setFlashClass(""), 700);
      }
      prevEquityRef.current = nextEq;
      setPortfolio(p);

      if (rangeKey === "LIVE") {
        if (!liveSeededRef.current) {
          seedLiveBuffer(p);
        } else {
          const now = Date.now();
          const eqS = Number(p.equity_singles);
          const eqA = Number(p.equity_all);
          setLivePoints((prev) => {
            const last = prev[prev.length - 1];
            const changed = !last || last.equity_singles !== eqS || last.equity_all !== eqA;
            if (!changed && last && now - last.tsMs < 3000) {
              return prev;
            }
            const keepCutoff = now - LIVE_WINDOW_MS - 30_000;
            const next = [...prev, { tsMs: now, equity_singles: eqS, equity_all: eqA }];
            const firstKeep = next.findIndex((pt) => pt.tsMs >= keepCutoff);
            return firstKeep > 1 ? next.slice(firstKeep - 1) : next;
          });
        }
      }
    };

    const loadInitial = async () => {
      try {
        const [p, m] = await Promise.all([
          apiFetch<any>(`/api/portfolio?range_key=${rangeKey}`),
          apiFetch<any>("/api/markets?sort=next_to_close"),
        ]);
        handlePortfolioUpdate(p);
        setMarkets(m.markets || []);
      } catch {}
    };
    loadInitial();

    try {
      es = new EventSource(`/api/stream?range_key=${rangeKey}`);
      es.onopen = () => setLiveConnected(true);
      es.onmessage = (ev) => {
        try {
          const parsed = JSON.parse(ev.data);
          if (parsed.portfolio) handlePortfolioUpdate(parsed.portfolio);
          if (parsed.markets) setMarkets(parsed.markets);
        } catch {}
      };
      es.onerror = () => {
        setLiveConnected(false);
        es?.close();
        if (!pollTimer) pollTimer = setInterval(loadInitial, rangeKey === "LIVE" ? 1500 : 3000);
      };
    } catch {
      pollTimer = setInterval(loadInitial, rangeKey === "LIVE" ? 1500 : 3000);
    }

    return () => {
      es?.close();
      if (pollTimer) clearInterval(pollTimer);
    };
  }, [authed, rangeKey]);

  // Fetch tab-specific data on navigation
  useEffect(() => {
    if (!authed) return;
    if (selectedTicker) {
      const loadM = () => apiFetch<any>(`/api/markets/${encodeURIComponent(selectedTicker)}`).then(setMarketDetail).catch(() => {});
      loadM();
      const t = setInterval(loadM, 2000);
      return () => clearInterval(t);
    }
    if (tab === "activity") {
      const loadAct = () => apiFetch<any>("/api/activity").then((d) => setActivity(d.events || [])).catch(() => {});
      loadAct();
      const t = setInterval(loadAct, 2500);
      return () => clearInterval(t);
    }
    if (tab === "history") {
      const loadHist = () =>
        apiFetch<any>("/api/history")
          .then((d) => {
            setHistoryRows(d.rows || []);
            setHistoryStats({
              total_trades: d.total_trades ?? (d.rows || []).length,
              taker_trades: d.taker_trades ?? 0,
              maker_trades: d.maker_trades ?? 0,
              combo_trades: d.combo_trades ?? 0,
            });
          })
          .catch(() => {});
      loadHist();
      const t = setInterval(loadHist, 2500);
      return () => clearInterval(t);
    }
    if (tab === "combos") apiFetch<any>("/api/combos").then(setCombosData).catch(() => {});
    if (tab === "performance") apiFetch<any>("/api/performance").then(setPerfData).catch(() => {});
    if (tab === "calibration") apiFetch<any>("/api/calibration").then(setCalData).catch(() => {});
    if (tab === "bandit") apiFetch<any>("/api/bandit").then(setBanditData).catch(() => {});
    if (tab === "health") apiFetch<any>("/api/health").then(setHealthData).catch(() => {});
    if (tab === "digests") apiFetch<any>("/api/digests").then((d) => setDigestsData(d.digests || [])).catch(() => {});
  }, [authed, tab, selectedTicker]);

  const displayedEquity = useMemo(() => {
    if (!portfolio) return 500;
    return includeCombos ? portfolio.equity_all : portfolio.equity_singles;
  }, [portfolio, includeCombos]);

  const submitComboQuote = async (e: React.FormEvent) => {
    e.preventDefault();
    setQMsg("");
    try {
      const res = await apiFetch<any>("/api/combos/quote", {
        method: "POST",
        body: JSON.stringify({
          legs: [
            { ticker: qLeg1.trim() || "LEG1", side: "yes" },
            { ticker: qLeg2.trim() || "LEG2", side: "yes" },
          ],
          model_fair_prob: parseFloat(qFair),
          observed_price: parseFloat(qObs),
        }),
      });
      setQMsg(`Updated markup v -> ${(res.updated_markup_v * 100).toFixed(2)}% (implied ${(res.implied_v * 100).toFixed(2)}%)`);
      apiFetch<any>("/api/combos").then(setCombosData);
    } catch {
      setQMsg("Failed to record quote. Check numeric inputs.");
    }
  };

  if (authed === null) {
    return <div className="min-h-screen flex items-center justify-center text-zinc-400">Loading QUARTERLINE…</div>;
  }

  if (!authed) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-zinc-950 p-4">
        <form onSubmit={handleLogin} className="w-full max-w-sm rounded-2xl border border-zinc-800 bg-zinc-900 p-6 shadow-2xl">
          <div className="flex items-center justify-between mb-4">
            <span className="text-xl font-bold tracking-tight text-white">QUARTERLINE</span>
            <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-amber-500/20 text-amber-300 border border-amber-500/40">
              PAPER TRADING
            </span>
          </div>
          <p className="text-xs text-zinc-400 mb-4">Enter your dashboard password to view your simulated multi-category portfolio.</p>
          <div className="relative mb-3">
            <Lock className="w-4 h-4 text-zinc-500 absolute left-3 top-3" />
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Dashboard password"
              className="w-full pl-9 pr-3 py-2 rounded-xl bg-zinc-950 border border-zinc-800 text-sm text-white focus:outline-none focus:border-emerald-500"
            />
          </div>
          {authError && <div className="text-xs text-red-400 mb-3">{authError}</div>}
          <button type="submit" className="w-full py-2.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-zinc-950 font-semibold text-sm transition">
            Unlock Portfolio
          </button>
        </form>
      </div>
    );
  }

  const navItems: { key: TabKey; label: string; icon: any }[] = [
    { key: "portfolio", label: "Portfolio", icon: Wallet },
    { key: "markets", label: "Markets", icon: TrendingUp },
    { key: "activity", label: "Activity", icon: Activity },
    { key: "history", label: "History", icon: ListChecks },
    { key: "combos", label: "Combos", icon: Layers },
    { key: "performance", label: "Performance", icon: BarChart3 },
    { key: "calibration", label: "Calibration", icon: Gauge },
    { key: "bandit", label: "Bandit & Models", icon: Radio },
    { key: "health", label: "Health", icon: HeartPulse },
    { key: "digests", label: "Digests", icon: BookOpen },
  ];

  const marketCategoryCounts = markets.reduce((acc: Record<string, number>, m) => {
    const cat = m.category || "Other";
    acc[cat] = (acc[cat] || 0) + 1;
    return acc;
  }, {});
  const marketCategories = [
    "All",
    ...["Weather", "Sports", "Crypto (Hourly/Daily)", "Financials", "Crypto (15m)", "Other"].filter(
      (c) => ["Weather", "Sports", "Crypto (Hourly/Daily)", "Financials"].includes(c) || (marketCategoryCounts[c] || 0) > 0
    ),
  ];
  const filteredMarkets = marketCatFilter === "All" ? markets : markets.filter((m) => (m.category || "Other") === marketCatFilter);
  const groupedMarkets = filteredMarkets.reduce((acc: Record<string, any[]>, m) => {
    const k = m.coin || m.series_ticker;
    acc[k] = acc[k] || [];
    acc[k].push(m);
    return acc;
  }, {});

  return (
    <div className="min-h-screen bg-zinc-50 text-zinc-900 dark:bg-zinc-950 dark:text-zinc-100 flex flex-col md:flex-row">
      {/* Desktop Sidebar */}
      <aside className="hidden md:flex md:w-60 md:flex-col border-r border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950 p-4 sticky top-0 h-screen">
        <div className="mb-6">
          <div className="text-lg font-extrabold tracking-tight flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" />
            QUARTERLINE
          </div>
          <div className="mt-2 text-[10px] font-bold tracking-wide px-2 py-1 rounded-lg bg-amber-500/15 text-amber-600 dark:text-amber-300 border border-amber-500/30">
            PAPER TRADING, NOT REAL MONEY
          </div>
        </div>
        <nav className="space-y-1 flex-1 overflow-y-auto">
          {navItems.map(({ key, label, icon: Icon }) => (
            <button
              key={key}
              onClick={() => {
                setSelectedTicker(null);
                setTab(key);
              }}
              className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm font-medium transition ${
                tab === key && !selectedTicker
                  ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                  : "text-zinc-600 dark:text-zinc-400 hover:bg-zinc-100 dark:hover:bg-zinc-900"
              }`}
            >
              <Icon className="w-4 h-4" />
              {label}
            </button>
          ))}
        </nav>
        <div className="pt-3 border-t border-zinc-200 dark:border-zinc-800 flex items-center justify-between text-xs text-zinc-500">
          <span className="flex items-center gap-1.5">
            <span className={`w-2 h-2 rounded-full ${liveConnected ? "bg-emerald-500 animate-pulse" : "bg-zinc-500"}`} />
            {liveConnected ? "Live SSE" : "Polling"}
          </span>
          <button onClick={() => setDark(!dark)} className="p-1.5 rounded-lg hover:bg-zinc-100 dark:hover:bg-zinc-900">
            {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0 pb-20 md:pb-8">
        {/* Top Header */}
        <header className="sticky top-0 z-20 backdrop-blur bg-white/85 dark:bg-zinc-950/85 border-b border-zinc-200 dark:border-zinc-800 px-4 py-3 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="md:hidden font-extrabold tracking-tight text-base">QUARTERLINE</span>
            <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-600 dark:text-amber-300 border border-amber-500/30">
              PAPER TRADING, NOT REAL MONEY
            </span>
          </div>
          <div className="flex items-center gap-2">
            <span className={`text-[11px] flex items-center gap-1 ${liveConnected ? "text-emerald-500" : "text-zinc-400"}`}>
              <span className={`w-1.5 h-1.5 rounded-full ${liveConnected ? "bg-emerald-500 animate-pulse" : "bg-zinc-500"}`} />
              {liveConnected ? "LIVE" : "SYNC"}
            </span>
            <button onClick={() => setDark(!dark)} className="md:hidden p-1.5 rounded-lg bg-zinc-100 dark:bg-zinc-900">
              {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </header>

        <main className="p-4 md:p-6 max-w-6xl w-full mx-auto space-y-5">
          {/* LIVE MARKET DETAIL SCREEN */}
          {selectedTicker && marketDetail && (
            <div className="space-y-4">
              <button
                onClick={() => setSelectedTicker(null)}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-zinc-500 hover:text-zinc-900 dark:hover:text-white"
              >
                <ArrowLeft className="w-4 h-4" /> Back
              </button>
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="text-xs font-semibold text-emerald-500">{marketDetail.market.series_ticker} · {marketDetail.market.ticker}</div>
                  <h1 className="text-xl font-bold">{marketDetail.market.title}</h1>
                </div>
                <div className="text-right tabular-nums">
                  <div className="text-xs text-zinc-400">Time Remaining</div>
                  <div className="text-lg font-bold text-amber-400">{fmtCountdown(marketDetail.market.seconds_remaining)}</div>
                </div>
              </div>

              {marketDetail.settlement && (
                <div className="rounded-2xl border border-emerald-500/40 bg-emerald-500/10 p-4 flex items-center justify-between">
                  <div>
                    <div className="text-xs uppercase font-bold text-emerald-400">Official Kalshi Settlement</div>
                    <div className="text-lg font-bold">Result: {marketDetail.settlement.result.toUpperCase()} (Official: {marketDetail.settlement.official_value})</div>
                  </div>
                  <div className="text-right tabular-nums">
                    <div className="text-xs text-zinc-400">Settled P&L</div>
                    <div className={`text-lg font-bold ${marketDetail.settlement.realized_pnl >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                      {fmtUsd(marketDetail.settlement.realized_pnl, true)}
                    </div>
                  </div>
                </div>
              )}

              {/* Charts Row */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4">
                  <div className="text-xs font-semibold text-zinc-400 mb-2">YES Market Price (Bid / Ask / Mid)</div>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={marketDetail.price_chart}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                        <XAxis dataKey="ts" hide />
                        <YAxis domain={[0, 1]} tickFormatter={(v) => `${(v * 100).toFixed(0)}¢`} width={36} stroke="#71717a" fontSize={11} />
                        <Tooltip formatter={(v: any) => fmtCents(Number(v))} />
                        <Line type="monotone" dataKey="yes_mid" stroke="#00C853" strokeWidth={2} dot={false} />
                        <Line type="monotone" dataKey="yes_bid" stroke="#3f3f46" strokeWidth={1} dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-xs font-semibold text-zinc-400">
                      Underlying Proxy Index ({marketDetail.market.coin || "—"}) · Target K = {marketDetail.market.floor_strike ?? "—"}
                    </span>
                    <span className="text-[10px] text-amber-400">60s Avg Window Shaded</span>
                  </div>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={marketDetail.underlying_chart}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                        <XAxis dataKey="ts" hide />
                        <YAxis domain={["auto", "auto"]} width={58} stroke="#71717a" fontSize={11} />
                        <Tooltip />
                        {marketDetail.market.floor_strike && (
                          <ReferenceLine y={marketDetail.market.floor_strike} stroke="#f59e0b" strokeDasharray="4 4" />
                        )}
                        <Line type="monotone" dataKey="proxy_price" stroke="#38bdf8" strokeWidth={2} dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              {/* Bot's View + Orderbook */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4 space-y-3">
                  <div className="text-xs font-semibold text-zinc-400 uppercase">QUARTERLINE Brain View</div>
                  {marketDetail.bot_view ? (
                    <>
                      <div className="grid grid-cols-3 gap-2 tabular-nums">
                        <div className="p-2.5 rounded-xl bg-zinc-100 dark:bg-zinc-950">
                          <div className="text-[11px] text-zinc-400">p_model</div>
                          <div className="text-base font-bold">{(marketDetail.bot_view.p_model * 100).toFixed(1)}%</div>
                        </div>
                        <div className="p-2.5 rounded-xl bg-zinc-100 dark:bg-zinc-950">
                          <div className="text-[11px] text-zinc-400">p_mkt</div>
                          <div className="text-base font-bold">{(marketDetail.bot_view.p_mkt * 100).toFixed(1)}%</div>
                        </div>
                        <div className="p-2.5 rounded-xl bg-emerald-500/10 border border-emerald-500/30">
                          <div className="text-[11px] text-emerald-400">Pooled p*</div>
                          <div className="text-base font-bold text-emerald-400">{(marketDetail.bot_view.p_star * 100).toFixed(1)}%</div>
                        </div>
                      </div>
                      <div className="text-xs text-zinc-400 tabular-nums">
                        95% Posterior Band: {(marketDetail.bot_view.posterior_low * 100).toFixed(1)}% – {(marketDetail.bot_view.posterior_high * 100).toFixed(1)}% (n_eff={marketDetail.bot_view.n_eff}) · ΔE[ln W]: +{(marketDetail.bot_view.expected_log_growth * 100).toFixed(3)}%
                      </div>
                      <p className="text-xs text-zinc-300 bg-zinc-100 dark:bg-zinc-950 p-3 rounded-xl">
                        {marketDetail.bot_view.reason || "Monitoring live orderbook and proxy feed."}
                      </p>
                    </>
                  ) : (
                    <div className="text-xs text-zinc-500">Waiting for next decision tick…</div>
                  )}
                </div>

                {/* Orderbook Ladder */}
                <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4">
                  <div className="flex justify-between text-xs font-semibold text-zinc-400 mb-2">
                    <span>Orderbook Ladder (Bids)</span>
                    <span>Spread: {fmtCents(marketDetail.orderbook.spread)}</span>
                  </div>
                  <div className="grid grid-cols-2 gap-3 text-xs tabular-nums">
                    <div>
                      <div className="text-emerald-500 font-semibold mb-1">YES Bids</div>
                      {(marketDetail.orderbook.yes_bids || []).slice(0, 6).map(([p, q]: [number, number], idx: number) => (
                        <div key={idx} className="flex justify-between py-0.5 px-1.5 rounded bg-emerald-500/10 mb-1">
                          <span>{fmtCents(p)}</span>
                          <span className="text-zinc-400">{q.toFixed(0)}</span>
                        </div>
                      ))}
                    </div>
                    <div>
                      <div className="text-red-400 font-semibold mb-1">NO Bids</div>
                      {(marketDetail.orderbook.no_bids || []).slice(0, 6).map(([p, q]: [number, number], idx: number) => (
                        <div key={idx} className="flex justify-between py-0.5 px-1.5 rounded bg-red-500/10 mb-1">
                          <span>{fmtCents(p)}</span>
                          <span className="text-zinc-400">{q.toFixed(0)}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>

              {/* Bot Fills & Public Tape */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4">
                  <div className="text-xs font-semibold text-zinc-400 mb-2">Bot Fills on This Market</div>
                  {marketDetail.bot_fills.length === 0 ? (
                    <div className="text-xs text-zinc-500">No paper fills on this market yet.</div>
                  ) : (
                    <div className="space-y-1.5 text-xs tabular-nums">
                      {marketDetail.bot_fills.map((f: any, i: number) => (
                        <div key={i} className="flex justify-between py-1 border-b border-zinc-800/40">
                          <span className="font-medium">{f.execution_type.toUpperCase()} {f.action.toUpperCase()} {f.side.toUpperCase()} {f.contracts}</span>
                          <span>{fmtCents(f.price)} (fee {fmtUsd(f.fee)})</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
                <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4">
                  <div className="text-xs font-semibold text-zinc-400 mb-2">Recent Public Tape</div>
                  <div className="space-y-1 text-xs tabular-nums max-h-44 overflow-y-auto">
                    {(marketDetail.trades || []).slice(0, 15).map((t: any) => (
                      <div key={t.trade_id} className="flex justify-between text-zinc-400">
                        <span className={t.taker_side === "yes" ? "text-emerald-400" : "text-red-400"}>{t.taker_side.toUpperCase()}</span>
                        <span>{fmtCents(t.yes_price)}</span>
                        <span>{t.count.toFixed(1)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* PORTFOLIO HOME */}
          {!selectedTicker && tab === "portfolio" && portfolio && (() => {
            const isLive = rangeKey === "LIVE";
            const curveKey = includeCombos ? "equity_all" : "equity_singles";
            const curveData: any[] = isLive ? livePoints : (portfolio.equity_curve || []);
            const startVal = curveData.length > 0 ? Number(curveData[0][curveKey]) : Number(portfolio.starting_bankroll ?? 500);
            const rangeChange = displayedEquity - startVal;
            const rangeChangePct = startVal > 0 ? (rangeChange / startVal) * 100 : 0;
            const isUp = rangeChange >= 0;
            const strokeColor = isUp ? "#00C853" : "#FF5252";
            const displayedCash = includeCombos ? (portfolio.cash_all ?? portfolio.cash) : portfolio.cash;
            const displayedOpen = includeCombos ? (portfolio.open_positions_value_all ?? portfolio.open_positions_value) : portfolio.open_positions_value;

            const fmtAxisTime = (val: string | number) => {
              const d = new Date(val);
              if (Number.isNaN(d.getTime())) return "";
              return rangeKey === "1H" || rangeKey === "1D"
                ? d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
                : d.toLocaleDateString([], { month: "short", day: "numeric" });
            };

            return (
            <div className="space-y-5">
              <div className={`rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-5 ${flashClass}`}>
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="text-xs font-medium text-zinc-400 flex items-center gap-2">
                      <span>Portfolio Value (Bid-Marked)</span>
                      {isLive && (
                        <span className="inline-flex items-center gap-1 text-[10px] font-bold px-1.5 py-0.5 rounded-full bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">
                          <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                          LIVE
                        </span>
                      )}
                    </div>
                    <div className="text-4xl font-extrabold tracking-tight tabular-nums mt-1">
                      {fmtUsd(displayedEquity)}
                    </div>
                    <div className={`text-sm font-semibold tabular-nums mt-1 ${isUp ? "text-emerald-500" : "text-red-500"}`}>
                      {fmtUsd(rangeChange, true)} ({rangeChangePct >= 0 ? "+" : ""}{rangeChangePct.toFixed(2)}%) {isLive ? "LIVE (2m)" : rangeKey}
                    </div>
                  </div>
                  <div className="flex items-center gap-1 p-1 rounded-xl bg-zinc-100 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 text-xs">
                    <button
                      onClick={() => setIncludeCombos(false)}
                      className={`px-3 py-1.5 rounded-lg font-medium ${!includeCombos ? "bg-emerald-500 text-zinc-950" : "text-zinc-400"}`}
                    >
                      Singles Only
                    </button>
                    <button
                      onClick={() => setIncludeCombos(true)}
                      className={`px-3 py-1.5 rounded-lg font-medium ${includeCombos ? "bg-amber-400 text-zinc-950" : "text-zinc-400"}`}
                    >
                      Singles + Combos (Est.)
                    </button>
                  </div>
                </div>

                <div className="h-60 mt-4">
                  {isLive ? (
                    <LiveEquityChart
                      points={livePoints}
                      currentValue={displayedEquity}
                      includeCombos={includeCombos}
                      isUp={isUp}
                      windowMs={LIVE_WINDOW_MS}
                    />
                  ) : (
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={curveData} margin={{ top: 10, right: 14, left: 0, bottom: 0 }}>
                        <defs>
                          <linearGradient id="eqGrad" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="5%" stopColor={strokeColor} stopOpacity={0.32} />
                            <stop offset="95%" stopColor={strokeColor} stopOpacity={0} />
                          </linearGradient>
                        </defs>
                        <XAxis
                          dataKey="ts"
                          tickFormatter={fmtAxisTime}
                          minTickGap={48}
                          stroke="#71717a"
                          fontSize={11}
                          tickLine={false}
                          axisLine={false}
                        />
                        <YAxis
                          domain={["dataMin - 5", "dataMax + 5"]}
                          tickFormatter={(v) => `$${Math.round(Number(v))}`}
                          width={48}
                          stroke="#71717a"
                          fontSize={11}
                          tickLine={false}
                          axisLine={false}
                        />
                        <ReferenceLine y={startVal} stroke="#52525b" strokeDasharray="3 3" />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#18181b",
                            borderColor: "#27272a",
                            borderRadius: "12px",
                            fontSize: "12px",
                          }}
                          labelFormatter={(val) => {
                            const d = new Date(String(val));
                            return Number.isNaN(d.getTime())
                              ? String(val)
                              : d.toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
                          }}
                          formatter={(v: any) => [fmtUsd(Number(v)), includeCombos ? "Equity (All)" : "Portfolio Value"]}
                        />
                        <Area
                          type="monotone"
                          dataKey={curveKey}
                          stroke={strokeColor}
                          strokeWidth={2.2}
                          fill="url(#eqGrad)"
                          activeDot={{ r: 4, fill: strokeColor, stroke: "#09090b", strokeWidth: 1.5 }}
                          isAnimationActive={false}
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  )}
                </div>

                <div className="flex flex-wrap gap-1.5 mt-3">
                  {(["LIVE", "1H", "1D", "1W", "1M", "ALL"] as const).map((rk) => (
                    <button
                      key={rk}
                      onClick={() => setRangeKey(rk)}
                      className={`px-3 py-1 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 transition ${
                        rangeKey === rk
                          ? rk === "LIVE"
                            ? "bg-emerald-500 text-zinc-950"
                            : "bg-zinc-900 text-white dark:bg-white dark:text-zinc-950"
                          : "text-zinc-400 hover:bg-zinc-800/40"
                      }`}
                    >
                      {rk === "LIVE" && (
                        <span className={`w-1.5 h-1.5 rounded-full ${rangeKey === "LIVE" ? "bg-zinc-950 animate-pulse" : "bg-emerald-500 animate-pulse"}`} />
                      )}
                      {rk}
                    </button>
                  ))}
                </div>
              </div>

              {/* Metric Cards */}
              <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3 tabular-nums">
                {[
                  { label: "Cash", val: fmtUsd(displayedCash) },
                  { label: "Open (at Bid)", val: fmtUsd(displayedOpen) },
                  { label: "Realized P&L", val: fmtUsd(includeCombos ? portfolio.realized_pnl_all : portfolio.realized_pnl_singles, true) },
                  { label: "Fees Paid", val: fmtUsd(portfolio.fees_paid) },
                  { label: "Win Rate", val: `${portfolio.win_rate}% (${portfolio.wins}W/${portfolio.losses}L)` },
                  { label: "Appetite κ", val: `${portfolio.kappa.toFixed(2)}×` },
                ].map((c) => (
                  <div key={c.label} className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-3.5">
                    <div className="text-[11px] text-zinc-400">{c.label}</div>
                    <div className="text-base font-bold mt-1">{c.val}</div>
                  </div>
                ))}
              </div>

              {/* Open Positions */}
              <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4">
                <div className="text-sm font-bold mb-3">Open Positions</div>
                {portfolio.open_positions.length === 0 ? (
                  <div className="text-xs text-zinc-500 py-6 text-center">No open positions right now. The optimizer is scanning live multi-category books.</div>
                ) : (
                  <div className="divide-y divide-zinc-200 dark:divide-zinc-800">
                    {portfolio.open_positions.map((pos: any) => (
                      <button
                        key={`${pos.ticker}-${pos.side}`}
                        onClick={() => setSelectedTicker(pos.ticker)}
                        className="w-full py-3 flex items-center justify-between gap-3 text-left hover:bg-zinc-50 dark:hover:bg-zinc-800/40 px-2 rounded-xl transition"
                      >
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <span className={`text-[10px] font-bold px-2 py-0.5 rounded-full ${pos.side === "yes" ? "bg-emerald-500/20 text-emerald-400" : "bg-red-500/20 text-red-400"}`}>
                              {pos.side.toUpperCase()}
                            </span>
                            <span className="text-sm font-semibold truncate">{pos.title}</span>
                          </div>
                          <div className="text-xs text-zinc-400 tabular-nums mt-0.5">
                            {pos.contracts} @ {fmtCents(pos.avg_entry)} · Bid {fmtCents(pos.current_bid)} · {fmtCountdown(pos.seconds_remaining)}
                          </div>
                        </div>
                        <div className="flex items-center gap-3">
                          <Sparkline data={pos.sparkline} positive={pos.unrealized_pnl >= 0} />
                          <div className="text-right tabular-nums">
                            <div className={`text-sm font-bold ${pos.unrealized_pnl >= 0 ? "text-emerald-500" : "text-red-500"}`}>
                              {fmtUsd(pos.unrealized_pnl, true)}
                            </div>
                            <div className="text-[11px] text-zinc-400">{pos.unrealized_pnl_pct >= 0 ? "+" : ""}{pos.unrealized_pnl_pct}%</div>
                          </div>
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
            );
          })()}

          {/* MARKETS BROWSER */}
          {!selectedTicker && tab === "markets" && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-lg font-bold">Multi-Category Markets</h2>
                <span className="text-xs text-zinc-400">{filteredMarkets.length} markets · Sorted by Next to Close</span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {marketCategories.map((cat) => {
                  const cnt = cat === "All" ? markets.length : (marketCategoryCounts[cat] || 0);
                  const active = marketCatFilter === cat;
                  return (
                    <button
                      key={cat}
                      onClick={() => setMarketCatFilter(cat)}
                      className={`px-3 py-1.5 rounded-xl text-xs font-semibold transition border ${
                        active
                          ? "bg-emerald-500 text-zinc-950 border-emerald-500"
                          : "bg-white dark:bg-zinc-900/60 text-zinc-400 border-zinc-200 dark:border-zinc-800 hover:border-zinc-600"
                      }`}
                    >
                      {cat} <span className="opacity-75 tabular-nums">({cnt})</span>
                    </button>
                  );
                })}
              </div>
              {Object.keys(groupedMarkets).length === 0 ? (
                <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-6 text-center text-xs text-zinc-500">
                  No markets currently active in {marketCatFilter}.
                </div>
              ) : (
                Object.entries(groupedMarkets).map(([coin, list]) => {
                  const catLabel = (list as any[])[0]?.category || "Other";
                  return (
                    <div key={coin} className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4">
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-xs font-bold uppercase text-emerald-500">{coin}</span>
                        <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-zinc-100 dark:bg-zinc-800 text-zinc-500 dark:text-zinc-300">
                          {catLabel}
                        </span>
                      </div>
                      <div className="divide-y divide-zinc-200 dark:divide-zinc-800">
                        {(list as any[]).map((m) => (
                          <button
                            key={m.ticker}
                            onClick={() => setSelectedTicker(m.ticker)}
                            className="w-full py-2.5 flex items-center justify-between gap-2 text-left hover:bg-zinc-50 dark:hover:bg-zinc-800/40 px-2 rounded-lg"
                          >
                            <div>
                              <div className="text-sm font-semibold flex items-center gap-2">
                                {m.title}
                                {m.bot_holds && <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-400">HOLDING</span>}
                              </div>
                              <div className="text-xs text-zinc-400 tabular-nums">{m.ticker} · Vol {m.volume.toLocaleString()}</div>
                            </div>
                            <div className="text-right tabular-nums">
                              <div className="text-sm font-bold text-emerald-400">YES {fmtCents(m.yes_price)}</div>
                              <div className="text-xs text-zinc-400">{m.is_live ? fmtCountdown(m.seconds_remaining) : (m.result ? `Settled ${m.result.toUpperCase()}` : "Closed")}</div>
                            </div>
                          </button>
                        ))}
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          )}

          {/* ACTIVITY FEED */}
          {!selectedTicker && tab === "activity" && (
            <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4">
              <h2 className="text-sm font-bold mb-3">Live Activity Feed</h2>
              <div className="divide-y divide-zinc-200 dark:divide-zinc-800 text-xs">
                {activity.length === 0 ? <div className="text-zinc-500 py-6 text-center">No activity logged yet.</div> : activity.map((ev, i) => (
                  <div key={i} className="py-2.5 flex justify-between gap-3">
                    <div>
                      <div className="font-semibold flex items-center gap-2">
                        <span className="uppercase text-[10px] px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-300">{ev.type}</span>
                        {ev.title}
                        {ev.estimated && <span className="text-[10px] text-amber-400">[ESTIMATED]</span>}
                      </div>
                      <div className="text-zinc-400 mt-0.5">{ev.detail}</div>
                    </div>
                    <div className="text-zinc-500 tabular-nums whitespace-nowrap">{new Date(ev.ts).toLocaleTimeString()}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* HISTORY + CSV EXPORT */}
          {!selectedTicker && tab === "history" && (
            <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2.5">
                  <h2 className="text-sm font-bold">Trade & Settlement History</h2>
                  <span className="text-xs font-bold tabular-nums px-2.5 py-0.5 rounded-full bg-emerald-500/15 text-emerald-500 border border-emerald-500/30">
                    Total Trades: {historyStats.total_trades.toLocaleString()}
                  </span>
                  <span className="text-[11px] text-zinc-400 tabular-nums">
                    ({historyStats.taker_trades.toLocaleString()} taker · {historyStats.maker_trades.toLocaleString()} maker{historyStats.combo_trades > 0 ? ` · ${historyStats.combo_trades.toLocaleString()} combo` : ""})
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <input
                    value={historyFilter}
                    onChange={(e) => setHistoryFilter(e.target.value)}
                    placeholder="Filter ticker/series…"
                    className="px-2.5 py-1 rounded-lg bg-zinc-100 dark:bg-zinc-950 border border-zinc-700 text-xs"
                  />
                  <a
                    href="/api/history/export.csv"
                    className="inline-flex items-center gap-1 px-3 py-1 rounded-lg bg-emerald-500 text-zinc-950 text-xs font-semibold"
                  >
                    <Download className="w-3.5 h-3.5" /> CSV
                  </a>
                </div>
              </div>
              <div className="overflow-x-auto text-xs tabular-nums">
                <table className="w-full text-left">
                  <thead className="text-zinc-400 border-b border-zinc-800">
                    <tr><th className="py-2">Time</th><th>Ticker</th><th>Action</th><th>Qty</th><th>Price</th><th>Fee</th><th>P&L</th><th>Result</th></tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-800/50">
                    {historyRows
                      .filter((r) => !historyFilter || r.ticker.toLowerCase().includes(historyFilter.toLowerCase()))
                      .map((r) => (
                        <tr key={r.id}>
                          <td className="py-2">{new Date(r.ts).toLocaleTimeString()}</td>
                          <td className="font-medium">{r.ticker}</td>
                          <td>{r.execution_type} {r.action} {r.side}</td>
                          <td>{r.contracts}</td>
                          <td>{fmtCents(r.price)}</td>
                          <td>{fmtUsd(r.fee)}</td>
                          <td className={r.realized_pnl >= 0 ? "text-emerald-400" : "text-red-400"}>{fmtUsd(r.realized_pnl, true)}</td>
                          <td className="uppercase">{r.result}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* COMBOS + REAL-QUOTE CALIBRATOR */}
          {!selectedTicker && tab === "combos" && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="rounded-2xl border border-amber-500/30 bg-white dark:bg-zinc-900/60 p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-bold">Estimated Combo Ledger</h2>
                  <span className="text-xs px-2 py-0.5 rounded bg-amber-500/20 text-amber-300">
                    Markup v = {combosData ? `${(combosData.markup_v * 100).toFixed(1)}%` : "10.0%"}
                  </span>
                </div>
                <p className="text-xs text-zinc-400">All combo fills are flagged estimated=true and isolated from single-market P&L.</p>
                {(combosData?.combos || []).length === 0 ? (
                  <div className="text-xs text-zinc-500 py-4">No estimated combo positions entered yet.</div>
                ) : (
                  (combosData.combos || []).map((c: any) => (
                    <div key={c.id} className="p-2.5 rounded-xl bg-zinc-950/60 text-xs flex justify-between">
                      <span>{c.legs.map((l: any) => `${l.ticker}:${l.side}`).join(" + ")}</span>
                      <span className="tabular-nums">{c.contracts} @ {fmtCents(c.entry_price)}</span>
                    </div>
                  ))
                )}
              </div>

              <form onSubmit={submitComboQuote} className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4 space-y-3">
                <h2 className="text-sm font-bold">Calibrate Combo Markup (v) from Kalshi App</h2>
                <p className="text-xs text-zinc-400">Enter a real RFQ combo quote you observe in the Kalshi app to update QUARTERLINE&apos;s running markup estimate.</p>
                <div className="grid grid-cols-2 gap-2">
                  <input value={qLeg1} onChange={(e) => setQLeg1(e.target.value)} placeholder="Leg 1 Ticker (e.g. KXBTC15M-...)" className="px-3 py-2 rounded-xl bg-zinc-950 border border-zinc-800 text-xs" />
                  <input value={qLeg2} onChange={(e) => setQLeg2(e.target.value)} placeholder="Leg 2 Ticker (e.g. KXETH15M-...)" className="px-3 py-2 rounded-xl bg-zinc-950 border border-zinc-800 text-xs" />
                  <input value={qFair} onChange={(e) => setQFair(e.target.value)} placeholder="Model Fair Prob (0-1)" className="px-3 py-2 rounded-xl bg-zinc-950 border border-zinc-800 text-xs" />
                  <input value={qObs} onChange={(e) => setQObs(e.target.value)} placeholder="Observed App Price (0-1)" className="px-3 py-2 rounded-xl bg-zinc-950 border border-zinc-800 text-xs" />
                </div>
                <button type="submit" className="px-4 py-2 rounded-xl bg-emerald-500 text-zinc-950 text-xs font-bold">Record Real Quote</button>
                {qMsg && <div className="text-xs text-emerald-400">{qMsg}</div>}
              </form>
            </div>
          )}

          {/* PERFORMANCE */}
          {!selectedTicker && tab === "performance" && perfData && (
            <div className="space-y-4">
              {/* Multi-Category Breakdown */}
              <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-sm font-bold">Multi-Category Performance Breakdown</h2>
                    <div className="text-[11px] text-zinc-400">Live market coverage, open exposure, fills, win rate, and realized P&amp;L by asset class</div>
                  </div>
                </div>
                <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-5 gap-2.5 tabular-nums">
                  {(perfData.by_category || []).map((c: any) => (
                    <div key={c.category} className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-zinc-50 dark:bg-zinc-950 p-3">
                      <div className="text-[11px] font-semibold text-zinc-400 truncate">{c.category}</div>
                      <div className={`text-lg font-extrabold mt-0.5 ${c.pnl > 0 ? "text-emerald-400" : c.pnl < 0 ? "text-red-400" : "text-zinc-200"}`}>
                        {fmtUsd(c.pnl, true)}
                      </div>
                      <div className="text-[10px] text-zinc-400 mt-1">
                        {c.active_markets} live · {c.open_positions} open · {c.windows > 0 ? `${c.win_rate}% WR` : "0 settled"}
                      </div>
                    </div>
                  ))}
                </div>
                <div className="overflow-x-auto text-xs tabular-nums">
                  <table className="w-full text-left">
                    <thead className="text-zinc-400 border-b border-zinc-200 dark:border-zinc-800">
                      <tr>
                        <th className="py-2">Category</th>
                        <th className="text-right">Live Mkts</th>
                        <th className="text-right">Open</th>
                        <th className="text-right">Fills</th>
                        <th className="text-right">Settled</th>
                        <th className="text-right">Win Rate</th>
                        <th className="text-right">Fees</th>
                        <th className="text-right">Net P&amp;L</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-200 dark:divide-zinc-800/60">
                      {(perfData.by_category || []).map((c: any) => (
                        <tr key={c.category}>
                          <td className="py-2 font-semibold">{c.category}</td>
                          <td className="text-right">{c.active_markets}</td>
                          <td className="text-right">{c.open_positions}</td>
                          <td className="text-right">{c.fills}</td>
                          <td className="text-right">{c.windows}</td>
                          <td className="text-right">{c.wins + c.losses > 0 ? `${c.win_rate}% (${c.wins}W/${c.losses}L)` : "—"}</td>
                          <td className="text-right">{fmtUsd(c.fees)}</td>
                          <td className={`text-right font-bold ${c.pnl > 0 ? "text-emerald-400" : c.pnl < 0 ? "text-red-400" : "text-zinc-300"}`}>
                            {fmtUsd(c.pnl, true)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 tabular-nums">
                <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4"><div className="text-xs text-zinc-400">Taker P&L</div><div className="text-lg font-bold">{fmtUsd(perfData.execution_split.taker_pnl, true)}</div></div>
                <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4"><div className="text-xs text-zinc-400">Maker P&L</div><div className="text-lg font-bold">{fmtUsd(perfData.execution_split.maker_pnl, true)}</div></div>
                <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4"><div className="text-xs text-zinc-400">Taker Fees</div><div className="text-lg font-bold">{fmtUsd(perfData.execution_split.taker_fees)}</div></div>
                <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4"><div className="text-xs text-zinc-400">Maker Fees</div><div className="text-lg font-bold">{fmtUsd(perfData.execution_split.maker_fees)}</div></div>
              </div>
              <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4">
                <div className="text-xs font-semibold text-zinc-400 mb-2">P&L by Hour of Day (UTC)</div>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={perfData.by_hour}>
                      <XAxis dataKey="hour" stroke="#71717a" fontSize={11} />
                      <YAxis stroke="#71717a" fontSize={11} />
                      <Tooltip />
                      <Bar dataKey="pnl" fill="#00C853" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {/* CALIBRATION */}
          {!selectedTicker && tab === "calibration" && calData && (
            <div className="space-y-4">
              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-4">
                <h2 className="text-sm font-bold mb-3">FTRL-Proximal Log-Odds Pooling Weights</h2>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs tabular-nums">
                  {Object.entries(calData.pooling_weights || {}).map(([st, info]: any) => (
                    <div key={st} className="p-3 rounded-xl bg-zinc-950 border border-zinc-800">
                      <div className="font-bold text-emerald-400 mb-1">{st} ({info.windows_trained} windows)</div>
                      <div className="grid grid-cols-2 gap-1 text-zinc-400">
                        {Object.entries(info.weights).map(([k, v]: any) => (
                          <div key={k} className="flex justify-between"><span>{k}</span><span className="text-zinc-200">{v}</span></div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* BANDIT & MODELS */}
          {!selectedTicker && tab === "bandit" && banditData && (
            <div className="space-y-4">
              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                  <div>
                    <h2 className="text-sm font-bold">Senior Quant Desk — 5-Pod Hedge Meta-Allocator</h2>
                    <div className="text-[11px] text-zinc-400">Online Multiplicative Weights automatically promotes pods beating Kalshi mid and widens uncertainty when pods disagree</div>
                  </div>
                  <span className="text-[11px] px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">
                    5 Active Specialist Pods
                  </span>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-2.5 text-xs tabular-nums">
                  {Object.entries(banditData.quant_desk?.pods || {}).map(([pid, pod]: any) => (
                    <div key={pid} className="p-3 rounded-xl border border-zinc-800 bg-zinc-950 flex flex-col justify-between gap-2">
                      <div>
                        <div className="flex items-center justify-between gap-1">
                          <span className="font-bold text-zinc-100">{pod.name}</span>
                          <span className="text-xs font-extrabold text-emerald-400">{(pod.weight * 100).toFixed(1)}%</span>
                        </div>
                        <div className="text-[10px] text-zinc-400 mt-0.5">{pod.role}</div>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-zinc-800 overflow-hidden">
                        <div className="h-full bg-emerald-500" style={{ width: `${Math.min(100, Math.round(pod.weight * 100))}%` }} />
                      </div>
                      <div className="grid grid-cols-2 gap-1 text-[10px] text-zinc-400 pt-1 border-t border-zinc-800/80">
                        <div>Windows: <span className="text-zinc-200">{pod.windows}</span></div>
                        <div>Beat Mkt: <span className="text-zinc-200">{pod.beat_mkt_rate}%</span></div>
                        <div>LogLoss: <span className="text-zinc-200">{pod.avg_log_loss}</span></div>
                        <div>Edge: <span className={pod.edge_vs_mkt >= 0 ? "text-emerald-400" : "text-red-400"}>{pod.edge_vs_mkt >= 0 ? "+" : ""}{pod.edge_vs_mkt}</span></div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-4">
                <div className="flex justify-between mb-3">
                  <h2 className="text-sm font-bold">Appetite Bandit Shadow Ledgers (Active κ = {banditData.active_kappa}×)</h2>
                  <span className="text-xs text-emerald-400">Champion: {banditData.champion_version}</span>
                </div>
                <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-7 gap-2 text-xs tabular-nums">
                  {Object.entries(banditData.arms || {}).map(([k, arm]: any) => (
                    <div key={k} className={`p-3 rounded-xl border ${Number(k) === banditData.active_kappa ? "border-emerald-500 bg-emerald-500/10" : "border-zinc-800 bg-zinc-950"}`}>
                      <div className="font-bold">κ = {k}</div>
                      <div className="text-sm font-bold mt-1">{fmtUsd(arm.shadow_equity)}</div>
                      <div className="text-[10px] text-zinc-400">{arm.n_windows} windows</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* HEALTH */}
          {!selectedTicker && tab === "health" && healthData && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-2 tabular-nums">
                <h2 className="text-sm font-bold">Feeds, API & Storage</h2>
                <div>Kalshi Requests: {healthData.feed_health?.kalshi_requests ?? 0} (Errors: {healthData.feed_health?.kalshi_errors ?? 0}, 429s: {healthData.feed_health?.kalshi_429s ?? 0})</div>
                <div>Last Kalshi RTT: {healthData.feed_health?.kalshi_rtt_ms ?? "—"} ms</div>
                <div>Active Perp Venue: {healthData.feed_health?.perp_venue ?? "—"}</div>
                <div>LLM Status: {healthData.feed_health?.llm_status ?? "fallback"}</div>
                <div>DB Rows — Orderbooks: {healthData.storage?.orderbook_snapshots}, Proxy Ticks: {healthData.storage?.proxy_ticks}, Trades: {healthData.storage?.public_trades} (Retention: {healthData.storage?.raw_retention_days}d)</div>
              </div>
              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-2 tabular-nums">
                <h2 className="text-sm font-bold">Online Proxy Basis (b, τ²)</h2>
                {Object.entries(healthData.proxy_basis || {}).length === 0 ? (
                  <div className="text-zinc-500">Updates after first official Kalshi settlement.</div>
                ) : (
                  Object.entries(healthData.proxy_basis).map(([coin, b]: any) => (
                    <div key={coin} className="flex justify-between">
                      <span className="font-semibold">{coin}</span>
                      <span>b={(b.bias_b * 10000).toFixed(2)} bps · τ={(Math.sqrt(b.var_tau2) * 10000).toFixed(2)} bps ({b.n_obs} obs)</span>
                    </div>
                  ))
                )}
              </div>
            </div>
          )}

          {/* DIGESTS */}
          {!selectedTicker && tab === "digests" && (
            <div className="space-y-3">
              {digestsData.length === 0 ? (
                <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-6 text-center text-xs text-zinc-500">
                  No daily digests yet. Run `nightly-review` to generate today&apos;s digest and vet candidate challengers.
                </div>
              ) : (
                digestsData.map((d) => (
                  <div key={d.date} className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-4">
                    <div className="text-xs font-bold text-emerald-400 mb-1">{d.date}</div>
                    <p className="text-sm text-zinc-200 leading-relaxed">{d.summary}</p>
                  </div>
                ))
              )}
            </div>
          )}
        </main>
      </div>

      {/* Mobile Bottom Tab Bar */}
      <nav className="md:hidden fixed bottom-0 inset-x-0 z-30 bg-white/95 dark:bg-zinc-950/95 backdrop-blur border-t border-zinc-200 dark:border-zinc-800 grid grid-cols-5 py-1.5">
        {[
          { key: "portfolio" as TabKey, label: "Portfolio", icon: Wallet },
          { key: "markets" as TabKey, label: "Markets", icon: TrendingUp },
          { key: "activity" as TabKey, label: "Activity", icon: Activity },
          { key: "combos" as TabKey, label: "Combos", icon: Layers },
          { key: "health" as TabKey, label: "Health", icon: HeartPulse },
        ].map(({ key, label, icon: Icon }) => (
          <button
            key={key}
            onClick={() => {
              setSelectedTicker(null);
              setTab(key);
            }}
            className={`flex flex-col items-center gap-0.5 py-1 text-[10px] font-medium ${
              tab === key && !selectedTicker ? "text-emerald-500" : "text-zinc-400"
            }`}
          >
            <Icon className="w-4 h-4" />
            {label}
          </button>
        ))}
      </nav>
    </div>
  );
}
