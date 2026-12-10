import React, { useEffect, useRef } from "react";
import { fmtUsd } from "./api";

export interface LivePoint {
  tsMs: number;
  equity_singles: number;
  equity_all: number;
}

interface LiveEquityChartProps {
  points: LivePoint[];
  currentValue: number;
  includeCombos: boolean;
  isUp: boolean;
  windowMs?: number;
}

export default function LiveEquityChart({
  points,
  currentValue,
  includeCombos,
  isUp,
  windowMs = 120_000, // 2-minute rolling window so horizontal motion is visibly fluid
}: LiveEquityChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Mutable refs so the 60 FPS animation loop runs with zero React re-renders
  const pointsRef = useRef<LivePoint[]>(points);
  const targetValRef = useRef<number>(currentValue);
  const displayValRef = useRef<number>(currentValue);
  const includeCombosRef = useRef<boolean>(includeCombos);
  const isUpRef = useRef<boolean>(isUp);
  const windowMsRef = useRef<number>(windowMs);

  // Smoothly eased Y-axis bounds
  const yMinRef = useRef<number | null>(null);
  const yMaxRef = useRef<number | null>(null);

  // Pointer hover state (screen X in CSS px relative to canvas)
  const hoverXRef = useRef<number | null>(null);

  useEffect(() => {
    pointsRef.current = points;
  }, [points]);

  useEffect(() => {
    targetValRef.current = currentValue;
  }, [currentValue]);

  useEffect(() => {
    includeCombosRef.current = includeCombos;
    // Snap eased display value immediately when toggling Singles vs All
    displayValRef.current = currentValue;
    yMinRef.current = null;
    yMaxRef.current = null;
  }, [includeCombos, currentValue]);

  useEffect(() => {
    isUpRef.current = isUp;
  }, [isUp]);

  useEffect(() => {
    windowMsRef.current = windowMs;
  }, [windowMs]);

  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    let width = container.clientWidth || 600;
    let height = container.clientHeight || 240;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    const resize = () => {
      if (!container || !canvas) return;
      width = container.clientWidth || 600;
      height = container.clientHeight || 240;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.round(width * dpr));
      canvas.height = Math.max(1, Math.round(height * dpr));
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(container);

    let rafId = 0;
    let lastFrameMs = performance.now();

    const getVal = (pt: LivePoint) =>
      includeCombosRef.current ? pt.equity_all : pt.equity_singles;

    const draw = (frameMs: number) => {
      const dt = Math.min(0.1, Math.max(0.001, (frameMs - lastFrameMs) / 1000));
      lastFrameMs = frameMs;

      const ctx = canvas.getContext("2d");
      if (!ctx) {
        rafId = requestAnimationFrame(draw);
        return;
      }

      const now = Date.now();
      const winMs = windowMsRef.current;
      const startMs = now - winMs;

      // Smoothly ease the leading edge Y value toward the latest SSE target
      const targetVal = targetValRef.current;
      const alphaVal = 1 - Math.exp(-dt * 10);
      displayValRef.current += (targetVal - displayValRef.current) * alphaVal;
      if (Math.abs(targetVal - displayValRef.current) < 0.0005) {
        displayValRef.current = targetVal;
      }
      const liveVal = displayValRef.current;

      // Build visible series: interpolate exact value at left edge `startMs`, include in-window points, end at `(now, liveVal)`
      const raw = pointsRef.current;
      const visible: Array<{ t: number; v: number }> = [];

      let lastBefore: { t: number; v: number } | null = null;
      for (let i = 0; i < raw.length; i++) {
        const t = raw[i].tsMs;
        const v = getVal(raw[i]);
        if (t <= startMs) {
          lastBefore = { t, v };
        } else if (t < now) {
          if (visible.length === 0) {
            if (lastBefore) {
              // Exact linear interpolation at the left edge so the line enters seamlessly
              const frac = (startMs - lastBefore.t) / Math.max(1, t - lastBefore.t);
              visible.push({ t: startMs, v: lastBefore.v + (v - lastBefore.v) * frac });
            } else {
              visible.push({ t: startMs, v });
            }
          }
          visible.push({ t, v });
        }
      }
      if (visible.length === 0) {
        const baseV = lastBefore ? lastBefore.v : liveVal;
        visible.push({ t: startMs, v: baseV });
      }
      visible.push({ t: now, v: liveVal });

      // Compute target Y bounds and ease them smoothly so axis scaling never snaps abruptly
      let minV = liveVal;
      let maxV = liveVal;
      for (let i = 0; i < visible.length; i++) {
        const v = visible[i].v;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      const span = maxV - minV;
      const pad = span < 0.05 ? 1.5 : Math.max(0.75, span * 0.22);
      const targetMin = minV - pad;
      const targetMax = maxV + pad;

      if (yMinRef.current === null || yMaxRef.current === null) {
        yMinRef.current = targetMin;
        yMaxRef.current = targetMax;
      } else {
        const alphaY = 1 - Math.exp(-dt * 7);
        yMinRef.current += (targetMin - yMinRef.current) * alphaY;
        yMaxRef.current += (targetMax - yMaxRef.current) * alphaY;
      }
      const yMin = yMinRef.current;
      const yMax = Math.max(yMin + 0.1, yMaxRef.current);

      // Chart layout geometry
      const padLeft = 56;
      const padRight = 72; // space for pulsing beacon + live value pill
      const padTop = 14;
      const padBottom = 26;
      const plotW = Math.max(40, width - padLeft - padRight);
      const plotH = Math.max(40, height - padTop - padBottom);

      const xOf = (t: number) => padLeft + ((t - startMs) / winMs) * plotW;
      const yOf = (v: number) => padTop + (1 - (v - yMin) / (yMax - yMin)) * plotH;

      const strokeColor = isUpRef.current ? "#00C853" : "#FF5252";
      const glowRgba = isUpRef.current ? "0, 200, 83" : "255, 82, 82";

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      // Subtle horizontal gridlines + Y-axis labels
      const yTicks = 4;
      ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textBaseline = "middle";
      for (let i = 0; i <= yTicks; i++) {
        const frac = i / yTicks;
        const val = yMax - frac * (yMax - yMin);
        const y = padTop + frac * plotH;

        ctx.strokeStyle = "rgba(113, 113, 122, 0.14)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padLeft, y);
        ctx.lineTo(padLeft + plotW, y);
        ctx.stroke();

        ctx.fillStyle = "#71717a";
        ctx.textAlign = "right";
        const label = yMax - yMin < 15 ? `$${val.toFixed(2)}` : `$${Math.round(val)}`;
        ctx.fillText(label, padLeft - 8, y);
      }

      // Smoothly scrolling X-axis time ticks every 30 seconds
      const tickStepMs = 30_000;
      const firstTickMs = Math.ceil(startMs / tickStepMs) * tickStepMs;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillStyle = "#71717a";
      for (let t = firstTickMs; t <= now; t += tickStepMs) {
        const x = xOf(t);
        if (x < padLeft + 24 || x > padLeft + plotW - 12) continue;
        // Faint vertical guide
        ctx.strokeStyle = "rgba(113, 113, 122, 0.08)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, padTop);
        ctx.lineTo(x, padTop + plotH);
        ctx.stroke();

        const d = new Date(t);
        const txt = d.toLocaleTimeString([], {
          hour: "numeric",
          minute: "2-digit",
          second: "2-digit",
        });
        ctx.fillText(txt, x, padTop + plotH + 8);
      }

      // Baseline dashed reference line at the starting value of the rolling window
      const refVal = visible[0].v;
      const refY = yOf(refVal);
      if (refY >= padTop && refY <= padTop + plotH) {
        ctx.save();
        ctx.strokeStyle = "rgba(113, 113, 122, 0.45)";
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padLeft, refY);
        ctx.lineTo(padLeft + plotW, refY);
        ctx.stroke();
        ctx.restore();
      }

      // Clip plot region for line & area gradient fill
      ctx.save();
      ctx.beginPath();
      ctx.rect(padLeft, padTop - 4, plotW + 2, plotH + 8);
      ctx.clip();

      // Build polyline path
      const coords = visible.map((pt) => ({ x: xOf(pt.t), y: yOf(pt.v) }));

      // Area fill gradient
      const grad = ctx.createLinearGradient(0, padTop, 0, padTop + plotH);
      grad.addColorStop(0, `rgba(${glowRgba}, 0.28)`);
      grad.addColorStop(1, `rgba(${glowRgba}, 0.0)`);

      ctx.beginPath();
      ctx.moveTo(coords[0].x, padTop + plotH);
      ctx.lineTo(coords[0].x, coords[0].y);
      for (let i = 1; i < coords.length; i++) {
        ctx.lineTo(coords[i].x, coords[i].y);
      }
      ctx.lineTo(coords[coords.length - 1].x, padTop + plotH);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();

      // Main crisp line
      ctx.beginPath();
      ctx.moveTo(coords[0].x, coords[0].y);
      for (let i = 1; i < coords.length; i++) {
        ctx.lineTo(coords[i].x, coords[i].y);
      }
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2.25;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.stroke();
      ctx.restore();

      // Leading-edge 60 FPS pulsing beacon + right-edge live value pill
      const lead = coords[coords.length - 1];
      const pulsePhase = (frameMs % 1600) / 1600; // 0..1 smooth cycle
      const haloR = 4.5 + pulsePhase * 11;
      const haloAlpha = (1 - pulsePhase) * 0.45;

      ctx.beginPath();
      ctx.arc(lead.x, lead.y, haloR, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${glowRgba}, ${haloAlpha.toFixed(3)})`;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(lead.x, lead.y, 4, 0, Math.PI * 2);
      ctx.fillStyle = strokeColor;
      ctx.fill();
      ctx.lineWidth = 1.75;
      ctx.strokeStyle = "#09090b";
      ctx.stroke();

      // Floating live price tag next to the beacon
      const tagText = fmtUsd(liveVal);
      const pillX = padLeft + plotW + 6;
      const pillW = padRight - 10;
      const pillH = 20;
      const pillY = Math.max(padTop, Math.min(padTop + plotH - pillH, lead.y - pillH / 2));

      ctx.fillStyle = strokeColor;
      ctx.beginPath();
      ctx.roundRect(pillX, pillY, pillW, pillH, 6);
      ctx.fill();

      ctx.fillStyle = "#09090b";
      ctx.font = "bold 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(tagText, pillX + pillW / 2, pillY + pillH / 2 + 0.5);

      // Interactive hover crosshair & tooltip
      const hx = hoverXRef.current;
      if (hx !== null && hx >= padLeft && hx <= padLeft + plotW) {
        const hoverT = startMs + ((hx - padLeft) / plotW) * winMs;
        // Interpolate value at hoverT
        let hv = visible[visible.length - 1].v;
        for (let i = 1; i < visible.length; i++) {
          if (visible[i].t >= hoverT) {
            const p0 = visible[i - 1];
            const p1 = visible[i];
            const f = (hoverT - p0.t) / Math.max(1, p1.t - p0.t);
            hv = p0.v + (p1.v - p0.v) * Math.max(0, Math.min(1, f));
            break;
          }
        }
        const hy = yOf(hv);

        // Crosshair vertical line
        ctx.save();
        ctx.strokeStyle = "rgba(161, 161, 170, 0.45)";
        ctx.setLineDash([3, 3]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(hx, padTop);
        ctx.lineTo(hx, padTop + plotH);
        ctx.stroke();
        ctx.restore();

        // Highlight dot
        ctx.beginPath();
        ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = strokeColor;
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();

        // Tooltip card
        const timeStr = new Date(hoverT).toLocaleTimeString([], {
          hour: "numeric",
          minute: "2-digit",
          second: "2-digit",
        });
        const valStr = fmtUsd(hv);
        const boxW = 112;
        const boxH = 42;
        const boxX = Math.min(padLeft + plotW - boxW - 4, Math.max(padLeft + 4, hx - boxW / 2));
        const boxY = Math.max(padTop + 4, hy - boxH - 12);

        ctx.fillStyle = "rgba(24, 24, 27, 0.94)";
        ctx.strokeStyle = "#3f3f46";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(boxX, boxY, boxW, boxH, 8);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#a1a1aa";
        ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText(timeStr, boxX + 8, boxY + 7);

        ctx.fillStyle = "#fafafa";
        ctx.font = "bold 12px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillText(valStr, boxX + 8, boxY + 21);
      }

      ctx.restore();
      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  const updateHover = (clientX: number) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    hoverXRef.current = clientX - rect.left;
  };

  return (
    <div ref={containerRef} className="w-full h-full relative select-none">
      <canvas
        ref={canvasRef}
        onMouseMove={(e) => updateHover(e.clientX)}
        onMouseLeave={() => {
          hoverXRef.current = null;
        }}
        onTouchMove={(e) => {
          if (e.touches[0]) updateHover(e.touches[0].clientX);
        }}
        onTouchEnd={() => {
          hoverXRef.current = null;
        }}
        className="block w-full h-full cursor-crosshair"
      />
    </div>
  );
}
