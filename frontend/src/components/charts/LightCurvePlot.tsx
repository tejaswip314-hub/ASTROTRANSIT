import React, { useState, useRef, useMemo } from 'react';
import { LightCurvePoint } from '../../types';
import { ZoomIn, ZoomOut, RefreshCw } from 'lucide-react';

interface Props {
  points: LightCurvePoint[];
  title?: string;
  targetName?: string;
  transitDepthPpm?: number;
  durationHrs?: number;
  periodDays?: number;
}

export const LightCurvePlot: React.FC<Props> = ({
  points,
  title = 'Illustrative Light Curve (Demo, not NASA FITS observation)',
  targetName = 'Target',
  transitDepthPpm,
  durationHrs,
  periodDays,
}) => {
  const [zoomLevel, setZoomLevel] = useState<number>(1);
  const [panOffset, setPanOffset] = useState<number>(0);
  const [hoveredPoint, setHoveredPoint] = useState<LightCurvePoint | null>(null);
  const [showQualityFlags, setShowQualityFlags] = useState<boolean>(true);
  const containerRef = useRef<HTMLDivElement>(null);

  // Bounds
  const stats = useMemo(() => {
    if (!points.length) return { minT: 0, maxT: 1, minF: 0.99, maxF: 1.01, medianF: 1.0 };
    let minT = Infinity, maxT = -Infinity, minF = Infinity, maxF = -Infinity;
    let sumF = 0;
    points.forEach(p => {
      if (p.time < minT) minT = p.time;
      if (p.time > maxT) maxT = p.time;
      if (p.flux < minF) minF = p.flux;
      if (p.flux > maxF) maxF = p.flux;
      sumF += p.flux;
    });
    // Add small padding to flux
    const fPadding = Math.max((maxF - minF) * 0.1, 0.0005);
    return {
      minT,
      maxT,
      minF: minF - fPadding,
      maxF: maxF + fPadding,
      medianF: sumF / points.length,
      pointCount: points.length,
    };
  }, [points]);

  // Windowed visible points based on zoom and pan
  const visibleRange = useMemo(() => {
    const totalSpan = stats.maxT - stats.minT;
    const currentSpan = totalSpan / zoomLevel;
    const centerT = stats.minT + totalSpan * 0.5 + panOffset;
    const startT = Math.max(stats.minT, centerT - currentSpan * 0.5);
    const endT = Math.min(stats.maxT, startT + currentSpan);
    return { startT, endT, span: endT - startT };
  }, [stats, zoomLevel, panOffset]);

  const width = 800;
  const height = 360;
  const padding = { top: 30, right: 30, bottom: 45, left: 70 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;

  // Scale coordinates
  const scaleX = (t: number) => {
    return padding.left + ((t - visibleRange.startT) / (visibleRange.span || 1)) * plotWidth;
  };

  const scaleY = (f: number) => {
    const fSpan = stats.maxF - stats.minF || 1;
    return padding.top + (1 - (f - stats.minF) / fSpan) * plotHeight;
  };

  const handleZoom = (factor: number) => {
    setZoomLevel(prev => Math.min(Math.max(1, prev * factor), 20));
  };

  const handleReset = () => {
    setZoomLevel(1);
    setPanOffset(0);
    setHoveredPoint(null);
  };

  const handlePan = (direction: 'left' | 'right') => {
    const shift = (stats.maxT - stats.minT) * 0.1 / zoomLevel;
    setPanOffset(prev => prev + (direction === 'left' ? -shift : shift));
  };

  // Downsample or filter visible points for smooth rendering
  const visiblePoints = useMemo(() => {
    return points.filter(p => p.time >= visibleRange.startT && p.time <= visibleRange.endT);
  }, [points, visibleRange]);

  return (
    <div className="bg-space-900 border border-slate-800 rounded-xl p-5 shadow-xl relative backdrop-blur-sm">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 mb-4 pb-3 border-b border-slate-800">
        <div>
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-transit-cyan animate-pulse"></span>
            <h3 className="text-base font-semibold text-slate-100">{title}</h3>
            <span className="px-2 py-0.5 text-xs font-mono rounded bg-cyan-950/60 text-cyan-400 border border-cyan-800/50">
              {targetName}
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1 font-mono">
            Time System: BKJD (BJD - 2454833.0) ? Flux: Synthetic normalized flux (PDCSAP_FLUX-like); not observed NASA FITS data
          </p>
        </div>

        {/* Toolbar */}
        <div className="flex items-center gap-2">
          <label className="flex items-center gap-1.5 text-xs text-slate-400 mr-2 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={showQualityFlags}
              onChange={(e) => setShowQualityFlags(e.target.checked)}
              className="rounded bg-space-800 border-slate-700 text-cyan-500 focus:ring-0"
            />
            Quality Flags
          </label>

          <button
            onClick={() => handlePan('left')}
            disabled={zoomLevel <= 1}
            title="Pan Left"
            className="p-1.5 rounded bg-space-800 hover:bg-space-700 text-slate-300 disabled:opacity-40 text-xs font-mono"
          >
            ◀
          </button>
          <button
            onClick={() => handlePan('right')}
            disabled={zoomLevel <= 1}
            title="Pan Right"
            className="p-1.5 rounded bg-space-800 hover:bg-space-700 text-slate-300 disabled:opacity-40 text-xs font-mono"
          >
            ▶
          </button>

          <button
            onClick={() => handleZoom(1.5)}
            title="Zoom In"
            className="p-1.5 rounded bg-space-800 hover:bg-space-700 text-slate-300 transition-colors"
          >
            <ZoomIn className="w-4 h-4" />
          </button>
          <button
            onClick={() => handleZoom(0.67)}
            disabled={zoomLevel <= 1}
            title="Zoom Out"
            className="p-1.5 rounded bg-space-800 hover:bg-space-700 text-slate-300 disabled:opacity-40 transition-colors"
          >
            <ZoomOut className="w-4 h-4" />
          </button>
          <button
            onClick={handleReset}
            title="Reset View"
            className="p-1.5 rounded bg-space-800 hover:bg-space-700 text-slate-300 transition-colors"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* SVG Canvas */}
      <div ref={containerRef} className="relative overflow-hidden w-full select-none">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto"
          style={{ maxHeight: '420px' }}
        >
          <defs>
            <linearGradient id="transitGlow" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#06B6D4" stopOpacity="0.25" />
              <stop offset="100%" stopColor="#06B6D4" stopOpacity="0.0" />
            </linearGradient>
            <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
              <path d="M 40 0 L 0 0 0 40" fill="none" stroke="#1E293B" strokeWidth="0.75" strokeDasharray="3 3" />
            </pattern>
          </defs>

          {/* Background Grid */}
          <rect x={padding.left} y={padding.top} width={plotWidth} height={plotHeight} fill="url(#grid)" />
          <rect x={padding.left} y={padding.top} width={plotWidth} height={plotHeight} fill="none" stroke="#334155" strokeWidth="1" />

          {/* Reference baseline line (flux = 1.0) */}
          {1.0 >= stats.minF && 1.0 <= stats.maxF && (
            <line
              x1={padding.left}
              y1={scaleY(1.0)}
              x2={padding.left + plotWidth}
              y2={scaleY(1.0)}
              stroke="#06B6D4"
              strokeDasharray="4 4"
              strokeWidth="1.2"
              opacity="0.6"
            />
          )}

          {/* Transit Regions highlighting */}
          {visiblePoints.filter(p => p.is_transit).map((p, idx) => (
            <rect
              key={`transit-bg-${idx}`}
              x={scaleX(p.time) - 1.5}
              y={padding.top}
              width={3}
              height={plotHeight}
              fill="url(#transitGlow)"
              opacity={0.3}
            />
          ))}

          {/* Scatter Points */}
          {visiblePoints.map((p, i) => {
            const cx = scaleX(p.time);
            const cy = scaleY(p.flux);
            const isFlagged = showQualityFlags && p.quality && p.quality > 0;
            return (
              <circle
                key={`pt-${i}`}
                cx={cx}
                cy={cy}
                r={p.is_transit ? 2.5 : 2}
                fill={isFlagged ? '#F43F5E' : p.is_transit ? '#38BDF8' : '#94A3B8'}
                opacity={p.is_transit ? 0.95 : 0.75}
                className="cursor-pointer hover:r-4 transition-all"
                onMouseEnter={() => setHoveredPoint(p)}
              />
            );
          })}

          {/* Transit Depth Annotation Bracket if transit occurs in view */}
          {transitDepthPpm && (
            <g transform={`translate(${padding.left + 20}, ${padding.top + 20})`}>
              <rect x="0" y="0" width="180" height="48" rx="6" fill="#0B1124" stroke="#1E293B" opacity="0.9" />
              <text x="10" y="20" fill="#94A3B8" fontSize="11" fontFamily="JetBrains Mono">
                Illustrative depth: <tspan fill="#38BDF8" fontWeight="bold">{(transitDepthPpm).toFixed(1)} ppm</tspan>
              </text>
              <text x="10" y="36" fill="#94A3B8" fontSize="11" fontFamily="JetBrains Mono">
                Duration: <tspan fill="#38BDF8">{durationHrs?.toFixed(2) || '—'} hrs</tspan>
              </text>
            </g>
          )}

          {/* Y Axis Ticks */}
          {[0, 0.25, 0.5, 0.75, 1].map((pct, i) => {
            const fVal = stats.minF + (stats.maxF - stats.minF) * (1 - pct);
            const y = padding.top + pct * plotHeight;
            return (
              <g key={`y-tick-${i}`}>
                <line x1={padding.left - 5} y1={y} x2={padding.left} y2={y} stroke="#64748B" />
                <text
                  x={padding.left - 10}
                  y={y + 4}
                  fill="#94A3B8"
                  fontSize="10"
                  fontFamily="JetBrains Mono"
                  textAnchor="end"
                >
                  {fVal.toFixed(5)}
                </text>
              </g>
            );
          })}

          {/* X Axis Ticks */}
          {[0, 0.25, 0.5, 0.75, 1].map((pct, i) => {
            const tVal = visibleRange.startT + visibleRange.span * pct;
            const x = padding.left + pct * plotWidth;
            return (
              <g key={`x-tick-${i}`}>
                <line x1={x} y1={padding.top + plotHeight} x2={x} y2={padding.top + plotHeight + 5} stroke="#64748B" />
                <text
                  x={x}
                  y={padding.top + plotHeight + 18}
                  fill="#94A3B8"
                  fontSize="10"
                  fontFamily="JetBrains Mono"
                  textAnchor="middle"
                >
                  {tVal.toFixed(2)}
                </text>
              </g>
            );
          })}

          {/* Axis Labels */}
          <text
            x={padding.left + plotWidth / 2}
            y={height - 8}
            fill="#CBD5E1"
            fontSize="11"
            fontWeight="500"
            textAnchor="middle"
          >
            Time [BKJD = BJD − 2454833.0]
          </text>
          <text
            x={-height / 2}
            y="20"
            transform="rotate(-90)"
            fill="#CBD5E1"
            fontSize="11"
            fontWeight="500"
            textAnchor="middle"
          >
            Synthetic Relative Flux (PDCSAP_FLUX-like)
          </text>
        </svg>

        {/* Hover Tooltip Overlay */}
        {hoveredPoint && (
          <div className="absolute top-4 right-4 bg-space-950/90 border border-cyan-500/30 p-2.5 rounded-lg text-xs font-mono shadow-2xl backdrop-blur-md pointer-events-none">
            <div className="text-cyan-400 font-bold mb-1">Illustrative Synthetic Sample</div>
            <div className="text-slate-300">Time: <span className="text-white">{hoveredPoint.time} BKJD</span></div>
            <div className="text-slate-300">Flux: <span className="text-white">{hoveredPoint.flux}</span></div>
            {hoveredPoint.flux_err && (
              <div className="text-slate-300">1σ Err: <span className="text-slate-400">{hoveredPoint.flux_err}</span></div>
            )}
            <div className="text-slate-300">
              Quality Flag (simulated): <span className={hoveredPoint.quality ? 'text-rose-400 font-bold' : 'text-emerald-400'}>
                {hoveredPoint.quality ? `0x${hoveredPoint.quality.toString(16)} (Simulated quality flags)` : '0 (Synthetic nominal samples)'}
              </span>
            </div>
            {hoveredPoint.is_transit && (
              <div className="text-cyan-300 font-semibold mt-1">? Simulated transit sample (synthetic)</div>
            )}
          </div>
        )}
      </div>

      {/* Metrics footer bar */}
      <div className="mt-3 pt-3 border-t border-slate-800/80 flex flex-wrap items-center justify-between text-xs font-mono text-slate-400 gap-2">
        <div className="flex items-center gap-4">
          <span>Points Displayed: <strong className="text-slate-200">{visiblePoints.length}</strong></span>
          <span>Zoom: <strong className="text-cyan-400">{zoomLevel.toFixed(1)}x</strong></span>
          {periodDays && <span>Period: <strong className="text-slate-200">{periodDays.toFixed(4)} d</strong></span>}
        </div>
        <div className="flex items-center gap-3">
          <span className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-slate-400"></span> Synthetic nominal samples
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-transit-sky"></span> Simulated transit samples
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-rose-500"></span> Simulated quality flags
          </span>
        </div>
      </div>
    </div>
  );
};
