import React, { useMemo } from 'react';
import { BLSSpectrum } from '../../types';
import { Activity } from 'lucide-react';

interface Props {
  spectrum: BLSSpectrum;
  targetName?: string;
  onSelectPeriod?: (p: number) => void;
}

export const BLSPeriodogram: React.FC<Props> = ({
  spectrum,
  targetName = 'Target',
  onSelectPeriod,
}) => {
  const { periods, powers, best_period, snr } = spectrum;

  const stats = useMemo(() => {
    let minP = Math.min(...periods);
    let maxP = Math.max(...periods);
    let maxPower = Math.max(...powers);
    return { minP, maxP, maxPower: Math.max(maxPower, 0.5) };
  }, [periods, powers]);

  const width = 800;
  const height = 300;
  const padding = { top: 25, right: 30, bottom: 45, left: 65 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;

  const scaleX = (p: number) => {
    return padding.left + ((p - stats.minP) / (stats.maxP - stats.minP || 1)) * plotWidth;
  };

  const scaleY = (pow: number) => {
    return padding.top + (1 - pow / stats.maxPower) * plotHeight;
  };

  const pathD = useMemo(() => {
    return periods.reduce((acc, p, idx) => {
      const x = scaleX(p);
      const y = scaleY(powers[idx]);
      return idx === 0 ? `M ${x} ${y}` : `${acc} L ${x} ${y}`;
    }, '');
  }, [periods, powers, stats]);

  const areaD = useMemo(() => {
    if (!periods.length) return '';
    const firstX = scaleX(periods[0]);
    const lastX = scaleX(periods[periods.length - 1]);
    const baseY = padding.top + plotHeight;
    return `${pathD} L ${lastX} ${baseY} L ${firstX} ${baseY} Z`;
  }, [pathD, periods, stats]);

  return (
    <div className="bg-space-900 border border-slate-800 rounded-xl p-5 shadow-xl backdrop-blur-sm">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-4 pb-3 border-b border-slate-800">
        <div>
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-cyan-400" />
            <h3 className="text-base font-semibold text-slate-100">Box Least Squares (BLS) Periodogram <span className="text-amber-400 text-xs font-mono">(Illustrative Demo)</span></h3>
            <span className="px-2 py-0.5 text-xs font-mono rounded bg-cyan-950/60 text-cyan-400 border border-cyan-800/50">
              {targetName}
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1 font-mono">
            Illustrative synthetic spectrum (not from NASA observations; not an independent ASTROTRANSIT BLS discovery run). Display uses uniform period sampling for demo only.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="px-3 py-1 rounded bg-space-800 border border-slate-700 text-xs font-mono flex items-center gap-2">
            <span className="text-slate-400">Illustrative peak:</span>
            <strong className="text-cyan-300">{best_period.toFixed(4)} d</strong>
          </div>
          <div className="px-3 py-1 rounded bg-space-800 border border-slate-700 text-xs font-mono flex items-center gap-2">
            <span className="text-slate-400">Illustrative S/N:</span>
            <strong className="text-emerald-400">{snr.toFixed(1)}</strong>
          </div>
        </div>
      </div>

      <div className="relative overflow-hidden w-full select-none">
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto">
          <defs>
            <linearGradient id="blsAreaGlow" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#06B6D4" stopOpacity="0.35" />
              <stop offset="100%" stopColor="#06B6D4" stopOpacity="0.02" />
            </linearGradient>
            <pattern id="blsGrid" width="40" height="40" patternUnits="userSpaceOnUse">
              <path d="M 40 0 L 0 0 0 40" fill="none" stroke="#1E293B" strokeWidth="0.75" strokeDasharray="3 3" />
            </pattern>
          </defs>

          {/* Grid */}
          <rect x={padding.left} y={padding.top} width={plotWidth} height={plotHeight} fill="url(#blsGrid)" />
          <rect x={padding.left} y={padding.top} width={plotWidth} height={plotHeight} fill="none" stroke="#334155" strokeWidth="1" />

          {/* Peak period vertical line indicator */}
          <line
            x1={scaleX(best_period)}
            y1={padding.top}
            x2={scaleX(best_period)}
            y2={padding.top + plotHeight}
            stroke="#38BDF8"
            strokeDasharray="3 3"
            strokeWidth="1.5"
          />

          {/* Harmonic lines (P/2 and 2P if within range) */}
          {best_period * 0.5 >= stats.minP && (
            <line
              x1={scaleX(best_period * 0.5)}
              y1={padding.top}
              x2={scaleX(best_period * 0.5)}
              y2={padding.top + plotHeight}
              stroke="#A855F7"
              strokeDasharray="2 2"
              strokeWidth="1"
              opacity="0.6"
            />
          )}

          {/* Shaded Area */}
          <path d={areaD} fill="url(#blsAreaGlow)" />

          {/* Curve */}
          <path d={pathD} fill="none" stroke="#06B6D4" strokeWidth="2" />

          {/* Peak Marker Tag */}
          <g transform={`translate(${scaleX(best_period)}, ${padding.top + 15})`}>
            <circle cx="0" cy="0" r="4" fill="#38BDF8" />
            <rect x="-45" y="-24" width="90" height="20" rx="4" fill="#070C18" stroke="#38BDF8" strokeWidth="1" />
            <text x="0" y="-10" fill="#38BDF8" fontSize="10" fontFamily="JetBrains Mono" textAnchor="middle" fontWeight="bold">
              {best_period.toFixed(4)} d
            </text>
          </g>

          {/* Y Axis Ticks */}
          {[0, 0.25, 0.5, 0.75, 1].map((pct, i) => {
            const powVal = stats.maxPower * (1 - pct);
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
                  {powVal.toFixed(2)}
                </text>
              </g>
            );
          })}

          {/* X Axis Ticks */}
          {[0, 0.25, 0.5, 0.75, 1].map((pct, i) => {
            const pVal = stats.minP + (stats.maxP - stats.minP) * pct;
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
                  {pVal.toFixed(2)}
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
            Trial Orbital Period [days]
          </text>
          <text
            x={-height / 2}
            y="18"
            transform="rotate(-90)"
            fill="#CBD5E1"
            fontSize="11"
            fontWeight="500"
            textAnchor="middle"
          >
            BLS Spectrum Power (SR)
          </text>
        </svg>
      </div>

      <div className="mt-3 pt-3 border-t border-slate-800 flex flex-wrap items-center justify-between text-xs font-mono text-slate-400 gap-3">
        <div className="flex items-center gap-4">
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 bg-transit-cyan rounded-sm"></span> Illustrative BLS-like power
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-transit-sky border-t border-dashed"></span> Illustrative peak marker
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-purple-500 border-t border-dotted"></span> Subharmonic
          </span>
        </div>
        <div className="text-slate-400 max-w-xl text-right">
          Illustrative demo only (no independent ASTROTRANSIT BLS discovery run). Reference config (config/search.yaml, D-012): period 0.5?300.0 days; transit-duration grid 1.0?11.0 hours.
        </div>
      </div>
    </div>
  );
};
