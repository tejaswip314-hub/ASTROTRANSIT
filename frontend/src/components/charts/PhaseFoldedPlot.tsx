import React, { useState, useMemo } from 'react';
import { LightCurvePoint } from '../../types';
import { calculatePhaseFold } from '../../data/astroData';
import { Layers, ZoomIn, ZoomOut } from 'lucide-react';

interface Props {
  points: LightCurvePoint[];
  period: number;
  epoch: number;
  depthPpm: number;
  durationHrs: number;
  targetName?: string;
}

export const PhaseFoldedPlot: React.FC<Props> = ({
  points,
  period,
  epoch,
  depthPpm,
  durationHrs,
  targetName = 'Target',
}) => {
  const [zoomToTransit, setZoomToTransit] = useState<boolean>(true);
  const [showBinnedOnly, setShowBinnedOnly] = useState<boolean>(false);

  const { folded, binnedData } = useMemo(() => {
    return calculatePhaseFold(points, period, epoch);
  }, [points, period, epoch]);

  // Phase range
  const phaseRange = zoomToTransit ? { min: -0.12, max: 0.12 } : { min: -0.5, max: 0.5 };
  const phaseSpan = phaseRange.max - phaseRange.min;

  // Filter points for phase range
  const visibleFolded = useMemo(() => {
    return folded.filter(p => p.phase >= phaseRange.min && p.phase <= phaseRange.max);
  }, [folded, phaseRange]);

  const visibleBinned = useMemo(() => {
    return binnedData.filter(p => p.phase >= phaseRange.min && p.phase <= phaseRange.max);
  }, [binnedData, phaseRange]);

  // Flux range
  const depthFraction = depthPpm / 1e6;
  const minFlux = 1.0 - depthFraction * 1.5;
  const maxFlux = 1.0 + depthFraction * 0.5;
  const fluxSpan = maxFlux - minFlux || 0.002;

  const width = 800;
  const height = 340;
  const padding = { top: 30, right: 30, bottom: 50, left: 70 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;

  const scaleX = (phase: number) => {
    return padding.left + ((phase - phaseRange.min) / phaseSpan) * plotWidth;
  };

  const scaleY = (flux: number) => {
    return padding.top + (1 - (flux - minFlux) / fluxSpan) * plotHeight;
  };

  // Generate model curve for overlay
  const durPhase = (durationHrs / 24.0) / period;
  const modelPoints = useMemo(() => {
    const pts: { x: number; y: number }[] = [];
    const steps = 120;
    const halfDur = durPhase / 2.0;
    const ingress = halfDur * 0.2;

    for (let i = 0; i <= steps; i++) {
      const p = phaseRange.min + (phaseSpan * i) / steps;
      let modelF = 1.0;
      const absP = Math.abs(p);
      if (absP < halfDur) {
        if (absP <= halfDur - ingress) {
          modelF = 1.0 - depthFraction;
        } else {
          const frac = (halfDur - absP) / ingress;
          modelF = 1.0 - depthFraction * (0.5 - 0.5 * Math.cos(Math.PI * frac));
        }
      }
      pts.push({ x: scaleX(p), y: scaleY(modelF) });
    }
    return pts;
  }, [phaseRange, phaseSpan, durPhase, depthFraction, minFlux, fluxSpan]);

  const modelPathD = useMemo(() => {
    return modelPoints.reduce((acc, pt, idx) => {
      return idx === 0 ? `M ${pt.x} ${pt.y}` : `${acc} L ${pt.x} ${pt.y}`;
    }, '');
  }, [modelPoints]);

  return (
    <div className="bg-space-900 border border-slate-800 rounded-xl p-5 shadow-xl backdrop-blur-sm">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 mb-4 pb-3 border-b border-slate-800">
        <div>
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-transit-sky"></span>
            <h3 className="text-base font-semibold text-slate-100">Phase-Folded Transit Profile <span className="text-amber-400 text-xs font-mono">(Illustrative Demo)</span></h3>
            <span className="px-2 py-0.5 text-xs font-mono rounded bg-sky-950/60 text-sky-400 border border-sky-800/50">
              P = {period.toFixed(5)} d
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1 font-mono">
            Folded onto catalogue epoch t0 (BKJD) • Transit Duration = {durationHrs.toFixed(2)} h
          </p>
        </div>

        {/* Toolbar */}
        <div className="flex items-center gap-2">
          <button
            onClick={() => setZoomToTransit(!zoomToTransit)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded bg-space-800 hover:bg-space-700 text-slate-200 text-xs font-mono border border-slate-700 transition-colors"
          >
            {zoomToTransit ? <ZoomOut className="w-3.5 h-3.5 text-cyan-400" /> : <ZoomIn className="w-3.5 h-3.5 text-cyan-400" />}
            {zoomToTransit ? 'Full Orbit [-0.5, 0.5]' : 'Transit Core [-0.12, 0.12]'}
          </button>

          <button
            onClick={() => setShowBinnedOnly(!showBinnedOnly)}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded text-xs font-mono border transition-colors ${
              showBinnedOnly
                ? 'bg-cyan-950 border-cyan-700 text-cyan-300'
                : 'bg-space-800 border-slate-700 text-slate-300 hover:bg-space-700'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            {showBinnedOnly ? 'Show All Points' : 'Binning Only'}
          </button>
        </div>
      </div>

      {/* SVG Plot */}
      <div className="relative overflow-hidden w-full select-none">
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto" style={{ maxHeight: '400px' }}>
          <defs>
            <pattern id="foldedGrid" width="40" height="40" patternUnits="userSpaceOnUse">
              <path d="M 40 0 L 0 0 0 40" fill="none" stroke="#1E293B" strokeWidth="0.75" strokeDasharray="3 3" />
            </pattern>
          </defs>

          {/* Grid */}
          <rect x={padding.left} y={padding.top} width={plotWidth} height={plotHeight} fill="url(#foldedGrid)" />
          <rect x={padding.left} y={padding.top} width={plotWidth} height={plotHeight} fill="none" stroke="#334155" strokeWidth="1" />

          {/* Center transit line (phase = 0) */}
          <line
            x1={scaleX(0)}
            y1={padding.top}
            x2={scaleX(0)}
            y2={padding.top + plotHeight}
            stroke="#06B6D4"
            strokeDasharray="4 4"
            strokeWidth="1.2"
            opacity="0.8"
          />

          {/* Baseline reference (flux = 1.0) */}
          <line
            x1={padding.left}
            y1={scaleY(1.0)}
            x2={padding.left + plotWidth}
            y2={scaleY(1.0)}
            stroke="#64748B"
            strokeDasharray="2 2"
            strokeWidth="1"
          />

          {/* Unbinned individual cadences */}
          {!showBinnedOnly && visibleFolded.map((pt, i) => (
            <circle
              key={`folded-pt-${i}`}
              cx={scaleX(pt.phase)}
              cy={scaleY(pt.flux)}
              r={1.8}
              fill="#38BDF8"
              opacity={0.35}
            />
          ))}

          {/* Binned points */}
          {visibleBinned.map((bin, i) => (
            <g key={`binned-${i}`}>
              <circle
                cx={scaleX(bin.phase)}
                cy={scaleY(bin.flux)}
                r={3.5}
                fill="#FFFFFF"
                stroke="#06B6D4"
                strokeWidth={1.5}
              />
            </g>
          ))}

          {/* Fitted Limb-Darkened Mandel-Agol Model Profile */}
          <path
            d={modelPathD}
            fill="none"
            stroke="#06B6D4"
            strokeWidth={2.5}
            className="filter drop-shadow-[0_0_8px_rgba(6,182,212,0.6)]"
          />

          {/* Y Axis Ticks */}
          {[0, 0.25, 0.5, 0.75, 1].map((pct, i) => {
            const fVal = minFlux + fluxSpan * (1 - pct);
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
            const pVal = phaseRange.min + phaseSpan * pct;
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
                  {pVal.toFixed(3)}
                </text>
              </g>
            );
          })}

          {/* Axis Labels */}
          <text
            x={padding.left + plotWidth / 2}
            y={height - 10}
            fill="#CBD5E1"
            fontSize="11"
            fontWeight="500"
            textAnchor="middle"
          >
            Orbital Phase [Cycle Units, Centered on t₀]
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
            Phase-Folded Flux
          </text>
        </svg>
      </div>

      {/* Legend & Parameters */}
      <div className="mt-3 pt-3 border-t border-slate-800 flex flex-wrap items-center justify-between text-xs font-mono text-slate-400 gap-3">
        <div className="flex items-center gap-4">
          <span className="flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-transit-cyan"></span> Illustrative analytic transit model
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-white border border-cyan-400"></span> Synthetic binned means
          </span>
          {!showBinnedOnly && (
            <span className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-transit-sky opacity-50"></span> Synthetic cadence samples
            </span>
          )}
        </div>
        <div>
          Illustrative model depth (catalogue value, not measured from NASA observations): <strong className="text-cyan-400">{depthPpm.toFixed(1)} ppm</strong> ({(depthFraction * 100).toFixed(4)}%)
        </div>
      </div>
    </div>
  );
};
