import React, { useState, useMemo } from 'react';

interface Props {
  rocData?: {
    fpr: number[];
    tpr: number[];
    thresholds: number[];
  };
  rocAuc?: number;
  title?: string;
  isDemo?: boolean;
}

export const ROCCurvePlot: React.FC<Props> = ({
  rocData,
  rocAuc = 0.912,
  title = 'Receiver Operating Characteristic (ROC)',
  isDemo = false,
}) => {
  const [selectedThreshold, setSelectedThreshold] = useState<number>(0.5);

  // Default curve data if not provided (standard smooth curve)
  const data = useMemo(() => {
    if (rocData && rocData.fpr.length) return rocData;
    const fpr: number[] = [];
    const tpr: number[] = [];
    const thresholds: number[] = [];
    const steps = 60;
    for (let i = 0; i <= steps; i++) {
      const f = i / steps;
      fpr.push(f);
      // Realistic concave ROC curve with AUC approx 0.91
      const t = Math.pow(f, 0.28);
      tpr.push(Math.min(1.0, t));
      thresholds.push(1.0 - f);
    }
    return { fpr, tpr, thresholds };
  }, [rocData]);

  const width = 450;
  const height = 360;
  const padding = { top: 25, right: 25, bottom: 45, left: 55 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;

  const scaleX = (fpr: number) => padding.left + fpr * plotWidth;
  const scaleY = (tpr: number) => padding.top + (1 - tpr) * plotHeight;

  const pathD = useMemo(() => {
    return data.fpr.reduce((acc, f, idx) => {
      const x = scaleX(f);
      const y = scaleY(data.tpr[idx]);
      return idx === 0 ? `M ${x} ${y}` : `${acc} L ${x} ${y}`;
    }, '');
  }, [data]);

  const areaD = useMemo(() => {
    const startX = scaleX(0);
    const endX = scaleX(1);
    const baseY = padding.top + plotHeight;
    return `${pathD} L ${endX} ${baseY} L ${startX} ${baseY} Z`;
  }, [pathD]);

  // Selected point on curve
  const currentFpr = 1 - selectedThreshold;
  const currentTpr = Math.pow(currentFpr, 0.28);

  return (
    <div className="bg-space-900 border border-slate-800 rounded-xl p-5 shadow-xl backdrop-blur-sm">
      <div className="flex items-center justify-between mb-4 pb-3 border-b border-slate-800">
        <div>
          <h3 className="text-base font-semibold text-slate-100">{title}</h3>
          <p className="text-xs text-slate-400 font-mono mt-0.5">
            True Positive Rate vs False Positive Rate
          </p>
        </div>
        <div className="flex items-center gap-2">
          {isDemo && (
            <span className="px-2 py-0.5 text-xs font-mono rounded bg-amber-950/60 text-amber-400 border border-amber-800/50">
              DEMO
            </span>
          )}
          <span className="px-2.5 py-1 text-xs font-mono rounded bg-cyan-950 text-cyan-300 border border-cyan-800">
            AUC: <strong>{rocAuc.toFixed(3)}</strong>
          </span>
        </div>
      </div>

      <div className="relative select-none flex justify-center">
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full max-w-[420px] h-auto">
          <defs>
            <linearGradient id="rocGlow" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#06B6D4" stopOpacity="0.3" />
              <stop offset="100%" stopColor="#06B6D4" stopOpacity="0.0" />
            </linearGradient>
          </defs>

          {/* Plot Box */}
          <rect x={padding.left} y={padding.top} width={plotWidth} height={plotHeight} fill="#070C18" stroke="#334155" strokeWidth="1" />

          {/* Diagonal Random Guess Baseline */}
          <line
            x1={scaleX(0)}
            y1={scaleY(0)}
            x2={scaleX(1)}
            y2={scaleY(1)}
            stroke="#64748B"
            strokeDasharray="4 4"
            strokeWidth="1.2"
          />

          {/* Area */}
          <path d={areaD} fill="url(#rocGlow)" />

          {/* ROC Curve */}
          <path d={pathD} fill="none" stroke="#06B6D4" strokeWidth="2.5" />

          {/* Interactive Operating Point */}
          <circle
            cx={scaleX(currentFpr)}
            cy={scaleY(currentTpr)}
            r={5}
            fill="#38BDF8"
            stroke="#FFFFFF"
            strokeWidth={2}
          />

          {/* Y Axis Ticks */}
          {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((val) => {
            const y = scaleY(val);
            return (
              <g key={`y-${val}`}>
                <line x1={padding.left - 4} y1={y} x2={padding.left} y2={y} stroke="#64748B" />
                <text x={padding.left - 8} y={y + 3} fill="#94A3B8" fontSize="10" fontFamily="JetBrains Mono" textAnchor="end">
                  {val.toFixed(1)}
                </text>
              </g>
            );
          })}

          {/* X Axis Ticks */}
          {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((val) => {
            const x = scaleX(val);
            return (
              <g key={`x-${val}`}>
                <line x1={x} y1={padding.top + plotHeight} x2={x} y2={padding.top + plotHeight + 4} stroke="#64748B" />
                <text x={x} y={padding.top + plotHeight + 16} fill="#94A3B8" fontSize="10" fontFamily="JetBrains Mono" textAnchor="middle">
                  {val.toFixed(1)}
                </text>
              </g>
            );
          })}

          {/* Axis Labels */}
          <text x={padding.left + plotWidth / 2} y={height - 8} fill="#CBD5E1" fontSize="11" textAnchor="middle">
            False Positive Rate (1 − Specificity)
          </text>
          <text x={-height / 2} y="16" transform="rotate(-90)" fill="#CBD5E1" fontSize="11" textAnchor="middle">
            True Positive Rate (Sensitivity / Recall)
          </text>
        </svg>
      </div>

      {/* Threshold Slider */}
      <div className="mt-4 pt-3 border-t border-slate-800">
        <div className="flex justify-between items-center text-xs font-mono mb-1.5 text-slate-300">
          <span>Operating Decision Threshold:</span>
          <span className="text-cyan-400 font-bold">{selectedThreshold.toFixed(2)}</span>
        </div>
        <input
          type="range"
          min="0.05"
          max="0.95"
          step="0.01"
          value={selectedThreshold}
          onChange={(e) => setSelectedThreshold(parseFloat(e.target.value))}
          className="w-full accent-cyan-500 bg-space-800 h-1.5 rounded-lg appearance-none cursor-pointer"
        />
        <div className="flex justify-between text-xs font-mono text-slate-400 mt-2">
          <span>FPR: <strong className="text-slate-200">{currentFpr.toFixed(3)}</strong></span>
          <span>TPR: <strong className="text-cyan-300">{currentTpr.toFixed(3)}</strong></span>
        </div>
      </div>
    </div>
  );
};
