import React from 'react';

interface Props {
  matrix: {
    true_positive: number;
    false_positive: number;
    true_negative: number;
    false_negative: number;
  };
  title?: string;
  isDemo?: boolean;
}

export const ConfusionMatrixPlot: React.FC<Props> = ({
  matrix,
  title = 'Evaluation Confusion Matrix',
  isDemo = false,
}) => {
  const { true_positive: tp, false_positive: fp, true_negative: tn, false_negative: fn } = matrix;
  const total = tp + fp + tn + fn || 1;

  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
  const accuracy = (tp + tn) / total;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return (
    <div className="bg-space-900 border border-slate-800 rounded-xl p-5 shadow-xl backdrop-blur-sm">
      <div className="flex items-center justify-between mb-4 pb-3 border-b border-slate-800">
        <div>
          <h3 className="text-base font-semibold text-slate-100">{title}</h3>
          <p className="text-xs text-slate-400 font-mono mt-0.5">
            Binary Classification: Planetary-Candidate-like (1) vs False-Positive-like (0)
          </p>
        </div>
        {isDemo && (
          <span className="px-2 py-0.5 text-xs font-mono rounded bg-amber-950/60 text-amber-400 border border-amber-800/50">
            DEMO SIMULATION
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 items-center">
        {/* Matrix Visualization */}
        <div className="relative">
          <div className="text-center text-xs font-mono text-slate-400 mb-2">
            Predicted Class
          </div>
          <div className="flex items-center">
            <div className="text-xs font-mono text-slate-400 -rotate-90 -mr-4 select-none w-16 text-center">
              Actual
            </div>

            <div className="grid grid-cols-2 gap-3 flex-1">
              {/* Top Left: TP */}
              <div className="bg-cyan-950/40 border border-cyan-800/60 rounded-lg p-4 text-center">
                <div className="text-xs text-cyan-400 font-mono mb-1">True Positive (TP)</div>
                <div className="text-2xl font-bold font-mono text-cyan-200">{tp}</div>
                <div className="text-xs text-slate-400 mt-1 font-mono">
                  {((tp / total) * 100).toFixed(1)}%
                </div>
              </div>

              {/* Top Right: FN */}
              <div className="bg-rose-950/30 border border-rose-800/50 rounded-lg p-4 text-center">
                <div className="text-xs text-rose-400 font-mono mb-1">False Negative (FN)</div>
                <div className="text-2xl font-bold font-mono text-rose-200">{fn}</div>
                <div className="text-xs text-slate-400 mt-1 font-mono">
                  {((fn / total) * 100).toFixed(1)}%
                </div>
              </div>

              {/* Bottom Left: FP */}
              <div className="bg-amber-950/30 border border-amber-800/50 rounded-lg p-4 text-center">
                <div className="text-xs text-amber-400 font-mono mb-1">False Positive (FP)</div>
                <div className="text-2xl font-bold font-mono text-amber-200">{fp}</div>
                <div className="text-xs text-slate-400 mt-1 font-mono">
                  {((fp / total) * 100).toFixed(1)}%
                </div>
              </div>

              {/* Bottom Right: TN */}
              <div className="bg-space-800/80 border border-slate-700 rounded-lg p-4 text-center">
                <div className="text-xs text-slate-300 font-mono mb-1">True Negative (TN)</div>
                <div className="text-2xl font-bold font-mono text-slate-100">{tn}</div>
                <div className="text-xs text-slate-400 mt-1 font-mono">
                  {((tn / total) * 100).toFixed(1)}%
                </div>
              </div>
            </div>
          </div>
          <div className="flex justify-around text-xs font-mono text-slate-400 mt-2 pl-8">
            <span>Predicted Candidate (1)</span>
            <span>Predicted False Pos (0)</span>
          </div>
        </div>

        {/* Calculated Performance Metrics */}
        <div className="space-y-3 font-mono">
          <div className="bg-space-850 p-3 rounded-lg border border-slate-800 flex justify-between items-center">
            <span className="text-xs text-slate-400">Accuracy (Overall):</span>
            <span className="text-sm font-bold text-slate-100">{(accuracy * 100).toFixed(2)}%</span>
          </div>
          <div className="bg-space-850 p-3 rounded-lg border border-slate-800 flex justify-between items-center">
            <span className="text-xs text-slate-400">Precision (TP / (TP + FP)):</span>
            <span className="text-sm font-bold text-cyan-300">{(precision * 100).toFixed(2)}%</span>
          </div>
          <div className="bg-space-850 p-3 rounded-lg border border-slate-800 flex justify-between items-center">
            <span className="text-xs text-slate-400">Recall / Sensitivity (TP / (TP + FN)):</span>
            <span className="text-sm font-bold text-transit-sky">{(recall * 100).toFixed(2)}%</span>
          </div>
          <div className="bg-space-850 p-3 rounded-lg border border-slate-800 flex justify-between items-center">
            <span className="text-xs text-slate-400">Specificity (TN / (TN + FP)):</span>
            <span className="text-sm font-bold text-slate-300">{(specificity * 100).toFixed(2)}%</span>
          </div>
          <div className="bg-space-850 p-3 rounded-lg border border-cyan-900/40 flex justify-between items-center">
            <span className="text-xs text-cyan-400 font-semibold">Harmonic Mean F1-Score:</span>
            <span className="text-base font-bold text-cyan-300">{f1.toFixed(4)}</span>
          </div>
        </div>
      </div>
    </div>
  );
};
