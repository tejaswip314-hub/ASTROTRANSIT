import React, { useState, useEffect } from 'react';
import { ModelMetrics } from '../types';
import { apiClient } from '../api/client';
import { ConfusionMatrixPlot } from '../components/charts/ConfusionMatrixPlot';
import { ROCCurvePlot } from '../components/charts/ROCCurvePlot';
import { Cpu, AlertTriangle, ShieldCheck, Layers } from 'lucide-react';

export const MachineLearningPage: React.FC = () => {
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [_loading, setLoading] = useState<boolean>(true);
  const [enableBenchmarkDemo, setEnableBenchmarkDemo] = useState<boolean>(false);

  useEffect(() => {
    async function loadMetrics() {
      setLoading(true);
      const data = await apiClient.getMetrics();
      setMetrics(data);
      setLoading(false);
    }
    loadMetrics();
  }, []);

  const simulatedDemoMatrix = {
    true_positive: 384,
    false_positive: 42,
    true_negative: 418,
    false_negative: 36,
  };

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-xl backdrop-blur-md">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2.5">
              <Cpu className="w-6 h-6 text-cyan-400" />
              <h1 className="text-2xl font-bold text-white tracking-tight">1D CNN Model Evaluation</h1>
            </div>
            <p className="text-xs text-slate-400 font-mono mt-1">
              Supervised Binary Classification: Planetary Candidate-like vs False-Positive-like
            </p>
          </div>

          {/* Interactive Benchmark Sandbox Toggle */}
          <div className="flex items-center gap-3 bg-space-950 p-2 rounded-xl border border-slate-800 text-xs font-mono">
            <span className="text-slate-400">Diagnostic Sandbox:</span>
            <button
              onClick={() => setEnableBenchmarkDemo(!enableBenchmarkDemo)}
              className={`px-3 py-1.5 rounded-lg border transition-all ${
                enableBenchmarkDemo
                  ? 'bg-amber-950 text-amber-300 border-amber-700 font-bold'
                  : 'bg-space-850 text-slate-400 border-slate-700 hover:text-slate-200'
              }`}
            >
              {enableBenchmarkDemo ? 'Disable Sandbox' : 'Inspect Diagnostic Demo'}
            </button>
          </div>
        </div>
      </div>

      {/* Honest Scientific Status Banner */}
      {(!enableBenchmarkDemo || metrics?.status === 'no_verified_artefact_available') && (
        <div className="bg-space-900 border border-amber-800/60 rounded-2xl p-6 shadow-xl relative overflow-hidden">
          <div className="flex items-start gap-4">
            <div className="p-3 rounded-xl bg-amber-950/80 border border-amber-700 text-amber-400 shrink-0">
              <AlertTriangle className="w-6 h-6" />
            </div>
            <div className="space-y-2">
              <div className="flex items-center gap-2">
                <h3 className="text-base font-bold text-white font-mono">
                  STATUS: NO VERIFIED ARTEFACT AVAILABLE
                </h3>
                <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-amber-950 text-amber-400 border border-amber-800">
                  PIPELINE GATING
                </span>
              </div>
              <p className="text-xs text-slate-300 font-sans leading-relaxed">
                In strict compliance with <strong>AGENTS.md §3 (Scientific Integrity)</strong>, this application never
                displays fabricated accuracies or unexecuted evaluation metrics.
                The official offline training pipeline (Day 4) has not generated a verified <code className="text-cyan-400 font-mono">metrics.json</code> artifact in <code className="text-cyan-400 font-mono">models/</code>.
              </p>
              <div className="text-xs font-mono text-slate-400 pt-1">
                Reason: Local verified data currently consists of 1 FITS file (KIC 10797460) and 30 planned pilot targets,
                which is insufficient for meaningful deep neural network generalization.
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Benchmark Sandbox Notice if enabled */}
      {enableBenchmarkDemo && (
        <div className="bg-amber-950/30 border border-amber-700/80 rounded-2xl p-4 text-xs font-mono text-amber-300 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-amber-400 animate-ping"></span>
            <strong>ACTIVE VIEW: [BENCHMARK SIMULATION DEMO — UNVALIDATED]</strong>
          </div>
          <span className="text-amber-400/80">Values are illustrative for UI contract verification</span>
        </div>
      )}

      {/* Model Performance Metrics (Rendered when Demo is toggled or when backend metrics exist) */}
      {enableBenchmarkDemo && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <ConfusionMatrixPlot
            matrix={simulatedDemoMatrix}
            title="Simulated Test-Set Confusion Matrix"
            isDemo={true}
          />
          <ROCCurvePlot
            rocAuc={0.932}
            title="Simulated Receiver Operating Characteristic"
            isDemo={true}
          />
        </div>
      )}

      {/* 1D CNN Architecture & Engineering Specifications */}
      <div className="bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
        <div className="flex items-center gap-2 mb-4 pb-3 border-b border-slate-800">
          <Layers className="w-5 h-5 text-cyan-400" />
          <h3 className="text-base font-bold text-white">1D CNN Model Architecture & Pipeline Contracts</h3>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 font-mono text-xs">
          {/* Layer Breakdown */}
          <div className="space-y-3">
            <div className="text-slate-200 font-bold flex items-center gap-1.5 text-xs">
              <span className="w-2 h-2 rounded-full bg-cyan-400"></span> Layer Stack (Fixed 256-Sample Window)
            </div>
            <div className="space-y-1.5 bg-space-950 p-4 rounded-xl border border-slate-800 text-[11px]">
              <div className="flex justify-between py-1 border-b border-slate-850">
                <span className="text-slate-400">Input Layer:</span>
                <span className="text-cyan-300">Tensor (Batch, 256, 1)</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-850">
                <span className="text-slate-400">Conv1D Block 1:</span>
                <span className="text-slate-200">32 filters, k=5, BatchNorm, ReLU, MaxPool(2)</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-850">
                <span className="text-slate-400">Conv1D Block 2:</span>
                <span className="text-slate-200">64 filters, k=5, BatchNorm, ReLU, MaxPool(2)</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-850">
                <span className="text-slate-400">Conv1D Block 3:</span>
                <span className="text-slate-200">128 filters, k=3, BatchNorm, ReLU</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-850">
                <span className="text-slate-400">Pooling:</span>
                <span className="text-slate-200">GlobalAveragePooling1D</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-850">
                <span className="text-slate-400">Dense Classifier:</span>
                <span className="text-slate-200">Dense(64, relu) + Dropout(0.3)</span>
              </div>
              <div className="flex justify-between py-1">
                <span className="text-slate-400">Output:</span>
                <span className="text-emerald-400 font-bold">Dense(1, Sigmoid) ∈ [0, 1]</span>
              </div>
            </div>
          </div>

          {/* Scientific Method & Policies */}
          <div className="space-y-3">
            <div className="text-slate-200 font-bold flex items-center gap-1.5 text-xs">
              <ShieldCheck className="w-4 h-4 text-emerald-400" /> Scientific Policies & Integrity
            </div>
            <div className="space-y-2 bg-space-950 p-4 rounded-xl border border-slate-800 text-[11px] text-slate-300">
              <div className="flex items-start gap-2">
                <span className="text-cyan-400 font-bold">•</span>
                <span><strong>Policy D-001:</strong> Supervised target is <code className="text-cyan-400">koi_pdisposition</code> (Candidate vs False Positive). Confirmed KOIs excluded from training positives.</span>
              </div>
              <div className="flex items-start gap-2">
                <span className="text-cyan-400 font-bold">•</span>
                <span><strong>Data Leakage Rule:</strong> Train/validation/test splits are grouped strictly by <strong>KEPID</strong>. A star may never appear in more than one partition.</span>
              </div>
              <div className="flex items-start gap-2">
                <span className="text-cyan-400 font-bold">•</span>
                <span><strong>Frozen Test Set:</strong> Zero hyperparameter tuning or early stopping on the test split. Threshold selected on validation only.</span>
              </div>
              <div className="flex items-start gap-2">
                <span className="text-cyan-400 font-bold">•</span>
                <span><strong>Uncalibrated Score:</strong> The CNN score represents candidate-likeness, not a physical probability of exoplanetary discovery.</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
