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

      {/* Honest Scientific Status Banner — Phase 21 unified contract */}
      {(!enableBenchmarkDemo ||
        metrics?.status === 'experimental_not_domain_validated' ||
        metrics?.status === 'no_verified_artefact_available') && (
        <div className="bg-space-900 border border-amber-800/60 rounded-2xl p-6 shadow-xl relative overflow-hidden">
          <div className="flex items-start gap-4">
            <div className="p-3 rounded-xl bg-amber-950/80 border border-amber-700 text-amber-400 shrink-0">
              <AlertTriangle className="w-6 h-6" />
            </div>
            <div className="space-y-2">
              <div className="flex items-center gap-2 flex-wrap">
                <h3 className="text-base font-bold text-white font-mono">
                  MODEL STATUS: SERVING AND TRAINING ARTIFACTS REPORTED SEPARATELY
                </h3>
                <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-amber-950 text-amber-400 border border-amber-800">
                  EXPERIMENTAL — DOMAIN VALIDATION PENDING
                </span>
              </div>
              <p className="text-xs text-slate-300 font-sans leading-relaxed">
                In strict compliance with <strong>AGENTS.md §3 (Scientific Integrity)</strong>, this application never
                displays fabricated accuracies or unexecuted evaluation metrics. Two distinct artifacts are reported
                by the backend unified model-status contract; neither state implies the other, and technical
                loadability never implies scientific validation.
              </p>
              <div className="text-xs font-mono text-slate-400 pt-1 space-y-1.5">
                {(() => {
                  const serving = metrics?.model_status?.serving_model;
                  const training = metrics?.model_status?.training_experiment;
                  if (!serving && !training) {
                    return (
                      <div>
                        Backend unavailable or model status not reported: serving and
                        training-experiment states cannot be determined. No threshold or
                        performance metrics are shown, and none are claimed.
                      </div>
                    );
                  }
                  return (
                    <>
                      <div>
                        <strong className="text-slate-200">Serving model (Phase 5 AstroNet-derived checkpoint):</strong>{' '}
                        {serving
                          ? serving.loaded
                            ? 'loaded in the backend process (experimental).'
                            : serving.checkpoint_present && serving.checkpoint_verified
                              ? 'present and hash-verified locally; not currently loaded (loads lazily on first inference).'
                              : serving.checkpoint_present
                                ? 'present but hash verification failed; inference fails closed.'
                                : 'not present locally; inference fails closed.'
                          : 'not reported.'}{' '}
                        Predictions on ASTROTRANSIT data are experimental; ASTROTRANSIT-domain
                        validation is pending.
                      </div>
                      <div>
                        <strong className="text-slate-200">Phase 19A training experiment (ASTROTRANSIT dual-branch):</strong>{' '}
                        {training?.training_completed
                          ? `training completed as an engineering experiment on ${training.n_samples ?? '?'} samples across ${training.n_kepids ?? '?'} KEPIDs (train ${training.train_samples ?? '?'} samples / ${training.train_kepids ?? '?'} KEPIDs; validation ${training.val_samples ?? '?'} / ${training.val_kepids ?? '?'}; test ${training.test_samples ?? '?'} / ${training.test_kepids ?? '?'}). Checkpoint ${training.checkpoint_verified ? 'hash-verified locally' : training.checkpoint_present ? 'present but not hash-verified' : 'not present'}.`
                          : training
                            ? 'no completed training run is reported.'
                            : 'not reported.'}{' '}
                        This artifact is <strong className="text-amber-300">not served</strong> by the backend, and it has
                        no scientifically selected threshold or performance claim.
                      </div>
                      <div>
                        Reason no performance metrics are shown: the labelled population is
                        insufficient for reliable ASTROTRANSIT CNN domain validation, threshold
                        selection, or scientific performance claims.
                      </div>
                    </>
                  );
                })()}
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
              <span className="w-2 h-2 rounded-full bg-cyan-400"></span> Dual-Branch CNN (Global + Local Views)
            </div>
            <div className="space-y-1.5 bg-space-950 p-4 rounded-xl border border-slate-800 text-[11px]">
              <div className="flex justify-between py-1 border-b border-slate-850">
                <span className="text-slate-400">Inputs:</span>
                <span className="text-cyan-300">global_view (2001, 1) + local_view (201, 1)</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-850">
                <span className="text-slate-400">Global branch:</span>
                <span className="text-slate-200">5 blocks × 2× Conv1D (16/32/64/128/256, k=5, ReLU) + MaxPool</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-850">
                <span className="text-slate-400">Local branch:</span>
                <span className="text-slate-200">2 blocks × 2× Conv1D (16/32, k=5, ReLU) + MaxPool</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-850">
                <span className="text-slate-400">Fusion:</span>
                <span className="text-slate-200">Flatten + concatenate (global before local)</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-850">
                <span className="text-slate-400">Dense classifier:</span>
                <span className="text-slate-200">4 × Dense(512, ReLU), dropout 0.0</span>
              </div>
              <div className="flex justify-between py-1">
                <span className="text-slate-400">Output:</span>
                <span className="text-emerald-400 font-bold">Dense(1, Sigmoid) ∈ [0, 1] (raw experimental score)</span>
              </div>
              <div className="pt-1 text-slate-500">
                The serving checkpoint is the external Phase 5 AstroNet TF2 artifact; the Phase 19A
                training run used an ASTROTRANSIT-owned builder with the same approved input shapes.
                Neither is ASTROTRANSIT-domain validated.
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
                <span><strong>Frozen Test Set:</strong> No threshold selection, test predictions, or test-performance claims are made for the current artifacts; the labelled population is too small for domain validation.</span>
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
