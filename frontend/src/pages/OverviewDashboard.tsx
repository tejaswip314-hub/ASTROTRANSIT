import React, { useEffect, useState } from 'react';
import {
  Orbit, Activity, Database, Cpu, Search, CheckCircle2, AlertTriangle, ArrowRight,
  ShieldCheck, Clock, Layers, Radio, FileCheck2, CircleDot, XCircle, Loader2,
  Telescope, BarChart3, Binary
} from 'lucide-react';
import { NavTab } from '../components/layout/Navbar';
import { BackendHealth, BackendReadiness, ModelMetrics } from '../types';
import { apiClient, CandidatesResult } from '../api/client';
import { CATALOGUE_SNAPSHOT_METADATA, VERIFIED_DOWNLOAD_MANIFEST } from '../data/astroData';
import { CosmicStarfield } from '../components/background/CosmicStarfield';

type ReadinessState =
  | BackendReadiness
  | { status: 'offline'; pipeline_available: false; model_loadable: false; notes: string[] };

interface Props {
  onNavigate: (tab: NavTab) => void;
  health: BackendHealth;
  readiness?: ReadinessState;
}

type LoadState = 'loading' | 'ready' | 'error';

function StatusPill({ tone, label }: { tone: 'ok' | 'warn' | 'idle' | 'bad' | 'live'; label: string }) {
  const styles: Record<string, string> = {
    ok: 'bg-emerald-950/70 text-emerald-300 border-emerald-800/80',
    warn: 'bg-amber-950/70 text-amber-300 border-amber-800/80',
    idle: 'bg-slate-900/80 text-slate-300 border-slate-700',
    bad: 'bg-rose-950/60 text-rose-300 border-rose-800/80',
    live: 'bg-cyan-950/70 text-cyan-300 border-cyan-800/80',
  };
  return (
    <span className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full border text-[10px] font-mono font-semibold ${styles[tone]}`}>
      <span className={`w-1.5 h-1.5 rounded-full ${tone === 'ok' || tone === 'live' ? 'bg-current animate-pulse' : 'bg-current'}`} />
      {label}
    </span>
  );
}

function MetricRow({ label, value, tone = 'text-slate-200' }: { label: string; value: React.ReactNode; tone?: string }) {
  return (
    <div className="flex items-center justify-between gap-3 text-[11px] font-mono">
      <span className="text-slate-400">{label}</span>
      <span className={`${tone} text-right`}>{value}</span>
    </div>
  );
}

export const OverviewDashboard: React.FC<Props> = ({ onNavigate, health, readiness }) => {
  const [datasetInfo, setDatasetInfo] = useState<any | null>(null);
  const [datasetState, setDatasetState] = useState<LoadState>('loading');
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [metricsState, setMetricsState] = useState<LoadState>('loading');
  const [candidates, setCandidates] = useState<CandidatesResult | null>(null);
  const [candidatesState, setCandidatesState] = useState<LoadState>('loading');

  useEffect(() => {
    let mounted = true;
    async function load() {
      try {
        const info = await apiClient.getDatasetsInfo();
        if (!mounted) return;
        setDatasetInfo(info);
        setDatasetState('ready');
      } catch {
        if (!mounted) return;
        setDatasetState('error');
      }

      try {
        const m = await apiClient.getMetrics();
        if (!mounted) return;
        setMetrics(m);
        setMetricsState('ready');
      } catch {
        if (!mounted) return;
        setMetricsState('error');
      }

      try {
        const c = await apiClient.getCandidates();
        if (!mounted) return;
        setCandidates(c);
        setCandidatesState('ready');
      } catch {
        if (!mounted) return;
        setCandidatesState('error');
      }
    }
    load();
    return () => { mounted = false; };
  }, []);

  const isLive = Boolean(datasetInfo?.is_live);
  const isStale = Boolean(datasetInfo?.is_stale);
  const manifestId = datasetInfo?.manifest_id || VERIFIED_DOWNLOAD_MANIFEST.manifest_id;
  const fitsCount = datasetInfo?.verified_fits_count ?? VERIFIED_DOWNLOAD_MANIFEST.verified_fits_count;
  const kepidCount = datasetInfo?.target_kepids_count ?? VERIFIED_DOWNLOAD_MANIFEST.target_kepids_count;
  const koiCount = datasetInfo?.total_koi_snapshot ?? CATALOGUE_SNAPSHOT_METADATA.row_count;
  const verificationTs = datasetInfo?.verification_timestamp || VERIFIED_DOWNLOAD_MANIFEST.verification_timestamp_utc;

  // Phase 21 unified contract: serving (Phase 5) and training-experiment
  // (Phase 19A) states are reported independently, never conflated.
  const modelStatus =
    metrics?.model_status ??
    (readiness && readiness.status !== 'offline' ? readiness.model_status : undefined) ??
    health.model_status;
  const serving = modelStatus?.serving_model;
  const trainingExperiment = modelStatus?.training_experiment;
  const backendOnline = Boolean(readiness && readiness.status !== 'offline');
  const servingLoaded = Boolean(backendOnline && serving?.loaded);
  const servingVerified = Boolean(
    backendOnline && serving?.checkpoint_present && serving?.checkpoint_verified,
  );
  const servingStateLabel = !backendOnline
    ? 'Unknown (backend offline)'
    : servingLoaded
      ? 'Loaded (experimental)'
      : servingVerified
        ? 'Verified, not loaded (experimental)'
        : serving
          ? serving.checkpoint_present
            ? 'Checkpoint present — hash mismatch (inference fails closed)'
            : 'No serving checkpoint present (inference fails closed)'
          : 'Not checked';
  const readinessKnown = Boolean(readiness);
  const modelStatusLabel = !readinessKnown
    ? 'Readiness not checked'
    : readiness?.status === 'offline'
      ? 'Backend unavailable / readiness unknown'
      : servingLoaded
        ? 'Phase 5 serving checkpoint loaded (experimental; not ASTROTRANSIT-domain validated)'
        : servingVerified
          ? 'Phase 5 serving checkpoint present and hash-verified, not yet loaded (experimental; not ASTROTRANSIT-domain validated)'
          : 'Phase 5 serving checkpoint unavailable; inference will fail closed';

  const candidateLabel = !candidates
    ? 'Checking...'
    : candidates.status === 'ok'
      ? `${candidates.candidates.length} verified candidates`
      : candidates.status === 'empty'
        ? 'No verified discovery artifact'
        : candidates.status === 'unavailable'
          ? 'Backend unavailable'
          : 'Candidate check error';

  const pipelineStages = [
    {
      name: 'Data acquisition (MAST FITS)',
      status: 'Verified local manifest',
      detail: `${fitsCount} FITS / ${kepidCount} KEPIDs (manifest-verified)`,
      tone: 'ok' as const,
      icon: <Database className="w-4 h-4" />,
    },
    {
      name: 'Preprocessing + D-008 BLS discovery',
      status: 'Implemented',
      detail: 'Pipeline code is implemented. Run state is not exposed by the API.',
      tone: 'idle' as const,
      icon: <Activity className="w-4 h-4" />,
    },
    {
      name: 'Supervised dataset builder',
      status: 'Implemented (unverified artifact)',
      detail: 'No verified training dataset artifact is reported by backend.',
      tone: 'warn' as const,
      icon: <Layers className="w-4 h-4" />,
    },
    {
      name: 'CNN serving / training experiments',
      status: servingLoaded
        ? 'Serving loaded (experimental)'
        : servingVerified
          ? 'Serving verified, not loaded (experimental)'
          : 'Serving unavailable',
      detail: !backendOnline
        ? 'Backend offline; serving and training-experiment states unknown.'
        : `${servingStateLabel}. ${
            trainingExperiment?.training_completed
              ? `Phase 19A dual-branch training completed experimentally (${trainingExperiment.n_samples ?? '?'} samples / ${trainingExperiment.n_kepids ?? '?'} KEPIDs); not served, no performance claim.`
              : 'Phase 19A training experiment not reported completed.'
          } Load state never implies ASTROTRANSIT-domain validation.`,
      tone: servingLoaded || servingVerified ? ('warn' as const) : ('bad' as const),
      icon: <Cpu className="w-4 h-4" />,
    },
  ];

  return (
    <div className="relative">
      <CosmicStarfield />
      <div className="relative z-10 space-y-8">
      {/* Hero */}
      <section className="relative overflow-hidden rounded-2xl border border-slate-800/90 bg-gradient-to-b from-space-900/72 via-space-900/68 to-space-950/78 p-6 sm:p-8 lg:p-10 shadow-2xl">
        <div className="absolute inset-0 pointer-events-none">
          <div className="absolute -top-24 right-0 w-96 h-96 bg-cyan-500/10 rounded-full blur-3xl" />
          <div className="absolute bottom-0 left-1/4 w-80 h-80 bg-indigo-500/10 rounded-full blur-3xl" />
          <div className="absolute inset-0 bg-[linear-gradient(rgba(148,163,184,0.03)_1px,transparent_1px),linear-gradient(90deg,rgba(148,163,184,0.03)_1px,transparent_1px)] bg-[size:32px_32px]" />
        </div>

        <div className="relative z-10 grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          <div className="lg:col-span-8">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-950/70 border border-cyan-800/70 text-cyan-300 text-[11px] font-mono mb-4">
              <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />
              NASA KEPLER LONG-CADENCE RESEARCH PIPELINE
            </div>
            <h1 className="text-3xl sm:text-4xl xl:text-5xl font-extrabold text-white tracking-tight leading-[1.1] mb-4">
              Exoplanet transit discovery,
              <span className="block text-transparent bg-clip-text bg-gradient-to-r from-cyan-300 to-sky-400">with scientific integrity.</span>
            </h1>
            <p className="text-slate-300 text-sm sm:text-base leading-relaxed max-w-3xl mb-6">
              ASTROTRANSIT searches Kepler light curves for periodic transit-like signals using Box Least Squares (BLS),
              preserves provenance and KEPID-disjoint evaluation, and exposes verified artifacts through a transparent research interface.
            </p>

            <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
              <button onClick={() => onNavigate('simulator')} className="px-5 py-2.5 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-space-950 font-bold transition-all flex items-center gap-2 shadow-glow-cyan">
                <Orbit className="w-4 h-4" /> 3D Transit Simulator
              </button>
              <button onClick={() => onNavigate('transit')} className="px-5 py-2.5 rounded-xl bg-space-800 hover:bg-space-700 text-slate-100 font-semibold border border-slate-700 transition-all flex items-center gap-2">
                <Activity className="w-4 h-4 text-cyan-400" /> Transit Analysis
              </button>
              <button onClick={() => onNavigate('explorer')} className="px-5 py-2.5 rounded-xl bg-transparent hover:bg-space-800 text-slate-300 border border-slate-700/80 transition-all flex items-center gap-2">
                <Search className="w-4 h-4 text-slate-400" /> Candidate Explorer
              </button>
            </div>
          </div>

          <div className="lg:col-span-4">
            <div className="bg-space-950/60 border border-slate-800 rounded-xl p-4 backdrop-blur-sm">
              <div className="flex items-center justify-between mb-3">
                <span className="text-[11px] font-mono text-slate-400 uppercase tracking-wider">System status</span>
                <StatusPill tone={health.status === 'ok' ? 'live' : health.status === 'degraded' ? 'warn' : 'idle'} label={health.status === 'ok' ? 'API CONNECTED' : health.status === 'degraded' ? 'API DEGRADED' : 'OFFLINE STANDALONE'} />
              </div>
              <div className="space-y-2.5">
                <MetricRow label="Backend API" value={health.status === 'ok' ? 'Reachable' : health.status === 'degraded' ? 'Degraded' : 'Unavailable'} tone={health.status === 'ok' ? 'text-emerald-300' : health.status === 'degraded' ? 'text-amber-300' : 'text-slate-400'} />
                <MetricRow label="Readiness" value={readiness ? (readiness.status === 'offline' ? 'Unavailable' : readiness.status) : 'Unknown'} tone={readiness?.status === 'ok' ? 'text-emerald-300' : readiness?.status === 'degraded' ? 'text-amber-300' : 'text-slate-400'} />
                <MetricRow label="Serving model (Phase 5)" value={servingStateLabel} tone={servingLoaded || servingVerified ? 'text-cyan-300' : 'text-amber-300'} />
                <MetricRow label="Phase 19A training" value={!backendOnline ? 'Unknown (backend offline)' : trainingExperiment?.training_completed ? `Completed — ${trainingExperiment.n_samples ?? '?'} samples / ${trainingExperiment.n_kepids ?? '?'} KEPIDs (not served)` : trainingExperiment ? 'Not reported completed' : 'Not checked'} tone={trainingExperiment?.training_completed ? 'text-cyan-300' : 'text-amber-300'} />
                <MetricRow label="Data source" value={isLive ? 'Live backend' : 'Offline verified manifest'} tone={isLive ? 'text-emerald-300' : 'text-cyan-300'} />
                <MetricRow label="Last verified" value={<span className="break-all">{verificationTs}</span>} />
              </div>
              <div className="mt-4 pt-3 border-t border-slate-800 text-[10px] text-slate-500 font-mono leading-relaxed">
                CNN inference is experimental and not ASTROTRANSIT-domain scientifically validated. No local worker/run status is inferred.
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Project overview status cards */}
      <section>
        <div className="flex items-end justify-between gap-4 mb-4">
          <div>
            <h2 className="text-lg font-bold text-white tracking-tight">Project overview</h2>
            <p className="text-xs text-slate-400 font-mono mt-1">Verified artifacts and live backend status only. No fabricated metrics.</p>
          </div>
          <StatusPill tone={isLive ? 'live' : 'idle'} label={isLive ? 'LIVE DATA' : 'OFFLINE VERIFIED FALLBACK'} />
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-5 font-mono">
          {/* Dataset */}
          <div className="bg-space-900 border border-slate-800 rounded-xl p-5 shadow-lg flex flex-col justify-between min-h-[170px]">
            <div>
              <div className="flex items-center justify-between text-slate-400 text-xs mb-3">
                <span>DATASET AVAILABILITY</span>
                <Database className="w-4 h-4 text-cyan-400" />
              </div>
              {datasetState === 'loading' ? (
                <div className="flex items-center gap-2 text-slate-400 text-sm"><Loader2 className="w-4 h-4 animate-spin" /> Checking dataset...</div>
              ) : (
                <>
                  <div className="text-2xl font-bold text-white mb-1">{fitsCount} FITS</div>
                  <div className="text-xs text-slate-400">{kepidCount} pilot KEPIDs ? NASA MAST manifest-verified</div>
                </>
              )}
            </div>
            <div className="mt-4 pt-3 border-t border-slate-800/80 space-y-1.5 text-[11px]">
              <div className="flex items-center gap-1.5 text-emerald-400">
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                <span className="truncate" title={manifestId}>Manifest: {String(manifestId).slice(0, 24)}...</span>
              </div>
              <div className="text-slate-500 truncate" title={VERIFIED_DOWNLOAD_MANIFEST.manifest_sha256}>SHA-256: {VERIFIED_DOWNLOAD_MANIFEST.manifest_sha256.slice(0, 16)}...</div>
            </div>
          </div>

          {/* Pipeline */}
          <div className="bg-space-900 border border-slate-800 rounded-xl p-5 shadow-lg flex flex-col justify-between min-h-[170px]">
            <div>
              <div className="flex items-center justify-between text-slate-400 text-xs mb-3">
                <span>SCIENTIFIC PIPELINE</span>
                <Activity className="w-4 h-4 text-sky-400" />
              </div>
              <div className="text-2xl font-bold text-white mb-1">Implemented</div>
              <div className="text-xs text-slate-400">Preprocessing, BLS, matching, dataset builder, evaluation code present.</div>
            </div>
            <div className="mt-4 pt-3 border-t border-slate-800/80 text-[11px] text-slate-400 flex items-center gap-1.5">
              <CircleDot className="w-3.5 h-3.5 text-amber-400 shrink-0" />
              <span>Run state is not exposed by the API.</span>
            </div>
          </div>

          {/* Model */}
          <div className="bg-space-900 border border-slate-800 rounded-xl p-5 shadow-lg flex flex-col justify-between min-h-[170px]">
            <div>
              <div className="flex items-center justify-between text-slate-400 text-xs mb-3">
                <span>MODEL AVAILABILITY</span>
                <Cpu className="w-4 h-4 text-violet-400" />
              </div>
              {!readinessKnown || metricsState === 'loading' ? (
                <div className="flex items-center gap-2 text-slate-400 text-sm"><Loader2 className="w-4 h-4 animate-spin" /> Checking model...</div>
              ) : (
                <>
                  <div className="text-2xl font-bold text-white mb-1">{servingLoaded ? 'Loaded' : servingVerified ? 'Verified' : 'Unavailable'}</div>
                  <div className="text-xs text-slate-400">{modelStatusLabel}</div>
                </>
              )}
            </div>
            <div className="mt-4 pt-3 border-t border-slate-800/80 text-[11px] space-y-1">
              {servingLoaded ? (
                <span className="text-cyan-300 flex items-center gap-1.5"><CheckCircle2 className="w-3.5 h-3.5" /> Phase 5 serving checkpoint loaded in backend process (experimental)</span>
              ) : servingVerified ? (
                <span className="text-cyan-300 flex items-center gap-1.5"><CheckCircle2 className="w-3.5 h-3.5" /> Phase 5 serving checkpoint verified; not loaded yet</span>
              ) : (
                <span className="text-amber-400 flex items-center gap-1.5"><AlertTriangle className="w-3.5 h-3.5" /> Phase 5 serving checkpoint unavailable; inference fails closed</span>
              )}
              <div className="text-slate-500">Experimental raw scores only; not scientifically validated.</div>
              {trainingExperiment?.training_completed && (
                <div className="text-slate-400">
                  Phase 19A dual-branch training completed ({trainingExperiment.n_samples ?? '?'} samples / {trainingExperiment.n_kepids ?? '?'} KEPIDs); checkpoint{' '}
                  {trainingExperiment.checkpoint_verified ? 'hash-verified' : 'not verified'}; <span className="text-amber-300">not served</span>. No scientifically selected threshold or performance claim.
                </div>
              )}
            </div>
          </div>

          {/* Candidates */}
          <div className="bg-space-900 border border-slate-800 rounded-xl p-5 shadow-lg flex flex-col justify-between min-h-[170px]">
            <div>
              <div className="flex items-center justify-between text-slate-400 text-xs mb-3">
                <span>CANDIDATE / DISCOVERY</span>
                <Search className="w-4 h-4 text-emerald-400" />
              </div>
              {candidatesState === 'loading' ? (
                <div className="flex items-center gap-2 text-slate-400 text-sm"><Loader2 className="w-4 h-4 animate-spin" /> Checking candidates...</div>
              ) : (
                <>
                  <div className="text-2xl font-bold text-white mb-1">
                    {candidates?.status === 'ok' ? candidates.candidates.length : 'None'}
                  </div>
                  <div className="text-xs text-slate-400">{candidateLabel}</div>
                </>
              )}
            </div>
            <div className="mt-4 pt-3 border-t border-slate-800/80 text-[11px] text-slate-400">
              {candidates?.status === 'ok' ? (
                <button onClick={() => onNavigate('explorer')} className="text-cyan-300 hover:text-cyan-200 flex items-center gap-1">Open Candidate Explorer <ArrowRight className="w-3 h-3" /></button>
              ) : (
                <span>No fabricated discovery records shown.</span>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Data source / provenance banner */}
      <section className="bg-space-900/70 border border-slate-800 rounded-2xl p-5 font-mono text-xs shadow-xl">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className={`mt-0.5 w-2.5 h-2.5 rounded-full ${isLive ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'}`} />
            <div>
              <div className="text-slate-400 font-bold mb-1">DATA SOURCE STATUS</div>
              {isLive ? (
                <div className="text-emerald-300 font-semibold">LIVE BACKEND CONNECTED</div>
              ) : (
                <div className="text-amber-300 font-semibold">
                  DATA SOURCE UNAVAILABLE ? LAST VERIFIED STATUS: {verificationTs}
                </div>
              )}
              <div className="text-slate-500 mt-1 font-sans">
                {isLive ? 'Dashboard values are loaded from backend endpoints where available.' : 'Showing verified local manifest metadata only. No live pipeline telemetry is inferred.'}
              </div>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="px-2 py-1 rounded border bg-emerald-950/40 border-emerald-800/60 text-emerald-300">LIVE: {isLive ? 'ACTIVE' : 'STANDBY'}</span>
            <span className="px-2 py-1 rounded border bg-cyan-950/40 border-cyan-800/60 text-cyan-300">OFFLINE VERIFIED: {fitsCount} FITS</span>
            <span className="px-2 py-1 rounded border bg-violet-950/40 border-violet-800/60 text-violet-300">DEMO SIMULATOR: ISOLATED</span>
            {isStale && <span className="px-2 py-1 rounded border bg-amber-950/40 border-amber-800/60 text-amber-300">STALE FALLBACK</span>}
          </div>
        </div>
      </section>

      {/* Pipeline status + Scientific activity */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="xl:col-span-7 bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-lg">
          <div className="flex items-center justify-between gap-4 mb-5">
            <div>
              <h2 className="text-lg font-bold text-white tracking-tight">Pipeline status</h2>
              <p className="text-xs text-slate-400 font-mono mt-1">Implementation / artifact availability. Not live worker telemetry.</p>
            </div>
            <StatusPill tone="idle" label="NO LIVE RUN LINKED" />
          </div>

          <div className="space-y-3">
            {pipelineStages.map((stage) => (
              <div key={stage.name} className="flex items-start gap-4 p-4 rounded-xl bg-space-950/50 border border-slate-800/80">
                <div className={`mt-0.5 p-2 rounded-lg border ${
                  stage.tone === 'ok' ? 'bg-emerald-950/40 border-emerald-800/60 text-emerald-400'
                  : stage.tone === 'warn' ? 'bg-amber-950/40 border-amber-800/60 text-amber-400'
                  : 'bg-slate-900 border-slate-700 text-slate-300'
                }`}>
                  {stage.icon}
                </div>
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="text-sm font-semibold text-slate-100">{stage.name}</div>
                    <StatusPill tone={stage.tone} label={stage.status} />
                  </div>
                  <p className="text-xs text-slate-400 mt-1 leading-relaxed">{stage.detail}</p>
                </div>
              </div>
            ))}
          </div>

          <div className="mt-4 text-[11px] text-slate-500 font-mono border-t border-slate-800 pt-4">
            Run state is not exposed by the API. Active local processing is not reported unless an API explicitly provides it.
          </div>
        </div>

        <div className="xl:col-span-5 bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-lg">
          <div className="flex items-center justify-between gap-4 mb-5">
            <div>
              <h2 className="text-lg font-bold text-white tracking-tight">Scientific activity</h2>
              <p className="text-xs text-slate-400 font-mono mt-1">Recent verified discovery records only.</p>
            </div>
            <FileCheck2 className="w-4 h-4 text-slate-500" />
          </div>

          {candidatesState === 'loading' ? (
            <div className="flex items-center gap-2 text-slate-400 text-sm py-8 justify-center"><Loader2 className="w-4 h-4 animate-spin" /> Loading candidate status...</div>
          ) : candidates?.status === 'ok' ? (
            <div className="space-y-2">
              {candidates.candidates.slice(0, 5).map((c: any, i: number) => (
                <div key={c.kepid ?? i} className="flex items-center justify-between gap-3 p-3 rounded-lg bg-space-950/50 border border-slate-800">
                  <div>
                    <div className="text-sm text-slate-200 font-mono">KEPID {c.kepid ?? '?'}</div>
                    <div className="text-[11px] text-slate-500">Verified discovery artifact record</div>
                  </div>
                  <button onClick={() => onNavigate('explorer')} className="text-xs text-cyan-300 hover:text-cyan-200 font-mono">View</button>
                </div>
              ))}
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-slate-700 bg-space-950/30 p-8 text-center">
              <div className="inline-flex items-center justify-center w-10 h-10 rounded-full bg-slate-900 border border-slate-800 text-slate-400 mb-3">
                <Search className="w-4 h-4" />
              </div>
              <div className="text-sm font-semibold text-slate-200 mb-1">No verified discovery activity</div>
              <p className="text-xs text-slate-400 leading-relaxed max-w-sm mx-auto">
                {candidates?.message || 'No verified discovery candidate artifact is available.'}
              </p>
              <div className="mt-4">
                <button onClick={() => onNavigate('explorer')} className="text-xs font-mono text-cyan-300 hover:text-cyan-200 border border-slate-700 hover:border-cyan-800 px-3 py-1.5 rounded-lg transition-colors">
                  Open Candidate Explorer
                </button>
              </div>
            </div>
          )}

          <div className="mt-5 pt-4 border-t border-slate-800">
            <div className="text-[11px] font-mono text-slate-500 mb-2">KOI reference snapshot (catalogue, not discoveries)</div>
            <div className="grid grid-cols-2 gap-2 text-[11px] font-mono">
              <div className="bg-space-950/40 border border-slate-800 rounded-lg p-2.5">
                <div className="text-slate-400">KOI rows</div>
                <div className="text-slate-200 font-semibold">{koiCount.toLocaleString()}</div>
              </div>
              <div className="bg-space-950/40 border border-slate-800 rounded-lg p-2.5">
                <div className="text-slate-400">Disposition source</div>
                <div className="text-slate-200 font-semibold">koi_pdisposition</div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Visualization previews */}
      <section className="bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-lg">
        <div className="flex flex-wrap items-end justify-between gap-4 mb-5">
          <div>
            <h2 className="text-lg font-bold text-white tracking-tight">Visualization previews</h2>
            <p className="text-xs text-slate-400 font-mono mt-1">Real data views are shown in analysis pages; simulator visuals are clearly labeled demo/educational.</p>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <button onClick={() => onNavigate('transit')} className="text-left group bg-space-950/40 hover:bg-space-850 border border-slate-800 hover:border-cyan-800/70 rounded-xl p-4 transition-all">
            <div className="flex items-center justify-between mb-3">
              <div className="p-2 rounded-lg bg-cyan-950/40 border border-cyan-800/50 text-cyan-400"><BarChart3 className="w-4 h-4" /></div>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded border border-slate-700 text-slate-400">VERIFIED DATA VIEW</span>
            </div>
            <div className="text-sm font-semibold text-slate-100 mb-1">Light curve / phase fold</div>
            <p className="text-xs text-slate-400 leading-relaxed">Inspect transit profiles and phase-folded signals from selected verified records in Transit Analysis.</p>
            <div className="mt-3 text-xs text-cyan-300 font-mono flex items-center gap-1">Open Transit Analysis <ArrowRight className="w-3 h-3 group-hover:translate-x-1 transition-transform" /></div>
          </button>

          <button onClick={() => onNavigate('transit')} className="text-left group bg-space-950/40 hover:bg-space-850 border border-slate-800 hover:border-sky-800/70 rounded-xl p-4 transition-all">
            <div className="flex items-center justify-between mb-3">
              <div className="p-2 rounded-lg bg-sky-950/40 border border-sky-800/50 text-sky-400"><Activity className="w-4 h-4" /></div>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded border border-slate-700 text-slate-400">ANALYSIS TOOL</span>
            </div>
            <div className="text-sm font-semibold text-slate-100 mb-1">BLS periodogram</div>
            <p className="text-xs text-slate-400 leading-relaxed">Review BLS search outputs when a verified discovery artifact is available. No fabricated detections are shown.</p>
            <div className="mt-3 text-xs text-sky-300 font-mono flex items-center gap-1">Open BLS view <ArrowRight className="w-3 h-3 group-hover:translate-x-1 transition-transform" /></div>
          </button>

          <button onClick={() => onNavigate('simulator')} className="text-left group bg-space-950/40 hover:bg-space-850 border border-slate-800 hover:border-violet-800/70 rounded-xl p-4 transition-all">
            <div className="flex items-center justify-between mb-3">
              <div className="p-2 rounded-lg bg-violet-950/40 border border-violet-800/50 text-violet-400"><Orbit className="w-4 h-4" /></div>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded border border-violet-800/50 text-violet-300">DEMO / EDUCATIONAL</span>
            </div>
            <div className="text-sm font-semibold text-slate-100 mb-1">3D transit geometry</div>
            <p className="text-xs text-slate-400 leading-relaxed">Interactive 3D orbit and synthetic light-curve demonstration. Clearly separated from verified scientific results.</p>
            <div className="mt-3 text-xs text-violet-300 font-mono flex items-center gap-1">Launch simulator <ArrowRight className="w-3 h-3 group-hover:translate-x-1 transition-transform" /></div>
          </button>
        </div>
      </section>

      {/* Navigation / features */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <button onClick={() => onNavigate('explorer')} className="text-left group bg-space-900 hover:bg-space-850 border border-slate-800 hover:border-cyan-800/70 rounded-2xl p-6 transition-all shadow-lg">
          <div className="w-10 h-10 rounded-xl bg-cyan-950/60 border border-cyan-800/70 flex items-center justify-center text-cyan-400 mb-4 group-hover:scale-105 transition-transform">
            <Search className="w-5 h-5" />
          </div>
          <h3 className="text-base font-bold text-white mb-2 flex items-center justify-between">
            Candidate Explorer
            <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-cyan-400 group-hover:translate-x-1 transition-all" />
          </h3>
          <p className="text-xs text-slate-400 leading-relaxed">
            Browse verified discovery candidates when available. Filter and inspect candidate records without mixing demo or catalogue rows into discovery results.
          </p>
        </button>

        <button onClick={() => onNavigate('transit')} className="text-left group bg-space-900 hover:bg-space-850 border border-slate-800 hover:border-sky-800/70 rounded-2xl p-6 transition-all shadow-lg">
          <div className="w-10 h-10 rounded-xl bg-sky-950/60 border border-sky-800/70 flex items-center justify-center text-sky-400 mb-4 group-hover:scale-105 transition-transform">
            <Activity className="w-5 h-5" />
          </div>
          <h3 className="text-base font-bold text-white mb-2 flex items-center justify-between">
            Transit Analysis Studio
            <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-sky-400 group-hover:translate-x-1 transition-all" />
          </h3>
          <p className="text-xs text-slate-400 leading-relaxed">
            Inspect light curves, phase folding, BLS diagnostics, and model-inference availability states with explicit provenance and uncertainty labels.
          </p>
        </button>

        <button onClick={() => onNavigate('simulator')} className="text-left group bg-space-900 hover:bg-space-850 border border-slate-800 hover:border-violet-800/70 rounded-2xl p-6 transition-all shadow-lg">
          <div className="w-10 h-10 rounded-xl bg-violet-950/60 border border-violet-800/70 flex items-center justify-center text-violet-400 mb-4 group-hover:scale-105 transition-transform">
            <Orbit className="w-5 h-5" />
          </div>
          <h3 className="text-base font-bold text-white mb-2 flex items-center justify-between">
            3D Transit Simulator
            <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-violet-400 group-hover:translate-x-1 transition-all" />
          </h3>
          <p className="text-xs text-slate-400 leading-relaxed">
            Explore transit geometry through an interactive 3D educational simulator. Simulator outputs are demos and are not presented as discoveries.
          </p>
        </button>
      </section>

      {/* Scientific integrity */}
      <section className="bg-space-950/60 border border-slate-800 rounded-2xl p-6">
        <div className="flex items-start gap-4">
          <div className="p-3 rounded-xl bg-emerald-950/50 border border-emerald-800/70 text-emerald-400 shrink-0">
            <ShieldCheck className="w-6 h-6" />
          </div>
          <div className="space-y-2">
            <h3 className="text-sm font-bold text-white font-mono">SCIENTIFIC INTEGRITY & REPRODUCIBILITY</h3>
            <p className="text-xs text-slate-300 leading-relaxed">
              Displayed measurements and artifact statuses must trace to verified NASA Kepler FITS products, manifests, or backend-reported artifacts.
              This dashboard does not fabricate discoveries, model metrics, or processing progress. KEPID-grouped splits and provenance checks are required by project policy.
            </p>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs font-mono text-slate-400 pt-2">
              <span>Verified FITS: <strong className="text-slate-200">{fitsCount} ({kepidCount} KEPIDs)</strong></span>
              <span>Training label policy: <strong className="text-cyan-300">koi_pdisposition (D-001)</strong></span>
              <span>Search config: <strong className="text-slate-200">loaded from backend/config (not assumed)</strong></span>
              <span className="inline-flex items-center gap-1"><Binary className="w-3.5 h-3.5" /> Checksums/provenance first</span>
            </div>
          </div>
        </div>
      </section>
      </div>
    </div>
  );
};
