import React, { useMemo, useState } from 'react';
import { Candidate, AnalysisResult, ApiErrorPayload, BackendReadiness, TargetAnalysisJobResponse, TargetAnalysisResponse, TargetAvailabilityResponse, TargetSearchResponse } from '../types';
import { KEPLER_CANDIDATES, generateTransitLightCurve, computeBLSSpectrum } from '../data/astroData';
import { LightCurvePlot } from '../components/charts/LightCurvePlot';
import { PhaseFoldedPlot } from '../components/charts/PhaseFoldedPlot';
import { BLSPeriodogram } from '../components/charts/BLSPeriodogram';
import { Activity, Upload, AlertCircle, FileCheck, Info, Loader2, CheckCircle2, XCircle, RefreshCw, Search } from 'lucide-react';
import { apiClient } from '../api/client';

interface Props {
  selectedCandidate?: Candidate | null;
  onSelectCandidate?: (c: Candidate) => void;
}

type ProvenanceKind = 'Catalogue-sourced' | 'Synthetic (generated)' | 'Illustrative model' | 'Observed by pipeline';

interface ParamRow {
  label: string;
  value: string;
  provenance: ProvenanceKind;
  detail: string;
}

function isApiErrorPayload(value: unknown): value is ApiErrorPayload {
  return typeof value === 'object' && value !== null && typeof (value as ApiErrorPayload).detail === 'string' && typeof (value as ApiErrorPayload).error_type === 'string';
}

function StatusBadge({ status }: { status: string }) {
  const tone =
    status === 'ok' || status === 'completed'
      ? 'bg-emerald-950/70 text-emerald-300 border-emerald-800'
      : status === 'failed' || status === 'unavailable'
        ? 'bg-rose-950/60 text-rose-300 border-rose-800'
        : status === 'not_run' || status === 'excluded' || status === 'no_candidates'
          ? 'bg-amber-950/60 text-amber-300 border-amber-800'
          : 'bg-slate-900 text-slate-300 border-slate-700';
  return <span className={`inline-flex px-2 py-0.5 rounded border text-[10px] font-mono font-semibold ${tone}`}>{status}</span>;
}

function AnalysisResultView({ result }: { result: AnalysisResult }) {
  return (
            <div className="mt-5 space-y-4">
              <div className="p-4 rounded-xl bg-space-950/60 border border-slate-800">
                <div className="flex flex-wrap items-center gap-2 mb-3">
                  <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                  <span className="text-sm font-bold text-white">Analysis response received</span>
                  <StatusBadge status={result.status} />
                  <StatusBadge status={`discovery:${result.discovery_status}`} />
                  <span className="text-[10px] px-2 py-0.5 rounded border border-amber-800 bg-amber-950/40 text-amber-300">NOT SCIENTIFICALLY VALIDATED</span>
                </div>
                <p className="text-xs text-slate-300 mb-3">{result.message}</p>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 text-[11px]">
                  <div className="bg-space-900 border border-slate-800 rounded-lg p-2"><div className="text-slate-500">Analysis ID</div><div className="text-slate-200 break-all">{result.analysis_id}</div></div>
                  <div className="bg-space-900 border border-slate-800 rounded-lg p-2"><div className="text-slate-500">KEPID</div><div className="text-slate-200">{result.provenance.kepid}</div></div>
                  <div className="bg-space-900 border border-slate-800 rounded-lg p-2"><div className="text-slate-500">Candidates (BLS)</div><div className="text-slate-200">{result.candidate_count}</div></div>
                  <div className="bg-space-900 border border-slate-800 rounded-lg p-2"><div className="text-slate-500">Discovery warnings</div><div className="text-slate-200">{result.discovery_warning_count}</div></div>
                </div>
                {result.errors && result.errors.length > 0 && (
                  <div className="mt-3 text-[11px] text-amber-300">
                    Partial failures recorded: {result.errors.length} (see per-candidate statuses below).
                  </div>
                )}
                {/* Phase 16 (D15-3): surface every backend discovery warning verbatim,
                    including period_grid_truncated. */}
                {result.discovery_warnings && result.discovery_warnings.length > 0 && (
                  <div className="mt-3 p-3 rounded-lg border border-amber-800/60 bg-amber-950/20" data-testid="discovery-warnings">
                    <div className="text-[11px] font-semibold text-amber-200 mb-1">Discovery warnings ({result.discovery_warnings.length})</div>
                    {result.discovery_warnings.map((w, i) => (
                      <div key={i} className="text-[11px] text-amber-100/90 font-mono break-words">{w}</div>
                    ))}
                    <div className="text-[10px] text-amber-100/60 mt-1">
                      A period_grid_truncated warning means the requested BLS period grid was capped by the approved configuration; periods beyond the cap were not searched in this run. The approved search configuration was not changed.
                    </div>
                  </div>
                )}
                {/* Phase 16 (D15-2): unified coverage + per-file outcomes now exposed by the API. */}
                {result.provenance.discovery_mode && (
                  <div className="mt-3 text-[11px] text-slate-300" data-testid="unified-coverage">
                    Discovery mode: {result.provenance.discovery_mode}
                    {result.provenance.unified_coverage && (
                      <span> · quarters represented: {JSON.stringify(result.provenance.unified_coverage.quarters_represented ?? [])} · combined observations: {String(result.provenance.unified_coverage.n_combined_observations ?? 'n/a')}</span>
                    )}
                  </div>
                )}
                {result.provenance.unified_file_outcomes && result.provenance.unified_file_outcomes.length > 0 && (
                  <div className="mt-2 text-[11px] text-slate-400" data-testid="unified-file-outcomes">
                    <div className="font-semibold text-slate-300 mb-1">Per-file outcomes ({result.provenance.unified_file_outcomes.length})</div>
                    {result.provenance.unified_file_outcomes.map((o, i) => (
                      <div key={i} className="font-mono break-words">
                        {o.filename ? `${String(o.filename)}` : '(file)'} — status: {String(o.status ?? 'n/a')}{o.stage ? ` · stage: ${String(o.stage)}` : ''}{o.error ? ` · error: ${String(o.error)}` : ''}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {result.candidates.length === 0 ? (
                <div className="p-4 rounded-xl border border-dashed border-slate-700 bg-space-950/30 text-xs text-slate-300">
                  <div className="font-semibold text-slate-100 mb-1">No BLS discovery candidates returned</div>
                  <div>The backend completed the analysis but returned zero discovery candidates for this input/configuration. No candidates are fabricated.</div>
                </div>
              ) : (
                <div className="space-y-3">
                  <div className="text-xs text-slate-400">Discovered candidates (from backend). CNN scores, when present, are experimental raw model outputs only.</div>
                  {result.candidates.map((cand) => (
                    <div key={cand.candidate_id} className="rounded-xl border border-slate-800 bg-space-950/50 p-4">
                      <div className="flex flex-wrap items-center gap-2 mb-3">
                        <span className="text-sm font-semibold text-white">{cand.candidate_id}</span>
                        <span className="text-[11px] text-slate-400">KEPID {cand.kepid}</span>
                      </div>
                      <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-[11px] mb-3">
                        <div className="bg-space-900 border border-slate-800 rounded p-2"><div className="text-slate-500">Period (days)</div><div className="text-slate-200">{cand.discovery.period_days.toFixed(6)}</div></div>
                        <div className="bg-space-900 border border-slate-800 rounded p-2"><div className="text-slate-500">Epoch (BKJD)</div><div className="text-slate-200">{cand.discovery.epoch_bkjd.toFixed(6)}</div></div>
                        <div className="bg-space-900 border border-slate-800 rounded p-2"><div className="text-slate-500">Duration (hrs)</div><div className="text-slate-200">{cand.discovery.duration_hours.toFixed(4)}</div></div>
                        <div className="bg-space-900 border border-slate-800 rounded p-2"><div className="text-slate-500">BLS power / depth</div><div className="text-slate-200">{cand.discovery.power.toExponential(3)} / {cand.discovery.depth.toExponential(3)}</div></div>
                      </div>
                      <div className="flex flex-wrap gap-2 text-[11px] mb-3">
                        <span className="text-slate-400">Discovery:</span><StatusBadge status="ok" />
                        <span className="text-slate-400 ml-2">Extraction:</span><StatusBadge status={cand.extraction.status} />
                        <span className="text-slate-400 ml-2">Adapter:</span><StatusBadge status={cand.adapter.status} />
                        <span className="text-slate-400 ml-2">CNN inference:</span><StatusBadge status={cand.inference.status} />
                      </div>

                      {cand.inference.status === 'ok' && typeof cand.inference.score === 'number' && (
                        <div className="p-3 rounded-lg border border-amber-800/60 bg-amber-950/20">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-slate-300 text-[11px]">Experimental raw CNN score (sigmoid):</span>
                            <span className="text-amber-200 font-bold">{cand.inference.score.toFixed(6)}</span>
                          </div>
                          <p className="text-[11px] text-amber-100/80 mt-1">
                            Experimental raw sigmoid score only. Not a calibrated probability. Not a confirmed planet classification. ASTROTRANSIT-domain scientific validation has not been established.
                          </p>
                        </div>
                      )}
                      {cand.inference.status !== 'ok' && (
                        <div className="p-3 rounded-lg border border-slate-800 bg-space-900/60 text-[11px] text-slate-300">
                          <span className="font-semibold">CNN score unavailable for this candidate.</span>{' '}
                          {cand.inference.reason || (cand.inference.status === 'not_run' ? 'Inference was not run (adapter did not produce valid views).' : 'Inference did not produce a score.')}
                        </div>
                      )}

                      {(cand.adapter.status === 'failed' || cand.extraction.status === 'failed' || cand.inference.status === 'failed') && (
                        <div className="mt-2 text-[11px] text-rose-200/90">
                          Failure details: {cand.adapter.status === 'failed' ? `Adapter: ${cand.adapter.reason || cand.adapter.error_code}. ` : ''}
                          {cand.extraction.status === 'failed' ? `Extraction: ${cand.extraction.exclusion_reason || 'failed'}. ` : ''}
                          {cand.inference.status === 'failed' ? `Inference: ${cand.inference.reason || cand.inference.error_code || 'failed'}.` : ''}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
  );
}

export const TransitAnalysis: React.FC<Props> = ({ selectedCandidate, onSelectCandidate }) => {
  const [activeCandidate, setActiveCandidate] = useState<Candidate>(
    selectedCandidate || KEPLER_CANDIDATES[0]
  );
  const [activeView, setActiveView] = useState<'all' | 'raw' | 'folded' | 'bls'>('all');

  // Real analysis workflow state
  const [fitsFile, setFitsFile] = useState<File | null>(null);
  const [kepidInput, setKepidInput] = useState<string>('');
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState<ApiErrorPayload | null>(null);
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [readiness, setReadiness] = useState<BackendReadiness | { status: 'offline'; pipeline_available: false; model_loadable: false; notes: string[] } | null>(null);
  // Phase 21: banner reflects serving-checkpoint facts only; the Phase 19A
  // training experiment is not served and must never be implied here.
  const servingModel =
    readiness && readiness.status !== 'offline'
      ? readiness.model_status?.serving_model
      : undefined;
  const servingReady = Boolean(
    servingModel && servingModel.checkpoint_present && servingModel.checkpoint_verified,
  );

  // Target selection (automatic MAST retrieval) state
  const [targetQuery, setTargetQuery] = useState<string>('');
  const [targetSearch, setTargetSearch] = useState<TargetSearchResponse | null>(null);
  const [targetAvailability, setTargetAvailability] = useState<TargetAvailabilityResponse | null>(null);
  const [targetRunLoading, setTargetRunLoading] = useState(false);
  const [targetAnalysis, setTargetAnalysis] = useState<TargetAnalysisResponse | null>(null);
  const [targetError, setTargetError] = useState<ApiErrorPayload | null>(null);
  // Phase 16: quarter selection (defaults to all available quarters) and
  // backend-derived async job status (D15-1).
  const [selectedQuarters, setSelectedQuarters] = useState<number[]>([]);
  const [targetJob, setTargetJob] = useState<TargetAnalysisJobResponse | null>(null);

  React.useEffect(() => {
    if (selectedCandidate) {
      setActiveCandidate(selectedCandidate);
    }
  }, [selectedCandidate]);

  React.useEffect(() => {
    let mounted = true;
    apiClient.getReady().then((r) => { if (mounted) setReadiness(r); });
    return () => { mounted = false; };
  }, []);

  const lightCurvePoints = useMemo(() => {
    return generateTransitLightCurve(activeCandidate, 800);
  }, [activeCandidate]);

  const blsSpectrum = useMemo(() => {
    return computeBLSSpectrum(activeCandidate);
  }, [activeCandidate]);

  const parameterRows: ParamRow[] = [
    { label: 'Period (P)', value: `${activeCandidate.period_days.toFixed(4)} d`, provenance: 'Catalogue-sourced', detail: 'NASA Exoplanet Archive KOI cumulative snapshot (koi_period); not measured by this UI/pipeline run.' },
    { label: 'Epoch (t0)', value: `${activeCandidate.epoch_bkjd.toFixed(3)} BKJD`, provenance: 'Catalogue-sourced', detail: 'NASA Exoplanet Archive KOI cumulative snapshot (koi_time0bk, BKJD); not measured by this UI/pipeline run.' },
    { label: 'Transit Depth', value: `${activeCandidate.depth_ppm.toFixed(1)} ppm`, provenance: 'Catalogue-sourced', detail: 'NASA Exoplanet Archive KOI cumulative snapshot (koi_depth); not measured by this UI/pipeline run.' },
    { label: 'Duration', value: `${activeCandidate.duration_hrs.toFixed(2)} hrs`, provenance: 'Catalogue-sourced', detail: 'NASA Exoplanet Archive KOI cumulative snapshot (koi_duration); not measured by this UI/pipeline run.' },
    { label: 'Planet Radius', value: `${activeCandidate.planet_radius_earth.toFixed(2)} R⊕`, provenance: 'Catalogue-sourced', detail: 'NASA Exoplanet Archive KOI cumulative snapshot (koi_prad); catalogue-derived parameter, not measured by this UI.' },
    { label: 'Transit S/N', value: `${activeCandidate.snr.toFixed(1)}`, provenance: 'Catalogue-sourced', detail: 'NASA Exoplanet Archive KOI cumulative snapshot (koi_model_snr); catalogue model S/N, not an ASTROTRANSIT detection S/N.' },
  ];

  const validateInputs = (): { file: File; kepid: number } | null => {
    if (!fitsFile) {
      setAnalysisError({ detail: 'Select a .fits file before submitting.', error_type: 'invalid_upload' });
      return null;
    }
    const name = fitsFile.name.toLowerCase();
    if (!name.endsWith('.fits')) {
      setAnalysisError({ detail: 'Only .fits files are supported by the backend analysis endpoint.', error_type: 'invalid_file_type' });
      return null;
    }
    const trimmed = kepidInput.trim();
    if (!/^\d+$/.test(trimmed)) {
      setAnalysisError({ detail: 'KEPID is required and must be a positive integer.', error_type: 'invalid_kepid' });
      return null;
    }
    const kepid = Number(trimmed);
    if (!Number.isInteger(kepid) || kepid <= 0) {
      setAnalysisError({ detail: 'KEPID must be a positive integer.', error_type: 'invalid_kepid' });
      return null;
    }
    return { file: fitsFile, kepid };
  };

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    setAnalysisError(null);
    setAnalysisResult(null);
    const validated = validateInputs();
    if (!validated) return;

    setAnalysisLoading(true);
    try {
      const result = await apiClient.analyzeFits(validated.file, validated.kepid);
      setAnalysisResult(result);
    } catch (err) {
      if (isApiErrorPayload(err)) setAnalysisError(err);
      else if (err instanceof Error) setAnalysisError({ detail: err.message || 'Analysis request failed.', error_type: 'request_failed' });
      else setAnalysisError({ detail: 'Analysis request failed.', error_type: 'request_failed' });
    } finally {
      setAnalysisLoading(false);
    }
  };

  const handleRefresh = async () => {
    if (!analysisResult?.analysis_id) return;
    setRefreshing(true);
    setAnalysisError(null);
    try {
      const result = await apiClient.getAnalysis(analysisResult.analysis_id);
      setAnalysisResult(result);
    } catch (err) {
      if (isApiErrorPayload(err)) setAnalysisError(err);
      else setAnalysisError({ detail: 'Failed to refresh analysis.', error_type: 'request_failed' });
    } finally {
      setRefreshing(false);
    }
  };

  const selectedTargetKepid = (): number | null => {
    if (targetSearch?.results?.length) return targetSearch.results[0].kepid;
    if (targetQuery.trim()) {
      const n = Number(targetQuery.trim());
      if (Number.isInteger(n) && n > 0) return n;
    }
    return null;
  };

  const handleTargetSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    setTargetError(null);
    if (!targetQuery.trim()) {
      setTargetError({ detail: 'Enter a KEPID or KIC identifier to search.', error_type: 'invalid_kepid' });
      return;
    }
    try {
      const result = await apiClient.searchTargets(targetQuery.trim());
      setTargetSearch(result);
      setTargetAvailability(null);
    } catch (err) {
      if (isApiErrorPayload(err)) setTargetError(err);
      else setTargetError({ detail: err instanceof Error ? err.message : 'Target search failed.', error_type: 'request_failed' });
    }
  };

  const handleTargetAvailability = async () => {
    const kepid = selectedTargetKepid();
    if (kepid === null) {
      setTargetError({ detail: 'Search for a target first.', error_type: 'invalid_kepid' });
      return;
    }
    try {
      const avail = await apiClient.getTargetAvailability(kepid);
      setTargetAvailability(avail);
      // Default: all available quarters selected; operator may deselect.
      setSelectedQuarters([...avail.quarters_available]);
    } catch (err) {
      if (isApiErrorPayload(err)) setTargetError(err);
      else setTargetError({ detail: err instanceof Error ? err.message : 'Availability check failed.', error_type: 'request_failed' });
    }
  };

  const handleTargetRun = async () => {
    const kepid = selectedTargetKepid();
    if (kepid === null) {
      setTargetError({ detail: 'Search for a target first.', error_type: 'invalid_kepid' });
      return;
    }
    if (selectedQuarters.length === 0) {
      setTargetError({ detail: 'Select at least one available quarter before running discovery.', error_type: 'invalid_quarters' });
      return;
    }
    setTargetRunLoading(true);
    setTargetError(null);
    setTargetAnalysis(null);
    setTargetJob(null);
    try {
      // Phase 16 (D15-1): async job + polling. The browser request is never
      // held open for the whole analysis; status/stage come only from the
      // backend. If the user navigates away, the server-side job continues
      // and remains retrievable by job_id while the backend process lives.
      const job = await apiClient.startTargetAnalysisJob(kepid, [...selectedQuarters].sort((a, b) => a - b));
      setTargetJob(job);
      const finalJob = await apiClient.pollTargetAnalysisJob(job.job_id, (j) => setTargetJob(j));
      if (finalJob.result) {
        setTargetAnalysis(finalJob.result);
      }
      if (finalJob.status === 'failed') {
        setTargetError({
          detail: finalJob.error || 'Target analysis job failed.',
          error_type: 'job_failed',
        });
      }
    } catch (err) {
      if (isApiErrorPayload(err)) setTargetError(err);
      else setTargetError({ detail: err instanceof Error ? err.message : 'Target analysis failed.', error_type: 'request_failed' });
    } finally {
      setTargetRunLoading(false);
    }
  };

  const toggleQuarter = (q: number) => {
    setSelectedQuarters((prev) => (prev.includes(q) ? prev.filter((x) => x !== q) : [...prev, q].sort((a, b) => a - b)));
  };

  return (
    <div className="space-y-8">
      {/* Target Selector & Overview Banner */}
      <div className="bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-xl backdrop-blur-md">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-5 pb-4 border-b border-slate-800">
          <div>
            <div className="flex items-center gap-2">
              <Activity className="w-5 h-5 text-cyan-400" />
              <h2 className="text-xl font-bold text-white tracking-tight">Transit Analysis Studio</h2>
            </div>
            <p className="text-xs text-slate-400 font-mono mt-0.5">
              Real backend FITS analysis (Phase 11) + illustrative catalogue demo charts (clearly labeled)
            </p>
          </div>
          <div className="flex items-center gap-1.5 bg-space-950 p-1 rounded-xl border border-slate-800 font-mono text-xs">
            {(['all', 'raw', 'folded', 'bls'] as const).map((v) => (
              <button key={v} onClick={() => setActiveView(v)} className={`px-3 py-1.5 rounded-lg transition-colors ${activeView === v ? 'bg-cyan-600 text-white font-bold' : 'text-slate-400 hover:text-white'}`}>
                {v === 'all' ? 'All Plots' : v === 'raw' ? 'Light Curve' : v === 'folded' ? 'Phase Fold' : 'BLS Spectrum'}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
          <span className="text-slate-400 mr-1">Active Target:</span>
          {KEPLER_CANDIDATES.map((c) => {
            const isSelected = c.koi_name === activeCandidate.koi_name;
            return (
              <button
                key={c.koi_name}
                onClick={() => { setActiveCandidate(c); onSelectCandidate?.(c); }}
                className={`px-3 py-1.5 rounded-lg border transition-all ${isSelected ? 'bg-cyan-950 text-cyan-300 border-cyan-700 font-bold shadow-glow-cyan' : 'bg-space-950 text-slate-400 border-slate-800 hover:text-slate-200 hover:bg-space-850'}`}
              >
                {c.koi_name} {c.kepid === 10797460 ? '(Pilot)' : ''}
              </button>
            );
          })}
        </div>
      </div>

      {/* Target Selection (Automatic MAST Retrieval) — primary workflow */}
      <div className="bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-xl font-mono">
        <div className="flex items-center gap-2 mb-3 pb-3 border-b border-slate-800">
          <Search className="w-5 h-5 text-cyan-400" />
          <h3 className="text-base font-bold text-white">Target Selection (Automatic MAST Retrieval)</h3>
          <span className="ml-auto px-2 py-0.5 rounded text-[10px] border border-cyan-700/60 bg-cyan-950/30 text-cyan-300">PRIMARY WORKFLOW</span>
        </div>
        <p className="text-xs text-slate-400 mb-4 font-sans">
          Search a Kepler target by KEPID/KIC, review availability, then run discovery. The backend retrieves public MAST FITS products automatically, preprocesses each quarter independently, and runs one unified BLS search over the combined observations; manual FITS upload remains available as an optional advanced path.
        </p>

        <form onSubmit={handleTargetSearch} className="flex flex-wrap items-end gap-3">
          <div>
            <label className="block text-[11px] text-slate-400 mb-1">KEPID / KIC</label>
            <input
              type="text"
              value={targetQuery}
              onChange={(e) => { setTargetQuery(e.target.value); setTargetError(null); }}
              placeholder="e.g. 10748393"
              className="px-4 py-2.5 rounded-xl bg-space-950 border border-slate-700 text-slate-100 text-xs focus:outline-none focus:border-cyan-500 w-56"
            />
          </div>
          <button type="submit" className="px-4 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-bold">
            Search
          </button>
        </form>

        <div className="mt-3 flex flex-wrap items-center gap-2 text-xs font-mono">
          <span className="text-slate-400">Curated examples:</span>
          {[10748393, 11074178, 12058931, 12643589].map((k) => (
            <button
              key={k}
              onClick={() => { setTargetQuery(String(k)); }}
              className="px-2.5 py-1 rounded-lg border bg-space-950 text-slate-300 border-slate-700 hover:border-cyan-700 hover:text-white transition-colors"
            >
              {k}
            </button>
          ))}
        </div>

        {targetSearch && (
          <div className="mt-3 p-3 rounded-xl border border-slate-800 bg-space-950/60 text-xs">
            <div className="font-semibold text-slate-200 mb-1">Search results for "{targetSearch.query}"</div>
            {targetSearch.results.length === 0 && <div>No target matched the query.</div>}
            {targetSearch.results.map((r) => (
              <div key={r.kepid} className="text-slate-300">
                {r.label} — verified_target: {String(r.verified_target)} — notes: {r.notes.join('; ') || 'none'}
              </div>
            ))}
          </div>
        )}

        <div className="mt-3 flex items-center gap-2">
          <button
            onClick={handleTargetAvailability}
            disabled={!targetSearch?.results?.length}
            className="px-4 py-2.5 rounded-xl bg-space-800 hover:bg-space-700 disabled:opacity-50 text-slate-200 text-xs border border-slate-700"
          >
            Check Availability
          </button>
        </div>

        {targetAvailability && (
          <div className="mt-3 p-3 rounded-xl border border-slate-800 bg-space-950/60 text-xs">
            <div className="font-semibold text-slate-200">Availability for KEPID {targetAvailability.kepid} (query_status: {targetAvailability.query_status})</div>
            <div className="text-slate-300 mt-1">Quarters available: {targetAvailability.quarters_available.length > 0 ? targetAvailability.quarters_available.join(', ') : 'none'}</div>
            <div className="text-slate-300">Products found: {targetAvailability.products_found} (identity-matching: {targetAvailability.identity_matching_products})</div>
            {targetAvailability.identity_issues.length > 0 && (
              <div className="text-rose-300 mt-1">Identity issues: {targetAvailability.identity_issues.length}</div>
            )}
            {targetAvailability.quarters_available.length > 0 && (
              <div className="mt-3" data-testid="quarter-selection">
                <div className="font-semibold text-slate-200 mb-1">Quarters to include (all available selected by default)</div>
                <div className="flex flex-wrap gap-2">
                  {targetAvailability.quarters_available.map((q) => (
                    <label key={q} className="flex items-center gap-1.5 px-2 py-1 rounded-lg border border-slate-700 bg-space-900 cursor-pointer">
                      <input
                        type="checkbox"
                        data-quarter={q}
                        checked={selectedQuarters.includes(q)}
                        onChange={() => toggleQuarter(q)}
                      />
                      <span>Q{q}</span>
                    </label>
                  ))}
                </div>
                <div className="text-slate-400 mt-1">Selected: {selectedQuarters.length > 0 ? selectedQuarters.join(', ') : 'none'}</div>
              </div>
            )}
          </div>
        )}

        <div className="mt-4 flex items-center gap-3">
          <button
            onClick={handleTargetRun}
            disabled={!targetAvailability || targetAvailability.query_status !== 'ok' || targetRunLoading}
            className="px-4 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-bold flex items-center gap-2"
          >
            {targetRunLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Search className="w-4 h-4" />}
            {targetRunLoading ? 'Retrieving & analyzing...' : 'Run Discovery'}
          </button>
        </div>

        {targetJob && (
          <div
            className="mt-3 p-3 rounded-xl border border-cyan-800/60 bg-cyan-950/20 text-xs text-cyan-100"
            data-testid="target-job-status"
            data-job-status={targetJob.status}
            data-stage={targetJob.stage}
          >
            <div className="font-semibold">
              Job {targetJob.job_id} — status: {targetJob.status} — stage: {targetJob.stage}
            </div>
            {Object.keys(targetJob.detail || {}).length > 0 && (
              <div className="mt-1 font-mono break-words">{JSON.stringify(targetJob.detail)}</div>
            )}
            <div className="mt-1 text-cyan-100/70">
              Status updates come from the backend at substantiated checkpoints (retrieval, preprocessing, BLS search, per-candidate extraction/inference). No progress percentage is shown. Navigating away does not cancel server-side work.
            </div>
          </div>
        )}

        {targetError && (
          <div className="mt-4 p-4 rounded-xl bg-rose-950/20 border border-rose-800/50 text-rose-200 text-xs">
            <div className="flex items-center gap-2 font-bold"><XCircle className="w-4 h-4" /> Target workflow error ({targetError.error_type})</div>
            <div className="mt-1 text-rose-100/90">{targetError.detail}</div>
          </div>
        )}

        {targetAnalysis && (
          <div className="mt-4 space-y-4">
            <div className="p-4 rounded-xl bg-space-950/60 border border-slate-800 text-xs">
              <div className="font-bold text-white">Automatic unified target analysis: KEPID {targetAnalysis.kepid}</div>
              <div className="text-slate-300 mt-1">status: {targetAnalysis.status} (retrieval: {targetAnalysis.retrieval.status})</div>
              <div className="text-slate-300 mt-1">
                Products discovered: {targetAnalysis.retrieval.products_discovered ?? 'n/a'} · selected: {targetAnalysis.retrieval.products_selected ?? 'n/a'} · downloaded: {targetAnalysis.retrieval.products_downloaded ?? 'n/a'} · rejected (identity): {targetAnalysis.retrieval.products_rejected_identity ?? 'n/a'} · failed: {targetAnalysis.retrieval.products_failed ?? 'n/a'}
              </div>
              <div className="text-slate-300 mt-1">selected quarters: {targetAnalysis.retrieval.selected_quarters.join(', ') || 'none'}</div>
              <div className="text-slate-300 mt-1">quarters included in unified analysis: {targetAnalysis.retrieval.quarters_represented.join(', ') || 'none'} (coverage: {targetAnalysis.retrieval.coverage_status ?? 'n/a'})</div>
              <div className="text-slate-300 mt-1">unified BLS status: {targetAnalysis.retrieval.unified_bls_status ?? 'n/a'} · combined observations: {targetAnalysis.retrieval.n_combined_observations ?? 'n/a'}</div>
              {targetAnalysis.retrieval.coverage_status === 'partial' && (
                <div className="mt-2 p-3 rounded-lg border border-amber-800/60 bg-amber-950/20 text-amber-200">
                  Partial coverage: the unified analysis uses only the quarters listed above. Missing quarters are not claimed as covered.
                </div>
              )}
              {targetAnalysis.retrieval.quarters_not_represented.map((q, i) => (
                <div key={i} className="text-amber-300">quarter {String(q.quarter)} not represented: {String(q.reason)}</div>
              ))}
              {targetAnalysis.retrieval.failures.map((f, i) => (
                <div key={i} className="text-rose-300">failure: {JSON.stringify(f)}</div>
              ))}
              {targetAnalysis.files.map((f, i) => (
                <div key={i} className="text-slate-300">{f.status} {f.filename ?? '(no filename)'} sha256={f.sha256 ?? 'n/a'}</div>
              ))}
            </div>
            {(() => {
              const unified = targetAnalysis.analysis ?? targetAnalysis.analyses?.[0] ?? null;
              return unified ? (
                <div>
                  <div className="text-xs text-slate-400 mb-2">One unified D-008 target analysis (single BLS search over combined multi-quarter observations):</div>
                  <AnalysisResultView key={unified.analysis_id} result={unified} />
                </div>
              ) : (
                <div className="text-xs text-rose-300">No unified analysis completed. See retrieval failures above; no candidates are fabricated.</div>
              );
            })()}
          </div>
        )}
      </div>

      {/* Real FITS Analysis (Backend) */}
      <div className="bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-xl font-mono">
        <div className="flex items-center gap-2 mb-3 pb-3 border-b border-slate-800">
          <Upload className="w-5 h-5 text-cyan-400" />
          <h3 className="text-base font-bold text-white">Real FITS Analysis (Backend API)</h3>
          <span className="ml-auto px-2 py-0.5 rounded text-[10px] border border-cyan-700/60 bg-cyan-950/30 text-cyan-300">LIVE BACKEND WORKFLOW</span>
        </div>
        <p className="text-xs text-slate-400 mb-4 font-sans">
          Upload a Kepler light-curve FITS and provide the expected KEPID. The backend runs preprocessing → BLS discovery → extraction → AstroNet adapter → CNN inference (when available).
          Results are shown only after the API returns them.
        </p>

        {readiness && (
          <div className={`mb-4 p-3 rounded-xl border text-[11px] ${
            readiness.status === 'offline'
              ? 'bg-rose-950/20 border-rose-800/50 text-rose-200'
              : servingReady
                ? 'bg-cyan-950/20 border-cyan-800/50 text-cyan-200'
                : 'bg-amber-950/20 border-amber-800/50 text-amber-200'
          }`}>
            <div className="font-semibold">
              {readiness.status === 'offline'
                ? 'Backend unavailable: analysis cannot run until the API is reachable.'
                : servingModel?.loaded
                  ? 'Backend ready. Phase 5 serving checkpoint is loaded (experimental raw scores; not ASTROTRANSIT-domain scientifically validated).'
                  : servingReady
                    ? 'Backend ready. Phase 5 serving checkpoint is present and hash-verified but not yet loaded; it loads lazily on first inference (experimental; not ASTROTRANSIT-domain scientifically validated).'
                    : 'Backend reachable but the Phase 5 serving checkpoint is unavailable or unverified. BLS discovery may still run; CNN inference will fail closed per candidate.'}
            </div>
            {readiness.notes && readiness.notes.length > 0 && (
              <div className="mt-1 opacity-90">{readiness.notes[0]}</div>
            )}
          </div>
        )}

        <form onSubmit={handleAnalyze} className="grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
          <div className="md:col-span-5">
            <label className="block text-[11px] text-slate-400 mb-1">FITS file (.fits)</label>
            <label className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-space-950 border border-slate-700 text-slate-200 text-xs cursor-pointer hover:border-cyan-700 transition-colors">
              <FileCheck className="w-4 h-4 text-cyan-400" />
              <span className="truncate">{fitsFile ? fitsFile.name : 'Choose Kepler FITS file...'}</span>
              <input
                type="file"
                accept=".fits"
                className="hidden"
                onChange={(e) => {
                  setFitsFile(e.target.files?.[0] || null);
                  setAnalysisError(null);
                }}
              />
            </label>
          </div>
          <div className="md:col-span-3">
            <label className="block text-[11px] text-slate-400 mb-1">Expected KEPID (positive integer)</label>
            <input
              type="text"
              inputMode="numeric"
              value={kepidInput}
              onChange={(e) => { setKepidInput(e.target.value); setAnalysisError(null); }}
              placeholder="e.g. 10797460"
              className="w-full px-4 py-2.5 rounded-xl bg-space-950 border border-slate-700 text-slate-100 text-xs focus:outline-none focus:border-cyan-500"
            />
          </div>
          <div className="md:col-span-4 flex gap-2">
            <button
              type="submit"
              disabled={analysisLoading}
              className="px-4 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-60 disabled:cursor-not-allowed text-white text-xs font-bold flex items-center gap-2"
            >
              {analysisLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Upload className="w-4 h-4" />}
              {analysisLoading ? 'Processing analysis...' : 'Run Analysis'}
            </button>
            <button
              type="button"
              onClick={handleRefresh}
              disabled={!analysisResult?.analysis_id || analysisLoading || refreshing}
              className="px-4 py-2.5 rounded-xl bg-space-800 hover:bg-space-700 disabled:opacity-50 text-slate-200 text-xs border border-slate-700 flex items-center gap-2"
            >
              {refreshing ? <Loader2 className="w-4 h-4 animate-spin" /> : <RefreshCw className="w-4 h-4" />}
              Refresh
            </button>
          </div>
        </form>

        <div className="mt-3 text-[11px] text-slate-500">
          The UI sends only the selected FITS file and KEPID to the configured backend (`/api/v1/analysis/fits`). No local paths are exposed.
        </div>

        {analysisLoading && (
          <div className="mt-4 p-4 rounded-xl bg-cyan-950/20 border border-cyan-800/50 text-cyan-200 text-xs flex items-start gap-3">
            <Loader2 className="w-4 h-4 animate-spin mt-0.5 shrink-0" />
            <div>
              <div className="font-bold">Processing request</div>
              <div className="text-cyan-100/80 mt-1">Waiting for backend confirmation. This may take time while preprocessing/BLS runs. Results are not shown until the API responds.</div>
            </div>
          </div>
        )}

        {analysisError && (
          <div className="mt-4 p-4 rounded-xl bg-rose-950/20 border border-rose-800/50 text-rose-200 text-xs">
            <div className="flex items-center gap-2 font-bold"><XCircle className="w-4 h-4" /> Analysis error ({analysisError.error_type})</div>
            <div className="mt-1 text-rose-100/90">{analysisError.detail}</div>
            {analysisError.context && Object.keys(analysisError.context).length > 0 && (
              <div className="mt-2 text-rose-100/70">Context: {Object.entries(analysisError.context).filter(([k]) => !k.toLowerCase().includes('path')).map(([k,v]) => `${k}=${String(v)}`).join(' | ')}</div>
            )}
          </div>
        )}

        {analysisResult && (
          <AnalysisResultView result={analysisResult} />
        )}

      </div>

      {/* Persistent illustrative-data disclosure (existing demo charts) */}
      <div className="bg-amber-950/30 border border-amber-700/60 rounded-2xl p-4 sm:p-5 shadow-xl">
        <div className="flex items-start gap-3">
          <Info className="w-5 h-5 text-amber-300 shrink-0 mt-0.5" />
          <div className="space-y-2">
            <div className="text-sm font-bold text-amber-200">Illustrative demo data — not actual pipeline output</div>
            <p className="text-xs text-amber-100/90 leading-relaxed">
              The charts below are <strong>synthetic demonstrations</strong> generated in the browser from catalogue ephemerides.
              They are <strong>not</strong> NASA FITS observations, <strong>not</strong> ASTROTRANSIT BLS discoveries, <strong>not</strong> trained CNN predictions, and <strong>not</strong> verified model evaluation metrics.
            </p>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 font-mono text-xs">
        {parameterRows.map((row) => (
          <div key={row.label} className="bg-space-900 border border-slate-800 rounded-xl p-3.5">
            <div className="text-slate-400 text-[11px]">{row.label}</div>
            <div className="text-sm font-bold text-white mt-0.5">{row.value}</div>
            <div className="mt-2 inline-flex items-center rounded border border-cyan-900/70 bg-cyan-950/30 px-1.5 py-0.5 text-[10px] text-cyan-300">{row.provenance}</div>
          </div>
        ))}
      </div>

      <div className="bg-space-900 border border-slate-800 rounded-2xl p-5 shadow-xl">
        <div className="flex items-center gap-2 mb-3 pb-3 border-b border-slate-800">
          <Info className="w-4 h-4 text-cyan-400" />
          <h3 className="text-sm font-bold text-white">Parameter Provenance (selected target)</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr><th className="py-2 pr-3">Parameter</th><th className="py-2 pr-3">Displayed value</th><th className="py-2 pr-3">Classification</th><th className="py-2">Source / note</th></tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {parameterRows.map((row) => (
                <tr key={row.label}><td className="py-2 pr-3 text-slate-200">{row.label}</td><td className="py-2 pr-3 text-white">{row.value}</td><td className="py-2 pr-3 text-cyan-300">{row.provenance}</td><td className="py-2 text-slate-400">{row.detail}</td></tr>
              ))}
              <tr><td className="py-2 pr-3 text-slate-200">Light-curve points / quality flags</td><td className="py-2 pr-3 text-white">Generated in-browser</td><td className="py-2 pr-3 text-amber-300">Synthetic (generated)</td><td className="py-2 text-slate-400">Synthetic samples generated from catalogue ephemerides by <code>generateTransitLightCurve</code>; no NASA FITS file read.</td></tr>
              <tr><td className="py-2 pr-3 text-slate-200">BLS periodogram / peak / S/N</td><td className="py-2 pr-3 text-white">Generated in-browser</td><td className="py-2 pr-3 text-amber-300">Synthetic (generated)</td><td className="py-2 text-slate-400">Illustrative BLS-like spectrum from <code>computeBLSSpectrum</code>; not an independent ASTROTRANSIT BLS discovery run.</td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <div className="space-y-6">
        {(activeView === 'all' || activeView === 'raw') && (
          <LightCurvePlot points={lightCurvePoints} targetName={`${activeCandidate.koi_name} (KIC ${activeCandidate.kepid}) — illustrative demo`} transitDepthPpm={activeCandidate.depth_ppm} durationHrs={activeCandidate.duration_hrs} periodDays={activeCandidate.period_days} />
        )}
        {(activeView === 'all' || activeView === 'folded') && (
          <PhaseFoldedPlot points={lightCurvePoints} period={activeCandidate.period_days} epoch={activeCandidate.epoch_bkjd} depthPpm={activeCandidate.depth_ppm} durationHrs={activeCandidate.duration_hrs} targetName={activeCandidate.koi_name} />
        )}
        {(activeView === 'all' || activeView === 'bls') && (
          <BLSPeriodogram spectrum={blsSpectrum} targetName={`${activeCandidate.koi_name} (illustrative)`} />
        )}
      </div>
    </div>
  );
};
