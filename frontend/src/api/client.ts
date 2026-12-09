import {
  AnalysisResult,
  ApiErrorPayload,
  BackendHealth,
  BackendReadiness,
  Candidate,
  CandidateAnalysis,
  ModelMetrics,
  TargetAnalysisResponse,
  TargetAvailabilityResponse,
  TargetSearchResponse,
} from '../types';
import { VERIFIED_DOWNLOAD_MANIFEST, VERIFIED_FITS_PROVENANCE } from '../data/astroData';

const BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api/v1';

export type CandidatesResult =
  | { status: 'ok'; candidates: Candidate[]; source: 'backend' }
  | { status: 'empty'; candidates: []; source: 'backend'; message: string }
  | { status: 'unavailable'; candidates: []; source: 'none'; message: string }
  | { status: 'error'; candidates: []; source: 'none'; message: string };

export interface PredictResponse {
  prediction: 'planetary_candidate_like' | 'false_positive_like';
  label: 0 | 1;
  score: number;
  threshold: number;
  model_version: string;
  preprocessing: {
    n_input: number;
    n_retained: number;
    n_rejected: number;
    coverage: number;
    segments_used: number;
    aggregation: string;
    ephemeris_source: string;
  };
  warnings: string[];
}

async function parseApiError(res: Response): Promise<ApiErrorPayload> {
  const fallback: ApiErrorPayload = {
    detail: `API request failed (${res.status})`,
    error_type: 'http_error',
  };
  try {
    const data = (await res.json()) as Partial<ApiErrorPayload>;
    if (typeof data?.detail === 'string' && typeof data?.error_type === 'string') {
      return {
        detail: data.detail,
        error_type: data.error_type,
        context: (data.context as Record<string, unknown>) || undefined,
      };
    }
    if (typeof data?.detail === 'string') {
      return { ...fallback, detail: data.detail };
    }
  } catch {
    // ignore parse errors
  }
  return fallback;
}

export const apiClient = {
  getBaseUrl(): string {
    return BASE_URL;
  },

  /**
   * Check backend service health and model status
   */
  async getHealth(): Promise<BackendHealth> {
    try {
      const res = await fetch(`${BASE_URL}/health`, { signal: AbortSignal.timeout(3000) });
      if (!res.ok) {
        return { status: 'degraded', model_loaded: false };
      }
      return await res.json();
    } catch {
      return { status: 'offline', model_loaded: false };
    }
  },

  /**
   * Check backend readiness (pipeline + model loadability)
   */
  async getReady(): Promise<BackendReadiness | { status: 'offline'; pipeline_available: false; model_loadable: false; notes: string[] }> {
    try {
      const res = await fetch(`${BASE_URL}/ready`, { signal: AbortSignal.timeout(5000) });
      if (!res.ok) {
        return {
          status: 'offline',
          pipeline_available: false,
          model_loadable: false,
          notes: [`Readiness check failed (${res.status}).`],
        };
      }
      return (await res.json()) as BackendReadiness;
    } catch {
      return {
        status: 'offline',
        pipeline_available: false,
        model_loadable: false,
        notes: ['Backend unavailable. Readiness cannot be checked.'],
      };
    }
  },

  /**
   * Get verified model metrics from server
   */
  async getMetrics(): Promise<ModelMetrics> {
    try {
      const res = await fetch(`${BASE_URL}/metrics`, { signal: AbortSignal.timeout(3000) });
      if (res.ok) {
        return await res.json();
      }
    } catch {
      // Ignore network errors in fallback mode
    }

    return {
      model_name: 'astrotransit_1d_cnn',
      model_version: 'v1-unvalidated',
      run_id: 'pending-training-pipeline',
      status: 'no_verified_artefact_available',
      threshold: 0.5,
      notes:
        'No verified training metrics artifact exists yet in models/. The scientific processing pipeline has not completed CNN training.',
    };
  },

  /**
   * Get dataset provenance info from backend or verified local manifest
   */
  async getDatasetsInfo() {
    try {
      const res = await fetch(`${BASE_URL}/datasets/info`, { signal: AbortSignal.timeout(3000) });
      if (res.ok) {
        const data = await res.json();
        return {
          ...data,
          is_live: true,
          status_label: 'LIVE BACKEND DATA',
        };
      }
    } catch {
      // Backend unavailable: fallback to cryptographically verified local manifest
    }

    return {
      status_label: 'DATA SOURCE UNAVAILABLE — LAST VERIFIED STATUS: 2026-11-28T20:27:06Z',
      is_live: false,
      is_stale: true,
      is_demo: false,
      provenance: VERIFIED_FITS_PROVENANCE,
      download_manifest: VERIFIED_DOWNLOAD_MANIFEST,
      verified_fits_count: 471,
      target_kepids_count: 30,
      total_koi_snapshot: 9564,
      manifest_id: 'pilot_download_manifest_20261129T012221Z.json',
      manifest_sha256: '423dc90ccbbd0859507799519fc903b9a4b0c82075f2cb02ea8df0e8a559dadf',
      verification_timestamp: '2026-11-28T20:27:06Z',
      origin: 'NASA Mikulski Archive for Space Telescopes (MAST)',
    };
  },

  /**
   * Post FITS light curve file for prediction (legacy endpoint; may be unavailable)
   */
  async predict(formData: FormData): Promise<PredictResponse> {
    const res = await fetch(`${BASE_URL}/predict`, {
      method: 'POST',
      body: formData,
    });

    if (!res.ok) {
      const err = await parseApiError(res);
      throw new Error(err.detail || `API error (${res.status})`);
    }

    return await res.json();
  },

  /**
   * Submit FITS for full Phase 11 analysis workflow.
   */
  async analyzeFits(file: File, kepid: number): Promise<AnalysisResult> {
    const form = new FormData();
    form.append('file', file);
    form.append('kepid', String(kepid));

    const res = await fetch(`${BASE_URL}/analysis/fits`, {
      method: 'POST',
      body: form,
    });

    if (!res.ok) {
      throw await parseApiError(res);
    }
    return (await res.json()) as AnalysisResult;
  },

  async getAnalysis(analysisId: string): Promise<AnalysisResult> {
    const res = await fetch(`${BASE_URL}/analysis/${encodeURIComponent(analysisId)}`, {
      signal: AbortSignal.timeout(10000),
    });
    if (!res.ok) {
      throw await parseApiError(res);
    }
    return (await res.json()) as AnalysisResult;
  },

  async getAnalysisCandidate(analysisId: string, candidateId: string): Promise<CandidateAnalysis> {
    const res = await fetch(
      `${BASE_URL}/analysis/${encodeURIComponent(analysisId)}/candidates/${encodeURIComponent(candidateId)}`,
      { signal: AbortSignal.timeout(10000) },
    );
    if (!res.ok) {
      throw await parseApiError(res);
    }
    return (await res.json()) as CandidateAnalysis;
  },

  /**
   * Search Kepler targets by KEPID/KIC identifier.
   */
  async searchTargets(query: string): Promise<TargetSearchResponse> {
    const res = await fetch(`${BASE_URL}/targets/search?query=${encodeURIComponent(query)}`, {
      signal: AbortSignal.timeout(10000),
    });
    if (!res.ok) {
      throw await parseApiError(res);
    }
    return (await res.json()) as TargetSearchResponse;
  },

  /**
   * Get target availability (MAST query, no download).
   */
  async getTargetAvailability(kepid: number): Promise<TargetAvailabilityResponse> {
    const res = await fetch(`${BASE_URL}/targets/${kepid}/availability`, {
      signal: AbortSignal.timeout(15000),
    });
    if (!res.ok) {
      throw await parseApiError(res);
    }
    return (await res.json()) as TargetAvailabilityResponse;
  },

  /**
   * Run automatic target analysis (MAST retrieval + existing analysis pipeline).
   */
  async analyzeTarget(kepid: number, quarters?: number[]): Promise<TargetAnalysisResponse> {
    const params = new URLSearchParams();
    if (quarters && quarters.length > 0) params.set('quarters', quarters.join(','));
    const qs = params.toString();
    const res = await fetch(`${BASE_URL}/analysis/targets/${kepid}${qs ? `?${qs}` : ''}`, {
      method: 'POST',
    });
    if (!res.ok) {
      throw await parseApiError(res);
    }
    return (await res.json()) as TargetAnalysisResponse;
  },

  /**
   * Get candidate list from verified backend discovery artifact.
   */
  async getCandidates(): Promise<CandidatesResult> {
    try {
      const res = await fetch(`${BASE_URL}/candidates`, { signal: AbortSignal.timeout(3000) });
      if (!res.ok) {
        return {
          status: 'error',
          candidates: [],
          source: 'none',
          message: `Candidate API request failed (${res.status}).`,
        };
      }
      const data = await res.json();
      if (!Array.isArray(data)) {
        return {
          status: 'error',
          candidates: [],
          source: 'none',
          message: 'Candidate API returned an invalid response shape.',
        };
      }
      if (data.length === 0) {
        return {
          status: 'empty',
          candidates: [],
          source: 'backend',
          message: 'No verified discovery candidate artifact is available.',
        };
      }
      return { status: 'ok', candidates: data, source: 'backend' };
    } catch {
      return {
        status: 'unavailable',
        candidates: [],
        source: 'none',
        message: 'Backend unavailable. Candidate discovery artifacts cannot be loaded.',
      };
    }
  },
};
