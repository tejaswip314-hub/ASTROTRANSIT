export type Disposition = 'CANDIDATE' | 'FALSE POSITIVE' | 'CONFIRMED' | 'NOT COMPUTED';

export interface Candidate {
  kepid: number;
  koi_name: string;
  kepler_name?: string;
  koi_pdisposition: 'CANDIDATE' | 'FALSE POSITIVE';
  koi_disposition: 'CANDIDATE' | 'FALSE POSITIVE' | 'CONFIRMED';
  period_days: number;
  period_err: number;
  epoch_bkjd: number; // BKJD = BJD - 2454833.0
  epoch_err: number;
  duration_hrs: number;
  duration_err: number;
  depth_ppm: number; // Parts per million
  depth_err: number;
  planet_radius_earth: number;
  teff_kelvin: number;
  stellar_radius_solar: number;
  logg: number;
  snr: number;
  quarters: number[];
  provenance: {
    source: string;
    catalog_snapshot: string;
    dataset_manifest_id?: string;
    is_real_data: boolean;
  };
}

export interface LightCurvePoint {
  time: number; // BKJD
  flux: number; // Relative or normalized flux
  flux_err?: number;
  quality?: number;
  is_outlier?: boolean;
  is_transit?: boolean;
}

export interface PhaseFoldedPoint {
  phase: number; // -0.5 to +0.5
  flux: number;
  binned_flux?: number;
  model_flux?: number;
}

export interface BLSSpectrum {
  periods: number[];
  powers: number[];
  best_period: number;
  best_t0: number;
  best_duration: number;
  best_depth: number;
  snr: number;
}

export interface QualityBitDefinition {
  bit: number;
  value: number;
  hex: string;
  name: string;
  description: string;
  action: 'reject' | 'flag' | 'ignore';
  source_note?: string;
}

export interface ProvenanceManifest {
  kepid: number;
  file_name: string;
  quarter: number;
  cadence_type: 'long_cadence' | 'short_cadence';
  file_size_bytes: number;
  sha256: string;
  origin: string;
  verified_timestamp: string;
  hdu_count: number;
  row_count: number;
  sap_quality_present: boolean;
  time_system: string;
}

/**
 * Phase 21 unified model-status contract mirroring backend/app/schemas.py.
 * Presence, hash verification, loadability and loaded state are separate
 * facts; neither artifact block can be used to imply the other.
 */
export interface ServingModelStatus {
  model_name: string;
  artifact_role: 'serving';
  checkpoint_path: string;
  expected_checkpoint_sha256: string;
  checkpoint_present: boolean;
  checkpoint_sha256: string | null;
  checkpoint_verified: boolean;
  /** True only when loadability verified (model loaded in this process); null = not checked. */
  loadable: boolean | null;
  loaded: boolean;
  load_state: 'loaded' | 'load_failed' | 'blocked_unverified_checkpoint' | 'unknown_not_checked';
  load_error?: { code?: string; message?: string } | null;
  experimental: boolean;
  scientifically_validated: boolean;
  domain_validation_status: 'not_domain_validated';
  validation_note: string;
}

export interface TrainingExperimentStatus {
  experiment_name: string;
  artifact_role: 'training_experiment';
  artifact_dir: string;
  directory_present: boolean;
  metadata_present: boolean;
  training_status: string | null;
  training_completed: boolean;
  epochs_run: number | null;
  checkpoint_present: boolean;
  checkpoint_sha256: string | null;
  expected_checkpoint_sha256: string;
  checkpoint_verified: boolean;
  final_checkpoint_present: boolean;
  final_checkpoint_sha256: string | null;
  expected_final_checkpoint_sha256: string;
  final_checkpoint_verified: boolean;
  loaded: boolean;
  served: boolean;
  n_samples: number | null;
  n_kepids: number | null;
  train_samples: number | null;
  train_kepids: number | null;
  val_samples: number | null;
  val_kepids: number | null;
  test_samples: number | null;
  test_kepids: number | null;
  threshold_selected: boolean;
  threshold: number | null;
  experimental: boolean;
  scientifically_validated: boolean;
  domain_validation_status: 'not_domain_validated';
  validation_note: string;
}

export interface ModelStatus {
  serving_model: ServingModelStatus;
  training_experiment: TrainingExperimentStatus;
}

export interface ModelMetrics {
  model_name: string;
  model_version: string;
  run_id: string;
  status: 'trained' | 'evaluating' | 'no_verified_artefact_available' | 'experimental_not_domain_validated';
  created_utc?: string;
  /** Null: no scientifically selected threshold exists for either artifact. */
  threshold: number | null;
  test_split_kepid_count?: number;
  test_segments_count?: number;
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1_score?: number;
  roc_auc?: number;
  pr_auc?: number;
  confusion_matrix?: {
    true_positive: number;
    false_positive: number;
    true_negative: number;
    false_negative: number;
  };
  roc_curve?: {
    fpr: number[];
    tpr: number[];
    thresholds: number[];
  };
  pr_curve?: {
    precision: number[];
    recall: number[];
  };
  history?: {
    epochs: number[];
    train_loss: number[];
    val_loss: number[];
    train_accuracy: number[];
    val_accuracy: number[];
  };
  notes?: string;
  model_status?: ModelStatus;
}

export interface BackendHealth {
  status: 'ok' | 'degraded' | 'offline';
  model_loaded: boolean;
  model_version?: string;
  uptime_s?: number;
  model_status?: ModelStatus;
}

export interface BackendReadiness {
  status: 'ok' | 'degraded';
  pipeline_available: boolean;
  model_loadable: boolean;
  model_checkpoint_sha256?: string | null;
  notes?: string[];
  model_status?: ModelStatus;
}

export interface DiscoveryCandidateResult {
  candidate_id: string;
  target_id?: string | number | null;
  period_days: number;
  epoch_bkjd: number;
  duration_hours: number;
  power: number;
  depth: number;
  snr?: number | null;
  n_transits_observed?: number | null;
  n_points_in_transit?: number | null;
  quality_flags?: string[];
  ambiguity_flags?: string[];
  provenance?: Record<string, unknown>;
}

export interface ExtractionStatusResult {
  status: 'ok' | 'excluded' | 'failed' | 'not_run';
  exclusion_reason?: string | null;
  metadata?: Record<string, unknown>;
}

export interface AdapterStatusResult {
  status: 'ok' | 'failed' | 'not_run';
  error_code?: string | null;
  reason?: string | null;
  diagnostics?: Record<string, unknown>;
  config_hash?: string | null;
}

export interface InferenceStatusResult {
  status: 'ok' | 'failed' | 'not_run' | 'unavailable';
  score?: number | null;
  score_name?: string | null;
  model_name?: string | null;
  checkpoint_sha256?: string | null;
  error_code?: string | null;
  reason?: string | null;
  diagnostics?: Record<string, unknown>;
  experimental: boolean;
  scientifically_validated: boolean;
  validation_note?: string;
}

export interface CandidateAnalysis {
  candidate_id: string;
  kepid: number;
  discovery: DiscoveryCandidateResult;
  extraction: ExtractionStatusResult;
  adapter: AdapterStatusResult;
  inference: InferenceStatusResult;
  provenance?: Record<string, unknown>;
}

export interface AnalysisProvenance {
  analysis_id: string;
  created_utc: string;
  input_filename: string;
  input_sha256: string;
  kepid: number;
  preprocessing_config?: Record<string, unknown>;
  search_config?: Record<string, unknown>;
  adapter_config_hash?: string | null;
  checkpoint_sha256?: string | null;
  source_fits_sha256s?: string[];
  notes?: string[];
  // Phase 16 (D15-2): unified D-008 provenance now exposed by the API.
  discovery_mode?: string | null;
  unified_coverage?: Record<string, unknown> | null;
  preprocessing_summary?: Record<string, unknown> | null;
  unified_file_outcomes?: Array<Record<string, unknown>> | null;
}

export interface AnalysisResult {
  analysis_id: string;
  status: 'completed' | 'failed';
  scientific_validation_status: 'not_scientifically_validated';
  message: string;
  provenance: AnalysisProvenance;
  discovery_status: 'ok' | 'no_candidates' | 'failed';
  discovery_warning_count: number;
  discovery_warnings: string[];
  candidate_count: number;
  candidates: CandidateAnalysis[];
  errors?: Array<Record<string, unknown>>;
}

export interface ApiErrorPayload {
  detail: string;
  error_type: string;
  context?: Record<string, unknown>;
}

export interface TargetSearchResult {
  kepid: number;
  label: string;
  verified_target: boolean;
  notes: string[];
}

export interface TargetSearchResponse {
  query: string;
  results: TargetSearchResult[];
  curated_examples: TargetSearchResult[];
}

export interface TargetProduct {
  obs_id?: string | null;
  product_filename?: string | null;
  quarter?: number | null;
  description?: string | null;
  size_bytes?: number | null;
  identity_status?: string | null;
  product_kepid?: number | null;
}

export interface TargetAvailabilityResponse {
  kepid: number;
  query_status: 'ok' | 'error';
  products_found: number;
  identity_matching_products: number;
  quarters_available: number[];
  products: TargetProduct[];
  identity_issues: Array<Record<string, unknown>>;
  notes: string[];
  error?: string | null;
  error_type?: string | null;
}

export type TargetFileStatus = 'downloaded' | 'already_present' | 'skipped_duplicate' | 'failed';

export interface TargetFileRecord {
  quarter?: number | null;
  filename?: string | null;
  obs_id?: string | null;
  sha256?: string | null;
  size_bytes?: number | null;
  status: TargetFileStatus;
  error?: string | null;
}

export interface TargetRetrievalResponse {
  kepid: number;
  status: 'ok' | 'partial' | 'failed' | 'unavailable';
  selected_quarters: number[];
  files: TargetFileRecord[];
  failures: Array<Record<string, unknown>>;
  notes: string[];
  products_discovered?: number | null;
  products_selected?: number | null;
  products_downloaded?: number | null;
  products_rejected_identity?: number | null;
  products_failed?: number | null;
  quarters_represented: number[];
  quarters_not_represented: Array<Record<string, unknown>>;
  coverage_status?: 'complete' | 'partial' | 'unavailable' | 'failed' | null;
  unified_bls_status?: string | null;
  n_combined_observations?: number | null;
}

export interface TargetAnalysisResponse {
  analysis_id: string;
  kepid: number;
  status: 'completed' | 'failed';
  message: string;
  retrieval: TargetRetrievalResponse;
  files: TargetFileRecord[];
  analysis: AnalysisResult | null;
  analyses: AnalysisResult[];
}

// Phase 16: asynchronous target-analysis job (backend-derived stages only;
// no simulated progress percentages).
export type TargetAnalysisJobStatus =
  | 'queued'
  | 'running'
  | 'completed'
  | 'partially_completed'
  | 'failed';

export interface TargetAnalysisJobResponse {
  job_id: string;
  kepid: number;
  status: TargetAnalysisJobStatus;
  stage: string;
  detail: Record<string, unknown>;
  error?: string | null;
  result: TargetAnalysisResponse | null;
}
