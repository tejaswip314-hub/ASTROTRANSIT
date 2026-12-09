# Phase 17 — CNN Scientific Validation on ASTROTRANSIT Data

**Verdict: 3 — Insufficient labelled data; domain validation blocked.**

The current ASTROTRANSIT labelled dataset contains **16 supervised-eligible
samples from 15 distinct KEPIDs** (train 11 / validation 2 / held-out test 3).
No evaluation of the frozen CNN checkpoint on ASTROTRANSIT data can support a
scientific claim at this scale: with a 2-positive / 1-negative test split,
even a perfect score yields 95% confidence intervals spanning most of the
unit interval (Section 5). Per the Phase 17 instructions, no training was
performed and no ASTROTRANSIT-domain validation score is reported. This
report instead documents the audit and a statistically sized
acquisition/expansion plan (Section 7).

**External-domain performance does not change this verdict.** The deployed
checkpoint scores ROC-AUC 0.986 on a KEPID-grouped held-out partition of the
external AstroNet TF2 dataset (n = 2,807). That is evidence about the
external dataset only. It is not ASTROTRANSIT-domain validation, and the
CNN scores produced by the ASTROTRANSIT pipeline remain experimental raw
sigmoid outputs (`raw_sigmoid_output`, `scientifically_validated=false`).

---

## 1. Scope and method

This audit inspected, from the actual artifacts (no re-running of discovery,
matching, or training):

- Policy implementations: `src/astrotransit/data/label_mapping.py`,
  `src/astrotransit/matching/matcher.py`,
  `src/astrotransit/dataset/eligibility.py`,
  `src/astrotransit/dataset/splitting.py`,
  `src/astrotransit/adapter/astronet_views.py`,
  `src/astrotransit/models/astronet_inference.py`,
  `config/label_mapping.yaml`.
- The current supervised dataset build
  `data/processed/pilot/pilot_30_official_v2_d014_20261207T043413Z/`
  (`samples_metadata.csv`, `supervised_samples_metadata.csv`,
  `split_manifest.json`, `audit_report.json`, shard NPZ files).
- The pilot target-selection manifest
  `data/manifests/pilot_selection_30_2026-11-28.json`.
- The frozen deployment checkpoint
  `external/astronet_tf2/artifacts/runs/phase5_kepid_grouped_v1/checkpoints/best_model.keras`
  and its run metrics (`metrics.json`, `validation_metrics.json`,
  `run_metadata.json`, `calibration.json` in the same directory).
- Prior audits, notably
  `reports/experiments/2026-11-29_supervised_dataset_attrition_audit.md` and
  `reports/experiments/D014_DATASET_ONLY_REBUILD_FEASIBILITY_20261207T104914Z.md`.

All counts below were recomputed directly from the CSV/JSON artifacts and
cross-checked against `audit_report.json` (exact agreement).

## 2. Policy implementation audit

### D-001 — label source (`koi_pdisposition` only)

- `config/label_mapping.yaml` (approved 2026-11-27): `source_field:
  koi_pdisposition`; `CANDIDATE → 1 (candidate_like)`;
  `FALSE POSITIVE → 0 (false_positive_like)`; `NOT DISPOSITIONED` excluded;
  `unknown_handling: error`, `missing_handling: error` (fail closed).
- `label_mapping.py::map_disposition` hard-rejects any other source field,
  preserves the original catalogue value, and raises `LabelMappingError` on
  unknown/missing values under the approved policy. `koi_disposition` is
  listed under `independent_label_fields_forbidden` and is never consulted
  for labels.
- Leakage guard: `MANDATORY_NON_FEATURE_COLUMNS` always excludes
  `koi_pdisposition`, `koi_disposition`, `koi_score`, KOI ephemerides,
  `kepid`, `kepoi_name`, and derived label columns from model features.

### D-011 — post-discovery matching

- `matching/matcher.py` header states the contract: matching compares BLS
  candidates to the KOI catalogue **after** independent discovery; it must
  never guide BLS search and never be used as a CNN feature.
- Outcomes are `matched` / `ambiguous` / `unmatched` with period-relation
  evidence (`P`, `P/2`, `2P`, …). The dataset builder itself records that
  "D-011 numerical tolerances/score weights are unvalidated" — a catalogue
  match is therefore treated as provisional evidence, gated further by
  DS-001 (below), not as an automatic trustworthy label.

### DS-001 eligibility gate (in `dataset/eligibility.py`)

A candidate enters supervised arrays only if **all** hold: D-011 outcome
`matched`; complete match evidence; period matched; epoch confirmed; no
duration contradiction; and a valid D-001 label (fail-closed mapping).
Every rejection path preserves the candidate, match evidence, and reason in
the records.

### D-014 — 2P alias exclusion

- Matched candidates whose best-match `period_relation == "2P"` are
  preserved with their D-001 label and full match provenance but excluded
  from ordinary supervised arrays (`reason =
  excluded_2p_alias_supervised_policy`). Only these matched-2P candidates
  are excluded by D-014; nothing else is removed by this policy.

### Splitting — KEPID-disjoint

- `splitting.py` assigns **targets** (KEPIDs), never individual samples, to
  train/val/test with a seeded stratified allocation; all samples from one
  KEPID share its assignment; mixed-label KEPIDs are excluded from
  supervised splits. Verified on the current build: the train/val/test
  KEPID sets are pairwise disjoint (Section 4).

### CNN input hygiene and checkpoint integrity

- `build_astronet_views` consumes only the combined light-curve arrays and
  the **BLS-derived** period/epoch/duration (plus candidate/KEPID identity
  for bookkeeping). No KOI ephemeris or disposition enters the tensors.
- Frozen deployment checkpoint (recomputed SHA-256 this audit):
  `best_model.keras`, 119,427,267 bytes,
  SHA-256 `088949d52e4a0ba093c524ca79ce8f25d406a78b50cc34f5fe96a6cbd76764fa`
  — matches the pinned constant `PHASE5_BEST_CHECKPOINT_SHA256` in
  `src/astrotransit/models/astronet_inference.py`. The inference service is
  fail-closed on hash mismatch.
- The official AstroNet test split was not used for this checkpoint's
  training/selection (KEPID-grouped train/val partitions only, per
  `run_metadata.json` leakage checks: `kepid_overlap_count: 0`) and is not
  used anywhere in this audit.

**Conclusion of the policy audit:** the approved scientific safeguards are
implemented as specified. The blocker is data volume, not label hygiene.

## 3. How the current dataset was produced (provenance chain)

1. **Target selection (30 KEPIDs):** deterministic group-stratified
   selection over the KOI cumulative snapshot grouped by
   `koi_pdisposition` composition — 12 CANDIDATE-only hosts, 17
   FALSE-POSITIVE-only hosts, 1 mixed host; multi-KOI targets prioritized.
   No BLS outcomes or catalogue ephemerides were used in selection.
2. **Discovery:** unified D-008 per target — independent per-quarter
   preprocessing, combination of valid observations, one BLS search per
   target (top-5 peaks), giving exactly 5 candidates per KEPID.
3. **Extraction → D-011 matching → DS-001 eligibility → D-014 exclusion →
   KEPID-grouped split**, producing the supervised shards
   `train_000000_000011.npz`, `val_000000_000002.npz`,
   `test_000000_000003.npz`.

## 4. Actual available counts

Source: `pilot_30_official_v2_d014_20261207T043413Z` (recomputed from
`samples_metadata.csv`; agrees with `audit_report.json`).

### Funnel

| Stage | Count |
|---|---:|
| Targets (KEPIDs) processed | 30 |
| Discovered candidates (unified D-008, 5/target) | 150 |
| Extraction ok / excluded | 138 / 12 |
| D-011 matched | 31 |
| D-011 ambiguous (no label) | 15 |
| D-011 unmatched (no label) | 104 |
| D-001 labelled among matched | 31 (20 CANDIDATE → 1; 11 FALSE POSITIVE → 0) |
| D-014 2P exclusions (labelled, preserved, not in arrays) | 15 |
| **Supervised-eligible after all gates** | **16 (9 positive, 7 negative)** |
| Distinct KEPIDs among eligible | 15 |

`NOT DISPOSITIONED` matches: **0** in this build (no matched candidate
carried that disposition; the exclusion path exists in policy regardless).
Unknown/missing dispositions among matched candidates: **0** (would fail
closed). All 16 eligible samples have `label_source =
koi_pdisposition_via_d011_match`, period relation `P`, extraction `ok`.

### Per-split class and KEPID counts

| Split | Samples | Positive | Negative | Distinct KEPIDs |
|---|---:|---:|---:|---:|
| Train | 11 | 6 | 5 | 10 |
| Validation | 2 | 1 | 1 | 2 (12058931, 5796186) |
| Held-out test | 3 | 2 | 1 | 3 (2437112, 8480285, 8558011) |
| Excluded (not in arrays) | 134 | — | — | 30 targets represented in records |

KEPID sets are pairwise disjoint across splits (verified programmatically).
15 of the 30 targets contribute no eligible sample
(`split_manifest.json: excluded_targets`, reason
`no_eligible_supervised_label`).

## 5. Statistical sufficiency analysis

### 5.1 The held-out test split cannot support any metric

Test set: **2 positives, 1 negative, 3 KEPIDs**.

- **ROC-AUC** is computed over 2×1 = 2 positive–negative pairs, so its only
  attainable values are {0, 0.5, 1}. A perfect ranking reports AUC = 1.0
  while remaining statistically consistent with near-chance discrimination.
- **Best-case 95% Clopper–Pearson intervals** (assuming perfect prediction):
  recall 2/2 → [0.16, 1.00]; specificity 1/1 → [0.03, 1.00]; accuracy 3/3 →
  [0.29, 1.00]. No operating characteristic is localized.
- **PR-AUC, Brier score, calibration**: undefined/meaningless at n = 3
  (calibration bins would contain ≤1 point).
- **Validation split (1 pos / 1 neg)** cannot select an operating threshold
  (any threshold between the two scores is "perfect" on validation) and
  cannot assess calibration.
- **Per-KEPID performance**: each test KEPID contributes exactly one sample;
  there is one KEPID per class cell — no generalization across targets can
  be estimated.

Conclusion: *any* number computed on this test split would be a misleading
validation score. This is precisely the failure mode the Phase 17
instructions forbid manufacturing.

### 5.2 Training is likewise unsupported

11 training samples (6 pos / 5 neg, 10 KEPIDs) cannot train or select a CNN
in any meaningful sense; prior exploratory pilot-trained models in
`data/models/` were produced during dataset debugging and carry no
validation claim. No new training was performed for Phase 17.

### 5.3 External-domain evidence (kept strictly separate)

The frozen checkpoint's external AstroNet TF2 validation (KEPID-grouped,
official train/val partitions; `validation_metrics.json`):

| Metric | External validation |
|---|---:|
| n (613 pos / 2,194 neg) | 2,807 |
| ROC-AUC | 0.986 |
| PR-AUC | 0.941 |
| Precision / recall @0.5 | 0.873 / 0.922 |
| Specificity | 0.963 |
| Brier | 0.036 |

This establishes that the network works **on AstroNet-style
KOI-ephemeris-centered views**. It says nothing about ASTROTRANSIT-discovered
candidates, whose views are centered on independently recovered BLS
ephemerides. Domain shift (ephemeris error, TTV smearing, different
candidate prevalence, BLS harmonic aliases) is exactly what remains
unvalidated.

### 5.4 Structural limitations beyond raw size

- **Repeated candidates per target:** discovery yields top-5 peaks per
  KEPID, mostly harmonics/aliases of one signal (in the Phase 15 Q1–Q4 run
  of KEPID 12058931, candidate periods were exactly harmonically related).
  Eligibility gangs naturally collapse to ~1 sample/KEPID (16 samples / 15
  KEPIDs), which is good for independence but caps yield per target.
- **Catalogue selection effects:** labels exist only where the Kepler
  pipeline + KOI vetting already found a signal; matched candidates are
  biased toward strong, clean signals. Performance on this subset will
  overstate performance on the raw BLS candidate stream (which is mostly
  unmatched — 104/150 here).
- **Label quality:** KOI dispositions are catalogue judgements, not ground
  truth; `CANDIDATE` ≠ confirmed planet. D-011 tolerances are unvalidated.
- **Prevalence:** the pilot was class-stratified by host disposition, so its
  ~56% positive rate among eligible samples does not reflect any natural
  candidate-stream prevalence. Calibration claims would need prevalence
  correction even with large n.

## 6. What was deliberately not done

- No training, fine-tuning, or threshold/calibration fitting on
  ASTROTRANSIT data.
- No ROC-AUC/PR-AUC/Brier/confusion-matrix computation on the 3-sample test
  split (Section 5.1: any such number would be misleading).
- No use of the official AstroNet test split.
- No modification of raw FITS, manifests, checkpoints, labels, or policies.

## 7. Acquisition and dataset-expansion plan

The plan preserves the approved architecture exactly: full-lightcurve blind
unified BLS discovery → extraction → post-discovery D-011 matching → D-001
labels → DS-001 gates → D-014 2P exclusion → KEPID-grouped splits. Only the
**number of targets** changes.

### 7.1 How much labelled data is needed (statistical sizing)

Sized for a *validation of the frozen checkpoint* (no retraining):

- **Held-out test: ≥100 positives + ≥100 negatives, each from a distinct
  KEPID** (≤1 eligible candidate per KEPID in val/test). Hanley–McNeil
  standard errors for ROC-AUC with n₁ = n₀ = 100: 95% CI half-width
  0.072 @ AUC 0.70, 0.061 @ 0.80, 0.054 @ 0.85, 0.044 @ 0.90. Recall at
  0.80 would carry a ≈ ±0.078 half-width. This is the smallest test size at
  which the four Phase-17 metrics (ROC-AUC, PR-AUC, confusion matrix at
  validation-chosen threshold, Brier) become scientifically interpretable.
- **Validation: ≥50 positives + ≥50 negatives, distinct KEPIDs, disjoint
  from test** — enough to choose an operating threshold and take a first
  look at calibration (half-widths ≈ 0.08–0.11; calibration will remain
  coarse and must be reported as such, or the validation set enlarged).
- **Total: ≥150 positive-eligible and ≥150 negative-eligible samples from
  ≥300 distinct KEPIDs.** The existing 16 eligible samples (15 KEPIDs) are
  retained in the pool; the final split is re-drawn once, on the full pool,
  with a recorded seed (the current 11/2/3 pilot split is retired, not
  reused).

### 7.2 How many targets to process (yield-based, with uncertainty)

Observed pilot yields (unified D-008, KOI-host targets):

| Host stratum | Hosts | Eligible yielded | Rate (95% Wilson CI) |
|---|---:|---:|---|
| CANDIDATE-only | 12 | 9 positive | 0.75 [0.47, 0.91] |
| FALSE-POSITIVE-only | 17 | 7 negative | 0.41 [0.22, 0.64] |
| Mixed | 1 | 0 | — |

Overall funnel yield: 150 candidates → 31 matched (20.7%) → 16 eligible
(10.7% of candidates; 0.53 eligible/KEPID).

Targets required for 150 eligible per class (point estimate; range from
the Wilson bounds):

- CANDIDATE-hosts: 150 / 0.75 ≈ **200** (range ≈ 165–320)
- FP-hosts: 150 / 0.41 ≈ **366** (range ≈ 234–680)

**Planning quantity: ≈570 additional KEPIDs** (point estimate), acquired in
staged batches (below) with the yield re-estimated after every batch.
These rates come from n = 30 pilot targets and will move; the stage gates,
not the point estimates, are the commitment. No dataset size is guaranteed:
additional downloads may yield few or no new eligible candidates for a given
stratum, in which case the plan extends or stops honestly at the gate
review.

### 7.3 Execution plan

1. **Selection (catalogue-informed, discovery-blind).** From the KOI
   cumulative snapshot, stratify KEPIDs by `koi_pdisposition` composition
   (CANDIDATE-only / FP-only), excluding: the existing 30 pilot KEPIDs
   (already processed; their eligible samples join the pool), mixed-label
   hosts (their eligible candidates would be split-excluded anyway), and
   hosts lacking MAST LLC products. Deterministic seeded selection,
   manifest recorded before any processing. Ephemerides play no role in
   selection or discovery.
2. **Batches with stage gates.** Process in batches of ~50 KEPIDs per
   stratum. After each batch: recompute funnel yields (candidates →
   matched → labelled → D-014-excluded → eligible, per class), update the
   remaining-targets estimate, and re-check compute rates. Stop a stratum
   when its eligible quota is met **with margin for the final split draw**
   (aim +10%). *Gate rule:* if after two batches a stratum's observed
   eligible rate falls below the Wilson lower bound used above, escalate
   for a revised plan rather than silently processing unbounded targets.
3. **Retrieval.** Existing authorized path (`fetch_kepler_lightcurve`,
   identity/checksum-validated manifests). ~17 products/KEPID → ≈9,700
   files for 570 KEPIDs; at the observed local mean of ≈0.45 MB/file this
   is ≈4–5 GB. MAST latency is variable (search calls observed at 5–67 s);
   download wall-time must be measured in batch 1 and extrapolated — no
   fixed duration is promised here. Respect MAST rate limits; downloads
   overlap compute.
4. **Compute.** Unified BLS dominates. Observed anchor: Q1–Q4 unified run
   (12,853 combined observations, 200,000-period cap) took ≈21 min of
   BLS-dominant wall time (Phase 15). Full-mission combination (~4× the
   observations, same capped grid) is estimated at **60–100 min/target**
   (linear-in-observations scaling assumption, to be re-measured in batch
   1). 570 targets ≈ 570–950 CPU-hours; targets are independent, so
   4–6 parallel workers give roughly **4–10 days wall-clock**. This is a
   planning estimate from a single observed run, not a guarantee.
5. **Matching/eligibility/splitting.** Unchanged approved code paths. Cap
   eligible candidates at 1 per KEPID for validation/test assignment
   (deterministic choice recorded in the manifest) to keep the Hanley–
   McNeil independence assumption honest; surplus eligible candidates from
   a KEPID assigned to train may remain in train only.
6. **Final evaluation protocol (only when quotas are met).** Freeze the
   checkpoint (hash-verified, no weight updates). Score the held-out test
   split once. Choose the operating threshold on **validation only**.
   Report ROC-AUC and PR-AUC with DeLong/bootstrap CIs, confusion matrix,
   precision/recall/specificity at the validation threshold, Brier score,
   calibration curve (with per-bin counts), per-KEPID breakdown, and a
   failure-case list. Compare against a simple BLS-only baseline (e.g.,
   BLS power/SNR threshold tuned on validation). Report external AstroNet
   metrics and ASTROTRANSIT-domain metrics in separate tables, never
   pooled. If quotas cannot be met, the verdict remains 3 — do not lower
   the bar post hoc.

### 7.4 Explicit non-goals

- No fine-tuning or retraining of the checkpoint under this plan (separate
  experiment + approval required; would additionally need a training quota
  far larger than the validation quotas above).
- No relaxation of D-001/D-011/DS-001/D-014 gates to inflate yield.
- No use of KOI ephemerides in discovery; no KOI metadata in CNN tensors;
  no official AstroNet test split.

## 8. Limitations of this audit

- Counts derive from the single current D-014 build artifacts; the
  earlier per-file pilot build (2062 candidate rows, split-interaction
  defect yielding 8 samples/2 KEPIDs) is superseded history, documented in
  the attrition audit, and was not re-audited line-by-line here.
- Yield rates rest on 30 targets; Wilson intervals are wide and the true
  rates for new strata may differ (signal-strength distribution of newly
  selected hosts, KOI pipeline completeness).
- Compute estimates extrapolate from one timed run (Phase 15, Q1–Q4);
  full-mission runtimes were not measured in this phase.
- D-011 tolerance validity and KOI label correctness were taken as the
  approved policy defines them; their scientific validation is out of
  scope here and noted as a residual risk for any future evaluation.

## 9. Evidence index

| Item | Location |
|---|---|
| Current dataset build | `data/processed/pilot/pilot_30_official_v2_d014_20261207T043413Z/` |
| Split manifest (11/2/3; KEPID-disjoint) | `…/split_manifest.json` |
| Full candidate/label/match records (150 rows) | `…/samples_metadata.csv` |
| Supervised subset (16 rows) | `…/supervised_samples_metadata.csv` |
| Build audit counts | `…/audit_report.json` (`counts`) |
| Pilot selection manifest | `data/manifests/pilot_selection_30_2026-11-28.json` |
| D-001 policy | `config/label_mapping.yaml`; `src/astrotransit/data/label_mapping.py` |
| D-011 matcher | `src/astrotransit/matching/matcher.py` |
| D-014 eligibility | `src/astrotransit/dataset/eligibility.py` |
| KEPID-grouped splitting | `src/astrotransit/dataset/splitting.py` |
| Frozen checkpoint + external metrics | `external/astronet_tf2/artifacts/runs/phase5_kepid_grouped_v1/` (SHA-256 `088949d5…764fa`, verified this audit) |
| Prior attrition audit | `reports/experiments/2026-11-29_supervised_dataset_attrition_audit.md` |

**Final Phase 17 verdict: 3 — Insufficient labelled data; domain validation
blocked.** The pipeline, policies, and checkpoint are in order; the labelled
ASTROTRANSIT dataset (16 eligible samples) is two orders of magnitude too
small to validate the CNN scientifically. Section 7 sizes and stages the
acquisition needed to change that verdict.
