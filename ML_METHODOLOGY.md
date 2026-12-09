# ML_METHODOLOGY.md — ASTROTRANSIT

Scientific method for the ASTROTRANSIT classifier.

**Status:** Proposed methodology. **No method in this document has been experimentally
validated yet.** Items marked *Approved baseline* come from the signed-off specification; items
marked *Proposed* are defaults awaiting evidence; items marked *Validated* require a recorded
experiment and do not exist yet.

**Last updated:** 2026-11-27

---

## 0. Status vocabulary

| Status | Meaning | May be reported as a result? |
|---|---|---|
| `Approved baseline` | Agreed in the specification as the v1 starting point | As a method, not as a validated outcome |
| `Proposed` | Default chosen to unblock work; may change with evidence | No — label as proposed |
| `Under experiment` | Being compared against an alternative | Only with the experiment record |
| `Validated` | Supported by a recorded, reproducible experiment | Yes, with the artefact reference |
| `Rejected` | Tested and not adopted | Only as a negative result |

Every claim in the final report must carry one of these statuses.

---

## 1. Problem definition

Binary classification of fixed-length, single-channel light-curve segments:

- Input: `x ∈ R^{N×1}`, normalised relative flux around a predicted transit.
- Label: `y ∈ {0, 1}`, where 1 = *planetary-candidate-like*, 0 = *false-positive-like*.
- Output: score `s ∈ [0, 1]` and class at a stated threshold.

This is **screening**, not detection or confirmation. The model learns to separate catalogue
*CANDIDATE* signatures from catalogue *FALSE POSITIVE* signatures, as processed by this
pipeline. It does not establish that a signal is planetary.

---

## 2. Data selection and labels

### 2.1 Target population

- Kepler long-cadence light curves for stars with a KOI in the pinned catalogue snapshot.
- One catalogue snapshot per training run; retrieval date and checksum recorded.
- Multi-quarter observations are kept as separate segments; they are not stitched across
  quarter gaps in v1.

### 2.2 Label source

- Default field: `koi_disposition` (**D-001**, proposed). `koi_pdisposition` is the pipeline
  disposition and is not interchangeable — confirmed live on 2026-11-27.
- Positive: `CANDIDATE` → 1.
- Negative: `FALSE POSITIVE` → 0.
- Excluded: `CONFIRMED`, `NOT DISPOSITIONED`, missing or unrecognised values.
- All exclusions are counted and reported.

### 2.3 What the label actually means

`CANDIDATE` vs `FALSE POSITIVE` is a **catalogue-vetting** label, not a ground-truth planetary
label. Consequences:

- Some candidates will later be confirmed; some will be reclassified as false positives.
- The model inherits the catalogue's label noise and the vetting era it was drawn from.
- Reported performance is "agreement with catalogue dispositions", not "planet detection
  accuracy".

This limitation must appear wherever metrics are shown.

### 2.4 Optional secondary analysis

`CONFIRMED` KOIs are held out of training. After the test evaluation is frozen, the model MAY
score them as a clearly separated sanity check. Those numbers never enter the headline metrics.

---

## 3. Preprocessing

### 3.1 Stage order

```
FITS read
  → finite/positive filtering
  → QUALITY policy
  → per-segment median normalisation
  → ephemeris resolution
  → window extraction
  → time-based resampling to N
  → coverage/gap validation
  → tensor (N, 1)
```

Order matters and is fixed. Changing it requires a new config hash and a new dataset ID.

### 3.2 Quality filtering

- Candidate default policy (requires evaluation, not an approved universal rule): keep cadences whose quality value is exactly `0`, applied to `QUALITY` or
  `SAP_QUALITY` (verified product-dependent, `DATA_DICTIONARY.md` §4).
- Bit-level policies require the verified bit table in `DATA_DICTIONARY.md` §5.
- Rejections are counted per reason; a target with zero surviving cadences is recorded as
  unavailable, not as an empty array.

### 3.3 Normalisation

For each observation segment with valid flux `f`:

```
m = median(f)
x = f / m − 1
```

- Per star, per segment. Never pooled across stars.
- The median is computed **after** filtering and **before** windowing, so the window inherits a
  stable baseline. (Proposed; if a window-local median is used instead, it must be recorded and
  evaluated — a local median can partially absorb the transit.)
- Original flux is preserved for plots and audits.
- No detrending, no sigma clipping in v1.

### 3.4 Ephemeris

Window placement needs `(P, t0, duration)`.

| Source | When | Recorded as |
|---|---|---|
| BLS-estimated (`period`, `t0`, `duration` from blind search) | Discovery candidate extraction/classification | `ephemeris_source=bls_estimated` (proposed) |
| Catalogue (`koi_period`, `koi_time0bk`, `koi_duration`) | **Post-hoc matching/evaluation only** (D-003 revised, proposed) | `ephemeris_source=catalogue_evaluation_only` |
| None / search failure | No candidate extracted; report explicitly | `NO_CANDIDATE` / `SEARCH_FAILED` (proposed) |

The FITS `TIME` system is now verified as BKJD (JD − 2454833.0, TDB, barycentric;
`DATA_DICTIONARY.md` §4). Catalogue `koi_time0bk` is expected to use BKJD, but that unit has
not been independently verified from archive documentation. Before segmentation, the pipeline
must compare the catalogue epoch with the file's time range and fail loudly on an implausible
mismatch rather than assume agreement.

### 3.5 Window extraction (Strategy A — baseline)

For each transit epoch `t_k = t0 + k·P` inside the observed span:

- half-width `w = max(k_window · duration / 2, w_min)`, proposed `k_window = 3`;
- keep samples with `|t − t_k| ≤ w`;
- resample onto `N` uniform time points by linear interpolation;
- reject if retained samples `< 32`, coverage `< 0.80`, or largest internal gap
  `> 0.25 · 2w`.

Rationale: a fixed-length window centred on the predicted transit gives the CNN a consistent
view of ingress, transit and egress. Rejecting poor-coverage windows avoids teaching the network
to hallucinate structure across gaps.

### 3.6 Phase-folded profile (Strategy B — experiment)

Fold on `P`, bin phase into `N` bins, take the median per bin, reject if > 10% of bins are empty.
Rationale: stacking multiple transits increases signal-to-noise and removes per-event timing
jitter. Cost: it assumes the ephemeris is correct and can smear transit-timing variations.

Strategy B is compared against A on the same split; it does not replace A without an experiment
record (**D-004**).

**Implementation status (2026-11-28):** `astrotransit.dataset` implements BLS-aligned phase-folded
fixed-length extraction (DS-001..DS-006). Supported bin counts 128/256/512 and representations
`flux_only`/`flux_plus_coverage` are configurable; all numerical thresholds/windows/splits are
**UNVALIDATED** until diagnostics/experiments support them. Smoke build on 1 verified FITS (KIC
10797460 Q2) + KOI snapshot produced 5 extracted candidates, 1 supervised-eligible, 0/0/1
train/val/test with `--allow-small-dataset`; dataset insufficient for meaningful CNN training.

### 3.7 Sequence length

Proposed `N = 256` (**D-005**). To be set by EDA: the window must contain enough samples to
resolve ingress/egress at the median cadence, without resampling noise dominating.

### 3.8 What is deliberately not done

- No zero-padding.
- No interpolation across gaps larger than the configured limit.
- No per-star normalisation using the test period.
- No augmentation that could create transit-like artifacts (e.g. random flips that move ingress
  and egress asymmetrically without justification).

---

## 4. Target-level splitting

### 4.1 Principle

All segments from one star go to exactly one split. Otherwise the model can memorise a star's
noise properties and report inflated performance.

### 4.2 Algorithm (proposed, deterministic)

```
stars ← unique(kepid) from the labelled segment set
star_label ← majority label of the star's KOIs
             mixed-label stars are flagged and excluded from the stratification key
rng ← default_rng(seed)
for each label group:
    shuffle stars with rng
    assign 70% train, 15% validation, 15% test (floor; remainder to train)
if any split has < 2 stars of a class: stop and report
```

### 4.3 Assertions (must be automated tests)

1. Split KEPID sets are pairwise disjoint.
2. Every segment maps to exactly one split.
3. No `(kepid, quarter, event_index)` duplicate across splits.
4. Class counts per split are recorded.
5. The split manifest hash is stable across repeated runs with the same seed.

### 4.4 Test-set discipline

- The test set is created once and frozen.
- No early stopping, threshold choice, architecture choice, feature choice or preprocessing
  choice may use test data.
- The test set is evaluated after model selection is complete.
- Any re-evaluation after a change requires a new split manifest and a documented reason.

### 4.5 Leakage beyond the split

- Catalogue ephemeris was derived using the full light curve, including the test star's data.
  Using it to centre windows is a mild form of information reuse (**D-003**). It is accepted for
  v1 only if disclosed, and a sensitivity check (e.g. re-centring with a fixed phase grid) is
  reported.
- Normalisation statistics are computed per segment, never from the pooled dataset.
- No target-level aggregate features (e.g. star-level median) may be computed across splits.

---

## 5. Baseline model

Purpose: a reference point, not a competitor to be defeated at any cost.

### 5.1 Features (proposed)

Computed from the same window and normalisation as the CNN. **Final model features must be
explicitly selected from validated light-curve-derived data.** Arbitrary remaining KOI catalogue
columns are **not** automatically valid CNN inputs and must not be passed as model features without
explicit scientific justification, leakage review, and specification update.

| Feature | Definition |
|---|---|
| `depth_est` | `1 − min(smoothed_window)` (robust to single outliers) |
| `snr_est` | `depth_est / std(out-of-transit)` |
| `n_in_transit` | Samples inside the predicted transit duration |
| `scatter` | MAD of the out-of-transit samples |
| `skew` | Skewness of the window |
| `duration_ratio` | `duration / window_width` |

Feature definitions must be frozen before evaluation and recorded in the experiment.

### 5.2 Models

- Logistic Regression (scaled features) — interpretable linear reference.
- Random Forest — non-linear reference, robust to feature scaling.

Both use class weights from the training split.

### 5.3 Protocol

Train on train, tune on validation, evaluate once on test with the same metrics as the CNN.

---

## 6. 1D CNN

### 6.1 Architecture (proposed)

| Stage | Configuration |
|---|---|
| Input | `(N, 1)` |
| Conv block 1 | Conv1D(16, k=5) → BatchNorm → ReLU → MaxPool(2) |
| Conv block 2 | Conv1D(32, k=5) → BatchNorm → ReLU → MaxPool(2) |
| Conv block 3 | Conv1D(64, k=3) → BatchNorm → ReLU → GlobalAveragePooling |
| Head | Dense(32) → Dropout(0.3) → Dense(1, sigmoid) |

Rationale: local convolutional filters capture ingress/egress shape and transit depth; pooling
gives tolerance to small timing shifts; global average pooling avoids a large dense layer and
keeps the parameter count low for a modest dataset.

This is a reasonable starting point, not an optimum. Filter counts, kernel sizes, depth and
dropout are hyperparameters.

### 6.2 Training (proposed)

| Parameter | Default |
|---|---|
| Optimizer | Adam, lr 1e-3 |
| Loss | Binary cross-entropy |
| Batch size | 64 (32 on CPU) |
| Epochs | ≤ 50 |
| Early stopping | `val_loss`, patience 8, restore best |
| LR reduction | factor 0.5, patience 4 |
| Class weights | balanced, from train split |
| Seed | 42 |

### 6.3 Model selection

- Selection metric: validation loss (primary), with validation PR-AUC reported alongside.
- Accuracy alone is not a selection metric under class imbalance.
- The selected checkpoint is the one with the best validation loss; the test set is untouched
  until selection is final.

### 6.4 Class imbalance

- Measure the distribution first.
- Default: class weights on the training split.
- Resampling experiments are training-only and must be reported as such.
- If the minority class has < 100 segments, report the dataset as insufficient for stable
  estimates.

---

## 7. Evaluation

### 7.1 Metrics (test split)

Accuracy, precision, recall, F1, confusion matrix, ROC-AUC, PR-AUC.

PR-AUC is emphasised when the positive class is rare; ROC-AUC alone can look optimistic.

### 7.2 Thresholds

- Report at 0.5 (transparent default).
- Report at a validation-selected threshold (e.g. max F1).
- Never choose a threshold on test.
- Report the threshold sensitivity curve as a diagnostic, not as a menu of best results.

### 7.3 Uncertainty

- Bootstrap at the **target** level: resample KEPIDs with replacement, recompute metrics,
  1000 resamples, fixed seed.
- Report 95% percentile intervals.
- If a resample contains only one class, the affected metric is skipped for that resample and
  the skip count is reported.

### 7.4 Breakdowns

- Per class.
- Per quarter (only where each group has ≥ 30 segments).
- Per number of available transit events (binned).
- Per signal-to-noise proxy (binned).

### 7.5 Error analysis

Inspect at least 10 false positives and 10 false negatives (or all if fewer). For each: KEPID,
KOI name, score, quarter, coverage, number of events. Classify plausible causes (low SNR,
contamination, ephemeris mismatch, stellar variability) without asserting physical conclusions.

### 7.6 What must not be claimed

- "The model detects exoplanets."
- "Accuracy X% proves the method works."
- "The score is the probability of a planet."
- Any metric not traceable to `metrics.json` and a model version.

---

## 8. Explainability

Initial: show the input curve, mark the transit window from the ephemeris, show score, class,
threshold and model version.

Future: Integrated Gradients, gradient saliency, occlusion. Any saliency map is a model
interpretation, not physical evidence, and must be labelled as such.

---

## 9. Reproducibility

Recorded per run: resolved config (YAML) + SHA-256, seed, dataset manifest ID, split manifest
SHA-256, label map, environment (`pip freeze`, Python, OS, git commit), training history,
metrics, ROC/PR data, confusion matrix, figures.

Determinism notes:

- CPU inference is expected to be deterministic; this is tested by round-trip comparison.
- GPU training may be nondeterministic even with seeds; this is documented, not hidden.
- A rerun on a different TensorFlow version is a different experiment and must be labelled as
  such.

---

## 10. Threats to validity

| Threat | Direction | Mitigation / disclosure |
|---|---|---|
| Label noise (catalogue revisions) | Unknown | Pin snapshot; report label version; discuss |
| CANDIDATE positives are unconfirmed | Optimistic for "planet" claims | Never claim planet detection; secondary CONFIRMED analysis |
| Catalogue ephemeris reuse | Optimistic | D-003 disclosure + sensitivity check |
| Selection bias (KOIs are already vetted) | Optimistic vs. arbitrary stars | State that the model screens KOI-like signals, not all stars |
| Class imbalance | Distorts accuracy | PR-AUC, class weights, CIs |
| Single mission / single cadence | Limited generalisation | Out of scope for v1 |
| Small dataset | Wide CIs | Bootstrap CIs; report n |
| Multi-quarter heterogeneity | Uneven per-quarter performance | Per-quarter breakdown |
| Threshold cherry-picking | Inflated F1 | Fixed 0.5 + validation-selected threshold reported together |

---

## 11. Decision log

| ID | Decision | Status | Evidence |
|---|---|---|---|
| D-001 | Use `koi_pdisposition` as label source; CANDIDATE/FP mapping; koi_disposition must not override; koi_score excluded from features; split by KEPID | **Approved 2026-11-27** | Day 2 audit + `reports/experiments/D001_DECISION_RECORD.md` |
| D-002 (original) | Reject inference requests without ephemeris; BLS deferred | **Superseded 2026-11-27** | User direction reset; see `reports/experiments/INDEPENDENT_DISCOVERY_ARCHITECTURE_RESET_2026-11-27.md` |
| D-002 (revised) | Independent full-LC blind periodic transit search (BLS initial) -> estimated ephemerides -> CNN candidate classification; no catalogue ephemeris in search | **Approved (policy)** | Implementation partial; numerical thresholds UNVALIDATED |
| D-003 (original) | Accept catalogue-ephemeris reuse with disclosure | **Superseded/reassessed 2026-11-27** | Leakage risk moves to matching/evaluation |
| D-003 (revised) | Catalogue ephemeris prohibited in discovery/search; only controlled post-hoc matching/evaluation | **Approved (policy)** | Implementation partial; numerical tolerances UNVALIDATED |
| D-011 | Candidate-to-KOI matching tolerances/alias handling | **Approved (policy)** | Numerical tolerances/score weights UNVALIDATED; experiment selection required |
| D-012 | BLS search configuration/grid | **Approved (policy)** | Numerical grid/thresholds UNVALIDATED; 2026-11-28 config validation added; incompatible default duration_max_hours adjusted as PROPOSED UNVALIDATED numerical fix for review |
| D-013 | 6 Dec MVP scope (targets/quarters/compute) | **Approved (policy)** | Current local dataset insufficient for meaningful CNN training |
| D-004 | Phase-folded, transit-centred, fixed-length flux sequence as primary MVP representation | **Approved (policy)** | Parameter choices UNVALIDATED; dataset builder implemented |
| D-005 | Evaluate 128/256/512 bins; choose by measured resolution/occupancy/coverage | **Approved (policy)** | No bin count scientifically validated |
| D-006 | CANDIDATE vs FALSE POSITIVE (via koi_pdisposition per D-001) | Approved baseline | Spec §5.3; D-001 |
| D-007 | No detrending in v1 | Approved baseline | Spec §5.4 |
| D-008 | Process quarters/uninterrupted segments independently; preserve timestamps/gaps; no long-gap/quarter-boundary interpolation | **Approved (policy)** | Implementation present |
| D-009 | Single-container deployment | Proposed | — |
| D-010 | No upload retention | Proposed | — |

When a decision moves to `Validated` or `Rejected`, record the experiment ID and the artefact
path here.

---

## 12. Change log

| Date | Change |
|---|---|
| 2026-11-27 | Initial methodology drafted from the approved specification; nothing experimentally validated |
