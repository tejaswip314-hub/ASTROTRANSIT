# ASTROTRANSIT — Independent Transit Discovery Architecture Reset

- **Date:** 2026-11-27
- **Status:** Planning/proposal document (documentation only; no implementation in this task)
- **Deadline:** 2026-12-06 (fixed; 9 calendar days remaining)
- **Authoritative constraint:** Do not reduce scientific standards to meet the deadline. If scope cannot be completed with integrity, report it explicitly.

## 1. Executive summary

The project direction is explicitly changed by the human project owner:

> Full Kepler light curve → preprocessing → independent periodic transit search (evaluate BLS as the initial method) → candidate extraction and estimated ephemerides → 1D CNN candidate classification → discovery results.

This replaces the earlier ephemeris-centred, catalogue-window classification framing. ASTROTRANSIT is now an **independent transit-candidate discovery and classification** platform. It must **not** claim confirmed exoplanet discovery. Outputs are **transit candidates** and **candidate classifications**.

## 2. Preserved invariants (non-negotiable)

| Invariant | Status | Evidence / source |
|---|---|---|
| D-001 label semantics | **Preserved exactly** | `config/label_mapping.yaml`, `src/astrotransit/data/label_mapping.py`, `reports/experiments/D001_DECISION_RECORD.md` |
| `koi_pdisposition` primary supervised label source | Preserved | D-001 |
| `CANDIDATE` → `candidate_like` (1) | Preserved | D-001 |
| `FALSE POSITIVE` → `false_positive_like` (0) | Preserved | D-001 |
| `NOT DISPOSITIONED` excluded from supervised training | Preserved | D-001 |
| Unknown/missing disposition fail closed | Preserved | D-001 |
| `koi_disposition` must not independently determine training labels | Preserved | D-001 |
| `koi_score` not a model feature | Preserved | D-001, `get_model_feature_columns()` mandatory exclusions |
| Splits grouped by `KEPID` | Preserved | D-001 / AGENTS |
| No fabricated data/labels/metrics/results | Preserved | AGENTS §3 |
| Day 1/Day 2 evidence and provenance | Preserved | `data/manifests/*`, `reports/experiments/day1_*`, `reports/experiments/day2_*`, `reports/experiments/D001_DECISION_RECORD.md` |

## 3. Task A — D-002 supersession

### Current register state (before this reset)

The decision registers recorded D-002 as **Proposed/Open**, not formally approved:

- `TECHNICAL_SPEC.md` §18 D-002: "Inference without ephemeris | Reject with `UNSUPPORTED_EPHEMERIS`; BLS deferred | Proposed"
- `ML_METHODOLOGY.md` §11 D-002: "Reject inference requests without ephemeris | Proposed | —"
- `TASK_TRACKER.md` blockers: D-002 Open
- `README.md`: D-002 Open

The earlier proposed D-002 policy is **incompatible** with the new explicit project direction. It is hereby marked **Superseded (by user direction, 2026-11-27)**. Its historical text is preserved in the decision registers as superseded history; it must not be silently deleted.

### Supersession record

| Field | Value |
|---|---|
| Decision | D-002 (original) |
| Original proposed default | Reject inference requests without ephemeris; `UNSUPPORTED_EPHEMERIS`; BLS deferred |
| Original status | Proposed/Open in registers |
| New status | **Superseded on 2026-11-27** by explicit human project-owner direction |
| Reason | Project goal changed to independent periodic transit discovery from full Kepler light curves; BLS is now in scope as initial search method |
| History preserved | Yes — original text retained in registers and this document |

## 4. Task B — Revised D-002 proposal (independent discovery)

> **Status: PROPOSED — requires explicit human review/approval. Not silently approved.**

### Proposed D-002 (Revised): Independent periodic transit discovery

| Field | Proposed value |
|---|---|
| ID | D-002 (revised) |
| Title | Independent discovery from full light curves using periodic transit search |
| Status | **Proposed — pending explicit approval** |
| Supersedes | D-002 original proposal (reject without ephemeris / BLS deferred) |

### Proposed policy

1. **Full-light-curve input:** The discovery stage operates on preprocessed full Kepler long-cadence light curves (or documented per-target/per-quarter coverage), not on catalogue-ephemeris-centred windows.
2. **BLS in scope:** Box Least Squares (BLS) is evaluated as the **initial** periodic transit-search algorithm. Alternative/additional search methods may be evaluated later only by explicit decision.
3. **No catalogue ephemeris in search:** The discovery/search stage must **not** receive `koi_period`, `koi_time0bk`, `koi_duration`, or any other catalogue-derived ephemeris/search-hint values as inputs. This includes KOI-derived transit windows, folded-phase centres, or period priors.
4. **Estimated ephemeris outputs:** BLS/search outputs are **estimated** period, epoch/T0, duration, depth/proxy, power/detection statistics, and search metadata. These are candidate estimates, not ground truth.
5. **BLS not proof:** BLS output alone is **not** proof of a planet, not a confirmation, and not a calibrated astrophysical probability. It is a candidate detection signal.
6. **CNN role:** The 1D CNN classifies extracted candidate signals/windows produced from search-estimated ephemerides. The CNN does **not** claim to independently search periods over the full period grid.
7. **Catalogue ephemerides restricted:** Catalogue ephemerides may be used only in a **separately controlled ground-truth matching/evaluation process** after discovery outputs are produced. They must not guide, tune, or constrain the discovery search on the evaluated targets.
8. **Terminology:** Use "transit candidate", "candidate signal", "candidate classification", "estimated ephemeris". Do not use "confirmed exoplanet discovery".
9. **Auditability:** Every discovery run records search configuration, period/duration grid, detrending/filtering choices, target/quarter coverage, BLS peaks, rejection reasons, and matching criteria.

### Risks/implications requiring explicit review

- Computational cost of full-light-curve BLS over many targets/quarters.
- Period-grid and duration-grid choices materially affect recall and false positives.
- Detrending/filtering can suppress or distort transits (D-007 interaction).
- Multi-quarter handling (D-008) becomes critical for independent search.
- Catalogue incompleteness means unmatched detections are not automatically false positives; missed catalogue KOIs are not automatically model failures without careful analysis.
- Matching recovered candidates to KOIs requires a separate, explicit tolerance policy (new decision needed).

## 5. Task C — D-003 reassessment

### Current D-003 state

D-003 was proposed as: "Catalogue ephemeris used to centre windows (potential optimistic bias) — Accept, document, add sensitivity check."

### Reassessment under independent discovery

D-003 as originally framed is **partially obsolete** because the discovery stage no longer centres windows on catalogue ephemerides. However, the underlying leakage/bias risk does **not disappear**; it moves.

| Area | Old risk (ephemeris-centred) | New risk (independent discovery) | Status |
|---|---|---|---|
| Discovery/search stage | N/A if BLS deferred | Catalogue ephemeris must not be used as search input/prior | **Must be prohibited by D-002 revised** |
| Candidate window extraction | Windows centred on catalogue ephemeris | Windows centred on BLS-estimated ephemeris — acceptable if estimate comes from blind search | Acceptable if audited |
| Supervised label assignment | KOI labels joined by KEPID/KOI | Same; D-001 preserved | Preserved |
| Ground-truth matching/evaluation | Compare to catalogue-centred expectations | Matching BLS-recovered candidates to catalogue KOIs uses catalogue ephemerides for evaluation only | **Needs explicit matching policy** |
| Training-set construction | Could overfit catalogue windows | May bias toward KOI-like recoverable signals; catalogue incompleteness/false negatives remain | **Open risk** |
| Reported metrics | Optimistic bias from centred windows | Optimistic bias possible if evaluation uses only easy/recovered KOIs or leaks matching tolerance tuning | **Open risk** |

### D-003 revised recommendation (PROPOSED, not approved)

D-003 should be rewritten as: **"Catalogue ephemeris use is prohibited in discovery/search; permitted only in a separately controlled, post-hoc ground-truth matching and evaluation protocol with documented tolerances and leakage controls."**

This is **not approved**. It requires explicit human review because matching tolerances, holdout usage, and evaluation design affect scientific meaning.

## 6. Task D — Revised end-to-end architecture

### 6.1 High-level pipeline

```text
NASA Kepler long-cadence FITS (MAST)
        │
        ▼
[1. Ingestion & provenance]
    - download/manifest/checksum
    - raw immutable storage
        │
        ▼
[2. Light-curve preprocessing]
    - read TIME/PDCSAP_FLUX/PDCSAP_FLUX_ERR/SAP_QUALITY
    - quality masking (policy-reviewed)
    - NaN/Inf handling
    - normalization/detrending (policy-reviewed, D-007 interaction)
    - per-quarter handling (D-008)
        │
        ▼
[3. Independent periodic transit search (BLS initial)]
    - INPUTS: preprocessed light curve only
    - FORBIDDEN INPUTS: koi_period, koi_time0bk, koi_duration, catalogue ephemeris
    - OUTPUTS: estimated period, t0/epoch, duration, depth, power, odd-even/depth stats
    - multi-peak/top-N candidate extraction
        │
        ▼
[4. Candidate extraction & vetting features]
    - fold/window around BLS-estimated ephemeris
    - build fixed-length candidate tensors
    - compute non-leaky diagnostics (SNR, depth, odd-even, duration consistency, etc.)
    - record provenance: search config + estimated ephemeris
        │
        ▼
[5. 1D CNN candidate classification]
    - classifies candidate signals only
    - no period search inside CNN
    - labels for supervised training from D-001 policy
    - KEPID-grouped splits
        │
        ▼
[6. Candidate matching & evaluation (separate controlled stage)]
    - compare recovered candidates to KOI catalogue for evaluation ONLY
    - explicit matching tolerances (period/epoch/duration)
    - report recovery, false alarms, unmatched candidates, misses
    - catalogue incompleteness caveats
        │
        ▼
[7. Reporting / API / UI]
    - transit candidate + classification terminology
    - no "confirmed planet discovery" claims
    - show estimated ephemeris, detection stats, model class, caveats
```

### 6.2 Stage contracts (proposed)

| Stage | Input | Output | Forbidden | Gate |
|---|---|---|---|---|
| Ingestion | MAST/KOI endpoints | Raw files, manifests, checksums | Overwriting raw | Checksums + provenance |
| Preprocessing | Raw FITS | Cleaned/normalized arrays, QC report | Interpolating gaps as truth; silent drops | Deterministic tests |
| BLS search | Preprocessed LC only | Ranked candidate estimates | Catalogue ephemeris/KOI params | Blind-search audit |
| Candidate extraction | LC + BLS estimates | Fixed tensors, candidate table | Using catalogue ephemeris for centering | Shape/provenance tests |
| CNN classification | Candidate tensors | candidate_like / false_positive_like + score | Period search; koi_score feature | Leakage/split/model tests |
| Matching/evaluation | Blind candidates + KOI table | Recovery/precision/FP/miss report | Using matching to tune search on test | Separate evaluation protocol |
| Reporting | Verified artefacts | UI/API/report | Fabricated metrics/claims | Artefact traceability |

### 6.3 Data, algorithmic, evaluation, and integration gates

#### Data gates
- **DG-1 Raw provenance:** Every FITS/KOI source has manifest, checksum, retrieval timestamp, source URI. (Partially satisfied from Day 1/2.)
- **DG-2 Label integrity:** D-001 mapping applied deterministically; unknown/missing fail closed; exclusion report produced.
- **DG-3 KEPID integrity:** No KEPID overlap across train/val/test; multiple KOIs per KEPID handled explicitly.
- **DG-4 Blind-search isolation:** Search inputs audited to contain no catalogue ephemeris fields.
- **DG-5 Catalogue caveat:** Incompleteness/false-negative/label-noise caveats attached to evaluation outputs.

#### Algorithmic gates
- **AG-1 BLS config locked:** Period grid, duration grid, objective, peak selection, detrending, per-quarter strategy documented and versioned.
- **AG-2 Reproducibility:** Same input + config => same candidate list (within deterministic tolerance).
- **AG-3 Candidate provenance:** Each candidate carries target, quarter coverage, BLS parameters, estimated ephemeris, detection stats.
- **AG-4 CNN boundary:** CNN receives candidate tensor/features only; no period-search responsibility.
- **AG-5 No-leakage features:** `get_model_feature_columns`/tensor schema excludes prohibited columns; no derived target leakage.

#### Evaluation gates
- **EG-1 Matching policy approved:** Period/epoch/duration tolerances and alias handling defined before test evaluation.
- **EG-2 Blind evaluation:** Test-set matching performed once with locked protocol.
- **EG-3 Metrics scoped:** Report recovery/precision/recall/F1/AUROC as appropriate, with denominators and caveats; no "confirmed planet" claims.
- **EG-4 Catalogue incompleteness analysis:** Unmatched candidates classified as unknown/unverified, not auto-false-positive.
- **EG-5 Error analysis:** False positives, missed KOIs, period aliases, harmonic confusions, multi-KOI targets analyzed.

#### Integration gates
- **IG-1 API contract:** Endpoints expose candidate estimates, classification, caveats, provenance; no forbidden claims.
- **IG-2 UI honesty:** No placeholder metrics; empty states explicit.
- **IG-3 Artefact traceability:** Displayed values trace to stored artefacts.
- **IG-4 End-to-end smoke:** Small verified fixture/sample runs through search → extract → classify → report.

## 7. Task E — Realistic critical-path schedule (through 2026-12-06)

**Today:** 2026-11-27. **Deadline:** 2026-12-06. **Remaining:** 9 days. This is extremely aggressive for full independent discovery. The plan below is critical-path and integrity-first.

| Date | Workstream | Planned deliverables | Exit criteria | Risk |
|---|---|---|---|---|
| 2026-11-27 (today) | Planning/reset | Reset doc, D-002 proposal, D-003 reassessment, register updates | Docs cross-consistent; decisions not silently approved | High — scope large |
| 2026-11-28 | Decision review + data scope lock | Human review of D-002/D-003/matching policy; define manageable target subset; lock BLS config draft | Approved/revised decision records; sample target list | **Critical** — blocked on review |
| 2026-11-29 | Preprocessing + BLS prototype | Deterministic preprocessing; BLS on small verified subset; candidate table schema | BLS runs on sample; outputs audited; no ephemeris inputs | High — compute/time |
| 2026-11-30 | Candidate extraction + matching protocol | Folded candidate windows from BLS estimates; matching policy implementation on val subset only | Candidate tensors built; matching report draft; no test tuning | High — alias/matching complexity |
| 2026-12-01 | Dataset assembly | KEPID-grouped train/val/test for candidate classification; D-001 labels; leakage audit | Split manifest; disjointness tests pass | High — multi-KOI/KEPID complexity |
| 2026-12-02 | Baseline + CNN training | Simple baseline + 1D CNN on extracted candidates; validation-only tuning | Training artefacts, metrics, model card draft | **Critical** — training instability/time |
| 2026-12-03 | Evaluation + error analysis | Locked test evaluation; recovery/FP/miss analysis; catalogue caveats | Evaluation report with denominators/caveats | High — inconclusive results possible |
| 2026-12-04 | Backend/API | Inference API for candidate classification/search outputs; artefact loading | API tests pass; no fabricated outputs | Medium |
| 2026-12-05 | Frontend/integration | UI for candidate results, estimated ephemeris, caveats; end-to-end smoke | Smoke path works; honest empty states | Medium |
| 2026-12-06 | Hardening/delivery | Final verification, report, known limitations, demo packaging | All claims evidence-backed; limitations explicit | **Critical** — residual defects |

### Schedule reality check

Completing a scientifically defensible independent discovery pipeline in 9 days is **high-risk**. The minimum credible MVP under this direction is likely:

- A small, verified Kepler subset (not all KOIs/quarters initially).
- BLS-based blind search with locked config.
- Candidate extraction from BLS estimates.
- A baseline classifier and/or small 1D CNN.
- A carefully caveated evaluation report.
- Clear separation between blind discovery and catalogue-based matching/evaluation.

If time runs out, the project must report partial completion honestly rather than fabricating results or silently narrowing claims.

## 8. Task F — Reuse / revise / remove audit

### Reuse as-is (with care)

| Asset | Reuse | Notes |
|---|---|---|
| `data/raw/koi/*`, KOI manifest | Reuse | Ground-truth catalogue for label mapping and post-hoc evaluation only; do not feed ephemeris into search |
| `data/raw/mast/*`, FITS manifest | Reuse | Raw observation evidence; expand coverage later through approved acquisition |
| `src/astrotransit/data/fits_reader.py` | Reuse/extend | Good raw reader foundation; extend for preprocessing pipeline, not discovery logic |
| `src/astrotransit/data/koi_catalogue.py` | Reuse/extend | Catalogue loading/validation; keep ephemeris columns isolated from search inputs |
| `src/astrotransit/data/label_mapping.py` | **Reuse as-is** | D-001 preserved exactly |
| `config/label_mapping.yaml` | **Reuse as-is** | D-001 policy |
| `tests/test_data/test_label_mapping.py` | **Reuse as-is** | D-001 tests |
| `reports/experiments/D001_DECISION_RECORD.md` | **Preserve** | Historical decision record |
| Day 1/2 reports, manifests, plots, audit scripts | **Preserve** | Evidence/provenance |
| `astrotransit.paths`, `astrotransit.config` | Reuse | Infrastructure |
| Quality-bit documentation in `DATA_DICTIONARY.md` | Reuse | Needs BLS/preprocessing policy review before application |

### Revise

| Asset | Revision needed |
|---|---|
| `TECHNICAL_SPEC.md` | Mission, architecture, D-002/D-003, inference/search contracts, FR/NFRs, API errors (`UNSUPPORTED_EPHEMERIS` obsolete in new framing), risk register, final definition |
| `ML_METHODOLOGY.md` | Pipeline, ephemeris section, leakage discussion, evaluation protocol, decision log |
| `README.md` | Status, direction, BLS status, decision table, known limitations |
| `TASK_TRACKER.md` | Day 2+ plan, D-002/D-003 status, gates, critical path |
| `DATA_DICTIONARY.md` | Add BLS candidate fields/estimated ephemeris schema; clarify catalogue ephemeris evaluation-only; keep D-001 mapping |
| `AGENTS.md` | Mission/scope text may need careful revision to include independent discovery while preserving candidate-classification integrity |
| `config/data.yaml` | Future: search/BLS config sections; ephemeris handling removed from discovery inputs |
| API design | Replace `UNSUPPORTED_EPHEMERIS` discovery-blocking behavior with blind search flow; define candidate result schema |
| Frontend design | Show estimated ephemeris, search stats, candidate classification, caveats |

### Remove / de-scope assumptions

| Assumption | Action |
|---|---|
| "Reject inference requests without ephemeris" as default behavior | Supersede with D-002 revised proposal |
| Transit windows centred on catalogue ephemeris in discovery stage | Remove from discovery; allow only post-hoc evaluation matching |
| BLS deferred/out of scope for MVP | Move BLS in-scope as initial search method (subject to D-002 approval) |
| `UNSUPPORTED_EPHEMERIS` as core discovery contract | Replace with search/failure states (`NO_CANDIDATES_FOUND`, `SEARCH_FAILED`, `INSUFFICIENT_COVERAGE`, etc.) as proposed |
| "Detection and classification..." wording implying only classification | Revise to independent discovery + candidate classification, without planet-confirmation claims |

## 9. New decisions required (open)

| ID | Decision needed | Why | Status |
|---|---|---|---|
| D-002 (revised) | Independent discovery policy as above | Direction reset | **Proposed** |
| D-003 (revised) | Catalogue ephemeris allowed only in controlled post-hoc matching/evaluation | Leakage control | **Proposed** |
| D-011 | Candidate-to-KOI matching tolerances and alias handling | Needed for evaluation integrity | **Approved (2026-11-28)** ? originally proposed 2026-11-27; numerical tolerances/score weights unvalidated, experiment selection required |
| D-012 (proposed) | BLS search grid/configuration (period min/max, durations, detrending, top-N peaks) | Materially affects results | **Proposed/New** |
| D-013 (proposed) | Target/quarter scope for 6 Dec MVP | Feasibility | **Proposed/New** |
| D-004 | Segment strategy — now interacts with BLS-estimated windows | Needs re-evaluation | Open |
| D-005 | Sequence length N | Re-evaluate after candidate extraction design | Open |
| D-007 | Detrending | Critical for BLS; "none in v1" likely insufficient | **Open — high priority** |
| D-008 | Multi-quarter handling | Critical for independent search | **Open — high priority** |

## 10. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| 9-day schedule for major scope change | Incomplete/fragile MVP | Ruthless scope control; verified small subset; honest reporting |
| BLS compute cost on full light curves | Missed deadline | Start with small target subset; cache intermediates; profile early |
| Detrending choice distorts/suppresses transits | Missed detections / false positives | Evaluate simple defensible options; document choice; D-007 review |
| Catalogue incompleteness | Unmatched candidates ambiguous | Never auto-label unmatched as false positive; report as unverified |
| Period alias/harmonic confusion | Incorrect matching/evaluation | Explicit alias-aware matching policy (D-011) |
| Multi-KOI targets | Confusing recovery metrics | Per-target and per-KOI reporting; careful accounting |
| KEPID leakage via shared quarters/segments | Invalid metrics | KEPID-grouped splits; audit before training |
| Label noise / disposition ambiguity | Noisy supervision | Preserve D-001; report caveats |
| Overclaiming discovery | Scientific integrity failure | Mandatory "transit candidate/candidate classification" terminology |

## 11. Recommended next action

1. **Human review required:** Approve/revise D-002 (revised), D-003 (revised), and D-012-D-013. D-011 was approved on 2026-11-28 (numerical tolerances/score weights remain unvalidated and require experiment selection). No implementation should proceed on unresolved scientific choices without explicit review.
2. **Immediate planning implementation after approval:** lock a small verified target subset, define BLS config and matching policy, then prototype blind BLS on a tiny sample with audit logs.
3. **Protect integrity:** keep D-001 untouched; keep raw evidence untouched; treat all discovery metrics as unverified until produced by executed code.