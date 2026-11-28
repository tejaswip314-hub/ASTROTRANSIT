# AGENTS.md — Permanent Operating Rules for ASTROTRANSIT

This file is binding for every AI agent (OpenCode or otherwise) and every human contributor
working in this repository. It is not a task list. `TASK_TRACKER.md` holds the current task
state.

---

## 1. Mission and scope

ASTROTRANSIT is an **independent transit-candidate discovery and classification** platform: it searches NASA Kepler
light curves for periodic transit-like signals (BLS initial method, per D-002 revised proposal), extracts candidates with
estimated ephemerides, and classifies candidate signals as *planetary-candidate-like* or *false-positive-like* using a 1D CNN.
It does not confirm planets or claim confirmed exoplanet discovery.

MVP scope: Kepler long-cadence data, one binary classifier, FastAPI inference, React dashboard.
Out of scope: TESS, multi-class discovery, telescope control, generative discovery, public
discovery registries (see `TECHNICAL_SPEC.md` §16).

---

## 2. Read order before any code change

1. `TECHNICAL_SPEC.md` — requirements and system design.
2. `ML_METHODOLOGY.md` — scientific method and status of each choice.
3. `DATA_DICTIONARY.md` — field-level contracts and what is verified.
4. `TASK_TRACKER.md` — what is actually in progress.
5. The files you are about to touch — read them fully before editing.

If the task conflicts with the specification, stop and raise the conflict. Do not "fix" the
spec silently.

---

## 3. Non-negotiable scientific integrity rules

1. **Never fabricate** astronomical observations, labels, model metrics, plots, predictions or
   catalogue values.
2. **Use genuine data**: NASA Kepler FITS products from MAST and KOI dispositions from the NASA
   Exoplanet Archive. Record source, retrieval timestamp and checksum.
3. **Never claim a result you did not compute.** Every displayed number must trace to an artefact
   file produced by executed code.
4. **Never present a model score as a calibrated probability or a discovery.** Label it as a
   model classification.
5. **No synthetic data in reported results.** Synthetic arrays are allowed only inside tests,
   must be clearly named as fixtures, and must never feed a shipped model, metric or demo.
6. **No placeholder metrics in the UI.** Empty states must say "no verified artefact available".
7. If data or validation is inadequate, say so and extend the schedule. Never trade integrity
   for a deadline.

---

## 4. Data and leakage rules

- Split by **KEPID only**. A star may never appear in more than one split.
- Run and pass the disjointness assertions before training (`tests/test_scientific`).
- The test set is frozen: no hyperparameter tuning, early stopping, threshold selection or
  feature selection on it.
- Threshold selection happens on validation data only.
- Preserve raw observations; never overwrite `data/raw/`.
- Never interpolate across observation gaps or invent cadences.
- Rejections must be counted and reported, never silently dropped.
- One disposition field (`koi_pdisposition`, per approved D-001) per training run, recorded in
  the dataset manifest.
- Do not treat `CONFIRMED` KOIs as training positives unless an approved policy exists.
- Any unavoidable information leakage (e.g. catalogue ephemeris, D-003) must be documented in
  the model metadata and the final report.

---

## 5. Architecture and separation of concerns

Dependency direction (each layer may import only layers to its left):

```
config/util  ←  data  ←  preprocessing  ←  models/evaluation  ←  backend
frontend  →  HTTP only
```

- Ingestion, preprocessing, training, inference and UI are separate concerns and separate
  entry points.
- The backend never trains, downloads data or refreshes catalogues.
- Training-time and inference-time preprocessing must use the same module and the same resolved
  configuration hash.
- No circular imports. No business logic in route handlers.
- New modules must fit the layout in `TECHNICAL_SPEC.md` §11; propose structural changes rather
  than silently inventing a parallel structure.

---

## 6. Coding standards

- Python 3.11, type hints on public functions, docstrings for non-obvious logic.
- `pathlib` and a single project root (`astrotransit.paths`); **no absolute machine paths**,
  no `C:\Users\...`, no `/home/...`.
- Configuration through `config/*.yaml` plus environment variables; no magic constants in
  model or preprocessing code.
- `logging`, not `print`, in library code.
- Deterministic behaviour: seed everything; record the seed.
- Keep functions small and testable; no notebook-only logic that the pipeline depends on.
- Frontend: TypeScript strict mode; no `any` without justification; no hardcoded metric values.

---

## 7. Secrets and repository hygiene

- Never commit tokens, API keys, `.env` files or credentials.
- `.env.example` documents required variables with empty/placeholder values.
- Do not commit large data files or trained models unless explicitly approved; record checksums
  instead.
- Do not initialise a new Git repository if one exists. Do not rewrite history.
- Do not delete or overwrite unfamiliar work without inspecting it first.

---

## 8. Testing and verification

- Write tests for every important behaviour: FITS parsing, filtering, normalisation,
  segmentation, label mapping, split integrity, model I/O, API contracts.
- Run the relevant tests after every implementation task.
- Report the **actual** command and its **actual** output. Never claim an unexecuted test passed.
- If a test fails, fix it or report it as failing. Do not delete a failing test to make the suite
  green.
- A task is not complete because code was generated; it is complete when verification passed.

Minimum verification for backend changes: `pytest -q tests/test_api`.
Minimum verification for preprocessing changes: `pytest -q tests/test_preprocessing tests/test_scientific`.
Minimum verification for model changes: training smoke test on a tiny subset + artefact
completeness check.

---

## 9. Working method

1. Inspect before editing.
2. Do one bounded task at a time.
3. Do not refactor unrelated working code.
4. Prefer small, reviewable diffs.
5. When a decision changes scientific meaning, record it in `TECHNICAL_SPEC.md` §18 and
   `ML_METHODOLOGY.md` before implementing it.
6. Update `TASK_TRACKER.md` after each completed task with real status and evidence.
7. Never mark partially verified work as complete.

---

## 10. Definition of Done

A task is Done only when all of the following hold:

- [ ] Behaviour matches the relevant requirement ID(s).
- [ ] Code follows the layer and coding rules above.
- [ ] Tests were added or updated where behaviour is testable.
- [ ] The relevant tests were executed and passed (output captured).
- [ ] No secrets, absolute paths or fabricated data were introduced.
- [ ] Documentation affected by the change was updated.
- [ ] `TASK_TRACKER.md` reflects the real status and links the evidence.
- [ ] Known limitations are written down.

---

## 11. Completion report template

Every task ends with:

```
### Completion Report — <task id and title>

Files created:
Files modified:
Implementation details:
Commands executed:
Tests executed:
Test results (verbatim):
Known limitations:
Remaining work:
```

---

## 12. Scientific decision log

Decisions that alter meaning live in `TECHNICAL_SPEC.md` §18 (D-001 … D-010) and must be
mirrored in `ML_METHODOLOGY.md` §11 (Decision log). Proposed defaults are not approvals. Do not
silently promote a proposal to a validated method.
