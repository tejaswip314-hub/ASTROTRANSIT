# D-001 Decision Record — Label Source Field

- **Decision ID:** D-001
- **Title:** Label source field and supervised label mapping
- **Status:** Approved
- **Approval date:** 2026-11-27
- **Approved by:** Human project owner (explicit approval in conversation)

## Decision

1. **Primary label source:** `koi_pdisposition` (NASA Exoplanet Archive KOI cumulative table).
2. **Mapping:**
   - `CANDIDATE` → `candidate_like` (positive class, label `1`)
   - `FALSE POSITIVE` → `false_positive_like` (negative class, label `0`)
3. **Excluded from supervised training:** `NOT DISPOSITIONED`.
4. **`koi_disposition` must not independently determine training labels.** In particular, a `CONFIRMED` value in `koi_disposition` must **not** override `koi_pdisposition`.
5. **`koi_score` is excluded from model input features** because it is derived from Robovetter disposition information and may cause target leakage.
6. **Splitting:** all train/validation/test splitting remains grouped by `KEPID`.

## Unknown / Missing Handling

Unknown or missing `koi_pdisposition` values **fail closed** (raise error) by default. They must not be silently mapped, normalized, or inferred from other columns. Any exclusion must be explicit and reported.

## Evidence

- Day 2 KOI disposition audit: `reports/experiments/day2_koi_audit.json`
- Audit summary: `reports/experiments/day2_koi_audit.md`
- Cross-tabulation: `reports/experiments/day2_koi_crosstab.csv`
- Disagreement sample: `reports/experiments/day2_koi_disagreements_sample.csv`

Key audit evidence (snapshot 9564 rows, SHA-256 `45fb460e21f9fdb5932e293d2d6ce6cc69582ce1b14588aed37410893ed4653c`):
- `koi_disposition` vs `koi_pdisposition` disagree in 2,749/9,564 rows (28.74%).
- Disagreement is dominated by `CONFIRMED` (disposition) / `CANDIDATE` (pdisposition): 2,748 rows.
- `koi_pdisposition` contains only `CANDIDATE` (4,717) and `FALSE POSITIVE` (4,847) in this snapshot.

## Implementation

- Machine-readable policy: `config/label_mapping.yaml`
- Mapping code: `src/astrotransit/data/label_mapping.py`
- Tests: `tests/test_data/test_label_mapping.py`
- Raw catalogue values are preserved; mapping is applied as a derived supervised label only.