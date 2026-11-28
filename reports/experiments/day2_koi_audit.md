# Day 2 KOI Disposition Audit

**Scope:** Exploratory audit of the existing downloaded KOI cumulative snapshot.
**No label policy selected. D-001 remains open.**

## Snapshot

- CSV: `data/raw/koi/koi_cumulative_20261127T121456Z.csv`
- SHA-256: `45fb460e21f9fdb5932e293d2d6ce6cc69582ce1b14588aed37410893ed4653c`
- Rows: 9564
- Columns: 13
- Manifest match: True

## Unique counts

- Unique `kepoi_name`: 9564
- Unique `kepid`: 8214
- Targets with multiple KOIs: 938
- Max KOIs per target: 7

## Disposition distributions

### koi_disposition

| Value | Count | Percent |
|---|---:|---:|
| FALSE POSITIVE | 4839 | 50.60% |
| CONFIRMED | 2748 | 28.73% |
| CANDIDATE | 1977 | 20.67% |

### koi_pdisposition

| Value | Count | Percent |
|---|---:|---:|
| FALSE POSITIVE | 4847 | 50.68% |
| CANDIDATE | 4717 | 49.32% |

## Disagreement

- Rows where `koi_disposition != koi_pdisposition`: 2749 (28.74%)

## Cross-tabulation (koi_disposition rows × koi_pdisposition cols)

```text
koi_pdisposition  CANDIDATE  FALSE POSITIVE
koi_disposition
CANDIDATE              1977               0
CONFIRMED              2739               9
FALSE POSITIVE            1            4838
```

## Missingness (relevant columns)

| Column | Missing | Percent |
|---|---:|---:|
| kepoi_name | 0 | 0.00% |
| kepid | 0 | 0.00% |
| koi_disposition | 0 | 0.00% |
| koi_pdisposition | 0 | 0.00% |
| koi_time0bk | 0 | 0.00% |
| koi_period | 0 | 0.00% |
| koi_duration | 0 | 0.00% |
| koi_depth | 363 | 3.80% |
| koi_score | 1510 | 15.79% |

## Duplicates

- Duplicate `kepoi_name` rows: 0 (extra duplicate values: 0)
- Rows in duplicated-`kepid` groups: 2288
- Unique `kepid`: 8214

## Disagreement examples (first 20 by original order)

| kepoi_name | kepid | koi_disposition | koi_pdisposition |
|---|---:|---|---|
| K00752.01 | 10797460 | CONFIRMED | CANDIDATE |
| K00752.02 | 10797460 | CONFIRMED | CANDIDATE |
| K00755.01 | 10854555 | CONFIRMED | CANDIDATE |
| K00756.01 | 10872983 | CONFIRMED | CANDIDATE |
| K00756.02 | 10872983 | CONFIRMED | CANDIDATE |
| K00756.03 | 10872983 | CONFIRMED | CANDIDATE |
| K00757.01 | 10910878 | CONFIRMED | CANDIDATE |
| K00001.01 | 11446443 | CONFIRMED | CANDIDATE |
| K00002.01 | 10666592 | CONFIRMED | CANDIDATE |
| K00010.01 | 6922244 | CONFIRMED | CANDIDATE |
| K00112.02 | 10984090 | CONFIRMED | CANDIDATE |
| K00746.01 | 10526549 | CONFIRMED | CANDIDATE |
| K00747.01 | 10583066 | CONFIRMED | CANDIDATE |
| K00749.01 | 10601284 | CONFIRMED | CANDIDATE |
| K00749.02 | 10601284 | CONFIRMED | CANDIDATE |
| K00749.03 | 10601284 | CONFIRMED | CANDIDATE |
| K00750.01 | 10662202 | CONFIRMED | CANDIDATE |
| K00751.01 | 10682541 | CONFIRMED | CANDIDATE |
| K00769.01 | 11460018 | CONFIRMED | CANDIDATE |
| K00773.01 | 11507101 | CONFIRMED | CANDIDATE |

## Notes

- Raw source values preserved; no label normalization or mapping applied.
- D-001 (label source field) remains open; this audit is evidence only.

*D-001 remains open pending human review.*
