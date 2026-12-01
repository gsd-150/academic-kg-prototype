# Deterministic Boundary Checker & Guarded Refinement (`kg_boundary_refinement`)

Post-audit controlled extension over the archived `Academic KG v2` `E1` responses (`40` software-engineering abstracts, `204` reference entities).

## Motivation

In the frozen `E3` baseline, `97.21%` of raw candidates matched verbatim spans in the abstract, yet only `59.07%` of deduplicated retained candidates had semantic support (`60.96%` micro-F1). Most remaining false positives fall into recurring structural boundary violations: merged parenthetical abbreviations, coordinated multi-entity spans, numeric-only metrics, generic suffix wrappers, or vague quality dimensions.

## Method

1. **Deterministic Checker (`checker.py`)**: pure standard-library Python implementing four rule groups validated on the 30-abstract dev split (`74/74` unit tests in `test_checker.py`):
   - `C1`: adjacent-span verbatim evidence check (Variant B, single sentence or two adjacent sentences, plus word-boundary mention check).
   - `C2`: surface-span hard violations (`M4_NUMERIC_ONLY`, `S3_PAREN_MERGE`, `S1_COORD_MERGE`).
   - `C3`: generic suffix and metric/dataset boundaries (`M1_METRIC_GENERIC_SUFFIX`, `M1_METRIC_MODIFIER`, `D3_DATASET_GENERIC_SUFFIX`, `D3_DATASET_QUANTITY_SAMPLE`, plus soft warning `R9_GENERIC_SUFFIX`).
   - `C4`: generic roles, vague evaluation dimensions, and generic task names (`R1_GENERIC_ROLE`, `M2_VAGUE_DIMENSION`, `R5_GENERIC_TASK`).
2. **Guarded Refinement (`run_refinement.py`)**:
   - `P0_det`: drops candidates triggering any hard violation while keeping `R9` soft warnings.
   - `P1_refine`: sends only flagged candidates and their triggered rule codes (never gold labels) back to `deepseek-v4-flash` (`temperature=0`) for one `KEEP / TRIM / SPLIT / DROP` pass.
   - **No-Regression Guard**: unflagged candidates are locked unchanged; every edited candidate must pass `C1` verbatim alignment and hard checks before admission.

## Archived Test Results (`results/test_summary_matrix.json`)

| Configuration | Precision | Recall | Micro-F1 | Semantic Support (reviewed) |
|---|---:|---:|---:|---:|
| `E3_frozen` | `62.69%` | `59.31%` | `60.96%` | `59.07%` (`114 / 193`) |
| `E3_varB` | `62.81%` | `61.27%` | `62.03%` | `59.30%` (`118 / 199`) |
| `P0_det` | `76.92%` | `58.82%` | `66.67%` | `74.36%` (`116 / 156`) |
| `P1_refine` | `72.41%` | `72.06%` | `72.24%` | `71.92%` (`146 / 203`) |

- `P0_det - E3_varB`: `+4.63 pp` micro-F1 (95% paired bootstrap CI `[+1.57, +7.29]`).
- `P1_refine - P0_det`: `+5.57 pp` micro-F1 (95% paired bootstrap CI `[-0.22, +12.44]`); the deterministic recheck rejected 16 invalid refinements, and retained edits recovered 28 true entities relative to `E3_varB`.
- Dev-split check prior to running on test: `DEV E3_varB 46.91% -> DEV P0_det 52.09%` (`+5.18 pp`, `results/dev_summary_matrix.json`).

## Running Checker Tests

```powershell
pytest experiments/kg_boundary_refinement/test_checker.py -v
```

Full replay of `run_refinement.py` and `evaluate_refinement.py` requires archived raw `E1` model ledgers in the git-ignored `results/kg_v2/` directory.
