# Checking entity names extracted from abstracts

A quoted phrase can appear exactly as written in an abstract and still make a poor graph entry. For example, the model can join two names into one or label a number as a metric. This follow-up revisits the archived type-guided responses (`E1`) from 40 software engineering abstracts with 204 reference entities.

In the original `E3` evaluation, 209 of 215 raw candidates matched text in the abstract (97.21%). After filtering and deduplication, reviewers found that the text supported both the assigned type and the selected phrase for 114 of 193 retained candidates (59.07%). The two percentages count different sets of candidates.

The follow-up tests whether a checker can flag these errors and whether giving the model one chance to edit a flagged name recovers valid entities. The rules were developed after the audit, and the follow-up uses the same test abstracts.

## Method

`checker.py` uses the Python standard library. Its four groups of rules were checked on the 30 development abstracts, and all 74 unit tests in `test_checker.py` passed.

- `C1`: adjacent-span verbatim evidence check (Variant B, single sentence or two adjacent sentences, plus word-boundary mention check).
- `C2`: surface-span hard violations (`M4_NUMERIC_ONLY`, `S3_PAREN_MERGE`, `S1_COORD_MERGE`).
- `C3`: generic suffix and metric/dataset boundaries (`M1_METRIC_GENERIC_SUFFIX`, `M1_METRIC_MODIFIER`, `D3_DATASET_GENERIC_SUFFIX`, `D3_DATASET_QUANTITY_SAMPLE`, plus soft warning `R9_GENERIC_SUFFIX`).
- `C4`: generic roles, vague evaluation dimensions, and generic task names (`R1_GENERIC_ROLE`, `M2_VAGUE_DIMENSION`, `R5_GENERIC_TASK`).

`P0_det` drops names that break a hard rule. A soft warning (`R9`) alone leaves the name in place. In `P1_refine`, `run_refinement.py` sends the flagged names and rule codes to `deepseek-v4-flash` at `temperature=0`. The model sees no reference labels. It has one turn to keep, trim, split, or drop each name. Unflagged names stay as they are. Every proposed edit must pass the `C1` text check and all the hard rules.

## Archived Test Results (`results/test_summary_matrix.json`)

| Configuration | Precision | Recall | Micro-F1 | Semantic Support (reviewed) |
|---|---:|---:|---:|---:|
| `E3_frozen` | `62.69%` | `59.31%` | `60.96%` | `59.07%` (`114 / 193`) |
| `E3_varB` | `62.81%` | `61.27%` | `62.03%` | `59.30%` (`118 / 199`) |
| `P0_det` | `76.92%` | `58.82%` | `66.67%` | `74.36%` (`116 / 156`) |
| `P1_refine` | `72.41%` | `72.06%` | `72.24%` | `71.92%` (`146 / 203`) |

On the development abstracts, filtering raised micro-F1 from 46.91% to 52.09%, a gain of 5.18 percentage points (`results/dev_summary_matrix.json`). On the test abstracts, the gain over adjacent-span matching was 4.63 points (95% paired bootstrap interval [+1.57, +7.29]).

Giving the model one editing pass raised test micro-F1 by another 5.57 points over filtering alone (95% paired interval [−0.22, +12.44]). The checker rejected 16 edits. Among the accepted edits were 28 reference entities missing from the adjacent-span baseline.

## Running Checker Tests

```powershell
pytest experiments/kg_boundary_refinement/test_checker.py -v
```

Full replay of `run_refinement.py` and `evaluate_refinement.py` requires archived raw `E1` model ledgers in the git-ignored `results/kg_v2/` directory.
