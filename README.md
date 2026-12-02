# Extracting a Knowledge Graph from Paper Abstracts

This project extracts methods, datasets, and evaluation metrics from software engineering abstracts. Each extracted item points back to the sentence it came from, so you can open the graph and check the model’s reading against the paper.

A model can copy a name word for word and still give it the wrong type or include too many words. The experiments measure how often that happens and test two ways to improve the results: give the model clearer type definitions up front, or check its proposed names and let it revise them. The results below report both extraction accuracy and how often the quoted text supports the label.

You can explore the graph in the local web app. The offline demo runs with sample responses and an in-memory store. The same app also supports live model calls and Neo4j.

## Architecture

```text
Abstract JSONL / Semantic Scholar
  -> PaperRecord validation & sentence segmentation
  -> Extractor (rule | unconstrained_llm | ontology_llm | offline mock | kg_v2)
  -> Schema, ontology, verbatim-evidence & boundary checks
  -> Normalization + accepted / rejected audit records
  -> In-memory or Neo4j graph store
  -> FastAPI + React / Cytoscape.js UI
```

See [docs/ontology.md](docs/ontology.md) for entity types, properties, and relation signatures, and [docs/kg_v2_evidence_report.pdf](docs/kg_v2_evidence_report.pdf) for the formatted technical summary.

## Results on software engineering abstracts

### What changes when the prompt defines the entity types?

The test set contains 40 abstracts and 204 reference entities (`data/kg_v2/`). A prediction counts once per paper and must match both the normalized name and its type. All four runs used `deepseek-v4-flash` at `temperature=0` with thinking disabled. The paired bootstrap intervals use 10,000 resamples.

| Configuration | Precision | Recall | Micro-F1 | Verbatim Alignment (raw) | Semantic Support (retained) |
|---|---:|---:|---:|---:|---:|
| `E0` Basic prompt | `43.22%` | `57.84%` | `49.48%` | `96.71%` | `40.66%` |
| `E1` Type guidance | `61.88%` | `61.27%` | `61.58%` | `97.21%` | `58.42%` |
| `E2` Basic + quote check | `41.67%` | `53.92%` | `47.01%` | `96.71%` | `39.02%` |
| `E3` Guidance + quote check | `62.69%` | `59.31%` | `60.96%` | `97.21%` | `59.07%` |

Defining the entity types in the prompt raised micro-F1 from 49.48% (`E0`) to 61.58% (`E1`). Adding the quote check brought it to 60.96% (`E3`). That left `E3` 11.48 percentage points ahead of `E0` (95% paired interval [+4.19, +18.59]).

The audit looked at 303 distinct candidates without showing which configuration produced each one. For `E3`, the quoted text matched the abstract in 209 of 215 raw candidates (97.21%). Among the 193 distinct candidates that survived filtering, the text supported both the label and the selected phrase in 114 cases (59.07%).

### Can a second pass fix the extracted names?

The follow-up reused the archived `E1` responses. A Python checker flagged names with suspect wording or boundaries. The model could keep, trim, split, or drop each flagged name once. The checker then tested every edit before accepting it (`checker.py`, 74 unit tests).

| Configuration | Precision | Recall | Micro-F1 | Semantic Support (reviewed) |
|---|---:|---:|---:|---:|
| `E3_frozen` (single-sentence check) | `62.69%` | `59.31%` | `60.96%` | `59.07%` (`114 / 193`) |
| `E3_varB` (adjacent-span alignment) | `62.81%` | `61.27%` | `62.03%` | `59.30%` (`118 / 199`) |
| `P0_det` (`E3_varB` + deterministic hard rules) | `76.92%` | `58.82%` | `66.67%` | `74.36%` (`116 / 156`) |
| `P1_refine` (checker + guarded 1-round refinement) | `72.41%` | `72.06%` | `72.24%` | `71.92%` (`146 / 203`) |

Filtering alone raised precision by 14.11 percentage points over the adjacent-span baseline (`E3_varB`). Micro-F1 rose by 4.63 points (95% paired interval [+1.57, +7.29]). Letting the model edit flagged names recovered 28 reference entities missing from the adjacent-span baseline. The checker rejected 16 proposed edits.

Compared with filtering alone, editing raised micro-F1 by 5.57 points on these abstracts. The 95% paired interval [−0.22, +12.44] includes zero. The rules were written after the audit and tested on the same 40 papers. The original frozen `E3` score is 60.96%. [Rules and results by entity type](experiments/kg_boundary_refinement/README.md)

## Setup and Verification

Requires Python 3.11+ (tested on Python 3.14) and Node.js 20+ with npm. Docker Compose v2 is optional.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".\backend[dev]"
Set-Location .\frontend
npm install
Set-Location ..
if (-not (Test-Path .\.env)) { Copy-Item .\.env.example .\.env }
```

### Run Tests

```powershell
# Backend unit & research_v2 tests (offline, no live Neo4j or API key needed)
Set-Location .\backend
..\.venv\Scripts\python.exe -m pytest -q
Set-Location ..

# Deterministic boundary checker unit tests (74 tests)
.\.venv\Scripts\python.exe -m pytest experiments/kg_boundary_refinement/test_checker.py -q

# Frontend tests and production build
Set-Location .\frontend
npm test
npm run build
Set-Location ..
```

### Offline Pipeline Quick Start

Run the deterministic offline mock pipeline and evaluate against the bundled fixture:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_pipeline.py --mode mock --input data\sample_abstracts.jsonl --output results\mock.jsonl --limit 3
Set-Location .\backend
..\.venv\Scripts\python.exe ..\scripts\evaluate.py --gold ..\data\gold_sample.jsonl --predictions ..\results\mock.jsonl --method mock --json-out ..\results\mock-evaluation.json --csv-out ..\results\evaluation.csv
Set-Location ..
```

Validate the KG v2 corpus and reference annotations offline:

```powershell
.\.venv\Scripts\python.exe .\scripts\kg_v2.py validate-gold --dataset data\kg_v2\formal_annotation_20261117 --gold data\kg_v2\formal_review_20261121\revised\annotations.test.confirmed.json --split test
```

### Local Web App (In-Memory Backend)

Terminal 1:
```powershell
Set-Location .\backend
$env:GRAPH_BACKEND = "memory"
..\.venv\Scripts\python.exe -m uvicorn academic_kg.api.app:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2:
```powershell
Set-Location .\frontend
$env:VITE_API_BASE_URL = "http://localhost:8000"
npm run dev
```

Or run the full stack with Neo4j via `docker compose up --build` (UI at `http://localhost:5173`, API at `http://localhost:8000`, Neo4j at `http://localhost:7474`).

## Real LLM & Optional Embeddings

Configure `.env` (git-ignored) before invoking live extraction modes (`unconstrained_llm`, `ontology_llm`, or live `kg_v2` runs):

```dotenv
LLM_BASE_URL=https://api.deepseek.com
LLM_API_KEY=replace-with-your-key
LLM_MODEL=deepseek-v4-flash
LLM_RESPONSE_FORMAT=json_object
```

Optional semantic normalization embeddings use separate `EMBEDDING_*` credentials and stay disabled by default. Raw provider responses and run ledgers belong in the git-ignored `results/` directory.

## Legacy 20-Paper Cross-Model Baseline (`data/gold_expanded.jsonl`)

Earlier prototype benchmarks on 20 Semantic Scholar abstracts (16 paired papers where all three extractors completed under `deepseek-v4-pro`, reproduced with `deepseek-v4-flash`):

| Method | Entity F1 (`pro / flash`) | Relation F1 (`pro / flash`) | Schema Valid | Papers Completed |
|---|---:|---:|---:|---:|
| `rule` | `0.158 / 0.158` | `0.260 / 0.260` | `1.00 / 1.00` | `20 / 20` |
| `unconstrained_llm` | `0.000 / 0.000` | `0.000 / 0.000` | `0.38 / 0.68` | `20 / 20` |
| `ontology_llm` | `0.348 / 0.346` | `0.289 / 0.312` | `1.00 / 1.00` | `16 / 20` |

## Limitations

- Extraction operates on abstracts only (no full text, tables, or figures).
- One annotator labeled the 30 development and 40 test abstracts and documented revisions for consistency. The dataset therefore provides no estimate of agreement between annotators.
- Exact matching treats an abbreviation and its full form as different names. It can also mark a reasonable choice of phrase length as an error.
- Testing `P0_det` and `P1_refine` on a fresh set of abstracts would show how well the rules carry over.
