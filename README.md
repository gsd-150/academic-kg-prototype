# Academic Knowledge Graph & Evidence-Grounded Entity Extraction

Research prototype and empirical evaluation suite for turning scientific abstracts into evidence-linked entity and finding graphs.

The repository includes two closely related components:

1. **Evidence-Grounded Extraction & Deterministic Boundary Checking (`backend/src/academic_kg/research_v2/`, `experiments/kg_boundary_refinement/`)**: evaluates prompt guidance, verbatim quote checks, semantic support auditing, and a deterministic boundary checker (`checker.py`) with guarded refinement on software-engineering abstracts.
2. **Full-Stack Knowledge Graph Prototype (`backend/`, `frontend/`, `docker-compose.yml`)**: FastAPI + Neo4j (or in-memory repository) + React/Cytoscape.js interface comparing `rule`, `unconstrained_llm`, and `ontology_llm` extractors, plus a deterministic offline `mock` mode.

> Scope note: this is a research prototype for abstract-level extraction and evidence auditing, not a production knowledge platform or scientific fact-checker.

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

## Empirical Results (Software Engineering Abstracts)

### 1. Frozen 2x2 Ablation & Semantic Evidence Audit (`data/kg_v2/`, 40 Test Abstracts, 204 Reference Entities)

Evaluated with `deepseek-v4-flash` (`temperature=0`, thinking disabled, 10,000 paired bootstrap resamples) on deduplicated exact `(entity_type, normalized_mention)` matching:

| Configuration | Precision | Recall | Micro-F1 | Verbatim Alignment (raw) | Semantic Support (retained) |
|---|---:|---:|---:|---:|---:|
| `E0` Basic prompt | `43.22%` | `57.84%` | `49.48%` | `96.71%` | `40.66%` |
| `E1` Type guidance | `61.88%` | `61.27%` | `61.58%` | `97.21%` | `58.42%` |
| `E2` Basic + quote check | `41.67%` | `53.92%` | `47.01%` | `96.71%` | `39.02%` |
| `E3` Guidance + quote check | `62.69%` | `59.31%` | `60.96%` | `97.21%` | `59.07%` |

- Type guidance accounts for the primary F1 gain (`E3 - E0 = +11.48 pp`, 95% paired bootstrap CI `[+4.19, +18.59]`).
- Verbatim alignment (`97.21%` of raw `E3` candidates) masks substantial semantic error: in a blinded rubric audit of the 303-candidate union across `E0-E3`, only `59.07%` (`114/193`) of deduplicated retained `E3` candidates had semantic support for both assigned type and span boundary.

### 2. Post-Audit Deterministic Boundary Checker & Guarded Refinement (`experiments/kg_boundary_refinement/`)

Applying a pure-Python boundary checker (`checker.py`, 74/74 unit tests) and one round of counterexample-guided refinement (`KEEP / TRIM / SPLIT / DROP`) protected by a no-regression guard and deterministic recheck on the archived `E1` responses:

| Configuration | Precision | Recall | Micro-F1 | Semantic Support (reviewed) |
|---|---:|---:|---:|---:|
| `E3_frozen` (single-sentence check) | `62.69%` | `59.31%` | `60.96%` | `59.07%` (`114 / 193`) |
| `E3_varB` (adjacent-span alignment) | `62.81%` | `61.27%` | `62.03%` | `59.30%` (`118 / 199`) |
| `P0_det` (`E3_varB` + deterministic hard rules) | `76.92%` | `58.82%` | `66.67%` | `74.36%` (`116 / 156`) |
| `P1_refine` (checker + guarded 1-round refinement) | `72.41%` | `72.06%` | `72.24%` | `71.92%` (`146 / 203`) |

- Deterministic filtering alone (`P0_det`) improves precision by `+14.11 pp` (`+4.63 pp` F1 over `E3_varB`, 95% CI `[+1.57, +7.29]`).
- Guarded refinement (`P1_refine`) rejects 16 invalid model edits via deterministic recheck and recovers 28 true entities (`P1_refine - P0_det = +5.57 pp` F1, 95% CI `[-0.22, +12.44]`). Because `checker.py` encodes rules derived after inspecting the audit rubric, this extension is reported strictly as a post-audit controlled study rather than a replacement for the frozen `E3 = 60.96%` baseline.

See [experiments/kg_boundary_refinement/README.md](experiments/kg_boundary_refinement/README.md) for rule definitions and per-type metrics.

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
- Annotations in the 30-dev / 40-test corpus come from a single annotator pass with documented consistency revisions rather than multi-annotator adjudication, so inter-annotator agreement is not reported.
- Exact surface matching penalizes benign span granularity differences and does not automatically merge abbreviations with full forms.
- `P0_det` and `P1_refine` reuse the 40-paper test split after rubric auditing; independent held-out abstracts are required to test generalization.
