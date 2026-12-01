# Academic Knowledge Graph Ontology

This document describes the graph that the current implementation can emit. It
is deliberately narrower than a general scientific ontology: only validated,
abstract-supported assertions enter the accepted graph.

## Graph layers

The graph has two layers:

- **Content ontology:** papers, research problems, methods, datasets, metrics,
  findings, and the seven content relations that connect them.
- **Provenance and control:** extraction runs, exact evidence spans, and the
  `EXTRACTED`, `ACCEPTED`, and `SUPPORTED_BY` edges. These record where an
  accepted content assertion came from; they do not add a new scientific
  claim.

Rejected candidates and raw provider traces stay in protected extraction
records (stored extraction JSON and Git-ignored JSONL exports). Public graph
nodes and API responses never carry them, and rejected candidates never
receive content or `ACCEPTED` edges.

## Node labels and public properties

Public graph responses always materialize optional properties as their value or
`null`. All other listed properties are required.

### `Paper`

Required:

- `paper_id`: stable source/internal identifier.
- `title`: source title.
- `abstract`: source abstract used for extraction.
- `source`: explicit provider such as `sample` or `semantic_scholar`.

Optional: `doi`, `year`, `source_url`.

### `ResearchProblem`, `Method`, `Dataset`, and `Metric`

Each entity label has the same required shape:

- `entity_type`: exactly the node label.
- `canonical_name`: normalized identity.

Entity nodes are canonical and shared: every paper and run that accepts the
same `(entity_type, canonical_name)` pair links to one node through its own
content, `ACCEPTED`, and `SUPPORTED_BY` edges. Bare generic heads such as
`method`, `model`, or `dataset` are the exception: they stay scoped to their
source paper so unrelated works are never merged through a role word. Source
mentions, extraction-local identifiers, and run ownership remain available in
the typed extraction records served by `/extractions/{run_id}`.

An entity is accepted only when it has at least one matching evidence span in
the typed extraction.

### `Finding`

Required:

- `paper_id`
- `finding_id`
- `claim_text`
- `confidence`: finite number from `0` through `1`; extraction metadata, not a
  calibrated probability.
- `run_id`

Optional: `direction`, `value`, `unit`, `compared_with`, `metric_id`.
`value`, when present, is exposed as the exact canonical decimal string.

Allowed `direction` values are `increase`, `decrease`, `outperforms`,
`equivalent`, `mixed`, and `not_reported`.

### `EvidenceSpan`

Required:

- `paper_id`
- `run_id`
- `sentence_text`: exact prepared source sentence.
- `sentence_index`: zero-based, nonnegative sentence index.
- `start_char`: nonnegative inclusive offset in the source abstract.
- `end_char`: exclusive offset greater than `start_char`.

Evidence alignment accepts a complete prepared sentence by exact or
conservative whitespace-normalized matching. It does not invent missing text.

### `ExtractionRun`

Required:

- `paper_id`, `run_id`
- `mode`: `rule`, `unconstrained_llm`, `ontology_llm`, or `mock`
- `model`, `prompt_version`, `ontology_version`, `schema_version`
- `started_at`, `completed_at`: canonical ISO timestamps.
- `accepted_count`, `rejected_count`: nonnegative counts for this paper.

Raw provider responses, provider metadata, and rejection traces are protected
storage fields. Public graph reads and API responses never expose them;
provider output is trace data, never an accepted content assertion by itself.

## Approved relation signatures

Edges have no public properties. Direction and endpoint labels are fixed.

### Content ontology

| Source | Relation | Target | Positive example |
|---|---|---|---|
| `Paper` | `INVESTIGATES` | `ResearchProblem` | A paper investigates relation extraction. |
| `Paper` | `USES_METHOD` | `Method` | A paper uses an ontology-guided extractor. |
| `Paper` | `EVALUATED_ON` | `Dataset` | A paper is evaluated on FB15k-237. |
| `Paper` | `USES_METRIC` | `Metric` | A paper uses MRR. |
| `Paper` | `REPORTS` | `Finding` | A paper reports an evidence-backed result. |
| `Finding` | `HAS_METRIC` | `Metric` | A result reports MRR. |
| `Finding` | `COMPARES_WITH` | `Method` | A result compares with a lexical baseline. |

`HAS_METRIC` and `COMPARES_WITH` are emitted only when the finding references
an accepted entity of the required type in the same extraction.

### Provenance and control

| Source | Relation | Target | Meaning |
|---|---|---|---|
| `ExtractionRun` | `EXTRACTED` | `Paper` | This run processed this paper. |
| `ExtractionRun` | `ACCEPTED` | `ResearchProblem` | This run accepted this problem. |
| `ExtractionRun` | `ACCEPTED` | `Method` | This run accepted this method. |
| `ExtractionRun` | `ACCEPTED` | `Dataset` | This run accepted this dataset. |
| `ExtractionRun` | `ACCEPTED` | `Metric` | This run accepted this metric. |
| `ExtractionRun` | `ACCEPTED` | `Finding` | This run accepted this finding. |
| `ResearchProblem` | `SUPPORTED_BY` | `EvidenceSpan` | Exact evidence for the problem mention. |
| `Method` | `SUPPORTED_BY` | `EvidenceSpan` | Exact evidence for the method mention. |
| `Dataset` | `SUPPORTED_BY` | `EvidenceSpan` | Exact evidence for the dataset mention. |
| `Metric` | `SUPPORTED_BY` | `EvidenceSpan` | Exact evidence for the metric mention. |
| `Finding` | `SUPPORTED_BY` | `EvidenceSpan` | Exact evidence for the finding claim. |

## Invalid examples

The following are not supported and must not enter the accepted graph:

- `Method -[:OUTPERFORMS]-> Method`: `OUTPERFORMS` is a finding direction,
  not a graph relation.
- `Finding -[:MEASURED_BY]-> Metric`: the implemented token is
  `HAS_METRIC`.
- `Finding -[:COMPARED_WITH]-> Method`: the implemented token is
  `COMPARES_WITH`.
- `Paper -[:SUPPORTED_BY]-> EvidenceSpan`: paper-level evidence is not an
  approved signature.
- `ExtractionRun -[:ACCEPTED]-> EvidenceSpan`: evidence is attached through
  the accepted entity or finding.
- `Dataset -[:USES_METHOD]-> Method`: `USES_METHOD` starts at `Paper`.
- Any candidate whose evidence sentence is absent from the prepared abstract.
- Any finding that refers to a missing entity or uses a metric/method reference
  of the wrong type.

Unknown labels, relation tokens, reversed directions, unsupported assertions,
and invalid property shapes are rejected rather than coerced into the graph.
