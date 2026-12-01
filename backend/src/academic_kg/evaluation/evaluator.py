import csv
import json
import math
import os
import re
import shutil
import tempfile
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeAlias

from pydantic import ValidationError

from academic_kg.evaluation.metrics import Score, score_sets
from academic_kg.models import (
    EntityType,
    EvidenceSpan,
    Finding,
    ResearchEntity,
    ResearchExtraction,
    StrictModel,
)


EntityKey: TypeAlias = tuple[str, str, str]
RelationKey: TypeAlias = tuple[str, str, str]
AssertionKey: TypeAlias = EntityKey | RelationKey
SpanKey: TypeAlias = tuple[str, int, int, int]

RELATION_BY_ENTITY_TYPE = {
    EntityType.RESEARCH_PROBLEM: "INVESTIGATES",
    EntityType.METHOD: "USES_METHOD",
    EntityType.DATASET: "EVALUATED_ON",
    EntityType.METRIC: "USES_METRIC",
}
RELATION_TYPES = (*RELATION_BY_ENTITY_TYPE.values(), "REPORTS")
UNSUPPORTED_REASON_CODES = frozenset({"evidence_not_found"})
_CAMEL_BOUNDARY_RE = re.compile(r"(?<!^)(?=[A-Z])")


class EvaluationSummary(StrictModel):
    paper_ids: list[str]
    entity_score: Score
    entity_scores: dict[str, Score]
    relation_score: Score
    relation_scores: dict[str, Score]
    evidence_coverage: float
    evidence_alignment_accuracy: float
    unsupported_assertion_rate: float
    schema_validity_rate: float
    duplicate_entity_ratio: float
    accepted_assertion_count: int
    rejected_assertion_count: int
    processing_time_seconds_by_paper: dict[str, float]
    processing_time_seconds_per_paper: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    api_cost_usd: float | None = None


def _normalized_claim_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    return " ".join(normalized.split()).casefold()


def _entities(extraction: ResearchExtraction) -> list[ResearchEntity]:
    return [
        *extraction.research_problems,
        *extraction.methods,
        *extraction.datasets,
        *extraction.metrics,
    ]


def _entity_key(paper_id: str, entity: ResearchEntity) -> EntityKey:
    return (paper_id, entity.entity_type.value, entity.canonical_name)


def _relation_key_for_entity(
    paper_id: str,
    entity: ResearchEntity,
) -> RelationKey:
    return (
        paper_id,
        RELATION_BY_ENTITY_TYPE[entity.entity_type],
        entity.canonical_name,
    )


def _relation_key_for_finding(
    paper_id: str,
    finding: Finding,
) -> RelationKey:
    return (paper_id, "REPORTS", _normalized_claim_text(finding.claim_text))


def _entity_keys(
    extractions: Iterable[ResearchExtraction],
    entity_type: EntityType | None = None,
) -> set[EntityKey]:
    return {
        _entity_key(extraction.paper_id, entity)
        for extraction in extractions
        for entity in _entities(extraction)
        if entity_type is None or entity.entity_type is entity_type
    }


def _relation_keys(
    extractions: Iterable[ResearchExtraction],
    relation_type: str | None = None,
) -> set[RelationKey]:
    keys: set[RelationKey] = set()
    for extraction in extractions:
        for entity in _entities(extraction):
            key = _relation_key_for_entity(extraction.paper_id, entity)
            if relation_type is None or key[1] == relation_type:
                keys.add(key)
        for finding in extraction.findings:
            key = _relation_key_for_finding(extraction.paper_id, finding)
            if relation_type is None or key[1] == relation_type:
                keys.add(key)
    return keys


def _span_key(span: EvidenceSpan) -> SpanKey:
    return (
        span.sentence_text,
        span.sentence_index,
        span.start_char,
        span.end_char,
    )


def _assertions_with_keys(
    extraction: ResearchExtraction,
) -> list[tuple[AssertionKey, list[EvidenceSpan]]]:
    assertions: list[tuple[AssertionKey, list[EvidenceSpan]]] = [
        (_entity_key(extraction.paper_id, entity), entity.evidence)
        for entity in _entities(extraction)
    ]
    assertions.extend(
        (_relation_key_for_finding(extraction.paper_id, finding), finding.evidence)
        for finding in extraction.findings
    )
    return assertions


def _gold_evidence(
    extractions: Iterable[ResearchExtraction],
) -> dict[AssertionKey, set[SpanKey]]:
    result: dict[AssertionKey, set[SpanKey]] = {}
    for extraction in extractions:
        for assertion_key, evidence in _assertions_with_keys(extraction):
            result.setdefault(assertion_key, set()).update(
                _span_key(span) for span in evidence
            )
    return result


def _validated_by_paper_id(
    extractions: Iterable[ResearchExtraction],
    *,
    label: str,
) -> dict[str, ResearchExtraction]:
    result: dict[str, ResearchExtraction] = {}
    for extraction in extractions:
        if extraction.paper_id in result:
            raise ValueError(
                f"{label} contains duplicate paper_id {extraction.paper_id!r}"
            )
        if extraction.run.completed_at < extraction.run.started_at:
            raise ValueError(
                f"{label} paper {extraction.paper_id!r} has completed_at "
                "before started_at"
            )
        for rejection in extraction.rejected_assertions:
            if rejection.paper_id != extraction.paper_id:
                raise ValueError(
                    f"{label} paper {extraction.paper_id!r} contains a rejection "
                    f"owned by paper {rejection.paper_id!r}"
                )
            if rejection.run_id != extraction.run.run_id:
                raise ValueError(
                    f"{label} paper {extraction.paper_id!r} contains a rejection "
                    f"for run {rejection.run_id!r}, expected "
                    f"{extraction.run.run_id!r}"
                )
        result[extraction.paper_id] = extraction
    return result


def _usage_records(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    attempts = metadata.get("attempts")
    attempt_records: list[dict[str, Any]] = []
    if isinstance(attempts, list):
        for attempt in attempts:
            if not isinstance(attempt, dict):
                continue
            nested = attempt.get("usage")
            record = nested if isinstance(nested, dict) else attempt
            if any(
                key in record
                for key in (
                    "prompt_tokens",
                    "completion_tokens",
                    "cost_usd",
                    "api_cost_usd",
                )
            ):
                attempt_records.append(record)
    if attempt_records:
        return attempt_records

    usage = metadata.get("usage")
    if isinstance(usage, dict):
        return [usage]
    return [metadata]


def _token_value(record: dict[str, Any], key: str) -> int | None:
    if key not in record:
        return None
    value = record[key]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"provider usage {key} must be a non-negative integer")
    return value


def _cost_value(record: dict[str, Any]) -> float | None:
    key = "cost_usd" if "cost_usd" in record else "api_cost_usd"
    if key not in record:
        return None
    value = record[key]
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"provider usage {key} must be a non-negative finite number")
    return float(value)


def _provider_usage(
    extractions: Iterable[ResearchExtraction],
) -> tuple[int | None, int | None, float | None]:
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    costs: list[float] = []
    for extraction in extractions:
        metadata = extraction.provider_metadata
        for record in _usage_records(metadata):
            prompt = _token_value(record, "prompt_tokens")
            completion = _token_value(record, "completion_tokens")
            cost = _cost_value(record)
            if prompt is not None:
                prompt_tokens.append(prompt)
            if completion is not None:
                completion_tokens.append(completion)
            if cost is not None:
                costs.append(cost)
        # Embedding usage is billed too, but the normalization trace only
        # reports prompt/total tokens, so only prompt tokens aggregate, and
        # only when an embedding client was actually active for the run.
        normalization = metadata.get("normalization")
        if (
            isinstance(normalization, dict)
            and normalization.get("status") in ("used", "fallback")
        ):
            embedding_prompt = _token_value(normalization, "prompt_tokens")
            if embedding_prompt is not None:
                prompt_tokens.append(embedding_prompt)
    return (
        sum(prompt_tokens) if prompt_tokens else None,
        sum(completion_tokens) if completion_tokens else None,
        sum(costs) if costs else None,
    )


def evaluate(
    gold: Iterable[ResearchExtraction],
    predicted: Iterable[ResearchExtraction],
) -> EvaluationSummary:
    """Evaluate paired accepted extractions using stable exact-match keys."""
    gold_by_id = _validated_by_paper_id(gold, label="gold")
    predicted_by_id = _validated_by_paper_id(predicted, label="predicted")
    if gold_by_id.keys() != predicted_by_id.keys():
        raise ValueError(
            "paired evaluation requires gold and predicted to use the same paper IDs"
        )

    paper_ids = sorted(gold_by_id)
    gold_items = [gold_by_id[paper_id] for paper_id in paper_ids]
    predicted_items = [predicted_by_id[paper_id] for paper_id in paper_ids]
    entity_scores = {
        entity_type.value: score_sets(
            _entity_keys(gold_items, entity_type),
            _entity_keys(predicted_items, entity_type),
        )
        for entity_type in EntityType
    }
    relation_scores = {
        relation_type: score_sets(
            _relation_keys(gold_items, relation_type),
            _relation_keys(predicted_items, relation_type),
        )
        for relation_type in RELATION_TYPES
    }

    predicted_assertions = [
        assertion
        for extraction in predicted_items
        for assertion in _assertions_with_keys(extraction)
    ]
    covered_assertions = [
        assertion for assertion in predicted_assertions if assertion[1]
    ]
    gold_evidence = _gold_evidence(gold_items)
    aligned_count = sum(
        bool(
            gold_evidence.get(assertion_key, set())
            & {_span_key(span) for span in evidence}
        )
        for assertion_key, evidence in covered_assertions
    )
    accepted_count = len(predicted_assertions)
    rejections = [
        rejection
        for extraction in predicted_items
        for rejection in extraction.rejected_assertions
    ]
    total_candidates = accepted_count + len(rejections)
    schema_invalid_count = sum(
        rejection.reason_code == "schema_invalid" for rejection in rejections
    )
    unsupported_count = sum(
        rejection.reason_code in UNSUPPORTED_REASON_CODES
        for rejection in rejections
    )
    predicted_entities = [
        entity for extraction in predicted_items for entity in _entities(extraction)
    ]
    unique_predicted_entities = _entity_keys(predicted_items)
    duplicate_count = len(predicted_entities) - len(unique_predicted_entities)
    processing_time_seconds_by_paper = {
        extraction.paper_id: (
            extraction.run.completed_at - extraction.run.started_at
        ).total_seconds()
        for extraction in predicted_items
    }
    processing_seconds = sum(processing_time_seconds_by_paper.values())
    prompt_tokens, completion_tokens, api_cost_usd = _provider_usage(predicted_items)
    return EvaluationSummary(
        paper_ids=paper_ids,
        entity_score=score_sets(_entity_keys(gold_items), unique_predicted_entities),
        entity_scores=entity_scores,
        relation_score=score_sets(
            _relation_keys(gold_items),
            _relation_keys(predicted_items),
        ),
        relation_scores=relation_scores,
        evidence_coverage=(
            len(covered_assertions) / accepted_count if accepted_count else 1.0
        ),
        evidence_alignment_accuracy=(
            aligned_count / len(covered_assertions)
            if covered_assertions
            else 1.0
        ),
        unsupported_assertion_rate=(
            unsupported_count / total_candidates if total_candidates else 0.0
        ),
        schema_validity_rate=(
            (total_candidates - schema_invalid_count) / total_candidates
            if total_candidates
            else 1.0
        ),
        duplicate_entity_ratio=(
            duplicate_count / len(predicted_entities)
            if predicted_entities
            else 0.0
        ),
        accepted_assertion_count=accepted_count,
        rejected_assertion_count=len(rejections),
        processing_time_seconds_by_paper=processing_time_seconds_by_paper,
        processing_time_seconds_per_paper=(
            processing_seconds / len(predicted_items) if predicted_items else 0.0
        ),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        api_cost_usd=api_cost_usd,
    )


def load_extractions(path: Path) -> list[ResearchExtraction]:
    """Load strict ResearchExtraction JSONL and reject duplicate paper IDs."""
    extractions: list[ResearchExtraction] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                extraction = ResearchExtraction.model_validate_json(line)
            except ValidationError as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid ResearchExtraction"
                ) from error
            if extraction.paper_id in seen_ids:
                raise ValueError(
                    f"{path}:{line_number}: duplicate paper_id "
                    f"{extraction.paper_id!r}"
                )
            seen_ids.add(extraction.paper_id)
            extractions.append(extraction)
    return extractions


def _normalized_method(method: str) -> str:
    normalized = method.strip()
    if not normalized:
        raise ValueError("method must not be empty")
    return normalized


def write_json_summary(
    path: Path,
    *,
    method: str,
    summary: EvaluationSummary,
) -> None:
    normalized_method = _normalized_method(method)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": normalized_method,
        "summary": summary.model_dump(mode="json"),
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _slug(value: str) -> str:
    return _CAMEL_BOUNDARY_RE.sub("_", value).lower()


def _score_columns(prefix: str, score: Score) -> dict[str, object]:
    return {
        f"{prefix}_precision": score.precision,
        f"{prefix}_recall": score.recall,
        f"{prefix}_f1": score.f1,
        f"{prefix}_true_positive": score.true_positive,
        f"{prefix}_false_positive": score.false_positive,
        f"{prefix}_false_negative": score.false_negative,
    }


def _summary_row(method: str, summary: EvaluationSummary) -> dict[str, object]:
    row: dict[str, object] = {
        "method": method,
        "paper_ids": json.dumps(summary.paper_ids, separators=(",", ":")),
        **_score_columns("entity", summary.entity_score),
        **_score_columns("relation", summary.relation_score),
    }
    for entity_type, score in summary.entity_scores.items():
        row.update(_score_columns(f"entity_{_slug(entity_type)}", score))
    for relation_type, score in summary.relation_scores.items():
        row.update(_score_columns(f"relation_{relation_type.lower()}", score))
    row.update(
        {
            "evidence_coverage": summary.evidence_coverage,
            "evidence_alignment_accuracy": summary.evidence_alignment_accuracy,
            "unsupported_assertion_rate": summary.unsupported_assertion_rate,
            "schema_validity_rate": summary.schema_validity_rate,
            "duplicate_entity_ratio": summary.duplicate_entity_ratio,
            "accepted_assertion_count": summary.accepted_assertion_count,
            "rejected_assertion_count": summary.rejected_assertion_count,
            "processing_time_seconds_by_paper": json.dumps(
                summary.processing_time_seconds_by_paper,
                separators=(",", ":"),
                sort_keys=True,
            ),
            "processing_time_seconds_per_paper": (
                summary.processing_time_seconds_per_paper
            ),
            "prompt_tokens": (
                "" if summary.prompt_tokens is None else summary.prompt_tokens
            ),
            "completion_tokens": (
                ""
                if summary.completion_tokens is None
                else summary.completion_tokens
            ),
            "api_cost_usd": (
                "" if summary.api_cost_usd is None else summary.api_cost_usd
            ),
        }
    )
    return row


def write_csv_summary(
    path: Path,
    *,
    method: str,
    summary: EvaluationSummary,
    replace_method: bool = False,
) -> None:
    """Append one method row, or explicitly replace an existing method row."""
    normalized_method = _normalized_method(method)
    new_row = _summary_row(normalized_method, summary)
    existing_rows: list[dict[str, str]] = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames and reader.fieldnames != list(new_row):
                raise ValueError("existing CSV summary has an incompatible header")
            existing_rows = list(reader)

    seen_methods: set[str] = set()
    for row in existing_rows:
        existing_method = (row.get("method") or "").strip()
        if not existing_method:
            raise ValueError("existing CSV summary contains an empty method")
        if existing_method in seen_methods:
            raise ValueError(
                f"method {existing_method!r} appears more than once in CSV summary"
            )
        seen_methods.add(existing_method)
        row["method"] = existing_method

    matching_indexes = [
        index
        for index, row in enumerate(existing_rows)
        if row.get("method") == normalized_method
    ]
    if matching_indexes and not replace_method:
        raise ValueError(
            f"method {normalized_method!r} already exists; "
            "use --replace-method to replace it"
        )
    if len(matching_indexes) > 1:
        raise ValueError(
            f"method {normalized_method!r} appears more than once in CSV summary"
        )
    if matching_indexes:
        existing_rows[matching_indexes[0]] = {
            key: str(value) for key, value in new_row.items()
        }
    else:
        existing_rows.append({key: str(value) for key, value in new_row.items()})

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(new_row))
        writer.writeheader()
        writer.writerows(existing_rows)


def write_evaluation_outputs(
    *,
    json_path: Path,
    csv_path: Path,
    method: str,
    summary: EvaluationSummary,
    replace_method: bool = False,
) -> None:
    """Validate both summaries in temporary files before publishing either."""
    normalized_method = _normalized_method(method)
    if json_path.resolve() == csv_path.resolve():
        raise ValueError("JSON and CSV output paths must be different")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_handle, json_temp_name = tempfile.mkstemp(
        prefix=f".{json_path.name}.",
        suffix=".tmp",
        dir=json_path.parent,
    )
    csv_handle, csv_temp_name = tempfile.mkstemp(
        prefix=f".{csv_path.name}.",
        suffix=".tmp",
        dir=csv_path.parent,
    )
    os.close(json_handle)
    os.close(csv_handle)
    json_temp = Path(json_temp_name)
    csv_temp = Path(csv_temp_name)
    json_backup: Path | None = None
    csv_backup: Path | None = None
    csv_published = False
    json_published = False
    try:
        if csv_path.exists():
            shutil.copyfile(csv_path, csv_temp)
        write_csv_summary(
            csv_temp,
            method=normalized_method,
            summary=summary,
            replace_method=replace_method,
        )
        write_json_summary(
            json_temp,
            method=normalized_method,
            summary=summary,
        )
        if csv_path.exists():
            backup_handle, backup_name = tempfile.mkstemp(
                prefix=f".{csv_path.name}.backup.",
                suffix=".tmp",
                dir=csv_path.parent,
            )
            os.close(backup_handle)
            csv_backup = Path(backup_name)
            shutil.copyfile(csv_path, csv_backup)
        if json_path.exists():
            backup_handle, backup_name = tempfile.mkstemp(
                prefix=f".{json_path.name}.backup.",
                suffix=".tmp",
                dir=json_path.parent,
            )
            os.close(backup_handle)
            json_backup = Path(backup_name)
            shutil.copyfile(json_path, json_backup)
        os.replace(csv_temp, csv_path)
        csv_published = True
        os.replace(json_temp, json_path)
        json_published = True
    except Exception as error:
        rollback_errors: list[OSError] = []
        for published, backup, destination in (
            (csv_published, csv_backup, csv_path),
            (json_published, json_backup, json_path),
        ):
            if not published:
                continue
            try:
                if backup is None:
                    destination.unlink(missing_ok=True)
                else:
                    os.replace(backup, destination)
            except OSError as rollback_error:
                rollback_errors.append(rollback_error)
        if rollback_errors:
            raise RuntimeError(
                "failed to publish evaluation outputs and roll back prior outputs"
            ) from error
        raise
    finally:
        json_temp.unlink(missing_ok=True)
        csv_temp.unlink(missing_ok=True)
        if json_backup is not None:
            json_backup.unlink(missing_ok=True)
        if csv_backup is not None:
            csv_backup.unlink(missing_ok=True)
