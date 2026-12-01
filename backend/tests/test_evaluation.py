import csv
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from academic_kg.models import (
    EntityType,
    EvidenceSpan,
    ExtractionMode,
    ExtractionRun,
    Finding,
    RejectedAssertion,
    ResearchEntity,
    ResearchExtraction,
)


NOW = datetime(2026, 7, 30, tzinfo=timezone.utc)


def _span(
    sentence_text: str,
    sentence_index: int = 0,
    start_char: int = 0,
) -> EvidenceSpan:
    return EvidenceSpan(
        sentence_text=sentence_text,
        sentence_index=sentence_index,
        start_char=start_char,
        end_char=start_char + len(sentence_text),
    )


def _entity(
    entity_id: str,
    entity_type: EntityType,
    canonical_name: str,
    evidence: EvidenceSpan,
) -> ResearchEntity:
    return ResearchEntity(
        entity_id=entity_id,
        entity_type=entity_type,
        mention=canonical_name,
        canonical_name=canonical_name,
        evidence=[evidence],
    )


def _extraction(
    paper_id: str,
    *,
    methods: list[ResearchEntity] | None = None,
    datasets: list[ResearchEntity] | None = None,
    metrics: list[ResearchEntity] | None = None,
    findings: list[Finding] | None = None,
    rejections: list[RejectedAssertion] | None = None,
    duration_seconds: float = 1.0,
    provider_metadata: dict[str, object] | None = None,
) -> ResearchExtraction:
    return ResearchExtraction(
        paper_id=paper_id,
        methods=methods or [],
        datasets=datasets or [],
        metrics=metrics or [],
        findings=findings or [],
        run=ExtractionRun(
            run_id=f"{paper_id}:run",
            mode=ExtractionMode.MOCK,
            model="test-model",
            prompt_version="test-v1",
            ontology_version="1.0.0",
            schema_version="1.0.0",
            started_at=NOW,
            completed_at=NOW + timedelta(seconds=duration_seconds),
        ),
        rejected_assertions=rejections or [],
        provider_metadata=provider_metadata or {},
    )


def test_score_from_counts() -> None:
    from academic_kg.evaluation.metrics import score_sets

    score = score_sets({"a", "b"}, {"b", "c"})

    assert score.true_positive == 1
    assert score.false_positive == 1
    assert score.false_negative == 1
    assert score.precision == pytest.approx(0.5)
    assert score.recall == pytest.approx(0.5)
    assert score.f1 == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("gold", "predicted", "precision", "recall", "f1"),
    [
        (set(), set(), 1.0, 1.0, 1.0),
        ({"gold"}, set(), 1.0, 0.0, 0.0),
        (set(), {"predicted"}, 0.0, 1.0, 0.0),
    ],
)
def test_score_sets_has_explicit_empty_set_semantics(
    gold: set[str],
    predicted: set[str],
    precision: float,
    recall: float,
    f1: float,
) -> None:
    from academic_kg.evaluation.metrics import score_sets

    score = score_sets(gold, predicted)

    assert score.precision == precision
    assert score.recall == recall
    assert score.f1 == f1


def test_evaluate_scores_exact_entities_relations_and_research_quality() -> None:
    from academic_kg.evaluation.evaluator import evaluate

    method_span = _span("We use Alpha.")
    metric_span = _span("Alpha reaches F1.", sentence_index=1, start_char=14)
    gold = [
        _extraction(
            "paper-1",
            methods=[_entity("gold-method", EntityType.METHOD, "alpha", method_span)],
            metrics=[_entity("gold-metric", EntityType.METRIC, "f1", metric_span)],
            findings=[
                Finding(
                    finding_id="gold-finding",
                    claim_text=" Alpha   reaches F1. ",
                    metric_id="gold-metric",
                    evidence=[metric_span],
                    confidence=1.0,
                )
            ],
            duration_seconds=100.0,
        ),
        _extraction("paper-2", duration_seconds=100.0),
    ]
    predicted = [
        _extraction(
            "paper-1",
            methods=[_entity("pred-method", EntityType.METHOD, "alpha", method_span)],
            datasets=[
                _entity(
                    "extra-dataset",
                    EntityType.DATASET,
                    "invented-data",
                    _span("We use invented data."),
                )
            ],
            rejections=[
                RejectedAssertion(
                    paper_id="paper-1",
                    raw_item={"claim_text": "Unsupported result"},
                    reason_code="evidence_not_found",
                    reason_detail="no complete supporting sentence",
                    run_id="paper-1:run",
                )
            ],
            duration_seconds=2.0,
        ),
        _extraction("paper-2", duration_seconds=4.0),
    ]

    summary = evaluate(gold, predicted)

    assert summary.paper_ids == ["paper-1", "paper-2"]
    assert summary.entity_score.model_dump() == {
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "true_positive": 1,
        "false_positive": 1,
        "false_negative": 1,
    }
    assert summary.entity_scores[EntityType.METHOD.value].true_positive == 1
    assert summary.entity_scores[EntityType.DATASET.value].false_positive == 1
    assert summary.entity_scores[EntityType.METRIC.value].false_negative == 1
    assert summary.entity_scores[EntityType.RESEARCH_PROBLEM.value].f1 == 1.0
    assert summary.relation_score.true_positive == 1
    assert summary.relation_score.false_positive == 1
    assert summary.relation_score.false_negative == 2
    assert summary.relation_scores["USES_METHOD"].true_positive == 1
    assert summary.relation_scores["EVALUATED_ON"].false_positive == 1
    assert summary.relation_scores["USES_METRIC"].false_negative == 1
    assert summary.relation_scores["REPORTS"].false_negative == 1
    assert summary.evidence_coverage == 1.0
    assert summary.evidence_alignment_accuracy == 0.5
    assert summary.unsupported_assertion_rate == pytest.approx(1 / 3)
    assert summary.schema_validity_rate == 1.0
    assert summary.duplicate_entity_ratio == 0.0
    assert summary.accepted_assertion_count == 2
    assert summary.rejected_assertion_count == 1
    assert summary.processing_time_seconds_by_paper == {
        "paper-1": 2.0,
        "paper-2": 4.0,
    }
    assert summary.processing_time_seconds_per_paper == 3.0


def test_evaluate_counts_schema_invalidity_and_duplicate_entities() -> None:
    from academic_kg.evaluation.evaluator import evaluate

    span = _span("We use Alpha.")
    gold = [_extraction("paper-1")]
    predicted = [
        _extraction(
            "paper-1",
            methods=[
                _entity("method-1", EntityType.METHOD, "alpha", span),
                _entity("method-2", EntityType.METHOD, "alpha", span),
            ],
            rejections=[
                RejectedAssertion(
                    paper_id="paper-1",
                    raw_item={"entity_id": None},
                    reason_code="schema_invalid",
                    reason_detail="entity_id is required",
                    run_id="paper-1:run",
                )
            ],
        )
    ]

    summary = evaluate(gold, predicted)

    assert summary.duplicate_entity_ratio == 0.5
    assert summary.schema_validity_rate == pytest.approx(2 / 3)
    assert summary.unsupported_assertion_rate == 0.0


def test_evaluate_requires_unique_matching_paper_ids() -> None:
    from academic_kg.evaluation.evaluator import evaluate

    with pytest.raises(ValueError, match="same paper IDs"):
        evaluate([_extraction("gold-paper")], [_extraction("predicted-paper")])

    with pytest.raises(ValueError, match="duplicate paper_id"):
        evaluate(
            [_extraction("paper-1"), _extraction("paper-1")],
            [_extraction("paper-1")],
        )


def test_evaluate_aggregates_usage_without_assuming_all_metadata_is_usage() -> None:
    from academic_kg.evaluation.evaluator import evaluate

    gold = [_extraction("paper-1")]
    predicted = [
        _extraction(
            "paper-1",
            provider_metadata={
                "attempts": [
                    {
                        "prompt_tokens": 10,
                        "completion_tokens": 3,
                        "cost_usd": 0.012,
                    },
                    {
                        "prompt_tokens": 4,
                        "completion_tokens": 2,
                        "api_cost_usd": 0.005,
                    },
                ],
                "confidence_policy": "fixed_unconstrained_baseline_0.5",
            },
        )
    ]

    summary = evaluate(gold, predicted)

    assert summary.prompt_tokens == 14
    assert summary.completion_tokens == 5
    assert summary.api_cost_usd == pytest.approx(0.017)


def test_evaluate_adds_embedding_prompt_tokens_only_when_active() -> None:
    from academic_kg.evaluation.evaluator import evaluate

    gold = [_extraction("paper-1")]
    active = evaluate(
        gold,
        [
            _extraction(
                "paper-1",
                provider_metadata={
                    "attempts": [
                        {"prompt_tokens": 10, "completion_tokens": 3},
                    ],
                    "normalization": {
                        "status": "used",
                        "prompt_tokens": 7,
                        "total_tokens": 9,
                    },
                },
            )
        ],
    )

    assert active.prompt_tokens == 17
    assert active.completion_tokens == 3

    disabled = evaluate(
        gold,
        [
            _extraction(
                "paper-1",
                provider_metadata={
                    "normalization": {
                        "status": "disabled",
                        "prompt_tokens": 0,
                        "total_tokens": 0,
                    }
                },
            )
        ],
    )

    assert disabled.prompt_tokens is None
    assert disabled.completion_tokens is None


def test_evaluate_supports_nested_usage_when_attempts_have_no_usage() -> None:
    from academic_kg.evaluation.evaluator import evaluate

    summary = evaluate(
        [_extraction("paper-1")],
        [
            _extraction(
                "paper-1",
                provider_metadata={
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                    "attempts": [{"raw_response": "{bad json"}],
                    "confidence_policy": "fixed_unconstrained_baseline_0.5",
                },
            )
        ],
    )

    assert summary.prompt_tokens == 12
    assert summary.completion_tokens == 4


def test_evaluate_treats_null_provider_usage_as_unavailable() -> None:
    from academic_kg.evaluation.evaluator import evaluate

    summary = evaluate(
        [_extraction("paper-1")],
        [
            _extraction(
                "paper-1",
                provider_metadata={
                    "attempts": [
                        {
                            "prompt_tokens": None,
                            "completion_tokens": None,
                        }
                    ]
                },
            )
        ],
    )

    assert summary.prompt_tokens is None
    assert summary.completion_tokens is None


@pytest.mark.parametrize(
    "provider_metadata",
    [
        {"usage": {"prompt_tokens": 1.5}},
        {"usage": {"completion_tokens": -1}},
        {"usage": {"cost_usd": float("inf")}},
    ],
)
def test_evaluate_rejects_invalid_provider_usage(
    provider_metadata: dict[str, object],
) -> None:
    from academic_kg.evaluation.evaluator import evaluate

    with pytest.raises(ValueError, match="provider usage"):
        evaluate(
            [_extraction("paper-1")],
            [_extraction("paper-1", provider_metadata=provider_metadata)],
        )


def test_evaluate_rejects_mismatched_rejection_ownership_and_run() -> None:
    from academic_kg.evaluation.evaluator import evaluate

    for paper_id, run_id in (
        ("another-paper", "paper-1:run"),
        ("paper-1", "another-run"),
    ):
        predicted = _extraction(
            "paper-1",
            rejections=[
                RejectedAssertion(
                    paper_id=paper_id,
                    raw_item={"claim_text": "unsupported"},
                    reason_code="evidence_not_found",
                    reason_detail="not aligned",
                    run_id=run_id,
                )
            ],
        )
        with pytest.raises(ValueError, match="rejection"):
            evaluate([_extraction("paper-1")], [predicted])


def test_evaluate_rejects_negative_processing_duration() -> None:
    from academic_kg.evaluation.evaluator import evaluate

    with pytest.raises(ValueError, match="completed_at"):
        evaluate(
            [_extraction("paper-1")],
            [_extraction("paper-1", duration_seconds=-1.0)],
        )


def test_load_extractions_validates_jsonl_and_duplicate_ids(tmp_path: Path) -> None:
    from academic_kg.evaluation.evaluator import load_extractions

    extraction = _extraction("paper-1")
    path = tmp_path / "extractions.jsonl"
    path.write_text(
        extraction.model_dump_json() + "\n",
        encoding="utf-8",
    )

    assert load_extractions(path) == [extraction]

    path.write_text(
        extraction.model_dump_json() + "\n" + extraction.model_dump_json() + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate paper_id"):
        load_extractions(path)


def test_summary_json_and_csv_are_stable_and_replace_is_explicit(
    tmp_path: Path,
) -> None:
    from academic_kg.evaluation.evaluator import (
        evaluate,
        write_csv_summary,
        write_json_summary,
    )

    summary = evaluate([_extraction("paper-1")], [_extraction("paper-1")])
    json_path = tmp_path / "summary.json"
    csv_path = tmp_path / "summary.csv"

    write_json_summary(json_path, method="rule", summary=summary)
    write_csv_summary(csv_path, method="rule", summary=summary)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["method"] == "rule"
    assert payload["summary"]["paper_ids"] == ["paper-1"]
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["method"] == "rule"
    assert rows[0]["entity_f1"] == "1.0"

    with pytest.raises(ValueError, match="already exists"):
        write_csv_summary(csv_path, method="rule", summary=summary)

    write_csv_summary(csv_path, method="ontology_llm", summary=summary)
    write_csv_summary(
        csv_path,
        method="rule",
        summary=summary.model_copy(update={"evidence_coverage": 0.5}),
        replace_method=True,
    )
    with csv_path.open(encoding="utf-8", newline="") as handle:
        replaced_rows = list(csv.DictReader(handle))
    assert [row["method"] for row in replaced_rows] == ["rule", "ontology_llm"]
    assert replaced_rows[0]["evidence_coverage"] == "0.5"


def test_csv_normalizes_method_for_matching_and_storage(tmp_path: Path) -> None:
    from academic_kg.evaluation.evaluator import evaluate, write_csv_summary

    summary = evaluate([_extraction("paper-1")], [_extraction("paper-1")])
    csv_path = tmp_path / "summary.csv"
    write_csv_summary(csv_path, method="rule", summary=summary)

    write_csv_summary(
        csv_path,
        method=" rule ",
        summary=summary.model_copy(update={"evidence_coverage": 0.5}),
        replace_method=True,
    )
    write_csv_summary(csv_path, method=" ontology_llm ", summary=summary)

    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["method"] for row in rows] == ["rule", "ontology_llm"]
    assert rows[0]["evidence_coverage"] == "0.5"


def test_output_pair_uses_one_normalized_method_identity(tmp_path: Path) -> None:
    from academic_kg.evaluation.evaluator import (
        evaluate,
        write_evaluation_outputs,
    )

    summary = evaluate([_extraction("paper-1")], [_extraction("paper-1")])
    json_path = tmp_path / "summary.json"
    csv_path = tmp_path / "summary.csv"

    write_evaluation_outputs(
        json_path=json_path,
        csv_path=csv_path,
        method=" rule ",
        summary=summary,
    )

    assert json.loads(json_path.read_text(encoding="utf-8"))["method"] == "rule"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        assert [row["method"] for row in csv.DictReader(handle)] == ["rule"]


@pytest.mark.parametrize("method", ["", "   "])
def test_csv_rejects_empty_normalized_method(
    tmp_path: Path,
    method: str,
) -> None:
    from academic_kg.evaluation.evaluator import evaluate, write_csv_summary

    summary = evaluate([_extraction("paper-1")], [_extraction("paper-1")])
    csv_path = tmp_path / "summary.csv"

    with pytest.raises(ValueError, match="method must not be empty"):
        write_csv_summary(csv_path, method=method, summary=summary)

    assert not csv_path.exists()


def test_csv_rejects_duplicate_rows_for_an_unrelated_method(tmp_path: Path) -> None:
    from academic_kg.evaluation.evaluator import evaluate, write_csv_summary

    summary = evaluate([_extraction("paper-1")], [_extraction("paper-1")])
    csv_path = tmp_path / "summary.csv"
    write_csv_summary(csv_path, method="rule", summary=summary)
    write_csv_summary(csv_path, method="ontology_llm", summary=summary)
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writerow(rows[1])

    with pytest.raises(ValueError, match="appears more than once"):
        write_csv_summary(csv_path, method="mock", summary=summary)


def test_evaluation_cli_writes_json_and_csv_outputs(tmp_path: Path) -> None:
    repository_root = Path(__file__).resolve().parents[2]
    gold_path = repository_root / "data" / "gold_sample.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    predictions_path.write_text(
        gold_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    json_path = tmp_path / "summary.json"
    csv_path = tmp_path / "summary.csv"

    result = subprocess.run(
        [
            sys.executable,
            str(repository_root / "scripts" / "evaluate.py"),
            "--gold",
            str(gold_path),
            "--predictions",
            str(predictions_path),
            "--method",
            "mock",
            "--json-out",
            str(json_path),
            "--csv-out",
            str(csv_path),
        ],
        cwd=repository_root,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(json_path.read_text(encoding="utf-8"))["method"] == "mock"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        assert [row["method"] for row in csv.DictReader(handle)] == ["mock"]


def test_evaluation_cli_does_not_publish_json_when_csv_validation_fails(
    tmp_path: Path,
) -> None:
    repository_root = Path(__file__).resolve().parents[2]
    gold_path = repository_root / "data" / "gold_sample.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    predictions_path.write_text(
        gold_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    json_path = tmp_path / "summary.json"
    csv_path = tmp_path / "summary.csv"
    json_path.write_text('{"sentinel":"unchanged"}\n', encoding="utf-8")
    csv_path.write_text("method,unexpected\nmock,value\n", encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            str(repository_root / "scripts" / "evaluate.py"),
            "--gold",
            str(gold_path),
            "--predictions",
            str(predictions_path),
            "--method",
            "mock",
            "--json-out",
            str(json_path),
            "--csv-out",
            str(csv_path),
        ],
        cwd=repository_root,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert json.loads(json_path.read_text(encoding="utf-8")) == {
        "sentinel": "unchanged"
    }


def test_evaluation_cli_hides_invalid_input_and_preserves_existing_outputs(
    tmp_path: Path,
) -> None:
    repository_root = Path(__file__).resolve().parents[2]
    gold_path = repository_root / "data" / "gold_sample.jsonl"
    secret = "evaluation-invalid-input-secret-must-not-leak"
    predictions_path = tmp_path / "invalid-predictions.jsonl"
    predictions_path.write_text(
        json.dumps({"paper_id": secret}) + "\n",
        encoding="utf-8",
    )
    json_path = tmp_path / "summary.json"
    csv_path = tmp_path / "summary.csv"
    json_sentinel = '{"sentinel":"json"}\n'
    csv_sentinel = "sentinel,csv\n"
    json_path.write_text(json_sentinel, encoding="utf-8")
    csv_path.write_text(csv_sentinel, encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            str(repository_root / "scripts" / "evaluate.py"),
            "--gold",
            str(gold_path),
            "--predictions",
            str(predictions_path),
            "--method",
            "mock",
            "--json-out",
            str(json_path),
            "--csv-out",
            str(csv_path),
        ],
        cwd=repository_root,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == "Evaluation failed; outputs were not published.\n"
    assert secret not in result.stderr
    assert json_path.read_text(encoding="utf-8") == json_sentinel
    assert csv_path.read_text(encoding="utf-8") == csv_sentinel


def test_output_pair_rolls_back_when_second_replacement_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    import academic_kg.evaluation.evaluator as evaluator

    summary = evaluator.evaluate(
        [_extraction("paper-1")],
        [_extraction("paper-1")],
    )
    json_path = tmp_path / "summary.json"
    csv_path = tmp_path / "summary.csv"
    json_path.write_text('{"sentinel":"unchanged"}\n', encoding="utf-8")
    evaluator.write_csv_summary(csv_path, method="rule", summary=summary)
    real_replace = os.replace
    replacement_count = 0

    def fail_second_replacement(source: Path, destination: Path) -> None:
        nonlocal replacement_count
        replacement_count += 1
        if replacement_count == 2:
            raise OSError("simulated second replacement failure")
        real_replace(source, destination)

    monkeypatch.setattr(evaluator.os, "replace", fail_second_replacement)

    with pytest.raises(OSError, match="simulated"):
        evaluator.write_evaluation_outputs(
            json_path=json_path,
            csv_path=csv_path,
            method="ontology_llm",
            summary=summary,
        )

    assert json.loads(json_path.read_text(encoding="utf-8")) == {
        "sentinel": "unchanged"
    }
    with csv_path.open(encoding="utf-8", newline="") as handle:
        assert [row["method"] for row in csv.DictReader(handle)] == ["rule"]


def test_bundled_gold_evidence_offsets_match_preprocessing() -> None:
    from academic_kg.collection.sample import SamplePaperSource
    from academic_kg.evaluation.evaluator import load_extractions
    from academic_kg.preprocessing.sentences import prepare_paper

    repository_root = Path(__file__).resolve().parents[2]
    gold = {
        extraction.paper_id: extraction
        for extraction in load_extractions(repository_root / "data" / "gold_sample.jsonl")
    }
    papers = SamplePaperSource().load(
        repository_root / "data" / "sample_abstracts.jsonl"
    )

    assert set(gold) == {"sample-001", "sample-002", "sample-003"}
    for paper in papers:
        prepared = prepare_paper(paper)
        authoritative_spans = {
            (
                span.sentence_text,
                span.sentence_index,
                span.start_char,
                span.end_char,
            )
            for span in prepared.sentences
        }
        extraction = gold[paper.paper_id]
        assertions = [
            *extraction.research_problems,
            *extraction.methods,
            *extraction.datasets,
            *extraction.metrics,
            *extraction.findings,
        ]
        assert extraction.findings
        assert all(
            (
                span.sentence_text,
                span.sentence_index,
                span.start_char,
                span.end_char,
            )
            in authoritative_spans
            for assertion in assertions
            for span in assertion.evidence
        )
