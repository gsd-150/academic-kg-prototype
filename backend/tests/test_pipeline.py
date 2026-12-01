from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from academic_kg.config import Settings
from academic_kg.models import (
    EntityType,
    ExtractionMode,
    PaperRecord,
    PreparedPaper,
    RawEntityCandidate,
    RawExtraction,
    RawFindingCandidate,
)
from academic_kg.preprocessing.sentences import prepare_paper


@pytest.fixture
def sample_prepared_paper() -> PreparedPaper:
    return prepare_paper(
        PaperRecord(
            paper_id="paper-001",
            title="Ontology-Guided Extraction",
            abstract=(
                "We evaluate OntoExtract on the SciERC dataset using F-1 score. "
                "OntoExtract outperforms the baseline by 4.2 percentage points."
            ),
            source="test",
        )
    )


def test_align_evidence_returns_original_offsets(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.evidence import align_evidence

    span = align_evidence(
        "OntoExtract outperforms the baseline by 4.2 percentage points.",
        sample_prepared_paper,
    )

    assert span is not None
    original = sample_prepared_paper.paper.abstract
    assert "OntoExtract outperforms" in original[span.start_char : span.end_char]
    assert span.sentence_index == 1


def test_align_evidence_rejects_sentence_not_in_abstract(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.evidence import align_evidence

    assert (
        align_evidence(
            "The method is always superior.",
            sample_prepared_paper,
        )
        is None
    )


def test_align_evidence_collapses_whitespace_without_changing_source_offsets(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.evidence import align_evidence

    span = align_evidence(
        "OntoExtract   outperforms the baseline by 4.2\npercentage points.",
        sample_prepared_paper,
    )

    assert span is not None
    assert (
        sample_prepared_paper.paper.abstract[span.start_char : span.end_char]
        == "OntoExtract outperforms the baseline by 4.2 percentage points."
    )


def test_align_evidence_rejects_partial_mention(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.evidence import align_evidence

    assert align_evidence("OntoExtract", sample_prepared_paper) is None


def test_supports_claim_rejects_claim_that_contains_the_whole_sentence() -> None:
    from academic_kg.extraction.evidence import evidence_supports_claim

    evidence = "OntoExtract outperforms the baseline by 4.2 percentage points."

    assert evidence_supports_claim(evidence, evidence)
    assert not evidence_supports_claim(
        f"{evidence[:-1]} and cuts annotation cost by 90 percent.",
        evidence,
    )
    assert not evidence_supports_claim(
        f"{evidence[:-1]} and eliminates manual annotation.",
        evidence,
    )


def test_supports_mention_requires_token_boundary_alignment() -> None:
    from academic_kg.extraction.evidence import evidence_supports_mention

    sentence = "We evaluated lossless compression on the benchmark."

    assert evidence_supports_mention("lossless compression", sentence)
    assert evidence_supports_mention("Lossless—Compression", sentence)
    assert not evidence_supports_mention("ate", sentence)
    assert not evidence_supports_mention("sion on", sentence)


@pytest.mark.parametrize(
    ("entity_type", "mention", "expected"),
    [
        (EntityType.METHOD, " BERT ", "bert"),
        (EntityType.DATASET, "SciERC dataset", "scierc"),
        (EntityType.METRIC, "F-1 score", "f1"),
        (
            EntityType.METRIC,
            "mean reciprocal rank (MRR)",
            "mean reciprocal rank",
        ),
    ],
)
def test_canonicalize_known_mentions(
    entity_type: EntityType,
    mention: str,
    expected: str,
) -> None:
    from academic_kg.extraction.normalizer import EntityNormalizer

    normalizer = EntityNormalizer()

    assert normalizer.canonicalize(entity_type, mention) == expected


def test_canonicalize_uses_only_same_type_accepted_values_for_fuzzy_matching() -> None:
    from academic_kg.extraction.normalizer import EntityNormalizer

    normalizer = EntityNormalizer()
    assert (
        normalizer.canonicalize(EntityType.METHOD, "ontology guided extraction")
        == "ontology guided extraction"
    )
    assert (
        normalizer.canonicalize(EntityType.METHOD, "ontology guided extractions")
        == "ontology guided extraction"
    )
    assert (
        normalizer.canonicalize(EntityType.DATASET, "ontology guided extractions")
        == "ontology guided extractions"
    )


class FakeExtractor:
    def __init__(self, extraction: RawExtraction) -> None:
        self.extraction = extraction

    def extract(self, paper: PreparedPaper) -> RawExtraction:
        return self.extraction


def _semantic_prepared_paper(paper_id: str = "paper-semantic") -> PreparedPaper:
    return prepare_paper(
        PaperRecord(
            paper_id=paper_id,
            title="Semantic normalization",
            abstract=(
                "We evaluate ontology-guided extraction and schema-constrained "
                "relation mining."
            ),
            source="test",
        )
    )


def _raw_extraction(
    paper_id: str,
    *,
    entities: list[RawEntityCandidate] | None = None,
    findings: list[RawFindingCandidate] | None = None,
    raw_response: str | None = None,
    provider_metadata: dict[str, object] | None = None,
) -> RawExtraction:
    return RawExtraction(
        paper_id=paper_id,
        mode=ExtractionMode.MOCK,
        model="fake-model",
        prompt_version="fake-v1",
        entities=entities or [],
        findings=findings or [],
        raw_response=raw_response,
        provider_metadata=provider_metadata or {},
    )


def test_pipeline_accepts_supported_finding_and_rejects_unsupported_sibling(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        findings=[
            RawFindingCandidate(
                finding_id="supported",
                claim_text="OntoExtract outperforms the baseline.",
                direction="outperforms",
                evidence_sentence=sample_prepared_paper.sentences[1].sentence_text,
                confidence=0.9,
            ),
            RawFindingCandidate(
                finding_id="unsupported",
                claim_text="The method is always superior.",
                direction="outperforms",
                evidence_sentence="The method is always superior.",
                confidence=0.8,
            ),
        ],
    )

    result = ExtractionPipeline().run(
        sample_prepared_paper,
        FakeExtractor(raw),
    )

    assert [finding.finding_id for finding in result.findings] == ["supported"]
    assert len(result.rejected_assertions) == 1
    assert result.rejected_assertions[0].reason_code == "evidence_not_found"
    assert result.run.mode is ExtractionMode.MOCK


def test_pipeline_rejects_raw_extraction_for_a_different_paper(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.pipeline import (
        ExtractionPipeline,
        RawExtractionPaperMismatchError,
    )

    raw = _raw_extraction(
        "paper-from-another-request",
        entities=[
            RawEntityCandidate(
                entity_id="foreign-method",
                entity_type="Method",
                mention="OntoExtract",
                evidence_sentence=sample_prepared_paper.sentences[0].sentence_text,
            )
        ],
    )

    with pytest.raises(RawExtractionPaperMismatchError):
        ExtractionPipeline().run(sample_prepared_paper, FakeExtractor(raw))


def test_pipeline_rejects_entity_mention_not_grounded_in_aligned_evidence(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        entities=[
            RawEntityCandidate(
                entity_id="hallucinated-method",
                entity_type="Method",
                mention="SecretGraph XL",
                evidence_sentence=sample_prepared_paper.sentences[0].sentence_text,
            )
        ],
    )

    result = ExtractionPipeline().run(sample_prepared_paper, FakeExtractor(raw))

    assert result.methods == []
    assert [rejection.reason_code for rejection in result.rejected_assertions] == [
        "evidence_not_supporting"
    ]


def test_pipeline_entity_grounding_tolerates_unicode_case_spacing_and_punctuation() -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    paper = prepare_paper(
        PaperRecord(
            paper_id="paper-unicode",
            title="Unicode grounding",
            abstract="We evaluate ＯＮＴＯ—Extract version 2 on the benchmark.",
            source="test",
        )
    )
    raw = _raw_extraction(
        paper.paper.paper_id,
        entities=[
            RawEntityCandidate(
                entity_id="grounded-method",
                entity_type="Method",
                mention="onto extract—version 2",
                evidence_sentence="We evaluate ＯＮＴＯ—Extract   version 2 on the benchmark.",
            )
        ],
    )

    result = ExtractionPipeline().run(paper, FakeExtractor(raw))

    assert [entity.entity_id for entity in result.methods] == ["grounded-method"]
    assert result.rejected_assertions == []


@pytest.mark.parametrize(
    "claim_text",
    [
        "An unrelated neural system obtains state of the art accuracy.",
        "OntoExtract outperforms the baseline by 9.9 percentage points.",
    ],
)
def test_pipeline_rejects_claim_not_supported_by_aligned_evidence(
    sample_prepared_paper: PreparedPaper,
    claim_text: str,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        findings=[
            RawFindingCandidate(
                finding_id="hallucinated-finding",
                claim_text=claim_text,
                evidence_sentence=sample_prepared_paper.sentences[1].sentence_text,
                confidence=0.9,
            )
        ],
    )

    result = ExtractionPipeline().run(sample_prepared_paper, FakeExtractor(raw))

    assert result.findings == []
    assert [rejection.reason_code for rejection in result.rejected_assertions] == [
        "evidence_not_supporting"
    ]


def test_pipeline_accepts_high_overlap_claim_with_all_numbers_grounded(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        findings=[
            RawFindingCandidate(
                finding_id="grounded-paraphrase",
                claim_text=(
                    "OntoExtract outperforms the baseline by 4.2 percentage points"
                ),
                evidence_sentence=sample_prepared_paper.sentences[1].sentence_text,
                confidence=0.9,
            )
        ],
    )

    result = ExtractionPipeline().run(sample_prepared_paper, FakeExtractor(raw))

    assert [finding.finding_id for finding in result.findings] == [
        "grounded-paraphrase"
    ]
    assert result.rejected_assertions == []


def test_pipeline_keeps_grounded_unconstrained_subject_object_triple(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    raw = RawExtraction(
        paper_id=sample_prepared_paper.paper.paper_id,
        mode=ExtractionMode.UNCONSTRAINED_LLM,
        model="fake-model",
        prompt_version="unconstrained-v1",
        findings=[
            RawFindingCandidate(
                finding_id="grounded-triple",
                claim_text="OntoExtract beats the baseline",
                evidence_sentence=sample_prepared_paper.sentences[1].sentence_text,
                confidence=0.5,
            )
        ],
    )

    result = ExtractionPipeline().run(sample_prepared_paper, FakeExtractor(raw))

    assert [finding.finding_id for finding in result.findings] == [
        "grounded-triple"
    ]
    assert result.rejected_assertions == []


def test_pipeline_accepts_closed_ontology_references_and_preserves_mentions(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    first_sentence = sample_prepared_paper.sentences[0].sentence_text
    second_sentence = sample_prepared_paper.sentences[1].sentence_text
    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        entities=[
            RawEntityCandidate(
                entity_id="method-1",
                entity_type="Method",
                mention="OntoExtract",
                evidence_sentence=first_sentence,
                confidence=0.9,
            ),
            RawEntityCandidate(
                entity_id="metric-1",
                entity_type="Metric",
                mention="F-1 score",
                evidence_sentence=first_sentence,
                confidence=0.8,
            ),
        ],
        findings=[
            RawFindingCandidate(
                finding_id="finding-1",
                claim_text="OntoExtract outperforms the baseline.",
                direction="outperforms",
                value=Decimal("4.2"),
                unit="percentage points",
                compared_with="method-1",
                metric_id="metric-1",
                evidence_sentence=second_sentence,
                confidence=0.95,
            )
        ],
    )

    result = ExtractionPipeline().run(
        sample_prepared_paper,
        FakeExtractor(raw),
    )

    assert result.methods[0].mention == "OntoExtract"
    assert result.methods[0].canonical_name == "ontoextract"
    assert result.metrics[0].mention == "F-1 score"
    assert result.metrics[0].canonical_name == "f1"
    assert result.findings[0].compared_with == "method-1"
    assert result.findings[0].metric_id == "metric-1"
    assert result.rejected_assertions == []


@pytest.mark.parametrize(
    ("finding", "expected_reason"),
    [
        (
            RawFindingCandidate(
                finding_id="unknown-ref",
                claim_text="OntoExtract outperforms the baseline.",
                compared_with="missing-method",
                evidence_sentence=(
                    "OntoExtract outperforms the baseline by 4.2 percentage points."
                ),
                confidence=0.9,
            ),
            "unknown_entity_ref",
        ),
        (
            RawFindingCandidate(
                finding_id="bad-confidence",
                claim_text="OntoExtract outperforms the baseline.",
                evidence_sentence=(
                    "OntoExtract outperforms the baseline by 4.2 percentage points."
                ),
                confidence=1.1,
            ),
            "schema_invalid",
        ),
    ],
)
def test_pipeline_rejects_invalid_findings_once(
    sample_prepared_paper: PreparedPaper,
    finding: RawFindingCandidate,
    expected_reason: str,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        findings=[finding],
    )

    result = ExtractionPipeline().run(
        sample_prepared_paper,
        FakeExtractor(raw),
    )

    assert result.findings == []
    assert len(result.rejected_assertions) == 1
    assert result.rejected_assertions[0].reason_code == expected_reason


def test_pipeline_rejects_ontology_invalid_entity_without_discarding_siblings(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    evidence = sample_prepared_paper.sentences[0].sentence_text
    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        entities=[
            RawEntityCandidate(
                entity_id="invalid",
                entity_type="Tool",
                mention="OntoExtract",
                evidence_sentence=evidence,
                confidence=0.9,
            ),
            RawEntityCandidate(
                entity_id="valid",
                entity_type="Method",
                mention="OntoExtract",
                evidence_sentence=evidence,
                confidence=0.9,
            ),
        ],
    )

    result = ExtractionPipeline().run(
        sample_prepared_paper,
        FakeExtractor(raw),
    )

    assert [entity.entity_id for entity in result.methods] == ["valid"]
    assert len(result.rejected_assertions) == 1
    assert result.rejected_assertions[0].reason_code == "ontology_invalid"


def test_pipeline_rejects_normalization_empty_entity_without_aborting_sibling(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    evidence = sample_prepared_paper.sentences[0].sentence_text
    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        entities=[
            RawEntityCandidate(
                entity_id="normalization-empty",
                entity_type="Method",
                mention=" !!! ",
                evidence_sentence=evidence,
                confidence=0.9,
            ),
            RawEntityCandidate(
                entity_id="valid-sibling",
                entity_type="Method",
                mention="OntoExtract",
                evidence_sentence=evidence,
                confidence=0.9,
            ),
        ],
    )

    result = ExtractionPipeline().run(
        sample_prepared_paper,
        FakeExtractor(raw),
    )

    assert [entity.entity_id for entity in result.methods] == ["valid-sibling"]
    assert len(result.rejected_assertions) == 1
    assert result.rejected_assertions[0].reason_code == "schema_invalid"
    assert result.rejected_assertions[0].raw_item["entity_id"] == "normalization-empty"


def test_mock_pipeline_accepts_evidence_backed_findings_for_all_sample_papers() -> None:
    from academic_kg.collection.sample import SamplePaperSource
    from academic_kg.extraction.mock import MockExtractor
    from academic_kg.extraction.pipeline import ExtractionPipeline

    project_root = Path(__file__).resolve().parents[2]
    papers = SamplePaperSource().load(project_root / "data" / "sample_abstracts.jsonl")

    results = [
        ExtractionPipeline().run(prepare_paper(paper), MockExtractor())
        for paper in papers
    ]

    assert [result.paper_id for result in results] == [
        "sample-001",
        "sample-002",
        "sample-003",
    ]
    assert [[finding.finding_id for finding in result.findings] for result in results] == [
        ["sample-001:finding:1"],
        ["sample-002:finding:1"],
        ["sample-003:finding:1"],
    ]
    assert all(
        finding.evidence
        for result in results
        for finding in result.findings
    )
    assert all(result.rejected_assertions == [] for result in results)


@pytest.mark.parametrize(
    ("reference_field", "referenced_type"),
    [
        ("compared_with", EntityType.METRIC),
        ("metric_id", EntityType.METHOD),
    ],
)
def test_pipeline_rejects_reference_to_wrong_entity_type(
    sample_prepared_paper: PreparedPaper,
    reference_field: str,
    referenced_type: EntityType,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    first_sentence = sample_prepared_paper.sentences[0].sentence_text
    reference_id = "wrong-type-reference"
    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        entities=[
            RawEntityCandidate(
                entity_id=reference_id,
                entity_type=referenced_type,
                mention="OntoExtract",
                evidence_sentence=first_sentence,
                confidence=0.9,
            )
        ],
        findings=[
            RawFindingCandidate(
                finding_id="finding-1",
                claim_text="OntoExtract outperforms the baseline.",
                evidence_sentence=sample_prepared_paper.sentences[1].sentence_text,
                confidence=0.9,
                **{reference_field: reference_id},
            )
        ],
    )

    result = ExtractionPipeline().run(
        sample_prepared_paper,
        FakeExtractor(raw),
    )

    assert len(result.rejected_assertions) == 1
    assert result.rejected_assertions[0].reason_code == "unknown_entity_ref"


def test_pipeline_records_only_first_failure_for_one_invalid_candidate(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        findings=[
            RawFindingCandidate(
                finding_id="multiply-invalid",
                claim_text="Unsupported claim.",
                direction="unsupported-direction",
                compared_with="missing-method",
                evidence_sentence="Unsupported claim.",
                confidence=1.1,
            )
        ],
    )

    result = ExtractionPipeline().run(
        sample_prepared_paper,
        FakeExtractor(raw),
    )

    assert len(result.rejected_assertions) == 1
    assert result.rejected_assertions[0].reason_code == "schema_invalid"


def test_pipeline_uses_supplied_batch_run_id_and_preserves_json_metadata(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        raw_response='{"entities": []}',
        provider_metadata={
            "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            "attempts": [{"raw_response": "{bad json"}],
        },
    )

    result = ExtractionPipeline().run(
        sample_prepared_paper,
        FakeExtractor(raw),
        run_id="batch-run-42",
    )

    assert result.run.run_id == "batch-run-42"
    assert result.raw_response == '{"entities": []}'
    assert result.provider_metadata["usage"] == {
        "prompt_tokens": 12,
        "completion_tokens": 4,
    }
    assert result.provider_metadata["attempts"] == [{"raw_response": "{bad json"}]
    assert result.provider_metadata["normalization"]["status"] == "disabled"
    assert "normalization" not in raw.provider_metadata
    serialized_result = result.model_dump(mode="json")
    assert serialized_result["provider_metadata"]["normalization"]["status"] == "disabled"


def test_pipeline_from_offline_settings_never_calls_embeddings(
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    sample_prepared_paper = _semantic_prepared_paper()
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        pytest.fail("disabled embeddings attempted an HTTP request")

    first_sentence = sample_prepared_paper.sentences[0].sentence_text
    pipeline = ExtractionPipeline.from_settings(
        Settings(_env_file=None, embedding_enabled=False),
        embedding_http_client=httpx.Client(
            transport=httpx.MockTransport(handler)
        ),
    )

    result = pipeline.run(
        sample_prepared_paper,
        FakeExtractor(
            _raw_extraction(
                sample_prepared_paper.paper.paper_id,
                entities=[
                    RawEntityCandidate(
                        entity_id="method-disabled-first",
                        entity_type="Method",
                        mention="Ontology-guided extraction",
                        evidence_sentence=first_sentence,
                    ),
                    RawEntityCandidate(
                        entity_id="method-disabled-second",
                        entity_type="Method",
                        mention="Schema-constrained relation mining",
                        evidence_sentence=first_sentence,
                    ),
                ],
            )
        ),
    )

    assert result.provider_metadata["normalization"]["status"] == "disabled"
    assert result.provider_metadata["normalization"]["request_count"] == 0
    assert request_count == 0


def test_pipeline_from_embedding_settings_records_semantic_match(
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    sample_prepared_paper = _semantic_prepared_paper()
    first_sentence = sample_prepared_paper.sentences[0].sentence_text
    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        entities=[
            RawEntityCandidate(
                entity_id="method-1",
                entity_type="Method",
                mention="Ontology-guided extraction",
                evidence_sentence=first_sentence,
            ),
            RawEntityCandidate(
                entity_id="method-2",
                entity_type="Method",
                mention="Schema-constrained relation mining",
                evidence_sentence=first_sentence,
            ),
        ],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        return httpx.Response(
            200,
            json={
                "model": "text-embedding-3-small",
                "data": [
                    {"index": 0, "embedding": [0.99, 0.01]},
                    {"index": 1, "embedding": [1.0, 0.0]},
                ],
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            },
        )

    pipeline = ExtractionPipeline.from_settings(
        Settings(
            _env_file=None,
            llm_api_key="fake-llm-key",
            embedding_enabled=True,
            embedding_api_key="fake-embedding-key",
            embedding_similarity_threshold=0.95,
        ),
        embedding_http_client=httpx.Client(
            transport=httpx.MockTransport(handler)
        ),
    )
    result = pipeline.run(
        sample_prepared_paper,
        FakeExtractor(raw),
    )

    assert result.methods[0].canonical_name == result.methods[1].canonical_name
    assert result.provider_metadata["normalization"]["status"] == "used"
    assert result.provider_metadata["normalization"]["provider"] == (
        "api.chatanywhere.tech"
    )
    serialized_result = result.model_dump(mode="json")
    assert "normalization" in serialized_result["provider_metadata"]
    assert "fake-llm-key" not in str(serialized_result)
    assert "fake-embedding-key" not in str(serialized_result)


def test_pipeline_reuses_normalization_and_embedding_cache_per_instance(
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    sample_prepared_paper = _semantic_prepared_paper("paper-001")
    second_paper = prepare_paper(
        PaperRecord(
            paper_id="paper-002",
            title="Schema-Constrained Mining",
            abstract=(
                "We evaluate ontology-guided extraction and schema-constrained "
                "relation mining."
            ),
            source="test",
        )
    )
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url.path == "/v1/embeddings"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 0, "embedding": [0.99, 0.01]},
                    {"index": 1, "embedding": [1.0, 0.0]},
                ],
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            },
        )

    settings = Settings(
        _env_file=None,
        embedding_enabled=True,
        embedding_api_key="fake-embedding-key",
        embedding_similarity_threshold=0.95,
    )
    pipeline = ExtractionPipeline.from_settings(
        settings,
        embedding_http_client=httpx.Client(
            transport=httpx.MockTransport(handler)
        ),
    )
    first_sentence = sample_prepared_paper.sentences[0].sentence_text
    first_result = pipeline.run(
        sample_prepared_paper,
        FakeExtractor(
            _raw_extraction(
                sample_prepared_paper.paper.paper_id,
                entities=[
                    RawEntityCandidate(
                        entity_id="method-1",
                        entity_type="Method",
                        mention="Ontology-guided extraction",
                        evidence_sentence=first_sentence,
                    ),
                    RawEntityCandidate(
                        entity_id="method-2",
                        entity_type="Method",
                        mention="Schema-constrained relation mining",
                        evidence_sentence=first_sentence,
                    ),
                ],
            )
        ),
    )
    second_result = pipeline.run(
        second_paper,
        FakeExtractor(
            _raw_extraction(
                second_paper.paper.paper_id,
                entities=[
                    RawEntityCandidate(
                        entity_id="method-3",
                        entity_type="Method",
                        mention="Schema-constrained relation mining",
                        evidence_sentence=second_paper.sentences[0].sentence_text,
                    )
                ],
            )
        ),
    )

    assert first_result.methods[0].canonical_name == "ontology-guided extraction"
    assert first_result.methods[1].canonical_name == "ontology-guided extraction"
    assert first_result.provider_metadata["normalization"]["request_count"] == 1
    assert first_result.provider_metadata["normalization"]["cache_hits"] == 0
    assert second_result.methods[0].canonical_name == "ontology-guided extraction"
    assert second_result.provider_metadata["normalization"]["request_count"] == 0
    assert second_result.provider_metadata["normalization"]["cache_hits"] == 2
    assert len(requests) == 1

    isolated_pipeline = ExtractionPipeline.from_settings(
        settings,
        embedding_http_client=httpx.Client(
            transport=httpx.MockTransport(handler)
        ),
    )
    isolated_result = isolated_pipeline.run(
        second_paper,
        FakeExtractor(
            _raw_extraction(
                second_paper.paper.paper_id,
                entities=[
                    RawEntityCandidate(
                        entity_id="method-4",
                        entity_type="Method",
                        mention="Schema-constrained relation mining",
                        evidence_sentence=second_paper.sentences[0].sentence_text,
                    ),
                    RawEntityCandidate(
                        entity_id="method-5",
                        entity_type="Method",
                        mention="Ontology-guided extraction",
                        evidence_sentence=second_paper.sentences[0].sentence_text,
                    ),
                ],
            )
        ),
    )

    assert isolated_result.methods[0].canonical_name == (
        "schema-constrained relation mining"
    )
    assert isolated_result.methods[1].canonical_name == (
        "schema-constrained relation mining"
    )
    assert isolated_result.provider_metadata["normalization"]["status"] == "used"
    assert isolated_result.provider_metadata["normalization"]["request_count"] == 1
    assert isolated_result.provider_metadata["normalization"]["cache_hits"] == 0
    assert len(requests) == 2


def test_pipeline_records_entity_id_for_semantic_timeout_warning(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    llm_api_key = "pipeline-timeout-llm-key-do-not-leak"
    api_key = "pipeline-timeout-api-key-do-not-leak"
    exception_secret = "pipeline-timeout-message-do-not-leak"
    first_sentence = sample_prepared_paper.sentences[0].sentence_text
    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        entities=[
            RawEntityCandidate(
                entity_id="method-first",
                entity_type="Method",
                mention="OntoExtract",
                evidence_sentence=first_sentence,
            ),
            RawEntityCandidate(
                entity_id="method-timeout",
                entity_type="Method",
                mention="SciERC",
                evidence_sentence=first_sentence,
            ),
        ],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        raise httpx.TimeoutException(exception_secret, request=request)

    pipeline = ExtractionPipeline.from_settings(
        Settings(
            _env_file=None,
            llm_api_key=llm_api_key,
            embedding_enabled=True,
            embedding_api_key=api_key,
        ),
        embedding_http_client=httpx.Client(
            transport=httpx.MockTransport(handler)
        ),
    )

    result = pipeline.run(sample_prepared_paper, FakeExtractor(raw))

    assert result.methods[1].canonical_name == "scierc"
    assert result.provider_metadata["normalization"]["status"] == "fallback"
    assert result.provider_metadata["normalization"]["warnings"] == [
        {"entity_id": "method-timeout", "category": "timeout"}
    ]
    assert result.provider_metadata["normalization"]["request_count"] == 1
    serialized_result = str(result.model_dump(mode="json"))
    assert llm_api_key not in serialized_result
    assert api_key not in serialized_result
    assert exception_secret not in serialized_result


def test_pipeline_falls_back_from_huge_embedding_integer_with_usage(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.pipeline import ExtractionPipeline

    llm_api_key = "pipeline-overflow-llm-key-do-not-leak"
    api_key = "pipeline-overflow-api-key-do-not-leak"
    response_secret = "pipeline-overflow-response-do-not-leak"
    first_sentence = sample_prepared_paper.sentences[0].sentence_text
    raw = _raw_extraction(
        sample_prepared_paper.paper.paper_id,
        entities=[
            RawEntityCandidate(
                entity_id="method-first",
                entity_type="Method",
                mention="OntoExtract",
                evidence_sentence=first_sentence,
            ),
            RawEntityCandidate(
                entity_id="method-overflow",
                entity_type="Method",
                mention="SciERC",
                evidence_sentence=first_sentence,
            ),
        ],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 0, "embedding": [10**400, 0]},
                    {"index": 1, "embedding": [1.0, 0.0]},
                ],
                "usage": {"prompt_tokens": 17, "total_tokens": 19},
                "debug": response_secret,
            },
        )

    pipeline = ExtractionPipeline.from_settings(
        Settings(
            _env_file=None,
            llm_api_key=llm_api_key,
            embedding_enabled=True,
            embedding_api_key=api_key,
        ),
        embedding_http_client=httpx.Client(
            transport=httpx.MockTransport(handler)
        ),
    )

    result = pipeline.run(sample_prepared_paper, FakeExtractor(raw))

    assert result.methods[1].canonical_name == "scierc"
    assert result.provider_metadata["normalization"] == {
        "status": "fallback",
        "provider": "api.chatanywhere.tech",
        "model": "text-embedding-3-small",
        "similarity_threshold": 0.86,
        "semantic_matches": 0,
        "cache_hits": 0,
        "request_count": 1,
        "prompt_tokens": 17,
        "total_tokens": 19,
        "warnings": [
            {"entity_id": "method-overflow", "category": "invalid_response"}
        ],
    }
    serialized_result = str(result.model_dump(mode="json"))
    assert llm_api_key not in serialized_result
    assert api_key not in serialized_result
    assert response_secret not in serialized_result


def test_pipeline_generates_uuid_run_id_when_not_supplied(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from uuid import UUID

    from academic_kg.extraction.pipeline import ExtractionPipeline

    raw = _raw_extraction(sample_prepared_paper.paper.paper_id)

    result = ExtractionPipeline().run(
        sample_prepared_paper,
        FakeExtractor(raw),
    )

    assert str(UUID(result.run.run_id)) == result.run.run_id
