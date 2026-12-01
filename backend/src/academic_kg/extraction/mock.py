from academic_kg.models import (
    Direction,
    EntityType,
    ExtractionMode,
    PreparedPaper,
    RawEntityCandidate,
    RawExtraction,
    RawFindingCandidate,
)


_SAMPLE_CANDIDATES: dict[
    str,
    tuple[list[RawEntityCandidate], list[RawFindingCandidate]],
] = {
    "sample-001": (
        [
            RawEntityCandidate(
                entity_id="sample-001:method:0",
                entity_type=EntityType.METHOD,
                mention="ontology-guided scientific relation extraction system",
                evidence_sentence="We introduce an ontology-guided scientific relation extraction system.",
                confidence=1.0,
            ),
            RawEntityCandidate(
                entity_id="sample-001:metric:1",
                entity_type=EntityType.METRIC,
                mention="F1",
                evidence_sentence="It improves F1 by 4.2 points over a lexical baseline.",
                confidence=1.0,
            ),
            RawEntityCandidate(
                entity_id="sample-001:method:baseline",
                entity_type=EntityType.METHOD,
                mention="lexical baseline",
                evidence_sentence="It improves F1 by 4.2 points over a lexical baseline.",
                confidence=1.0,
            ),
        ],
        [
            RawFindingCandidate(
                finding_id="sample-001:finding:1",
                claim_text="It improves F1 by 4.2 points over a lexical baseline.",
                direction=Direction.INCREASE,
                value="4.2",
                unit="points",
                compared_with="sample-001:method:baseline",
                metric_id="sample-001:metric:1",
                evidence_sentence="It improves F1 by 4.2 points over a lexical baseline.",
                confidence=1.0,
            )
        ],
    ),
    "sample-002": (
        [
            RawEntityCandidate(
                entity_id="sample-002:method:0",
                entity_type=EntityType.METHOD,
                mention="knowledge-graph completion method",
                evidence_sentence="Our knowledge-graph completion method is evaluated on FB15k-237.",
                confidence=1.0,
            ),
            RawEntityCandidate(
                entity_id="sample-002:dataset:0",
                entity_type=EntityType.DATASET,
                mention="FB15k-237",
                evidence_sentence="Our knowledge-graph completion method is evaluated on FB15k-237.",
                confidence=1.0,
            ),
            RawEntityCandidate(
                entity_id="sample-002:metric:1",
                entity_type=EntityType.METRIC,
                mention="MRR",
                evidence_sentence="It achieves an MRR of 0.412, exceeding the comparator by 0.031.",
                confidence=1.0,
            ),
        ],
        [
            RawFindingCandidate(
                finding_id="sample-002:finding:1",
                claim_text="It achieves an MRR of 0.412, exceeding the comparator by 0.031.",
                direction=Direction.OUTPERFORMS,
                value="0.031",
                metric_id="sample-002:metric:1",
                evidence_sentence="It achieves an MRR of 0.412, exceeding the comparator by 0.031.",
                confidence=1.0,
            )
        ],
    ),
    "sample-003": (
        [
            RawEntityCandidate(
                entity_id="sample-003:method:0",
                entity_type=EntityType.METHOD,
                mention="provenance-aware literature-mining system",
                evidence_sentence="We present a provenance-aware literature-mining system.",
                confidence=1.0,
            ),
            RawEntityCandidate(
                entity_id="sample-003:metric:1",
                entity_type=EntityType.METRIC,
                mention="evidence coverage",
                evidence_sentence="The system reports evidence coverage of 92% across extracted scientific claims.",
                confidence=1.0,
            ),
        ],
        [
            RawFindingCandidate(
                finding_id="sample-003:finding:1",
                claim_text="The system reports evidence coverage of 92% across extracted scientific claims.",
                direction=Direction.NOT_REPORTED,
                value="92",
                unit="%",
                metric_id="sample-003:metric:1",
                evidence_sentence="The system reports evidence coverage of 92% across extracted scientific claims.",
                confidence=1.0,
            )
        ],
    ),
}


class MockExtractor:
    """Return fixed, traceable candidates for the bundled sample papers."""

    def extract(self, paper: PreparedPaper) -> RawExtraction:
        entities, findings = _SAMPLE_CANDIDATES.get(paper.paper.paper_id, ([], []))
        return RawExtraction(
            paper_id=paper.paper.paper_id,
            mode=ExtractionMode.MOCK,
            model="deterministic-mock",
            prompt_version="mock-v1",
            entities=entities,
            findings=findings,
        )
