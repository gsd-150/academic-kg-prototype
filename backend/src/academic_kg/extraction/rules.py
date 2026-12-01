import re
from decimal import Decimal

from academic_kg.models import (
    Direction,
    EntityType,
    ExtractionMode,
    PreparedPaper,
    RawEntityCandidate,
    RawExtraction,
    RawFindingCandidate,
)


_PROBLEM_RE = re.compile(r"\bwe\s+(?:study|investigate|address)\s+(?P<mention>[^.?!]+)", re.IGNORECASE)
_METHOD_INTRO_RE = re.compile(
    r"\bwe\s+(?:propose|introduce)\s+(?P<mention>.+?)(?:\s+for\b|[.?!]|$)",
    re.IGNORECASE,
)
_METHOD_OUR_RE = re.compile(r"\bour\s+(?P<mention>method|model)\b", re.IGNORECASE)
_DATASET_EVALUATE_RE = re.compile(
    r"\bevaluat(?:e|ed)\s+on\s+(?P<mention>.+?)(?:\s+using\b|\s+with\b|[.?!]|$)",
    re.IGNORECASE,
)
_DATASET_USING_RE = re.compile(r"^using\s+the\s+(?P<mention>.+?)\s+dataset\b", re.IGNORECASE)
_METRIC_RE = re.compile(r"\b(?:F1|precision|recall|accuracy|MRR|Hits@(?:k|\d+))\b", re.IGNORECASE)
_FINDING_RE = re.compile(r"\b(?P<cue>outperform\w*|improve\w*|increase\w*|decrease\w*|achieve\w*)\b", re.IGNORECASE)
_VALUE_RE = re.compile(
    r"\b(?:by\s+)?(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>percentage points|points|percent|%)(?=\s|[.,;!?]|$)",
    re.IGNORECASE,
)


def _candidate_id(paper_id: str, kind: str, index: int) -> str:
    return f"{paper_id}:{kind}:{index}"


def _finding_direction(cue: str) -> Direction:
    normalized = cue.lower()
    if normalized.startswith("outperform"):
        return Direction.OUTPERFORMS
    if normalized.startswith("decrease"):
        return Direction.DECREASE
    if normalized.startswith(("improve", "increase")):
        return Direction.INCREASE
    return Direction.NOT_REPORTED


class RuleExtractor:
    """Extract only candidates supported by compact, inspectable text patterns."""

    def extract(self, paper: PreparedPaper) -> RawExtraction:
        entities: list[RawEntityCandidate] = []
        findings: list[RawFindingCandidate] = []
        paper_id = paper.paper.paper_id

        for sentence in paper.sentences:
            text = sentence.sentence_text
            for entity_type, pattern in (
                (EntityType.RESEARCH_PROBLEM, _PROBLEM_RE),
                (EntityType.METHOD, _METHOD_INTRO_RE),
                (EntityType.METHOD, _METHOD_OUR_RE),
                (EntityType.DATASET, _DATASET_EVALUATE_RE),
                (EntityType.DATASET, _DATASET_USING_RE),
            ):
                for match in pattern.finditer(text):
                    entities.append(
                        RawEntityCandidate(
                            entity_id=_candidate_id(paper_id, "entity", len(entities)),
                            entity_type=entity_type,
                            mention=match.group("mention").strip(),
                            evidence_sentence=text,
                            confidence=0.5,
                        )
                    )

            for match in _METRIC_RE.finditer(text):
                entities.append(
                    RawEntityCandidate(
                        entity_id=_candidate_id(paper_id, "entity", len(entities)),
                        entity_type=EntityType.METRIC,
                        mention=match.group(0),
                        evidence_sentence=text,
                        confidence=0.5,
                    )
                )

            for match in _FINDING_RE.finditer(text):
                value_match = _VALUE_RE.search(text)
                findings.append(
                    RawFindingCandidate(
                        finding_id=_candidate_id(paper_id, "finding", len(findings)),
                        claim_text=text,
                        direction=_finding_direction(match.group("cue")),
                        value=Decimal(value_match.group("value")) if value_match else None,
                        unit=value_match.group("unit") if value_match else None,
                        evidence_sentence=text,
                        confidence=0.5,
                    )
                )

        return RawExtraction(
            paper_id=paper_id,
            mode=ExtractionMode.RULE,
            model="conservative-rules",
            prompt_version="rules-v1",
            entities=entities,
            findings=findings,
        )
