"""Shared contract and deterministic replay, with no access to gold labels."""

import hashlib
import json
import re
import unicodedata
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from academic_kg.extraction.evidence import align_evidence, evidence_supports_mention
from academic_kg.models import EvidenceSpan, PaperRecord, PreparedPaper
from academic_kg.preprocessing.sentences import prepare_paper

TYPES = ("Method", "Dataset", "Metric")
CONDITIONS = {"E0": ("E0", False), "E1": ("E1", False),
              "E2": ("E0", True), "E3": ("E1", True)}
LEGACY_REPLAY_VERSION = "kg-v2-replay-2"
REPLAY_VERSION = "kg-v2-replay-3-adjacent-spans"
STRUCTURED_HEADINGS_REPLAY_VERSION = "kg-v2-replay-2-structured-headings"
NORMALIZATION_VERSION = "nfkc-whitespace-casefold-v1"
STRUCTURED_HEADING = re.compile(
    r"^(?i:(?:Abstract\s+)?"
    r"(?P<label>Background|Context|Objectives?|Aims?|Methods?|Results?|Conclusions?))"
    r"(?:\s*:\s*|\s+)(?P<prose>[A-Z].+)$"
)


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value)).strip().casefold()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class CandidatePrediction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    entity_id: str
    entity_type: Literal["Method", "Dataset", "Metric"]
    mention: str
    evidence_sentence: str

    @field_validator("entity_id", "mention", "evidence_sentence")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("field must be nonempty")
        return value


class ResponseContract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    entities: list[CandidatePrediction]


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: str = "kg-v2-1"
    seed: int = 20261028
    bootstrap_samples: int = Field(default=10000, ge=100)
    max_abstract_chars: int = Field(default=16000, gt=0)
    max_output_tokens: int = Field(default=2048, gt=0)
    max_requests: int = Field(default=20, ge=0)
    # Stop before the next request once the observed total reaches this cap.
    # An in-flight response may exceed it; this is not a provider billing cap.
    observed_token_stop: int = Field(default=100000, gt=0)
    timeout_seconds: float = Field(default=60.0, gt=0)
    temperature: float = 0.0
    thinking_mode: Literal["enabled", "disabled"] | None = None
    transport_retries: Literal[0] = 0
    format_repairs: Literal[1] = 1
    concurrency: Literal[1] = 1
    date_from: str = "2015-01-01"
    date_to: str = "2025-12-31"
    gliner_status: Literal["pending", "included", "not_adopted"] = "pending"
    gliner_reason: str = "Development compatibility/resource assessment pending."


def parse_envelope(content: str) -> list:
    body = json.loads(content)
    if not isinstance(body, dict) or set(body) != {"entities"} or not isinstance(body["entities"], list):
        raise ValueError("response must contain exactly an entities list")
    return body["entities"]


def align_candidate_evidence(
    quote: str, paper: PreparedPaper, *, allow_structured_headings: bool = False,
    allow_adjacent_spans: bool = True,
) -> tuple[EvidenceSpan | None, str | None]:
    exact = align_evidence(quote, paper)
    if exact is not None:
        return exact, "exact"

    normalized_quote = " ".join(quote.split())
    if not normalized_quote:
        return None, None
    if not allow_structured_headings:
        if allow_adjacent_spans:
            for first, second in pairwise(paper.sentences):
                start, end = first.start_char, second.end_char
                text = " ".join(paper.paper.abstract[start:end].split())
                if text == normalized_quote:
                    return EvidenceSpan(sentence_text=text, sentence_index=first.sentence_index,
                                        start_char=start, end_char=end), "adjacent_spans_exact"
        return None, None

    # A single heading-like first word can be ordinary prose. Require distinct
    # section labels and keep the original complete source span in the audit.
    labels = set()
    matches = []
    for span in paper.sentences:
        heading = STRUCTURED_HEADING.fullmatch(span.sentence_text)
        if heading is None:
            continue
        labels.add(heading["label"].casefold().rstrip("s"))
        if normalized_quote == heading["prose"]:
            matches.append(span)
    if len(labels) >= 2 and len(matches) == 1:
        return matches[0], "structured_heading_omitted"
    return None, None


def audit_candidates(
    paper: PaperRecord, raw_candidates: list, *, allow_structured_headings: bool = False,
    allow_adjacent_spans: bool = True,
) -> list[dict]:
    """Validate every candidate before optional filtering, preserving bad items.

    Alignment compares complete source spans after collapsing whitespace.
    Mention containment reuses legacy NFKC/case/punctuation/token boundaries.
    Neither is a semantic type or entailment check.
    """
    prepared = prepare_paper(paper, join_author_year_citations=True)
    ids = Counter(x.get("entity_id") for x in raw_candidates
                  if isinstance(x, dict) and isinstance(x.get("entity_id"), str))
    audits = []
    for index, raw in enumerate(raw_candidates):
        row = {"candidate_id": f"c{index:05d}", "raw": raw, "structural_valid": False,
               "rejection_reasons": [], "evidence_aligned": False,
               "mention_supported": False, "aligned_span": None, "evidence_alignment_mode": None,
               "normalized_mention": None, "normalized_evidence": None}
        try:
            candidate = CandidatePrediction.model_validate(raw)
        except ValueError:
            row["rejection_reasons"] = ["invalid_candidate_schema"]
            audits.append(row)
            continue
        if ids[candidate.entity_id] != 1:
            row["rejection_reasons"] = ["duplicate_entity_id"]
            audits.append(row)
            continue
        row["structural_valid"] = True
        row["normalized_mention"] = normalize(candidate.mention)
        row["normalized_evidence"] = re.sub(r"\s+", " ", candidate.evidence_sentence).strip()
        span, alignment_mode = align_candidate_evidence(
            candidate.evidence_sentence, prepared, allow_structured_headings=allow_structured_headings,
            allow_adjacent_spans=allow_adjacent_spans,
        )
        row["evidence_aligned"] = span is not None
        row["aligned_span"] = span.model_dump() if span else None
        row["evidence_alignment_mode"] = alignment_mode
        row["mention_supported"] = evidence_supports_mention(candidate.mention, candidate.evidence_sentence)
        if not span:
            row["rejection_reasons"].append("evidence_sentence_not_aligned")
        if not row["mention_supported"]:
            row["rejection_reasons"].append("mention_not_in_cited_sentence")
        audits.append(row)
    return audits


def retained(row: dict, filtered: bool) -> bool:
    return row["structural_valid"] and (not filtered or not row["rejection_reasons"])


def entity_keys(audits: list[dict], filtered: bool) -> set[tuple[str, str]]:
    return {(r["raw"]["entity_type"], r["normalized_mention"])
            for r in audits if retained(r, filtered)}


def load_papers(path: Path) -> list[PaperRecord]:
    papers = [PaperRecord.model_validate(row) for row in read_jsonl(path)]
    if not papers or len({p.paper_id for p in papers}) != len(papers):
        raise ValueError("papers must be nonempty with unique IDs")
    if any(not p.abstract.strip() for p in papers):
        raise ValueError("empty abstract")
    return papers
