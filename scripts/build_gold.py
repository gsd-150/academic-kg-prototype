"""Resolve human-written gold annotations into strict ResearchExtraction JSONL.

The annotation source (``data/gold_annotations.json``) records only what an
annotator can read off an abstract: entity type, the mention as written, and
the supporting sentence. This script resolves those into exact character
offsets and canonical names using the same preprocessing and normalisation the
pipeline uses, so gold and predictions are directly comparable.

Every annotation is verified against the same evidence checks the extraction
pipeline applies; an annotation that would be rejected as a prediction is
reported as an error instead of being written out.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "src"))

from academic_kg.extraction.evidence import (  # noqa: E402
    align_evidence,
    evidence_supports_claim,
    evidence_supports_mention,
)
from academic_kg.extraction.normalizer import EntityNormalizer  # noqa: E402
from academic_kg.extraction.ontology import (  # noqa: E402
    ONTOLOGY_VERSION,
    SCHEMA_VERSION,
)
from academic_kg.models import (  # noqa: E402
    EntityType,
    EvidenceSpan,
    ExtractionMode,
    ExtractionRun,
    Finding,
    PaperRecord,
    ResearchEntity,
    ResearchExtraction,
)
from academic_kg.preprocessing.sentences import prepare_paper  # noqa: E402


ANNOTATIONS = PROJECT_ROOT / "data" / "gold_annotations.json"
CORPUS = PROJECT_ROOT / "data" / "gold_corpus.jsonl"
OUTPUT = PROJECT_ROOT / "data" / "gold_expanded.jsonl"

COLLECTION = {
    EntityType.RESEARCH_PROBLEM: "research_problems",
    EntityType.METHOD: "methods",
    EntityType.DATASET: "datasets",
    EntityType.METRIC: "metrics",
}
GOLD_TIMESTAMP = datetime(2026, 8, 1, tzinfo=timezone.utc)


def _span(sentence: str, prepared, paper_id: str, where: str) -> EvidenceSpan:
    span = align_evidence(sentence, prepared)
    if span is None:
        raise ValueError(
            f"{paper_id}: {where}: evidence sentence does not match any "
            f"prepared sentence: {sentence[:70]!r}"
        )
    return span


def build() -> tuple[int, int, int]:
    papers = {
        record["paper_id"]: PaperRecord.model_validate(record)
        for record in (
            json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    annotations = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    normalizer = EntityNormalizer()
    extractions: list[ResearchExtraction] = []
    entity_total = 0
    finding_total = 0

    for item in annotations:
        paper_id = item["paper_id"]
        paper = papers[paper_id]
        prepared = prepare_paper(paper)
        collections: dict[str, list[ResearchEntity]] = {
            name: [] for name in COLLECTION.values()
        }
        mention_to_id: dict[str, str] = {}

        for index, raw in enumerate(item.get("entities", [])):
            entity_type = EntityType(raw["type"])
            mention = raw["mention"]
            span = _span(raw["evidence"], prepared, paper_id, f"entity {mention!r}")
            if not evidence_supports_mention(mention, span.sentence_text):
                raise ValueError(
                    f"{paper_id}: evidence does not support mention {mention!r}"
                )
            entity_id = f"{paper_id}:e{index}"
            entity = ResearchEntity(
                entity_id=entity_id,
                entity_type=entity_type,
                mention=mention,
                canonical_name=normalizer.canonicalize(entity_type, mention, entity_id),
                evidence=[span],
            )
            collections[COLLECTION[entity_type]].append(entity)
            mention_to_id.setdefault(mention, entity_id)
            entity_total += 1

        findings: list[Finding] = []
        for index, raw in enumerate(item.get("findings", [])):
            claim = raw["claim"]
            span = _span(raw["evidence"], prepared, paper_id, f"finding {claim[:40]!r}")
            if not evidence_supports_claim(claim, span.sentence_text):
                raise ValueError(
                    f"{paper_id}: evidence does not support claim {claim[:60]!r}"
                )
            for key in ("metric", "compared_with"):
                if raw.get(key) and raw[key] not in mention_to_id:
                    raise ValueError(
                        f"{paper_id}: finding {key} {raw[key]!r} is not an "
                        "annotated entity mention"
                    )
            findings.append(
                Finding(
                    finding_id=f"{paper_id}:f{index}",
                    claim_text=claim,
                    direction=raw.get("direction"),
                    value=raw.get("value"),
                    unit=raw.get("unit"),
                    metric_id=mention_to_id.get(raw["metric"]) if raw.get("metric") else None,
                    compared_with=(
                        mention_to_id.get(raw["compared_with"])
                        if raw.get("compared_with")
                        else None
                    ),
                    evidence=[span],
                    confidence=1.0,
                )
            )
            finding_total += 1

        extractions.append(
            ResearchExtraction(
                paper_id=paper_id,
                **collections,
                findings=findings,
                run=ExtractionRun(
                    run_id=f"gold:{paper_id}",
                    mode=ExtractionMode.MOCK,
                    model="human-annotation",
                    prompt_version="gold-v2",
                    ontology_version=ONTOLOGY_VERSION,
                    schema_version=SCHEMA_VERSION,
                    started_at=GOLD_TIMESTAMP,
                    completed_at=GOLD_TIMESTAMP,
                ),
            )
        )

    OUTPUT.write_text(
        "".join(item.model_dump_json() + "\n" for item in extractions),
        encoding="utf-8",
    )
    return len(extractions), entity_total, finding_total


if __name__ == "__main__":
    papers, entities, findings = build()
    print(f"gold built: {papers} papers | {entities} entities | {findings} findings")
