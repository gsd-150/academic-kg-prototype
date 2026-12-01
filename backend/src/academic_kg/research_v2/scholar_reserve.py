"""Build a revised reserve pool from individually checked Scholar records."""

import re
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from academic_kg.models import PaperRecord
from academic_kg.research_v2.core import digest, normalize, write_json, write_jsonl
from academic_kg.research_v2.data import (
    build_test_eligibility_queue, same_paper, select_split, validate_gold, verify_dataset,
)


def validate_review(paper: PaperRecord, row: dict) -> None:
    if paper.source != "google_scholar" or not paper.paper_id.strip() or not paper.title.strip():
        raise ValueError("expected a Google Scholar paper with an ID and title")
    if not paper.abstract.strip() or paper.year is None or not 2015 <= paper.year <= 2025:
        raise ValueError(f"missing abstract or out-of-range publication year: {paper.paper_id}")

    discovery = row["discovery"]
    result_url = urlsplit(discovery["result_url"])
    query = parse_qs(result_url.query).get("q", [""])[0]
    if (result_url.scheme != "https" or result_url.hostname != "scholar.google.com"
            or result_url.path != "/scholar" or not query.strip()
            or normalize(query) != normalize(discovery["query"])):
        raise ValueError(f"record the actual Google Scholar search URL and query: {paper.paper_id}")
    if type(discovery["rank"]) is not int or discovery["rank"] < 1 or not discovery["result_title"].strip():
        raise ValueError(f"record the title and position observed in the search results: {paper.paper_id}")
    date.fromisoformat(discovery["searched_on"])

    source = urlsplit(paper.source_url or "")
    version = row["version"]
    if (source.scheme != "https" or not source.hostname
            or re.match(r"^scholar\.google\.", source.hostname)
            or version["abstract_checked"] is not True
            or not version["publication_type"].strip() or not version["venue_or_repository"].strip()
            or not version["basis"].strip()):
        raise ValueError(f"record the checked version and official abstract URL: {paper.paper_id}")

    classification = row["classification"]
    fields = ("subtopic", "target", "setting", "approach", "evaluation", "inclusion_reason", "evidence")
    if any(not classification[field].strip() for field in fields):
        raise ValueError(f"incomplete classification: {paper.paper_id}")
    if normalize(classification["evidence"]) not in normalize(paper.abstract):
        raise ValueError(f"classification evidence must appear in the abstract: {paper.paper_id}")


def prepare_scholar_reserve(parent: Path, reviewed_rows: list[dict], dev_gold: dict, out: Path):
    papers, previous = verify_dataset(parent)
    dev = select_split(papers, previous, "dev")
    validate_gold(dev_gold, dev)
    quotas = {topic: counts[1] for topic, counts in previous["quotas"].items()}
    counts = Counter(row["topic"] for row in reviewed_rows)
    if dict(counts) != quotas:
        raise ValueError(f"reserve quotas require {quotas}; received {dict(counts)}")

    new_papers, new_entries = [], []
    for row in reviewed_rows:
        paper = PaperRecord.model_validate(row["paper"])
        validate_review(paper, row)
        duplicate = next((other for other in papers + new_papers if same_paper(paper, other)), None)
        if duplicate is not None:
            raise ValueError(f"resolve duplicate {paper.paper_id} / {duplicate.paper_id} before replacing reserve")
        new_papers.append(paper)
        new_entries.append({
            "paper_id": paper.paper_id, "paper_sha256": digest(paper.model_dump()),
            "split": "test", "topic": row["topic"], "queries": [row["discovery"]["query"]],
            "discovery": row["discovery"], "version_review": row["version"],
            "classification": row["classification"],
        })

    data = [p.model_dump() for p in dev + new_papers]
    manifest = {
        "version": "kg-v2-scholar-reserve-1", "seed": previous["seed"], "quotas": previous["quotas"],
        "parent_manifest_sha256": digest(previous), "development_gold_sha256": digest(dev_gold),
        "reviewed_reserve_sha256": digest(reviewed_rows), "papers_sha256": digest(data),
        "pilot_ids": previous["pilot_ids"],
        "entries": [e for e in previous["entries"] if e["split"] == "dev"] + new_entries,
    }
    if out.exists():
        raise FileExistsError(f"reserve output already exists: {out}")
    draft = out.with_name(f".{out.name}.{uuid4().hex}.tmp")
    draft.mkdir(parents=True)
    try:
        write_jsonl(draft / "papers.jsonl", data)
        write_json(draft / "split_manifest.json", manifest)
        checked_papers, checked_manifest = verify_dataset(draft)
        write_json(draft / "test_eligibility.draft.json", build_test_eligibility_queue(checked_papers, checked_manifest))
        draft.rename(out)
    finally:
        if draft.exists():
            for filename in ("papers.jsonl", "split_manifest.json", "test_eligibility.draft.json"):
                (draft / filename).unlink(missing_ok=True)
            draft.rmdir()
    return manifest
