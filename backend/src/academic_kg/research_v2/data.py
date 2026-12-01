"""Reproducible quota sampling, blind annotation packets and freeze checks."""

import random
import re
from collections import Counter
from datetime import date
from pathlib import Path

from rapidfuzz.fuzz import ratio

from academic_kg.models import PaperRecord
from academic_kg.preprocessing.sentences import prepare_paper
from academic_kg.research_v2.core import (
    TYPES, digest, normalize, read_json, read_jsonl, write_json, write_jsonl,
)

QUOTAS = {"software defect prediction": (10, 24),
          "automated test generation": (10, 23),
          "software fault localization": (10, 23)}
FORMAL_TEST_QUOTAS = {"software defect prediction": 14,
                      "automated test generation": 13,
                      "software fault localization": 13}


def preliminary_eligibility(paper: PaperRecord, topic: str) -> bool:
    """Conservative topic screen, not a substitute for human source review."""
    patterns = {"software defect prediction": r"\b(defect|fault|bug|buggy)\b",
                "automated test generation": r"\b(test|tests|testing)\b",
                "software fault localization": r"\bfault locali[sz]ation\b"}
    if topic not in patterns:
        return True
    title = normalize(paper.title)
    words = re.findall(r"[a-z]+", normalize(paper.abstract))
    english_function_words = {"the", "and", "is", "of", "to", "in", "for", "with", "on", "that", "we", "as",
                              "by", "are", "from", "this", "a", "an", "it", "be", "can", "or", "which",
                              "was", "were", "not", "our", "has", "have", "these", "its", "at", "also"}
    english_signal = sum(w in english_function_words for w in words) / max(1, len(words))
    return (not re.search(r"\b(retracted|retraction)\b", title)
            and re.search(patterns[topic], title) is not None
            and re.search(r"\b(software|program|programs|code|commit|bug|bugs)\b", normalize(paper.abstract)) is not None
            and english_signal >= .10
            and sum(c.isascii() for c in paper.title) / max(1, len(paper.title)) >= .9)


def same_paper(a: PaperRecord, b: PaperRecord) -> bool:
    def doi(p):
        return normalize(p.doi or "").removeprefix("https://doi.org/").removeprefix("doi:").strip()
    return (a.paper_id == b.paper_id or (bool(doi(a)) and doi(a) == doi(b))
            or normalize(a.title) == normalize(b.title)
            or normalize(a.abstract) == normalize(b.abstract)
            or ratio(normalize(a.abstract), normalize(b.abstract), score_cutoff=90) >= 90)


def prepare_dataset(candidates: list[dict], old_papers: list[PaperRecord], out: Path,
                    seed: int = 20261028, quotas: dict | None = None, reserved_pilot_ids=None):
    quotas = quotas or QUOTAS
    reserved = set(reserved_pilot_ids or [])
    rows, excluded = [], []
    for raw in candidates:
        paper = PaperRecord.model_validate(raw["paper"])
        if raw["topic"] not in quotas:
            raise ValueError("unregistered topic")
        if not paper.title.strip() or not paper.abstract.strip() or not paper.source_url:
            excluded.append({"paper_id": paper.paper_id, "reason": "missing_text_or_source"})
            continue
        if not preliminary_eligibility(paper, raw["topic"]):
            excluded.append({"paper_id": paper.paper_id, "reason": "preliminary_topic_title_screen_failed"})
            continue
        if any(same_paper(paper, old) for old in old_papers):
            excluded.append({"paper_id": paper.paper_id, "reason": "overlap_old_corpus"})
            continue
        rows.append((paper, raw))
    # Connected components prevent transitive versions leaking between splits.
    parents = list(range(len(rows)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for i in range(len(rows)):
        for j in range(i):
            if same_paper(rows[i][0], rows[j][0]):
                parents[find(i)] = find(j)
    groups = {}
    for i, pair in enumerate(rows):
        groups.setdefault(find(i), []).append(pair)
    pools = {topic: [] for topic in quotas}
    priority = list(quotas)
    duplicates = []
    for group in groups.values():
        group.sort(key=lambda pair: (pair[0].paper_id not in reserved, priority.index(pair[1]["topic"]), pair[0].paper_id))
        paper, raw = group[0]
        all_queries = sorted({query for _, r in group for query in r.get("queries", [r["topic"]])})
        pools[raw["topic"]].append((paper, all_queries))
        duplicates.append({"representative": paper.paper_id, "members": [p.paper_id for p, _ in group],
                           "queries": all_queries})
    shortage = {topic: {"available": len(pools[topic]), "required": sum(q)}
                for topic, q in quotas.items() if len(pools[topic]) < sum(q)}
    if shortage:
        raise ValueError(f"insufficient candidate pool; revise collection before experiments: {shortage}")
    rng = random.Random(seed)
    selected, entries = [], []
    available = {p.paper_id for pool in pools.values() for p, _ in pool}
    if not reserved <= available:
        raise ValueError("reserved pilot IDs absent or merged; resolve versions before resampling")
    for topic, (dev_n, test_n) in quotas.items():
        pool = sorted(pools[topic], key=lambda pair: pair[0].paper_id)
        rng.shuffle(pool)
        reserved_rows = [pair for pair in pool if pair[0].paper_id in reserved]
        if len(reserved_rows) > dev_n:
            raise ValueError("development quota cannot hold reserved pilot")
        pool = reserved_rows + [pair for pair in pool if pair[0].paper_id not in reserved]
        for i, (paper, queries) in enumerate(pool[:dev_n + test_n]):
            selected.append(paper)
            entries.append({"paper_id": paper.paper_id, "topic": topic, "queries": queries,
                            "split": "dev" if i < dev_n else "test", "paper_sha256": digest(paper.model_dump())})
    # A fixed round-robin subset includes all three topics without inspecting outputs.
    dev_by_topic = {t: sorted(e["paper_id"] for e in entries if e["topic"] == t and e["split"] == "dev") for t in quotas}
    pilot = []
    for index in range(max(len(v) for v in dev_by_topic.values())):
        for topic in quotas:
            if index < len(dev_by_topic[topic]) and len(pilot) < 5:
                pilot.append(dev_by_topic[topic][index])
    if reserved:
        if len(reserved) != 5:
            raise ValueError("exactly five reserved pilot IDs required")
        pilot = sorted(reserved)
    manifest = {"version": "kg-v2-split-1", "seed": seed, "quotas": quotas,
                "candidate_pool_sha256": digest(candidates), "old_corpus_sha256": digest([p.model_dump() for p in old_papers]),
                "dedup": "DOI/source ID/title/abstract exact or RapidFuzz normalized Indel similarity >= 90; transitive components",
                "eligibility_screen": "kg-v2-topic-title-2; English function-word signal >= 0.10; human source review still pending",
                "papers_sha256": digest([p.model_dump() for p in selected]),
                "pilot_ids": pilot, "entries": entries, "groups": duplicates, "excluded": excluded}
    out.mkdir(parents=True, exist_ok=False)
    write_jsonl(out / "papers.jsonl", [p.model_dump() for p in selected])
    write_json(out / "split_manifest.json", manifest)
    for split in ("pilot", "dev", "test"):
        ids = set(pilot if split == "pilot" else [e["paper_id"] for e in entries if e["split"] == split])
        packet = annotation_packet([p for p in selected if p.paper_id in ids])
        write_json(out / f"annotations_{split}.draft.json", packet)
    return manifest


def annotation_packet(papers: list[PaperRecord]) -> dict:
    return {"schema_version": "kg-v2-gold-1", "annotation_guide_version": "kg-v2-guide-draft-1",
            "human_confirmed": False, "annotator": "", "annotation_date": "",
            "ai_assistance": "Packet and sentence positions prepared by AI; entity judgments pending human annotation.",
            "papers": [{"paper_id": p.paper_id, "abstract_sha256": digest(p.abstract),
                        "reviewed": False, "entities": [], "boundary_notes": ""} for p in papers]}


def validate_gold(gold: dict, papers: list[PaperRecord], *, require_human=True):
    ids = {p.paper_id for p in papers}
    records = gold.get("papers", [])
    if len(records) != len(ids) or {r["paper_id"] for r in records} != ids:
        raise ValueError("gold must cover exactly every planned paper once, including empty annotations")
    if require_human:
        if gold.get("human_confirmed") is not True or not gold.get("annotator", "").strip():
            raise ValueError("gold requires explicit human confirmation and named annotator")
        date.fromisoformat(gold.get("annotation_date", ""))
        if not gold.get("annotation_guide_version") or "ai_assistance" not in gold:
            raise ValueError("annotation provenance required")
    sources = {p.paper_id: p for p in papers}
    for record in records:
        paper = sources[record["paper_id"]]
        if record.get("abstract_sha256") != digest(paper.abstract):
            raise ValueError("gold refers to a different abstract")
        if require_human and record.get("reviewed") is not True:
            raise ValueError("each abstract must be explicitly reviewed, including empty lists")
        sentence_ranges = {(s.start_char, s.end_char) for s in prepare_paper(paper).sentences}
        seen = set()
        for entity in record["entities"]:
            if entity["entity_type"] not in TYPES or not entity["mention"].strip():
                raise ValueError("invalid gold entity")
            key = (entity["entity_type"], normalize(entity["mention"]))
            if key in seen:
                raise ValueError("merge repeated mentions into one gold entity and retain all occurrences")
            seen.add(key)
            if not entity.get("occurrences"):
                raise ValueError("gold entities need source occurrences")
            occurrence_keys = set()
            for occurrence in entity["occurrences"]:
                start, end = occurrence["start_char"], occurrence["end_char"]
                ss, se = occurrence["sentence_start"], occurrence["sentence_end"]
                if not all(type(v) is int for v in (start, end, ss, se)):
                    raise ValueError("offsets must be integer character positions")
                if (start, end) in occurrence_keys:
                    raise ValueError("duplicate occurrence positions")
                occurrence_keys.add((start, end))
                if not 0 <= ss <= start < end <= se <= len(paper.abstract):
                    raise ValueError("invalid source offsets")
                source_mention = occurrence.get("source_mention", entity["mention"])
                if (ss, se) not in sentence_ranges or paper.abstract[start:end] != source_mention or normalize(source_mention) != normalize(entity["mention"]):
                    raise ValueError("gold mention or evidence offsets do not match source")
    return gold


def verify_dataset(root: Path):
    papers = [PaperRecord.model_validate(p) for p in read_jsonl(root / "papers.jsonl")]
    manifest = read_json(root / "split_manifest.json")
    if digest([p.model_dump() for p in papers]) != manifest["papers_sha256"]:
        raise ValueError("dataset checksum mismatch")
    entries = manifest["entries"]
    ids = [p.paper_id for p in papers]
    if len(set(ids)) != len(ids) or Counter(ids) != Counter(e["paper_id"] for e in entries):
        raise ValueError("split IDs must cover each paper exactly once")
    if any(e["split"] not in {"dev", "test"} for e in entries):
        raise ValueError("invalid split")
    by_id = {p.paper_id: p for p in papers}
    for entry in entries:
        if entry["paper_sha256"] != digest(by_id[entry["paper_id"]].model_dump()):
            raise ValueError("per-paper manifest checksum mismatch")
        if entry["topic"] not in manifest["quotas"]:
            raise ValueError("unknown manifest topic")
    for topic, quota in manifest["quotas"].items():
        actual = [sum(e["topic"] == topic and e["split"] == split for e in entries) for split in ("dev", "test")]
        if actual != list(quota):
            raise ValueError("manifest quota counts do not match planned split")
    if len(set(manifest["pilot_ids"])) != len(manifest["pilot_ids"]) or not set(manifest["pilot_ids"]) <= {e["paper_id"] for e in entries if e["split"] == "dev"}:
        raise ValueError("pilot must be a unique subset of development")
    return papers, manifest


def select_split(papers, manifest, split):
    ids = set(manifest["pilot_ids"] if split == "pilot" else
              [e["paper_id"] for e in manifest["entries"] if e["split"] == split])
    return [p for p in papers if p.paper_id in ids]


def prepare_development_annotation(papers, manifest, pilot_gold: dict):
    """Carry confirmed pilot rows into a blind development annotation packet."""
    pilot = select_split(papers, manifest, "pilot")
    dev = select_split(papers, manifest, "dev")
    validate_gold(pilot_gold, pilot)
    pilot_by_id = {row["paper_id"]: row for row in pilot_gold["papers"]}
    remaining = [paper for paper in dev if paper.paper_id not in pilot_by_id]
    ordered = pilot + remaining
    packet = annotation_packet(ordered)
    packet.update(
        annotator=pilot_gold["annotator"],
        annotation_guide_version="kg-v2-guide-draft-2",
        ai_assistance="The five human-confirmed pilot records were imported. AI prepared the interface, sources and offsets.",
        imported_pilot={
            "paper_ids": [paper.paper_id for paper in pilot],
            "annotation_date": pilot_gold["annotation_date"],
            "annotation_guide_version": pilot_gold["annotation_guide_version"],
            "packet_sha256": digest(pilot_gold),
        },
    )
    packet["papers"] = [pilot_by_id.get(row["paper_id"], row) for row in packet["papers"]]
    validate_gold(packet, ordered, require_human=False)
    return ordered, packet


def build_test_eligibility_queue(papers, manifest):
    """Order the reserved pool before any human eligibility judgments."""
    by_id = {paper.paper_id: paper for paper in papers}
    seed = manifest["seed"]
    groups = []
    for topic, quota in FORMAL_TEST_QUOTAS.items():
        pool = [row for row in manifest["entries"] if row["split"] == "test" and row["topic"] == topic]
        if len(pool) < quota:
            raise ValueError(f"reserved pool below formal quota for {topic}")
        pool.sort(key=lambda row: (digest([seed, topic, row["paper_id"]]), row["paper_id"]))
        candidates = []
        for rank, row in enumerate(pool, 1):
            paper = by_id[row["paper_id"]]
            candidates.append({
                "rank": rank, "paper_id": paper.paper_id, "title": paper.title, "indexed_year": paper.year,
                "doi": paper.doi, "source_url": paper.source_url, "abstract_sha256": digest(paper.abstract),
                "review_status": "pending", "review_reason": "", "verified_source_url": "",
            })
        groups.append({"topic": topic, "quota": quota, "candidates": candidates})
    return {"schema_version": "kg-v2-test-eligibility-1", "parent_manifest_sha256": digest(manifest),
            "seed": seed, "sort": "sha256 of canonical JSON [seed, topic, paper_id], then paper_id",
            "selection_rule": "Take the earliest eligible papers per group after checking earlier ranks.",
            "human_confirmed": False, "reviewer": "", "groups": groups}
