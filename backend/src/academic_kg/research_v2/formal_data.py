"""Prepare the fixed-order formal annotation draft from the reviewed reserve."""

import re
from pathlib import Path
from uuid import uuid4

from academic_kg.research_v2.core import digest, read_json, write_json, write_jsonl
from academic_kg.research_v2.data import (
    annotation_packet, build_test_eligibility_queue, select_split, validate_gold, verify_dataset,
)
from academic_kg.research_v2.scholar_reserve import validate_review
from academic_kg.research_v2.ui import write_annotation_page

FORMAL_GUIDE_VERSION = "kg-v2-guide-test-1"

# These are transcription repairs for the versions retained in the reserve.
# Keep punctuation patterns narrow so that genuine compound words are intact.
ABSTRACT_REPAIRS = {
    "10.1109/msr52588.2021.00049": (
        (r"(?<=CC2Vec)-(?=a deep learning approach)", " — "),
        (r"(?<=Just-In-Time defect prediction)-(?=has been proposed)", " — "),
        (r"(?<=JITLine)-(?=a Just-In-Time defect prediction)", " — "),
    ),
    "10.1007/s10489-024-05459-1": (
        (r"(?<=W-BDA) \$\$\\+mathbf \{\^\{\+\}\}\$\$", "⁺"),
    ),
    "10.1109/tc.2024.3351285": (
        (r"(?<=S)\$\{\}_\{YM\}\$(?=PLC)", "YM"),
    ),
}


def repair_abstract(paper):
    """Return the corrected paper and the edits needed to read earlier drafts."""
    edits = [
        {"start": match.start(), "end": match.end(), "before": match.group(), "after": replacement}
        for pattern, replacement in ABSTRACT_REPAIRS.get((paper.doi or "").lower(), ())
        for match in re.finditer(pattern, paper.abstract)
    ]
    if not edits:
        return paper, []

    edits.sort(key=lambda edit: edit["start"])
    abstract = paper.abstract
    for edit in reversed(edits):
        abstract = abstract[:edit["start"]] + edit["after"] + abstract[edit["end"]:]
    return paper.model_copy(update={"abstract": abstract}), edits


def prepare_formal_annotation(parent: Path, dev_gold: dict, out: Path):
    """Prepare blank test labels and an auditable draft selection for human review."""
    papers, parent_manifest = verify_dataset(parent)
    development = select_split(papers, parent_manifest, "dev")
    validate_gold(dev_gold, development)
    queue = build_test_eligibility_queue(papers, parent_manifest)
    if queue != read_json(parent / "test_eligibility.draft.json"):
        raise ValueError("the saved reserve order does not match the verified parent dataset")

    by_id = {paper.paper_id: paper for paper in papers}
    entries = {row["paper_id"]: row for row in parent_manifest["entries"]}
    selected, unselected_ids, quotas = [], [], {}
    abstract_repairs = {}
    for group in queue["groups"]:
        topic, quota = group["topic"], group["quota"]
        quotas[topic] = [parent_manifest["quotas"][topic][0], quota]
        for row in group["candidates"]:
            if row["rank"] > quota:
                unselected_ids.append(row["paper_id"])
                continue
            paper = by_id[row["paper_id"]]
            entry = entries[paper.paper_id]
            validate_review(paper, {**entry, "version": entry["version_review"]})
            if paper.abstract.rstrip().endswith(("...", "…")) or re.search(
                r"\[Formula: see text\]|^\s*Impact Statement\b", paper.abstract, re.I | re.M
            ):
                raise ValueError(f"resolve possible abstract boundary issue before selection: {paper.paper_id}")
            revised, edits = repair_abstract(paper)
            if edits:
                entries[paper.paper_id] = {**entry, "paper_sha256": digest(revised.model_dump())}
                abstract_repairs[paper.paper_id] = {
                    "previous_abstract_sha256": digest(paper.abstract),
                    "edits": edits,
                }
            selected.append(revised)

    packet = annotation_packet(selected)
    packet.update(
        annotation_guide_version=FORMAL_GUIDE_VERSION,
        ai_assistance="Source papers, eligibility checks, and character offsets were prepared via pipeline scripts; "
                      "entities and inclusion decisions are confirmed by the annotator.",
    )
    validate_gold(packet, selected, require_human=False)

    rows = [p.model_dump() for p in development + selected]
    manifest = {
        "version": "kg-v2-formal-sample-1",
        "parent_manifest_sha256": digest(parent_manifest),
        "parent_eligibility_queue_sha256": digest(queue),
        "development_gold_sha256": digest(dev_gold),
        "papers_sha256": digest(rows),
        "seed": queue["seed"],
        "pilot_ids": parent_manifest["pilot_ids"],
        "quotas": quotas,
        "selection": {
            "status": "draft_pending_human_eligibility",
            "order": queue["sort"],
            "rule": queue["selection_rule"],
            "selected": [
                {"paper_id": row["paper_id"], "topic": group["topic"], "reserve_rank": row["rank"]}
                for group in queue["groups"] for row in group["candidates"][:group["quota"]]
            ],
            "reserve_ids": unselected_ids,
        },
        "entries": [entries[p.paper_id] for p in development + selected],
    }
    if abstract_repairs:
        manifest["abstract_repairs"] = abstract_repairs
    if out.exists():
        raise FileExistsError(f"formal annotation output already exists: {out}")
    draft = out.with_name(f".{out.name}.{uuid4().hex}.tmp")
    draft.mkdir(parents=True)
    filenames = ("papers.jsonl", "split_manifest.json", "annotations.test.draft.json", "test_annotation.html")
    try:
        write_jsonl(draft / filenames[0], rows)
        write_json(draft / filenames[1], manifest)
        write_json(draft / filenames[2], packet)
        write_annotation_page(draft / filenames[3], selected, packet, title="正式测试集摘要盲标",
                              download_name="annotations.test.json", formal_test=True,
                              abstract_repairs=abstract_repairs)
        verify_dataset(draft)
        draft.rename(out)
    finally:
        if draft.exists():
            for filename in filenames:
                (draft / filename).unlink(missing_ok=True)
            draft.rmdir()
    return manifest
