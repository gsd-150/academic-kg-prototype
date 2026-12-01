"""Compare the two evidence checks on archived legacy entity responses."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from kg_v2 import PROJECT

from academic_kg.research_v2.core import (
    LEGACY_REPLAY_VERSION, REPLAY_VERSION, TYPES, audit_candidates, digest, entity_keys,
    load_papers, normalize, read_json, read_jsonl, write_json, write_jsonl,
)
from academic_kg.research_v2.evaluation import aggregate, counts, write_csv


CORPUS = PROJECT / "data/gold_corpus.jsonl"
REFERENCE = PROJECT / "data/gold_annotations.json"
V2_CORPUS = PROJECT / "data/kg_v2/dataset_v2_scholar_reserve/papers.jsonl"
ARCHIVES = (
    ("flash", "results/gold20-flash-ontology_llm.jsonl"),
    ("pro", "results/gold20-ontology_llm.jsonl"),
)
FIELDS = ("entity_id", "entity_type", "mention", "evidence_sentence")


def overlap_check(legacy, v2):
    def identities(papers):
        return {
            "paper_id": {p.paper_id for p in papers},
            "doi": {re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", normalize(p.doi))
                    for p in papers if p.doi},
            "title": {re.sub(r"[\W_]+", "", normalize(p.title)) for p in papers},
            "abstract": {normalize(p.abstract) for p in papers},
        }

    old_keys, new_keys = identities(legacy), identities(v2)
    overlap = {field: len(keys & new_keys[field]) for field, keys in old_keys.items()}
    if any(overlap.values()):
        raise ValueError(f"legacy transfer corpus overlaps the KG v2 corpus: {overlap}")
    return overlap


def load_reference(papers):
    records = read_json(REFERENCE)
    expected = set(papers)
    if len(records) != len(expected) or {r["paper_id"] for r in records} != expected:
        raise ValueError("legacy reference must cover the corpus exactly once")
    keys = {r["paper_id"]: {(e["type"], normalize(e["mention"])) for e in r["entities"] if e["type"] in TYPES}
            for r in records}
    return keys, digest(records)


def compare_archive(rows, papers, reference):
    completed = {r["paper_id"] for r in rows}
    if not completed or len(rows) != len(completed) or not completed <= papers.keys():
        raise ValueError("archive papers must be a nonempty unique subset of the legacy corpus")
    models = {r["run"]["model"] for r in rows}
    if len(models) != 1 or any(r["run"]["mode"] != "ontology_llm" for r in rows):
        raise ValueError("expected a single legacy ontology-constrained run")

    per_paper, changes = [], []
    checks = {"single_span": Counter(), "adjacent_spans": Counter()}
    scores = {name: [] for name in checks}
    for row in rows:
        pid = row["paper_id"]
        paper = papers[pid]
        body = json.loads(row["raw_response"])
        if not isinstance(body, dict) or not isinstance(body.get("entities"), list):
            raise ValueError(f"legacy response has no typed entity list: {pid}")
        # The legacy response includes confidence and tasks outside the v2 ontology.
        # Project the three shared types into the v2 contract for both checks.
        candidates = [{field: item[field] for field in FIELDS if field in item}
                      for item in body["entities"] if isinstance(item, dict) and item.get("entity_type") in TYPES]
        metrics, audits, retained_keys = {}, {}, {}
        for name, adjacent in (("single_span", False), ("adjacent_spans", True)):
            result = audit_candidates(paper, candidates, allow_adjacent_spans=adjacent)
            keys = entity_keys(result, filtered=True)
            count = counts(keys, reference[pid])
            audits[name], retained_keys[name] = result, keys
            checks[name].update(raw=len(result), valid=sum(r["structural_valid"] for r in result),
                                aligned=sum(r["evidence_aligned"] for r in result),
                                retained=len(keys))
            scores[name].append(count)
            metrics.update({f"{name}_{key}": value for key, value in count.items()})

        old, new = retained_keys["single_span"], retained_keys["adjacent_spans"]
        if not old <= new:
            raise ValueError(f"the adjacent-span check removed previously retained entities: {pid}")
        for prior, current in zip(audits["single_span"], audits["adjacent_spans"], strict=True):
            if prior["evidence_aligned"] or not current["evidence_aligned"]:
                continue
            raw = current["raw"]
            key = (raw["entity_type"], current["normalized_mention"])
            changes.append({"paper_id": pid, "candidate_id": current["candidate_id"],
                            "type": raw["entity_type"], "mention": raw["mention"],
                            "quote": raw["evidence_sentence"], "span": current["aligned_span"],
                            "reference_match": key in reference[pid], "mention_supported": current["mention_supported"],
                            "new_unique_entity": current["mention_supported"] and key in new - old})
        per_paper.append({"paper_id": pid, "reference_entities": len(reference[pid]), **metrics,
                          "new_correct_entities": len((new - old) & reference[pid]),
                          "new_false_positives": len((new - old) - reference[pid])})

    summary = {"model": next(iter(models)), "planned_papers": len(papers), "completed_papers": len(rows),
               "missing_paper_ids": sorted(papers.keys() - completed),
               "original_response_sha256": digest([(r["paper_id"], r["raw_response"]) for r in rows]),
               "score_scope": "paired comparison on the same completed legacy papers for each model",
               "newly_aligned_candidates": len(changes),
               "affected_papers": len({item["paper_id"] for item in changes}),
               "new_correct_entities": sum(row["new_correct_entities"] for row in per_paper),
               "new_false_positives": sum(row["new_false_positives"] for row in per_paper),
               "checks": {name: {"candidates": dict(checks[name]), **aggregate(values)}
                          for name, values in scores.items()}}
    return summary, per_paper, changes


def run(out):
    if out.exists():
        raise FileExistsError(out)
    legacy, v2 = load_papers(CORPUS), load_papers(V2_CORPUS)
    overlap = overlap_check(legacy, v2)
    papers = {p.paper_id: p for p in legacy}
    reference, reference_hash = load_reference(papers)
    summary = {"legacy_papers": len(legacy), "kg_v2_papers_checked_for_overlap": len(v2),
               "overlap": overlap, "reference_sha256": reference_hash,
               "legacy_corpus_sha256": digest([row.model_dump() for row in legacy]),
               "new_provider_requests": 0,
               "versions": {"single_span": LEGACY_REPLAY_VERSION, "adjacent_spans": REPLAY_VERSION},
               "runs": {}}
    result_rows, change_rows = [], []
    for name, relative in ARCHIVES:
        record, counts_by_paper, changes = compare_archive(read_jsonl(PROJECT / relative), papers, reference)
        summary["runs"][name] = {"archive": relative, **record}
        result_rows.extend({"archive": name, **item} for item in counts_by_paper)
        change_rows.extend({"archive": name, **item} for item in changes)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "summary.json", summary)
    write_csv(out / "per_paper.csv", result_rows)
    write_jsonl(out / "newly_aligned.jsonl", change_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out)
    print(f"Saved: {args.out}")
