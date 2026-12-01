"""Run or replay the fixed KG v2 development invariance experiment."""

import argparse
import sys
from pathlib import Path

from kg_v2 import PROJECT, provider_settings

from academic_kg.research_v2.behavior import build_behavior_packet, draft_behavior_references
from academic_kg.research_v2.core import (
    CONDITIONS, LEGACY_REPLAY_VERSION, REPLAY_VERSION, ExperimentConfig, audit_candidates, digest, entity_keys,
    load_papers, normalize, read_json, read_jsonl, write_json, write_jsonl,
)
from academic_kg.research_v2.data import select_split, verify_dataset
from academic_kg.research_v2.evaluation import aggregate, counts, write_csv
from academic_kg.research_v2.runner import run_experiment


SPLIT = "dev_behavior"
DEV = PROJECT / "data/kg_v2/dev_review_20261117"
CONFIRMED = DEV / "behavior_revised/confirmed_20261121"
DOCS = PROJECT / "docs/kg_v2"


def reference_keys(row):
    return {(entity["entity_type"], normalize(entity["mention"])) for entity in row["entities"]}


def load_experiment():
    dataset, manifest = verify_dataset(PROJECT / "data/kg_v2/dataset_v2_scholar_reserve")
    development = select_split(dataset, manifest, "dev")
    gold = read_json(DEV / "annotations.dev.revised_20261117.json")
    packet = build_behavior_packet(development)
    review = read_json(CONFIRMED / "behavior.review.confirmed.json")
    references = read_json(CONFIRMED / "behavior.references.confirmed.json")
    mapped = draft_behavior_references(development, gold, packet)["references"]
    provenance = {
        "dataset_manifest_sha256": digest(manifest),
        "behavior_draft_sha256": digest(packet),
        "source_gold_sha256": digest(gold),
        "review_sha256": digest(review),
        "references_sha256": digest(references),
    }
    for artifact in (review, references):
        if (artifact["human_confirmed"] is not True or not artifact["reviewer"].strip()
                or any(artifact[field] != provenance[field]
                       for field in ("behavior_draft_sha256", "source_gold_sha256"))):
            raise ValueError("the review and references must confirm the current development variants")
    variants = packet["variants"]
    reviews = {row["variant_id"]: row for row in review["variants"]}
    variant_ids = {row["variant_id"] for row in variants}
    if (len(variant_ids) != 30 or len(review["variants"]) != len(variant_ids)
            or reviews.keys() != variant_ids or references["references"].keys() != variant_ids
            or references["review_sha256"] != provenance["review_sha256"]):
        raise ValueError("expected one review and one reference for each of the 30 fixed variants")

    sources = {paper.paper_id: paper for paper in development}
    source_rows = {row["paper_id"]: row for row in gold["papers"]}
    papers, gold_sets = {}, {}
    for variant in variants:
        source_id, variant_id = variant["source_paper_id"], variant["variant_id"]
        decision = reviews[variant_id]
        variant_row = references["references"][variant_id]
        if (decision["source_sha256"] != variant["source_sha256"] or decision["assessment"] != "same_set"
                or variant_row != {**mapped[variant_id], "reviewed": True}):
            raise ValueError(f"variant review or mapped reference differs: {variant_id}")
        source = sources[source_id]
        papers[source_id] = source
        papers[variant_id] = source.model_copy(update={"paper_id": variant_id, "abstract": variant["abstract"]})
        gold_sets[source_id] = reference_keys(source_rows[source_id])
        if gold_sets[source_id] != reference_keys(variant_row):
            raise ValueError(f"reference entity set differs: {variant_id}")
    return list(papers.values()), variants, gold_sets, provenance


def run(out, backend):
    papers, _, _, provenance = load_experiment()
    config = ExperimentConfig.model_validate(read_json(DOCS / "config.dev.no-thinking.json"))
    # 40 inputs, two prompts, and at most one format repair for each prompt.
    config = config.model_copy(update={"max_requests": 4 * len(papers)})
    if backend == "rule":
        run_experiment(papers, out, config, backend=backend, split=SPLIT, provenance=provenance)
        return
    provider, client, transport = provider_settings(config)
    with transport:
        expected = read_json(DOCS / "protocol.formal.20261121.json")["provider"]
        if provider != expected:
            raise ValueError("the model endpoint, model name or response format differs from the prior experiment")
        run_experiment(papers, out, config, backend=backend, split=SPLIT,
                       client=client, provider_config=provider, provenance=provenance)


def compare_pair(source, variant, gold):
    union = source | variant
    added, removed = variant - source, source - variant
    return {"exact_match": source == variant,
            "jaccard": len(source & variant) / len(union) if union else 1.0,
            "source_counts": counts(source, gold), "variant_counts": counts(variant, gold),
            "added_correct": sorted(added & gold), "lost_correct": sorted(removed & gold),
            "added_false_positives": sorted(added - gold),
            "removed_false_positives": sorted(removed - gold)}


def summarize_pairs(pairs):
    complete = [pair for pair in pairs if pair["exact_match"] is not None]
    source_metrics = aggregate([p["source_counts"] for p in complete]) if complete else None
    variant_metrics = aggregate([p["variant_counts"] for p in complete]) if complete else None
    return {"planned_pairs": len(pairs), "complete_pairs": len(complete),
            "exact_matches": sum(p["exact_match"] for p in complete),
            "mean_jaccard": sum(p["jaccard"] for p in complete) / len(complete) if complete else None,
            "source_metrics": source_metrics, "variant_metrics": variant_metrics,
            "micro_f1_delta": variant_metrics["f1"] - source_metrics["f1"] if complete else None,
            **{key: sum(len(p[key]) for p in complete) for key in (
                "added_correct", "lost_correct", "added_false_positives", "removed_false_positives")}}


def evaluate(run_dir, out):
    papers, variants, gold_sets, provenance = load_experiment()
    metadata = read_json(run_dir / "run.json")
    replay_version = metadata["replay_version"]
    saved_papers = load_papers(run_dir / "papers.jsonl")
    if (metadata["split"] != SPLIT or metadata["provenance"] != provenance
            or replay_version not in {LEGACY_REPLAY_VERSION, REPLAY_VERSION} or saved_papers != papers
            or metadata["paper_ids"] != [paper.paper_id for paper in papers]
            or metadata["papers_sha256"] != digest([paper.model_dump() for paper in papers])):
        raise ValueError("run does not match the confirmed development experiment")
    conditions = {"RULE": ("RULE", False)} if metadata["backend"] == "rule" else CONDITIONS
    papers_by_id = {paper.paper_id: paper for paper in papers}
    ledger_path = run_dir / "ledger.jsonl"
    ledger = read_jsonl(ledger_path) if ledger_path.exists() else []
    if metadata["status"] == "completed" and metadata["ledger_sha256"] != digest(ledger):
        raise ValueError("completed run ledger checksum mismatch")
    streams = {stream for stream, _ in conditions.values()}
    rows, audits = {}, {}
    for row in ledger:
        key = (row["paper_id"], row["condition"])
        paper = papers_by_id.get(row["paper_id"])
        if (key in rows or paper is None or row["condition"] not in streams
                or row["abstract_sha256"] != digest(paper.abstract)):
            raise ValueError("duplicate, unplanned or mismatched ledger input")
        rows[key] = row["status"]
        if row["status"] == "completed":
            audits[key] = audit_candidates(paper, row["candidates"], allow_adjacent_spans=replay_version == REPLAY_VERSION)

    pairs = []
    for variant in variants:
        source_id, variant_id = variant["source_paper_id"], variant["variant_id"]
        for condition, (stream, filtered) in conditions.items():
            source_key, variant_key = (source_id, stream), (variant_id, stream)
            row = {"source_paper_id": source_id, "variant_id": variant_id,
                   "transformation": variant["transformation"], "condition": condition,
                   "source_status": rows.get(source_key, "missing"),
                   "variant_status": rows.get(variant_key, "missing"), "exact_match": None}
            if source_key in audits and variant_key in audits:
                row.update(compare_pair(entity_keys(audits[source_key], filtered),
                                        entity_keys(audits[variant_key], filtered), gold_sets[source_id]))
            pairs.append(row)

    summary = {"run_id": metadata["run_id"], "backend": metadata["backend"],
               "source_papers": len(papers) - len(variants), "variants": len(variants),
               "request_count": metadata.get("request_count"), "observed_tokens": metadata.get("observed_tokens"),
               "metric_scope": "Complete source/variant pairs only. Both empty sets have Jaccard 1.",
               "by_transformation": {name: {condition: summarize_pairs([
                   p for p in pairs if p["condition"] == condition and p["transformation"] == name
               ]) for condition in conditions} for name in dict.fromkeys(v["transformation"] for v in variants)}}
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "summary.json", summary)
    write_jsonl(out / "pairs.jsonl", pairs)
    write_csv(out / "per_transformation.csv", [
        {"transformation": name, "condition": condition, "planned_pairs": result["planned_pairs"],
         "complete_pairs": result["complete_pairs"], "exact_matches": result["exact_matches"],
         "mean_jaccard": result["mean_jaccard"],
         "source_micro_f1": (result["source_metrics"] or {}).get("f1"),
         "variant_micro_f1": (result["variant_metrics"] or {}).get("f1"),
         "micro_f1_delta": result["micro_f1_delta"], "lost_correct": result["lost_correct"],
         "added_correct": result["added_correct"], "added_false_positives": result["added_false_positives"],
         "removed_false_positives": result["removed_false_positives"]}
        for name, grouped in summary["by_transformation"].items() for condition, result in grouped.items()
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_command = commands.add_parser("run")
    run_command.add_argument("--backend", choices=["rule", "llm"], default="rule")
    run_command.add_argument("--out", type=Path, required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--run", type=Path, required=True)
    evaluation.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args.out, args.backend)
    else:
        evaluate(args.run, args.out)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Keep provider/configuration exceptions out of terminal logs.
        detail = str(exc) if type(exc) is ValueError or isinstance(exc, FileExistsError) else type(exc).__name__
        sys.exit(f"Operation stopped: {detail}")
