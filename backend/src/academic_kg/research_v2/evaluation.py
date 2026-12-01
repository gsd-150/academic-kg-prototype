"""Paper-level exact entity scoring and paired micro-F1 bootstrap."""

import csv
import json
import random
from collections import Counter
from pathlib import Path

from academic_kg.extraction.evidence import evidence_supports_mention
from academic_kg.preprocessing.sentences import prepare_paper
from academic_kg.research_v2.core import (
    CONDITIONS, LEGACY_REPLAY_VERSION, REPLAY_VERSION, STRUCTURED_HEADINGS_REPLAY_VERSION,
    TYPES, ExperimentConfig,
    align_candidate_evidence, audit_candidates, digest, entity_keys,
    load_papers, normalize, read_json, read_jsonl, retained, write_json, write_jsonl,
)
from academic_kg.research_v2.data import validate_gold


def counts(predicted, gold):
    return {"tp": len(predicted & gold), "fp": len(predicted - gold), "fn": len(gold - predicted)}


def scores(c):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    return {**c, "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def aggregate(rows):
    return scores({key: sum(r[key] for r in rows) for key in ("tp", "fp", "fn")})


def paired_bootstrap(a: list[dict], b: list[dict], seed=20261028, samples=10000):
    """Return B minus A. Repeated sampled papers contribute repeatedly."""
    if len(a) != len(b) or not a:
        raise ValueError("nonempty paired paper counts required")
    rng = random.Random(seed)
    diffs = []
    for _ in range(samples):
        indices = [rng.randrange(len(a)) for _ in a]
        diffs.append(aggregate([b[i] for i in indices])["f1"] - aggregate([a[i] for i in indices])["f1"])
    diffs.sort()
    def quantile(p):
        pos = (len(diffs) - 1) * p
        lo = int(pos)
        return diffs[lo] + (diffs[min(lo + 1, len(diffs) - 1)] - diffs[lo]) * (pos - lo)
    low, high = quantile(.025), quantile(.975)
    return {"difference": aggregate(b)["f1"] - aggregate(a)["f1"],
            "ci95": [low, high], "seed": seed, "resamples": samples,
            "interpretation": "difference uncertain" if low <= 0 <= high else "interval excludes zero",
            "scope": "paper sampling sensitivity only; not generation randomness"}


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_run(
    run_dir: Path, gold: dict, *, out: Path | None = None, support_review=None,
    allow_structured_headings: bool = False, allow_adjacent_spans: bool = False,
):
    metadata = read_json(run_dir / "run.json")
    source_replay = metadata.get("replay_version", LEGACY_REPLAY_VERSION)
    if source_replay not in {LEGACY_REPLAY_VERSION, REPLAY_VERSION}:
        raise ValueError("unknown run replay version")
    if allow_structured_headings and allow_adjacent_spans:
        raise ValueError("choose either structured-heading or adjacent-span replay")
    replay_version = source_replay
    if allow_structured_headings:
        replay_version = STRUCTURED_HEADINGS_REPLAY_VERSION
    elif allow_adjacent_spans:
        replay_version = REPLAY_VERSION
    alignment = {"allow_structured_headings": replay_version == STRUCTURED_HEADINGS_REPLAY_VERSION,
                 "allow_adjacent_spans": replay_version == REPLAY_VERSION}
    exploratory = metadata["split"] == "test" and replay_version != source_replay
    papers = load_papers(run_dir / "papers.jsonl")
    if metadata["paper_ids"] != [p.paper_id for p in papers] or metadata["papers_sha256"] != digest([p.model_dump() for p in papers]):
        raise ValueError("run input checksum or order mismatch")
    is_mock = metadata["backend"] == "mock"
    if metadata["split"] == "test":
        if allow_structured_headings:
            raise ValueError("structured-heading replay is a development comparison")
        provenance = metadata.get("provenance", {})
        if not provenance.get("freeze_sha256") or provenance.get("frozen_test_gold_sha256") != digest(gold):
            raise ValueError("test evaluation requires the unchanged frozen gold and protocol provenance")
    validate_gold(gold, papers, require_human=not is_mock)
    ledger = read_jsonl(run_dir / "ledger.jsonl") if (run_dir / "ledger.jsonl").exists() else []
    if metadata["status"] == "completed" and metadata.get("ledger_sha256") != digest(ledger):
        raise ValueError("completed run ledger checksum mismatch")
    rows = {}
    generation_conditions = {"RULE"} if metadata["backend"] == "rule" else {"E0", "E1"}
    for row in ledger:
        key = (row["paper_id"], row["condition"])
        if key in rows or row["paper_id"] not in metadata["paper_ids"] or row["condition"] not in generation_conditions:
            raise ValueError("duplicate or unplanned ledger row")
        rows[key] = row
    conditions = {"RULE": ("RULE", False)} if metadata["backend"] == "rule" else CONDITIONS
    gold_by_id = {r["paper_id"]: {(e["entity_type"], normalize(e["mention"])) for e in r["entities"]} for r in gold["papers"]}
    audit_rows, per_paper, missing_rows, failure_rows = [], [], [], []
    by_condition = {c: [] for c in conditions}
    by_type = {c: {t: [] for t in TYPES} for c in conditions}
    diag = {c: Counter() for c in conditions}
    case_pool = []
    blind_items = {}
    for paper in papers:
        gold_keys = gold_by_id[paper.paper_id]
        prepared = prepare_paper(paper, join_author_year_citations=True)
        for condition, (source, filtered) in conditions.items():
            row = rows.get((paper.paper_id, source), {"status": "missing", "candidates": [], "attempt_ids": [], "elapsed_seconds": 0, "filter_seconds": 0})
            if row.get("abstract_sha256", digest(paper.abstract)) != digest(paper.abstract):
                raise ValueError("ledger source checksum mismatch")
            audits = audit_candidates(paper, row["candidates"], **alignment) if row["status"] == "completed" else []
            predicted = entity_keys(audits, filtered)
            before = entity_keys(audits, False)
            count = counts(predicted, gold_keys)
            by_condition[condition].append(count)
            for t in TYPES:
                by_type[condition][t].append(counts({k for k in predicted if k[0] == t}, {k for k in gold_keys if k[0] == t}))
            d = diag[condition]
            d["completed"] += row["status"] == "completed"
            d["legal_empty"] += row["status"] == "completed" and not row["candidates"]
            d["raw_candidates"] += len(row["candidates"])
            d["structural_valid"] += sum(r["structural_valid"] for r in audits)
            d["accepted_candidates"] += sum(retained(r, filtered) for r in audits)
            d["correct_before"] += len(before & gold_keys)
            d["correct_lost"] += len((before & gold_keys) - predicted)
            for key, values in (("correct_retained", predicted & gold_keys), ("incorrect_retained", predicted - gold_keys),
                                ("correct_removed", (before & gold_keys) - predicted),
                                ("incorrect_removed", (before - gold_keys) - predicted)):
                d[key] += len(values)
            # Evidence denominator includes any nonempty string citation, even if
            # another field is malformed. Missing citation is reported separately.
            for audit in audits:
                raw = audit["raw"]
                evidence = raw.get("evidence_sentence") if isinstance(raw, dict) else None
                if isinstance(evidence, str) and evidence.strip():
                    d["checkable_evidence"] += 1
                    span, _ = align_candidate_evidence(evidence, prepared, **alignment)
                    d["aligned_evidence"] += span is not None
                else:
                    d["missing_evidence"] += 1
                key = (raw.get("entity_type"), audit["normalized_mention"]) if audit["structural_valid"] else None
                output = {"run_id": metadata["run_id"], "paper_id": paper.paper_id,
                          "condition": condition, "generation_source": source,
                          "raw_response_ids": row["attempt_ids"], **audit,
                          "accepted": retained(audit, filtered), "gold_match": key in gold_keys if key else None,
                          "semantic_review_status": "pending_human_review"}
                audit_rows.append(output)
                flags = []
                if key:
                    if key not in gold_keys and any(k[1] == key[1] and k[0] != key[0] for k in gold_keys):
                        flags.append("possible_type_confusion")
                    if not evidence_supports_mention(raw["mention"], paper.abstract):
                        flags.append("possible_entity_absent_from_source")
                    if not audit["evidence_aligned"] or not audit["mention_supported"]:
                        flags.append("citation_check_failed")
                    if key not in gold_keys and any(k[0] == key[0] and (key[1] in k[1] or k[1] in key[1]) for k in gold_keys):
                        flags.append("possible_boundary_difference")
                    if key in (before & gold_keys) - predicted:
                        flags.append("correct_unique_entity_lost")
                    if key in predicted & gold_keys and audit["evidence_aligned"] and audit["mention_supported"]:
                        flags.append("stable_correct_entity_text_checks_passed")
                    blind_key = digest([paper.paper_id, raw["entity_type"], raw["mention"], raw["evidence_sentence"]])
                    blind_items[blind_key] = {"review_id": blind_key, "paper_id": paper.paper_id,
                                             "abstract": paper.abstract, "entity_type": raw["entity_type"],
                                             "mention": raw["mention"], "evidence_sentence": raw["evidence_sentence"],
                                             "supported": None, "notes": ""}
                if not audit["structural_valid"]:
                    flags.append("invalid_candidate_structure")
                for flag in flags:
                    entry = {"category": flag, "paper_id": paper.paper_id, "condition": condition,
                             "candidate_id": audit["candidate_id"], "raw": raw,
                             "accepted": output["accepted"], "rejection_reasons": audit["rejection_reasons"],
                             "abstract": paper.abstract, "gold": [list(k) for k in sorted(gold_keys)],
                             "interpretation_status": "automatic_observation_requires_human_interpretation"}
                    case_pool.append(entry)
                    if flag != "stable_correct_entity_text_checks_passed":
                        failure_rows.append(entry)
            for key in sorted(gold_keys - predicted):
                missed = {"paper_id": paper.paper_id, "condition": condition, "entity_type": key[0],
                          "normalized_mention": key[1], "category": "missed_entity",
                          "absent_before_filter": key not in before, "status": row["status"]}
                missing_rows.append(missed)
                case_pool.append({**missed, "candidate_id": "", "abstract": paper.abstract})
            if row["status"] != "completed":
                failed = {"category": "call_parse_or_missing_failure", "paper_id": paper.paper_id,
                          "condition": condition, "candidate_id": "", "status": row["status"], "abstract": paper.abstract}
                failure_rows.append(failed)
                case_pool.append(failed)
            per_paper.append({"paper_id": paper.paper_id, "condition": condition, "status": row["status"],
                              **count, "predicted_unique_entities": len(predicted), "gold_unique_entities": len(gold_keys),
                              "candidates": len(audits), "legal_empty": row["status"] == "completed" and not row["candidates"],
                              "generation_source": source, "generation_elapsed_seconds": row["elapsed_seconds"],
                              "filter_seconds": row["filter_seconds"] if filtered else 0})
    summary = {"run_id": metadata["run_id"], "backend": metadata["backend"], "split": metadata["split"],
               "replay_version": replay_version,
               "scientific_result": not is_mock, "run_complete": metadata["status"] == "completed",
               "paper_ids": metadata["paper_ids"], "papers_sha256": metadata["papers_sha256"],
               "gold_sha256": digest(gold), "config_sha256": digest(metadata["config"]),
               "provenance": metadata.get("provenance", {}), "conditions": {}, "comparisons": {},
               "note": "MOCK plumbing validation only" if is_mock else "Exact typed entity mentions; text alignment does not establish semantic support."}
    if exploratory:
        summary["source_replay_version"] = source_replay
        summary["note"] = "Exploratory replay of frozen test responses with a revised evidence check. Exact typed entity mentions."
    for condition in conditions:
        d = diag[condition]
        summary["conditions"][condition] = {
            **aggregate(by_condition[condition]), "by_type": {t: aggregate(by_type[condition][t]) for t in TYPES},
            "planned_papers": len(papers), "completed_papers": d["completed"],
            "completion_rate": d["completed"] / len(papers), "legal_empty_papers": d["legal_empty"],
            "raw_candidates": d["raw_candidates"], "structurally_valid_candidates": d["structural_valid"],
            "accepted_candidates": d["accepted_candidates"], "missing_evidence_candidates": d["missing_evidence"],
            "evidence_alignment_rate": d["aligned_evidence"] / d["checkable_evidence"] if d["checkable_evidence"] else None,
            "evidence_alignment_denominator": d["checkable_evidence"],
            "filter_acceptance_rate": d["accepted_candidates"] / d["structural_valid"] if d["structural_valid"] else None,
            "correct_unique_entities_before": d["correct_before"], "correct_unique_entities_lost": d["correct_lost"],
            "correct_entity_loss_rate": d["correct_lost"] / d["correct_before"] if d["correct_before"] else None,
            "retention": {k: d[k] for k in ("correct_retained", "incorrect_retained", "correct_removed", "incorrect_removed")},
            "generation_source": conditions[condition][0],
            "generation_cost_policy": "reuse source attempts; not billed twice" if conditions[condition][1] else "direct generation",
            "semantic_support_rate": None}
    if "E3" in conditions:
        config = ExperimentConfig.model_validate(metadata["config"])
        for a, b in (("E0", "E3"), ("E0", "E1"), ("E0", "E2"), ("E1", "E3")):
            summary["comparisons"][f"{b}-{a}"] = {"primary": not exploratory and (a, b) == ("E0", "E3"),
                **paired_bootstrap(by_condition[a], by_condition[b], config.seed, config.bootstrap_samples)}
    attempts = read_jsonl(run_dir / "attempts.jsonl") if (run_dir / "attempts.jsonl").exists() else []
    if metadata["status"] == "completed" and metadata.get("attempts_sha256") != digest(attempts):
        raise ValueError("completed run attempt journal checksum mismatch")
    attempt_ids = [a["attempt_id"] for a in attempts]
    if len(set(attempt_ids)) != len(attempt_ids):
        raise ValueError("duplicate attempt IDs; cost would be counted twice")
    summary["cost"] = {"unique_provider_requests": len(attempts),
                       "repair_requests": sum(a["repair_index"] > 0 for a in attempts),
                       "known_prompt_tokens": sum(a["prompt_tokens"] or 0 for a in attempts),
                       "known_completion_tokens": sum(a["completion_tokens"] or 0 for a in attempts),
                       "attempts_with_unknown_usage": sum(a["prompt_tokens"] is None or a["completion_tokens"] is None for a in attempts),
                       "money": None, "money_status": "not available; token totals are not a price estimate"}
    summary["returned_models"] = sorted({a["returned_model"] for a in attempts if a.get("returned_model")})
    for condition, (source, filtered) in conditions.items():
        source_attempts = [a for a in attempts if a["condition"] == source]
        summary["conditions"][condition]["generation_cost"] = {
            "source_requests": len(source_attempts), "new_requests": 0 if filtered else len(source_attempts),
            "known_prompt_tokens": sum(a["prompt_tokens"] or 0 for a in source_attempts),
            "known_completion_tokens": sum(a["completion_tokens"] or 0 for a in source_attempts),
            "unknown_usage_attempts": sum(a["prompt_tokens"] is None or a["completion_tokens"] is None for a in source_attempts)}
    packet = {"sampling": "full union of structurally valid candidates; configuration labels hidden",
              "reviewer": "", "review_date": "", "items": [blind_items[k] for k in sorted(blind_items)]}
    if support_review is not None:
        from datetime import date
        if not support_review.get("reviewer", "").strip():
            raise ValueError("named evidence reviewer required")
        date.fromisoformat(support_review.get("review_date", ""))
        reviewed = support_review["items"]
        if len(reviewed) != len(blind_items) or {r["review_id"] for r in reviewed} != set(blind_items):
            raise ValueError("full blinded candidate union review required; partial reviews need a separate prespecified protocol")
        support = {}
        for item in reviewed:
            expected = blind_items[item["review_id"]]
            if any(item.get(k) != expected[k] for k in ("paper_id", "abstract", "entity_type", "mention", "evidence_sentence")) or type(item.get("supported")) is not bool:
                raise ValueError("review must preserve candidate text and provide explicit support judgment")
            support[item["review_id"]] = item["supported"]
        for c in conditions:
            keys = {digest([r["paper_id"], r["raw"]["entity_type"], r["raw"]["mention"], r["raw"]["evidence_sentence"]]) for r in audit_rows if r["condition"] == c and r["accepted"]}
            summary["conditions"][c]["semantic_support_rate"] = sum(support[k] for k in keys) / len(keys) if keys else None
        for row in audit_rows:
            if row["structural_valid"]:
                raw = row["raw"]
                key = digest([row["paper_id"], raw["entity_type"], raw["mention"], raw["evidence_sentence"]])
                row["semantic_review_status"] = "human_reviewed"
                row["semantic_supported"] = support[key]
        summary["support_review_sha256"] = digest(support_review)
    out = out or run_dir / "evaluation"
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "summary.json", summary)
    write_csv(out / "summary.csv", [{"condition": c, **{k: v for k, v in s.items() if not isinstance(v, dict)}} for c, s in summary["conditions"].items()])
    write_csv(out / "per_paper.csv", per_paper)
    write_jsonl(out / "candidate_audit.jsonl", audit_rows)
    write_jsonl(out / "missed_entities.jsonl", missing_rows)
    write_jsonl(out / "failures.jsonl", failure_rows)
    write_json(out / "evidence_review.blind.json", packet)
    categories = ["possible_type_confusion", "possible_entity_absent_from_source", "citation_check_failed",
                  "possible_boundary_difference", "correct_unique_entity_lost", "missed_entity",
                  "call_parse_or_missing_failure", "stable_correct_entity_text_checks_passed"]
    lines = ["# Candidate casebook", "", summary["note"], "",
             "Selection fixed before results: first paper ID, candidate ID, then condition per category.",
             "Automatic flags are observations, not confirmed semantic error causes. Human interpretation remains pending.", ""]
    for category in categories:
        cases = sorted((r for r in case_pool if r["category"] == category), key=lambda r: (r["paper_id"], r["candidate_id"], r["condition"]))
        lines += [f"## {category}", ""]
        if not cases:
            lines += ["Not observed.", ""]
        else:
            lines += ["```json", json.dumps(cases[0], ensure_ascii=False, indent=2), "```", "",
                      "Human verification: pending. Explanation/hypothesis: not yet supplied.", ""]
    (out / "casebook.md").write_text("\n".join(lines), encoding="utf-8")
    from academic_kg.research_v2.report import write_report
    write_report(out, summary)
    return summary
