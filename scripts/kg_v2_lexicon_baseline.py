"""Score a development-only lexicon and its combination with archived E3."""

import argparse
import re
from collections import defaultdict
from pathlib import Path

from kg_v2 import PROJECT

from academic_kg.research_v2.core import (
    LEGACY_REPLAY_VERSION, TYPES, audit_candidates, digest, entity_keys, normalize,
    load_papers, read_json, read_jsonl, write_json, write_jsonl,
)
from academic_kg.research_v2.data import select_split, validate_gold, verify_dataset
from academic_kg.research_v2.evaluation import aggregate, counts, paired_bootstrap, write_csv


DATA = PROJECT / "data/kg_v2"
FORMAL = PROJECT / "results/kg_v2/formal_llm_20261121"
DEVELOPMENT = PROJECT / "results/kg_v2/dev_llm_20261117_scholar"
GROUPS = ("all", "in_development_lexicon", "outside_development_lexicon")


def build_lexicon(dev_gold):
    sources = defaultdict(set)
    for row in dev_gold["papers"]:
        for entity in row["entities"]:
            sources[entity["entity_type"], normalize(entity["mention"])].add(row["paper_id"])
    return sources


def literal_expression(mention):
    return r"(?<!\w)" + re.escape(mention) + r"(?!\w)"


def compile_lexicon(sources):
    return {key: re.compile(literal_expression(key[1])) for key in sources}


def predict_lexicon(abstract, patterns):
    text = normalize(abstract)
    return {key for key, pattern in patterns.items() if pattern.search(text)}


def references_by_paper(gold):
    return {row["paper_id"]: {(e["entity_type"], normalize(e["mention"])) for e in row["entities"]}
            for row in gold["papers"]}


def archived_e3(archive, papers, metadata):
    ids = [p.paper_id for p in papers]
    ledger = read_jsonl(archive / "ledger.jsonl")
    if (metadata["paper_ids"] != ids or metadata["papers_sha256"] != digest([p.model_dump() for p in papers])
            or metadata["replay_version"] != LEGACY_REPLAY_VERSION
            or metadata["status"] != "completed" or metadata["ledger_sha256"] != digest(ledger)):
        raise ValueError(f"archived E3 input or checksum differs: {archive.name}")
    # E3 is the E1 response scored with the historical strict evidence check.
    e1 = {r["paper_id"]: r for r in ledger if r["condition"] == "E1"}
    if e1.keys() != set(ids) or sum(r["condition"] == "E1" for r in ledger) != len(ids):
        raise ValueError("E1 archive rows must cover the expected papers exactly once")
    e3 = {}
    for p in papers:
        row = e1[p.paper_id]
        if row["abstract_sha256"] != digest(p.abstract):
            raise ValueError(f"saved candidate input does not match source: {p.paper_id}")
        result = audit_candidates(p, row["candidates"], allow_adjacent_spans=False) if row["status"] == "completed" else []
        e3[p.paper_id] = entity_keys(result, filtered=True)
    return e3


def verify_archived_scores(archive, scores):
    original = read_json(archive / "evaluation/summary.json")["conditions"]["E3"]
    if any(original[k] != value for k, value in scores.items()):
        raise ValueError(f"archived E3 counts or scores failed to reproduce: {archive.name}")


def load_inputs():
    protocol = read_json(PROJECT / "docs/kg_v2/protocol.formal.20261121.json")
    papers, manifest = verify_dataset(DATA / "formal_annotation_20261117")
    dev, test = (select_split(papers, manifest, split) for split in ("dev", "test"))
    dev_gold = read_json(DATA / "dev_review_20261117/annotations.dev.revised_20261117.json")
    test_gold = read_json(DATA / "formal_review_20261121/revised/annotations.test.confirmed.json")
    checksums = {"dataset_manifest_sha256": digest(manifest), "dev_gold_sha256": digest(dev_gold),
                 "test_gold_sha256": digest(test_gold)}
    if any(checksum != protocol[key] for key, checksum in checksums.items()):
        raise ValueError("dataset or reference differs from the frozen protocol")
    validate_gold(dev_gold, dev)
    validate_gold(test_gold, test)

    metadata = read_json(FORMAL / "run.json")
    if [p.paper_id for p in test] != protocol["test_ids"] or metadata["provenance"]["freeze_sha256"] != digest(protocol):
        raise ValueError("expected the archived frozen test protocol")
    return dev_gold, test, references_by_paper(test_gold), archived_e3(FORMAL, test, metadata), checksums


def split_keys(keys, lexicon):
    return dict(zip(GROUPS, (keys, keys & lexicon, keys - lexicon), strict=True))


def run(out):
    dev_gold, test, references, e3, checksums = load_inputs()
    sources = build_lexicon(dev_gold)
    patterns = compile_lexicon(sources)
    words = set(sources)
    overall = {method: {group: [] for group in GROUPS} for method in ("lexicon", "frozen_e3")}
    type_coverage = {kind: {"reference_entities": 0, "in_development_lexicon": 0} for kind in TYPES}
    per_paper, predictions = [], []
    for paper in test:
        pid = paper.paper_id
        gold = split_keys(references[pid], words)
        predicted = predict_lexicon(paper.abstract, patterns)
        predictions.append({"paper_id": pid, "matches": [{"type": key[0], "normalized_mention": key[1],
                            "reference_match": key in gold["all"]} for key in sorted(predicted)]})
        for kind, _ in gold["all"]:
            type_coverage[kind]["reference_entities"] += 1
        for kind, _ in gold["in_development_lexicon"]:
            type_coverage[kind]["in_development_lexicon"] += 1
        for method, keys in (("lexicon", predicted), ("frozen_e3", e3[pid])):
            for group, group_keys in split_keys(keys, words).items():
                record = counts(group_keys, gold[group])
                overall[method][group].append(record)
                per_paper.append({"paper_id": pid, "method": method, "vocabulary_group": group, **record})

    scores = {method: {group: aggregate(rows) for group, rows in partitions.items()}
              for method, partitions in overall.items()}
    verify_archived_scores(FORMAL, scores["frozen_e3"]["all"])
    covered = sum(r["in_development_lexicon"] for r in type_coverage.values())
    total = sum(r["reference_entities"] for r in type_coverage.values())
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "summary.json", {
        "scope": "Post-freeze diagnostic using a lexicon learned from development annotations only.",
        "development_papers": len(dev_gold["papers"]), "test_papers": len(test), "new_provider_requests": 0,
        "inputs": checksums, "lexicon_size": len(words),
        "test_reference_lexicon_coverage": {"entities": covered, "total_entities": total, "rate": covered / total},
        "type_coverage": type_coverage, "scores": scores,
    })
    write_json(out / "lexicon.json", [{"type": key[0], "normalized_mention": key[1],
                                       "development_paper_ids": sorted(sources[key])} for key in sorted(words)])
    write_json(out / "matches.json", predictions)
    write_csv(out / "per_paper.csv", per_paper)


def parenthetical_full_name(mention):
    match = re.fullmatch(r"(.+) \(([a-z][a-z0-9-]*)\)", mention)
    if match is None:
        return None
    name, abbreviation = match.groups()
    abbreviation = abbreviation.replace("-", "")
    words = re.findall(r"[a-z][a-z0-9]*", name)
    initials = "".join(word[0] for word in words)
    is_prefix = any(2 <= len(abbreviation) < len(word) and word.startswith(abbreviation) for word in words)
    if abbreviation == initials or is_prefix:
        return name
    return None


def nested_metric_additions(abstract, e3_keys, added, *, preserve_full_names=False):
    metric_additions = {key for key in added if key[0] == "Metric"}
    if not metric_additions:
        return set()

    text = normalize(abstract)
    spans = {}
    for key in e3_keys | metric_additions:
        if key[0] == "Metric":
            # A look-ahead also finds overlapping literal occurrences.
            match = re.compile(f"(?=({literal_expression(key[1])}))")
            spans[key] = [occurrence.span(1) for occurrence in match.finditer(text)]

    full_names = {key: parenthetical_full_name(key[1]) for key in spans} if preserve_full_names else {}
    suppressed = set()
    for key in metric_additions:
        longer = [
            span for other, positions in spans.items()
            if len(other[1]) > len(key[1]) and full_names.get(other) != key[1]
            for span in positions
        ]
        if spans[key] and all(any(a <= start and end <= b for a, b in longer) for start, end in spans[key]):
            suppressed.add(key)
    return suppressed


def evaluate_union(papers, references, e3, sources, *, suppress_nested_metrics=False, preserve_full_names=False):
    patterns = compile_lexicon(sources)
    e3_counts, union_counts, per_paper, additions = [], [], [], []
    for paper in papers:
        pid = paper.paper_id
        reference, original = references[pid], e3[pid]
        # Leave this paper out of every term's provenance before using the match.
        # Formal papers naturally have no entries in the development dictionary.
        eligible = {key: pattern for key, pattern in patterns.items() if sources[key] - {pid}}
        proposed = predict_lexicon(paper.abstract, eligible) - original
        suppressed = set()
        if suppress_nested_metrics:
            suppressed = nested_metric_additions(
                paper.abstract, original, proposed, preserve_full_names=preserve_full_names,
            )
        added = proposed - suppressed
        before, after = counts(original, reference), counts(original | added, reference)
        e3_counts.append(before)
        union_counts.append(after)
        per_paper.append({"paper_id": pid, **{f"e3_{key}": value for key, value in before.items()},
                          **{f"union_{key}": value for key, value in after.items()}})
        for key in sorted(proposed):
            row = {"paper_id": pid, "entity_type": key[0], "normalized_mention": key[1],
                   "reference_match": key in reference, "source_dev_paper_ids": sorted(sources[key] - {pid})}
            if suppress_nested_metrics:
                row["added"] = key in added
            additions.append(row)
    return {"papers": len(papers), "e3": aggregate(e3_counts), "union": aggregate(union_counts),
            "paired_f1_delta": paired_bootstrap(e3_counts, union_counts)}, per_paper, additions


def run_union(out, *, suppress_nested_metrics=False, preserve_full_names=False):
    dev_gold, test, test_reference, test_e3, checksums = load_inputs()
    dev = load_papers(DEVELOPMENT / "papers.jsonl")
    validate_gold(dev_gold, dev)
    dev_e3 = archived_e3(DEVELOPMENT, dev, read_json(DEVELOPMENT / "run.json"))
    sources = build_lexicon(dev_gold)
    results, scores, additions = {}, [], []
    for name, archive, papers, reference, e3 in (
        ("development_leave_one_out", DEVELOPMENT, dev, references_by_paper(dev_gold), dev_e3),
        ("formal_exploratory_replay", FORMAL, test, test_reference, test_e3),
    ):
        result, per_paper, items = evaluate_union(
            papers, reference, e3, sources, suppress_nested_metrics=suppress_nested_metrics,
            preserve_full_names=preserve_full_names,
        )
        verify_archived_scores(archive, result["e3"])
        results[name] = result
        scores.extend({"split": name, **row} for row in per_paper)
        additions.extend({"split": name, **row} for row in items)

    out.mkdir(parents=True, exist_ok=False)
    summary = {
        "rule": "Union of archived E3 and typed literal matches from other development papers.",
        "new_provider_requests": 0, "inputs": checksums, "results": results,
    }
    if suppress_nested_metrics:
        summary["rule"] += " Skip a new Metric if every occurrence is inside a longer Metric from E3 or the lexicon."
    if preserve_full_names:
        summary["rule"] += " A longer candidate consisting of that full name plus an abbreviation cannot block it."
    write_json(out / "summary.json", summary)
    write_csv(out / "per_paper.csv", scores)
    write_jsonl(out / "additions.jsonl", additions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    trial = parser.add_mutually_exclusive_group()
    trial.add_argument("--union", action="store_true", help="test adding lexicon matches to archived E3")
    trial.add_argument("--suppress-nested-metrics", action="store_true",
                       help="test lexicon additions while omitting Metrics nested in longer Metrics")
    trial.add_argument("--preserve-full-metric-names", action="store_true",
                       help="suppress nested Metrics with an exception for full names followed by abbreviations")
    args = parser.parse_args()
    suppress = args.suppress_nested_metrics or args.preserve_full_metric_names
    if args.union or suppress:
        run_union(args.out, suppress_nested_metrics=suppress, preserve_full_names=args.preserve_full_metric_names)
    else:
        run(args.out)
    print(f"Saved: {args.out}")
