"""Create an explicitly synthetic offline run, gold fixture and report."""

import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend/src"))

from academic_kg.models import PaperRecord
from academic_kg.research_v2.core import ExperimentConfig, write_json
from academic_kg.research_v2.data import annotation_packet
from academic_kg.research_v2.evaluation import evaluate_run
from academic_kg.research_v2.runner import run_experiment
from academic_kg.research_v2.ui import write_evidence_page
from academic_kg.research_v2.core import read_json, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    papers = [PaperRecord(paper_id="SYNTHETIC-1", title="Synthetic plumbing fixture",
                          abstract="We introduce Delta for defect prediction. We evaluate on PROMISE using F1.", source="synthetic"),
              PaperRecord(paper_id="SYNTHETIC-2", title="Synthetic empty fixture",
                          abstract="The manuscript discusses reproducibility.", source="synthetic")]
    gold = annotation_packet(papers)
    gold["ai_assistance"] = "Entirely AI-authored synthetic test fixture; no human gold and no scientific result."
    for mention, kind in (("Delta", "Method"), ("PROMISE", "Dataset"), ("F1", "Metric")):
        abstract = papers[0].abstract
        start = abstract.index(mention)
        from academic_kg.preprocessing.sentences import prepare_paper
        sentence = next(s for s in prepare_paper(papers[0]).sentences if s.start_char <= start < s.end_char)
        gold["papers"][0]["entities"].append({"mention": mention, "entity_type": kind,
            "occurrences": [{"start_char": start, "end_char": start + len(mention),
                             "sentence_start": sentence.start_char, "sentence_end": sentence.end_char}]})
    run_experiment(papers, args.out, ExperimentConfig(bootstrap_samples=10000), backend="mock", split="synthetic")
    write_json(args.out / "gold.synthetic.json", gold)
    summary = evaluate_run(args.out, gold)
    out = args.out / "evaluation"
    metadata, ledger = read_json(args.out / "run.json"), read_jsonl(args.out / "ledger.jsonl")
    audits = read_jsonl(out / "candidate_audit.jsonl")
    write_json(out / "review-data.json", {"run": metadata, "papers": [p.model_dump() for p in papers],
                                          "ledger": ledger, "summary": summary, "audit": audits})
    write_evidence_page(out / "evidence.html", metadata, [p.model_dump() for p in papers], ledger, summary, audits)
    assert summary["scientific_result"] is False
    assert summary["cost"]["unique_provider_requests"] == 0
    assert summary["conditions"]["E0"]["legal_empty_papers"] == 1
    print("Synthetic smoke passed; no paid calls, human annotations or model-quality claims.")


if __name__ == "__main__":
    main()
