"""Self-contained local blind annotation and evidence views."""

import json
import re
from pathlib import Path

from academic_kg.preprocessing.sentences import prepare_paper
from academic_kg.research_v2.core import digest


def write_annotation_page(path: Path, papers, packet, *, title=None, download_name=None, review_queue=False,
                          formal_test=False, abstract_repairs=None):
    sources = []
    for paper in papers:
        source = {**paper.model_dump(), "sentences": [span.model_dump() for span in prepare_paper(paper).sentences]}
        repair = (abstract_repairs or {}).get(paper.paper_id)
        if repair:
            source["abstract_repair"] = repair
        if formal_test and (paper.doi or "").lower() == "10.1109/tc.2024.3351285":
            source["subscripts"] = [[match.start(), match.end()] for match in re.finditer(r"(?<=S)YM(?=PLC)", paper.abstract)]
        sources.append(source)
    payload = json.dumps({"sources": sources,
                          "gold": packet, "title": title, "download_name": download_name,
                          "review_scope": digest(packet) if review_queue else None, "formal_test": formal_test},
                         ensure_ascii=False).replace("<", "\\u003c")
    template = (Path(__file__).resolve().parents[4] / "frontend/public/kg-v2-annotate.html").read_text(encoding="utf-8")
    path.write_text(template.replace("/*PACKET*/null", payload), encoding="utf-8")


def write_behavior_review_page(path: Path, papers, packet, references=None):
    source_ids = {row["source_paper_id"] for row in packet["variants"]}
    sources = [paper.model_dump() for paper in sorted(papers, key=lambda p: p.paper_id)
               if paper.paper_id in source_ids]
    payload = json.dumps({
        "sources": sources,
        "variants": packet["variants"],
        "draft_sha256": digest(packet),
        "references": references,
    }, ensure_ascii=False).replace("<", "\\u003c")
    template = (Path(__file__).resolve().parents[4] / "frontend/public/kg-v2-behavior.html").read_text(encoding="utf-8")
    path.write_text(template.replace("/*PACKET*/null", payload), encoding="utf-8")


def write_evidence_page(path: Path, run: dict, papers: list[dict], ledger: list[dict], summary=None, audit=None):
    payload = json.dumps({"run": run, "papers": papers, "ledger": ledger,
                          "summary": summary, "audit": audit}, ensure_ascii=False).replace("<", "\\u003c")
    template = (Path(__file__).resolve().parents[4] / "frontend/public/kg-v2-review.html").read_text(encoding="utf-8")
    path.write_text(template.replace("/*PACKET*/null", payload), encoding="utf-8")
