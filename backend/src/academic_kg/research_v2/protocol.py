"""Freeze and verify data, gold, implementation and model settings."""

from pathlib import Path

import platform
from importlib.metadata import version

from academic_kg.extraction.prompts import kg_v2_prompt
from academic_kg.research_v2.core import ExperimentConfig, digest, read_json, write_json
from academic_kg.research_v2.data import select_split, validate_gold, verify_dataset


def implementation_hashes(project: Path):
    root = project / "backend/src/academic_kg"
    paths = [*sorted((root / "research_v2").glob("*.py")), root / "extraction/prompts.py",
             root / "extraction/evidence.py", root / "extraction/llm.py", root / "extraction/rules.py",
             root / "preprocessing/sentences.py", root / "models.py", project / "scripts/kg_v2.py"]
    import hashlib
    return {p.relative_to(project).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def runtime_versions():
    return {"python": platform.python_version(), **{p: version(p) for p in ("pydantic", "httpx", "rapidfuzz")}}


def freeze(project: Path, dataset: Path, dev_gold: dict, test_gold: dict,
           config: ExperimentConfig, provider: dict, pilot_run: Path, decisions: dict, out: Path):
    if out.exists():
        raise ValueError("freeze output already exists; create a new version explicitly")
    papers, manifest = verify_dataset(dataset)
    dev, test = select_split(papers, manifest, "dev"), select_split(papers, manifest, "test")
    if not dev or not test:
        raise ValueError("a pilot-only dataset cannot be frozen for formal evaluation")
    validate_gold(dev_gold, dev)
    validate_gold(test_gold, test)
    if decisions.get("human_verified") is not True or not decisions.get("reviewed_by", "").strip():
        raise ValueError("development decisions require actual human review")
    for field in ("problem_source", "annotation_boundary_decision", "method_decision", "behavioral_review", "budget_rationale", "source_terms_review"):
        if not decisions.get(field, "").strip():
            raise ValueError(f"missing development decision: {field}")
    if decisions.get("eligibility_confirmed_ids") != sorted(p.paper_id for p in papers):
        raise ValueError("human eligibility review must cover all sampled papers")
    if config.gliner_status != "not_adopted":
        # No external checkpoint is silently implied to have been run.
        raise ValueError("this release supports a documented GLiNER resource/compatibility assessment, not an included GLiNER run")
    if not config.gliner_reason.strip() or config.gliner_reason.startswith("Development"):
        raise ValueError("record actual bounded GLiNER assessment and reason")
    pilot = read_json(pilot_run / "run.json")
    if len(manifest["pilot_ids"]) != 5:
        raise ValueError("freeze requires all five development pilot papers")
    if pilot["backend"] != "llm" or pilot["split"] != "pilot" or pilot["status"] != "completed":
        raise ValueError("a real completed development pilot is required before test freeze")
    if set(pilot["paper_ids"]) != set(manifest["pilot_ids"]) or pilot["provider"] != provider:
        raise ValueError("pilot data/model does not match proposed protocol")
    if not provider.get("requested_model") or not provider.get("endpoint"):
        raise ValueError("specific model and endpoint required")
    from academic_kg.research_v2.core import read_jsonl
    pilot_ledger = read_jsonl(pilot_run / "ledger.jsonl")
    if len(pilot_ledger) != 2 * len(manifest["pilot_ids"]) or any(r["status"] != "completed" for r in pilot_ledger):
        raise ValueError("pilot must complete both prompt streams for all five inputs")
    result = {"version": "kg-v2-freeze-1", "dataset_manifest_sha256": digest(manifest),
              "dev_gold_sha256": digest(dev_gold), "test_gold_sha256": digest(test_gold),
              "config": config.model_dump(), "provider": provider, "decisions_sha256": digest(decisions),
              "pilot_run_sha256": digest(pilot), "implementation": implementation_hashes(project),
              "runtime_versions": runtime_versions(),
              "prompt_sha256": {c: digest(kg_v2_prompt("", c)) for c in ("E0", "E1")},
              "primary_comparison": "E3-E0", "primary_metric": "exact typed unique entity micro-F1",
              "case_selection": "paper_id, candidate_id, condition ascending; first per category",
              "test_ids": [p.paper_id for p in test]}
    write_json(out, result)
    return result


def verify_freeze(project: Path, dataset: Path, config: ExperimentConfig, provider: dict, protocol: dict):
    _, manifest = verify_dataset(dataset)
    if protocol["dataset_manifest_sha256"] != digest(manifest):
        raise ValueError("frozen dataset changed")
    if protocol["implementation"] != implementation_hashes(project):
        raise ValueError("frozen implementation changed; test must not tune the method")
    if protocol["runtime_versions"] != runtime_versions():
        raise ValueError("frozen Python/dependency versions changed")
    if protocol["config"] != config.model_dump() or protocol["provider"] != provider:
        raise ValueError("configuration/provider differs from frozen protocol")
    return protocol
