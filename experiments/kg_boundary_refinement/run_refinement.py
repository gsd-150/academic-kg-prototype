"""Runner for KG-P2: deterministic boundary filtering (P0_det) and
counterexample-guided 1-round LLM refinement (P1_refine).

Strictly read-only against frozen KG v2 artifacts; all outputs are written
under `experiments/kg_boundary_refinement/results/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
BACKEND_SRC = REPO_ROOT / "backend" / "src"
for p in (str(EXP_DIR), str(BACKEND_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import checker  # noqa: E402
from academic_kg.models import PaperRecord  # noqa: E402
from academic_kg.research_v2.core import (  # noqa: E402
    audit_candidates,
    digest,
    normalize,
    read_jsonl,
    retained,
    write_json,
    write_jsonl,
)

SPLIT_CONFIG = {
    "dev": {
        "run_dir": REPO_ROOT / "results" / "kg_v2" / "dev_llm_20261117_scholar",
        "gold_path": REPO_ROOT
        / "data"
        / "kg_v2"
        / "dev_annotation_20261116"
        / "annotations.dev.confirmed_20261117.json",
    },
    "test": {
        "run_dir": REPO_ROOT / "results" / "kg_v2" / "formal_llm_20261121",
        "gold_path": REPO_ROOT
        / "data"
        / "kg_v2"
        / "formal_review_20261121"
        / "revised"
        / "annotations.test.confirmed.json",
    },
}

RULE_GUIDANCE: dict[str, str] = {
    "M4_NUMERIC_ONLY": (
        "Pure numeric/percentage value is not a metric name -> DROP."
    ),
    "S3_PAREN_MERGE": (
        "Full name and parenthesized acronym/gloss are merged into one span -> "
        "SPLIT into separate verbatim mentions if both are valid entities (e.g. "
        "'Random Forest' and 'RF'), or TRIM to the valid entity, or DROP if it is "
        "a generic phrase + gloss."
    ),
    "S1_COORD_MERGE": (
        "Multiple coordinated entities are merged into one span -> SPLIT into "
        "separate verbatim spans that appear literally in the evidence sentence "
        "(do NOT reconstruct non-contiguous spans from ellipsis), or DROP."
    ),
    "M1_METRIC_GENERIC_SUFFIX": (
        "Metric includes a redundant generic trailing word ('measure'/'criterion') "
        "-> TRIM to the bare verbatim metric name if valid, or DROP."
    ),
    "M1_METRIC_MODIFIER": (
        "Metric includes evaluative/directional modifier ('increased', 'reduced', "
        "'real', 'ability', 'capability') or trailing 'of ...' clause -> TRIM to "
        "the bare verbatim metric name if a concrete metric remains, otherwise DROP."
    ),
    "D3_DATASET_GENERIC_SUFFIX": (
        "Dataset includes redundant generic suffix ('benchmark'/'dataset') or "
        "generic head -> TRIM to the exact named dataset/benchmark (e.g. 'Defects4J', "
        "'NASA'), or DROP if no specific named dataset exists."
    ),
    "D3_DATASET_QUANTITY_SAMPLE": (
        "Describes a sample count or project count rather than a named dataset -> "
        "DROP unless a specific named benchmark/software can be cleanly TRIMmed."
    ),
    "R1_GENERIC_ROLE": (
        "Generic role phrase ('proposed approach', 'baseline', 'state-of-the-art') "
        "without a named method -> DROP."
    ),
    "M2_VAGUE_DIMENSION": (
        "Vague evaluation dimension ('effectiveness', 'efficiency', 'readability', "
        "'quality', 'capability') rather than a concrete measurable metric -> DROP."
    ),
    "R5_GENERIC_TASK": (
        "Broad SE research task or task-model phrase ('defect prediction', 'fault "
        "localization', 'CPDP models', 'JIT models') rather than a concrete method -> DROP."
    ),
    "R9_GENERIC_SUFFIX": (
        "Method ends with a generic category word ('model', 'classifier', 'algorithm', "
        "'technique', 'strategy', 'architecture', 'approach'). If removing the suffix "
        "leaves the same named method (e.g. 'Logistic regression classifier' -> "
        "'Logistic regression', 'TrustRank algorithm' -> 'TrustRank'), TRIM to the bare "
        "verbatim name. If the suffix is part of an official/self-coined proper name "
        "(e.g. 'Flower Pollination Algorithm'), KEEP. If it is only a generic phrase "
        "or broad paradigm (e.g. 'oversampling technique', 'ensemble model', 'greedy strategy'), DROP."
    ),
}

REFINEMENT_SYSTEM_PROMPT = """You are a strict software-engineering entity boundary auditor.
You are reviewing ONLY flagged entity candidates from an academic abstract.
Never invent text that does not appear verbatim in the candidate's evidence_sentence.

For each flagged candidate, return exactly one decision object with:
- "entity_id": exact input entity_id
- "action": one of "KEEP", "TRIM", "SPLIT", "DROP"
- "refined_mentions": list of 0, 1, or more verbatim mention strings appearing literally inside that candidate's evidence_sentence (must be [] for DROP; [original_mention] for KEEP; [trimmed_mention] for TRIM; 2+ verbatim strings for SPLIT)
- "reason": concise 1-sentence justification referencing the rule and sentence wording.

Hard rules:
1. Every string in "refined_mentions" MUST appear verbatim (with word boundaries) inside the candidate's evidence_sentence.
2. Do NOT reconstruct non-contiguous coordinated ellipsis (e.g., do not synthesize "statement coverage" from "statement, decision, and all use coverage").
3. Return strict JSON object: {"decisions": [ ... ]} covering every flagged entity_id exactly once.
"""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_dotenv(env_path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not env_path.exists():
        return vals
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def load_split_e1_data(split: str) -> tuple[list[PaperRecord], dict[str, dict[str, Any]]]:
    cfg = SPLIT_CONFIG[split]
    run_dir: Path = cfg["run_dir"]
    papers = [PaperRecord.model_validate(r) for r in read_jsonl(run_dir / "papers.jsonl")]
    ledger = read_jsonl(run_dir / "ledger.jsonl")
    e1_by_id = {r["paper_id"]: r for r in ledger if r["condition"] == "E1"}
    return papers, e1_by_id


def run_p0_det(split: str, out_dir: Path) -> dict[str, Any]:
    """Run deterministic Variant B + checker.py diagnostics and P0_det filtering."""
    papers, e1_by_id = load_split_e1_data(split)
    diagnostics_rows: list[dict[str, Any]] = []
    p0_records: list[dict[str, Any]] = []

    total_e1_raw = 0
    total_e3_varb = 0
    total_p0_kept = 0
    total_hard_dropped = 0
    total_soft_warned = 0

    for paper in papers:
        row = e1_by_id.get(paper.paper_id, {"status": "missing", "candidates": []})
        raw_cands = row.get("candidates", []) if row.get("status") == "completed" else []
        total_e1_raw += len(raw_cands)

        audits = audit_candidates(paper, raw_cands, allow_adjacent_spans=True)
        e3_varb_cands: list[dict[str, Any]] = []
        p0_kept_cands: list[dict[str, Any]] = []
        flagged_for_p1: list[dict[str, Any]] = []
        locked_for_p1: list[dict[str, Any]] = []

        for audit in audits:
            if not retained(audit, True):
                continue
            raw = audit["raw"]
            cand_4 = {
                "entity_id": raw["entity_id"],
                "entity_type": raw["entity_type"],
                "mention": raw["mention"],
                "evidence_sentence": raw["evidence_sentence"],
            }
            e3_varb_cands.append(cand_4)
            total_e3_varb += 1

            # Evaluate C1-C4 via checker.py (C1 already aligned by Variant B;
            # run full check_candidate for complete transparency)
            codes = checker.check_candidate(
                cand_4["entity_type"],
                cand_4["mention"],
                cand_4["evidence_sentence"],
                abstract=paper.abstract,
            )
            # Exclude C1_EVIDENCE_NOT_ALIGNED discrepancies only if core Variant B accepted
            # (keep raw checker codes logged verbatim!)
            non_c1_codes = [c for c in codes if not c.startswith("C1_")]
            hard_codes = [c for c in non_c1_codes if c in checker.HARD_REJECT_RULES]
            soft_codes = [c for c in non_c1_codes if c in checker.SOFT_WARNING_RULES]
            dropped_p0 = bool(hard_codes)

            if dropped_p0:
                total_hard_dropped += 1
            else:
                p0_kept_cands.append(cand_4)
                total_p0_kept += 1

            if soft_codes and not dropped_p0:
                total_soft_warned += 1

            diag = {
                "split": split,
                "paper_id": paper.paper_id,
                "candidate_id": audit["candidate_id"],
                "entity_id": cand_4["entity_id"],
                "entity_type": cand_4["entity_type"],
                "mention": cand_4["mention"],
                "normalized_mention": normalize(cand_4["mention"]),
                "evidence_sentence": cand_4["evidence_sentence"],
                "all_checker_codes": codes,
                "hard_codes": hard_codes,
                "soft_codes": soft_codes,
                "dropped_in_p0_det": dropped_p0,
                "flagged_for_p1": bool(hard_codes or soft_codes),
            }
            diagnostics_rows.append(diag)

            if hard_codes or soft_codes:
                flagged_for_p1.append(
                    {
                        **cand_4,
                        "hard_codes": hard_codes,
                        "soft_codes": soft_codes,
                        "triggered_codes": hard_codes + soft_codes,
                    }
                )
            else:
                locked_for_p1.append(cand_4)

        p0_records.append(
            {
                "split": split,
                "paper_id": paper.paper_id,
                "e3_varb_candidates": e3_varb_cands,
                "p0_det_candidates": p0_kept_cands,
                "locked_unflagged_candidates": locked_for_p1,
                "flagged_for_p1_candidates": flagged_for_p1,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    diag_path = out_dir / f"{split}_checker_diagnostics.jsonl"
    p0_path = out_dir / f"{split}_p0_det.jsonl"
    write_jsonl(diag_path, diagnostics_rows)
    write_jsonl(p0_path, p0_records)

    meta = {
        "split": split,
        "checker_sha256": sha256_file(EXP_DIR / "checker.py"),
        "papers_count": len(papers),
        "e1_raw_candidates": total_e1_raw,
        "e3_varb_candidates": total_e3_varb,
        "p0_det_kept_candidates": total_p0_kept,
        "p0_det_hard_dropped": total_hard_dropped,
        "p0_det_soft_warned_kept": total_soft_warned,
        "papers_with_flagged_candidates": sum(
            1 for r in p0_records if r["flagged_for_p1_candidates"]
        ),
        "total_flagged_for_p1": sum(
            len(r["flagged_for_p1_candidates"]) for r in p0_records
        ),
        "diagnostics_sha256": sha256_file(diag_path),
        "p0_det_sha256": sha256_file(p0_path),
    }
    write_json(out_dir / f"{split}_p0_meta.json", meta)
    return meta


def build_refinement_user_prompt(paper: PaperRecord, flagged: list[dict[str, Any]]) -> str:
    items_payload = []
    for item in flagged:
        rules_desc = [
            f"{code}: {RULE_GUIDANCE.get(code, 'Check entity boundary strictly.')}"
            for code in item["triggered_codes"]
        ]
        items_payload.append(
            {
                "entity_id": item["entity_id"],
                "entity_type": item["entity_type"],
                "mention": item["mention"],
                "evidence_sentence": item["evidence_sentence"],
                "triggered_rules": rules_desc,
            }
        )
    return (
        f"Abstract:\n{paper.abstract}\n\n"
        f"Flagged candidates to audit (decide KEEP / TRIM / SPLIT / DROP for each):\n"
        f"{json.dumps(items_payload, ensure_ascii=False, indent=2)}\n"
    )


def call_openai_compatible_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    timeout_seconds: float = 60.0,
) -> dict[str, Any]:
    """Call OpenAI-compatible /chat/completions via httpx with temperature=0."""
    import httpx  # imported lazily so offline P0_det never needs SSL

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 2048,
        "thinking": {"type": "disabled"},
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    t0 = time.perf_counter()
    with httpx.Client(timeout=timeout_seconds) as client:
        resp = client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        )
        resp.raise_for_status()
        body = resp.json()
    elapsed = time.perf_counter() - t0
    choice = body["choices"][0]
    return {
        "content": choice["message"]["content"],
        "returned_model": body.get("model"),
        "finish_reason": choice.get("finish_reason"),
        "usage": body.get("usage", {}),
        "elapsed_seconds": round(elapsed, 4),
    }


def apply_p1_deterministic_gate(
    paper: PaperRecord,
    locked_candidates: list[dict[str, Any]],
    flagged_candidates: list[dict[str, Any]],
    decisions_by_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Combine locked unflagged candidates + gated P1 refinements."""
    final_cands: list[dict[str, Any]] = list(locked_candidates)
    gate_logs: list[dict[str, Any]] = []

    for orig in flagged_candidates:
        eid = orig["entity_id"]
        dec = decisions_by_id.get(eid)
        if not dec or not isinstance(dec, dict):
            # Fallback to P0_det policy on missing decision
            fallback_keep = not bool(orig["hard_codes"])
            if fallback_keep:
                final_cands.append(
                    {k: orig[k] for k in checker.VALID_CANDIDATE_KEYS}
                )
            gate_logs.append(
                {
                    "entity_id": eid,
                    "original_mention": orig["mention"],
                    "entity_type": orig["entity_type"],
                    "triggered_codes": orig["triggered_codes"],
                    "action": "MISSING_FALLBACK",
                    "accepted_mentions": [orig["mention"]] if fallback_keep else [],
                    "rejected_mentions": [],
                    "reason": "Missing LLM decision; fell back to P0_det policy.",
                }
            )
            continue

        action = str(dec.get("action", "")).upper().strip()
        raw_mentions = dec.get("refined_mentions", [])
        if not isinstance(raw_mentions, list):
            raw_mentions = []
        reason = str(dec.get("reason", ""))

        accepted_mentions: list[str] = []
        rejected_mentions: list[dict[str, Any]] = []

        if action == "DROP":
            pass
        elif action in {"KEEP", "TRIM", "SPLIT"}:
            cand_mentions = [str(m).strip() for m in raw_mentions if isinstance(m, str) and m.strip()]
            if action == "KEEP" and not cand_mentions:
                cand_mentions = [orig["mention"]]
            for idx, m_str in enumerate(cand_mentions):
                sub_eid = eid if idx == 0 else f"{eid}_s{idx}"
                sub_cand = {
                    "entity_id": sub_eid,
                    "entity_type": orig["entity_type"],
                    "mention": m_str,
                    "evidence_sentence": orig["evidence_sentence"],
                }
                # Re-verify verbatim containment & alignment (C1) + no hard shape/role violation
                audits = audit_candidates(paper, [sub_cand], allow_adjacent_spans=True)
                if not audits or not retained(audits[0], True):
                    rejected_mentions.append(
                        {"mention": m_str, "gate_reason": "failed_c1_verbatim_alignment"}
                    )
                    continue
                re_codes = checker.check_candidate(
                    sub_cand["entity_type"],
                    sub_cand["mention"],
                    sub_cand["evidence_sentence"],
                    abstract=paper.abstract,
                )
                re_hard = [
                    c for c in re_codes
                    if not c.startswith("C1_") and c in checker.HARD_REJECT_RULES
                ]
                # Allow KEEP on R9 soft warning only; block any remaining hard violation
                if re_hard:
                    rejected_mentions.append(
                        {"mention": m_str, "gate_reason": f"remaining_hard_rules:{','.join(re_hard)}"}
                    )
                    continue
                final_cands.append(sub_cand)
                accepted_mentions.append(m_str)
        else:
            rejected_mentions.append({"mention": orig["mention"], "gate_reason": f"invalid_action:{action}"})

        gate_logs.append(
            {
                "entity_id": eid,
                "original_mention": orig["mention"],
                "entity_type": orig["entity_type"],
                "triggered_codes": orig["triggered_codes"],
                "action": action,
                "accepted_mentions": accepted_mentions,
                "rejected_mentions": rejected_mentions,
                "reason": reason,
            }
        )

    return final_cands, gate_logs


def run_p1_refine(split: str, out_dir: Path, max_papers: int | None = None) -> dict[str, Any]:
    """Run 1-round counterexample-guided LLM refinement on flagged candidates."""
    p0_path = out_dir / f"{split}_p0_det.jsonl"
    if not p0_path.exists():
        run_p0_det(split, out_dir)

    dotenv = load_dotenv(REPO_ROOT / ".env")
    base_url = os.environ.get("LLM_BASE_URL") or dotenv.get("LLM_BASE_URL", "https://api.deepseek.com")
    api_key = os.environ.get("LLM_API_KEY") or dotenv.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL") or dotenv.get("LLM_MODEL", "deepseek-v4-flash")
    timeout_s = float(os.environ.get("LLM_TIMEOUT_SECONDS") or dotenv.get("LLM_TIMEOUT_SECONDS", "60"))

    if not api_key:
        raise RuntimeError("LLM_API_KEY is not set in environment or academic_kg_prototype/.env")

    papers, _ = load_split_e1_data(split)
    papers_by_id = {p.paper_id: p for p in papers}
    p0_records = read_jsonl(p0_path)

    frozen_rows: list[dict[str, Any]] = []
    api_calls = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for rec in p0_records:
        pid = rec["paper_id"]
        paper = papers_by_id[pid]
        flagged = rec["flagged_for_p1_candidates"]
        locked = rec["locked_unflagged_candidates"]

        if not flagged or (max_papers is not None and api_calls >= max_papers):
            frozen_rows.append(
                {
                    "split": split,
                    "paper_id": pid,
                    "api_called": False,
                    "flagged_count": len(flagged),
                    "p1_candidates": locked if not flagged else rec["p0_det_candidates"],
                    "gate_logs": [],
                }
            )
            continue

        user_prompt = build_refinement_user_prompt(paper, flagged)
        messages = [
            {"role": "system", "content": REFINEMENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        req_sha = digest({"model": model, "temperature": 0.0, "messages": messages})
        resp = call_openai_compatible_chat(base_url, api_key, model, messages, timeout_seconds=timeout_s)
        api_calls += 1

        usage = resp.get("usage") or {}
        total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
        total_completion_tokens += int(usage.get("completion_tokens") or 0)

        parse_error = None
        decisions_by_id: dict[str, dict[str, Any]] = {}
        try:
            parsed = json.loads(resp["content"])
            decs = parsed.get("decisions", []) if isinstance(parsed, dict) else []
            for d in decs:
                if isinstance(d, dict) and isinstance(d.get("entity_id"), str):
                    decisions_by_id[d["entity_id"]] = d
        except Exception as exc:
            parse_error = f"{type(exc).__name__}: {exc}"

        final_cands, gate_logs = apply_p1_deterministic_gate(
            paper, locked, flagged, decisions_by_id
        )
        frozen_rows.append(
            {
                "split": split,
                "paper_id": pid,
                "api_called": True,
                "flagged_count": len(flagged),
                "request_sha256": req_sha,
                "requested_model": model,
                "returned_model": resp.get("returned_model"),
                "finish_reason": resp.get("finish_reason"),
                "usage": usage,
                "elapsed_seconds": resp.get("elapsed_seconds"),
                "raw_response": resp.get("content"),
                "parse_error": parse_error,
                "p1_candidates": final_cands,
                "gate_logs": gate_logs,
            }
        )
        print(
            f"[P1_refine] {api_calls:02d} paper={pid} flagged={len(flagged)} "
            f"kept={len(final_cands)} ({resp.get('elapsed_seconds')}s)",
            flush=True,
        )

    out_path = out_dir / f"{split}_frozen_refinements.jsonl"
    write_jsonl(out_path, frozen_rows)
    meta = {
        "split": split,
        "checker_sha256": sha256_file(EXP_DIR / "checker.py"),
        "requested_model": model,
        "temperature": 0.0,
        "api_calls": api_calls,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "frozen_refinements_sha256": sha256_file(out_path),
    }
    write_json(out_dir / f"{split}_p1_meta.json", meta)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KG-P2 deterministic filter and P1 refinement.")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--mode", choices=["p0_det", "p1_refine", "all"], default="all")
    parser.add_argument("--max-papers", type=int, default=None)
    args = parser.parse_args()

    out_dir = EXP_DIR / "results"
    if args.mode in {"p0_det", "all"}:
        p0_meta = run_p0_det(args.split, out_dir)
        print(json.dumps({"p0_det": p0_meta}, ensure_ascii=False, indent=2))
    if args.mode in {"p1_refine", "all"}:
        p1_meta = run_p1_refine(args.split, out_dir, max_papers=args.max_papers)
        print(json.dumps({"p1_refine": p1_meta}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
