"""Evaluate KG-P2 ablation: E3_frozen vs E3_varB vs P0_det vs P1_refine.

Computes exact-match micro-F1 (overall and by entity type), 10,000-resample
paired bootstrap 95% CIs (seed=20261028), per-rule TP/FP transfer matrix,
and semantic support cross-check against the 2026-11-22 303-item review.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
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
    TYPES,
    audit_candidates,
    digest,
    entity_keys,
    normalize,
    read_json,
    read_jsonl,
    write_json,
)
from academic_kg.research_v2.evaluation import (  # noqa: E402
    aggregate,
    counts,
    paired_bootstrap,
)
from run_refinement import SPLIT_CONFIG, load_split_e1_data  # noqa: E402

SEMANTIC_REVIEW_PATH = (
    REPO_ROOT
    / "results"
    / "kg_v2"
    / "formal_evidence_review_20261122"
    / "evidence-review.cleaned_20261122.json"
)


def unique_keys(candidates: list[dict[str, Any]]) -> set[tuple[str, str]]:
    return {(c["entity_type"], normalize(c["mention"])) for c in candidates}


def order_examples(report: dict[str, Any]) -> dict[str, Any]:
    for name, examples in report["p1_transfer"].items():
        if name.endswith("_examples"):
            examples.sort(key=lambda row: (row["paper_id"], row["entity_type"], row["mention"]))
    return report


def load_semantic_lookup(split: str = "test") -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str, str], bool]]:
    by_exact: dict[str, dict[str, Any]] = {}
    by_paper_key: dict[tuple[str, str, str], bool] = {}
    sources = [
        SEMANTIC_REVIEW_PATH,
        EXP_DIR / "results" / f"{split}_p1_new_candidates_reviewed.json",
    ]
    for src_path in sources:
        if not src_path.exists():
            continue
        data = read_json(src_path)
        items = data.get("items", data) if isinstance(data, dict) else data
        for it in items:
            rid = it.get("review_id")
            if rid and it.get("supported") is not None:
                by_exact[rid] = it
            pkey = (it["paper_id"], it["entity_type"], normalize(it["mention"]))
            if it.get("supported") is not None:
                by_paper_key[pkey] = bool(it["supported"])
    return by_exact, by_paper_key


def compute_semantic_coverage(
    paper_candidates: dict[str, list[dict[str, Any]]],
    sem_by_exact: dict[str, dict[str, Any]],
    sem_by_key: dict[tuple[str, str, str], bool],
    papers_by_id: dict[str, PaperRecord],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    supported_true = 0
    supported_false = 0
    unreviewed: list[dict[str, Any]] = []
    seen_unique = set()

    for pid, cands in paper_candidates.items():
        for c in cands:
            ukey = (pid, c["entity_type"], normalize(c["mention"]))
            if ukey in seen_unique:
                continue
            seen_unique.add(ukey)
            rid = digest([pid, c["entity_type"], c["mention"], c["evidence_sentence"]])
            verdict = None
            if rid in sem_by_exact and sem_by_exact[rid].get("supported") is not None:
                verdict = bool(sem_by_exact[rid]["supported"])
            elif ukey in sem_by_key:
                verdict = sem_by_key[ukey]

            if verdict is True:
                supported_true += 1
            elif verdict is False:
                supported_false += 1
            else:
                unreviewed.append(
                    {
                        "review_id": rid,
                        "paper_id": pid,
                        "abstract": papers_by_id[pid].abstract,
                        "entity_type": c["entity_type"],
                        "mention": c["mention"],
                        "evidence_sentence": c["evidence_sentence"],
                        "supported": None,
                        "notes": "",
                    }
                )

    total = len(seen_unique)
    reviewed = supported_true + supported_false
    summary = {
        "unique_retained_candidates": total,
        "reviewed_count": reviewed,
        "unreviewed_new_count": len(unreviewed),
        "supported_true": supported_true,
        "supported_false": supported_false,
        "rate_over_reviewed": round(supported_true / reviewed, 6) if reviewed else None,
        "rate_lower_bound_all": round(supported_true / total, 6) if total else None,
        "rate_upper_bound_all": round((supported_true + len(unreviewed)) / total, 6)
        if total
        else None,
    }
    return summary, unreviewed


def evaluate_split(split: str, out_dir: Path | None = None) -> dict[str, Any]:
    archived = EXP_DIR / "results"
    p0_path = archived / f"{split}_p0_det.jsonl"
    diag_path = archived / f"{split}_checker_diagnostics.jsonl"
    p1_path = archived / f"{split}_frozen_refinements.jsonl"
    if not p0_path.exists():
        raise FileNotFoundError(f"Run `run_refinement.py --split {split} --mode p0_det` first.")
    if out_dir is None:
        out_dir = archived
    else:
        out_dir.mkdir(parents=True, exist_ok=False)

    papers, e1_by_id = load_split_e1_data(split)
    papers_by_id = {p.paper_id: p for p in papers}
    gold = read_json(SPLIT_CONFIG[split]["gold_path"])
    gold_by_id = {
        r["paper_id"]: {(e["entity_type"], normalize(e["mention"])) for e in r["entities"]}
        for r in gold["papers"]
    }

    p0_by_id = {r["paper_id"]: r for r in read_jsonl(p0_path)}
    p1_by_id = {r["paper_id"]: r for r in read_jsonl(p1_path)} if p1_path.exists() else {}
    has_p1 = bool(p1_by_id)

    configs = ["E3_frozen", "E3_varB", "P0_det"] + (["P1_refine"] if has_p1 else [])
    per_paper_counts: dict[str, list[dict[str, int]]] = {c: [] for c in configs}
    per_type_counts: dict[str, dict[str, list[dict[str, int]]]] = {
        c: {t: [] for t in TYPES} for c in configs
    }
    paper_cands_by_cfg: dict[str, dict[str, list[dict[str, Any]]]] = {c: {} for c in configs}

    for paper in papers:
        pid = paper.paper_id
        g = gold_by_id[pid]
        row = e1_by_id.get(pid, {"status": "missing", "candidates": []})
        raw_cands = row.get("candidates", []) if row.get("status") == "completed" else []

        # 1. E3_frozen (legacy single-span alignment)
        audits_legacy = audit_candidates(paper, raw_cands, allow_adjacent_spans=False)
        e3_frozen_keys = entity_keys(audits_legacy, True)
        e3_frozen_cands = [
            {k: a["raw"][k] for k in checker.VALID_CANDIDATE_KEYS}
            for a in audits_legacy
            if a["structural_valid"] and a["evidence_aligned"] and a["mention_supported"]
        ]

        # 2. E3_varB & 3. P0_det
        e3_varb_cands = p0_by_id[pid]["e3_varb_candidates"]
        p0_det_cands = p0_by_id[pid]["p0_det_candidates"]

        cfg_data = {
            "E3_frozen": (e3_frozen_keys, e3_frozen_cands),
            "E3_varB": (unique_keys(e3_varb_cands), e3_varb_cands),
            "P0_det": (unique_keys(p0_det_cands), p0_det_cands),
        }
        if has_p1:
            p1_cands = p1_by_id[pid]["p1_candidates"]
            cfg_data["P1_refine"] = (unique_keys(p1_cands), p1_cands)

        for cfg_name, (pred_keys, cands_list) in cfg_data.items():
            paper_cands_by_cfg[cfg_name][pid] = cands_list
            per_paper_counts[cfg_name].append(counts(pred_keys, g))
            for t in TYPES:
                per_type_counts[cfg_name][t].append(
                    counts({k for k in pred_keys if k[0] == t}, {k for k in g if k[0] == t})
                )

    metrics = {}
    for cfg_name in configs:
        overall = aggregate(per_paper_counts[cfg_name])
        by_type = {t: aggregate(per_type_counts[cfg_name][t]) for t in TYPES}
        metrics[cfg_name] = {**overall, "by_type": by_type}

    comparisons = {
        "E3_varB_minus_E3_frozen": paired_bootstrap(per_paper_counts["E3_frozen"], per_paper_counts["E3_varB"]),
        "P0_det_minus_E3_frozen": paired_bootstrap(per_paper_counts["E3_frozen"], per_paper_counts["P0_det"]),
        "P0_det_minus_E3_varB": paired_bootstrap(per_paper_counts["E3_varB"], per_paper_counts["P0_det"]),
    }
    if has_p1:
        comparisons["P1_refine_minus_E3_frozen"] = paired_bootstrap(
            per_paper_counts["E3_frozen"], per_paper_counts["P1_refine"]
        )
        comparisons["P1_refine_minus_E3_varB"] = paired_bootstrap(
            per_paper_counts["E3_varB"], per_paper_counts["P1_refine"]
        )
        comparisons["P1_refine_minus_P0_det"] = paired_bootstrap(
            per_paper_counts["P0_det"], per_paper_counts["P1_refine"]
        )

    # Per-rule breakdown on P0_det (unique per paper)
    diag_rows = read_jsonl(diag_path)
    p0_rule_stats: dict[str, Counter] = defaultdict(Counter)
    p0_tp_dropped_examples: list[dict[str, Any]] = []
    p0_fp_dropped_examples: list[dict[str, Any]] = []
    seen_rule_keys = set()
    for d in diag_rows:
        pid = d["paper_id"]
        ukey = (d["entity_type"], d["normalized_mention"])
        in_gold = ukey in gold_by_id[pid]
        for code in d["hard_codes"] + d["soft_codes"]:
            rk = (pid, ukey, code)
            if rk in seen_rule_keys:
                continue
            seen_rule_keys.add(rk)
            p0_rule_stats[code]["triggered"] += 1
            if code in checker.HARD_REJECT_RULES:
                if in_gold:
                    p0_rule_stats[code]["tp_regressed"] += 1
                else:
                    p0_rule_stats[code]["fp_removed"] += 1
            else:
                if in_gold:
                    p0_rule_stats[code]["soft_in_gold"] += 1
                else:
                    p0_rule_stats[code]["soft_not_in_gold"] += 1
        if d["dropped_in_p0_det"]:
            ex = {
                "paper_id": pid,
                "entity_type": d["entity_type"],
                "mention": d["mention"],
                "hard_codes": d["hard_codes"],
            }
            if in_gold:
                p0_tp_dropped_examples.append(ex)
            else:
                p0_fp_dropped_examples.append(ex)

    # P1_refine transfer stats (unique entity transitions vs E3_varB)
    p1_transfer: dict[str, Any] = {}
    if has_p1:
        action_counts = Counter()
        tp_regressed_p1: list[dict[str, Any]] = []
        tp_recovered_p1: list[dict[str, Any]] = []
        fp_removed_p1: list[dict[str, Any]] = []
        fp_added_p1: list[dict[str, Any]] = []
        gate_rejections = 0

        for paper in papers:
            pid = paper.paper_id
            g = gold_by_id[pid]
            before = unique_keys(p0_by_id[pid]["e3_varb_candidates"])
            after = unique_keys(p1_by_id[pid]["p1_candidates"])
            for k in (before & g) - after:
                tp_regressed_p1.append({"paper_id": pid, "entity_type": k[0], "mention": k[1]})
            for k in (after & g) - before:
                tp_recovered_p1.append({"paper_id": pid, "entity_type": k[0], "mention": k[1]})
            for k in (before - g) - after:
                fp_removed_p1.append({"paper_id": pid, "entity_type": k[0], "mention": k[1]})
            for k in (after - g) - before:
                fp_added_p1.append({"paper_id": pid, "entity_type": k[0], "mention": k[1]})
            for gl in p1_by_id[pid].get("gate_logs", []):
                action_counts[gl["action"]] += 1
                gate_rejections += len(gl.get("rejected_mentions", []))

        p1_transfer = {
            "action_counts": dict(action_counts),
            "deterministic_gate_rejections": gate_rejections,
            "fp_removed_count": len(fp_removed_p1),
            "tp_recovered_count": len(tp_recovered_p1),
            "tp_regressed_count": len(tp_regressed_p1),
            "fp_added_count": len(fp_added_p1),
            "tp_recovered_examples": tp_recovered_p1,
            "tp_regressed_examples": tp_regressed_p1,
            "fp_added_examples": fp_added_p1,
        }

    semantic_summary: dict[str, Any] = {}
    if split == "test":
        sem_exact, sem_key = load_semantic_lookup(split)
        for cfg_name in configs:
            s_sum, unrev = compute_semantic_coverage(
                paper_cands_by_cfg[cfg_name], sem_exact, sem_key, papers_by_id
            )
            semantic_summary[cfg_name] = s_sum
            if cfg_name == "P1_refine" and unrev:
                write_json(
                    out_dir / f"{split}_p1_new_candidates_for_manual_review.json",
                    {"split": split, "count": len(unrev), "items": unrev},
                )

    report = {
        "split": split,
        "configs": configs,
        "metrics": metrics,
        "paired_bootstrap": comparisons,
        "p0_rule_stats": {k: dict(v) for k, v in sorted(p0_rule_stats.items())},
        "p0_tp_dropped_examples": p0_tp_dropped_examples,
        "p0_fp_dropped_count": len(p0_fp_dropped_examples),
        "p1_transfer": p1_transfer,
        "semantic_support_crosscheck": semantic_summary,
    }
    order_examples(report)
    write_json(out_dir / f"{split}_summary_matrix.json", report)
    write_markdown_report(out_dir / f"{split}_summary_matrix.md", report)
    return report


def write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    lines = [
        f"# KG-P2 Ablation Summary (`{report['split']}` split)",
        "",
        "## 1. Exact-Match Micro-F1 Comparison",
        "",
        "| Config | TP | FP | FN | Precision | Recall | micro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in report["configs"]:
        m = report["metrics"][c]
        lines.append(
            f"| `{c}` | {m['tp']} | {m['fp']} | {m['fn']} | "
            f"{m['precision']*100:.2f}% | {m['recall']*100:.2f}% | **{m['f1']*100:.2f}%** |"
        )

    lines += [
        "",
        "## 2. Paired Bootstrap 95% CI (10,000 resamples, seed=20261028)",
        "",
        "| Comparison | Δ micro-F1 | 95% CI | Interpretation |",
        "|---|---:|---|---|",
    ]
    for name, b in report["paired_bootstrap"].items():
        lo, hi = b["ci95"]
        lines.append(
            f"| `{name}` | {b['difference']*100:+.2f} pp | "
            f"[{lo*100:+.2f}, {hi*100:+.2f}] | {b['interpretation']} |"
        )

    lines += [
        "",
        "## 3. Per-Rule Trigger & Impact (`P0_det` over `E3_varB`)",
        "",
        "| Rule Code | Kind | Triggered | FP Removed | TP Regressed | Soft (In Gold / Not In Gold) |",
        "|---|---|---:|---:|---:|---|",
    ]
    for code, st in report["p0_rule_stats"].items():
        kind = "HARD" if code in checker.HARD_REJECT_RULES else "SOFT"
        soft_str = (
            f"{st.get('soft_in_gold', 0)} / {st.get('soft_not_in_gold', 0)}"
            if kind == "SOFT"
            else "—"
        )
        lines.append(
            f"| `{code}` | {kind} | {st.get('triggered', 0)} | "
            f"{st.get('fp_removed', 0)} | {st.get('tp_regressed', 0)} | {soft_str} |"
        )

    if report["p0_tp_dropped_examples"]:
        lines += ["", "### P0_det TP Regressed Cases"]
        for ex in report["p0_tp_dropped_examples"]:
            lines.append(
                f"- `{ex['paper_id']}` | {ex['entity_type']} | `{ex['mention']}` | {ex['hard_codes']}"
            )

    if report["p1_transfer"]:
        t = report["p1_transfer"]
        lines += [
            "",
            "## 4. P1_refine Transition Audit (vs `E3_varB`)",
            "",
            f"- LLM Actions: `{t['action_counts']}`",
            f"- Deterministic Gate Rejections: `{t['deterministic_gate_rejections']}`",
            f"- `FP_removed = {t['fp_removed_count']}`, `TP_recovered = {t['tp_recovered_count']}`, "
            f"`TP_regressed = {t['tp_regressed_count']}`, `FP_added = {t['fp_added_count']}`",
        ]
        if t["tp_recovered_examples"]:
            lines.append("- TP Recovered: " + ", ".join(f"`{x['mention']}` ({x['entity_type']})" for x in t["tp_recovered_examples"]))
        if t["tp_regressed_examples"]:
            lines.append("- TP Regressed: " + ", ".join(f"`{x['mention']}` ({x['entity_type']})" for x in t["tp_regressed_examples"]))
        if t["fp_added_examples"]:
            lines.append("- FP Added: " + ", ".join(f"`{x['mention']}` ({x['entity_type']})" for x in t["fp_added_examples"]))

    if report["semantic_support_crosscheck"]:
        lines += [
            "",
            "## 5. Semantic Support Cross-Check (2026-11-22 303-item Review)",
            "",
            "| Config | Unique Retained | Reviewed | Unreviewed New | Supported True | Rate (Reviewed) | Bounds (All) |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for c in report["configs"]:
            s = report["semantic_support_crosscheck"][c]
            rr = f"{s['rate_over_reviewed']*100:.2f}%" if s["rate_over_reviewed"] is not None else "—"
            lo = f"{s['rate_lower_bound_all']*100:.2f}%" if s["rate_lower_bound_all"] is not None else "—"
            hi = f"{s['rate_upper_bound_all']*100:.2f}%" if s["rate_upper_bound_all"] is not None else "—"
            lines.append(
                f"| `{c}` | {s['unique_retained_candidates']} | {s['reviewed_count']} | "
                f"{s['unreviewed_new_count']} | {s['supported_true']} | **{rr}** | [{lo}, {hi}] |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate KG-P2 ablation matrix.")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--out", type=Path, help="Write replay results to a new directory")
    parser.add_argument("--verify-archive", action="store_true", help="Compare scores and examples with the archived matrix")
    args = parser.parse_args()
    if args.verify_archive and not args.out:
        parser.error("--verify-archive requires a separate --out directory")
    replay = evaluate_split(args.split, args.out)
    if args.verify_archive:
        expected = read_json(EXP_DIR / "results" / f"{args.split}_summary_matrix.json")
        if order_examples(expected) != replay:
            parser.exit(1, f"Replayed {args.split} results differ from the archived matrix.\n")
        print(f"Verified {args.split} scores and diagnostic examples.")
    report = (args.out or EXP_DIR / "results") / f"{args.split}_summary_matrix.md"
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
