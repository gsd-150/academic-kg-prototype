"""Generate a factual English report and optional standalone research figures."""

from pathlib import Path

from academic_kg.research_v2.core import REPLAY_VERSION, STRUCTURED_HEADINGS_REPLAY_VERSION


def write_report(out: Path, summary: dict):
    def percentage(x):
        return "N/A" if x is None else f"{x * 100:.2f}%"
    rows = ["| Configuration | TP | FP | FN | Precision | Recall | F1 | Completed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    costs = ["| Configuration | Generation source | Requests represented | New requests | Known input/output tokens | Unknown usage |",
             "|---|---|---:|---:|---|---:|"]
    for c, r in summary["conditions"].items():
        rows.append(f"| {c} | {r['tp']} | {r['fp']} | {r['fn']} | {percentage(r['precision'])} | {percentage(r['recall'])} | {percentage(r['f1'])} | {r['completed_papers']}/{r['planned_papers']} |")
        cost = r.get("generation_cost", {})
        costs.append(f"| {c} | {r['generation_source']} | {cost.get('source_requests', 0)} | {cost.get('new_requests', 0)} | {cost.get('known_prompt_tokens', 0)}/{cost.get('known_completion_tokens', 0)} | {cost.get('unknown_usage_attempts', 0)} |")
    primary = summary["comparisons"].get("E3-E0")
    heading_note = ""
    if summary.get("replay_version") == STRUCTURED_HEADINGS_REPLAY_VERSION:
        heading_note = " This development replay also accepts the complete prose after a recognized section label when the abstract has at least two distinct section labels."
    elif summary.get("replay_version") == REPLAY_VERSION:
        heading_note = " The checker also accepts an exact quote from the start of one prepared span through the end of the next."
    comparison = "No E3-E0 comparison is defined for this backend."
    if primary:
        comparison_kind = "prespecified" if primary["primary"] else "exploratory"
        comparison = (f"The {comparison_kind} E3 minus E0 micro-F1 difference is {primary['difference']:.4f}, "
                      f"with a paired paper bootstrap 95% interval [{primary['ci95'][0]:.4f}, {primary['ci95'][1]:.4f}] "
                      f"({primary['resamples']} resamples, seed {primary['seed']}). Interpretation: {primary['interpretation']}. "
                      "An interval spanning zero does not establish equivalence. The interval describes paper sampling sensitivity, not generation randomness.")
    body = f"""# Evidence-Linked Entity Extraction from Software Engineering Abstracts

Run: `{summary['run_id']}`. Split: `{summary['split']}`. Backend: `{summary['backend']}`.

**Status: {summary['note']}**

## Task and scope

The task identifies explicitly named Method, Dataset and Metric mentions in abstracts. Titles are metadata and are never model input. The unit of evaluation is a unique normalized mention plus type within a paper. This task does not infer use, evaluation roles, scientific relations, or semantic entailment. The legacy demonstration and its historical results are separate.

## Experimental controls

E0 and E1 use the same JSON contract and evidence request. E1 alone adds type definitions. E2 replays E0 candidates with text evidence filtering; E3 replays E1 candidates. No new generation is billed for either replay. Every structurally invalid item is rejected identically in all conditions. Envelope errors may trigger one format repair; item errors remain in the audit. Transport retries are disabled. The request and observed-token limits are saved in run.json. The token stop threshold is checked between calls and is not a provider billing cap.

Mention keys use NFKC, collapsed whitespace, trimming and casefolding, without semantic or abbreviation merging. Complete-sentence evidence alignment joins author-year citations before comparing whitespace-normalized source and quote.{heading_note} Mention containment reuses legacy Unicode/case/punctuation folding and token boundaries. Passing these checks does not validate the entity type or citation semantics.

## Data, annotation and reproducibility

This report covers {len(summary['paper_ids'])} planned papers. All IDs, dataset and gold checksums are in summary.json. Human annotation is required for real runs; mock fixture annotations cannot establish model quality. Failed, unrecorded and budget-exhausted inputs remain in the denominator with empty predictions. Legal empty responses are counted separately. The exact source abstracts and sentence positions are retained in papers.jsonl and the audit. Candidate eligibility and topic limits constrain generalization.

Dataset SHA256: `{summary['papers_sha256']}`.

Gold SHA256: `{summary['gold_sha256']}`.

Configuration SHA256: `{summary['config_sha256']}`.

## Entity results

{chr(10).join(rows)}

{comparison}

Per-type counts and auxiliary comparisons are in summary.json. Case selection is fixed by paper ID, candidate ID and configuration; examples do not estimate error prevalence. Candidate semantic categories are provisional flags until a human verifies them.

## Filtering and evidence

The retention figure counts unique entities, so removing a duplicate candidate does not imply losing an entity. Original evidence alignment, structurally valid candidate acceptance and independently reviewed semantic support are distinct measures. Undefined evidence rates are N/A. Human support rates remain N/A until the blinded candidate-union review is completed. Pure omissions are exported separately in missed_entities.jsonl rather than inferred only from generated candidates.

See casebook.md for observations, original abstracts, gold keys and filtering actions. Hypotheses and personal judgments are deliberately left pending human verification.

## Cost and completion

{chr(10).join(costs)}

Total unique provider requests: {summary['cost']['unique_provider_requests']}. Known input tokens: {summary['cost']['known_prompt_tokens']}. Known output tokens: {summary['cost']['known_completion_tokens']}. Attempts with unknown usage: {summary['cost']['attempts_with_unknown_usage']}. Money: N/A; no verified tariff or invoice was supplied. Source generation times include provider/network delay; filtering time is recorded separately.

## Limits and subsequent work

Strict surface keys penalize boundary differences and do not merge abbreviations with full names. Source text alignment is not semantic validation. A single run cannot characterize model randomness. The planned behavior variants require human confirmation of meaning and gold offsets. The GLiNER assessment and any optional E4 must be resolved on development data before freeze; this report does not assert that either was run. Test-derived modifications need a separate evaluation.

## Scope note

This report is generated automatically from archived run outputs and checksums. Manual verification of boundary cases and domain interpretations should accompany any downstream conclusions.
"""
    (out / "report.md").write_text(body, encoding="utf-8")


def plot_summary(summary: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=False)
    conditions = list(summary["conditions"])
    records = summary["conditions"]
    label = "MOCK — plumbing only" if not summary["scientific_result"] else f"{summary['split']} — {summary['run_id']}"
    colors = ["#195e50", "#58997c", "#bd9649"]
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        x = list(range(len(conditions)))
        for j, metric in enumerate(("precision", "recall", "f1")):
            ax.bar([v + (j - 1) * .24 for v in x], [records[c][metric] for c in conditions], width=.23, color=colors[j], label=metric)
        ax.set(xticks=x, xticklabels=conditions, ylim=(0, 1.07), ylabel="Exact typed entity score", title=label)
        ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(.5, -.12))
        fig.savefig(out / "entity_scores.png", dpi=180)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        retention = ("correct_retained", "incorrect_retained", "correct_removed", "incorrect_removed")
        for j, key in enumerate(retention):
            ax.bar([v + (j - 1.5) * .19 for v in x], [records[c]["retention"][key] for c in conditions], width=.18, label=key.replace("_", " "))
        ax.set(xticks=x, xticklabels=conditions, ylabel="Unique paper/type/mention entities", title=label)
        ax.legend(fontsize=8, ncols=2, loc="upper center", bbox_to_anchor=(.5, -.12))
        fig.savefig(out / "retention.png", dpi=180)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        axes[0].bar(conditions, [records[c]["completion_rate"] for c in conditions], color=colors[0])
        axes[0].set(ylim=(0, 1.05), ylabel="Completed / planned", title="Completion (all inputs)")
        axes[1].bar(conditions, [records[c]["generation_cost"]["source_requests"] for c in conditions], color=colors[1])
        axes[1].set(ylabel="Source generation requests", title="E2/E3 reuse E0/E1 requests")
        axes[1].set_ylim(bottom=0)
        fig.suptitle(label)
        fig.savefig(out / "cost_completion.png", dpi=180)
        plt.close(fig)
