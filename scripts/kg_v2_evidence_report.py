"""Render the evidence report from the archived evaluation tables."""

import argparse
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle


PROJECT = Path(__file__).resolve().parents[1]
FORMAL = PROJECT / "results/kg_v2/formal_llm_20261121/evaluation/summary.json"
SEMANTIC = PROJECT / "results/kg_v2/formal_evidence_scored_20261122/summary.json"
FOLLOWUP = PROJECT / "experiments/kg_boundary_refinement/results/test_summary_matrix.json"
INK = colors.HexColor("#152e49")
BLUE = colors.HexColor("#145a92")
DIM = colors.HexColor("#4c6075")
RULE = colors.HexColor("#c4d4e3")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value):
    return f"{value:.2%}"


def render(output, formal_path=FORMAL, semantic_path=SEMANTIC, followup_path=FOLLOWUP):
    formal, semantic, extension = read(formal_path), read(semantic_path), read(followup_path)
    compare = formal["comparisons"]["E3-E0"]
    lo, hi = compare["ci95"]
    refine = extension["paired_bootstrap"]["P1_refine_minus_P0_det"]
    rlo, rhi = refine["ci95"]
    styles = {
        "tag": ParagraphStyle("tag", fontName="Courier-Bold", fontSize=9, leading=14, textColor=BLUE, spaceAfter=11),
        "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=31, leading=35, textColor=INK, spaceAfter=14),
        "sub": ParagraphStyle("sub", fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=INK, spaceBefore=21, spaceAfter=9),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=11, leading=17, textColor=INK, spaceAfter=11),
        "note": ParagraphStyle("note", fontName="Helvetica", fontSize=9, leading=13, textColor=DIM, spaceBefore=10, spaceAfter=8),
        "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=10, leading=14, textColor=INK),
        "number": ParagraphStyle("number", fontName="Helvetica", fontSize=10, leading=14, textColor=INK, alignment=TA_RIGHT),
    }
    story = []

    def para(text, style="body"):
        story.append(Paragraph(text, styles[style]))

    def table(rows, widths):
        cells = [
            [Paragraph(str(value), styles["cell" if col == 0 else "number"]) for col, value in enumerate(row)]
            for row in rows
        ]
        grid = Table(cells, colWidths=widths, hAlign="LEFT")
        grid.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f0f8")),
            ("LINEBELOW", (0, 0), (-1, 0), 1, BLUE),
            ("LINEBELOW", (0, 1), (-1, -1), .35, RULE),
            ("TOPPADDING", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ]))
        story.append(grid)

    para("ACADEMIC KG / TECHNICAL REPORT", "tag")
    para("Evidence-grounded<br/>entity extraction", "title")
    para("Software engineering abstracts support a focused test of what an extraction pipeline can justify "
         "from its source text. The pipeline identifies methods, datasets, and metrics and retains the evidence "
         "for each candidate.")
    para("Frozen comparison", "sub")
    para("The development set contained 30 abstracts. The frozen test set contained 40 abstracts and 204 "
         "reference entities. Scoring deduplicates each entity within its paper and requires an exact match "
         "for the normalized mention and type.")
    names = ("E0", "E1", "E2", "E3")
    labels = ("Basic prompt", "Type guidance", "Basic + quote check", "Guidance + quote check")
    table([["Configuration", "Precision", "Recall", "Micro-F1"]] + [
        [f"{name} / {label}", *(pct(formal["conditions"][name][key]) for key in ("precision", "recall", "f1"))]
        for name, label in zip(names, labels)
    ], [222, 80, 80, 90])
    para(f"E3 improved on E0 by {100 * compare['difference']:.2f} percentage points. The 95% paired "
         f"bootstrap interval was [{100 * lo:+.2f}, {100 * hi:+.2f}] points. Adding the quote check to the "
         "type-guided prompt removed five false positives and four correct entities in this run.", "note")
    para("Evidence files: formal-summary.json and formal-evidence.html.", "note")

    story.append(PageBreak())
    para("ACADEMIC KG / SEMANTIC AUDIT", "tag")
    para("Verbatim matches and<br/>semantic support", "title")
    para("The audit reviewed the configuration-hidden union of 303 candidates. The rubric distinguishes a "
         "named technique from a broad method family and checks whether the cited sentence supports the assigned type.")
    table([["Configuration", "Verbatim alignment", "Semantic support"]] + [
        [name, pct(semantic["conditions"][name]["evidence_alignment_rate"]),
         pct(semantic["conditions"][name]["semantic_support_rate"])] for name in names
    ], [176, 148, 148])
    para("The rates have different denominators", "sub")
    para("For E3, 209 of 215 raw type-guided candidates had a verbatim match. The semantic audit found "
         "support for 114 of the 193 deduplicated candidates retained under E3. Exact spans and semantic "
         "support therefore answer distinct questions.")
    para("The evaluation rubric was fixed prior to scoring. Deterministic checks and automated pre-screening "
         "assisted the initial pass, and key boundary cases and disagreements were manually adjudicated. "
         "Audit judgments agreed with the frozen gold match status on 291 of 303 candidates.")
    para("Evidence files: semantic-summary.json, semantic-audit.html and the review rubric.", "note")

    story.append(PageBreak())
    para("ACADEMIC KG / FOLLOW-UP EXPERIMENT", "tag")
    para("A checker improves precision.<br/>Refinement recovers entities.", "title")
    para("The follow-up applies a deterministic boundary checker to already archived responses. It compares "
         "adjacent-span alignment, a hard check, and one round of targeted trimming or splitting with a "
         "deterministic recheck.")
    follow_labels = {
        "E3_frozen": "Frozen E3", "E3_varB": "Adjacent-span alignment",
        "P0_det": "Deterministic checker", "P1_refine": "Checker + model refinement",
    }
    table([["Configuration", "Precision", "Recall", "F1", "Semantic support"]] + [
        [label, *(pct(extension["metrics"][name][key]) for key in ("precision", "recall", "f1")),
         pct(extension["semantic_support_crosscheck"][name]["rate_over_reviewed"])]
        for name, label in follow_labels.items()
    ], [164, 67, 61, 61, 119])
    para("Where refinement helped", "sub")
    para("The recheck rejected 16 invalid refinements. The retained output recovered 28 true entities against "
         "the adjacent-span baseline. Across the reviewed candidates, the support count increased from 116 "
         "with the checker to 146 with refinement, while the support fraction fell as the set grew.")
    para(f"The F1 difference between refinement and the checker was {100 * refine['difference']:+.2f} points "
         f"(95% paired interval [{100 * rlo:+.2f}, {100 * rhi:+.2f}]). The extension reuses the 40-paper test "
         "set after the audit. Independent abstracts and repeated generation would test transfer.", "note")
    para("Evidence files: refinement-tables.md and refinement-summary.json. The reproducibility archive "
         "includes the saved responses, review labels, and scoring entry points.", "note")

    def footer(canvas, doc):
        canvas.setStrokeColor(RULE)
        canvas.line(70, 56, 542, 56)
        canvas.setFillColor(DIM)
        canvas.setFont("Courier", 8)
        canvas.drawString(70, 41, "ACADEMIC KG V2  /  EVIDENCE EDITION  /  2026-12-01")
        canvas.drawRightString(542, 41, str(doc.page))

    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output), pagesize=letter, leftMargin=70, rightMargin=70, topMargin=70,
                            bottomMargin=76, title="Evidence-grounded entity extraction")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--formal", type=Path, default=FORMAL)
    cli.add_argument("--semantic", type=Path, default=SEMANTIC)
    cli.add_argument("--followup", type=Path, default=FOLLOWUP)
    parsed = cli.parse_args()
    render(parsed.out, parsed.formal, parsed.semantic, parsed.followup)
