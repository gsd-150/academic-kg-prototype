"""Exact-match and research-quality evaluation for accepted extractions."""

from academic_kg.evaluation.evaluator import (
    EvaluationSummary,
    evaluate,
    load_extractions,
    write_csv_summary,
    write_evaluation_outputs,
    write_json_summary,
)
from academic_kg.evaluation.metrics import Score, score_sets

__all__ = [
    "EvaluationSummary",
    "Score",
    "evaluate",
    "load_extractions",
    "score_sets",
    "write_csv_summary",
    "write_evaluation_outputs",
    "write_json_summary",
]
