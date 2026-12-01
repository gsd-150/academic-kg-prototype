from collections.abc import Set
from typing import Hashable

from academic_kg.models import StrictModel


class Score(StrictModel):
    precision: float
    recall: float
    f1: float
    true_positive: int
    false_positive: int
    false_negative: int


def score_sets(
    gold: Set[Hashable],
    predicted: Set[Hashable],
) -> Score:
    """Calculate exact set precision, recall, and F1 with explicit empty semantics."""
    true_positive = len(gold & predicted)
    false_positive = len(predicted - gold)
    false_negative = len(gold - predicted)
    precision = (
        true_positive / (true_positive + false_positive)
        if predicted
        else 1.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if gold
        else 1.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return Score(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
    )
