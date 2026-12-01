"""Boundary positive/negative unit tests for checker.py (C1-C4)."""

import pytest

from checker import (
    HARD_REJECT_RULES,
    SOFT_WARNING_RULES,
    check_candidate,
    check_evidence_alignment,
    check_generic_boundary,
    check_generic_role,
    check_span_shape,
    filter_candidates_p0,
)


def cand(
    mention="Random Forest",
    evidence="We use Random Forest.",
    kind="Method",
    eid="e1",
):
    return {
        "entity_id": eid,
        "entity_type": kind,
        "mention": mention,
        "evidence_sentence": evidence,
    }


# ---------------------------------------------------------------------
# C1: adjacent-span verbatim alignment tests
# ---------------------------------------------------------------------

def test_c1_joins_author_year_citations_without_accepting_fragments():
    sentence = (
        "Following (Jones et al. 2021), we tested on Sample (Sun et al. 2020)."
    )
    next_sentence = "We measured accuracy."
    abstract = f"{sentence} {next_sentence}"

    assert check_evidence_alignment(abstract, sentence, "Sample") == []
    assert check_evidence_alignment(abstract, next_sentence, "accuracy") == []
    assert (
        check_evidence_alignment(
            abstract, "2021), we tested on Sample (Sun et al.", "Sample"
        )
        == ["C1_EVIDENCE_NOT_ALIGNED"]
    )


def test_c1_variant_b_adjacent_spans_and_strict_rejections():
    quote = "We used, e.g. Random Forest on Sample."
    raw = quote.replace(" Random", "\n\tRandom")
    abstract = f"We evaluated classifiers. {raw} Accuracy was measured."

    cases = [
        (quote, "Random Forest", []),
        ("e.g. Random Forest on Sample.", "Random Forest", ["C1_EVIDENCE_NOT_ALIGNED"]),
        ("We used, e.g. Random Forest", "Random Forest", ["C1_EVIDENCE_NOT_ALIGNED"]),
        (quote.replace("Sample", "sample"), "Random Forest", ["C1_EVIDENCE_NOT_ALIGNED"]),
        (quote.replace("e.g.", "e.g"), "Random Forest", ["C1_EVIDENCE_NOT_ALIGNED"]),
        ("We evaluated classifiers. Random Forest on Sample.", "Random Forest", ["C1_EVIDENCE_NOT_ALIGNED"]),
        (f"{quote} Accuracy was measured.", "Random Forest", ["C1_EVIDENCE_NOT_ALIGNED"]),
        (quote, "accuracy", ["C1_MENTION_NOT_IN_EVIDENCE"]),
    ]
    for ev, mention, expected in cases:
        assert check_evidence_alignment(abstract, ev, mention) == expected


def test_c1_whitespace_fullwidth_and_word_boundary():
    abstract = "We use Random\nForest on spectrum-based tasks."
    ev = "We use Random Forest on spectrum-based tasks."
    assert check_evidence_alignment(abstract, ev, "ＲＡＮＤＯＭ forest") == []
    assert check_evidence_alignment(abstract, ev, "spec") == [
        "C1_MENTION_NOT_IN_EVIDENCE"
    ]
    # Without abstract, check in-sentence mention alignment only
    assert check_evidence_alignment(None, ev, "Random Forest") == []
    assert check_evidence_alignment(None, ev, "XGBoost") == [
        "C1_MENTION_NOT_IN_EVIDENCE"
    ]


# ---------------------------------------------------------------------
# C2: surface-span hard violation tests (S3 / S1 / M4)
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "mention,expected",
    [
        ("kernel density estimation-based variation sampling (DVS)", ["S3_PAREN_MERGE"]),
        ("efficiency (computational cost)", ["S3_PAREN_MERGE"]),
        ("Base Forbidden Tuple (BFT) approach", ["S3_PAREN_MERGE"]),
        ("statement, decision, and all use coverage", ["S1_COORD_MERGE"]),
        ("Precision and Recall", ["S1_COORD_MERGE"]),
        ("56.40%", ["M4_NUMERIC_ONLY"]),
        ("93–97%", ["M4_NUMERIC_ONLY"]),
        ("82% (32)", ["M4_NUMERIC_ONLY"]),
    ],
)
def test_c2_span_shape_rejects(mention, expected):
    assert check_span_shape(mention) == expected


@pytest.mark.parametrize(
    "mention",
    [
        "cause and effect graphing",
        "branch and bound",
        "K-Means SMOTE",
        "F1-score",
        "NSGA-II",
    ],
)
def test_c2_span_shape_passes(mention):
    assert check_span_shape(mention) == []


# ---------------------------------------------------------------------
# C3: generic suffix and metric/dataset boundary tests (R9 / M1 / D3)
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "mention",
    [
        "random forest model",
        "Logistic regression classifier",
        "TrustRank algorithm",
        "genetic algorithm",
        "oversampling technique",
        "greedy strategy",
        "CNN architecture",
        "No sampling approach",
    ],
)
def test_c3_method_generic_suffix_is_soft_warning(mention):
    codes = check_generic_boundary("Method", mention)
    assert codes == ["R9_GENERIC_SUFFIX"]
    assert set(codes) <= SOFT_WARNING_RULES


@pytest.mark.parametrize(
    "mention,expected",
    [
        ("AUC measure", ["M1_METRIC_GENERIC_SUFFIX"]),
        ("MC/DC coverage criterion", ["M1_METRIC_GENERIC_SUFFIX"]),
        ("increased accuracy", ["M1_METRIC_MODIFIER"]),
        ("reduced latency", ["M1_METRIC_MODIFIER"]),
        ("real coverage", ["M1_METRIC_MODIFIER"]),
        ("detection ability", ["M1_METRIC_MODIFIER"]),
        ("fault detection capability", ["M1_METRIC_MODIFIER"]),
        ("training loss of 0.046", ["M1_METRIC_MODIFIER"]),
        ("number of test cases", ["M1_METRIC_MODIFIER"]),
    ],
)
def test_c3_metric_rejects(mention, expected):
    assert check_generic_boundary("Metric", mention) == expected


@pytest.mark.parametrize(
    "mention",
    [
        "F-measure",
        "F1-measure",
        "F1 score",
        "mutation score",
        "area under the curve",
        "lines of code",
        "G-means",
        "training loss",
    ],
)
def test_c3_metric_passes(mention):
    assert check_generic_boundary("Metric", mention) == []


@pytest.mark.parametrize(
    "mention,expected_subset",
    [
        ("Defects4J benchmark", {"D3_DATASET_GENERIC_SUFFIX"}),
        ("NASA software defect prediction dataset", {"D3_DATASET_GENERIC_SUFFIX"}),
        ("benchmark data sets", {"D3_DATASET_GENERIC_SUFFIX"}),
        ("a dataset from an actual video streaming testbed", {"D3_DATASET_GENERIC_SUFFIX"}),
        ("a random sample of 1000 Java programs", {"D3_DATASET_QUANTITY_SAMPLE"}),
        ("28 pairs of successive software versions", {"D3_DATASET_QUANTITY_SAMPLE"}),
        ("six open-source projects", {"D3_DATASET_QUANTITY_SAMPLE"}),
        ("14 problem instances", {"D3_DATASET_QUANTITY_SAMPLE"}),
        ("Six datasets", {"D3_DATASET_GENERIC_SUFFIX", "D3_DATASET_QUANTITY_SAMPLE"}),
        ("dataset, comprising 25,000 curated records", {"D3_DATASET_GENERIC_SUFFIX", "D3_DATASET_QUANTITY_SAMPLE"}),
    ],
)
def test_c3_dataset_rejects(mention, expected_subset):
    assert expected_subset <= set(check_generic_boundary("Dataset", mention))


@pytest.mark.parametrize(
    "mention",
    [
        "PROMISE",
        "NASA",
        "Defects4J",
        "BugsInPy",
        "Siemens",
        "Apollo",
        "TCDSF",
    ],
)
def test_c3_dataset_passes(mention):
    assert check_generic_boundary("Dataset", mention) == []


# ---------------------------------------------------------------------
# C4: generic role, vague dimension, and generic task tests (R1 / M2 / R5)
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "etype,mention,expected",
    [
        ("Method", "proposed approach", ["R1_GENERIC_ROLE"]),
        ("Method", "Baseline Model", ["R1_GENERIC_ROLE"]),
        ("Method", "state-of-the-art methods", ["R1_GENERIC_ROLE"]),
        ("Metric", "effectiveness", ["M2_VAGUE_DIMENSION"]),
        ("Metric", "efficiency", ["M2_VAGUE_DIMENSION"]),
        ("Metric", "readability", ["M2_VAGUE_DIMENSION"]),
        ("Metric", "quality", ["M2_VAGUE_DIMENSION"]),
        ("Method", "defect prediction", ["R5_GENERIC_TASK"]),
        ("Method", "fault localization", ["R5_GENERIC_TASK"]),
        ("Method", "automated test case generation", ["R5_GENERIC_TASK"]),
        ("Method", "CPDP models", ["R5_GENERIC_TASK"]),
        ("Method", "WSDP models", ["R5_GENERIC_TASK"]),
        ("Method", "JIT models", ["R5_GENERIC_TASK"]),
    ],
)
def test_c4_generic_role_rejects(etype, mention, expected):
    assert check_generic_role(etype, mention) == expected


def test_c4_valid_named_entities_pass():
    assert check_generic_role("Method", "Neural-MBFL") == []
    assert check_generic_role("Method", "Causal-Fuzzer") == []
    assert check_generic_role("Metric", "localization accuracy") == []


# ---------------------------------------------------------------------
# End-to-end integration and P0_det filter contract tests
# ---------------------------------------------------------------------

def test_p0_filter_keeps_strict_4_field_schema_and_preserves_soft_warnings():
    abstract = (
        "We compare genetic algorithm and Random Forest (RF) on Defects4J "
        "in terms of readability and F-measure."
    )
    items = [
        cand("genetic algorithm", abstract, "Method", "e1"),
        cand("Random Forest (RF)", abstract, "Method", "e2"),
        cand("Defects4J", abstract, "Dataset", "e3"),
        cand("readability", abstract, "Metric", "e4"),
        cand("F-measure", abstract, "Metric", "e5"),
    ]
    kept, report = filter_candidates_p0(items, abstract=abstract)

    # Retain e1 (soft warn), e3, e5; hard-reject e2 (S3) and e4 (M2)
    assert [c["entity_id"] for c in kept] == ["e1", "e3", "e5"]
    assert all(
        set(c.keys())
        == {"entity_id", "entity_type", "mention", "evidence_sentence"}
        for c in kept
    )
    assert report[0]["soft_codes"] == ["R9_GENERIC_SUFFIX"]
    assert report[0]["hard_codes"] == []
    assert set(report[1]["hard_codes"]) == {"S3_PAREN_MERGE"}
    assert set(report[3]["hard_codes"]) == {"M2_VAGUE_DIMENSION"}
    assert set(report[1]["hard_codes"]) <= HARD_REJECT_RULES


def test_check_candidate_deduplicates_codes_in_order():
    codes = check_candidate(
        "Method",
        "Baseline Model",
        "We compare against the Baseline Model.",
        abstract="We compare against the Baseline Model.",
    )
    assert codes == ["R9_GENERIC_SUFFIX", "R1_GENERIC_ROLE"]
