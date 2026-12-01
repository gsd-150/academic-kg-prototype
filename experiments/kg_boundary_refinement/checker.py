"""Deterministic rubric checker (C1-C4) for entity extraction candidates.

Aligned with evidence_review_rubric.md (v1) and academic_kg.research_v2.core.
Only pure standard-library string/syntactic checks are included here.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

# Rule severity tiers: hard rejections (P0_det) vs soft warnings (P1_refine / manual review)

SOFT_WARNING_RULES: frozenset[str] = frozenset(
    {
        "R9_GENERIC_SUFFIX",
    }
)

HARD_REJECT_RULES: frozenset[str] = frozenset(
    {
        "C1_EVIDENCE_NOT_ALIGNED",
        "C1_MENTION_NOT_IN_EVIDENCE",
        "M4_NUMERIC_ONLY",
        "S3_PAREN_MERGE",
        "S1_COORD_MERGE",
        "M1_METRIC_GENERIC_SUFFIX",
        "M1_METRIC_MODIFIER",
        "D3_DATASET_GENERIC_SUFFIX",
        "D3_DATASET_QUANTITY_SAMPLE",
        "R1_GENERIC_ROLE",
        "M2_VAGUE_DIMENSION",
        "R5_GENERIC_TASK",
    }
)

VALID_CANDIDATE_KEYS: frozenset[str] = frozenset(
    {"entity_id", "entity_type", "mention", "evidence_sentence"}
)

# Allowlist for single proper names containing "and" (S2)
DEFAULT_COORD_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "cause and effect graphing",
        "branch and bound",
        "divide and conquer",
    }
)

# Allowlist for standard metric names containing "of"
DEFAULT_METRIC_OF_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "lines of code",
    }
)

# Normalization and sentence splitting (aligned with core.py / sentences.py Variant B)

_WS_RE = re.compile(r"\s+")
_AUTHOR_YEAR_DOT_RE = re.compile(
    r"\bet\s+al\.(?=\s+(?:19|20)\d{2}\b)",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+|(?<=[.!?][)"\'])\s+')


def fold_space(value: str) -> str:
    """NFKC normalize and collapse whitespace while preserving case for exact quote alignment."""
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", value or "")).strip()


def normalize(value: str) -> str:
    """Canonical normalization matching core.py: NFKC -> single space -> strip -> casefold."""
    return fold_space(value).casefold()


def split_sentences_variant_b(abstract: str) -> list[str]:
    """Split English sentences while preserving author-year citations (e.g., `et al. 2021`).

    Unpunctuated `e.g. X` splits are intentionally handled by Variant B adjacent-span matching
    to preserve exact compatibility with three-span rejection tests.
    """
    folded = fold_space(abstract)
    if not folded:
        return []
    masked = _AUTHOR_YEAR_DOT_RE.sub(
        lambda m: m.group(0).replace(".", "\u0000"),
        folded,
    )
    parts = _SENT_SPLIT_RE.split(masked)
    return [p.replace("\u0000", ".").strip() for p in parts if p.strip()]


def _word_boundary_contains(haystack: str, needle: str) -> bool:
    """Case-folded contiguous word-boundary match aligned with `evidence_supports_mention`."""
    norm_h = normalize(haystack)
    norm_n = normalize(needle)
    if not norm_h or not norm_n:
        return False
    left = r"(?<!\w)" if (norm_n[0].isalnum() or norm_n[0] == "_") else ""
    right = r"(?!\w)" if (norm_n[-1].isalnum() or norm_n[-1] == "_") else ""
    pattern = re.compile(f"{left}{re.escape(norm_n)}{right}")
    return pattern.search(norm_h) is not None


# Regex patterns for deterministic rules (C2 / C3 / C4)

# C2: surface-span hard violations
_NUMERIC_ONLY_RE = re.compile(
    r"^[+-]?\d+(?:[.,]\d+)?"
    r"(?:\s*[-–—~]\s*[+-]?\d+(?:[.,]\d+)?)?"
    r"\s*(?:%|x|×)?"
    r"(?:\s*\(\s*\d+(?:[.,]\d+)?\s*%?\s*\))?$",
    re.IGNORECASE,
)
_PAREN_MERGE_RE = re.compile(
    r"\S+\s*\([^()]+\)|\([^()]+\)\s*\S+"
)
_COORD_LIST_RE = re.compile(
    r",\s*[^,]+(?:,\s*|\s+)(?:and|or)\s+\S+",
    re.IGNORECASE,
)
_COORD_PAIR_RE = re.compile(
    r"\S+\s+(?:and|or|&)\s+\S+",
    re.IGNORECASE,
)

# C3: generic suffixes and metric/dataset boundaries
_METHOD_SUFFIX_RE = re.compile(
    r"\b(?:models?|classifiers?|algorithms?|techniques?|"
    r"strateg(?:y|ies)|architectures?|approach(?:es)?)$",
    re.IGNORECASE,
)
_METRIC_SUFFIX_RE = re.compile(
    r"\b(?:measures?|criteri(?:on|a|ons))$",
    re.IGNORECASE,
)
_F_MEASURE_EXEMPT_RE = re.compile(
    r"(?:^|\b)f\d*[-_\s]?measure$",
    re.IGNORECASE,
)
_METRIC_MODIFIER_RE = re.compile(
    r"\b(?:increased|reduced|real|ability|capability)\b"
    r"|\bof\s+\S+",
    re.IGNORECASE,
)
_DATASET_SUFFIX_RE = re.compile(
    r"\b(?:benchmarks?|datasets?|data\s+sets?)$",
    re.IGNORECASE,
)
_DATASET_BARE_HEAD_RE = re.compile(
    r"^(?:a\s+|the\s+)?(?:benchmarks?|datasets?|data\s+sets?)"
    r"(?:\s+(?:from|of|comprising|with)\b|,)",
    re.IGNORECASE,
)
_COUNT_TOKEN = (
    r"(?:\d[\d,]*"
    r"|one|two|three|four|five|six|seven|eight|nine|ten"
    r"|eleven|twelve|thirteen|fourteen|fifteen|sixteen"
    r"|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty"
    r"|hundreds?|thousands?)"
)
_SAMPLE_NOUN = (
    r"(?:programs?|projects?|files?|classes|methods?|"
    r"bugs?|defects?|commits?|repos(?:itories)?|"
    r"applications?|apps?|systems?|subjects?|"
    r"versions?|samples?|mutants?|records?|"
    r"instances?|benchmarks?|datasets?|data\s+sets?|cases?)"
)
_DATASET_QUANTITY_RE = re.compile(
    rf"(?:\brandom\s+sample\s+of\b|"
    rf"\b{_COUNT_TOKEN}\b.{{0,45}}\b{_SAMPLE_NOUN}\b)",
    re.IGNORECASE,
)

# C4: generic roles, vague dimensions, and generic tasks
_GENERIC_ROLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:the\s+|our\s+|this\s+)?proposed\s+"
        r"(?:approach|method|model|technique|framework|"
        r"algorithm|tool|strategy|system)s?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:the\s+|a\s+)?baselines?"
        r"(?:\s+(?:approach|method|model|technique|"
        r"algorithm|tool|system)s?)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:the\s+)?state[- ]of[- ]the[- ]art"
        r"(?:\s+\S+){0,3}$",
        re.IGNORECASE,
    ),
)

_VAGUE_DIMENSIONS: frozenset[str] = frozenset(
    {
        "effectiveness",
        "efficiency",
        "readability",
        "quality",
        "capability",
    }
)

_GENERIC_TASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:(?:software|automated|automatic|whole|"
        r"cross[- ]project|within[- ]project|cross[- ]version|"
        r"just[- ]in[- ]time|effort[- ]aware)\s+)*"
        r"(?:defect\s+prediction|fault\s+localization|"
        r"test(?:\s+case|\s+suite)?\s+generation)"
        r"(?:\s+(?:tasks?|models?|methods?|approaches?|"
        r"techniques?|tools?|systems?))?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:cpdp|wsdp|jit)"
        r"(?:\s+(?:models?|methods?|approaches?|"
        r"classifiers?|techniques?|tasks?))?$",
        re.IGNORECASE,
    ),
)


# Four pure deterministic rule checkers (C1 / C2 / C3 / C4)

def check_evidence_alignment(
    abstract: str | None,
    evidence_sentence: str,
    mention: str,
) -> list[str]:
    """C1: adjacent-span verbatim verification (Variant B).

    1. When `abstract` is provided, verify `evidence_sentence` matches one sentence or two adjacent sentences.
    2. Verify `mention` appears as a contiguous word-boundary match inside `evidence_sentence`.
    """
    codes: list[str] = []
    ev_folded = fold_space(evidence_sentence)

    if abstract is not None:
        spans = split_sentences_variant_b(abstract)
        valid_spans = set(spans)
        for idx in range(len(spans) - 1):
            valid_spans.add(f"{spans[idx]} {spans[idx + 1]}")
        if not ev_folded or ev_folded not in valid_spans:
            codes.append("C1_EVIDENCE_NOT_ALIGNED")

    if not _word_boundary_contains(evidence_sentence, mention):
        codes.append("C1_MENTION_NOT_IN_EVIDENCE")

    return codes


def check_span_shape(
    mention: str,
    *,
    coord_exceptions: Iterable[str] = DEFAULT_COORD_EXCEPTIONS,
) -> list[str]:
    """C2: surface-span hard violations (M4 numeric-only, S3 parenthetical merge, S1 coordination merge)."""
    codes: list[str] = []
    folded = fold_space(mention)
    if not folded:
        return codes

    if _NUMERIC_ONLY_RE.match(folded):
        codes.append("M4_NUMERIC_ONLY")
        return codes

    if _PAREN_MERGE_RE.search(folded):
        codes.append("S3_PAREN_MERGE")

    allow = {normalize(item) for item in coord_exceptions}
    if normalize(folded) not in allow and (
        _COORD_LIST_RE.search(folded) or _COORD_PAIR_RE.search(folded)
    ):
        codes.append("S1_COORD_MERGE")

    return codes


def check_generic_boundary(
    entity_type: str,
    mention: str,
    *,
    metric_of_exceptions: Iterable[str] = DEFAULT_METRIC_OF_EXCEPTIONS,
) -> list[str]:
    """C3: generic-suffix and metric/dataset boundary checks (R9 / M1 / D3)."""
    codes: list[str] = []
    folded = fold_space(mention)
    etype = normalize(entity_type)
    if not folded:
        return codes

    if etype == "method":
        if _METHOD_SUFFIX_RE.search(folded):
            codes.append("R9_GENERIC_SUFFIX")

    elif etype == "metric":
        if _METRIC_SUFFIX_RE.search(folded) and not _F_MEASURE_EXEMPT_RE.search(
            folded
        ):
            codes.append("M1_METRIC_GENERIC_SUFFIX")

        of_allow = {normalize(item) for item in metric_of_exceptions}
        if normalize(folded) not in of_allow and _METRIC_MODIFIER_RE.search(
            folded
        ):
            codes.append("M1_METRIC_MODIFIER")

    elif etype == "dataset":
        if _DATASET_SUFFIX_RE.search(folded) or _DATASET_BARE_HEAD_RE.search(
            folded
        ):
            codes.append("D3_DATASET_GENERIC_SUFFIX")
        if _DATASET_QUANTITY_RE.search(folded):
            codes.append("D3_DATASET_QUANTITY_SAMPLE")

    return codes


def check_generic_role(
    entity_type: str,
    mention: str,
) -> list[str]:
    """C4: generic roles, vague evaluation dimensions, and generic task names (R1 / M2 / R5)."""
    codes: list[str] = []
    folded = fold_space(mention)
    norm = normalize(folded)
    etype = normalize(entity_type)
    if not folded:
        return codes

    for pattern in _GENERIC_ROLE_PATTERNS:
        if pattern.match(folded):
            codes.append("R1_GENERIC_ROLE")
            break

    if norm in _VAGUE_DIMENSIONS:
        codes.append("M2_VAGUE_DIMENSION")

    if etype in {"method", ""}:
        for pattern in _GENERIC_TASK_PATTERNS:
            if pattern.match(folded):
                codes.append("R5_GENERIC_TASK")
                break

    return codes


# Unified entrypoints for P0_det and P1_refine

def check_candidate(
    entity_type: str,
    mention: str,
    evidence_sentence: str,
    abstract: str | None = None,
    *,
    coord_exceptions: Sequence[str] = tuple(DEFAULT_COORD_EXCEPTIONS),
    metric_of_exceptions: Sequence[str] = tuple(DEFAULT_METRIC_OF_EXCEPTIONS),
) -> list[str]:
    """Run C1-C4 on a candidate and return an ordered, deduplicated list of triggered rule codes."""
    raw_codes: list[str] = []
    raw_codes.extend(
        check_evidence_alignment(abstract, evidence_sentence, mention)
    )
    raw_codes.extend(
        check_span_shape(mention, coord_exceptions=coord_exceptions)
    )
    raw_codes.extend(
        check_generic_boundary(
            entity_type,
            mention,
            metric_of_exceptions=metric_of_exceptions,
        )
    )
    raw_codes.extend(check_generic_role(entity_type, mention))
    return list(dict.fromkeys(raw_codes))


def filter_candidates_p0(
    candidates: Sequence[dict],
    abstract: str | None = None,
    *,
    drop_soft_warnings: bool = False,
) -> tuple[list[dict], list[dict]]:
    """P0_det filter wrapper returning `(retained_4_field_candidates, full_diagnostics)`.

    Retained candidates can be passed directly to `audit_candidates(..., allow_adjacent_spans=True)`.
    """
    kept: list[dict] = []
    report: list[dict] = []
    for item in candidates:
        etype = item.get("entity_type", "")
        mention = item.get("mention", "")
        ev = item.get("evidence_sentence", "")
        codes = check_candidate(etype, mention, ev, abstract=abstract)
        hard = [c for c in codes if c in HARD_REJECT_RULES]
        soft = [c for c in codes if c in SOFT_WARNING_RULES]
        dropped = bool(hard) or (drop_soft_warnings and bool(soft))
        report.append(
            {
                "entity_id": item.get("entity_id"),
                "entity_type": etype,
                "mention": mention,
                "codes": codes,
                "hard_codes": hard,
                "soft_codes": soft,
                "dropped": dropped,
            }
        )
        if not dropped:
            kept.append({k: item[k] for k in VALID_CANDIDATE_KEYS if k in item})
    return kept, report