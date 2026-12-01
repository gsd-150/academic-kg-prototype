import re
import unicodedata

from academic_kg.models import EvidenceSpan, PreparedPaper


_WHITESPACE_RE = re.compile(r"\s+")
_CONTENT_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "we",
        "were",
        "with",
    }
)


def _normalized_sentence(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", value).strip()


def _lexical_tokens(value: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    words = "".join(
        character if character.isalnum() else " "
        for character in normalized
    )
    return words.split()


def _token_boundary_containment(
    needle_tokens: list[str],
    haystack_tokens: list[str],
) -> bool:
    """Match compacted text only where it starts and ends on token boundaries."""
    needle = "".join(needle_tokens)
    if not needle:
        return False
    haystack = "".join(haystack_tokens)
    boundaries = {0}
    position = 0
    for token in haystack_tokens:
        position += len(token)
        boundaries.add(position)
    start = haystack.find(needle)
    while start != -1:
        if start in boundaries and (start + len(needle)) in boundaries:
            return True
        start = haystack.find(needle, start + 1)
    return False


def evidence_supports_mention(mention: str, evidence_sentence: str) -> bool:
    """Match a mention after Unicode, case, whitespace and punctuation folding."""
    return _token_boundary_containment(
        _lexical_tokens(mention),
        _lexical_tokens(evidence_sentence),
    )


def evidence_supports_claim(claim_text: str, evidence_sentence: str) -> bool:
    """Conservatively require lexical and numeric support from one sentence."""
    claim_tokens = _lexical_tokens(claim_text)
    evidence_tokens = _lexical_tokens(evidence_sentence)
    if not claim_tokens or not evidence_tokens:
        return False

    if _token_boundary_containment(claim_tokens, evidence_tokens):
        return True
    # A claim that strictly contains the whole sentence smuggles unsupported
    # content in its remainder, so it never reaches the paraphrase fallback.
    if _token_boundary_containment(evidence_tokens, claim_tokens):
        return False

    claim_numbers = {token for token in claim_tokens if any(char.isdigit() for char in token)}
    evidence_numbers = {
        token for token in evidence_tokens if any(char.isdigit() for char in token)
    }
    if not claim_numbers.issubset(evidence_numbers):
        return False

    claim_content = {
        token
        for token in claim_tokens
        if token not in _CONTENT_STOPWORDS
    }
    if len(claim_content) < 2:
        return False
    evidence_content = set(evidence_tokens)
    overlap = len(claim_content & evidence_content) / len(claim_content)
    return overlap >= (2 / 3)


def align_evidence(sentence: str, paper: PreparedPaper) -> EvidenceSpan | None:
    """Align a complete candidate sentence to its prepared source span."""
    normalized_candidate = _normalized_sentence(sentence)
    if not normalized_candidate:
        return None

    for span in paper.sentences:
        if normalized_candidate == _normalized_sentence(span.sentence_text):
            return span
    return None
