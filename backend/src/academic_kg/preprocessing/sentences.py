import re

from academic_kg.models import EvidenceSpan, PaperRecord, PreparedPaper


SENTENCE_RE = re.compile(r"\S(?:.*?\S)?(?:[.!?](?=\s|$)|$)", re.DOTALL)
AUTHOR_YEAR_PREFIX = re.compile(r"\bet\s+al\.$", re.IGNORECASE)
AUTHOR_YEAR_SUFFIX = re.compile(r"\s+\(?\s*(?:18|19|20)\d{2}[a-z]?\s*\)", re.IGNORECASE)


def prepare_paper(paper: PaperRecord, *, join_author_year_citations: bool = False) -> PreparedPaper:
    """Prepare display-normalized sentence spans while retaining source offsets."""
    if not paper.abstract.strip():
        raise ValueError("abstract is empty")

    spans: list[EvidenceSpan] = []
    joined_start = None
    for match in SENTENCE_RE.finditer(paper.abstract):
        start = match.start() if joined_start is None else joined_start
        end = match.end()
        raw = paper.abstract[start:end]
        if (
            join_author_year_citations
            and AUTHOR_YEAR_PREFIX.search(raw)
            and AUTHOR_YEAR_SUFFIX.match(paper.abstract, end)
        ):
            joined_start = start
            continue
        joined_start = None
        text = re.sub(r"\s+", " ", raw).strip()
        if text:
            spans.append(
                EvidenceSpan(
                    sentence_text=text,
                    sentence_index=len(spans),
                    start_char=start,
                    end_char=end,
                )
            )
    return PreparedPaper(paper=paper, sentences=spans)
