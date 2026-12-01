import pytest

from academic_kg.models import PaperRecord
from academic_kg.preprocessing.sentences import prepare_paper


def test_prepare_paper_preserves_original_sentence_offsets() -> None:
    abstract = "We study relation extraction.  Our model improves F1 by 4.2%."
    prepared = prepare_paper(
        PaperRecord(
            paper_id="p-1",
            title="Example",
            abstract=abstract,
            source="sample",
        )
    )

    second = prepared.sentences[1]
    assert second.sentence_text == "Our model improves F1 by 4.2%."
    assert abstract[second.start_char : second.end_char] == second.sentence_text
    assert second.sentence_index == 1


def test_prepare_paper_rejects_whitespace_only_abstract() -> None:
    paper = PaperRecord(
        paper_id="p-1",
        title="Example",
        abstract=" \t\n ",
        source="sample",
    )

    with pytest.raises(ValueError, match="abstract is empty"):
        prepare_paper(paper)
