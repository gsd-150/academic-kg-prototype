"""Development-only invariance packets; semantic expectations need human review."""

import re

from academic_kg.preprocessing.sentences import prepare_paper
from academic_kg.research_v2.core import digest
from academic_kg.research_v2.data import validate_gold


def build_behavior_packet(papers):
    variants = []
    for paper in sorted(papers, key=lambda p: p.paper_id)[:10]:
        sentences = prepare_paper(paper).sentences
        for name, text in (
            ("whitespace", paper.abstract.replace(" ", " \n ")),
            ("irrelevant_sentence", paper.abstract + " Further details are presented in the article."),
            ("repeated_sentence", paper.abstract + " " + sentences[0].sentence_text),
        ):
            variants.append({"source_paper_id": paper.paper_id, "source_sha256": digest(paper.abstract),
                             "variant_id": f"{paper.paper_id}:{name}", "transformation": name,
                             "abstract": text, "expected_unique_entity_set": "same_as_source_after_normalization",
                             "human_confirmed": False, "reviewer": "", "updated_gold": None})
    return {"unit": "source paper; variants are not independent samples",
            "warning": "Consistency alone does not imply correctness. Verify transformed gold offsets before use.",
            "variants": variants}


def draft_behavior_references(papers, gold, packet):
    """Project human-marked source spans through the existing text edits."""
    validate_gold(gold, papers)
    if packet != build_behavior_packet(papers):
        raise ValueError("behavior draft differs from the fixed development transformations")
    sources = {paper.paper_id: paper for paper in papers}
    source_gold = {row["paper_id"]: row for row in gold["papers"]}
    references = {}
    for variant in packet["variants"]:
        paper_id = variant["source_paper_id"]
        source = sources[paper_id]
        edited = source.model_copy(update={"paper_id": variant["variant_id"], "abstract": variant["abstract"]})
        target_sentences = prepare_paper(edited).sentences
        first = prepare_paper(source).sentences[0]
        first_text = source.abstract[first.start_char:first.end_char]
        row = {"paper_id": edited.paper_id, "abstract_sha256": digest(edited.abstract),
               "reviewed": False, "entities": [], "boundary_notes": ""}
        for entity in source_gold[paper_id]["entities"]:
            new_entity = {**entity, "occurrences": []}
            for occur in entity["occurrences"]:
                start, end = occur["start_char"], occur["end_char"]
                positions = [(start, end)]
                if variant["transformation"] == "whitespace":
                    # Every ASCII space becomes three Unicode code points.
                    positions = [(start + 2 * source.abstract.count(" ", 0, start),
                                  end + 2 * source.abstract.count(" ", 0, end))]
                elif variant["transformation"] == "repeated_sentence" and (
                    first.start_char <= start < end <= first.end_char
                ):
                    append_start = len(source.abstract) + 1
                    copy_start = append_start + len(re.sub(r"\s+", " ", first_text[:start - first.start_char]))
                    copy_end = append_start + len(re.sub(r"\s+", " ", first_text[:end - first.start_char]))
                    positions.append((copy_start, copy_end))
                for begin, stop in positions:
                    enclosing = next((s for s in target_sentences if s.start_char <= begin < stop <= s.end_char), None)
                    if enclosing is None:
                        raise ValueError(f"cannot locate transferred mention in {edited.paper_id}")
                    new_entity["occurrences"].append({
                        "start_char": begin, "end_char": stop,
                        "sentence_start": enclosing.start_char, "sentence_end": enclosing.end_char,
                        "source_mention": edited.abstract[begin:stop],
                    })
            row["entities"].append(new_entity)
        validate_gold({"papers": [row]}, [edited], require_human=False)
        references[edited.paper_id] = row
    return {"behavior_draft_sha256": digest(packet), "source_gold_sha256": digest(gold),
            "human_confirmed": False, "references": references}
