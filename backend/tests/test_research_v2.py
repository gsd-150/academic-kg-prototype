"""Independent hand-count examples and failure/replay/freeze regressions."""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from academic_kg.config import Settings
from academic_kg.extraction.llm import ChatCompletionClient, CompletionResult, CompletionUsage
from academic_kg.extraction.prompts import KG_V2_TYPE_GUIDANCE, kg_v2_prompt
from academic_kg.models import PaperRecord
from academic_kg.research_v2.core import (
    LEGACY_REPLAY_VERSION, REPLAY_VERSION, ExperimentConfig, audit_candidates, digest,
    entity_keys, normalize, read_json, read_jsonl, write_json, write_jsonl,
)
from academic_kg.research_v2.data import annotation_packet, prepare_dataset, validate_gold
from academic_kg.research_v2.evaluation import aggregate, counts, evaluate_run, paired_bootstrap
from academic_kg.research_v2.runner import run_experiment


def paper(pid="p1", abstract="We use Random Forest. Accuracy is measured."):
    return PaperRecord(paper_id=pid, title=f"Study {pid}", abstract=abstract, source="synthetic-test",
                       year=2020, source_url="https://example.org/" + pid)


def candidate(mention="Random Forest", evidence="We use Random Forest.", kind="Method", eid="e1"):
    return {"entity_id": eid, "entity_type": kind, "mention": mention, "evidence_sentence": evidence}


def gold_for(papers):
    gold = annotation_packet(papers)
    for record, p in zip(gold["papers"], papers):
        if "Random Forest" in p.abstract:
            start = p.abstract.index("Random Forest")
            end_sentence = p.abstract.index(".") + 1
            record["entities"] = [{"entity_type": "Method", "mention": "Random Forest",
                                    "occurrences": [{"start_char": start, "end_char": start + len("Random Forest"),
                                                     "sentence_start": 0, "sentence_end": end_sentence}]}]
    return gold


class FakeClient:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def complete(self, messages, schema, **kwargs):
        self.calls.append((messages, schema, kwargs))
        result = next(self.outputs)
        if isinstance(result, Exception):
            raise result
        return CompletionResult(content=result, model="synthetic-provider", usage=CompletionUsage(10, 5))


def response(items):
    return json.dumps({"entities": items})


def test_prompt_only_changes_semantic_guidance_and_never_title():
    abstract = "Abstract source."
    basic, typed = kg_v2_prompt(abstract, "E0"), kg_v2_prompt(abstract, "E1")
    assert typed.replace(KG_V2_TYPE_GUIDANCE, "") == basic
    assert "evidence_sentence" in basic and "evidence_sentence" in typed
    with pytest.raises(ValueError):
        kg_v2_prompt(abstract, "E3")


def test_deepseek_thinking_setting_and_usage_for_an_empty_completion():
    def respond(request):
        payload = json.loads(request.content)
        assert payload["thinking"] == {"type": "disabled"}
        assert payload["max_tokens"] == 2048
        return httpx.Response(200, json={
            "model": "deepseek-flash",
            "choices": [{"message": {"content": None}, "finish_reason": "length"}],
            "usage": {
                "prompt_tokens": 20, "completion_tokens": 2048,
                "prompt_cache_hit_tokens": 12, "prompt_cache_miss_tokens": 8,
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        client = ChatCompletionClient(Settings(_env_file=None, llm_api_key="test-only"), transport)
        result = client.complete([], {}, max_output_tokens=2048, thinking_mode="disabled")
    assert result.content == ""
    assert result.finish_reason == "length"
    assert result.usage == CompletionUsage(20, 2048, 12, 8, 0)


def test_manual_counts_wrong_type_miss_extra_and_duplicate_mentions():
    g = {("Method", "a"), ("Dataset", "b"), ("Metric", "c")}
    p = {("Method", "a"), ("Method", "b"), ("Metric", "d")}
    assert counts(p, g) == {"tp": 1, "fp": 2, "fn": 2}
    assert aggregate([counts(p, g)])["f1"] == pytest.approx(1 / 3)
    assert counts(set(), g) == {"tp": 0, "fp": 0, "fn": 3}
    assert aggregate([counts(set(), set())])["f1"] == 0


def test_replay_preserves_correct_entity_if_duplicate_survives():
    p = paper()
    audits = audit_candidates(p, [candidate(eid="e1"), candidate(eid="e2", evidence="Made up sentence.")])
    assert len(entity_keys(audits, False)) == len(entity_keys(audits, True)) == 1
    assert audits[1]["rejection_reasons"] == ["evidence_sentence_not_aligned", "mention_not_in_cited_sentence"]


def test_filter_boundaries_whitespace_case_unicode_and_structure():
    p = paper(abstract="We use Random\nForest. Accuracy is measured.")
    items = [candidate(mention="ＲＡＮＤＯＭ forest"),
             candidate(mention="Forest", eid="e2", evidence="Accuracy is measured."),
             candidate(eid="duplicate"), candidate(eid="duplicate"),
             {**candidate(eid="bad"), "confidence": .9}, None]
    audits = audit_candidates(p, items)
    assert audits[0]["evidence_aligned"] and audits[0]["mention_supported"]
    assert audits[0]["aligned_span"]["end_char"] == len("We use Random\nForest.")
    assert entity_keys(audits, True) == {("Method", "random forest")}
    assert audits[2]["rejection_reasons"] == ["duplicate_entity_id"]
    assert audits[3]["structural_valid"] is False
    assert audits[4]["rejection_reasons"] == ["invalid_candidate_schema"]
    assert normalize("  Ｆ１\n Score ") == "f1 score"


def test_evidence_joins_author_year_citations_without_accepting_fragments():
    sentence = "Following (Jones et al. 2021), we tested on Sample (Sun et al. 2020)."
    next_sentence = "We measured accuracy."
    p = paper(abstract=f"{sentence} {next_sentence}")
    rows = audit_candidates(p, [
        candidate("Sample", sentence, "Dataset", "full"),
        candidate("Sample", "2021), we tested on Sample (Sun et al.", "Dataset", "fragment"),
        candidate("accuracy", next_sentence, "Metric", "next"),
    ])
    assert [row["evidence_aligned"] for row in rows] == [True, False, True]
    assert rows[0]["aligned_span"]["end_char"] == len(sentence)
    assert rows[2]["aligned_span"]["start_char"] == len(sentence) + 1


def test_adjacent_span_check_preserves_exact_text_and_source_offsets():
    quote = "We used, e.g. Random Forest on Sample."
    raw = quote.replace(" Random", "\n\tRandom")
    p = paper(abstract=f"We evaluated classifiers. {raw} Accuracy was measured.")
    items = [
        candidate(evidence=quote, eid="joined"),
        candidate(evidence="e.g. Random Forest on Sample.", eid="partial_start"),
        candidate(evidence="We used, e.g. Random Forest", eid="partial_end"),
        candidate(evidence=quote.replace("Sample", "sample"), eid="changed_case"),
        candidate(evidence=quote.replace("e.g.", "e.g"), eid="changed_punctuation"),
        candidate(evidence="We evaluated classifiers. Random Forest on Sample.", eid="omitted_span"),
        candidate(evidence=f"{quote} Accuracy was measured.", eid="three_spans"),
        candidate(mention="accuracy", evidence=quote, kind="Metric", eid="unsupported"),
    ]
    rows = audit_candidates(p, items)
    assert [row["evidence_aligned"] for row in rows] == [True, False, False, False, False, False, False, True]
    assert rows[0]["evidence_alignment_mode"] == "adjacent_spans_exact"
    start = p.abstract.index(raw)
    assert rows[0]["aligned_span"] == {"sentence_text": quote, "sentence_index": 1,
                                       "start_char": start, "end_char": start + len(raw)}
    assert rows[-1]["rejection_reasons"] == ["mention_not_in_cited_sentence"]
    assert entity_keys(rows, True) == {("Method", "random forest")}
    assert not audit_candidates(p, items[:1], allow_adjacent_spans=False)[0]["evidence_aligned"]


def test_new_runs_use_adjacent_spans_and_old_test_runs_require_explicit_replay(tmp_path):
    p = paper()
    gold = gold_for([p])
    gold.update(human_confirmed=True, annotator="synthetic-test-fixture", annotation_date="2026-10-28")
    gold["papers"][0]["reviewed"] = True
    out = tmp_path / "archive"
    config = ExperimentConfig(bootstrap_samples=100)
    run_experiment([p], out, config, backend="llm", split="test",
                   client=FakeClient([response([candidate(evidence=p.abstract)])] * 2),
                   provenance={"freeze_sha256": "synthetic", "frozen_test_gold_sha256": digest(gold)})
    metadata = read_json(out / "run.json")
    assert metadata["replay_version"] == REPLAY_VERSION
    current = evaluate_run(out, gold, out=tmp_path / "current")
    assert current["comparisons"]["E3-E0"]["primary"]
    assert [current["conditions"][c]["tp"] for c in ("E0", "E1", "E2", "E3")] == [1, 1, 1, 1]

    write_json(out / "run.json", {**metadata, "replay_version": LEGACY_REPLAY_VERSION})
    archived = evaluate_run(out, gold, out=tmp_path / "archived")
    assert archived["replay_version"] == LEGACY_REPLAY_VERSION
    assert [archived["conditions"][c]["tp"] for c in ("E0", "E1", "E2", "E3")] == [1, 1, 0, 0]
    replay = evaluate_run(out, gold, out=tmp_path / "exploratory", allow_adjacent_spans=True)
    assert not replay["comparisons"]["E3-E0"]["primary"]
    assert replay["source_replay_version"] == LEGACY_REPLAY_VERSION
    assert replay["conditions"] == current["conditions"]


def test_structured_heading_replay_preserves_complete_source_and_rejects_changed_prose():
    full = "Conclusion The tests measured classification accuracy."
    p = paper(abstract=f"Method: We ran Alpha. {full}")
    quote = "The tests measured classification accuracy."
    candidates = [
        candidate("classification accuracy", quote, "Metric", "from_heading"),
        candidate("classification accuracy", "The tests measured classification accuracy", "Metric", "truncated"),
        candidate("classification accuracy", full, "Metric", "exact"),
    ]
    strict = audit_candidates(p, candidates)
    relaxed = audit_candidates(p, candidates, allow_structured_headings=True)
    assert [row["evidence_aligned"] for row in strict] == [False, False, True]
    assert [row["evidence_alignment_mode"] for row in relaxed] == ["structured_heading_omitted", None, "exact"]
    assert relaxed[0]["aligned_span"]["sentence_text"] == full
    assert relaxed[0]["aligned_span"]["start_char"] == p.abstract.index(full)
    sole_heading = audit_candidates(paper(abstract=full), candidates[:1], allow_structured_headings=True)
    assert sole_heading[0]["evidence_aligned"] is False
    ambiguous = paper(abstract=f"Method: {quote} {full}")
    assert not audit_candidates(ambiguous, candidates[:1], allow_structured_headings=True)[0]["evidence_aligned"]


def test_paired_bootstrap_uses_weighted_counts_not_mean_f1_or_dedup():
    # Pair A: first paper has 1 TP, second has 9 FN. Pair B: reverse.
    # Sampling [first, first] yields delta=-1, [second, second] +1,
    # mixed pairs yield 18/19 - 2/11, not an average of document F1s.
    a = [{"tp": 1, "fp": 0, "fn": 0}, {"tp": 0, "fp": 0, "fn": 9}]
    b = [{"tp": 0, "fp": 0, "fn": 1}, {"tp": 9, "fp": 0, "fn": 0}]
    result = paired_bootstrap(a, b, seed=7, samples=1000)
    assert result["difference"] == pytest.approx(18 / 19 - 2 / 11)
    assert result["ci95"] == [-1, 1]
    assert aggregate([a[0], a[0], a[1]]) == {"tp": 2, "fp": 0, "fn": 9, "precision": 1, "recall": 2 / 11, "f1": 4 / 13}


def test_repair_usage_and_failure_budget_cover_all_inputs(tmp_path):
    papers = [paper("p1"), paper("p2")]
    client = FakeClient(["{bad", response([candidate()]),
                         httpx.ConnectError("credential-DO-NOT-LOG")])
    out = tmp_path / "run"
    config = ExperimentConfig(max_requests=3, bootstrap_samples=100)
    ledger = run_experiment(papers, out, config, backend="llm", split="pilot", client=client)
    assert [r["status"] for r in ledger] == ["completed", "call_failed", "budget_exhausted", "budget_exhausted"]
    assert len(client.calls) == 3
    assert client.calls[1][0][0]["content"] == client.calls[0][0][0]["content"]
    assert client.calls[0][2]["max_output_tokens"] == 2048
    assert "credential-DO-NOT-LOG" not in (out / "attempts.jsonl").read_text()
    # This is a synthetic test fixture, not a claimed human annotation.
    gold = gold_for(papers)
    gold.update(human_confirmed=True, annotator="synthetic-test-fixture", annotation_date="2026-10-28")
    for row in gold["papers"]:
        row["reviewed"] = True
    result = evaluate_run(out, gold)
    assert result["conditions"]["E0"]["recall"] == .5
    assert result["conditions"]["E0"]["completion_rate"] == .5
    assert result["conditions"]["E1"]["fn"] == 2
    assert result["cost"]["unique_provider_requests"] == 3
    assert result["cost"]["known_prompt_tokens"] == 20
    assert result["cost"]["attempts_with_unknown_usage"] == 1
    assert result["conditions"]["E3"]["evidence_alignment_rate"] is None
    assert len(read_jsonl(out / "evaluation/missed_entities.jsonl")) == 6


def test_runner_can_archive_only_e1_without_sending_an_e0_prompt(tmp_path):
    p = paper()
    client = FakeClient([response([candidate()])])
    out = tmp_path / "e1_only"
    ledger = run_experiment([p], out, ExperimentConfig(max_requests=2), backend="llm", split="reserve",
                            client=client, generation_conditions=("E1",))
    assert [r["condition"] for r in ledger] == ["E1"]
    assert [call[0][0]["content"] for call in client.calls] == [kg_v2_prompt(p.abstract, "E1")]
    run = read_json(out / "run.json")
    assert run["generation_conditions"] == ["E1"]
    assert run["request_count"] == 1


def test_legal_empty_invalid_candidates_and_failed_repair_distinct(tmp_path):
    client = FakeClient([response([]), "not json", "not json either"])
    ledger = run_experiment([paper()], tmp_path / "run", ExperimentConfig(), backend="llm", split="dev", client=client)
    assert ledger[0]["legal_empty"] is True
    assert ledger[1]["status"] == "parse_failed" and ledger[1]["legal_empty"] is False
    assert len(client.calls) == 3
    client = FakeClient([response([{**candidate(), "mention": ""}]), response([])])
    ledger = run_experiment([paper()], tmp_path / "items", ExperimentConfig(), backend="llm", split="dev", client=client)
    assert ledger[0]["status"] == "completed"
    assert ledger[0]["audits"][0]["structural_valid"] is False


def test_missing_ledger_entries_stay_in_denominator_and_empty_evidence_na(tmp_path):
    out = tmp_path / "run"
    run_experiment([paper()], out, ExperimentConfig(bootstrap_samples=100), backend="mock", split="pilot")
    # Simulate interruption before either per-paper result was committed.
    metadata = read_json(out / "run.json")
    metadata["status"] = "running"
    write_json(out / "run.json", metadata)
    write_jsonl(out / "ledger.jsonl", [])
    result = evaluate_run(out, gold_for([paper()]))
    for condition in result["conditions"].values():
        assert condition["planned_papers"] == 1 and condition["fn"] == 1
        assert condition["evidence_alignment_rate"] is None
        assert condition["completion_rate"] == 0


def test_human_gold_checks_all_sources_including_zero_entities():
    p = paper()
    gold = gold_for([p])
    with pytest.raises(ValueError, match="human"):
        validate_gold(gold, [p])
    gold.update(human_confirmed=True, annotator="synthetic-test-fixture", annotation_date="2026-10-28")
    gold["papers"][0]["reviewed"] = True
    validate_gold(gold, [p])
    gold["papers"][0]["entities"][0]["occurrences"][0]["start_char"] = 0
    with pytest.raises(ValueError, match="offsets"):
        validate_gold(gold, [p])


def test_group_dedup_prevents_transitive_versions_crossing_split(tmp_path):
    # DOI bridge: A~B by DOI and B~C by title, so all three are one group.
    a = paper("a", "We describe apple harvesting techniques.").model_copy(update={"doi": "10.1/version", "title": "Alpha"})
    b = paper("b", "The system constructs a new binary compiler.").model_copy(update={"doi": "10.1/version", "title": "Beta"})
    c = paper("c", "This study investigates network event logging.").model_copy(update={"title": "Beta"})
    d = paper("d", "An unrelated discussion of quantum photon entropy.")
    raw = [{"paper": p.model_dump(), "topic": "topic", "queries": ["query"]} for p in (a,b,c,d)]
    manifest = prepare_dataset(raw, [], tmp_path / "data", quotas={"topic": (1,1)})
    assert len(manifest["entries"]) == 2
    assert sorted(len(g["members"]) for g in manifest["groups"]) == [1,3]
    with pytest.raises(ValueError, match="insufficient"):
        prepare_dataset(raw, [], tmp_path / "short", quotas={"topic": (1,2)})


def test_no_truncation_and_no_overwrite(tmp_path):
    out = tmp_path / "existing"
    out.mkdir()
    with pytest.raises(FileExistsError):
        run_experiment([paper()], out, ExperimentConfig(), backend="mock", split="pilot")
    with pytest.raises(ValueError, match="limit"):
        run_experiment([paper()], tmp_path / "long", ExperimentConfig(max_abstract_chars=3), backend="mock", split="pilot")
    assert not (tmp_path / "long").exists()


def test_no_duplicate_gold_loss_when_candidate_is_rejected(tmp_path):
    client = FakeClient([response([candidate(), candidate(eid="e2", evidence="Incorrect quote.")]), response([])])
    out = tmp_path / "run"
    run_experiment([paper()], out, ExperimentConfig(bootstrap_samples=100), backend="llm", split="dev", client=client)
    gold = gold_for([paper()])
    gold.update(human_confirmed=True, annotator="synthetic-test-fixture", annotation_date="2026-10-28")
    gold["papers"][0]["reviewed"] = True
    result = evaluate_run(out, gold)
    assert result["conditions"]["E2"]["correct_unique_entities_lost"] == 0
    assert result["conditions"]["E2"]["accepted_candidates"] == 1


def test_collection_uses_documented_year_range_and_phrase_query(tmp_path):
    from academic_kg.research_v2.collection import collect
    requests = []
    def handler(request):
        requests.append(request)
        p = paper("s2", "We study software defect prediction with a named method.")
        return httpx.Response(200, json={"token": None, "data": [{"paperId": p.paper_id, "title": p.title,
             "abstract": p.abstract, "year": 2020, "url": p.source_url, "externalIds": {}}]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rows = collect(tmp_path / "collection", client=client)
    assert len(rows) == 3
    assert all(r.url.params["year"] == "2015-2025" for r in requests)
    assert requests[0].url.params["query"] == '"software defect prediction"'


def test_language_and_topic_screen_are_sampling_checks_not_model_scores():
    from academic_kg.research_v2.data import preliminary_eligibility
    p = paper(abstract="To predict software defects we use data from source code. The method is evaluated in our study.")
    p = p.model_copy(update={"title": "Software defect prediction"})
    assert preliminary_eligibility(p, "software defect prediction")
    assert not preliminary_eligibility(p.model_copy(update={"abstract": "Abstrak untuk menjamin kualitas dari perangkat lunak software defect prediction."}), "software defect prediction")
    assert not preliminary_eligibility(p.model_copy(update={"title": "Retracted: software defect prediction"}), "software defect prediction")


def test_completed_ledger_tampering_rejected(tmp_path):
    out = tmp_path / "run"
    run_experiment([paper()], out, ExperimentConfig(bootstrap_samples=100), backend="mock", split="pilot")
    rows = read_jsonl(out / "ledger.jsonl")
    rows[0]["candidates"] = []
    write_jsonl(out / "ledger.jsonl", rows)
    with pytest.raises(ValueError, match="checksum"):
        evaluate_run(out, gold_for([paper()]))


def test_five_pilot_ids_remain_in_development_when_dataset_grows(tmp_path):
    from academic_kg.research_v2.data import select_split, verify_dataset
    texts = ["Apple trees are cultivated in mountain orchards.", "Binary compilers transform typed syntax into bytecode.",
             "Quantum entanglement demonstrates physical nonlocality.", "Fish migrate along coastal estuaries during summer.",
             "Neural networks identify astronomical star clusters.", "Ocean currents transport minerals through channels."]
    raw = [{"paper": paper(str(i), text).model_dump(), "topic": "topic", "queries": ["q"]} for i, text in enumerate(texts)]
    reserved = [str(i) for i in range(5)]
    manifest = prepare_dataset(raw, [], tmp_path / "dataset", quotas={"topic": (5, 1)}, reserved_pilot_ids=reserved)
    papers, _ = verify_dataset(tmp_path / "dataset")
    assert set(manifest["pilot_ids"]) == set(reserved)
    assert {p.paper_id for p in select_split(papers, manifest, "dev")} == set(reserved)


def test_freeze_blocks_test_tuning_and_gold_mutation(tmp_path):
    from academic_kg.research_v2.data import select_split, verify_dataset
    from academic_kg.research_v2.protocol import freeze, verify_freeze
    root = Path(__file__).resolve().parents[2]
    texts = ["Apple trees are cultivated in mountain orchards.", "Binary compilers transform typed syntax into bytecode.",
             "Quantum entanglement demonstrates physical nonlocality.", "Fish migrate along coastal estuaries during summer.",
             "Neural networks identify astronomical star clusters.", "Ocean currents transport minerals through channels."]
    raw = [{"paper": paper(str(i), text).model_dump(), "topic": "topic", "queries": ["q"]} for i, text in enumerate(texts)]
    dataset = tmp_path / "dataset"
    prepare_dataset(raw, [], dataset, quotas={"topic": (5, 1)})
    papers, manifest = verify_dataset(dataset)
    dev, test = select_split(papers, manifest, "dev"), select_split(papers, manifest, "test")
    def fixture_gold(rows):
        g = annotation_packet(rows)
        g.update(human_confirmed=True, annotator="synthetic-test-fixture", annotation_date="2026-10-28")
        for r in g["papers"]:
            r["reviewed"] = True
        return g
    config = ExperimentConfig(gliner_status="not_adopted", gliner_reason="Synthetic test fixture assessment only")
    provider = {"endpoint": "https://example.org", "requested_model": "synthetic", "response_format": "json_object"}
    run_experiment(dev, tmp_path / "pilot", config, backend="llm", split="pilot",
                   client=FakeClient([response([])] * 10), provider_config=provider)
    decisions = {"human_verified": True, "reviewed_by": "synthetic-test-fixture",
                 "eligibility_confirmed_ids": sorted(p.paper_id for p in papers),
                 **{k: "synthetic unit-test decision" for k in ("problem_source", "annotation_boundary_decision", "method_decision", "behavioral_review", "budget_rationale", "source_terms_review")}}
    frozen = freeze(root, dataset, fixture_gold(dev), fixture_gold(test), config, provider, tmp_path / "pilot", decisions, tmp_path / "freeze.json")
    verify_freeze(root, dataset, config, provider, frozen)
    with pytest.raises(ValueError, match="configuration"):
        verify_freeze(root, dataset, config.model_copy(update={"temperature": .5}), provider, frozen)
    broken = {**frozen, "implementation": {}}
    with pytest.raises(ValueError, match="implementation"):
        verify_freeze(root, dataset, config, provider, broken)
    changed = read_json(dataset / "split_manifest.json")
    changed["seed"] += 1
    write_json(dataset / "split_manifest.json", changed)
    with pytest.raises(ValueError, match="dataset changed"):
        verify_freeze(root, dataset, config, provider, frozen)


def test_library_evaluation_also_rejects_changed_test_gold(tmp_path):
    gold = gold_for([paper()])
    gold.update(human_confirmed=True, annotator="synthetic-test-fixture", annotation_date="2026-10-28")
    gold["papers"][0]["reviewed"] = True
    out = tmp_path / "run"
    run_experiment([paper()], out, ExperimentConfig(bootstrap_samples=100), backend="llm", split="test",
                   client=FakeClient([response([]), response([])]),
                   provenance={"freeze_sha256": "synthetic-freeze", "frozen_test_gold_sha256": digest(gold)})
    gold["papers"][0]["entities"] = []
    with pytest.raises(ValueError, match="unchanged frozen gold"):
        evaluate_run(out, gold)
