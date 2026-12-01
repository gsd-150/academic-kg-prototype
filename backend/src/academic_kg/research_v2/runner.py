"""Two generation streams, durable attempt journal, and all-input ledger."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from academic_kg.extraction.llm import ChatCompletionClient, MalformedProviderResponseError
from academic_kg.extraction.prompts import KG_V2_PROMPT_VERSIONS, kg_v2_prompt
from academic_kg.extraction.rules import RuleExtractor
from academic_kg.models import PaperRecord
from academic_kg.preprocessing.sentences import prepare_paper
from academic_kg.research_v2.core import (
    REPLAY_VERSION, ExperimentConfig, ResponseContract, audit_candidates, digest, parse_envelope,
    read_jsonl, write_json, write_jsonl,
)


def rule_candidates(paper: PaperRecord) -> list[dict]:
    extraction = RuleExtractor().extract(prepare_paper(paper, join_author_year_citations=True))
    return [{k: row[k] for k in ("entity_id", "entity_type", "mention", "evidence_sentence")}
            for entity in extraction.entities
            if (row := entity.model_dump(mode="json"))["entity_type"] in {"Method", "Dataset", "Metric"}]


def run_experiment(papers: list[PaperRecord], out: Path, config: ExperimentConfig,
                   *, backend: str, split: str, client: ChatCompletionClient | None = None,
                   provider_config: dict | None = None, provenance: dict | None = None,
                   generation_conditions: tuple[str, ...] | None = None):
    if backend not in {"mock", "llm", "rule"}:
        raise ValueError("unsupported backend")
    if backend == "llm" and client is None:
        raise ValueError("LLM client required")
    conditions = ("RULE",) if backend == "rule" else ("E0", "E1")
    if generation_conditions is not None:
        if (not generation_conditions or len(set(generation_conditions)) != len(generation_conditions)
                or not set(generation_conditions).issubset(conditions)):
            raise ValueError("generation conditions must be a nonempty unique subset for the backend")
        conditions = generation_conditions
    if len({p.paper_id for p in papers}) != len(papers) or not papers:
        raise ValueError("nonempty unique papers required")
    if any(len(p.abstract) > config.max_abstract_chars for p in papers):
        raise ValueError("abstract exceeds frozen input limit; no silent truncation allowed")
    out.mkdir(parents=True, exist_ok=False)
    run_id = out.name
    metadata = {"run_id": run_id, "backend": backend, "split": split,
                "scientific_result": backend != "mock", "status": "running",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "config": config.model_dump(), "provider": provider_config or {},
                "paper_ids": [p.paper_id for p in papers],
                "papers_sha256": digest([p.model_dump() for p in papers]),
                "prompt_versions": KG_V2_PROMPT_VERSIONS,
                "replay_version": REPLAY_VERSION,
                "prompt_sha256": {c: digest(kg_v2_prompt("", c)) for c in ("E0", "E1")},
                "provenance": provenance or {}}
    if generation_conditions is not None:
        metadata["generation_conditions"] = list(conditions)
    from academic_kg.research_v2.protocol import runtime_versions
    metadata["runtime_versions"] = runtime_versions()
    write_json(out / "run.json", metadata)
    write_jsonl(out / "papers.jsonl", [p.model_dump() for p in papers])
    ledger, request_count, observed_tokens = [], 0, 0
    journal = out / "attempts.jsonl"
    journal.touch()
    for paper in papers:
        for condition in conditions:
            row = {"run_id": run_id, "paper_id": paper.paper_id, "condition": condition,
                   "abstract_sha256": digest(paper.abstract), "status": "not_started",
                   "attempt_ids": [], "candidates": [], "audits": [],
                   "elapsed_seconds": 0.0, "filter_seconds": 0.0}
            start = time.perf_counter()
            if backend in {"mock", "rule"}:
                # Mock is an offline plumbing check, not an independent model.
                row["candidates"] = rule_candidates(paper)
                row["status"] = "completed"
            else:
                messages = [{"role": "user", "content": kg_v2_prompt(paper.abstract, condition)}]
                for repair_index in range(2):
                    if request_count >= config.max_requests or observed_tokens >= config.observed_token_stop:
                        row["status"] = "budget_exhausted"
                        break
                    request_count += 1
                    attempt_id = f"a{request_count:06d}"
                    row["attempt_ids"].append(attempt_id)
                    attempt = {"attempt_id": attempt_id, "paper_id": paper.paper_id,
                               "condition": condition, "repair_index": repair_index,
                               "request_sha256": digest(messages), "status": "started",
                               "prompt_tokens": None, "completion_tokens": None,
                               "prompt_cache_hit_tokens": None, "prompt_cache_miss_tokens": None,
                               "reasoning_tokens": None, "finish_reason": None,
                               "raw_response": None, "returned_model": None}
                    attempt_start = time.perf_counter()
                    try:
                        result = client.complete(messages, ResponseContract.model_json_schema(),
                                                 max_output_tokens=config.max_output_tokens,
                                                 temperature=config.temperature,
                                                 thinking_mode=config.thinking_mode)
                        attempt.update(raw_response=result.content, returned_model=result.model,
                                       prompt_tokens=result.usage.prompt_tokens,
                                       completion_tokens=result.usage.completion_tokens,
                                       prompt_cache_hit_tokens=result.usage.prompt_cache_hit_tokens,
                                       prompt_cache_miss_tokens=result.usage.prompt_cache_miss_tokens,
                                       reasoning_tokens=result.usage.reasoning_tokens,
                                       finish_reason=result.finish_reason, status="received")
                        observed_tokens += sum(n or 0 for n in (result.usage.prompt_tokens, result.usage.completion_tokens))
                    except (httpx.HTTPError, MalformedProviderResponseError) as exc:
                        # Never log exception text: provider messages can contain credentials.
                        attempt.update(status="call_failed", error_type=type(exc).__name__)
                        row["status"] = "call_failed"
                    finally:
                        attempt["elapsed_seconds"] = time.perf_counter() - attempt_start
                        with journal.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(attempt, ensure_ascii=False) + "\n")
                            handle.flush()
                    if attempt["status"] == "call_failed":
                        break
                    try:
                        row["candidates"] = parse_envelope(result.content)
                    except (ValueError, TypeError):
                        row["status"] = "parse_failed"
                        messages = [*messages, {"role": "assistant", "content": result.content},
                                    {"role": "user", "content": "Return a corrected JSON object containing only an entities list, using the original abstract and schema."}]
                    else:
                        # Item errors remain visible and are rejected identically in all conditions.
                        row["status"] = "completed"
                        break
            row["elapsed_seconds"] = time.perf_counter() - start
            filter_start = time.perf_counter()
            row["audits"] = audit_candidates(paper, row["candidates"])
            row["filter_seconds"] = time.perf_counter() - filter_start
            row["legal_empty"] = row["status"] == "completed" and not row["candidates"]
            ledger.append(row)
            # Persist after each paper/condition. A crash cannot silently drop inputs:
            # evaluation reconstructs absent rows as missing from run.paper_ids.
            write_jsonl(out / "ledger.jsonl", ledger)
    metadata.update(status="completed", request_count=request_count, observed_tokens=observed_tokens,
                    ledger_sha256=digest(ledger),
                    attempts_sha256=digest(read_jsonl(journal)),
                    completed_at=datetime.now(timezone.utc).isoformat())
    write_json(out / "run.json", metadata)
    return ledger
