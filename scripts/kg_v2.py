"""Reproducible KG v2 research commands. Defaults never call a paid model."""

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend/src"))

from academic_kg.research_v2.core import (  # noqa: E402
    ExperimentConfig, digest, load_papers, read_json, read_jsonl, write_json,
)
from academic_kg.research_v2.data import (  # noqa: E402
    QUOTAS, build_test_eligibility_queue, prepare_dataset, prepare_development_annotation, select_split,
    validate_gold, verify_dataset,
)
from academic_kg.research_v2.ui import (  # noqa: E402
    write_annotation_page, write_behavior_review_page, write_evidence_page,
)


def provider_settings(config):
    import httpx
    from academic_kg.config import Settings
    from academic_kg.extraction.llm import ChatCompletionClient, MissingCredentialError
    settings = Settings(_env_file=PROJECT / ".env")
    if not settings.llm_api_key or not settings.llm_api_key.get_secret_value().strip():
        raise MissingCredentialError("LLM_API_KEY is required")
    from urllib.parse import urlsplit
    url = urlsplit(settings.llm_base_url)
    if url.username or url.password or url.query or url.fragment:
        raise ValueError("provider endpoint must not embed credentials or query parameters")
    if config.thinking_mode is not None and (url.scheme != "https" or url.hostname != "api.deepseek.com"):
        raise ValueError("the explicit thinking mode setting is supported for the DeepSeek API")
    provider = {"endpoint": settings.llm_base_url, "requested_model": settings.llm_model,
                "response_format": settings.llm_response_format}
    settings.llm_timeout_seconds = config.timeout_seconds
    # Respect configured proxy for paid providers; collection separately uses
    # direct public metadata access and never sends the model credential.
    transport = httpx.Client(timeout=config.timeout_seconds)
    return provider, ChatCompletionClient(settings, transport), transport


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--queries", type=Path, help="prespecified topic-to-query JSON map")
    c = sub.add_parser("prepare")
    c.add_argument("--candidates", type=Path, nargs="+", required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--pilot-only", action="store_true", help="five development papers only; cannot freeze as formal data")
    c.add_argument("--seed", type=int, default=20261028)
    c.add_argument("--reserve-pilot", type=Path, help="existing pilot split_manifest; all five remain in development")
    c = sub.add_parser("prepare-scholar-reserve", help="replace only the reserve from verified and classified Scholar records")
    c.add_argument("--dataset", type=Path, required=True)
    c.add_argument("--dev-gold", type=Path, required=True)
    c.add_argument("--reviewed", type=Path, required=True, help="reviewed Scholar records in JSONL")
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("validate-gold")
    c.add_argument("--dataset", type=Path, required=True)
    c.add_argument("--gold", type=Path, required=True)
    c.add_argument("--split", choices=["pilot", "dev", "test"], required=True)
    c = sub.add_parser("prepare-dev-annotation", help="create a blind annotation page with confirmed pilot records")
    c.add_argument("--dataset", type=Path, required=True)
    c.add_argument("--pilot-gold", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("prepare-behavior-references", help="map confirmed development labels to the fixed variants")
    c.add_argument("--dataset", type=Path, required=True)
    c.add_argument("--dev-gold", type=Path, required=True)
    c.add_argument("--behavior", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("prepare-test-eligibility", help="rank the reserved test pool for human eligibility review")
    c.add_argument("--dataset", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("prepare-formal-annotation", help="prepare the fixed-order formal test annotation draft")
    c.add_argument("--dataset", type=Path, required=True)
    c.add_argument("--dev-gold", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("run")
    c.add_argument("--dataset", type=Path, required=True)
    c.add_argument("--split", choices=["pilot", "dev", "test"], default="pilot")
    c.add_argument("--backend", choices=["mock", "rule", "llm"], default="mock")
    c.add_argument("--config", type=Path, required=True)
    c.add_argument("--gold", type=Path, help="blind human annotations required before any real-model development run")
    c.add_argument("--freeze", type=Path)
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("evaluate")
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--gold", type=Path, required=True)
    c.add_argument("--freeze", type=Path)
    c.add_argument("--support-review", type=Path)
    c.add_argument("--out", type=Path)
    replay = c.add_mutually_exclusive_group()
    replay.add_argument("--allow-structured-headings", action="store_true",
                        help="replay development outputs with complete quotes that omit a recognized section label")
    replay.add_argument("--allow-adjacent-spans", action="store_true",
                        help="replay archived candidates using exact quotes across two adjacent spans (variant B)")
    c = sub.add_parser("freeze")
    c.add_argument("--dataset", type=Path, required=True)
    c.add_argument("--dev-gold", type=Path, required=True)
    c.add_argument("--test-gold", type=Path, required=True)
    c.add_argument("--config", type=Path, required=True)
    c.add_argument("--pilot-run", type=Path, required=True)
    c.add_argument("--decisions", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("plot")
    c.add_argument("--summary", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    return p


def export_view(out, run_dir, summary=None):
    metadata = read_json(run_dir / "run.json")
    papers = read_jsonl(run_dir / "papers.jsonl")
    ledger = read_jsonl(run_dir / "ledger.jsonl")
    audits = read_jsonl(out / "candidate_audit.jsonl") if summary else None
    write_json(out / "review-data.json", {"run": metadata, "papers": papers, "ledger": ledger,
                                          "summary": summary, "audit": audits})
    write_evidence_page(out / "evidence.html", metadata, papers, ledger, summary, audits)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "collect":
        from academic_kg.research_v2.collection import collect
        rows = collect(args.out, query_map=read_json(args.queries) if args.queries else None)
        print(f"Collected {len(rows)} candidates; human eligibility review pending.")
    elif args.command == "prepare":
        candidates = [row for path in args.candidates for row in read_jsonl(path)]
        old = []
        for path in (PROJECT / "data/sample_abstracts.jsonl", PROJECT / "data/collected/semantic-scholar.jsonl", PROJECT / "data/collected/candidates.jsonl"):
            if path.exists():
                old.extend(load_papers(path))
        quotas = dict(zip(QUOTAS, ((2, 0), (2, 0), (1, 0)))) if args.pilot_only else None
        reserved = read_json(args.reserve_pilot)["pilot_ids"] if args.reserve_pilot else None
        manifest = prepare_dataset(candidates, old, args.out, args.seed, quotas, reserved)
        papers, _ = verify_dataset(args.out)
        pilot = select_split(papers, manifest, "pilot")
        write_annotation_page(args.out / "pilot_annotation.html", pilot, read_json(args.out / "annotations_pilot.draft.json"))
        from academic_kg.research_v2.behavior import build_behavior_packet
        write_json(args.out / "behavior.draft.json", build_behavior_packet(select_split(papers, manifest, "dev")))
        write_json(args.out / "eligibility.draft.json", {"human_verified": False, "reviewed_by": "",
                   "papers": [{"paper_id": p.paper_id, "title": p.title, "english_software_engineering_complete_abstract": None, "notes": ""} for p in papers]})
        print(f"Prepared {len(papers)} candidate papers; pilot blind annotation page: {args.out / 'pilot_annotation.html'}")
    elif args.command == "prepare-scholar-reserve":
        from academic_kg.research_v2.scholar_reserve import prepare_scholar_reserve
        reviewed = read_jsonl(args.reviewed)
        prepare_scholar_reserve(args.dataset, reviewed, read_json(args.dev_gold), args.out)
        print(f"Wrote {len(reviewed)} replacement reserve records and a new eligibility queue to {args.out}.")
    elif args.command == "validate-gold":
        papers, manifest = verify_dataset(args.dataset)
        validate_gold(read_json(args.gold), select_split(papers, manifest, args.split))
        print("Gold schema, source positions, full coverage and human confirmation validated.")
    elif args.command == "prepare-dev-annotation":
        papers, manifest = verify_dataset(args.dataset)
        ordered, packet = prepare_development_annotation(papers, manifest, read_json(args.pilot_gold))
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / "annotations.dev.draft.json", packet)
        write_annotation_page(args.out / "dev_annotation.html", ordered, packet,
                              title="开发集摘要盲标", download_name="annotations.dev.json")
        from academic_kg.research_v2.behavior import build_behavior_packet
        behavior = build_behavior_packet(ordered)
        write_json(args.out / "behavior.draft.json", behavior)
        write_behavior_review_page(args.out / "behavior_review.html", ordered, behavior)
        completed = sum(row["reviewed"] for row in packet["papers"])
        print(f"Development annotation page: {len(ordered)} abstracts, {completed} already reviewed.")
    elif args.command == "prepare-behavior-references":
        from academic_kg.research_v2.behavior import draft_behavior_references
        papers, manifest = verify_dataset(args.dataset)
        dev = select_split(papers, manifest, "dev")
        packet = read_json(args.behavior)
        references = draft_behavior_references(dev, read_json(args.dev_gold), packet)
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / "behavior.references.draft.json", references)
        write_behavior_review_page(args.out / "behavior_review.html", dev, packet, references)
        print(f"Mapped spans for {len(references['references'])} variants; semantic review pending.")
    elif args.command == "prepare-test-eligibility":
        papers, manifest = verify_dataset(args.dataset)
        queue = build_test_eligibility_queue(papers, manifest)
        if args.out.exists():
            raise ValueError("eligibility queue output already exists")
        write_json(args.out, queue)
        print("Wrote the reserved-pool order; the final 40 require eligibility review.")
    elif args.command == "prepare-formal-annotation":
        from academic_kg.research_v2.formal_data import prepare_formal_annotation
        manifest = prepare_formal_annotation(args.dataset, read_json(args.dev_gold), args.out)
        print(f"Prepared {len(manifest['selection']['selected'])} abstracts for eligibility review and blind annotation.")
    elif args.command == "run":
        papers, manifest = verify_dataset(args.dataset)
        papers = select_split(papers, manifest, args.split)
        config = ExperimentConfig.model_validate(read_json(args.config))
        if args.split == "test" and args.backend == "mock":
            raise ValueError("mock checks belong to development, not the reserved test set")
        if args.backend != "mock" and args.split != "test":
            if not args.gold:
                raise ValueError("first complete blind human annotation; --gold is required")
            validate_gold(read_json(args.gold), papers)
        provider, client, transport = {}, None, None
        if args.backend == "llm":
            provider, client, transport = provider_settings(config)
        provenance = {"dataset_manifest_sha256": digest(manifest)}
        try:
            if args.split == "test":
                if not args.freeze:
                    raise ValueError("reserved test generation requires a frozen protocol")
                from academic_kg.research_v2.protocol import verify_freeze
                frozen = read_json(args.freeze)
                protocol = verify_freeze(PROJECT, args.dataset, config,
                                         frozen["provider"] if args.backend == "rule" else provider, frozen)
                provenance["freeze_sha256"] = digest(protocol)
                provenance["frozen_test_gold_sha256"] = protocol["test_gold_sha256"]
            from academic_kg.research_v2.runner import run_experiment
            run_experiment(papers, args.out, config, backend=args.backend, split=args.split,
                           client=client, provider_config=provider, provenance=provenance)
        finally:
            if transport:
                transport.close()
        export_view(args.out, args.out)
        print(f"Run saved: {args.out}; every input is in the ledger.")
    elif args.command == "evaluate":
        from academic_kg.research_v2.evaluation import evaluate_run
        run = read_json(args.run / "run.json")
        gold = read_json(args.gold)
        if run["split"] == "test":
            if not args.freeze:
                raise ValueError("formal evaluation requires its frozen protocol")
            protocol = read_json(args.freeze)
            if (digest(protocol) != run["provenance"].get("freeze_sha256")
                    or digest(gold) != protocol["test_gold_sha256"]):
                raise ValueError("test gold/protocol changed after freeze")
        default_folder = "evaluation"
        if args.allow_structured_headings:
            default_folder = "evaluation_structured_headings"
        elif args.allow_adjacent_spans:
            default_folder = "evaluation_adjacent_spans"
        out = args.out or args.run / default_folder
        summary = evaluate_run(args.run, gold, out=out,
                               support_review=read_json(args.support_review) if args.support_review else None,
                               allow_structured_headings=args.allow_structured_headings,
                               allow_adjacent_spans=args.allow_adjacent_spans)
        export_view(out, args.run, summary)
        print(f"Evaluation saved: {out}. {summary['note']}")
    elif args.command == "freeze":
        from academic_kg.research_v2.protocol import freeze
        config = ExperimentConfig.model_validate(read_json(args.config))
        provider, _, transport = provider_settings(config)
        transport.close()
        freeze(PROJECT, args.dataset, read_json(args.dev_gold), read_json(args.test_gold), config,
               provider, args.pilot_run, read_json(args.decisions), args.out)
        print(f"Frozen protocol: {args.out}")
    elif args.command == "plot":
        from academic_kg.research_v2.report import plot_summary
        plot_summary(read_json(args.summary), args.out)
        print(f"Figures saved: {args.out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        # Fixed diagnostics avoid leaking provider responses, headers or keys.
        import httpx
        if isinstance(exc, httpx.HTTPError):
            detail = f"HTTP {exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
            print(f"Operation failed: {detail}; inspect the saved status ledger.", file=sys.stderr)
        elif isinstance(exc, ValueError):
            from pydantic import ValidationError
            detail = "invalid schema; check the documented contract" if isinstance(exc, ValidationError) else str(exc)
            print(f"Validation stopped: {detail}", file=sys.stderr)
        else:
            print(f"Operation stopped: {type(exc).__name__}", file=sys.stderr)
        raise SystemExit(2)
