"""Run one extraction mode over strict paper JSONL and atomically publish JSONL."""

import argparse
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "src"))

import httpx  # noqa: E402

from academic_kg.config import Settings  # noqa: E402
from academic_kg.extraction.llm import (  # noqa: E402
    ChatCompletionClient,
    MalformedLLMResponseError,
    MalformedProviderResponseError,
    MissingCredentialError,
    OntologyLLMExtractor,
    UnconstrainedLLMExtractor,
)
from academic_kg.extraction.mock import MockExtractor  # noqa: E402
from academic_kg.extraction.pipeline import ExtractionPipeline  # noqa: E402
from academic_kg.extraction.rules import RuleExtractor  # noqa: E402
from academic_kg.models import (  # noqa: E402
    ExtractionMode,
    PaperRecord,
    ResearchExtraction,
)
from academic_kg.preprocessing.sentences import prepare_paper  # noqa: E402


DEFAULT_INPUT = PROJECT_ROOT / "data" / "sample_abstracts.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "mock.jsonl"
# Per-paper provider/data failures that --skip-failures may skip; a missing
# credential still aborts the batch before any paper is processed.
_SKIPPABLE_FAILURES = (
    MalformedLLMResponseError,
    MalformedProviderResponseError,
    httpx.HTTPError,
    ValueError,
)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=[mode.value for mode in ExtractionMode],
        default=ExtractionMode.MOCK.value,
        help="Extraction strategy (default: mock).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Source paper JSONL (default: bundled sample data).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination extraction JSONL (default: results/mock.jsonl).",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        help="Process only the first N records after validating the full input.",
    )
    parser.add_argument(
        "--skip-failures",
        action="store_true",
        help=(
            "Skip papers whose extraction fails, publish the successes, and "
            "report skipped paper IDs (default: abort the whole batch)."
        ),
    )
    return parser


def _load_strict_papers(path: Path) -> list[PaperRecord]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError("input JSONL is empty")

    papers: list[PaperRecord] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(f"input JSONL line {line_number} is blank")
        paper = PaperRecord.model_validate_json(line)
        if paper.paper_id in seen_ids:
            raise ValueError(f"duplicate paper_id on input line {line_number}")
        seen_ids.add(paper.paper_id)
        papers.append(paper)
    return papers


def _select_extractor(
    mode: ExtractionMode,
    settings: Settings | None,
):
    if mode is ExtractionMode.MOCK:
        return MockExtractor()
    if mode is ExtractionMode.RULE:
        return RuleExtractor()

    if settings is None:
        raise ValueError("settings are required for real LLM modes")
    api_key = settings.llm_api_key
    if api_key is None or not api_key.get_secret_value().strip():
        raise MissingCredentialError(
            "LLM_API_KEY is required for unconstrained_llm and ontology_llm modes"
        )
    client = ChatCompletionClient(settings)
    if mode is ExtractionMode.UNCONSTRAINED_LLM:
        return UnconstrainedLLMExtractor(client)
    if mode is ExtractionMode.ONTOLOGY_LLM:
        return OntologyLLMExtractor(client)
    raise ValueError("unsupported extraction mode")


def _pipeline_for(
    mode: ExtractionMode,
    settings: Settings | None,
) -> ExtractionPipeline:
    if mode in {ExtractionMode.MOCK, ExtractionMode.RULE}:
        return ExtractionPipeline()
    if settings is None:
        raise ValueError("settings are required for real LLM modes")
    return ExtractionPipeline.from_settings(settings)


def _accepted_count(extraction: ResearchExtraction) -> int:
    return sum(
        len(items)
        for items in (
            extraction.research_problems,
            extraction.methods,
            extraction.datasets,
            extraction.metrics,
            extraction.findings,
        )
    )


def _run_and_publish(
    *,
    papers: list[PaperRecord],
    mode: ExtractionMode,
    settings: Settings | None,
    output_path: Path,
    skip_failures: bool = False,
) -> tuple[int, int, list[str]]:
    extractor = _select_extractor(mode, settings)
    pipeline = _pipeline_for(mode, settings)
    batch_run_id = str(uuid4())
    accepted = 0
    rejected = 0
    failed_paper_ids: list[str] = []
    temporary_path: Path | None = None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            for paper in papers:
                try:
                    extraction = pipeline.run(
                        prepare_paper(paper),
                        extractor,
                        run_id=batch_run_id,
                    )
                except _SKIPPABLE_FAILURES:
                    if not skip_failures:
                        raise
                    failed_paper_ids.append(paper.paper_id)
                    continue
                handle.write(extraction.model_dump_json())
                handle.write("\n")
                accepted += _accepted_count(extraction)
                rejected += len(extraction.rejected_assertions)
            if papers and len(failed_paper_ids) == len(papers):
                raise RuntimeError("every paper in the batch failed")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, output_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return accepted, rejected, failed_paper_ids


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_path = args.output.resolve()
    try:
        papers = _load_strict_papers(args.input.resolve())
        selected_papers = papers[: args.limit] if args.limit is not None else papers
        mode = ExtractionMode(args.mode)
        settings = (
            Settings(_env_file=PROJECT_ROOT / ".env")
            if mode
            in {
                ExtractionMode.UNCONSTRAINED_LLM,
                ExtractionMode.ONTOLOGY_LLM,
            }
            else None
        )
        accepted, rejected, failed_paper_ids = _run_and_publish(
            papers=selected_papers,
            mode=mode,
            settings=settings,
            output_path=output_path,
            skip_failures=args.skip_failures,
        )
    except MissingCredentialError as error:
        print(f"Pipeline failed: {error}; no output was written.", file=sys.stderr)
        return 2
    except Exception:
        print("Pipeline failed; no output was written.", file=sys.stderr)
        return 1

    summary = (
        f"Papers: {len(selected_papers)} | "
        f"Accepted: {accepted} | Rejected: {rejected}"
    )
    if args.skip_failures:
        summary += f" | Failed: {len(failed_paper_ids)}"
    print(summary)
    if failed_paper_ids:
        print(
            "Skipped failed papers: " + ", ".join(failed_paper_ids),
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
