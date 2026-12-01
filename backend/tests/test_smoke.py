import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from academic_kg.collection.sample import SamplePaperSource
from academic_kg.evaluation import evaluate, load_extractions
from academic_kg.extraction.mock import MockExtractor
from academic_kg.graph.memory import MemoryGraphRepository
from academic_kg.models import ExtractionMode, RawExtraction


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_SCRIPT = PROJECT_ROOT / "scripts" / "run_pipeline.py"
SAMPLE_PATH = PROJECT_ROOT / "data" / "sample_abstracts.jsonl"
GOLD_PATH = PROJECT_ROOT / "data" / "gold_sample.jsonl"


def _pipeline_cli():
    assert PIPELINE_SCRIPT.is_file(), "pipeline CLI is not implemented"
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    importlib.invalidate_caches()
    return importlib.import_module("scripts.run_pipeline")


def _jsonl_lines(path: Path) -> list[str]:
    return [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_compose_published_ports_are_loopback_only() -> None:
    compose = yaml.safe_load(
        (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    )

    published_ports = [
        port
        for service in compose["services"].values()
        for port in service.get("ports", [])
    ]

    assert published_ports
    assert all(str(port).startswith("127.0.0.1:") for port in published_ports)


def test_offline_mock_cli_populates_graph_and_meets_evaluation_acceptance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Catches an offline CLI that skips validation, graph-ready output, or evaluation."""
    cli = _pipeline_cli()
    output_path = tmp_path / "mock.jsonl"
    llm_secret = "smoke-llm-secret-do-not-leak"
    embedding_secret = "smoke-embedding-secret-do-not-leak"
    monkeypatch.setenv("LLM_API_KEY", llm_secret)
    monkeypatch.setenv("EMBEDDING_API_KEY", embedding_secret)
    monkeypatch.setenv("EMBEDDING_ENABLED", "false")
    monkeypatch.chdir(tmp_path)

    exit_code = cli.main(
        [
            "--mode",
            "mock",
            "--output",
            str(output_path),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert captured.out == "Papers: 3 | Accepted: 11 | Rejected: 0\n"
    assert str(output_path.resolve()) not in captured.out
    assert Path.home().name not in captured.out
    assert PROJECT_ROOT.name not in captured.out
    assert llm_secret not in captured.out
    assert embedding_secret not in captured.out
    for paper in SamplePaperSource().load(SAMPLE_PATH):
        assert paper.abstract not in captured.out

    extractions = load_extractions(output_path)
    papers = SamplePaperSource().load(SAMPLE_PATH)
    assert len(_jsonl_lines(output_path)) == len(papers) == len(extractions) == 3
    assert {extraction.run.run_id for extraction in extractions} == {
        extractions[0].run.run_id
    }

    repository = MemoryGraphRepository()
    for paper, extraction in zip(papers, extractions, strict=True):
        repository.upsert(paper, extraction)
    graph = repository.graph_slice(None, None, 0, 1000)
    evaluation = evaluate(load_extractions(GOLD_PATH), extractions)

    assert len(repository.list_papers()) == 3
    assert any(edge.relation == "SUPPORTED_BY" for edge in graph.edges)
    findings = [
        finding
        for paper in repository.list_papers()
        for finding in repository.findings_for_paper(paper.paper_id)
    ]
    assert findings
    assert all(finding.evidence for finding in findings)
    assert evaluation.schema_validity_rate == 1.0


def test_cli_limit_preserves_one_extraction_per_selected_record(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Catches limit handling that truncates lines or creates per-paper run IDs."""
    cli = _pipeline_cli()
    output_path = tmp_path / "limited.jsonl"

    exit_code = cli.main(
        [
            "--mode",
            "mock",
            "--input",
            str(SAMPLE_PATH),
            "--output",
            str(output_path),
            "--limit",
            "2",
        ]
    )

    captured = capsys.readouterr()
    extractions = load_extractions(output_path)
    assert exit_code == 0
    assert captured.err == ""
    assert "Papers: 2 | Accepted: 8 | Rejected: 0" in captured.out
    assert len(_jsonl_lines(output_path)) == len(extractions) == 2
    assert [item.paper_id for item in extractions] == ["sample-001", "sample-002"]
    assert len({item.run.run_id for item in extractions}) == 1


def test_cli_validates_every_input_record_before_applying_limit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Catches a limit that hides malformed source records later in the JSONL."""
    cli = _pipeline_cli()
    input_path = tmp_path / "invalid-after-limit.jsonl"
    output_path = tmp_path / "output.jsonl"
    sentinel = "existing-output-must-survive\n"
    valid_line = SAMPLE_PATH.read_text(encoding="utf-8").splitlines()[0]
    secret_abstract = "strict-input-secret-abstract"
    input_path.write_text(
        f'{valid_line}\n'
        f'{{"paper_id":"bad","title":"bad","abstract":"{secret_abstract}",'
        f'"source":"test","unexpected":"field"}}\n',
        encoding="utf-8",
    )
    output_path.write_text(sentinel, encoding="utf-8")

    exit_code = cli.main(
        [
            "--mode",
            "mock",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--limit",
            "1",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code != 0
    assert captured.out == ""
    assert "no output was written" in captured.err
    assert secret_abstract not in captured.err
    assert "unexpected" not in captured.err
    assert output_path.read_text(encoding="utf-8") == sentinel
    assert not list(tmp_path.glob(f".{output_path.name}.*.tmp"))


@pytest.mark.parametrize("mode", ["mock", "rule"])
def test_offline_modes_ignore_live_settings_and_client_constructors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    """Catches offline modes loading malformed provider config or clients."""
    cli = _pipeline_cli()
    from academic_kg.extraction import pipeline as pipeline_module

    for key in ("LLM_API_KEY", "EMBEDDING_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "not-a-number")
    monkeypatch.setenv("LLM_RESPONSE_FORMAT", "not-a-response-format")
    monkeypatch.setenv("EMBEDDING_ENABLED", "not-a-boolean")
    monkeypatch.setenv("EMBEDDING_SIMILARITY_THRESHOLD", "not-a-number")

    class FailIfConstructed:
        def __init__(self, *args, **kwargs) -> None:
            raise AssertionError("offline mode constructed a provider client")

    monkeypatch.setattr(cli, "ChatCompletionClient", FailIfConstructed)
    monkeypatch.setattr(
        pipeline_module,
        "OpenAIEmbeddingClient",
        FailIfConstructed,
    )
    output_path = tmp_path / f"{mode}.jsonl"

    exit_code = cli.main(
        [
            "--mode",
            mode,
            "--input",
            str(SAMPLE_PATH),
            "--output",
            str(output_path),
            "--limit",
            "1",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert captured.out.startswith("Papers: 1 | Accepted: ")
    assert len(load_extractions(output_path)) == 1


@pytest.mark.parametrize("mode", ["unconstrained_llm", "ontology_llm"])
def test_real_modes_report_missing_llm_key_without_publishing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    """Catches real modes constructing a client without a configured key."""
    cli = _pipeline_cli()
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_ENABLED", "false")
    output_path = tmp_path / f"{mode}.jsonl"

    exit_code = cli.main(
        [
            "--mode",
            mode,
            "--input",
            str(SAMPLE_PATH),
            "--output",
            str(output_path),
            "--limit",
            "1",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert "LLM_API_KEY is required" in captured.err
    assert not output_path.exists()


def test_cli_preserves_raw_trace_in_export_without_console_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Catches trace loss in JSONL or raw provider data printed to the console."""
    cli = _pipeline_cli()
    raw_sentinel = "provider-raw-trace-sentinel-do-not-print"
    output_path = tmp_path / "trace.jsonl"

    class TraceExtractor:
        def extract(self, paper) -> RawExtraction:
            return RawExtraction(
                paper_id=paper.paper.paper_id,
                mode=ExtractionMode.MOCK,
                model="trace-test",
                prompt_version="trace-test-v1",
                raw_response=raw_sentinel,
                provider_metadata={
                    "attempts": [{"raw_response": raw_sentinel}]
                },
            )

    monkeypatch.setattr(
        cli,
        "_select_extractor",
        lambda mode, settings: TraceExtractor(),
    )

    exit_code = cli.main(
        [
            "--mode",
            "mock",
            "--input",
            str(SAMPLE_PATH),
            "--output",
            str(output_path),
            "--limit",
            "1",
        ]
    )

    captured = capsys.readouterr()
    extraction = load_extractions(output_path)[0]
    assert exit_code == 0
    assert raw_sentinel not in captured.out
    assert raw_sentinel not in captured.err
    assert str(output_path.resolve()) not in captured.out
    assert extraction.raw_response == raw_sentinel
    assert extraction.provider_metadata["attempts"] == [
        {"raw_response": raw_sentinel}
    ]


def test_cli_hides_protected_malformed_failure_trace_and_preserves_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = _pipeline_cli()
    from academic_kg.extraction.llm import (
        CompletionResult,
        CompletionUsage,
        MalformedLLMFailureTrace,
        MalformedLLMResponseError,
    )

    first_secret = "cli-first-malformed-secret"
    second_secret = "cli-second-malformed-secret"
    output_path = tmp_path / "protected-trace.jsonl"
    prior_output = '{"prior":"complete"}\n'
    output_path.write_text(prior_output, encoding="utf-8")
    usage = CompletionUsage(prompt_tokens=1, completion_tokens=1)
    trace = MalformedLLMFailureTrace(
        attempts=(
            CompletionResult(
                content=first_secret,
                model="test-model",
                usage=usage,
            ),
            CompletionResult(
                content=second_secret,
                model="test-model",
                usage=usage,
            ),
        )
    )

    class MalformedExtractor:
        def extract(self, paper):
            raise MalformedLLMResponseError(trace)

    monkeypatch.setattr(
        cli,
        "_select_extractor",
        lambda mode, settings: MalformedExtractor(),
    )

    exit_code = cli.main(
        [
            "--mode",
            "mock",
            "--input",
            str(SAMPLE_PATH),
            "--output",
            str(output_path),
            "--limit",
            "1",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err == "Pipeline failed; no output was written.\n"
    assert first_secret not in captured.err
    assert second_secret not in captured.err
    assert output_path.read_text(encoding="utf-8") == prior_output
    assert not list(tmp_path.glob(f".{output_path.name}.*.tmp"))


def test_cli_skip_failures_publishes_successes_and_reports_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Catches one failing paper discarding a whole opted-in batch."""
    import json

    cli = _pipeline_cli()
    from academic_kg.extraction.llm import MalformedProviderResponseError

    class FlakyExtractor:
        def __init__(self) -> None:
            self._inner = MockExtractor()

        def extract(self, paper):
            if paper.paper.paper_id == "sample-002":
                raise MalformedProviderResponseError()
            return self._inner.extract(paper)

    monkeypatch.setattr(
        cli,
        "_select_extractor",
        lambda mode, settings: FlakyExtractor(),
    )
    output_path = tmp_path / "skip.jsonl"

    exit_code = cli.main(
        [
            "--mode",
            "mock",
            "--input",
            str(SAMPLE_PATH),
            "--output",
            str(output_path),
            "--skip-failures",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out == "Papers: 3 | Accepted: 7 | Rejected: 0 | Failed: 1\n"
    assert captured.err == "Skipped failed papers: sample-002\n"
    lines = _jsonl_lines(output_path)
    assert [json.loads(line)["paper_id"] for line in lines] == [
        "sample-001",
        "sample-003",
    ]


def test_cli_skip_failures_still_fails_when_every_paper_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Catches an all-failure batch publishing an empty result as success."""
    cli = _pipeline_cli()
    from academic_kg.extraction.llm import MalformedProviderResponseError

    class AlwaysFailingExtractor:
        def extract(self, paper):
            raise MalformedProviderResponseError()

    monkeypatch.setattr(
        cli,
        "_select_extractor",
        lambda mode, settings: AlwaysFailingExtractor(),
    )
    output_path = tmp_path / "all-fail.jsonl"
    prior_output = '{"prior":"kept"}\n'
    output_path.write_text(prior_output, encoding="utf-8")

    exit_code = cli.main(
        [
            "--mode",
            "mock",
            "--input",
            str(SAMPLE_PATH),
            "--output",
            str(output_path),
            "--skip-failures",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err == "Pipeline failed; no output was written.\n"
    assert output_path.read_text(encoding="utf-8") == prior_output
    assert not list(tmp_path.glob(f".{output_path.name}.*.tmp"))


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_cli_rejects_nonpositive_limit_without_writing_output(
    tmp_path: Path,
    limit: str,
) -> None:
    """Catches limits that select zero papers or slice from the end."""
    cli = _pipeline_cli()
    output_path = tmp_path / "invalid-limit.jsonl"

    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "--mode",
                "mock",
                "--input",
                str(SAMPLE_PATH),
                "--output",
                str(output_path),
                "--limit",
                limit,
            ]
        )

    assert error.value.code == 2
    assert not output_path.exists()


def test_cli_atomically_preserves_existing_output_when_extraction_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Catches partial JSONL publication after a later paper fails extraction."""
    cli = _pipeline_cli()
    output_path = tmp_path / "atomic.jsonl"
    sentinel = "previous-complete-output\n"
    failure_secret = "raw-provider-response-must-not-leak"
    output_path.write_text(sentinel, encoding="utf-8")
    real_extractor = MockExtractor()

    class FailingSecondExtractor:
        def __init__(self) -> None:
            self.calls = 0

        def extract(self, paper):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError(failure_secret)
            return real_extractor.extract(paper)

    monkeypatch.setattr(
        cli,
        "_select_extractor",
        lambda mode, settings: FailingSecondExtractor(),
    )

    exit_code = cli.main(
        [
            "--mode",
            "mock",
            "--input",
            str(SAMPLE_PATH),
            "--output",
            str(output_path),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code != 0
    assert captured.out == ""
    assert "no output was written" in captured.err
    assert failure_secret not in captured.err
    assert output_path.read_text(encoding="utf-8") == sentinel
    assert not list(tmp_path.glob(f".{output_path.name}.*.tmp"))


def test_pipeline_script_runs_as_a_real_command_without_credentials(
    tmp_path: Path,
) -> None:
    """Catches an importable CLI that fails when launched as a real command."""
    _pipeline_cli()
    output_path = tmp_path / "command.jsonl"
    environment = os.environ.copy()
    environment.update(
        {
            "LLM_API_KEY": "command-llm-secret-do-not-leak",
            "EMBEDDING_API_KEY": "command-embedding-secret-do-not-leak",
            "EMBEDDING_ENABLED": "false",
        }
    )

    completed = subprocess.run(
        [
            sys.executable,
            str(PIPELINE_SCRIPT),
            "--mode",
            "mock",
            "--input",
            "data/sample_abstracts.jsonl",
            "--output",
            str(output_path),
            "--limit",
            "1",
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    assert completed.stdout == "Papers: 1 | Accepted: 4 | Rejected: 0\n"
    assert str(output_path.resolve()) not in completed.stdout
    assert Path.home().name not in completed.stdout
    assert PROJECT_ROOT.name not in completed.stdout
    assert environment["LLM_API_KEY"] not in completed.stdout
    assert environment["EMBEDDING_API_KEY"] not in completed.stdout
    assert len(load_extractions(output_path)) == 1
