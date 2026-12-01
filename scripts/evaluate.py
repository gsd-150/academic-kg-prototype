import argparse
import sys
from collections.abc import Sequence
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "src"))

from academic_kg.evaluation import (  # noqa: E402
    evaluate,
    load_extractions,
    write_evaluation_outputs,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate paired accepted extraction JSONL against gold data."
    )
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--method", required=True)
    parser.add_argument("--json-out", required=True, type=Path)
    parser.add_argument("--csv-out", required=True, type=Path)
    parser.add_argument(
        "--replace-method",
        action="store_true",
        help="Replace this method's existing CSV row instead of rejecting it.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = evaluate(
            load_extractions(args.gold),
            load_extractions(args.predictions),
        )
        write_evaluation_outputs(
            json_path=args.json_out,
            csv_path=args.csv_out,
            method=args.method,
            summary=summary,
            replace_method=args.replace_method,
        )
    except Exception:
        # Invalid inputs can carry sensitive text; report only a fixed line.
        print(
            "Evaluation failed; outputs were not published.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
