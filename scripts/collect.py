"""Collect Semantic Scholar papers into a UTF-8 JSONL file."""

import argparse
import sys
from pathlib import Path

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "src"))

from academic_kg.collection.semantic_scholar import SemanticScholarCollector  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True, help="Semantic Scholar search query")
    parser.add_argument("--limit", type=int, default=10, help="Number of results (1-100)")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSONL file")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow replacing a non-empty output file",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists() and args.output.stat().st_size and not args.force:
        raise FileExistsError(f"refusing to overwrite non-empty file: {args.output}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client() as client:
        papers = SemanticScholarCollector(client=client).search(args.query, args.limit)

    contents = "".join(f"{paper.model_dump_json()}\n" for paper in papers)
    args.output.write_text(contents, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
