from pathlib import Path

from academic_kg.models import PaperRecord


class SamplePaperSource:
    """Load strict paper records from a UTF-8 JSONL file."""

    def load(self, path: Path) -> list[PaperRecord]:
        return [
            PaperRecord.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
