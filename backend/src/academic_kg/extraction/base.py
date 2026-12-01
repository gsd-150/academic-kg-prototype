from typing import Protocol

from academic_kg.models import PreparedPaper, RawExtraction


class Extractor(Protocol):
    def extract(self, paper: PreparedPaper) -> RawExtraction:
        """Return untrusted candidates without writing external state."""
