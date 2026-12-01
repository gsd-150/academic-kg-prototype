import httpx

from academic_kg.config import Settings, get_settings
from academic_kg.models import PaperRecord


SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
SEARCH_FIELDS = "paperId,title,abstract,year,externalIds,url"


class SemanticScholarCollector:
    """Collect abstract-bearing papers from the Semantic Scholar Graph API."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.client = client or httpx.Client()
        self.settings = settings or get_settings()

    def search(self, query: str, limit: int) -> list[PaperRecord]:
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")

        headers = (
            {"x-api-key": self.settings.semantic_scholar_api_key}
            if self.settings.semantic_scholar_api_key
            else None
        )
        response = self.client.get(
            SEARCH_URL,
            params={"query": query, "limit": limit, "fields": SEARCH_FIELDS},
            headers=headers,
        )
        response.raise_for_status()

        papers: list[PaperRecord] = []
        for result in response.json().get("data", []):
            if not isinstance(result, dict):
                continue
            abstract = result.get("abstract")
            if not isinstance(abstract, str) or not abstract.strip():
                continue
            external_ids = result.get("externalIds")
            doi = external_ids.get("DOI") if isinstance(external_ids, dict) else None
            papers.append(
                PaperRecord(
                    paper_id=str(result["paperId"]),
                    title=str(result.get("title") or ""),
                    abstract=abstract,
                    source="semantic_scholar",
                    doi=doi if isinstance(doi, str) else None,
                    year=result.get("year"),
                    source_url=result.get("url"),
                )
            )
        return papers
