"""Bounded, read-only collection from the public Semantic Scholar bulk API."""

from datetime import datetime, timezone
from pathlib import Path

import httpx

from academic_kg.models import PaperRecord
from academic_kg.research_v2.core import digest, write_json, write_jsonl
from academic_kg.research_v2.data import QUOTAS

SOURCE = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"


def collect(out: Path, *, client=None, api_key=None, query_map=None):
    query_map = query_map or {
        "software defect prediction": '"software defect prediction"',
        "automated test generation": '"test generation" + (software | program | code)',
        "software fault localization": '"fault localization" + (software | program | code)',
    }
    out.mkdir(parents=True, exist_ok=False)
    protocol = {"source": SOURCE, "docs": "https://api.semanticscholar.org/api-docs/graph",
                "terms": "https://www.semanticscholar.org/product/api/license",
                "purpose": "Local noncommercial research prototype; retain source attribution; no PDF redistribution.",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "year": "2015-2025", "sort": "paperId:asc", "queries": query_map,
                "eligible_target_per_topic": 100, "max_pages_per_topic": 5,
                "eligibility": "nonempty title/abstract/source URL, source year 2015..2025, <=16000 abstract characters; language and topic require human review",
                "status": "collecting", "pages": []}
    write_json(out / "collection_protocol.json", protocol)
    owned = client is None
    client = client or httpx.Client(timeout=40, trust_env=False)
    candidates = []
    try:
        for topic_index, (topic, query) in enumerate(query_map.items()):
            accepted, token, seen = 0, None, set()
            for page_index in range(5):
                params = {"query": query, "fields": "paperId,title,abstract,year,externalIds,url",
                          "year": "2015-2025", "sort": "paperId:asc"}
                if token:
                    params["token"] = token
                response = client.get(SOURCE, params=params,
                                      headers={"x-api-key": api_key} if api_key else None)
                response.raise_for_status()
                body = response.json()
                raw_name = f"raw/topic-{topic_index}-page-{page_index}.json"
                write_json(out / raw_name, body)
                protocol["pages"].append({"topic": topic, "params": params, "raw_file": raw_name,
                                          "response_sha256": digest(body), "received_at": datetime.now(timezone.utc).isoformat()})
                for item in body.get("data", []):
                    abstract = item.get("abstract")
                    if (item["paperId"] in seen or not isinstance(abstract, str) or not abstract.strip()
                            or not item.get("title") or not item.get("url") or not item.get("year")
                            or not 2015 <= item["year"] <= 2025 or len(abstract) > 16000):
                        continue
                    seen.add(item["paperId"])
                    paper = PaperRecord(paper_id=item["paperId"], title=item["title"], abstract=abstract,
                                        source="semantic_scholar", year=item["year"], source_url=item["url"],
                                        doi=(item.get("externalIds") or {}).get("DOI"))
                    candidates.append({"paper": paper.model_dump(), "topic": topic, "queries": [query],
                                       "source_response": raw_name, "human_eligibility_review": "pending"})
                    accepted += 1
                    if accepted >= 100:
                        break
                token = body.get("token")
                write_jsonl(out / "candidates.jsonl", candidates)
                write_json(out / "collection_protocol.json", protocol)
                if accepted >= 100 or not token:
                    break
        protocol["status"] = "collected_pending_human_eligibility_review"
    except httpx.HTTPError as exc:
        protocol.update(status="collection_failed", error_type=type(exc).__name__)
        if isinstance(exc, httpx.HTTPStatusError):
            protocol["http_status"] = exc.response.status_code
        raise
    finally:
        protocol["candidate_count"] = len(candidates)
        write_json(out / "collection_protocol.json", protocol)
        if owned:
            client.close()
    return candidates
