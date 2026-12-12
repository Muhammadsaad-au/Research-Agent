"""
Semantic Scholar search tool using their free REST API.
"""

import requests
import time
from typing import List, Dict, Any

SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = "title,authors,abstract,year,citationCount,openAccessPdf,externalIds"


def search_semantic_scholar(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """
    Search Semantic Scholar for papers matching a query.
    Returns list of paper dicts with standardized fields.
    """
    papers = []
    try:
        params = {
            "query": query,
            "limit": max_results,
            "fields": FIELDS,
        }
        headers = {"Accept": "application/json"}

        response = requests.get(
            SEMANTIC_SCHOLAR_API,
            params=params,
            headers=headers,
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()

        for item in data.get("data", []):
            # Extract PDF URL if available via open access
            pdf_url = None
            oap = item.get("openAccessPdf")
            if oap and isinstance(oap, dict):
                pdf_url = oap.get("url")

            # Extract author names
            authors = [a.get("name", "") for a in item.get("authors", [])]

            # Extract year
            year = item.get("year")

            papers.append({
                "title": item.get("title", "").strip(),
                "authors": authors,
                "abstract": item.get("abstract") or "",
                "pdf_url": pdf_url,
                "year": year,
                "source": "semantic_scholar",
                "citations_count": item.get("citationCount", 0) or 0,
                "paper_id": item.get("paperId", ""),
            })

        # Respect rate limits
        time.sleep(1)

    except requests.exceptions.Timeout:
        print(f"[SemanticScholar] Timeout searching for '{query}'")
    except requests.exceptions.HTTPError as e:
        print(f"[SemanticScholar] HTTP error for '{query}': {e}")
    except Exception as e:
        print(f"[SemanticScholar] Error searching for '{query}': {e}")

    return papers
