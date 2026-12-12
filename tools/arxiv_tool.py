"""
ArXiv search tool using the arxiv library.
"""

import arxiv
from typing import List, Dict, Any


def search_arxiv(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """
    Search ArXiv for papers matching a query.
    Returns list of paper dicts with standardized fields.
    """
    papers = []
    try:
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        results = list(client.results(search))

        for result in results:
            # Get primary PDF URL
            pdf_url = result.pdf_url if hasattr(result, "pdf_url") else None

            # Extract author names
            authors = [str(a) for a in result.authors]

            papers.append({
                "title": result.title.strip(),
                "authors": authors,
                "abstract": result.summary.strip(),
                "pdf_url": pdf_url,
                "year": result.published.year if result.published else None,
                "source": "arxiv",
                "citations_count": 0,  # ArXiv doesn't provide citation counts
                "arxiv_id": result.entry_id,
            })

    except Exception as e:
        print(f"[ArXiv] Error searching for '{query}': {e}")

    return papers
