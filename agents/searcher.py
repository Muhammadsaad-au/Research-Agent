"""
Searcher Agent: Fetches papers from ArXiv and Semantic Scholar for each sub-question.
"""

from typing import Any, Dict, List
from tools.arxiv_tool import search_arxiv
from tools.semantic_scholar_tool import search_semantic_scholar


def _normalize_title(title: str) -> str:
    """Normalize title for deduplication."""
    return " ".join(title.lower().split())


def _deduplicate_papers(papers: List[Dict]) -> List[Dict]:
    """
    Deduplicate papers by normalized title similarity.
    Keeps the first occurrence and merges citation counts if duplicates found.
    """
    seen_titles = {}
    unique = []

    for paper in papers:
        title = _normalize_title(paper.get("title", ""))
        if not title:
            continue

        # Simple prefix match (first 60 chars) for deduplication
        key = title[:60]
        if key not in seen_titles:
            seen_titles[key] = len(unique)
            unique.append(paper)
        else:
            # Prefer the version with higher citation count or PDF URL
            existing_idx = seen_titles[key]
            existing = unique[existing_idx]
            if (paper.get("citations_count", 0) or 0) > (existing.get("citations_count", 0) or 0):
                unique[existing_idx]["citations_count"] = paper["citations_count"]
            if not existing.get("pdf_url") and paper.get("pdf_url"):
                unique[existing_idx]["pdf_url"] = paper["pdf_url"]

    return unique


def searcher_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Searcher agent: searches ArXiv and Semantic Scholar for each sub-question.
    Deduplicates and returns combined paper list.
    """
    sub_questions = state.get("sub_questions", [])
    existing_papers = state.get("papers", [])
    search_iterations = state.get("search_iterations", 0)

    # Track sources for trace
    arxiv_count = 0
    ss_count = 0
    all_new_papers = []

    for question in sub_questions:
        # Search ArXiv
        try:
            arxiv_papers = search_arxiv(question, max_results=5)
            arxiv_count += len(arxiv_papers)
            all_new_papers.extend(arxiv_papers)
        except Exception as e:
            print(f"[Searcher] ArXiv error for '{question}': {e}")

        # Search Semantic Scholar
        try:
            ss_papers = search_semantic_scholar(question, max_results=5)
            ss_count += len(ss_papers)
            all_new_papers.extend(ss_papers)
        except Exception as e:
            print(f"[Searcher] SemanticScholar error for '{question}': {e}")

    # Combine with existing papers and deduplicate
    combined = existing_papers + all_new_papers
    deduplicated = _deduplicate_papers(combined)

    sources_used = []
    if arxiv_count > 0:
        sources_used.append("ArXiv")
    if ss_count > 0:
        sources_used.append("Semantic Scholar")
    sources_str = " + ".join(sources_used) if sources_used else "none"

    trace_entry = (
        f"Searcher: found {len(deduplicated)} papers total "
        f"(+{len(all_new_papers)} new from {sources_str}, iteration {search_iterations + 1})"
    )

    updated_trace = list(state.get("reasoning_trace", [])) + [trace_entry]

    return {
        **state,
        "papers": deduplicated,
        "search_iterations": search_iterations + 1,
        "reasoning_trace": updated_trace,
    }
