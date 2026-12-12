"""
Synthesizer Agent: Generates a structured markdown research report.
Uses Google Gemini (free tier).
"""

from typing import Any, Dict
from langchain_core.messages import HumanMessage, SystemMessage
from agents.llm import get_llm
from memory.vector_store import query_multi

SYNTHESIZER_SYSTEM_PROMPT = """You are an expert research analyst writing a comprehensive research report.
Based on the provided research excerpts and context, write a thorough, well-structured markdown report.

Your report MUST include all of these sections in order:
## Executive Summary
## Key Findings
### [Sub-question title]
... (one subsection per sub-question)
## Consensus & Agreements
## Contradictions & Debates
## Research Gaps
## References

Guidelines:
- Be thorough, analytical, and evidence-based
- Cite specific papers when making claims (use author/year style inline)
- In References, list all papers as: - [Title] — Authors (Year) [Source]
- Write in clear, academic but accessible prose
- Do NOT include any preamble before ## Executive Summary
"""


def synthesizer_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    sub_questions = state.get("sub_questions", [])
    papers = state.get("papers", [])
    critique = state.get("critique", {})
    query = state.get("query", "")
    llm = get_llm(temperature=0.3)

    all_results = query_multi(sub_questions, n_results_per_query=10, collection_name="research_papers")

    context_parts = []
    for r in all_results:
        doc = r["document"]
        meta = r["metadata"]
        title = meta.get("paper_title", "Unknown")
        year = meta.get("year", "")
        authors = meta.get("authors", "")
        context_parts.append(f"[{title} | {authors} | {year}]\n{doc}")

    context = "\n\n---\n\n".join(context_parts)
    if len(context) > 40000:
        context = context[:40000] + "\n\n[... truncated ...]"

    paper_refs = []
    for p in papers[:50]:
        title = p.get("title", "Unknown")
        authors = ", ".join(p.get("authors", [])[:3])
        if len(p.get("authors", [])) > 3:
            authors += " et al."
        year = p.get("year", "")
        source = p.get("source", "")
        paper_refs.append(f"- {title} — {authors} ({year}) [{source}]")

    gaps = critique.get("gaps", [])
    contradictions = critique.get("contradictions", [])
    confidence = critique.get("confidence_score", 0.5)

    prompt = f"""Original Research Query: {query}

Sub-Questions to Address:
{chr(10).join(f'{i+1}. {q}' for i, q in enumerate(sub_questions))}

Research Context (extracted from papers):
{context if context else 'No extracted chunks available.'}

Known Papers Found:
{chr(10).join(paper_refs) if paper_refs else 'None'}

Identified Gaps (confidence={confidence:.2f}):
{chr(10).join(f'- {g}' for g in gaps) if gaps else '- None identified'}

Identified Contradictions:
{chr(10).join(f'- {c}' for c in contradictions) if contradictions else '- None identified'}

Write a comprehensive research report addressing all sub-questions."""

    try:
        messages = [
            SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
        response = llm.invoke(messages)
        report = response.content.strip()
    except Exception as e:
        print(f"[Synthesizer] Error: {e}")
        report = f"## Executive Summary\n\nError generating report: {e}\n\n## References\n\n" + "\n".join(paper_refs)

    citation_count = sum(1 for p in papers if p.get("title", "").lower()[:30] in report.lower())

    trace_entry = (
        f"Synthesizer: generated report ({len(report)} chars) "
        f"with ~{citation_count} citations, covering {len(sub_questions)} sub-questions"
    )

    return {
        **state,
        "report": report,
        "reasoning_trace": list(state.get("reasoning_trace", [])) + [trace_entry],
    }
