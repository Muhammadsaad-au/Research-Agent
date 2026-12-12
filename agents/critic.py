"""
Critic Agent: Analyzes retrieved chunks for gaps, contradictions, and confidence.
Uses Google Gemini (free tier).
"""

import json
from typing import Any, Dict
from langchain_core.messages import HumanMessage, SystemMessage
from agents.llm import get_llm
from memory.vector_store import query_collection

CRITIC_SYSTEM_PROMPT = """You are a critical research analyst. You will be given a set of research excerpts 
retrieved from academic papers and a list of research sub-questions. 

Your task is to critically evaluate:
1. Are there gaps? (topics from sub-questions not covered by the papers)
2. Are there contradictions? (conflicting claims between different papers)
3. Is the evidence strong enough to write a comprehensive report?

You must respond ONLY with valid JSON in this exact format (no markdown, no extra text):
{
  "gaps": ["gap 1", "gap 2"],
  "contradictions": ["contradiction description 1"],
  "needs_more_search": true|false,
  "confidence_score": 0.0,
  "reasoning": "brief explanation"
}

Rules:
- gaps: list specific topics from sub-questions NOT adequately covered
- contradictions: list specific conflicting claims found between papers
- needs_more_search: true if confidence_score < 0.6
- confidence_score: 0.0 = no useful info, 1.0 = comprehensive coverage
"""


def critic_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    sub_questions = state.get("sub_questions", [])
    llm = get_llm(temperature=0)

    all_chunks_text = []
    for question in sub_questions:
        results = query_collection(question, n_results=10, collection_name="research_papers")
        for r in results:
            doc = r["document"]
            meta = r["metadata"]
            label = f"[{meta.get('paper_title', 'Unknown')}, {meta.get('year', '')}]"
            all_chunks_text.append(f"{label}\n{doc}")

    seen = set()
    unique_chunks = []
    for chunk in all_chunks_text:
        key = chunk[:80]
        if key not in seen:
            seen.add(key)
            unique_chunks.append(chunk)

    context = "\n\n---\n\n".join(unique_chunks)
    if len(context) > 20000:
        context = context[:20000] + "\n\n[... truncated ...]"

    prompt = f"""Research Sub-Questions:
{chr(10).join(f'- {q}' for q in sub_questions)}

Retrieved Research Excerpts:
{context if context else 'No chunks found in the vector store.'}

Critically evaluate the coverage and quality of this research material."""

    try:
        messages = [
            SystemMessage(content=CRITIC_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
        response = llm.invoke(messages)
        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        parsed = json.loads(raw)
        critique = {
            "gaps": parsed.get("gaps", []),
            "contradictions": parsed.get("contradictions", []),
            "needs_more_search": parsed.get("needs_more_search", False),
            "confidence_score": float(parsed.get("confidence_score", 0.5)),
        }

    except Exception as e:
        print(f"[Critic] Error: {e}")
        critique = {
            "gaps": ["Could not parse critique"],
            "contradictions": [],
            "needs_more_search": False,
            "confidence_score": 0.5,
        }

    trace_entry = (
        f"Critic: confidence={critique['confidence_score']:.2f}, "
        f"gaps={critique['gaps']}, needs_more_search={critique['needs_more_search']}"
    )

    return {
        **state,
        "critique": critique,
        "reasoning_trace": list(state.get("reasoning_trace", [])) + [trace_entry],
    }
