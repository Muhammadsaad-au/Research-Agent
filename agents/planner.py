"""
Planner Agent: Decomposes a research query into focused sub-questions.
Uses Google Gemini (free tier).
"""

import json
from typing import Any, Dict
from langchain_core.messages import HumanMessage, SystemMessage
from agents.llm import get_llm

PLANNER_SYSTEM_PROMPT = """You are a research planning expert. Your job is to decompose a research query 
into focused sub-questions that can be independently investigated.

You must respond ONLY with valid JSON in this exact format (no markdown, no extra text):
{
  "sub_questions": ["question 1", "question 2", "question 3"],
  "keywords": ["keyword1", "keyword2", "keyword3", "keyword4"],
  "complexity": "low|medium|high",
  "reasoning": "brief explanation of decomposition strategy"
}

Rules:
- Generate 3-5 focused sub-questions that together cover the research topic comprehensively
- sub_questions should be specific, searchable, and non-overlapping
- keywords should be useful for academic paper search (2-4 word phrases preferred)
- complexity: low = single well-studied topic, medium = multiple interconnected topics, high = cutting-edge/interdisciplinary
"""


def planner_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    query = state["query"]
    llm = get_llm(temperature=0)

    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"Research query: {query}"),
    ]

    try:
        response = llm.invoke(messages)
        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        parsed = json.loads(raw)
        sub_questions = parsed.get("sub_questions", [])
        keywords = parsed.get("keywords", [])
        complexity = parsed.get("complexity", "medium")

    except json.JSONDecodeError as e:
        print(f"[Planner] JSON parse error: {e}. Using fallback.")
        sub_questions = [query]
        keywords = query.split()[:4]
        complexity = "medium"
    except Exception as e:
        print(f"[Planner] Error: {e}")
        sub_questions = [query]
        keywords = query.split()[:4]
        complexity = "medium"

    trace_entry = (
        f"Planner: decomposed into {len(sub_questions)} sub-questions: "
        f"{sub_questions} | keywords={keywords} | complexity={complexity}"
    )

    return {
        **state,
        "sub_questions": sub_questions,
        "reasoning_trace": list(state.get("reasoning_trace", [])) + [trace_entry],
    }
