"""
Shared Gemini LLM instance for all agents.
Uses gemini-1.5-flash which is free tier eligible.
"""

import os
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

_llm_structured = None  # temperature=0 for structured outputs
_llm_creative = None    # temperature=0.3 for reports


def get_llm(temperature: float = 0) -> ChatGoogleGenerativeAI:
    """Get a Gemini LLM instance at the given temperature."""
    global _llm_structured, _llm_creative

    if temperature == 0:
        if _llm_structured is None:
            _llm_structured = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                temperature=0,
                google_api_key=os.getenv("GEMINI_API_KEY"),
            )
        return _llm_structured
    else:
        if _llm_creative is None:
            _llm_creative = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                temperature=temperature,
                google_api_key=os.getenv("GEMINI_API_KEY"),
            )
        return _llm_creative
