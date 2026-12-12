"""
Reader Agent: Downloads PDFs, chunks text, generates embeddings, stores in ChromaDB.
"""

import os
import tempfile
import requests
import fitz  # PyMuPDF
from typing import Any, Dict, List
from memory.vector_store import store_chunks, reset_collection


def _download_pdf(url: str, timeout: int = 10) -> bytes | None:
    """Download a PDF from a URL. Returns bytes or None on failure."""
    try:
        response = requests.get(url, timeout=timeout, stream=True)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if "pdf" not in content_type.lower() and not url.lower().endswith(".pdf"):
            # Some servers don't report content-type correctly; try anyway
            pass
        return response.content
    except requests.exceptions.Timeout:
        print(f"[Reader] PDF download timed out: {url}")
        return None
    except Exception as e:
        print(f"[Reader] PDF download failed ({url}): {e}")
        return None


def _parse_pdf_bytes(pdf_bytes: bytes) -> str:
    """Parse PDF bytes and extract text using PyMuPDF."""
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            text_parts = []
            for page in doc:
                text_parts.append(page.get_text())
            return "\n".join(text_parts)
    except Exception as e:
        print(f"[Reader] PDF parse error: {e}")
        return ""


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split text into chunks of approximately `chunk_size` tokens with `overlap` token overlap.
    Uses word-based approximation (1 token ≈ 0.75 words, so chunk_size words ≈ tokens).
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    step = max(1, chunk_size - overlap)
    i = 0
    while i < len(words):
        chunk_words = words[i: i + chunk_size]
        chunks.append(" ".join(chunk_words))
        if i + chunk_size >= len(words):
            break
        i += step

    return chunks


def reader_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Reader agent: processes papers, extracts text, stores chunks in ChromaDB.
    """
    papers = state.get("papers", [])

    # Reset collection for fresh run
    reset_collection("research_papers")

    total_chunks = 0
    papers_processed = 0
    papers_using_abstract = 0

    for paper in papers:
        title = paper.get("title", "Unknown")
        authors = paper.get("authors", [])
        year = paper.get("year", "")
        source = paper.get("source", "")
        pdf_url = paper.get("pdf_url")
        abstract = paper.get("abstract", "")

        text = ""

        # Try to download and parse PDF
        if pdf_url:
            pdf_bytes = _download_pdf(pdf_url, timeout=10)
            if pdf_bytes:
                text = _parse_pdf_bytes(pdf_bytes)

        # Fallback to abstract
        if not text.strip():
            text = abstract
            papers_using_abstract += 1

        if not text.strip():
            print(f"[Reader] No text available for: {title}")
            continue

        # Chunk the text
        chunks = _chunk_text(text, chunk_size=500, overlap=50)

        if not chunks:
            continue

        # Build metadata for each chunk
        authors_str = ", ".join(authors[:5]) if authors else "Unknown"
        metadatas = [
            {
                "paper_title": title[:200],
                "authors": authors_str,
                "year": str(year) if year else "",
                "source": source,
                "chunk_index": idx,
            }
            for idx, _ in enumerate(chunks)
        ]

        # Store in ChromaDB
        try:
            stored = store_chunks(chunks, metadatas, collection_name="research_papers")
            total_chunks += stored
            papers_processed += 1
        except Exception as e:
            print(f"[Reader] Failed to store chunks for '{title}': {e}")

    trace_entry = (
        f"Reader: processed {papers_processed}/{len(papers)} papers, "
        f"stored {total_chunks} chunks "
        f"({papers_using_abstract} used abstract fallback)"
    )

    updated_trace = list(state.get("reasoning_trace", [])) + [trace_entry]

    return {
        **state,
        "chunks_stored": total_chunks > 0,
        "reasoning_trace": updated_trace,
        "_total_chunks": total_chunks,
    }
