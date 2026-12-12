"""
ChromaDB vector store with sentence-transformers embeddings.
"""

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import uuid

# Load model once at module level
_embedding_model = None

def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


# Initialize ChromaDB persistent client
_chroma_client = None

def get_chroma_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path="./chroma_db")
    return _chroma_client


def get_or_create_collection(collection_name: str = "research_papers") -> chromadb.Collection:
    """Get or create a ChromaDB collection."""
    client = get_chroma_client()
    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        collection = client.create_collection(name=collection_name)
    return collection


def reset_collection(collection_name: str = "research_papers") -> chromadb.Collection:
    """Delete and recreate the collection for a fresh research run."""
    client = get_chroma_client()
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass
    return client.create_collection(name=collection_name)


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for a list of texts."""
    model = get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()


def store_chunks(
    chunks: List[str],
    metadatas: List[Dict[str, Any]],
    collection_name: str = "research_papers",
) -> int:
    """
    Store text chunks and their metadata into ChromaDB.
    Returns number of chunks stored.
    """
    if not chunks:
        return 0

    collection = get_or_create_collection(collection_name)
    embeddings = embed_texts(chunks)
    ids = [str(uuid.uuid4()) for _ in chunks]

    # Sanitize metadata: ChromaDB only supports str, int, float, bool values
    sanitized_metadatas = []
    for meta in metadatas:
        sanitized = {}
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                sanitized[k] = v
            else:
                sanitized[k] = str(v)
        sanitized_metadatas.append(sanitized)

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        metadatas=sanitized_metadatas,
        ids=ids,
    )
    return len(chunks)


def query_collection(
    query: str,
    n_results: int = 10,
    collection_name: str = "research_papers",
) -> List[Dict[str, Any]]:
    """
    Query ChromaDB collection with a text query.
    Returns list of {document, metadata, distance} dicts.
    """
    collection = get_or_create_collection(collection_name)

    # Check if collection has any data
    try:
        count = collection.count()
        if count == 0:
            return []
    except Exception:
        return []

    query_embedding = embed_texts([query])[0]
    n_results = min(n_results, collection.count())

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    output = []
    if results["documents"] and results["documents"][0]:
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({"document": doc, "metadata": meta, "distance": dist})
    return output


def query_multi(
    queries: List[str],
    n_results_per_query: int = 10,
    collection_name: str = "research_papers",
) -> List[Dict[str, Any]]:
    """
    Query ChromaDB with multiple queries, deduplicate by document content.
    Returns combined unique results.
    """
    seen_docs = set()
    all_results = []

    for query in queries:
        results = query_collection(query, n_results=n_results_per_query, collection_name=collection_name)
        for r in results:
            doc_key = r["document"][:100]  # Use first 100 chars as dedup key
            if doc_key not in seen_docs:
                seen_docs.add(doc_key)
                all_results.append(r)

    return all_results
