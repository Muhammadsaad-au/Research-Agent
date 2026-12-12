"""
Evaluation benchmark for the Research Analyst Agent (Gemini version).
"""

import os
import time
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

TEST_QUERIES = [
    {
        "query": "What are the latest advances in protein structure prediction using deep learning?",
        "expected_topics": ["alphafold", "protein folding", "neural network", "amino acid",
                            "structure prediction", "rosetta", "transformer", "sequence"],
    },
    {
        "query": "How do large language models handle reasoning and mathematical problem solving?",
        "expected_topics": ["chain of thought", "reasoning", "mathematical", "few-shot",
                            "prompting", "arithmetic", "logical", "benchmark"],
    },
    {
        "query": "What are the most effective techniques for federated learning in privacy-preserving machine learning?",
        "expected_topics": ["federated learning", "privacy", "differential privacy", "communication",
                            "aggregation", "decentralized", "gradient", "heterogeneous"],
    },
    {
        "query": "What is the current state of quantum computing for optimization problems?",
        "expected_topics": ["quantum", "optimization", "qubit", "variational",
                            "annealing", "circuit", "advantage", "algorithm"],
    },
    {
        "query": "How do diffusion models work and what are their applications in image generation?",
        "expected_topics": ["diffusion", "denoising", "stable diffusion", "score matching",
                            "image generation", "noise", "latent", "text-to-image"],
    },
]


def score_report(report: str, expected_topics: List[str]) -> float:
    if not report:
        return 0.0
    report_lower = report.lower()
    found = sum(1 for topic in expected_topics if topic.lower() in report_lower)
    return found / len(expected_topics) if expected_topics else 0.0


def naive_baseline(query: str) -> str:
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.3,
        google_api_key=os.getenv("GEMINI_API_KEY"),
    )
    messages = [
        SystemMessage(content="You are a research analyst. Answer the research question as comprehensively as possible."),
        HumanMessage(content=query),
    ]
    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as e:
        return f"Error: {e}"


def run_benchmark():
    from graph.pipeline import run_pipeline

    print("=" * 70)
    print("RESEARCH AGENT BENCHMARK (Gemini)")
    print("=" * 70)
    print(f"Running {len(TEST_QUERIES)} test queries...\n")

    results = []

    for i, test in enumerate(TEST_QUERIES, 1):
        query = test["query"]
        expected = test["expected_topics"]
        print(f"[{i}/{len(TEST_QUERIES)}] Query: {query[:60]}...")

        pipeline_start = time.time()
        try:
            state = run_pipeline(query)
            pipeline_time = time.time() - pipeline_start
            pipeline_report = state.get("report", "")
            papers_found = len(state.get("papers", []))
            iterations = state.get("search_iterations", 0)
            confidence = state.get("critique", {}).get("confidence_score", 0.0)
            pipeline_score = score_report(pipeline_report, expected)
        except Exception as e:
            print(f"  Pipeline error: {e}")
            pipeline_report, papers_found, iterations, confidence, pipeline_score = "", 0, 0, 0.0, 0.0
            pipeline_time = time.time() - pipeline_start

        baseline_start = time.time()
        try:
            baseline_report = naive_baseline(query)
            baseline_time = time.time() - baseline_start
            baseline_score = score_report(baseline_report, expected)
        except Exception as e:
            print(f"  Baseline error: {e}")
            baseline_report, baseline_score = "", 0.0
            baseline_time = time.time() - baseline_start

        results.append({
            "query": query,
            "pipeline_score": pipeline_score,
            "baseline_score": baseline_score,
            "papers_found": papers_found,
            "iterations": iterations,
            "confidence": confidence,
            "pipeline_time": pipeline_time,
            "baseline_time": baseline_time,
        })

        improvement = pipeline_score - baseline_score
        sign = "+" if improvement >= 0 else ""
        print(f"  Pipeline: {pipeline_score:.1%} | Baseline: {baseline_score:.1%} | Δ: {sign}{improvement:.1%}")
        print(f"  Papers: {papers_found} | Iterations: {iterations} | Confidence: {confidence:.2f}")
        print()

    print("=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    headers = ["Query", "Pipeline", "Baseline", "Papers", "Iter", "Conf"]
    col_widths = [40, 10, 10, 8, 6, 8]
    print("  ".join(h.ljust(w) for h, w in zip(headers, col_widths)))
    print("-" * 70)

    total_pipeline, total_baseline = 0.0, 0.0
    for r in results:
        query_short = r["query"][:38] + ".." if len(r["query"]) > 40 else r["query"]
        print("  ".join([
            query_short.ljust(40),
            f"{r['pipeline_score']:.1%}".ljust(10),
            f"{r['baseline_score']:.1%}".ljust(10),
            str(r["papers_found"]).ljust(8),
            str(r["iterations"]).ljust(6),
            f"{r['confidence']:.2f}".ljust(8),
        ]))
        total_pipeline += r["pipeline_score"]
        total_baseline += r["baseline_score"]

    n = len(results)
    avg_p, avg_b = total_pipeline / n, total_baseline / n
    diff = avg_p - avg_b
    print(f"\nAverage Pipeline: {avg_p:.1%} | Average Baseline: {avg_b:.1%} | Δ: {'+' if diff >= 0 else ''}{diff:.1%}")
    print("=" * 70)
    return results


if __name__ == "__main__":
    run_benchmark()
