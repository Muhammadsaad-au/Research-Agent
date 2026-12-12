# 🔬 Autonomous Research Analyst Agent

A multi-agent AI pipeline that takes a natural language research question and autonomously produces a comprehensive, cited academic report — by actually searching real papers, reading them, and synthesizing findings.

---

## What It Does

Instead of asking an AI to answer from memory, this system:

1. **Searches** ArXiv and Semantic Scholar for real academic papers
2. **Downloads and reads** the actual PDFs
3. **Stores** paper content in a vector database for semantic search
4. **Critically evaluates** whether the evidence is strong enough (and re-searches if not)
5. **Writes** a structured research report with proper references

---

## Pipeline Overview

```
User Query
    │
    ▼
┌─────────┐     ┌──────────┐     ┌────────┐     ┌────────┐
│ Planner │────▶│ Searcher │────▶│ Reader │────▶│ Critic │
└─────────┘     └──────────┘     └────────┘     └────────┘
                     ▲                               │
                     │         confidence < 0.6      │
                     └───────────────────────────────┤
                                                     │ confidence ≥ 0.6
                                                     ▼
                                             ┌─────────────┐
                                             │ Synthesizer │
                                             └─────────────┘
                                                     │
                                                     ▼
                                              Final Report
```

| Agent | What It Does |
|-------|-------------|
| **Planner** | Decomposes query into 3–5 focused sub-questions + search keywords |
| **Searcher** | Queries ArXiv + Semantic Scholar, deduplicates results |
| **Reader** | Downloads PDFs, extracts text, chunks and stores in ChromaDB |
| **Critic** | Evaluates coverage, finds gaps & contradictions, scores confidence |
| **Synthesizer** | Generates structured markdown report with citations |

The **Critic → Searcher loop** is the key feature: if the confidence score is below 0.6 and fewer than 2 search iterations have run, the system automatically goes back and searches for more papers before writing anything.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) |
| LLM | Google Gemini 2.0 Flash (free tier) |
| Vector database | [ChromaDB](https://www.trychroma.com/) (persistent, local) |
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` |
| Paper search | `arxiv` library + Semantic Scholar REST API |
| PDF parsing | PyMuPDF (`fitz`) |
| Web UI | [Streamlit](https://streamlit.io/) |

Everything runs locally. No paid APIs required.

---

## Project Structure

```
research-agent/
├── agents/
│   ├── llm.py                  # Shared Gemini LLM instance with retry logic
│   ├── planner.py              # Query decomposition agent
│   ├── searcher.py             # ArXiv + Semantic Scholar search agent
│   ├── reader.py               # PDF download, parsing, chunking, storage
│   ├── critic.py               # Coverage evaluation and gap analysis
│   └── synthesizer.py          # Report generation agent
├── tools/
│   ├── arxiv_tool.py           # ArXiv API wrapper
│   └── semantic_scholar_tool.py # Semantic Scholar API wrapper
├── memory/
│   └── vector_store.py         # ChromaDB client, embedding, querying
├── graph/
│   └── pipeline.py             # LangGraph state + graph wiring
├── eval/
│   └── benchmark.py            # Evaluation vs naive baseline
├── app.py                      # Streamlit web UI
├── .env                        # API keys (you create this)
└── requirements.txt
```

---

## Setup

### 1. Get a Free Gemini API Key

1. Go to [aistudio.google.com](https://aistudio.google.com)
2. Sign in with your Google account
3. Click **Get API Key → Create API key**
4. Copy the key

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

If you get a Keras compatibility error:

```bash
pip install tf-keras
```

### 3. Configure Your API Key

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_actual_key_here
```

> ⚠️ No quotes, no spaces around the `=` sign.

### 4. Run the App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Using the UI

1. Type a research question in the text box at the top
2. Click **Run Research Agent**
3. Watch the **live reasoning trace** on the right as each agent works
4. Read the full report on the left when complete
5. Download the report as a `.md` file

The trace panel shows color-coded badges for each agent (Planner = purple, Searcher = teal, Reader = blue, Critic = red, Synthesizer = green) so you can follow exactly what the system is doing in real time.

---

## Running the Benchmark

```bash
python -m eval.benchmark
```

Runs 5 pre-defined research queries through the full pipeline and compares the output against a naive baseline (just asking Gemini directly). Scores each report by checking what percentage of expected topic keywords appear.

---

## Report Structure

Every generated report contains these sections:

```
## Executive Summary
## Key Findings
   ### [Sub-question 1]
   ### [Sub-question 2]
   ...
## Consensus & Agreements
## Contradictions & Debates
## Research Gaps
## References
```

---

## Rate Limits & Tips

The free Gemini API tier has limits:

- **15 requests per minute**
- **Daily request quota** (resets at midnight Pacific time)

A full pipeline run makes ~3–4 LLM calls. The `invoke_with_retry()` function in `agents/llm.py` automatically waits and retries on rate limit errors (429).

If you hit the daily limit, try switching to `gemini-2.0-flash-lite` in `agents/llm.py` — it has a higher free quota:

```python
model="gemini-2.0-flash-lite"
```

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GEMINI_API_KEY` | Yes | Your Google Gemini API key from aistudio.google.com |

---

## Known Issues

| Issue | Fix |
|-------|-----|
| `ValueError: Keras 3 not supported` | Run `pip install tf-keras` |
| `429 RESOURCE_EXHAUSTED` | Hit rate limit — wait 60s or until next day |
| `404 model not found` | Make sure model is `gemini-2.0-flash` in `agents/llm.py` |
| PDF download fails | Normal — system falls back to abstract automatically |
| `GEMINI_API_KEY not found` | Check `.env` has no quotes or spaces around the value |
