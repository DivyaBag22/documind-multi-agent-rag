# 📚 DocuMind — Advanced Multi-Agent Conversational RAG

A production-style **Multi-Agent Retrieval-Augmented Generation (RAG)** system built with **LangGraph**, **Google Gemini**, **Hybrid Search (FAISS + Okapi BM25 + HyDE)**, **Lightweight GraphRAG**, **Atomic Claim Fact-Checking**, and an **Automated A/B RAG Evaluation Benchmark**.

---

## ✨ Key Capabilities

### AI & Retrieval Engine
- **LangGraph Multi-Agent Orchestration:** Intent Router (`QA`, `Compare`, `Summary`, `Chitchat`), Multi-Part Query Decomposer, HyDE Planner, Two-Stage Listwise Reranker, Relevance Grader with automatic retry, and Grounded Generator.
- **Hybrid Search + HyDE (Reciprocal Rank Fusion):** Combines dense semantic search (`FAISS` + `models/gemini-embedding-001`), hypothetical document embeddings (**HyDE**), and sparse keyword matching (**Okapi BM25**).
- **Line-by-Line Atomic Fact-Checker + Auto-Fix:** Decomposes generated answers into individual factual claims, verifies each claim against retrieved context, reports an exact groundedness score, and automatically strips/fixes unsupported claims.
- **Lightweight GraphRAG (Visual Mind Map):** Extracts entity-relationship triples for multi-hop reasoning and renders an interactive force-directed Knowledge Graph.
- **Automated RAG Quality Benchmark (A/B Test):** Generates synthetic ground-truth test questions from uploaded documents and benchmarks **Basic Search (FAISS Only)** vs. **Advanced (Hybrid + Reranker)** on Context Precision, Context Recall, Faithfulness, Answer Relevancy, and Latency.
- **Fast vs. Deep Mode + Answer Styles:** Switch between ~1–2s Fast Mode and full fact-checked Deep Mode, with `Balanced`, `Concise`, `Detailed`, or `Executive` output styles.

### Engineering & UX
- **Multi-Format & Multi-Document Support:** Upload one or more **PDF** (with per-page OCR fallback), **DOCX**, **TXT**, or **Markdown** files for cross-document comparisons with `[Filename • Page X]` citations.
- **Instant SHA-256 Disk Caching:** Reopening previously indexed documents loads FAISS vectors, Knowledge Graph, and document brief instantly from `.documind_cache/`.
- **Live Node Progress & Per-Node Latency Profiler:** Real-time `st.status` updates via `graph.stream()` plus per-node latency timings.
- **Bounded Sliding-Window Memory:** Retains recent turns cleanly across QA, summaries, and follow-ups.
- **Exportable Reports:** Download full Chat Reports and RAG Benchmark Scorecards as Markdown.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    U[User Query + Sliding-Window Memory] --> R[Router Agent]
    R -->|Chitchat| C[Direct Reply]
    R -->|Summary| S[Full-Context Summarizer]
    R -->|QA / Compare| P[Planner: Query Decomposer + HyDE]
    P --> RET[Hybrid Search: FAISS + BM25 + HyDE + GraphRAG]
    RET -->|Fast Mode| GEN[Grounded Generator + Citations]
    RET -->|Deep Mode| RR[Listwise Reranker]
    RR --> GR[Relevance Grader]
    GR -->|Weak match, retry once| P
    GR -->|Relevant| GEN
    GEN -->|Fast Mode| OUT[Final Response]
    GEN -->|Deep Mode| VER[Atomic Claim Fact-Checker + Auto-Fix]
    VER --> OUT
```

---

## 📁 Project Structure

```text
├── app.py                  # Streamlit 3-tab UI (Chat, Mind Map, Quality Benchmark)
├── requirements.txt        # Pinned dependencies
├── .env                    # API keys (ignored by Git)
└── rag/
    ├── llm.py              # Gemini 2.5 Flash LLM client
    ├── embeddings.py       # Gemini Embedding (models/gemini-embedding-001)
    ├── vectorstore.py      # Multi-format loader, per-page OCR, FAISS+BM25+HyDE & disk cache
    ├── agents.py           # LangGraph multi-agent workflow & atomic fact-checker
    ├── graphrag.py         # Knowledge Graph extraction, 1-hop lookup & interactive HTML canvas
    ├── evaluator.py        # Listwise reranker, synthetic eval generator & A/B benchmark
    └── memory.py           # Bounded sliding-window conversation memory
```

---

## 🚀 Quick Start

1. **Create & activate virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure `.env`:**
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```

3. **Run the app:**
   ```powershell
   streamlit run app.py
   ```
