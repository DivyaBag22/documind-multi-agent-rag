import json
import re
import time
from typing import Callable, Dict, List, Optional

from langchain.schema import Document


def _extract_text(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        return "\n".join(
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in content
        ).strip()
    return str(content).strip()


def _parse_json_obj(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except Exception:
        return {}


def _parse_json_list(raw: str) -> list:
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def rerank_documents(llm, query: str, docs: List[Document], top_k: int = 5) -> List[Document]:
    """
    Two-stage listwise LLM reranker: given candidate chunks, selects the sharpest top_k
    ordered by relevance to `query`.
    """
    if len(docs) <= top_k:
        return docs

    numbered = []
    for idx, doc in enumerate(docs):
        snippet = " ".join(doc.page_content.split())[:350]
        page = doc.metadata.get("page", 0) + 1
        numbered.append(f"[{idx}] (Page {page}): {snippet}")

    prompt = f"""You are a search reranker. Rank the top {top_k} most relevant excerpts for answering the user's question.
Return ONLY a JSON array of the integer indices in order from most relevant to least relevant (length {top_k}).

Question:
{query}

Excerpts:
{chr(10).join(numbered)}

JSON Array of indices:"""

    try:
        raw = _extract_text(llm.invoke(prompt))
        indices = _parse_json_list(raw)
        selected = []
        seen = set()
        for item in indices:
            if isinstance(item, int) and 0 <= item < len(docs) and item not in seen:
                seen.add(item)
                selected.append(docs[item])
            if len(selected) >= top_k:
                break
        if selected:
            # Fill up to top_k if fewer returned
            for idx, doc in enumerate(docs):
                if len(selected) >= top_k:
                    break
                if idx not in seen:
                    selected.append(doc)
            return selected
    except Exception:
        pass

    return docs[:top_k]


def generate_eval_dataset(llm, docs_by_file: Dict[str, str], num_questions: int = 4) -> List[Dict[str, str]]:
    """
    Generates synthetic ground-truth Q&A pairs directly from the uploaded PDF(s)
    for automated RAG evaluation.
    """
    combined = "\n\n".join(docs_by_file.values())
    preview = combined[:22_000]

    prompt = f"""Create {num_questions} specific, factual test questions and their exact ground-truth answers from the document below.
Mix factual lookup, numbers/metrics (if any), and conceptual questions.

Return ONLY a valid JSON array of objects, each with:
- "question": the test question
- "ground_truth": concise, accurate answer strictly from the document

Document:
{preview}

JSON Array:"""

    raw = _extract_text(llm.invoke(prompt))
    items = _parse_json_list(raw)
    cleaned = []
    for item in items:
        if isinstance(item, dict) and item.get("question") and item.get("ground_truth"):
            cleaned.append(
                {
                    "question": str(item["question"]).strip(),
                    "ground_truth": str(item["ground_truth"]).strip(),
                }
            )
    return cleaned[:num_questions]


def _judge_rag_output(llm, question: str, ground_truth: str, context: str, answer: str) -> Dict[str, float]:
    """LLM-as-a-Judge scoring 4 RAGAS-style metrics on a 0-100 scale."""
    prompt = f"""Grade this RAG response strictly on 4 metrics from 0 to 100 (integers):
- "context_precision": How relevant are the retrieved chunks to the question?
- "context_recall": Do the retrieved chunks contain the key facts from the Ground Truth?
- "faithfulness": Are all claims in the Answer strictly supported by the Retrieved Context (no hallucinations)?
- "answer_relevancy": How well does the Answer directly and accurately answer the Question compared to Ground Truth?

Question: {question}
Ground Truth: {ground_truth}

Retrieved Context:
{context}

Generated Answer:
{answer}

Return ONLY valid JSON:
{{"context_precision": 0, "context_recall": 0, "faithfulness": 0, "answer_relevancy": 0}}"""

    parsed = _parse_json_obj(_extract_text(llm.invoke(prompt)))

    def _clamp(val, default=75.0) -> float:
        try:
            return float(max(0, min(100, float(val))))
        except Exception:
            return default

    return {
        "context_precision": _clamp(parsed.get("context_precision")),
        "context_recall": _clamp(parsed.get("context_recall")),
        "faithfulness": _clamp(parsed.get("faithfulness")),
        "answer_relevancy": _clamp(parsed.get("answer_relevancy")),
    }


def _answer_from_docs(llm, question: str, docs: List[Document]) -> str:
    context = "\n\n---\n\n".join(
        f"[Page {d.metadata.get('page', 0) + 1}]\n{d.page_content.strip()}" for d in docs
    )
    prompt = f"""Answer the question strictly using ONLY the context below. Be concise and accurate.

Context:
{context}

Question:
{question}

Answer:"""
    return _extract_text(llm.invoke(prompt))


def run_rag_benchmark(
    llm,
    retriever,
    eval_items: List[Dict[str, str]],
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, object]:
    """
    A/B benchmarks:
      - Baseline: Dense FAISS only (k=5)
      - Advanced: Hybrid (FAISS + BM25 RRF, k=12) + Listwise Reranker (top 5)
    """
    strategies = [
        ("Basic Search (FAISS Only)", "dense", False),
        ("Advanced (Hybrid + Reranker)", "hybrid", True),
    ]

    detailed_rows = []
    summary_by_strategy = {}
    total_steps = max(len(strategies) * len(eval_items), 1)
    step = 0

    for strategy_name, mode, use_rerank in strategies:
        metrics_accum = {
            "context_precision": [],
            "context_recall": [],
            "faithfulness": [],
            "answer_relevancy": [],
            "latency_sec": [],
        }

        for idx, item in enumerate(eval_items, start=1):
            step += 1
            if progress_callback:
                progress_callback(step / total_steps, f"{strategy_name} — Question {idx}/{len(eval_items)}")

            q = item["question"]
            gt = item["ground_truth"]

            t0 = time.perf_counter()
            if use_rerank:
                candidates = retriever.retrieve(q, k=12, mode="hybrid")
                docs = rerank_documents(llm, q, candidates, top_k=5)
            else:
                docs = retriever.retrieve(q, k=5, mode="dense")

            answer = _answer_from_docs(llm, q, docs)
            latency = round(time.perf_counter() - t0, 2)

            context_text = "\n\n".join(d.page_content.strip() for d in docs)
            scores = _judge_rag_output(llm, q, gt, context_text, answer)

            for k_name, v in scores.items():
                metrics_accum[k_name].append(v)
            metrics_accum["latency_sec"].append(latency)

            detailed_rows.append(
                {
                    "Strategy": strategy_name,
                    "Question": q,
                    "Precision (%)": round(scores["context_precision"], 1),
                    "Recall (%)": round(scores["context_recall"], 1),
                    "Faithfulness (%)": round(scores["faithfulness"], 1),
                    "Relevancy (%)": round(scores["answer_relevancy"], 1),
                    "Latency (s)": latency,
                    "Answer": answer,
                }
            )

        summary_by_strategy[strategy_name] = {
            "context_precision": round(sum(metrics_accum["context_precision"]) / max(len(eval_items), 1), 1),
            "context_recall": round(sum(metrics_accum["context_recall"]) / max(len(eval_items), 1), 1),
            "faithfulness": round(sum(metrics_accum["faithfulness"]) / max(len(eval_items), 1), 1),
            "answer_relevancy": round(sum(metrics_accum["answer_relevancy"]) / max(len(eval_items), 1), 1),
            "avg_latency_sec": round(sum(metrics_accum["latency_sec"]) / max(len(eval_items), 1), 2),
        }

    return {
        "summary": summary_by_strategy,
        "details": detailed_rows,
    }
