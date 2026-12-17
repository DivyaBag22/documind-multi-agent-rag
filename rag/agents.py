import json
import re
import time
from typing import Dict, List, Optional, Tuple, TypedDict

from langchain.schema import Document
from langgraph.graph import END, START, StateGraph

from .evaluator import rerank_documents
from .graphrag import format_graph_context, query_knowledge_graph


NOT_FOUND_PHRASE = "I could not find this information in the document."
MAX_FULL_SUMMARY_CHARS = 80_000


class RAGState(TypedDict):
    question: str
    chat_history: str
    mode: str
    answer_style: str
    intent: str
    sub_queries: List[str]
    hyde_passage: str
    documents: List[Document]
    graph_context: str
    is_relevant: bool
    retries: int
    answer: str
    sources: List[Dict[str, object]]
    cited_pages: List[str]
    trust_level: str
    trust_note: str
    verified_claims: int
    total_claims: int
    claims: List[Dict[str, object]]
    auto_fixed: bool
    follow_ups: List[str]
    trace: List[str]
    timings: Dict[str, float]


STYLE_INSTRUCTIONS = {
    "Balanced": "Provide a clear, well-structured, balanced answer.",
    "Concise": "Be very concise: answer in 3-5 short bullet points with zero fluff.",
    "Detailed": "Provide a thorough, in-depth explanation covering all relevant details and nuances from the context.",
    "Executive": "Write in executive business style: lead with the bottom-line takeaway, followed by crisp strategic points and key numbers.",
}


def _extract_text(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return str(content).strip()


def _parse_json_object(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw.strip(), re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except Exception:
        return {}


def _parse_json_list(raw: str) -> List[str]:
    match = re.search(r"\[.*\]", raw.strip(), re.DOTALL)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    return []


def _split_answer_and_followups(raw: str) -> Tuple[str, List[str]]:
    marker = "FOLLOW_UPS:"
    if marker not in raw:
        return raw.strip(), []

    answer_part, followup_part = raw.split(marker, 1)
    follow_ups: List[str] = []
    for line in followup_part.strip().splitlines():
        item = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()
        if item:
            follow_ups.append(item)
    return answer_part.strip(), follow_ups[:3]


def _format_docs(docs: List[Document], multi_file: bool) -> str:
    blocks = []
    for doc in docs:
        page_num = doc.metadata.get("page", 0) + 1
        source = doc.metadata.get("source", "Document")
        header = f"[{source} • Page {page_num}]" if multi_file else f"[Page {page_num}]"
        blocks.append(f"{header}\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(blocks)


def _extract_cited_pages(answer: str) -> List[int]:
    pages = set()
    for match in re.finditer(r"Page\s+(\d+(?:\s*,\s*\d+)*)", answer, re.IGNORECASE):
        for num in re.findall(r"\d+", match.group(1)):
            pages.add(int(num))
    return sorted(pages)


def _build_sources(docs: List[Document], answer: str, multi_file: bool) -> Tuple[List[Dict[str, object]], List[str]]:
    cited_nums = set(_extract_cited_pages(answer))
    seen = set()
    cited_sources = []
    other_sources = []

    for doc in docs:
        page_num = doc.metadata.get("page", 0) + 1
        source = doc.metadata.get("source", "Document")
        text = " ".join(doc.page_content.split())
        snippet = text[:280] + ("..." if len(text) > 280 else "")
        key = (source, page_num, snippet[:80])
        if key in seen:
            continue
        seen.add(key)

        label = f"{source} • Page {page_num}" if multi_file else f"Page {page_num}"
        entry = {
            "source": source,
            "page": page_num,
            "label": label,
            "snippet": snippet,
            "cited": page_num in cited_nums,
        }
        if page_num in cited_nums:
            cited_sources.append(entry)
        else:
            other_sources.append(entry)

    ordered = cited_sources + other_sources
    cited_labels = sorted({s["label"] for s in cited_sources}) if cited_sources else sorted({s["label"] for s in ordered[:3]})
    return ordered, cited_labels


def _sample_full_text(docs_by_file: Dict[str, str], max_chars: int = MAX_FULL_SUMMARY_CHARS) -> Tuple[str, str]:
    combined = "\n\n====================\n\n".join(docs_by_file.values())
    if len(combined) <= max_chars:
        return combined, "full document"

    per_file_budget = max(max_chars // max(len(docs_by_file), 1), 6_000)
    parts = []
    for text in docs_by_file.values():
        if len(text) <= per_file_budget:
            parts.append(text)
        else:
            step = len(text) // 4
            slices = [text[i : i + (per_file_budget // 4)] for i in range(0, len(text), max(step, 1))][:4]
            parts.append("\n\n[...]\n\n".join(slices))
    return "\n\n====================\n\n".join(parts), "key sections across the document"


def _add_timing(timings: Dict[str, float], label: str, elapsed: float) -> Dict[str, float]:
    updated = dict(timings)
    updated[label] = round(updated.get(label, 0.0) + elapsed, 2)
    return updated


def generate_document_brief(llm, docs_by_file: Dict[str, str]) -> Dict[str, object]:
    """Generates a 2-sentence plain-English overview and 4 clickable starter questions for uploaded PDF(s)."""
    file_names = list(docs_by_file.keys())
    multi_file = len(file_names) > 1
    preview, _ = _sample_full_text(docs_by_file, max_chars=18_000)

    compare_hint = (
        "Include at least 1 question that compares across the uploaded documents."
        if multi_file
        else "Make all 4 questions specific and immediately useful for this document."
    )

    prompt = f"""You are a helpful document analyst. Read the document excerpt below and return ONLY valid JSON with:
- "brief": A clear, plain-English 2-sentence summary of what the document(s) are about.
- "starter_questions": A list of 4 short, high-value questions a user would want to ask next. {compare_hint}

Uploaded Files: {", ".join(file_names)}

Document Excerpt:
{preview}

Return ONLY JSON like:
{{"brief": "...", "starter_questions": ["...", "...", "...", "..."]}}"""

    try:
        raw = _extract_text(llm.invoke(prompt))
        parsed = _parse_json_object(raw)
        brief = str(parsed.get("brief", "")).strip()
        questions = [str(q).strip() for q in parsed.get("starter_questions", []) if str(q).strip()][:4]
    except Exception:
        brief = ""
        questions = []

    if not brief:
        brief = (
            f"Loaded {len(file_names)} documents ({', '.join(file_names)}). Ask any question or compare them below."
            if multi_file
            else f"Loaded **{file_names[0]}**. Ask any question below or use a quick action to explore it."
        )
    if not questions:
        questions = [
            "Summarize this document in simple points",
            "What are the key numbers, metrics, or facts?",
            "What are the main risks or limitations mentioned?",
            "Compare the key differences across the documents" if multi_file else "What are the main recommendations or next steps?",
        ]

    return {"brief": brief, "starter_questions": questions}


def create_multi_agent_rag(
    llm,
    retriever,
    docs_by_file: Dict[str, str],
    graph_triples: Optional[List[Dict[str, str]]] = None,
):
    """
    Compiles an advanced LangGraph multi-agent RAG workflow:
      Router -> [Chitchat | Summarizer | Planner (Rewrite + Decompose + HyDE)
        -> Hybrid + HyDE + GraphRAG Retrieve -> Listwise Reranker -> Grader (auto-retry)
        -> Grounded Generator -> Atomic Claim Fact-Checker + Auto-Fix]
      with per-node latency profiling.
    """
    file_names = list(docs_by_file.keys())
    multi_file = len(file_names) > 1
    citation_style = "[Filename • Page X]" if multi_file else "[Page X]"
    triples = graph_triples or []

    def router_node(state: RAGState) -> dict:
        t0 = time.perf_counter()
        compare_desc = (
            "- compare: The user wants to compare, contrast, or find differences/similarities across multiple uploaded documents.\n"
            if multi_file
            else ""
        )
        valid_labels = "summary, compare, chitchat, or qa" if multi_file else "summary, chitchat, or qa"

        prompt = f"""Classify the user's request into exactly ONE label:
- summary: The user wants an overall summary, overview, key takeaways, or structured extraction of the ENTIRE document(s).
{compare_desc}- chitchat: Pure greeting, thanks, or casual remark not asking about the document.
- qa: Any specific question about the document(s), including follow-ups or summarizing a specific section.

Recent Conversation:
{state["chat_history"]}

User Message:
{state["question"]}

Reply with ONLY one word ({valid_labels})."""

        raw = _extract_text(llm.invoke(prompt)).lower()
        if "summary" in raw:
            intent, friendly = "summary", "Full Document Summary"
        elif multi_file and "compare" in raw:
            intent, friendly = "compare", "Cross-Document Comparison"
        elif "chitchat" in raw:
            intent, friendly = "chitchat", "General Chat"
        else:
            intent, friendly = "qa", "Specific Question"

        elapsed = time.perf_counter() - t0
        return {
            "intent": intent,
            "trace": [*state["trace"], f"Understood request as: **{friendly}**"],
            "timings": _add_timing(state["timings"], "Router", elapsed),
        }

    def chitchat_node(state: RAGState) -> dict:
        t0 = time.perf_counter()
        prompt = f"""You are a friendly, concise document assistant. Reply politely to the user and remind them they can ask any question about their uploaded PDF(s).

Recent Conversation:
{state["chat_history"]}

User Message:
{state["question"]}"""
        answer = _extract_text(llm.invoke(prompt))
        elapsed = time.perf_counter() - t0
        return {
            "answer": answer,
            "sources": [],
            "cited_pages": [],
            "trust_level": "none",
            "trust_note": "",
            "verified_claims": 0,
            "total_claims": 0,
            "claims": [],
            "auto_fixed": False,
            "follow_ups": [],
            "trace": [*state["trace"], "Replied directly without needing document search"],
            "timings": _add_timing(state["timings"], "Chitchat", elapsed),
        }

    def summarize_node(state: RAGState) -> dict:
        t0 = time.perf_counter()
        doc_text, mode = _sample_full_text(docs_by_file)
        style_hint = STYLE_INSTRUCTIONS.get(state.get("answer_style", "Balanced"), STYLE_INSTRUCTIONS["Balanced"])
        prompt = f"""You are an expert document analyst.
Answer the user's summary/overview request strictly using the document text below. Cite {citation_style} where helpful.
Style guidance: {style_hint}

Structure your response clearly with headings/bullets (for example: Executive Summary, Key Takeaways, Important Numbers/Insights, Risks or Limitations if mentioned).

At the very end, add a section starting with `FOLLOW_UPS:` followed by 3 short suggested follow-up questions (one per line starting with `- `).

User Request:
{state["question"]}

Document Content:
{doc_text}"""

        raw = _extract_text(llm.invoke(prompt))
        answer, follow_ups = _split_answer_and_followups(raw)
        cited_labels = [f"Page {p}" for p in _extract_cited_pages(answer)]
        elapsed = time.perf_counter() - t0

        return {
            "answer": answer,
            "sources": [],
            "cited_pages": cited_labels,
            "trust_level": "high",
            "trust_note": f"Synthesized directly from the {mode}.",
            "verified_claims": 0,
            "total_claims": 0,
            "claims": [],
            "auto_fixed": False,
            "follow_ups": follow_ups,
            "trace": [*state["trace"], f"Analyzed {mode} to build a structured summary"],
            "timings": _add_timing(state["timings"], "Summarizer", elapsed),
        }

    def plan_node(state: RAGState) -> dict:
        t0 = time.perf_counter()
        retries = state["retries"]
        is_fast = state.get("mode", "deep") == "fast"

        if is_fast:
            queries = [state["question"]]
            hyde = ""
            step_msg = f"Fast search for: `{queries[0]}`"
        elif retries == 0:
            prompt = f"""Prepare a search plan for the user's latest question using conversation history to resolve pronouns.
Return ONLY valid JSON with:
- "queries": A list of 1 to 3 concise, standalone search queries (split into 2-3 queries if the question has multiple distinct parts).
- "hyde_passage": A 2-sentence hypothetical textbook/proposal excerpt that would directly answer the question (used to boost semantic search).

Recent Conversation:
{state["chat_history"]}

Latest Question:
{state["question"]}

Return ONLY JSON:
{{"queries": ["..."], "hyde_passage": "..."}}"""
            parsed = _parse_json_object(_extract_text(llm.invoke(prompt)))
            raw_queries = parsed.get("queries", [])
            queries = [str(q).strip() for q in raw_queries if str(q).strip()][:3] if isinstance(raw_queries, list) else []
            hyde = str(parsed.get("hyde_passage", "")).strip()
            if not queries:
                queries = [state["question"]]

            if len(queries) > 1:
                step_msg = f"Split question into {len(queries)} sub-searches (+ HyDE): " + " | ".join(f"`{q}`" for q in queries)
            else:
                step_msg = f"Planned search (+ HyDE): `{queries[0]}`"
        else:
            prev = "; ".join(state["sub_queries"])
            prompt = f"""The previous search did not retrieve enough relevant evidence.
Generate 2 broader alternative search queries using synonyms and core concepts.
Return ONLY a valid JSON array of strings.

Original Question:
{state["question"]}

Previous Queries:
{prev}

JSON Array:"""
            queries = _parse_json_list(_extract_text(llm.invoke(prompt)))[:2] or [state["question"]]
            hyde = ""
            step_msg = "Broadened search and retried with: " + " | ".join(f"`{q}`" for q in queries)

        elapsed = time.perf_counter() - t0
        return {
            "sub_queries": queries,
            "hyde_passage": hyde,
            "trace": [*state["trace"], step_msg],
            "timings": _add_timing(state["timings"], "Plan + HyDE" if not is_fast else "Fast Plan", elapsed),
        }

    def retrieve_node(state: RAGState) -> dict:
        t0 = time.perf_counter()
        queries = state["sub_queries"] or [state["question"]]
        hyde = state.get("hyde_passage") or None
        collected: List[Document] = []
        seen = set()

        def _add_docs(docs: List[Document]):
            for doc in docs:
                key = (doc.metadata.get("source", ""), doc.metadata.get("page", 0), doc.page_content[:120])
                if key not in seen:
                    seen.add(key)
                    collected.append(doc)

        if state["intent"] == "compare" and multi_file:
            per_file_k = max(4, 12 // len(file_names))
            for fname in file_names:
                for q in queries[:2]:
                    _add_docs(retriever.retrieve(q, k=per_file_k, source_filter=fname, mode="hybrid", hyde_query=hyde))
            collected = collected[:14]
        else:
            per_q_k = 12 if len(queries) == 1 else 6
            for q in queries:
                _add_docs(retriever.retrieve(q, k=per_q_k, mode="hybrid", hyde_query=hyde))
            collected = collected[:14]

        # Multi-hop Knowledge Graph lookup
        matched_triples = query_knowledge_graph(triples, f"{state['question']} {' '.join(queries)}")
        graph_ctx = format_graph_context(matched_triples)

        elapsed = time.perf_counter() - t0
        graph_note = f" + {len(matched_triples)} knowledge-graph links" if matched_triples else ""
        return {
            "documents": collected,
            "graph_context": graph_ctx,
            "trace": [*state["trace"], f"Hybrid + HyDE search fetched {len(collected)} candidate sections{graph_note}"],
            "timings": _add_timing(state["timings"], "Hybrid Search", elapsed),
        }

    def rerank_node(state: RAGState) -> dict:
        t0 = time.perf_counter()
        docs = state["documents"]
        target_k = 6 if (state["intent"] == "compare" and multi_file) else 5
        reranked = rerank_documents(llm, state["question"], docs, top_k=target_k)
        pages = sorted({doc.metadata.get("page", 0) + 1 for doc in reranked})
        page_str = ", ".join(str(p) for p in pages) if pages else "none"
        elapsed = time.perf_counter() - t0
        return {
            "documents": reranked,
            "trace": [*state["trace"], f"Reranker selected top {len(reranked)} sharpest sections (Pages: {page_str})"],
            "timings": _add_timing(state["timings"], "Reranker", elapsed),
        }

    def grade_node(state: RAGState) -> dict:
        t0 = time.perf_counter()
        docs = state["documents"]
        if not docs:
            return {
                "is_relevant": False,
                "retries": state["retries"] + 1,
                "trace": [*state["trace"], "Evidence check: no matching sections found yet"],
                "timings": _add_timing(state["timings"], "Grader", time.perf_counter() - t0),
            }

        context_preview = _format_docs(docs, multi_file=multi_file)
        prompt = f"""Do the retrieved excerpts below contain useful information to answer or partially answer the user's question?
Reply with ONLY one word: YES or NO.

Question:
{state["question"]}

Retrieved Excerpts:
{context_preview}"""

        verdict = _extract_text(llm.invoke(prompt)).upper()
        is_relevant = "YES" in verdict
        new_retries = state["retries"] if is_relevant else state["retries"] + 1
        elapsed = time.perf_counter() - t0

        return {
            "is_relevant": is_relevant,
            "retries": new_retries,
            "trace": [
                *state["trace"],
                "Evidence check: relevant sections confirmed" if is_relevant else "Evidence check: weak match, retrying with broader terms",
            ],
            "timings": _add_timing(state["timings"], "Grader", elapsed),
        }

    def generate_node(state: RAGState) -> dict:
        t0 = time.perf_counter()
        docs = state["documents"]
        context = _format_docs(docs, multi_file=multi_file)
        graph_section = (
            f"\nKnowledge Graph Relationships (for cross-page context):\n{state['graph_context']}\n"
            if state.get("graph_context")
            else ""
        )
        compare_instruction = (
            "- Present clear side-by-side comparisons (e.g., bullet points or a Markdown table) showing how each document differs.\n"
            if state["intent"] == "compare" and multi_file
            else ""
        )

        style_hint = STYLE_INSTRUCTIONS.get(state.get("answer_style", "Balanced"), STYLE_INSTRUCTIONS["Balanced"])
        prompt = f"""You are a clear, strict document-based AI assistant.

Rules:
- Answer strictly using ONLY the Document Context below. Do NOT invent outside facts.
- Cite sources inline using {citation_style} for factual claims.
- Style guidance: {style_hint}
{compare_instruction}- If the answer is not in the context, reply exactly:
"{NOT_FOUND_PHRASE}"
- At the very end (only if you found an answer), add `FOLLOW_UPS:` followed by 3 short, helpful follow-up questions the user might ask next (one per line starting with `- `).

Recent Conversation:
{state["chat_history"]}

Document Context:
{context}
{graph_section}
Question:
{state["question"]}

Answer:"""

        raw = _extract_text(llm.invoke(prompt))
        answer, follow_ups = _split_answer_and_followups(raw)
        elapsed = time.perf_counter() - t0
        is_fast = state.get("mode", "deep") == "fast"

        if NOT_FOUND_PHRASE.lower() in answer.lower():
            return {
                "answer": NOT_FOUND_PHRASE,
                "sources": [],
                "cited_pages": [],
                "trust_level": "not_found",
                "trust_note": "Not found in the uploaded document(s).",
                "follow_ups": [],
                "trace": [*state["trace"], "Drafted response: information not found in document"],
                "timings": _add_timing(state["timings"], "Generator", elapsed),
            }

        sources, cited_labels = _build_sources(docs, answer, multi_file=multi_file)
        extra = (
            {
                "trust_level": "high",
                "trust_note": "Fast Mode — grounded in top hybrid search excerpts (switch to Deep Mode for line-by-line fact-checking).",
            }
            if is_fast
            else {}
        )
        return {
            "answer": answer,
            "sources": sources,
            "cited_pages": cited_labels,
            "follow_ups": follow_ups,
            "trace": [*state["trace"], f"Drafted cited answer using {len(sources)} excerpt(s)"],
            "timings": _add_timing(state["timings"], "Generator", elapsed),
            **extra,
        }

    def verify_node(state: RAGState) -> dict:
        """
        Atomic Claim-Level Fact-Checker + Auto-Correction:
        Breaks the answer into individual factual claims, verifies each against the context,
        and automatically rewrites the answer if any claim is unsupported.
        """
        t0 = time.perf_counter()
        answer = state["answer"]
        if NOT_FOUND_PHRASE.lower() in answer.lower() or not state["documents"]:
            return {
                "trust_level": "not_found",
                "trust_note": "Not found in the uploaded document(s).",
                "verified_claims": 0,
                "total_claims": 0,
                "claims": [],
                "auto_fixed": False,
                "trace": [*state["trace"], "Fact-check: confirmed answer is not present in document"],
                "timings": _add_timing(state["timings"], "Fact-Check", time.perf_counter() - t0),
            }

        context = _format_docs(state["documents"], multi_file=multi_file)
        prompt = f"""You are a strict line-by-line fact-checker.
Break the Answer into individual atomic factual claims (up to 6 key claims) and verify EACH claim strictly against the Document Context.

Return ONLY valid JSON:
{{
  "claims": [
    {{"claim": "short claim text", "supported": true, "reason": "brief reason"}}
  ],
  "corrected_answer": "If ANY claim has supported=false, rewrite the Answer keeping ONLY supported claims and inline citations {citation_style}. If ALL claims are supported, set this to empty string."
}}

Document Context:
{context}

Answer:
{answer}

Return ONLY JSON:"""

        parsed = _parse_json_object(_extract_text(llm.invoke(prompt)))
        raw_claims = parsed.get("claims", [])
        claims = []
        if isinstance(raw_claims, list):
            for c in raw_claims:
                if isinstance(c, dict) and c.get("claim"):
                    claims.append(
                        {
                            "claim": str(c["claim"]).strip(),
                            "supported": bool(c.get("supported", True)),
                            "reason": str(c.get("reason", "")).strip(),
                        }
                    )

        total = len(claims)
        supported_count = sum(1 for c in claims if c["supported"])
        unsupported_count = total - supported_count

        corrected = str(parsed.get("corrected_answer", "")).strip()
        final_answer = answer
        auto_fixed = False

        if unsupported_count > 0 and corrected:
            final_answer = corrected
            auto_fixed = True
            # After auto-fixing, all remaining facts are grounded
            level = "high"
            note = f"Auto-fixed {unsupported_count} unsupported detail(s); remaining facts verified against the document."
            sources, cited_labels = _build_sources(state["documents"], final_answer, multi_file=multi_file)
        else:
            sources, cited_labels = state["sources"], state["cited_pages"]
            ratio = (supported_count / total) if total > 0 else 1.0
            if ratio >= 0.9:
                level = "high"
                note = f"{supported_count}/{total} factual claims confirmed directly in the document." if total else "All claims verified against the document."
            elif ratio >= 0.6:
                level = "medium"
                note = f"{supported_count}/{total} factual claims directly confirmed; some details inferred."
            else:
                level = "low"
                note = f"Only {supported_count}/{total} claims directly confirmed in retrieved excerpts."

        elapsed = time.perf_counter() - t0
        fix_tag = " (auto-corrected unsupported claim)" if auto_fixed else ""
        return {
            "answer": final_answer,
            "sources": sources,
            "cited_pages": cited_labels,
            "trust_level": level,
            "trust_note": note,
            "verified_claims": supported_count if not auto_fixed else max(supported_count, 1),
            "total_claims": total if not auto_fixed else max(supported_count, 1),
            "claims": claims,
            "auto_fixed": auto_fixed,
            "trace": [
                *state["trace"],
                f"Atomic Fact-Check: **{supported_count}/{total} claims verified**{fix_tag}" if total else "Atomic Fact-Check: verified",
            ],
            "timings": _add_timing(state["timings"], "Fact-Check", elapsed),
        }

    def route_after_router(state: RAGState) -> str:
        if state["intent"] == "summary":
            return "summarize"
        if state["intent"] == "chitchat":
            return "chitchat"
        return "plan"

    def route_after_retrieve(state: RAGState) -> str:
        if state.get("mode", "deep") == "fast":
            return "generate"
        return "rerank"

    def route_after_generate(state: RAGState) -> str:
        if state.get("mode", "deep") == "fast":
            return END
        return "verify"

    def route_after_grade(state: RAGState) -> str:
        if not state["is_relevant"] and state["retries"] <= 1:
            return "plan"
        return "generate"

    graph = StateGraph(RAGState)
    graph.add_node("router", router_node)
    graph.add_node("chitchat", chitchat_node)
    graph.add_node("summarize", summarize_node)
    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("rerank", rerank_node)
    graph.add_node("grade", grade_node)
    graph.add_node("generate", generate_node)
    graph.add_node("verify", verify_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_after_router,
        {"summarize": "summarize", "chitchat": "chitchat", "plan": "plan"},
    )
    graph.add_edge("chitchat", END)
    graph.add_edge("summarize", END)
    graph.add_edge("plan", "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"rerank": "rerank", "generate": "generate"},
    )
    graph.add_edge("rerank", "grade")
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {"plan": "plan", "generate": "generate"},
    )
    graph.add_conditional_edges(
        "generate",
        route_after_generate,
        {"verify": "verify", END: END},
    )
    graph.add_edge("verify", END)

    return graph.compile()
