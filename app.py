import html
import re

import streamlit as st
import streamlit.components.v1 as components

from rag.agents import create_multi_agent_rag, generate_document_brief
from rag.embeddings import get_embeddings
from rag.evaluator import generate_eval_dataset, run_rag_benchmark
from rag.graphrag import extract_knowledge_graph, render_graph_html
from rag.llm import get_llm
from rag.memory import get_memory
from rag.vectorstore import (
    create_vectorstore,
    load_metadata_cache,
    save_metadata_cache,
)


# --------------------------------------------------
# Page Config & Custom Polish CSS
# --------------------------------------------------
st.set_page_config(
    page_title="DocuMind — AI Document Assistant",
    page_icon="📚",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; }
    .stButton > button { border-radius: 999px; font-weight: 500; transition: all 0.15s ease; }
    mark.doc-hit { background-color: rgba(56, 189, 248, 0.28); color: inherit; padding: 1px 4px; border-radius: 4px; }
    .trust-pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.85rem; font-weight: 600; margin-right: 6px; }
    .trust-high { background: rgba(34, 197, 94, 0.16); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.35); }
    .trust-med { background: rgba(250, 204, 21, 0.16); color: #facc15; border: 1px solid rgba(250, 204, 21, 0.35); }
    .trust-low { background: rgba(248, 113, 113, 0.16); color: #f87171; border: 1px solid rgba(248, 113, 113, 0.35); }
    .trust-none { background: rgba(148, 163, 184, 0.16); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.3); }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📚 DocuMind — AI Document Assistant")
st.caption("Upload PDF, DOCX, TXT, or Markdown files for fact-checked answers, interactive mind maps, and live RAG benchmarks.")


# --------------------------------------------------
# Cached Models
# --------------------------------------------------
@st.cache_resource
def load_llm():
    return get_llm()


@st.cache_resource
def load_embeddings():
    return get_embeddings()


# --------------------------------------------------
# Session State
# --------------------------------------------------
defaults = {
    "chat_history": [],
    "rag_graph": None,
    "retriever": None,
    "docs_by_file": {},
    "graph_triples": [],
    "eval_results": None,
    "memory": get_memory(max_turns=6),
    "loaded_files": [],
    "chunk_count": 0,
    "loaded_from_cache": False,
    "doc_brief": None,
    "pending_prompt": None,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


NODE_STATUS_LABELS = {
    "router": "🧭 Understanding your question...",
    "chitchat": "💬 Drafting friendly reply...",
    "summarize": "📝 Reading document to build summary...",
    "plan": "🧩 Planning sub-queries & HyDE search...",
    "retrieve": "🔎 Searching document sections & Knowledge Graph...",
    "rerank": "🎯 Reranking top candidate sections...",
    "grade": "📋 Checking evidence relevance...",
    "generate": "✍️ Writing cited answer...",
    "verify": "🛡️ Running line-by-line fact-check...",
}


def _highlight_keywords(snippet: str, query: str) -> str:
    safe = html.escape(snippet)
    words = [w for w in re.findall(r"\b\w{4,}\b", query or "")][:6]
    if not words:
        return safe
    pattern = re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)
    return pattern.sub(r"<mark class='doc-hit'>\1</mark>", safe)


def _export_chat_markdown() -> str:
    lines = ["# DocuMind Chat Report", ""]
    if st.session_state.loaded_files:
        lines.append("**Documents:** " + ", ".join(st.session_state.loaded_files))
        lines.append("")
    if st.session_state.doc_brief:
        lines.append("## Document Overview")
        lines.append(st.session_state.doc_brief.get("brief", ""))
        lines.append("")
    lines.append("## Conversation")
    for entry in st.session_state.chat_history:
        role = "User" if entry["role"] == "user" else "Assistant"
        lines.append(f"### {role}")
        lines.append(entry["content"])
        if entry["role"] == "assistant" and entry.get("cited_pages"):
            lines.append(f"*Cited: {', '.join(entry['cited_pages'])}*")
        lines.append("")
    return "\n".join(lines)


def _export_benchmark_markdown(results: dict) -> str:
    summary = results["summary"]
    basic = summary["Basic Search (FAISS Only)"]
    adv = summary["Advanced (Hybrid + Reranker)"]
    lines = [
        "# DocuMind RAG Quality Benchmark Report",
        "",
        "**Documents:** " + ", ".join(st.session_state.loaded_files),
        "",
        "## Summary Comparison",
        "| Metric | Basic (FAISS Only) | Advanced (Hybrid + Reranker) | Delta |",
        "| :--- | :---: | :---: | :---: |",
        f"| Context Precision | {basic['context_precision']}% | {adv['context_precision']}% | {adv['context_precision'] - basic['context_precision']:+.1f}% |",
        f"| Context Recall | {basic['context_recall']}% | {adv['context_recall']}% | {adv['context_recall'] - basic['context_recall']:+.1f}% |",
        f"| Faithfulness | {basic['faithfulness']}% | {adv['faithfulness']}% | {adv['faithfulness'] - basic['faithfulness']:+.1f}% |",
        f"| Answer Relevancy | {basic['answer_relevancy']}% | {adv['answer_relevancy']}% | {adv['answer_relevancy'] - basic['answer_relevancy']:+.1f}% |",
        f"| Avg Latency | {basic['avg_latency_sec']}s | {adv['avg_latency_sec']}s | {adv['avg_latency_sec'] - basic['avg_latency_sec']:+.2f}s |",
        "",
        "## Question-by-Question Details",
        "| Strategy | Question | Precision | Recall | Faithfulness | Relevancy | Latency |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in results["details"]:
        q_clean = str(row["Question"]).replace("|", "\\|")
        lines.append(
            f"| {row['Strategy']} | {q_clean} | {row['Precision (%)']}% | "
            f"{row['Recall (%)']}% | {row['Faithfulness (%)']}% | "
            f"{row['Relevancy (%)']}% | {row['Latency (s)']}s |"
        )
    return "\n".join(lines)


def _render_trust_and_extras(entry: dict, show_details: bool):
    trust_level = entry.get("trust_level", "none")
    trust_note = entry.get("trust_note", "")
    cited_pages = entry.get("cited_pages", [])
    verified = entry.get("verified_claims", 0)
    total_claims = entry.get("total_claims", 0)
    auto_fixed = entry.get("auto_fixed", False)
    user_query = entry.get("query", "")

    badge_cfg = {
        "high": ("trust-high", "✅ Verified from Document"),
        "medium": ("trust-med", "⚠️ Partially Supported"),
        "low": ("trust-low", "❗ Limited Document Evidence"),
        "not_found": ("trust-none", "🔍 Not Found in Document"),
    }
    if trust_level in badge_cfg:
        css_cls, label = badge_cfg[trust_level]
        meta_parts = []
        if total_claims > 0:
            pct = int(round((verified / total_claims) * 100))
            meta_parts.append(f"<strong>{pct}%</strong> ({verified}/{total_claims} facts)")
        if auto_fixed:
            meta_parts.append("🛠️ <em>Auto-corrected</em>")
        if cited_pages:
            meta_parts.append(f"<strong>Cited:</strong> {html.escape(', '.join(cited_pages))}")
        meta_html = " &nbsp;•&nbsp; ".join(meta_parts)
        sep = " &nbsp; " if meta_html else ""
        st.markdown(
            f"<div style='margin:6px 0 4px 0;'><span class='trust-pill {css_cls}'>{label}</span>{sep}<span style='font-size:0.88rem;color:#cbd5e1;'>{meta_html}</span></div>",
            unsafe_allow_html=True,
        )
        if trust_note:
            st.caption(trust_note)

    sources = entry.get("sources", [])
    if sources:
        with st.expander(f"📄 View Sources ({len(sources)})"):
            for src in sources:
                tag = " • Cited" if src.get("cited") else ""
                st.markdown(f"**{src['label']}{tag}**")
                highlighted = _highlight_keywords(src["snippet"], user_query)
                st.markdown(
                    f"<div style='font-size:0.85rem;color:#94a3b8;line-height:1.5;margin-bottom:10px;'>{highlighted}</div>",
                    unsafe_allow_html=True,
                )

    if show_details:
        claims = entry.get("claims", [])
        if claims:
            with st.expander(f"🔎 Line-by-Line Fact Check ({len(claims)} claims)"):
                for c in claims:
                    icon = "✅" if c.get("supported") else "❌"
                    reason = f" — *{c['reason']}*" if c.get("reason") else ""
                    st.markdown(f"- {icon} {c['claim']}{reason}")

        timings = entry.get("timings", {})
        trace = entry.get("trace", [])
        if trace or timings:
            total_sec = round(sum(timings.values()), 2) if timings else 0.0
            label = f"🧠 How AI Answered This ({total_sec}s)" if total_sec else "🧠 How AI Answered This"
            with st.expander(label):
                if timings:
                    timing_chips = " &nbsp;|&nbsp; ".join(f"**{k}:** `{v}s`" for k, v in timings.items())
                    st.markdown(f"⏱️ {timing_chips}")
                    st.divider()
                for step in trace:
                    st.markdown(f"- {step}")


# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:
    st.header("📂 Your Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, or Markdown",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        help="Upload 1 document for Q&A & summaries, or 2+ documents to compare side-by-side.",
    )

    if st.session_state.loaded_files:
        file_bullets = "\n".join(f"- `{name}`" for name in st.session_state.loaded_files)
        cache_badge = "⚡ Instant cache" if st.session_state.loaded_from_cache else "🆕 Fresh index"
        st.success(
            f"**Ready ({st.session_state.chunk_count} sections • {len(st.session_state.graph_triples)} graph links)**\n"
            f"*{cache_badge}*\n{file_bullets}"
        )

    st.divider()
    st.header("⚙️ AI Settings")
    mode_label = st.radio(
        "Search & Verification Mode",
        options=["🧠 Deep (Fact-Checked)", "⚡ Fast"],
        index=0,
        help="Deep Mode adds HyDE, Reranking, and Line-by-Line Fact-Checking. Fast Mode replies in ~1-2s.",
    )
    active_mode = "fast" if "Fast" in mode_label else "deep"

    answer_style = st.selectbox(
        "Answer Style",
        options=["Balanced", "Concise", "Detailed", "Executive"],
        index=0,
    )

    show_details = st.toggle(
        "Show AI Steps, Fact-Check & Speed",
        value=False,
        help="Display line-by-line claim verification, agent steps, and per-node latency timings.",
    )

    st.divider()
    if st.session_state.chat_history:
        st.download_button(
            label="⬇️ Download Chat Report (.md)",
            data=_export_chat_markdown(),
            file_name="documind_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.memory.clear()
        st.session_state.pending_prompt = None
        st.rerun()


# --------------------------------------------------
# Process Uploaded Files (with Instant Disk Cache)
# --------------------------------------------------
if uploaded_files:
    current_names = sorted(f.name for f in uploaded_files)
    if st.session_state.loaded_files != current_names:
        st.session_state.rag_graph = None
        st.session_state.retriever = None
        st.session_state.docs_by_file = {}
        st.session_state.graph_triples = []
        st.session_state.eval_results = None
        st.session_state.chat_history = []
        st.session_state.memory = get_memory(max_turns=6)
        st.session_state.loaded_files = current_names
        st.session_state.chunk_count = 0
        st.session_state.loaded_from_cache = False
        st.session_state.doc_brief = None
        st.session_state.pending_prompt = None

    if st.session_state.rag_graph is None:
        try:
            with st.spinner("Indexing document(s) and loading Knowledge Graph..."):
                embeddings = load_embeddings()
                llm = load_llm()

                retriever, docs_by_file, total_chunks, cache_key, from_cache = create_vectorstore(
                    uploaded_files,
                    embeddings=embeddings,
                    use_cache=True,
                )

                cached_meta = load_metadata_cache(cache_key) if from_cache else None
                if cached_meta:
                    doc_brief = cached_meta.get("doc_brief")
                    graph_triples = cached_meta.get("graph_triples", [])
                else:
                    graph_triples = extract_knowledge_graph(llm, docs_by_file)
                    doc_brief = generate_document_brief(llm, docs_by_file)
                    save_metadata_cache(cache_key, doc_brief, graph_triples)

                st.session_state.retriever = retriever
                st.session_state.docs_by_file = docs_by_file
                st.session_state.graph_triples = graph_triples
                st.session_state.doc_brief = doc_brief
                st.session_state.chunk_count = total_chunks
                st.session_state.loaded_from_cache = from_cache
                st.session_state.rag_graph = create_multi_agent_rag(
                    llm=llm,
                    retriever=retriever,
                    docs_by_file=docs_by_file,
                    graph_triples=graph_triples,
                )
        except Exception as exc:
            err_str = str(exc)
            if "429" in err_str or "ResourceExhausted" in err_str or "quota" in err_str.lower():
                st.warning(
                    "⏳ **Gemini Free Tier rate limit reached** while indexing this document. "
                    "Please wait ~30 seconds and click **Rerun** (larger PDFs take a moment on the free tier)."
                )
            else:
                st.error(f"Could not process document: {exc}")
            st.stop()


# --------------------------------------------------
# Main Experience
# --------------------------------------------------
if not st.session_state.rag_graph:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**1. Upload Documents**\n\nSupports **PDF, DOCX, TXT, and Markdown** — upload 1 file or multiple files to compare.")
    with col2:
        st.info("**2. Fact-Checked AI**\n\nHybrid + HyDE search, Reranking, and a line-by-line Fact-Checker that auto-fixes unsupported claims.")
    with col3:
        st.info("**3. Mind Map & Quality Test**\n\nExplore a visual Knowledge Graph and run an automated A/B RAG Benchmark with downloadable reports.")
else:
    tab_chat, tab_graph, tab_eval = st.tabs(
        ["💬 Chat", "🕸️ Mind Map (GraphRAG)", "🧪 Quality Benchmark"]
    )

    # ==================================================
    # TAB 1: CHAT
    # ==================================================
    with tab_chat:
        brief_data = st.session_state.doc_brief or {}
        with st.container(border=True):
            st.subheader("✨ Quick Overview")
            st.write(brief_data.get("brief", ""))

            multi_file = len(st.session_state.loaded_files) > 1
            quick_actions = [
                ("📝 Summarize", "Give me a clear executive summary and key takeaways of the document."),
                ("📊 Key Numbers & Metrics", "Extract all important numbers, metrics, financial figures, or dates mentioned."),
                ("⚠️ Risks & Limitations", "What are the key risks, challenges, or limitations mentioned?"),
            ]
            if multi_file:
                quick_actions.append(
                    ("⚖️ Compare Documents", "Compare the uploaded documents side by side, highlighting key similarities and differences.")
                )

            action_cols = st.columns(len(quick_actions))
            for idx, (label, prompt_text) in enumerate(quick_actions):
                if action_cols[idx].button(label, key=f"quick_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = prompt_text

            starter_qs = brief_data.get("starter_questions", [])
            if starter_qs and not st.session_state.chat_history:
                st.markdown("**Suggested Questions to Get Started:**")
                q_cols = st.columns(2)
                for idx, q in enumerate(starter_qs):
                    if q_cols[idx % 2].button(f"💬 {q}", key=f"starter_{idx}", use_container_width=True):
                        st.session_state.pending_prompt = q

        total_msgs = len(st.session_state.chat_history)
        for idx, entry in enumerate(st.session_state.chat_history):
            with st.chat_message(entry["role"]):
                st.markdown(entry["content"])
                if entry["role"] == "assistant":
                    _render_trust_and_extras(entry, show_details=show_details)

                    follow_ups = entry.get("follow_ups", [])
                    if idx == total_msgs - 1 and follow_ups:
                        st.markdown("**Ask a follow-up:**")
                        f_cols = st.columns(len(follow_ups))
                        for f_idx, fq in enumerate(follow_ups):
                            if f_cols[f_idx].button(f"↪ {fq}", key=f"followup_{idx}_{f_idx}", use_container_width=True):
                                st.session_state.pending_prompt = fq

        typed_input = st.chat_input("Ask anything about your document(s)...")
        active_prompt = typed_input or st.session_state.pending_prompt
        if st.session_state.pending_prompt:
            st.session_state.pending_prompt = None

        if active_prompt:
            with st.chat_message("user"):
                st.markdown(active_prompt)

            with st.chat_message("assistant"):
                initial_state = {
                    "question": active_prompt,
                    "chat_history": st.session_state.memory.get_formatted_history(),
                    "mode": active_mode,
                    "answer_style": answer_style,
                    "intent": "",
                    "sub_queries": [],
                    "hyde_passage": "",
                    "documents": [],
                    "graph_context": "",
                    "is_relevant": False,
                    "retries": 0,
                    "answer": "",
                    "sources": [],
                    "cited_pages": [],
                    "trust_level": "none",
                    "trust_note": "",
                    "verified_claims": 0,
                    "total_claims": 0,
                    "claims": [],
                    "auto_fixed": False,
                    "follow_ups": [],
                    "trace": [],
                    "timings": {},
                }

                # Live node-by-node progress via LangGraph stream
                final_state = dict(initial_state)
                try:
                    with st.status("Working on your answer...", expanded=False) as status:
                        for step_output in st.session_state.rag_graph.stream(initial_state):
                            for node_name, update in step_output.items():
                                final_state.update(update)
                                step_label = NODE_STATUS_LABELS.get(node_name, f"Running {node_name}...")
                                status.write(f"✓ {step_label}")
                        total_t = round(sum(final_state.get("timings", {}).values()), 2)
                        status.update(label=f"Done in {total_t}s", state="complete", expanded=False)
                except Exception as exc:
                    err_str = str(exc)
                    if "429" in err_str or "ResourceExhausted" in err_str or "quota" in err_str.lower():
                        st.warning(
                            "⏳ **Gemini Free Tier rate limit reached** (15 requests/min). "
                            "Wait ~30 seconds and ask again, or switch to **⚡ Fast Mode** in the sidebar to use fewer API calls."
                        )
                    else:
                        st.error(f"Error generating answer: {exc}")
                    st.stop()

                assistant_entry = {
                    "role": "assistant",
                    "query": active_prompt,
                    "content": final_state["answer"],
                    "sources": final_state.get("sources", []),
                    "cited_pages": final_state.get("cited_pages", []),
                    "trust_level": final_state.get("trust_level", "none"),
                    "trust_note": final_state.get("trust_note", ""),
                    "verified_claims": final_state.get("verified_claims", 0),
                    "total_claims": final_state.get("total_claims", 0),
                    "claims": final_state.get("claims", []),
                    "auto_fixed": final_state.get("auto_fixed", False),
                    "follow_ups": final_state.get("follow_ups", []),
                    "trace": final_state.get("trace", []),
                    "timings": final_state.get("timings", {}),
                }

                st.markdown(assistant_entry["content"])
                _render_trust_and_extras(assistant_entry, show_details=show_details)

            st.session_state.memory.add_exchange(active_prompt, assistant_entry["content"])
            st.session_state.chat_history.append({"role": "user", "content": active_prompt})
            st.session_state.chat_history.append(assistant_entry)
            st.rerun()

    # ==================================================
    # TAB 2: VISUAL MIND MAP (GraphRAG)
    # ==================================================
    with tab_graph:
        st.subheader("🕸️ Document Knowledge Graph (GraphRAG)")
        st.caption("Key concepts and relationships extracted from your document(s). These links also power multi-hop reasoning in Chat.")

        triples = st.session_state.graph_triples
        if triples:
            components.html(render_graph_html(triples, height=480), height=500)

            # Click-to-Explore Entity Picker
            entities = sorted({t["source"] for t in triples} | {t["target"] for t in triples})
            exp_col1, exp_col2 = st.columns([3, 1])
            with exp_col1:
                chosen_entity = st.selectbox("Explore any entity in Chat:", options=entities, key="graph_entity_pick")
            with exp_col2:
                st.write("")
                if st.button("💬 Ask AI about this", use_container_width=True):
                    st.session_state.pending_prompt = f"Explain everything the document says about {chosen_entity} and how it connects to other parts."
                    st.info("Question queued! Switch to the **💬 Chat** tab to see the answer.")

            st.markdown("#### Extracted Relationships")
            filter_text = st.text_input("Filter relationships by keyword or page...", key="graph_filter")
            filtered = [
                t for t in triples
                if not filter_text
                or filter_text.lower() in f"{t['source']} {t['relation']} {t['target']} {t.get('page', '')}".lower()
            ]

            rows = [
                "| Entity | Relationship | Connected To | Reference |",
                "| :--- | :--- | :--- | :--- |",
            ]
            for t in filtered:
                src = str(t.get("source", "")).replace("|", "\\|")
                rel = str(t.get("relation", "")).replace("|", "\\|")
                tgt = str(t.get("target", "")).replace("|", "\\|")
                ref = str(t.get("page", "")).replace("|", "\\|")
                rows.append(f"| {src} | `{rel}` | {tgt} | {ref} |")
            st.markdown("\n".join(rows))
        else:
            st.info("No entity relationships were extracted from this document.")

    # ==================================================
    # TAB 3: QUALITY BENCHMARK (AUTO-EXAM)
    # ==================================================
    with tab_eval:
        st.subheader("🧪 Automated RAG Quality Benchmark (A/B Test)")
        st.caption(
            "Automatically generates exam questions from your document(s) and benchmarks **Basic Search (FAISS Only)** "
            "vs. **Advanced Search (Hybrid FAISS + BM25 + Reranker)** on 4 RAGAS-style metrics."
        )

        col_cfg1, col_cfg2 = st.columns([2, 1])
        with col_cfg1:
            num_q = st.slider("Number of auto-generated test questions", min_value=2, max_value=6, value=3)
        with col_cfg2:
            st.write("")
            run_clicked = st.button("🚀 Run Quality Benchmark", type="primary", use_container_width=True)

        if run_clicked:
            llm = load_llm()
            progress_bar = st.progress(0.0, text="Generating test questions from your document...")
            eval_items = generate_eval_dataset(llm, st.session_state.docs_by_file, num_questions=num_q)

            if not eval_items:
                progress_bar.empty()
                st.error("Could not generate test questions from this document. Please try again.")
            else:
                def _on_progress(frac: float, msg: str):
                    progress_bar.progress(min(frac, 1.0), text=msg)

                results = run_rag_benchmark(
                    llm=llm,
                    retriever=st.session_state.retriever,
                    eval_items=eval_items,
                    progress_callback=_on_progress,
                )
                progress_bar.empty()
                st.session_state.eval_results = results

        if st.session_state.eval_results:
            summary = st.session_state.eval_results["summary"]
            basic = summary["Basic Search (FAISS Only)"]
            adv = summary["Advanced (Hybrid + Reranker)"]

            st.markdown("#### Scorecard: Advanced (Hybrid + Reranker) vs. Basic (FAISS Only)")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Context Precision", f"{adv['context_precision']}%", f"{adv['context_precision'] - basic['context_precision']:+.1f}%")
            m2.metric("Context Recall", f"{adv['context_recall']}%", f"{adv['context_recall'] - basic['context_recall']:+.1f}%")
            m3.metric("Faithfulness", f"{adv['faithfulness']}%", f"{adv['faithfulness'] - basic['faithfulness']:+.1f}%")
            m4.metric("Answer Relevancy", f"{adv['answer_relevancy']}%", f"{adv['answer_relevancy'] - basic['answer_relevancy']:+.1f}%")
            m5.metric("Avg Speed", f"{adv['avg_latency_sec']}s", f"{adv['avg_latency_sec'] - basic['avg_latency_sec']:+.2f}s", delta_color="inverse")

            st.download_button(
                label="⬇️ Download Benchmark Report (.md)",
                data=_export_benchmark_markdown(st.session_state.eval_results),
                file_name="rag_benchmark_report.md",
                mime="text/markdown",
            )

            st.markdown("#### Visual Comparison")
            metrics_list = [
                ("Context Precision", basic["context_precision"], adv["context_precision"]),
                ("Context Recall", basic["context_recall"], adv["context_recall"]),
                ("Faithfulness", basic["faithfulness"], adv["faithfulness"]),
                ("Answer Relevancy", basic["answer_relevancy"], adv["answer_relevancy"]),
            ]
            bar_rows = []
            for name, b_val, a_val in metrics_list:
                bar_rows.append(
                    f"<div style='margin-bottom:12px;'>"
                    f"<div style='font-size:13px;font-weight:600;color:#e2e8f0;margin-bottom:4px;'>{name}</div>"
                    f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:3px;'>"
                    f"<span style='width:140px;font-size:12px;color:#94a3b8;'>Basic (FAISS)</span>"
                    f"<div style='flex:1;background:#1e293b;border-radius:6px;height:14px;overflow:hidden;'>"
                    f"<div style='width:{b_val}%;background:#64748b;height:100%;'></div></div>"
                    f"<span style='width:48px;font-size:12px;color:#cbd5e1;text-align:right;'>{b_val:.1f}%</span></div>"
                    f"<div style='display:flex;align-items:center;gap:8px;'>"
                    f"<span style='width:140px;font-size:12px;color:#38bdf8;'>Advanced (Hybrid)</span>"
                    f"<div style='flex:1;background:#1e293b;border-radius:6px;height:14px;overflow:hidden;'>"
                    f"<div style='width:{a_val}%;background:#0ea5e9;height:100%;'></div></div>"
                    f"<span style='width:48px;font-size:12px;color:#38bdf8;font-weight:600;text-align:right;'>{a_val:.1f}%</span></div>"
                    f"</div>"
                )
            st.markdown("".join(bar_rows), unsafe_allow_html=True)

            st.markdown("#### Question-by-Question Breakdown")
            detail_lines = [
                "| Strategy | Question | Precision | Recall | Faithfulness | Relevancy | Latency |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
            for row in st.session_state.eval_results["details"]:
                q_short = str(row["Question"]).replace("|", "\\|")
                detail_lines.append(
                    f"| {row['Strategy']} | {q_short} | {row['Precision (%)']}% | "
                    f"{row['Recall (%)']}% | {row['Faithfulness (%)']}% | "
                    f"{row['Relevancy (%)']}% | {row['Latency (s)']}s |"
                )
            st.markdown("\n".join(detail_lines))
