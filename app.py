"""Streamlit chat UI for the RAG Dataset Chatbot.  Run:  streamlit run app.py"""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from src.config import NOT_FOUND_MESSAGE
from src.data_loader import fingerprint
from src.llm import LLMError, get_llm
from src.rag_pipeline import RAGPipeline
from src.shared import get_store, load_active_dataset, render_sidebar

st.set_page_config(page_title="RAG Dataset Chatbot", page_icon="🎓", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.hero h1 {font-size: 2.1rem; margin-bottom: .2rem;}
.hero p {color: var(--text-color); opacity: .7; margin-top: 0;}
.pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.75rem;
       margin-right:6px; border:1px solid rgba(128,128,128,.35);}
.pill.ok {background:rgba(34,197,94,.12); border-color:rgba(34,197,94,.5);}
.pill.no {background:rgba(239,68,68,.12); border-color:rgba(239,68,68,.5);}
.src {border-left:3px solid #6366f1; padding:.4rem .8rem; margin:.4rem 0;
      background:rgba(99,102,241,.06); border-radius:0 8px 8px 0; font-size:.88rem; white-space:pre-wrap;}
.score {font-family:ui-monospace,monospace; font-size:.75rem; opacity:.75;}
</style>
""",
    unsafe_allow_html=True,
)

cfg = render_sidebar()

# ---------------------------------------------------------------- dataset (with upload support)
with st.sidebar:
    st.markdown("**Dataset**")
    up = st.file_uploader("Upload your own CSV / JSON", type=["csv", "json", "jsonl"],
                          help="Any tabular dataset works - each row becomes a searchable record.")
    if up is not None:
        st.session_state["uploaded_dataset"] = (up.name, up.getvalue())
    elif "uploaded_dataset" in st.session_state and st.button("↩︎ Back to default dataset"):
        del st.session_state["uploaded_dataset"]
        st.rerun()

try:
    df_raw, df, report, docs, dataset_name = load_active_dataset()
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read the dataset: {e}")
    st.stop()

if not docs:
    st.error("The dataset has no usable rows after cleaning.")
    st.stop()

try:
    store = get_store(cfg["embedding_model"], fingerprint(docs, cfg["embedding_model"]), docs)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load the embedding model: {e}")
    st.stop()

with st.sidebar:
    st.caption(
        f"📄 **{dataset_name}** · {report.rows_final} records · {store.dimension}-d vectors · {store.backend}"
    )
    if st.button("🧹 Clear conversation", width='stretch'):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------- header
st.markdown(
    '<div class="hero"><h1>🎓 RAG Dataset Chatbot</h1>'
    "<p>Answers strictly from the supplied dataset - every answer is grounded in retrieved records "
    "and cited. If the data doesn't contain it, the bot says so.</p></div>",
    unsafe_allow_html=True,
)

tab_chat, tab_data, tab_how = st.tabs(["💬 Chat", "🗂️ Dataset", "🧠 How it works"])

# ---------------------------------------------------------------- dataset tab
with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows loaded", report.rows_loaded)
    c2.metric("Empty / missing removed", report.empty_rows_removed + report.missing_text_removed)
    c3.metric("Duplicates removed", report.duplicates_removed)
    c4.metric("Clean records indexed", report.rows_final)
    st.dataframe(df, width='stretch', hide_index=True)
    with st.expander("Example of how a row becomes a searchable document"):
        st.code(docs[0].text)

# ---------------------------------------------------------------- how-it-works tab
with tab_how:
    st.markdown(
        """
**Pipeline:** User question → *(follow-up rewriting)* → Sentence-Transformers embedding → FAISS + BM25 hybrid search
→ top-k records → **relevance guardrail** → grounded prompt → open-weight LLM → answer with `[S#]` citations.

| Stage | What happens |
|---|---|
| Load & clean | CSV/JSON read with Pandas; whitespace normalised; empty rows, rows missing answers and duplicates removed |
| Documents | Each row → `Field: value` text block (long rows chunked with overlap) |
| Embeddings | Sentence Transformers, L2-normalised so inner product = cosine similarity |
| Vector index | FAISS `IndexFlatIP`, cached on disk by a hash of the data + model |
| Retrieval | Hybrid score = (1-α)·cosine + α·BM25, top-k returned with scores |
| Guardrail | Best cosine < threshold → refuse **without** calling the LLM |
| Generation | System prompt forbids outside knowledge and forces the exact refusal sentence |
"""
    )
    st.info(f'Refusal sentence: "{NOT_FOUND_MESSAGE}"')

# ---------------------------------------------------------------- chat tab
def render_sources(sources, cited: list[int] | None = None) -> None:
    if not sources:
        return
    with st.expander(f"📚 Retrieved sources ({len(sources)})", expanded=False):
        for i, s in enumerate(sources, start=1):
            tag = " ✅ cited" if cited and i in cited else ""
            st.markdown(
                f"**[S{i}]** record `{s.document.metadata.get('row_id')}`{tag} "
                f"<span class='score'>score {s.score:.3f} · cosine {s.semantic_score:.3f} · "
                f"bm25 {s.keyword_score:.2f}</span>",
                unsafe_allow_html=True,
            )
            st.progress(min(max(s.semantic_score, 0.0), 1.0))
            st.markdown(f"<div class='src'>{s.document.text}</div>", unsafe_allow_html=True)


def badge(grounded: bool, guard: bool, latency: float, model: str) -> str:
    if grounded:
        status = "<span class='pill ok'>✔ grounded in dataset</span>"
    elif guard:
        status = "<span class='pill no'>⛔ no relevant record (guardrail)</span>"
    else:
        status = "<span class='pill no'>⛔ not in dataset</span>"
    return f"{status}<span class='pill'>⏱ {latency:.2f}s</span><span class='pill'>🤖 {model}</span>"


with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if not st.session_state.messages:
        st.markdown("**Try asking:**")
        examples = [
            "What is the B.Tech tuition fee?",
            "How much does it cost to stay in the hostel?",
            "What happens if my attendance is low?",
            "Who won the 2024 cricket world cup?",
        ]
        cols = st.columns(len(examples))
        for col, ex in zip(cols, examples):
            if col.button(ex, width='stretch'):
                st.session_state.pending = ex
                st.rerun()

    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🤖"):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                if m.get("rewritten"):
                    st.caption(f"🔁 Interpreted as: *{m['rewritten']}*")
                st.markdown(badge(m["grounded"], m["guard"], m["latency"], m["model"]), unsafe_allow_html=True)
                render_sources(m.get("sources"), m.get("cited"))

    question = st.chat_input("Ask a question about the dataset…") or st.session_state.pop("pending", None)

    if question:
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(question)

        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        with st.chat_message("assistant", avatar="🤖"):
            try:
                llm = get_llm(cfg["provider"], cfg["model"], cfg["api_key"], cfg["ollama_host"])
            except LLMError as e:
                st.error(str(e))
                st.stop()

            pipe = RAGPipeline(store, llm, cfg["top_k"], cfg["min_similarity"], cfg["alpha"], cfg["temperature"])
            start = time.perf_counter()
            try:
                with st.spinner("Searching the dataset…"):
                    standalone, chunks, relevant, tokens = pipe.ask_stream(
                        question, history if cfg["condense"] else None
                    )
                if relevant:
                    answer = st.write_stream(tokens)
                else:
                    answer = NOT_FOUND_MESSAGE
                    st.markdown(answer)
            except LLMError as e:
                st.error(str(e))
                st.stop()

            latency = time.perf_counter() - start
            grounded = relevant and not RAGPipeline._is_refusal(answer)
            cited = RAGPipeline._citations(answer)
            rewritten = standalone if standalone.strip().lower() != question.strip().lower() else None
            if rewritten:
                st.caption(f"🔁 Interpreted as: *{rewritten}*")
            st.markdown(badge(grounded, not relevant, latency, llm.name), unsafe_allow_html=True)
            render_sources(chunks, cited)

        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({
            "role": "assistant", "content": answer, "sources": chunks, "cited": cited,
            "grounded": grounded, "guard": not relevant, "latency": latency,
            "model": llm.name, "rewritten": rewritten,
        })

    if st.session_state.messages:
        transcript = pd.DataFrame(
            [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        ).to_csv(index=False)
        st.download_button("⬇️ Download conversation (CSV)", transcript, "conversation.csv", "text/csv")
