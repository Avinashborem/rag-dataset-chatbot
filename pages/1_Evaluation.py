"""Evaluation page: retrieval accuracy and answer quality on the test set, with model comparison."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from src.config import DEFAULT_THRESHOLDS, EMBEDDING_MODELS, ROOT_DIR
from src.data_loader import fingerprint
from src.evaluation import evaluate, load_questions, summarize, to_markdown, to_records
from src.llm import LLMError, get_llm
from src.rag_pipeline import RAGPipeline
from src.shared import get_store, load_active_dataset, render_sidebar

st.set_page_config(page_title="Evaluation · RAG Chatbot", page_icon="📊", layout="wide")
cfg = render_sidebar()

st.title("📊 Evaluation")
st.caption("Runs the 15-question test set (factual, paraphrased, out-of-dataset) and scores retrieval and grounding.")

if "uploaded_dataset" in st.session_state:
    st.warning("The test set is written for the default college FAQ dataset. Remove your upload on the chat page first.")

questions = load_questions(ROOT_DIR / "eval" / "test_questions.json")
with st.expander(f"Test questions ({len(questions)})"):
    st.dataframe(pd.DataFrame(questions)[["id", "type", "question", "expected_answer"]],
                 hide_index=True, width='stretch')

_, df, report, docs, _ = load_active_dataset()

# --------------------------------------------------------------- retrieval-only comparison (no LLM needed)
st.subheader("1 · Retrieval accuracy by embedding model")
st.caption("No API key needed. Measures whether the correct record lands in the top-k for answerable questions.")
if st.button("Compare embedding models"):
    answerable = [q for q in questions if not q["should_refuse"] and q["expected_rows"]]
    oos = [q for q in questions if q["should_refuse"] and not q["expected_rows"]]
    results = []
    bar = st.progress(0.0)
    for n, (label, model) in enumerate(EMBEDDING_MODELS.items()):
        store = get_store(model, fingerprint(docs, model), docs)
        thr = DEFAULT_THRESHOLDS.get(model, 0.3)
        for alpha in (0.0, cfg["alpha"]):
            hits, rr, top1_scores = 0, 0.0, []
            for q in answerable:
                ids = [c.document.metadata["row_id"] for c in store.search(q["question"], cfg["top_k"], alpha)]
                ranks = [ids.index(r) + 1 for r in q["expected_rows"] if r in ids]
                hits += bool(ranks)
                rr += 1 / min(ranks) if ranks else 0
            blocked = sum(store.search(q["question"], 1, alpha)[0].semantic_score < thr for q in oos)
            results.append({
                "Embedding model": label, "Search": "Semantic" if alpha == 0 else f"Hybrid (α={alpha})",
                f"Hit@{cfg['top_k']} %": round(100 * hits / len(answerable), 1),
                "MRR": round(rr / len(answerable), 3),
                "Off-topic blocked by guardrail %": round(100 * blocked / len(oos), 1) if oos else None,
            })
        bar.progress((n + 1) / len(EMBEDDING_MODELS))
    st.dataframe(pd.DataFrame(results), hide_index=True, width='stretch')

# --------------------------------------------------------------- full end-to-end evaluation
st.subheader("2 · End-to-end answer quality")
st.caption(f"Uses the model selected in the sidebar: **{cfg['provider']} · {cfg['model']}**")
if st.button("▶ Run full evaluation", type="primary"):
    try:
        llm = get_llm(cfg["provider"], cfg["model"], cfg["api_key"], cfg["ollama_host"])
    except LLMError as e:
        st.error(str(e))
        st.stop()
    store = get_store(cfg["embedding_model"], fingerprint(docs, cfg["embedding_model"]), docs)
    pipe = RAGPipeline(store, llm, cfg["top_k"], cfg["min_similarity"], cfg["alpha"], 0.0)
    bar = st.progress(0.0, "Starting…")
    try:
        rows = evaluate(pipe, questions, progress=lambda i, n, q: bar.progress(i / n, f"[{i}/{n}] {q}"))
    except LLMError as e:
        st.error(str(e))
        st.stop()
    st.session_state.eval_rows = rows
    st.session_state.eval_meta = {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M"), "LLM": llm.name,
        "Embedding model": cfg["embedding_model"],
        "Top-k / alpha / threshold": f"{cfg['top_k']} / {cfg['alpha']} / {cfg['min_similarity']}",
    }

if "eval_rows" in st.session_state:
    rows = st.session_state.eval_rows
    s = summarize(rows)
    c = st.columns(5)
    c[0].metric("Overall accuracy", f"{s['overall_accuracy_%']}%")
    c[1].metric("Answerable correct", f"{s['answerable_accuracy_%']}%")
    c[2].metric("Correct refusals", f"{s['refusal_accuracy_%']}%")
    c[3].metric("Retrieval hit-rate", f"{s['retrieval_hit_rate_%']}%")
    c[4].metric("Avg latency", f"{s['avg_latency_s']}s")

    table = pd.DataFrame(to_records(rows))
    table["Correctly grounded?"] = table["correct"].map({True: "✅", False: "❌"})
    st.dataframe(
        table[["id", "type", "question", "expected_answer", "actual_answer", "retrieved_rows",
               "Correctly grounded?", "note", "latency_s"]],
        hide_index=True, width='stretch',
    )
    by_type = table.groupby("type")["correct"].mean().mul(100).round(1).rename("accuracy %")
    st.bar_chart(by_type)

    md = to_markdown(rows, s, st.session_state.eval_meta)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Test report (Markdown)", md, "test_report.md", "text/markdown")
    d2.download_button("⬇️ Results (CSV)", table.to_csv(index=False), "test_results.csv", "text/csv")
