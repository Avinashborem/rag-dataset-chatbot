"""Cached resources shared by the chat page and the evaluation page."""
from __future__ import annotations

import streamlit as st

from .config import DEFAULT_DATASET
from .data_loader import clean_dataframe, dataframe_to_documents, load_dataset
from .vector_store import Embedder, VectorStore


@st.cache_resource(show_spinner="Loading embedding model…")
def get_embedder(model_name: str) -> Embedder:
    return Embedder(model_name)


@st.cache_resource(show_spinner="Building vector index…")
def get_store(model_name: str, dataset_key: str, _docs) -> VectorStore:
    # `dataset_key` identifies the dataset for caching; `_docs` (underscore) is not hashed.
    return VectorStore(get_embedder(model_name), _docs)


def render_sidebar() -> dict:
    """Model / retrieval controls. Values live in session_state so both pages share them."""
    from .config import DEFAULT_THRESHOLDS, EMBEDDING_MODELS, GROQ_MODELS, OLLAMA_MODELS, settings

    ss = st.session_state
    with st.sidebar:
        st.markdown("### ⚙️ Settings")

        st.markdown("**Language model**")
        provider = st.radio("Provider", ["Groq", "Ollama"], horizontal=True, key="provider",
                            help="Groq = fast cloud inference of open-weight models. Ollama = fully local.")
        catalogue = GROQ_MODELS if provider == "Groq" else OLLAMA_MODELS
        model_label = st.selectbox("Model", list(catalogue), key=f"model_{provider}")
        api_key = settings.groq_api_key
        if provider == "Groq" and not api_key:
            api_key = st.text_input("Groq API key", type="password", key="groq_key",
                                    help="Free key at console.groq.com → API Keys. Or put it in .env")

        st.markdown("**Retrieval**")
        emb_label = st.selectbox("Embedding model", list(EMBEDDING_MODELS), key="emb_model")
        emb_model = EMBEDDING_MODELS[emb_label]
        top_k = st.slider("Top-k records", 1, 10, settings.top_k, key="top_k")
        alpha = st.slider("Keyword weight (hybrid BM25)", 0.0, 1.0, settings.hybrid_alpha, 0.05, key="alpha",
                          help="0 = pure semantic search with FAISS. Higher = more exact keyword matching.")
        # Reset the threshold slider to the model's default when the embedding model changes.
        if ss.get("_thr_model") != emb_model:
            ss["min_sim"] = DEFAULT_THRESHOLDS.get(emb_model, settings.min_similarity)
            ss["_thr_model"] = emb_model
        min_sim = st.slider("Relevance threshold", 0.0, 1.0, step=0.05, key="min_sim",
                            help="If the best match's cosine similarity is below this, the bot refuses "
                                 "without calling the LLM - a hard anti-hallucination guardrail.")
        condense = st.toggle("Understand follow-up questions", value=True, key="condense",
                             help="Rewrites follow-ups like 'and its fee?' into standalone questions using chat history.")

    return {
        "provider": provider.lower(),
        "model": catalogue[model_label],
        "api_key": api_key,
        "ollama_host": settings.ollama_host,
        "embedding_model": emb_model,
        "top_k": top_k,
        "alpha": alpha,
        "min_similarity": min_sim,
        "condense": condense,
        "temperature": settings.temperature,
    }


def load_active_dataset():
    """Return (df, report, docs, dataset_name) for the uploaded dataset, or the default one."""
    upload = st.session_state.get("uploaded_dataset")
    if upload is not None:
        name, raw = upload
        import io

        df_raw = load_dataset(io.BytesIO(raw), filename=name)
    else:
        name = DEFAULT_DATASET.name
        df_raw = load_dataset(DEFAULT_DATASET)
    df, report = clean_dataframe(df_raw)
    docs = dataframe_to_documents(df)
    return df_raw, df, report, docs, name
