"""Offline unit tests (no API key, no model download). Run:  pytest -q"""
from __future__ import annotations

import io

import numpy as np
import pytest

from src import vector_store
from src.config import DEFAULT_DATASET, NOT_FOUND_MESSAGE
from src.data_loader import clean_dataframe, dataframe_to_documents, load_dataset
from src.prompts import SYSTEM_PROMPT, build_messages
from src.rag_pipeline import RAGPipeline


class FakeEmbedder:
    """Bag-of-words hashing embedder - deterministic stand-in for Sentence Transformers."""

    model_name = "fake-embedder"
    dim = 512

    def _vec(self, text):
        v = np.zeros(self.dim, dtype="float32")
        for tok in vector_store.tokenize(text):
            v[hash(tok) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def encode_query(self, text):
        return self._vec(text)[None, :]


class FakeLLM:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, temperature=0.0):
        self.calls += 1
        return "The fee is INR 1,35,000 [S1]."

    def stream(self, messages, temperature=0.0):
        yield self.chat(messages)


@pytest.fixture(scope="module")
def docs():
    df, _ = clean_dataframe(load_dataset(DEFAULT_DATASET))
    return dataframe_to_documents(df)


@pytest.fixture(scope="module")
def store(docs):
    return vector_store.VectorStore(FakeEmbedder(), docs, cache=False)


def test_cleaning_removes_duplicates_and_missing():
    df, rep = clean_dataframe(load_dataset(DEFAULT_DATASET))
    assert rep.rows_loaded == 62
    assert rep.duplicates_removed == 2
    assert rep.empty_rows_removed + rep.missing_text_removed == 2
    assert rep.rows_final == 58
    assert not df.duplicated(subset=["question", "answer"]).any()


def test_json_upload_supported():
    raw = b'[{"title": "Inception", "overview": "A thief steals secrets through dreams."}, {"title": "", "overview": ""}]'
    df, rep = clean_dataframe(load_dataset(io.BytesIO(raw), filename="movies.json"))
    assert rep.rows_final == 1


def test_documents_have_text_and_ids(docs):
    assert docs[0].doc_id == "row-1"
    assert "Question:" in docs[0].text and "Answer:" in docs[0].text


def test_retrieval_finds_correct_row(store):
    top = store.search("What is the tuition fee for B.Tech?", top_k=3)
    assert top[0].document.metadata["row_id"] == "14"
    assert top[0].score >= top[-1].score


def test_guardrail_refuses_without_calling_llm(store):
    llm = FakeLLM()
    pipe = RAGPipeline(store, llm, top_k=3, min_similarity=0.3, alpha=0.0)
    res = pipe.ask("Who won the football world cup in 2022 in Qatar?")
    assert res.answer == NOT_FOUND_MESSAGE
    assert res.blocked_by_guardrail and llm.calls == 0


def test_answer_path_and_citations(store):
    pipe = RAGPipeline(store, FakeLLM(), top_k=3, min_similarity=0.1)
    res = pipe.ask("What is the B.Tech tuition fee?")
    assert res.grounded and res.cited == [1]


def test_prompt_contains_rag_rule(store):
    msgs = build_messages("q", store.search("fee", 2))
    assert "Answer using only the retrieved context" in SYSTEM_PROMPT
    assert NOT_FOUND_MESSAGE in SYSTEM_PROMPT and "[S1]" in msgs[1]["content"]
