"""End-to-end RAG pipeline:

User Question -> (condense follow-up) -> Embedding Model -> FAISS (+BM25) -> Top-k records
-> relevance guardrail -> grounded LLM prompt -> answer + citations
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Iterator

from .config import NOT_FOUND_MESSAGE
from .llm import LLMClient
from .prompts import CONDENSE_PROMPT, build_messages
from .vector_store import RetrievedChunk, VectorStore


@dataclass
class RAGResult:
    question: str
    standalone_question: str
    answer: str
    sources: list[RetrievedChunk]
    grounded: bool              # False if we refused (nothing relevant / model said not found)
    blocked_by_guardrail: bool  # True if refused before the LLM was even called
    latency_s: float = 0.0
    cited: list[int] = field(default_factory=list)  # which [S#] tags the model cited


class RAGPipeline:
    def __init__(self, store: VectorStore, llm: LLMClient, top_k: int = 4,
                 min_similarity: float = 0.30, alpha: float = 0.3, temperature: float = 0.0):
        self.store = store
        self.llm = llm
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.alpha = alpha
        self.temperature = temperature

    # ------------------------------------------------------------------ helpers
    def condense(self, question: str, history: list[dict]) -> str:
        """Rewrite a follow-up ("what about its fee?") into a standalone question for retrieval."""
        if not history:
            return question
        turns = "\n".join(f"{m['role'].title()}: {m['content']}" for m in history[-6:])
        try:
            out = self.llm.chat(
                [{"role": "user", "content": CONDENSE_PROMPT.format(history=turns, question=question)}], 0.0
            )
            return out.strip().strip('"') or question
        except Exception:  # noqa: BLE001 - condensing is best-effort
            return question

    def retrieve(self, question: str) -> tuple[list[RetrievedChunk], bool]:
        chunks = self.store.search(question, top_k=self.top_k, alpha=self.alpha)
        # Guardrail: if even the best match is semantically weak, the dataset has no answer.
        relevant = bool(chunks) and chunks[0].semantic_score >= self.min_similarity
        return chunks, relevant

    @staticmethod
    def _is_refusal(answer: str) -> bool:
        return "could not find this information" in answer.lower()

    @staticmethod
    def _citations(answer: str) -> list[int]:
        return sorted({int(n) for n in re.findall(r"\[S(\d+)\]", answer)})

    # ------------------------------------------------------------------ main API
    def ask(self, question: str, history: list[dict] | None = None) -> RAGResult:
        start = time.perf_counter()
        standalone = self.condense(question, history or [])
        chunks, relevant = self.retrieve(standalone)
        if not relevant:
            return RAGResult(question, standalone, NOT_FOUND_MESSAGE, chunks, False, True,
                             time.perf_counter() - start)
        answer = self.llm.chat(build_messages(standalone, chunks), self.temperature)
        return self._result(question, standalone, answer, chunks, start)

    def ask_stream(self, question: str, history: list[dict] | None = None):
        """Returns (standalone_question, chunks, relevant, token_iterator|None)."""
        standalone = self.condense(question, history or [])
        chunks, relevant = self.retrieve(standalone)
        if not relevant:
            return standalone, chunks, False, None
        tokens: Iterator[str] = self.llm.stream(build_messages(standalone, chunks), self.temperature)
        return standalone, chunks, True, tokens

    def _result(self, question, standalone, answer, chunks, start) -> RAGResult:
        refused = self._is_refusal(answer)
        return RAGResult(
            question=question,
            standalone_question=standalone,
            answer=answer,
            sources=chunks,
            grounded=not refused,
            blocked_by_guardrail=False,
            latency_s=time.perf_counter() - start,
            cited=self._citations(answer),
        )
