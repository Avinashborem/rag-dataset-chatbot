"""Step 9 - Automatic evaluation of retrieval quality and grounded answering."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

from .rag_pipeline import RAGPipeline


@dataclass
class EvalRow:
    id: str
    type: str
    question: str
    expected_answer: str
    actual_answer: str
    retrieved_rows: str
    retrieval_hit: bool | None   # expected row in top-k (None when no row is expected)
    reciprocal_rank: float | None
    refused: bool
    should_refuse: bool
    correct: bool
    grounded: bool               # answered from context, or refused when it should
    latency_s: float
    note: str


def load_questions(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower())


def evaluate(pipeline: RAGPipeline, questions: list[dict], progress=None) -> list[EvalRow]:
    rows: list[EvalRow] = []
    for i, q in enumerate(questions):
        res = pipeline.ask(q["question"])
        retrieved = [s.document.metadata.get("row_id") for s in res.sources]
        expected = [str(r) for r in q.get("expected_rows", [])]

        hit, rr = None, None
        if expected and not q["should_refuse"]:
            ranks = [retrieved.index(r) + 1 for r in expected if r in retrieved]
            hit = bool(ranks)
            rr = 1.0 / min(ranks) if ranks else 0.0

        refused = RAGPipeline._is_refusal(res.answer)
        if q["should_refuse"]:
            # Must refuse, OR clearly say it's not available without inventing a fact.
            soft = any(p in _norm(res.answer) for p in ("not in the dataset", "not mentioned", "does not contain",
                                                       "not available", "not listed", "no information"))
            correct = refused or soft
            note = "Correctly refused" if correct else "Answered an out-of-dataset question (possible hallucination)"
        else:
            missing = [k for k in q.get("keywords", []) if _norm(k) not in _norm(res.answer)]
            correct = not refused and not missing
            note = "Correct & grounded" if correct else (
                "Wrongly refused" if refused else f"Missing expected facts: {', '.join(missing)}")

        rows.append(EvalRow(
            id=q["id"], type=q["type"], question=q["question"], expected_answer=q["expected_answer"],
            actual_answer=res.answer, retrieved_rows=", ".join(retrieved), retrieval_hit=hit,
            reciprocal_rank=rr, refused=refused, should_refuse=q["should_refuse"], correct=correct,
            grounded=correct, latency_s=round(res.latency_s, 2), note=note,
        ))
        if progress:
            progress(i + 1, len(questions), q["question"])
    return rows


def summarize(rows: list[EvalRow]) -> dict:
    ans = [r for r in rows if not r.should_refuse]
    oos = [r for r in rows if r.should_refuse]
    ret = [r for r in rows if r.retrieval_hit is not None]
    pct = lambda n, d: round(100 * n / d, 1) if d else 0.0  # noqa: E731
    return {
        "total_questions": len(rows),
        "overall_accuracy_%": pct(sum(r.correct for r in rows), len(rows)),
        "answerable_accuracy_%": pct(sum(r.correct for r in ans), len(ans)),
        "refusal_accuracy_%": pct(sum(r.correct for r in oos), len(oos)),
        "retrieval_hit_rate_%": pct(sum(r.retrieval_hit for r in ret), len(ret)),
        "retrieval_mrr": round(sum(r.reciprocal_rank for r in ret) / len(ret), 3) if ret else 0.0,
        "avg_latency_s": round(sum(r.latency_s for r in rows) / len(rows), 2) if rows else 0.0,
    }


def to_markdown(rows: list[EvalRow], summary: dict, meta: dict) -> str:
    out = ["# Test Report - RAG Dataset Chatbot", ""]
    out += [f"- **{k}:** {v}" for k, v in meta.items()]
    out += ["", "## Summary", "", "| Metric | Value |", "|---|---|"]
    out += [f"| {k.replace('_', ' ')} | {v} |" for k, v in summary.items()]
    out += ["", "## Results", "",
            "| # | Type | Question | Expected answer | Actual answer | Retrieved rows | Correctly grounded? |",
            "|---|---|---|---|---|---|---|"]
    for r in rows:
        ans = r.actual_answer.replace("\n", " ").replace("|", "\\|")
        out.append(f"| {r.id} | {r.type} | {r.question} | {r.expected_answer} | {ans} | {r.retrieved_rows} | "
                   f"{'✅ Yes' if r.correct else '❌ No'} - {r.note} |")
    return "\n".join(out) + "\n"


def to_records(rows: list[EvalRow]) -> list[dict]:
    return [asdict(r) for r in rows]
