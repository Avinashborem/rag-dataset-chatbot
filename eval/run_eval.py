"""Run the test set and write eval/test_report.md + eval/test_results.csv.

Usage (from the project root):
    python -m eval.run_eval
    python -m eval.run_eval --model openai/gpt-oss-20b --top-k 5
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_DATASET, DEFAULT_THRESHOLDS, settings  # noqa: E402
from src.data_loader import clean_dataframe, dataframe_to_documents, load_dataset  # noqa: E402
from src.evaluation import evaluate, load_questions, summarize, to_markdown, to_records  # noqa: E402
from src.llm import get_llm  # noqa: E402
from src.rag_pipeline import RAGPipeline  # noqa: E402
from src.vector_store import Embedder, VectorStore  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--provider", default=settings.llm_provider)
    p.add_argument("--model", default=settings.llm_model)
    p.add_argument("--embedding", default=settings.embedding_model)
    p.add_argument("--top-k", type=int, default=settings.top_k)
    p.add_argument("--alpha", type=float, default=settings.hybrid_alpha)
    p.add_argument("--questions", default=str(ROOT / "eval" / "test_questions.json"))
    a = p.parse_args()

    df, _ = clean_dataframe(load_dataset(DEFAULT_DATASET))
    store = VectorStore(Embedder(a.embedding), dataframe_to_documents(df))
    llm = get_llm(a.provider, a.model, settings.groq_api_key, settings.ollama_host)
    threshold = DEFAULT_THRESHOLDS.get(a.embedding, settings.min_similarity)
    pipe = RAGPipeline(store, llm, a.top_k, threshold, a.alpha, 0.0)

    questions = load_questions(a.questions)
    rows = evaluate(pipe, questions, progress=lambda i, n, q: print(f"[{i}/{n}] {q}"))
    summary = summarize(rows)

    meta = {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Dataset": DEFAULT_DATASET.name,
        "LLM": llm.name,
        "Embedding model": a.embedding,
        "Vector DB": "FAISS IndexFlatIP (cosine) + BM25 hybrid",
        "Top-k / alpha / threshold": f"{a.top_k} / {a.alpha} / {threshold}",
    }
    out_dir = ROOT / "eval"
    (out_dir / "test_report.md").write_text(to_markdown(rows, summary, meta), encoding="utf-8")
    pd.DataFrame(to_records(rows)).to_csv(out_dir / "test_results.csv", index=False)

    print("\nSummary:")
    for k, v in summary.items():
        print(f"  {k:24s} {v}")
    print(f"\nWrote {out_dir / 'test_report.md'} and test_results.csv")


if __name__ == "__main__":
    main()
