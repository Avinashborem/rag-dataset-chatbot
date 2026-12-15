"""Central configuration. Values can be overridden with environment variables (.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
INDEX_DIR = ROOT_DIR / ".index_cache"
DEFAULT_DATASET = DATA_DIR / "college_faq.csv"

# The exact refusal sentence required by the assignment.
NOT_FOUND_MESSAGE = "I could not find this information in the provided dataset."

# LLM catalogue shown in the UI. Groq model IDs verified against Groq's model list (Dec 2026).
GROQ_MODELS = {
    "GPT-OSS 120B (best quality)": "openai/gpt-oss-120b",
    "GPT-OSS 20B (fastest)": "openai/gpt-oss-20b",
    "Qwen 3.6 27B": "qwen/qwen3.6-27b",
}
OLLAMA_MODELS = {
    "Llama 3.2 3B (local)": "llama3.2",
    "Qwen 2.5 7B (local)": "qwen2.5:7b",
}

EMBEDDING_MODELS = {
    "all-MiniLM-L6-v2 (fast, 384-d)": "sentence-transformers/all-MiniLM-L6-v2",
    "BGE-small-en-v1.5 (accurate, 384-d)": "BAAI/bge-small-en-v1.5",
    "all-mpnet-base-v2 (strong, 768-d)": "sentence-transformers/all-mpnet-base-v2",
}

# Similarity scales differ per model (BGE scores everything higher), so the guardrail floor does too.
DEFAULT_THRESHOLDS = {
    "sentence-transformers/all-MiniLM-L6-v2": 0.30,
    "BAAI/bge-small-en-v1.5": 0.55,
    "sentence-transformers/all-mpnet-base-v2": 0.30,
}


@dataclass
class Settings:
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    ollama_host: str = field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "openai/gpt-oss-120b"))
    top_k: int = 4
    # Cosine-similarity floor. Below this, we refuse WITHOUT calling the LLM (hard guardrail).
    min_similarity: float = 0.30
    # Weight of BM25 keyword search in hybrid retrieval (0 = pure semantic).
    hybrid_alpha: float = 0.3
    temperature: float = 0.0


settings = Settings()
