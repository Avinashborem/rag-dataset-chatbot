"""Step 1 & 2 - Load a CSV/JSON dataset, clean it and turn each row into a searchable document."""
from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import pandas as pd


@dataclass
class Document:
    """One searchable chunk. `doc_id` is stable so answers can cite it."""

    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class CleaningReport:
    rows_loaded: int = 0
    empty_rows_removed: int = 0
    missing_text_removed: int = 0
    duplicates_removed: int = 0
    rows_final: int = 0

    def as_dict(self) -> dict:
        return self.__dict__.copy()


# --------------------------------------------------------------------------- loading
def load_dataset(source: str | Path | IO, filename: str | None = None) -> pd.DataFrame:
    """Read CSV or JSON from a path or an uploaded file object."""
    name = (filename or getattr(source, "name", None) or str(source)).lower()

    if name.endswith(".json") or name.endswith(".jsonl"):
        raw = source.read() if hasattr(source, "read") else Path(source).read_bytes()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        if name.endswith(".jsonl"):
            records = [json.loads(line) for line in raw.splitlines() if line.strip()]
        else:
            data = json.loads(raw)
            # Accept a list of records, or {"data": [...]} / {"faqs": [...]} style wrappers.
            if isinstance(data, dict):
                data = next((v for v in data.values() if isinstance(v, list)), [data])
            records = data
        return pd.json_normalize(records)

    if name.endswith(".csv") or name.endswith(".txt"):
        if hasattr(source, "read"):
            raw = source.read()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            return pd.read_csv(io.StringIO(raw))
        return pd.read_csv(source)

    raise ValueError(f"Unsupported file type: {name}. Use .csv, .json or .jsonl")


# --------------------------------------------------------------------------- cleaning
def clean_dataframe(df: pd.DataFrame, text_columns: list[str] | None = None) -> tuple[pd.DataFrame, CleaningReport]:
    """Remove empty rows, rows missing key text, and duplicates. Normalise whitespace."""
    report = CleaningReport(rows_loaded=len(df))
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # Normalise string cells: strip and collapse whitespace; "" / "nan" -> NA.
    for col in df.columns:
        if _is_texty(df[col]):
            cleaned = df[col].astype("object").where(df[col].notna(), None)
            cleaned = cleaned.map(lambda v: re.sub(r"\s+", " ", str(v)).strip() if v is not None else None)
            df[col] = cleaned.map(lambda v: None if v in (None, "", "nan", "NaN", "None") else v).astype("object")

    content_cols = [c for c in df.columns if c not in {"id", "_id", "index"}]
    before = len(df)
    df = df.dropna(how="all", subset=content_cols)
    report.empty_rows_removed = before - len(df)

    text_columns = text_columns or infer_text_columns(df)
    before = len(df)
    # A row is useless if *every* key text column is missing (e.g. a question with no answer).
    required = [c for c in text_columns if c in ("answer", "description", "content", "text", "overview")] or text_columns
    df = df.dropna(subset=required, how="any")
    report.missing_text_removed = before - len(df)

    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c in text_columns] or None)
    report.duplicates_removed = before - len(df)

    df = df.reset_index(drop=True)
    report.rows_final = len(df)
    return df, report


def _is_texty(series: pd.Series) -> bool:
    """True for text columns under both classic (object) and pandas-3 (str) dtypes."""
    return not (pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series)
                or pd.api.types.is_datetime64_any_dtype(series))


def infer_text_columns(df: pd.DataFrame) -> list[str]:
    """Pick the columns that carry meaningful text (used for embedding)."""
    preferred = ["question", "answer", "title", "name", "description", "overview", "content", "text"]
    found = [c for c in preferred if c in df.columns]
    if found:
        return found
    # Fallback: object columns whose average length suggests real text.
    cols = [c for c in df.columns if _is_texty(df[c]) and df[c].dropna().astype(str).str.len().mean() > 15]
    return cols or list(df.columns)


# --------------------------------------------------------------------------- documents
def dataframe_to_documents(df: pd.DataFrame, max_chars: int = 1200) -> list[Document]:
    """Turn every row into a 'Field: value' text block. Long rows are split into overlapping chunks."""
    docs: list[Document] = []
    id_col = next((c for c in ("id", "_id") if c in df.columns), None)

    for i, row in df.iterrows():
        row_id = str(row[id_col]) if id_col and pd.notna(row[id_col]) else str(i + 1)
        parts = []
        for col, val in row.items():
            if col == id_col or pd.isna(val):
                continue
            parts.append(f"{col.replace('_', ' ').title()}: {val}")
        text = "\n".join(parts)
        meta = {k: (None if pd.isna(v) else str(v)) for k, v in row.items()}
        meta["row_id"] = row_id

        for c_idx, chunk in enumerate(_chunk(text, max_chars)):
            doc_id = f"row-{row_id}" + (f"-c{c_idx + 1}" if len(text) > max_chars else "")
            docs.append(Document(doc_id=doc_id, text=chunk, metadata=meta))
    return docs


def _chunk(text: str, max_chars: int, overlap: int = 150) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def fingerprint(docs: list[Document], model_name: str) -> str:
    """Hash of documents + embedding model; used to cache the vector index on disk."""
    h = hashlib.sha256(model_name.encode())
    for d in docs:
        h.update(d.doc_id.encode())
        h.update(d.text.encode())
    return h.hexdigest()[:16]
