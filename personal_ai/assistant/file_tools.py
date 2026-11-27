"""Local file parsing, Excel/CSV analysis via Pandas, and local file search."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from pypdf import PdfReader

SUPPORTED_TEXT_EXTS = {".txt", ".md", ".py", ".json", ".log", ".csv"}
SUPPORTED_UPLOAD_EXTS = {".txt", ".md", ".pdf", ".csv", ".xlsx"}


def analyze_tabular_file(file_path: str | Path) -> dict[str, Any]:
    """Analyze a .csv or .xlsx file using Pandas & openpyxl."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(path, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported tabular file type: {ext}")

    numeric_df = df.select_dtypes(include="number")
    numeric_summary: dict[str, dict[str, float]] = {}
    if not numeric_df.empty:
        desc = numeric_df.describe()
        for col in desc.columns:
            numeric_summary[str(col)] = {
                stat: round(float(val), 4)
                for stat, val in desc[col].items()
                if pd.notna(val)
            }

    return {
        "filename": path.name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": [str(c) for c in df.columns],
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "missing_counts": {str(k): int(v) for k, v in df.isna().sum().items()},
        "numeric_summary": numeric_summary,
        "preview": df.head(5).fillna("").to_dict(orient="records"),
    }


def extract_text_from_file(file_path: str | Path) -> tuple[str, dict[str, Any] | None]:
    """Extract text from .txt, .md, .pdf, .csv, or .xlsx.

    Returns (extracted_text, optional_tabular_analysis).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace"), None

    if ext == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip(), None

    if ext in {".csv", ".xlsx"}:
        analysis = analyze_tabular_file(path)
        summary_lines = [
            f"Tabular file: {analysis['filename']} ({analysis['rows']} rows x {analysis['columns']} cols)",
            f"Columns: {', '.join(analysis['column_names'])}",
        ]
        if analysis["numeric_summary"]:
            summary_lines.append("Numeric summary:")
            for col, stats in analysis["numeric_summary"].items():
                summary_lines.append(f"  - {col}: {stats}")
        return "\n".join(summary_lines), analysis

    raise ValueError(f"Unsupported file extension: {ext}. Allowed: {sorted(SUPPORTED_UPLOAD_EXTS)}")


def search_local_files(
    root_dir: str | Path, query: str, max_results: int = 20
) -> list[dict[str, Any]]:
    """Search local files by filename and text content (zero external APIs)."""
    root = Path(root_dir)
    if not root.exists() or not query.strip():
        return []

    q_lower = query.lower()
    matches: list[dict[str, Any]] = []
    skip_dirs = {"venv", ".git", "__pycache__", "node_modules"}

    for path in root.rglob("*"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if not path.is_file():
            continue

        rel = str(path.relative_to(root))
        filename_hit = q_lower in path.name.lower()
        snippet = ""

        if path.suffix.lower() in SUPPORTED_TEXT_EXTS and path.stat().st_size <= 512_000:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                idx = text.lower().find(q_lower)
                if idx != -1:
                    start = max(0, idx - 60)
                    end = min(len(text), idx + len(query) + 100)
                    snippet = text[start:end].replace("\n", " ").strip()
            except OSError:
                pass

        if filename_hit or snippet:
            matches.append(
                {
                    "file": rel,
                    "path": str(path),
                    "filename_match": filename_hit,
                    "snippet": snippet,
                }
            )
            if len(matches) >= max_results:
                break

    return matches
