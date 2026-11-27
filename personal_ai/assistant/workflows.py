"""Automated local workflows for the Personal AI Assistant."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from personal_ai.assistant.file_tools import analyze_tabular_file, extract_text_from_file
from personal_ai.memory.store import MemoryStore


def workflow_memory_digest(memory: MemoryStore) -> dict[str, Any]:
    """Summarize stored facts and documents grouped by category."""
    facts = memory.list_facts()
    docs = memory.list_documents()
    by_category: dict[str, int] = {}
    for fact in facts:
        cat = str(fact["category"])
        by_category[cat] = by_category.get(cat, 0) + 1

    return {
        "workflow": "memory_digest",
        "total_facts": len(facts),
        "total_documents": len(docs),
        "facts_by_category": by_category,
        "recent_facts": [f"{f['fact_key']}: {f['content']}" for f in facts[:5]],
    }


def workflow_ingest_document(
    memory: MemoryStore, file_path: str | Path
) -> dict[str, Any]:
    """Extract text/analysis from a local file and store it in MemoryStore."""
    path = Path(file_path)
    text, analysis = extract_text_from_file(path)
    summary = text[:300].replace("\n", " ").strip()
    doc_id = memory.add_document(
        filename=path.name,
        file_type=path.suffix.lower().lstrip("."),
        content=text,
        summary=summary,
    )
    memory.add_fact(
        fact_key=f"doc:{path.name}",
        content=summary or f"Uploaded file {path.name}",
        category="documents",
        memory_type="long_term",
    )
    return {
        "workflow": "ingest_document",
        "doc_id": doc_id,
        "filename": path.name,
        "summary": summary,
        "tabular_analysis": analysis,
    }


def workflow_excel_report(
    memory: MemoryStore, file_path: str | Path
) -> dict[str, Any]:
    """Run automated Pandas analysis on .csv/.xlsx and save summary to memory."""
    analysis = analyze_tabular_file(file_path)
    report_text = (
        f"Dataset {analysis['filename']}: {analysis['rows']} rows, "
        f"{analysis['columns']} columns ({', '.join(analysis['column_names'])})."
    )
    memory.add_fact(
        fact_key=f"excel_report:{analysis['filename']}",
        content=report_text,
        category="analytics",
        memory_type="long_term",
    )
    return {
        "workflow": "excel_report",
        "report": report_text,
        "analysis": analysis,
    }
