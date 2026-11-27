"""Tests for file/Excel tools, restricted Python sandbox, workflows, and PersonalAssistant."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from personal_ai.assistant.engine import PersonalAssistant
from personal_ai.assistant.file_tools import (
    analyze_tabular_file,
    extract_text_from_file,
    search_local_files,
)
from personal_ai.assistant.image_tools import generate_local_image
from personal_ai.assistant.python_sandbox import run_restricted_python


def test_file_tools_csv_excel_txt_and_search(tmp_path: Path) -> None:
    df = pd.DataFrame({"item": ["a", "b", "c"], "sales": [10, 20, 30]})
    csv_path = tmp_path / "sales.csv"
    xlsx_path = tmp_path / "sales.xlsx"
    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False, engine="openpyxl")

    csv_analysis = analyze_tabular_file(csv_path)
    assert csv_analysis["rows"] == 3
    assert csv_analysis["numeric_summary"]["sales"]["mean"] == pytest.approx(20.0)

    xlsx_text, xlsx_analysis = extract_text_from_file(xlsx_path)
    assert "sales.xlsx" in xlsx_text
    assert xlsx_analysis is not None
    assert xlsx_analysis["columns"] == 2

    md_path = tmp_path / "readme.md"
    md_path.write_text("Local AI needle in a haystack.", encoding="utf-8")
    hits = search_local_files(tmp_path, "needle")
    assert len(hits) == 1
    assert hits[0]["file"] == "readme.md"

    bad_path = tmp_path / "bad.exe"
    bad_path.write_text("binary", encoding="utf-8")
    with pytest.raises(ValueError):
        extract_text_from_file(bad_path)

    with pytest.raises(FileNotFoundError):
        extract_text_from_file(tmp_path / "missing.txt")


def _build_minimal_pdf(text: str) -> bytes:
    """Create a minimal valid single-page PDF containing the given ASCII text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        b"4 0 obj << /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream\nendobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(buf)


def test_pdf_extraction_and_upload_validation(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(_build_minimal_pdf("Hello Local PDF"))
    extracted, analysis = extract_text_from_file(pdf_path)
    assert "Hello Local PDF" in extracted
    assert analysis is None

    assistant = PersonalAssistant(
        db_path=tmp_path / "a.db",
        checkpoint_dir=tmp_path / "ckpts",
        uploads_dir=tmp_path / "uploads",
    )
    with pytest.raises(ValueError):
        assistant.upload_and_analyze("malware.exe", b"MZ")
    assert not (tmp_path / "uploads" / "malware.exe").exists()

    with pytest.raises(ValueError):
        assistant.upload_and_analyze(".", b"bad")

    outside_ckpt = tmp_path / "outside.pt"
    outside_ckpt.write_bytes(b"fake")
    with pytest.raises(ValueError):
        assistant.select_model(str(outside_ckpt))


def test_python_sandbox_safe_and_blocked_cases() -> None:
    ok = run_restricted_python("import math\nx = math.sqrt(81)\nprint(int(x))")
    assert ok["success"] is True
    assert ok["output"] == "9"

    blocked_import = run_restricted_python("import os\nprint(os.listdir('.'))")
    assert blocked_import["success"] is False
    assert "not allowed" in blocked_import["error"]

    blocked_open = run_restricted_python("open('secret.txt', 'w')")
    assert blocked_open["success"] is False

    blocked_dunder = run_restricted_python("x = ().__class__.__bases__")
    assert blocked_dunder["success"] is False

    blocked_format = run_restricted_python('print("{0.__class__}".format(1))')
    assert blocked_format["success"] is False
    assert "blocked" in blocked_format["error"]

    empty = run_restricted_python("   ")
    assert empty["success"] is False


def test_assistant_engine_chat_commands_and_workflows(tmp_path: Path) -> None:
    assistant = PersonalAssistant(
        db_path=tmp_path / "assistant.db",
        checkpoint_dir=tmp_path / "ckpts",
        uploads_dir=tmp_path / "uploads",
    )

    # Slash commands
    rem = assistant.chat("/remember My favorite language is Python")
    assert "Saved to local memory" in rem["reply"]

    py = assistant.chat("/py print(6 * 7)")
    assert "42" in py["reply"]

    # Upload CSV
    csv_bytes = b"name,score\nalice,95\nbob,88\n"
    up = assistant.upload_and_analyze("scores.csv", csv_bytes)
    assert up["filename"] == "scores.csv"
    assert up["tabular_analysis"]["rows"] == 2

    # Workflow
    digest = assistant.run_workflow("memory_digest")
    assert digest["total_facts"] >= 2
    assert digest["total_documents"] == 1

    # Normal chat without checkpoint falls back cleanly
    chat_res = assistant.chat("What is my favorite language?")
    assert len(chat_res["memories_used"]) >= 1
    assert "Python" in chat_res["reply"]


def test_assistant_natural_conversation_memory_rag_and_gpt(tmp_path: Path) -> None:
    assistant = PersonalAssistant(
        db_path=tmp_path / "conv.db",
        checkpoint_dir=tmp_path / "ckpts",
        uploads_dir=tmp_path / "uploads",
    )

    # Greetings, small talk, identity, thanks, farewells
    hi = assistant.chat("Hello")
    assert "Personal AI" in hi["reply"]
    assert "Hello" in hi["reply"]

    how = assistant.chat("How are you?")
    assert "local" in how["reply"].lower()

    who = assistant.chat("Who are you?")
    assert "Personal AI" in who["reply"]
    assert "zero external APIs" in who["reply"]

    can_do = assistant.chat("What can you do?")
    assert "/py" in can_do["reply"]
    assert "/gpt" in can_do["reply"]

    thx = assistant.chat("Thank you")
    assert "welcome" in thx["reply"].lower()

    bye = assistant.chat("Goodbye")
    assert "Goodbye" in bye["reply"]

    # Natural memory teaching & recall
    unknown_name = assistant.chat("What is my name?")
    assert "don't know your name" in unknown_name["reply"].lower()

    teach_name = assistant.chat("My name is Alice")
    assert "Alice" in teach_name["reply"]

    recall_name = assistant.chat("What is my name?")
    assert "Alice" in recall_name["reply"]
    assert len(recall_name["memories_used"]) == 1

    greet_named = assistant.chat("Hi!")
    assert "Alice" in greet_named["reply"]

    teach_fact = assistant.chat("Remember that my project uses PyTorch")
    assert "PyTorch" in teach_fact["reply"]

    list_mem = assistant.chat("What do you remember?")
    assert "Alice" in list_mem["reply"]
    assert "PyTorch" in list_mem["reply"]

    # Local TF-IDF RAG over knowledge_corpus.txt
    rag_attn = assistant.chat("What is self-attention in a Transformer?")
    assert "Query" in rag_attn["reply"] and "Key" in rag_attn["reply"]

    rag_py = assistant.chat("What is Python?")
    assert "programming language" in rag_py["reply"].lower()

    # Out-of-domain fallback (no gibberish)
    unknown = assistant.chat("xyzzy quux blargleflorp")
    assert "not sure" in unknown["reply"].lower()
    assert "/gpt" in unknown["reply"]

    # /gpt without checkpoint
    gpt_no_ckpt = assistant.chat("/gpt What is AI?")
    assert "No trained MiniGPT checkpoint" in gpt_no_ckpt["reply"]

    # /gpt with a tiny trained checkpoint
    assistant.train_local_model(
        corpus_text="User: What is AI?\nAssistant: AI is local intelligence.\n" * 10,
        max_iters=5,
        version="tiny_test",
    )
    gpt_with_ckpt = assistant.chat("/gpt What is AI?", max_new_tokens=10)
    assert "[Local Model (" in gpt_with_ckpt["reply"]

    # Edge cases: empty message raises, bare slash commands give usage hints
    with pytest.raises(ValueError):
        assistant.chat("   ")
    assert "Please provide" in assistant.chat("/remember")["reply"]
    assert "Please provide" in assistant.chat("/gpt")["reply"]


def test_assistant_compound_intents_history_and_long_document_rag(tmp_path: Path) -> None:
    assistant = PersonalAssistant(
        db_path=tmp_path / "conv2.db",
        checkpoint_dir=tmp_path / "ckpts",
        uploads_dir=tmp_path / "uploads",
    )

    # Compound greeting + identity
    hi_who = assistant.chat("Hi! Who are you?")
    assert "Personal AI" in hi_who["reply"]
    assert "zero external APIs" in hi_who["reply"]

    # Compound greeting + name teaching, and "Remember my name is ..."
    greet_name = assistant.chat("Hello, my name is Bob")
    assert "Bob" in greet_name["reply"]
    assert "Bob" in assistant.chat("What is my name?")["reply"]

    rem_name = assistant.chat("Remember my name is Alice")
    assert "Alice" in rem_name["reply"]
    assert "Alice" in assistant.chat("What is my name?")["reply"]

    # Conversation history follow-up & recall
    first_q = assistant.chat("What is overfitting in ML?")
    assert "memorizes" in first_q["reply"].lower()

    followup = assistant.chat("Tell me more about it")
    assert "overfitting" in followup["reply"].lower()

    hist_recall = assistant.chat("What did I just ask?")
    assert "What is overfitting in ML?" in hist_recall["reply"]

    # Document Q&A matching content past the first 300 characters without duplicating doc: fact
    long_doc = ("Intro filler. " * 30) + "\nThe secret launch code is ORION-42.\nLead engineer is Sarah Chen.\n"
    assistant.upload_and_analyze("long_notes.txt", long_doc.encode("utf-8"))
    doc_ans = assistant.chat("What is the secret launch code?")
    assert "ORION-42" in doc_ans["reply"]
    assert "From your uploaded document 'long_notes.txt'" in doc_ans["reply"]
    assert "From your saved memory:" not in doc_ans["reply"]


def test_assistant_math_coding_file_search_and_local_images(tmp_path: Path) -> None:
    assistant = PersonalAssistant(
        db_path=tmp_path / "all_caps.db",
        checkpoint_dir=tmp_path / "ckpts",
        uploads_dir=tmp_path / "uploads",
        generated_images_dir=tmp_path / "gen_images",
    )

    # 1. Safe AST-based math evaluator in normal chat
    m1 = assistant.chat("what is 25 * 4 + 10?")
    assert m1["model_used"] == "math_evaluator"
    assert "110" in m1["reply"]

    m2 = assistant.chat("calculate sqrt(144) + 8")
    assert m2["model_used"] == "math_evaluator"
    assert "20" in m2["reply"]

    m3 = assistant.chat("solve 2**10")
    assert m3["model_used"] == "math_evaluator"
    assert "1024" in m3["reply"]

    m_div0 = assistant.chat("what is 10 / 0?")
    assert "Division by zero" in m_div0["reply"]

    m_big = assistant.chat("solve 9**9**9")
    assert "Math Error" in m_big["reply"]

    m_huge_digits = assistant.chat("what is 999999 ** 1000")
    assert m_huge_digits["model_used"] == "math_evaluator"
    assert "Math Error" in m_huge_digits["reply"]

    m_trig = assistant.chat("calculate sin(pi / 2)")
    assert m_trig["model_used"] == "math_evaluator"
    assert m_trig["reply"].endswith("= 1")

    # Ensure non-math "what is ..." still routes to RAG
    non_math = assistant.chat("What is Python?")
    assert non_math["model_used"] == "local_rag"
    assert "programming language" in non_math["reply"].lower()

    # 2. Coding: natural "run python ..." + expanded coding Q&A
    py_nat = assistant.chat("run python print(sum([1, 2, 3, 4]))")
    assert py_nat["model_used"] == "python_sandbox"
    assert "10" in py_nat["reply"]

    py_fence = assistant.chat("run python ```python\nprint(7 * 8)\n```")
    assert py_fence["model_used"] == "python_sandbox"
    assert "56" in py_fence["reply"]

    for q, expected in [
        ("How do you define a function in Python?", "def"),
        ("How do loops work in Python?", "for"),
        ("How do you write a class in Python?", "__init__"),
        ("How do you read a CSV or Excel file with pandas in Python?", "read_csv"),
        ("What are PyTorch basics for tensors and neural networks?", "backward"),
        ("How do you write a Fibonacci sequence in Python?", "fibonacci"),
    ]:
        ans = assistant.chat(q)
        assert expected in ans["reply"].lower()

    # 3. Getting answers from other local places: search files triggers
    assistant.upload_and_analyze("project_spec.txt", b"Project Apollo uses local SQLite storage.")
    fs1 = assistant.chat("search files for Apollo")
    assert fs1["model_used"] == "local_file_search"
    assert "project_spec.txt" in fs1["reply"]

    fs2 = assistant.chat("find in files Transformer")
    assert fs2["model_used"] == "local_file_search"
    assert "transformer.py" in fs2["reply"]

    fs_none = assistant.chat("search files for zzz_nonexistent_token_999")
    assert "No local files matched" in fs_none["reply"]

    # 4. Local image generation (charts, fractals, gradients, starfield, text banner, geometric art)
    for prompt, expected_kind in [
        ("plot 10, 20, 35, 50", "chart"),
        ("chart of sales 5, 12, 9", "chart"),
        ("mandelbrot fractal", "fractal"),
        ("sunset gradient", "gradient"),
        ("starfield galaxy", "starfield"),
        ("create image with text Hello AI", "text_banner"),
        ("geometric art", "geometric_art"),
        ("rainbow gradient", "gradient"),
        ("ocean waves", "gradient"),
        ("julia fractal", "fractal"),
        ("create image with text This is a very long banner title for testing", "text_banner"),
    ]:
        img_info = generate_local_image(prompt, output_dir=tmp_path / "direct_imgs")
        assert img_info["kind"] == expected_kind
        img_file = Path(img_info["image_path"])
        assert img_file.is_file()
        assert img_file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    chat_img1 = assistant.chat("/image sunset gradient")
    assert chat_img1["model_used"] == "local_image_gen"
    assert chat_img1["image_url"].startswith("/generated_images/")
    assert Path(chat_img1["image_path"]).is_file()

    chat_img2 = assistant.chat("generate an image of a mandelbrot fractal")
    assert chat_img2["model_used"] == "local_image_gen"
    assert Path(chat_img2["image_path"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    chat_plot = assistant.chat("plot 10, 20, 35, 50")
    assert chat_plot["model_used"] == "local_image_gen"
    assert Path(chat_plot["image_path"]).is_file()

    chat_draw = assistant.chat("draw geometric art")
    assert chat_draw["model_used"] == "local_image_gen"
    assert Path(chat_draw["image_path"]).is_file()

    chat_create_chart = assistant.chat("create a chart of 10, 20, 30")
    assert chat_create_chart["model_used"] == "local_image_gen"
    assert "chart image" in chat_create_chart["reply"]
    assert Path(chat_create_chart["image_path"]).is_file()

    chat_gen_plot = assistant.chat("generate a plot of 10, 20, 35, 50")
    assert chat_gen_plot["model_used"] == "local_image_gen"
    assert "chart image" in chat_gen_plot["reply"]
    assert Path(chat_gen_plot["image_path"]).is_file()

    chat_bar = assistant.chat("create a bar chart of a=10, b=20")
    assert chat_bar["model_used"] == "local_image_gen"
    assert "chart image" in chat_bar["reply"]
    assert Path(chat_bar["image_path"]).is_file()

    chat_text_banner = assistant.chat("create image with text Hello AI")
    assert chat_text_banner["model_used"] == "local_image_gen"
    assert "text_banner image" in chat_text_banner["reply"]
    assert Path(chat_text_banner["image_path"]).is_file()

    bare_img = assistant.chat("/image")
    assert "Please provide an image prompt" in bare_img["reply"]
