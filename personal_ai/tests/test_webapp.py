"""Tests for the Django web application (views and JSON API endpoints)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client
import pytest

WEBAPP_DIR = Path(__file__).resolve().parents[1] / "webapp"
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "webapp_project.settings")

import django  # noqa: E402

django.setup()

from core import views as core_views  # noqa: E402
from personal_ai.assistant.engine import PersonalAssistant  # noqa: E402


@pytest.fixture()
def client_with_isolated_assistant(tmp_path: Path) -> Client:
    assistant = PersonalAssistant(
        db_path=tmp_path / "web_mem.db",
        checkpoint_dir=tmp_path / "web_ckpts",
        uploads_dir=tmp_path / "web_uploads",
        generated_images_dir=tmp_path / "web_images",
    )
    core_views.set_assistant(assistant)
    yield Client()
    core_views.set_assistant(None)


def test_webapp_index_and_status(client_with_isolated_assistant: Client) -> None:
    c = client_with_isolated_assistant
    resp = c.get("/")
    assert resp.status_code == 200
    assert b"Personal AI" in resp.content

    status_resp = c.get("/api/status/")
    assert status_resp.status_code == 200
    data = status_resp.json()
    assert "hardware" in data


def test_webapp_memory_chat_python_upload_and_train(client_with_isolated_assistant: Client) -> None:
    c = client_with_isolated_assistant

    # Add & list memory
    r_add = c.post(
        "/api/memory/",
        data=json.dumps({"fact_key": "goal", "content": "Build local AI"}),
        content_type="application/json",
    )
    assert r_add.status_code == 201
    fact_id = r_add.json()["id"]

    r_search = c.get("/api/memory/search/?q=local")
    assert r_search.status_code == 200
    assert len(r_search.json()["facts"]) >= 1

    # Python sandbox
    r_py = c.post(
        "/api/python/",
        data=json.dumps({"code": "print(sum([1, 2, 3]))"}),
        content_type="application/json",
    )
    assert r_py.status_code == 200
    assert r_py.json()["output"] == "6"

    # File upload (.csv)
    csv_file = SimpleUploadedFile("data.csv", b"col1,col2\n1,2\n3,4\n", content_type="text/csv")
    r_up = c.post("/api/upload/", {"file": csv_file})
    assert r_up.status_code == 200
    assert r_up.json()["tabular_analysis"]["rows"] == 2

    # Train small model via API
    r_train = c.post(
        "/api/train/",
        data=json.dumps({"max_iters": 5, "version": "web_v1"}),
        content_type="application/json",
    )
    assert r_train.status_code == 200
    assert "checkpoint_path" in r_train.json()

    # Chat using trained model
    r_chat = c.post(
        "/api/chat/",
        data=json.dumps({"message": "What is my goal?", "max_new_tokens": 10}),
        content_type="application/json",
    )
    assert r_chat.status_code == 200
    assert "reply" in r_chat.json()

    # History & clear
    r_hist = c.get("/api/history/")
    assert len(r_hist.json()["history"]) == 2
    r_clr = c.post("/api/history/clear/", data="{}", content_type="application/json")
    assert r_clr.json()["deleted"] == 2

    # Workflow
    r_wf = c.post(
        "/api/workflow/",
        data=json.dumps({"workflow": "memory_digest"}),
        content_type="application/json",
    )
    assert r_wf.status_code == 200
    assert r_wf.json()["total_facts"] >= 1

    # Delete memory
    r_del = c.delete(f"/api/memory/{fact_id}/")
    assert r_del.status_code == 200

    # Validation / error handling checks (400 instead of 500)
    assert c.get("/api/history/?limit=abc").status_code == 400
    assert c.post("/api/history/clear/", data="{bad", content_type="application/json").status_code == 400
    assert c.post(
        "/api/train/",
        data=json.dumps({"max_iters": 5, "version": "../evil"}),
        content_type="application/json",
    ).status_code == 400
    assert c.post(
        "/api/model/select/",
        data=json.dumps({"checkpoint_path": "C:/nonexistent/evil.pt"}),
        content_type="application/json",
    ).status_code == 400

    # Local image generation via chat API + safe PNG serving
    r_img = c.post(
        "/api/chat/",
        data=json.dumps({"message": "/image sunset gradient"}),
        content_type="application/json",
    )
    assert r_img.status_code == 200
    img_payload = r_img.json()
    assert img_payload["image_url"].startswith("/generated_images/")
    r_png = c.get(img_payload["image_url"])
    assert r_png.status_code == 200
    assert r_png["Content-Type"] == "image/png"
    assert r_png.content.startswith(b"\x89PNG\r\n\x1a\n")

    # Path traversal and invalid image requests are rejected cleanly
    assert c.get("/generated_images/missing.png").status_code == 404
    assert c.get("/generated_images/not_png.txt").status_code == 404
    assert c.get("/generated_images/..%2Fsecret.png").status_code == 404
