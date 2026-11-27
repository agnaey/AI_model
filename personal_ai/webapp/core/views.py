"""Django views for the Personal AI local web interface."""

from __future__ import annotations

import json
import re
from typing import Any

from django.http import HttpRequest, HttpResponse, HttpResponseNotFound, JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from personal_ai.assistant.engine import PersonalAssistant

_ASSISTANT: PersonalAssistant | None = None


def get_assistant() -> PersonalAssistant:
    global _ASSISTANT
    if _ASSISTANT is None:
        _ASSISTANT = PersonalAssistant()
    return _ASSISTANT


def set_assistant(assistant: PersonalAssistant | None) -> None:
    """Allow tests to inject an isolated PersonalAssistant instance."""
    global _ASSISTANT
    _ASSISTANT = assistant


def _json_body(request: HttpRequest) -> dict[str, Any]:
    if not request.body:
        return {}
    return json.loads(request.body.decode("utf-8"))


def index(request: HttpRequest) -> HttpResponse:
    return render(request, "core/index.html")


@require_http_methods(["GET"])
def api_status(request: HttpRequest) -> JsonResponse:
    return JsonResponse(get_assistant().get_status())


@csrf_exempt
@require_http_methods(["POST"])
def api_chat(request: HttpRequest) -> JsonResponse:
    try:
        data = _json_body(request)
        message = str(data.get("message", "")).strip()
        session_id = str(data.get("session_id", "default"))
        max_new_tokens = max(1, min(512, int(data.get("max_new_tokens", 80))))
        temperature = max(0.05, min(2.0, float(data.get("temperature", 0.8))))
        res = get_assistant().chat(
            message,
            session_id=session_id,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        return JsonResponse(res)
    except Exception as exc:  # noqa: BLE001
        return JsonResponse({"error": str(exc)}, status=400)


@require_http_methods(["GET"])
def api_history(request: HttpRequest) -> JsonResponse:
    try:
        session_id = request.GET.get("session_id", "default")
        limit = max(1, min(500, int(request.GET.get("limit", 50))))
        history = get_assistant().memory.get_history(session_id=session_id, limit=limit)
        return JsonResponse({"history": history})
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)


@csrf_exempt
@require_http_methods(["POST"])
def api_clear_history(request: HttpRequest) -> JsonResponse:
    try:
        data = _json_body(request)
        session_id = str(data.get("session_id", "default"))
        deleted = get_assistant().memory.clear_history(session_id=session_id)
        return JsonResponse({"deleted": deleted})
    except Exception as exc:  # noqa: BLE001
        return JsonResponse({"error": str(exc)}, status=400)


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_memory(request: HttpRequest) -> JsonResponse:
    assistant = get_assistant()
    if request.method == "GET":
        memory_type = request.GET.get("memory_type")
        facts = assistant.memory.list_facts(memory_type=memory_type)
        docs = assistant.memory.list_documents()
        return JsonResponse({"facts": facts, "documents": docs})

    try:
        data = _json_body(request)
        fact_id = assistant.memory.add_fact(
            fact_key=str(data.get("fact_key", "note")),
            content=str(data.get("content", "")),
            category=str(data.get("category", "general")),
            memory_type=str(data.get("memory_type", "long_term")),
        )
        return JsonResponse({"id": fact_id, "status": "created"}, status=201)
    except Exception as exc:  # noqa: BLE001
        return JsonResponse({"error": str(exc)}, status=400)


@csrf_exempt
@require_http_methods(["DELETE"])
def api_memory_delete(request: HttpRequest, fact_id: int) -> JsonResponse:
    deleted = get_assistant().memory.delete_fact(fact_id)
    if not deleted:
        return JsonResponse({"error": "Fact not found."}, status=404)
    return JsonResponse({"deleted": True, "id": fact_id})


@require_http_methods(["GET"])
def api_memory_search(request: HttpRequest) -> JsonResponse:
    q = request.GET.get("q", "")
    assistant = get_assistant()
    return JsonResponse(
        {
            "facts": assistant.memory.search_facts(q),
            "documents": assistant.memory.search_documents(q),
        }
    )


@csrf_exempt
@require_http_methods(["POST"])
def api_upload(request: HttpRequest) -> JsonResponse:
    uploaded = request.FILES.get("file")
    if uploaded is None:
        return JsonResponse({"error": "No file uploaded under field 'file'."}, status=400)
    try:
        result = get_assistant().upload_and_analyze(uploaded.name, uploaded.read())
        return JsonResponse(result)
    except Exception as exc:  # noqa: BLE001
        return JsonResponse({"error": str(exc)}, status=400)


@csrf_exempt
@require_http_methods(["POST"])
def api_python(request: HttpRequest) -> JsonResponse:
    try:
        data = _json_body(request)
        code = str(data.get("code", ""))
        result = get_assistant().run_python_task(code)
        return JsonResponse(result)
    except Exception as exc:  # noqa: BLE001
        return JsonResponse({"error": str(exc)}, status=400)


@csrf_exempt
@require_http_methods(["POST"])
def api_model_select(request: HttpRequest) -> JsonResponse:
    try:
        data = _json_body(request)
        ckpt = str(data.get("checkpoint_path", ""))
        meta = get_assistant().select_model(ckpt)
        return JsonResponse({"status": "loaded", "metadata": meta})
    except Exception as exc:  # noqa: BLE001
        return JsonResponse({"error": str(exc)}, status=400)


@csrf_exempt
@require_http_methods(["POST"])
def api_train(request: HttpRequest) -> JsonResponse:
    try:
        data = _json_body(request)
        corpus_text = data.get("corpus_text")
        max_iters = int(data.get("max_iters", 80))
        tokenizer_type = str(data.get("tokenizer_type", "char"))
        version = str(data.get("version", "v1"))
        fine_tune = bool(data.get("fine_tune", False))
        res = get_assistant().train_local_model(
            corpus_text=corpus_text,
            max_iters=max_iters,
            tokenizer_type=tokenizer_type,
            version=version,
            fine_tune=fine_tune,
        )
        return JsonResponse(res)
    except Exception as exc:  # noqa: BLE001
        return JsonResponse({"error": str(exc)}, status=400)


@require_http_methods(["GET"])
def api_files_search(request: HttpRequest) -> JsonResponse:
    q = request.GET.get("q", "")
    matches = get_assistant().search_workspace_files(q)
    return JsonResponse({"matches": matches})


@csrf_exempt
@require_http_methods(["POST"])
def api_workflow(request: HttpRequest) -> JsonResponse:
    try:
        data = _json_body(request)
        name = str(data.get("workflow", "memory_digest"))
        file_path = data.get("file_path")
        res = get_assistant().run_workflow(name, file_path=file_path)
        return JsonResponse(res)
    except Exception as exc:  # noqa: BLE001
        return JsonResponse({"error": str(exc)}, status=400)


_SAFE_IMAGE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.png$")


@require_http_methods(["GET"])
def serve_generated_image(request: HttpRequest, filename: str) -> HttpResponse:
    if not _SAFE_IMAGE_NAME_RE.match(filename):
        return HttpResponseNotFound("Invalid image filename.")
    base_dir = get_assistant().generated_images_dir.resolve()
    target = (base_dir / filename).resolve()
    if not target.is_relative_to(base_dir) or not target.is_file():
        return HttpResponseNotFound("Image not found.")
    return HttpResponse(target.read_bytes(), content_type="image/png")
