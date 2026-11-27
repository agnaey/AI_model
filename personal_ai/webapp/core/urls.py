"""URL routes for core Django app."""

from django.urls import path

from core import views

urlpatterns = [
    path("", views.index, name="index"),
    path("api/status/", views.api_status, name="api_status"),
    path("api/chat/", views.api_chat, name="api_chat"),
    path("api/history/", views.api_history, name="api_history"),
    path("api/history/clear/", views.api_clear_history, name="api_clear_history"),
    path("api/memory/", views.api_memory, name="api_memory"),
    path("api/memory/<int:fact_id>/", views.api_memory_delete, name="api_memory_delete"),
    path("api/memory/search/", views.api_memory_search, name="api_memory_search"),
    path("api/upload/", views.api_upload, name="api_upload"),
    path("api/python/", views.api_python, name="api_python"),
    path("api/model/select/", views.api_model_select, name="api_model_select"),
    path("api/train/", views.api_train, name="api_train"),
    path("api/files/search/", views.api_files_search, name="api_files_search"),
    path("api/workflow/", views.api_workflow, name="api_workflow"),
    path("generated_images/<str:filename>", views.serve_generated_image, name="serve_generated_image"),
]
