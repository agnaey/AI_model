# Personal AI (100% Free & Local)

A modular, offline-first Personal AI assistant and learning workspace built in Python from scratch — with **zero paid APIs**, **zero cloud GPUs**, and **CPU + 8 GB RAM friendly** defaults.

## Features
- **Progressive AI/ML Lessons (`personal_ai/experiments/`):** PyTorch tensors & autograd, Python OOP & NumPy/Pandas math, Scikit-learn ML, and a neural network from scratch.
- **Custom MiniGPT Transformer (`personal_ai/models/`, `tokenizer/`, `training/`, `inference/`):** Character-level & BPE tokenizers, scaled dot-product self-attention, multi-head attention, causal masking, local training/fine-tuning, and autoregressive generation.
- **Local Memory & RAG (`personal_ai/memory/`):** SQLite-backed long-term facts, conversation history, and local TF-IDF document search.
- **Local Tools (`personal_ai/assistant/`):** Natural math AST evaluator, restricted Python sandbox (`/py`), CSV/Excel/TXT/PDF analysis, local file search, and procedural/chart local PNG image generation (`/image` via Pillow + Matplotlib + NumPy).
- **Local Django Web App (`personal_ai/webapp/`):** Browser chat UI, memory manager, file upload & Excel analyzer, Python runner, model selector, and training logs at `http://127.0.0.1:8000/`.

## Quick Start (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r personal_ai\requirements.txt
.\venv\Scripts\python.exe -m pytest -c personal_ai\pytest.ini personal_ai\tests -v
.\venv\Scripts\python.exe personal_ai\webapp\manage.py runserver
```
