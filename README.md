# Personal AI — 100% Free & Local AI Assistant + Learning Lab

A modular, **offline-first** Personal AI assistant and hands-on Deep Learning workspace built in Python from scratch — designed with **zero paid APIs**, **zero cloud GPUs**, and **CPU + 8 GB RAM friendly** defaults (with automatic CUDA support when an NVIDIA GPU is available).

---

## Highlights

- **100% Free & Local:** No OpenAI, Gemini, Claude, or external AI inference APIs. All training, inference, embeddings, memory, and tools run on your own machine.
- **Built From Scratch:** Includes a custom `MiniGPT` Transformer (embeddings, positional encoding, scaled dot-product self-attention with Q/K/V, multi-head attention, causal masking, layer norm, residuals) and both character-level and BPE tokenizers.
- **Conversational Hybrid Engine:** Combines natural English conversation, AST-safe math evaluation, SQLite long-term memory, local TF-IDF RAG over uploaded documents, restricted Python execution, and local procedural/chart PNG image generation.
- **Django Web Application:** Runs locally at `http://127.0.0.1:8000/` with chat, memory manager, file upload & Excel/PDF analysis, Python runner, model selector, and training logs.

---

## Project Structure

```text
personal_ai/
├── assistant/       # Assistant engine, file/Excel/PDF tools, AST Python sandbox, local PNG generator, workflows
├── datasets/        # Local knowledge corpus, dataset batching, processed metadata
├── environment/     # CPU/CUDA device detection & RAM inspection
├── experiments/     # Progressive AI/ML lessons (Tensors, Math, Scikit-learn, Neural Net from scratch)
├── inference/       # Local autoregressive MiniGPT generator & perplexity evaluation
├── memory/          # SQLite long-term facts, conversation history, & TF-IDF document search
├── models/          # MiniGPT Transformer architecture & local checkpoints
├── tests/           # Pytest suite (23 tests covering lessons, model, memory, tools, & Django UI)
├── tokenizer/       # Character-level & BPE subword tokenizers
├── training/        # Local training-from-scratch & fine-tuning loop
├── webapp/          # Local Django web interface (decoupled from core AI engine)
├── main.py          # CLI entry point (status, train, ask)
└── requirements.txt # Free, open-source Python dependencies
```

---

## Capabilities

| Capability | How to Use |
| :--- | :--- |
| **English Conversation** | Chat naturally (`"Hi! Who are you?"`, `"What did I just ask?"`) |
| **Memory Teaching & Recall** | `"My name is ..."`, `"Remember ..."`, `"/remember <fact>"`, `"What is my name?"` |
| **Maths** | Ask directly (`"what is sqrt(144) + 25 * 4?"`, `"calculate sin(pi / 2)"`) |
| **Local Files & Documents** | Upload `.txt`, `.md`, `.csv`, `.xlsx`, `.pdf` in the Web UI or ask `"search files for <query>"` |
| **Python Coding & Sandbox** | Ask Python questions or run safe code with `/py <code>` or `"run python <code>"` |
| **Local Image Generation** | `"/image mandelbrot fractal"`, `"create a bar chart of a=10, b=20"`, `"create image with text Hello AI"` |
| **Raw MiniGPT Completions** | `"/gpt <prompt>"` to inspect raw completions from your locally trained `MiniGPT` |

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/agnaey/AI_model.git
cd AI_model

# 2. Create and activate a virtual environment (Python 3.11 or 3.12)
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install CPU-only PyTorch and free dependencies
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r personal_ai\requirements.txt

# 4. Run the full test suite (23 tests)
.\venv\Scripts\python.exe -m pytest -c personal_ai\pytest.ini personal_ai\tests -v

# 5. Start the local Django web interface
.\venv\Scripts\python.exe personal_ai\webapp\manage.py runserver
```

Then open **`http://127.0.0.1:8000/`** in your browser.

---

## Running Lessons & CLI

```powershell
# Run progressive lessons
.\venv\Scripts\python.exe personal_ai\experiments\lesson_01_first_tensor.py
.\venv\Scripts\python.exe personal_ai\experiments\lesson_02_python_oop_and_math.py
.\venv\Scripts\python.exe personal_ai\experiments\lesson_03_machine_learning.py
.\venv\Scripts\python.exe personal_ai\experiments\lesson_04_neural_network_scratch.py

# Use the CLI
.\venv\Scripts\python.exe personal_ai\main.py status
.\venv\Scripts\python.exe personal_ai\main.py ask --prompt "What is self-attention in a Transformer?"
.\venv\Scripts\python.exe personal_ai\main.py train --iters 200 --version v2
```
