"""Core Personal AI Assistant engine (decoupled from Django webapp)."""

from __future__ import annotations

import ast
import math
import operator
from pathlib import Path
import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from personal_ai.assistant.file_tools import (
    SUPPORTED_UPLOAD_EXTS,
    extract_text_from_file,
    search_local_files,
)
from personal_ai.assistant.image_tools import (
    default_generated_images_dir,
    generate_local_image,
)
from personal_ai.assistant.python_sandbox import run_restricted_python
from personal_ai.assistant.workflows import (
    workflow_excel_report,
    workflow_ingest_document,
    workflow_memory_digest,
)
from personal_ai.datasets.dataset import default_corpus_path
from personal_ai.environment.device import get_hardware_info
from personal_ai.inference.generator import (
    LocalGenerator,
    default_checkpoints_dir,
    get_training_logs,
    list_checkpoints,
)
from personal_ai.memory.store import MemoryStore
from personal_ai.training.trainer import TrainConfig, train_model


_MATH_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_MATH_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MATH_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_MATH_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "pow": pow,
    "min": min,
    "max": max,
}


def _safe_factorial(n: int | float) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, float)) or int(n) != n:
        raise ValueError("factorial() requires an integer.")
    iv = int(n)
    if iv < 0 or iv > 1000:
        raise ValueError("factorial() input must be between 0 and 1000.")
    return math.factorial(iv)


_MATH_FUNCS["factorial"] = _safe_factorial


def _eval_math_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants are allowed.")
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _MATH_CONSTANTS:
            return _MATH_CONSTANTS[node.id]
        raise ValueError(f"Unknown symbol: {node.id}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _MATH_UNARY_OPS:
        return _MATH_UNARY_OPS[type(node.op)](_eval_math_node(node.operand))
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            left = _eval_math_node(node.left)
            right = _eval_math_node(node.right)
            if abs(right) > 1000 or (abs(left) > 1e6 and abs(right) > 10):
                raise ValueError("Exponent is too large.")
            return left ** right
        if type(node.op) in _MATH_BIN_OPS:
            left = _eval_math_node(node.left)
            right = _eval_math_node(node.right)
            return _MATH_BIN_OPS[type(node.op)](left, right)
        raise ValueError("Unsupported binary operator.")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _MATH_FUNCS:
            raise ValueError("Unsupported function call.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported.")
        args = [_eval_math_node(arg) for arg in node.args]
        return _MATH_FUNCS[node.func.id](*args)
    raise ValueError("Unsupported math expression.")


def safe_eval_math(expr: str) -> tuple[bool, str]:
    """Safely evaluate a math expression using Python's AST (no eval/exec)."""
    normalized = expr.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    if not normalized:
        return False, "Empty math expression."
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError:
        return False, "Invalid math syntax."

    has_op_or_call = any(
        isinstance(n, (ast.BinOp, ast.UnaryOp, ast.Call)) for n in ast.walk(tree)
    )
    if not has_op_or_call and not (
        isinstance(tree.body, ast.Name) and tree.body.id in _MATH_CONSTANTS
    ):
        return False, "Not a math expression."

    try:
        result = _eval_math_node(tree)
        if isinstance(result, float):
            if math.isnan(result) or math.isinf(result):
                return True, f"{normalized} = {result}"
            if result.is_integer() and abs(result) < 1e15:
                formatted = str(int(result))
            else:
                formatted = f"{result:.10g}"
        else:
            formatted = str(result)
    except ZeroDivisionError:
        return True, "[Math Error] Division by zero."
    except (ValueError, OverflowError, TypeError) as exc:
        return True, f"[Math Error] {exc}"

    return True, f"{normalized} = {formatted}"


class PersonalAssistant:
    """100% local AI assistant combining MiniGPT, SQLite+TF-IDF memory, and local tools."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        checkpoint_dir: str | Path | None = None,
        uploads_dir: str | Path | None = None,
        generated_images_dir: str | Path | None = None,
    ) -> None:
        self.memory = MemoryStore(db_path=db_path)
        self.checkpoint_dir = (
            Path(checkpoint_dir) if checkpoint_dir else default_checkpoints_dir()
        )
        self.uploads_dir = (
            Path(uploads_dir)
            if uploads_dir
            else Path(__file__).resolve().parents[1] / "datasets" / "uploads"
        )
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.generated_images_dir = (
            Path(generated_images_dir)
            if generated_images_dir
            else default_generated_images_dir()
        )
        self.generated_images_dir.mkdir(parents=True, exist_ok=True)
        self.generator: LocalGenerator | None = None
        self.active_checkpoint: str | None = None
        self._kb_cache: list[dict[str, str]] | None = None
        self._load_default_model()

    def _load_knowledge_base(self) -> list[dict[str, str]]:
        """Parse User:/Assistant: Q&A pairs from the local knowledge corpus."""
        if self._kb_cache is not None:
            return self._kb_cache
        corpus_path = default_corpus_path()
        if not corpus_path.exists():
            self._kb_cache = []
            return self._kb_cache

        text = corpus_path.read_text(encoding="utf-8")
        pairs: list[dict[str, str]] = []
        current_q: str | None = None
        current_a_lines: list[str] = []

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if line.startswith("User:"):
                if current_q and current_a_lines:
                    pairs.append(
                        {"question": current_q, "answer": " ".join(current_a_lines).strip()}
                    )
                current_q = line[len("User:") :].strip()
                current_a_lines = []
            elif line.startswith("Assistant:"):
                current_a_lines.append(line[len("Assistant:") :].strip())
            elif line and current_a_lines:
                current_a_lines.append(line)

        if current_q and current_a_lines:
            pairs.append({"question": current_q, "answer": " ".join(current_a_lines).strip()})

        self._kb_cache = pairs
        return self._kb_cache

    def _search_knowledge_base(self, query: str, top_k: int = 2) -> list[dict[str, Any]]:
        """Search local Q&A corpus using TF-IDF cosine similarity."""
        pairs = self._load_knowledge_base()
        if not query.strip() or not pairs:
            return []

        corpus = [f"{p['question']} {p['answer']}" for p in pairs]
        try:
            vectorizer = TfidfVectorizer(stop_words=None, ngram_range=(1, 2))
            matrix = vectorizer.fit_transform(corpus + [query])
            sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        except ValueError:
            sims = [0.0] * len(pairs)

        q_lower = query.lower().strip(" ?!.")
        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, pair in enumerate(pairs):
            score = float(sims[idx])
            if q_lower and q_lower in pair["question"].lower():
                score += 0.3
            if score > 0.0:
                scored.append(
                    (
                        score,
                        {
                            "question": pair["question"],
                            "answer": pair["answer"],
                            "score": round(score, 4),
                        },
                    )
                )

        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    def _get_user_name(self) -> str | None:
        for fact in self.memory.list_facts():
            if fact["fact_key"] == "user_name":
                return str(fact["content"])
        return None

    def _save_user_name(self, name: str) -> None:
        for fact in self.memory.list_facts():
            if fact["fact_key"] == "user_name":
                self.memory.update_fact(fact["id"], name, fact_key="user_name", category="profile")
                return
        self.memory.add_fact("user_name", name, category="profile")

    @staticmethod
    def _extract_doc_snippet(doc: dict[str, Any], query: str, max_len: int = 260) -> str:
        """Return the most query-relevant passage from a document's content."""
        content = str(doc.get("content", "")).strip()
        if not content:
            return str(doc.get("summary", ""))[:max_len].strip()

        q_tokens = {w for w in re.findall(r"[a-z0-9]{2,}", query.lower()) if w not in {"what", "when", "where", "which", "who", "how", "the", "and", "for", "from", "with", "that", "this", "does", "file", "document"}}
        chunks = [c.strip() for c in re.split(r"(?:\r?\n)+|(?<=[.!?])\s+", content) if c.strip()]
        if q_tokens and chunks:
            best_chunk = max(
                chunks,
                key=lambda ch: sum(1 for tok in q_tokens if tok in ch.lower()),
            )
            if any(tok in best_chunk.lower() for tok in q_tokens):
                return best_chunk[:max_len].strip()

        return (str(doc.get("summary", "")) or content)[:max_len].strip()

    @staticmethod
    def _recent_substantive_user_turn(history: list[dict[str, Any]]) -> str | None:
        """Find the most recent substantive user message prior to the current turn."""
        ignore = {
            "hi", "hello", "hey", "thanks", "thank you", "bye", "goodbye",
            "tell me more", "tell me more about it", "explain more", "more details",
            "what did i just ask", "what was my last question", "what did we talk about",
        }
        for item in reversed(history[:-1]):
            if item.get("role") != "user":
                continue
            text = str(item.get("content", "")).strip()
            cleaned = re.sub(r"[^\w\s']", "", text.lower()).strip()
            if text and not text.startswith("/") and cleaned not in ignore:
                return text
        return None

    def _load_default_model(self) -> None:
        checkpoints = list_checkpoints(self.checkpoint_dir)
        if checkpoints:
            self.select_model(str(checkpoints[0]["path"]))

    def list_models(self) -> list[dict[str, object]]:
        return list_checkpoints(self.checkpoint_dir)

    def select_model(self, checkpoint_path: str) -> dict[str, Any]:
        ckpt_resolved = Path(checkpoint_path).resolve()
        ckpt_dir_resolved = self.checkpoint_dir.resolve()
        if not ckpt_resolved.is_file() or not ckpt_resolved.is_relative_to(ckpt_dir_resolved):
            raise ValueError("Invalid checkpoint path: must be an existing file inside checkpoint_dir.")
        self.generator = LocalGenerator(ckpt_resolved)
        self.active_checkpoint = str(ckpt_resolved)
        return self.generator.metadata

    def get_status(self) -> dict[str, Any]:
        return {
            "hardware": get_hardware_info(),
            "active_checkpoint": self.active_checkpoint,
            "model_metadata": self.generator.metadata if self.generator else None,
            "available_models": self.list_models(),
            "training_logs": get_training_logs(self.checkpoint_dir),
            "fact_count": len(self.memory.list_facts()),
            "document_count": len(self.memory.list_documents()),
        }

    def _respond(
        self,
        reply: str,
        session_id: str,
        model_used: str,
        memories_used: list[dict[str, Any]] | None = None,
        documents_used: list[dict[str, Any]] | None = None,
        image_url: str | None = None,
        image_path: str | None = None,
    ) -> dict[str, Any]:
        self.memory.add_message("assistant", reply, session_id=session_id)
        payload: dict[str, Any] = {
            "reply": reply,
            "memories_used": memories_used or [],
            "documents_used": documents_used or [],
            "model_used": model_used,
        }
        if image_url:
            payload["image_url"] = image_url
        if image_path:
            payload["image_path"] = image_path
        return payload

    @staticmethod
    def _strip_code_fences(code: str) -> str:
        stripped = code.strip()
        fence_match = re.match(r"^```(?:python|py)?\s*\n?(.*?)\n?```$", stripped, flags=re.DOTALL | re.IGNORECASE)
        if fence_match:
            return fence_match.group(1).strip()
        if len(stripped) >= 2 and stripped.startswith("`") and stripped.endswith("`"):
            return stripped[1:-1].strip()
        return stripped

    def _run_python_chat(self, code: str, session_id: str) -> dict[str, Any]:
        cleaned = self._strip_code_fences(code)
        res = run_restricted_python(cleaned)
        reply = (
            f"[Python Sandbox]\n{res['output'] or '(no output)'}"
            if res["success"]
            else f"[Python Sandbox Error]\n{res['error']}"
        )
        return self._respond(reply, session_id, "python_sandbox")

    def _generate_image_chat(self, prompt: str, session_id: str) -> dict[str, Any]:
        if not prompt.strip():
            return self._respond(
                "Please provide an image prompt, e.g. `/image sunset gradient` or `plot 10, 20, 35, 50`.",
                session_id,
                "local_image_gen",
            )
        res = generate_local_image(prompt, output_dir=self.generated_images_dir)
        reply = (
            f"Generated local {res['kind']} image for '{res['prompt']}'.\n"
            f"Image URL: {res['image_url']}"
        )
        return self._respond(
            reply,
            session_id,
            "local_image_gen",
            image_url=res["image_url"],
            image_path=res["image_path"],
        )

    def _search_files_chat(self, query: str, session_id: str) -> dict[str, Any]:
        cleaned = query.strip(" ?.!\"'")
        if not cleaned:
            return self._respond(
                "Please provide a search term, e.g. `search files for Transformer`.",
                session_id,
                "local_file_search",
            )
        seen_paths: set[Path] = set()
        combined: list[dict[str, Any]] = []
        for root in (self.uploads_dir, Path(__file__).resolve().parents[1]):
            for hit in search_local_files(root, cleaned, max_results=10):
                resolved = Path(hit["path"]).resolve()
                if resolved not in seen_paths:
                    seen_paths.add(resolved)
                    combined.append(hit)
                if len(combined) >= 8:
                    break
            if len(combined) >= 8:
                break

        if not combined:
            return self._respond(
                f"No local files matched '{cleaned}'.",
                session_id,
                "local_file_search",
            )

        lines = []
        for item in combined:
            snippet = f" — {item['snippet']}" if item.get("snippet") else ""
            lines.append(f"- {item['file']}{snippet}")
        return self._respond(
            f"Local file matches for '{cleaned}':\n" + "\n".join(lines),
            session_id,
            "local_file_search",
        )

    def chat(
        self,
        user_message: str,
        session_id: str = "default",
        max_new_tokens: int = 80,
        temperature: float = 0.8,
    ) -> dict[str, Any]:
        msg = user_message.strip()
        if not msg:
            raise ValueError("Message cannot be empty.")

        self.memory.add_message("user", msg, session_id=session_id)

        # 1. Built-in local slash commands
        if msg == "/py" or msg.startswith("/py "):
            return self._run_python_chat(msg[3:].strip(), session_id)

        if msg == "/image" or msg.startswith("/image "):
            return self._generate_image_chat(msg[6:].strip(), session_id)

        if msg == "/math" or msg.startswith("/math "):
            math_expr = msg[5:].strip()
            ok, math_reply = safe_eval_math(math_expr)
            if ok:
                return self._respond(math_reply, session_id, "math_evaluator")
            return self._respond(
                "Please provide a valid math expression, e.g. `/math 25 * 4 + sqrt(144)`.",
                session_id,
                "math_evaluator",
            )

        if msg == "/search" or msg.startswith("/search "):
            return self._search_files_chat(msg[7:].strip(), session_id)

        if msg == "/remember" or msg.startswith("/remember "):
            fact_text = msg[9:].strip()
            if not fact_text:
                return self._respond(
                    "Please provide something to remember, e.g. `/remember My favorite language is Python`.",
                    session_id,
                    "memory_store",
                )
            fact_id = self.memory.add_fact("user_note", fact_text, category="notes")
            return self._respond(
                f"Saved to local memory (id={fact_id}): {fact_text}",
                session_id,
                "memory_store",
            )

        if msg == "/gpt" or msg.startswith("/gpt "):
            gpt_prompt = msg[4:].strip()
            if not gpt_prompt:
                return self._respond(
                    "Please provide a prompt for MiniGPT, e.g. `/gpt What is Personal AI?`.",
                    session_id,
                    "local_assistant",
                )
            if self.generator is not None:
                model_out = self.generator.generate(
                    f"User: {gpt_prompt}\nAssistant:",
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
                model_used = str(self.generator.metadata.get("model_name", "MiniGPT"))
                reply = f"[Local Model ({model_used})]\n{model_out or '(empty output)'}"
            else:
                model_used = "none"
                reply = "No trained MiniGPT checkpoint loaded yet. Train a model in the Training tab."
            return self._respond(reply, session_id, model_used)

        if msg == "/help":
            return self._respond(
                "I am Personal AI (100% local, zero external APIs). You can:\n"
                "- Chat naturally or ask questions about AI, ML, Transformers, and Python\n"
                "- Ask math questions naturally (e.g. 'what is 25 * 4 + 10?', 'calculate sqrt(144) + 8')\n"
                "- Teach me facts: 'My name is ...' or 'Remember ...' or `/remember <fact>`\n"
                "- Search local files ('search files for <query>') or uploaded documents\n"
                "- Run safe Python code with `/py <code>` or 'run python <code>'\n"
                "- Generate local PNG images/charts with `/image <prompt>`, 'generate an image ...', or 'plot ...'\n"
                "- Test raw MiniGPT text generation with `/gpt <prompt>`",
                session_id,
                "local_assistant",
            )

        # 2. Natural conversational intents (greetings, small talk, identity, thanks, farewells)
        user_name = self._get_user_name()
        greetings = {
            "hi", "hello", "hey", "howdy", "greetings",
            "good morning", "good afternoon", "good evening",
            "hi there", "hello there", "hey there", "yo",
        }
        lower_msg = re.sub(r"\s+", " ", msg.lower()).strip()
        clean_msg = re.sub(r"[^\w\s']", "", lower_msg).strip()

        if clean_msg in greetings:
            name_part = f", {user_name}" if user_name else ""
            return self._respond(
                f"Hello{name_part}! I'm Personal AI, your 100% local assistant. How can I help you today?",
                session_id,
                "local_assistant",
            )

        # Strip a leading greeting from compound messages like "Hi! Who are you?" or "Hello, my name is Bob"
        greeting_prefix = re.match(
            r"^(?:hi there|hello there|hey there|good morning|good afternoon|good evening|hello|howdy|greetings|hey|hi|yo)[,!.\s]+(.+)$",
            msg,
            flags=re.IGNORECASE,
        )
        effective_msg = greeting_prefix.group(1).strip() if greeting_prefix else msg
        lower_msg = re.sub(r"\s+", " ", effective_msg.lower()).strip()
        clean_msg = re.sub(r"[^\w\s']", "", lower_msg).strip()

        if clean_msg in {
            "how are you", "how are you doing", "hows it going", "how's it going",
            "whats up", "what's up", "how do you do",
        }:
            return self._respond(
                "I'm doing great and running smoothly on your local machine! What would you like to talk about or work on?",
                session_id,
                "local_assistant",
            )

        if clean_msg in {"thanks", "thank you", "thank you very much", "thanks a lot", "thx", "ty", "appreciate it"}:
            return self._respond(
                "You're welcome! Let me know if there's anything else I can help you with.",
                session_id,
                "local_assistant",
            )

        if clean_msg in {"bye", "goodbye", "good bye", "see you", "see ya", "good night", "goodnight"}:
            return self._respond(
                "Goodbye! Your local memory and files remain safely stored on your computer.",
                session_id,
                "local_assistant",
            )

        if clean_msg in {
            "who are you", "what are you", "what is your name",
            "whats your name", "what's your name", "tell me about yourself",
        }:
            return self._respond(
                "I am Personal AI, a 100% free, local assistant running privately on your computer with zero external APIs. "
                "I can chat naturally, solve math, remember personal facts, search local files and uploaded documents, "
                "answer AI/ML/Python questions, run safe Python code with /py, generate local images with /image, "
                "and run raw MiniGPT completions with /gpt.",
                session_id,
                "local_assistant",
            )

        if clean_msg in {"what can you do", "help", "help me", "commands", "what are your commands"}:
            return self._respond(
                "Here is what I can do locally on your machine:\n"
                "- Answer questions about AI, Machine Learning, Neural Networks, Transformers, and Python\n"
                "- Solve math expressions naturally (e.g. 'what is 25 * 4 + 10?', 'calculate sqrt(144) + 8')\n"
                "- Remember and recall personal facts ('My name is ...', 'Remember ...', 'What do you remember?')\n"
                "- Search local workspace files ('search files for ...') and uploaded TXT, CSV, Excel, and PDF documents\n"
                "- Run safe Python snippets via `/py <code>` or `run python <code>`\n"
                "- Generate local PNG images and charts via `/image <prompt>`, `generate an image ...`, or `plot ...`\n"
                "- Run raw MiniGPT text generation via `/gpt <prompt>`",
                session_id,
                "local_assistant",
            )

        # 3. Natural memory teaching & recall (including recent conversation history)
        name_match = re.match(
            r"^(?:(?:please|remember(?:\s+that)?|note(?:\s+that)?)\s+)*(?:my name is|call me)\s+([A-Za-z][A-Za-z\s\-']{0,40})$",
            effective_msg.strip(" .!"),
            flags=re.IGNORECASE,
        )
        if name_match:
            taught_name = " ".join(part.capitalize() for part in name_match.group(1).split())
            self._save_user_name(taught_name)
            return self._respond(
                f"Nice to meet you, {taught_name}! I'll remember your name.",
                session_id,
                "memory_store",
            )

        remember_match = re.match(
            r"^(?:please\s+)?(?:remember(?:\s+that)?|don't forget(?:\s+that)?|note(?:\s+that)?)\s+(.+)$",
            effective_msg,
            flags=re.IGNORECASE,
        )
        if remember_match:
            fact_text = remember_match.group(1).strip()
            fact_id = self.memory.add_fact("user_note", fact_text, category="notes")
            return self._respond(
                f"Got it, I'll remember that (id={fact_id}): {fact_text}",
                session_id,
                "memory_store",
            )

        if clean_msg in {
            "what is my name", "whats my name", "what's my name",
            "who am i", "do you know my name", "tell me my name",
        }:
            name_facts = [f for f in self.memory.list_facts() if f["fact_key"] == "user_name"]
            if name_facts:
                return self._respond(
                    f"Your name is {name_facts[0]['content']}.",
                    session_id,
                    "memory_store",
                    memories_used=name_facts[:1],
                )
            return self._respond(
                "I don't know your name yet. You can tell me by saying 'My name is ...'.",
                session_id,
                "memory_store",
            )

        if clean_msg in {
            "what do you remember", "what do you remember about me",
            "what do you know about me", "show my memories",
            "list my memories", "list memories", "my memories",
        }:
            all_facts = self.memory.list_facts()
            if all_facts:
                lines = "\n".join(f"- {f['content']}" for f in all_facts[:10])
                return self._respond(
                    f"Here is what I remember:\n{lines}",
                    session_id,
                    "memory_store",
                    memories_used=all_facts[:10],
                )
            return self._respond(
                "I don't have any saved memories yet. You can teach me by saying 'Remember ...' or `/remember ...`.",
                session_id,
                "memory_store",
            )

        history = self.memory.get_history(session_id=session_id, limit=12)
        if clean_msg in {
            "what did i just ask", "what was my last question",
            "what did we talk about", "repeat my last message",
        }:
            prev_turns = [h for h in history[:-1] if h.get("role") == "user"]
            if prev_turns:
                recent_list = "\n".join(f"- {t['content']}" for t in prev_turns[-3:])
                return self._respond(
                    f"Your recent messages in this session:\n{recent_list}",
                    session_id,
                    "memory_store",
                )
            return self._respond(
                "This is the start of our conversation — you haven't asked anything earlier in this session.",
                session_id,
                "memory_store",
            )

        # 3b. Natural Python execution trigger
        py_natural = re.match(
            r"^(?:run|execute)\s+python(?:\s+code)?[:\s]+(.+)$",
            effective_msg,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if py_natural:
            return self._run_python_chat(py_natural.group(1), session_id)

        # 3c. Natural local file search trigger
        file_search_match = re.match(
            r"^(?:search\s+(?:local\s+|workspace\s+)?files\s+(?:for\s+)?|find\s+(?:in\s+)?files\s+(?:for\s+)?)(.+)$",
            effective_msg,
            flags=re.IGNORECASE,
        )
        if file_search_match:
            return self._search_files_chat(file_search_match.group(1), session_id)

        file_find_in = re.match(
            r"^find\s+(.+?)\s+in\s+(?:local\s+|workspace\s+)?files$",
            effective_msg.strip(" ?.!" ),
            flags=re.IGNORECASE,
        )
        if file_find_in:
            return self._search_files_chat(file_find_in.group(1), session_id)

        # 3d. Natural local image/chart generation trigger
        chart_natural = re.match(
            r"^(?:(?:please\s+)?(?:generate|create|make|render|draw)\s+(?:an?\s+)?(?:(?:bar|pie|line|scatter)\s+)?(?:chart|graph|plot|histogram)\b|(?:plot|chart\s+of|graph\s+of)\s+)(.+)$",
            effective_msg,
            flags=re.IGNORECASE,
        )
        if chart_natural:
            return self._generate_image_chat(effective_msg.strip(" .!"), session_id)

        banner_natural = re.match(
            r"^(?:please\s+)?(?:generate|create|make|render)\s+(?:an?\s+)?banner\b(.+)$",
            effective_msg,
            flags=re.IGNORECASE,
        )
        if banner_natural:
            return self._generate_image_chat(f"banner {banner_natural.group(1).strip(' .!')}", session_id)

        img_natural = re.match(
            r"^(?:(?:please\s+)?(?:generate|create|make|render)\s+(?:an?\s+)?(?:image|picture|art)(?:\s+(?:of|for))?\s+|(?:please\s+)?draw\s+(?:an?\s+(?:image|picture)\s+(?:of\s+)?)?)(.+)$",
            effective_msg,
            flags=re.IGNORECASE,
        )
        if img_natural:
            return self._generate_image_chat(img_natural.group(1).strip(" .!"), session_id)

        # 3e. Natural safe AST-based math evaluator
        math_prefix = re.match(
            r"^(?:what\s+is|what's|whats|calculate|compute|eval|evaluate|solve|find)\s+(.+)$",
            effective_msg.strip(" ?!."),
            flags=re.IGNORECASE,
        )
        math_candidate = math_prefix.group(1).strip() if math_prefix else effective_msg.strip(" ?!.")
        is_math, math_reply = safe_eval_math(math_candidate)
        if is_math:
            return self._respond(math_reply, session_id, "math_evaluator")

        # Follow-up / pronoun resolution using recent conversation history
        is_followup = clean_msg in {
            "tell me more", "tell me more about it", "tell me more about that",
            "explain more", "more details", "elaborate", "can you explain that",
            "what about it",
        }
        rag_query = effective_msg
        if is_followup:
            prev_topic = self._recent_substantive_user_turn(history)
            if prev_topic:
                rag_query = prev_topic

        # 4. Local TF-IDF RAG over MemoryStore, uploaded documents, and knowledge_corpus.txt
        memories = self.memory.search_facts(rag_query, top_k=3)
        documents = self.memory.search_documents(rag_query, top_k=2)
        kb_matches = self._search_knowledge_base(rag_query, top_k=2)

        # If query has pronouns ("it"/"that"/"this") and yielded no match, augment with recent user topic
        if (
            not is_followup
            and re.search(r"\b(it|that|this)\b", clean_msg)
            and not (memories and memories[0]["score"] >= 0.15)
            and not (documents and documents[0]["score"] >= 0.12)
            and not (kb_matches and kb_matches[0]["score"] >= 0.15)
        ):
            prev_topic = self._recent_substantive_user_turn(history)
            if prev_topic:
                rag_query = f"{prev_topic} {effective_msg}"
                memories = self.memory.search_facts(rag_query, top_k=3)
                documents = self.memory.search_documents(rag_query, top_k=2)
                kb_matches = self._search_knowledge_base(rag_query, top_k=2)

        response_parts: list[str] = []
        used_memories: list[dict[str, Any]] = []
        used_documents: list[dict[str, Any]] = []

        matched_doc_keys = {f"doc:{d['filename']}" for d in documents if d.get("score", 0) >= 0.05}
        filtered_memories = [
            m for m in memories
            if m.get("score", 0) >= 0.15 and m.get("fact_key") not in matched_doc_keys
        ]

        if filtered_memories:
            used_memories = filtered_memories
            if len(filtered_memories) == 1:
                response_parts.append(f"From your saved memory: {filtered_memories[0]['content']}")
            else:
                mem_lines = "\n".join(f"- {m['content']}" for m in filtered_memories)
                response_parts.append(f"From your saved memories:\n{mem_lines}")

        doc_relevant = False
        if documents:
            top_doc = documents[0]
            q_tokens = {
                w for w in re.findall(r"[a-z0-9]{3,}", rag_query.lower())
                if w not in {"what", "when", "where", "which", "who", "how", "the", "and", "for", "from", "with", "that", "this", "does"}
            }
            doc_text_lower = f"{top_doc.get('filename', '')} {top_doc.get('content', '')}".lower()
            token_hits = sum(1 for tok in q_tokens if tok in doc_text_lower)
            doc_relevant = top_doc["score"] >= 0.12 or (top_doc["score"] > 0.0 and token_hits >= 2)

        if doc_relevant:
            used_documents = documents
            doc = documents[0]
            excerpt = self._extract_doc_snippet(doc, rag_query)
            response_parts.append(f"From your uploaded document '{doc['filename']}': {excerpt}")

        if kb_matches and kb_matches[0]["score"] >= 0.15:
            if is_followup and len(kb_matches) > 1 and kb_matches[1]["score"] >= 0.12:
                response_parts.append(
                    f"Building on '{kb_matches[0]['question']}': {kb_matches[0]['answer']}\n"
                    f"Related ({kb_matches[1]['question']}): {kb_matches[1]['answer']}"
                )
            else:
                response_parts.append(kb_matches[0]["answer"])

        if response_parts:
            reply = "\n\n".join(response_parts)
            return self._respond(
                reply,
                session_id,
                "local_rag",
                memories_used=used_memories,
                documents_used=used_documents,
            )

        # 5. Clean fallback when no local knowledge or memory matches
        fallback = (
            "I'm not sure about that yet. I run 100% locally with no external APIs, so I can best help with "
            "math, local file search, image generation, your saved memories, uploaded documents, and topics like AI, machine learning, Transformers, and Python.\n"
            "Try asking a question about those topics, teaching me with 'Remember ...', running Python with `/py <code>`, "
            "generating an image with `/image <prompt>`, or testing raw MiniGPT generation with `/gpt <prompt>`."
        )
        return self._respond(fallback, session_id, "local_assistant")

    def upload_and_analyze(self, filename: str, content_bytes: bytes) -> dict[str, Any]:
        safe_name = Path(filename).name
        if not safe_name or safe_name in {".", ".."}:
            raise ValueError("Invalid upload filename.")
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_UPLOAD_EXTS:
            raise ValueError(
                f"Unsupported file extension: {ext}. Allowed: {sorted(SUPPORTED_UPLOAD_EXTS)}"
            )
        dest = self.uploads_dir / safe_name
        dest.write_bytes(content_bytes)
        return workflow_ingest_document(self.memory, dest)

    def run_python_task(self, code: str) -> dict[str, Any]:
        return run_restricted_python(code)

    def search_workspace_files(self, query: str, root_dir: str | Path | None = None) -> list[dict[str, Any]]:
        target = Path(root_dir) if root_dir else Path(__file__).resolve().parents[1]
        return search_local_files(target, query)

    def run_workflow(self, workflow_name: str, file_path: str | None = None) -> dict[str, Any]:
        if workflow_name == "memory_digest":
            return workflow_memory_digest(self.memory)
        if workflow_name == "ingest_document" and file_path:
            return workflow_ingest_document(self.memory, file_path)
        if workflow_name == "excel_report" and file_path:
            return workflow_excel_report(self.memory, file_path)
        raise ValueError(f"Unknown or incomplete workflow request: {workflow_name}")

    def train_local_model(
        self,
        corpus_text: str | None = None,
        max_iters: int = 120,
        tokenizer_type: str = "char",
        version: str = "v1",
        fine_tune: bool = False,
    ) -> dict[str, Any]:
        cfg = TrainConfig(
            max_iters=max_iters,
            tokenizer_type=tokenizer_type,
            version=version,
            checkpoint_dir=str(self.checkpoint_dir),
        )
        fine_tune_from = self.active_checkpoint if fine_tune and self.active_checkpoint else None
        result = train_model(
            corpus_text=corpus_text,
            config=cfg,
            fine_tune_from=fine_tune_from,
        )
        self.select_model(str(result["checkpoint_path"]))
        return result
