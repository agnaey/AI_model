"""Entry point for the Personal AI project (100% free, open-source, local)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure repository root is on sys.path when invoked as `python personal_ai/main.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from personal_ai.assistant.engine import PersonalAssistant
from personal_ai.environment.device import get_hardware_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Personal AI — 100% Local AI CLI")
    parser.add_argument(
        "command",
        nargs="?",
        default="status",
        choices=["status", "train", "ask"],
        help="Action to run (default: status)",
    )
    parser.add_argument("--prompt", default="What is Personal AI?", help="Prompt for 'ask'")
    parser.add_argument("--iters", type=int, default=120, help="Training iterations")
    parser.add_argument("--version", default="v1", help="Model version tag")
    args = parser.parse_args()

    if args.command == "status":
        hw = get_hardware_info()
        print("Personal AI — 100% Local Status")
        for k, v in hw.items():
            print(f"  {k}: {v}")
        assistant = PersonalAssistant()
        print(f"  available_models: {len(assistant.list_models())}")
        return

    assistant = PersonalAssistant()
    if args.command == "train":
        res = assistant.train_local_model(max_iters=args.iters, version=args.version)
        print("Training complete:", res["checkpoint_path"])
        print("Final metrics:", res["final_metrics"])
    elif args.command == "ask":
        res = assistant.chat(args.prompt)
        print(res["reply"])


if __name__ == "__main__":
    main()
