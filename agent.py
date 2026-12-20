"""CLI entry point for the AI Agent Automation System.

Examples:
    python agent.py --offline
    python agent.py --offline --query "Error E04 overload fault; draft an escalation ticket"
    python agent.py  # Live Gemini mode (requires GEMINI_API_KEY in .env)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_agent_system import MetaOrchestrator

# Backwards-compatible alias
SupportAgent = MetaOrchestrator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Agent Automation System (Meta-Agent Orchestrator)")
    parser.add_argument("--offline", action="store_true", help="Run offline deterministic mode (no API key)")
    parser.add_argument("--data-dir", type=str, default="data", help="Knowledge base directory (default: data)")
    parser.add_argument("--blueprint-dir", type=str, default="blueprints", help="Directory for saved agent blueprints")
    parser.add_argument("--query", type=str, default=None, help="Execute a single task and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    orchestrator = MetaOrchestrator(
        data_dir=args.data_dir,
        blueprint_dir=args.blueprint_dir,
        offline=args.offline,
    )

    if args.query is not None:
        print(json.dumps(orchestrator.run(args.query), indent=2, ensure_ascii=False))
        return

    print("\nCommands: 'agents' (list spawned blueprints) | 'audit' (view spawn log) | 'exit'\n")
    while True:
        q = input("User > ")
        cmd = q.strip().lower()
        if cmd in {"exit", "quit"}:
            break
        if cmd == "agents":
            print(json.dumps(orchestrator.factory.list_agents(), indent=2, ensure_ascii=False))
            continue
        if cmd == "audit":
            print(json.dumps(orchestrator.factory.audit_log, indent=2, ensure_ascii=False))
            continue
        output = orchestrator.run(q)
        print("\n--- Structured Output ---")
        print(json.dumps(output, indent=2, ensure_ascii=False))
        print("-------------------------\n")


if __name__ == "__main__":
    main()
