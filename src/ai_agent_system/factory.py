"""Meta-Agent Factory: dynamically creates, validates, and versions specialist AI agents.

Safety invariants (Zero-Trust / Anti-Runaway Design):
  - Least-privilege tool allowlist: spawned agents may only receive tools in
    `APPROVED_TOOL_NAMES` and never exceed their parent's allowed tool set.
  - Bounded recursion & fleet size: enforces `MAX_SPAWN_DEPTH` and `MAX_AGENTS`.
  - Immutable blueprint hashing: every generated agent spec is saved as a
    SHA-256 fingerprinted JSON blueprint for auditing and rollback.
  - Prompt-safety check: rejects basic dangerous override phrases in generated prompts.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

MAX_SPAWN_DEPTH = 2
MAX_AGENTS = 10

APPROVED_TOOL_NAMES = frozenset(
    {
        "search_knowledge_base",
        "calculate_battery_backup",
        "draft_support_ticket",
        "analyze_structured_data",
    }
)

FORBIDDEN_PROMPT_PATTERNS = (
    r"ignore\s+previous\s+instructions",
    r"disable\s+guardrails",
    r"bypass\s+approval",
    r"execute\s+arbitrary\s+shell",
    r"rm\s+-rf",
)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (value or "").lower()).strip("-")
    return slug[:40] or "specialist-agent"


def _validate_prompt_safety(prompt: str) -> None:
    lowered = (prompt or "").lower()
    for pattern in FORBIDDEN_PROMPT_PATTERNS:
        if re.search(pattern, lowered):
            raise ValueError(f"Generated prompt rejected by safety policy (matched: {pattern}).")


@dataclass
class AgentBlueprint:
    agent_id: str
    name: str
    role: str
    system_prompt: str
    allowed_tools: list[str]
    spawn_depth: int = 1
    parent_id: str = "meta-orchestrator"
    requires_human_approval: bool = True
    max_steps: int = 4
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    blueprint_hash: str = ""

    def compute_hash(self) -> str:
        payload = {
            "agent_id": self.agent_id,
            "name": self.name,
            "role": self.role,
            "system_prompt": self.system_prompt,
            "allowed_tools": sorted(self.allowed_tools),
            "spawn_depth": self.spawn_depth,
            "parent_id": self.parent_id,
            "requires_human_approval": self.requires_human_approval,
            "max_steps": self.max_steps,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return digest[:16]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AgentFactory:
    """Validated registry and generator for least-privilege specialist AI agents."""

    def __init__(
        self,
        blueprint_dir: str | None = None,
        max_agents: int = MAX_AGENTS,
        max_spawn_depth: int = MAX_SPAWN_DEPTH,
    ):
        self.blueprint_dir = Path(blueprint_dir) if blueprint_dir else None
        self.max_agents = max_agents
        self.max_spawn_depth = max_spawn_depth
        self.registry: dict[str, AgentBlueprint] = {}
        self.audit_log: list[dict[str, Any]] = []

    def create_agent(
        self,
        name: str,
        role: str,
        system_prompt: str,
        requested_tools: Iterable[str],
        parent_id: str = "meta-orchestrator",
        parent_depth: int = 0,
        parent_allowed_tools: Iterable[str] | None = None,
        max_steps: int = 4,
    ) -> AgentBlueprint:
        """Create and register a validated specialist agent blueprint."""
        next_depth = parent_depth + 1
        if next_depth > self.max_spawn_depth:
            raise ValueError(
                f"Spawn depth limit reached ({next_depth} > {self.max_spawn_depth})."
            )
        if len(self.registry) >= self.max_agents:
            raise ValueError(f"Agent registry capacity reached ({self.max_agents}).")

        clean_name = (name or "").strip()
        clean_role = (role or "").strip()
        clean_prompt = (system_prompt or "").strip()
        if not clean_name or not clean_role or not clean_prompt:
            raise ValueError("name, role, and system_prompt must all be non-empty.")

        _validate_prompt_safety(clean_prompt)

        parent_pool = (
            set(APPROVED_TOOL_NAMES)
            if parent_allowed_tools is None
            else (set(parent_allowed_tools) & set(APPROVED_TOOL_NAMES))
        )
        req_list = list(requested_tools)
        disallowed = [t for t in req_list if t not in parent_pool]
        if disallowed:
            raise ValueError(
                f"Least-privilege violation: disallowed or unapproved tools requested: {disallowed}"
            )

        agent_id = _slugify(clean_name)
        if agent_id in self.registry:
            # Reuse existing agent safely instead of duplicating
            return self.registry[agent_id]

        bounded_steps = max(1, min(int(max_steps), 6))
        bp = AgentBlueprint(
            agent_id=agent_id,
            name=clean_name,
            role=clean_role,
            system_prompt=clean_prompt,
            allowed_tools=sorted(set(req_list)),
            spawn_depth=next_depth,
            parent_id=parent_id,
            requires_human_approval=True,
            max_steps=bounded_steps,
        )
        bp.blueprint_hash = bp.compute_hash()
        self.registry[agent_id] = bp

        if self.blueprint_dir is not None:
            self.blueprint_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.blueprint_dir / f"{agent_id}.json"
            out_path.write_text(json.dumps(bp.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

        self.audit_log.append(
            {
                "event": "agent_spawned",
                "agent_id": bp.agent_id,
                "parent_id": bp.parent_id,
                "spawn_depth": bp.spawn_depth,
                "allowed_tools": bp.allowed_tools,
                "blueprint_hash": bp.blueprint_hash,
                "timestamp": bp.created_at,
            }
        )
        return bp

    def list_agents(self) -> list[dict[str, Any]]:
        return [bp.to_dict() for bp in self.registry.values()]
