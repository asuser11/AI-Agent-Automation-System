"""Grounded tools and capability registry shared by the Meta-Orchestrator and spawned agents."""

from __future__ import annotations

import csv
import io
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from .factory import AgentFactory
from .knowledge import SimpleRAG

# Runtime bindings initialized by the orchestrator
_rag_instance: SimpleRAG | None = None
_min_score: float = 0.45
_factory_instance: AgentFactory | None = None


def bind_rag(rag: SimpleRAG | None, min_score: float = 0.45) -> None:
    """Attach an initialized pluggable RAG engine and threshold to the tool layer."""
    global _rag_instance, _min_score
    _rag_instance = rag
    _min_score = min_score


def bind_factory(factory: AgentFactory | None) -> None:
    """Attach the Meta-Agent Factory so the orchestrator can spawn specialist agents."""
    global _factory_instance
    _factory_instance = factory


def search_knowledge_base(query: str) -> dict[str, Any]:
    """Search plugged-in technical documents/manuals using RAG or offline fallback."""
    if not (query or "").strip():
        return {"status": "error", "message": "Query must be a non-empty string.", "matches": []}
    if _rag_instance is None:
        return {"status": "error", "message": "Knowledge base not initialized.", "matches": []}

    matches = _rag_instance.retrieve(query.strip(), top_k=3, min_score=_min_score)
    if not matches:
        return {"status": "no_match", "matches": []}

    return {"status": "ok", "matches": matches}


def calculate_battery_backup(battery_kwh: float, load_watts: float, efficiency: float = 0.90) -> dict[str, Any]:
    """Estimate backup duration in hours for a Li-Ion battery given capacity (kWh) and load (W)."""
    if battery_kwh <= 0 or load_watts <= 0:
        return {"status": "error", "message": "battery_kwh and load_watts must be positive numbers."}
    if efficiency <= 0 or efficiency > 1.0:
        return {"status": "error", "message": "efficiency must be in the range (0, 1.0]."}

    usable_wh = battery_kwh * 1000.0 * efficiency
    hours = round(usable_wh / load_watts, 2)
    return {
        "status": "ok",
        "battery_kwh": float(battery_kwh),
        "load_watts": float(load_watts),
        "efficiency": float(efficiency),
        "estimated_backup_hours": hours,
    }


def draft_support_ticket(customer_issue: str, error_code: str = "", severity: str = "medium") -> dict[str, Any]:
    """Draft a structured support escalation ticket (human-in-the-loop; never auto-submits)."""
    issue = (customer_issue or "").strip()
    if not issue:
        return {"status": "error", "message": "customer_issue must be non-empty."}

    allowed_severity = {"low", "medium", "high", "critical"}
    sev = severity.strip().lower() if severity else "medium"
    if sev not in allowed_severity:
        sev = "medium"

    queue = "Hardware-Safety" if sev in {"high", "critical"} else "Technical-Support-L2"
    ticket_id = f"DRAFT-{uuid.uuid4().hex[:8].upper()}"
    return {
        "status": "draft",
        "requires_human_approval": True,
        "ticket_id": ticket_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "severity": sev,
        "assigned_queue": queue,
        "error_code": (error_code or "").strip().upper() or "N/A",
        "summary": issue[:300],
    }


def analyze_structured_data(raw_data: str, fmt: str = "csv") -> dict[str, Any]:
    """Read-only summary profiler for small CSV or JSON datasets (Data Ops utility)."""
    text = (raw_data or "").strip()
    if not text:
        return {"status": "error", "message": "raw_data must be non-empty."}

    mode = (fmt or "csv").strip().lower()
    if mode == "json":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            return {"status": "error", "message": f"Invalid JSON: {exc}"}
        if isinstance(parsed, list):
            keys = sorted({k for row in parsed if isinstance(row, dict) for k in row.keys()})
            return {"status": "ok", "format": "json", "rows": len(parsed), "columns": keys}
        if isinstance(parsed, dict):
            return {"status": "ok", "format": "json", "rows": 1, "columns": sorted(parsed.keys())}
        return {"status": "ok", "format": "json", "type": type(parsed).__name__}

    if mode == "csv":
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
        return {
            "status": "ok",
            "format": "csv",
            "rows": len(rows),
            "columns": list(reader.fieldnames or []),
            "missing_cells": sum(1 for r in rows for v in r.values() if v is None or not str(v).strip()),
        }

    return {"status": "error", "message": f"Unsupported format '{fmt}'. Use 'csv' or 'json'."}


def create_specialist_agent(
    name: str,
    role: str,
    system_prompt: str,
    requested_tools: list[str],
) -> dict[str, Any]:
    """Meta-tool allowing the orchestrator to spawn a validated, least-privilege specialist agent."""
    if _factory_instance is None:
        return {"status": "error", "message": "AgentFactory not initialized."}
    try:
        bp = _factory_instance.create_agent(
            name=name,
            role=role,
            system_prompt=system_prompt,
            requested_tools=requested_tools,
        )
        return {"status": "ok", "agent": bp.to_dict()}
    except ValueError as exc:
        return {"status": "rejected", "message": str(exc)}


TOOL_REGISTRY = {
    "search_knowledge_base": search_knowledge_base,
    "calculate_battery_backup": calculate_battery_backup,
    "draft_support_ticket": draft_support_ticket,
    "analyze_structured_data": analyze_structured_data,
    "create_specialist_agent": create_specialist_agent,
}
