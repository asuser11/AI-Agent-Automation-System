"""Grounded Python tools exposed to the Technical Support AI Agent."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from rag_engine import SimpleRAG

# Global RAG reference initialized by the agent
_rag_instance: SimpleRAG | None = None
_min_score: float = 0.45


def bind_rag(rag: SimpleRAG, min_score: float = 0.45) -> None:
    """Attach an initialized RAG engine and confidence threshold to the tool layer."""
    global _rag_instance, _min_score
    _rag_instance = rag
    _min_score = min_score


def search_knowledge_base(query: str) -> dict[str, Any]:
    """Search technical product manuals for specifications, error codes, or warranty info."""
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
    """Draft a structured support escalation ticket (human-in-the-loop; does not auto-submit)."""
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


TOOL_REGISTRY = {
    "search_knowledge_base": search_knowledge_base,
    "calculate_battery_backup": calculate_battery_backup,
    "draft_support_ticket": draft_support_ticket,
}
