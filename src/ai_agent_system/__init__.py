"""AI Agent Automation System — Meta-Agent Factory & Pluggable RAG Framework."""

from .factory import APPROVED_TOOL_NAMES, MAX_AGENTS, MAX_SPAWN_DEPTH, AgentBlueprint, AgentFactory
from .knowledge import SimpleRAG, chunk_text, cosine_top_k, keyword_retrieve, normalize_vectors
from .orchestrator import MetaOrchestrator

__all__ = [
    "APPROVED_TOOL_NAMES",
    "MAX_AGENTS",
    "MAX_SPAWN_DEPTH",
    "AgentBlueprint",
    "AgentFactory",
    "MetaOrchestrator",
    "SimpleRAG",
    "chunk_text",
    "cosine_top_k",
    "keyword_retrieve",
    "normalize_vectors",
]

__version__ = "2.0.0"
