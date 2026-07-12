"""
agent-memory — long-term memory for LLM agents.

Three memory types (episodic / semantic / procedural), a vector-search store
with zero-dependency and sentence-transformers backends, and the five memory
operations exposed as agent-callable tools ("memory-as-tools").
"""

from __future__ import annotations

from .agent import AgentTurn, MemoryAgent
from .config import Config, load_config
from .memory_types import (
    EpisodicMemory,
    Memory,
    MemoryType,
    ProceduralMemory,
    SemanticMemory,
)
from .store import (
    HashingEmbedder,
    MemoryStore,
    SentenceTransformerEmbedder,
    build_embedder,
)
from .tools import TOOL_SCHEMAS, MemoryTools

__version__ = "0.1.0"

__all__ = [
    "AgentTurn",
    "MemoryAgent",
    "Config",
    "load_config",
    "Memory",
    "MemoryType",
    "EpisodicMemory",
    "SemanticMemory",
    "ProceduralMemory",
    "MemoryStore",
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "build_embedder",
    "MemoryTools",
    "TOOL_SCHEMAS",
]
