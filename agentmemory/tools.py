"""
Memory-as-tools — the five memory operations exposed as agent-callable tools.

This module is the whole point of the "agentic memory" framing. Instead of a
memory system that silently reads/writes behind the agent's back, we expose the
five operations as *tools the agent can choose to call*, each with a clear
docstring and a JSON schema. This "memory operations as tools" pattern is
straight from the 2026 agent-memory research: it makes memory an explicit,
inspectable action the model takes ("I should remember that", "let me recall
what I know about X") rather than hidden plumbing. It also drops cleanly into
any tool-calling loop (OpenAI/Anthropic/Groq function-calling formats).

Each tool:
  - takes plain JSON-friendly arguments (strings, ints, lists),
  - returns a plain dict (easy to feed back to the model),
  - is documented so a model reading the schema knows when to call it.

`MemoryTools` binds the tools to a specific MemoryStore. `TOOL_SCHEMAS` is the
list of function schemas you'd hand to a tool-calling API.
"""

from __future__ import annotations

from typing import Any

from .memory_types import Memory, MemoryType
from .store import MemoryStore


class MemoryTools:
    """Binds the five memory operations to a store as callable tools."""

    def __init__(self, store: MemoryStore, config=None):
        self.store = store
        self.config = config

    # --- tool 1: store_memory ------------------------------------------- #
    def store_memory(
        self,
        text: str,
        mem_type: str = "episodic",
        timestamp: int = 0,
        salience: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Store a new memory. Call this when the user tells you something worth
        remembering later: an event (episodic), a stable fact/preference
        (semantic), or a rule to follow next time (procedural).

        Args:
            text: the natural-language memory to store.
            mem_type: one of "episodic" | "semantic" | "procedural".
            timestamp: integer clock value for when this happened (caller-supplied).
            salience: importance 0..1+; higher survives pruning and ranks higher.
            metadata: optional free-form dict (e.g. {"session": 1}).

        Returns: {"memory_id": <id>, "stored": True}
        """
        mem = Memory(
            text=text,
            mem_type=MemoryType(mem_type),
            timestamp=timestamp,
            salience=salience,
            metadata=metadata or {},
        )
        self.store.add(mem)
        return {"memory_id": mem.memory_id, "stored": True}

    # --- tool 2: retrieve_memories -------------------------------------- #
    def retrieve_memories(
        self,
        query: str,
        k: int = 3,
        mem_type: str | None = None,
        now: int | None = None,
    ) -> dict[str, Any]:
        """
        Retrieve the memories most relevant to a query. Call this before
        answering, to recall what you already know about the user or topic.

        Args:
            query: what you want to remember about (a topic, question, or the
                   user's latest message).
            k: how many memories to return.
            mem_type: optionally restrict to one type.
            now: optional current clock value; if given, recent memories rank higher.

        Returns: {"memories": [{"memory_id", "text", "mem_type", "salience"}...]}
        """
        mt = MemoryType(mem_type) if mem_type else None
        hits = self.store.retrieve(query, k=k, mem_type=mt, now=now)
        return {
            "memories": [
                {
                    "memory_id": m.memory_id,
                    "text": m.text,
                    "mem_type": m.mem_type.value,
                    "salience": m.salience,
                }
                for m in hits
            ]
        }

    # --- tool 3: update_memory ------------------------------------------ #
    def update_memory(
        self,
        memory_id: str,
        text: str | None = None,
        salience: float | None = None,
        timestamp: int | None = None,
    ) -> dict[str, Any]:
        """
        Update an existing memory. Call this when something you already stored
        has changed (e.g. the user changed a preference), instead of storing a
        contradictory duplicate.

        Returns: {"memory_id": <id>, "updated": True} or {"error": ...}.
        """
        try:
            self.store.update(
                memory_id, text=text, salience=salience, timestamp=timestamp
            )
            return {"memory_id": memory_id, "updated": True}
        except KeyError as exc:
            return {"error": str(exc), "updated": False}

    # --- tool 4: summarize_memories ------------------------------------- #
    def summarize_memories(
        self,
        memory_ids: list[str],
        into_type: str = "semantic",
        now: int = 0,
        replace: bool = False,
    ) -> dict[str, Any]:
        """
        Consolidate several memories into one distilled memory. Call this to
        turn a pile of related episodic memories into a single stable semantic
        fact (the "sleep-time" consolidation step). Uses an LLM if configured,
        else a deterministic offline join.

        Returns: {"memory_id": <new id>, "text": <summary>}
        """
        try:
            summary = self.store.summarize(
                memory_ids,
                into_type=MemoryType(into_type),
                now=now,
                config=self.config,
                replace=replace,
            )
            return {"memory_id": summary.memory_id, "text": summary.text}
        except KeyError as exc:
            return {"error": str(exc)}

    # --- tool 5: discard_memory ----------------------------------------- #
    def discard_memory(self, memory_id: str) -> dict[str, Any]:
        """
        Forget a memory by id. Call this when a memory is wrong, outdated, or
        the user asks you to forget something.

        Returns: {"memory_id": <id>, "discarded": True|False}
        """
        existed = self.store.discard(memory_id)
        return {"memory_id": memory_id, "discarded": existed}

    # --- dispatch: run a tool call by name ------------------------------ #
    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """
        Dispatch a tool call by name — the shape a tool-calling loop uses:
        the model emits {"name": ..., "arguments": {...}} and you route it here.
        """
        fn = getattr(self, name, None)
        if fn is None or name not in _TOOL_NAMES:
            return {"error": f"unknown tool {name!r}"}
        return fn(**arguments)


_TOOL_NAMES = {
    "store_memory",
    "retrieve_memories",
    "update_memory",
    "summarize_memories",
    "discard_memory",
}


# JSON-schema descriptions of each tool, in the shape a tool-calling API expects
# (OpenAI/Groq "tools" format). Hand these to the model so it knows how to call
# memory. Kept in one place so the schema and the implementation stay in sync.
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "store_memory",
            "description": (
                "Store a new long-term memory: an event (episodic), a stable "
                "fact/preference (semantic), or a rule to follow next time "
                "(procedural)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The memory to store."},
                    "mem_type": {
                        "type": "string",
                        "enum": ["episodic", "semantic", "procedural"],
                        "description": "Which memory store this belongs to.",
                    },
                    "timestamp": {
                        "type": "integer",
                        "description": "Caller-supplied clock value for the event.",
                    },
                    "salience": {
                        "type": "number",
                        "description": "Importance 0..1+; higher ranks/survives.",
                    },
                    "metadata": {
                        "type": "object",
                        "description": "Optional free-form tags.",
                    },
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_memories",
            "description": (
                "Recall the memories most relevant to a query. Call before "
                "answering to use what you already know."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to recall about."},
                    "k": {"type": "integer", "description": "How many to return."},
                    "mem_type": {
                        "type": "string",
                        "enum": ["episodic", "semantic", "procedural"],
                        "description": "Optionally restrict to one type.",
                    },
                    "now": {
                        "type": "integer",
                        "description": "Current clock; recent memories rank higher.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_memory",
            "description": (
                "Update an existing memory when a stored fact has changed, "
                "instead of storing a contradictory duplicate."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string"},
                    "text": {"type": "string"},
                    "salience": {"type": "number"},
                    "timestamp": {"type": "integer"},
                },
                "required": ["memory_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_memories",
            "description": (
                "Consolidate several memories into one distilled memory "
                "(the sleep-time consolidation step)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "into_type": {
                        "type": "string",
                        "enum": ["episodic", "semantic", "procedural"],
                    },
                    "now": {"type": "integer"},
                    "replace": {
                        "type": "boolean",
                        "description": "If true, discard the source memories.",
                    },
                },
                "required": ["memory_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "discard_memory",
            "description": "Forget a memory by id (wrong, outdated, or asked to forget).",
            "parameters": {
                "type": "object",
                "properties": {"memory_id": {"type": "string"}},
                "required": ["memory_id"],
            },
        },
    },
]
