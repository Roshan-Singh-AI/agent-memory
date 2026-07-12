"""
Memory types — the three kinds of long-term memory an agent needs.

The taxonomy comes straight from cognitive science and the 2026 agent-memory
literature. An agent that only keeps the current chat window "forgets everything
between sessions"; giving it these three stores is what makes it feel like it
*remembers you*.

  - EPISODIC   : specific past events / interactions. "On day 1 the user asked
                 me to book a flight to Tokyo." Time-stamped, concrete, plentiful.
  - SEMANTIC   : distilled, stable facts and preferences. "The user prefers
                 window seats." No single timestamp owns it — it's knowledge.
  - PROCEDURAL : learned how-to / rules the agent should follow next time.
                 "When booking flights for this user, always check baggage fees."

All three subclass one `Memory` base so the store can treat them uniformly
(add / retrieve / rank) while callers still get a clear, typed object.

IMPORTANT: timestamps are passed IN as integers (a logical clock, or a unix
epoch you supply). We never call datetime.now() — that keeps the whole library
deterministic and testable, and lets the demo replay "sessions" at fixed times.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MemoryType(str, Enum):
    """The three memory kinds. `str` mixin makes them JSON-serializable as-is."""

    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"


def _new_id() -> str:
    """A short unique id. uuid4 is random but not time-based, so it stays
    deterministic-friendly (no wall clock) while remaining collision-safe."""
    return uuid.uuid4().hex[:12]


@dataclass
class Memory:
    """
    Base memory record. Every memory — whatever its type — has these fields.

    Fields
    ------
    text       : the natural-language content the agent will read back.
    mem_type   : which of the three stores this belongs to.
    timestamp  : an integer clock value PASSED IN by the caller (logical or unix).
    memory_id  : stable unique id (used for update / discard).
    metadata   : free-form dict (e.g. {"session": 1, "topic": "travel"}).
    salience   : how important/strong this memory is. Retrieval blends similarity
                 with salience so "important" memories surface more easily and
                 weak ones can be discarded during consolidation. Range ~0..1+.
    """

    text: str
    mem_type: MemoryType = MemoryType.EPISODIC
    timestamp: int = 0
    memory_id: str = field(default_factory=_new_id)
    metadata: dict[str, Any] = field(default_factory=dict)
    salience: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Plain dict for JSON persistence."""
        return {
            "memory_id": self.memory_id,
            "text": self.text,
            "mem_type": self.mem_type.value,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "salience": self.salience,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Memory":
        """Rebuild the right subclass from a persisted dict."""
        mem_type = MemoryType(d["mem_type"])
        klass = _TYPE_TO_CLASS.get(mem_type, Memory)
        return klass(
            text=d["text"],
            mem_type=mem_type,
            timestamp=int(d.get("timestamp", 0)),
            memory_id=d.get("memory_id", _new_id()),
            metadata=dict(d.get("metadata", {})),
            salience=float(d.get("salience", 1.0)),
        )


# The three concrete types are thin subclasses. They exist so calling code and
# tests can be explicit ("this is a SemanticMemory") and so each can carry a
# sensible default mem_type; the store treats them all as `Memory`.


@dataclass
class EpisodicMemory(Memory):
    """A specific, time-stamped event or interaction."""

    mem_type: MemoryType = MemoryType.EPISODIC


@dataclass
class SemanticMemory(Memory):
    """A distilled, stable fact or preference about the user/world."""

    mem_type: MemoryType = MemoryType.SEMANTIC


@dataclass
class ProceduralMemory(Memory):
    """A learned rule / how-to the agent should apply next time."""

    mem_type: MemoryType = MemoryType.PROCEDURAL


_TYPE_TO_CLASS: dict[MemoryType, type[Memory]] = {
    MemoryType.EPISODIC: EpisodicMemory,
    MemoryType.SEMANTIC: SemanticMemory,
    MemoryType.PROCEDURAL: ProceduralMemory,
}
