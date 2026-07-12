"""
Tests for the three memory types and (de)serialization.
"""

from __future__ import annotations

from agentmemory.memory_types import (
    EpisodicMemory,
    Memory,
    MemoryType,
    ProceduralMemory,
    SemanticMemory,
)


def test_three_types_have_correct_default_type():
    assert EpisodicMemory("x").mem_type == MemoryType.EPISODIC
    assert SemanticMemory("x").mem_type == MemoryType.SEMANTIC
    assert ProceduralMemory("x").mem_type == MemoryType.PROCEDURAL


def test_memory_gets_unique_ids():
    a = Memory("a", timestamp=1)
    b = Memory("b", timestamp=1)
    assert a.memory_id != b.memory_id
    assert len(a.memory_id) == 12


def test_timestamp_is_passed_in_not_generated():
    """We never call datetime.now(); the caller owns the clock. Default is 0."""
    assert Memory("x").timestamp == 0
    assert Memory("x", timestamp=42).timestamp == 42


def test_to_dict_and_from_dict_round_trip():
    m = SemanticMemory(
        "user prefers window seats",
        timestamp=7,
        metadata={"session": 1},
        salience=0.8,
    )
    d = m.to_dict()
    assert d["mem_type"] == "semantic"
    restored = Memory.from_dict(d)
    assert isinstance(restored, SemanticMemory)
    assert restored.text == m.text
    assert restored.timestamp == 7
    assert restored.metadata == {"session": 1}
    assert restored.salience == 0.8
    assert restored.memory_id == m.memory_id


def test_from_dict_selects_correct_subclass():
    for mem_type, klass in [
        (MemoryType.EPISODIC, EpisodicMemory),
        (MemoryType.SEMANTIC, SemanticMemory),
        (MemoryType.PROCEDURAL, ProceduralMemory),
    ]:
        d = {"text": "t", "mem_type": mem_type.value, "timestamp": 1}
        assert isinstance(Memory.from_dict(d), klass)


def test_memory_type_is_json_friendly_string():
    # str-mixin enum: the value serializes cleanly.
    assert MemoryType.PROCEDURAL.value == "procedural"
    assert MemoryType("procedural") == MemoryType.PROCEDURAL
