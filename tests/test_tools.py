"""
Tests for the memory-as-tools layer: the five operations exposed as
agent-callable tools, plus the dispatch-by-name path and the schemas.
All offline (summarize uses the deterministic fallback).
"""

from __future__ import annotations

from agentmemory.memory_types import MemoryType
from agentmemory.store import MemoryStore
from agentmemory.tools import TOOL_SCHEMAS, MemoryTools


def make_tools() -> MemoryTools:
    return MemoryTools(MemoryStore())


def test_store_memory_tool():
    tools = make_tools()
    res = tools.store_memory("I prefer aisle seats", mem_type="semantic", timestamp=1)
    assert res["stored"] is True
    assert "memory_id" in res
    assert len(tools.store) == 1


def test_retrieve_memories_tool():
    tools = make_tools()
    tools.store_memory("The user prefers window seats", mem_type="semantic", timestamp=1)
    tools.store_memory("The user visited Tokyo", mem_type="episodic", timestamp=2)
    res = tools.retrieve_memories("which seat on the plane", k=2)
    assert "memories" in res
    assert res["memories"], "expected at least one recalled memory"
    assert "window" in res["memories"][0]["text"].lower()


def test_retrieve_memories_type_filter():
    tools = make_tools()
    tools.store_memory("episodic thing", mem_type="episodic", timestamp=1)
    tools.store_memory("semantic thing", mem_type="semantic", timestamp=2)
    res = tools.retrieve_memories("thing", k=5, mem_type="semantic")
    assert all(m["mem_type"] == "semantic" for m in res["memories"])


def test_update_memory_tool():
    tools = make_tools()
    stored = tools.store_memory("old fact", timestamp=1)
    mid = stored["memory_id"]
    res = tools.update_memory(mid, text="new fact")
    assert res["updated"] is True
    assert tools.store.get(mid).text == "new fact"


def test_update_memory_unknown_id_returns_error():
    tools = make_tools()
    res = tools.update_memory("nope", text="x")
    assert res["updated"] is False
    assert "error" in res


def test_summarize_memories_tool_offline():
    tools = make_tools()  # no config -> offline summarizer
    a = tools.store_memory("User likes tea", mem_type="episodic", timestamp=1)
    b = tools.store_memory("User drinks tea daily", mem_type="episodic", timestamp=2)
    res = tools.summarize_memories(
        [a["memory_id"], b["memory_id"]], into_type="semantic", now=3
    )
    assert "memory_id" in res
    assert "tea" in res["text"].lower()


def test_discard_memory_tool():
    tools = make_tools()
    stored = tools.store_memory("forget me", timestamp=1)
    res = tools.discard_memory(stored["memory_id"])
    assert res["discarded"] is True
    assert tools.discard_memory(stored["memory_id"])["discarded"] is False


def test_call_dispatch_by_name():
    """The dispatch path a tool-calling loop uses: name + arguments dict."""
    tools = make_tools()
    res = tools.call("store_memory", {"text": "dispatched", "timestamp": 1})
    assert res["stored"] is True
    got = tools.call("retrieve_memories", {"query": "dispatched", "k": 1})
    assert got["memories"][0]["text"] == "dispatched"


def test_call_unknown_tool_returns_error():
    tools = make_tools()
    res = tools.call("frobnicate", {})
    assert "error" in res


def test_tool_schemas_cover_all_five_operations():
    names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert names == {
        "store_memory",
        "retrieve_memories",
        "update_memory",
        "summarize_memories",
        "discard_memory",
    }
    # each schema is well-formed for a tool-calling API
    for s in TOOL_SCHEMAS:
        assert s["type"] == "function"
        assert "description" in s["function"]
        assert s["function"]["parameters"]["type"] == "object"
