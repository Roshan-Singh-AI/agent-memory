"""
Tests for the graceful no-key agent path — the honest core of the demo.

With NO GROQ_API_KEY the agent must still: retrieve real memories, write new
episodic (and, for preferences, semantic) memories, and produce a templated
reply. And critically: it must recall a preference across "sessions" via a
persisted JSON file. No network is touched here.
"""

from __future__ import annotations

from agentmemory.agent import MemoryAgent
from agentmemory.config import Config
from agentmemory.memory_types import MemoryType
from agentmemory.store import MemoryStore

# A config with no key => forces the offline templated path.
NO_KEY = Config(groq_api_key="")


def test_agent_writes_episodic_memory_each_turn():
    store = MemoryStore()
    agent = MemoryAgent(store, config=NO_KEY)
    turn = agent.respond("just chatting", now=1)
    assert turn.used_llm is False
    assert any(m.mem_type == MemoryType.EPISODIC for m in turn.written)
    assert len(store) >= 1


def test_agent_promotes_preference_to_semantic():
    store = MemoryStore()
    agent = MemoryAgent(store, config=NO_KEY)
    turn = agent.respond("I prefer window seats", now=1)
    semantic = [m for m in turn.written if m.mem_type == MemoryType.SEMANTIC]
    assert semantic, "a stated preference should create a semantic memory"
    assert "window seat" in semantic[0].text.lower()
    assert semantic[0].salience == 1.0


def test_agent_does_not_promote_ordinary_chatter():
    store = MemoryStore()
    agent = MemoryAgent(store, config=NO_KEY)
    turn = agent.respond("what time is the museum open?", now=1)
    assert not any(m.mem_type == MemoryType.SEMANTIC for m in turn.written)


def test_agent_templated_reply_mentions_recalled_memory():
    store = MemoryStore()
    agent = MemoryAgent(store, config=NO_KEY)
    agent.respond("I prefer window seats", now=1)  # session 1: state preference
    turn = agent.respond("book me a flight, what seat?", now=2)  # later: no restate
    assert turn.used_llm is False
    assert "window seat" in turn.reply.lower()


def test_agent_empty_memory_reply_is_graceful():
    store = MemoryStore()
    agent = MemoryAgent(store, config=NO_KEY)
    turn = agent.respond("hello", now=1)
    assert turn.retrieved == []
    assert isinstance(turn.reply, str) and turn.reply


def test_cross_session_recall_via_persistence(tmp_path):
    """The headline behavior: a preference stated in 'session 1' is recalled in
    'session 3' from a fresh store re-opened off the same JSON file."""
    path = tmp_path / "mem.json"

    # session 1
    s1 = MemoryStore(path=path)
    MemoryAgent(s1, config=NO_KEY).respond("I prefer window seats", now=100)

    # session 2 (unrelated) — fresh store from disk
    s2 = MemoryStore(path=path)
    MemoryAgent(s2, config=NO_KEY).respond("weather in Tokyo?", now=200)

    # session 3 — fresh store from disk; do NOT restate the preference
    s3 = MemoryStore(path=path)
    turn = MemoryAgent(s3, config=NO_KEY).respond(
        "book me a flight to Tokyo, which seat?", now=300
    )
    assert "window seat" in turn.reply.lower(), (
        "agent should recall the window-seat preference across sessions"
    )


def test_no_key_config_reports_no_llm():
    assert NO_KEY.has_llm is False
    assert Config(groq_api_key="sk-fake").has_llm is True
