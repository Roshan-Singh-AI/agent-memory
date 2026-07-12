"""
Tests for MemoryStore: add/retrieve ranking (zero-dep hashing, fully offline),
update, discard/prune, summarize (offline fallback), and JSON persistence.

None of these tests touch the network. They exercise the real code paths that
run when no GROQ_API_KEY is present.
"""

from __future__ import annotations

from agentmemory.memory_types import Memory, MemoryType
from agentmemory.store import (
    HashingEmbedder,
    MemoryStore,
    _summarize_offline,
    build_embedder,
)


def _seed(store: MemoryStore) -> None:
    store.add(Memory("The user prefers window seats on flights.",
                     MemoryType.SEMANTIC, timestamp=1))
    store.add(Memory("The user is allergic to peanuts.",
                     MemoryType.SEMANTIC, timestamp=2))
    store.add(Memory("User asked about the weather in Tokyo.",
                     MemoryType.EPISODIC, timestamp=3))


def test_add_and_len():
    store = MemoryStore()
    assert len(store) == 0
    store.add(Memory("hello world", MemoryType.EPISODIC, timestamp=1))
    assert len(store) == 1


def test_retrieve_ranks_relevant_first_offline():
    """The hashing embedder (no deps) should still rank the seat memory top
    for a seat query. This is the core offline ranking guarantee."""
    store = MemoryStore()  # defaults to HashingEmbedder
    _seed(store)
    hits = store.retrieve("which seat does the user want on a flight", k=3)
    assert hits, "expected at least one hit"
    assert "window seat" in hits[0].text.lower()


def test_retrieve_respects_type_filter():
    store = MemoryStore()
    _seed(store)
    hits = store.retrieve("user", k=5, mem_type=MemoryType.EPISODIC)
    assert all(m.mem_type == MemoryType.EPISODIC for m in hits)


def test_retrieve_empty_store_returns_empty():
    assert MemoryStore().retrieve("anything", k=3) == []


def test_salience_breaks_ties_toward_important():
    """Two memories with identical text but different salience: the higher
    salience one ranks first (salience is part of the score)."""
    store = MemoryStore(salience_weight=0.5)
    low = store.add(Memory("identical text here", MemoryType.SEMANTIC,
                           timestamp=1, salience=0.1))
    high = store.add(Memory("identical text here", MemoryType.SEMANTIC,
                            timestamp=1, salience=1.0))
    hits = store.retrieve("identical text here", k=2)
    assert hits[0].memory_id == high.memory_id
    assert hits[1].memory_id == low.memory_id


def test_recency_boost_when_now_given():
    """With `now` supplied, a more recent memory outranks an older one that is
    otherwise equally relevant."""
    store = MemoryStore(salience_weight=0.0, recency_weight=0.5)
    old = store.add(Memory("same words repeated", MemoryType.EPISODIC, timestamp=1))
    new = store.add(Memory("same words repeated", MemoryType.EPISODIC, timestamp=100))
    hits = store.retrieve("same words repeated", k=2, now=100)
    assert hits[0].memory_id == new.memory_id
    assert hits[1].memory_id == old.memory_id


def test_update_changes_memory():
    store = MemoryStore()
    m = store.add(Memory("old preference", MemoryType.SEMANTIC, timestamp=1))
    store.update(m.memory_id, text="new preference", salience=0.2)
    got = store.get(m.memory_id)
    assert got.text == "new preference"
    assert got.salience == 0.2


def test_update_unknown_id_raises():
    store = MemoryStore()
    try:
        store.update("does-not-exist", text="x")
        assert False, "expected KeyError"
    except KeyError:
        pass


def test_discard_removes_memory():
    store = MemoryStore()
    m = store.add(Memory("forget me", MemoryType.EPISODIC, timestamp=1))
    assert store.discard(m.memory_id) is True
    assert store.get(m.memory_id) is None
    assert store.discard(m.memory_id) is False  # already gone


def test_prune_removes_low_salience():
    store = MemoryStore()
    store.add(Memory("weak", MemoryType.EPISODIC, timestamp=1, salience=0.1))
    keep = store.add(Memory("strong", MemoryType.SEMANTIC, timestamp=2, salience=0.9))
    removed = store.prune(min_salience=0.5)
    assert removed == 1
    assert store.get(keep.memory_id) is not None


def test_summarize_offline_consolidates():
    """With no config/key, summarize uses the deterministic offline path."""
    store = MemoryStore()
    a = store.add(Memory("User likes tea.", MemoryType.EPISODIC, timestamp=1))
    b = store.add(Memory("User drinks tea every morning.",
                         MemoryType.EPISODIC, timestamp=2))
    summary = store.summarize([a.memory_id, b.memory_id],
                              into_type=MemoryType.SEMANTIC, now=3)
    assert summary.mem_type == MemoryType.SEMANTIC
    assert "tea" in summary.text.lower()
    assert summary.metadata["consolidated_from"] == [a.memory_id, b.memory_id]


def test_summarize_replace_discards_sources():
    store = MemoryStore()
    a = store.add(Memory("fact one", MemoryType.EPISODIC, timestamp=1))
    b = store.add(Memory("fact two", MemoryType.EPISODIC, timestamp=2))
    store.summarize([a.memory_id, b.memory_id], now=3, replace=True)
    assert store.get(a.memory_id) is None
    assert store.get(b.memory_id) is None
    assert len(store) == 1  # only the summary remains


def test_summarize_offline_helper_dedupes_and_truncates():
    # de-dup: "likes tea" appears twice in input, once in the joined body
    out = _summarize_offline(["likes tea", "likes tea", "drinks coffee"])
    body = out.replace("Consolidated: ", "")
    assert body == "likes tea; drinks coffee"
    # truncation caps very long input
    long = _summarize_offline(["x" * 500])
    assert len(long) < 300


def test_persistence_round_trip(tmp_path):
    """Save to JSON, load into a fresh store, memories survive (cross-session)."""
    path = tmp_path / "mem.json"
    store = MemoryStore(path=path)
    _seed(store)  # autosaves
    assert path.exists()

    reopened = MemoryStore(path=path)  # loads from disk in __init__
    assert len(reopened) == 3
    hits = reopened.retrieve("window seat preference", k=1)
    assert "window seat" in hits[0].text.lower()


def test_hashing_embedder_is_deterministic_across_instances():
    """Stable hashing (hashlib) => same similarity from two separate instances.
    This is what makes persisted retrieval reproducible across sessions."""
    e1 = HashingEmbedder()
    e2 = HashingEmbedder()
    s1 = e1.similarity("window seat please", "the user prefers a window seat")
    s2 = e2.similarity("window seat please", "the user prefers a window seat")
    assert s1 == s2
    assert s1 > 0.0


def test_build_embedder_falls_back_to_hashing():
    """Without prefer_semantic (or without the extra installed) we get the
    zero-dep hashing embedder — the always-runs guarantee."""
    emb = build_embedder(prefer_semantic=False)
    assert isinstance(emb, HashingEmbedder)
