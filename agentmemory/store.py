"""
MemoryStore — the long-term memory an agent reads from and writes to.

This is the heart of the library. It supports the five operations the agent
treats as "memory-as-tools" (see tools.py): add, retrieve, update, summarize,
discard. Under the hood it is:

  - an in-memory list of Memory records (fast),
  - with optional JSON-file persistence (survives across process runs =
    across "sessions"),
  - and vector search over memory text so "retrieve what's relevant to this
    message" actually works.

Two embedding backends, exactly like the sibling rag-eval-harness:

  1. HashingEmbedder      — ZERO dependencies. Hashes tokens into a fixed-size
                            bag-of-words vector and ranks by cosine similarity.
                            Not good, but it means the whole library runs on the
                            standard library alone (CI, demos, air-gapped).
  2. SentenceTransformerEmbedder — real dense embeddings (optional extra).

The HashingEmbedder uses hashlib (a STABLE hash), not Python's builtin hash(),
because memories persist to disk: a query hashed today must land in the same
bucket as text hashed yesterday. Builtin hash() is salted per-process and would
break cross-session retrieval — a subtle but real bug worth calling out.

Retrieval ranks by a blend of semantic similarity and salience, with a gentle
recency nudge, so important and recent memories surface more readily.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Protocol

from .memory_types import Memory, MemoryType

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# A tiny stopword list. Without it the hashing embedder over-weights shared
# function words ("the", "a", "on") and a short off-topic memory can outrank a
# longer on-topic one purely because it shares "the". Dropping stopwords makes
# the lexical fallback meaningfully better — a standard, honest IR technique.
_STOPWORDS = frozenset(
    "a an and are as at be by do does for from had has have i if in is it its me my "
    "of on or so that the their them then there these they this to up us was we were "
    "what when where which who will with you your".split()
)


def _stem(token: str) -> str:
    """
    A poor-man's stemmer: strip a few common English suffixes so different word
    forms collide ("seats"->"seat", "flying"->"fly", "prefers"->"prefer"). This
    is crude — a real system uses Porter/Snowball or, better, embeddings — but it
    lets the zero-dep lexical fallback match related forms instead of demanding
    exact tokens. We only stem tokens long enough to keep a meaningful root.
    """
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, stopwords removed, lightly stemmed."""
    return [
        _stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS
    ]


# --------------------------------------------------------------------------- #
# Embedding backends (the "vector search" part)
# --------------------------------------------------------------------------- #
class Embedder(Protocol):
    """Anything that turns text into a similarity-comparable representation."""

    def similarity(self, query: str, text: str) -> float: ...


class HashingEmbedder:
    """
    Zero-dependency "poor-man's embedding". Each token is hashed (STABLE, via
    hashlib) into one of `dim` buckets; the doc becomes a sparse unit vector and
    similarity is cosine. It's a stand-in for real embeddings, not a good
    retriever — the README says so plainly. But it always runs.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim
        self._cache: dict[str, dict[int, float]] = {}

    def _bucket(self, token: str) -> int:
        # Stable across processes/sessions (unlike builtin hash()), because
        # memories are persisted and re-loaded later.
        digest = hashlib.md5(token.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") % self.dim

    def _vectorize(self, text: str) -> dict[int, float]:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        vec: dict[int, float] = defaultdict(float)
        for tok in tokenize(text):
            vec[self._bucket(tok)] += 1.0
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        unit = {i: v / norm for i, v in vec.items()}
        self._cache[text] = unit
        return unit

    def similarity(self, query: str, text: str) -> float:
        a = self._vectorize(query)
        b = self._vectorize(text)
        # both unit-normalized sparse vectors -> dot product == cosine
        small, big = (a, b) if len(a) < len(b) else (b, a)
        return sum(v * big.get(i, 0.0) for i, v in small.items())


class SentenceTransformerEmbedder:
    """
    Real dense embeddings via sentence-transformers + cosine similarity.
    Optional: install with `uv sync --extra embeddings`. Falls back is the
    caller's job (build_embedder does it). Runs locally on CPU, no paid API.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(
                "SentenceTransformerEmbedder needs `sentence-transformers` and "
                "`numpy`. Install the 'embeddings' extra, or use HashingEmbedder."
            ) from exc
        self._np = np
        self.model = SentenceTransformer(model_name)
        self._cache: dict[str, Any] = {}

    def _embed(self, text: str):
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        vec = self.model.encode([text], normalize_embeddings=True)[0]
        arr = self._np.asarray(vec, dtype="float32")
        self._cache[text] = arr
        return arr

    def similarity(self, query: str, text: str) -> float:  # pragma: no cover
        q = self._embed(query)
        d = self._embed(text)
        return float(q @ d)  # normalized -> dot == cosine


def build_embedder(
    prefer_semantic: bool = False, model_name: str = "all-MiniLM-L6-v2"
) -> Embedder:
    """
    Pick the best available embedder. If `prefer_semantic` and the deps are
    installed, use real embeddings; otherwise fall back to the zero-dep hasher
    so the library always works. Honest by design: the fallback is a fallback.
    """
    if prefer_semantic:
        try:
            return SentenceTransformerEmbedder(model_name)
        except ImportError:
            pass  # graceful fallback — documented in the README
    return HashingEmbedder()


# --------------------------------------------------------------------------- #
# The store
# --------------------------------------------------------------------------- #
class MemoryStore:
    """
    Long-term memory for an agent. In-memory with optional JSON persistence.

    The five operations map to the "memory-as-tools" idea (tools.py wraps them):

        add       -> write a new memory
        retrieve  -> vector-search for memories relevant to a query
        update    -> revise an existing memory (e.g. a preference changed)
        summarize -> consolidate several memories into a distilled one
        discard   -> forget a memory (id, or low-salience pruning)
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        path: str | Path | None = None,
        recency_weight: float = 0.15,
        salience_weight: float = 0.25,
    ):
        self.embedder = embedder or HashingEmbedder()
        self.path = Path(path) if path else None
        # weights control how much recency and salience nudge the similarity
        # score during retrieval. Kept small so relevance still dominates.
        self.recency_weight = recency_weight
        self.salience_weight = salience_weight
        self._memories: dict[str, Memory] = {}
        if self.path and self.path.exists():
            self.load()

    # ---- basic collection helpers -------------------------------------- #
    def __len__(self) -> int:
        return len(self._memories)

    def all(self) -> list[Memory]:
        """All memories, newest first."""
        return sorted(self._memories.values(), key=lambda m: m.timestamp, reverse=True)

    def by_type(self, mem_type: MemoryType) -> list[Memory]:
        return [m for m in self.all() if m.mem_type == mem_type]

    def get(self, memory_id: str) -> Memory | None:
        return self._memories.get(memory_id)

    # ---- operation 1: ADD ---------------------------------------------- #
    def add(self, memory: Memory, *, autosave: bool = True) -> Memory:
        """Store a memory. Returns it (with its id) for convenience."""
        self._memories[memory.memory_id] = memory
        if autosave and self.path:
            self.save()
        return memory

    # ---- operation 2: RETRIEVE ----------------------------------------- #
    def retrieve(
        self,
        query: str,
        k: int = 3,
        mem_type: MemoryType | None = None,
        now: int | None = None,
    ) -> list[Memory]:
        """
        Return the top-k memories most relevant to `query`, best first.

        Score = similarity + salience_weight * salience + recency_weight * recency.
        Similarity is the semantic core; salience lets important memories win
        ties; recency (only applied when `now` is given) gently favors fresh
        memories. All three are the levers a real memory system tunes.
        """
        pool: Iterable[Memory] = self._memories.values()
        if mem_type is not None:
            pool = [m for m in pool if m.mem_type == mem_type]
        pool = list(pool)
        if not pool:
            return []

        max_ts = max((m.timestamp for m in pool), default=0)
        min_ts = min((m.timestamp for m in pool), default=0)
        span = (max_ts - min_ts) or 1

        scored: list[tuple[float, Memory]] = []
        for m in pool:
            sim = self.embedder.similarity(query, m.text)
            score = sim + self.salience_weight * m.salience
            if now is not None:
                # recency in [0,1]: 1.0 for the most recent memory in the pool
                recency = 1.0 - (max_ts - m.timestamp) / span
                score += self.recency_weight * recency
            scored.append((score, m))
        # tie-break by timestamp so ordering is deterministic
        scored.sort(key=lambda x: (x[0], x[1].timestamp), reverse=True)
        return [m for _, m in scored[:k]]

    # ---- operation 3: UPDATE ------------------------------------------- #
    def update(
        self,
        memory_id: str,
        *,
        text: str | None = None,
        salience: float | None = None,
        metadata: dict[str, Any] | None = None,
        timestamp: int | None = None,
        autosave: bool = True,
    ) -> Memory:
        """
        Revise an existing memory in place (e.g. a stored preference changed).
        Raises KeyError if the id is unknown.
        """
        mem = self._memories.get(memory_id)
        if mem is None:
            raise KeyError(f"no memory with id {memory_id!r}")
        if text is not None:
            mem.text = text
        if salience is not None:
            mem.salience = salience
        if metadata is not None:
            mem.metadata.update(metadata)
        if timestamp is not None:
            mem.timestamp = timestamp
        if autosave and self.path:
            self.save()
        return mem

    # ---- operation 4: SUMMARIZE / CONSOLIDATE -------------------------- #
    def summarize(
        self,
        memory_ids: list[str],
        *,
        into_type: MemoryType = MemoryType.SEMANTIC,
        now: int = 0,
        config=None,
        replace: bool = False,
        autosave: bool = True,
    ) -> Memory:
        """
        Consolidate several memories into a single distilled memory — the
        "sleep-time" consolidation step real memory systems do to keep the
        store from growing forever. Uses Groq if a key is configured (via
        `config`), otherwise a deterministic offline fallback.

        If `replace`, the source memories are discarded and only the summary
        remains (true consolidation). Otherwise the summary is added alongside.
        """
        sources = [self._memories[i] for i in memory_ids if i in self._memories]
        if not sources:
            raise KeyError("summarize: none of the given ids exist")

        texts = [m.text for m in sources]
        summary_text = _summarize_texts(texts, config)

        summary = Memory(
            text=summary_text,
            mem_type=into_type,
            timestamp=now,
            metadata={"consolidated_from": [m.memory_id for m in sources]},
            # a consolidated memory is at least as strong as its strongest source
            salience=max(m.salience for m in sources),
        )
        self._memories[summary.memory_id] = summary
        if replace:
            for m in sources:
                self._memories.pop(m.memory_id, None)
        if autosave and self.path:
            self.save()
        return summary

    # ---- operation 5: DISCARD / FORGET --------------------------------- #
    def discard(self, memory_id: str, *, autosave: bool = True) -> bool:
        """Forget one memory by id. Returns True if it existed."""
        existed = self._memories.pop(memory_id, None) is not None
        if existed and autosave and self.path:
            self.save()
        return existed

    def prune(self, min_salience: float, *, autosave: bool = True) -> int:
        """
        Forget all memories below a salience threshold (garbage collection for
        weak/stale memories). Returns how many were removed.
        """
        to_drop = [i for i, m in self._memories.items() if m.salience < min_salience]
        for i in to_drop:
            self._memories.pop(i, None)
        if to_drop and autosave and self.path:
            self.save()
        return len(to_drop)

    # ---- persistence --------------------------------------------------- #
    def save(self, path: str | Path | None = None) -> None:
        """Write all memories to a JSON file (survives across sessions)."""
        target = Path(path) if path else self.path
        if target is None:
            raise ValueError("no path set for this store; pass path=... to save")
        target.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "memories": [m.to_dict() for m in self.all()]}
        target.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load(self, path: str | Path | None = None) -> None:
        """Load memories from a JSON file, replacing the current contents."""
        target = Path(path) if path else self.path
        if target is None or not target.exists():
            return
        data = json.loads(target.read_text(encoding="utf-8"))
        self._memories = {}
        for d in data.get("memories", []):
            mem = Memory.from_dict(d)
            self._memories[mem.memory_id] = mem


def _summarize_texts(texts: list[str], config=None) -> str:
    """
    Turn several memory texts into one distilled line.

    - If a Groq key is configured, ask the LLM to consolidate (semantic distill).
    - Otherwise use a deterministic offline fallback: join + truncate. Ugly but
      honest and reproducible, so the library never *needs* the network.
    """
    if config is not None and getattr(config, "has_llm", False):
        try:
            return _summarize_with_groq(texts, config)
        except Exception:
            pass  # network/SDK problem -> fall back to offline path, never crash
    return _summarize_offline(texts)


def _summarize_offline(texts: list[str], max_chars: int = 240) -> str:
    """Deterministic fallback: de-dupe, join, and truncate. No network."""
    seen: list[str] = []
    for t in texts:
        t = t.strip()
        if t and t not in seen:
            seen.append(t)
    joined = "; ".join(seen)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3].rstrip() + "..."  # ASCII-safe ellipsis
    return f"Consolidated: {joined}"


def _summarize_with_groq(texts: list[str], config) -> str:  # pragma: no cover
    """Ask Groq to distill several memories into one stable fact/summary."""
    from groq import Groq

    if config.proxy:
        import httpx

        # httpx >= 0.28 uses `proxy=<str>` (the old `proxies=<dict>` was removed).
        http_client = httpx.Client(proxy=config.proxy, timeout=60.0)
        client = Groq(api_key=config.groq_api_key, http_client=http_client)
    else:
        client = Groq(api_key=config.groq_api_key)

    bullet_list = "\n".join(f"- {t}" for t in texts)
    prompt = (
        "You are the memory-consolidation module of an AI agent. Distill the "
        "following raw memories into ONE concise, stable statement of fact or "
        "preference the agent should remember long-term. Drop duplication and "
        "one-off noise. Reply with the single sentence only, no preamble.\n\n"
        f"{bullet_list}"
    )
    resp = client.chat.completions.create(
        model=config.groq_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return resp.choices[0].message.content.strip()
