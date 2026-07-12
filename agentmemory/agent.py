"""
MemoryAgent — a small demo agent loop that USES the memory store.

The point of this file is to show the whole cycle in one place:

    user message
        │
        ▼
    1. RETRIEVE relevant memories (semantic/episodic/procedural) for this message
        │
        ▼
    2. RESPOND using them
        - with Groq if GROQ_API_KEY is set (memories go into the system prompt),
        - else a deterministic TEMPLATED response that reads back what it recalled.
        │
        ▼
    3. WRITE new memories back
        - an episodic memory that this exchange happened,
        - optionally a semantic memory if the message looks like a durable
          preference ("I prefer / I like / my favorite ...").

Everything degrades gracefully: with NO api key you still get real retrieval and
real memory writes; only the *phrasing* of the reply changes. That's the honest
core of the demo — the memory system is fully exercised offline.

Timestamps are passed IN (the `now` argument). We never call datetime.now().
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import Config, load_config
from .memory_types import Memory, MemoryType
from .store import MemoryStore

# Cheap heuristics for spotting a durable preference/fact worth promoting to a
# SEMANTIC memory. This is intentionally simple and transparent — a real system
# might ask an LLM "is this a stable preference?" but the heuristic keeps the
# offline demo honest and deterministic.
_PREFERENCE_RE = re.compile(
    r"\b(i (prefer|like|love|hate|always|usually|never)|my (favou?rite|name is)|"
    r"i am (a|an|allergic)|call me)\b",
    re.IGNORECASE,
)


@dataclass
class AgentTurn:
    """The result of one agent turn — everything you'd want to inspect/test."""

    reply: str
    retrieved: list[Memory]
    written: list[Memory]
    used_llm: bool


class MemoryAgent:
    """
    A minimal agent that remembers across sessions via a MemoryStore.

    The store is injected, so the *same* store (backed by a JSON file) can be
    reused across separate "sessions" — that's how memory persists between runs.
    """

    def __init__(self, store: MemoryStore, config: Config | None = None):
        self.store = store
        self.config = config or load_config()

    def respond(self, message: str, now: int, k: int = 3) -> AgentTurn:
        """
        Run one full turn: retrieve -> respond -> write memories back.

        Args:
            message: the user's message this turn.
            now: integer clock value for this turn (caller-supplied; no wall clock).
            k: how many memories to retrieve.
        """
        # 1. RETRIEVE ---------------------------------------------------- #
        retrieved = self.store.retrieve(message, k=k, now=now)

        # 2. RESPOND ----------------------------------------------------- #
        if self.config.has_llm:
            try:
                reply = self._respond_with_groq(message, retrieved)
                used_llm = True
            except Exception:
                # Any SDK/network failure -> fall back, never crash the demo.
                reply = self._respond_templated(message, retrieved)
                used_llm = False
        else:
            reply = self._respond_templated(message, retrieved)
            used_llm = False

        # 3. WRITE MEMORIES BACK ----------------------------------------- #
        written: list[Memory] = []

        # Always log the exchange as an episodic memory (what happened, when).
        episodic = Memory(
            text=f"User said: {message}",
            mem_type=MemoryType.EPISODIC,
            timestamp=now,
            metadata={"turn": now},
            salience=0.5,
        )
        self.store.add(episodic)
        written.append(episodic)

        # If the message states a durable preference, also store it as SEMANTIC.
        if _PREFERENCE_RE.search(message):
            semantic = Memory(
                text=message.strip(),
                mem_type=MemoryType.SEMANTIC,
                timestamp=now,
                metadata={"source": "stated_preference", "turn": now},
                salience=1.0,  # preferences are high-value, survive pruning
            )
            self.store.add(semantic)
            written.append(semantic)

        return AgentTurn(
            reply=reply, retrieved=retrieved, written=written, used_llm=used_llm
        )

    # ---- response strategies ------------------------------------------- #
    def _respond_templated(self, message: str, retrieved: list[Memory]) -> str:
        """
        Deterministic, no-API reply. It doesn't try to be smart — it proves the
        memory worked by reading back what it recalled. This is what runs offline.
        """
        if not retrieved:
            return (
                "I don't have any relevant memories yet, but I'll remember this. "
                f"(You said: {message})"
            )
        lines = [f"Based on what I remember about you:"]
        for m in retrieved:
            lines.append(f"  - [{m.mem_type.value}] {m.text}")
        lines.append(f"So, regarding \"{message}\", I'm using the above.")
        return "\n".join(lines)

    def _respond_with_groq(
        self, message: str, retrieved: list[Memory]
    ) -> str:  # pragma: no cover - needs a live key
        """LLM reply with recalled memories injected into the system prompt."""
        from groq import Groq

        if self.config.proxy:
            import httpx

            # httpx >= 0.28: `proxy=<str>`, not the removed `proxies=<dict>`.
            http_client = httpx.Client(proxy=self.config.proxy, timeout=60.0)
            client = Groq(api_key=self.config.groq_api_key, http_client=http_client)
        else:
            client = Groq(api_key=self.config.groq_api_key)

        memory_block = "\n".join(
            f"- ({m.mem_type.value}) {m.text}" for m in retrieved
        ) or "(no relevant memories)"
        system = (
            "You are a helpful assistant with long-term memory. Use the recalled "
            "memories below to personalize your reply. Do not invent memories.\n\n"
            f"Recalled memories:\n{memory_block}"
        )
        resp = client.chat.completions.create(
            model=self.config.groq_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": message},
            ],
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
