# agent-memory

**Long-term memory for LLM agents.** It answers the question that kills most
agent demos: *"Why does it forget everything the moment the chat window closes?"*

Concretely: an AI **support agent** loses all context between tickets. A customer
opens ticket #1 and explains they're on the Enterprise plan and prefer email over
phone; a week later they open ticket #2 and have to say it all over again — and
the agent has no idea a prior issue is still unresolved. A vanilla LLM agent is
stateless: every session starts from zero. This library gives an agent
**persistent memory across conversations**, organized into the three memory types
from cognitive science and the 2026 agent-memory research, with the memory
operations exposed as **tools the agent can call** ("memory-as-tools").

It's deliberately small (~700 lines) so every part is readable and defensible —
no framework hiding the mechanics. It runs **fully offline** (zero-dependency
retrieval + real memory writes); a Groq key only changes how the *reply* is
phrased, not whether memory works.

## The problem, concretely

Customer-support agents lose all context between tickets. The customer repeats
themselves every time; the agent misses that a prior issue is still open, keeps
routing a billing question the wrong way, and calls when the customer asked for
email. Multiply that across every ticket and every customer and it's a real,
expensive gap — and it's exactly the gap long-term agent memory closes.

## What this project demonstrates

- **The three memory types** (episodic / semantic / procedural) as separate,
  typed stores with different lifetimes — not one undifferentiated blob.
- **Memory-as-tools**: the five memory operations exposed as agent-callable tools
  with JSON schemas, so remembering is an explicit, inspectable action.
- **Retrieval ranking** that blends `similarity + salience + recency`, the actual
  levers a production memory system tunes.
- **Graceful degradation**: real retrieval and real memory writes with zero
  dependencies and no API key; an optional Groq key only changes reply phrasing,
  and an optional `embeddings` extra swaps in real sentence-transformers.
- **Determinism**: timestamps are passed in as integers (never `datetime.now()`),
  so the demo replays and tests assert exact ranking.
- Designed to be **evaluated on public long-conversation memory benchmarks**
  (LoCoMo, LongMemEval) — see [Real data / evaluation](#real-data--evaluation).

---

## The three memory types

| Type | What it holds | Example | Lifetime |
|---|---|---|---|
| **Episodic** | specific past events / interactions | "On ticket #1 the customer reported invoice #4471 was double-charged." | many, time-stamped |
| **Semantic** | distilled, stable facts & preferences | "The customer is on the Enterprise plan and prefers email over phone." | few, long-lived |
| **Procedural** | learned rules / how-to for next time | "For this customer, always escalate billing issues to tier-2." | few, long-lived |

Episodic memories are the raw log of what happened. Over time you **consolidate**
them into semantic facts (the "sleep-time" step) so the store doesn't grow
forever and the durable knowledge floats to the top. Procedural memories are the
rules the agent should apply going forward.

## Memory-as-tools

The five memory operations aren't hidden plumbing — they're exposed as
**agent-callable tools**, each with a JSON schema you'd hand to a tool-calling
API (Groq/OpenAI/Anthropic function-calling format). This is the "memory
operations as tools" idea from 2026 agent-memory research: memory becomes an
explicit, inspectable action the model *chooses* to take ("I should remember
that", "let me recall what I know") rather than magic that happens behind its
back.

| Tool | Operation |
|---|---|
| `store_memory` | write a new episodic / semantic / procedural memory |
| `retrieve_memories` | vector-search for memories relevant to a query |
| `update_memory` | revise a memory when a stored fact changes |
| `summarize_memories` | consolidate several memories into one distilled memory |
| `discard_memory` | forget a memory (wrong, outdated, or asked to forget) |

See `agentmemory/tools.py` for the schemas (`TOOL_SCHEMAS`).

## Architecture

```
                user message  +  now (integer clock, passed IN)
                              │
                              ▼
                   ┌─────────────────────┐
                   │  MemoryAgent        │   agent.py
                   │  1. retrieve        │
                   │  2. respond         │
                   │  3. write back      │
                   └─────────────────────┘
                      │            │  reads / writes via
          retrieve    │            │  "memory-as-tools"
                      ▼            ▼
                   ┌───────────────────────────────────────┐
                   │  MemoryTools  (5 tools + JSON schemas)  │  tools.py
                   │  store · retrieve · update ·            │
                   │  summarize · discard                    │
                   └───────────────────────────────────────┘
                              │
                              ▼
        ┌───────────────────────────────────────────────────┐
        │  MemoryStore                                        │  store.py
        │   • add / retrieve / update / summarize / discard   │
        │   • ranking = similarity + salience + recency       │
        │   • Embedders:                                      │
        │       HashingEmbedder            (zero-dep, always) │
        │       SentenceTransformerEmbedder (optional extra)  │
        │   • JSON persistence  ─────────►  memory.json       │
        └───────────────────────────────────────────────────┘
                              │
                              ▼
              ┌───────────────────────────────────┐
              │ Memory (episodic/semantic/         │  memory_types.py
              │ procedural): id, text, timestamp,  │
              │ metadata, salience                 │
              └───────────────────────────────────┘

  Summarize/consolidate optionally uses Groq (config.py) — else deterministic
  offline join. Responses optionally use Groq — else a templated read-back.
```

## Quickstart (uv)

```bash
# install (uv — the fast, modern Python package manager)
uv sync                       # core only — runs everything offline
uv sync --extra embeddings    # + real sentence-transformers embeddings

# run the multi-session demo (fully offline, no key needed)
uv run python demo.py
```

The demo plays **three customer-support tickets** with the same customer,
persisting memory to `demo_memory.json` between them. In session 1 the customer
says *"I am an Enterprise plan customer"* and *"I prefer email over phone"*, and
reports a double-charged invoice that goes unresolved. Between tickets a
supervisor records a handling rule as a **procedural** memory. In session 3 the
customer opens a new billing ticket without restating any of it — and the agent
**recalls it all**:

```
Query: "what plan is this customer on"
Top memories recalled:
  - [semantic] I am an Enterprise plan customer, by the way.
  - [procedural] For this customer, always escalate billing issues to tier-2 support.
  - [semantic] I prefer email over phone for any follow-ups.

PASS: the agent recalled the Enterprise-plan fact from session 1
      even though session 3 never restated it.
```

No `uv`? `PYTHONPATH=. python demo.py` works the same.

## Use it in code

```python
from agentmemory import MemoryStore, MemoryAgent, MemoryTools

# a store backed by a JSON file survives across program runs (= support tickets)
store = MemoryStore(path="memory.json")
agent = MemoryAgent(store)                    # no key needed

turn = agent.respond("I prefer email over phone", now=1)   # you pass the clock in
turn = agent.respond("how do I reach support?", now=2)
print(turn.reply)          # recalls the contact preference
print(turn.retrieved)      # the memories it used

# or drive the memory tools directly (memory-as-tools)
tools = MemoryTools(store)
tools.store_memory("The customer is on the Enterprise plan", mem_type="semantic", timestamp=3)
tools.store_memory(
    "For this customer, always escalate billing issues to tier-2 support.",
    mem_type="procedural", timestamp=4,
)
hits = tools.retrieve_memories("what plan is this customer on", k=3)
```

**Timestamps are passed in** as integers — the library never calls
`datetime.now()`, so behavior is deterministic and testable. Use a logical clock
(1, 2, 3…) or a real unix epoch you supply.

## Configuration

Copy `.env.example` to `.env` and fill in your values (all optional):

```
GROQ_API_KEY="..."                    # from console.groq.com/keys — optional
GROQ_MODEL="llama-3.3-70b-versatile"  # any current Groq model
HTTP_PROXY="http://localhost:3128"    # optional — corporate proxy
HTTPS_PROXY="http://localhost:3128"
EMBEDDING_MODEL="all-MiniLM-L6-v2"    # local embedding model (embeddings extra)
```

`.env` is gitignored. **Never commit real keys.** With no key set, the LLM paths
(consolidation summary, chat reply) fall back to deterministic offline versions;
retrieval and memory writes are unaffected.

## Real data / evaluation

The offline demo above is self-contained and synthetic — deliberately, so it
always runs. But the store is **designed to be evaluated on public
long-conversation memory benchmarks**, which are exactly the multi-session,
"does the agent remember across sessions" setting this library targets:

- **LoCoMo** — *Evaluating Very Long-Term Conversational Memory of LLM Agents*
  (Maharana et al., Snap Research, ACL 2024). Very long multi-session dialogues
  (~300 turns, ~9K tokens over up to 35 sessions) with question-answering,
  event-summarization, and multi-modal tasks over the conversation history.
  Project page + data: <https://snap-research.github.io/locomo/>.
- **LongMemEval** — *Benchmarking Chat Assistants on Long-Term Interactive
  Memory* (Wu et al., ICLR 2025). ~500 curated questions probing information
  extraction, multi-session reasoning, temporal reasoning, knowledge updates,
  and abstention over long chat histories.
  Repo: <https://github.com/xiaowu0162/LongMemEval>.

`scripts/load_locomo.py` shows **how** you'd feed a LoCoMo-style multi-session
conversation into this `MemoryStore` — turn-by-turn writes with a monotonic
integer clock, then per-question retrieval — so recall could be scored. It does
**not** download or vendor the dataset (LoCoMo has its own license and hosting);
you point it at a local JSON file you obtained from the project page. Run it with
no path and it prints instructions instead:

```bash
PYTHONPATH=. python scripts/load_locomo.py            # prints how to get the data
PYTHONPATH=. python scripts/load_locomo.py locomo.json  # if you have it locally
```

Honesty note: this repo ships the loader and the offline demo, **not** a full
benchmark run — I have not run LoCoMo/LongMemEval end-to-end here, and the
zero-dep lexical embedder would score poorly on paraphrase-heavy questions (use
the `embeddings` extra for a fair evaluation). The loader is the honest,
runnable bridge from the toy demo to a real eval.

## Development

```bash
uv run pytest -v      # 39 tests, all offline (no key, no network)
# or:  PYTHONPATH=. python -m pytest tests/ -v
```

## Honest limitations (on purpose)

- **The zero-dep `HashingEmbedder` is lexical, not semantic.** It hashes tokens
  (with stopword removal + a crude suffix stemmer so "seats" matches "seat"), but
  it does **not** understand synonyms or paraphrase — "car" won't match
  "automobile". It exists so the library *always runs*; for real recall quality,
  install the `embeddings` extra for sentence-transformers. The README says this
  plainly rather than pretending the fallback is production-grade.
- **Preference detection is a regex heuristic.** The agent promotes a message to
  a semantic memory when it matches patterns like "I prefer / my favorite / call
  me". It's transparent and deterministic, but it will miss phrasings it doesn't
  know and occasionally over-trigger. A production system would ask an LLM "is
  this a stable preference?".
- **Consolidation is manual, not automatic.** `summarize_memories` exists and
  works, but the demo agent doesn't run a background consolidation loop; deciding
  *when* to consolidate (and forget) is left to the caller.
- **No embeddings index.** Retrieval scans all memories linearly. Fine for
  thousands of memories; for millions you'd add a real vector DB (FAISS, pgvector,
  Qdrant). The `Embedder` and store interfaces are small enough to swap.
- **Salience/recency weights are hand-set defaults,** not learned. They're the
  right *levers*; tuning them needs an eval set (which is a whole other project —
  see [rag-eval-harness](../rag-eval-harness)).

## License

MIT — see [LICENSE](LICENSE).
