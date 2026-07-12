# Design decisions

Hiring managers read this file to see *how you think*, not just what you built.
Every choice here is one you should be able to defend in an interview.

## Why three memory types instead of one big vector store?

Because they have different lifetimes, different value, and different retrieval
needs. **Episodic** memories are the raw, plentiful log of what happened —
cheap, disposable, time-stamped. **Semantic** memories are the distilled, stable
facts you actually want to surface ("on the Enterprise plan, prefers email").
**Procedural** memories are rules to apply going forward ("escalate this
customer's billing issues to tier-2"). Collapsing them into one undifferentiated
blob means you can't consolidate episodics into semantics, can't prune noise
without risking durable facts, and can't say "recall only preferences". The
taxonomy is straight from cognitive science and shows up across the 2026
agent-memory literature for exactly these reasons. In the code they share one
`Memory` base (so the store treats them uniformly) but carry a typed tag.

## Why "memory-as-tools"?

This is the core idea of the project. Instead of a memory layer that silently
reads/writes behind the agent's back, the five operations are **tools the model
can call**, each with a JSON schema. Two payoffs: (1) memory becomes an
*explicit, inspectable* action — you can see in the trace that the agent decided
to `store_memory` or `retrieve_memories`, which is enormous for debugging; (2) it
drops straight into any tool-calling loop. It also matches where the 2026
research is heading: treating memory operations as first-class agent actions
rather than framework magic. The trade-off is that the model has to *decide* to
call them, so the demo agent also does deterministic writes (always log the
episodic, promote obvious preferences) so memory works even without a tool-calling
model in the loop.

## Why pass timestamps IN instead of calling `datetime.now()`?

Determinism. If the library reads the wall clock, the same inputs produce
different outputs and tests become flaky ("recency" changes every run). By making
the caller supply an integer clock, the whole library is a pure function of its
inputs: the demo can replay support tickets at fixed times (t=100, 200, 300), tests
assert exact ranking, and you can back-date imported memories. It's a small
discipline that pays off the moment you try to test time-dependent behavior.
Real callers pass a unix epoch; tests and the demo pass a logical clock.

## Why a zero-dependency hashing embedder (and how is it honest)?

Same reason as the sibling rag-eval-harness: a portfolio project that needs a
paid key and a 2 GB model download often just doesn't get run by whoever clones
it. So the store degrades gracefully — real sentence-transformers embeddings if
the `embeddings` extra is installed, otherwise a tiny hashing-based embedder from
the standard library. **The README is explicit that the fallback is lexical, not
semantic** — it matches word overlap (with stopword removal and light stemming so
"seats"→"seat"), not meaning. "car" will not match "automobile". Honesty over
polish: I'd rather ship a fallback I can explain than claim semantic recall the
zero-dep path can't deliver.

## Why `hashlib` instead of Python's builtin `hash()` in the fallback?

This is a subtle, real bug worth catching. The sibling project's hashing
retriever uses builtin `hash()`, which is fine there because it lives for one
process. But **memories persist to JSON and are reloaded in a later session.**
Builtin `hash()` is salted per-process (`PYTHONHASHSEED`), so a token hashed today
would land in a different bucket than the same token hashed tomorrow — silently
breaking cross-session retrieval. `hashlib.md5` is stable across processes, so a
query hashed in session 3 matches text stored in session 1. Persistence forced a
stronger hashing choice than the pure in-memory case.

## Why blend similarity with salience and recency for ranking?

Pure similarity treats a throwaway "hello" and a durable fact like "this customer
is on the Enterprise plan" as equally retrievable if they happen to share words.
Real memory systems weight by
**importance** (salience) and **freshness** (recency). So retrieval score =
`similarity + w_sal · salience + w_rec · recency`. The weights are small so
relevance still dominates, but a high-salience preference wins ties and (when a
clock is supplied) recent memories edge out stale ones. These are the exact
levers a production memory system tunes; I expose them as constructor args rather
than hard-coding.

## Why is consolidation (`summarize`) optional-LLM with an offline fallback?

Consolidating several episodic memories into one stable semantic fact is a
genuinely LLM-shaped task (it needs judgement about what's durable vs noise). So
`summarize` uses Groq when a key is present. But to keep the library runnable
offline, the fallback is deterministic: de-duplicate, join, truncate. It's ugly
and not "smart", but it's reproducible and never needs the network — and it keeps
the operation's *interface* honest whether or not a key is present.

## Why Groq, defaulting to `llama-3.3-70b-versatile`?

Fast, cheap inference — the right fit for the small, latency-sensitive LLM calls
here (a one-line consolidation, a short chat reply). The model id is configurable
via `.env`; I default to a *production* Groq model rather than a preview one so
behavior is stable. The proxy is injected via a custom `httpx.Client(proxy=<str>)`
— note httpx ≥ 0.28 removed the old `proxies=<dict>` form, a real gotcha.

## Why JSON for persistence instead of a database?

At this scale (thousands of memories) a single JSON file is the right call: no
server to run, diffs are human-readable, and it makes "memory survives across
sessions" trivial to demonstrate — the demo just re-opens the same file. The
store's persistence is one `save()`/`load()` pair, so swapping in SQLite or a
vector DB later is a contained change. Starting with the simplest thing that
demonstrates the idea is deliberate.

## Known limitations (on purpose)

- The zero-dep embedder is lexical; real recall needs the `embeddings` extra.
- Preference→semantic promotion is a regex heuristic (transparent, but limited).
- Consolidation is a manual operation, not an automatic background loop.
- Linear scan over memories — fine for thousands, not millions (add a vector DB).
- Salience/recency weights are sensible defaults, not learned from an eval set.

All of these are stated in the README too. Naming them is the point: it shows I
know where the edges are.
