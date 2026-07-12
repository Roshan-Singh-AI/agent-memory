# Study guide — know this project cold

**Read this, then read the code with it open.** The goal is not to memorize
answers — it's to actually understand the project so that when an interviewer
digs in, you're explaining something you understand, not reciting. The whole
codebase is ~700 lines; you can genuinely learn all of it in an afternoon.

If you get a question you don't know: say *"I didn't implement that part — here's
how I'd approach it."* That answer beats a confident wrong one every time.

---

## 30-second pitch (say this out loud until it's natural)

> "It's a long-term memory library for LLM agents. The problem it solves is that
> a vanilla agent is stateless — it forgets everything between sessions. The
> concrete example I use is customer support: today an AI support agent loses all
> context between tickets, so customers repeat their plan and preferences every
> time and the agent misses that a prior issue is still open. This library
> gives the agent persistent memory organized into the three memory types from the
> research: episodic (what happened), semantic (stable facts and preferences),
> and procedural (rules to follow next time). The key design choice is
> 'memory-as-tools' — the five memory operations are exposed as tools the agent
> can call, so remembering is an explicit action you can see in the trace, not
> hidden plumbing. It runs fully offline with a zero-dependency retriever, and a
> Groq key only upgrades how replies are phrased."

---

## The one flow to internalize

    user message + a clock value (passed in)
        → RETRIEVE relevant memories (similarity + salience + recency)
        → RESPOND using them (Groq if key, else a templated read-back)
        → WRITE new memories back (always an episodic log; a semantic memory if
          the message states a durable preference)

Persist the store to a JSON file and that loop spans *sessions* (support
tickets): a fact stated in ticket 1 ("I'm on the Enterprise plan") is retrieved
in ticket 3 without the customer restating it. **That cross-session recall is the
whole demo.**

---

## Core concepts, explained simply (be able to say each in one breath)

**Agentic memory.** Giving an agent state that outlives a single conversation, so
it can personalize and improve over time instead of starting from zero each chat.

**Episodic memory.** Specific, time-stamped events. "On ticket #1 the customer
reported invoice #4471 was double-charged." Plentiful, cheap, disposable. It's
the raw log.

**Semantic memory.** Distilled, stable facts and preferences. "The customer is on
the Enterprise plan and prefers email over phone." Few, long-lived, high-value.
No single timestamp owns it.

**Procedural memory.** Learned rules / how-to for next time. "For this customer,
always escalate billing issues to tier-2." It's what the agent *does differently*
because of what it learned.

**Consolidation ("sleep-time" step).** Turning a pile of related episodic
memories into one semantic fact, and forgetting the noise, so the store doesn't
grow forever. `summarize_memories` does this — LLM if a key is set, else a
deterministic join.

**Memory-as-tools.** The five operations (store/retrieve/update/summarize/discard)
are exposed as agent-callable tools with JSON schemas. Memory becomes an explicit
action the model chooses, visible in the trace. This is the project's headline
idea and straight from 2026 agent-memory research.

**Salience.** How important/strong a memory is. Retrieval blends it with
similarity so important memories surface more easily; pruning drops low-salience
noise. Preferences get salience 1.0; a routine exchange gets 0.5.

**Retrieval ranking.** `score = similarity + w_sal·salience + w_rec·recency`.
Similarity is the semantic core; salience breaks ties toward important memories;
recency (only when a clock is supplied) favors fresh ones.

**Embedding fallback.** Zero-dep `HashingEmbedder` hashes tokens into a
bag-of-words vector and ranks by cosine — lexical, not semantic. The optional
`SentenceTransformerEmbedder` gives real semantic recall. The store always works;
the fallback is honestly labeled a fallback.

---

## File-by-file (what each does and the line to look at)

- **`agentmemory/memory_types.py`** — the three memory dataclasses on a shared
  `Memory` base + `to_dict`/`from_dict` for persistence. *Read this first.*
  Interviewer asks "what's a memory made of?" → open this file.

- **`agentmemory/store.py`** — the heart. `MemoryStore` with the five operations,
  ranking (similarity + salience + recency), JSON persistence, and the two
  embedders. Note `hashlib` (stable) vs builtin `hash()` — explain *why* (persist
  across sessions). The offline `_summarize_offline` fallback lives here too.

- **`agentmemory/tools.py`** — memory-as-tools. `MemoryTools` wraps the store's
  operations as callable tools with docstrings, plus `TOOL_SCHEMAS` (the JSON you
  hand a tool-calling API) and a `call(name, args)` dispatcher.

- **`agentmemory/agent.py`** — the demo agent loop: retrieve → respond → write.
  Degrades gracefully with no key (templated reply). The preference regex that
  promotes messages to semantic memories is here.

- **`agentmemory/config.py`** — loads settings from `.env` (key, model, proxy).
  One place for config; no secrets in code. `has_llm` gates the LLM paths.

- **`demo.py`** — three customer-support tickets, fixed integer clocks,
  cross-session recall of the customer's plan, contact preference, past issue,
  and a procedural handling rule.

- **`scripts/load_locomo.py`** — the honest bridge to a real public benchmark:
  ingests a LoCoMo-style multi-session conversation into the store and runs the
  benchmark questions as retrieval queries. Does not download or commit the data.

- **`tests/`** — 39 tests, all offline: store ranking, the three types,
  memory-as-tools, and the graceful no-key agent path (including cross-session
  recall via a persisted file).

---

## Likely interview questions + honest answers

**Q: Walk me through the project.**
Use the 30-second pitch, then trace the retrieve → respond → write flow above.

**Q: Why three memory types?**
Different lifetimes and value. Episodic is the plentiful raw log; semantic is the
distilled durable knowledge; procedural is rules to apply. Keeping them separate
lets you consolidate episodics into semantics and prune noise without risking
durable facts. (This shows you understand the *why*, not just the taxonomy.)

**Q: What is "memory-as-tools" and why do it?**
The five memory operations are exposed as tools the model can call, each with a
JSON schema. It makes remembering an explicit, inspectable action in the trace
instead of hidden plumbing, and drops into any tool-calling loop. It's the
strongest thing to say — it's the project's thesis and current research direction.

**Q: Why pass timestamps in instead of `datetime.now()`?**
Determinism. Reading the wall clock makes recency-dependent behavior flaky and
untestable. The caller owns the clock, so the library is a pure function of its
inputs — the demo replays sessions at fixed times and tests assert exact ranking.

**Q: How does retrieval rank memories?**
`similarity + w_sal·salience + w_rec·recency`. Similarity (cosine over the
embedder's vectors) is the core; salience lets important memories win ties;
recency favors fresh ones when a clock is given. Open `store.retrieve`.

**Q: Your zero-dep embedder — is it real semantic search?**
No, and I say so. It's lexical: it hashes tokens into a bag-of-words vector and
ranks by cosine, with stopword removal and a crude stemmer so "seats" matches
"seat". It will NOT match synonyms ("car"/"automobile"). It exists so the library
always runs; install the `embeddings` extra for real sentence-transformers recall.

**Q: Why `hashlib` and not builtin `hash()`?**
Because memories persist to disk and reload in a later session. Builtin `hash()`
is salted per-process, so the same token would hash to a different bucket next
run — silently breaking cross-session retrieval. `hashlib.md5` is stable across
processes. (This is a great answer — it shows you thought about persistence.)

**Q: How does consolidation work? When would you run it?**
`summarize_memories` takes several memory ids and distills them into one memory —
LLM if a key is set, else a deterministic join — optionally discarding the
sources (`replace=True`). You'd run it periodically ("sleep-time") to compress a
growing episodic log into stable semantic facts and forget noise. In this project
it's a manual operation; automating *when* is left to the caller.

**Q: How does it degrade with no API key?**
Retrieval and memory writes are unaffected (pure Python). Only the LLM paths fall
back: the chat reply becomes a templated read-back of recalled memories, and
consolidation uses the deterministic join. The demo and all 39 tests run this way.

**Q: What are the limitations?** (Answering this well signals maturity.)
Lexical fallback embedder; regex-based preference detection; manual (not
automatic) consolidation; linear scan (no vector index); hand-set salience/recency
weights. All listed in `DECISIONS.md` and the README.

**Q: How would you take this to production?**
Swap the store's linear scan for a real vector DB (pgvector/Qdrant/FAISS);
replace the regex preference-detector with an LLM classifier; run an automatic
consolidation loop with a forgetting policy; add per-user namespacing and access
control on memories (privacy is real here); and evaluate recall quality with a
labeled set (that's what my rag-eval-harness project is for).

**Q: How is this different from just RAG?**
RAG retrieves from a fixed document corpus. Agent memory is *written by the agent
itself over time* from interactions, is typed (episodic/semantic/procedural), and
gets consolidated and forgotten. The retrieval machinery rhymes with RAG, but the
lifecycle — write, consolidate, prune — is the new part.

---

## What to be able to DO live (not just say)

1. Run `uv run python demo.py` and narrate the cross-ticket recall (the customer
   never restates their Enterprise plan in ticket 3, yet the agent recalls it).
2. Run `uv run pytest -v` and explain the `test_cross_session_recall` test.
3. Open `store.retrieve` and walk the `similarity + salience + recency` scoring.
4. Open `tools.py` and show one tool + its schema, and explain memory-as-tools.
5. Open `scripts/load_locomo.py` and explain how you'd score this store on the
   public LoCoMo / LongMemEval long-conversation memory benchmarks.

If you can do those four things, you understand this project as well as anyone
who wrote it. That's the honest bar — clear it and the "did you really build
this?" question answers itself.
