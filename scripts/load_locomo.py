"""
load_locomo.py — bridge from this MemoryStore to a public long-conversation
memory benchmark (LoCoMo-style), WITHOUT downloading or committing the dataset.

Why this exists
---------------
The offline demo (demo.py) is synthetic and self-contained so it always runs.
This script shows the *honest next step*: how you would feed a real, public
long-term-conversational-memory benchmark into this store and score retrieval.

  - LoCoMo: "Evaluating Very Long-Term Conversational Memory of LLM Agents"
    (Maharana et al., Snap Research, ACL 2024).
    Project + data: https://snap-research.github.io/locomo/
  - LongMemEval: "Benchmarking Chat Assistants on Long-Term Interactive Memory"
    (Wu et al., ICLR 2025).
    Repo: https://github.com/xiaowu0162/LongMemEval

This script does NOT fetch, vendor, or commit either dataset — they have their
own licenses and hosting. You obtain a LoCoMo JSON file yourself from the project
page and pass its path in. With no path, the script prints instructions and exits
cleanly, so it is safe to run in CI / air-gapped environments.

It also does not claim a benchmark result: it demonstrates the *ingestion +
retrieval* wiring (the part this library is responsible for). A full, fair eval
would use the `embeddings` extra (the zero-dep lexical embedder underperforms on
paraphrase-heavy questions) and the benchmark's own scoring.

Expected LoCoMo-ish shape (tolerant — real files vary by release; adapt the
`_iter_*` helpers to the exact schema you downloaded):

    [
      {
        "conversation": {
          "session_1": [ {"speaker": "Alice", "text": "..."}, ... ],
          "session_2": [ ... ],
          ...
        },
        "qa": [ {"question": "...", "answer": "..."}, ... ]
      },
      ...
    ]

Timestamps: we assign a monotonically increasing integer clock across all turns
(no datetime.now()), matching the library's "caller owns the clock" contract, so
recency ordering during retrieval is deterministic and session order is honored.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterator

# Import the library the same way the tests/demo do; guarded so a helpful error
# is shown if the script is run from the wrong directory / without PYTHONPATH.
try:
    from agentmemory import MemoryStore, MemoryTools
    from agentmemory.memory_types import MemoryType
except ImportError as exc:  # pragma: no cover - environment/path issue
    print(
        "Could not import agentmemory. Run from the repo root with:\n"
        "  PYTHONPATH=. python scripts/load_locomo.py [path/to/locomo.json]"
    )
    raise SystemExit(1) from exc


INSTRUCTIONS = """\
No dataset path given (and this script never downloads the data itself).

To evaluate this MemoryStore on the LoCoMo long-term conversational-memory
benchmark:

  1. Get the data from the project page (respect its license):
       https://snap-research.github.io/locomo/
     (LongMemEval is an alternative: https://github.com/xiaowu0162/LongMemEval)

  2. Save the JSON locally, e.g. ./locomo.json  (NOT committed to this repo).

  3. Run:
       PYTHONPATH=. python scripts/load_locomo.py ./locomo.json

  4. For a fair score, install the semantic embedder first:
       uv sync --extra embeddings
     The zero-dependency lexical fallback underperforms on paraphrase-heavy
     questions; that limitation is documented in the README.

This script ingests each conversation session-by-session into the store (episodic
memories on a monotonic integer clock) and then runs the benchmark questions as
retrieval queries, reporting how often the gold answer's text is recalled in the
top-k. That is the ingestion + retrieval wiring; plug in the benchmark's official
scoring for a real number.
"""


def _iter_sessions(sample: dict[str, Any]) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """
    Yield (session_key, turns) for a single LoCoMo sample. Tolerant of a couple
    of shapes seen across releases: a `conversation` dict of session_N -> turns,
    or a top-level `sessions` list. Adapt to your exact download if needed.
    """
    conv = sample.get("conversation") or sample.get("sessions") or {}
    if isinstance(conv, dict):
        # session_1, session_2, ... — sort by the trailing integer if present
        def _key(k: str) -> tuple[int, str]:
            digits = "".join(ch for ch in k if ch.isdigit())
            return (int(digits) if digits else 0, k)

        for key in sorted(conv.keys(), key=_key):
            turns = conv[key]
            if isinstance(turns, list):
                yield key, turns
    elif isinstance(conv, list):
        for i, turns in enumerate(conv, start=1):
            if isinstance(turns, list):
                yield f"session_{i}", turns


def _turn_text(turn: dict[str, Any]) -> str:
    """Pull a natural-language line out of a turn dict, tolerant of field names."""
    speaker = turn.get("speaker") or turn.get("role") or "speaker"
    text = turn.get("text") or turn.get("content") or turn.get("utterance") or ""
    return f"{speaker}: {text}".strip()


def _iter_qa(sample: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """Yield (question, gold_answer_text) pairs for a sample."""
    for qa in sample.get("qa") or sample.get("questions") or []:
        if not isinstance(qa, dict):
            continue
        q = qa.get("question") or qa.get("query") or ""
        a = qa.get("answer") or qa.get("gold") or ""
        if q:
            yield str(q), str(a)


def ingest_sample(store: MemoryStore, tools: MemoryTools, sample: dict[str, Any],
                  start_clock: int = 1) -> int:
    """
    Write every conversation turn of one sample into the store as an episodic
    memory, using a monotonically increasing integer clock. Returns the next
    free clock value so multiple samples can share a store without clashing.
    """
    clock = start_clock
    for session_key, turns in _iter_sessions(sample):
        for turn in turns:
            text = _turn_text(turn)
            if not text:
                continue
            # memory-as-tools write: explicit and inspectable, no wall clock.
            tools.store_memory(
                text,
                mem_type="episodic",
                timestamp=clock,
                salience=0.5,
                metadata={"session": session_key},
            )
            clock += 1
    return clock


def evaluate(path: Path, k: int = 5) -> None:
    """Ingest a LoCoMo-style file and report top-k recall of gold-answer text."""
    data = json.loads(path.read_text(encoding="utf-8"))
    samples = data if isinstance(data, list) else [data]

    store = MemoryStore()  # in-memory; swap in path=... to persist across runs
    tools = MemoryTools(store)

    total_turns = 0
    clock = 1
    for sample in samples:
        clock = ingest_sample(store, tools, sample, start_clock=clock)
    total_turns = clock - 1

    hits = 0
    total_q = 0
    for sample in samples:
        for question, gold in _iter_qa(sample):
            total_q += 1
            recalled = store.retrieve(question, k=k, now=clock)
            gold_l = gold.lower().strip()
            if gold_l and any(gold_l in m.text.lower() for m in recalled):
                hits += 1

    print(f"Ingested {len(samples)} sample(s), {total_turns} conversation turns.")
    print(f"  episodic memories in store: {len(store.by_type(MemoryType.EPISODIC))}")
    if total_q:
        pct = 100.0 * hits / total_q
        print(f"Top-{k} gold-text recall: {hits}/{total_q}  ({pct:.1f}%)")
        print(
            "NOTE: this is a simple substring-recall proxy on the zero-dep "
            "lexical embedder, NOT the official LoCoMo metric. Use the "
            "`embeddings` extra and the benchmark's own scoring for a real number."
        )
    else:
        print("No QA pairs found in this file — adapt _iter_qa to its schema.")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(INSTRUCTIONS)
        return 0
    path = Path(argv[1])
    if not path.exists():
        print(f"File not found: {path}\n")
        print(INSTRUCTIONS)
        return 1
    evaluate(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
