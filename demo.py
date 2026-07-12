"""
demo.py — the whole point, in one runnable script.

It plays THREE separate customer-support "sessions" (support tickets) with the
SAME customer, persisting memory to a JSON file between them. Each session is a
different ticket, days apart, likely handled by a "different agent" — yet the
support agent should still know who this customer is.

The interesting moment is session 3: the customer opens a fresh ticket WITHOUT
restating their plan or contact preference, and the agent recalls the facts it
learned back in session 1 — plus a past unresolved issue (episodic) and a
learned handling rule (procedural).

Run it:

    uv run python demo.py
    # or, with no uv:  python demo.py

It runs fully offline (no GROQ_API_KEY needed). If you DO set a key, the agent's
replies come from Groq using the recalled memories; either way the memory recall
is real. All timestamps are fixed integers — no datetime.now() — so the demo is
deterministic and replayable.
"""

from __future__ import annotations

from pathlib import Path

from agentmemory import MemoryAgent, MemoryStore, MemoryTools, load_config
from agentmemory.memory_types import MemoryType

MEMORY_FILE = Path("demo_memory.json")


def banner(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def run_session(session_no: int, base_ts: int, messages: list[str]) -> None:
    """
    A 'session' = a fresh process-like scope that re-opens the SAME memory file.
    In a real support system each ticket would be a separate program run (maybe a
    different agent entirely); here we just re-construct the store from disk to
    prove the customer's history persists across tickets.
    """
    cfg = load_config()
    # Re-open the store from the JSON file -> memory survives across sessions.
    store = MemoryStore(path=MEMORY_FILE)
    agent = MemoryAgent(store, config=cfg)

    banner(f"TICKET / SESSION {session_no}  (memories on disk: {len(store)})")
    for i, msg in enumerate(messages):
        now = base_ts + i  # fixed integer clock — no wall clock anywhere
        turn = agent.respond(msg, now=now)
        print(f"\n[t={now}] CUSTOMER : {msg}")
        if turn.retrieved:
            print("          RECALLED:")
            for m in turn.retrieved:
                print(f"            - [{m.mem_type.value}] {m.text}")
        else:
            print("          RECALLED: (nothing yet)")
        print("          SUPPORT AGENT:")
        for line in turn.reply.splitlines():
            print(f"            {line}")
        print(f"          (used LLM: {turn.used_llm})")


def main() -> None:
    # Start from a clean slate so the demo is reproducible on every run.
    if MEMORY_FILE.exists():
        MEMORY_FILE.unlink()

    # SESSION 1 — first ticket. The customer states durable facts (plan +
    # contact preference) and reports a problem that ends UNRESOLVED. (t = 100..)
    run_session(
        1,
        base_ts=100,
        messages=[
            "Hi, I'm reaching out about our account.",
            "I am an Enterprise plan customer, by the way.",  # <- durable fact
            "I prefer email over phone for any follow-ups.",   # <- durable pref
            "Also, our invoice #4471 was double-charged last month.",  # <- issue
        ],
    )

    # Between tickets, a supervisor records a HANDLING RULE for this customer as
    # a PROCEDURAL memory (memory-as-tools: an explicit, inspectable write). This
    # is the "learned rule the agent should apply next time" example. (t = 150)
    banner("BETWEEN TICKETS: supervisor records a handling rule (procedural)")
    cfg = load_config()
    store = MemoryStore(path=MEMORY_FILE)
    tools = MemoryTools(store, config=cfg)
    result = tools.store_memory(
        "For this customer, always escalate billing issues to tier-2 support.",
        mem_type="procedural",
        timestamp=150,
        salience=1.0,
        metadata={"source": "supervisor_rule", "topic": "billing"},
    )
    print("Stored PROCEDURAL rule via store_memory tool:")
    print(f"  memory_id={result['memory_id']}  stored={result['stored']}")
    print("  text=For this customer, always escalate billing issues to tier-2 support.")

    # SESSION 2 — a second, unrelated ticket, so the store isn't trivially small
    # and recall has to compete with noise. (t = 200..)
    run_session(
        2,
        base_ts=200,
        messages=[
            "Quick question - how do I reset a team member's password?",
        ],
    )

    # SESSION 3 — the payoff. A brand-new billing ticket. The customer does NOT
    # restate their plan, their contact preference, or the old invoice. The agent
    # should RECALL all of it, and the handling rule should be on hand. (t = 300)
    run_session(
        3,
        base_ts=300,
        messages=[
            "Hi again - I'm seeing another billing charge I don't recognize.",
        ],
    )

    # Prove the recall explicitly, independent of the templated phrasing.
    banner("CROSS-SESSION RECALL CHECK")
    store = MemoryStore(path=MEMORY_FILE)
    query = "what plan is this customer on"
    hits = store.retrieve(query, k=5, now=300)
    print(f'Query: "{query}"')
    print("Top memories recalled:")
    for m in hits:
        print(f"  - [{m.mem_type.value}] {m.text}")
    recalled_plan = any("enterprise plan" in m.text.lower() for m in hits)
    print()
    if recalled_plan:
        print("PASS: the agent recalled the Enterprise-plan fact from session 1")
        print("      even though session 3 never restated it. The customer's")
        print("      history persisted across tickets and surfaced by relevance.")
        print("      This is the point: support agents no longer lose context")
        print("      between tickets.")
    else:
        print("NOTE: the Enterprise-plan fact was not in the top hits.")

    # Show that each memory TYPE is being used: the stable fact/pref (semantic),
    # the past unresolved issue (episodic), and the handling rule (procedural).
    banner("WHAT THE AGENT NOW KNOWS ABOUT THIS CUSTOMER")
    contact = store.retrieve("email or phone contact preference", k=1, now=300)
    if contact:
        print(f"Contact preference : [{contact[0].mem_type.value}] {contact[0].text}")
    issue = store.retrieve("double charged invoice billing problem", k=1, now=300)
    if issue:
        print(f"Past issue         : [{issue[0].mem_type.value}] {issue[0].text}")
    rule = store.by_type(MemoryType.PROCEDURAL)
    if rule:
        print(f"Handling rule      : [{rule[0].mem_type.value}] {rule[0].text}")

    banner("WHAT'S IN MEMORY NOW")
    print(f"Total memories: {len(store)}")
    print(f"  semantic (stable facts/prefs)   : {len(store.by_type(MemoryType.SEMANTIC))}")
    print(f"  episodic (things that happened) : {len(store.by_type(MemoryType.EPISODIC))}")
    print(f"  procedural (rules to apply)     : {len(store.by_type(MemoryType.PROCEDURAL))}")
    print(f"\nMemory file: {MEMORY_FILE.resolve()}")


if __name__ == "__main__":
    main()
