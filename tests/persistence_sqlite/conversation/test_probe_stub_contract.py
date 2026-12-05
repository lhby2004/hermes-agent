"""The upstream stub contract, reproduced EXACTLY as upstream builds it, with the rows dumped.

Upstream's own test (test_compacted_tool_paints_once.py) says: a compaction that carries a
tool result forward as a shortened stub (same uid and timestamp) must leave every display
read painting that tool result ONCE, as the archived FULL original, while the model keeps
the stub.

The upstream SQL guard is therefore keyed on (same uid, same timestamp, an earlier
compacted carry). This file prints the rows both generations produce, so the guard's rule
can be compared against the production resume shape on the same terms.
"""
from __future__ import annotations

import sqlite3

import pytest

from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession

SID = "stub-display"
FULL = "FULL " * 1000
STUB = "[read_file] pruned stub"
METADATA = {"tool_result_metadata": {"lines": 1000}}
DISPLAY = TranscriptRead(view=TranscriptView.DISPLAY)


def seed(store) -> None:
    store.sessions.create(NewSession(SID, "test"))
    store.messages.append_batch(SID, [
        NewMessage("user", "read it", timestamp=100.0),
        NewMessage("assistant", "", timestamp=101.0,
                   tool_calls=({"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},)),
        NewMessage("tool", FULL, timestamp=102.0, tool_call_id="call-1", tool_name="read_file", display_metadata=METADATA),
        NewMessage("assistant", "done reading", timestamp=103.0),
    ])


def compact_with_stub(store, generation: int) -> None:
    history = [m.as_openai_message() for m in store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))]
    next(m for m in history if m["role"] == "tool")["content"] = STUB
    store.messages.compact(SID, [NewMessage("user", f"summary {generation}", timestamp=150.0 + generation),
                                 *(NewMessage.from_live(m) for m in history if not m.get("_compressed_summary"))])


def _dump(scope, label):
    from tests.persistence_sqlite.conftest import store_for
    print(f"\n--- {label}: RAW ROWS ---")
    with sqlite3.connect(store_for(scope)) as conn:
        conn.row_factory = sqlite3.Row
        for r in conn.execute(
                "SELECT id, role, active, compacted, timestamp, display_order, message_uid, "
                "       substr(content,1,30) AS head, length(content) AS len "
                "FROM messages WHERE session_id = ? ORDER BY id", (SID,)):
            print(f"  id={r['id']:<3} role={r['role']:<9} act={r['active']} comp={r['compacted']} "
                  f"ts={r['timestamp']:<12.4f} disp={r['display_order']!s:<5} "
                  f"uid={(r['message_uid'] or '')[:10]:<10} len={r['len']:<6} {r['head']!r}")


def _painted(store):
    return [[m.content[:20] for m in read if m.role == "tool"] for read in (
        store.messages.read_resume_conversations(SID).display,
        store.messages.read_transcript(SID, DISPLAY),
        store.messages.read_conversation(SID, ConversationRequest(view=TranscriptView.DISPLAY)),
    )]


@pytest.mark.parametrize("generations", [1, 2], ids=["once", "carried-again"])
def test_probe_stub_contract(backend, scope_a, generations):
    store = backend.open(scope_a)
    seed(store)
    for generation in range(1, generations + 1):
        compact_with_stub(store, generation)
    _dump(scope_a, f"UPSTREAM STUB CONTRACT, generations={generations}")
    print("  PAINTED tool rows:", _painted(store))
    print("  MODEL tool rows:", [m.content[:20] for m in store.messages.read_conversation(SID) if m.role == "tool"])
