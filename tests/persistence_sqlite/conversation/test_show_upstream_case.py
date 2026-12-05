"""Show the raw rows for the upstream stub contract — the case where the survivor's text
DIFFERS from the suppressed row's text.

Upstream deliberately keeps the FULL text and drops the STUB, so a content-equality guard
cannot express that case. This prints every column that could carry the "which row does
this stand for" link: repair_target, absorbed_message_uids, tool_call_uids.
"""
from __future__ import annotations

import sqlite3

import pytest

from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from tests.persistence_sqlite.conftest import store_for

SID = "stub-shape"
FULL = "FULL " * 20
STUB = "[read_file] pruned stub"
METADATA = {"tool_result_metadata": {"lines": 20}}
COLUMNS = ("id, role, active, compacted, display_order, timestamp, message_uid, "
           "absorbed_message_uids, tool_call_uids, tool_call_uid, display_identity, "
           "length(content) len, substr(content,1,50) head")


@pytest.fixture
def store(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "cli"))
    return store


def _rows(scope):
    con = sqlite3.connect(store_for(scope))
    con.row_factory = sqlite3.Row
    out = [dict(r) for r in con.execute(
        f"SELECT {COLUMNS} FROM messages WHERE session_id=? ORDER BY display_order, id", (SID,)).fetchall()]
    con.close()
    return out


def _show(scope, label):
    print(f"\n=== {label} ===")
    for r in _rows(scope):
        vis = "VIS" if (r["active"] == 1 or r["compacted"] == 1) else "hid"
        print(f"  id={r['id']:<4} act={r['active']} comp={r['compacted']} disp={r['display_order']:<4} "
              f"ts={r['timestamp']:.4f} uid={str(r['message_uid'])[:10]} tcuid={str(r['tool_call_uid'])[:10]}")
        print(f"       absorbed={r['absorbed_message_uids']} "
              f"tcuids={r['tool_call_uids']} ident={str(r['display_identity'])[:16]}")
        print(f"       {vis} len={r['len']:<6} {r['head']!r}")


def test_stub_shape(store, scope_a):
    store.messages.append_batch(SID, [
        NewMessage("user", "read it", timestamp=100.0),
        NewMessage("assistant", "", timestamp=101.0,
                   tool_calls=({"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},)),
        NewMessage("tool", FULL, timestamp=102.0, tool_call_id="call-1", tool_name="read_file",
                   display_metadata=METADATA),
        NewMessage("assistant", "done reading", timestamp=103.0),
    ])
    _show(scope_a, "after append")

    history = [m.as_openai_message() for m in
               store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))]
    next(m for m in history if m["role"] == "tool")["content"] = STUB
    store.messages.compact(SID, [NewMessage("user", "summary 1", timestamp=150.0),
                                 *(NewMessage.from_live(m) for m in history if not m.get("_compressed_summary"))])
    _show(scope_a, "after compaction with a stub")

    print("\n=== DISPLAY ===")
    for r in store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.DISPLAY)):
        print(f"  {r.role}: {str(r.content)[:50]!r}")
