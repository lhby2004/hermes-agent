"""Print the REAL rows the upstream contract scenarios produce.

Run: venv/Scripts/python.exe -m pytest tests/persistence_sqlite/conversation/test_probe_shapes.py -s -q

This is a diagnostic, not a test: it prints the rows of the two upstream contract
scenarios (the stub carry and the edit re-inserted with its uid) plus the production
resume shape, so the guard's rule can be derived from the rows instead of from a guess.
"""
from __future__ import annotations

import sqlite3

import pytest

from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession

SID = "sess1"
SUMMARY_TEXT = "[CONTEXT COMPACTION] summary of the earlier turns"
SUMMARY = NewMessage("user", SUMMARY_TEXT)


@pytest.fixture
def store(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "test"))
    for i in range(4):
        store.messages.append(SID, NewMessage("user" if i % 2 == 0 else "assistant", f"old turn {i}"))
    return store


def _dump(scope, label):
    from tests.persistence_sqlite.conftest import store_for
    print(f"\n--- {label}: RAW ROWS ---")
    with sqlite3.connect(store_for(scope)) as conn:
        conn.row_factory = sqlite3.Row
        for r in conn.execute(
                "SELECT id, role, active, compacted, timestamp, display_order, message_uid, "
                "       substr(content,1,46) AS head, length(content) AS len "
                "FROM messages WHERE session_id = ? ORDER BY id", (SID,)):
            print(f"  id={r['id']:<3} role={r['role']:<9} act={r['active']} comp={r['compacted']} "
                  f"ts={r['timestamp']:.6f} disp={r['display_order']!s:<6} "
                  f"uid={(r['message_uid'] or '')[:10]:<10} len={r['len']:<5} {r['head']!r}")


def _display(store):
    return [str(r.content) for r in store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.DISPLAY))]


def test_probe_stub_contract(store, scope_a):
    store.messages.append(SID, NewMessage("assistant", "call it"))
    store.messages.append_batch(SID, [NewMessage("tool", "FULL TEXT OF THE RESULT")])
    watermark = store.messages.active_watermark(SID)
    uid = store.messages.read_conversation(SID)[-1].message_uid
    store.messages.compact(SID, [SUMMARY, NewMessage("tool", "[read_file] pruned stub", message_uid=uid)],
                           watermark=watermark, carried_tail_count=1)
    _dump(scope_a, "SCENARIO 1: a tool result carried forward SHORTENED (the stub)")
    print("  DISPLAY:", _display(store))


def test_probe_edit_reinserted(store, scope_a):
    store.messages.append(SID, NewMessage("assistant", "v1 draft"))
    uid = store.messages.read_conversation(SID)[-1].message_uid
    store.messages.append_batch(SID, [NewMessage("assistant", "v2 edited", message_uid=uid)])
    watermark = store.messages.active_watermark(SID)
    store.messages.compact(SID, [SUMMARY, NewMessage("assistant", "v2 edited", message_uid=uid)],
                           watermark=watermark, carried_tail_count=1)
    _dump(scope_a, "SCENARIO 2: an edit re-inserted with its uid")
    print("  DISPLAY:", _display(store))


def test_probe_resume_shape(store, scope_a):
    store.messages.append(SID, NewMessage("assistant", "call it"))
    store.messages.append_batch(SID, [NewMessage("tool", "SUMMARY")])
    watermark = store.messages.active_watermark(SID)
    uid = store.messages.read_conversation(SID)[-1].message_uid
    store.messages.compact(SID, [SUMMARY, NewMessage("tool", "SUMMARY", message_uid=uid)],
                           watermark=watermark, carried_tail_count=1)
    _dump(scope_a, "SCENARIO 3: the compaction carry")
    print("  DISPLAY:", _display(store))
