"""Fast, explicit proof of the shipped display guard's semantics (pytest form).

Inserts the exact row shapes that matter into a real store, then reads them back through
the REAL display reader.

The shapes are the ones measured in the live database (a post-reboot session resume) and in
the 888 MB pre-cleanup backup (where one uid carries two DIFFERENT tool results):

  1. a resume re-insert: original row + compacted carry + the re-insert, the re-insert
     repeating the original's text verbatim in a NEW slot -> ONE paint, the carry survives
  2. two different messages that REUSED one uid and one tool_call_id -> BOTH paint
  3. two renderings of one tool call (summary vs raw result), same timestamp -> BOTH paint
  4. a legitimate edit history: two plain rows, same uid, different content -> BOTH paint
  5. a lone row -> paints
  6. a plain archived row must not suppress the group's visible copy
"""
from __future__ import annotations

import sqlite3

import pytest

from persistence.conversation.messages import TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from tests.persistence_sqlite.conftest import store_for

SID = "sess_guard"


@pytest.fixture
def store(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "proof"))
    return store


def _insert(scope, **kw):
    con = sqlite3.connect(store_for(scope))
    con.row_factory = sqlite3.Row
    cols = [r[1] for r in con.execute("PRAGMA table_info(messages)").fetchall()]
    base = dict(role="tool", content="", timestamp=1.0, display_order=None, active=1,
                compacted=0, message_uid=None, display_metadata=None, tool_call_id=None,
                tool_name=None, tool_calls=None, api_content=None, display_kind=None,
                platform_message_id=None, token_count=None, display_identity=None,
                session_id=SID)
    base.update(kw)
    # A row without a display_identity is treated as a legacy row: the reader backfills
    # display orders instead of using the display projection, so the guard would not run.
    # Real rows always carry one; compute it the way the store does.
    if base["display_identity"] is None and base["display_order"] is not None:
        from persistence.sqlite.conversation._store.messages import _display_identity
        base["display_identity"] = _display_identity(
            (base["role"], base["content"], base["timestamp"], base["tool_call_id"],
             base["tool_calls"], base["tool_name"]))
    keys = [k for k in base if k in cols]
    q = f"INSERT INTO messages ({','.join(keys)}) VALUES ({','.join('?' * len(keys))})"
    con.execute(q, [base[k] for k in keys])
    con.commit()
    con.close()


def _painted(store):
    rows = list(store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.DISPLAY)))
    out = []
    for r in rows:
        uid = getattr(r, "message_uid", None)
        content = getattr(r, "content", None)
        out.append((uid, str(content)))
    return out


def test_guard_semantics(store, scope_a):
    # case 1: upstream's rule — a compaction carries a row forward SHORTENED: the archived
    # original (full text) keeps painting, the carried stub does not.
    _insert(scope_a, role="tool", content='{"output": "FULL"}', timestamp=100.0, display_order=10,
            active=0, compacted=1, message_uid="U1", tool_call_id="c1")
    _insert(scope_a, role="tool", content="STUB", timestamp=100.0, display_order=20,
            active=1, compacted=0, message_uid="U1", tool_call_id="c1")
    # case 2: upstream's edit history — two rows share a uid, the later one is LIVE and
    # carries the edited text; both must paint. The role gate stays 'tool', so an assistant
    # group is not touched by the guard at all.
    _insert(scope_a, role="assistant", content="v1 draft", timestamp=200.0, display_order=30,
            active=0, compacted=1, message_uid="U2")
    _insert(scope_a, role="assistant", content="v2 edited", timestamp=210.0, display_order=40,
            active=1, compacted=0, message_uid="U2")
    # case 3: the post-reboot resume shape — the original row and the re-insert repeat the
    # same text; the compacted carry holds the full result and keeps the slot.
    _insert(scope_a, role="tool", content="SUMMARY", timestamp=300.0, display_order=50,
            active=0, compacted=0, message_uid="U3", tool_call_id="c3")
    _insert(scope_a, role="tool", content='{"output": "FULL"}', timestamp=300.0, display_order=50,
            active=0, compacted=1, message_uid="U3", tool_call_id="c3")
    _insert(scope_a, role="tool", content="SUMMARY", timestamp=400.0, display_order=60,
            active=0, compacted=1, message_uid="U3", tool_call_id="c3")
    # case 4: one uid and one tool_call_id reused by two DIFFERENT messages
    _insert(scope_a, role="tool", content="Tool 'todo_list' does not exist", timestamp=500.0,
            display_order=70, active=0, compacted=1, message_uid="U4", tool_call_id="c4")
    _insert(scope_a, role="tool", content="[todo] updated task list", timestamp=600.0,
            display_order=80, active=0, compacted=1, message_uid="U4", tool_call_id="c4")
    # case 5: two renderings of ONE tool call (summary vs raw result), same timestamp —
    # the later stub must not paint
    _insert(scope_a, role="tool", content='{"output": "B"}', timestamp=700.0, display_order=90,
            active=0, compacted=1, message_uid="U5", tool_call_id="c5")
    _insert(scope_a, role="tool", content="SUMMARY B", timestamp=700.0, display_order=100,
            active=0, compacted=1, message_uid="U5", tool_call_id="c5")
    # case 6: a lone row
    _insert(scope_a, role="tool", content="LONELY", timestamp=800.0, display_order=110,
            active=1, compacted=0, message_uid="U6", tool_call_id="c6")
    # case 7: plain archived row + live copy of the same uid
    _insert(scope_a, role="tool", content="PLAIN ARCHIVED", timestamp=900.0, display_order=120,
            active=0, compacted=0, message_uid="U7", tool_call_id="c7")
    _insert(scope_a, role="tool", content="LIVE COPY", timestamp=1000.0, display_order=130,
            active=1, compacted=0, message_uid="U7", tool_call_id="c7")
    # case 8: a compacted carry repeating a PLAIN ARCHIVED row's text, with NO other visible
    # row in the group — the group would lose its only painted row, so it must keep painting.
    _insert(scope_a, role="tool", content="ALONE ARCHIVED", timestamp=1100.0, display_order=140,
            active=0, compacted=0, message_uid="U8", tool_call_id="c8")
    _insert(scope_a, role="tool", content="ALONE ARCHIVED", timestamp=1200.0, display_order=150,
            active=0, compacted=1, message_uid="U8", tool_call_id="c8")
    # case 9: a LIVE tool row repeating a plain archived row's text — a live row is the
    # current text of its message, never a copy: it must paint.
    _insert(scope_a, role="tool", content="LIVE REPEAT", timestamp=1300.0, display_order=160,
            active=0, compacted=0, message_uid="U9", tool_call_id="c9")
    _insert(scope_a, role="tool", content="LIVE REPEAT", timestamp=1400.0, display_order=170,
            active=1, compacted=0, message_uid="U9", tool_call_id="c9")

    painted = _painted(store)
    print("\nPAINTED:")
    for uid, c in painted:
        print(f"   {uid}: {c!r}")

    def count(uid):
        return sum(1 for u, _ in painted if u == uid)

    # upstream's rule: the archived original paints, the carried stub does not
    assert count("U1") == 1, f"a carried stub must paint once, painted {count('U1')}x"
    assert any(u == "U1" and c == '{"output": "FULL"}' for u, c in painted), \
        "the archived original (full text) must be the survivor"
    # upstream's edit history: both versions paint
    assert count("U2") == 2, f"an edit history must paint both versions, painted {count('U2')}x"
    assert any(u == "U2" and c == "v2 edited" for u, c in painted), \
        "the live edit must not be suppressed"
    # the resume re-insert: the carry paints, the re-insert does not
    assert count("U3") == 1, f"a resume re-insert must paint once, painted {count('U3')}x"
    assert any(u == "U3" and c == '{"output": "FULL"}' for u, c in painted), \
        "the compacted carry (full text) must be the survivor"
    assert not any(u == "U3" and c == "SUMMARY" for u, c in painted), \
        "the re-insert (a copy of the original's text) must not paint"
    # a reused uid is two messages -> both must paint
    assert count("U4") == 2, f"two messages under one uid must both paint, painted {count('U4')}x"
    assert any(u == "U4" and c == "[todo] updated task list" for u, c in painted), \
        "the second message of a reused uid must not be suppressed"
    # two renderings of one call: the later stub does not paint
    assert count("U5") == 1, f"one call must paint once, painted {count('U5')}x"
    assert any(u == "U5" and c == '{"output": "B"}' for u, c in painted), \
        "the earlier full rendering must be the survivor"
    # a lone row
    assert count("U6") == 1, f"a lone row must paint, painted {count('U6')}x"
    # a plain archived row must not suppress the live copy
    assert count("U7") == 1, f"a plain archived row must not suppress the live copy, painted {count('U7')}x"
    # a group whose only visible row would be suppressed must keep painting it
    assert count("U8") == 1, f"a group with no keeper must keep its row, painted {count('U8')}x"
    # a live row repeating an archived row's text is the current text, not a copy
    assert count("U9") == 1, f"a live row must paint, painted {count('U9')}x"
    assert any(u == "U9" and c == "LIVE REPEAT" for u, c in painted), \
        "the live row must not be suppressed"
