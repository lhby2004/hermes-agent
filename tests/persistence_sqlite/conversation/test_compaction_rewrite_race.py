"""A compaction stores a message once, even when another surface rewrote the transcript.

A row the compressor holds can also sit above the commit watermark (flushed after the
watermark was read). The carried copy stands for that row only when the replacement names
it (``repair_target``, else ``message_uid``) and replays as it, or is the compressor's own
rewrite of its current version; anything unproven is still cloned after the compacted set,
so a message may be stored twice but the model never loses an input or keeps a stale one.

The failure this pins down: a surface rewrote the transcript BETWEEN the compaction's
snapshot and its commit (``replace_transcript(..., PRESERVE_EXISTING_ARCHIVE)``, as the
ACP persist path and the gateway's ``rewrite_transcript`` both do). The rewritten rows get
fresh ids but keep their ``message_uid``, so the row address the held copy names now points
at an archived row. The held copy could then no longer be matched to the live row, and the
compaction cloned it — "cloning it too stores the message twice, with a fresh id and
timestamp each" (#137197). The message was then stored three times (the original, the
rewrite, the clone) and the display painted it twice.

The fix: ``_index_held_dicts`` records the uid even when the dict also names a row, so the
held copy can claim the row by uid after the rewrite.

Measured on this machine before the fix: the three held messages were stored 3x each.
After: 2x each (the archived original and its carried copy), and the display paints each
message once.
"""

from __future__ import annotations

import sqlite3

import pytest

from persistence.conversation.messages import (
    ConversationRequest, NewMessage, ReplaceMode, TranscriptRead, TranscriptView,
)
from persistence.conversation.sessions import NewSession
from tests.persistence_sqlite.conftest import store_for

SID = "sess-compaction-rewrite-race"
SUMMARY_TEXT = "[CONTEXT COMPACTION] summary of the earlier turns"
SUMMARY = NewMessage("user", SUMMARY_TEXT)


@pytest.fixture
def store(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "test"))
    for i in range(4):
        store.messages.append(SID, NewMessage("user" if i % 2 == 0 else "assistant", f"old turn {i}"))
    return store


def _rows(scope) -> list[dict]:
    with sqlite3.connect(store_for(scope)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT id, active, compacted, content, message_uid, display_order FROM messages "
            "WHERE session_id = ? ORDER BY id", (SID,))]


def _held(store, count: int) -> list[NewMessage]:
    """The compressor's row-addressed copies of the last ``count`` live rows."""
    loaded = store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))[-count:]
    return [NewMessage.from_live(m.as_openai_message()) for m in loaded]


def _display(store) -> list[str]:
    return [str(r.content) for r in
            store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.DISPLAY))]


def test_a_rewrite_between_the_snapshot_and_the_commit_does_not_clone_the_held_tail(store, scope_a):
    """The held tail is stored once per message: the archived original and its carried copy."""
    watermark = store.messages.active_watermark(SID)
    store.messages.append(SID, NewMessage("user", "run a command"))
    store.messages.append(SID, NewMessage("tool", "[terminal] ran `cmd`"))
    store.messages.append(SID, NewMessage("assistant", "done"))

    held = _held(store, 3)
    assert all(m.repair_target for m in held), "the held copies must name their rows"

    # the competing rewrite: the surface re-persists the same turns with fresh ids, keeping
    # their message_uid — so the row addresses the held copies name now point at archived rows.
    live = store.messages.read_conversation(SID)
    rewritten = [NewMessage.from_live(m.as_openai_message()) for m in live]
    store.messages.replace_transcript(SID, rewritten, ReplaceMode.PRESERVE_EXISTING_ARCHIVE)

    store.messages.compact(SID, [SUMMARY, *held], watermark=watermark, carried_tail_count=3)

    rows = _rows(scope_a)
    by_uid: dict[str, list[dict]] = {}
    for row in rows:
        if row["message_uid"]:
            by_uid.setdefault(row["message_uid"], []).append(row)

    # no message may be stored more than twice: the archived original and its carried copy
    too_many = {uid: len(rs) for uid, rs in by_uid.items() if len(rs) > 2}
    assert not too_many, f"a message was stored more than twice: {too_many}"

    # and the display paints each message once
    painted = _display(store)
    assert len(painted) == len(set(painted)), f"the display paints a message twice: {painted}"
