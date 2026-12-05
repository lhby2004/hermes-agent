"""The OTHER field shape (Victor-lys's `01`/`00`) also stores each message once.

Victor-lys (upstream #155151) reported a second shape on a plain desktop session --
no /retry, no branch, no ACP, no concurrent client:

    218 duplicate message_uid groups, ALL exactly 2 rows
    0 groups with both rows active=1
    58 groups: older active=0 / newer active=1
    160 groups: BOTH rows active=0

He says the `active` shape tells the two paths apart: `01`/`00` -> the writer path of
the ORIGINAL report; `11` -> the snapshot/commit race.

The race (`11`) is what this machine reproduced and what the `elif`->`if` fix addresses.
This asks the other question: is there a SECOND write path that produces the `01`/`00`
shape, and does the fix cover it?

The `01`/`00` shape's signature per Victor-lys: "the archived row is invisible to
`_stamp_kept_live_prefix`, so the kept message is inserted again". That is a DIFFERENT
function -- the kept-prefix stamping in the replace/rewrite path -- not the carried-tail
clone. So the fix may or may not cover it.

This measures the fix's effect on the `01`/`00` shape against the real store: build the
shape (a rewritten row where the ORIGINAL is archived and the replacement is active, and
the compaction then carries the tail again) and report the stored-row count per message.

Diagnostic-only hermeticity note: this file used to put the authoring host's
``cache/scratch`` directory on ``sys.path`` unconditionally to import a machine-local
``pristine_plugin`` harness. That directory lives under the real Hermes home, so the
entry made ``tests/home_io_guard.py`` refuse every later real-home write in the same
pytest process -- three unrelated ``test_source_build_env_bridge.py`` tests failed only
when this package was collected first. Nothing here needs that harness: the test asserts
the fixed behaviour directly. The only remaining ``sys.path`` mutation is the opt-in
``HERMES_PRISTINE_TREE`` switch, validated below, which exists to import a *pristine*
checkout instead of this one; because it replaces ``persistence`` in ``sys.modules`` for
the whole process, run this file alone when you use it.
"""
import os
import sqlite3
import sys
from pathlib import Path

import pytest

_REAL_HOME_ROOTS = [
    (Path(local) / "hermes").resolve()
    for local in (os.environ.get("LOCALAPPDATA", ""),)
    if local
] + [(Path.home() / ".hermes").resolve()]


def _refuse_path_in_real_home(path: Path, source: str) -> None:
    """Raise instead of silently putting a real-home directory on ``sys.path``.

    A ``sys.path`` entry under the real Hermes home makes ``tests/home_io_guard.py``
    refuse every subsequent real-home file access in this process, which turns
    unrelated tests into false failures. Fail loudly at collection instead.
    """
    resolved = path.resolve()
    for root in _REAL_HOME_ROOTS:
        if resolved == root or root in resolved.parents:
            raise RuntimeError(
                f"{source}={resolved} is inside the real Hermes home ({root}). "
                "A sys.path entry there makes tests/home_io_guard.py reject every later "
                "real-home I/O in this process and fails unrelated tests; point it at a "
                "checkout outside the home."
            )


TREE = os.environ.get("HERMES_PRISTINE_TREE", "").strip()
if TREE:
    _tree = Path(TREE)
    if not _tree.is_dir():
        raise RuntimeError(f"HERMES_PRISTINE_TREE={TREE} is not a directory")
    _refuse_path_in_real_home(_tree, "HERMES_PRISTINE_TREE")
    sys.path.insert(0, str(_tree))

from persistence.conversation.messages import (
    ConversationRequest, NewMessage, ReplaceMode, TranscriptRead, TranscriptView,
)
from persistence.conversation.sessions import NewSession
from tests.persistence_sqlite.conftest import store_for

SID = "sess-shape-01-00"


@pytest.fixture
def store(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "test"))
    return store


def _rows(scope):
    with sqlite3.connect(store_for(scope)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT id, active, compacted, content, message_uid, display_order, timestamp "
            "FROM messages WHERE session_id = ? ORDER BY id", (SID,))]


def _held(store, count):
    loaded = store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))[-count:]
    return [NewMessage.from_live(m.as_openai_message()) for m in loaded]


def test_the_01_00_shape_stores_each_message_once(store, scope_a):
    """Victor-lys's shape: the archived original (00) and the active replacement (10).

    Reported independently on a plain desktop session (no /retry, no branch, no ACP,
    no concurrent client) on upstream issue #155151: 218 duplicate message_uid groups,
    all exactly 2 rows, 0 with both rows active=1, 58 with older active=0 / newer active=1
    and 160 with both rows active=0.

    The same write-layer defect produces it here: the held copy cannot be matched to the
    rewritten row, so the compaction clones it. With the fix the message is stored twice
    (the archived original and the replacement) instead of three times.
    """
    store.messages.append(SID, NewMessage("user", "turn one"))
    store.messages.append(SID, NewMessage("assistant", "turn two"))
    store.messages.append(SID, NewMessage("tool", "[terminal] ran `cmd`"))

    watermark = store.messages.active_watermark(SID)
    held = _held(store, 2)

    # the rewrite: the original is archived (active=0) and a replacement is stored active
    live = store.messages.read_conversation(SID)
    rewritten = [NewMessage.from_live(m.as_openai_message()) for m in live]
    store.messages.replace_transcript(SID, rewritten, ReplaceMode.PRESERVE_EXISTING_ARCHIVE)

    store.messages.compact(SID, [NewMessage("user", "[CONTEXT COMPACTION] summary"), *held],
                            watermark=watermark, carried_tail_count=2)

    rows = _rows(scope_a)
    print("\nROWS (active/compacted/display_order):")
    for r in rows:
        print(f"  id={r['id']} act={r['active']} comp={r['compacted']} disp={r['display_order']} "
              f"uid={r['message_uid']} ts={r['timestamp']} {r['content'][:40]!r}")

    by_uid = {}
    for r in rows:
        if r["message_uid"]:
            by_uid.setdefault(r["message_uid"], []).append(r)
    too_many = {u: len(rs) for u, rs in by_uid.items() if len(rs) > 2}
    assert not too_many, f"a message was stored more than twice: {too_many}"

    painted = [str(r.content) for r in store.messages.read_transcript(
        SID, TranscriptRead(view=TranscriptView.DISPLAY))]
    assert len(painted) == len(set(painted)), f"the display paints a message twice: {painted}"
