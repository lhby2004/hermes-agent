"""Entry-layer review independence (P2-f, upstream #158801 / #159432).

``request_review`` stays the primitive: it *records* who handed what to whom.
The three production entry points -- CLI ``request-review``, the
``kanban_request_review`` tool and the dashboard's ``review`` status verb --
call ``self_review_conflict`` first, so a card can never be handed back to a
profile that already holds it. Three shapes are refused:

* the named reviewer is the run actor (the profile that did the work);
* the named reviewer is the current assignee of a card no run has touched
  (the dashboard's main path: drag to ``review`` without changing assignee);
* no reviewer at all on a first review -- ``request_review`` would leave
  ``assignee`` alone, parking the card on the profile that would have to
  review it.

The reason text must stay honest: it may only say "did the work" when a run
actually recorded that profile doing so.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    for name in ("builder", "reviewer"):
        prof = home / "profiles" / name
        prof.mkdir(parents=True)
        (prof / "config.yaml").write_text("{}\n", encoding="utf-8")  # identity marker
    return home


def _events(conn, tid: str, kind: str = "review_requested") -> list:
    return [e for e in kb.list_events(conn, tid) if e.kind == kind]


def _untouched(conn, tid: str, *, status: str, assignee: str) -> None:
    """A refused handoff must not mutate the card or write an event."""
    task = kb.get_task(conn, tid)
    assert task is not None
    assert task.status == status
    assert task.assignee == assignee
    assert _events(conn, tid) == []


# --------------------------------------------------------------------------
# the predicate
# --------------------------------------------------------------------------


def test_named_reviewer_who_did_the_work_is_refused(home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Ship it", assignee="builder")
        claimed = kb.claim_task(conn, tid, claimer="builder:1")
        assert claimed is not None

        conflict = kb.self_review_conflict(conn, tid, "builder")

        assert conflict is not None
        assert "builder" in conflict
        assert "did the work" in conflict
        # Names the fix, not just the fault.
        assert "--reviewer" in conflict


def test_named_reviewer_on_never_claimed_card_is_refused(home):
    """Acceptance 3b: drag to review without changing the assignee."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Nobody started", assignee="builder")

        conflict = kb.self_review_conflict(conn, tid, "builder")

        assert conflict is not None
        assert "builder" in conflict
        # No run ⇒ nobody did the work ⇒ the message must not pretend otherwise.
        assert "did the work" not in conflict
        assert "implemented" not in conflict
        assert "still assigned to builder" in conflict


def test_missing_reviewer_after_work_names_the_actor(home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Ship it", assignee="builder")
        assert kb.claim_task(conn, tid, claimer="builder:1") is not None

        conflict = kb.self_review_conflict(conn, tid, None)

        assert conflict is not None
        assert "builder did the work" in conflict


def test_missing_reviewer_on_never_claimed_card_is_refused(home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Nobody started", assignee="builder")

        conflict = kb.self_review_conflict(conn, tid, None)

        assert conflict is not None
        assert "still assigned to builder" in conflict
        assert "did the work" not in conflict


def test_independent_reviewer_is_allowed(home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Ship it", assignee="builder")
        assert kb.claim_task(conn, tid, claimer="builder:1") is not None

        assert kb.self_review_conflict(conn, tid, "reviewer") is None


def test_reviewer_provenance_missing_defers_to_core(home):
    """``_prior_reviewer`` False ⇒ entry layer passes, ``request_review`` refuses.

    Provenance is the core's to judge; the entry layer must not pre-empt it with
    its own wording. Simulates a legacy ``changes_requested`` run that recorded
    no reviewer.
    """
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Ship it", assignee="builder")
        impl = kb.claim_task(conn, tid, claimer="builder:1")
        assert impl is not None
        assert kb.request_review(conn, tid, summary="ready", reviewer="reviewer")
        rev = kb.claim_review_task(conn, tid, claimer="reviewer:1")
        assert rev is not None
        ok, _ = kb.request_changes(conn, tid, reason="needs work")
        assert ok
        # Strip the reviewer provenance the way pre-#159432 data looks.
        row = conn.execute(
            "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = 'changes_requested'",
            (tid,),
        ).fetchone()
        payload = json.loads(row["payload"])
        payload.pop("reviewer", None)
        conn.execute(
            "UPDATE task_events SET payload = ? WHERE id = ?", (json.dumps(payload), row["id"]),
        )
        conn.commit()
        assert kb.claim_task(conn, tid, claimer="builder:2") is not None

        assert kb.self_review_conflict(conn, tid, None) is None
        ok, reason = kb.request_review(conn, tid, summary="ready again", with_reason=True)
        assert not ok
        assert "provenance" in (reason or "")


# --------------------------------------------------------------------------
# CLI entry
# --------------------------------------------------------------------------


def test_cli_refuses_named_reviewer_who_did_the_work(home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Ship it", assignee="builder")
        assert kb.claim_task(conn, tid, claimer="builder:1") is not None

    out = kc.run_slash(f'request-review {tid} --summary "ready" --reviewer builder')

    assert "cannot request review" in out
    assert "did the work" in out
    with kbc.connect() as conn:
        _untouched(conn, tid, status="running", assignee="builder")


def test_cli_refuses_missing_reviewer(home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Ship it", assignee="builder")
        assert kb.claim_task(conn, tid, claimer="builder:1") is not None

    out = kc.run_slash(f'request-review {tid} --summary "ready"')

    assert "cannot request review" in out
    assert "did the work" in out
    with kbc.connect() as conn:
        _untouched(conn, tid, status="running", assignee="builder")


def test_cli_force_does_not_bypass_independence(home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Ship it", assignee="builder")
        assert kb.claim_task(conn, tid, claimer="builder:1") is not None

    out = kc.run_slash(f'request-review {tid} --summary "ready" --reviewer builder --force')

    assert "cannot request review" in out
    with kbc.connect() as conn:
        _untouched(conn, tid, status="running", assignee="builder")


def test_cli_accepts_independent_reviewer_and_records_actor(home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Ship it", assignee="builder")
        claimed = kb.claim_task(conn, tid, claimer="builder:1")
        assert claimed is not None
        builder_run = claimed.current_run_id

    out = kc.run_slash(f'request-review {tid} --summary "ready" --reviewer reviewer')

    assert "Requested review" in out
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert task is not None
        assert task.status == "review"
        assert task.assignee == "reviewer"
        payload = _events(conn, tid)[-1].payload
        assert payload["reviewer"] == "reviewer"
        # The event's implementer is the run actor the entry layer gated on.
        assert payload["implementer"] == "builder"
        assert _events(conn, tid)[-1].run_id == builder_run


# --------------------------------------------------------------------------
# tool entry
# --------------------------------------------------------------------------


def test_tool_refuses_named_reviewer_who_did_the_work(home, monkeypatch):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Ship it", assignee="builder")
        claimed = kb.claim_task(conn, tid, claimer="builder:1")
        assert claimed is not None
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(claimed.current_run_id))

    from tools import kanban_tools as tools

    rejected = json.loads(
        tools._handle_request_review({"summary": "ready", "reviewer": "builder"})
    )

    assert "error" in rejected
    assert "did the work" in rejected["error"]
    with kbc.connect() as conn:
        _untouched(conn, tid, status="running", assignee="builder")


def test_tool_refuses_missing_reviewer(home, monkeypatch):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Ship it", assignee="builder")
        claimed = kb.claim_task(conn, tid, claimer="builder:1")
        assert claimed is not None
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(claimed.current_run_id))

    from tools import kanban_tools as tools

    rejected = json.loads(tools._handle_request_review({"summary": "ready"}))

    assert "error" in rejected
    assert "did the work" in rejected["error"]
    with kbc.connect() as conn:
        _untouched(conn, tid, status="running", assignee="builder")


# --------------------------------------------------------------------------
# dashboard entry (drag to review)
# --------------------------------------------------------------------------


def _dashboard_review(conn, tid: str, *, assignee: str | None):
    from plugins.kanban.dashboard import plugin_api as pa

    body = pa.UpdateTaskBody(status="review", summary="ready", assignee=assignee)
    return pa._apply_status(conn, tid, "review", body, "unknown status review")


def test_dashboard_drag_without_assignee_change_is_refused(home):
    """C-同名: the operator drags to review and leaves the assignee as it was."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Nobody started", assignee="builder")
        from plugins.kanban.dashboard import plugin_api as pa

        with pytest.raises(pa._StatusRejected) as excinfo:
            _dashboard_review(conn, tid, assignee="builder")

        message = str(excinfo.value)
        assert "builder" in message
        assert "did the work" not in message
        _untouched(conn, tid, status="ready", assignee="builder")


def test_dashboard_drag_without_reviewer_is_refused(home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Ship it", assignee="builder")
        assert kb.claim_task(conn, tid, claimer="builder:1") is not None
        from plugins.kanban.dashboard import plugin_api as pa

        with pytest.raises(pa._StatusRejected) as excinfo:
            _dashboard_review(conn, tid, assignee=None)

        assert "builder did the work" in str(excinfo.value)
        _untouched(conn, tid, status="running", assignee="builder")


def test_dashboard_drag_to_independent_reviewer_is_allowed(home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="Ship it", assignee="builder")
        assert kb.claim_task(conn, tid, claimer="builder:1") is not None

        assert _dashboard_review(conn, tid, assignee="reviewer") is True
        task = kb.get_task(conn, tid)
        assert task is not None
        assert task.status == "review"
        assert task.assignee == "reviewer"
