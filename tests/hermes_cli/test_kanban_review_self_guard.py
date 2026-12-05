"""Dispatcher must not auto-spawn a review onto the profile that implemented it (#90002).

A handoff submitted **without** an explicit ``reviewer`` keeps the implementer
as the card's assignee, so the review lane would spawn that same profile to
review its own work. The dispatcher refuses that one claim path
(``expect_assignee`` is set only by the dispatch loop), records a single
``skipped_self_review`` event plus a comment, and leaves the card in ``review``
for a human to name a reviewer. It is not a failure: no run is opened, the
failure counter is untouched, and repeated ticks do not re-alert.

Known shape (primitive only): the three production entry points (CLI
``request-review``, ``kanban_request_review``, dashboard ``review``) refuse an
explicit same-name reviewer through ``self_review_conflict`` before
``request_review`` is called. A direct ``request_review`` caller can still
record that shape, which is exactly what the last test pins.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


def _isolated_home(tmp_path, monkeypatch) -> None:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()


def _handoff(conn, *, reviewer: str | None = None) -> str:
    """Implement as ``builder`` and hand the card off (optionally to ``reviewer``)."""
    tid = kb.create_task(conn, title="Ship the widget", assignee="builder")
    impl = kb.claim_task(conn, tid, claimer="builder:1")
    assert impl is not None
    if reviewer is None:
        ok = kb.request_review(
            conn, tid, summary="ready", expected_run_id=impl.current_run_id,
        )
    else:
        ok = kb.request_review(
            conn, tid, summary="ready", reviewer=reviewer,
            expected_run_id=impl.current_run_id,
        )
    assert ok
    return tid


def _events(conn, tid: str, kind: str) -> list:
    return [e for e in kb.list_events(conn, tid) if e.kind == kind]


@pytest.fixture
def spawn_recorder():
    spawned: list[str] = []

    def _spawn(task, _workspace):
        spawned.append(task.assignee)
        return 4242

    _spawn.spawned = spawned  # type: ignore[attr-defined]
    return _spawn


def test_self_review_handoff_is_not_spawned(tmp_path, monkeypatch, all_assignees_spawnable, spawn_recorder):
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        tid = _handoff(conn)
        # The handoff itself is untouched: same event shape P2-b routes on.
        payload = _events(conn, tid, "review_requested")[-1].payload
        assert payload["implementer"] == "builder"
        assert payload["reviewer"] is None

        res = kbd.dispatch_once(conn, spawn_fn=spawn_recorder)

        task = kb.get_task(conn, tid)
        assert res.spawned == []
        assert spawn_recorder.spawned == []
        assert task is not None and task.status == "review"
        assert task.claim_lock is None
        assert task.current_run_id is None
        # Not a failure: no run opened, failure counter untouched.
        assert task.consecutive_failures == 0
        assert [r for r in kb.list_runs(conn, tid) if r.status == "running"] == []

        skips = _events(conn, tid, "skipped_self_review")
        assert len(skips) == 1
        assert skips[0].payload == {
            "assignee": "builder", "implementer": "builder", "reviewer": None,
        }
        comments = [c for c in kb.list_comments(conn, tid) if c.author == "dispatcher"]
        assert len(comments) == 1
        assert "reviewer" in comments[0].body


def test_repeated_ticks_do_not_re_alert(tmp_path, monkeypatch, all_assignees_spawnable, spawn_recorder):
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        tid = _handoff(conn)
        for _ in range(3):
            kbd.dispatch_once(conn, spawn_fn=spawn_recorder)
        assert spawn_recorder.spawned == []
        assert len(_events(conn, tid, "skipped_self_review")) == 1
        assert len([c for c in kb.list_comments(conn, tid) if c.author == "dispatcher"]) == 1


def test_dry_run_writes_no_diagnostic(tmp_path, monkeypatch, all_assignees_spawnable, spawn_recorder):
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        tid = _handoff(conn)
        kbd.dispatch_once(conn, dry_run=True, spawn_fn=spawn_recorder)
        assert _events(conn, tid, "skipped_self_review") == []
        assert spawn_recorder.spawned == []


def test_explicit_reviewer_still_dispatches(tmp_path, monkeypatch, all_assignees_spawnable, spawn_recorder):
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        tid = _handoff(conn, reviewer="verifier")
        res = kbd.dispatch_once(conn, spawn_fn=spawn_recorder)
        assert [row[0] for row in res.spawned] == [tid]
        assert spawn_recorder.spawned == ["verifier"]
        assert _events(conn, tid, "skipped_self_review") == []


def test_direct_request_review_can_still_record_a_self_review(
    tmp_path, monkeypatch, all_assignees_spawnable, spawn_recorder,
):
    """The primitive records whatever reviewer it is given; the entry points refuse it.

    This bypasses ``self_review_conflict`` on purpose: ``request_review`` is the
    primitive, so the dispatcher-level guard must not try to re-litigate a named
    reviewer (it only covers the no-reviewer shape).
    """
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        tid = _handoff(conn, reviewer="builder")
        res = kbd.dispatch_once(conn, spawn_fn=spawn_recorder)
        assert [row[0] for row in res.spawned] == [tid]
        assert spawn_recorder.spawned == ["builder"]
        assert _events(conn, tid, "skipped_self_review") == []


def test_naming_a_reviewer_releases_the_card(tmp_path, monkeypatch, all_assignees_spawnable, spawn_recorder):
    """The documented remedy: hand the parked card to another profile."""
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        tid = _handoff(conn)
        assert kbd.dispatch_once(conn, spawn_fn=spawn_recorder).spawned == []
        assert kb.assign_task(conn, tid, "verifier") is True
        res = kbd.dispatch_once(conn, spawn_fn=spawn_recorder)
        assert [row[0] for row in res.spawned] == [tid]
        assert spawn_recorder.spawned == ["verifier"]


def test_domain_claim_keeps_its_historical_semantics(
    tmp_path, monkeypatch, all_assignees_spawnable,
):
    """Only the dispatcher's auto-spawn is guarded; CLI/dashboard claims are not."""
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        tid = _handoff(conn)
        claimed = kb.claim_review_task(conn, tid, claimer="operator:1")
        assert claimed is not None
        assert claimed.status == "running"
        assert _events(conn, tid, "skipped_self_review") == []


def test_re_review_after_changes_requested_still_reaches_the_prior_reviewer(
    tmp_path, monkeypatch, all_assignees_spawnable, spawn_recorder,
):
    """``request_review`` carries the prior reviewer over; that is not a self-review."""
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        tid = _handoff(conn, reviewer="verifier")
        assert [row[0] for row in kbd.dispatch_once(conn, spawn_fn=spawn_recorder).spawned] == [tid]
        review = kb.get_task(conn, tid)
        assert review is not None and review.current_run_id is not None
        assert kb.request_changes(
            conn, tid, reason="cover the fallback branch",
            expected_run_id=review.current_run_id,
        ) == (True, "builder")

        rework = kb.claim_task(conn, tid, claimer="builder:2")
        assert rework is not None
        assert kb.request_review(
            conn, tid, summary="fallback covered", expected_run_id=rework.current_run_id,
        )
        rereview = kb.get_task(conn, tid)
        assert rereview is not None and rereview.assignee == "verifier"
        payload = _events(conn, tid, "review_requested")[-1].payload
        assert payload["reviewer"] == "verifier"
        assert payload["implementer"] == "builder"

        res = kbd.dispatch_once(conn, spawn_fn=spawn_recorder)
        assert [row[0] for row in res.spawned] == [tid]
        assert _events(conn, tid, "skipped_self_review") == []
