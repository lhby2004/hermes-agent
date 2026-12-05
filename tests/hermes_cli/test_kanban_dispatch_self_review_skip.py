"""Dispatch-side visibility + reservation fix for the self-review guard (P2-e).

P2-c refuses a self-review handoff inside ``claim_review_task``. That refusal
is correct but invisible: the review lane has already reserved its spawn slot
for the tick, ``DispatchResult`` carries no trace of the skip, and
``_any_spawnable_review`` still counts the card as spawnable — so one parked
self-review card costs the ready lane one spawn per tick, forever
(``ready_budget = spawn_budget - 1`` on every tick, with the reserved slot
never used).

The fix lives entirely on the dispatch side:

* ``DispatchResult.skipped_self_review`` — the bucket that names the skip;
* ``_dispatch_lane_task`` refuses the card before claiming (same predicate and
  the same one-shot ``skipped_self_review`` event + comment as P2-c);
* ``_any_spawnable_review`` excludes it, so the reservation is not withheld.

The claim-side guard in ``kanban_db.claim_review_task`` keeps its semantics and
stays as defence in depth for direct claimers — nothing here re-tests it; see
``test_kanban_review_self_guard.py`` for that contract.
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
    ok = kb.request_review(
        conn, tid, summary="ready", reviewer=reviewer,
        expected_run_id=impl.current_run_id,
    )
    assert ok
    return tid


def _events(conn, tid: str, kind: str) -> list:
    return [e for e in kb.list_events(conn, tid) if e.kind == kind]


def _dispatcher_comments(conn, tid: str) -> list:
    return [c for c in kb.list_comments(conn, tid) if c.author == "dispatcher"]


@pytest.fixture
def spawns() -> list[str]:
    return []


@pytest.fixture
def spawn_fn(spawns):
    def _spawn(task, _workspace):
        spawns.append(task.assignee)
        return 4242

    return _spawn


# ---------------------------------------------------------------------------
# 1. The skip is visible in DispatchResult
# ---------------------------------------------------------------------------


def test_skip_lands_in_the_bucket(tmp_path, monkeypatch, all_assignees_spawnable, spawn_fn):
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        tid = _handoff(conn)
        res = kbd.dispatch_once(conn, spawn_fn=spawn_fn)

        assert res.spawned == []
        assert res.skipped_self_review == [tid]
        # Nothing else claims the card: not capped, not guarded, not busy.
        assert res.skipped_per_profile_capped == []
        assert res.respawn_guarded == []

        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "review"
        assert task.current_run_id is None
        # Same one-shot diagnostic P2-c wrote from the claim path.
        assert len(_events(conn, tid, "skipped_self_review")) == 1
        assert len(_dispatcher_comments(conn, tid)) == 1


def test_repeated_ticks_report_the_skip_without_re_alerting(
    tmp_path, monkeypatch, all_assignees_spawnable, spawn_fn,
):
    """The bucket is per-tick; the event/comment stay one-shot (P2-c contract)."""
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        tid = _handoff(conn)
        for _ in range(3):
            res = kbd.dispatch_once(conn, spawn_fn=spawn_fn)
            assert res.skipped_self_review == [tid]
        assert len(_events(conn, tid, "skipped_self_review")) == 1
        assert len(_dispatcher_comments(conn, tid)) == 1
        task = kb.get_task(conn, tid)
        assert task is not None and task.consecutive_failures == 0


def test_dry_run_reports_the_bucket_and_writes_nothing(
    tmp_path, monkeypatch, all_assignees_spawnable, spawn_fn,
):
    """dry_run mirrors "what this tick would spawn" — so it must mirror the skip."""
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        tid = _handoff(conn)
        res = kbd.dispatch_once(conn, dry_run=True, spawn_fn=spawn_fn)
        assert res.skipped_self_review == [tid]
        assert res.spawned == []
        assert _events(conn, tid, "skipped_self_review") == []


# ---------------------------------------------------------------------------
# 2. The reservation is no longer withheld ("1 ready slot per tick")
# ---------------------------------------------------------------------------


def test_self_review_card_does_not_reserve_the_only_ready_slot(
    tmp_path, monkeypatch, all_assignees_spawnable, spawn_fn,
):
    """Budget 3, two ready cards, one parked self-review card.

    The ready lane must spend its full budget (the parked card cannot withhold a
    slot) and the review loop must then name the skip instead of silently
    refusing it. Before the fix the reservation held the ready lane to two and
    the refusal showed up nowhere in ``DispatchResult``.
    """
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        ready_ids = [
            kb.create_task(conn, title=f"ready-{i}", assignee="alice") for i in range(2)
        ]
        review_id = _handoff(conn)
        res = kbd.dispatch_once(conn, spawn_fn=spawn_fn, max_in_progress=3)

        assert [row[0] for row in res.spawned] == ready_ids
        assert res.skipped_self_review == [review_id]


def test_ready_backlog_keeps_full_budget_under_a_parked_self_review(
    tmp_path, monkeypatch, all_assignees_spawnable, spawn_fn,
):
    """The quantified waste: one ready spawn per tick, three ticks running.

    Budget 4, fourteen ready cards, one parked self-review card. The reserved
    slot is never spent on the review card, so before the fix each tick spawned
    ``4 - 1 = 3`` and ready cards queued behind a slot nobody could use. After
    the fix every tick spawns 4.
    """
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        review_id = _handoff(conn)
        for i in range(14):
            kb.create_task(conn, title=f"ready-{i}", assignee="alice")
        total = 0
        per_tick: list[int] = []
        for _ in range(3):
            res = kbd.dispatch_once(conn, spawn_fn=spawn_fn, max_in_progress=4)
            per_tick.append(len(res.spawned))
            total += len(res.spawned)
            assert review_id not in [row[0] for row in res.spawned]
            # Close the spawned workers so the next tick has budget again
            # (the cap counts ``status='running'``; this is bookkeeping only).
            with kb.write_txn(conn):
                conn.execute(
                    "UPDATE tasks SET status = 'done' WHERE status = 'running'"
                )

        assert per_tick == [4, 4, 4]
        assert total == 12


def test_self_review_excluded_from_the_reservation_precheck(
    tmp_path, monkeypatch, all_assignees_spawnable,
):
    """Direct unit pin on ``_any_spawnable_review`` — the precheck itself."""
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        review_id = _handoff(conn)
        rows = kbd._lane_rows(conn, "review")
        assert [row["id"] for row in rows] == [review_id]
        assert kbd._any_spawnable_review(conn, rows) is False

        # Naming an independent reviewer makes the same row spawnable again.
        assert kb.assign_task(conn, review_id, "verifier") is True
        rows = kbd._lane_rows(conn, "review")
        assert kbd._any_spawnable_review(conn, rows) is True


# ---------------------------------------------------------------------------
# 3. No regression: normal review work still reserves + dispatches
# ---------------------------------------------------------------------------


def test_named_reviewer_still_takes_the_reserved_slot(
    tmp_path, monkeypatch, all_assignees_spawnable, spawn_fn,
):
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        kb.create_task(conn, title="ready-now", assignee="alice")
        review_id = _handoff(conn, reviewer="verifier")
        res = kbd.dispatch_once(conn, spawn_fn=spawn_fn, max_in_progress=1)

        assert [row[0] for row in res.spawned] == [review_id]
        assert res.skipped_self_review == []


def test_rework_card_is_not_mistaken_for_a_self_review(
    tmp_path, monkeypatch, all_assignees_spawnable, spawn_fn,
):
    """A rework card can carry a reviewer-less handoff and still be ready work.

    ``_self_review_handoff`` matches on the newest ``review_requested`` event
    alone, so an operator-claimed review of a reviewer-less handoff that then
    asks for changes leaves the card exactly in that shape: ``ready``,
    assignee = implementer, last handoff ``reviewer=None``. It is an
    implementation card now — the new gate must be lane-scoped or it would be
    bucketed as a self-review and never spawn again.
    """
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        tid = _handoff(conn)
        # Direct claim (no ``expect_assignee``) keeps its historical semantics —
        # see ``test_domain_claim_keeps_its_historical_semantics``.
        review = kb.claim_review_task(conn, tid, ttl_seconds=60)
        assert review is not None and review.current_run_id is not None
        assert kb.request_changes(
            conn, tid, reason="cover the fallback branch",
            expected_run_id=review.current_run_id,
        ) == (True, "builder")

        res = kbd.dispatch_once(conn, spawn_fn=spawn_fn)
        assert [row[0] for row in res.spawned] == [tid]
        assert res.skipped_self_review == []


def test_failure_still_does_not_leak_into_the_bucket(
    tmp_path, monkeypatch, all_assignees_spawnable, spawn_fn,
):
    """A self-review skip is not a failure and does not open a run."""
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        tid = _handoff(conn)
        kbd.dispatch_once(conn, spawn_fn=spawn_fn, max_in_progress=1)
        task = kb.get_task(conn, tid)
        assert task is not None
        assert task.consecutive_failures == 0
        # One implementer run, closed by the handoff — no reviewer run opened.
        assert len(kb.list_runs(conn, tid)) == 1
        assert [r for r in kb.list_runs(conn, tid) if r.status == "running"] == []


# ---------------------------------------------------------------------------
# 4. A reopened ancestor still wins: the skip must not swallow the demotion
# ---------------------------------------------------------------------------


def test_reopened_parent_demotes_instead_of_being_swallowed_by_the_skip(
    tmp_path, monkeypatch, all_assignees_spawnable, spawn_fn,
):
    """``claim_review_task`` checks parents BEFORE the self-review guard.

    The dispatch-side gate has to keep that order: a review card whose ancestor
    reopened must fall through to the claim path, which demotes it to ``todo``
    and records ``dependency_wait(parent_reopened)``. Refusing it here first
    would leave it in ``review`` with a one-shot skip event — the "must redo"
    signal silently lost, even after the ancestor completes again.
    """
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        # Control half: the same shape with satisfied parents is still skipped.
        parked = _handoff(conn)
        res = kbd.dispatch_once(conn, spawn_fn=spawn_fn)
        assert res.skipped_self_review == [parked]

        # Subject: self-review shape whose parent is already re-open (running).
        tid = _handoff(conn)
        parent = kb.create_task(conn, title="ancestor re-opened", assignee="builder")
        assert kb.claim_task(conn, parent, claimer="builder:parent") is not None
        assert kb.link_tasks(conn, parent, tid) is False  # review card, not ready
        # Fixture sanity: the card really does match the self-review predicate,
        # so without the parent precondition it would land in the bucket.
        assert kb._self_review_handoff(conn, tid) == "builder"
        assert kb._parents_satisfied(conn, tid) is False

        res = kbd.dispatch_once(conn, spawn_fn=spawn_fn)

        assert tid not in res.skipped_self_review
        assert res.skipped_self_review == [parked]
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "todo"
        assert task.current_run_id is None
        waits = [
            e for e in _events(conn, tid, "dependency_wait")
            if e.payload.get("reason") == "parent_reopened"
        ]
        assert len(waits) == 1
        # The claim path's demotion must not also write the skip diagnostic.
        assert _events(conn, tid, "skipped_self_review") == []
        # No reviewer run was opened for the demoted card.
        assert len(kb.list_runs(conn, tid)) == 1


def test_unsatisfiable_review_card_does_not_withhold_the_ready_slot(
    tmp_path, monkeypatch, all_assignees_spawnable, spawn_fn,
):
    """A review card that gets demoted this tick consumes no spawn slot.

    Shape an operator hit: ``max_spawn=1``, one plain ready card, and the only
    review card is self-review-shaped with an already re-opened parent. That
    card cannot spawn — ``claim_review_task`` demotes it to ``todo`` — so the
    reservation must not take the ready lane's single slot. (Mirroring the lane
    loop's control flow is not enough: falling through does not mean a spawn.)
    """
    _isolated_home(tmp_path, monkeypatch)
    with kbc.connect() as conn:
        ready_id = kb.create_task(conn, title="waiting work", assignee="alice")
        tid = _handoff(conn)
        parent = kb.create_task(conn, title="ancestor still open", assignee="builder")
        # Blocked, not running: non-terminal for the parent check, and it must
        # not eat the single in-progress slot this test is about.
        assert kb.block_task(conn, parent, kind="needs_input", reason="awaiting input")
        assert kb.link_tasks(conn, parent, tid) is False
        assert kb._parents_satisfied(conn, tid) is False

        rows = kbd._lane_rows(conn, "review")
        assert [row["id"] for row in rows] == [tid]
        assert kbd._any_spawnable_review(conn, rows) is False

        res = kbd.dispatch_once(conn, spawn_fn=spawn_fn, max_in_progress=1)
        assert [row[0] for row in res.spawned] == [ready_id]
        assert tid not in [row[0] for row in res.spawned]

        # Free the budget; the next tick reaches the review lane and demotes.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'done' WHERE status = 'running'")
        kbd.dispatch_once(conn, spawn_fn=spawn_fn, max_in_progress=1)
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "todo"
        assert [
            e for e in _events(conn, tid, "dependency_wait")
            if e.payload.get("reason") == "parent_reopened"
        ]
