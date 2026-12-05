"""Operator-surface visibility for the self-review skip bucket (t_7ad1a36f).

P2-e put ``skipped_self_review`` on ``DispatchResult`` and wrote the one-shot
event/comment from ``kanban_db._record_self_review_skip``, but
``hermes_cli.kanban_ops._cmd_dispatch`` enumerated the buckets by hand and never
rendered this one. A parked self-review card was therefore silent on the
operator surface (``hermes kanban dispatch`` / ``--json``) while every tick kept
refusing it — exactly the "self-review was blocked silently" complaint.

These tests drive the real ``_cmd_dispatch`` CLI entry point (not a subprocess)
against an isolated kanban DB and assert the card id reaches BOTH the ``--json``
document and the human-readable text, with wording that says it is not a
failure and needs an independent reviewer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture()
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture()
def cli_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the config the CLI reads and keep caps off the host's memory heuristic."""
    import hermes_cli.config as cfgmod

    monkeypatch.setattr(
        cfgmod,
        "load_config",
        lambda *args, **kwargs: {"kanban": {"max_in_progress": 4, "max_spawn": 4}},
    )


def _parked_self_review(conn) -> str:
    """Implement as ``builder`` and hand the card off naming NO reviewer."""
    tid = kb.create_task(conn, title="Ship the widget", assignee="builder")
    impl = kb.claim_task(conn, tid, claimer="builder:1")
    assert impl is not None
    assert kb.request_review(
        conn, tid, summary="ready", reviewer=None,
        expected_run_id=impl.current_run_id,
    )
    return tid


def _dispatch_args(*, as_json: bool) -> argparse.Namespace:
    return argparse.Namespace(dry_run=False, max=None, failure_limit=2, json=as_json)


def test_json_output_carries_skipped_self_review(
    kanban_home, cli_caps, all_assignees_spawnable, capsys,
):
    from hermes_cli import kanban_ops

    with kbc.connect() as conn:
        tid = _parked_self_review(conn)

    assert kanban_ops._cmd_dispatch(_dispatch_args(as_json=True)) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["skipped_self_review"] == [tid]
    # Same shape contract as skipped_nonspawnable: a plain list[str].
    assert all(isinstance(t, str) for t in payload["skipped_self_review"])


def test_text_output_carries_skipped_self_review(
    kanban_home, cli_caps, all_assignees_spawnable, capsys,
):
    from hermes_cli import kanban_ops

    with kbc.connect() as conn:
        tid = _parked_self_review(conn)

    assert kanban_ops._cmd_dispatch(_dispatch_args(as_json=False)) == 0

    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if "self-review handoff" in ln]
    assert len(lines) == 1, f"expected one self-review skip line in:\n{out}"
    line = lines[0]
    assert tid in line
    # Wording contract from kanban_db._record_self_review_skip: not a failure,
    # does not expire on its own, needs a human-named independent reviewer.
    assert "independent reviewer" in line
    assert "not a failure" in line
    assert "does not expire on its own" in line
