"""The launch-time quiet period: ``prepare_launch`` must not rebuild ``venv/`` mid-worker.

``hermes_bootstrap`` calls ``venv_sync.prepare_launch`` on *every* start, and a stale
dependency generation makes it run ``pm.sync_venv`` — which replaces ``hermes-agent/venv``
under a kanban worker executing out of it. These pin the gate: a live claim defers the
sync (bounded by ``kanban_quiet``'s cap), a quiet or unreadable board syncs as before, and
a deferred launch never claims the dependencies were made current.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_quiet, venv_sync

REPO_ROOT = Path(__file__).resolve().parents[2]


def _board(path: Path, *, running: bool) -> Path:
    """A board carrying one task in the state the probe reads (dispatcher's lease)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    try:
        con.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, status TEXT, claim_expires INTEGER)")
        con.execute(
            "INSERT INTO tasks VALUES ('t1', ?, ?)",
            ("running" if running else "done", int(time.time()) + 600),
        )
        con.commit()
    finally:
        con.close()
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A self-managed checkout with a private HERMES_HOME and a fake PM transaction."""
    import hermes_constants
    import pm
    from pm import client as pm_client, environments as pm_environments, extras as pm_extras

    hermes_home = tmp_path / "home"
    hermes_home.mkdir()
    root = tmp_path / "co"
    (root / ".git").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='x'\n")
    stamp = root / "install-stamp.json"
    stamp.write_text(json.dumps({"commit": "abc", "updateMechanism": "self"}))

    # A launch process resolves the board from the process home, not the worker's pin.
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    # tests/conftest.py disables lazy installs globally; this test *is* the launch repair.
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "0")
    for name in ("HERMES_KANBAN_DB", "HERMES_KANBAN_HOME", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: hermes_home)
    kanban_quiet.reset_probe_cache()

    state = {"current": False}
    syncs: list[Path] = []
    published: list[Path] = []

    def sync_venv(extras=None, *, explicit, project_root, evict_incompatible_plugins, **kw):
        assert explicit and evict_incompatible_plugins, "a sync must disable misfit plugins"
        syncs.append(Path(project_root))
        state["current"] = True

    monkeypatch.setattr(pm, "venv_is_current", lambda *, project_root: state["current"])
    monkeypatch.setattr(pm, "sync_venv", sync_venv)
    monkeypatch.setattr(pm_environments, "named_install_state_dir", lambda: None)
    monkeypatch.setattr(pm_environments, "owning_home_root", lambda _root: None)
    monkeypatch.setattr(pm_client, "ensure_tools_for_sync", lambda: None)
    monkeypatch.setattr(pm_extras, "first_generation_selection", lambda _root: None)
    # The tail is not what this gate decides about; a matching stamp makes the sync the
    # last step, so the walk stops right after the transaction it guards. Launcher
    # publication writes outside the tmp checkout, so it is recorded, not run.
    monkeypatch.setattr(venv_sync, "_tree_matches_completed_stamp", lambda _root: True)
    monkeypatch.setattr(venv_sync, "collect_superseded_generations", lambda _root: None)
    monkeypatch.setattr(venv_sync, "publish_launchers", lambda root, **kw: published.append(Path(root)))
    from hermes_cli import _launchers

    monkeypatch.setattr(_launchers, "resolve_store_python",
                        lambda _root, **kw: Path(sys.executable))

    yield {"home": hermes_home, "root": root, "syncs": syncs, "state": state,
           "stamp": stamp, "published": published}


def _deferral(home: Path) -> dict | None:
    path = home / "launch-sync-deferred.json"
    return json.loads(path.read_text()) if path.is_file() else None


def test_a_running_worker_defers_the_sync_and_claims_nothing(env, capsys):
    """The incident: Desktop restarts, a worker holds a live claim, deps are stale."""
    _board(env["home"] / "kanban.db", running=True)
    before = env["stamp"].read_text()

    assert venv_sync.prepare_launch(env["root"], []) is None

    assert env["syncs"] == [], "pm.sync_venv would have replaced the venv under the worker"
    assert not venv_sync.completion_pending_path(env["root"]).exists()
    assert env["stamp"].read_text() == before, "a deferred launch must not claim 'current'"
    pending = _deferral(env["home"])
    assert pending["skips"] == 1 and pending["reason"] == "kanban-worker-running"
    assert "booting on the previous dependency generation" in capsys.readouterr().err


def test_a_quiet_board_syncs_exactly_as_before(env, capsys):
    _board(env["home"] / "kanban.db", running=False)

    target = venv_sync.prepare_launch(env["root"], [])

    assert env["syncs"] == [env["root"]]
    # A finished repair re-execs once into the freshly synced venv, as before the gate.
    assert target == Path(sys.executable) and env["published"] == [env["root"]]
    assert not venv_sync.completion_pending_path(env["root"]).exists()
    assert _deferral(env["home"]) is None
    assert "running" not in capsys.readouterr().err


def test_no_board_at_all_is_quiet(env):
    assert venv_sync.prepare_launch(env["root"], []) == Path(sys.executable)
    assert env["syncs"] == [env["root"]]


def test_a_broken_probe_syncs(env):
    """Unreadable board: fail open, because a broken probe must not wedge the install."""
    (env["home"] / "kanban.db").write_bytes(b"not a database")

    assert venv_sync.prepare_launch(env["root"], []) == Path(sys.executable)
    assert env["syncs"] == [env["root"]]


def test_three_skips_then_the_cap_forces_the_sync(env, capsys):
    """A worker that never stops cannot pin the install to an old generation forever."""
    _board(env["home"] / "kanban.db", running=True)

    for expected in (1, 2, 3):
        assert venv_sync.prepare_launch(env["root"], []) is None
        assert env["syncs"] == [] and env["published"] == []
        assert _deferral(env["home"])["skips"] == expected

    assert venv_sync.prepare_launch(env["root"], []) == Path(sys.executable)

    assert env["syncs"] == [env["root"]]
    assert "already deferred" in capsys.readouterr().err
    assert _deferral(env["home"]) is None, "the committed sync ends the streak"


def test_the_time_cap_forces_the_sync_too(env, monkeypatch):
    """The other arm of 'whichever comes first': a long-lived streak expires by clock."""
    board = _board(env["home"] / "kanban.db", running=True)
    monkeypatch.setattr(kanban_quiet, "MAX_CONSECUTIVE_SKIPS", 10)
    t0 = 1_000_000.0

    assert kanban_quiet.defer_sync_for_running_worker(now=t0, db_path=board)[0] is True
    defer, why = kanban_quiet.defer_sync_for_running_worker(
        now=t0 + kanban_quiet.MAX_DEFER_SECONDS, db_path=board)

    assert defer is False and "minutes old" in why


def test_deciding_twice_counts_one_skip_and_syncs_nothing(env):
    """Idempotence: the *decision* is read-only; only an actual skip is recorded."""
    board = _board(env["home"] / "kanban.db", running=True)

    assert kanban_quiet.defer_sync_for_running_worker(db_path=board)[0] is True
    assert _deferral(env["home"])["skips"] == 1
    first = (env["home"] / "launch-sync-deferred.json").read_bytes()
    assert kanban_quiet.has_running_worker(db_path=board) is True
    assert kanban_quiet.has_running_worker(db_path=board) is True
    assert (env["home"] / "launch-sync-deferred.json").read_bytes() == first
    assert env["syncs"] == []


def test_board_paths_match_the_real_resolver(env, monkeypatch):
    """The pre-venv resolver must spell the board file exactly as ``kanban_db`` does.

    ``kanban_db`` cannot be imported before a sync (it needs ``ruamel``), so
    ``kanban_quiet`` restates its three cases — this is the guard against the copy
    drifting away from the original.
    """
    kanban_db = pytest.importorskip("hermes_cli.kanban_db")
    root = Path(env["home"])
    named = root / "kanban" / "boards" / "ops"
    named.mkdir(parents=True)
    (named / "board.json").write_text(json.dumps({"slug": "ops", "name": "Ops"}))

    assert kanban_quiet._board_db_paths()[0] == kanban_db.kanban_db_path()

    monkeypatch.setenv("HERMES_KANBAN_DB", str(root / "pinned.db"))
    assert kanban_quiet._board_db_paths()[0] == kanban_db.kanban_db_path()

    monkeypatch.delenv("HERMES_KANBAN_DB")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "ops")
    assert kanban_quiet._board_db_paths()[-1] == kanban_db.kanban_db_path()
