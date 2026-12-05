"""Tests: the pm-sync quiet period in the plugin cadence.

An opt-in auto-apply runs ``hermes plugins update`` whose ``pm sync`` rebuilds
``hermes-agent/venv``; a kanban worker running out of that venv would die.
These pin both branches: worker running → apply deferred (and said so in the
receipt + log), board quiet → apply runs, probe broken → apply runs (fail-open).
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

import hermes_cli.plugins_cadence as cad


@pytest.fixture
def homed(tmp_path, monkeypatch):
    import hermes_constants

    from hermes_cli import kanban_quiet

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    kanban_quiet.reset_probe_cache()
    return tmp_path


def _warning_messages(receipt) -> list[str]:
    return [w.get("message", "") if isinstance(w, dict) else str(w) for w in (receipt or {}).get("warnings") or []]


class _Result:
    def __init__(self, name, klass="git", update_available=True):
        self.name = name
        self.klass = klass
        self.update_available = update_available
        self.needs_fixing = None

    def to_json(self):
        return {"name": self.name, "class": self.klass}


def _auto_apply_config(section, key):
    return {"auto_apply": True, "auto_update_check_hours": 24}.get(key)


def _run(homed, *, workers_running_fn, applied):
    def checks(directory):
        return [_Result("plug")]

    def apply(name):
        applied.append(name)

    return cad.run_scheduled_check(
        run_checks_fn=checks,
        plugins_dir=homed / "plugins",
        apply_updates_fn=apply,
        config_get=_auto_apply_config,
        workers_running_fn=workers_running_fn,
    )


def test_apply_deferred_while_a_worker_runs(homed, caplog):
    import pm.receipt as receipts

    applied: list[str] = []
    caplog.set_level("INFO")
    result = _run(homed, workers_running_fn=lambda: True, applied=applied)

    assert result and result[0].name == "plug"
    assert applied == [], "auto-apply must not rebuild the venv under a running worker"
    receipt = receipts.latest()
    assert receipt["outcome"] == "updates-available"
    assert cad._DEFER_WARNING in _warning_messages(receipt)
    assert "deferred to the next check" in caplog.text


def test_apply_runs_when_board_is_quiet(homed):
    import pm.receipt as receipts

    applied: list[str] = []
    _run(homed, workers_running_fn=lambda: False, applied=applied)

    assert applied == ["plug"]
    receipt = receipts.latest()
    assert cad._DEFER_WARNING not in _warning_messages(receipt)


def test_probe_failure_is_fail_open(homed):
    applied: list[str] = []

    def broken():
        raise RuntimeError("board unreadable")

    _run(homed, workers_running_fn=broken, applied=applied)
    assert applied == ["plug"], "an unreadable board must not stop plugin updates forever"


def test_apply_not_attempted_without_updates(homed):
    applied: list[str] = []
    called: list[bool] = []

    def checks(directory):
        return [_Result("plug", update_available=False)]

    cad.run_scheduled_check(
        run_checks_fn=checks,
        plugins_dir=homed / "plugins",
        apply_updates_fn=lambda name: applied.append(name),
        config_get=_auto_apply_config,
        workers_running_fn=lambda: called.append(True) or True,
    )
    assert applied == []
    assert called == [], "the probe is only consulted when there is something to apply"


def _board(path: Path, rows):
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE tasks (id TEXT PRIMARY KEY, status TEXT, claim_expires INTEGER)"
    )
    con.executemany("INSERT INTO tasks VALUES (?,?,?)", rows)
    con.commit()
    con.close()


def test_probe_reads_the_claim_lease(tmp_path):
    db = tmp_path / "kanban.db"
    now = time.time()
    _board(db, [("t1", "running", int(now) + 600)])
    assert cad.any_worker_running(now=100.0, db_path=db) is True

    # A running row whose lease already expired is a dead worker, not a live one.
    _board(tmp_path / "expired.db", [("t1", "running", int(now) - 600)])
    assert cad.any_worker_running(now=200.0, db_path=tmp_path / "expired.db") is False

    # Statuses other than running never count.
    _board(tmp_path / "other.db", [("t1", "ready", int(now) + 600)])
    assert cad.any_worker_running(now=300.0, db_path=tmp_path / "other.db") is False


def test_probe_is_fail_open_on_a_missing_or_broken_board(tmp_path):
    assert cad.any_worker_running(now=400.0, db_path=tmp_path / "nope.db") is False

    broken = tmp_path / "broken.db"
    broken.write_bytes(b"not a database")
    assert cad.any_worker_running(now=500.0, db_path=broken) is False


def test_probe_caches_within_the_ttl(tmp_path):
    db = tmp_path / "kanban.db"
    _board(db, [("t1", "running", int(time.time()) + 600)])
    assert cad.any_worker_running(now=1000.0, db_path=db) is True
    # Inside the TTL the cached answer is reused even after the board goes quiet.
    db.unlink()
    assert cad.any_worker_running(now=1000.0 + cad._QUIET_PROBE_TTL_SECONDS - 1, db_path=db) is True
    assert cad.any_worker_running(now=1000.0 + cad._QUIET_PROBE_TTL_SECONDS + 1, db_path=db) is False
