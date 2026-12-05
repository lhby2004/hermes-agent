"""Whether the kanban board is quiet enough to rebuild ``venv/`` — ONE implementation.

``pm sync`` replaces ``hermes-agent/venv``; a kanban worker executing out of that venv
dies mid-run. Two independent callers can start such a sync: the plugin cadence's opt-in
auto-apply tick, and ``venv_sync.prepare_launch`` — the launch-time repair that runs on
*every* start. Both ask this module, so "a worker is running" cannot come to mean two
different things in two places.

Stdlib-only by design: ``prepare_launch`` runs before the app's dependencies are
importable, so this module must not import ``hermes_cli.kanban_db`` (it needs ``ruamel``).
The board file is resolved here, spelling the same default / pinned / named-board layout
(``tests/hermes_cli/test_launch_quiet_period.py`` pins that against the real resolver).

Everything is fail-open: a board that cannot be read reads as *quiet*, because a broken
probe must never wedge a needed dependency sync.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional, Tuple

#: How long one answer is reused: a boot pass and a periodic tick overlap, and the board
#: only has to be sampled often enough to notice an idle fleet.
_QUIET_PROBE_TTL_SECONDS = 30.0
_quiet_probe_cache: list = []  # [clock, bool]

#: A launch may boot on stale dependencies while a worker runs — but only this many
#: consecutive times, or for this long after the first skip, whichever comes first.
#: Without a bound a permanently busy board would pin the install to an old dependency
#: generation forever: imports would drift from the lockfile with nothing to break the tie.
MAX_CONSECUTIVE_SKIPS = 3
MAX_DEFER_SECONDS = 30 * 60.0

#: Written under ``HERMES_HOME`` for as long as a skip streak is open: it is both the
#: counter and the answer to "why is this install still on the previous generation?".
_DEFERRAL_FILE = "launch-sync-deferred.json"


def reset_probe_cache() -> None:
    """Drop the cached probe answer (tests, and a caller that knows the board changed)."""
    global _quiet_probe_cache
    _quiet_probe_cache = []


def _board_db_paths() -> list[Path]:
    """Board files a launch could be interrupting, in the resolver's own spelling.

    ``kanban_db.kanban_db_path()`` cannot be imported before a sync (it pulls ``ruamel``),
    so the three cases that decide it are restated: an explicit pin, the shared default
    board at ``<kanban home>/kanban.db``, and a named board selected by
    ``HERMES_KANBAN_BOARD`` or the ``kanban/current`` file. A launch process has no
    scoped board context, so nothing else can select one.
    """
    from hermes_constants import get_default_hermes_root

    paths: list[Path] = []
    pin = os.environ.get("HERMES_KANBAN_DB", "").strip()
    if pin:
        paths.append(Path(pin).expanduser())
    home = os.environ.get("HERMES_KANBAN_HOME", "").strip()
    root = Path(home).expanduser() if home else Path(get_default_hermes_root())
    paths.append(root / "kanban.db")
    board = os.environ.get("HERMES_KANBAN_BOARD", "").strip()
    if not board:
        try:
            board = (root / "kanban" / "current").read_text(encoding="utf-8-sig").strip()
        except OSError:
            board = ""
    if board and board != "default":
        paths.append(root / "kanban" / "boards" / board / "kanban.db")
    return paths


def _db_has_running_claim(db: Path) -> bool:
    """One read-only SELECT against the lease the dispatcher renews."""
    import sqlite3

    if not db.is_file():
        return False
    con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=0.5)
    try:
        row = con.execute(
            "SELECT 1 FROM tasks WHERE status = 'running' "
            "AND claim_expires > ? LIMIT 1",
            (int(time.time()),),
        ).fetchone()
        return row is not None
    finally:
        con.close()


def has_running_worker(*, ttl_seconds: float = _QUIET_PROBE_TTL_SECONDS,
                       db_path=None, now: Optional[float] = None) -> bool:
    """True when any board this launch knows of holds a live ``running`` claim.

    Cheap and fail-open: any failure — no board file, locked DB, import error — reads as
    "quiet" so a broken probe can never wedge dependency updates forever.
    """
    global _quiet_probe_cache
    now = time.monotonic() if now is None else now
    if _quiet_probe_cache and now - _quiet_probe_cache[0] <= ttl_seconds:
        return _quiet_probe_cache[1]
    running = False
    try:
        dbs = [Path(db_path)] if db_path is not None else _board_db_paths()
        running = any(_db_has_running_claim(db) for db in dbs)
    except Exception:
        running = False
    _quiet_probe_cache = [now, running]
    return running


def _deferral_path() -> Path:
    """Derivation only — a read must not create user state (mirrors ``plugins_cadence``)."""
    from hermes_constants import get_hermes_home

    return get_hermes_home() / _DEFERRAL_FILE


def _read_deferral() -> tuple[int, Optional[float]]:
    """``(consecutive skips, clock of the first one)``; anything unreadable is no history."""
    try:
        raw = json.loads(_deferral_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return 0, None
    if not isinstance(raw, dict):
        return 0, None
    skips, since = raw.get("skips"), raw.get("since")
    if isinstance(skips, bool) or not isinstance(skips, int) or skips < 0:
        return 0, None
    if isinstance(since, bool) or not isinstance(since, (int, float)):
        since = None
    return skips, (float(since) if since is not None else None)


def _write_deferral(skips: int, since: float) -> bool:
    """Record the streak atomically. False when it could not be written."""
    from hermes_constants import mkdir_under_hermes_home

    path = _deferral_path()
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        mkdir_under_hermes_home(path.parent)
        tmp.write_text(
            json.dumps({"skips": skips, "since": since, "reason": "kanban-worker-running"},
                       sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)
        return True
    except Exception:
        return False
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def clear_sync_deferral() -> None:
    """A committed sync ends the streak, so the next launch starts uncapped. Never raises."""
    try:
        _deferral_path().unlink(missing_ok=True)
    except OSError:
        pass


def defer_sync_for_running_worker(*, now: Optional[float] = None,
                                  db_path=None) -> tuple[bool, str]:
    """This launch's answer: ``(defer, reason)`` — and record the skip when it defers.

    ``reason`` is "" when there is nothing to report (no worker, so the sync is normal),
    otherwise a phrase the caller prefixes with "hermes: ". Fail-safe in both directions:
    no readable board → sync; a counter that cannot be persisted → sync, because a streak
    that cannot be counted could not be capped either.
    """
    if not has_running_worker(db_path=db_path):
        return False, ""
    now = time.time() if now is None else now
    skips, since = _read_deferral()
    if skips >= MAX_CONSECUTIVE_SKIPS:
        return False, (
            f"a kanban worker is running, but {skips} consecutive dependency syncs were "
            "already deferred; syncing now"
        )
    if since is not None and max(0.0, now - since) >= MAX_DEFER_SECONDS:
        return False, (
            "a kanban worker is running, but the first deferred sync is "
            f"{int(max(0.0, now - since) // 60)} minutes old; syncing now"
        )
    if not _write_deferral(skips + 1, since if since is not None else now):
        return False, (
            "a kanban worker is running, but the deferral counter could not be written; "
            "syncing now"
        )
    return True, (
        "dependencies are stale and a kanban worker is running; booting on the previous "
        f"dependency generation (sync {skips + 1} of {MAX_CONSECUTIVE_SKIPS} deferred)"
    )
