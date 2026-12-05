"""Board x seat (P2-b): both concurrency caps must be HOST-wide, and the
dashboard dispatch nudge must honour them.

Three gaps this file pins down (the first two were live on this box):

1. ``max_in_progress_per_profile`` counted only the CURRENT board, so N boards
   let one profile run N x the cap (``max_in_progress`` was already host-wide).
2. ``plugins/kanban/dashboard/plugin_api.py``'s ``POST /dispatch`` passed
   neither cap, so one UI click could start ``max`` (default 8) workers on a
   6-worker host (upstream #143222 / #143223).
3. Review-lane dispatch must stay capped too (upstream #78123 — already fixed
   here via ``_any_spawnable_review``); covered so the host-wide accounting
   cannot regress it.

Probes are real: real ``kanban.db`` files under an isolated ``HERMES_HOME``,
real ``dispatch_once`` ticks, real claims. ``spawn_fn`` returns a fake PID
instead of forking a worker.
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    # A pinned DB in the ambient shell must not drag tests onto the real board.
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _spawn_factory(spawns: list):
    def fake_spawn(task, workspace, board=None):
        spawns.append((task.id, task.assignee))
        return 42
    return fake_spawn


def _start_running(board: str, assignee: str, title: str = "busy") -> str:
    """Create + claim a task on ``board`` so it counts as a running worker."""
    with kbc.connect(board=board) as conn:
        tid = kb.create_task(conn, title=title, assignee=assignee)
        assert kb.claim_task(conn, tid) is not None
    return tid


# ---------------------------------------------------------------------------
# 1. The seat cap is host-wide: N boards no longer multiply it
# ---------------------------------------------------------------------------


def test_one_seat_cap_is_not_multiplied_by_boards(kanban_home, all_assignees_spawnable):
    """cap=1 across three boards with a ready card each ⇒ exactly ONE spawn.

    Before the fix each board's tick counted only its own ``running`` rows, so
    every board spawned its own worker and the cap was silently x N.
    """
    kb.create_board("b1")
    kb.create_board("b2")

    spawns: list = []
    for board in (None, "b1", "b2"):
        with kbc.connect(board=board) as conn:
            kb.create_task(conn, title=f"ready-{board}", assignee="alice")
            kbd.dispatch_once(
                conn, spawn_fn=_spawn_factory(spawns), board=board,
                max_in_progress_per_profile=1,
            )

    assert len(spawns) == 1, f"seat cap multiplied across boards: {spawns}"


def test_seat_cap_counts_the_same_assignee_on_another_board(
    kanban_home, all_assignees_spawnable,
):
    """alice is busy on ``second`` ⇒ her ready card here is deferred, not spawned."""
    kb.create_board("second")
    _start_running("second", "alice")

    spawns: list = []
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="wants-to-run", assignee="alice")
        # bob is unaffected by alice's state — proves the cap is per-seat, not a
        # blanket "some worker is running elsewhere" stop.
        bob_id = kb.create_task(conn, title="bob-runs", assignee="bob")
        res = kbd.dispatch_once(
            conn, spawn_fn=_spawn_factory(spawns),
            max_in_progress_per_profile=1,
        )

    spawned_ids = {s[0] for s in res.spawned}
    assert tid not in spawned_ids
    assert bob_id in spawned_ids
    # The deferral must come from the SEAT CAP, not from an unspawnable assignee:
    # a fake profile name would be skipped_nonspawnable and this test would pass
    # for the wrong reason (the trap the hand-off review hit).
    assert res.skipped_nonspawnable == [], res.skipped_nonspawnable
    assert [(t[1], t[2]) for t in res.skipped_per_profile_capped] == [("alice", 1)]


def test_seat_budget_is_shared_with_other_boards(kanban_home, all_assignees_spawnable):
    """1 running alice elsewhere + cap 2 + two ready here ⇒ exactly one spawn."""
    kb.create_board("second")
    _start_running("second", "alice")

    spawns: list = []
    with kbc.connect() as conn:
        for title in ("a", "b"):
            kb.create_task(conn, title=title, assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_spawn_factory(spawns),
            max_in_progress_per_profile=2,
        )

    assert len(spawns) == 1, spawns
    assert len(res.spawned) == 1
    assert res.skipped_nonspawnable == [], res.skipped_nonspawnable
    assert len(res.skipped_per_profile_capped) == 1


def test_no_cross_board_walk_when_neither_cap_is_set(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """Uncapped dispatch must not pay for the other-board enumeration.

    Both caps None is the "no limits configured" shape (and the CLI/daemon
    passthrough for an unset config): the tick must not open a connection per
    board it is never going to consult.
    """
    kbd_mod = importlib.import_module("hermes_cli.kanban_db_dispatch")
    calls: list = []

    def counting(board=None):
        calls.append(board)
        return (0, {})

    monkeypatch.setattr(kbd_mod, "_running_tasks_other_boards", counting)

    with kbc.connect() as conn:
        kb.create_task(conn, title="free-run", assignee="alice")
        res = kbd_mod.dispatch_once(
            conn, spawn_fn=_spawn_factory([]),
            max_in_progress=None, max_in_progress_per_profile=None,
        )

    assert len(res.spawned) == 1
    assert calls == []


# ---------------------------------------------------------------------------
# 2. The cross-board enumeration keeps the host-total contract (no regression)
# ---------------------------------------------------------------------------


def test_other_board_totals_agree_with_both_readers(kanban_home, all_assignees_spawnable):
    """The GROUP BY total equals the old COUNT(*), unassigned rows included."""
    kb.create_board("second")
    _start_running("second", "alice")
    unassigned = _start_running("second", "alice", title="unassigned-later")
    with kbc.connect(board="second") as conn:
        conn.execute("UPDATE tasks SET assignee = NULL WHERE id = ?", (unassigned,))

    total, by_assignee = kbd._running_tasks_other_boards()
    assert total == 2  # NULL-assignee running rows still consume host budget
    assert by_assignee == {"alice": 1}
    assert kbd.count_running_tasks_other_boards() == 2
    assert kbd.count_running_tasks_by_assignee_other_boards() == {"alice": 1}


def test_other_board_stats_fail_open_on_a_corrupt_board(kanban_home, all_assignees_spawnable):
    """A corrupt sibling DB must not raise nor hide the healthy boards' workers."""
    kb.create_board("healthy")
    _start_running("healthy", "alice")
    kb.create_board("broken")
    kb.kanban_db_path(board="broken").write_bytes(b"not a sqlite database at all")

    total, by_assignee = kbd._running_tasks_other_boards()
    assert total == 1
    assert by_assignee == {"alice": 1}


def test_other_board_stats_fail_open_when_enumeration_raises(kanban_home, monkeypatch):
    monkeypatch.setattr(
        kb, "list_boards",
        lambda **k: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert kbd._running_tasks_other_boards() == (0, {})
    assert kbd.count_running_tasks_by_assignee_other_boards() == {}


def test_pinned_single_db_is_not_double_counted(kanban_home, all_assignees_spawnable, monkeypatch):
    """``HERMES_KANBAN_DB`` pinning every board to one file ⇒ no cross-board count.

    That is the gateway dispatcher's own context (``pin_first_board_resolution``):
    every slug resolves to the pinned file and must be deduped by resolved path.
    Outside that context an explicit slug is user intent and keeps resolving to
    its own board file (which is what the dashboard connects to).
    """
    kb.create_board("second")
    _start_running("second", "alice")

    pinned = str(kb.kanban_db_path())
    monkeypatch.setenv("HERMES_KANBAN_DB", pinned)
    with kb.pin_first_board_resolution():
        assert kbd._running_tasks_other_boards() == (0, {})
        assert kbd.count_running_tasks_other_boards() == 0

    # Sanity: the worker really exists — the 0 above is path dedupe, not an
    # empty board set. The explicit slug still resolves to its own file.
    with kbc.connect(board="second") as conn:
        assert kbd.count_running_tasks(conn) == 1
    assert kbd.count_running_tasks_other_boards() == 1


# ---------------------------------------------------------------------------
# 3. Dashboard POST /dispatch carries both caps (upstream #143223)
# ---------------------------------------------------------------------------


_PLUGIN_SEQ = 0


def _dashboard_plugin_api(kbd_mod):
    """Load ``plugin_api.py`` fresh, bound to the LIVE dispatch module.

    Re-executed per call on purpose: ``test_kanban_per_profile_cap.py`` purges
    ``hermes_cli*`` from ``sys.modules``, so a cached copy of this plugin can end
    up holding a stale ``kbd`` — a monkeypatched ``dispatch_once`` on the module
    this test imported would then not be the one the route actually calls, and
    the test would pass a real dispatch off as the patched one.
    """
    global _PLUGIN_SEQ
    _PLUGIN_SEQ += 1
    plugin_file = (
        Path(__file__).resolve().parents[2]
        / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    )
    mod_name = f"hermes_dashboard_plugin_kanban_p2b_{_PLUGIN_SEQ}"
    spec = importlib.util.spec_from_file_location(mod_name, plugin_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    assert mod.kbd is kbd_mod, "plugin_api must bind the live dispatch module"
    return mod


def test_dashboard_dispatch_passes_both_resolved_caps(kanban_home, monkeypatch):
    kbd_mod = importlib.import_module("hermes_cli.kanban_db_dispatch")
    api = _dashboard_plugin_api(kbd_mod)
    captured: dict = {}

    caps = (6, 1)
    monkeypatch.setattr(kbd_mod, "configured_dispatch_caps", lambda: caps)

    def fake_dispatch_once(conn, **kwargs):
        captured.update(kwargs)
        return kb.DispatchResult()

    monkeypatch.setattr(kbd_mod, "dispatch_once", fake_dispatch_once)
    api.dispatch(dry_run=True, max_n=8, board=None)

    # Whatever the shared resolver produced reaches dispatch_once unchanged;
    # only ``max_spawn`` comes from the explicit nudge's ``max_n``.
    assert captured["max_in_progress"] == caps[0]
    assert captured["max_in_progress_per_profile"] == caps[1]
    assert captured["max_spawn"] == 8


def test_dashboard_dispatch_cannot_out_spawn_the_host_cap(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """End-to-end through the route: real dispatch, real caps, no bypass."""
    kbd_mod = importlib.import_module("hermes_cli.kanban_db_dispatch")
    api = _dashboard_plugin_api(kbd_mod)
    kb.create_board("second")
    _start_running("second", "alice")
    with kbc.connect() as conn:
        for title in ("a", "b", "c"):
            kb.create_task(conn, title=title, assignee="alice")

    # Host cap 6 is not the binding constraint; the seat cap (1, with alice
    # already running on `second`) is. `max_n=8` must not win.
    monkeypatch.setattr(kbd_mod, "configured_dispatch_caps", lambda: (6, 1))
    payload = api.dispatch(dry_run=True, max_n=8, board=None)
    assert payload["spawned"] == []
    assert len(payload["skipped_per_profile_capped"]) == 3

    # Control: raise the seat cap and the same nudge dispatches again.
    monkeypatch.setattr(kbd_mod, "configured_dispatch_caps", lambda: (6, 2))
    payload = api.dispatch(dry_run=True, max_n=8, board=None)
    assert len(payload["spawned"]) == 1


def test_configured_dispatch_caps_parsing(monkeypatch):
    """Dispatch-side cap parsing must match the gateway's parser bit for bit.

    Asserts the *relationship* (dispatch ``configured_*`` == gateway
    ``_cap_int`` on the same raw value) rather than any particular cap number,
    so tuning defaults — or either side gaining a new rule — cannot silently
    split the entry points' answers.
    """
    import hermes_cli.config as cfgmod
    from gateway.kanban_watchers_common import _cap_int

    kbd_mod = importlib.import_module("hermes_cli.kanban_db_dispatch")
    monkeypatch.setattr(kbd_mod, "derive_default_max_in_progress", lambda sample=None: 4)
    cases = [
        {"kanban": {"max_in_progress": 6, "max_in_progress_per_profile": 1}},
        {"kanban": {"max_in_progress": "6", "max_in_progress_per_profile": "2"}},
        {"kanban": {}},  # unset host cap → memory-derived default, not gateway's None
        {"kanban": {"max_in_progress_per_profile": 0}},  # invalid → uncapped
        {"kanban": {"max_in_progress": "many"}},  # unparsable → uncapped
        # bool is an int subclass: cap of 1 on BOTH sides (the gateway's _cap_int
        # does not reject it). Rejecting it here only would fail OPEN.
        {"kanban": {"max_in_progress": True}},
        {"kanban": {"max_in_progress": True, "max_in_progress_per_profile": False}},
        {},
    ]
    for cfg in cases:
        monkeypatch.setattr(cfgmod, "load_config", lambda c=cfg: c)
        kanban_cfg = (cfg or {}).get("kanban", {}) or {}
        gw_host = _cap_int(kanban_cfg.get("max_in_progress"))
        gw_seat = _cap_int(kanban_cfg.get("max_in_progress_per_profile"))

        # Same raw value in → same explicit cap out on both sides.
        assert kbd_mod.configured_max_in_progress() == gw_host, (cfg, gw_host)
        assert kbd_mod.configured_max_in_progress_per_profile() == gw_seat, (cfg, gw_seat)
        # And the pair dispatch_once actually receives is the gateway's pair,
        # differing only where the shared resolver derives a host default.
        assert kbd_mod.configured_dispatch_caps() == (
            kbd_mod.resolve_max_in_progress(gw_host),
            gw_seat,
        ), cfg


# ---------------------------------------------------------------------------
# 4. Review lane stays capped (upstream #78123 already fixed here — guard it)
# ---------------------------------------------------------------------------


def _park_in_review(conn: sqlite3.Connection, title: str, assignee: str) -> str:
    tid = kb.create_task(conn, title=title, assignee=assignee)
    conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (tid,))
    return tid


def test_review_dispatch_respects_seat_cap_from_another_board(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    import hermes_cli.config as cfgmod
    monkeypatch.setattr(
        cfgmod, "load_config",
        lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )

    kb.create_board("second")
    _start_running("second", "reviewer")

    spawns: list = []
    with kbc.connect() as conn:
        review_id = _park_in_review(conn, "review-me", "reviewer")
        res = kbd.dispatch_once(
            conn, spawn_fn=_spawn_factory(spawns),
            max_in_progress_per_profile=1,
        )
    assert review_id not in {s[0] for s in res.spawned}
    assert [(t[1], t[2]) for t in res.skipped_per_profile_capped] == [("reviewer", 1)]

    # Control: cap 2 leaves room for the review worker.
    spawns.clear()
    with kbc.connect() as conn:
        res = kbd.dispatch_once(
            conn, spawn_fn=_spawn_factory(spawns),
            max_in_progress_per_profile=2,
        )
    assert review_id in {s[0] for s in res.spawned}
