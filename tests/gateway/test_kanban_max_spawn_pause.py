"""``kanban.max_spawn`` on every dispatch entry point.

``max_spawn`` is the one dispatch cap whose ZERO is meaningful: ``max_spawn: 0``
is the documented PAUSE ("start no workers"), not "unset". Every other cap treats
0 as junk and falls back to its default — which for ``max_spawn`` would silently
mean "spawn without limit", the opposite of what the operator wrote.

Three entry points ignored that pause, in three different ways:

* the dashboard's ``POST /dispatch`` took the cap from the HTTP query alone
  (default 8), so a configured cap — and the pause — never reached it;
* the standalone daemon took ``max_spawn`` from its startup argument only and
  never read the config, so a configured pause started workers anyway;
* the one-shot CLI read the config with the shared ``>= 1`` floor, so a
  configured ``0`` resolved to "uncapped".

The value rule is the shared one (``_positive_int``: ``int(raw)`` with a ``>= 1``
floor, so ``True`` is a cap of 1 and ``2.5`` is a cap of 2) with exactly ONE
exception: an integer 0 is the pause. A second copy of the value table is how
entry points drift apart, and here the drift fails OPEN — the dashboard would
spawn more workers than the gateway while reading the same config.
"""
from __future__ import annotations

import contextlib
from unittest import mock

import pytest

import hermes_cli.config as config_module
import hermes_cli.kanban_db_dispatch as kbd
from plugins.kanban.dashboard import plugin_api

ABSENT = object()


def _read_with(raw):
    """``configured_max_spawn()`` as the config loader would see it."""
    cfg = {} if raw is ABSENT else {"kanban": {"max_spawn": raw}}
    with mock.patch.object(config_module, "load_config", lambda: cfg):
        return kbd.configured_max_spawn()


# The shared table, from tests/gateway/test_kanban_cap_parity_across_entries.py.
# ``0`` is the single exception: the pause, not "unset".
SHARED_VALUE_TABLE = [
    (ABSENT, None),
    (1, 1),
    (7, 7),
    ("5", 5),
    ("1_0", 10),
    (5.0, 5),
    (1.9, 1),
    (True, 1),      # a bool is an int subclass: a cap of 1, not a typo to reject
    (-3, None),
    (False, None),  # int(False) is 0 — under a 0-floor that would read as the pause
    ("1.9", None),
    ("many", None),
    ("", None),
    ([1], None),
]


@pytest.mark.parametrize("raw,expected", SHARED_VALUE_TABLE)
def test_configured_max_spawn_follows_the_shared_value_table(raw, expected):
    got = _read_with(raw)
    assert got == expected
    assert type(got) is type(expected)


def test_the_pause_is_the_only_exception_to_the_shared_table():
    """An integer 0 is the pause; the shared table would read it as "unset"."""
    assert _read_with(0) == 0
    assert type(_read_with(0)) is int


@pytest.mark.parametrize("raw", ["0", " 0 "])
def test_a_zero_that_is_not_an_integer_is_not_the_pause(raw):
    """``"0"`` is a string, not an integer zero: the gateway refuses it outright."""
    assert _read_with(raw) is None


def _dashboard_max_spawn(*, query, configured):
    """What the dashboard endpoint hands to ``dispatch_once``."""
    seen = {}

    def _fake_dispatch_once(conn, *, dry_run=False, max_spawn=None, board=None,
                            max_in_progress=None, max_in_progress_per_profile=None):
        seen["max_spawn"] = max_spawn
        return {"max_spawn": max_spawn}

    nullctx = contextlib.nullcontext(("board", None))
    with mock.patch.object(plugin_api.kbd, "trusted_dispatch_caps", lambda: (6, 1)), \
         mock.patch.object(plugin_api.kbd, "configured_max_spawn", lambda: configured), \
         mock.patch.object(plugin_api.kbd, "dispatch_once", _fake_dispatch_once), \
         mock.patch.object(plugin_api, "_board_conn", lambda board=None: nullctx):
        plugin_api.dispatch(dry_run=True, max_n=query, board=None)
    return seen["max_spawn"]


def test_the_configured_pause_reaches_dispatch_once():
    """``max_spawn: 0`` must reach ``dispatch_once`` as 0, not as the default."""
    assert _dashboard_max_spawn(query=None, configured=0) == 0


def test_a_configured_cap_is_used_when_the_caller_wrote_nothing():
    assert _dashboard_max_spawn(query=None, configured=3) == 3


def test_an_explicit_query_argument_wins_over_the_config():
    """The CLI's shape: an explicit argument is the more specific signal."""
    assert _dashboard_max_spawn(query=2, configured=3) == 2
    assert _dashboard_max_spawn(query=2, configured=0) == 2


def test_nothing_configured_and_no_query_falls_back_to_the_endpoint_default():
    assert _dashboard_max_spawn(query=None, configured=None) == plugin_api.DEFAULT_DISPATCH_MAX_SPAWN


def test_the_dashboard_bundle_does_not_pin_an_explicit_max():
    """The dashboard's own button must not send ``?max=8``.

    With the endpoint's ``max`` three-state, a hardcoded ``?max=8`` would read as
    an explicit 8 and would override a configured ``max_spawn: 0`` — putting the
    pause back exactly where this fix removed it. The bundle is a build product
    with no TS source in this repo, so the shipped line is the one to keep honest.
    """
    from pathlib import Path
    bundle = Path(plugin_api.__file__).resolve().parent / "dist" / "index.js"
    text = bundle.read_text(encoding="utf-8", errors="replace")
    assert "/dispatch?max=" not in text, "the dashboard bundle must not pin an explicit ?max"


def _daemon_max_spawn(*, startup, configured):
    """What the standalone daemon hands to ``dispatch_once``."""
    seen = {}

    def _fake_dispatch_once(conn, *, dry_run=False, max_spawn=None, max_in_progress=None,
                            max_in_progress_per_profile=None, failure_limit=None, **kw):
        seen["max_spawn"] = max_spawn

    stop = mock.MagicMock()
    # One tick, then stop: the daemon's loop asks is_set() before each tick.
    stop.is_set.side_effect = [False, True]
    stop.wait.return_value = False
    nullctx = contextlib.nullcontext(None)
    with mock.patch.object(kbd, "trusted_dispatch_caps", lambda: (6, 1)), \
         mock.patch.object(kbd, "configured_max_spawn", lambda: configured), \
         mock.patch.object(kbd, "_kbc") as kbc, \
         mock.patch.object(kbd, "dispatch_once", _fake_dispatch_once):
        kbc.connect.return_value = nullctx
        kbd.run_daemon(interval=0.01, max_spawn=startup, stop_event=stop)
    return seen.get("max_spawn")


def test_the_daemon_falls_back_to_the_configured_pause():
    """A daemon with no startup argument must honour ``max_spawn: 0``."""
    assert _daemon_max_spawn(startup=None, configured=0) == 0


def test_an_explicit_daemon_argument_wins_over_the_config():
    assert _daemon_max_spawn(startup=2, configured=0) == 2
