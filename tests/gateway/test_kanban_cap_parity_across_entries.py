"""One cap reader for every dispatch entry point (upstream #120651, card t_c5f03772).

P2-b put the CLI and the dashboard on ``kanban_db_dispatch.configured_dispatch_caps``;
the gateway tick still parsed the same three keys with its own copy of the rule
(and its own opinion about bools: ``max_spawn`` rejected them, ``max_in_progress``
did not). These tests pin the *relationship* between the entry points — the same
config must resolve to the same cap on the gateway tick and on the CLI --max /
dashboard path — so neither side can drift without turning this file red.

They deliberately assert relationships, not literal caps: the derived
``max_in_progress`` default is machine memory dependent and must stay free to move.

Isolation note: ``tests/hermes_cli/test_kanban_cli_dispatch_passthrough.py``
drops every ``hermes_cli*`` entry from ``sys.modules`` mid-session. A module
imported at this file's import time is then a *different object* from the one
the gateway's lazy ``_kbd()`` re-imports per call, so every test here resolves
the live module objects and patches those.
"""

from __future__ import annotations

import importlib
import logging
import os
import time
from types import SimpleNamespace

import pytest

from gateway import kanban_watchers_dispatcher as kwd
from gateway.kanban_watchers_common import _cap_int


def _live_kbd():
    """The ``kanban_db_dispatch`` object the gateway's lazy import sees *now*."""
    return importlib.import_module("hermes_cli.kanban_db_dispatch")


def _live_kb():
    return importlib.import_module("hermes_cli.kanban_db")


def _live_load_config():
    return importlib.import_module("hermes_cli.config").load_config

# --------------------------------------------------------------------------
# The value rule both sides now share
# --------------------------------------------------------------------------

# ``int(raw)`` with a ``>= 1`` floor: YAML ints, numeric strings (underscores and
# other Unicode decimal digits included) and bools (an int subclass) parse;
# everything else — 0, negatives, floats-as-strings, words, containers — is
# "unset". This is the table upstream #120651 has to keep if it lands its own
# resolver, and the table the CLI/dashboard already answered.
CAP_VALUE_TABLE = [
    (None, None),
    (1, 1),
    (7, 7),
    ("5", 5),  # a quoted number in YAML is still a number
    ("1_0", 10),  # int() accepts PEP 515 underscores
    ("٣", 3),  # int() accepts non-ASCII decimal digits
    (5.0, 5),
    (1.9, 1),
    (True, 1),  # bool is an int subclass: a cap of 1, not a typo to reject
    (0, None),  # below the floor
    (-3, None),
    (False, None),
    ("1.9", None),
    ("many", None),
    ("", None),
    ([1], None),
]


def test_the_gateway_parses_caps_with_the_dispatch_reader():
    """``_cap_int`` must *be* the dispatch parser, not a look-alike copy of it."""
    kbd = _live_kbd()
    for raw, expected in CAP_VALUE_TABLE:
        assert _cap_int(raw) == expected, raw
        # Same callable the CLI uses for ``kanban.max_spawn`` and the same body
        # ``_configured_positive_kanban_int`` implements for the shared caps.
        assert _cap_int(raw) == kbd._positive_int(raw, None), raw


def test_the_gateway_delegates_instead_of_copying_the_rule(monkeypatch):
    """A re-implementation could pass the table above; only delegation returns this."""
    # Patch the module the gateway resolves at call time, not a collection-time
    # import: another test may have replaced ``sys.modules['hermes_cli...']``
    # after this file was imported by pytest.
    monkeypatch.setattr(_live_kbd(), "_positive_int", lambda value, default, **kwargs: 99)
    assert _cap_int("many") == 99, "the gateway still carries its own copy of the rule"


# --------------------------------------------------------------------------
# Cross-entry parity on a real config.yaml
# --------------------------------------------------------------------------


def _write(cfg_path, text):
    cfg_path.write_text(text, encoding="utf-8")
    st = os.stat(cfg_path)
    os.utime(cfg_path, (st.st_atime, st.st_mtime + 5))  # loaders may cache by mtime


def _home(tmp_path, monkeypatch, text):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg_path = home / "config.yaml"
    cfg_path.write_text(text, encoding="utf-8")
    return cfg_path


@pytest.fixture
def fixed_default(monkeypatch):
    """Pin the memory-derived ``max_in_progress`` default so "unset" is observable."""
    monkeypatch.setattr(_live_kbd(), "derive_default_max_in_progress", lambda sample=None: 4)
    return 4


def _resolve_every_entry_point():
    """(gateway tick caps, CLI/dashboard caps, CLI ``max_spawn``) for the config on disk."""
    kbd = _live_kbd()
    load_config = _live_load_config()
    gateway = kwd._live_caps(load_config)  # what refresh_caps installs
    dispatch = kbd.configured_dispatch_caps()  # what kanban_ops / plugin_api pass
    # The CLI's own ``max_spawn`` reader — the shared reader, not a hand-copied
    # paraphrase of the value rule. Copying the rule into the test is how the
    # test kept agreeing with a reader the CLI no longer had.
    cli_max_spawn = kbd.configured_max_spawn()
    return gateway, dispatch, cli_max_spawn


def _boot():
    """Settings resolved the way the gateway watcher resolves them at boot."""
    kb = _live_kb()
    settings = kwd._resolve_dispatcher_settings(_live_load_config()().get("kanban") or {}, kb)
    return settings, kb


# (yaml, expected gateway max_in_progress is the derived default?, note)
PARITY_CONFIGS = [
    ("display:\n  interface: cli\n", "no kanban section at all"),
    ("kanban:\n  max_in_progress: 3\n  max_in_progress_per_profile: 2\n  max_spawn: 4\n", "plain ints"),
    ("kanban:\n  max_in_progress: '5'\n  max_in_progress_per_profile: '1'\n  max_spawn: '2'\n", "quoted numbers"),
    ("kanban:\n  max_in_progress: true\n  max_in_progress_per_profile: true\n  max_spawn: true\n", "bools"),
    ("kanban:\n  max_in_progress: '1_0'\n  max_in_progress_per_profile: '٣'\n  max_spawn: '1_0'\n", "underscore + non-ASCII digits"),
    ("kanban:\n  max_in_progress: 1.9\n  max_in_progress_per_profile: 5.0\n  max_spawn: 1.9\n", "floats"),
    ("kanban:\n  max_in_progress: 2\n", "per-profile and max_spawn dropped"),
]


@pytest.mark.parametrize("text,label", PARITY_CONFIGS, ids=[c[1] for c in PARITY_CONFIGS])
def test_gateway_and_dispatch_agree_on_the_same_config(tmp_path, monkeypatch, fixed_default, text, label):
    _home(tmp_path, monkeypatch, text)
    gateway, (disp_host, disp_seat), cli_max_spawn = _resolve_every_entry_point()

    assert gateway["max_in_progress"] == disp_host, label
    assert gateway["max_in_progress_per_profile"] == disp_seat, label
    assert gateway["max_spawn"] == cli_max_spawn, label

    # The boot snapshot the gateway tick actually hands to dispatch_once must
    # match too — a fresh boot and a live re-read cannot disagree.
    settings, _kb = _boot()
    assert (settings.max_in_progress, settings.max_in_progress_per_profile, settings.max_spawn) == (
        disp_host,
        disp_seat,
        cli_max_spawn,
    ), label


def test_bool_is_a_cap_of_one_for_every_key_on_every_entry(tmp_path, monkeypatch, fixed_default):
    """``max_spawn: yes`` used to be a gateway-only rejection; all three keys now agree.

    A bool is an ``int`` subclass, so the conservative reading is "cap of 1"
    (spawn one, not unlimited) — the same reading the CLI and dashboard already
    had. Rejecting it on the gateway alone made the two entry points disagree.
    """
    _home(tmp_path, monkeypatch, "kanban:\n  max_spawn: true\n  max_in_progress: true\n  max_in_progress_per_profile: true\n")
    gateway, (disp_host, disp_seat), cli_max_spawn = _resolve_every_entry_point()

    assert gateway["max_spawn"] == 1
    assert gateway["max_in_progress"] == disp_host == 1
    assert gateway["max_in_progress_per_profile"] == disp_seat == 1
    assert cli_max_spawn == 1

    settings, _kb = _boot()
    assert (settings.max_spawn, settings.max_in_progress, settings.max_in_progress_per_profile) == (1, 1, 1)


# --------------------------------------------------------------------------
# Boot: an explicit-but-unparsable cap must not become "no cap"
# --------------------------------------------------------------------------

# Each value is explicitly present in the file but cannot be read as an int >= 1.
# ``max_spawn: 0`` is deliberately absent: it is the documented pause, not junk.
UNPARSABLE_CAPS = [
    ("max_spawn: zero", "max_spawn"),
    ("max_spawn: false", "max_spawn"),
    ("max_spawn: -3", "max_spawn"),
    ("max_spawn: '1.9'", "max_spawn"),
    ("max_in_progress: one", "max_in_progress"),
    ("max_in_progress: 0", "max_in_progress"),
    ("max_in_progress_per_profile: -1", "max_in_progress_per_profile"),
    ("max_in_progress_per_profile: '1.9'", "max_in_progress_per_profile"),
]


@pytest.mark.parametrize("line,attr", UNPARSABLE_CAPS, ids=[c[0] for c in UNPARSABLE_CAPS])
def test_boot_never_installs_a_junk_cap_as_unlimited(tmp_path, monkeypatch, fixed_default, caplog, line, attr):
    """Explicit junk is a distinct state from "unset": a marker, never ``None``.

    ``None`` means "no cap" and made ``dispatch_once`` spawn without a limit;
    the marker makes the tick refuse instead. This is the boot half of the
    fail-closed fix (the one-shot CLI keeps reading junk as "unset").
    """
    base = "" if attr == "max_in_progress" else "  max_in_progress: 3\n"
    _home(tmp_path, monkeypatch, "kanban:\n" + base + "  " + line + "\n")

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=kwd.logger.name):
        settings, _kb = _boot()

    marker = getattr(settings, attr)
    assert isinstance(marker, kwd._UntrustedCap), (attr, marker)
    assert marker is not None, "None would be read as 'no cap' by dispatch_once"
    assert marker.key == attr and marker.raw is not None

    refusal = [
        r for r in caplog.records
        if r.name == kwd.logger.name and r.levelno >= logging.ERROR and attr in r.getMessage()
    ]
    assert len(refusal) == 1, [r.getMessage() for r in caplog.records]
    assert "NOT dispatching" in refusal[0].getMessage()


class _OneBoardKb:
    """Minimal board registry: one board, no DB work."""

    DEFAULT_BOARD = "default"

    def list_boards(self, include_archived=False):
        return [{"slug": "default"}]


def test_an_untrusted_boot_cap_refuses_to_dispatch(tmp_path, monkeypatch, fixed_default):
    """No board connection, no ``dispatch_once`` while a boot cap is a marker."""
    _home(tmp_path, monkeypatch, "kanban:\n  max_spawn: zero\n  max_in_progress: 3\n")
    settings, _kb = _boot()
    dispatcher = kwd._KanbanDispatcher(_OneBoardKb(), settings)

    assert dispatcher.untrusted_caps() == ("max_spawn",)

    calls = []

    class _NoConnect:
        def connect(self, board=None):
            raise AssertionError("an untrusted cap must not open a board connection")

    monkeypatch.setattr(kwd, "_kbd", lambda: SimpleNamespace(dispatch_once=lambda *a, **k: calls.append(k)))
    monkeypatch.setattr(kwd, "_kbc", lambda: _NoConnect())

    assert dispatcher.tick_once() == [("default", None)]
    assert calls == []


def test_missing_key_is_still_unset_and_dispatches(tmp_path, monkeypatch, fixed_default):
    """The other half of the rule: an absent key is not junk and keeps working."""
    _home(tmp_path, monkeypatch, "kanban:\n  max_in_progress: 3\n")
    settings, _kb = _boot()

    assert settings.max_spawn is None, "an absent key stays 'no cap'"
    assert kwd._KanbanDispatcher(_OneBoardKb(), settings).untrusted_caps() == ()

    class _Conn:
        def close(self):
            pass

    calls = []
    monkeypatch.setattr(kwd, "_kbc", lambda: SimpleNamespace(connect=lambda board=None: _Conn()))
    monkeypatch.setattr(kwd, "_kbd", lambda: SimpleNamespace(dispatch_once=lambda conn, **k: calls.append(k) or "spawned"))
    monkeypatch.setattr(kwd._KanbanDispatcher, "board_db_fingerprint", lambda self, slug: ("x", 1, 1))

    assert kwd._KanbanDispatcher(_OneBoardKb(), settings).tick_once() == [("default", "spawned")]
    assert calls and calls[0]["max_spawn"] is None and calls[0]["max_in_progress"] == 3


def test_fixing_the_config_after_a_bad_boot_resumes_dispatch(tmp_path, monkeypatch, fixed_default):
    """A skipped re-read keeps the *marker*, not a ``None`` that would lift the cap."""
    cfg_path = _home(tmp_path, monkeypatch, "kanban:\n  max_spawn: zero\n  max_in_progress: 3\n")
    settings, _kb = _boot()
    dispatcher = kwd._KanbanDispatcher(_OneBoardKb(), settings)
    load_config = _live_load_config()

    for _ in range(3):
        dispatcher.refresh_caps(load_config)  # still junk: stays fail-closed
    assert isinstance(settings.max_spawn, kwd._UntrustedCap)
    assert settings.max_spawn is not None
    assert dispatcher.untrusted_caps() == ("max_spawn",)

    _write(cfg_path, "kanban:\n  max_spawn: 5\n  max_in_progress: 3\n")
    dispatcher.refresh_caps(load_config)

    assert settings.max_spawn == 5
    assert dispatcher.untrusted_caps() == ()
    assert settings.max_in_progress == 3


# --------------------------------------------------------------------------
# Where the entries still differ on purpose
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "max_spawn: zero",  # a word
        "max_in_progress: one",
        "max_in_progress_per_profile: -1",  # below the floor
        "max_spawn: '1.9'",  # not an integer
    ],
)
def test_an_unparsable_value_keeps_the_current_caps_on_the_gateway(tmp_path, monkeypatch, fixed_default, bad):
    """The gateway is fail-CLOSED on a bad value; the CLI/dashboard read it as "unset".

    That divergence is deliberate and must not be smoothed over in either
    direction: a one-shot dispatch has no last good cap to keep, while the
    gateway tick has one and dropping it could lift a pause mid-run. What must
    NOT happen is the gateway quietly relaxing a cap because a value is junk.
    """
    loaded = {}
    cfg_path = _home(tmp_path, monkeypatch, "kanban:\n  max_spawn: 4\n  max_in_progress: 6\n  max_in_progress_per_profile: 2\n")
    settings, _kb = _boot()
    dispatcher = kwd._KanbanDispatcher(object(), settings)
    load_config = _live_load_config()

    _write(cfg_path, "kanban:\n  " + bad + "\n")
    with pytest.raises(kwd._UntrustedCapRead):
        kwd._live_caps(load_config)

    dispatcher.refresh_caps(load_config)
    assert (settings.max_spawn, settings.max_in_progress, settings.max_in_progress_per_profile) == (4, 6, 2), bad

    # The one-shot entry points see the same file as "unset" instead.
    loaded = _live_kbd().configured_dispatch_caps()
    assert loaded == (4, None), bad  # 4 = the pinned derived default, not the kept 6


def test_fail_closed_warns_once_per_bad_stretch_and_logs_nothing_when_clean(tmp_path, monkeypatch, fixed_default, caplog):
    """The hot path must not log or raise per tick (a bad value used to log every tick).

    The boot lines are already in ``caplog.records`` when the test starts, so the
    measured window is cleared first and filtered by logger name: asserting on
    the whole capture would count boot's INFO lines as "the loop logged".
    """
    cfg_path = _home(tmp_path, monkeypatch, "kanban:\n  max_spawn: 2\n  max_in_progress: 3\n")
    settings, _kb = _boot()
    dispatcher = kwd._KanbanDispatcher(object(), settings)
    load_config = _live_load_config()

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=kwd.logger.name):
        start = time.perf_counter()
        for _ in range(100):
            dispatcher.refresh_caps(load_config)  # steady state: nothing changed
        steady = time.perf_counter() - start
    assert [
        r for r in caplog.records if r.name == kwd.logger.name and r.levelno >= logging.INFO
    ] == [], "a clean re-read must stay silent"

    _write(cfg_path, "kanban:\n  max_spawn: zero\n  max_in_progress: 3\n")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=kwd.logger.name):
        start = time.perf_counter()
        for _ in range(100):
            dispatcher.refresh_caps(load_config)  # keeps caps, warns once
        bad = time.perf_counter() - start
    warnings = [
        r for r in caplog.records if r.name == kwd.logger.name and r.levelno == logging.WARNING
    ]
    assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
    assert (settings.max_spawn, settings.max_in_progress) == (2, 3)

    # A refresh is a config read; 100 of them stay well inside one tick's budget.
    assert steady < 5.0 and bad < 5.0, (steady, bad)
    print(f"refresh_caps: clean 100x={steady*1000:.1f}ms bad 100x={bad*1000:.1f}ms")


# --------------------------------------------------------------------------
# The pause (max_spawn: 0) is a pause on every entry point
# --------------------------------------------------------------------------


def test_max_spawn_zero_is_a_pause_on_every_entry_point(tmp_path, monkeypatch, fixed_default):
    """``max_spawn: 0`` pauses the gateway tick (``running >= 0``) — and now the CLI too.

    This divergence used to be documented and filed: the gateway kept the pause
    while the CLI/dashboard reader treated 0 as below its ``>= 1`` floor, i.e.
    "unset" = uncapped, so a paused board still got workers from the one-shot
    CLI and the dashboard nudge. The shared reader now keeps an integer 0 as the
    pause on every entry point, with the same single exception everywhere else.
    """
    _home(tmp_path, monkeypatch, "kanban:\n  max_spawn: 0\n  max_in_progress: 3\n")
    settings, _kb = _boot()
    gateway, (disp_host, _disp_seat), cli_max_spawn = _resolve_every_entry_point()

    assert settings.max_spawn == 0, "boot must keep the pause"
    assert gateway["max_spawn"] == 0, "a live re-read must keep the pause"
    assert disp_host == gateway["max_in_progress"] == 3
    assert cli_max_spawn == 0, "the CLI must read the pause too, not 'uncapped'"
