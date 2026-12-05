"""Dispatch caps: a TRUSTED read on every dispatch path (card t_dd1eb44f, P2-h).

P2-b put the CLI and the dashboard on one shared VALUE reader
(``kanban_db_dispatch.configured_dispatch_caps``) and P2-d made the gateway
fail CLOSED on a cap read it cannot trust. P2-h closes the remaining hole:
the dashboard nudge and the standalone ``run_daemon`` tick were still the
paths where a config that could not be read became "no cap" — and on a
dispatch path "no cap" means UNCAPPED.

Two rules are pinned here:

* an ABSENT cap is "unset" (a fresh install has no ``config.yaml``) and stays
  usable;
* an UNTRUSTWORTHY read (junk value, half-written file, unreadable config)
  must REFUSE, not resolve to "no cap".

The assertions are relational on purpose: they compare a dispatch path's caps
against the shared reader's caps for the same config, never against a literal
number, so a change in the derived default (memory-dependent) or in the value
table cannot silently break them.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi import HTTPException

from hermes_cli import kanban_db as kb


# ---------------------------------------------------------------------------
# Isolation helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def cap_home(tmp_path, monkeypatch):
    """An isolated HERMES_HOME whose ``config.yaml`` the test controls."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _write_cfg(cfg_path, text):
    """Write the config and bump mtime: the loaders cache by mtime."""
    cfg_path.write_text(text, encoding="utf-8")
    st = os.stat(cfg_path)
    os.utime(cfg_path, (st.st_atime, st.st_mtime + 5))


_PLUGIN_SEQ = 0

# Set to an alternative ``plugin_api.py`` to run these tests against another
# build of the dashboard (the P2-h negative control points it at a frozen
# baseline copy). Unset in normal runs: the plugin under test is the one in
# the working tree.
PLUGIN_PATH_ENV = "HERMES_KANBAN_TEST_PLUGIN_API"


def _plugin_file():
    override = os.environ.get(PLUGIN_PATH_ENV)
    if override:
        return Path(override)
    return (
        Path(__file__).resolve().parents[2]
        / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    )


def _dashboard_plugin_api(kbd_mod):
    """Load ``plugin_api.py`` fresh, bound to the LIVE dispatch module.

    Re-executed per call: a cached copy can end up holding a stale ``kbd``,
    so a monkeypatched ``dispatch_once`` would not be the one the route calls.
    """
    global _PLUGIN_SEQ
    _PLUGIN_SEQ += 1
    plugin_file = _plugin_file()
    mod_name = f"hermes_dashboard_plugin_kanban_p2h_{_PLUGIN_SEQ}"
    spec = importlib.util.spec_from_file_location(mod_name, plugin_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    assert mod.kbd is kbd_mod, "plugin_api must bind the live dispatch module"
    return mod


def _live_kbd():
    return importlib.import_module("hermes_cli.kanban_db_dispatch")


# ---------------------------------------------------------------------------
# 1. The dashboard refuses a nudge when the cap read cannot be trusted
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "max_in_progress: many",  # a word
        "max_in_progress_per_profile: -1",  # below the floor
        "max_spawn: '1.9'",  # not an integer
    ],
)
def test_dashboard_refuses_the_nudge_when_the_cap_read_is_untrusted(
    cap_home, monkeypatch, bad,
):
    """A junk cap must refuse the nudge — never dispatch "as if uncapped".

    The refusal has to happen BEFORE the board connection is opened and
    BEFORE ``dispatch_once`` runs, so a nudge on an untrustworthy config
    dispatches nothing at all.
    """
    kbd_mod = _live_kbd()
    api = _dashboard_plugin_api(kbd_mod)
    _write_cfg(cap_home / "config.yaml", "kanban:\n  " + bad + "\n")

    calls = []

    def fake_dispatch_once(conn, **kwargs):
        calls.append(kwargs)
        return kb.DispatchResult()

    monkeypatch.setattr(kbd_mod, "dispatch_once", fake_dispatch_once)

    def _no_board_conn(*a, **k):
        raise AssertionError("an untrusted cap read must not open a board connection")

    monkeypatch.setattr(api, "_board_conn", _no_board_conn)

    with pytest.raises(HTTPException) as excinfo:
        api.dispatch(dry_run=True, max_n=8, board=None)

    assert excinfo.value.status_code == 503, excinfo.value
    assert calls == [], "an untrusted cap read must not dispatch"


def test_dashboard_refuses_when_the_config_is_empty_mid_save(cap_home, monkeypatch):
    """An existing but EMPTY config is a truncated write, not "no config"."""
    kbd_mod = _live_kbd()
    api = _dashboard_plugin_api(kbd_mod)
    _write_cfg(cap_home / "config.yaml", "")

    calls = []
    monkeypatch.setattr(
        kbd_mod, "dispatch_once",
        lambda conn, **kwargs: calls.append(kwargs) or kb.DispatchResult(),
    )
    monkeypatch.setattr(
        api, "_board_conn",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("an untrusted cap read must not open a board connection")),
    )

    with pytest.raises(HTTPException) as excinfo:
        api.dispatch(dry_run=True, max_n=8, board=None)

    assert excinfo.value.status_code == 503, excinfo.value
    assert calls == []


def test_dashboard_dispatches_the_configured_caps_when_the_read_is_trusted(
    cap_home, monkeypatch,
):
    """The happy path: the config's own caps reach ``dispatch_once``."""
    kbd_mod = _live_kbd()
    api = _dashboard_plugin_api(kbd_mod)
    _write_cfg(
        cap_home / "config.yaml",
        "kanban:\n  max_in_progress: 6\n  max_in_progress_per_profile: 1\n",
    )

    captured: dict = {}

    def fake_dispatch_once(conn, **kwargs):
        captured.update(kwargs)
        return kb.DispatchResult()

    monkeypatch.setattr(kbd_mod, "dispatch_once", fake_dispatch_once)
    api.dispatch(dry_run=True, max_n=8, board=None)

    # The same caps the shared reader resolves for this config — the endpoint
    # must not apply a second, different rule.
    expected_host, expected_seat = kbd_mod.configured_dispatch_caps()
    assert captured["max_in_progress"] == expected_host
    assert captured["max_in_progress_per_profile"] == expected_seat
    assert captured["max_spawn"] == 8, "max_spawn still comes from the nudge"


def test_dashboard_accepts_an_absent_config_as_unset(cap_home, monkeypatch):
    """A fresh install has no ``config.yaml``: that is "unset", not "untrusted".

    Unset is a legitimate state and must keep dispatching — only a read that
    CANNOT be trusted refuses.
    """
    kbd_mod = _live_kbd()
    api = _dashboard_plugin_api(kbd_mod)
    assert not (cap_home / "config.yaml").exists()

    captured: dict = {}

    def fake_dispatch_once(conn, **kwargs):
        captured.update(kwargs)
        return kb.DispatchResult()

    monkeypatch.setattr(kbd_mod, "dispatch_once", fake_dispatch_once)
    api.dispatch(dry_run=True, max_n=8, board=None)

    assert "max_in_progress" in captured
    # An absent per-profile cap is "no per-profile cap" — the same value the
    # shared reader gives for a config that does not set one.
    assert captured["max_in_progress_per_profile"] == kbd_mod.configured_dispatch_caps()[1]


def test_dashboard_returns_http_503_over_the_router(cap_home, monkeypatch):
    """The refusal is an HTTP 503 to the client, not an internal exception.

    This drives the real FastAPI router, so the status code a browser or a
    ``curl`` sees is the one asserted here.
    """
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    kbd_mod = _live_kbd()
    api = _dashboard_plugin_api(kbd_mod)
    _write_cfg(cap_home / "config.yaml", "kanban:\n  max_in_progress: many\n")

    calls = []
    monkeypatch.setattr(
        kbd_mod, "dispatch_once",
        lambda conn, **kwargs: calls.append(kwargs) or kb.DispatchResult(),
    )

    app = FastAPI()
    app.include_router(api.router)
    client = TestClient(app, raise_server_exceptions=False)

    resp = client.post("/dispatch?dry_run=true&max_n=8")

    assert resp.status_code == 503, resp.status_code
    assert "cap" in resp.text.lower(), resp.text
    assert calls == [], "a 503 must mean nothing was dispatched"


# ---------------------------------------------------------------------------
# 2. run_daemon applies and forwards the per-profile cap
# ---------------------------------------------------------------------------


def _run_daemon_once(kbd_mod, monkeypatch, interval=0.01):
    """Run one daemon tick and return the kwargs ``dispatch_once`` received."""
    captured: dict = {}
    stop = threading.Event()

    def fake_dispatch_once(conn, **kwargs):
        captured.update(kwargs)
        return kb.DispatchResult()

    monkeypatch.setattr(kbd_mod, "dispatch_once", fake_dispatch_once)
    kbd_mod.run_daemon(interval=interval, stop_event=stop, on_tick=lambda res: stop.set())
    return captured


def test_run_daemon_forwards_the_per_profile_cap(cap_home, monkeypatch):
    """``max_in_progress_per_profile`` must not be dead config on this path.

    It used to be: the daemon tick forwarded only the host cap, so a single
    profile could hold every seat the host budget allowed.
    """
    kbd_mod = _live_kbd()
    _write_cfg(
        cap_home / "config.yaml",
        "kanban:\n  max_in_progress: 6\n  max_in_progress_per_profile: 1\n",
    )

    captured = _run_daemon_once(kbd_mod, monkeypatch)

    assert "max_in_progress_per_profile" in captured, (
        "the daemon must forward the per-profile cap to dispatch_once"
    )
    expected_host, expected_seat = kbd_mod.configured_dispatch_caps()
    assert captured["max_in_progress_per_profile"] == expected_seat
    assert captured["max_in_progress"] == expected_host


def test_run_daemon_uses_the_same_caps_as_the_shared_reader(cap_home, monkeypatch):
    """The reader question, answered as a relation rather than a number.

    The daemon used to resolve its cap through ``resolve_max_in_progress(
    configured_max_in_progress())`` while the CLI and the dashboard used
    ``configured_dispatch_caps()``. Both now resolve through the ONE shared
    reader, so the same config yields the same caps on every entry point.
    """
    kbd_mod = _live_kbd()
    _write_cfg(
        cap_home / "config.yaml",
        "kanban:\n  max_in_progress: 6\n  max_in_progress_per_profile: 1\n",
    )

    captured = _run_daemon_once(kbd_mod, monkeypatch)
    expected_host, expected_seat = kbd_mod.configured_dispatch_caps()

    assert captured["max_in_progress"] == expected_host
    assert captured["max_in_progress_per_profile"] == expected_seat


def test_run_daemon_keeps_the_last_trusted_caps_when_the_read_goes_bad(
    cap_home, monkeypatch,
):
    """A bad read later on must not lift the caps the daemon already had.

    This is the gateway's rule (``refresh_caps`` keeps the current caps): a
    dispatch path must not turn a config typo into "uncapped" mid-run.
    """
    kbd_mod = _live_kbd()
    cfg_path = cap_home / "config.yaml"
    _write_cfg(cfg_path, "kanban:\n  max_in_progress: 6\n  max_in_progress_per_profile: 1\n")

    calls: list[dict] = []
    stop = threading.Event()

    def fake_dispatch_once(conn, **kwargs):
        calls.append(dict(kwargs))
        if len(calls) == 1:
            # The operator breaks the config after the first tick.
            _write_cfg(cfg_path, "kanban:\n  max_in_progress: many\n")
        return kb.DispatchResult()

    def on_tick(res):
        if len(calls) >= 2:
            stop.set()

    monkeypatch.setattr(kbd_mod, "dispatch_once", fake_dispatch_once)
    kbd_mod.run_daemon(interval=0.01, stop_event=stop, on_tick=on_tick)

    assert len(calls) >= 2, calls
    # Every tick after the bad read keeps the last TRUSTED caps.
    assert calls[1]["max_in_progress"] == calls[0]["max_in_progress"]
    assert calls[1]["max_in_progress_per_profile"] == calls[0]["max_in_progress_per_profile"]


def test_run_daemon_refuses_to_dispatch_before_the_first_trusted_read(
    cap_home, monkeypatch,
):
    """With no trusted cap ever read, the daemon dispatches NOTHING.

    There is no last-good cap to keep, so the only fail-closed answer is to
    not dispatch — dispatching with "no cap" would mean unlimited.
    """
    kbd_mod = _live_kbd()
    _write_cfg(cap_home / "config.yaml", "kanban:\n  max_in_progress: many\n")

    calls: list[dict] = []
    monkeypatch.setattr(
        kbd_mod, "dispatch_once",
        lambda conn, **kwargs: calls.append(kwargs) or kb.DispatchResult(),
    )

    stop = threading.Event()
    worker = threading.Thread(
        target=kbd_mod.run_daemon,
        kwargs={"interval": 0.01, "stop_event": stop},
        daemon=True,
    )
    worker.start()
    time.sleep(0.2)
    stop.set()
    worker.join(timeout=5)

    assert calls == [], "an untrusted config must not let the daemon dispatch uncapped"
