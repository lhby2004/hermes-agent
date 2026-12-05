"""Verify the --force fix reaches the gateway pause request, end to end (pytest carrier).

The `hermes` launcher re-execs scripts with its own interpreter, so a plain script loses
`ruamel`. A pytest file runs inside the interpreter that started it.
"""
import inspect
import sys

REPO = r"C:/Users/great/AppData/Local/hermes/hermes-agent"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from hermes_cli import main as hermes_main
from hermes_cli import update_cmd, update_cmd_windows as w


def test_force_reaches_the_windows_pause_entry():
    calls = []

    class Opts:
        force = True
        no_gateway_restart = False

    # update_cmd reaches the Windows pause through _m(), which is hermes_cli.main — that is
    # the module whose helper the historical test surface patches.
    orig = hermes_main._pause_windows_gateways_for_update

    def spy(*, force=False):
        calls.append(("windows_pause", force))
        return {"resume_needed": False}

    hermes_main._pause_windows_gateways_for_update = spy
    try:
        update_cmd._pause_gateways_for_update(Opts())
    finally:
        hermes_main._pause_windows_gateways_for_update = orig

    assert calls, "the Windows pause entry was never called"
    assert calls[0][1] is True, f"force did not reach the Windows pause entry: {calls}"


def test_no_force_calls_without_the_kwarg():
    """force=False must stay a ZERO-argument call: existing tests patch this with
    ``lambda: None``, and an unconditional keyword would raise TypeError in them."""
    calls = []

    class Opts:
        force = False
        no_gateway_restart = False

    orig = hermes_main._pause_windows_gateways_for_update

    def spy_noargs():
        calls.append("no-kwarg")
        return {"resume_needed": False}

    hermes_main._pause_windows_gateways_for_update = spy_noargs
    try:
        update_cmd._pause_gateways_for_update(Opts())
    finally:
        hermes_main._pause_windows_gateways_for_update = orig

    assert calls == ["no-kwarg"], f"expected a zero-argument call, got {calls}"


def test_drain_timeout_is_bounded_under_force():
    """Under --force the wait must not be the configured drain budget (5400s reads as 'hung')."""
    src = inspect.getsource(w._gateway_drain_timeout)
    assert "if force:" in src
    assert "return 30.0" in src

    # And the call site must pass the flag through.
    stop_src = inspect.getsource(w._stop_windows_gateways)
    assert "_gateway_drain_timeout(socket_acks, force=force)" in stop_src
