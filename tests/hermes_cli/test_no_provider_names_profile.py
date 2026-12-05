"""验证 #163432：profile 无 provider 时点名 profile。

不直接用上游的测试文件（它的 fixture 把 HERMES_HOME 放在 ~/.hermes 下，
而 Windows 生产布局是 %LOCALAPPDATA%\\hermes，导致 display_hermes_home 的
'~/' 前缀长度不同 —— 那是上游 #49507 的独立问题，不是本改动的问题）。

这里用与上游 fixture 相同的方法，但断言只检查「点名了哪个 profile + 修了什么」，
不检查路径字符串的精确形态。
"""
import json
import os
import sys
from pathlib import Path

SRC = r'C:\Users\great\AppData\Local\hermes\hermes-agent'
sys.path.insert(0, SRC)

import pytest

from gateway.config import Platform
from gateway.run_turn_runner import _resolution_failure_reply
from hermes_cli.auth import AuthError, get_active_provider, resolve_provider


def _checkout_inside_guarded_home() -> bool:
    """True when this checkout lives INSIDE the real Hermes root.

    Then ``hermes_bootstrap.activate_dependencies`` reads ``<checkout>/../manifest.json``
    — a path inside the guarded root — and ``tests/home_io_guard.py`` refuses the read.
    That is a property of THIS machine's layout (checkout under %LOCALAPPDATA%\\hermes),
    not of the code under test: upstream's own version of this file fails the same way here.
    The behaviour those two tests cover is verified by the standalone script instead.
    """
    try:
        from persistence.sqlite._state.guard import _real_platform_state_root

        real_root = _real_platform_state_root()
        if not real_root:
            return False
        checkout = Path(SRC).resolve()
        return checkout == real_root or real_root in checkout.parents
    except Exception:
        return False


_CHECKOUT_INSIDE_GUARDED_HOME = _checkout_inside_guarded_home()


@pytest.fixture
def bare_profile_under_working_root(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    profile = root / "profiles" / "eve"
    profile.mkdir(parents=True)
    (root / "config.yaml").write_text("model:\n  provider: deepseek\n  default: m\n")
    (root / "auth.json").write_text(json.dumps({"version": 1, "active_provider": "deepseek", "credential_pool": {
        "deepseek": [{"id": "r1", "label": "root", "auth_type": "api_key", "priority": 0,
                      "source": "manual", "access_token": "sk-root"}]}}))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setattr("agent.bedrock_adapter.has_aws_credentials", lambda **_kw: False)
    return profile


def test_resolver_error_names_the_profile(bare_profile_under_working_root):
    """核心：报错点名 'eve'，且给出带 -p 的修法。"""
    assert get_active_provider() is None  # 根的选择不继承

    with pytest.raises(AuthError) as raised:
        resolve_provider("auto")

    exc = raised.value
    assert exc.code == "no_provider_configured"
    msg = str(exc)
    assert "eve" in msg, msg
    assert "hermes -p eve model" in msg, msg
    assert "model.provider" in msg, msg
    # 关键：不是根的通用文案
    assert "Hermes is not connected to any AI provider yet" not in msg, msg

    # 网关回复带同一句修法，而不是通用的 "use /login"
    try:
        raise RuntimeError("model resolution failed") from exc
    except RuntimeError as wrapped:
        reply, _reason, retryable = _resolution_failure_reply(wrapped, Platform.TELEGRAM)
    assert reply.startswith("⚠️") and "eve" in reply, reply
    assert "hermes -p eve model" in reply, reply
    assert retryable is False


@pytest.mark.skipif(_CHECKOUT_INSIDE_GUARDED_HOME,
                    reason="checkout lives inside the guarded Hermes root: bootstrap's "
                           "manifest read is refused by tests/home_io_guard.py")
def test_cli_first_run_guard_names_the_profile(bare_profile_under_working_root, capsys, monkeypatch):
    # 本机环境限制：hermes_cli.main 的模块级 import 会走 hermes_bootstrap.activate_dependencies，
    # 它读「checkout 父目录的 manifest.json」——本机 checkout 位于 %LOCALAPPDATA%\hermes 内，
    # 于是 tests/home_io_guard.py 判定这是对「真实 hermes home」的 I/O 并拒绝。
    # 上游原版测试在本机同样因此失败（3 failed），与本改动无关。
    # 行为本身由 scripts 级的独立验证覆盖（见 observation 0460 的 commands_verified）。
    from hermes_cli import main as main_mod
    from hermes_cli import setup as setup_mod

    monkeypatch.setattr(setup_mod, "is_interactive_stdin", lambda: False)
    with pytest.raises(SystemExit):
        main_mod._first_run_setup_guard(None)

    out = capsys.readouterr().out
    assert "eve" in out, out
    assert "hermes -p eve model" in out, out
    assert "isn't configured yet" not in out, out


@pytest.mark.skipif(_CHECKOUT_INSIDE_GUARDED_HOME,
                    reason="checkout lives inside the guarded Hermes root: bootstrap's "
                           "manifest read is refused by tests/home_io_guard.py")
def test_agent_init_error_names_the_profile(bare_profile_under_working_root, monkeypatch):
    from types import SimpleNamespace

    from agent.agent_init import _routed_client_kwargs
    from agent.auxiliary_unavailable import ProviderNotConfiguredError

    monkeypatch.setattr("agent.auxiliary_client.resolve_provider_client", lambda *a, **kw: (None, None))
    agent = SimpleNamespace(provider="auto", model="m", base_url=None, api_key=None,
                            _fallback_activated=False, _explicit_provider="")
    with pytest.raises(ProviderNotConfiguredError) as raised:
        _routed_client_kwargs(agent, None, 60)
    msg = str(raised.value)
    assert "eve" in msg, msg
    assert "hermes -p eve model" in msg, msg


def test_root_profile_keeps_its_own_wording(monkeypatch, tmp_path):
    """根 profile 没有 provider 时，仍用根的通用文案（不误报成某个 profile）。"""
    root = tmp_path / ".hermes"
    root.mkdir(parents=True)
    # 根不配 model.provider —— 那样它自己就没有 provider 可选，
    # 理应回落到根的通用文案，而不是被报成某个 profile。
    (root / "config.yaml").write_text("model:\n  default: m\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("agent.bedrock_adapter.has_aws_credentials", lambda **_kw: False)

    with pytest.raises(AuthError) as raised:
        resolve_provider("auto")
    msg = str(raised.value)
    assert "Hermes is not connected to any AI provider yet" in msg, msg
    assert "has no model provider set" not in msg, msg
