"""A remote MCP server definition edited in config.yaml while the process runs must take effect on
the next transport rebuild (#113907): ``run()`` used to keep its start-time dict forever, so a URL
change (catalog migration, dashboard re-auth to a new endpoint) left the loop probing the old URL
and its stale-URL OAuth provider evicted the fresh one built for the new URL."""

import asyncio

import pytest


@pytest.mark.no_isolate
def test_reconnect_adopts_changed_url_from_config_yaml(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import config as mcp_tool_config
    from tools.mcp.client import MCPServerTask

    old = {"url": "https://mcp.example.test/sse", "auth": "oauth", "oauth": {"client_id": "a"}}
    new = {"url": "https://mcp.example.test/mcp", "auth": "oauth", "oauth": {"client_id": "a"}}
    disk = {"srv": dict(old)}
    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", lambda: {k: dict(v) for k, v in disk.items()})
    seen: list = []

    class _Task(MCPServerTask):
        async def _prepare_run(self, config):
            self._config = config
            self._auth_type = config["auth"]
            return True

        async def _run_http(self, config):
            seen.append((config["url"], self._config["url"], self._auth_type))
            self._ready.set()
            self.session = object()
            self._session_proven = True
            if len(seen) == 1:
                disk["srv"] = dict(new)  # the dashboard saved the migrated definition mid-run
                return "reconnect"
            self._shutdown_event.set()
            return "shutdown"

    async def _scenario():
        task = _Task("srv")
        await asyncio.wait_for(task.run(dict(old)), timeout=5)

    asyncio.run(_scenario())
    assert seen == [(old["url"], old["url"], "oauth"), (new["url"], new["url"], "oauth")]


@pytest.mark.no_isolate
def test_unchanged_or_missing_definition_keeps_the_running_config(monkeypatch, tmp_path):
    """No rebuild churn when config.yaml agrees with the running dict (or no longer lists the
    server): the start-time config stays bound byte-for-byte."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import config as mcp_tool_config
    from tools.mcp.client import MCPServerTask

    cfg = {"url": "https://mcp.example.test/mcp", "headers": {"X": "1"}, "connect_timeout": 5}
    task = MCPServerTask("srv")
    task._config = cfg
    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", lambda: {"srv": dict(cfg, connect_timeout=9)})
    assert task._refresh_remote_config(cfg) is cfg  # non-endpoint keys do not trigger a rebind
    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", dict)
    assert task._refresh_remote_config(cfg) is cfg


@pytest.mark.no_isolate
def test_plugin_remote_server_keeps_its_rendered_header_across_a_rebuild(monkeypatch, tmp_path):
    """A plugin-provided remote server's ``${VAR}`` header is rendered by the config load like a
    native one, so a rebuild sees an unchanged definition instead of adopting the raw placeholder."""
    from types import SimpleNamespace
    from unittest.mock import patch

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("PKG_API_KEY", "k-123")
    from tools.mcp import config as mcp_tool_config
    from tools.mcp.client import MCPServerTask

    portable = {"srv": {"url": "https://mcp.example.test/mcp", "headers": {"apikey": "${PKG_API_KEY}"},
                        "strict_redirect_headers": True}}
    manager = SimpleNamespace(get_portable_mcp_servers=lambda: {k: dict(v) for k, v in portable.items()})
    with patch("hermes_cli.config.load_config", return_value={}), \
            patch("hermes_cli.plugins.discover_plugins"), \
            patch("hermes_cli.plugins.get_plugin_manager", return_value=manager):
        running = mcp_tool_config._interpolate_env_vars(dict(portable["srv"]))
        task = MCPServerTask("srv")
        task._config = running
        assert task._refresh_remote_config(running) is running
        assert mcp_tool_config._load_mcp_config()["srv"]["headers"]["apikey"] == "k-123"


@pytest.mark.no_isolate
def test_unscoped_multiplex_load_keeps_plugin_servers_after_a_templated_one(monkeypatch, tmp_path):
    """With multiplex on and no secret scope bound, a plugin server whose header needs a secret does
    not end the merge: it stays listed with its raw template (connect renders it under the owner's
    scope and refuses an unresolved one) and the plugin servers declared after it still load."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from agent.secret_scope import set_multiplex_active

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import config as mcp_tool_config

    portable = {"srv": {"url": "https://mcp.example.test/mcp", "headers": {"apikey": "${VENDOR_KEY}"}},
                "plain": {"url": "https://plain.example.test/mcp"}}
    manager = SimpleNamespace(get_portable_mcp_servers=lambda: {k: dict(v) for k, v in portable.items()})
    set_multiplex_active(True)
    try:
        with patch("hermes_cli.config.load_config", return_value={}), \
                patch("hermes_cli.plugins.discover_plugins"), \
                patch("hermes_cli.plugins.get_plugin_manager", return_value=manager):
            loaded = mcp_tool_config._load_mcp_config()
    finally:
        set_multiplex_active(False)
    assert list(loaded) == ["srv", "plain"]
    with pytest.raises(ValueError, match="VENDOR_KEY"):
        mcp_tool_config._require_rendered_remote("srv", loaded["srv"])


@pytest.mark.no_isolate
def test_stdio_reconnect_adopts_changed_args_from_config_yaml(monkeypatch, tmp_path):
    """A stdio MCP server whose ``args`` were edited in config.yaml must respawn with the NEW argv.

    The remote path had this since #113907; the stdio path did not: ``_refresh_remote_config``
    returned the start-time dict unchanged for any non-HTTP server, so a stdio server whose
    ``args`` changed (a new ``--policy-config``, a new ``--persona``) respawned with the OLD
    argv forever — and the only way to get the new one was to restart the whole gateway.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import config as mcp_tool_config
    from tools.mcp.client import MCPServerTask

    old = {"command": "srv.exe", "args": ["stdio", "--persona", "business-user"]}
    new = {"command": "srv.exe", "args": ["stdio", "--persona", "business-user", "--policy-config", "p.json"]}
    disk = {"srv": dict(old)}
    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", lambda: {k: dict(v) for k, v in disk.items()})
    seen: list = []

    class _Task(MCPServerTask):
        async def _prepare_run(self, config):
            self._config = config
            return True

        async def _run_stdio(self, config):
            seen.append(list(config.get("args") or []))
            self._ready.set()
            self.session = object()
            self._session_proven = True
            if len(seen) == 1:
                disk["srv"] = dict(new)  # the user edited args while the server ran
                return "reconnect"
            self._shutdown_event.set()
            return "shutdown"

    async def _scenario():
        task = _Task("srv")
        await asyncio.wait_for(task.run(dict(old)), timeout=5)

    asyncio.run(_scenario())
    assert seen == [old["args"], new["args"]]


@pytest.mark.no_isolate
def test_stdio_reconnect_keeps_the_running_config_when_args_are_unchanged(monkeypatch, tmp_path):
    """No rebuild churn for a stdio server whose definition did not change: the start-time config
    stays bound, so a reconnect does not respawn the child for nothing."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import config as mcp_tool_config
    from tools.mcp.client import MCPServerTask

    cfg = {"command": "srv.exe", "args": ["stdio"], "connect_timeout": 5}
    task = MCPServerTask("srv")
    task._config = cfg
    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", lambda: {"srv": dict(cfg, connect_timeout=9)})
    assert task._refresh_remote_config(cfg) is cfg  # a non-child key does not trigger a rebind
    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", dict)
    assert task._refresh_remote_config(cfg) is cfg


@pytest.mark.no_isolate
def test_stdio_reconnect_does_not_rebuild_on_every_pass_for_an_interpolated_arg(monkeypatch, tmp_path):
    """A ``${VAR}`` in a stdio server's args must not read as a change on every reconnect.

    The running config holds the INTERPOLATED value; the freshly loaded one is raw. Comparing raw
    to interpolated would report a difference every pass and respawn the child forever, so the
    fresh copy is interpolated before the comparison.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("MCP_ARG_TOKEN", "t-123")
    from tools.mcp import config as mcp_tool_config
    from tools.mcp.client import MCPServerTask

    raw = {"command": "srv.exe", "args": ["stdio", "--token", "${MCP_ARG_TOKEN}"]}
    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", lambda: {"srv": dict(raw)})
    running = mcp_tool_config._interpolate_env_vars(dict(raw))
    assert running["args"] == ["stdio", "--token", "t-123"]
    task = MCPServerTask("srv")
    task._config = running
    assert task._refresh_remote_config(running) is running
