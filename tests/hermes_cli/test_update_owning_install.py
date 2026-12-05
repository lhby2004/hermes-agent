"""``hermes update`` from a PM environment's workspace goes to the checkout that owns it (#122627).

``owning_install_root`` is the decision; ``retarget_to_owning_install`` is the executing half.
The suite normally pins that seam to "not redirected" — an in-tree venv running a tempdir
checkout would otherwise re-exec a real updater — so the tests that drive it opt back in with
``real_owner_retarget``. They fake the layout rather than relying on the host's, which is also
what lets them run on CI, where ``sys.prefix == sys.base_prefix`` and no install owns anything.
"""
import sys
from pathlib import Path

import pytest

from hermes_cli.update_owning_install import owning_install_root
from pm.environments import install_key


def test_pm_generation_venv_is_owned_by_the_checkout_its_install_key_names(tmp_path, monkeypatch):
    checkout = tmp_path / "hermes-agent"
    (checkout / "hermes_cli").mkdir(parents=True)
    (checkout / "hermes_cli" / "main.py").write_text("", encoding="utf-8")
    state = tmp_path / "installs" / install_key(checkout)
    generation = state / "environments" / "0123abcd"
    (generation / "venv").mkdir(parents=True)
    workspace = generation / "workspace"
    (workspace / "hermes_cli").mkdir(parents=True)
    (workspace / "hermes_cli" / "main.py").write_text("", encoding="utf-8")
    (state / "inputs").mkdir()
    record = state / "inputs" / ".project-root"
    record.write_text(str(checkout), encoding="utf-8")
    monkeypatch.setattr(sys, "prefix", str(generation / "venv"))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "python"))
    monkeypatch.delenv("PYTHONPATH", raising=False)

    assert owning_install_root(workspace) == checkout.resolve()

    record.write_text(str(tmp_path / "elsewhere"), encoding="utf-8")  # not the path the key hashes
    assert owning_install_root(workspace) is None


class _Recorder:
    """Stands in for the ``subprocess`` module inside ``update_owning_install`` only.

    Replacing the module's own reference (not ``subprocess.call`` itself) keeps every other
    subprocess in the test session untouched while still letting the real seam run.
    """

    def __init__(self, calls):
        self.calls = calls

    def call(self, argv, cwd=None, env=None):
        self.calls.append({"argv": argv, "cwd": cwd, "env": env})
        return 2

    def __getattr__(self, name):  # pragma: no cover - nothing else is reached today
        raise AssertionError(f"unexpected subprocess.{name} from the retarget seam")


def _in_tree_venv(tmp_path, monkeypatch):
    """A checkout at ``tmp_path/hermes-agent`` whose own ``venv`` is the running interpreter."""
    checkout = tmp_path / "hermes-agent"
    (checkout / "hermes_cli").mkdir(parents=True)
    (checkout / "hermes_cli" / "main.py").write_text("", encoding="utf-8")
    venv = checkout / "venv"
    venv.mkdir()
    monkeypatch.setattr(sys, "prefix", str(venv))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "python"))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    return checkout


@pytest.mark.real_owner_retarget
def test_retarget_reexecs_the_owner_with_its_own_updater_and_exits_with_its_code(tmp_path, monkeypatch):
    """The owner's updater runs with the owner's code and cwd, and the child's code becomes ours."""
    from hermes_cli import update_owning_install

    assert update_owning_install.retarget_to_owning_install.__module__ == "hermes_cli.update_owning_install", (
        "the autouse stub is still installed: real_owner_retarget did not reach the seam"
    )

    checkout = _in_tree_venv(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(update_owning_install, "subprocess", _Recorder(calls))
    monkeypatch.setattr(sys, "argv", ["hermes", "update", "--yes"])

    with pytest.raises(SystemExit) as exited:
        update_owning_install.retarget_to_owning_install(tmp_path / "some-dev-tree")

    assert exited.value.code == 2
    assert len(calls) == 1
    call = calls[0]
    assert call["argv"] == [sys.executable, "-m", "hermes_cli.main", "update", "--yes"]
    assert Path(call["cwd"]) == checkout.resolve()
    # The child must resolve the OWNER's hermes_cli, not the dev tree's.
    assert call["env"]["PYTHONPATH"] == str(checkout)


@pytest.mark.real_owner_retarget
def test_retarget_returns_without_execing_when_nothing_owns_the_venv(tmp_path, monkeypatch):
    """A venv outside any checkout is not redirected: the command runs in-process."""
    from hermes_cli import update_owning_install

    outside = tmp_path / "python"
    outside.mkdir()
    monkeypatch.setattr(sys, "prefix", str(outside))
    monkeypatch.setattr(sys, "base_prefix", str(outside))
    calls = []
    monkeypatch.setattr(update_owning_install, "subprocess", _Recorder(calls))

    assert update_owning_install.retarget_to_owning_install(tmp_path / "checkout") is None
    assert calls == []


@pytest.mark.real_owner_retarget
def test_retarget_leaves_alone_a_wrapper_that_named_the_checkout_on_pythonpath(tmp_path, monkeypatch):
    """``PYTHONPATH=<project_root>`` is a deliberate choice of tree, not a redirected install."""
    from hermes_cli import update_owning_install

    checkout = _in_tree_venv(tmp_path, monkeypatch)
    dev_tree = tmp_path / "dev-tree"
    dev_tree.mkdir()
    monkeypatch.setenv("PYTHONPATH", str(dev_tree))
    calls = []
    monkeypatch.setattr(update_owning_install, "subprocess", _Recorder(calls))

    assert update_owning_install.retarget_to_owning_install(dev_tree) is None
    assert calls == []
    # The owner exists; it is the deliberate PYTHONPATH entry that suppresses the redirect.
    assert owning_install_root(dev_tree) is None
    assert owning_install_root(tmp_path / "another-tree") == checkout.resolve()
