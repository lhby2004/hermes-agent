"""The suite-wide seam stubs are still installed by default, and the ``real_*`` markers lift them.

``tests/conftest.py`` pins two environment-shaped seams for every test: PM's store root and
``hermes update``'s owning-install retarget. Both are properties of the machine the suite runs
on, not of the code under test — but a stub that nothing can lift is a stub that hides its
subject forever, so each one carries an opt-out marker. These four tests are the guard on both
halves: default stubbed, marked real.
"""
import pytest


def test_pm_store_root_is_stubbed_for_every_test_by_default():
    from pm import paths

    assert paths.store_root.__name__ == "<lambda>", (
        "the suite stub for pm.paths.store_root is gone: real store resolution (which reads the "
        "real home) now runs in every test"
    )


@pytest.mark.real_pm_store_root
def test_real_pm_store_root_marker_lifts_the_stub():
    from pm import paths

    assert paths.store_root.__module__ == "pm.paths", (
        "real_pm_store_root did not reach the seam: the real resolution is still stubbed out"
    )


def test_owner_retarget_is_stubbed_for_every_test_by_default():
    from hermes_cli import update_owning_install

    assert update_owning_install.retarget_to_owning_install.__name__ == "<lambda>", (
        "the suite stub for the owning-install retarget is gone: an in-tree venv running a "
        "tempdir checkout would re-exec the real updater from inside the suite"
    )


@pytest.mark.real_owner_retarget
def test_real_owner_retarget_marker_lifts_the_stub():
    from hermes_cli import update_owning_install

    assert (
        update_owning_install.retarget_to_owning_install.__module__ == "hermes_cli.update_owning_install"
    ), "real_owner_retarget did not reach the seam: the real retarget is still stubbed out"
