"""Test isolation that has to hold for every test, not per call site.

**No test may write outside `tmp_path`.** That is not a style preference: `new_run` creates a
per-execution artifacts directory as a side effect, so a test that calls it and does not override
that root leaves a real directory behind.

`config.AA_ARTIFACTS_DIR` defaults to one absolute directory shared with real runs, so without
this fixture the suite would interleave test output with actual runs' deliverables.

The redirection is here rather than at the call sites because of *how* those call sites are
written. Many of them build settings from an explicit dict - `Settings.from_env({"AA_RUNS_DIR":
str(tmp_path), ...})` - which never consults `os.environ`, so an autouse fixture that set the
environment variable would miss every one of them. What they all do reach is the module-level
default they fall through to, so that is what gets redirected.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from autonomous_agent import config


@pytest.fixture(autouse=True)
def _artifacts_dir_outside_the_checkout(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Point the artifacts-directory default at a temporary path, for every test.

    `config.AA_ARTIFACTS_DIR` is read at call time in both places that consume it - the
    `Settings.artifacts_dir` field's `default_factory` and the fallback in `from_env` - so
    patching the module attribute covers a test that passes an explicit env dict just as well as
    one that does not.

    Session-scoped `tmp_path_factory` rather than `tmp_path`: this is about keeping output out of
    the source tree, not about isolating tests from each other, and `new_run` already refuses to
    reuse a directory (a same-minute collision takes `-2`), so sharing one root cannot make two
    tests collide silently.

    A test that wants to assert *where* artifacts land should still pass `AA_ARTIFACTS_DIR`
    explicitly - that beats this default, which is the precedence every other setting follows.
    """
    if request.node.get_closest_marker("real_artifacts_default"):
        # A test whose subject *is* the default cannot have the default moved under it. Opting
        # out by marker rather than by fixture ordering keeps it visible at the test.
        return
    root = tmp_path_factory.mktemp("artifacts-default")
    monkeypatch.setattr(config, "AA_ARTIFACTS_DIR", str(root))
    # Belt and braces for anything that reads the environment instead of the default: the two
    # sources are checked in this order, so setting both leaves no path back to the checkout.
    # The name is spelled as a literal because the constant patched above *is* the variable's
    # name, so `config.AA_ARTIFACTS_DIR` now holds the path and not the name to set.
    monkeypatch.setenv("AA_ARTIFACTS_DIR", str(root))


@pytest.fixture(autouse=True)
def _fail_on_artifacts_in_the_checkout() -> object:
    """Fail loudly if a test writes an execution directory into the source tree anyway.

    The fixture above closes the two known paths; this catches any other - a new setting, a
    hardcoded path, a config file in the working directory. A guard that only removed the debris
    would let a leak pass silently, so it asserts instead of cleaning.
    """
    checkout_artifacts = Path(__file__).resolve().parent.parent / "artifacts"
    before = set(checkout_artifacts.iterdir()) if checkout_artifacts.is_dir() else set()
    yield
    after = set(checkout_artifacts.iterdir()) if checkout_artifacts.is_dir() else set()
    leaked = sorted(str(p.name) for p in after - before)
    assert not leaked, (
        f"this test wrote {leaked} into the checkout's artifacts/ directory. Pass "
        f"AA_ARTIFACTS_DIR (or accept the autouse default) so run output lands in tmp_path."
    )


@pytest.fixture(autouse=True)
def _restore_cwd() -> Iterator[None]:
    """Every test ends where pytest started.

    `extensions.agentcore.agent_server.link_workspace` changes the process's working directory
    in-process (it enters `/workspace` after re-pointing it), and a test's
    `tmp_path` is gone by the time a later test runs - a cwd left there would make that test's
    relative paths and `os.getcwd()` fail for a reason that has nothing to do with it.
    """
    saved = os.getcwd()
    yield
    os.chdir(saved)
