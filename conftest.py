"""Repository-root pytest hooks: the isolation every test of every suite needs.

An autouse fixture isolates the pricing cache and the rate registry: ``install_price_list_rates``
reads the operator's git-ignored price-list cache (present in the main checkout only) and installs
it for the rest of the process. Process-global state reached through module globals is isolated
once, at the outermost conftest, which pytest applies to every collected test whatever its
directory.

It also switches the launch's free-space refusal off for every test
(`AA_MIN_FREE_DISK_GB=0`): a stubbed harness run under `tmp_path` must not depend on the box's disk.

It also moves the day after which an arm CLI that does not answer for the
launch's flags is refused (`arm_container.ARM_CLI_FLAGS_NOT_JUDGED_UNTIL`) far ahead for every test:
a stubbed launch must not depend on the calendar.
It also puts the process environment back after every test: a test that
drives an orchestrator worker leaves the worker's process defaults in `os.environ`, and a later
test would read a corpus-cache path under another test's `tmp_path`.
It names an operator file that does
not exist in `AA_CONFIG`, **before either package is imported**: the wired modules bind their tables
from `project_config.merged()` at import and every reader given no environment mapping reads the
process environment, so with the operator's real `autonomous_agent.toml` in the working directory a
key written there (`[agents]`, `[guardrails]`, `[harness]`) would move what the suite
asserts. A test of an operator file writes its own and names it; the per-test restore below keeps
the session's value, which is part of its "before".
The project file holds no region and no artifacts directory - they are
must-haves of the operator's file - and the suite reads no operator file, so the session gives the
aliases its own values here, before the harness is imported (it renders a document from
the region at import): `us-east-1` and a directory under pytest's temporary root. A test of the
refusal puts the project file's empty values back. The missing operator file is named
as the default one too (`project_config.DEFAULT_OPERATOR_FILE`): a reader handed its own
environment mapping without `AA_CONFIG` looks for `autonomous_agent.toml` in the working
directory - the operator's real file in their checkout, which holds `artifacts_dir`, so such a
test would write its run directories into the operator's artifacts root.

No harness module is imported here: the fixtures import what they patch when they run, so a suite
that registers harness defaults in its own conftest does so before the harness reads them.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Protocol, cast

import pytest

#: Top-level packages the run must do without, comma-separated: an import of one fails, wherever a
#: copy of it sits on the import path. For running a suite as if a directory were not delivered.
BLOCKED_PACKAGES_ENV = "AA_TESTS_BLOCK_PACKAGES"
_blocked = tuple(name for name in os.environ.get(BLOCKED_PACKAGES_ENV, "").split(",") if name)
if _blocked:
    import importlib.abc
    import sys

    class _BlockedPackages(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
            if fullname.split(".")[0] in _blocked:
                raise ModuleNotFoundError(
                    f"{fullname} is blocked by {BLOCKED_PACKAGES_ENV}", name=fullname
                )

    sys.meta_path.insert(0, _BlockedPackages())

#: The operator file the suite reads through the process environment: none. Set here, above the
#: package imports, because import is when the wired modules read it (`AA_CONFIG`, the name
#: `autonomous_agent.project_config.CONFIG_PATH_ENV` holds - spelled out so nothing is imported first).
NO_OPERATOR_FILE = Path(__file__).resolve().parent / ".aa-tests-no-operator-file.toml"
os.environ["AA_CONFIG"] = str(NO_OPERATOR_FILE)
#: The operator's corpus registrations are not the suite's either: a directory
#: that does not exist, so an unknown `--corpus` never resolves from this machine's registry.
os.environ["AA_CORPUS_REGISTRY_DIR"] = str(
    Path(__file__).resolve().parent / ".aa-tests-no-corpus-registry"
)

from autonomous_agent import project_config as _project_config  # a stdlib-only leaf

_project_config.DEFAULT_OPERATOR_FILE = str(NO_OPERATOR_FILE)

#: The session's must-haves: what the operator's file gives a real run. Set on the aliases
#: the readers fall back to, above the imports that read them.
SESSION_AWS_REGION = "us-east-1"
SESSION_ARTIFACTS_DIR = Path(tempfile.gettempdir()) / "aa-tests-artifacts-default"

from autonomous_agent import arm_provider as _arm_provider

cast("dict[str, str]", _arm_provider.ARM_PROVIDER_ENV)["AWS_REGION"] = SESSION_AWS_REGION

from autonomous_agent import config as _config

_config.DEFAULT_AWS_REGION = SESSION_AWS_REGION
_config.AA_ARTIFACTS_DIR = str(SESSION_ARTIFACTS_DIR)

from autonomous_agent import ledger as trace_ledger
from extensions.agentcore import deploy_config as _deploy_config
from extensions.agentcore import local_tree

#: The deploy-only file the suite sees: none. A deploy
#: command refuses a leftover `extensions/agentcore/agentcore.toml`; that file is git-ignored and may
#: lie in an operator's checkout (a worktree never has it), so without this name a deploy test
#: would be green in every worktree and red there. The refusal reads the name at call time; the test of
#: the refusal names its own file.
NO_RETIRED_DEPLOY_FILE = Path(__file__).resolve().parent / ".aa-tests-no-agentcore-file.toml"
_deploy_config.RETIRED_PATH = NO_RETIRED_DEPLOY_FILE


HEADING = "recorded-run corpus — measured on this checkout, not asserted"


class _Reporter(Protocol):
    def write_sep(self, sep: str, title: str) -> None: ...

    def write_line(self, line: str) -> None: ...


def pytest_terminal_summary(terminalreporter: _Reporter) -> None:
    from tests.harness.recorded_runs import render_measurements

    lines = render_measurements()
    if not lines:
        return
    terminalreporter.write_sep("-", HEADING)
    for line in lines:
        terminalreporter.write_line(line)


@pytest.fixture(scope="session", autouse=True)
def _session_artifacts_directory(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """The session's artifacts root under pytest's temporary directory: the alias named
    above until the first test, this from then on - so a test of either suite that builds settings
    without naming a directory writes where pytest cleans up, never under a home directory."""
    before = _config.AA_ARTIFACTS_DIR
    _config.AA_ARTIFACTS_DIR = str(tmp_path_factory.mktemp("artifacts-session"))
    yield
    _config.AA_ARTIFACTS_DIR = before


@pytest.fixture(autouse=True)
def _pricing_cache_and_rate_registry_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Point `bedrock_pricing.CACHE_DIR` at this test's `tmp_path` and restore the installed rate
    cards after it, for every test of both suites.

    `cache_path(model_id, region)` with no explicit directory — and so `load_rate_card` and
    `install_price_list_rates` — resolves the module global at call time, which is why patching the
    attribute is enough and why a test that passes `cache_dir=` explicitly is unaffected. The
    directory is not created here: `_write_cache` creates it on first write, and a test that only
    reads sees the same "no cache" a fresh box shows.

    `installed_rate_cards_scope()` snapshots the registry on entry and restores it on exit, identity
    included, so whatever a test installs — through `install_price_list_rates` or directly — is
    forgotten before the next test asks `rate_card_for`.
    """
    from autonomous_agent.harness import bedrock_pricing
    from autonomous_agent.harness.accounting import installed_rate_cards_scope

    monkeypatch.setattr(bedrock_pricing, "CACHE_DIR", tmp_path / "pricing-cache")
    with installed_rate_cards_scope():
        yield


@pytest.fixture(autouse=True)
def _process_environment_restored() -> Iterator[None]:
    """Put `os.environ` back as it was before the test, for every test of both suites.

    `monkeypatch` undoes what a test sets through it. It cannot undo what the code under test
    writes itself, and some of it does so on purpose: the orchestrator's workers apply their
    process defaults to `os.environ` (`apply_process_defaults`, a `setdefault` per key) the way the
    server's `main()` does at process start - the corpus cache under the server's root and, with a
    snapshot, the cache baseline. A test that drives a worker therefore leaves those keys pointing
    under its own `tmp_path` for the rest of the process, and the next test that expects the
    defaults to be applied finds them present and reads another test's path. A file that imports
    another file's helpers does not
    inherit its autouse fixture, so process-global state is isolated
    once, here (the same reasoning as the pricing cache above).

    Its order against `monkeypatch` does not matter: each puts a key back to the value it had
    before the test, whichever of the two is torn down first. Only keys that differ are touched,
    so the environment is never empty while a thread a test left behind is reading it. A module-
    or session-scoped fixture's variables are part of the "before" and stay.
    """
    before = dict(os.environ)
    yield
    for key in set(os.environ) - set(before):
        del os.environ[key]
    for key, value in before.items():
        if os.environ.get(key) != value:
            os.environ[key] = value


@pytest.fixture(autouse=True)
def _local_work_root_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin `AA_LOCAL_WORK_ROOT` to this test's `tmp_path` for every test of both suites.

    `local_tree.choose_work_root(env)` takes the env root alone when the variable is set and falls
    back to `~/.cache/aa-work` then `/tmp/aa-work` otherwise - and *creates* the candidate it measures.
    A test that reaches the chooser through the process environment (`choose_storage(..., os.environ)`
    in the harness, the arm server's launch) would therefore leave an empty `~/.cache/aa-work` on the
    operator's box. The directory is not created here: a test
    that never chooses a root leaves `tmp_path` as it found it, and a test that injects its own `env`
    mapping is unaffected (the chooser reads the mapping it is given, not the process environment).
    """
    monkeypatch.setenv(local_tree.WORK_ROOT_ENV, str(tmp_path / "aa-work"))


@pytest.fixture(autouse=True)
def _free_disk_margin_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Switch the launch's free-space refusal off for every test of both suites:
    `AA_MIN_FREE_DISK_GB=0`.

    A test that drives the harness's `main` puts its runs root under `tmp_path`, and the launch
    measures the file system holding it - a small tmpfs on the operator's box - against a margin
    sized for a real run: the suite would go red on the box's free disk rather than on behaviour.
    The figures are still measured and recorded; a test of the refusal sets the variable itself, and
    a test that hands `disk_space.measure` its own `env` mapping is unaffected.
    """
    from autonomous_agent.harness import disk_space

    monkeypatch.setenv(disk_space.MIN_FREE_DISK_ENV, "0")


@pytest.fixture(autouse=True)
def _arm_cli_flags_day_far_ahead(monkeypatch: pytest.MonkeyPatch) -> None:
    """Move `arm_container.ARM_CLI_FLAGS_NOT_JUDGED_UNTIL` to the last day there is, for every test
    of both suites.

    After the stated day a launch whose arm image or arm runtime did not answer for the flags it
    will pass is refused. A test that drives the harness through a fake canary or a fake launcher
    answering for no flag - most of them - would turn red on that
    day, on the calendar rather than on behaviour. A test of the refusal sets the day itself or
    passes `not_judged_refuses`.
    """
    from autonomous_agent.harness import arm_container

    monkeypatch.setattr(arm_container, "ARM_CLI_FLAGS_NOT_JUDGED_UNTIL", date.max)


@pytest.fixture(autouse=True)
def _trace_events_unstamped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Write trace events without the `at` stamp in every test of both suites:
    `ledger.trace_clock = None`.

    `ledger.append_trace` stamps every event with the wall clock. A test that compares a whole
    event dictionary states the keys the writer under test chose, and a clock reading is not one of
    them; a test of the stamp sets its own clock (`monkeypatch.setattr(ledger, "trace_clock",
    lambda: ...)`), which applies after this fixture.
    """
    monkeypatch.setattr(trace_ledger, "trace_clock", None)
