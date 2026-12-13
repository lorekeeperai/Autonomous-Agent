"""Pre-spend probes isolated in every test driver.

A driver of `abx_benchmark.main` that stubs the canary, the
IMDS probe, the health check, the runtime and the trial - and hands `credential_preflight` nothing -
lets `arm_credentials._default_session` build the REAL boto3 session (the box's
`credential_process`), freeze its expiry and judge it against the default agent cap: with too
little time left on the operator's session the preflight refuses, `main()` returns
`EXIT_PREFLIGHT`, no run-meta is written and the driver's `read_text` raises - a clock-dependent
leak of a unit test into the operator's credentials.

Three layers, all in the test tree: the conftest **guard** (no credential reaches a test, and a
forgotten seam is refused in the harness's own words - deterministic), the shared **fakes**
(`preflight_fakes.py`, one way to stub the six pre-spend seams), and the **meta-test** below, which
reads every test module's AST and names the driver that forgot a seam the minute it is written.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from autonomous_agent.harness import arm_credentials, harness_config
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.arm_credentials import EXPIRY_UNAVAILABLE
from autonomous_agent.harness.arm_run import EXIT_PREFLIGHT, RUN_META_NAME
from tests.harness import preflight_fakes as fakes
from tests.harness.launch_support import SAMPLE_TASK, register_sample_task
from tests.harness.preflight_fakes import (
    canary_clean,
    credential_preflight_with_fakes,
    health_ok,
    imds_closed,
    runtime_docker,
    store_answering,
)

PRODUCT_HARNESS_TESTS_DIR = Path(__file__).resolve().parent
#: The suite that registers tasks holds drivers of `abx_benchmark.main` too; the meta-test reads
#: its tests as well when the configuration names one.
_SUITE_DIR = str(harness_config.default("suite_dir"))
TESTS_DIRS: tuple[Path, ...] = (
    PRODUCT_HARNESS_TESTS_DIR,
    *((Path(__file__).resolve().parents[2] / _SUITE_DIR / "tests",) if _SUITE_DIR else ()),
)

#: The six pre-spend seams a driver of `abx_benchmark.main` must stub or fake - `_PRE_SPEND_CALLS`
#: minus the two that are not probes (`Gate`, `_write_run_meta`) plus the two gates before the canary.
PRE_SPEND_SEAMS: frozenset[str] = frozenset(
    {
        "canary_preflight",
        "imds_preflight",
        "store_preflight",
        "credential_preflight",
        "lorekeeper_health_check",
        "find_container_runtime",
    }
)
#: A runner seam stands in for the probe it drives: the canary tests drive the real `canary_preflight`
#: on a fake runner, the store tests the real `store_preflight` on a fake probe runner.
SEAM_ALIASES: dict[str, str] = {
    "canary_runner": "canary_preflight",
    "store_probe_runner": "store_preflight",
    "imds_runner": "imds_preflight",
    "imds_client_factory": "imds_preflight",
}
#: Helper name -> the seams it covers (`preflight_fakes.py`).
HELPER_SEAMS: dict[str, frozenset[str]] = {
    "credential_preflight_with_fakes": frozenset({"credential_preflight"}),
    "imds_closed": frozenset({"imds_preflight"}),
    "canary_clean": frozenset({"canary_preflight"}),
    "store_answering": frozenset({"store_preflight"}),
    "health_ok": frozenset({"lorekeeper_health_check"}),
    "runtime_docker": frozenset({"find_container_runtime"}),
    "stub_pre_spend_probes": PRE_SPEND_SEAMS,
}
#: A module may name tests that leak by design - the one below drives the leak to prove the guard
#: refuses it - in a module-level `LEAKY_BY_DESIGN` set of test names; the meta-test reads the
#: literal from the AST, exempts exactly those, and checks each names a test that exists.
LEAKY_BY_DESIGN: frozenset[str] = frozenset(
    {"test_a_leaky_driver_is_refused_deterministically_under_the_fixture"}
)
#: Drivers the meta-test must find, by module and test.
KNOWN_DRIVERS: frozenset[tuple[str, str]] = frozenset(
    {
        ("test_arm_canary.py", "test_the_smoke_test_refuses_a_run_whose_canary_read_the_host"),
        ("test_arm_canary.py", "test_run_meta_records_the_inner_sandbox_measurement"),
        (
            "test_arm_canary.py",
            "test_run_meta_names_the_inner_sandbox_decision_and_the_launch_line",
        ),
    }
)


# --- the meta-test: every driver covers the six seams ---------------------------------------------


def _is_main_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "main"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "abx_benchmark"
    )


def _stubbed_names(fn: ast.AST) -> set[str]:
    """Names monkeypatched on `abx_benchmark` inside `fn`, aliases resolved, plus the seams the
    `_preflight_fakes` helpers called inside `fn` cover."""
    names: set[str] = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        callee = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if (
            callee == "setattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "abx_benchmark"
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            name = node.args[1].value
            names.add(SEAM_ALIASES.get(name, name))
        if callee in HELPER_SEAMS:
            names |= HELPER_SEAMS[callee]
    return names


def _string_constants(fn: ast.AST) -> set[str]:
    return {
        node.value
        for node in ast.walk(fn)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def _callees(fn: ast.AST, module_functions: set[str]) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in module_functions
        ):
            out.add(node.func.id)
    return out


def _drivers_of(path: Path) -> list[tuple[str, set[str], bool]]:
    """`(test name, covered seams, exempt)` for every `test_*` in `path` whose call graph - itself,
    its nested defs, and the module-level helpers it calls, transitively - reaches
    `abx_benchmark.main(`. `exempt` = the chain stubs `_run_task`, rerenders (`--rerender-from`) or rescores
    (`--rescore-isolation`),
    so `_run_task`'s probes are never reached."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    leaky_by_design = _leaky_by_design(tree)
    unknown = leaky_by_design - set(functions)
    # A helper imported from a support module of the product's harness suite is read where it
    # is defined.
    for name, node in _imported_helpers(tree).items():
        functions.setdefault(name, node)
    assert not unknown, f"{path.name}: LEAKY_BY_DESIGN names no test: {sorted(unknown)}"
    names = set(functions)
    calls_main = {
        name: any(_is_main_call(n) for n in ast.walk(fn)) for name, fn in functions.items()
    }
    callees = {name: _callees(fn, names) for name, fn in functions.items()}

    def closure(name: str) -> set[str]:
        seen: set[str] = set()
        todo = [name]
        while todo:
            current = todo.pop()
            if current in seen:
                continue
            seen.add(current)
            todo.extend(callees[current])
        return seen

    out: list[tuple[str, set[str], bool]] = []
    for name in functions:
        if not name.startswith("test_"):
            continue
        chain = closure(name)
        if not any(calls_main[member] for member in chain):
            continue
        covered: set[str] = set()
        exempt = name in leaky_by_design
        for member in chain:
            covered |= _stubbed_names(functions[member])
            constants = _string_constants(functions[member])
            if (
                "_run_task" in _stubbed_names_raw(functions[member])
                or "--rerender-from" in constants
                # Returns before every preflight probe, as a rerender does.
                or "--rescore-isolation" in constants
            ):
                exempt = True
        out.append((name, covered, exempt))
    return out


def _imported_helpers(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    """`{name in the importing module: definition}` for every function the module imports, at
    its top level, from a support module (`*_support.py`) of the product's harness suite."""
    out: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom) or node.module is None:
            continue
        package, _, module = node.module.rpartition(".")
        source = PRODUCT_HARNESS_TESTS_DIR / f"{module}.py"
        if package != "tests.harness" or not module.endswith("_support") or not source.is_file():
            continue
        defined = {
            item.name: item
            for item in ast.parse(source.read_text(encoding="utf-8")).body
            if isinstance(item, ast.FunctionDef)
        }
        for alias in node.names:
            if alias.name in defined and not alias.name.startswith("test_"):
                out[alias.asname or alias.name] = defined[alias.name]
    return out


def _leaky_by_design(tree: ast.Module) -> set[str]:
    """The string literals of a module-level `LEAKY_BY_DESIGN = frozenset({...})` / `{...}`."""
    for node in tree.body:
        targets: list[ast.expr]
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if not any(isinstance(t, ast.Name) and t.id == "LEAKY_BY_DESIGN" for t in targets):
            continue
        return {
            n.value
            for n in ast.walk(value)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        }
    return set()


def _stubbed_names_raw(fn: ast.AST) -> set[str]:
    """`monkeypatch.setattr(abx_benchmark, "<name>", …)` names inside `fn`, unaliased."""
    names: set[str] = set()
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "abx_benchmark"
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            names.add(node.args[1].value)
    return names


def _all_drivers() -> dict[tuple[str, str], tuple[set[str], bool]]:
    found: dict[tuple[str, str], tuple[set[str], bool]] = {}
    for path in sorted(path for tests in TESTS_DIRS for path in tests.glob("test_*.py")):
        for name, covered, exempt in _drivers_of(path):
            found[(path.name, name)] = (covered, exempt)
    return found


def test_every_main_driver_covers_the_six_pre_spend_seams() -> None:
    """A test whose call graph reaches `abx_benchmark.main` stubs or fakes every one of the six
    pre-spend seams - itself or through the module helpers it calls - unless it stubs `_run_task`
    or rerenders. The failure names the test and the seams it forgot."""
    drivers = _all_drivers()
    assert KNOWN_DRIVERS <= set(drivers), sorted(KNOWN_DRIVERS - set(drivers))
    leaky = {
        f"{module}::{name}": sorted(PRE_SPEND_SEAMS - covered)
        for (module, name), (covered, exempt) in drivers.items()
        if not exempt and not PRE_SPEND_SEAMS <= covered
    }
    assert not leaky, f"drivers that reach the box (test -> seams left real): {leaky}"
    exempt_names = [f"{m}::{n}" for (m, n), (_c, e) in drivers.items() if e]
    assert exempt_names, "the fake_run_task and rerender drivers are recognised as exempt"
    assert (
        "test_preflight_fakes.py::test_a_leaky_driver_is_refused_deterministically_under_the_fixture"
        in exempt_names
    ), "the one driver that leaks by design is exempt by name, not by accident"


# --- the guard: a leaky driver is refused deterministically -----------------------------------------


class _Reached(Exception):
    """Raised by a stand-in `run_arms`: every preflight let the run through to spend."""


def _leaky_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, credentials: Callable[..., object] | None
) -> tuple[int, Path]:
    """`abx_benchmark.main` on arm A with every probe but the credential one faked;
    `credentials` is the helper that fakes the last seam, or
    `None` for the leak itself. Returns the exit code and the run-meta path."""
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
    runs = tmp_path / "runs"
    register_sample_task(monkeypatch)
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", runs)
    runtime_docker(monkeypatch)
    health_ok(monkeypatch)
    canary_clean(monkeypatch)
    imds_closed(monkeypatch)
    store_answering(monkeypatch)
    if credentials is not None:
        credentials(monkeypatch)

    def reached(*args: object, **kwargs: object) -> None:
        raise _Reached

    monkeypatch.setattr(abx_benchmark, "run_trial", reached)
    monkeypatch.setattr(abx_benchmark, "run_arms", reached)
    argv = [
        "--tasks",
        SAMPLE_TASK.id,
        "--corpus",
        SAMPLE_TASK.corpus,
        "--arm",
        "a",
        "--layout",
        "mono",
        "--skip-maven",
        "--run-id",
        "t",
        "--report",
        str(tmp_path / "r.md"),
    ]
    return abx_benchmark.main(argv), runs / "t" / RUN_META_NAME


def test_a_leaky_driver_is_refused_deterministically_under_the_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With the conftest guard in force a driver that hands `credential_preflight` nothing is
    refused with `EXIT_PREFLIGHT` and `CredentialsUnavailable`'s wording, writes no run-meta, and
    never builds a boto3 session - whatever the box's credential files and clock hold."""
    for key in ("AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE"):
        assert key in os.environ and not Path(os.environ[key]).exists(), key
    for key in ("AWS_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        assert key not in os.environ, key
    assert os.environ.get("AWS_EC2_METADATA_DISABLED") == "true"
    assert arm_credentials._default_session("any-profile").get_credentials() is None

    code, meta = _leaky_drive(tmp_path, monkeypatch, credentials=None)
    err = capsys.readouterr().err
    assert code == EXIT_PREFLIGHT, err
    assert "frozen credentials: REFUSED before any container started" in err, err
    assert EXPIRY_UNAVAILABLE in err, err
    assert "expires at" not in err, "the box's real session was never read"
    assert not meta.exists(), "refused before run-meta"


def test_the_fakes_pass_whatever_the_box_session_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same driver with `credential_preflight_with_fakes` proceeds to spend with a clock set
    after any real session expiry of the box, so the result cannot depend on the
    box - and run-meta carries the fake horizon."""
    far = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
    with pytest.raises(_Reached):
        _leaky_drive(
            tmp_path,
            monkeypatch,
            credentials=lambda mp: credential_preflight_with_fakes(mp, now=far),
        )
    meta = json.loads((tmp_path / "runs" / "t" / RUN_META_NAME).read_text(encoding="utf-8"))
    horizon = meta["credential_horizon"]
    assert isinstance(horizon, dict) and horizon["ok"] is True
    assert horizon["sessions"]["bedrock"]["expires_at"].startswith("2026-09-28T")


def test_the_helpers_fake_every_seam_without_reaching_the_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`stub_pre_spend_probes` covers the six seams at once; the store fake answers `initialize`
    and hands a fixture identity; nothing here builds a boto3 session or starts a container."""
    assert fakes.PRE_SPEND_SEAMS == PRE_SPEND_SEAMS
    assert set(fakes.HELPER_SEAMS) == set(HELPER_SEAMS)
    fakes.stub_pre_spend_probes(monkeypatch)
    assert abx_benchmark.find_container_runtime() == "docker"
    assert abx_benchmark.lorekeeper_health_check(("a",)).ok
    assert abx_benchmark.canary_preflight("docker", tmp_path, "t", image="x").ok
    assert abx_benchmark.imds_preflight("docker", "t", image="x").ok
    answer = abx_benchmark.store_probe_runner(["docker", "run"])
    assert isinstance(answer, subprocess.CompletedProcess) and answer.returncode == 0
    assert '"jsonrpc"' in answer.stdout and "initialize" not in answer.stdout
    identity = arm_credentials.store_credentials({})
    assert set(identity) >= {"LOREKEEPER_AWS_ACCESS_KEY_ID", "LOREKEEPER_AWS_SECRET_ACCESS_KEY"}
    verdict = abx_benchmark.credential_preflight({}, arms=("a", "b"), horizon_s=28_800)
    assert verdict.ok, verdict.line()


# --- the whole behaviour at once -------------------------------------------------------------------


def test_exit_criteria_pre_spend_probes_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """(1) the guard; (2) the deterministic refusal; (3) the fakes proceed past the box's expiry;
    (4) the meta-test reaches the known drivers and every driver covers the six seams."""
    # (1)
    assert os.environ.get("AWS_EC2_METADATA_DISABLED") == "true"
    assert not Path(os.environ["AWS_CONFIG_FILE"]).exists()
    assert arm_credentials._default_session().get_credentials() is None
    # (2)
    code, meta = _leaky_drive(tmp_path / "leak", monkeypatch, credentials=None)
    err = capsys.readouterr().err
    assert code == EXIT_PREFLIGHT and EXPIRY_UNAVAILABLE in err and not meta.exists()
    # (3)
    far = datetime.now(UTC) + timedelta(days=30)
    with pytest.raises(_Reached):
        _leaky_drive(
            tmp_path / "ok",
            monkeypatch,
            credentials=lambda mp: credential_preflight_with_fakes(mp, now=far),
        )
    assert (tmp_path / "ok" / "runs" / "t" / RUN_META_NAME).exists()
    # (4)
    drivers = _all_drivers()
    assert KNOWN_DRIVERS <= set(drivers)
    assert all(exempt or PRE_SPEND_SEAMS <= covered for covered, exempt in drivers.values())
