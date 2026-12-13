"""The Lorekeeper health check every entry point runs before any spend.

A server that lists its tools and cannot answer one (`AccessDenied`, an expired Midway
certificate) is not healthy, so the check reads the advertisement (`tools/list` names the
authority tools) and also
calls `list_repositories` and requires a non-empty answer.

Two rules these tests pin: a grounded selection (arm B or X) that fails
the check is refused before any trial; an arm-A-only selection is never refused by it - the
outcome is printed at the start of the run, again at its end, and recorded in run-meta.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Any, Literal, Self

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    LorekeeperHealth,
    lorekeeper_health_check,
    mcp_preflight_refusal,
)
from tests.harness.launch_support import SAMPLE_TASK, register_sample_task
from tests.harness.preflight_fakes import stub_pre_spend_probes


class _Tool:
    def __init__(self, name: str) -> None:
        self.tool_name = name


class _Server:
    """Open-able like `MCPClient`: advertises `names`, answers `list_repositories` with `spaces`
    (a JSON array, as the real server sends) or raises `call_error`. No subprocess."""

    def __init__(
        self,
        names: Any,
        spaces: list[dict[str, str]] | None = None,
        call_error: Exception | None = None,
    ) -> None:
        self._names = names
        self._spaces = (
            spaces
            if spaces is not None
            else [{"space_id": "s1"}, {"space_id": "s2"}, {"space_id": "s3"}]
        )
        self._call_error = call_error
        self.calls: list[str] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> Literal[False]:
        return False

    def list_tools_sync(self) -> list[_Tool]:
        return [_Tool(n) for n in self._names]

    def call_tool_sync(
        self, tool_use_id: str, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        self.calls.append(name)
        if self._call_error is not None:
            raise self._call_error
        return {"content": [{"text": json.dumps(self._spaces)}]}


def _authority() -> frozenset[str]:
    from autonomous_agent.grounding.lorekeeper import AUTHORITY_TOOLS

    return AUTHORITY_TOOLS


def test_a_server_that_advertises_and_answers_is_ok() -> None:
    server = _Server(_authority())
    health = lorekeeper_health_check(("b", "x"), client=server, now=lambda: 12.5)
    assert health.ok and health.detail == ""
    assert health.repositories == 3
    assert health.tools_advertised == len(_authority())
    assert health.checked_at == 12.5
    assert server.calls == ["list_repositories"], "the functional call is made exactly once"
    assert health.line() == f"lorekeeper: ok — 3 repositories, {len(_authority())} tools"
    assert health.as_dict() == {
        "ok": True,
        "detail": "",
        "repositories": 3,
        "tools_advertised": len(_authority()),
        "checked_at": 12.5,
    }


def test_a_server_that_lists_tools_but_cannot_answer_is_down() -> None:
    server = _Server(_authority(), call_error=PermissionError("AccessDenied: expired credentials"))
    health = lorekeeper_health_check(("b",), client=server)
    assert not health.ok
    assert health.detail.startswith("list_repositories: ")
    assert "AccessDenied" in health.detail
    assert health.tools_advertised == len(_authority()) and health.repositories is None
    assert health.line().startswith("lorekeeper: DOWN — list_repositories")


def test_a_server_that_does_not_advertise_is_down_before_any_call() -> None:
    dropped, *kept = sorted(_authority())
    server = _Server(kept)
    health = lorekeeper_health_check(("x",), client=server)
    assert not health.ok and health.detail.startswith("advertisement: ")
    assert dropped in health.detail
    assert server.calls == [], "no functional call against a server missing a tool"


def test_an_empty_corpus_is_down() -> None:
    health = lorekeeper_health_check(("b",), client=_Server(_authority(), spaces=[]))
    assert not health.ok and health.detail.startswith("empty corpus")
    assert health.repositories == 0
    # The dict shape is accepted too.
    dict_shape = _Server(_authority())
    dict_shape._spaces = {"repositories": [{"space_id": "s1"}]}  # type: ignore[assignment]
    assert lorekeeper_health_check(("b",), client=dict_shape).repositories == 1


def test_a_dead_server_never_raises() -> None:
    class _Dead:
        def __enter__(self) -> Self:
            raise OSError("no such file: dead-server")

        def __exit__(self, *exc: object) -> Literal[False]:
            return False

    health = lorekeeper_health_check(("b",), client=_Dead())
    assert not health.ok and health.detail.startswith("handshake: ")
    assert "dead-server" in health.detail
    assert health.tools_advertised is None and health.repositories is None


def test_grounded_arms_are_refused_and_arm_a_alone_is_not() -> None:
    down = lorekeeper_health_check(
        ("b",), client=_Server(_authority(), call_error=RuntimeError("no answer"))
    )
    ok = lorekeeper_health_check(("b",), client=_Server(_authority()))
    for arms in (("b",), ("x",), ("a", "b"), ("a", "b", "x")):
        refusal = mcp_preflight_refusal(arms, health=down)
        assert refusal and "list_repositories" in refusal and "no answer" in refusal, arms
        assert "--arm a" in refusal
    assert mcp_preflight_refusal(("a",), health=down) == ""
    assert mcp_preflight_refusal(("a", "b"), health=ok) == ""
    # The other three failure shapes name their step too.
    missing = lorekeeper_health_check(("b",), client=_Server(()))
    assert "did not advertise" in mcp_preflight_refusal(("b",), health=missing)
    empty = lorekeeper_health_check(("b",), client=_Server(_authority(), spaces=[]))
    assert "empty" in mcp_preflight_refusal(("x",), health=empty)
    assert "dead-server" in mcp_preflight_refusal(
        ("b",), health=LorekeeperHealth(False, "handshake: OSError: dead-server", None, None, 0.0)
    )
    # Without a record the refusal runs the check itself, once, on the given client.
    server = _Server(_authority())
    assert mcp_preflight_refusal(("b", "x"), client=server) == ""
    assert server.calls == ["list_repositories"]


def _main_calls(module: Any, function: str = "main") -> list[tuple[int, str]]:
    """`(lineno, callee)` for every call inside the module's per-run function, in source order.

    That is `main` in `abx` and `abx_harness`; in `abx_benchmark` it is `_run_task` -
    `main` there loops over the selected tasks and calls `_run_task` once per task.
    """
    tree = ast.parse(inspect.getsource(module))
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
    out: list[tuple[int, str]] = []
    for node in ast.walk(main):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            out.append((node.lineno, name))
    return sorted(out)


@pytest.mark.parametrize(
    ("module", "writer", "function"),
    [
        (abx_harness, "write_run_meta", "main"),
        (abx_benchmark, "_write_run_meta", "_run_task"),
    ],
)
def test_every_main_checks_once_before_the_single_run_meta_write(
    module: Any, writer: str, function: str
) -> None:
    calls = _main_calls(module, function)
    checks = [ln for ln, name in calls if name == "lorekeeper_health_check"]
    writes = [ln for ln, name in calls if name == writer]
    assert len(checks) == 1, f"{module.__name__}.{function} must check Lorekeeper exactly once"
    assert len(writes) == 1, f"{module.__name__}.{function} keeps its single run-meta write"
    assert checks[0] < writes[0], "the check precedes the write so the record carries it"
    # The record carries the health under one key, in every writer.
    source = inspect.getsource(getattr(module, writer) if writer.startswith("_") else module.main)
    assert '"lorekeeper_health"' in source


def test_an_arm_a_only_smoke_test_prints_the_health_at_start_and_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The rule for arm A: mention it at the beginning and at the end; do not stop."""
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True)
    register_sample_task(monkeypatch)
    stub_pre_spend_probes(monkeypatch)  # no probe left real; the test's own stubs follow
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(abx_benchmark, "find_container_runtime", lambda explicit=None: None)
    down = LorekeeperHealth(False, "handshake: OSError: dead-server", None, None, 1.0)
    seen: list[tuple[str, ...]] = []

    def fake_check(arms: tuple[str, ...], **kwargs: object) -> LorekeeperHealth:
        seen.append(tuple(arms))
        return down

    monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", fake_check)

    code = abx_benchmark.main(
        [
            "--tasks",
            SAMPLE_TASK.id,
            "--corpus",
            SAMPLE_TASK.corpus,
            "--arm",
            "a",
            "--dry-run",
            "--skip-maven",
            "--run-id",
            "t",
            "--report",
            str(tmp_path / "r.md"),
        ]
    )

    err = capsys.readouterr().err
    assert code == 4, err  # the dry run's own exit code: the check refused nothing
    assert seen == [("a",)]
    assert err.count("lorekeeper: DOWN — handshake: OSError: dead-server") == 2, err
    lines = [ln for ln in err.splitlines() if "lorekeeper: DOWN" in ln]
    assert lines[-1].startswith("at run start: "), "the end-of-run mention says when it was seen"
    meta = json.loads((tmp_path / "runs" / "t" / abx_benchmark.RUN_META_NAME).read_text())
    assert meta["lorekeeper_health"] == down.as_dict()


def test_a_grounded_smoke_test_is_refused_before_any_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True)
    register_sample_task(monkeypatch)
    stub_pre_spend_probes(monkeypatch)  # no probe left real; the test's own stubs follow
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(abx_benchmark, "find_container_runtime", lambda explicit=None: None)
    down = LorekeeperHealth(False, "list_repositories: RuntimeError: no answer", None, 10, 1.0)
    monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", lambda arms, **kw: down)

    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("no trial may run after a refused preflight")

    monkeypatch.setattr(abx_benchmark, "run_trial", never)

    code = abx_benchmark.main(
        ["--tasks", SAMPLE_TASK.id, "--corpus", SAMPLE_TASK.corpus]
        + ["--arm", "a+b", "--skip-maven", "--run-id", "t"]
    )

    err = capsys.readouterr().err
    assert code == abx_benchmark.EXIT_PREFLIGHT, err
    assert "lorekeeper: DOWN" in err and "no answer" in err
