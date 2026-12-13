"""The entry point: `run_pipeline`, `resume_pipeline`, and `main`'s two subcommands.

`run_pipeline` and `resume_pipeline` own the run directory, the ledger and the one graph invocation.
Each role runs exactly once and the graph is acyclic, so there is no review budget, no
`ledger["iteration"]`, no `story_waves` and no cap for a resume to inherit.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace, TracebackType
from typing import Any, Self

import pytest
from strands.multiagent.base import Status

from autonomous_agent.cli import (
    NodeNeverRan,
    PipelineHalted,
    RunNotCompleted,
    drive,
    main,
    resume_pipeline,
    run_pipeline,
)
from autonomous_agent.config import Settings
from autonomous_agent.graph import RoleNodes, build_graph
from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.ledger import (
    UNSERIALISABLE_VALUE,
    RunLedger,
    new_run,
    prompt_from_document,
    read_trace,
)
from autonomous_agent.nodes.base import FunctionNode
from autonomous_agent.nodes.terminal import (
    BLOCKED_REQUIREMENTS,
    DESIGN_REJECTED,
    GRAPH_NOT_COMPLETED,
    LEDGER_BUILD_STATE,
    LEDGER_REPORT_EARLIER_HALT,
    LEDGER_REPORT_WRITTEN,
    NODE_NEVER_RAN,
    PIPELINE_ERROR,
    RUN_CANCELLED,
    SUPERSEDE_ABSENT,
    SUPERSEDE_FAILED,
    SUPERSEDE_KEPT,
    SUPERSEDE_MOVED,
    SUPERSEDE_NOT_A_FILE,
    SUPERSEDE_UNKNOWN,
    SUPERSEDE_UNRECOGNISED,
    write_pipeline_halt,
)
from autonomous_agent.roles.sandbox import SandboxRequired
from autonomous_agent.triggers.base import Seed
from tests.integration.test_graph_routing import (
    BLOCKED,
    UNREADABLE_BUSINESS,
    VALIDATED,
    RoleNode,
    build_settings,
    role_nodes,
)

pytestmark = pytest.mark.integration


async def test_run_pipeline_writes_every_spec_artifact(tmp_path: Path) -> None:
    """One invocation must leave the whole record: the seed, the three documents, and the report.

    Both forms of each document are asserted. The `.md` is the customer's deliverable and the `.json`
    is what the next gate joined on, so a run that produced one and not the other has told the reader
    something — most often that a write degraded to a trace note rather than raising.
    """
    settings = build_settings(tmp_path)
    seed = Seed(prompt="unify reach across the three companies", source="cli", reference=None)

    ledger = await run_pipeline(seed, role_nodes(), settings, "run-x", lambda i: "1")

    run_dir = Path(ledger["run_dir"])
    for artifact in (
        "seed.json",
        # The same prompt as `seed.json`, as a document and in both roots.
        "prompt.md",
        "ledger.json",
        "requirements.md",
        "requirements.json",
        "design.md",
        "design.json",
        "tasks.md",
        "tasks.json",
        "status.md",
    ):
        assert (run_dir / artifact).is_file(), artifact
    assert not (run_dir / "HALT.md").exists()
    assert json.loads((run_dir / "seed.json").read_text())["source"] == "cli"
    # Three gate exits, three guidance records and the run report, at least.
    assert (run_dir / "trace.jsonl").read_text().count("\n") >= 7


async def test_a_resumed_run_re_runs_each_role_once_into_the_original_artifacts_directory(
    tmp_path: Path,
) -> None:
    """A resume replays the graph as the same run.

    `resume_pipeline` rehydrates `ledger.json` and replays the graph against it: each role runs once
    more (not twice, and not zero times), and the deliverable copies land in the execution artifacts
    directory the original run recorded rather than in a second one. `new_run` stores `artifacts_dir`
    instead of deriving it from the clock, so a resume does not produce a new directory.
    """
    settings = build_settings(tmp_path)
    seed = Seed(prompt="unify reach", source="cli", reference="resumed")
    first = await run_pipeline(seed, role_nodes(), settings, "resumed", lambda i: "1")
    original_artifacts = Path(first["artifacts_dir"])

    roles = role_nodes()
    resumed = await resume_pipeline("resumed", roles, settings, lambda i: "1")

    assert [roles.business.calls, roles.architect_design.calls, roles.developer.calls] == [1, 1, 1]
    assert Path(resumed["artifacts_dir"]) == original_artifacts
    assert sorted(p.name for p in settings.artifacts_dir.iterdir()) == [
        original_artifacts.name
    ], "a resume must not open a second execution artifacts directory"
    for name in ("requirements.md", "design.md", "tasks.md"):
        assert (original_artifacts / name).is_file(), name
    run_dir = Path(resumed["run_dir"])
    assert (run_dir / "status.md").is_file(), "the run completed rather than stopping silently"
    assert not (run_dir / "HALT.md").exists()


async def test_resume_without_a_ledger_is_a_clear_error(tmp_path: Path) -> None:
    settings = build_settings(tmp_path)
    with pytest.raises(FileNotFoundError, match="no ledger for run 'ghost'"):
        await resume_pipeline("ghost", role_nodes(), settings, lambda i: "1")


# --- persisting a ledger the SDK has written into -------------------------------------------------
#
# `cli.drive` hands the ledger to `graph.invoke_async` as `invocation_state` by reference, so after
# the graph the ledger holds whatever the SDK put in it as well as what the run recorded. Every
# `ledger.json` write has to serialise a dict a third party has been writing to, on the halt paths
# and on the completing paths alike; the post-graph writes are what persists the run's own
# accounting, because `activity.py` counts into the ledger dict and relies on them for the disk copy.
#
# Every role stand-in here is a `FunctionNode`, which runs no event loop, so nothing writes `agent`
# into the state. The first test below is a characterisation test against the real SDK; it keeps
# the stand-in in the second one faithful.


class _SdkWritingRole(RoleNode):
    """A stand-in that reproduces the SDK's write into `invocation_state`, and nothing else.

    Same technique and same justification as `test_dev_pool_node.py::Child`: a stand-in that did not
    do this would let the shared dict pass every test in this file while a real run died on the write.
    The keys and the types are taken from the characterisation test below rather than invented.
    """

    def _emit(self, task_text_in: str, invocation_state: dict[str, Any]) -> Any:
        invocation_state["agent"] = object()  # `Agent` in a real run; unserialisable either way
        invocation_state["event_loop_cycle_id"] = uuid.uuid4()
        invocation_state["request_state"] = {}
        return super()._emit(task_text_in, invocation_state)


async def test_the_sdk_writes_into_the_caller_s_invocation_state_and_leaves_it_unserialisable(
    tmp_path: Path,
) -> None:
    """**Characterisation of `strands-agents` 1.52.0, and the anchor for the stand-in below.**

    Driven through `cli.drive` with a real `Agent` in a real `Graph`, because that is the only way to
    observe it: the SDK does not copy the dict a caller passes (`agent.py:1229-1231`), and the event
    loop writes the running agent into it (`agent.py:1512`) so that `tools/decorator.py` can read it
    back to fill a tool's `agent` argument.

    Pinned as five keys and one named type. If a future SDK stops doing this, this test fails and the
    stand-in below is revealed as testing something the product no longer has to survive — which is the
    direction a characterisation test is for.
    """
    from strands import Agent
    from strands.multiagent import GraphBuilder

    from tests.unit.test_history import RecordingModel

    builder = GraphBuilder()
    builder.add_node(
        Agent(model=RecordingModel([{"text": "done", "stop": "end_turn"}]), callback_handler=None),
        "business",
    )
    builder.set_entry_point("business")
    ledger: dict[str, Any] = {"run_id": "r1", "run_dir": str(tmp_path), "billed_tokens": 4242}
    json.dumps(ledger), "serialisable before the graph"

    await drive(builder.build(), "build it", ledger, lambda i: "1")

    assert {
        "agent",
        "event_loop_cycle_id",
        "event_loop_cycle_span",
        "event_loop_cycle_trace",
        "request_state",
    } <= set(ledger), sorted(ledger)
    assert type(ledger["agent"]).__name__ == "Agent"
    with pytest.raises(TypeError, match="Agent is not JSON serializable"):
        json.dumps(ledger)


async def test_a_completing_run_persists_its_own_accounting_despite_the_sdk_s_keys(
    tmp_path: Path,
) -> None:
    """`run_pipeline`'s post-graph write puts the run's spend on disk, and it must not raise.

    `activity.py` counts *into the ledger dict* as each model call completes, and the disk copy is
    this write. A `TypeError` here would lose the whole run's usage, activity counters, task ids and
    build state on a run that completed and wrote `status.md`; and `TypeError` is in none of `main`'s
    `except` clauses, so the operator would get a traceback instead of `run complete`.
    """
    settings = build_settings(tmp_path)
    roles = role_nodes()
    roles.business = _SdkWritingRole("business", VALIDATED)
    seed = Seed(prompt="unify reach", source="cli", reference=None)

    ledger = await run_pipeline(seed, roles, settings, "sdk-keys", lambda i: "1")

    on_disk = json.loads((Path(ledger["run_dir"]) / "ledger.json").read_text())
    assert on_disk["run_id"] == "sdk-keys"
    # Two keys that exist only *after* the graph ran — one written by a gate mid-run, one by
    # `run_report` at the end.
    assert on_disk["task_ids"] == ledger["task_ids"] != []
    assert on_disk[LEDGER_REPORT_WRITTEN] is True
    assert (Path(ledger["run_dir"]) / "status.md").is_file()
    # The substitution is visible rather than silent: a key that simply vanished would be
    # indistinguishable from one nothing ever wrote.
    assert on_disk["agent"] == UNSERIALISABLE_VALUE.format(type="object")
    assert on_disk["request_state"] == {}, "a serialisable SDK value is kept as it is"


async def test_a_resumed_run_persists_its_ledger_too(tmp_path: Path) -> None:
    """`resume_pipeline`'s post-graph write survives an SDK-written ledger too.

    A resume replays the whole graph, so it spends what a run spends; its post-graph write has exactly
    the same job.
    """
    settings = build_settings(tmp_path)
    seed = Seed(prompt="unify reach", source="cli", reference="resumed-sdk")
    await run_pipeline(seed, role_nodes(), settings, "resumed-sdk", lambda i: "1")
    roles = role_nodes()
    roles.business = _SdkWritingRole("business", VALIDATED)

    resumed = await resume_pipeline("resumed-sdk", roles, settings, lambda i: "1")

    on_disk = json.loads((Path(resumed["run_dir"]) / "ledger.json").read_text())
    assert on_disk["task_ids"] == resumed["task_ids"]


def test_cli_rejects_an_empty_prompt() -> None:
    assert main(["run", "--prompt", "   "]) == 2


class FakeClient:
    """A Lorekeeper MCP client that opens no subprocess, for driving `main` offline."""

    def __init__(self, tool_names: list[str], repositories: list[str]) -> None:
        self.tool_names = tool_names
        self.repositories = repositories
        self.entered = 0
        self.open_during_run = False

    def __enter__(self) -> Self:
        self.entered += 1
        return self

    def __exit__(self, *exc: object) -> None:
        self.open_during_run = False

    def list_tools_sync(self) -> list[SimpleNamespace]:
        self.open_during_run = True
        return [SimpleNamespace(tool_name=name) for name in self.tool_names]

    def call_tool_sync(self, _id: str, _tool: str, _args: dict) -> dict:
        payload = json.dumps({"repositories": self.repositories})
        return {"content": [{"type": "text", "text": payload}]}


class FakeSandboxLifecycle:
    """The Executer's container lifecycle with no Docker daemon behind it.

    It is both the stand-in for `cli._sandbox_lifecycle` (it is callable, with that function's
    signature) and the context manager that function returns, because every assertion here is about
    the *pairing* of the two: opened once per implementing run, entered before `build_roles` and after
    `new_run`, exited exactly once — including on the paths that end in a `HALT.md`, which is where a
    leaked container per failed run would come from on a benchmark box running dozens of trials.

    Two facts are recorded at the moment they are true rather than asserted afterwards, because
    afterwards they are indistinguishable: whether the run workspace existed when the container was
    created (only `new_run` creates it, so this is the ordering) and whether `status.md` existed when
    it was removed (only the graph's terminal node writes it, so this is "after the graph").
    """

    def __init__(
        self,
        *,
        creation_error: Exception | None = None,
        teardown_error: Exception | None = None,
    ) -> None:
        self.opened: list[dict[str, Any]] = []
        self.entered = 0
        self.exited = 0
        self.exit_types: list[type[BaseException] | None] = []
        self.creation_error = creation_error
        self.teardown_error = teardown_error
        #: The object the run must hand to `build_roles`; identity is the assertion.
        self.sandbox = SimpleNamespace(container="fake-container")
        self.workspace_at_enter: bool | None = None
        self.report_at_exit: bool | None = None
        self._ledger: RunLedger | None = None

    def __call__(self, settings: Settings, ledger: RunLedger, *, required: bool = True) -> Self:
        self.opened.append({"implement_code": settings.implement_code, "required": required})
        self._ledger = ledger
        return self

    def __enter__(self) -> Any:
        self.entered += 1
        assert self._ledger is not None
        self.workspace_at_enter = Path(self._ledger["workspace"]).is_dir()
        if self.creation_error is not None:
            raise self.creation_error
        return self.sandbox

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        self.exited += 1
        self.exit_types.append(exc_type)
        assert self._ledger is not None
        self.report_at_exit = (Path(self._ledger["run_dir"]) / "status.md").exists()
        if self.teardown_error is not None:
            raise self.teardown_error
        return False


def _cli_env(tmp_path: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    """The process environment every CLI test here runs `main` under.

    `AA_FAN_OUT_DEVELOPERS` is pinned **off**: these tests drive the single-Developer CLI path with
    `RoleNodes` stand-ins that carry no `developer_factory`, and `build_graph` refuses a fan-out
    configured without one (a real `build_roles` always supplies it). What is under test here is the
    CLI, not the dispatcher; `extra` wins for a test that wants the other shape.
    """
    return {
        "LOREKEEPER_PYTHON": "/x",
        "AA_RUNS_DIR": str(tmp_path / "runs"),
        "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        "AA_AUTHORITY_MODEL": "a",
        "AA_IMPLEMENTER_MODEL": "i",
        "AA_FAN_OUT_DEVELOPERS": "0",
        # `AA_CONTAINED_ROLES` is pinned **off** for the same reason: these tests drive the in-process
        # CLI path - the run container, the roles' tools, the console lines - with stand-ins that no
        # container would run; under the switch `main` refuses before spend when the role images are
        # absent (exit 2), and the CLI's contained shape has its own tests
        # (`tests/unit/test_contained_graph.py`, `tests/unit/test_exit_criteria_contained_roles.py`).
        "AA_CONTAINED_ROLES": "false",
        **(extra or {}),
    }


def _patch_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    client: FakeClient,
    seen: dict[str, Any],
    extra_env: dict[str, str] | None = None,
    *,
    sandbox: FakeSandboxLifecycle | None = None,
    roles: Callable[[Settings], RoleNodes] | None = None,
) -> FakeSandboxLifecycle:
    """Point `main` at a fake MCP client and a fake container, and record how `build_roles` was called.

    The stand-in `build_roles` reads `settings.implement_code` rather than being told, because that is
    what the real one does: `build_graph` refuses `implement_code` with no Executer node, so a fake
    that ignored the setting would turn a configuration test into a `ValueError` about wiring.

    The sandbox lifecycle is patched **unconditionally**, including for the plan-only tests. It is what
    keeps this file hermetic: an implementing run creates a container, and without the patch
    `AA_IMPLEMENT_CODE=1` here would reach `roles.sandbox` and want a Docker daemon. The plan-only
    tests then get the stronger assertion for free — a lifecycle that was patched and never called.
    """
    lifecycle = FakeSandboxLifecycle() if sandbox is None else sandbox
    monkeypatch.setattr(os, "environ", _cli_env(tmp_path, extra_env))
    monkeypatch.setattr("autonomous_agent.cli.lorekeeper_client", lambda settings: client)
    monkeypatch.setattr("autonomous_agent.cli._sandbox_lifecycle", lifecycle)

    def fake_build_roles(settings: Settings, **kwargs: Any) -> RoleNodes:
        seen["settings"] = settings
        seen["kwargs"] = kwargs
        seen["client_open"] = client.open_during_run
        # Read at build time, because "the container is created before the roles and removed after
        # the graph" is an ordering claim and only this callback sits between the two.
        seen["sandbox_entered"] = lifecycle.entered
        seen["sandbox_exited"] = lifecycle.exited
        return role_nodes(implement=settings.implement_code) if roles is None else roles(settings)

    monkeypatch.setattr("autonomous_agent.roles.factory.build_roles", fake_build_roles)
    return lifecycle


def test_run_builds_roles_with_the_tools_and_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`main` passes `build_roles` the MCP client and the workspace: without them every agent would
    have tools=[], the MCP client would never be opened, and the Guardrail would refuse every path.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(monkeypatch, tmp_path, client, seen)

    assert main(["run", "--prompt", "unify reach"]) == 0

    assert client.entered == 1, "one client per invocation, not one per agent"
    assert seen["client_open"], "the client is open while the roles (and the graph) run"
    assert [t.tool_name for t in seen["kwargs"]["lorekeeper_tools"]] == sorted(
        LOREKEEPER_READ_TOOLS
    )
    assert seen["kwargs"]["ledger"]["run_id"], "roles are built against a real run"
    assert (Path(seen["kwargs"]["ledger"]["run_dir"]) / "status.md").exists()


def test_implement_code_reaches_settings_through_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`AA_IMPLEMENT_CODE` is the switch that decides what a run *is*, so the CLI must carry it.

    With it false — the default — the Developer is built with no write tool, the graph has no Executer
    node and the deliverable is three documents. With it true the graph gains a build-and-test stage.
    Nothing downstream re-reads the environment, so a flag that stopped reaching `Settings` here would
    silently give every operator a plan-only run and no error to explain it.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(monkeypatch, tmp_path, client, seen, extra_env={"AA_IMPLEMENT_CODE": "1"})

    assert main(["run", "--prompt", "unify reach"]) == 0

    assert seen["settings"].implement_code is True
    ledger = seen["kwargs"]["ledger"]
    assert ledger["implement_code"] is True, "the ledger records what the run was allowed to do"
    assert "**Mode:** implemented" in (Path(ledger["run_dir"]) / "status.md").read_text()


def test_the_default_run_plans_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The other half of the same switch, asserted because the default is the safe one.

    `DEFAULT_IMPLEMENT_CODE` is False and nothing in the CLI overrides it, so a plain
    `autonomous-agent run --prompt ...` must produce the three documents and write no code.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(monkeypatch, tmp_path, client, seen)

    assert main(["run", "--prompt", "unify reach"]) == 0

    assert seen["settings"].implement_code is False
    ledger = seen["kwargs"]["ledger"]
    assert "**Mode:** plan only" in (Path(ledger["run_dir"]) / "status.md").read_text()
    assert not (Path(ledger["run_dir"]) / "diff.patch").exists()


def test_an_empty_corpus_aborts_with_its_actionable_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Proceeding ungrounded would make every downstream artifact fiction. It must be a clean
    error, not a traceback."""
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), [])
    _patch_cli(monkeypatch, tmp_path, client, {})

    assert main(["run", "--prompt", "unify reach"]) == 2
    assert "no ingested spaces" in capsys.readouterr().err


def test_a_misspelled_configuration_flag_is_a_message_and_an_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A configuration problem is something an operator fixes, so it gets a sentence and exit 2.

    `AA_IMPLEMENT_CODE=treu` is parsed by `config._flag`, which raises rather than falling through to
    the default — a run that looks configured and is not is worse than an error. What this asserts is
    the other half of that decision: the raise must reach the operator as the message the exception
    already carries, not as a stack trace, and `main` must not exit 0.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    _patch_cli(monkeypatch, tmp_path, client, {}, extra_env={"AA_IMPLEMENT_CODE": "treu"})

    assert main(["run", "--prompt", "unify reach"]) == 2
    err = capsys.readouterr().err
    assert "AA_IMPLEMENT_CODE must be a boolean" in err
    assert "Traceback" not in err


def test_mode_interactive_is_honoured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--mode` reaches the run: `run --mode interactive` must not run autonomously, which would
    discard the human-in-the-loop guarantee."""
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(monkeypatch, tmp_path, client, seen)

    assert main(["run", "--prompt", "unify reach", "--mode", "interactive"]) == 0
    assert seen["settings"].mode == "interactive"


def test_without_the_flag_the_mode_still_comes_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(monkeypatch, tmp_path, client, seen)
    monkeypatch.setitem(os.environ, "AA_MODE", "interactive")

    assert main(["run", "--prompt", "unify reach"]) == 0
    assert seen["settings"].mode == "interactive"


# --- the Executer's container, owned where the run is owned --------------------------------------
#
# The container is the second resource whose scope is the whole invocation, and it is owned in the
# same place and on the same discipline as the first: `_grounded` holds one Lorekeeper MCP client open
# across every role's grounding search, because one client per agent would spawn one `serve`
# subprocess per agent. A container is the same shape of thing for a sharper reason — it is created,
# not just opened, so nothing else can be trusted to remove it.


def _exploding_roles(settings: Settings) -> RoleNodes:
    """Roles whose architect raises, so the run reaches `_drive_or_halt`'s exception route.

    The raise goes in a role rather than in a gate deliberately, exactly as
    `test_graph_routing.test_an_exception_no_gate_routes_still_produces_a_halt_document` puts it there:
    the gates are the failures the graph *can* route, and this is the one it cannot.
    """

    def explode(task_text_in: str, invocation_state: dict[str, Any]) -> Any:
        raise RuntimeError("Bedrock said no")

    roles = role_nodes(implement=settings.implement_code)
    roles.architect_design = FunctionNode(explode, name="architect_design")
    return roles


def test_an_implementing_run_owns_one_container_around_the_whole_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole wiring in one run: created after `new_run`, before `build_roles`, removed after.

    Every clause is load-bearing. **After `new_run`**, because the container's bind mount is
    `runs/<id>/workspace` and that path does not exist until the run does. **Before `build_roles`**,
    because the Executer is constructed *with* its sandbox and an Agent's sandbox cannot be swapped
    afterwards. **Removed after the graph**, because the Executer builds inside it right up to the run
    report.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    sandbox = _patch_cli(monkeypatch, tmp_path, client, seen, extra_env={"AA_IMPLEMENT_CODE": "1"})

    assert main(["run", "--prompt", "unify reach"]) == 0

    assert (sandbox.entered, sandbox.exited) == (1, 1), "one container per run, and it is removed"
    assert sandbox.opened == [{"implement_code": True, "required": True}]
    assert sandbox.workspace_at_enter, "the workspace it mounts must exist, so: after new_run"
    assert seen["sandbox_entered"] == 1, "the container exists before the roles are built"
    assert seen["sandbox_exited"] == 0, "and is not removed before them either"
    assert (
        seen["kwargs"]["sandbox"] is sandbox.sandbox
    ), "the Executer builds in the run's container"
    assert sandbox.report_at_exit, "teardown happens after the graph, not part-way through it"
    assert sandbox.exit_types == [None], "a completed run tears down with no exception in flight"


def test_the_container_is_removed_when_the_run_halts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The halt path is the one that leaks, so it gets its own test.

    A run that dies inside the graph still had a container created for it, and on a benchmark box that
    runs dozens of trials a leak per failed trial is a real cost. `_drive_or_halt` converts the failure
    to `PipelineHalted` after writing `HALT.md`, so what the lifecycle must see is that exception — not
    a clean close, which would mean the teardown ran somewhere that never learns a run failed.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    sandbox = _patch_cli(
        monkeypatch,
        tmp_path,
        client,
        seen,
        extra_env={"AA_IMPLEMENT_CODE": "1"},
        roles=_exploding_roles,
    )

    assert main(["run", "--prompt", "unify reach"]) == 1

    assert (sandbox.entered, sandbox.exited) == (1, 1)
    assert sandbox.exit_types == [PipelineHalted], "the teardown sees the run's own failure"
    run_dir = Path(seen["kwargs"]["ledger"]["run_dir"])
    assert (run_dir / "HALT.md").is_file(), "and the halt document is still the run's outcome"
    assert not (run_dir / "status.md").exists()


def _failing_executer_roles(settings: Settings) -> RoleNodes:
    """Roles whose *Executer* raises, which is not the run's failure.

    Deliberately the mirror of `_exploding_roles` above: same shape, different node, opposite outcome.
    """
    return role_nodes(
        implement=settings.implement_code,
        executer_raises=RuntimeError("the container went away"),
    )


def test_the_container_is_removed_when_the_executer_fails_and_the_run_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An Executer failure leaves `_run_sandbox` through `else`, and the container is still removed.

    An Executer failure is not an exception out of the graph: `main` returns 0, `status.md` is the
    outcome, and `exit_types == [None]`. The teardown must still run on that branch — otherwise one
    container would leak per failed trial on a benchmark box, invisibly until the box ran out.

    `report_at_exit` is asserted for the same ordering reason the completed-run test asserts it: the
    Executer's container must outlive the graph, and a stage that failed must not shorten that.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    sandbox = _patch_cli(
        monkeypatch,
        tmp_path,
        client,
        seen,
        extra_env={"AA_IMPLEMENT_CODE": "1"},
        roles=_failing_executer_roles,
    )

    assert main(["run", "--prompt", "unify reach"]) == 0

    assert (sandbox.entered, sandbox.exited) == (1, 1), "the container is still removed"
    assert sandbox.exit_types == [
        None
    ], "and now through the no-exception branch, not the raise one"
    assert sandbox.report_at_exit, "teardown still happens after the graph"
    run_dir = Path(seen["kwargs"]["ledger"]["run_dir"])
    assert not (run_dir / "HALT.md").exists()
    status = (run_dir / "status.md").read_text()
    assert "**Build:** not attempted (the integration pass did not finish)" in status
    assert "RuntimeError: the container went away" in status


def test_the_console_does_not_report_a_stage_that_never_finished_as_a_clean_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run whose Executer stage never finished says so on stdout.

    Without the note such a run would print `run complete: <dir>` and return 0 — the same stdout and
    the same exit code as a run that built and tested — so an operator or a script would have to
    parse the report or grep `trace.jsonl` to tell them apart.

    **The exit code stays 0 and that is asserted**, because the run did produce its documents; the
    note is one printed line, taken from the state `run_report` recorded in the ledger rather than
    re-derived.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(
        monkeypatch,
        tmp_path,
        client,
        seen,
        extra_env={"AA_IMPLEMENT_CODE": "1"},
        roles=_failing_executer_roles,
    )

    assert (
        main(["run", "--prompt", "unify reach"]) == 0
    ), "still 0: the spec documents were delivered, and 130 already means the caller stopped it"

    out = capsys.readouterr().out
    assert "run complete:" in out, "the run did complete, and the line that says so is unchanged"
    assert "note: build state: not attempted (the integration pass did not finish)" in out
    assert "see status.md" in out
    ledger = seen["kwargs"]["ledger"]
    assert ledger["build_state"] == "not attempted (the integration pass did not finish)", (
        "the state is recorded where the caller reads it, so the console and the document cannot "
        "disagree about which of the eight states the run was in"
    )


def test_a_clean_implementing_run_prints_nothing_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The other half: a green build adds no line, so the note means something when it appears.

    A note printed on every run is a note nobody reads. `ok` is the only state that prints nothing, and
    a plan-only run — which renders no build line at all — prints nothing either, because the key is
    absent rather than defaulted.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(monkeypatch, tmp_path, client, seen, extra_env={"AA_IMPLEMENT_CODE": "1"})

    assert main(["run", "--prompt", "unify reach"]) == 0

    out = capsys.readouterr().out
    assert "run complete:" in out
    assert "note: build state:" not in out, "an `ok` build says all it needs to by exiting 0"
    assert seen["kwargs"]["ledger"]["build_state"] == "ok"


def test_a_plan_only_run_starts_no_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ "Off is structural" has a usability half: the default run must not need a Docker daemon.

    With `implement_code` false the Executer is not built and the graph has no build stage, so a
    container would be started, paid for and removed with nothing ever run inside it. The lifecycle is
    patched here and never called — asserted as `opened == []` rather than `entered == 0`, because a
    session that was opened and not entered would still have named a container.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    sandbox = _patch_cli(monkeypatch, tmp_path, client, seen)

    assert main(["run", "--prompt", "unify reach"]) == 0

    assert seen["settings"].implement_code is False
    assert sandbox.opened == [] and sandbox.entered == 0, "a plan-only run needs no container"
    assert seen["kwargs"]["sandbox"] is None
    assert (Path(seen["kwargs"]["ledger"]["run_dir"]) / "status.md").is_file()


def test_a_teardown_failure_costs_the_run_a_trace_line_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`docker rm` failing is a cleanup problem. Losing `status.md` over it would be a product one.

    Swallowed and recorded, which is the discipline `activity.py`'s hooks and
    `autonomous_agent/harness/accounting.py::token_log_line` already follow: a run's deliverable must not depend on
    its bookkeeping succeeding. The trace line is the other half — swallowing without recording would
    hide a leaked container from the operator who has to go and remove it.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    sandbox = _patch_cli(
        monkeypatch,
        tmp_path,
        client,
        seen,
        extra_env={"AA_IMPLEMENT_CODE": "1"},
        sandbox=FakeSandboxLifecycle(
            teardown_error=RuntimeError("docker rm: no such container aa-run-x")
        ),
    )

    assert main(["run", "--prompt", "unify reach"]) == 0, "a cleanup failure is not a failed run"

    assert sandbox.exited == 1
    run_dir = Path(seen["kwargs"]["ledger"]["run_dir"])
    assert (run_dir / "status.md").is_file()
    assert not (run_dir / "HALT.md").exists()
    events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    teardown = [event for event in events if event.get("node") == "sandbox"]
    assert [event["phase"] for event in teardown] == ["teardown_failed"]
    assert "no such container" in teardown[0]["detail"]


def test_a_teardown_failure_does_not_mask_the_runs_own_halt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both failures at once, because the swallow must not swallow the wrong one.

    A `finally`-shaped teardown that raises replaces the exception in flight, so a run that halted on
    Bedrock would exit reporting a Docker error and `HALT.md` would name a cause nobody could act on.
    The run's own failure is the one that reaches the operator.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    sandbox = _patch_cli(
        monkeypatch,
        tmp_path,
        client,
        seen,
        extra_env={"AA_IMPLEMENT_CODE": "1"},
        sandbox=FakeSandboxLifecycle(teardown_error=RuntimeError("docker rm failed")),
        roles=_exploding_roles,
    )

    assert main(["run", "--prompt", "unify reach"]) == 1

    assert sandbox.exited == 1
    halt = (Path(seen["kwargs"]["ledger"]["run_dir"]) / "HALT.md").read_text()
    assert "Bedrock said no" in halt
    assert "docker rm failed" not in halt


def test_a_container_that_cannot_be_created_is_an_operator_error_before_anything_is_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The other half of the swallow: *creation* failures are not caught, and must not be.

    No daemon, no image, no container named — those are configuration problems, and the whole value of
    raising them here is that here is before `build_roles` and therefore before the first paid model
    call. `SandboxRequired` (and its `SandboxUnavailable` subclass) is already in `main`'s list of
    things that are a sentence and exit 2 rather than a traceback, so the operator gets the message the
    exception carries and the run has cost nothing.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    sandbox = _patch_cli(
        monkeypatch,
        tmp_path,
        client,
        seen,
        extra_env={"AA_IMPLEMENT_CODE": "1"},
        sandbox=FakeSandboxLifecycle(
            creation_error=SandboxRequired("AA_SANDBOX_IMAGE must name an image")
        ),
    )

    assert main(["run", "--prompt", "unify reach"]) == 2

    err = capsys.readouterr().err
    assert "AA_SANDBOX_IMAGE must name an image" in err
    assert "Traceback" not in err
    assert seen == {}, "the roles were never built, so nothing was spent"
    assert sandbox.exited == 0, "there is nothing to remove: the container was never created"


def test_the_seam_resolves_to_the_lifecycle_roles_sandbox_actually_ships(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one test here that is about the real container lifecycle rather than a stand-in.

    Every other test above replaces `cli._sandbox_lifecycle`, which is what makes them hermetic and
    also what would let the seam rot: a `roles/sandbox.py` that never grew the lifecycle, or grew it
    under a different name or a different signature, would leave all of them green and every real
    implementing run broken at the moment it created its container. So this asserts the two halves the
    fakes cannot — that the symbol exists, and that it accepts exactly the call this adapter makes —
    and then substitutes a session for the call itself, because starting a container is what a test
    must not do.

    `monkeypatch.setattr` raises on a missing attribute, so "the lifecycle is not there yet" fails here
    with that name in the message rather than as an `ImportError` from inside a paid run.
    """
    import inspect

    from autonomous_agent import cli
    from autonomous_agent.ledger import new_run
    from autonomous_agent.roles import sandbox as sandbox_module

    settings = build_settings(tmp_path, implement=True)
    ledger = new_run(settings, "lifecycle")
    workspace = Path(ledger["workspace"])

    # Binding rather than calling: the contract is checked without a container being created.
    inspect.signature(sandbox_module.sandbox_session).bind(
        settings, workspace, run_id="lifecycle", required=True
    )

    recorded: dict[str, Any] = {}

    @contextmanager
    def fake_session(
        settings_in: Settings, workspace_in: Path, *, run_id: str = "", required: bool = True
    ) -> Iterator[None]:
        recorded.update(workspace=workspace_in, run_id=run_id, required=required)
        yield None

    monkeypatch.setattr(sandbox_module, "sandbox_session", fake_session)
    with cli._sandbox_lifecycle(settings, ledger, required=True):
        pass

    assert recorded["workspace"] == workspace, "the container mounts *this* run's workspace"
    assert recorded["run_id"] == "lifecycle", (
        "passed rather than defaulted: the fallback is the workspace's parent directory, which is the "
        "run id only for a workspace `new_run` built"
    )
    assert recorded["required"] is True


def test_a_resumed_implementing_run_gets_its_own_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`resume` replays the graph, so it builds roles and needs the container the replay builds in.

    The two entry points are separate functions and the lifecycle has to be in both; a resume that
    inherited nothing would either build an Executer with no sandbox or reach a `DockerSandbox` naming
    a container the original run already removed.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    sandbox = _patch_cli(monkeypatch, tmp_path, client, seen, extra_env={"AA_IMPLEMENT_CODE": "1"})
    assert main(["run", "--prompt", "unify reach"]) == 0
    run_id = seen["kwargs"]["ledger"]["run_id"]

    assert main(["resume", "--run-id", run_id]) == 0

    assert (sandbox.entered, sandbox.exited) == (2, 2), "the replay opens and closes its own"
    assert seen["kwargs"]["sandbox"] is sandbox.sandbox
    assert sandbox.exit_types == [None, None]


# --- the floor ------------------------------------------------------------------------------------
#
# "A run either completes with `status.md` or halts with `HALT.md`. There is no silent third outcome,
# including for unhandled exceptions" is the hard floor, and `cli._drive_or_halt` is what discharges
# it for every caller of `run_pipeline`. `CancelledError` is a `BaseException`, so `except Exception`
# does not see it — and a cancellation is what an `asyncio.wait_for` around the run raises into the
# awaiting coroutine when the *caller's* clock runs out, which is how `autonomous_agent/harness/abx_harness.py`
# bounds an arm-X trial. `_drive_or_halt` catches the cancellation, writes a `HALT.md` naming
# `run_cancelled`, and re-raises bare so the caller still sees its `TimeoutError`.
#
# The graph's own execution timeout does not raise: `GraphState.should_continue` fails,
# `_execute_graph` sets `Status.FAILED` and returns, and `invoke_async` hands back a
# `GraphResult(status=FAILED)`. `_drive_or_halt` inspects that result, halts with the reason
# `graph_not_completed`, and `main` returns 1; the section at the end of this file covers it.
#
# Catching `CancelledError` is enough and `except BaseException` is not needed, because the first
# Ctrl-C arrives as a `CancelledError` too.


class HangingRole(FunctionNode):
    """A role that never returns, so a cancellation can land while the graph is awaiting it.

    The suspension point has to be inside `invoke_async`, which is why this overrides it rather than
    passing a slow function: `FunctionNode` calls its function *synchronously*, so a stand-in that
    merely slept would block the event loop and could not be cancelled at all. Awaiting is also what a
    real role does here — every one of them is suspended in a Bedrock call for most of its life.

    It waits on an `Event` nothing sets rather than sleeping for a while, so the only clock in the test
    is the test's own and a slow machine cannot turn the assertion into a race.
    """

    def __init__(self, name: str) -> None:
        super().__init__(lambda task_text_in, invocation_state: None, name=name)
        #: Set once the graph is actually suspended in this node, so the test cancels a run that has
        #: reached the await rather than one that has not started.
        self.entered = asyncio.Event()

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        self.entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable: this node exists only to be cancelled")


async def test_a_run_cancelled_from_outside_halts_with_a_reason_naming_the_cancellation(
    tmp_path: Path,
) -> None:
    """A run cancelled mid-graph halts with `HALT.md` naming `run_cancelled`, and re-raises.

    Four things are asserted rather than one, because each is a separate way to get this wrong:

    * `HALT.md` exists and names `run_cancelled` — the halt itself;
    * `run.cancelled()` is **still** true and the caller still saw `TimeoutError` — the cancellation was
      re-raised bare rather than swallowed or wrapped. Swallowing it would make `asyncio.wait_for`
      *return*, and a harness-killed arm-X trial would journal as a scored completion;
    * the work already on disk is named in the artifact trail, which is the whole point of halting at
      all;
    * `status.md` is still absent, because the run did not complete. A cancellation must never buy one.

    Catching `CancelledError` covers the operator route too: the **first** Ctrl-C arrives as a
    `CancelledError` (`asyncio.runners.Runner._on_sigint` cancels the main task and converts the
    re-raised cancellation back to `KeyboardInterrupt` for `main`). The second Ctrl-C raises
    `KeyboardInterrupt` straight from the signal handler and is unprotectable.
    """
    from autonomous_agent.ledger import new_run

    settings = build_settings(tmp_path)
    roles = role_nodes()
    hanging = HangingRole("architect_design")
    # After the Business Agent, so the cancelled run has already produced a real deliverable.
    roles.architect_design = hanging
    seed = Seed(
        prompt="unify reach across the three companies", source="cli", reference="cancelled"
    )
    # The ledger is built here rather than inside `run_pipeline` so the test can put something in it
    # *during* the run: `ledger.json` is written once before the graph starts, so asserting on a field
    # that was there from the beginning would pass whether or not the cancellation path rewrites it.
    ledger = new_run(settings, "cancelled")

    run = asyncio.ensure_future(
        run_pipeline(seed, roles, settings, "cancelled", lambda i: "1", ledger=ledger)
    )
    # Two waits, not one: the first is a barrier (the graph is now suspended inside the role), and only
    # the second is the cancellation. Cancelling on a bare sleep would sometimes hit a run that had not
    # reached the architect and would pass for the wrong reason.
    await asyncio.wait_for(hanging.entered.wait(), timeout=10)
    # Stands in for what `activity.py` accumulates as the run proceeds — the token usage above all.
    ledger["harvested_after_the_run_began"] = 41  # type: ignore[typeddict-unknown-key]
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(run, timeout=0.05)

    assert run.cancelled(), (
        "the cancellation must still leave the task cancelled: the halt is written on the way past and "
        "the `CancelledError` is re-raised bare, so the caller's `TimeoutError` contract is unchanged"
    )
    run_dir = settings.runs_dir / "cancelled"
    assert (run_dir / "requirements.md").is_file(), "the run had already produced a deliverable"
    assert not (run_dir / "status.md").exists(), "the run did not complete, so this is correct"
    # Guarded before it is read, so that a missing document is reported as the sentence naming which
    # half is missing rather than as a raw `FileNotFoundError` traceback.
    assert (run_dir / "HALT.md").is_file(), (
        "a cancelled run must explain itself: no `status.md` and no `HALT.md` is the outcome the "
        "requirements document forbids outright, and it is what this test used to assert"
    )
    halt = (run_dir / "HALT.md").read_text()
    assert halt.startswith(f"# Run halted — {RUN_CANCELLED}"), halt[:200]
    assert "cancelled from outside" in halt
    assert "`CancelledError` was raised into the awaiting frame" in halt
    assert "- requirements: `requirements.md`" in halt, (
        "the artifact trail is the reason this document is worth writing: the work that did happen has "
        "to be findable from it"
    )
    assert (
        "statement that any requirement was met" in halt
    ), "a halt may not read as a verdict on the work — nothing in this pipeline verifies a requirement"
    events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    assert [event for event in events if event.get("node") == "req_gate"], (
        "the run really did get past a gate: this is a cancellation after real work, not a run that "
        "never started"
    )
    cancelled = [event for event in events if event.get("phase") == "cancelled"]
    assert [event["node"] for event in cancelled] == ["pipeline"]
    assert cancelled[0]["reason"] == RUN_CANCELLED
    assert cancelled[0]["error"] == "CancelledError"
    assert cancelled[0]["halt"] == "written"
    assert cancelled[0]["absorbed"] is False, "this one was delivered, not absorbed"
    assert not [event for event in events if event.get("node") in {"escalate", "run_report"}], (
        "a cancellation is not a routed halt and not a completion: neither terminal node ran, and the "
        "trace must not suggest one did"
    )
    assert (
        json.loads((run_dir / "ledger.json").read_text()).get("harvested_after_the_run_began") == 41
    ), (
        "the ledger is rewritten on the cancellation path, and the assertion is on a field added *after* "
        "the run began: it is where `activity.py` accumulates the token usage as each model call "
        "completes, and defect H10 is what a figure that only lands at the end costs — a killed trial "
        "whose spend is inferable from nothing but wall clock"
    )


async def test_a_cancellation_lands_inside_the_executer_frame_and_still_gets_out(
    tmp_path: Path,
) -> None:
    """A cancellation landing inside the Executer's frame is reported as a cancellation.

    `nodes/integration.py` wraps the Executer role and catches every `Exception` out of it. This
    cancels a run while the graph is suspended **inside that frame** — the exact await the catch
    surrounds — and asserts the cancellation still leaves `run_pipeline` uncaught. A widening to
    `BaseException` there would change three things at once: the run would report "the Executer did
    not finish" about a run that was *killed*, `run_report` would write files while the task was
    cancelling, and `asyncio.wait_for` would return a value instead of raising `TimeoutError`, so a
    harness-killed arm-X trial would journal as a scored completion.

    The companion above uses a hanging *architect*, which the frame does not touch. This one has to be
    the Executer, and it has to go through `run_pipeline`, because `_drive_or_halt` is what would see a
    swallowed cancellation as a normal return.

    `HALT.md` is asserted too: one `pipeline`/`cancelled` event, no `executer` event at all, and a
    reason of `run_cancelled` rather than a build line about a stage that was killed rather than
    broken (the other direction is `test_a_caught_executer_failure_is_not_reported_as_a_cancellation`).
    """
    settings = build_settings(tmp_path, implement=True)
    roles = role_nodes(implement=True)
    hanging = HangingRole("integration")
    roles.integration = hanging
    seed = Seed(prompt="unify reach", source="cli", reference="cancelled-executer")

    run = asyncio.ensure_future(
        run_pipeline(seed, roles, settings, "cancelled-executer", lambda i: "1")
    )
    await asyncio.wait_for(hanging.entered.wait(), timeout=10)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(run, timeout=0.05)

    assert run.cancelled(), (
        "the cancellation passed through the Executer frame's `except Exception` — a widening to "
        "`BaseException` would have swallowed it here and nowhere else"
    )
    run_dir = settings.runs_dir / "cancelled-executer"
    assert (run_dir / "tasks.md").is_file(), "the run had already produced its three documents"
    assert not (run_dir / "status.md").exists(), "a killed run did not complete"
    events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    assert [
        e for e in events if e.get("node") == "task_gate"
    ], "the run really reached the Executer"
    assert not [
        e for e in events if e.get("node") == "integration"
    ], "and the frame reported no stage failure, because none happened"
    halt = (run_dir / "HALT.md").read_text()
    assert halt.startswith(f"# Run halted — {RUN_CANCELLED}"), halt[:200]
    assert "did not finish" not in halt, (
        "a cancelled run must not be reported as an Executer stage failure: the stage was killed, not "
        "broken, and `nodes/integration.py`'s report is for the case where the frame caught an `Exception`"
    )
    assert [e["phase"] for e in events if e.get("node") == "pipeline"] == ["cancelled"]
    assert "- tasks: `tasks.md`" in halt, "the three documents it did produce are still findable"


def test_an_implementing_runs_container_is_removed_even_on_a_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other half of the cancellation story: the container goes, whatever else happens.

    `_run_sandbox` catches `BaseException`, so a cancellation removes the container on its way out.
    The two handlers must not be "unified" by trading this `BaseException` for a `CancelledError`,
    because `SystemExit` and a second Ctrl-C also have to leave with the container removed. A container
    leaked per cancelled trial is what a benchmark box would pay for getting that wrong, and it is
    invisible until someone counts them.
    """
    from autonomous_agent import cli
    from autonomous_agent.ledger import new_run

    settings = build_settings(tmp_path, implement=True)
    ledger = new_run(settings, "cancelled-container")
    sandbox = FakeSandboxLifecycle()
    monkeypatch.setattr(cli, "_sandbox_lifecycle", sandbox)

    with pytest.raises(asyncio.CancelledError), cli._run_sandbox(settings, ledger):
        raise asyncio.CancelledError

    assert sandbox.exited == 1, "a cancelled run does not leak its container"
    assert sandbox.exit_types == [
        asyncio.CancelledError
    ], "and the teardown sees what stopped the run"


# --- the three things the cancellation halt must not do -------------------------------------------
#
# Writing `HALT.md` on a cancellation is the easy half. The hard half is everything the
# write must decline to do, and the tests below drive each one through `run_pipeline` rather than
# asserting it of the writer in isolation (`tests/unit/test_terminal_nodes.py` does that): the
# interesting cases are all about *when* the cancellation lands relative to the graph's own writes,
# which is a property of the entry point and not of the function.
#
# `ScriptedGraph` is used instead of a real graph for these, deliberately. Aiming a cancellation at the
# instant after `run_report` has written `status.md` is possible with a real graph — an
# `AfterMultiAgentInvocationEvent` callback does it — but it means a test reaching into SDK
# internals, and `docs/operator-guide.md` is explicit that the two modules doing that are what force
# the `strands-agents` version pin. A stand-in for the graph object costs nothing and adds no third
# dependency on a version.


class ScriptedGraph:
    """A stand-in for the built graph, so a cancellation can be aimed at an exact instant.

    `before` runs *inside* `invoke_async` before the hang, which is what makes it a faithful stand-in
    for "a terminal node has already written its document and the invocation has not returned yet".

    `absorb` is the other shape, and it is the SDK's: `Graph._execute_nodes_parallel` fans nodes out as
    tasks and ends on `asyncio.gather(*tasks, return_exceptions=True)`, so a `CancelledError` raised
    inside a node is swallowed there and the graph reports `COMPLETED` with the node missing from
    `execution_order`. This stand-in swallows the cancellation and
    returns a COMPLETED result **without** calling `uncancel()`, which is the same bookkeeping the
    gather leaves behind, and is what `_drive_or_halt`'s `cancelling()` check is there to notice.
    """

    def __init__(
        self,
        ledger: RunLedger,
        *,
        before: Callable[[], None] | None = None,
        absorb: bool = False,
    ) -> None:
        self.ledger = ledger
        self.before = before
        self.absorb = absorb
        self.entered = asyncio.Event()
        self.prompts: list[Any] = []

    async def invoke_async(self, prompt: Any, invocation_state: Any = None) -> Any:
        from strands.multiagent.base import Status

        self.prompts.append(prompt)
        if self.before is not None:
            self.before()
        self.entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if not self.absorb:
                raise
            # Swallowed, and no `uncancel()`: the request stays pending on the task, which is the only
            # thing left for the frame above to see.
            return SimpleNamespace(status=Status.COMPLETED, results={}, execution_order=[])
        raise AssertionError("unreachable: this graph exists only to be cancelled")


async def _cancel_a_scripted_run(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    run_id: str,
    **scripted: Any,
) -> tuple[Path, ScriptedGraph, BaseException | None]:
    """Drive `run_pipeline` against a `ScriptedGraph`, cancel it once it is suspended, return the facts.

    The two-wait pattern the `HangingRole` tests use, for the same anti-race reason: the first wait is a
    barrier and only the second is the cancellation.
    """
    from autonomous_agent import cli
    from autonomous_agent.ledger import new_run

    ledger = new_run(settings, run_id)
    graph = ScriptedGraph(ledger, **scripted)
    monkeypatch.setattr(cli, "build_graph", lambda roles, ledger_in, settings_in: graph)
    seed = Seed(prompt="unify reach", source="cli", reference=run_id)
    run = asyncio.ensure_future(
        run_pipeline(seed, role_nodes(), settings, run_id, lambda i: "1", ledger=ledger)
    )
    await asyncio.wait_for(graph.entered.wait(), timeout=10)
    seen: BaseException | None = None
    try:
        await asyncio.wait_for(run, timeout=0.05)
    except BaseException as exc:  # noqa: BLE001 - the caller's contract is one of the assertions
        seen = exc
    return Path(ledger["run_dir"]), graph, seen


async def test_a_cancellation_absorbed_by_the_graph_still_halts_and_still_reaches_the_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The absorbed cancellation: the graph says COMPLETED, and the run did not complete.

    Without the halt this case would produce **a document claiming a completed run for a cancelled
    one**. It is reachable because the SDK absorbs a `CancelledError` raised inside a node
    (`asyncio.gather(..., return_exceptions=True)` in `Graph._execute_nodes_parallel`), so an
    absorbed *external* cancellation is a shape the entry point has to survive.

    Two assertions, and they are the two halves of "did not complete":

    * the run directory gets the `run_cancelled` halt, with `absorbed` true in the trace so a reader can
      tell this from the delivered case — they are the same outcome reached two different ways, and one
      of them means the SDK ate an exception;
    * the caller still sees `TimeoutError`. That is not decoration: swallowing the cancellation here is
      exactly what the SDK just did, and repeating it would make `asyncio.wait_for` **return**, so a
      harness-killed arm-X trial would journal as a scored completion at whatever it had spent.

    The mechanism is `asyncio.current_task().cancelling()`, compared against its value before the graph
    ran. Its bound is stated in `cli._drive_or_halt` and is real: an absorber that also calls
    `uncancel()` puts the count back and is invisible here.
    """
    settings = build_settings(tmp_path)
    run_dir, _, seen = await _cancel_a_scripted_run(monkeypatch, settings, "absorbed", absorb=True)

    assert isinstance(seen, TimeoutError), (
        f"the caller must still observe the cancellation, and saw {seen!r}: a swallowed one makes "
        f"`asyncio.wait_for` return the ledger, which is a killed trial journalled as a completion"
    )
    halt = (run_dir / "HALT.md").read_text()
    assert halt.startswith(f"# Run halted — {RUN_CANCELLED}"), halt[:200]
    assert "absorbed somewhere below the entry point" in halt
    assert not (run_dir / "status.md").exists(), (
        "the graph reported COMPLETED, but nothing in this run wrote a report — and the fix must not "
        "invent one to match the status it was handed"
    )
    events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    cancelled = [e for e in events if e.get("phase") == "cancelled"]
    assert len(cancelled) == 1, cancelled
    assert cancelled[0]["absorbed"] is True, "the two routes to the same halt stay distinguishable"
    assert cancelled[0]["error"] is None, (
        "`null` rather than a type name, because no exception reached the entry point: that is the "
        "whole difference between this case and the delivered one"
    )
    assert cancelled[0]["halt"] == "written"


async def test_a_cancellation_after_status_md_leaves_the_completed_report_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exactly one terminal artifact, order one: `status.md` first, then the cancellation.

    The window is real rather than theoretical — the graph is still awaiting work (its
    `AfterMultiAgentInvocationEvent` hooks, the node fan-out's `gather`) after `run_report`'s
    synchronous body has returned — and a cancellation landing in it must not put a `HALT.md` beside a
    report that is *true*. The run completed; the document says so; the cancellation arrived afterwards
    and is recorded in the trace, which is where a second, contradicting document would have been the
    wrong answer.
    """
    from autonomous_agent.ledger import write_artifact

    settings = build_settings(tmp_path)
    report = "# Run status — `late-cancel`\n\nthis run finished\n"
    run_dir, _, seen = await _cancel_a_scripted_run(
        monkeypatch,
        settings,
        "late-cancel",
        before=lambda: write_artifact(
            {"run_dir": str(settings.runs_dir / "late-cancel")},  # type: ignore[typeddict-item]
            "status.md",
            report,
        ),
    )

    assert isinstance(seen, TimeoutError)
    assert not (run_dir / "HALT.md").exists(), (
        "a run that already reported must not also halt: two terminal documents leave a reader "
        "choosing which one is the run's outcome"
    )
    assert (run_dir / "status.md").read_text() == report, "and the report is untouched"
    events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    cancelled = [e for e in events if e.get("phase") == "cancelled"]
    assert (
        len(cancelled) == 1
    ), "the cancellation is still recorded — in the trace, not in a document"
    assert cancelled[0]["halt"] == "declined"
    assert cancelled[0]["existing"] == "status.md", (
        "`declined` and `failed` look identical on disk and mean opposite things, so the event names "
        "which artifact stopped the write"
    )


async def test_a_cancellation_does_not_overwrite_a_routed_halt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exactly one terminal artifact, order two: `escalate`'s `HALT.md` first, then the cancellation.

    This is the destructive case and the reason the check exists at all. `escalate` writes the gate's
    own reason — `design_rejected`, `tasks_rejected`, `blocked_requirements` — and that explanation
    cannot be reconstructed from anything else in the run directory. Replacing it with the vaguest of
    the seven reasons would turn a run that had told a human exactly what to fix into one that says only
    that somebody stopped it.
    """
    from autonomous_agent.ledger import write_artifact

    settings = build_settings(tmp_path)
    routed = "# Run halted — design_rejected\n\n## Why\n\nrequirement 3 is uncovered\n"
    run_dir, _, seen = await _cancel_a_scripted_run(
        monkeypatch,
        settings,
        "routed-halt",
        before=lambda: write_artifact(
            {"run_dir": str(settings.runs_dir / "routed-halt")},  # type: ignore[typeddict-item]
            "HALT.md",
            routed,
        ),
    )

    assert isinstance(seen, TimeoutError)
    assert (run_dir / "HALT.md").read_text() == routed, (
        "byte for byte: the gate that made the decision is the thing that names it, and a cancellation "
        "arriving afterwards knows nothing about that decision"
    )
    events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    cancelled = [e for e in events if e.get("phase") == "cancelled"]
    assert [e["existing"] for e in cancelled] == ["HALT.md"]
    assert [e["halt"] for e in cancelled] == ["declined"]


async def test_a_caught_executer_failure_is_not_reported_as_a_cancellation(tmp_path: Path) -> None:
    """A caught Executer failure is not reported as a cancellation.

    `nodes/integration.py` catches every `Exception` out of the Executer and returns a report saying the
    stage did not finish; `_drive_or_halt` catches `CancelledError` and halts. A single handler
    written to cover both — `except BaseException` in either place — would make each of these outcomes
    wear the other's clothes, and only one of the two is loud: a run reported as cancelled when the
    Executer failed loses the stage's reason, and a run reported as an Executer failure when it was
    killed claims a stage verdict that nobody produced.

    So this asserts the failure route end to end and the *absence* of every cancellation trace of it:
    `run_pipeline` returns normally, `status.md` is written, and no `HALT.md` and no `pipeline` event
    exist anywhere in the run.
    """
    settings = build_settings(tmp_path, implement=True)
    roles = role_nodes(implement=True, executer_raises=RuntimeError("mvn is not on the PATH"))
    seed = Seed(prompt="unify reach", source="cli", reference="executer-failed")

    ledger = await run_pipeline(seed, roles, settings, "executer-failed", lambda i: "1")

    run_dir = Path(ledger["run_dir"])
    assert not (run_dir / "HALT.md").exists(), (
        "a caught Executer failure is reported, not halted: that is defect 20 candidate 4, and a "
        "cancellation handler must not have widened its way into this path"
    )
    status = (run_dir / "status.md").read_text()
    assert "the integration pass did not finish" in status
    assert RUN_CANCELLED not in status, "nobody cancelled this run"
    events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    assert [e["phase"] for e in events if e.get("node") == "integration"] == ["unfinished"]
    assert not [e for e in events if e.get("phase") == "cancelled"], (
        "and nothing recorded a cancellation, because there was none: `RuntimeError` is an `Exception`, "
        "which is the whole basis of the split"
    )
    assert not [e for e in events if e.get("node") == "pipeline"], (
        "and nothing recorded a skipped node either (2026-08-19, defect 25). The Executer frame "
        "substitutes a **completed** node result, so `executer` is in `execution_order` and the route is "
        "whole — a caught stage failure is a reported run, not an incomplete one, and the route check must "
        "not start relabelling it"
    )


async def test_a_cancelled_resume_halts_in_the_original_run_directory(tmp_path: Path) -> None:
    """`resume_pipeline` shares `_drive_or_halt`, and the halt lands in the original run directory.

    A resume replays the graph against the rehydrated ledger, so the halt has to land in the original
    run directory rather than in a second one — the same property
    `test_a_resumed_run_re_runs_each_role_once_into_the_original_artifacts_directory` asserts for the
    happy path.
    """
    settings = build_settings(tmp_path)
    seed = Seed(prompt="unify reach", source="cli", reference="resumed-cancel")
    first = await run_pipeline(seed, role_nodes(), settings, "resumed-cancel", lambda i: "1")
    run_dir = Path(first["run_dir"])
    # The first run completed, so its report is here — and it is **removed** so that the cancelled resume
    # below can write a halt at all: the exactly-one check sees `status.md` and declines. The declining
    # behaviour is pinned by `test_a_cancelled_resume_declines_beside_a_completed_report` below, and what a
    # real cancel-then-resume leaves — **one** terminal document, with the halt moved to
    # `HALT.superseded.md` — by `test_a_resume_that_completes_supersedes_the_cancellation_it_replaced`.
    assert (run_dir / "status.md").is_file()
    (run_dir / "status.md").unlink()

    roles = role_nodes()
    hanging = HangingRole("developer")
    roles.developer = hanging
    run = asyncio.ensure_future(resume_pipeline("resumed-cancel", roles, settings, lambda i: "1"))
    await asyncio.wait_for(hanging.entered.wait(), timeout=10)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(run, timeout=0.05)

    assert run.cancelled()
    assert (run_dir / "HALT.md").read_text().startswith(f"# Run halted — {RUN_CANCELLED}")
    assert sorted(p.name for p in settings.runs_dir.iterdir()) == [
        "resumed-cancel"
    ], "the replay is the same run: a cancelled resume must not leave a second run directory behind"
    assert sorted(p.name for p in settings.artifacts_dir.iterdir()) == [
        Path(first["artifacts_dir"]).name
    ]


class SelfCancellingGraph:
    """A graph that requests its own cancellation, swallows it, and returns COMPLETED.

    The same bookkeeping the SDK's `asyncio.gather(..., return_exceptions=True)` leaves behind — the
    request stays pending on the task because nothing calls `uncancel()` — but reached without a second
    task, so `_drive_or_halt` can be awaited directly and the `CancelledError` it raises can be read. That
    is the only way to see the *message*, since `asyncio.wait_for` replaces it with `TimeoutError`.
    """

    def __init__(self, before: Callable[[], None] | None = None) -> None:
        self.before = before

    async def invoke_async(self, prompt: Any, invocation_state: Any = None) -> Any:
        from strands.multiagent.base import Status

        if self.before is not None:
            self.before()
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            pass
        return SimpleNamespace(status=Status.COMPLETED, results={}, execution_order=[])


async def test_the_absorbed_branch_does_not_promise_a_halt_it_declined_to_write(
    tmp_path: Path,
) -> None:
    """The caller-facing message names `HALT.md` only when the halt was written.

    `_halt_on_cancellation` words the fresh `CancelledError` from `write_cancellation_halt`'s return
    value. On the absorbed route the branch is only reached after `drive()` returned, which means a
    terminal node ran, which means the halt **declines** in favour of the document already there.

    Both shapes are driven, because wording it from the return value has to be right in both directions.
    """
    from autonomous_agent import cli
    from autonomous_agent.ledger import new_run, write_artifact

    settings = build_settings(tmp_path)

    declined = new_run(settings, "absorbed-declined")
    report = "# Run status — `absorbed-declined`\n\nthis run finished\n"
    with pytest.raises(asyncio.CancelledError) as caught:
        await cli._drive_or_halt(
            SelfCancellingGraph(lambda: write_artifact(declined, "status.md", report)),
            "p",
            declined,
            lambda i: "1",
        )
    message = str(caught.value)
    assert RUN_CANCELLED in message
    assert "see HALT.md" not in message, (
        "no HALT.md was written — the terminal document already there is what stopped it, and the "
        "sentence has to say so rather than point at a file that does not exist"
    )
    assert "a terminal document was already present" in message
    assert not (Path(declined["run_dir"]) / "HALT.md").exists()
    assert (Path(declined["run_dir"]) / "status.md").read_text() == report
    events = [
        json.loads(line)
        for line in (Path(declined["run_dir"]) / "trace.jsonl").read_text().splitlines()
    ]
    cancelled = [e for e in events if e.get("phase") == "cancelled"]
    assert [(e["absorbed"], e["halt"]) for e in cancelled] == [
        (True, "declined")
    ], "the cancellation is recorded — in the trace, which is the only record on this route"

    wrote = new_run(settings, "absorbed-written")
    with pytest.raises(asyncio.CancelledError) as caught_written:
        await cli._drive_or_halt(SelfCancellingGraph(), "p", wrote, lambda i: "1")
    assert f"see HALT.md in {wrote['run_dir']}" in str(caught_written.value)
    assert (Path(wrote["run_dir"]) / "HALT.md").is_file(), "and here the promise is kept"


async def test_a_cancelled_resume_declines_beside_a_completed_report(tmp_path: Path) -> None:
    """A cancelled resume declines beside a completed run's report.

    A resume replays into the same run directory, so the completed run's `status.md` is still there. The
    cancellation halt therefore **declines** — which is the wanted behaviour, since replacing a finished
    run's whole report with "cancelled" is the loss this check exists to prevent — and the cancellation is
    recorded only in the trace.
    """
    settings = build_settings(tmp_path)
    seed = Seed(prompt="unify reach", source="cli", reference="declining-resume")
    first = await run_pipeline(seed, role_nodes(), settings, "declining-resume", lambda i: "1")
    run_dir = Path(first["run_dir"])
    report = (run_dir / "status.md").read_text()

    roles = role_nodes()
    hanging = HangingRole("developer")
    roles.developer = hanging
    run = asyncio.ensure_future(resume_pipeline("declining-resume", roles, settings, lambda i: "1"))
    await asyncio.wait_for(hanging.entered.wait(), timeout=10)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(run, timeout=0.05)

    assert run.cancelled()
    assert not (run_dir / "HALT.md").exists(), (
        "the replay's cancellation must not replace the first run's report with a halt — the report is "
        "true about a run that finished"
    )
    assert (run_dir / "status.md").read_text() == report, "and it is untouched"
    events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    cancelled = [e for e in events if e.get("phase") == "cancelled"]
    assert [e["halt"] for e in cancelled] == ["declined"]
    assert cancelled[0]["existing"] == "status.md"


async def test_a_resume_that_completes_supersedes_the_cancellation_it_replaced(
    tmp_path: Path,
) -> None:
    """The first order — cancel, then resume — end to end: one document describes the outcome.

    Exactly one document describes the run's outcome, with the earlier attempt still
    discoverable three ways: the halt is **moved**, not deleted, so its own prose and artifact trail
    survive byte-for-byte; `status.md` says the run halted, names the reason and names the file; and
    `trace.jsonl` carries the move. Driven through `resume_pipeline` rather than by calling the node,
    because the route that produces this is a real resume of a real cancelled run — which is what
    `main`'s own cancellation message invites the operator to do.
    """
    from autonomous_agent.ledger import new_run
    from autonomous_agent.nodes.terminal import (
        EARLIER_HALT_PHASE,
        SUPERSEDED_HALT,
        terminal_artifact_written,
    )

    settings = build_settings(tmp_path)
    seed = Seed(prompt="unify reach", source="cli", reference="both-docs")
    roles = role_nodes()
    hanging = HangingRole("developer")
    roles.developer = hanging
    ledger = new_run(settings, "both-docs")
    run = asyncio.ensure_future(
        run_pipeline(seed, roles, settings, "both-docs", lambda i: "1", ledger=ledger)
    )
    await asyncio.wait_for(hanging.entered.wait(), timeout=10)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(run, timeout=0.05)
    run_dir = Path(ledger["run_dir"])
    halted = (run_dir / "HALT.md").read_text()
    assert halted.startswith(f"# Run halted — {RUN_CANCELLED}")
    assert "no later role, no build, no `status.md`" in halted

    await resume_pipeline("both-docs", role_nodes(), settings, lambda i: "1")

    assert (run_dir / "status.md").is_file(), "the replay completed"
    assert not (run_dir / "HALT.md").exists(), (
        "and the stale halt is no longer a terminal document — a reader of this directory is not left "
        "choosing between two"
    )
    assert (run_dir / SUPERSEDED_HALT).read_text() == halted, (
        "moved rather than deleted, byte for byte: the cancellation is a real fact about this run and "
        "the only place its artifact trail is written down"
    )
    assert terminal_artifact_written(ledger) == "status.md"

    status = (run_dir / "status.md").read_text()
    assert (
        f"reason `{RUN_CANCELLED}`" in status
    ), "the report names what it superseded, from the halt"
    assert SUPERSEDED_HALT in status, "and where the document went"
    events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    moved = [e for e in events if e.get("phase") == EARLIER_HALT_PHASE]
    assert [(e["outcome"], e["reason"], e["moved_to"]) for e in moved] == [
        ("superseded", RUN_CANCELLED, SUPERSEDED_HALT)
    ]
    assert [e["phase"] for e in events if e.get("node") == "pipeline"] == [
        "cancelled"
    ], "and the cancellation's own event is untouched: superseding a document is not un-recording it"


async def test_a_resume_that_completes_never_erases_a_gates_routed_halt(tmp_path: Path) -> None:
    """The half that must not fire, driven end to end through the one route that reaches it.

    First attempt: two requirements, a design covering one, so `design_gate` refuses and `escalate`
    writes `HALT.md` with `design_rejected` and the gate's own explanation. Second attempt: a design and
    a plan that cover both, so the run completes. A completion of a later attempt says **nothing** about
    whether the human acted on the gate's verdict, and that verdict's explanation exists in no other
    file — so the halt stays, and `status.md` says why the directory holds two documents rather than
    leaving a reader to guess which is authoritative.

    This is the case that makes supersession a per-reason decision rather than "a resume clears the run
    directory". The enumeration behind it is asserted in `tests/unit/test_terminal_nodes.py`; what this
    adds is that the routed path really does reach `run_report` with the halt still there.
    """
    from tests.integration.test_graph_routing import design, requirements, story, task, task_plan

    settings = build_settings(tmp_path)
    seed = Seed(prompt="unify reach", source="cli", reference="routed-halt")
    two = requirements("R1", "R2")
    first = await run_pipeline(
        seed,
        role_nodes(business=two, design_payload=design(story("S1", ["R1"]))),
        settings,
        "routed-halt",
        lambda i: "1",
    )
    run_dir = Path(first["run_dir"])
    refused = (run_dir / "HALT.md").read_text()
    assert refused.startswith("# Run halted — design_rejected")

    await resume_pipeline(
        "routed-halt",
        role_nodes(
            business=two,
            design_payload=design(story("S1", ["R1"]), story("S2", ["R2"])),
            plan=task_plan(task("T1", ["R1"]), task("T2", ["R2"])),
        ),
        settings,
        lambda i: "1",
    )

    assert (run_dir / "status.md").is_file(), "the replay completed"
    assert (run_dir / "HALT.md").read_text() == refused, (
        "and the gate's own verdict is untouched: a human is meant to act on it, and nothing here knows "
        "whether they have"
    )
    assert not (run_dir / "HALT.superseded.md").exists(), "nothing was moved anywhere"
    status = (run_dir / "status.md").read_text()
    assert "kept, deliberately" in status
    assert "names `design_rejected`" in status
    assert "two documents on purpose" in status
    events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    assert [(e["outcome"], e["reason"]) for e in events if e.get("phase") == "earlier_halt"] == [
        ("kept", "design_rejected")
    ]


async def test_the_reverse_order_supersedes_nothing_and_leaves_the_report_alone(
    tmp_path: Path,
) -> None:
    """The other order — complete, then cancel the resume — where supersession must do nothing at all.

    The mechanism lives inside `run_report`, so a resume that never reaches that node cannot move
    anything, and this asserts it structurally rather than by inspection: the completed run's `status.md`
    is byte-identical afterwards, no `HALT.superseded.md` exists, and there is **no** `earlier_halt` event
    in the whole log. That last one is the load-bearing assertion — a supersession that fired on the way
    past would have moved a document belonging to the attempt that was still the only completed one.

    `test_a_cancelled_resume_declines_beside_a_completed_report` above owns the cancellation half of this
    shape (the halt declines, the report survives); this one owns the supersession half, and they are
    separate tests because they would fail for opposite reasons.
    """
    settings = build_settings(tmp_path)
    seed = Seed(prompt="unify reach", source="cli", reference="reverse-order")
    first = await run_pipeline(seed, role_nodes(), settings, "reverse-order", lambda i: "1")
    run_dir = Path(first["run_dir"])
    report = (run_dir / "status.md").read_text()

    roles = role_nodes()
    hanging = HangingRole("developer")
    roles.developer = hanging
    run = asyncio.ensure_future(resume_pipeline("reverse-order", roles, settings, lambda i: "1"))
    await asyncio.wait_for(hanging.entered.wait(), timeout=10)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(run, timeout=0.05)

    assert run.cancelled()
    assert (run_dir / "status.md").read_text() == report, "the completed run's report is untouched"
    assert not (run_dir / "HALT.superseded.md").exists()
    assert not (run_dir / "HALT.md").exists(), "the cancellation declined, as its own test asserts"
    events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    assert not [
        e for e in events if e.get("phase") == "earlier_halt"
    ], "run_report never ran on the resume, so nothing could have been superseded — and nothing was"
    assert [e["phase"] for e in events if e.get("node") == "pipeline"] == ["cancelled"]


async def test_a_cancellation_before_the_run_starts_has_nothing_to_explain(tmp_path: Path) -> None:
    """The stated bound: cancelled before `new_run`, and there is no run to write into.

    The task is cancelled before its coroutine takes a single step, so `run_pipeline`'s body never runs:
    no run directory, no ledger, nothing spent, and nothing for a `HALT.md` to be relative to. A
    cancellation that arrives one step later — after `new_run` — does get its halt, which is what every
    other test here drives.

    The bound is narrower than "a cancellation before the run starts leaves no run directory". This
    shape needs `run_pipeline` to own `new_run`, which happens only when no ledger is injected. On the
    real CLI path `_run_command`'s `go()` calls `new_run` **before** `asyncio.run`, so a SIGINT landing
    in that window leaves `runs/<id>/` holding the empty `shared/` and `workspace/` and nothing else:
    no `ledger.json`, no `trace.jsonl`, no terminal artifact. Both shapes are asserted below.
    """
    settings = build_settings(tmp_path)
    seed = Seed(prompt="unify reach", source="cli", reference="stillborn")

    run = asyncio.ensure_future(
        run_pipeline(seed, role_nodes(), settings, "stillborn", lambda i: "1")
    )
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert not (settings.runs_dir / "stillborn").exists(), (
        "nothing ran, so there is nothing to explain and nowhere to explain it: the guarantee is about "
        "runs that started"
    )

    # The CLI's own ordering, pinned beside it: `new_run` runs before the coroutine does, so the
    # directory exists and is empty apart from the two directories it created (`workspace/` and
    # `shared/`). This is what an operator finds after a Ctrl-C in that window.
    from autonomous_agent.ledger import new_run

    ledger = new_run(settings, "cli-shaped")
    started = asyncio.ensure_future(
        run_pipeline(seed, role_nodes(), settings, "cli-shaped", lambda i: "1", ledger=ledger)
    )
    started.cancel()
    with pytest.raises(asyncio.CancelledError):
        await started
    run_dir = settings.runs_dir / "cli-shaped"
    assert run_dir.is_dir(), "the CLI creates the run directory before the coroutine takes a step"
    assert sorted(p.name for p in run_dir.iterdir()) == ["shared", "workspace"], (
        "so this window leaves a directory with nothing in it that says why — narrower than the bound "
        "above, and the reason that bound must not be quoted without its condition"
    )


@pytest.mark.parametrize(
    "raised",
    # The `CancelledError` case is first on purpose: an uncaught `KeyboardInterrupt` out of `main` is a
    # *session* interrupt for pytest, so if this ever regresses the second case aborts the run rather
    # than reporting a failure, and only the first one leaves a readable "FAILED" line behind.
    [asyncio.CancelledError(), KeyboardInterrupt()],
    ids=["absorbed-cancellation", "first-ctrl-c"],
)
def test_the_cli_reports_a_cancelled_run_instead_of_a_traceback(
    raised: BaseException, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`main`'s stated contract is "an actionable message plus a non-zero exit, never a traceback".

    That holds for a cancelled run: neither `KeyboardInterrupt` nor `CancelledError` ends in a stack
    trace. Both spellings arrive at this frame — the first Ctrl-C
    reaches `_drive_or_halt` as a `CancelledError` and `asyncio.run` converts the re-raised cancellation
    back to `KeyboardInterrupt` for `main`, while the absorbed-cancellation branch raises a
    `CancelledError` no signal handler will convert — so both are asserted.

    The exit code is 130, the shell's convention for SIGINT (128 + 2), and it is deliberately distinct
    from the 1 a halted run returns and the 2 an operator error returns: a script driving this needs to
    tell "I stopped it" from "it stopped itself".
    """
    from autonomous_agent import cli

    def boom(prompt: str, mode: str | None) -> int:
        raise raised

    monkeypatch.setattr(cli, "_run_command", boom)

    assert main(["run", "--prompt", "unify reach"]) == 130, type(raised).__name__

    err = capsys.readouterr().err
    assert "error: cancelled" in err
    assert RUN_CANCELLED in err
    assert "Traceback" not in err


# --- the graph that returns without completing ----------------------------------------------------
#
# The product's own whole-graph budget (`AA_EXECUTION_TIMEOUT`, handed to `set_execution_timeout` in
# `graph.py`) does not raise: `GraphState.should_continue` fails, `Graph._execute_graph` sets
# `Status.FAILED` and returns, and `invoke_async` hands back `GraphResult(status=FAILED)`. Without a
# check of that result `_run_command` would print `run complete: <dir>` and exit 0 over a run
# directory holding no terminal document at all.
#
# The budget used here is **0**, which trips `should_continue` on its very first check — before any node
# runs — so the real graph and the real timeout are exercised with no sleeping at all. One test keeps the
# 1 s / awaiting-role shape as well, because "one node ran and the rest did not" is the shape a paid run
# would actually be in and the empty case cannot show that the executed list is real.
#
# `autonomous_agent/harness/abx_harness.py` drives `cli.drive()` directly rather than `run_pipeline`, so it never
# reaches `_drive_or_halt`.


def _budget_settings(tmp_path: Path, *, budget_s: int = 0, implement: bool = False) -> Settings:
    """`build_settings` with the graph's own budget replaced. `0` fails the very first limit check."""
    return replace(
        build_settings(tmp_path, implement=implement), execution_timeout_seconds=budget_s
    )


class AwaitingRole(FunctionNode):
    """A role that awaits past the budget, so the graph gives up at the *next* batch boundary.

    `FunctionNode` calls its function synchronously, so a stand-in that merely slept would block the event
    loop; the await has to be inside `invoke_async`, which is also where a real role spends its life. The
    delay is the only clock in the one test that uses it, and it is deliberately the shape a paid run is in
    — some nodes ran, the rest never started — which a budget of 0 cannot produce.
    """

    def __init__(self, name: str, payload: Any, delay: float) -> None:
        self.payload = payload
        self.calls = 0
        self.delay = delay
        super().__init__(lambda task_text_in, invocation_state: payload, name=name)

    async def invoke_async(self, task: Any, invocation_state: Any = None, **kwargs: Any) -> Any:
        self.calls += 1
        await asyncio.sleep(self.delay)
        return await super().invoke_async(task, invocation_state, **kwargs)


async def test_the_graphs_own_budget_returns_a_failed_result_instead_of_raising(
    tmp_path: Path,
) -> None:
    """The real graph's `set_execution_timeout` does not raise; it returns a FAILED result.

    This is a **characterisation test of the SDK**, not of this repo: no `try/except` anywhere can
    catch a function that returns, so the check is in `cli.py`. If a future `strands-agents` starts
    raising here, this test fails and says so.
    """
    settings = _budget_settings(tmp_path)
    ledger = new_run(settings, "budget-0")
    roles = role_nodes()
    graph = build_graph(roles, ledger, settings)

    result = await graph.invoke_async("unify reach", invocation_state=ledger)

    assert result.status is Status.FAILED, "the graph reports failure..."
    assert result.failed_nodes == 0, "...with no node having failed: it stopped at its own limit"
    assert [
        node.node_id for node in result.execution_order
    ] == [], "a budget of 0 stops before node one"
    assert roles.business.calls == 0
    assert not (Path(ledger["run_dir"]) / "status.md").exists()
    assert not (Path(ledger["run_dir"]) / "HALT.md").exists(), (
        "and no node wrote a terminal document, because no node ran — the graph alone leaves the "
        "requirements document's floor broken, which is why the CLI has to inspect the result"
    )


async def test_a_graph_that_returns_without_completing_halts_instead_of_returning(
    tmp_path: Path,
) -> None:
    """`run_pipeline` raises for a graph that gave up on its budget, and one honest halt lands.

    The directory holds exactly one terminal document, the reason is in `HALT.md`, in the trace event
    and in the exception's message, and the executed node list records how far the run got.
    """
    settings = _budget_settings(tmp_path)
    ledger = new_run(settings, "budget-halt")
    seed = Seed(prompt="unify reach", source="cli", reference="budget-halt")

    with pytest.raises(RunNotCompleted) as caught:
        await run_pipeline(
            seed, role_nodes(), settings, "budget-halt", lambda i: "1", ledger=ledger
        )

    run_dir = Path(ledger["run_dir"])
    message = str(caught.value)
    assert GRAPH_NOT_COMPLETED in message
    assert "raised nothing" in message
    assert f"see HALT.md in {run_dir}" in message
    assert caught.value.reason == GRAPH_NOT_COMPLETED

    assert (run_dir / "HALT.md").is_file()
    assert not (
        run_dir / "status.md"
    ).exists(), "exactly one terminal artifact, and it is the true one"
    halt = (run_dir / "HALT.md").read_text()
    assert f"# Run halted — {GRAPH_NOT_COMPLETED}" in halt
    assert "**0 s**" in halt, "the declared budget, which is the number an operator would change"

    event = next(e for e in read_trace(ledger) if e["phase"] == "not_completed")
    assert (event["reason"], event["stop"], event["halt"]) == (
        GRAPH_NOT_COMPLETED,
        "limit",
        "written",
    )
    assert (event["status"], event["failed_nodes"], event["budget_s"]) == ("failed", 0, 0)
    assert event["contradiction"] is False
    assert (run_dir / "ledger.json").is_file(), (
        "and the ledger is persisted, because it is where the token usage of everything that did run is "
        "accumulated — a figure harvested only at the end is lost by any failure before the end (H10)"
    )


async def test_a_budget_reached_part_way_records_which_nodes_had_run(tmp_path: Path) -> None:
    """The shape a paid run would be in: some nodes ran, the rest never started, and the halt says which.

    A budget of 0 cannot show this — it stops before node one — and "how far did it get" is the first
    question about a run that burned a real budget. `1 s` against a `1.05 s` await is the cheapest way to
    reach a batch boundary with work behind it; the graph checks its limit *between* batches, so the
    business node completes and `req_gate` never starts.
    """
    settings = _budget_settings(tmp_path, budget_s=1)
    ledger = new_run(settings, "budget-partway")
    roles = role_nodes()
    roles.business = AwaitingRole("business", VALIDATED, 1.05)
    seed = Seed(prompt="unify reach", source="cli", reference="budget-partway")

    with pytest.raises(RunNotCompleted):
        await run_pipeline(seed, roles, settings, "budget-partway", lambda i: "1", ledger=ledger)

    halt = (Path(ledger["run_dir"]) / "HALT.md").read_text()
    assert "Nodes that ran, in order: `business`" in halt
    assert "no later role, no build, no `status.md`" in halt
    event = next(e for e in read_trace(ledger) if e["phase"] == "not_completed")
    assert event["executed"] == ["business"]
    assert event["execution_time_ms"] >= 1000, "the graph's own clock, not one this repo took"


def test_the_console_stops_reporting_success_for_a_graph_that_did_not_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The whole point, at the process boundary: no `run complete`, and a non-zero exit.

    The exit code is **1**. A *caught Executer failure* exits 0 — that run completed, `status.md` is on
    disk and honest, and a printed note names the build state — and this case is its opposite: nothing
    completed and there is no `status.md`. 130 would claim the caller stopped it (nobody did) and 2 is
    for what an operator is told before any money is spent, so it is 1, the same as any other halted
    run. What distinguishes it is the reason, which is in the message and in `HALT.md`.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(monkeypatch, tmp_path, client, seen, extra_env={"AA_EXECUTION_TIMEOUT": "0"})

    assert main(["run", "--prompt", "unify reach"]) == 1

    captured = capsys.readouterr()
    assert (
        "run complete" not in captured.out
    ), "the line this whole test exists for: it was printed, on stdout, for a run with no documents"
    assert GRAPH_NOT_COMPLETED in captured.err
    assert (
        "Traceback" not in captured.err
    ), "`main`'s contract: a message and an exit code, never a trace"
    run_dir = Path(seen["kwargs"]["ledger"]["run_dir"])
    assert (run_dir / "HALT.md").is_file()
    assert not (run_dir / "status.md").exists()


def test_the_container_is_removed_when_the_graph_does_not_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An implementing run that gave up on its budget still had a container created for it.

    The teardown sees the run's own failure, exactly as it does for `PipelineHalted`, so a session
    that keeps a container for inspection on a failed run is told the right thing.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    sandbox = _patch_cli(
        monkeypatch,
        tmp_path,
        client,
        seen,
        extra_env={"AA_IMPLEMENT_CODE": "1", "AA_EXECUTION_TIMEOUT": "0"},
    )

    assert main(["run", "--prompt", "unify reach"]) == 1

    assert (sandbox.entered, sandbox.exited) == (1, 1), "one container per run, and it is removed"
    assert sandbox.exit_types == [RunNotCompleted], "the teardown sees the run's own failure"


async def test_a_status_md_beside_a_non_completed_graph_is_reported_as_a_contradiction(
    tmp_path: Path,
) -> None:
    """Two records that disagree, and nothing here picks a winner.

    Reachable by exactly one route and it is driven rather than simulated: `resume_pipeline` replays into
    the **same** run directory, so a run that completed and a replay that gave up on its budget leaves a
    `status.md` saying the run finished beside a graph saying it did not. `terminal_artifact_written` is
    attempt-blind and says so, and this writer therefore declines — overwriting a finished run's whole
    report to say "the graph gave up" would destroy the evidence for the very question a reader has.
    """
    settings = build_settings(tmp_path)
    seed = Seed(prompt="unify reach", source="cli", reference="contradiction")
    first = await run_pipeline(seed, role_nodes(), settings, "contradiction", lambda i: "1")
    run_dir = Path(first["run_dir"])
    report = (run_dir / "status.md").read_text()
    assert report, "the first attempt completed, so the directory holds a true status.md"

    with pytest.raises(RunNotCompleted) as caught:
        await resume_pipeline(
            "contradiction", role_nodes(), _budget_settings(tmp_path), lambda i: "1"
        )

    message = str(caught.value)
    assert "contradicts itself" in message
    assert "nothing here picked a winner" in message
    assert (run_dir / "status.md").read_text() == report, "the completed run's report is untouched"
    assert not (run_dir / "HALT.md").exists(), "and no second terminal document landed beside it"
    event = next(e for e in read_trace(first) if e["phase"] == "not_completed")
    assert (event["halt"], event["existing"]) == ("declined", "status.md")
    assert (
        event["contradiction"] is True
    ), "the one boolean a reader can filter on without parsing prose"


class FailedGraph:
    """A graph that returns a non-completed result, optionally after cancelling its own task.

    The cancelling form is the ordering case: a run that was *both* cancelled and reported non-completed
    must reach its caller as a cancellation, because that is the caller's own decision. Built as its own
    stand-in rather than by widening `SelfCancellingGraph`, whose COMPLETED result is load-bearing for the
    absorbed-cancellation tests above.
    """

    def __init__(self, *, cancel: bool = False) -> None:
        self.cancel = cancel

    async def invoke_async(self, prompt: Any, invocation_state: Any = None) -> Any:
        if self.cancel:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                # Swallowed with no `uncancel()`, which is the bookkeeping the SDK's own
                # `asyncio.gather(..., return_exceptions=True)` leaves behind.
                pass
        return SimpleNamespace(
            status=Status.FAILED,
            results={},
            execution_order=[],
            failed_nodes=0,
            execution_time=7,
        )


async def test_a_cancellation_outranks_a_graph_that_reported_not_completing(tmp_path: Path) -> None:
    """Both are true at once, and the caller must still see the cancellation. Order, asserted.

    A cancellation is the *caller's* decision and has to arrive as one: `asyncio.wait_for`'s
    `TimeoutError` contract depends on a `CancelledError` being in flight when the awaited frame unwinds,
    so a `RunNotCompleted` raised in its place would make a harness-killed trial journal as an ordinary
    error and lose the `exceeded Ns` row. Hence `_drive_or_halt` checks `cancelling()` **first**, and this
    test is the only thing that would notice the two checks being swapped.

    The halt written is the cancellation's, and only one is written: `run_cancelled` names what the caller
    did, which is the more useful of the two facts, and a second document would break the exactly-one
    property this whole area exists to protect.
    """
    from autonomous_agent import cli

    settings = build_settings(tmp_path)
    ledger = new_run(settings, "cancelled-and-failed")

    with pytest.raises(asyncio.CancelledError) as caught:
        await cli._drive_or_halt(FailedGraph(cancel=True), "p", ledger, lambda i: "1")

    assert RUN_CANCELLED in str(caught.value)
    assert GRAPH_NOT_COMPLETED not in str(caught.value)
    halt = (Path(ledger["run_dir"]) / "HALT.md").read_text()
    assert f"# Run halted — {RUN_CANCELLED}" in halt
    phases = [e["phase"] for e in read_trace(ledger)]
    assert phases == [
        "cancelled"
    ], "and the non-completed check never ran: a cancelled run has one explanation, not two"


async def test_a_real_exception_is_still_a_pipeline_error_and_not_a_non_completed_graph(
    tmp_path: Path,
) -> None:
    """The other half of "swallows nothing": the exception routes re-raise before any result is read.

    There is no `GraphResult` at all on that path, so the check cannot see one — but the property worth
    pinning is that the *reason* did not change. A `RuntimeError` out of a role is `pipeline_error`, names
    the exception, and records no `not_completed` event: the vaguer reason must not start absorbing cases
    the precise one already handled.
    """
    settings = build_settings(tmp_path)
    ledger = new_run(settings, "still-an-error")

    def explode(task_text_in: str, invocation_state: dict[str, Any]) -> Any:
        raise RuntimeError("Bedrock said no")

    roles = role_nodes()
    roles.architect_design = FunctionNode(explode, name="architect_design")
    seed = Seed(prompt="unify reach", source="cli", reference="still-an-error")

    with pytest.raises(PipelineHalted, match="Bedrock said no"):
        await run_pipeline(seed, roles, settings, "still-an-error", lambda i: "1", ledger=ledger)

    halt = (Path(ledger["run_dir"]) / "HALT.md").read_text()
    assert f"# Run halted — {PIPELINE_ERROR}" in halt
    assert GRAPH_NOT_COMPLETED not in halt
    assert NODE_NEVER_RAN not in halt
    assert [e["phase"] for e in read_trace(ledger) if e.get("node") == "pipeline"] == ["error"], (
        "one explanation, and it is the exception's: neither the status check nor the route check runs on "
        "the exception routes, because they re-raise — so the vaguer reasons cannot start absorbing cases "
        "the precise one already handles"
    )


async def test_the_incomplete_halt_path_raises_nothing_of_its_own(tmp_path: Path) -> None:
    """A run directory nothing can be written to, on the path whose whole job is to write something.

    An exception raised *while explaining* that a run did not complete would leave the caller with an
    unrelated error and no explanation at all. So the halt still raises `RunNotCompleted` and nothing
    else, and its one sentence says the write failed rather than claiming a document that is not there.
    """
    from autonomous_agent import cli

    settings = build_settings(tmp_path)
    ledger = new_run(settings, "unwritable")
    blocked: RunLedger = {**ledger, "run_dir": str(tmp_path / "a-file")}
    (tmp_path / "a-file").write_text("so nothing can be written underneath it")

    with pytest.raises(RunNotCompleted) as caught:
        await cli._drive_or_halt(FailedGraph(), "p", blocked, lambda i: "1")

    message = str(caught.value)
    assert GRAPH_NOT_COMPLETED in message
    assert "the write itself failed" in message
    assert "see HALT.md" not in message, "no document landed, so the sentence must not point at one"
    assert (tmp_path / "a-file").is_file(), "and it clobbered nothing on its way past"


# --- the graph that completed having skipped a node -----------------------------------------------
#
# A `CancelledError` raised inside a node is absorbed by the SDK: nothing raises, so
# `except Exception` and `except CancelledError` both miss it; nobody cancelled the *task*, so
# `asyncio.current_task().cancelling()` reads 0 and the absorbed-cancellation branch cannot see it; and the
# graph's own status is `COMPLETED`, so the status check waves it through.
#
# The SDK mechanism (`_stream_node_to_queue` catches only `Exception`;
# `_execute_nodes_parallel`'s `finally` gathers with `return_exceptions=True`; `_find_newly_ready_nodes`
# then runs the batch's successors anyway) is described in `nodes/terminal.py`. The shapes that
# matter here:
#
#   * `executer` absorbed on an implementing run: `run_report` still runs and `status.md` reads
#     `**Mode:** implemented` with no build line in it at all.
#   * `run_report` absorbed on either graph shape, and `escalate` absorbed on a run that had routed to it:
#     no terminal document of any kind. These are the shapes where the halt writes.
#   * any other node: a routed `escalate` halt naming the *consequence* (`malformed_payload`,
#     `design_rejected`, `tasks_rejected`), because a skipped node's successor gate saw no
#     payload. The halt declines beside each of them.
#
# `escalate` absorbed on a run that never routed to it is a run in which nothing was skipped, and the
# check passes it.
#
# The tests below drive the real graph for all of it, because a check that fires on a healthy run
# can only be ruled out by the real graph and the real gates.


class AbsorbedCancellationNode(FunctionNode):
    """A node whose own body raises `CancelledError`, which the SDK then absorbs.

    **Nobody cancels the task.** That is the entire difference between this and `HangingRole`, and it is
    what makes the shape invisible to `_drive_or_halt`'s `cancelling()` check: the count is asyncio's
    bookkeeping of `Task.cancel()` calls, and there are none. A `CancelledError` raised *inside* a node
    leaves that node's own task, is swallowed by `Graph._execute_nodes_parallel`'s
    `asyncio.gather(..., return_exceptions=True)`, and the graph carries on.

    Raising `CancelledError` rather than some other `BaseException` is deliberate and is the measured
    mechanism, not a convenience: `_stream_node_to_queue` catches `Exception`, so an ordinary exception is
    turned into a node failure and reaches `PipelineHalted` instead.
    """

    def __init__(self, name: str) -> None:
        self.calls = 0
        super().__init__(self._emit, name=name)

    def _emit(self, task_text_in: str, invocation_state: dict[str, Any]) -> Any:
        self.calls += 1
        raise asyncio.CancelledError("this node was cancelled; the task was not")


#: The nodes `build_graph` constructs itself, which a test therefore cannot pass in through `RoleNodes`.
_DETERMINISTIC_NODES = ("req_gate", "design_gate", "task_gate", "run_report", "escalate")


def _absorb_in(monkeypatch: pytest.MonkeyPatch, node_id: str) -> None:
    """Make `node_id` of the next graph `run_pipeline` builds raise `CancelledError` from its body.

    Patched at `cli.build_graph` rather than by handing in a role, because five of the nine nodes are
    deterministic ones `build_graph` constructs — and because the graph must otherwise be **the real one**:
    the point of these tests is that the real edges, the real gates and the real terminal nodes produce
    this, so a stand-in graph would assert nothing about the defect.
    """
    from autonomous_agent import cli

    real = build_graph

    def build(roles: RoleNodes, ledger: RunLedger, settings: Settings) -> Any:
        graph = real(roles, ledger, settings)
        graph.nodes[node_id].executor = AbsorbedCancellationNode(node_id)
        return graph

    monkeypatch.setattr(cli, "build_graph", build)


def _pipeline_events(ledger: RunLedger) -> list[dict[str, Any]]:
    return [e for e in read_trace(ledger) if e.get("node") == "pipeline"]


async def test_a_node_absorbed_by_the_graph_halts_instead_of_reporting_a_completed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The headline shape, end to end on the real graph: the whole build stage skipped is not a success.

    `run_pipeline` raises `NodeNeverRan`, and the exception, the trace event and the console all
    contradict the graph's `COMPLETED`. `status.md` is still on disk and still without a build line —
    the halt **declines** rather than overwrite a whole report — and the contradiction is named in
    the message and in the event; `trace.jsonl` is where the truth is.
    """
    _absorb_in(monkeypatch, "integration")
    settings = build_settings(tmp_path, implement=True)
    ledger = new_run(settings, "absorbed-executer")
    seed = Seed(prompt="unify reach", source="cli", reference="absorbed-executer")

    with pytest.raises(NodeNeverRan) as caught:
        await run_pipeline(
            seed,
            role_nodes(implement=True),
            settings,
            "absorbed-executer",
            lambda i: "1",
            ledger=ledger,
        )

    message = str(caught.value)
    assert NODE_NEVER_RAN in message
    assert "raised nothing" in message
    assert (
        "`run_report` ran and none of the nodes with an edge into it did (`integration`)" in message
    )
    assert (
        "contradicts itself" in message
    ), "the report on disk says the run finished; this says otherwise"
    assert caught.value.reason == NODE_NEVER_RAN

    run_dir = Path(ledger["run_dir"])
    status = (run_dir / "status.md").read_text()
    assert "**Mode:** implemented" in status
    assert "**Build:**" not in status, (
        "the measured shape, kept as a characterisation: `run_report` renders a build line only when the "
        "Executer's payload reached it, and here that node never ran. This repair does not fix the "
        "document — it stops the run being reported as a success"
    )
    assert not (run_dir / "HALT.md").exists(), (
        "and it declines rather than put a second terminal document beside the report: exactly one, as "
        "`write_incomplete_halt` already decided for the same contradiction"
    )

    event = next(e for e in read_trace(ledger) if e["phase"] == "never_ran")
    assert (event["reason"], event["checked"], event["halt"]) == (
        NODE_NEVER_RAN,
        "checked",
        "declined",
    )
    assert (
        event["status"] == "completed"
    ), "the graph's own claim, recorded beside the finding that denies it"
    assert event["executed"] == [
        "business",
        "req_gate",
        "architect_design",
        "design_gate",
        "developer",
        "task_gate",
        "run_report",
    ]
    assert "integration" in event["never_ran"]
    assert (
        event["contradiction"] is True
    ), "the one boolean a reader can filter on without parsing prose"
    assert (run_dir / "ledger.json").is_file(), (
        "and the ledger is persisted, because it is where the token usage of everything that did run is "
        "accumulated — a figure harvested only at the end is lost by any failure before the end (H10)"
    )


@pytest.mark.parametrize(
    ("run_id", "skip", "implement", "business"),
    [
        ("absorbed-report", "run_report", False, None),
        ("absorbed-report-impl", "run_report", True, None),
        ("absorbed-escalate", "escalate", False, BLOCKED),
    ],
    ids=[
        "run_report absorbed, plan-only",
        "run_report absorbed, implementing",
        "escalate absorbed on a run routed to it",
    ],
)
async def test_the_three_shapes_that_wrote_nothing_at_all_now_write_the_halt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_id: str,
    skip: str,
    implement: bool,
    business: Any,
) -> None:
    """The shapes that leave **no terminal document of any kind**: the halt writes.

    These are the shapes where the halt actually writes, so they are where the document itself is exercised
    end to end. All three absorb a *terminal* node, so nothing else wrote and nothing declines. The two
    `run_report` rows are separate because the graph shape differs — the implementing one has an `executer`
    that ran, and the halt has to say so rather than assert that no build was attempted.
    """
    _absorb_in(monkeypatch, skip)
    settings = build_settings(tmp_path, implement=implement)
    ledger = new_run(settings, run_id)
    seed = Seed(prompt="unify reach", source="cli", reference=run_id)

    with pytest.raises(NodeNeverRan) as caught:
        await run_pipeline(
            seed,
            role_nodes(implement=implement, business=business),
            settings,
            run_id,
            lambda i: "1",
            ledger=ledger,
        )

    run_dir = Path(ledger["run_dir"])
    assert f"see HALT.md in {run_dir}" in str(caught.value)
    halt = (run_dir / "HALT.md").read_text()
    assert halt.startswith(f"# Run halted — {NODE_NEVER_RAN}")
    assert not (
        run_dir / "status.md"
    ).exists(), "exactly one terminal artifact, and it is the true one"
    assert "never run a node it was built with" in halt
    assert f"`{skip}`" in halt, "the node that never ran is named"
    assert (
        "Not established at all: why the node did not run" in halt
    ), "the observation is named and the diagnosis is not: nothing in the result says why"
    assert "reached **neither** terminal node" in halt
    event = next(e for e in read_trace(ledger) if e["phase"] == "never_ran")
    assert (event["halt"], event["existing"], event["contradiction"]) == ("written", None, False)
    assert skip in event["never_ran"]


async def test_a_skipped_gate_leaves_a_routed_halt_naming_the_wrong_reason_and_the_trace_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shapes where a document is honest about halting and wrong about why: the halt declines.

    A skipped node's successors run anyway, so a skipped gate's *successor* saw no payload and refused —
    here `design_gate` absorbed, so `escalate` wrote `malformed_payload` about a payload no gate ever
    produced. Overwriting that document is what `terminal_artifact_written` exists to prevent (a routed
    verdict is the only copy of a gate's reasoning), so the halt declines and the cost is paid in the trace
    event, which names the node that never ran.

    This is also the shape that proves the second rule is needed: `escalate` ran and one of its three
    possible predecessors (`req_gate`) ran too, so the predecessor rule is satisfied. What is wrong is that
    `architect_design` ran and the only node it leads to did not.
    """
    _absorb_in(monkeypatch, "design_gate")
    settings = build_settings(tmp_path)
    ledger = new_run(settings, "absorbed-gate")
    seed = Seed(prompt="unify reach", source="cli", reference="absorbed-gate")

    with pytest.raises(NodeNeverRan) as caught:
        await run_pipeline(
            seed, role_nodes(), settings, "absorbed-gate", lambda i: "1", ledger=ledger
        )

    run_dir = Path(ledger["run_dir"])
    routed = (run_dir / "HALT.md").read_text()
    assert routed.startswith("# Run halted — malformed_payload"), (
        "the routed document is untouched, wrong reason and all: a gate's own account is the only copy of "
        "its reasoning, and this check has no better document to put there"
    )
    assert NODE_NEVER_RAN not in routed
    message = str(caught.value)
    assert "`architect_design` ran and none of the nodes it leads to did (`design_gate`)" in message
    assert "`pipeline`/`never_ran` event in `trace.jsonl`" in message, (
        "the document in the directory names the consequence, so the one sentence a caller sees has to "
        "point at the record that names the cause"
    )
    assert "describes the *consequence* of the skipped node rather than the skip" in message
    event = next(e for e in read_trace(ledger) if e["phase"] == "never_ran")
    assert (event["halt"], event["existing"]) == ("declined", "HALT.md")
    assert event["contradiction"] is False, (
        "a routed halt beside this does not contradict it — both say the run needs a human — so the "
        "field stays useful for the question it exists to answer"
    )
    assert event["never_ran"] == ["design_gate"]


#
# **Every** legitimate shape in which `execution_order` is a proper subset of the node set. That is
# *every* run, because the graph has two terminal nodes and a run reaches exactly one, so the check
# compares a route rather than a node count.
#


@pytest.mark.parametrize(
    ("run_id", "implement", "kwargs", "ends_with"),
    [
        ("legit-plan", False, {}, "status.md"),
        ("legit-implement", True, {}, "status.md"),
        ("legit-blocked", False, {"business": BLOCKED}, "HALT.md"),
        ("legit-blocked-impl", True, {"business": BLOCKED}, "HALT.md"),
        ("legit-unreadable", False, {"business": UNREADABLE_BUSINESS}, "HALT.md"),
        ("legit-design", False, {"business": None, "design_payload": None}, "HALT.md"),
        ("legit-tasks", False, {}, "HALT.md"),
        ("legit-tasks-impl", True, {}, "HALT.md"),
    ],
    ids=[
        "plan-only happy path",
        "implementing happy path",
        "blocked at req_gate",
        "blocked at req_gate, implementing",
        "unreadable at req_gate",
        "rejected at design_gate",
        "rejected at task_gate",
        "rejected at task_gate, implementing",
    ],
)
async def test_no_legitimate_route_trips_the_completeness_check(
    tmp_path: Path, run_id: str, implement: bool, kwargs: dict[str, Any], ends_with: str
) -> None:
    """Eight legitimate routes, each a proper subset of the node set, and none of them may halt.

    This is the test that would fail if the check compared node sets, if the expectation drifted from
    `build_graph`, or if the successor rule were applied to a terminal node. Each row's absences are
    legitimate for a different reason:

    * the two happy paths never run `escalate`;
    * the two `req_gate` refusals never run five (or six) later nodes, including `run_report`;
    * the `design_gate` and `task_gate` refusals stop at their gate;
    * and the implementing rows carry an `executer` node that a refusal never reaches.

    Asserted through `run_pipeline` on the real graph and the real gates, and the **absence** of both trace
    events is asserted as well as the absence of a raise: a check that fired and then swallowed its own
    finding would pass a raise-only assertion.
    """
    from tests.integration.test_graph_routing import design, requirements, story, task, task_plan

    settings = build_settings(tmp_path, implement=implement)
    if run_id.startswith("legit-design"):
        kwargs = {
            "business": requirements("R1", "R2"),
            "design_payload": design(story("S1", ["R1"])),
        }
    if run_id.startswith("legit-tasks"):
        kwargs = {"plan": task_plan(task("T1", ["R9"]))}
    ledger = new_run(settings, run_id)
    seed = Seed(prompt="unify reach", source="cli", reference=run_id)

    done = await run_pipeline(
        seed,
        role_nodes(implement=implement, **kwargs),
        settings,
        run_id,
        lambda i: "1",
        ledger=ledger,
    )

    run_dir = Path(done["run_dir"])
    assert (run_dir / ends_with).is_file(), f"{run_id} really did take the route this row is about"
    events = _pipeline_events(done)
    assert events == [], (
        f"{run_id}: the check ran and found nothing, so it recorded nothing — a `never_ran` event here "
        f"would be a halt on a healthy run, and a `completeness_unchecked` one would mean the "
        f"expectation could not be read off the graph this run really built"
    )


async def test_an_interrupted_run_awaiting_a_human_is_not_an_incomplete_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupted and re-invoked graph passes the route check.

    `cli.drive` answers an interrupt and **re-invokes** the graph, so the check sees the *second*
    `GraphResult`. If `execution_order` covered only the second invocation, every interactive run would
    halt: the nodes that ran before the interrupt would be missing and their successors would look
    orphaned.

    **`execution_order` accumulates across invocations**, so the final result is a complete route and
    the check passes — a property of the SDK, which is why it is pinned here rather than assumed.
    """
    from strands.hooks import BeforeNodeCallEvent, HookProvider, HookRegistry

    class InterruptOnce(HookProvider):
        def __init__(self, node_id: str) -> None:
            self.node_id = node_id
            self.fired = 0

        def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
            registry.add_callback(BeforeNodeCallEvent, self._before)

        def _before(self, event: BeforeNodeCallEvent) -> None:
            if event.node_id == self.node_id and not self.fired:
                self.fired += 1
                event.interrupt(
                    "await-a-human", reason={"gap": "which company owns reach?", "options": []}
                )
                event.cancel_node = True

    from autonomous_agent import cli

    hook = InterruptOnce("developer")
    real = build_graph

    def build(roles: RoleNodes, ledger_in: RunLedger, settings_in: Settings) -> Any:
        graph = real(roles, ledger_in, settings_in)
        graph.hooks.add_hook(hook)
        return graph

    monkeypatch.setattr(cli, "build_graph", build)
    settings = build_settings(tmp_path)
    ledger = new_run(settings, "interrupted")
    seed = Seed(prompt="unify reach", source="cli", reference="interrupted")

    answered: list[Any] = []

    def respond(interrupt: Any) -> str:
        answered.append(interrupt)
        return "1"

    done = await run_pipeline(seed, role_nodes(), settings, "interrupted", respond, ledger=ledger)

    assert hook.fired == 1 and len(answered) == 1, "the run really did pause for a human"
    assert (Path(done["run_dir"]) / "status.md").is_file(), "and then completed"
    assert _pipeline_events(done) == [], (
        "the second invocation's `execution_order` carried the nodes from the first, so the route checks "
        "out — if a future SDK stops accumulating it, this is the test that says so"
    )


async def test_a_resumed_run_is_not_an_incomplete_route(tmp_path: Path) -> None:
    """A replay builds a fresh graph and re-runs the whole route, so it has nothing to trip on.

    A resume is the one entry point that runs against a directory whose documents already exist, and
    `resume_pipeline` shares `_drive_or_halt`.
    """
    settings = build_settings(tmp_path)
    seed = Seed(prompt="unify reach", source="cli", reference="resumed-route")
    first = await run_pipeline(seed, role_nodes(), settings, "resumed-route", lambda i: "1")

    resumed = await resume_pipeline("resumed-route", role_nodes(), settings, lambda i: "1")

    assert (Path(resumed["run_dir"]) / "status.md").is_file()
    assert _pipeline_events(first) == [] and _pipeline_events(resumed) == []


#
# The ordering of the four checks, which is only visible in a test.
#


class SkippingGraph:
    """A stand-in that returns a COMPLETED result whose route is impossible, with a readable topology.

    Needed because the ordering cases have to make **two** things true at once, which the real graph cannot
    be made to do on demand: a cancellation pending *and* a skipped node, or a failed status *and* a skipped
    node. The topology is carried so `graph_shape` can read it — a stand-in without one is `unchecked`, which
    is a different case with its own test below.
    """

    def __init__(self, *, executed: tuple[str, ...], status: Any, cancel: bool = False) -> None:
        self.executed = executed
        self.status = status
        self.cancel = cancel
        nodes = {name: SimpleNamespace(node_id=name) for name in ("a", "b", "c")}
        self.nodes = nodes
        self.edges = [
            SimpleNamespace(from_node=nodes["a"], to_node=nodes["b"]),
            SimpleNamespace(from_node=nodes["b"], to_node=nodes["c"]),
        ]
        self.entry_points = [nodes["a"]]

    async def invoke_async(self, prompt: Any, invocation_state: Any = None) -> Any:
        if self.cancel:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                # Swallowed with no `uncancel()`: the bookkeeping the SDK's own gather leaves behind.
                pass
        return SimpleNamespace(
            status=self.status,
            results={},
            execution_order=[SimpleNamespace(node_id=name) for name in self.executed],
            failed_nodes=0,
            execution_time=7,
        )


async def test_a_cancellation_outranks_a_skipped_node(tmp_path: Path) -> None:
    """Both true at once, and the caller must still see the cancellation. Order, asserted.

    A cancellation is the *caller's* decision and has to arrive as one: `asyncio.wait_for`'s `TimeoutError`
    contract depends on a `CancelledError` being in flight when the awaited frame unwinds, so a
    `NodeNeverRan` raised in its place would make a harness-killed trial journal as an ordinary error. The
    route check is therefore last, and this test plus its two siblings are the only things that would notice
    the order being changed.
    """
    from autonomous_agent import cli

    settings = build_settings(tmp_path)
    ledger = new_run(settings, "cancelled-and-skipped")

    with pytest.raises(asyncio.CancelledError) as caught:
        await cli._drive_or_halt(
            SkippingGraph(executed=("c",), status=Status.COMPLETED, cancel=True),
            "p",
            ledger,
            lambda i: "1",
        )

    assert RUN_CANCELLED in str(caught.value)
    assert NODE_NEVER_RAN not in str(caught.value)
    assert (
        (Path(ledger["run_dir"]) / "HALT.md")
        .read_text()
        .startswith(f"# Run halted — {RUN_CANCELLED}")
    )
    assert [e["phase"] for e in read_trace(ledger)] == [
        "cancelled"
    ], "and the route check never ran: a cancelled run has one explanation, not two"


async def test_a_graph_that_admitted_to_failing_keeps_its_own_reason(tmp_path: Path) -> None:
    """The other ordering, and the one a real run reaches: a timed-out graph must stay `graph_not_completed`.

    The graph's own status is a stronger fact than this check's inference, and its halt is the one that
    prints the budget an operator would change. A timed-out run's executed list *is* an impossible route —
    `AA_EXECUTION_TIMEOUT=0` leaves it empty, which the route check would report as `nothing_ran` — so
    inverting these two would relabel every run that exhausted its budget with the vaguer reason.
    """
    from autonomous_agent import cli

    settings = build_settings(tmp_path)
    ledger = new_run(settings, "failed-and-skipped")

    with pytest.raises(RunNotCompleted) as caught:
        await cli._drive_or_halt(
            SkippingGraph(executed=("c",), status=Status.FAILED), "p", ledger, lambda i: "1"
        )

    assert GRAPH_NOT_COMPLETED in str(caught.value)
    assert NODE_NEVER_RAN not in str(caught.value)
    assert (
        (Path(ledger["run_dir"]) / "HALT.md")
        .read_text()
        .startswith(f"# Run halted — {GRAPH_NOT_COMPLETED}")
    )
    assert [e["phase"] for e in read_trace(ledger)] == ["not_completed"]


async def test_the_real_budget_timeout_still_reports_the_budget_and_not_the_route(
    tmp_path: Path,
) -> None:
    """The same ordering on the real graph and the real `set_execution_timeout`, with no stand-in anywhere.

    `AA_EXECUTION_TIMEOUT=0` trips `should_continue` on its first check, so the graph reports `FAILED` with
    an empty `execution_order` — which is `nothing_ran` to the route check and `limit` to the status check.
    The status check runs first, so the halt names the budget.
    """
    settings = _budget_settings(tmp_path)
    ledger = new_run(settings, "budget-ordering")
    seed = Seed(prompt="unify reach", source="cli", reference="budget-ordering")

    with pytest.raises(RunNotCompleted):
        await run_pipeline(
            seed, role_nodes(), settings, "budget-ordering", lambda i: "1", ledger=ledger
        )

    assert [e["phase"] for e in read_trace(ledger)] == [
        "not_completed"
    ], "one explanation, and it is the graph's own: `never_ran` would have been the vaguer of the two"
    assert "**0 s**" in (Path(ledger["run_dir"]) / "HALT.md").read_text()


async def test_a_stand_in_graph_with_no_topology_records_that_the_check_could_not_look(
    tmp_path: Path,
) -> None:
    """A check that cannot look must not read as "nothing was wrong" — and must not halt either.

    Reached by every graph stand-in in this file, which is what makes it worth pinning: `ScriptedGraph`,
    `SelfCancellingGraph` and `FailedGraph` carry no `nodes`/`edges`/`entry_points`, so the expectation
    cannot be derived and the route is unknowable. Halting them would make a test double fatal; passing
    silently would make a disabled check indistinguishable from a clean run. So it records, and the run
    completes.

    The same branch is what an SDK bump renaming `Graph.edges` would reach — loudly in `trace.jsonl`
    rather than by halting every healthy run.
    """
    from autonomous_agent import cli

    settings = build_settings(tmp_path)
    ledger = new_run(settings, "no-topology")

    class Bare:
        async def invoke_async(self, prompt: Any, invocation_state: Any = None) -> Any:
            return SimpleNamespace(
                status=Status.COMPLETED,
                results={},
                execution_order=[],
                failed_nodes=0,
                execution_time=3,
            )

    await cli._drive_or_halt(Bare(), "p", ledger, lambda i: "1")

    events = read_trace(ledger)
    assert [e["phase"] for e in events] == ["completeness_unchecked"]
    assert events[0]["checked"] == "shape_unreadable"
    assert events[0]["gaps"] == [], "nothing was found, because nothing was looked at"
    assert not (Path(ledger["run_dir"]) / "HALT.md").exists(), "and nothing halted"


def test_the_console_stops_reporting_success_for_a_run_that_skipped_a_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The whole point, at the process boundary: no `run complete`, a non-zero exit, and no traceback.

    The exit code is **1**, the same as the other two run-level halts: 130 would claim the caller
    stopped it (nobody did — `cancelling()` reads 0) and 2 is for what an operator is told before any
    money is spent. What distinguishes it is the reason, which is in the message.

    Driven through `main` with `AA_IMPLEMENT_CODE=1` so it is the headline shape: the run wrote a
    `status.md` and the console must still not call it a success.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    sandbox = _patch_cli(monkeypatch, tmp_path, client, seen, extra_env={"AA_IMPLEMENT_CODE": "1"})
    _absorb_in(monkeypatch, "integration")

    assert main(["run", "--prompt", "unify reach"]) == 1

    captured = capsys.readouterr()
    assert "run complete" not in captured.out, (
        "the line this whole test exists for: it was printed, on stdout, for a run that skipped its "
        "entire build-and-test stage"
    )
    assert NODE_NEVER_RAN in captured.err
    assert (
        "Traceback" not in captured.err
    ), "`main`'s contract: a message and an exit code, never a trace"
    assert (sandbox.entered, sandbox.exited) == (1, 1), "one container per run, and it is removed"
    assert sandbox.exit_types == [NodeNeverRan], "the teardown sees the run's own failure"


# --- every HALT.md outcome reports as halted, not as complete ------------------------------------
#
# All four run-level halt writers end in a raise, and `main` prints `error: ...` and returns 1 for
# three of them (the cancellation returns 130). A **routed** gate refusal raises nothing — `escalate`
# is a graph node and the graph completes — so it returns through `_report_completion`, which must
# not print `run complete: <dir>` and return 0 for a directory holding `HALT.md` and no report: the
# vocabulary is 0 completed / 1 halted / 2 operator error / 130 cancelled, for every routed reason.


def test_a_routed_gate_refusal_reports_as_halted_rather_than_as_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The headline: a blocked `RequirementSet` through `main`, and the console agrees with the disk.

    `blocked_requirements` is used because it is the **earliest** routed refusal — the Business Agent
    reporting that the stated requirements cannot be reconciled, so `req_gate` routes with one role's
    output in hand.

    All four observables are asserted together: the exit code, the absence of the success line on
    stdout, the halt named on stderr, and
    the directory holding exactly `HALT.md` and no report. The reason is asserted **in the message** because
    that is the whole distinction the exit code deliberately does not carry: 1 says "it halted", and which
    halt it was stays in the text and in the document.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(monkeypatch, tmp_path, client, seen, roles=lambda s: role_nodes(business=BLOCKED))

    assert main(["run", "--prompt", "unify reach"]) == 1

    captured = capsys.readouterr()
    assert "run complete" not in captured.out, (
        "the line this test exists for: it was printed for a run whose deliverable does not exist, and "
        "nothing else about the invocation distinguished it from one whose does"
    )
    assert "run halted" in captured.err
    assert BLOCKED_REQUIREMENTS in captured.err, "read off the halt's own header, not invented here"
    assert "no status.md was written" in captured.err
    assert "Traceback" not in captured.err, "`main`'s contract: a message and a code, never a trace"
    run_dir = Path(seen["kwargs"]["ledger"]["run_dir"])
    assert (run_dir / "HALT.md").read_text().startswith(f"# Run halted — {BLOCKED_REQUIREMENTS}")
    assert not (run_dir / "status.md").exists()


def test_a_completing_run_still_says_complete_on_stdout_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The control for the test above, and the half that must not move.

    A delivered spec keeps its observable: `run complete: <dir>` on stdout, nothing
    on stderr, exit 0. Without this beside it, "report every halt as halted" could be satisfied by reporting
    everything as halted — which is the failure mode of every rule of this shape.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(monkeypatch, tmp_path, client, seen)

    assert main(["run", "--prompt", "unify reach"]) == 0

    captured = capsys.readouterr()
    run_dir = Path(seen["kwargs"]["ledger"]["run_dir"])
    assert captured.out.strip() == f"run complete: {run_dir}"
    assert captured.err == "", "a completed plan-only run says nothing on stderr"
    assert (run_dir / "status.md").is_file() and not (run_dir / "HALT.md").exists()


def test_a_kept_routed_halt_beside_a_report_exits_zero_and_says_the_directory_holds_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The third shape, and the one where "a HALT.md is present" must **not** mean the run halted.

    A completion that supersedes an earlier attempt's run-level halt moves it aside, so the directory holds
    one terminal document. A completion that meets one of the **routed** reasons keeps it deliberately
    (`KEPT_THROUGH_COMPLETION`), so the directory holds `status.md` *and* `HALT.md` — and this run
    **completed**. Exit 0, therefore, with a line naming the second document rather than silence: the
    operator has just been told the run completed in a directory whose `ls` shows a halt.

    Driven as run → resume through `main`, which is the only route that reaches it: the first attempt's
    `design_gate` refuses a design covering one of two requirements, and the resume's covers both. The run id
    is read out of the first invocation rather than computed, because `_run_id` is an implementation detail
    and the ledger is where the run says what it is.

    The note names the document's own reason, so this test asserts the `kept` clause **and** the
    reason; the other shapes are covered by
    `test_the_kept_halt_note_says_only_what_the_document_establishes`.
    """
    from tests.integration.test_graph_routing import design, requirements, story, task, task_plan

    two = requirements("R1", "R2")
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(
        monkeypatch,
        tmp_path,
        client,
        seen,
        roles=lambda s: role_nodes(business=two, design_payload=design(story("S1", ["R1"]))),
    )

    assert (
        main(["run", "--prompt", "unify reach"]) == 1
    ), "the first attempt was refused by design_gate"
    run_id = seen["kwargs"]["ledger"]["run_id"]
    run_dir = Path(seen["kwargs"]["ledger"]["run_dir"])
    refused = (run_dir / "HALT.md").read_text()
    assert refused.startswith("# Run halted — design_rejected")
    capsys.readouterr()

    _patch_cli(
        monkeypatch,
        tmp_path,
        client,
        seen,
        roles=lambda s: role_nodes(
            business=two,
            design_payload=design(story("S1", ["R1"]), story("S2", ["R2"])),
            plan=task_plan(task("T1", ["R1"]), task("T2", ["R2"])),
        ),
    )

    assert (
        main(["resume", "--run-id", run_id]) == 0
    ), "the resume completed, so this is not a halted run"

    captured = capsys.readouterr()
    assert f"run complete: {run_dir}" in captured.out
    assert "HALT.md is here too" in captured.out
    # The reason itself, and the clause that goes with it. `design_rejected` is in
    # `KEPT_THROUGH_COMPLETION`, and that membership is the only thing licensing the word "keeps"; see
    # `test_the_kept_halt_note_says_only_what_the_document_establishes` for the other shapes.
    assert (
        "it names `design_rejected`, one of the refusals a completion of this run keeps"
        in captured.out
    )
    # The tail. Both halves are printed from a fact — `kept` is the verdict *this attempt's*
    # `run_report` recorded, and the report is this attempt's because it set `LEDGER_REPORT_WRITTEN`.
    assert (
        "this attempt's report accounts for what it found under that name in its earlier-halt section, "
        "as `kept`" in captured.out
    )
    assert "status.md is this attempt's own report" in captured.out
    assert captured.err == ""
    assert (run_dir / "status.md").is_file()
    assert (run_dir / "HALT.md").read_text() == refused, "the gate's own verdict, untouched"
    # The two facts the tail is worded from, read off the `ledger.json` the resume rewrote — asserted here
    # as well as through the console, because the console can only be trusted about them if they are what it
    # read. Read from disk rather than from `seen["kwargs"]["ledger"]` on purpose: `_resume_command` loads
    # its **own** copy of `ledger.json` for `build_roles` and the container, and `resume_pipeline` loads a
    # second one for the graph, so the copy the fake `build_roles` recorded is not the copy `run_report`
    # wrote into. The persisted file is the one both agree on.
    persisted = json.loads((run_dir / "ledger.json").read_text())
    assert persisted[LEDGER_REPORT_WRITTEN] is True
    assert persisted[LEDGER_REPORT_EARLIER_HALT] == SUPERSEDE_KEPT


@pytest.mark.parametrize("shape", ["unreadable", "nothing"])
def test_the_console_declines_to_report_success_for_a_directory_it_cannot_account_for(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], shape: str
) -> None:
    """The two shapes that are neither a report nor a halt, and neither of them prints `run complete`.

    Both are driven against `_report_completion` directly, because neither is reachable through the graph:
    a terminal node whose write fails **raises**, and the raise writes a halt. That is the point of testing
    them at all — they are the frame's answer to a state nothing here can produce, and the answer has to be
    "not established" rather than a default.

    `unreadable` follows the rule the rest of the product runs on — `graph_outcome` treats a status it could
    not read as not-completed, and `terminal_artifact_written` answers a sentinel rather than `None`, because
    a false failure is recoverable and a false success is not. `nothing` is the silent third outcome,
    arriving past all four of `_drive_or_halt`'s checks; it exits 1 and says
    what is missing rather than printing success for an empty directory.
    """
    from autonomous_agent import cli

    settings = build_settings(tmp_path)
    ledger = new_run(settings, "console-shapes")
    if shape == "unreadable":
        ledger = {k: v for k, v in ledger.items() if k != "run_dir"}

    assert cli._report_completion(ledger) == 1

    captured = capsys.readouterr()
    assert "run complete" not in captured.out
    assert captured.out == "", "nothing at all on stdout: there is no outcome to report there"
    if shape == "unreadable":
        assert "could not be read" in captured.err
        assert "neither is being claimed" in captured.err
    else:
        assert "holds neither status.md nor HALT.md" in captured.err
        assert "nothing in it says how this run ended" in captured.err


def test_an_unreadable_directory_after_this_attempts_own_report_says_which_half_is_unknown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The unreadable shape with the report key set, where the unqualified sentence **under**-claims.

    With `LEDGER_REPORT_WRITTEN` present, `run_report`'s `status.md` write **returned**, so "whether
    this run ended with a report or a halt is not established" is one claim too weak — what is unknown
    is whether the document is still there, not whether it was written.

    Still exit **1** and still nothing on stdout: the directory is the stronger fact, and `graph_outcome`'s
    rule holds — a false failure is recoverable and a false success is not.
    """
    from autonomous_agent import cli

    settings = build_settings(tmp_path)
    ledger = new_run(settings, "unreadable-after-report")
    ledger[LEDGER_REPORT_WRITTEN] = True
    ledger[LEDGER_REPORT_EARLIER_HALT] = SUPERSEDE_ABSENT
    ledger = {k: v for k, v in ledger.items() if k != "run_dir"}

    assert cli._report_completion(ledger) == 1

    captured = capsys.readouterr()
    assert captured.out == "", "no `run complete`: the directory holding it could not be read"
    assert "write returned, so it did produce a report" in captured.err
    assert "is not established, because the directory could not be read" in captured.err
    assert (
        "neither is being claimed" not in captured.err
    ), "the other form's sentence, which would be the under-claim this branch exists to avoid"


#: The five shapes a `HALT.md` beside a `status.md` can take, and what each one licenses the console to say.
#: Each entry is (id, the reason its header names — `None` writes a **directory** under that name
#: instead of a file, the run the `**Run:**` marker names, the clause fragment the console must
#: produce, and the `SUPERSEDE_*` verdict this attempt's own `run_report` would have recorded for that
#: shape, which is the second fact the note is worded from).
#:
#: The verdict column is what makes each row a whole attempt rather than a directory: without
#: `LEDGER_REPORT_WRITTEN` beside it the shape is not a completion at all — it is the two-invocation
#: shape, which exits 1 and is tested as such below.
_KEPT_HALT_SHAPES = [
    (
        "kept — a gate's routed refusal",
        "design_rejected",
        "{run_id}",
        "one of the refusals a completion",
        SUPERSEDE_KEPT,
    ),
    (
        "superseded reason, still under that name",
        "pipeline_error",
        "{run_id}",
        "a reason a completed run falsifies, and it is still under that name",
        SUPERSEDE_FAILED,
    ),
    (
        "another run's halt",
        "design_rejected",
        "someone-else",
        "nothing here established",
        SUPERSEDE_UNRECOGNISED,
    ),
    (
        "a reason from no vocabulary here",
        "not_a_reason",
        "{run_id}",
        "nothing here established",
        SUPERSEDE_UNRECOGNISED,
    ),
    (
        "a directory under that name",
        None,
        None,
        "nothing here established",
        SUPERSEDE_NOT_A_FILE,
    ),
]


@pytest.mark.parametrize(
    ("halt_reason", "marked_run", "expected", "verdict"),
    [pytest.param(*row[1:], id=row[0]) for row in _KEPT_HALT_SHAPES],
)
def test_the_kept_halt_note_says_only_what_the_document_establishes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    halt_reason: str | None,
    marked_run: str | None,
    expected: str,
    verdict: str,
) -> None:
    """The note beside a completed run's report is worded from the document, not from its filename.

    `terminal_artifact_written` answers only *which of the two names is on disk*; the clause is
    worded from the document's own reason and the `SUPERSEDE_*` verdict, so only the `kept` shape gets
    "kept rather than superseded".

    Driven against `_report_completion` directly, because three of the five need something outside the
    pipeline to have put a file there and one needs a `rename` to have failed — the same reason the
    unreadable-directory and no-document shapes above are driven this way. What each row asserts is the
    clause, not the whole line.

    Each row sets `LEDGER_REPORT_WRITTEN` — which is what `run_report` does after its own write — and
    the `SUPERSEDE_*` verdict that run would have recorded for the shape, because exit 0 means *this
    attempt* wrote the report. Without those keys these five shapes are the two-invocation shape, and
    `test_two_plain_run_invocations_of_one_prompt_do_not_report_the_earlier_report_as_this_one` is where
    they are driven that way.
    """
    from autonomous_agent import cli

    settings = build_settings(tmp_path)
    ledger = new_run(settings, "kept-halt-shapes")
    run_dir = Path(ledger["run_dir"])
    (run_dir / "status.md").write_text("# Run report\n")
    # The attempt that wrote that report, stated as `run_report` states it: the key after the write, and
    # the verdict it computed for whatever was under the halt's name when it looked.
    ledger[LEDGER_REPORT_WRITTEN] = True
    ledger[LEDGER_REPORT_EARLIER_HALT] = verdict
    halt = run_dir / "HALT.md"
    if halt_reason is None:
        halt.mkdir()
    else:
        named = (marked_run or "").format(run_id=ledger["run_id"])
        # The layout `halt_body` writes: header, blank line, then the `**Run:**` marker on line 2.
        halt.write_text(f"# Run halted — {halt_reason}\n\n**Run:** `{named}` · x\n\nwhy\n")

    assert cli._report_completion(ledger) == 0, "this attempt wrote the report, so it completed"

    captured = capsys.readouterr()
    assert captured.err == ""
    assert f"run complete: {run_dir}" in captured.out
    note = [line for line in captured.out.splitlines() if "HALT.md is here too" in line]
    assert len(note) == 1, "one note, and it is the only thing said about the second document"
    assert expected in note[0]
    assert f"in its earlier-halt section, as `{verdict}`" in note[0], (
        "the verdict this attempt's own report recorded, named rather than a section being asserted — "
        "all five of these shapes render one, and the shape that renders none is `absent`"
    )
    assert "status.md is this attempt's own report" in note[0]
    if expected.startswith("nothing here established"):
        assert "routed refusal" not in note[0], (
            "the old unconditional sentence, which was measured wrong for exactly this shape — a "
            "reader must not be told a verdict nothing here computed"
        )


# --- exit 0 means *this attempt* wrote the report ------------------------------------------------
#
# `terminal_artifact_written` answers only which of the two names is in the run **directory** — and
# `cli._run_id` is `sha1(prompt)[:8]`-deterministic while `new_run` mkdirs `exist_ok`, so two plain
# `autonomous-agent run --prompt X` commands share one directory. A second attempt that halts beside
# the first attempt's `status.md` must not report that report as its own.
#
# `LEDGER_REPORT_WRITTEN` is the second fact: only `run_report` writes it and a fresh `new_run`
# ledger cannot inherit it, so exit 0 means this invocation's deliverable exists.


def test_two_plain_run_invocations_of_one_prompt_do_not_report_the_earlier_report_as_this_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two `run --prompt X` commands share one directory, and the second reports its own outcome.

    Everything here is the product's own routing — the same prompt, so the same `sha1`-derived run id, so the
    same run directory; nothing is patched beyond this file's standard offline fixtures. What the second
    invocation must not do is inherit the first one's outcome.

    Asserted on the second attempt: exit **1**, no `run complete` on stdout, the halt named on stderr with
    its own reason, the sentence that the `status.md` in that directory is not this attempt's, and — the
    fact that makes it a false-success rather than a wording problem — that `status.md` is still **byte for
    byte** the first attempt's. The first attempt is asserted too, because "report every attempt as halted"
    would satisfy the second half of this on its own.
    """
    from tests.integration.test_graph_routing import design, requirements, story, task, task_plan

    two = requirements("R1", "R2")
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(
        monkeypatch,
        tmp_path,
        client,
        seen,
        roles=lambda s: role_nodes(
            business=two,
            design_payload=design(story("S1", ["R1"]), story("S2", ["R2"])),
            plan=task_plan(task("T1", ["R1"]), task("T2", ["R2"])),
        ),
    )

    assert main(["run", "--prompt", "unify reach"]) == 0, "attempt 1 completed"
    first = capsys.readouterr()
    run_dir = Path(seen["kwargs"]["ledger"]["run_dir"])
    report = (run_dir / "status.md").read_text()
    assert first.out.strip() == f"run complete: {run_dir}"
    assert not (run_dir / "HALT.md").exists()
    assert "## Earlier halt in this run directory" not in report, (
        "the half of the old tail that pointed at a section: attempt 1's report has none, because there "
        "was no earlier halt for it to account for"
    )

    # Attempt 2. Same prompt, so the same run id and the same directory; a design covering one of two
    # requirements, so `design_gate` refuses it and `escalate` writes this attempt's own `HALT.md`.
    _patch_cli(
        monkeypatch,
        tmp_path,
        client,
        seen,
        roles=lambda s: role_nodes(business=two, design_payload=design(story("S1", ["R1"]))),
    )

    assert main(["run", "--prompt", "unify reach"]) == 1, (
        "the exit code this test exists for: it was 0, identical to the delivered spec above, for an "
        "attempt refused at a gate whose only report was written by a different invocation"
    )
    second = capsys.readouterr()
    assert Path(seen["kwargs"]["ledger"]["run_dir"]) == run_dir, "one directory, by run id"
    assert "run complete" not in second.out
    assert second.out == "", "nothing at all on stdout: this attempt produced no report"
    assert "run halted" in second.err
    assert DESIGN_REJECTED in second.err, "read off the halt's own header, not invented here"
    assert "this attempt wrote no status.md" in second.err
    assert "the status.md in that directory is not this attempt's report" in second.err
    assert "Traceback" not in second.err
    assert (run_dir / "HALT.md").read_text().startswith(f"# Run halted — {DESIGN_REJECTED}")
    assert (run_dir / "status.md").read_text() == report, (
        "and the report is untouched — which is the whole point: the console used to name this document, "
        "written by an invocation that had already finished, as this attempt's outcome"
    )


def test_a_completing_plan_only_run_records_the_report_and_no_build_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The plan-only completion: exit 0 is gated on the report key, not on `LEDGER_BUILD_STATE`.

    `implement_code` defaults to false, the Executer is not built, no build line is rendered, and
    `LEDGER_BUILD_STATE` is therefore **absent** — which is that mode's ordinary case rather than a signal
    about anything. Gating exit 0 on it would tell every plan-only run, the default, that its own
    report was not its own. So the two keys are asserted apart: the report key present, the
    build state absent, exit 0, and the console saying `run complete`.
    """
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(monkeypatch, tmp_path, client, seen)

    assert main(["run", "--prompt", "unify reach"]) == 0

    captured = capsys.readouterr()
    run_dir = Path(seen["kwargs"]["ledger"]["run_dir"])
    assert captured.out.strip() == f"run complete: {run_dir}"
    assert captured.err == ""
    persisted = json.loads((run_dir / "ledger.json").read_text())
    assert persisted[LEDGER_REPORT_WRITTEN] is True, "this attempt wrote the report"
    assert LEDGER_BUILD_STATE not in persisted, "and rendered no build line, which is not a defect"
    assert persisted[LEDGER_REPORT_EARLIER_HALT] == SUPERSEDE_ABSENT, (
        "nothing was under the halt's name when it looked, which is the one verdict that renders no "
        "earlier-halt section — and the one the note must not claim a section for"
    )
    assert not (run_dir / "status.md").read_text().count("## Earlier halt")


def test_a_resume_does_not_inherit_the_earlier_attempts_report_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The one door a fresh `new_run` ledger does not close: `resume` rehydrates `ledger.json`.

    Run to completion, then resume with a design that `design_gate` refuses. The first attempt persisted
    `LEDGER_REPORT_WRITTEN` into `ledger.json`, and `resume_pipeline` reads that file — so without the
    `LEDGER_ATTEMPT_KEYS` drop the resume would print `run complete` and exit 0 about the earlier
    attempt's report.

    The opposite order (refused, then a resume that completes) is
    `test_a_kept_routed_halt_beside_a_report_exits_zero_and_says_the_directory_holds_two`, and it is the
    control for this one: the drop must not stop a resume that *does* complete from claiming its own report.
    """
    from tests.integration.test_graph_routing import design, requirements, story, task, task_plan

    two = requirements("R1", "R2")
    client = FakeClient(sorted(LOREKEEPER_READ_TOOLS), ["reporting@main"])
    seen: dict[str, Any] = {}
    _patch_cli(
        monkeypatch,
        tmp_path,
        client,
        seen,
        roles=lambda s: role_nodes(
            business=two,
            design_payload=design(story("S1", ["R1"]), story("S2", ["R2"])),
            plan=task_plan(task("T1", ["R1"]), task("T2", ["R2"])),
        ),
    )

    assert main(["run", "--prompt", "unify reach"]) == 0
    run_id = seen["kwargs"]["ledger"]["run_id"]
    run_dir = Path(seen["kwargs"]["ledger"]["run_dir"])
    report = (run_dir / "status.md").read_text()
    assert (
        json.loads((run_dir / "ledger.json").read_text())[LEDGER_REPORT_WRITTEN] is True
    ), "the key is on disk, which is what makes the rehydrate a real hazard rather than a hypothetical"
    capsys.readouterr()

    _patch_cli(
        monkeypatch,
        tmp_path,
        client,
        seen,
        roles=lambda s: role_nodes(business=two, design_payload=design(story("S1", ["R1"]))),
    )

    assert main(["resume", "--run-id", run_id]) == 1, "the resume was refused at design_gate"

    captured = capsys.readouterr()
    assert "run complete" not in captured.out
    assert "run halted" in captured.err
    assert DESIGN_REJECTED in captured.err
    assert "the status.md in that directory is not this attempt's report" in captured.err
    assert (run_dir / "status.md").read_text() == report
    persisted = json.loads((run_dir / "ledger.json").read_text())
    assert LEDGER_REPORT_WRITTEN not in persisted, (
        "the replay rewrote `ledger.json` without the key, so the *next* attempt starts from the truth "
        "about this one as well"
    )


def test_a_report_this_attempt_did_not_write_and_no_halt_is_reported_as_neither(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The fifth shape: a `status.md` this attempt did not write, and no `HALT.md` beside it.

    Driven against `_report_completion` directly, for the reason the unreadable-directory and no-document
    shapes are: it is unreachable by any route known today — a graph that finishes without reaching
    `run_report` either routes through `escalate`, whose halt the branch above would find, or raises past
    this frame. So this is the frame's answer to a state nothing here produces, and the answer has to be
    "not established" rather than either default. It must not print `run complete` (the document is not this
    attempt's) and it must not say the directory holds neither document (it holds one).
    """
    from autonomous_agent import cli

    settings = build_settings(tmp_path)
    ledger = new_run(settings, "unclaimed-report")
    run_dir = Path(ledger["run_dir"])
    (run_dir / "status.md").write_text("# Run report\n")

    assert cli._report_completion(ledger) == 1

    captured = capsys.readouterr()
    assert (
        captured.out == ""
    ), "nothing on stdout: there is no outcome of this attempt to report there"
    assert "this attempt wrote no status.md and left no HALT.md" in captured.err
    assert "was not written by this attempt" in captured.err
    assert (
        "holds neither status.md nor HALT.md" not in captured.err
    ), "the other no-outcome branch's sentence, which would be false here — there is a status.md"


#: Every `SUPERSEDE_*` verdict plus the values a ledger can carry instead of one, and the clause each
#: licenses. Only `absent` may say the report has **no** earlier-halt section, because `absent` is the one
#: outcome `_earlier_halt_section` renders nothing for; the other six get their verdict named; anything that
#: is not a verdict claims nothing either way, on `_kept_halt_clause`'s rule that "not said" is not a cause.
_EARLIER_HALT_CLAUSES = [
    (SUPERSEDE_ABSENT, "carries no earlier-halt section"),
    (SUPERSEDE_MOVED, "as `superseded`"),
    (SUPERSEDE_KEPT, "as `kept`"),
    (SUPERSEDE_UNRECOGNISED, "as `unrecognised`"),
    (SUPERSEDE_NOT_A_FILE, "as `not_a_file`"),
    (SUPERSEDE_FAILED, "as `failed`"),
    (SUPERSEDE_UNKNOWN, "as `unknown`"),
    (None, "if anything, is in status.md itself"),
    ("", "if anything, is in status.md itself"),
    # A non-empty string that is not one of the seven. Membership against `SUPERSEDE_OUTCOMES` is
    # what makes it fall through instead of being named as though `run_report` had produced it.
    ("not_a_verdict", "if anything, is in status.md itself"),
    (0, "if anything, is in status.md itself"),
    ((), "if anything, is in status.md itself"),
]


@pytest.mark.parametrize(("verdict", "expected"), _EARLIER_HALT_CLAUSES)
def test_the_earlier_halt_clause_claims_a_section_only_where_one_is_rendered(
    verdict: Any, expected: str
) -> None:
    """`_earlier_halt_clause` over all seven verdicts and four non-verdicts, and it never raises.

    The pairing that matters is the first row against the rest: `_earlier_halt_section` returns `""` for
    `SUPERSEDE_ABSENT` and a section for the other six, so `absent` is the only value that licenses
    "carries no earlier-halt section". The four non-verdicts are the never-raise half:
    a hand-built ledger, a rehydrated one from another version, `None` for "did not say".
    """
    from autonomous_agent import cli

    clause = cli._earlier_halt_clause(verdict)
    assert expected in clause
    if verdict != SUPERSEDE_ABSENT:
        assert (
            "carries no earlier-halt section" not in clause
        ), "only the one outcome that renders nothing may deny the section"


# `LEDGER_ATTEMPT_KEYS`'s membership is pinned once, beside the constant, in
# `tests/unit/test_terminal_nodes.py::test_the_attempt_scoped_keys_are_named_in_one_place` — not twice. What
# this file tests about it is the behaviour: the resume above must not inherit the earlier attempt's report.


# The state below: `LEDGER_REPORT_WRITTEN` set — so `run_report`'s write returned — and no `status.md`
# on disk. The completion branch needs *both*, so this falls past it, and the two branches it lands in
# must not say "no `status.md` was written", denying a write that returned. Nothing in this product
# removes a report, so no route reaches it; these are the frame's answer to a state it cannot
# produce, and the answer has to be the two facts.
@pytest.mark.parametrize("with_halt", [True, False], ids=["beside-a-halt", "alone"])
def test_a_report_whose_write_returned_but_is_not_on_disk_is_not_called_unwritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], with_halt: bool
) -> None:
    """`mine` true, `status.md` absent: both tails must report the write, not deny it.

    Driven against `_report_completion` directly, for the reason the unreadable-directory and no-document
    shapes are: it is unreachable through the graph. `run_report` sets `LEDGER_REPORT_WRITTEN` only after its
    write returns, and nothing here deletes a report afterwards — so this is a report and not a diagnosis.

    "no `status.md` was written, so this run produced no report" would be false of a write that
    returned — a sentence asserting more than the facts it was built from.

    Still exit **1** in both shapes and still nothing on stdout: this attempt has no report *on disk* to
    report there, whatever its write returned.
    """
    from autonomous_agent import cli

    settings = build_settings(tmp_path)
    ledger = new_run(settings, f"vanished-report-{with_halt}")
    ledger[LEDGER_REPORT_WRITTEN] = True
    run_dir = Path(ledger["run_dir"])
    if with_halt:
        write_pipeline_halt(ledger, RuntimeError("boom"))

    assert cli._report_completion(ledger) == 1
    assert not (
        run_dir / "status.md"
    ).exists(), "the shape under test: the write returned, the file is gone"

    captured = capsys.readouterr()
    assert captured.out == "", "no `run complete`: there is no report in the directory to report"
    assert "write returned" in captured.err, "the fact the old wording denied"
    assert (
        "no status.md was written" not in captured.err
    ), "the under-claim: this attempt's write returned, so a report was written"
    assert "produced no report" not in captured.err, "same under-claim in the halted branch's tail"
    if with_halt:
        assert "run halted" in captured.err
        assert "no status.md is in that directory now" in captured.err
    else:
        assert "now holds neither status.md nor HALT.md" in captured.err


# --- prompt.md: the run's input, in both roots, from the first line of the run --------------------
#
# `prompt.md` holds the original prompt the Business Agent receives, beside `requirements.md`,
# `design.md` and `tasks.md`. `seed.json` records the prompt too, but it is JSON rather than a
# document, and `write_artifact` puts it in the run directory only, so without `prompt.md` the
# deliverable directory a human is handed would hold the three documents and no record of the ask.


async def test_a_run_writes_the_prompt_document_to_both_roots(tmp_path: Path) -> None:
    """The headline: `prompt.md` lands beside the other three, in both roots, verbatim.

    Asserted against the *deliverable* copy as well as the run's own, because the deliverable is the
    half `seed.json` never reaches.
    """
    settings = build_settings(tmp_path)
    prompt = "unify reach across the three companies"
    seed = Seed(prompt=prompt, source="cli", reference=None)

    ledger = await run_pipeline(seed, role_nodes(), settings, "run-p", lambda i: "1")

    for root in (Path(ledger["run_dir"]), Path(ledger["artifacts_dir"])):
        document = (root / "prompt.md").read_text()
        assert document.startswith("# Prompt — `run-p`"), root
        # **`prompt_from_document`, not `endswith`.** The prompt is not the tail of the file: an end
        # marker and a trailer follow it so that a reader can see where the input stops.
        assert prompt_from_document(document) == prompt + "\n", f"verbatim, delimited: {root}"
        assert "**Source:** `cli`" in document
    assert (
        "prompt.md" in (Path(ledger["run_dir"]) / "status.md").read_text()
    ), "the report's Documents section is a reading order, and the ask is where a reader starts"


async def test_a_run_that_halts_at_the_first_gate_still_records_what_it_was_asked(
    tmp_path: Path,
) -> None:
    """Why it is written before the graph rather than by a role or by `run_report`.

    Every other document is written by the role that authored it, so this run — refused by `req_gate`
    with the Business Agent's own `blocked` verdict — has none of them, and its `HALT.md` explains the
    refusal. Without `prompt.md` the directory would say why the run stopped and not what it was asked
    to do, which is the pairing an operator reading a halt actually needs.
    """
    settings = build_settings(tmp_path)
    seed = Seed(prompt="reconcile two contradictory mandates", source="cli", reference=None)

    ledger = await run_pipeline(
        seed, role_nodes(business=BLOCKED), settings, "run-halted", lambda i: "1"
    )

    run_dir = Path(ledger["run_dir"])
    assert (run_dir / "HALT.md").is_file(), "the shape under test: a refusal at the earliest gate"
    assert not (run_dir / "requirements.md").exists(), "no role authored anything"
    assert prompt_from_document((run_dir / "prompt.md").read_text()) == seed.prompt + "\n"
    assert (Path(ledger["artifacts_dir"]) / "prompt.md").is_file(), "the deliverable copy too"


async def test_a_resume_writes_the_prompt_document_without_opening_a_second_directory(
    tmp_path: Path,
) -> None:
    """A resume writes it too, and that is idempotent rather than a second version.

    Two things could go wrong and neither may: a replay must not produce a *different* prompt document
    (the prompt is read back out of `seed.json`, which is where this attempt's prompt came from), and
    it must not write into a second execution directory — the same property `artifacts_dir` is recorded
    for. It is also what puts the document in the directory of a run that lacks it, which
    is tested here by deleting it and resuming.
    """
    settings = build_settings(tmp_path)
    seed = Seed(prompt="unify reach", source="cli", reference="resumed-p")
    first = await run_pipeline(seed, role_nodes(), settings, "resumed-p", lambda i: "1")
    original = (Path(first["run_dir"]) / "prompt.md").read_text()
    (Path(first["run_dir"]) / "prompt.md").unlink()
    (Path(first["artifacts_dir"]) / "prompt.md").unlink()

    resumed = await resume_pipeline("resumed-p", role_nodes(), settings, lambda i: "1")

    assert (
        Path(resumed["run_dir"]) / "prompt.md"
    ).read_text() == original, "the same bytes: a replay of the same run with the same prompt"
    assert (Path(resumed["artifacts_dir"]) / "prompt.md").is_file()
    assert sorted(p.name for p in settings.artifacts_dir.iterdir()) == [
        Path(first["artifacts_dir"]).name
    ], "a resume must not open a second execution artifacts directory"
