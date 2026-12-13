"""The integration pass's frame: a failure inside it is *reported*, not fatal.

The stage it frames is the Developer's **integration pass** — the Developer construction run once
over the whole tree after the fan-out (`roles/factory.build_developer`, assignment `integration`,
label `developer[integration]`). The node id is `integration`, the events are
`integration`/`unfinished` and `integration`/`no_report`, the ledger key is `integration_report` and
the report model is `IntegrationReport`.

**What the frame does.** An exception out of the pass would end the run, and `status.md`,
`diff.patch`, the traceability matrix and the fulfilment annotation would be lost about work that is
already on disk and already checked by every gate. So the stage catches its own failures and returns
a report saying it did not finish, and `run_report` still writes `status.md` with the reason in it.

**The integration pass, and only it.** A story's Developer keeps `HALT.md`: a Developer that failed —
most sharply, one that aimed outside its jail — has produced nothing correctable, the graph is
acyclic so there is nobody to hand a correction to, and a human is who should see it. The catch is
therefore per node, applied at one `add_node` line in `graph.py`, and
`tests/unit/test_graph_shape.py` fails if it wraps a second role.

**The graph keeps its node ids, its edges and its one pass.** This is a wrapper around the role at
`add_node`, with the node id passed explicitly, so the topology that enforces "each role runs exactly
once" cannot see it. `RoleNodes.integration` stays the `Agent` `build_roles` built: an `Agent`'s
sandbox cannot be swapped after construction.

**This frame is the only place a result can still be substituted.** By the time
`cli._drive_or_halt` sees the exception the graph has already aborted: `Graph._execute_node` marks
the node FAILED and re-raises to stop execution (fail-fast, SDK `multiagent/graph.py`), so
`run_report` never fires.

**Four properties are load-bearing.**

1. **`except Exception`, never `except BaseException`.** `asyncio.CancelledError` and
   `KeyboardInterrupt` are `BaseException` subclasses and must keep propagating, because the CLI's
   cancellation handling is downstream of this frame and `autonomous_agent/harness/abx_harness.py` bounds an
   arm-X trial with `asyncio.wait_for`, whose `TimeoutError` contract depends on a `CancelledError`
   still being in flight when the awaited frame unwinds. A wider catch would convert an externally
   cancelled run into "the pass did not finish", then write files while the task was cancelling.
2. **`Status.COMPLETED`, never `Status.FAILED`.** `Graph._build_node_input` includes a dependency's
   payload only when `edge.from_node in self.state.completed_nodes`, so a FAILED result would hand
   `run_report` the stakeholder prompt instead of a report — no build line at all — and leave the
   `GraphResult` FAILED.
3. **`accumulated_usage` is forwarded.** `autonomous_agent/harness/accounting.py::usage_by_role` reads
   `node_result.accumulated_usage` per node, and cache tokens exist *only* at that level (the graph
   sums three keys). A wrapper reporting zeros would drop the pass out of arm X's per-role token
   figures with no error at all.
4. **Nothing in the failure path may raise.** A frame that exists to stop a survivable failure ending
   the run must not end the run itself, so every helper below is internally guarded and documented as
   unable to raise, on the discipline `activity.log_audit_event` states.

**The exception arrives wrapped.** A `GuardrailViolation` does **not** arrive here as a
`GuardrailViolation`: Strands' event loop wraps anything outside its own short list in an
`EventLoopException`, so `isinstance(exc, GuardrailViolation)` is **False** and the violation sits at
`exc.__cause__` and at `exc.original_exception`, on both refusal routes (`check_tool_name` and the
path jail). Hence `_chain`: the tool and the path are recovered by walking the links with `getattr`.

**What the frame recovers** is the *reporting* of the work (`status.md`, `diff.patch`, the matrix,
the fulfilment annotation), not the work, and it does not make the pass more likely to succeed. The
`integration`/`unfinished` trace event and the build line's own state are the only things keeping
"the stage did not finish" distinguishable from "the build failed" and from "there was no
workspace".
"""

from __future__ import annotations

import functools
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from strands.agent.agent_result import AgentResult
from strands.multiagent.base import MultiAgentBase, MultiAgentResult

from autonomous_agent.activity import log_audit_event, truncate
from autonomous_agent.config import INTEGRATION_LABEL
from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.ledger import RunLedger
from autonomous_agent.nodes.base import (
    add_counts,
    as_multiagent_result,
    node_result,
    spent,
    usage_counts,
    with_usage,
)
from autonomous_agent.nodes.diff import is_run_furniture, origin_patches, paths_since_origin
from autonomous_agent.nodes.test_preflight import (
    BUILD_RECIPE_KEY,
    baseline_block,
    classify_after_build,
    parse_reports,
    recipe_block,
    with_block,
)
from autonomous_agent.toolchain import MAVEN, Toolchain

#: The node id and the trace events' `node`. One constant because the two have to agree: `graph.py`
#: passes the id explicitly and `tests/integration/test_graph_routing.py` pins `execution_order` as a
#: list of literals. The events' `role` is `INTEGRATION_LABEL`.
INTEGRATION_NODE = "integration"

#: The trace event's `phase`. **Deliberately not `exit`, and the `node` above is deliberately not
#: `guidance`**, because `trace.jsonl` is shared: `nodes/terminal.py` selects `phase == "exit"` for the
#: traceability matrix and `node == "guidance"` for the provenance table. It is also neither `tool` nor
#: `model`, so `activity.recount_events` ignores it — which matters here specifically, because a
#: refused call is *already* counted exactly once as a `denied_tool_calls` (an `attempt` line with
#: no `result` line) and a second event that counted would double it.
#:
#: `unfinished` rather than `failed`: the node did not fail, it reported. The one existing precedent for
#: a non-node bookkeeping event in this log is `cli.py`'s `sandbox`/`teardown_failed`, which carries the
#: same comment for the same reason.
PHASE_UNFINISHED = "unfinished"

#: The trace event's `phase` for a role result that carried no `IntegrationReport`: the stage
#: returned, but produced no report (a turn of text and no output-tool call). Not `unfinished`
#: (nothing raised) and, like it, neither `tool` nor `model`, so `activity.recount_events` ignores it.
PHASE_NO_REPORT = "no_report"
#: The ledger key that names a stage without a report - set to `REPORT_MISSING` on the no-report path
#: and on the exception path, never set when a report came (`_classify`'s record carries
#: `integration_report: present | missing` for the harness either way). `nodes/terminal.py` reads the
#: record; `harness/test_repairs.arm_x_repairs` carries the key when no record exists.
INTEGRATION_REPORT_KEY = "integration_report"
REPORT_MISSING = "missing"
REPORT_PRESENT = "present"
#: How much of the report-less turn's text the `no_report` event and the frame's reason quote.
NO_REPORT_HEAD_CHARS = 200

#: How many links of the `__cause__`/`original_exception` walk are kept, **counting the exception
#: itself**. Bounded because this runs on the failure path of a paid run and a cyclic or absurdly deep
#: chain must cost a missing tool name rather than a hang; `_chain` is cycle-safe as well, so the bound
#: is belt and braces. The wrapped shape needs 2 (`EventLoopException` -> `GuardrailViolation`), so 4
#: leaves room for one more SDK layer without leaving room for a walk worth worrying about.
_CHAIN_DEPTH = 4


def _describe(exc: BaseException) -> str:
    """`Type: message`, on one line, bounded — and it cannot raise.

    Flattened because this string lands in two places that are line-oriented: `status.md` renders each
    `IntegrationReport.failures` entry as a single `- ` bullet, and the reason is also interpolated into a
    note *paragraph* under the build line, where a newline would end the paragraph early. A provider's
    validation error can quote a whole conversation, and a Maven failure quotes a stack trace.

    Bounded through `activity.truncate` rather than a local limit, because the same string goes into
    `trace.jsonl`, which is read with `grep`: two spellings of "truncated here" would be two things a
    reader has to know about.

    `str(exc)` is arbitrary provider code, so it is guarded: an exception raised *while describing*
    an exception would reach `Graph._execute_node` and end the run.
    """
    try:
        return truncate(" ".join(f"{type(exc).__name__}: {exc}".split()))
    except Exception:  # noqa: BLE001 - a lost description must not become a lost run
        try:
            return type(exc).__name__
        except Exception:  # noqa: BLE001
            return "unknown exception"


def _attr(obj: object, name: str) -> Any:
    """One attribute, or `None` — even when the object's `__getattr__` raises. Cannot raise.

    The only place this module touches an unknown object's attributes: the objects here are arbitrary
    exceptions from arbitrary providers, and one with a hostile or lazily-computing `__getattr__`
    must not lose the run. `getattr(..., None)` alone does not cover it — the default handles a
    *missing* attribute, not a lookup that raises.
    """
    try:
        return getattr(obj, name, None)
    except Exception:  # noqa: BLE001 - see the docstring; a lost field must not become a lost run
        return None


def _chain(exc: BaseException) -> list[BaseException]:
    """`exc` and the exceptions it wraps, outermost first: bounded, cycle-safe, and never raising.

    Both links are followed because both are how the wrapped shape carries the real failure:
    `EventLoopException.__init__` stores `original_exception`, and `raise ... from ...` sets
    `__cause__`.

    The choice between them is `is None` and not `or`: `or` would truth-test an arbitrary provider
    exception outside `_attr`'s guard, so an exception whose `__cause__` defines a raising `__bool__`
    would make this function raise out of `invoke_async`'s `except Exception` handler, and a merely
    *falsy* `__cause__` (`__len__` returning 0) would truncate the walk and lose the refused tool and
    path.
    """
    out: list[BaseException] = [exc]
    while len(out) < _CHAIN_DEPTH:
        nxt = _attr(out[-1], "__cause__")
        if nxt is None:
            nxt = _attr(out[-1], "original_exception")
        if not isinstance(nxt, BaseException) or any(nxt is seen for seen in out):
            break
        out.append(nxt)
    return out


def _refusal_facts(chain: list[BaseException]) -> tuple[str | None, str | None, str | None]:
    """The refused tool, the refused path, and the wrapped cause's type name — as data, not prose.

    `GuardrailViolation` carries `tool` and `path` as fields precisely so a caller recording a refusal
    builds its record from them rather than by re-parsing an English sentence. This is that caller, and
    it has to reach through the wrapper to find them (see the module docstring). The cause's type name
    is returned beside them because it is the thing a reader of `trace.jsonl` actually wants: the outer
    type is `EventLoopException` for every hook failure and says nothing.

    Cannot raise: **every** lookup goes through `_attr`, including the type name — a class's `__name__`
    is an ordinary attribute and a metaclass can intercept it. Every result is type-checked before it
    is used besides, since an attribute called `tool` on an exception need not be a string.
    """
    tool: str | None = None
    path: str | None = None
    cause = _attr(type(chain[1]), "__name__") if len(chain) > 1 else None
    cause = cause if isinstance(cause, str) else None
    for link in chain:
        candidate_tool = _attr(link, "tool")
        candidate_path = _attr(link, "path")
        if isinstance(candidate_tool, str) or isinstance(candidate_path, str):
            tool = candidate_tool if isinstance(candidate_tool, str) else None
            path = candidate_path if isinstance(candidate_path, str) else None
            break
    return tool, path, cause


def _reason(exc: BaseException, tool: str | None) -> str:
    """The one-line reason that goes into the report and the trace event. Cannot raise.

    The refused tool is appended rather than left to the message because the path-jail refusal's own
    text names the path and not the tool, and "which tool was refused" is the first thing a reader of
    `status.md` wants to know.
    """
    described = _describe(exc)
    if not tool:
        return described
    return truncate(f"{described} (refused tool: {tool})")


def _unfinished_report(reason: str) -> IntegrationReport:
    """The report the stage returns when it did not finish. Deterministic; cannot raise.

    Every unstated field is unstated because nothing observed it: the stage was cut short, so no
    compilation was attempted on this run's code and no check was made for the workspace. `None` there
    means what it means everywhere else in this model — *the pass did not say*. `build_ok` is `False`
    because it is a required two-state field; `did_not_finish` beside it is what stops that `False`
    being read as a build that ran and failed, and `nodes/terminal.py` renders the two together for
    that reason.

    The reason is carried three times, and the three land in different places in `status.md`:
    `did_not_finish` drives the **header** state and its note, `failures` renders under
    `## Failures`, and `status_markdown` under `## Integration report`.
    """
    return IntegrationReport(
        build_ok=False,
        compiled=None,
        workspace_present=None,
        tests_passed=0,
        tests_failed=0,
        failures=[reason],
        status_markdown=(
            f"**This section was written by the pipeline, not by the Executer.** The Executer stage "
            f"did not finish, so there is no report from it. What the pipeline caught:\n\n"
            f"```\n{reason}\n```\n\n"
            f"No build was attempted from this run's point of view and no tests were observed: the "
            f"counts in the header above are zeros this node recorded, not results. Whatever the run "
            f"produced before the stage stopped is unaffected and is reported above."
        ),
        did_not_finish=reason,
    )


def _text_head(result: Any) -> str:
    """The first `NO_REPORT_HEAD_CHARS` characters of the result's message text, on one line."""
    message = getattr(result, "message", None)
    content = message.get("content", []) if isinstance(message, dict) else []
    text = "".join(
        str(block["text"]) for block in content if isinstance(block, dict) and "text" in block
    )
    head = " ".join(text.split())
    return head if len(head) <= NO_REPORT_HEAD_CHARS else head[:NO_REPORT_HEAD_CHARS] + "…"


def _no_report_reason(head: str) -> str:
    """The `did_not_finish` reason for a stage that returned without an `IntegrationReport`: what came
    back instead, quoted, so the header's `not attempted` paragraph says what the reader would
    otherwise have to grep the trace for."""
    return f'the integration pass returned no IntegrationReport: its last turn was text only ("{head}")'


def _usage_burned(role: Any) -> dict[str, int] | None:
    """The tokens the role had already spent when it failed, or `None`. Cannot raise.

    The frame returns a result, so the harness prices the trial from the `GraphResult` rather than
    from the ledger harvest, and a substituted node reporting zeros would leave the whole stage out of
    the priced figure. So the role's own accumulated usage is copied onto the substituted result. It
    is read from `event_loop_metrics.accumulated_usage`, which is the same object `activity.py`'s
    harvest reads, so the two instruments agree.

    **The bound: this is a floor, exactly as the harvest is.** It is every model call the role
    *completed*; whatever was in flight when it failed is not in it. Every lookup goes through
    `_attr`, because this runs on the failure path of a paid run and a missing token count must not
    cost the run its report — `None` here leaves the zeros in place. The key selection and the type
    checks are `nodes.base.usage_counts`, shared with `nodes/dev_pool.py`'s per-child harvest: what
    may be copied off an `accumulated_usage` is one list in one place, because `_as_usage` silently
    drops anything else.
    """
    return usage_counts(_attr(_attr(role, "event_loop_metrics"), "accumulated_usage"))


def _preflight_usage(preflight: Any) -> dict[str, int] | None:
    """The tokens the test-preflight instance spent, or `None`. The preflight is an instance of the
    role run before the build - `TestPreflight.agent`, a `ContainedAgent` after `contain()` or an
    in-process Agent - and it is no graph node, so its spend reaches the per-role table only through
    this node's figure. Cannot raise: every lookup goes through `_attr`."""
    return _usage_burned(_attr(preflight, "agent"))


def _spent_here(role: Any, preflight: Any) -> dict[str, int] | None:
    """Role plus preflight, the figure the integration node reports on every path."""
    return add_counts(_usage_burned(role), _preflight_usage(preflight))


def _carrying_usage(wrapped: MultiAgentResult, role: Any, preflight: Any) -> MultiAgentResult:
    """The happy path's result with the spend on it.

    `as_multiagent_result` forwards `result.metrics.accumulated_usage`, which is the SDK's cumulative
    figure for an in-process role and **zeros for a contained one**: `dispatcher.result_of` builds the
    container's `AgentResult` without metrics, and the spend sits on the `ContainedAgent`'s
    `event_loop_metrics.accumulated_usage` instead - the object `_usage_burned` reads on the failure
    paths. So: the wrapped result's own figure when it holds one, else the role's; plus the preflight
    instance's on either path.
    """
    node = wrapped.results.get(INTEGRATION_NODE)
    own = usage_counts(dict(_attr(node, "accumulated_usage") or {}))
    base = own if spent(own) else _usage_burned(role)
    combined = add_counts(base, _preflight_usage(preflight))
    return with_usage(wrapped, INTEGRATION_NODE, combined) if combined else wrapped


# --- the changed modules ---------------------------------------------------------------------------

#: The event of a pass whose tree started with origin patches: `modules` handed, `origin_patches`,
#: and `modules_from_origin_only` - what `git diff HEAD` alone would have added.
PHASE_CHANGED_MODULES = "changed_modules"
#: The scoped run the brief names: the changed modules and everything that depends on them (`-amd`).
SCOPED_RUN = "mvn -o -fae -pl {modules} -amd test"
#: Said when the root differs from the commit only by what the tree started with.
STARTED_WITH_SENTENCE = (
    "The root `pom.xml` differs from the commit in `git diff`, and that difference was there before "
    "any story ran (the tree's starting state): no story changed it, so it is not a reason for the "
    "full reactor."
)


def _git_lines(workspace: Path, *args: str) -> list[str] | None:
    """`git <args>` in `workspace`, one stripped line per entry; `None` when git is missing, refuses or
    fails. Short timeout: this runs on the pipeline's thread, before the pass is invoked."""
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=workspace,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except OSError, subprocess.SubprocessError:
        return None
    if completed.returncode != 0:
        return None
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def is_work_tree_root(workspace: Path) -> bool:
    """True only when `workspace` is itself the top of a git work tree - the shape the harness hands
    the pipeline (a corpus worktree), never a run directory that merely sits inside some checkout
    (the same rule as `nodes/diff._is_work_tree_root`). The ordinary run's empty `workspace/` is not.
    """
    if not workspace.is_dir():
        return False
    top = _git_lines(workspace, "rev-parse", "--show-toplevel")
    if not top:
        return False
    try:
        return Path(top[0]).resolve() == workspace.resolve()
    except OSError:  # pragma: no cover - an unresolvable path is simply not the work tree root
        return False


def _module_of(workspace: Path, relative: str) -> str:
    """The nearest ancestor directory of `relative` holding a `pom.xml`, relative to the workspace;
    `.` for the root (and for a path under no module at all: a change the root reactor owns)."""
    parts = [part for part in relative.split("/") if part and part != "."]
    for depth in range(len(parts) - 1, 0, -1):
        candidate = "/".join(parts[:depth])
        if (workspace / candidate / "pom.xml").is_file():
            return candidate
    return "."


def changed_modules(workspace: Path, patches: Sequence[str] = ()) -> list[str]:
    """The Maven modules this run changed in `workspace`: every path of `git diff --name-only
    HEAD` (staged work counts) and of `git ls-files --others --exclude-standard` (new files git does not
    ignore - `target/` output is not a change), each mapped to the nearest ancestor directory holding a
    `pom.xml` (`.` for the root), sorted and unique. `[]` when the directory is not the top of a git
    work tree, when git fails, or when nothing changed; never raises.

    `-pl <these> -amd` builds the changed modules and what depends on them, which is what the pass
    checks: every story's child has already built and tested its own module.

    `patches` - `diff.origin_patches(ledger)` - are the patch files the tree started with beyond
    `HEAD` (the harness's build overlay: the root build file). With patches the paths are the ones
    that differ from `HEAD` with them applied (`diff.paths_since_origin`, what the run's own diff is
    measured against), so the root is listed only when the run changed a root-owned path itself; a
    patch that is missing or does not apply leaves the `HEAD` reading - the whole tree.
    """
    if not is_work_tree_root(workspace):
        return []
    since_origin = paths_since_origin(workspace, patches) if patches else None
    if since_origin is not None:
        return _modules_of(workspace, since_origin)
    tracked = _git_lines(workspace, "diff", "--name-only", "HEAD")
    if tracked is None:
        tracked = _git_lines(workspace, "diff", "--name-only") or []
    untracked = _git_lines(workspace, "ls-files", "--others", "--exclude-standard") or []
    return _modules_of(workspace, [*tracked, *untracked])


def _modules_of(workspace: Path, paths: Sequence[str]) -> list[str]:
    """The modules of the changed `paths`, the run's own furniture left out: the Developers' build
    lock sits untracked at the tree's root from the first build on and would list the root - the
    whole tree - on every run; `diff.is_run_furniture` names what is never a change."""
    return sorted({_module_of(workspace, path) for path in paths if not is_run_furniture(path)})


def changed_modules_block(modules: list[str], started_with: Sequence[str] = ()) -> dict[str, Any]:
    """The `## Changed modules` block appended to the pass's input: the modules and the scoped command
    `mvn -o -fae -pl <m1>,<m2> -amd test`; when nothing changed, it says so and names the whole-tree
    command, since there is no list to scope to. A `{"text": ...}` block like `baseline_block`.

    `started_with`: the modules that differ from the commit only by what the tree started with. With
    the root among them and not among `modules` the block says so - the pass reads `git diff` itself
    and sees the root build file there."""
    lines = ["## Changed modules", ""]
    if modules:
        lines.append("The modules this run changed (nearest `pom.xml` of every changed path):")
        lines.append("")
        lines += [f"- `{module}`" for module in modules]
        lines.append("")
        lines.append(
            f"Run `{SCOPED_RUN.format(modules=','.join(modules))}`: these modules and every module "
            "that depends on them. The full reactor only when `-amd` reaches more than half of it or "
            "the root `pom.xml` / a shared module changed; say what ran and why in `build_scope`."
        )
    else:
        lines.append(
            f"No module changed according to git. Run the whole tree once, `{MAVEN.whole_literal}`, "
            "and say so in `build_scope`."
        )
    if modules and "." in started_with and "." not in modules:
        lines.append("")
        lines.append(STARTED_WITH_SENTENCE)
    return {"text": "\n".join(lines)}


#: The ledger's partial record, written by `dev_pool.note_partial`; here because `terminal` imports
#: this module and `dev_pool` reaches `terminal`.
PARTIAL_KEY = "partial"
#: How many lines of a landing failure's error the partial block quotes.
PARTIAL_ERROR_LINES = 2


def partial_block(partial: Any) -> dict[str, Any] | None:
    """The `## Partial` block appended to the pass's task when `ledger["partial"]` exists: one
    sentence naming the stories that were not built and why, one per story whose patch did not apply
    with the first lines of its error. `None` when there is nothing to say. Never raises.
    """
    try:
        if not isinstance(partial, Mapping):
            return None
        lines: list[str] = []
        stories = [str(s) for s in partial.get("stories") or ()]
        if stories:
            lines.append(
                f"This run is partial: stories {', '.join(stories)} were not built "
                f"({partial.get('why') or 'unknown'}); build and test what landed, and report them "
                "as missing."
            )
        for entry in partial.get("landing") or ():
            if not isinstance(entry, Mapping):
                continue
            error = [ln.strip() for ln in str(entry.get("error") or "").splitlines() if ln.strip()]
            lines.append(
                f"Story {entry.get('story')}'s patch did not apply: "
                f"{'; '.join(error[:PARTIAL_ERROR_LINES]) or 'no error recorded'}"
            )
        if not lines:
            return None
        return {"text": "\n".join(["## Partial", "", *lines])}
    except Exception:  # noqa: BLE001 - the sentence is advice; the pass runs without it
        return None


class IntegrationNode(MultiAgentBase):
    """The integration pass's role, wrapped so its failures are reported instead of ending the run.

    A `MultiAgentBase` rather than an `Agent` subclass: an `Agent` subclass overriding `stream_async`
    would have to hand-build an `AgentResult` (including an `EventLoopMetrics`) and depend on the
    SDK's `{"result": ...}` event-dict shape.

    **Three** SDK behaviours do not apply to a node that is not an `Agent`, and none is reachable on
    this wiring: `GraphNode.reset_executor_state` captures `messages`/`state` only via `hasattr`, and
    it fires on a revisit that an acyclic graph has no way to produce; `Graph._activate_interrupt`
    captures an Agent's interrupt state only `if isinstance(node.executor, Agent)`, and the pass holds
    no interrupt-capable tool — `resolve_gap` on the Business Agent is the only one in the pipeline;
    and `_validate_node_executor`'s build-time refusal of an Agent carrying a `_session_manager` is
    skipped for this node alone, because the Agent is inside the wrapper where that `isinstance`
    cannot see it (the product sets no session manager anywhere).

    Only `invoke_async` is overridden: `MultiAgentBase.stream_async` awaits it and yields one
    `{"result": ...}` event, which is exactly what the graph's `MultiAgentBase` branch consumes. The
    role's own stream events are not forwarded into `MultiAgentNodeStreamEvent` — nothing here
    consumes them (every role is built `callback_handler=None`, and the hooks are registered on the
    Agent and are untouched).
    """

    def __init__(
        self,
        role: Any,
        ledger: RunLedger | None,
        preflight: Any | None = None,
        *,
        toolchain: Toolchain = MAVEN,
    ) -> None:
        super().__init__()
        #: The role itself — the `Agent` `build_roles` built, or a `FunctionNode` stand-in in tests.
        self.role = role
        #: Where the `unfinished` event is recorded. `None` on the ledger-less dry-run build path, which
        #: `activity.log_audit_event` already no-ops for, so there is no second check of it here.
        self.ledger = ledger
        #: The test preflight's runner (`nodes/test_preflight.TestPreflight`) when the run has one:
        #: its baseline is appended to the pass's task as one block, and after the build every
        #: repaired pre-existing test is classified (`classify_after_build`). `None`: neither happens.
        self.preflight = preflight
        #: The run's build toolchain: decides which test reports the post-build classification reads
        #: (`parse_reports`). `MAVEN` by default.
        self.toolchain = toolchain
        self.name = INTEGRATION_NODE

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> MultiAgentResult:
        """Run the role; on any `Exception`, report that the stage did not finish.

        `invocation_state` is forwarded **by keyword**, the one spelling both node kinds accept:
        `Agent.invoke_async` declares it keyword-only, a `MultiAgentBase.invoke_async` takes it
        positional-or-keyword. Wrapping only real `Agent`s would make this behaviour untestable through
        the real graph, since every role stand-in in the suite is a `FunctionNode`.

        The result conversion sits **inside** the `try`. A role returning something that is neither
        result type can only be a defect in this repo rather than a model's doing, and the outcome
        for a defect at this node is the same as for anything else here: the run keeps its documents
        and the report says the stage did not finish and why.

        **`except Exception` and never `except BaseException`.** `asyncio.CancelledError` and
        `KeyboardInterrupt` derive from `BaseException`, not from `Exception`, and they **must** keep
        propagating: the CLI's cancellation handling sits downstream of this frame and
        depends on the cancellation reaching it, and `autonomous_agent/harness/abx_harness.py` bounds an arm-X trial with
        `asyncio.wait_for`, whose `TimeoutError` contract depends on a `CancelledError` still being in
        flight when the awaited frame unwinds. Swallowing one here would report "the pass did not
        finish" about a run that was *killed*, write files while the task was cancelling, and make a
        killed trial journal as a scored completion.

        `asyncio.TimeoutError is TimeoutError` and *is* an `Exception` in 3.11+, so a `TimeoutError`
        raised **inside** the stage is caught and reported here (a stage that timed out did not
        finish). That is not the harness's cancellation, which arrives as `CancelledError` in this
        frame and becomes `TimeoutError` only in the frame doing the awaiting.
        """
        # The baseline first: awaited - the preflight runs beside the authoring roles and is long
        # done by now - and appended to the task as one block for the pass's audience. A preflight
        # that measured nothing appends nothing, and `result()` never raises.
        baseline = await self.preflight.result() if self.preflight is not None else None
        if baseline is not None:
            task = with_block(task, baseline_block(baseline, audience="integration"))
        # The command and properties the preflight built each repository with, when it
        # published any.
        recipe = recipe_block(self.ledger.get(BUILD_RECIPE_KEY)) if self.ledger else None
        if recipe is not None:
            task = with_block(task, recipe)
        # Then the changed modules: on a Maven run whose workspace is the
        # top of a git work tree - the harness's corpus worktree - the modules this run changed and the
        # scoped `-pl … -amd` command, as one block after the baseline. The ordinary run's empty
        # `workspace/`, a Node run and the ledger-less path hand the task on unchanged.
        workspace = (
            Path(str(self.ledger["workspace"]))
            if self.ledger and "workspace" in self.ledger
            else None
        )
        if (
            workspace is not None
            and self.toolchain.name == MAVEN.name
            and is_work_tree_root(workspace)
        ):
            # Against the tree the run started with (the pin plus the origin patches).
            patches = origin_patches(self.ledger or {})
            modules = changed_modules(workspace, patches)
            from_head = changed_modules(workspace) if patches else modules
            started_with = [m for m in from_head if m not in modules]
            task = with_block(task, changed_modules_block(modules, started_with))
            if patches:
                log_audit_event(
                    self.ledger,
                    {
                        "node": INTEGRATION_NODE,
                        "phase": PHASE_CHANGED_MODULES,
                        "role": INTEGRATION_LABEL,
                        "modules": modules,
                        "origin_patches": len(patches),
                        "modules_from_origin_only": started_with,
                    },
                )
        #: A partial run's pass is told what is missing (in the task, not the system prompt).
        block = partial_block(self.ledger.get(PARTIAL_KEY)) if self.ledger else None
        if block is not None:
            task = with_block(task, block)
        started = time.time()
        try:
            result = await self.role.invoke_async(task, invocation_state=invocation_state, **kwargs)
            # An `AgentResult` that carries no `IntegrationReport`: the stage returned and reported
            # nothing - a role that answered in prose or never called its output tool. Said, on the
            # record, and rendered as the did-not-finish frame, because that is the state for "there
            # is no build report". A `MultiAgentResult` (a `FunctionNode` stand-in), an interrupt and
            # a shape the frame does not understand go through `_as_multiagent_result`.
            no_report = (
                isinstance(result, AgentResult)
                and getattr(result, "stop_reason", None) != "interrupt"
                and not isinstance(getattr(result, "structured_output", None), IntegrationReport)
            )
            if no_report:
                head = _text_head(result)
                log_audit_event(
                    self.ledger,
                    {
                        "node": INTEGRATION_NODE,
                        "phase": PHASE_NO_REPORT,
                        "role": INTEGRATION_LABEL,
                        "stop_reason": getattr(result, "stop_reason", None),
                        "text_head": head,
                    },
                )
                if self.ledger is not None:
                    self.ledger[INTEGRATION_REPORT_KEY] = REPORT_MISSING
            else:
                wrapped = _carrying_usage(_as_multiagent_result(result), self.role, self.preflight)
            if baseline is not None and self.ledger is not None:
                # After the build, from the workspace's test reports (the toolchain's: surefire, or
                # JUnit XML under Node) newer than the pass's own start (else the preflight's end),
                # the change set and the plan's declarations. Never raises: a classification that
                # failed is a `test_repairs`/`failed` event.
                classify_after_build(
                    self.ledger,
                    baseline,
                    result,
                    newer_than=started,
                    fallback_newer_than=getattr(self.preflight, "finished_at", None),
                    parse=functools.partial(parse_reports, toolchain=self.toolchain),
                )
            if no_report:
                return node_result(
                    INTEGRATION_NODE,
                    _unfinished_report(_no_report_reason(head)),
                    usage=_spent_here(self.role, self.preflight),
                )
            return wrapped
        except Exception as exc:  # noqa: BLE001 - see the docstring; never BaseException
            if self.ledger is not None:
                # No report came out of a stage that raised either.
                self.ledger[INTEGRATION_REPORT_KEY] = REPORT_MISSING
            chain = _chain(exc)
            tool, path, cause = _refusal_facts(chain)
            reason = _reason(exc, tool)
            log_audit_event(
                self.ledger,
                {
                    "node": INTEGRATION_NODE,
                    "phase": PHASE_UNFINISHED,
                    "role": INTEGRATION_LABEL,
                    # Spelled `error` to match the two events that already record an exception in this
                    # log: `write_pipeline_halt`'s and `cli._close_sandbox`'s.
                    "error": reason,
                    # The type a `HALT.md` would have named is the *outer* one, which for every hook
                    # failure is `EventLoopException` and says nothing. This is the one that does.
                    "cause": cause,
                    # `null` rather than omitted when the failure was not a refusal, so the shape a
                    # reader greps for is the same either way.
                    "tool": tool,
                    "path": path,
                },
            )
            # The tokens the role burned before it failed travel with the substituted result: the
            # harness reads them off this result, not off the ledger. See `_usage_burned`.
            return node_result(
                INTEGRATION_NODE,
                _unfinished_report(reason),
                usage=_spent_here(self.role, self.preflight),
            )


def _as_multiagent_result(result: Any) -> MultiAgentResult:
    """One role result, in the shape the graph's `MultiAgentBase` branch reads.

    A `MultiAgentResult` is returned **untouched**: a `FunctionNode` already produces one, and
    re-wrapping it would nest it a level deeper and change what `Graph._build_node_input` stringifies.

    An `AgentResult` is wrapped the way the graph's own `AgentBase` branch wraps one — **field for field
    except `execution_time`.** That branch sets it from a wall-clock delta it takes around the call;
    the `MultiAgentBase` branch copies `multi_agent_result.execution_time`, which nothing here sets,
    so the pass's per-node `execution_time` is `0`. Nothing in the product or the harness reads
    `NodeResult.execution_time`. Two other details matter:

    * **the inner `AgentResult` stays the `NodeResult`'s `result`.** `NodeResult.get_agent_results()`
      flattens a nested `MultiAgentResult` down to it and `_build_node_input` stringifies *that*, which
      for a role Agent returns `structured_output.model_dump_json()` — the exact route the
      `IntegrationReport` JSON takes to `run_report`. It is also why `nodes.base.node_result` is not
      reused here: that stringifies its payload through `json.dumps`, which an `AgentResult` is not.
    * **`accumulated_usage` and `accumulated_metrics` are forwarded**, at both levels. The graph copies
      the outer pair onto the `NodeResult` it stores and sums it into the graph total, and
      `autonomous_agent/harness/accounting.py::usage_by_role` reads the per-node figure — which is the only level
      cache tokens exist at. Zeros here would take the pass out of arm X's per-role token table
      with no error at all.

    `interrupts` and the INTERRUPTED status are replicated for completeness: only `resolve_gap` on the
    Business Agent raises an interrupt. Getting it wrong would be silent — a COMPLETED result with
    the interrupts dropped would have the graph carry on past a role waiting for a human.

    Raises `TypeError` for anything else, and the caller catches it: see `invoke_async`.
    """
    return as_multiagent_result(result, INTEGRATION_NODE)


def build_integration(
    role: Any,
    ledger: RunLedger | None,
    preflight: Any | None = None,
    *,
    toolchain: Toolchain = MAVEN,
) -> IntegrationNode:
    """Wrap the integration pass's role for the graph. Spelled like its neighbour
    `build_req_gate(ledger)`.

    Called from exactly one place, `graph.py`'s `add_node` for the `integration` node, and only on an
    implementing run — with `implement_code` false there is no integration node, so nothing here is
    constructed and this whole module is invisible to a plan-only run, which is the property
    `tests/unit/test_graph_shape.py` pins in both directions.

    A fresh instance per `build_graph` call, which also satisfies the SDK's duplicate-instance check
    (`_validate_node_executor` compares `id(executor)`). `preflight` is the run's `TestPreflight`
    runner, or `None`; `toolchain` is the run's build toolchain: `graph.py` passes
    `toolchain_for(settings.toolchain)`, and `MAVEN` is the default.
    """
    return IntegrationNode(role, ledger, preflight, toolchain=toolchain)
