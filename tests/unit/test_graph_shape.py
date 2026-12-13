"""The graph's *shape* is the enforcement mechanism for "each role runs exactly once".

The Business Agent, the Solutions-Architect and the Developer each run exactly once — no review
gate, no repair round, no per-story developer nodes. The rule is not a counter and there is nothing
to read a counter. It is a property of
the topology: `build_graph` wires a directed **acyclic** graph with one node per role, so a second
visit to a role is unrepresentable rather than merely forbidden. `test_the_pipeline_graph_is_acyclic`
is the test that fails if a loop is introduced, and it is the reason no other test in this
suite has to count role invocations.

The two other properties this file pins are the ones a gap in would be silent:

- **Every gate's exits are exhaustive and mutually exclusive.** A gate with a gap leaves the Graph
  with an empty ready set, which Strands reports as `COMPLETED` — a run that stopped mid-pipeline and
  said it finished. A gate with an overlap runs two successors on one verdict. Both are asserted by
  evaluating the real predicates against a payload of each kind and requiring `sum(...) == 1`.
- **The implement / plan-only branch is decided at build time.** `settings.implement_code` decides
  whether the Executer node exists at all, so a plan-only run has no path to it by any route — not by
  a mis-parsed payload, not by an edited predicate. `build_graph` refuses the inconsistent
  combination rather than silently dropping build-and-test.

Every node here is a stub `FunctionNode`: this file is about wiring, and a real role would need
Bedrock, a container and a Lorekeeper corpus to build.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands.multiagent.base import NodeResult, Status

from autonomous_agent.config import AUTHORING_ROLES, Settings, role_label
from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    GuidanceRecord,
    Requirement,
    RequirementSet,
    Task,
    TaskPlan,
    UserStory,
)
from autonomous_agent.graph import RoleNodes, build_graph
from autonomous_agent.ledger import new_run
from autonomous_agent.nodes.base import FunctionNode, node_result
from autonomous_agent.nodes.design_gate import DESIGN_KEY, design_ready, design_rejected
from autonomous_agent.nodes.dev_pool import DevPool, build_dev_pool
from autonomous_agent.nodes.integration import IntegrationNode
from autonomous_agent.nodes.req_gate import (
    REQUIREMENTS_KEY,
    requirements_blocked,
    requirements_unreadable,
    requirements_validated,
)
from autonomous_agent.nodes.segments import SegmentedAuthor
from autonomous_agent.nodes.task_gate import tasks_ready, tasks_rejected
from autonomous_agent.nodes.terminal import (
    DESIGN_REJECTED,
    HALT_REASON_KEY,
    MALFORMED_PAYLOAD,
    NOTHING_IMPLEMENTED,
    TASKS_REJECTED,
)

#: The nodes a plan-only run has, which is the default shape of a run.
PLAN_ONLY_NODES = {
    "business",
    "req_gate",
    "architect_design",
    "design_gate",
    "developer",
    "task_gate",
    "run_report",
    "escalate",
}

#: The same graph plus the one node an implementing run adds.
IMPLEMENT_NODES = PLAN_ONLY_NODES | {"integration"}

#: The role nodes proper — the ones a model backs. Everything else in the graph is deterministic.
ROLE_NODE_IDS = (*AUTHORING_ROLES, "integration")


def _settings(
    tmp_path: Path,
    *,
    implement_code: bool = False,
    fan_out_developers: bool = False,
    segment_authoring: bool = True,
) -> Settings:
    """Settings with **both** configuration sources pinned, because `implement_code` is the subject.

    `config_path` resolves `autonomous_agent.toml` against the current working directory, so a
    checkout that carries one would decide the shape of the graph these tests build. The same
    reasoning as `test_config.py::test_missing_lorekeeper_python_is_a_config_error`, applied to the
    one setting that changes the node set.

    `fan_out_developers` is pinned in the same dict and for a sharper form of the same reason: it is
    the setting that changes what the `developer` node's *executor* is, and a checked-in
    `autonomous_agent.toml` with it on would silently make every graph here a fan-out graph — which
    several tests below assert is indistinguishable by node set and edge list, so they would still pass.

    `segment_authoring` is pinned for exactly that reason and defaulted to `True`, which is
    `DEFAULT_SEGMENT_AUTHORING`: it is the setting that changes what the
    **`architect_design`** node's executor is, so every graph in this file is by default the segmented
    one an ordinary run builds, and the one test that cares drives both branches explicitly. Defaulting
    it to `False` here would leave the default shape of a run untested by the whole file.
    """
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_IMPLEMENT_CODE": "1" if implement_code else "0",
            "AA_FAN_OUT_DEVELOPERS": "1" if fan_out_developers else "0",
            "AA_SEGMENT_AUTHORING": "1" if segment_authoring else "0",
        }
    )


def _stub(name: str) -> FunctionNode:
    """A role stand-in. `FunctionNode` is a `MultiAgentBase`, which is all `add_node` requires."""
    return FunctionNode(lambda task, state: {"node": name}, name=name)


def _developer_factory() -> Any:
    """A `roles.factory.developer_factory` stand-in, never called by this file.

    A fan-out's children are built at *run* time, from a design that does not exist when the graph
    does, so nothing in a wiring test can invoke this — which is the whole reason `RoleNodes` carries a
    constructor rather than N Agents. Spelled through `config.role_label` anyway, so the one place the
    `developer[S1]` convention is composed is the one place this file reads it from too.
    """
    return lambda story, **_: _stub(role_label("developer", story))


def _roles(
    *, executer: bool, developer: Any | None = None, developer_factory: Any | None = None
) -> RoleNodes:
    return RoleNodes(
        business=_stub("business"),
        architect_design=_stub("architect_design"),
        developer=_stub("developer") if developer is None else developer,
        integration=_stub("executer") if executer else None,
        developer_factory=developer_factory,
    )


def _graph(
    tmp_path: Path, *, implement_code: bool = False, fan_out: bool = False, segment: bool = True
) -> Any:
    settings = _settings(
        tmp_path,
        implement_code=implement_code,
        fan_out_developers=fan_out,
        segment_authoring=segment,
    )
    ledger = new_run(settings, "r1")
    return build_graph(
        _roles(
            executer=implement_code,
            developer_factory=_developer_factory() if fan_out else None,
        ),
        ledger,
        settings,
    )


def _edges(graph: Any) -> list[tuple[str, str]]:
    return [(e.from_node.node_id, e.to_node.node_id) for e in graph.edges]


# --- the shape ---------------------------------------------------------------------------------


@pytest.mark.parametrize("fan_out", [False, True])
@pytest.mark.parametrize("implement_code", [False, True])
def test_the_pipeline_graph_is_acyclic(tmp_path: Path, implement_code: bool, fan_out: bool) -> None:
    """**This is the enforcement mechanism for the "each role runs only once" rule.**

    Not a counter, not a cap, not an instruction in a prompt: with no edge leading backwards, the path
    from the entry point to a terminal node visits each role node at most once, and a second visit is
    unrepresentable. A cycle can close the only path into a role and let a run report `COMPLETED`
    having done no work — and it would do
    so silently, because Strands is perfectly happy to run a cyclic graph.

    Proved by a three-colour depth-first search over `graph.edges` rather than by listing the expected
    edges, so an edge added later is covered without this test being edited. Asserted for all four
    configurations: the implement branch adds a node and two edges, and is exactly where a "and then
    back to the developer to fix the build" edge would be tempting.

    **`fan_out_developers` is the second axis**: the fan-out this setting turns on adds no
    node and no edge — it substitutes the `developer` node's executor at the one `add_node` line — so
    each of the four graphs must be the same acyclic shape, and the walk is the assertion of that rather
    than a comparison against a listed set of names.
    """
    graph = _graph(tmp_path, implement_code=implement_code, fan_out=fan_out)
    successors: dict[str, list[str]] = {node_id: [] for node_id in graph.nodes}
    for source, target in _edges(graph):
        successors[source].append(target)

    visiting: set[str] = set()
    done: set[str] = set()
    stack: list[str] = []

    def walk(node_id: str) -> None:
        if node_id in done:
            return
        assert node_id not in visiting, (
            f"the graph has a cycle: {' -> '.join([*stack, node_id])}. Each role runs exactly "
            f"once *because* no edge leads backwards; a cycle makes that rule unenforceable."
        )
        visiting.add(node_id)
        stack.append(node_id)
        for target in successors[node_id]:
            walk(target)
        stack.pop()
        visiting.discard(node_id)
        done.add(node_id)

    for node_id in graph.nodes:
        walk(node_id)
    assert done == set(graph.nodes), "every node was reached by the acyclicity walk"


def test_a_plan_only_run_has_one_node_per_role_and_no_executer(tmp_path: Path) -> None:
    """The default shape: three role nodes, three gates, two terminals — and no build-and-test.

    The node *set* is asserted exactly rather than by containment, because the failure this catches is
    an extra node as much as a missing one: a graph that carries `architect_review`, `dev_tier`
    or `review_input` is a graph in which a role can run twice.
    """
    graph = _graph(tmp_path)
    assert set(graph.nodes) == PLAN_ONLY_NODES
    assert (
        "integration" not in graph.nodes
    ), "a plan-only run needs no container, so it builds no node"
    for role in AUTHORING_ROLES:
        assert role in graph.nodes, role


def test_an_implementing_run_has_the_same_graph_plus_the_executer(tmp_path: Path) -> None:
    """One node's difference, decided at build time from `settings.implement_code`.

    Build-time rather than by a condition on model output, so the built graph is itself the record of
    what the run was allowed to do: a plan-only run cannot reach the Executer by a mis-parsed payload,
    a retried node or a future edit to a predicate, because the node is not there.
    """
    graph = _graph(tmp_path, implement_code=True)
    assert set(graph.nodes) == IMPLEMENT_NODES
    assert set(graph.nodes) - PLAN_ONLY_NODES == {"integration"}
    # The only path to it, and the only path out of it.
    assert [s for s, t in _edges(graph) if t == "integration"] == ["task_gate"]
    assert [t for s, t in _edges(graph) if s == "integration"] == ["run_report"]


def test_only_the_executer_is_wrapped_in_the_frame_that_reports_its_own_failure(
    tmp_path: Path,
) -> None:
    """The frame's blast radius, asserted as a set rather than trusted to reading.

    `nodes/integration.py` catches every `Exception` out of the role it wraps, which is exactly the right
    thing for one node and exactly the wrong thing for the other three: a Business Agent or an
    architect that failed produced no artifact for anything downstream to work from, and the Developer
    keeps its `HALT.md` because a role that aimed outside its jail has produced nothing correctable.
    One `add_node` line away from covering all four, so the set is pinned here — including the
    plan-only direction, where the wrapper must not exist at all because the node does not.

    The node id is asserted alongside, because the wrapper's own `name` is *not* what decides it —
    `build_graph` passes `"integration"` explicitly — and `tests/integration/test_graph_routing.py` pins
    `execution_order` as a list of literals.

    **The fan-out graph is asserted here too**, because it is the second node whose
    executor is not the role `build_roles` built, and the two substitutions must not be confused for one
    policy. `nodes/dev_pool.DevPool` also absorbs a failure — one *child's* — and still returns
    `COMPLETED`; what it must not do is absorb its own, because a Developer that failed outright has
    produced nothing correctable and an acyclic graph has nobody to hand a correction to. So a fan-out
    graph still has exactly `{"integration"}` inside an `IntegrationNode`, and the `developer` node is not one.

    **`architect_design` is a third node whose executor is not the role `build_roles` built** — it is
    wrapped in `nodes/segments.SegmentedAuthor` whenever `settings.segment_authoring`
    is on, which `_settings` pins on. It absorbs nothing either: a failed segment raises out of it exactly
    as a bare Architect Agent's failure does, so the set asserted below holds over a segmented graph.
    """
    implementing = _graph(tmp_path / "impl", implement_code=True)
    wrapped = {
        node_id
        for node_id, node in implementing.nodes.items()
        if isinstance(node.executor, IntegrationNode)
    }
    assert wrapped == {"integration"}
    assert implementing.nodes["integration"].node_id == "integration"

    plan_only = _graph(tmp_path / "plan", implement_code=False)
    assert not [
        node for node in plan_only.nodes.values() if isinstance(node.executor, IntegrationNode)
    ], "a plan-only run has no Executer node, so this change is invisible to it"

    fan_out = _graph(tmp_path / "fan-out", implement_code=True, fan_out=True)
    assert {
        node_id
        for node_id, node in fan_out.nodes.items()
        if isinstance(node.executor, IntegrationNode)
    } == {
        "integration"
    }, "a DevPool is not an IntegrationNode, so the Developer still halts the run"
    assert isinstance(fan_out.nodes["developer"].executor, DevPool)


def test_every_role_appears_exactly_once_in_both_configurations(tmp_path: Path) -> None:
    """One node per role, and at most one way into each — the topological form of "runs once".

    Counted over the real edge list rather than over `graph.nodes` (a dict, so uniqueness of the id is
    free and proves nothing). What is worth asserting is the *in-degree*: the entry point has no
    incoming edge at all, and each downstream role has exactly one, which together with acyclicity is
    what makes a second invocation unreachable rather than merely unlikely.
    """
    for implement_code in (False, True):
        graph = _graph(tmp_path / f"impl-{implement_code}", implement_code=implement_code)
        present = [role for role in ROLE_NODE_IDS if role in graph.nodes]
        assert present == list(ROLE_NODE_IDS if implement_code else AUTHORING_ROLES)
        incoming = {role: [s for s, t in _edges(graph) if t == role] for role in present}
        assert (
            incoming["business"] == []
        ), "the entry point is entered by the stakeholder, not an edge"
        assert incoming["architect_design"] == ["req_gate"]
        assert incoming["developer"] == ["design_gate"]
        if implement_code:
            assert incoming["integration"] == ["task_gate"]


def test_no_edge_leads_back_into_an_authoring_role(tmp_path: Path) -> None:
    """The specific backward edges, named so that adding one is a failure.

    Acyclicity already forbids them, but it forbids them as a class; this states them one by one,
    because each has a plausible-sounding justification. `architect_review -> dev_tier` is a repair
    round. `story_planner -> dev_tier` and `architect_review -> dev_tier` together are a pair whose
    ordering a `PYTHONHASHSEED` decides. A "send it back to the architect" edge is the one a future
    reader is most likely to add.
    """
    for implement_code in (False, True):
        graph = _graph(tmp_path / f"back-{implement_code}", implement_code=implement_code)
        edges = _edges(graph)
        assert [s for s, t in edges if t == "business"] == []
        assert [s for s, t in edges if t == "architect_design"] == ["req_gate"]
        assert [s for s, t in edges if t == "developer"] == ["design_gate"]
        # Stated positionally as well, so "backwards" is checked against the pipeline's real order
        # rather than against a hand-listed set of node names a later edit could sidestep.
        stage = {
            "business": 0,
            "req_gate": 1,
            "architect_design": 2,
            "design_gate": 3,
            "developer": 4,
            "task_gate": 5,
            "integration": 6,
            "run_report": 7,
            "escalate": 7,
        }
        for source, target in edges:
            assert (
                stage[source] < stage[target]
            ), f"{source} -> {target} runs backwards. Every role runs once because no edge does."


@pytest.mark.parametrize("implement_code", [False, True])
def test_the_derived_shape_is_the_built_graphs_own_edges(
    tmp_path: Path, implement_code: bool
) -> None:
    """The completeness check's expectation is *derived* from the built graph, and this is where that is proved.

    `nodes/terminal.py::graph_shape` is what `cli._drive_or_halt` compares a run's `execution_order`
    against. **The single most dangerous way to get that check wrong is for its
    expectation to be stale**, because a stale expectation halts healthy runs — strictly worse than the
    incomplete route it catches. So the shape is read off the same `Graph` object whose result is being checked rather
    than declared a second time, and this test is the statement of that property: derived predecessors and
    successors reproduce `graph.edges` exactly, in both configurations, computed here from the edge list
    independently of the reader.

    The `sinks` assertion is the one that makes the check safe for a *legitimate* run: `run_report` and
    `escalate` are both terminal, so every legitimate route reaches exactly one and the other is
    legitimately absent — which is why the check compares a route and not a node set. And the sinks are
    computed from the absence of an outgoing edge rather than named, so this pipeline's node names appear
    nowhere in the checking code.
    """
    from autonomous_agent.nodes.terminal import graph_shape

    graph = _graph(tmp_path, implement_code=implement_code)
    edges = _edges(graph)
    shape = graph_shape(graph)

    assert (
        shape.readable
    ), "the real graph is readable; nothing else in this test means anything if not"
    assert shape.nodes == (IMPLEMENT_NODES if implement_code else PLAN_ONLY_NODES)
    assert shape.entry == {
        "business"
    }, "one entry point, and it is the one exempt from the predecessor rule"
    for node_id in graph.nodes:
        assert shape.predecessors[node_id] == {s for s, t in edges if t == node_id}, node_id
        assert shape.successors[node_id] == {t for s, t in edges if s == node_id}, node_id
    assert shape.sinks == {"run_report", "escalate"}, (
        "two terminal nodes, so every legitimate run omits one — the reason the check reads edges and not "
        "the node set"
    )


def test_the_implement_branch_without_an_executer_is_refused_at_build_time(tmp_path: Path) -> None:
    """A dangling `tasks_ready` exit would write `status.md` for code nobody built or tested.

    Refused while the graph does not yet exist, so the message can still name the fix — and refused
    rather than silently dropped, because a run that skipped build-and-test would leave nothing in its
    artifacts saying the stage was missing. `build_roles` builds an Executer whenever
    `implement_code` is set, so the only way to reach this is to assemble `RoleNodes` by hand, which
    is exactly what the benchmark harness does.
    """
    settings = _settings(tmp_path, implement_code=True)
    ledger = new_run(settings, "r1")
    with pytest.raises(ValueError, match="implement_code is true but roles.integration is None"):
        build_graph(_roles(executer=False), ledger, settings)


def test_a_plan_only_graph_routes_accepted_tasks_straight_to_the_run_report(tmp_path: Path) -> None:
    """`tasks.md` *is* the deliverable of a plan-only run, so the accepted exit is the report.

    Both `task_gate` exits are asserted together because the pair is the gate's whole contract: the
    rejected exit is identical in both configurations (added once, ahead of the branch) and only the
    accepted one moves.
    """
    plan_only = _graph(tmp_path / "plan")
    assert sorted(t for s, t in _edges(plan_only) if s == "task_gate") == [
        "escalate",
        "run_report",
    ]
    implementing = _graph(tmp_path / "impl", implement_code=True)
    assert sorted(t for s, t in _edges(implementing) if s == "task_gate") == [
        "escalate",
        "integration",
    ]


def test_every_edge_out_of_a_gate_carries_a_condition(tmp_path: Path) -> None:
    """An unconditioned exit from a gate is a gate that always fires both ways.

    The complement matters as much: the three edges *into* the gates (`business -> req_gate`,
    `architect_design -> design_gate`, `developer -> task_gate`) are deliberately unconditioned, since
    a role's output must always reach the gate that judges it.
    """
    graph = _graph(tmp_path, implement_code=True)
    gates = {"req_gate", "design_gate", "task_gate"}
    for edge in graph.edges:
        if edge.from_node.node_id in gates:
            assert edge.condition is not None, (edge.from_node.node_id, edge.to_node.node_id)
        if edge.to_node.node_id in gates:
            assert edge.condition is None, (edge.from_node.node_id, edge.to_node.node_id)


# --- the per-story fan-out ----------------------------------------------------------------------
#
# `settings.fan_out_developers` runs one Developer Agent per user story, and it lives
# *inside* the `developer` node rather than as per-story nodes:
# `cli.py` builds the graph before any role executes, so the story count does not exist yet, and a fixed
# pool with the unused members skipped would make the route check halt every run with fewer
# stories than the pool has nodes. So the setting must be invisible to the topology — same node ids,
# same edges, still acyclic, `execution_order` still reading `developer` exactly once — and everything
# below is one statement of that with a different failure behind it. The default is off, so this shape is
# reached only by a run that asked for it.


@pytest.mark.parametrize("implement_code", [False, True])
def test_a_fan_out_adds_no_node_to_the_graph(tmp_path: Path, implement_code: bool) -> None:
    """The fan-out's whole claim on this file, and the reason its children can be Agents at all.

    Asserted against the literal node sets **and** against the same graph built with the setting off,
    because the two failures are different: an extra or renamed node id fails the first, and a node the
    fan-out branch forgot to add — the `developer` node itself, were the substitution written as a
    second `add_node` — fails the second.
    """
    fan_out = _graph(tmp_path / "fan-out", implement_code=implement_code, fan_out=True)
    single = _graph(tmp_path / "single", implement_code=implement_code)

    assert set(fan_out.nodes) == (IMPLEMENT_NODES if implement_code else PLAN_ONLY_NODES)
    assert set(fan_out.nodes) == set(single.nodes)
    for role in AUTHORING_ROLES:
        assert fan_out.nodes[role].node_id == role, role


@pytest.mark.parametrize("implement_code", [False, True])
def test_a_fan_out_changes_no_edge_into_or_out_of_the_developer(
    tmp_path: Path, implement_code: bool
) -> None:
    """One incoming edge and one outgoing, unchanged — which is what makes the substitution safe.

    The single incoming edge is the load-bearing one and `graph.py`'s docstring says why: a second edge
    into the Developer, to feed it something `design_gate` does not carry, would put the run's most
    important safety path at the mercy of whether Strands fires a node on *all* or on *any* satisfied
    incoming edge. A fan-out is exactly the kind of change that would be tempted into adding one, since
    every child needs the requirement brief as well as its own story — and it does not: the dispatcher
    slices the payload it already receives.

    The whole edge list is compared as well, so an edge added anywhere else in the fan-out branch fails
    here rather than in whichever test happens to read that part of the graph.
    """
    fan_out = _graph(tmp_path / "fan-out", implement_code=implement_code, fan_out=True)
    single = _graph(tmp_path / "single", implement_code=implement_code)
    edges = _edges(fan_out)

    assert [s for s, t in edges if t == "developer"] == ["design_gate"]
    assert [t for s, t in edges if s == "developer"] == ["task_gate"]
    assert edges == _edges(single), "the fan-out branch adds no edge anywhere else either"


def test_the_developer_node_is_the_dispatcher_only_when_the_setting_asks_for_it(
    tmp_path: Path,
) -> None:
    """Both directions, because "off is structural" has to mean the dispatcher is *absent*.

    With the setting off, the `developer` node's executor **is** the object `build_roles` built — the
    same identity, not merely something equivalent — so an ordinary run has no dispatcher in its graph
    rather than a dispatcher that declined to fan out, and roughly a dozen assertions in
    `tests/unit/test_roles.py` that read `.tools`, `.hooks` and `._retry_strategy` off `roles.developer`
    keep describing the object the graph actually runs.

    With it on, the executor is a `DevPool` and `roles.developer` travels in as its *fallback* rather
    than being discarded: it is already built, and it is what the dispatcher runs if it cannot find a
    design in its own input — "not fanning out" instead of a lost run.

    **There is a third shape, and the branches are ordered**: with the fan-out off and
    `segment_authoring` on — which is what an ordinary run builds — the executor is a `SegmentedAuthor`
    *holding* `roles.developer`, so "off is structural" means both things separately and both are
    asserted below. The `.tools` / `.hooks` assertions elsewhere still describe the object the graph runs,
    because the wrapper holds that exact object and adds none of its own. With the fan-out **on** the
    dispatcher wins whatever segmentation says: the children are segmented inside it (`DevPool._authored`,
    which is why `settings` reaches it), not the node.
    """
    for fan_out in (False, True):
        for segment in (False, True):
            settings = _settings(
                tmp_path / f"pool-{fan_out}-{segment}",
                fan_out_developers=fan_out,
                segment_authoring=segment,
            )
            ledger = new_run(settings, "r1")
            roles = _roles(executer=False, developer_factory=_developer_factory())
            graph = build_graph(roles, ledger, settings)

            executor = graph.nodes["developer"].executor
            if fan_out:
                assert isinstance(executor, DevPool)
                assert executor is not roles.developer
                assert (
                    executor.fallback is roles.developer
                ), "the single Developer is the fallback, not discarded"
                assert executor.build_child is roles.developer_factory
                assert executor.settings is settings, "the children read it, one story at a time"
            elif segment:
                assert isinstance(executor, SegmentedAuthor)
                assert not isinstance(executor, DevPool)
                assert executor.role is roles.developer, "the wrapper holds the built Developer"
                assert executor.name == "developer"
            else:
                assert executor is roles.developer
                assert not isinstance(executor, DevPool)


def test_the_dispatchers_own_name_decides_nothing_about_the_node_id(tmp_path: Path) -> None:
    """`add_node` is passed `"developer"` explicitly, exactly as it is for the Executer's wrapper.

    Worth asserting past the obvious reading, because a `DevPool` is *named* `developer` by default and a
    graph that took the id from its executor would pass that reading unchanged. So a pool renamed to a
    child's own label — the shape a `role_label` produces — is put in by hand, and the node still lands
    under `developer`: the id is `build_graph`'s decision. That id is what `execution_order` reads, what
    `nodes/terminal.py::graph_shape` compares a route against, and what the benchmark counts.
    """
    settings = _settings(tmp_path / "named", fan_out_developers=True)
    ledger = new_run(settings, "r1")
    graph = build_graph(
        _roles(executer=False, developer_factory=_developer_factory()), ledger, settings
    )
    assert graph.nodes["developer"].node_id == "developer"

    renamed = build_dev_pool(_developer_factory(), ledger, None)
    renamed.name = role_label("developer", "S1")
    # Segmentation off for the by-hand half, so the executor read back below is the object put in.
    # With it on, `build_graph` wraps the `developer` node in a `SegmentedAuthor` named `developer`
    # — which is the same claim from the other side and is asserted in
    # `test_segmented_authoring_changes_no_edge_and_no_node_name`.
    off = _settings(tmp_path / "renamed", segment_authoring=False)
    by_hand = build_graph(_roles(executer=False, developer=renamed), new_run(off, "r2"), off)
    assert by_hand.nodes["developer"].node_id == "developer"
    assert by_hand.nodes["developer"].executor.name == "developer[S1]"


def test_fanning_out_without_a_developer_factory_is_refused_at_build_time(tmp_path: Path) -> None:
    """Same shape and same reasoning as the Executer refusal: a setting that looks honoured and is not.

    A run configured to fan out and built with nothing to fan out *with* would quietly run the single
    Developer, and no artifact of the run would say the setting had no effect.
    So it fails before the graph exists, while
    the message can still name both the setting and the missing field. `build_roles` fills
    `developer_factory` unconditionally, so the only way to reach this is to assemble `RoleNodes` by
    hand, which is exactly what the benchmark harness and this file do.
    """
    settings = _settings(tmp_path, fan_out_developers=True)
    ledger = new_run(settings, "r1")
    with pytest.raises(
        ValueError, match="fan_out_developers is true but roles.developer_factory is None"
    ):
        build_graph(_roles(executer=False), ledger, settings)


@pytest.mark.parametrize("fan_out", [False, True])
@pytest.mark.parametrize("implement_code", [False, True])
def test_all_four_configurations_build_and_only_the_executer_changes_the_node_set(
    tmp_path: Path, implement_code: bool, fan_out: bool
) -> None:
    """The cross product, because two independent build-time branches meet at one `add_node` block.

    `implement_code` decides whether a node exists; `fan_out_developers` decides what one node's
    executor is. Neither reads the other, which is exactly the claim worth pinning as a product: the
    difference from the default node set is `{"integration"}` or nothing, and the fan-out contributes to it
    in neither direction.
    """
    graph = _graph(tmp_path, implement_code=implement_code, fan_out=fan_out)

    assert PLAN_ONLY_NODES <= set(graph.nodes)
    assert set(graph.nodes) - PLAN_ONLY_NODES == ({"integration"} if implement_code else set())
    assert isinstance(graph.nodes["developer"].executor, DevPool) is fan_out


# --- segmented authoring ------------------------------------------------------------------------
#
# `settings.segment_authoring` makes the Solutions-Architect author its design as a *sketch*
# call plus one *detail* call per batch of stories, each detail call in a fresh conversation, with the
# `Design` assembled in code — so no single call carries the whole artifact in its context.
# Like the fan-out above, it lives **inside** the role's node: one
# `add_node`, the id passed explicitly, no new edge and no new node name, so the setting is invisible to
# the topology and the invariant this file is about is untouched.
#
# It wraps **two** nodes the same way — the Developer as well, batching its tasks by story —
# so the comparison below is made over both node ids rather than the Architect's alone.
#
# The difference from the fan-out is that this one defaults **on**, which is why `_settings` pins it and
# why the comparison below drives two explicit branches rather than the default against an opt-in.


def _emitting(name: str, payload: Any) -> FunctionNode:
    """A role stand-in that emits a real artifact, so a graph can be driven all the way to `run_report`.

    `_stub` returns `{"node": <name>}`, which every gate correctly refuses: enough for a shape
    assertion, useless for a route one. The payloads handed in here are the fixtures the gate-exit
    section below builds, so the route compared is the route an accepted run takes rather than a
    hand-listed expectation of one.
    """
    return FunctionNode(lambda task, state: payload, name=name)


def _plan() -> dict[str, Any]:
    """A `TaskPlan` `task_gate` accepts: one task, citing the one requirement and the one story.

    Plan-only (`implementation` left unset, nothing ticked), because the route under comparison is the
    plan-only one and an implementing stand-in would need files on disk for
    `nodes.workspace.path_findings` to verify.
    """
    return TaskPlan(
        markdown="# Implementation Plan\n\n- [ ] 1. Add the reach endpoint\n",
        tasks=[
            Task(
                id="T1",
                title="Add the reach endpoint",
                requirement_ids=["R1"],
                story_ids=["S1"],
                steps=["add the route", "add the test"],
            )
        ],
        guidance=_guidance(),
        blast_radius=BlastRadius(summary="purely additive: no existing component is changed"),
    ).model_dump()


async def _route(tmp_path: Path, *, segment: bool) -> list[str]:
    """Drive the real graph with artifact-emitting stand-ins and return its `execution_order` ids."""
    settings = _settings(tmp_path, segment_authoring=segment)
    ledger = new_run(settings, "r1")
    roles = RoleNodes(
        business=_emitting("business", _validated()),
        architect_design=_emitting("architect_design", _design()),
        developer=_emitting("developer", _plan()),
    )
    result = await build_graph(roles, ledger, settings).invoke_async(
        "surface cross-company reach", invocation_state=ledger
    )
    return [node.node_id for node in result.execution_order]


async def test_segmented_authoring_changes_no_edge_and_no_node_name(tmp_path: Path) -> None:
    """The setting's whole claim on this file: same nodes, same edges, same route, both ways.

    Three assertions, because a wiring can break any one of them separately: the *node set* (a new node
    name would make the Architect's work run under two ids), the *edge list* (a new edge into or out of
    the segmented node would change what the Architect is handed and what `design_gate` waits for), and
    the *route actually taken* — the only one of the three that can tell "the same graph" from "the same
    graph, driven differently". The executor assertions are what stop the other two from passing
    vacuously by proving the setting had no effect at all.

    `execution_order` is read off a real driven graph rather than derived, because the claim is about
    what happened, and it must read `architect_design` exactly once in *both* configurations: that is
    the invariant this file exists for, stated against the one setting that puts a second object inside
    an authoring node.
    """
    off_settings = _settings(tmp_path / "off", segment_authoring=False)
    on_settings = _settings(tmp_path / "on", segment_authoring=True)
    off_roles, on_roles = _roles(executer=False), _roles(executer=False)
    off = build_graph(off_roles, new_run(off_settings, "r1"), off_settings)
    on = build_graph(on_roles, new_run(on_settings, "r1"), on_settings)

    assert set(on.nodes) == set(off.nodes)
    assert _edges(on) == _edges(off)
    for node_id in ("architect_design", "developer"):
        assert off.nodes[node_id].executor is getattr(off_roles, node_id)
        assert isinstance(on.nodes[node_id].executor, SegmentedAuthor)
        assert on.nodes[node_id].executor.role is getattr(on_roles, node_id)

    segmented_route = await _route(tmp_path / "route-on", segment=True)
    bare_route = await _route(tmp_path / "route-off", segment=False)

    assert segmented_route == bare_route
    assert segmented_route == [
        "business",
        "req_gate",
        "architect_design",
        "design_gate",
        "developer",
        "task_gate",
        "run_report",
    ]


# --- the gates' exits --------------------------------------------------------------------------


def _state(node_id: str, payload: Any) -> SimpleNamespace:
    """A `GraphState` stand-in holding the exact result shape the Graph stores.

    The Graph wraps a `MultiAgentBase` node's `MultiAgentResult` in an outer `NodeResult`, so a fake
    that held a bare string would exercise an extraction path production never takes — and the
    predicates under test all reach the payload through `req_gate.latest_payload`, which unwraps
    exactly this shape.
    """
    inner = node_result(node_id, payload)
    return SimpleNamespace(results={node_id: NodeResult(result=inner, status=Status.COMPLETED)})


def _guidance() -> GuidanceRecord:
    return GuidanceRecord(
        queries=["requirement templates"],
        fallback_used=True,
        fallback_file="autonomous_agent/guidance/steering/product-requirements-guidelines.md",
        summary="no organisational guidance was indexed; followed the checked-in guidelines",
    )


def _validated() -> dict[str, Any]:
    return RequirementSet(
        status="validated",
        requirements=[
            Requirement(
                id="R1",
                statement="surface cross-company reach",
                input="campaign id",
                logic="join the three reach tables",
                measurable_output="deduplicated reach count",
                acceptance_criteria=["a known campaign returns a non-zero count"],
            )
        ],
        markdown="# Requirements\n\n1. Reach\n",
        guidance=_guidance(),
    ).model_dump()


def _blocked() -> dict[str, Any]:
    return RequirementSet(
        status="blocked", blocked_reason="the prompt asks for two incompatible outputs"
    ).model_dump()


def _design() -> dict[str, Any]:
    return Design(
        markdown="# Design\n\n```\nclient -> service\n```\n",
        stories=[
            UserStory(
                id="S1",
                requirement_ids=["R1"],
                title="Add the reach endpoint",
                description="Expose a read-only endpoint.",
                test_plan=["returns 200 for a known campaign"],
                measurable_done="p95 under 400ms",
            )
        ],
        guidance=_guidance(),
        blast_radius=BlastRadius(summary="purely additive: no existing component is changed"),
    ).model_dump()


#: Every kind of payload `req_gate` can leave behind, including the two it cannot read.
REQ_GATE_PAYLOADS: dict[str, Any] = {
    "validated": _validated(),
    "blocked": _blocked(),
    "the gate's own refusal payload": {
        HALT_REASON_KEY: MALFORMED_PAYLOAD,
        "detail": "req_gate could not read a RequirementSet.",
    },
    "prose instead of an artifact": "The requirements look mostly fine to me.",
    "a RequirementSet-shaped object that does not validate": {
        "status": "validated",
        "requirements": [],
    },
    "an object of the wrong schema entirely": {"status": "ok"},
}

DESIGN_GATE_PAYLOADS: dict[str, Any] = {
    # What the gate returns on the accept path: the buildable design *and* the requirement text the
    # Developer needs in order to read a requirement rather than only cite its id. Listed first
    # because it is the shape production produces; the bare `Design` below is kept beside it so a
    # predicate that only understood the wrapper would still be caught.
    "an accepted design with its requirements": {
        DESIGN_KEY: _design(),
        REQUIREMENTS_KEY: [
            {
                "id": "R1",
                "statement": "surface cross-company reach",
                "acceptance_criteria": ["a known campaign returns a non-zero count"],
            }
        ],
    },
    "an accepted design whose ledger carried no requirement text": {
        DESIGN_KEY: _design(),
        REQUIREMENTS_KEY: [],
    },
    "an accepted design": _design(),
    # The shape production produces: a hand-off note, no JSON.
    "an accepted design handed over as a note": (
        "# Hand-off from design_gate\n\n**Verdict:** 1 story accepted, R1 covered\n\n"
        "## Guidance for you\n\n- Build it.\n\n## Files in the shared workspace\n\n"
        "- `delivery.md` — the delivery contract\n"
    ),
    "the gate's own refusal payload": {
        HALT_REASON_KEY: DESIGN_REJECTED,
        "detail": "no story covers requirement(s): R2",
    },
    "prose instead of an artifact": "The second story looks wrong, I think.",
    "an empty object": {},
}

TASK_GATE_PAYLOADS: dict[str, Any] = {
    "an accepted plan": {
        "tasks": ["T1"],
        "implemented": False,
        "test_command": None,
        "unverified": {},
    },
    "a rejected plan": {
        HALT_REASON_KEY: TASKS_REJECTED,
        "detail": "task T1 cites unknown requirement R9",
    },
    "an implementation where nothing landed": {
        HALT_REASON_KEY: NOTHING_IMPLEMENTED,
        "detail": "not one of the paths it reports checks out",
    },
    "prose instead of an artifact": "I wrote the code, trust me.",
}


@pytest.mark.parametrize("label", list(REQ_GATE_PAYLOADS))
def test_exactly_one_req_gate_exit_is_traversable(label: str) -> None:
    """Three exits, exhaustive and mutually exclusive over every payload the gate can leave.

    Three rather than two because `RequirementSet.status` is a two-value `Literal` *and* a payload the
    gate cannot read is a third answer that has to go somewhere. It goes to `escalate`, and it must go
    there by routing rather than by raising: `should_traverse` has no exception handling in Strands and
    neither do its callers, so an exception from a predicate ends the run at `Status.FAILED` with no
    `escalate`, no `HALT.md` and no explanation — at exactly the moment a human is needed.

    A gap here leaves the Graph with an empty ready set, which it reports as `COMPLETED`: a run that
    stopped after the Business Agent and claimed to have finished. An overlap runs the architect and
    the escalation on one verdict.
    """
    state = _state("req_gate", REQ_GATE_PAYLOADS[label])
    kwargs: dict[str, Any] = {"invocation_state": {}}
    traversable = [
        requirements_validated(state, **kwargs),
        requirements_blocked(state, **kwargs),
        requirements_unreadable(state, **kwargs),
    ]
    assert sum(traversable) == 1, (label, traversable)


@pytest.mark.parametrize("label", list(DESIGN_GATE_PAYLOADS))
def test_exactly_one_design_gate_exit_is_traversable(label: str) -> None:
    """Two exits, spelled as a predicate and its negation, so they cannot drift apart.

    `design_rejected` is literally `not design_ready(...)`, which makes the pair exhaustive and
    mutually exclusive *by construction* rather than by inspection — and makes an unparseable payload
    count as rejected, which is the safe side: the run reaches a human instead of the Developer.
    """
    state = _state("design_gate", DESIGN_GATE_PAYLOADS[label])
    kwargs: dict[str, Any] = {"invocation_state": {}}
    traversable = [design_ready(state, **kwargs), design_rejected(state, **kwargs)]
    assert sum(traversable) == 1, (label, traversable)


@pytest.mark.parametrize("label", list(TASK_GATE_PAYLOADS))
def test_exactly_one_task_gate_exit_is_traversable(label: str) -> None:
    """The last gate in the run, so its two exits are the run's two legal endings.

    Both halts leave by the same edge: `escalate` tells `TASKS_REJECTED` from `NOTHING_IMPLEMENTED`
    by the reason in the payload, so the routing needs one bit while the human still gets the specific
    reason. That is why a third exit is not merely unnecessary but would be a gap waiting to happen.
    """
    state = _state("task_gate", TASK_GATE_PAYLOADS[label])
    kwargs: dict[str, Any] = {"invocation_state": {}}
    traversable = [tasks_ready(state, **kwargs), tasks_rejected(state, **kwargs)]
    assert sum(traversable) == 1, (label, traversable)


def test_a_gate_whose_node_produced_no_result_routes_to_escalate_rather_than_raising() -> None:
    """The backstop, because a predicate that raised would abort the graph with no `HALT.md`.

    Not reachable through Strands today — `Graph._is_node_ready_with_conditions` only evaluates an
    edge whose `from_node` just completed — and asserted anyway, because "unreachable" is a claim about
    today's topology and the cost of being wrong about it is the one outcome this pipeline forbids
    outright: a run that ends in neither `status.md` nor `HALT.md`.

    All three gates, and that is the point of the test rather than thoroughness for its own sake: they
    reach their payload through the same `latest_payload`, which raises `KeyError` for a node with no
    result and `AttributeError` for a state with no `results` at all. A gate that caught only
    `ValueError` would be the one exception nobody checked, and every gate has to make the same
    promise for "a run ends in one of two documents" to hold.
    """
    no_result = SimpleNamespace(results={})
    no_results_attribute = SimpleNamespace()
    kwargs: dict[str, Any] = {"invocation_state": {}}

    for state in (no_result, no_results_attribute):
        assert requirements_unreadable(state, **kwargs) is True
        assert requirements_validated(state, **kwargs) is False
        assert requirements_blocked(state, **kwargs) is False

        assert design_rejected(state, **kwargs) is True
        assert design_ready(state, **kwargs) is False

        assert tasks_rejected(state, **kwargs) is True
        assert tasks_ready(state, **kwargs) is False


# --- the test preflight ------------------------------------------------------------------------------


class _Runner:
    """A `TestPreflight` stand-in: what `build_graph` touches (`contain`) and the gates await."""

    def __init__(self) -> None:
        self.contained_with: list[Any] = []
        self.agent = "built"

    def contain(self, dispatcher: Any) -> None:
        self.contained_with.append(dispatcher)
        self.agent = dispatcher.preflight_agent()

    def start(self) -> bool:
        return True

    async def result(self) -> None:
        return None


def test_a_preflight_wraps_the_developer_and_reaches_the_executer_and_its_absence_changes_nothing(
    tmp_path: Path,
) -> None:
    """`RoleNodes.test_preflight` set: the `developer` node - in every shape - sits behind a
    `PreflightGate` holding it, the Executer frame carries the runner, and the node ids and edges are the
    graph's. Unset: the plain graph, object for object."""
    from autonomous_agent.nodes.integration import IntegrationNode
    from autonomous_agent.nodes.test_preflight import PreflightGate

    for fan_out in (False, True):
        for segment in (False, True):
            settings = _settings(
                tmp_path / f"pf-{fan_out}-{segment}",
                implement_code=True,
                fan_out_developers=fan_out,
                segment_authoring=segment,
            )
            runner = _Runner()
            roles = _roles(executer=True, developer_factory=_developer_factory())
            with_pf = dataclasses.replace(roles, test_preflight=runner)
            graph = build_graph(with_pf, new_run(settings, "pf"), settings)
            plain = build_graph(roles, new_run(settings, "plain"), settings)
            assert set(graph.nodes) == set(plain.nodes)
            assert {(e.from_node.node_id, e.to_node.node_id) for e in graph.edges} == {
                (e.from_node.node_id, e.to_node.node_id) for e in plain.edges
            }
            gate = graph.nodes["developer"].executor
            assert isinstance(gate, PreflightGate) and gate.preflight is runner
            assert gate.name == "developer" and graph.nodes["developer"].node_id == "developer"
            inner, reference = gate.inner, plain.nodes["developer"].executor
            assert type(inner) is type(reference), f"the same shape inside ({fan_out}, {segment})"
            if not fan_out and not segment:
                assert inner is roles.developer
            executer = graph.nodes["integration"].executor
            assert isinstance(executer, IntegrationNode) and executer.preflight is runner
            assert executer.role is roles.integration
            assert plain.nodes["integration"].executor.preflight is None
            assert not isinstance(reference, PreflightGate), "no runner, no gate"
            assert runner.contained_with == [], "not contained: the built agent measures"
    # A plan-only graph has no Executer to reach and wires the gate all the same for the Developer.
    settings = _settings(tmp_path / "plan-only", implement_code=False)
    runner = _Runner()
    roles = dataclasses.replace(_roles(executer=False), test_preflight=runner)
    graph = build_graph(roles, new_run(settings, "po"), settings)
    assert isinstance(graph.nodes["developer"].executor, PreflightGate)
    assert "integration" not in graph.nodes


def test_a_contained_run_hands_the_preflight_the_dispatcher(tmp_path: Path) -> None:
    from tests.unit.test_contained_graph import FakeDispatcher, FakeStandIn
    from tests.unit.test_contained_graph import _settings as contained_settings

    class Dispatcher(FakeDispatcher):
        def preflight_agent(self) -> FakeStandIn:
            return FakeStandIn("executer[test_preflight]")

    dispatcher = Dispatcher()
    settings = contained_settings(tmp_path, contained=True, implement=True)
    runner = _Runner()
    roles = RoleNodes(
        business=_stub("business"),
        architect_design=_stub("architect_design"),
        developer=_stub("developer"),
        integration=_stub("executer"),
        developer_factory=_developer_factory(),
        dispatcher=dispatcher,
        test_preflight=runner,
    )
    build_graph(roles, new_run(settings, "c"), settings)
    assert runner.contained_with == [dispatcher]
    assert isinstance(runner.agent, FakeStandIn), "the dispatcher's stand-in measures"
    # The switch on without a dispatcher: in process, the built agent measures.
    runner = _Runner()
    roles = dataclasses.replace(roles, dispatcher=None, test_preflight=runner)
    build_graph(roles, new_run(settings, "ip"), settings)
    assert runner.contained_with == []
