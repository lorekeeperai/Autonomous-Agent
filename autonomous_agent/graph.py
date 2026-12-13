"""The pipeline graph: one node per role, no cycle.

Business, Solutions-Architect and Developer each run **exactly once**, and that is a property of
this graph's *shape* rather than a limit anything is asked to honour. The path from the entry point
to a terminal node visits each role node at most once because no edge leads backwards, so there is
no counter to read, no predicate to get right, and no way for a model's output to buy a second turn.
That is the whole design: a rule the topology makes unrepresentable cannot be violated by a model,
by a rehydrated `invocation_state`, or by a predicate someone edits next year.

```
business -> req_gate
req_gate -> architect_design      (requirements_validated)
req_gate -> escalate              (requirements_blocked)
req_gate -> escalate              (requirements_unreadable)
architect_design -> design_gate
design_gate -> developer          (design_ready)
design_gate -> escalate           (design_rejected)
developer -> task_gate
task_gate -> escalate             (tasks_rejected)
    if settings.implement_code:  task_gate -> integration (tasks_ready);  integration -> run_report
    else:                        task_gate -> run_report (tasks_ready)
```

**Every gate's exits are exhaustive and mutually exclusive, so a gate can neither stall nor fork.**
`req_gate` has three, because `RequirementSet.status` is a two-value `Literal` *and* a payload the
gate cannot read is a third answer that must go somewhere. `design_gate` and `task_gate` have two
each, spelled as a predicate and its negation (`<x>_ready` / `<x>_rejected`), which makes the pair
exhaustive and mutually exclusive by construction rather than by inspection — an unparseable payload
counts as rejected and reaches a human. A gate with a gap would leave the graph with an empty ready
set and report `COMPLETED`; a gate with an overlap would run two successors on one verdict.

**A role's whole input is its predecessors' payloads, so what a node returns is a routing decision
about information as well as control.** There is deliberately no `req_gate -> developer` edge, even
though the Developer needs the requirements' text and not only their ids: a second incoming edge would
make whether the Developer runs at all depend on whether Strands fires a node on *all* or on *any*
satisfied incoming edge, which is a behaviour risk on the run's most important safety path — a
design-rejected run must reach `escalate` and nothing else. `design_gate` therefore carries the
requirements *in its accept payload*, beside the buildable design, and the graph is unchanged. Any
future "role X also needs Y" is the same question, and the payload is the same answer: the topology
here encodes the customer's invariant and is not the place to move data around.

**No gate body and no edge predicate may raise.** Strands' `should_traverse` has no exception
handling, and neither do its callers, so an exception from a condition aborts the whole graph with
`Status.FAILED` — no `escalate`, no `HALT.md`, no explanation — at exactly the moment a human is
needed. Hence the refusal-payload contract: a deterministic node that cannot do its job returns
`{"halt_reason": <a terminal.py reason>, "detail": "..."}` as its *payload*, the negated predicate
routes it to `escalate`, and `escalate` renders the reason and the detail into `HALT.md`. Parsers in
this module's neighbours (`gate_status`, `design_ready`, `tasks_ready`) answer with a status instead
of raising for the same reason.

**One *role* node may not raise either, and it is exactly one: the integration pass.**
`Graph._execute_node` catches a node's exception only to mark the node FAILED and re-raise to stop the
graph, so a raise there costs the run every artifact after that point: `status.md`, `diff.patch`, the
traceability matrix and the fulfilment annotation. So the integration pass is registered wrapped
in `nodes/integration.IntegrationNode`, which catches `Exception` (never `BaseException` — a cancellation must
keep reaching the CLI) and returns a report saying the stage did not finish. The **graph is unchanged**:
same nodes, same edges, still acyclic, still one pass, because the wrapping happens at `add_node` and
the node id is passed explicitly. The other three roles are untouched — the Developer's failure still
reaches `cli._drive_or_halt` and produces a `HALT.md`, because a role that failed before writing its
artifact has produced nothing correctable and an acyclic graph has nobody to hand a correction to.

**A third node may be wrapped, and it changes no edge either: the Solutions-Architect, when
`settings.segment_authoring` is on.** `nodes/segments.SegmentedAuthor` takes the
`architect_design` node's place and authors the design as a *sketch* call plus one *detail* call per batch
of stories, each detail call in a fresh conversation, assembling the `Design` in code — a single
whole-artifact call outgrows the context window on a large design. **The graph is again unchanged**:
same node ids, same edges, still acyclic,
still one pass, because the substitution happens at `add_node` and the node id is passed explicitly, so
`design_gate` parses the same payload and its three exits are untouched. Unlike the fan-out the default is
**on**, so this is the ordinary shape of a run; a role handed in that is already a graph node (every
deterministic stand-in in the tests) is run as the node it is, which is why the setting is invisible to
every route test. **The Developer is wrapped the same way**, by
`nodes/segments.build_segmented_developer` when the fan-out is off, and by `DevPool` calling the same
engine per child when it is on: a plan sketch, then one detail call per *story's* tasks. `task_gate`, the
delivery account and the blast-radius re-trace are untouched, and on an implementing run the segmentation
covers the plan only — the code phase is the same one Agent, with the same workspace path jail.

**A second node may be wrapped, and it changes no edge: the Developer, when `settings.fan_out_developers`
is on.** `nodes/dev_pool.DevPool` takes the `developer` node's place and runs one Agent per
user story inside it — one concurrent wave of the dependency-free stories, then the rest sequentially —
merging their plans into the single `TaskPlan` `task_gate` already expects. **The graph is again
unchanged**: same nine (or eight) node ids, same edges, still acyclic, still one pass, because the
substitution happens at `add_node` and the node id is passed explicitly. `cli.py` builds the graph
*before* any role runs, so the story count does not exist yet and per-story **nodes** cannot be
created — and a fixed pool of five with the unused ones skipped would make the route check halt every
run with fewer than five stories. `execution_order` therefore still reads `developer` exactly once and
the invariant this module enforces holds: each *node* runs once, while more than one *Agent* may run
inside the `developer` node. The default is off, so this shape is reached only by a run that
asked for it.

**The implement / plan-only branch is decided here, at build time, from `settings.implement_code`**
— never by a condition on model output. The configuration is known before the graph object exists,
so making it a difference in *shape* means a plan-only run has no path to the Executer at all: it
cannot be reached by a mis-parsed payload, a retried node or a future edit to a predicate, and such a
run needs no container and no sandbox. It also makes the built graph a record of what the run was
allowed to do. The default is not to implement (`DEFAULT_IMPLEMENT_CODE = False`): the deliverable of
a default run is the three documents.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from strands.multiagent import GraphBuilder
from strands.multiagent.graph import Graph

from autonomous_agent.budget import budget_for
from autonomous_agent.config import Settings
from autonomous_agent.grounding.consumers import search_caller_for
from autonomous_agent.grounding.prefetch import repositories_caller_for
from autonomous_agent.grounding.run_spaces import resolve_run_spaces
from autonomous_agent.grounding.space_blast_radius import caller_for
from autonomous_agent.handoffs import (
    ARCHITECT_PROMPT_FILE,
    BUSINESS_TO_SA,
    DEVELOPER_PROMPT_FILE,
    SA_TO_DEV,
)
from autonomous_agent.ledger import RunLedger
from autonomous_agent.nodes.contained import build_contained_role, record_in_process
from autonomous_agent.nodes.design_gate import build_design_gate, design_ready, design_rejected
from autonomous_agent.nodes.dev_pool import build_dev_pool
from autonomous_agent.nodes.integration import INTEGRATION_NODE, build_integration
from autonomous_agent.nodes.req_gate import (
    build_req_gate,
    requirements_blocked,
    requirements_unreadable,
    requirements_validated,
)
from autonomous_agent.nodes.segments import (
    build_segmented_architect,
    build_segmented_developer,
)
from autonomous_agent.nodes.stage_retry import retried_role
from autonomous_agent.nodes.task_gate import build_task_gate, tasks_ready, tasks_rejected
from autonomous_agent.nodes.terminal import build_escalate, build_run_report
from autonomous_agent.nodes.test_preflight import PreflightGate
from autonomous_agent.toolchain import toolchain_for


@dataclass
class RoleNodes:
    """The model-backed nodes, one per role, built by `roles.factory.build_roles`.

    `integration` (the Developer's integration pass) is
    `None` on a plan-only run — there is no integration node in the graph, so there is
    nothing to build and no container to require. `build_graph` refuses the inconsistent
    combination (see there) rather than silently dropping the build-and-test stage.

    All four role fields hold the role **as `roles.factory.build_roles` built it**, and `integration` in
    particular stays the bare `Agent`: `build_graph` wraps it in `nodes/integration.IntegrationNode` on the way
    into the graph and nothing here holds the wrapper, so an inspection of `roles.integration` reads the
    role's own prompt, tools, sandbox and hooks. A fresh wrapper per `build_graph` call also satisfies
    the SDK's duplicate-node-instance check.

    **`developer` stays exactly one `Agent` even on a fan-out run**, and `developer_factory` is the
    fifth field rather than a replacement for the fourth: `roles.developer` remains the object whose
    `.tools`, `.hooks`, `.system_prompt`, `.model.config` and `._retry_strategy` describe the
    Developer. A fan-out's children do not exist yet when this is built — the
    story count is not known until a design has been written — so what a fan-out needs is a
    *constructor*, and that is what this carries.
    """

    business: Any
    architect_design: Any
    developer: Any
    integration: Any | None = None
    #: `story id -> Agent`, from `roles.factory.developer_factory`. Read only when
    #: `settings.fan_out_developers` is on, and `None` on a `RoleNodes` a test built by hand —
    #: `build_graph` refuses that combination rather than fanning out to nothing.
    developer_factory: Any | None = None
    #: The `dispatcher.ContainerDispatcher` `build_roles` attached when `settings.contained_roles` is on
    #: and a ledger exists; `None` on a `RoleNodes` a test built by hand and on the
    #: ledger-less dry run. `build_graph` substitutes the role nodes only when it is set, and records
    #: `container`/`in_process` once when the switch is on and it is not - the visible fallback.
    dispatcher: Any | None = None
    #: `roles.factory.build_roles`'s `architect_segment_factory(number)`:
    #: one Architect per in-flight detail segment for the segmented
    #: `architect_design` node. `None` when the roles were built by a stand-in — the node then runs
    #: every detail call on the primary.
    architect_segment_factory: Any | None = None
    #: The test preflight's runner (`nodes/test_preflight.TestPreflight`) on an implementing run with
    #: `settings.test_preflight` on, else `None`. Its
    #: `.agent` is the Executer instance `executer[test_preflight]` - the built Agent, or the
    #: dispatcher's contained stand-in. A driver starts it before `drive`; the `developer` node's gate
    #: and the Executer's frame await it.
    test_preflight: Any | None = None
    #: The Lorekeeper tools `build_roles` was handed: the design gate borrows the
    #: advertised `search_code`'s MCP client for the consumers-by-name lookup. `[]` on a stand-in or a
    #: dry run - the gate then records the lookup as `skipped`.
    lorekeeper_tools: list[Any] = field(default_factory=list)


def build_graph(roles: RoleNodes, ledger: RunLedger, settings: Settings) -> Graph:
    """Wire the acyclic pipeline. `settings.implement_code` decides the shape of the tail."""
    # Bound to a local typed `Any` so the node-adding branch below is not passing an `Any | None` to
    # `add_node`: the guard here is the only thing that establishes it is not None, and mypy cannot
    # see that `settings.implement_code` is the same condition in both places.
    integration: Any = roles.integration
    if settings.implement_code and integration is None:
        # Building the implement branch without an Executer node would leave `task_gate`'s
        # `tasks_ready` exit dangling: the run would write `status.md` for a plan whose code was
        # never built or tested, and nothing in the artifacts would say the stage was skipped.
        # Fail before the graph exists, while the message can still name the fix.
        raise ValueError(
            "settings.implement_code is true but roles.integration is None: the graph would have an "
            "implement branch with no integration node and would silently skip build-and-test. Pass a "
            "RoleNodes with an integration pass (roles.factory.build_roles builds one when implement_code "
            "is set), or run plan-only with AA_IMPLEMENT_CODE=0."
        )

    # Bound for the same reason `executer` is: the guard below is the only thing that establishes it
    # is not None, and mypy cannot see that `settings.fan_out_developers` is the same condition twice.
    developer_factory: Any = roles.developer_factory
    if settings.fan_out_developers and developer_factory is None:
        # Same shape and same reasoning as the Executer refusal above: a run configured to fan out and
        # built without a constructor to fan out *with* would silently run the single Developer, and
        # nothing in the artifacts would say the setting had no effect. So it fails before the graph
        # exists, while the message can still name the fix.
        raise ValueError(
            "settings.fan_out_developers is true but roles.developer_factory is None: the graph "
            "would run the single Developer and report nothing about the setting having been "
            "ignored. Pass a RoleNodes with a developer_factory (roles.factory.build_roles always "
            "builds one), or run the single Developer with AA_FAN_OUT_DEVELOPERS=0."
        )

    builder = GraphBuilder()
    # Contained roles: the same `add_node` lines,
    # the same node ids, the same edges - only the executor differs, exactly as `SegmentedAuthor` and
    # `DevPool` are substituted below. Off, or on without a dispatcher, is the in-process build byte for
    # byte; the second case is recorded once so a run whose settings said "contained" and whose roles
    # were not can be read as such from its trace.
    dispatcher = roles.dispatcher if settings.contained_roles else None
    contained = dispatcher is not None
    if settings.contained_roles and not contained:
        record_in_process(ledger)
    # The test preflight: on a contained run its
    # runner measures in the Executer's image - the dispatcher's stand-in takes the built Agent's place
    # here, at the same moment every other role node is substituted. `None` (plan-only, the switch off,
    # a stand-in `RoleNodes`) wires nothing. The runner is started by the driver before `drive`, or
    # lazily by the gate.
    preflight = getattr(roles, "test_preflight", None)
    if preflight is not None and contained:
        preflight.contain(dispatcher)

    def stand_in(role: str) -> Any:
        """The dispatcher's `ContainedAgent` for one role node; only called when `contained`."""
        assert dispatcher is not None  # `contained` is exactly this test
        return dispatcher.role_agent(role)

    if contained:
        builder.add_node(build_contained_role(stand_in("business"), "business", ledger), "business")
    else:
        # A role's Agent runs behind the stage retry; a stand-in stays the node.
        builder.add_node(retried_role(roles.business, "business", ledger), "business")
    # The pre-fetch borrows the roles' Lorekeeper clients: the blast-radius
    # caller and the repositories listing; a `RoleNodes` without tools gives none and the gate says so.
    lorekeeper_tools = getattr(roles, "lorekeeper_tools", None) or []
    # The run's space ids: resolved here, once, before the first role runs - the
    # record every role's input names and a researcher's `search_code` defaults to. No corpus or no
    # listing records "no list" and changes nothing.
    resolve_run_spaces(
        ledger,
        repositories_caller_for(lorekeeper_tools),
        estate_source=settings.estate_source,
        estate_names_file=settings.estate_names_file,
    )
    builder.add_node(
        build_req_gate(
            ledger,
            blast_caller=caller_for(lorekeeper_tools),
            repositories=repositories_caller_for(lorekeeper_tools),
            prefetch_max=settings.blast_radius_prefetch_max,
            business_digests=settings.research_business_digests,
        ),
        "req_gate",
    )
    if contained:
        # The Architect segments *inside* its container (`agent_main.author`), so the host holds no
        # `SegmentedAuthor` around it; the hand-off document is written here (`record_node_input`).
        builder.add_node(
            build_contained_role(
                stand_in("architect_design"),
                "architect_design",
                ledger,
                filename=BUSINESS_TO_SA,
                prompt_file=ARCHITECT_PROMPT_FILE,
            ),
            "architect_design",
        )
    elif settings.segment_authoring:
        # The **one** `add_node` for this node in either shape, and the same argument as the Developer's
        # below: the node id is passed explicitly, so the single incoming edge from `req_gate` and the
        # single outgoing edge to `design_gate` are the same graph whichever branch is taken, and
        # `execution_order` still reads `architect_design` exactly once. What changes is the number of
        # model calls *inside* the node — a sketch call plus one detail call per batch of stories, each in
        # a fresh conversation, assembled in code — which is why the setting can live here at all: the
        # story count does not exist when the graph is built, so per-batch **nodes** are unrepresentable
        # for the same reason per-story ones are. See `nodes/segments.py`.
        builder.add_node(
            build_segmented_architect(
                roles.architect_design,
                ledger,
                settings,
                factory=getattr(roles, "architect_segment_factory", None),
            ),
            "architect_design",
        )
    else:
        builder.add_node(
            retried_role(roles.architect_design, "architect_design", ledger), "architect_design"
        )
    # The consumers-by-name lookup borrows the Architect's `search_code` client
    # and the configured cap; a `RoleNodes` without tools gives the gate no caller, and it says so.
    builder.add_node(
        build_design_gate(
            ledger,
            search_caller=search_caller_for(lorekeeper_tools),
            #: The store's listing, for the space ids the lookups name.
            repositories=repositories_caller_for(lorekeeper_tools),
            emits_lookup_max=settings.emits_lookup_max,
            emits_lookup_design_max=settings.emits_lookup_design_max,
            #: The configured shape thresholds reach the gate.
            settings=settings,
            #: The pre-fetch's caller, for a truncated seed the design writes.
            blast_caller=caller_for(lorekeeper_tools),
        ),
        "design_gate",
    )
    if settings.fan_out_developers:
        # The **one** `add_node` for this node in either shape, so the node id, the single incoming
        # edge from `design_gate` and the single outgoing edge to `task_gate` are the same graph
        # whichever branch is taken — `execution_order` still reads `developer` exactly once, which is
        # what keeps the benchmark's `developer_invocations == 1` tripwire meaning what its comment
        # says. The wrapper's own `name` decides nothing; the id is passed explicitly, as it is for the
        # Executer. See `nodes/dev_pool.py` for what happens inside.
        # `roles.developer` travels in as the fallback rather than being discarded: it is already built,
        # and it is what the dispatcher runs if it cannot find a design in its own input — "not fanning
        # out" instead of a lost run. See `DevPool._without_a_design`.
        # `settings` travels in for one decision inside the dispatcher: with `segment_authoring` also
        # on, each child authors its one story's tasks in segments (`DevPool._authored`). The two
        # settings compose rather than exclude, and a per-story child segments only when its one story
        # has more tasks than a batch holds.
        # Contained: the dispatcher's `build_child` launches one container per attempt; the
        # scheduler, the cap, the retries and every backlog move stay in `DevPool` on the host.
        developer_node: Any = build_dev_pool(
            dispatcher.build_child if dispatcher is not None else developer_factory,
            ledger,
            roles.developer,
            settings,
        )
    elif contained:
        developer_node = build_contained_role(
            stand_in("developer"),
            "developer",
            ledger,
            filename=SA_TO_DEV,
            prompt_file=DEVELOPER_PROMPT_FILE,
        )
    elif settings.segment_authoring:
        # The Architect's branch above, one role over and for the same reason: a whole plan in one
        # response outgrows the context window. Same node id, same
        # edges, same `execution_order`; what changes is the number of model calls inside the node.
        developer_node = build_segmented_developer(roles.developer, ledger, settings)
    else:
        developer_node = roles.developer
    # The **one** `add_node` for the developer, whichever shape the branches above chose - and, on a
    # run with a test preflight, behind `PreflightGate`: the baseline awaited and
    # appended to the task once, then the node runs as it would have. Same node id, same edges.
    builder.add_node(
        (
            PreflightGate(developer_node, preflight, "developer")
            if preflight is not None
            else developer_node
        ),
        "developer",
    )
    builder.add_node(build_task_gate(ledger, settings), "task_gate")
    builder.add_node(build_run_report(ledger), "run_report")
    builder.add_node(build_escalate(ledger), "escalate")
    if settings.implement_code:
        # Wrapped, and this is the only node that is. `build_integration` reads exactly like its
        # deterministic neighbours above because it does the same kind of job: it keeps a failure this
        # pipeline can survive from becoming one it cannot. The node id is passed explicitly, so the
        # wrapper's own `name` decides nothing and `execution_order` still reads `executer` — and
        # `roles.integration` stays the `Agent` `build_roles` built. See `nodes/integration.py` for
        # why this frame and no other.
        # Contained: the frame is unchanged and wraps the stand-in, whose launch runs
        # the Executer inside `aa-executer` with `/workspace` mounted and a local shell.
        builder.add_node(
            build_integration(
                dispatcher.integration_agent() if dispatcher is not None else integration,
                ledger,
                preflight,
                toolchain=toolchain_for(settings.toolchain),
            ),
            INTEGRATION_NODE,
        )

    builder.add_edge("business", "req_gate")
    # Three exits, exhaustive and mutually exclusive: `RequirementSet.status` is a two-value Literal
    # and `UNREADABLE` is the third answer `gate_status` gives instead of raising. A payload the gate
    # cannot read must reach a human, not abort the graph.
    builder.add_edge("req_gate", "architect_design", condition=requirements_validated)
    builder.add_edge("req_gate", "escalate", condition=requirements_blocked)
    builder.add_edge("req_gate", "escalate", condition=requirements_unreadable)

    builder.add_edge("architect_design", "design_gate")
    # Two exits, a predicate and its negation, so the pair cannot leave a payload unrouted: a design
    # that fails traceability, or that the gate cannot parse at all, is `design_rejected`. This one
    # edge carries the design *and* the requirement text (see the module docstring): the Developer has
    # a single incoming edge on purpose, and adding a second from `req_gate` to feed it the
    # requirements would put this gate's refusal path at the mercy of Strands' all-vs-any edge
    # semantics.
    builder.add_edge("design_gate", "developer", condition=design_ready)
    builder.add_edge("design_gate", "escalate", condition=design_rejected)

    builder.add_edge("developer", "task_gate")
    # Same two-exit shape. The rejected edge is added once, ahead of the branch, because it is the one
    # exit that is identical whatever `implement_code` says; only the ready exit's target differs.
    builder.add_edge("task_gate", "escalate", condition=tasks_rejected)
    if settings.implement_code:
        # The only path to the Executer, and it exists only in a graph built for implementation.
        builder.add_edge("task_gate", INTEGRATION_NODE, condition=tasks_ready)
        builder.add_edge(INTEGRATION_NODE, "run_report")
    else:
        # Plan-only: the accepted `tasks.md` *is* the deliverable, so the ready exit goes straight to
        # the run report. There is no Executer node to reach by any path.
        builder.add_edge("task_gate", "run_report", condition=tasks_ready)

    # No `set_hook_providers`: every deterministic node writes its own trace event.
    builder.set_entry_point("business")
    builder.set_execution_timeout(settings.execution_timeout_seconds)
    graph = builder.build()
    #: The run's budget holds the graph, so an extension moves the
    #: `execution_timeout` Strands reads between node batches.
    budget_for(ledger, settings).bind(graph)
    return graph
