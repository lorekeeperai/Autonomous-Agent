"""How each role is constructed: prompt + guidance + model tier + scoped tools + guardrail.

**Each role is built once and runs once.** There is no `architect_review` Agent, and
`ROLE_OUTPUT_MODELS` maps each role to its artifact.

Two properties of `roles/factory.py` are structural rather than instructional, and both are the
reason most of this file exists:

- **A plan-only Developer has no write tool at all.** Not "is told not to write": `file_editor` is
  absent from its `tools` *and* absent from its `Guardrail` allowlist, so there is nothing to call and
  a call arriving by any other route is refused by name before it runs. That is the only form of the
  guarantee that survives a model deciding to be helpful, and
  `test_a_plan_only_developer_has_no_write_tool_at_all` is the test of it.
- **An authoring role cannot be built without its authoring guidance.** The composition happens in
  exactly one place (`_authoring_prompt`), and the tests below assert the *steering file's own text* is
  in each role's system prompt — which is what proves the composition happened rather than that a
  heading was pasted in.
"""

from __future__ import annotations

import dataclasses
import os
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from strands import Agent
from strands.hooks import BeforeInvocationEvent, BeforeModelCallEvent, BeforeToolCallEvent
from strands.models import BedrockModel
from strands.multiagent.base import MultiAgentBase

from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_SEGMENT_MAX_TOKENS,
    DEFAULT_SKETCH_MAX_TOKENS,
    INTEGRATION_LABEL,
    ROLE_EFFORT_DEFAULTS,
    ROLE_MODEL_DEFAULTS,
    ROLE_TIERS,
    Settings,
    role_label,
    thinking_read_timeout_floor,
)
from autonomous_agent.contracts import Design, IntegrationReport, RequirementSet, TaskPlan
from autonomous_agent.grounding.guidance import ROLE_GUIDANCE, guidance_section, steering_text
from autonomous_agent.grounding.lorekeeper import (
    AUTHORITY_TOOLS,
    DEVELOPER_TOOLS,
    IMPLEMENTER_TOOLS,
    LOREKEEPER_READ_TOOLS,
)
from autonomous_agent.grounding.research import RESEARCH_TOOL
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation
from autonomous_agent.handoffs import BUSINESS_TO_SA, SA_TO_DEV, NodeInputRecorder
from autonomous_agent.history import RoleHistoryRepair
from autonomous_agent.ledger import new_run, read_trace, shared_dir
from autonomous_agent.retry_budget import retry_budget_record
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import (
    INTEGRATION_OUTPUT_MODEL,
    ROLE_OUTPUT_MODELS,
    ROLE_WITHHELD_TOOLS,
    SANDBOX_TOOLS,
    WRITE_TOOL,
    build_developer,
    build_roles,
    developer_allowed_tools,
    developer_factory,
    fill_shape_limits,
    load_prompt,
)
from autonomous_agent.roles.retry import TransientModelRetry
from autonomous_agent.roles.sandbox import SANDBOX_WORKING_DIR, SandboxRequired
from autonomous_agent.shared_workspace import SHARED_TOOLS
from autonomous_agent.verbosity import FIELD_BUDGETS
from tests.unit.test_model_retry import B3_READ_TIMEOUT

#: The prompt files that exist. There is no `architect_review.md`, and the
#: Executer's prompt is one inline sentence in `roles/factory.py` rather than a file.
PROMPT_FILES = (
    "business",
    "architect_design",
    "developer",
    "architect_research",
    "business_research",
    # The two research sections and the slot templates of the integration pass and the test
    # preflight (one per toolchain).
    "architect_research_section",
    "business_research_section",
    "developer_integration",
    "developer_test_preflight",
    "developer_test_preflight_node",
)
# ^ `architect_research` is the researcher's
# system prompt — a helper the Architect's `dispatch_research` tool builds, not a fifth role — and it
# is scanned by the read-only-rule test below exactly like the three role files. `business_research`
# is the same kind of file for the Business
# Agent's researchers: one `research_factory`, two prompt files, still four roles.

#: The three roles whose system prompt is composed from a file plus `guidance_section`.
AUTHORING = ("business", "architect_design", "developer")


@pytest.fixture(scope="module", autouse=True)
def _no_credential_lookup(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """No role built in this file resolves the box's AWS credentials.

    A `BedrockModel` creates its client on construction, botocore resolves credentials
    for it, and on a box whose AWS configuration names a `credential_process` that is one
    subprocess per model. No test here calls a model, so none needs a
    credential: the configuration and credentials files are pointed at paths that do not exist,
    the credential variables are removed and the instance metadata lookup is off, the way
    `tests/harness/conftest.py` isolates the harness suite. Module-scoped and
    autouse, so it is in place before the module-scoped builds below; the client is still built,
    with the region it would have had.
    """
    absent = tmp_path_factory.mktemp("aws-absent")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AWS_CONFIG_FILE", str(absent / "config"))
        patch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(absent / "credentials"))
        for key in list(os.environ):
            if key in _CREDENTIAL_VARIABLES or key.startswith("AWS_CONTAINER_CREDENTIALS_"):
                patch.delenv(key, raising=False)
        patch.setenv("AWS_EC2_METADATA_DISABLED", "true")
        yield


_CREDENTIAL_VARIABLES = (
    "AWS_PROFILE",
    "AWS_DEFAULT_PROFILE",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_SECURITY_TOKEN",
)


def _settings(tmp_path: Path, **extra: str) -> Settings:
    """Settings with both configuration sources pinned, so `implement_code` is decided by the test.

    `config_path` resolves `autonomous_agent.toml` against the working directory and this checkout
    carries one, so an unpinned `AA_CONFIG` would let a developer's own configuration decide whether
    these roles are built with a write tool.

    `AA_FAN_OUT_DEVELOPERS` is pinned **off** here (the product's
    default is on): this file is about the roles' wiring — prompts, tools, hooks, guardrails — which
    the setting does not change, and the two module fixtures are read by one test as "the setting-off
    half". The one test about the setting
    passes `"1"` through `extra`, which wins.
    """
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_FAN_OUT_DEVELOPERS": "0",
            # The 32,000 role ceiling the timeout figures here are computed at;
            # the role default is 80,000 (`DEFAULT_MAX_TOKENS_BY_ROLE`).
            "AA_MAX_TOKENS": "32000",
            **extra,
        }
    )


def _run(tmp_path: Path, *, implement_code: bool = False, run_id: str = "r1") -> Any:
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="1" if implement_code else "0")
    return settings, new_run(settings, run_id)


class Built(NamedTuple):
    """One `build_roles` result plus the settings and ledger it was built against."""

    settings: Settings
    ledger: dict[str, Any]
    roles: Any


def _build(tmp_path: Path, *, implement_code: bool) -> Built:
    settings, ledger = _run(tmp_path, implement_code=implement_code)
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False)
    return Built(settings, ledger, roles)


# Module-scoped: `build_roles` constructs one `BedrockModel` per
# role and each one costs a boto3 client setup. Every test that shares one of these two only *reads* the
# wiring - the prompts, the tool registries, the hook providers, the guardrails - so one construction
# per shape is the same assertion at a fraction of the cost. A test that needs different arguments
# (a Lorekeeper tool list, an injected tool, `require_sandbox=True`, no ledger) still builds its own,
# because the arguments are what it is about.
#
# A test that compares a seam's build with the shipped build reads
# `implementing` (and, where prompts are compared byte for byte, builds the seam's side against
# its settings and ledger - `build_roles` reads a ledger and writes nothing to it). No test writes
# to a shared build: a test that calls a tool, registers a hook or runs an agent builds its own.
#
# `tmp_path_factory` rather than `tmp_path`: a module-scoped fixture cannot take a function-scoped
# one, and `AA_ARTIFACTS_DIR` is passed explicitly, so this does not depend on `conftest`'s
# function-scoped redirection of the artifacts default.


@pytest.fixture(scope="module")
def plan_only(tmp_path_factory: pytest.TempPathFactory) -> Built:
    """The default shape of a run: three roles, no Executer, no write tool."""
    return _build(tmp_path_factory.mktemp("plan-only"), implement_code=False)


@pytest.fixture(scope="module")
def implementing(tmp_path_factory: pytest.TempPathFactory) -> Built:
    """The opt-in shape: four roles, a write tool, and a sandbox waived for the test."""
    return _build(tmp_path_factory.mktemp("implementing"), implement_code=True)


def test_every_authoring_role_is_an_agent_not_already_a_graph_node(plan_only: Built) -> None:
    """The canary under `SegmentedAuthor`'s delegation arm.

    `nodes.segments.SegmentedAuthor` segments an authoring role's output into a sketch call plus one
    detail call per batch — *unless* the object it wraps is already a `MultiAgentBase`, in which case it
    runs it as the node it is and records `phase == "delegated"`. That arm exists for the deterministic
    `FunctionNode` stand-ins the routing tests drive the graph with, and it is keyed on the wrapped
    object's type rather than on a flag.

    So the fact that makes segmentation happen at all in a real run is that `build_roles` builds
    `strands.Agent` objects, which are not `MultiAgentBase`. Wrap the
    Architect in any node-shaped helper — a retry node, a recorder, a second pool — and every paid run
    would silently stop segmenting, halting nothing and failing no test, with only one `segment` trace
    line per run saying `delegated`. This is the test that reads it.
    """
    for role in ("business", "architect_design", "developer"):
        built = getattr(plan_only.roles, role)
        assert isinstance(built, Agent), role
        assert not isinstance(built, MultiAgentBase), (
            f"{role} is now a graph node, so SegmentedAuthor would delegate instead of segmenting "
            f"and AA_SEGMENT_AUTHORING would be a no-op in every run"
        )


def _hook_providers(agent: Agent, event: type, kind: type) -> list[Any]:
    """Recover the hook providers of one kind that a role was built with.

    The SDK keeps hook providers only as bound callbacks in a private registry, so a provider is
    reached through its callback's `__self__`. Private because the SDK keeps it private; the
    alternative is asserting nothing at all about wiring the guarantees depend on.
    """
    entries = agent.hooks._registered_callbacks.get(event, [])  # type: ignore[attr-defined]
    return [
        provider
        for entry in entries
        if isinstance(provider := getattr(entry.callback, "__self__", None), kind)
    ]


def _guardrail_of(agent: Agent) -> Guardrail:
    guards = _hook_providers(agent, BeforeToolCallEvent, Guardrail)
    assert len(guards) == 1, guards
    return guards[0]


# --- the prompts -------------------------------------------------------------------------------


def test_no_prompt_reimposes_the_read_only_rule() -> None:
    """No prompt states the read-only / append-only rule, and this is the guard against it coming back.

    The roles are asked to change existing code, so a prompt that forbade it would have the
    pipeline refuse the work it is given. Reintroducing the sentence fails here.

    The scan covers every prompt file. The list is asserted against the directory as well, so a
    prompt file arriving unscanned is a failure rather than a silent gap.
    """
    on_disk = sorted(p.stem for p in factory._PROMPT_DIR.glob("*.md"))
    assert on_disk == sorted(PROMPT_FILES), "every prompt file must be scanned by this test"
    assert "architect_review" not in on_disk, "the review gate is gone, and so is its prompt"

    for name in PROMPT_FILES:
        text = load_prompt(name)
        assert text.strip()
        lowered = text.lower()
        assert "read-only" not in lowered, f"{name}: the read-only restriction is deliberately gone"
        assert "never modify what exists" not in lowered
        assert "only append" not in lowered


def test_an_unknown_prompt_is_an_error() -> None:
    """Including `architect_review`, which is the name a stale caller would still ask for."""
    with pytest.raises(FileNotFoundError):
        load_prompt("nope")
    with pytest.raises(FileNotFoundError, match="architect_review"):
        load_prompt("architect_review")


def test_the_developer_prompt_defers_the_implement_question_to_the_run_section() -> None:
    """`developer.md` must not name a default, or it can drift out of agreement with the config.

    Whether the Developer implements is a property of *this run*, appended after the guidance by
    `_developer_run_section`. The prompt file therefore states the task-list rules that hold either way
    and points at the run section, which is the one part of the prompt that is not the same every time.
    """
    text = load_prompt("developer")
    assert "run section below" in text
    # Collapsed, because the file is hard-wrapped and the sentence spans two lines.
    assert "do not assume either answer" in " ".join(text.split())
    # The rules that hold in both shapes are in the file, not the run section.
    assert "Every task references the specific requirement(s) it discharges." in text


def test_the_developer_is_told_the_requirements_arrive_with_the_design(
    implementing: Built, plan_only: Built
) -> None:
    """The Developer receives the requirement statements, and must be told what they are for.

    The prompt has to say the requirements are there, that they are the authority on *what* while
    the design is the authority on *how*, and that a disagreement between them is resolved in the
    requirement's favour and **stated** rather than absorbed.

    Asserted on both shapes because it belongs in `developer.md` rather than the run section: it is
    true of a plan-only run as much as an implementing one.

    The requirement text arrives as pages under `shared/requirements/` named by a hand-off note, not
    inside the payload, so the prompt says to read the requirement pages (`requirements/R<n>.md`,
    statement and numbered acceptance criteria) with `shared_read` before planning.
    """
    for built in (implementing, plan_only):
        prompt = built.roles.developer.system_prompt or ""
        assert "requirements/R<n>.md" in prompt and "acceptance criteria" in prompt
        assert "Before planning, read with `shared_read`" in prompt
        assert "authority on *what*" in prompt
        assert "authority on *how*" in prompt
        assert "the requirement wins" in prompt
        # And the mismatch is a thing it reports, not a thing it quietly settles.
        assert "rather than resolving it silently" in prompt


def test_the_developer_must_cite_criteria_that_exist_in_the_examples_format(
    implementing: Built,
) -> None:
    """The citation, in the shipped example's exact form, at criterion granularity.

    The form is not cosmetic: `guidance/specs/tasks.md` writes a nested `_Requirements: 1.1, 1.4, 5.2,
    5.5_` bullet, `contracts.resolve_requirement_id` accepts exactly that granularity, and the whole
    traceability chain is joined on it. A citation
    that resolves to nothing is refused by `task_gate`, so the prompt must ask for criteria that
    are actually there.

    One authored view: `requirement_ids` on the structured task; `task_gate`
    renders the ids onto the task's checklist line (`nodes/render.py`), and the example's nested
    `_Requirements:` bullet is pointed at as the ids to cite, not a line to write. The example's
    form is pinned because the prompt must tell the model how to read the example it is shown.
    """
    prompt = implementing.roles.developer.system_prompt or ""
    assert "_Requirements: 1.1, 1.4, 5.2, 5.5_" in prompt
    assert "not a line to write" in prompt
    assert "`requirement_ids`" in prompt
    assert "acceptance-criterion granularity" in prompt
    # The worked reading of the citation, so the model cannot take `1.4` for a fourteenth requirement.
    assert "requirement 1, criterion 4" in prompt
    assert "cite ones that **exist**" in prompt
    assert "resolves to no requirement" in prompt


# --- output models -----------------------------------------------------------------------------


def test_the_four_roles_map_to_the_four_artifacts() -> None:
    """One structured artifact per role, and the mapping is what each Agent is actually built with.

    `Implementation` is deliberately *not* here: it is a field of `TaskPlan` rather than a role's
    output, because the Developer's deliverable is `tasks.md` and the code is an attachment to it.
    """
    assert ROLE_OUTPUT_MODELS == {
        "business": RequirementSet,
        "architect_design": Design,
        "developer": TaskPlan,
    }
    assert set(ROLE_OUTPUT_MODELS) == set(ROLE_TIERS), "a role with no artifact emits nothing"
    # The integration pass is not a role - it is the Developer run once more over
    # the whole tree - so its output tool is named beside the map, not in it.
    assert INTEGRATION_OUTPUT_MODEL is IntegrationReport


# --- the write tool: the plan-only guarantee ----------------------------------------------------


def test_a_plan_only_developer_has_no_write_tool_at_all(tmp_path: Path) -> None:
    """**The most important property of this module: a plan-only run cannot write a file.**

    Both halves, because either alone is a promise rather than a guarantee. `file_editor` is absent
    from the Agent's tool registry, so there is nothing for the model to call; and its name is absent
    from the `Guardrail` allowlist, so a call arriving by any other route — an injected tool with the
    same name, a future SDK that auto-registers something, a rehydrated session — is refused by name
    before it runs.

    Asserted against the default configuration, since `implement_code` is off by default: this is the
    ordinary shape of a run, not an edge case.
    """
    settings, ledger = _run(tmp_path)
    assert settings.implement_code is False

    developer = build_developer(
        settings=settings,
        model=BedrockModel(model_id="i", region_name="us-east-1"),
        lorekeeper_tools=[],
        workspace=Path(ledger["workspace"]),
    )

    assert WRITE_TOOL.tool_name not in developer.tool_registry.registry
    assert developer.tool_registry.registry == {}, "a plan-only Developer reads, and nothing else"

    allowed = developer_allowed_tools({"search_code", "get_component"}, implement_code=False)
    assert WRITE_TOOL.tool_name not in allowed
    assert allowed == {"search_code", "get_component"}
    with pytest.raises(GuardrailViolation, match="not permitted for role developer"):
        Guardrail(role="developer", allowed_tools=allowed, workspace=None).check_tool_name(
            WRITE_TOOL.tool_name
        )
    # And the Guardrail the role was actually built with agrees, which is what makes it a wiring test
    # rather than a test of `developer_allowed_tools` in isolation.
    assert WRITE_TOOL.tool_name not in _guardrail_of(developer).allowed_tools


def test_an_implementing_developer_has_the_write_tool_in_both_places(tmp_path: Path) -> None:
    """The other configuration, and the same two places — a tool in one and not the other is useless.

    `file_editor`'s path argument is spelled `path`, which the `Guardrail` inspects, so
    admitting it by name does not admit it unguarded — see the jail test below.
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    assert settings.implement_code is True

    developer = build_developer(
        settings=settings,
        model=BedrockModel(model_id="i", region_name="us-east-1"),
        lorekeeper_tools=[],
        workspace=Path(ledger["workspace"]),
    )

    assert WRITE_TOOL.tool_name in developer.tool_registry.registry
    assert WRITE_TOOL.tool_name in _guardrail_of(developer).allowed_tools
    assert WRITE_TOOL.tool_name in developer_allowed_tools({"search_code"}, implement_code=True)


def test_the_path_jail_sees_the_write_tools_arguments(tmp_path: Path) -> None:
    """An allowlisted name whose path arguments the jail cannot read would be worse than no allowlist.

    Asserted against `file_editor`'s real argument shape — its path parameter is spelled `path`, one of
    the Guardrail's inspected keys — including that `file_text` is *not* treated as a path, or every
    generated file whose contents mention a URL would be refused.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    guard = Guardrail(
        role="developer",
        allowed_tools=developer_allowed_tools(set(), implement_code=True),
        workspace=workspace,
    )
    assert "path" in WRITE_TOOL.tool_spec["inputSchema"]["json"]["properties"]

    guard.check_paths(
        {
            "command": "create",
            "path": str(workspace / "src" / "new.py"),
            "file_text": "URL = '/etc/passwd'\n",
        }
    )
    for outside in ("/etc/passwd", str(workspace / ".." / "escape.py")):
        with pytest.raises(GuardrailViolation, match="outside the run workspace"):
            guard.check_paths({"command": "create", "path": outside, "file_text": "x"})


def test_the_implement_code_argument_is_keyword_only_and_required() -> None:
    """No caller can reach the permissive shape by forgetting an argument.

    Positional, this would be the third parameter after two iterables of names, and a caller that
    passed `extra_tool_names` in the wrong slot would silently get a truthy `implement_code`. The
    guarantee is that a plan-only Developer has no write tool; a default here would make that
    guarantee depend on every call site remembering it.
    """
    with pytest.raises(TypeError):
        developer_allowed_tools({"search_code"})  # type: ignore[call-arg]


# --- build_roles: what a run of each shape actually gets ----------------------------------------


def test_a_plan_only_run_builds_no_integration_pass_and_needs_no_container(tmp_path: Path) -> None:
    """A default run needs no Docker container at all.

    `RoleNodes.integration` is `None`, which `graph.py` reads as "do not wire an executer node" — so there
    is no build-and-test stage to demand one. Asserted with `require_sandbox=True`, the production
    default, and with `AA_SANDBOX_CONTAINER` unset: constructing the roles must not raise
    `SandboxRequired` for a role the run would never invoke.
    """
    settings, ledger = _run(tmp_path)
    assert settings.sandbox_container is None

    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=True)

    assert roles.integration is None
    assert roles.business is not None
    assert roles.architect_design is not None
    assert roles.developer is not None


def test_an_implementing_run_builds_an_integration_pass_and_does_require_a_container(
    tmp_path: Path, implementing: Built
) -> None:
    """The Executer is the one role that can execute commands, so the container is not optional.

    `build_sandbox(..., required=True)` raises rather than degrading, because an Executer with no
    sandbox would run the model's commands on the host — and `require_sandbox=False` exists only for
    trusted local development, which is what the second half of this test exercises.
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    # The requirement is the *in-process* Executer's. With
    # `contained_roles` on (the default) the shell runs inside `aa-executer`, so the host
    # sandbox is not required and `build_roles` attaches a dispatcher instead - asserted separately in
    # `tests/unit/test_contained_graph.py`. Pinned off here.
    settings = dataclasses.replace(settings, contained_roles=False)
    with pytest.raises(SandboxRequired, match="AA_SANDBOX_CONTAINER"):
        build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=True)

    # And waived, the role is built: `require_sandbox=False` is the trusted-local-development path.
    assert implementing.settings.implement_code is True
    assert implementing.roles.integration is not None
    assert implementing.roles.integration.name == INTEGRATION_LABEL


def test_every_role_uses_its_configured_model_tier(implementing: Built) -> None:
    roles = implementing.roles
    assert "a" in str(roles.business.model.config)
    assert "a" in str(roles.architect_design.model.config)
    assert "i" in str(roles.developer.model.config)
    assert "i" in str(roles.integration.model.config)


def _built_read_timeout(model: Any) -> int:
    """The `read_timeout` that actually reached botocore, read off the built client.

    Not `RoleModel.read_timeout` and not `BedrockModel.config`: `boto_client_config` is consumed by the
    constructor, so the only place the figure can be observed after the fact is the client's own config.
    `update_config` cannot reach this field, which `nodes/segments._size_for_one_batch` records, so
    the figure is set in `roles/factory.py`.
    """
    return int(model.client.meta.config.read_timeout)


def test_a_segmented_role_is_built_with_the_timeout_its_largest_call_implies(
    plan_only: Built, implementing: Built, tmp_path: Path
) -> None:
    """At the point of construction: the other half of `Settings.segment_model`.

    `Settings.built_model` is asserted on its own in `tests/unit/test_config.py`; this is the assertion
    that the figure *reaches the provider*, for the four constructions that differ:

    - the Architect on any run — its largest call is the sketch, which runs under
      the sketch ceiling (`DEFAULT_SKETCH_MAX_TOKENS`, clamped by the role's own), so 654 s;
    - a plan-only Developer — its only artifact is the plan, whose sketch is the same shape, so 654 s;
    - an implementing Developer — the code phase is **not** segmented and keeps the role's own 32,000
      -token ceiling, so it keeps 654 s. A lower figure would be `read_timeout` below
      `max_tokens / 60 tok/s`, a pair that times itself out;
    - a fan-out child, which is built by `developer_factory` from the same `Settings` and therefore
      reads the same rule under the same `implement_code` — a child that writes code keeps 654 s.

    It costs **no fourth role set**: the two module-scoped fixtures already hold two of the four cases,
    the children are one `BedrockModel` each, and the `segment_authoring`-off check goes through
    `factory._model` for one model rather than four. Everything asserted here is a read of a built
    client except those three constructions.
    """
    segment_floor = thinking_read_timeout_floor(DEFAULT_SEGMENT_MAX_TOKENS)
    # The *effective* sketch ceiling: the role's own 32,000 default clamps `DEFAULT_SKETCH_MAX_TOKENS`
    # (80,000), whose own floor reads 1,454 s.
    sketch_floor = thinking_read_timeout_floor(
        plan_only.settings.sketch_response_tokens("architect_design")
    )
    own_floor = thinking_read_timeout_floor(DEFAULT_MAX_TOKENS)
    # The segment floor reads 1,187 s at the 64,000 constant.
    assert (segment_floor, sketch_floor, own_floor) == (1187, 654, 654)
    assert thinking_read_timeout_floor(DEFAULT_SKETCH_MAX_TOKENS) == 1454
    assert plan_only.settings.segment_authoring and implementing.settings.segment_authoring

    # At the default 32,000 ceiling the sketch ceiling equals the role's own, so the Architect is built
    # with its own read timeout (the 900 s code default), at or above the sketch floor; the lowering to
    # 654 s shows where the role is configured above 32,000.
    for built in (plan_only, implementing):
        architect_timeout = _built_read_timeout(built.roles.architect_design.model)
        assert architect_timeout == built.settings.model_for("architect_design").read_timeout
        assert architect_timeout >= sketch_floor
    assert _built_read_timeout(plan_only.roles.developer.model) == sketch_floor
    assert _built_read_timeout(implementing.roles.developer.model) == own_floor
    # A fan-out child follows its family's rule, because it is the same role on the same run.
    assert _built_read_timeout(plan_only.roles.developer_factory("S1").model) == sketch_floor
    assert _built_read_timeout(implementing.roles.developer_factory("S1").model) == own_floor
    # The two roles that never segment are untouched on either run.
    assert _built_read_timeout(plan_only.roles.business.model) == own_floor
    assert _built_read_timeout(implementing.roles.integration.model) == own_floor

    # And with the setting off, no figure follows segmentation: 900 s for the
    # Architect (`DEFAULT_READ_TIMEOUT_BY_ROLE`), the role's own floor for the Developer.
    off = _settings(tmp_path, AA_IMPLEMENT_CODE="0", AA_SEGMENT_AUTHORING="0")
    assert _built_read_timeout(factory._model(off, "architect_design")) == 900
    assert _built_read_timeout(factory._model(off, "developer")) == own_floor


def test_missing_model_ids_fail_loudly(tmp_path: Path) -> None:
    """With nothing configured and no session model, role construction says how to fix it.

    Deliberately not raised while *resolving* settings: holding configuration must not require a model,
    since most callers want `runs_dir` or `mode` and never invoke anything. The guidance is carried on
    the unresolved role and surfaces here.

    With nothing configured every role resolves `ROLE_MODEL_DEFAULTS`, so the
    unresolved role is built by hand - the carried reason is what surfaces.
    """
    from dataclasses import replace

    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        }
    )
    assert {role: m.id for role, m in settings.models.items()} == ROLE_MODEL_DEFAULTS
    unresolved = replace(
        settings.models["business"], id="", unset_reason="no model for role 'business'. Set ..."
    )
    settings = replace(settings, models={**settings.models, "business": unresolved})
    with pytest.raises(ValueError, match="no model for role 'business'"):
        build_roles(settings, lorekeeper_tools=[], require_sandbox=False)


def test_roles_must_be_built_against_a_run(tmp_path: Path) -> None:
    """A ledger-less `build_roles` is the dry-run path, and it must stay recognisably degraded.

    Every agent has `workspace=None` and no handoff recorder at all. Asserted so the degraded
    shape is a decision rather than something a caller can reach by accident on a real run.
    """
    settings = _settings(tmp_path)
    roles = build_roles(settings, lorekeeper_tools=[], require_sandbox=False)
    assert _hook_providers(roles.developer, BeforeInvocationEvent, NodeInputRecorder) == []
    assert _guardrail_of(roles.developer).workspace is None


# --- the container the Executer builds in --------------------------------------------------------
#
# A container with the run workspace mounted has to be created and removed, and the only scope that
# spans the whole graph is the run's — so `cli.py` owns it and hands it in. What is asserted here is
# the wiring: the injected sandbox is the one the Executer builds in, nothing is created behind the
# caller's back, and the two ways of asking for no container at all still mean it.


def _refuse_to_build_a_container(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("build_roles created a container of its own")


def _docker_sandbox(name: str = "aa-run-container") -> Any:
    """A real `DockerSandbox` bound to a container that does not exist.

    Construction talks to nothing — it is a `docker exec` wrapper, so a daemon is only needed when a
    command runs — and `Agent` type-checks its `sandbox` argument against `strands.sandbox.Sandbox`,
    so a `SimpleNamespace` stand-in would be rejected before any of this could be asserted.
    """
    from strands.sandbox.docker import DockerSandbox

    return DockerSandbox(name, working_dir=SANDBOX_WORKING_DIR)


def test_the_injected_container_is_the_one_the_integration_pass_builds_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run creates the container, so `build_roles` must use the one it is handed — and only that.

    Built with `require_sandbox=True` and `AA_SANDBOX_CONTAINER` unset, which is the production shape:
    an injected sandbox is the answer to "is there a container", so demanding one again would refuse a
    run that had just created it. `build_sandbox` is replaced with a raise rather than counted, because
    a second sandbox here would be a second container — attached to whatever `AA_SANDBOX_CONTAINER`
    happened to name, outliving the run, and not the one holding this run's workspace.
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    assert settings.sandbox_container is None
    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    injected = _docker_sandbox()

    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, sandbox=injected)

    executer = roles.integration
    assert executer is not None
    # The agent holds the run's sandbox under the build lock, so the injected
    # object is the wrapper's `inner`; `tests/unit/test_build_lock.py` pins the wrapper.
    assert executer.sandbox.inner is injected
    assert SANDBOX_TOOLS <= set(executer.tool_registry.registry), (
        "the sandbox's own tools are what the Executer builds with, and they are auto-registered "
        "from the object passed here"
    )


def test_a_plan_only_run_creates_no_container_even_when_one_is_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ "Off is structural" has to mean no container, not an unused one.

    `AA_SANDBOX_CONTAINER` is set here on purpose: the sibling test asserts that an *unset* container
    does not raise, which a `build_roles` that quietly skipped the sandbox for a different reason would
    also satisfy. This asserts the stronger thing — with a container configured and creation wired to
    raise, a plan-only run still touches neither, because there is no Executer to build.
    """
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="0", AA_SANDBOX_CONTAINER="agent-workspace")
    ledger = new_run(settings, "plan-only-no-container")
    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)

    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=True)

    assert roles.integration is None
    assert roles.developer is not None


def test_a_waived_sandbox_leaves_the_integration_pass_unable_to_run_a_command(
    implementing: Built,
) -> None:
    """`require_sandbox=False` — the benchmark's `--no-sandbox` — must keep meaning exactly this.

    The Executer is built, and it has no way to execute anything: no container, and therefore none of
    the tools a sandbox vends. That is the documented deviation the A/B harness discloses, so it has to
    stay reachable and stay this shape; the run's own container lifecycle is skipped, not faked.
    """
    from strands.sandbox.docker import DockerSandbox

    executer = implementing.roles.integration
    assert executer is not None
    assert not isinstance(executer.sandbox, DockerSandbox)
    assert not SANDBOX_TOOLS & set(
        executer.tool_registry.registry
    ), "with no sandbox there is nothing to build with, which is the whole deviation"


# --- the authoring guidance in each role's prompt -----------------------------------------------


@pytest.mark.parametrize("role", list(AUTHORING))
def test_each_authoring_role_carries_its_own_guidance_section(
    implementing: Built, role: str
) -> None:
    """The steering file's **own text** is in the built role's system prompt.

    That is what proves the composition happened. A heading, a filename or the word "guidance" would
    all be present in a prompt that referenced the file and inlined nothing — and a role with no
    filesystem cannot follow a reference, so the difference between the two is the whole feature.

    Asserted on the constructed Agent rather than on `_authoring_prompt`, because the failure this
    catches is a role built from `load_prompt(role)` alone: the composition is in one place precisely so
    it cannot be bypassed, and this is the test that the one place is the one being used.
    """
    roles = implementing.roles
    agent = {"business": roles.business, "architect_design": roles.architect_design}.get(
        role, roles.developer
    )

    prompt = agent.system_prompt or ""
    # Rendered: the Architect file's `{{shape_*}}` placeholders are filled.
    assert (
        fill_shape_limits(load_prompt(role)) in prompt
    ), f"{role}: the role file is missing from its prompt"
    # The fallback reproduced is the file's sections that hold whatever the run
    # builds with (`fallback_guidelines`), not the file in full - inlined, never referenced.
    inlined = factory.fallback_guidelines(role, factory.MAVEN).strip()
    assert steering_text(role).strip().splitlines()[0] in inlined
    assert inlined in prompt, f"{role}: the fallback guidelines are not inlined"
    assert ROLE_GUIDANCE[role].steering_file in prompt, f"{role}: the fallback path to echo back"
    assert ROLE_GUIDANCE[role].artifact in prompt


def test_no_role_carries_another_role_s_steering_file(implementing: Built) -> None:
    """All three steering files live in one directory with similar names, so a mix-up is cheap.

    It would also be invisible: the role would produce a plausible document under the wrong house
    standard, and the only signal would be a `guidance_findings` entry — which reports rather than
    halts, by design.
    """
    roles = implementing.roles
    agents = {
        "business": roles.business,
        "architect_design": roles.architect_design,
        "developer": roles.developer,
    }
    for role, agent in agents.items():
        prompt = agent.system_prompt or ""
        for other in AUTHORING:
            if other == role:
                continue
            assert ROLE_GUIDANCE[other].steering_file not in prompt, (role, other)


def test_the_integration_brief_is_not_an_authoring_prompt(implementing: Built) -> None:
    """It authors no document, so it gets no guidance section and no prompt file.

    Worth pinning because `ROLE_TIERS` has four roles and `AUTHORING_ROLES` has three: a future edit
    that composed guidance for every role in `ROLE_TIERS` would ask `guidance_for("executer")` and
    raise a `KeyError` at construction time.
    """
    prompt = implementing.roles.integration.system_prompt or ""
    assert "Authoring guidance" not in prompt
    assert "build and test the generated MVP inside the sandbox" in prompt
    assert "never claim a test passed that you did not see pass" in prompt


def test_the_integration_pass_is_told_to_report_whether_the_workspace_was_there(
    implementing: Built,
) -> None:
    """`IntegrationReport.workspace_present` is only worth having if something asks for it.

    The field is one of the facts `nodes/terminal.py` reads into the build line — `unknown (nothing
    to build, or a failed build)` is the state this field's `None` produces. If nothing told the
    Executer to set the field, *every* report would degrade to that one line: a three-state field
    that could only ever produce one state.

    Three things have to be in the prompt, and they are asserted separately because they fail
    separately:

    - the field is named, so the model knows what to fill in;
    - `build_ok=False` with `workspace_present=False` is **not** a build failure — the whole point of
      the field is to tell "the generated code is broken" from
      "the Executer never saw the generated code";
    - and `None` stays reachable as *I could not tell*, rather than being a state the model guesses
      its way out of. If the instruction only offered true and false, the honest silence the schema
      documents would be unreachable.
    """
    prompt = implementing.roles.integration.system_prompt or ""
    assert "workspace_present" in prompt
    assert "not a build failure" in prompt
    # The three-state instruction: the model must be told it may decline to say.
    assert "null" in prompt


def test_the_integration_pass_is_told_to_report_whether_the_code_compiled(
    implementing: Built,
) -> None:
    """A field nothing asks for is a field that only ever says `None`.

    `IntegrationReport.compiled` comes with its instruction.

    Four things, asserted separately because they fail separately:

    - `build_ok`'s meaning is stated: whether pre-existing test failures make it false, so the
      field has one reading;
    - the field is named, so the model knows what to fill in;
    - a build command exiting non-zero *only* because tests failed
      still compiled. Without it a model that reports the exit status honestly still leaves a reader
      with `failed`, which is documented as meaning the generated code is broken;
    - and `null` stays reachable as *I could not tell*. A three-state field whose middle state the
      model is never told it may choose is a two-state field with extra rendering.

    A prompt is not an enforcement: nothing inspects the container to check any of these three fields,
    which is why `nodes/terminal.py` reads `compiled` by identity and renders `unstated` for anything
    else rather than guessing.
    """
    prompt = implementing.roles.integration.system_prompt or ""
    assert "`build_ok` is the build command's exit status" in prompt
    assert "compiled" in prompt
    assert "exited non-zero only over failing tests still compiled" in prompt
    assert "null if you cannot tell" in prompt


def test_the_integration_pass_is_told_where_its_work_has_to_land_to_be_recorded(
    implementing: Built,
) -> None:
    """The durability sentence, pinned.

    The sandbox tools are exempt from the path check, so nothing
    refuses a write outside the mount and this sentence is the only thing telling the role which
    directory is worth writing to. `nodes/diff.py`, `diff.patch`, `status.md` and
    `nodes/workspace.py`'s verification all render the *host* workspace, so work elsewhere in the
    container is work no artifact of the run records. The test below caps the prompt's length, so
    a shortening edit is tempted to cut something; this test defends the sentence.

    The negative assertion is the catch, not decoration. The wording
    ``Only /workspace outlives this run: the container is removed when the run ends`` is true on the
    image path, where `sandbox_session` creates the container and removes it, and false twice over on
    the preserved attach path (`AA_SANDBOX_CONTAINER`), where the operator owns the container and
    **nothing is mounted at all**, so writing to `/workspace` reaches no host directory and no
    artifact. Asserting that clause is absent is what stops a plausible-sounding rewrite
    introducing a claim that is false on half the deployments.
    """
    prompt = implementing.roles.integration.system_prompt or ""
    assert SANDBOX_WORKING_DIR in prompt, "the role has to be told which directory the mount is"
    assert "a file leaves this container only if it lands in this run's mounted workspace" in prompt
    # Conditional on the mount really being there, and tied to the field the prompt already asks for,
    # because that is the observation which distinguishes the two container paths.
    assert "mounted workspace" in prompt
    assert "the container is removed when the run ends" not in prompt, (
        "false on the attach path: the product removes nothing there and mounts nothing, so this "
        "clause sent the role to a directory where writing bought it nothing (F4)"
    )


def test_the_integration_brief_stays_short(implementing: Built) -> None:
    """Its size is load-bearing, which is why every instruction in it is terse.

    The integration brief is not composed with a steering file and an example document, so it is
    far shorter than the prompts the authoring roles carry. For this role the whole cacheable
    prefix is `toolConfig` + `system` (each role runs once with a different prompt, so there is no
    shared prefix with another role to fall back on), and a long addition changes the role's
    character *and* moves what carries the cache.

    So the word cap is a budget, not a style rule. It is deliberately loose — it fails on a
    steering file pasted in or a second paragraph of policy, not on a reworded sentence. Each
    sentence the brief carries removes the motive for one mistake (the repair rule, the
    never-rewind rule, the foreground rule, the scoped run, the per-repository start, the notes
    location, the wait for a background command). **A prompt is not an enforcement**: nothing
    inspects the container to check `build_ok`, `compiled` or `workspace_present`;
    `nodes/terminal.py` is what has to stay honest when they are unstated. Cutting to make room is
    fine; cutting the durability sentence is not, which is why the test above pins it.
    """
    prompt = implementing.roles.integration.system_prompt or ""
    assert len(prompt.split()) < 640, (
        "the integration brief is deliberately the short one; see CLAUDE.md on why its size is "
        "load-bearing for prompt caching"
    )


# --- the Developer's run section ----------------------------------------------------------------


def test_a_plan_only_developer_is_told_it_has_no_write_tool(plan_only: Built) -> None:
    """The prompt agrees with the object graph, which is not redundancy but a cost saving.

    The guarantee is structural — no tool, no allowlist entry — but a model that does not know it will
    plan around writing a file, attempt it, be refused, and spend a turn recovering. Saying so up front
    is cheaper than letting the jail teach it. The prompt also has to forbid the two artefacts of a
    plan-only run that the schema rejects: a ticked checkbox, and an attached implementation.
    """
    ledger = plan_only.ledger
    prompt = plan_only.roles.developer.system_prompt or ""
    assert "# This run: **plan only**" in prompt
    assert "You have **no write tool.**" in prompt
    # The tick is `done` on the
    # structured task and the checklist in `tasks.md` is rendered from it (`nodes/render.py`), so the
    # run section does not speak of a checkbox in the markdown.
    assert "Leave **every** task unticked" in prompt
    assert "`done` false on every structured task" in prompt
    assert "Attach **no** `implementation`" in prompt
    # And it must not name a workspace it cannot write to.
    assert ledger["workspace"] not in prompt


def test_an_implementing_developer_is_told_which_workspace_to_write_in(implementing: Built) -> None:
    """The one path it may write to, named absolutely — it is what the model's relative paths mean.

    The workspace itself is spelled out in full even though writes are workspace-relative
    (see the next test): it is the anchor, so a Developer that cannot see it cannot tell a jailed run
    from an unjailed one, and `file_editor` would refuse a relative path outright without the
    Guardrail rewriting it.

    The run section also names two reporting mistakes, so they are prevented on the
    first attempt rather than corrected — there is no review gate to correct them
    with: a pytest node id (`test_duration_converter.py::test_45_seconds`) reported in
    `tests_added` where a file path belongs, and an edit reported as an addition.
    """
    ledger = implementing.ledger
    prompt = implementing.roles.developer.system_prompt or ""
    assert "# This run: **plan and implement**" in prompt
    assert str(Path(ledger["workspace"]).resolve()) in prompt
    assert "plan only" not in prompt
    # The first mistake: a pytest node id where a file path belongs.
    assert "node id" in prompt
    assert "::" in prompt
    # And the other one: an edit reported as an addition, checked against git in the opposite direction.
    assert "only for files that did not exist before you started" in prompt


def test_an_implementing_developer_is_told_to_write_workspace_relative_paths(
    implementing: Built,
) -> None:
    """The prompt must not ask for a prefix reproduced from memory.

    `guardrails/hooks.py::_anchor` resolves a relative `path` against the run workspace and
    rewrites it to absolute before `file_editor` sees it, so relative is a form the Developer can
    actually use. It is only worth having if the prompt asks for it — a long absolute prefix
    reproduced from memory can carry one hallucinated word, which the Guardrail refuses, and each
    role runs exactly once.

    Writes and every path in the `Implementation` artifact are both workspace-relative, and this
    test pins the alignment as well as the wording, so a revert to
    absolute-only writes fails here rather than on a paid run.
    """
    prompt = implementing.roles.developer.system_prompt or ""
    assert "**workspace-relative**" in prompt
    # The instruction, not merely the adjective: an example of the short form, and the reason.
    assert "`src/app.py`" in prompt
    assert "a mistyped prefix cannot end the run" in prompt
    # Absolute is accepted by the Guardrail too, so the prompt must not
    # imply a relative path is the only legal form either.
    assert "An absolute path under the workspace is still accepted" in prompt
    # The wording that asks for the prefix on every write is the regression.
    assert "with absolute paths under that directory" not in prompt
    # The containment warning is the one thing this must not soften.
    assert "is refused before it runs" in prompt
    # Both halves of the prompt name one convention. Asserted as a count, because dropping the
    # `Implementation` half while keeping the write half would leave a split.
    assert prompt.count("**workspace-relative**") == 2


def test_an_implementing_developer_ticks_against_the_criteria_it_cited(
    implementing: Built,
) -> None:
    """A ticked box is a claim about the requirement, so it is settled against the criteria.

    The criteria arrive with the task's own citations naming them, so the tick has a checkable
    referent, and the design alone is explicitly not enough for one.

    The plan-only branch is untouched by this: it may not tick anything at all, which
    `test_a_plan_only_developer_is_told_it_has_no_write_tool` pins.
    """
    prompt = implementing.roles.developer.system_prompt or ""
    assert "Mark each task done **as you complete it**" in prompt
    assert "satisfies the acceptance criteria that task cites" in prompt
    assert "not on the strength of the design alone" in prompt


#: The Delivery paragraph of the handover spec (§5), sentence by sentence, so that a reworded
#: sentence fails on the sentence rather than on the whole block. The prompt carries it verbatim,
#: as one paragraph — the assertions below check both the parts and the join.
DELIVERY_PARAGRAPH = (
    (
        "**Delivery.** Your input's `delivery.order` lists every story of the design in build "
        "order, and this run's scope is every one of them."
    ),
    "Build them in that order; stop only at a story boundary.",
    (
        "For every story you do not finish — none of its tasks done, or some — add an entry to "
        "`unfinished` with the story id and the reason (`budget`, `blocked: <what>`, "
        "`design: <contradiction>`, or your own words)."
    ),
    (
        "The plan is refused when a story with an undone task has no entry, and when an entry "
        "names a story whose tasks are all done; whether an unfinished story counts as *partial* "
        "or *not built* is computed from your `done` flags, not from the entry."
    ),
    (
        "Record every departure from the design — a route, signature, shared type or order built "
        "differently from what `design.md` states — in `deviations` (where the design says it, what "
        "you built, why)."
    ),
    (
        "In `design_said`, name the story and the test-plan item or note section you departed from "
        "(`S-5 test_plan[3]`, `notes/pause-bank-architecture.md §7`); do not quote it."
    ),
    (
        "Deviations are reported and rendered, never judged; an empty list is a claim that you "
        "built the design as written."
    ),
)


def test_an_implementing_developer_is_handed_the_delivery_contract(implementing: Built) -> None:
    """The run's scope is every story, said in the prompt.

    A Developer that builds some of the stories and declares the rest "planned, not started" in
    the plan's own prose leaves that fact in no artifact, so no report can carry it.
    The handover spec's §5 paragraph is the contract: build `delivery.order` in order,
    stop only at a story boundary, account for every unfinished story in `unfinished`, record every
    departure in `deviations`. It is pinned sentence by sentence and as one block, because the
    validator (`TaskPlan`) and `task_gate` refuse exactly what the sentences describe: a paraphrase
    here would tell the model a different rule from the one its plan is checked against.
    """
    prompt = implementing.roles.developer.system_prompt or ""
    for sentence in DELIVERY_PARAGRAPH:
        assert sentence in prompt, sentence
    # One paragraph, verbatim — the sentences are not scattered across bullets.
    assert " ".join(DELIVERY_PARAGRAPH) in prompt
    # The phrases the task names, spelled out so a failure reads without the tuple above.
    for phrase in (
        "delivery.order",
        "stop only at a story boundary",
        "`unfinished`",
        "`deviations`",
        "never judged",
    ):
        assert phrase in prompt, phrase
    # The plan-only sentence belongs to the other section and to no other run.
    assert "`unfinished` must be empty" not in prompt


def test_a_plan_only_developer_is_told_unfinished_is_empty_by_configuration(
    plan_only: Built,
) -> None:
    """A plan-only run builds nothing, so there is no unfinished work — and the schema says so too.

    `TaskPlan` refuses an `unfinished` entry on a plan whose `implemented` is false, so the prompt
    has to say what the validator will do, in the section that already says every checkbox stays
    unticked for the same reason. `deviations` is the one list a planner may fill: a contradiction
    found while planning is a departure from the design as written. The Delivery paragraph — build
    order, story boundaries, reasons — is about building, so it stays out of this section: a
    plan-only Developer told to "stop only at a story boundary" would be told to do something it
    cannot.
    """
    prompt = plan_only.roles.developer.system_prompt or ""
    assert "`unfinished` must be empty" in prompt
    assert "nothing is built by configuration" in prompt
    assert "`deviations` may record contradictions found while planning" in prompt
    # And none of the implementing contract.
    assert "**Delivery.**" not in prompt
    assert "delivery.order" not in prompt
    assert "stop only at a story boundary" not in prompt
    assert "never judged" not in prompt


#: The sentence every authoring role's output section carries, phrase by
#: phrase: `markdown` is the document's Overview and nothing else, the gate renders the rest of the
#: document from the structured fields, the fields are not repeated in prose, and the Overview has a
#: target size. Pinned as phrases rather than one block because the three files word the surrounding
#: sentence for their own artifact and their own gate.
OVERVIEW_PHRASES = (
    "**Overview only**",
    "the gate renders",
    "Do not repeat",
)
#: The Overview's target size, per role: the Developer's is the short one, written by exception.
OVERVIEW_SIZE = {"developer": "120 words"}
OVERVIEW_SIZE_DEFAULT = "400 words"

#: The sentences, one per artifact, that would tell the role to author
#: the whole document — which the rendering makes unnecessary.
WHOLE_DOCUMENT_SENTENCES = (
    "the complete `requirements.md` document",
    "the complete `design.md` document",
    "the complete `tasks.md` document",
    "Emit the whole document",
    "in the structure of the example",
)


def test_every_authoring_prompt_says_the_gate_renders_and_markdown_is_the_overview(
    plan_only: Built,
) -> None:
    """The gates render the three documents from the structured fields, so the
    prompts must say what `markdown` is — the document's Overview only — or the roles keep paying to
    author a document nothing reads.

    The prompt is the instrument of the bound (`markdown` keeps `min_length=1` and gets no `max_length`, so
    an oversize Overview is a gate finding, never a refusal), which is why the sentence is pinned in
    each role file, in the composed prompt the model actually reads, and in `guidance_section`, whose
    example document is introduced as what the gate renders rather than as a template to reproduce.
    """
    for role in AUTHORING:
        text = load_prompt(role)
        collapsed = " ".join(text.split())
        phrases = (*OVERVIEW_PHRASES, OVERVIEW_SIZE.get(role, OVERVIEW_SIZE_DEFAULT))
        for phrase in phrases:
            assert phrase in collapsed, f"{role}: {phrase!r}"
        assert "`markdown`" in text, role
        for sentence in WHOLE_DOCUMENT_SENTENCES:
            assert (
                sentence not in collapsed
            ), f"{role}: {sentence!r} tells the role to author the document"
        # The composed prompt carries the paragraph intact, and the guidance half agrees with it.
        prompt = " ".join((getattr(plan_only.roles, role).system_prompt or "").split())
        for phrase in phrases:
            assert phrase in prompt, f"{role}: {phrase!r} is not in the built prompt"

    for role in AUTHORING:
        section = " ".join(guidance_section(role).split())
        assert "the gate renders from your structured fields" in section, role
        assert "You do not write this document" in section, role
        assert "author its Overview in `markdown`" in section, role
        # No introduction presents the example as a template for the role to reproduce.
        assert (
            "Follow its structure, its section order and its level of detail" not in section
        ), role


def test_developer_run_section_ticks_by_done_and_never_mentions_checkbox_markdown(
    implementing: Built, plan_only: Built
) -> None:
    """The tick is `done` on the structured task; the checklist in `tasks.md` is rendered from it.

    `TaskPlan._coherent` reads `done` and `implementation` only, and `render_tasks` reads the box
    off `Task.done`, so a checkbox the model wrote could only be a copy of a claim it had already made.
    The plan-only rule has two halves — every `done` false, no `implementation` attached — and the
    implementing rule has its referent (the acceptance criteria the task cites); no sentence speaks
    of a checkbox. `[x]` is asserted absent from every prompt *file* as well; the composed prompt
    carries the shipped example `tasks.md`, whose checklist is
    rendered form, so the file and the section are the surfaces checked.
    """
    workspace = Path(implementing.ledger["workspace"])
    implementing_section = factory._developer_run_section(workspace, True)
    plan_only_section = factory._developer_run_section(None, False)

    for section in (implementing_section, plan_only_section):
        assert "- [x]" not in section
        assert "- [ ]" not in section
        assert "[x]" not in section
        assert "in the markdown" not in section

    assert "Mark each task done **as you complete it**" in implementing_section
    assert "`done` true on the structured task" in implementing_section
    assert "rendered from" in implementing_section
    assert "satisfies the acceptance criteria that task cites" in implementing_section

    assert "`done` false on every structured task" in plan_only_section
    assert "Attach **no** `implementation`" in plan_only_section
    assert "rendered from" in plan_only_section

    for name in PROMPT_FILES:
        assert "[x]" not in load_prompt(name), f"{name}: the prompt file still spells a checkbox"
    # And the sections reach the built agents, unchanged by the composition.
    assert implementing_section in (implementing.roles.developer.system_prompt or "")
    assert plan_only_section in (plan_only.roles.developer.system_prompt or "")


# --- terse authoring: write for the next agent, not for a human reader --------------------------
#
# An artifact is written for the agent that reads it next: focused, concise, ids instead of
# sentences, no glossary or rationale restated in every field. The prompt is the only instrument
# that changes what a role writes (`verbosity.py`: the budgets are measured and reported, never
# refused), so the rules are pinned here, phrase by phrase, on each prompt that owns them.


class TerseRule(NamedTuple):
    """One authoring rule: the prompts that own it, and the phrases it is worded as."""

    name: str
    roles: tuple[str, ...]
    phrases: tuple[str, ...]


#: The rules. Two are every authoring role's; the rest belong to the role that writes the field. The
#: last three are the layer contract: a story states the contract
#: and holds no code bodies, a note holds only what several stories share, and
#: a task is its title and its ids and writes no steps.
TERSE_RULES: tuple[TerseRule, ...] = (
    TerseRule("name a thing once", AUTHORING, ("Name a thing once", "No glossary")),
    TerseRule("prose only in the Overview", AUTHORING, ("go in the Overview and nowhere else",)),
    TerseRule(
        "existing_surfaces are ids",
        ("business",),
        ("`existing_surfaces` is a list of Lorekeeper ids",),
    ),
    TerseRule(
        "one EARS sentence per criterion",
        ("business",),
        ("One EARS sentence per acceptance criterion",),
    ),
    TerseRule(
        "one line per item",
        ("architect_design", "developer"),
        ("One line per test-plan item and per task step",),
    ),
    TerseRule(
        "a description instructs",
        ("architect_design",),
        ("A story `description` is imperative instruction",),
    ),
    TerseRule(
        "a description is the contract, no code bodies",
        ("architect_design",),
        (
            "the contract: files, exported signatures, error codes, behaviour; no code bodies",
            "no code bodies, no pseudo-code, no flowcharts",
        ),
    ),
    TerseRule(
        "a note holds what several stories share",
        ("architect_design",),
        ("A story that cites a note does not repeat it.", "never one story's implementation"),
    ),
    TerseRule(
        "a task is its title and its ids, no steps",
        ("developer",),
        ("A task is its title and its ids: write no steps.",),
    ),
)

#: Which artifact's budget table each prompt must quote, so the number the role is given as its target
#: is the number the gate measures it against. Joined on the model's own name, exactly as
#: `verbosity.FIELD_BUDGETS` is keyed.
BUDGET_TABLES: dict[str, str] = {
    "business": RequirementSet.__name__,
    "architect_design": Design.__name__,
    "developer": TaskPlan.__name__,
}


def test_every_authoring_prompt_states_the_terse_rules(plan_only: Built) -> None:
    """Each of the six rules appears in each prompt that owns it, and the budgets are quoted.

    Pinned as phrases rather than as whole paragraphs because the three files word the surrounding
    sentence for their own artifact; pinned in the composed prompt as well as in the file, because the
    file is not what the model reads. The budget check is the half that cannot drift silently:
    `verbosity.FIELD_BUDGETS` is the number the gate reports against, and a prompt quoting a different
    one would be asking for a length nothing measures.
    """
    for rule in TERSE_RULES:
        for role in rule.roles:
            collapsed = " ".join(load_prompt(role).split())
            built = " ".join((getattr(plan_only.roles, role).system_prompt or "").split())
            for phrase in rule.phrases:
                assert phrase in collapsed, f"{role}: rule {rule.name!r} — {phrase!r}"
                assert phrase in built, f"{role}: rule {rule.name!r} is not in the built prompt"

    for role, artifact in BUDGET_TABLES.items():
        collapsed = " ".join(load_prompt(role).split())
        for field, budget in FIELD_BUDGETS[artifact].items():
            assert f"`{field}`" in collapsed, f"{role}: the budget table omits {field}"
            assert (
                str(budget) in collapsed or f"{budget:,}" in collapsed
            ), f"{role}: the budget for {field} ({budget}) is not quoted"


#: Words that ask for writing aimed at a human: an explanation, a rationale, a narrative, background,
#: prose, or what "a reader" needs. Matched as substrings, so `explanation` and `explains` count.
HUMAN_READER_ASKS = (
    "explain",
    "rationale",
    "narrative",
    "background",
    "prose",
    "a reader",
    "human reader",
)

#: Where such writing is legitimately asked for: the one Overview field, under its own heading. A block
#: that names any of these is talking about the Overview; one that does not is asking a structured field
#: for prose.
OVERVIEW_ANCHORS = ("Overview", "`markdown`", "Introduction")


def _instruction_blocks(text: str) -> list[str]:
    """`text` split into paragraphs and list items, each whitespace-collapsed.

    A bullet or a numbered item starts a new block, because each one is a separate instruction: a
    paragraph-level scan would let a rule about the Overview excuse the bullet underneath it.
    """
    blocks: list[list[str]] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            blocks.append([])
            continue
        if stripped.startswith(("- ", "* ")) or (
            stripped[:1].isdigit() and stripped[1:3] in (". ", ") ")
        ):
            blocks.append([stripped])
            continue
        if not blocks:
            blocks.append([])
        blocks[-1].append(stripped)
    return [" ".join(block) for block in blocks if block]


def test_no_prompt_asks_for_a_human_reader() -> None:
    """No authoring instruction asks for explanation, narrative or background outside the Overview.

    The scan covers the two texts a role is *instructed* by — its prompt file and the
    steering file inlined verbatim underneath it — block by block, so a sentence about the Overview
    cannot excuse the bullet below it. The example document is deliberately not scanned: it is a
    document of the kind the gate renders, not an instruction, and its own bound is measured in
    `test_guidance.py::test_the_shipped_examples_obey_their_own_budgets`.
    """
    for role in AUTHORING:
        sources = {
            f"grounding/prompts/{role}.md": load_prompt(role),
            ROLE_GUIDANCE[role].steering_file: steering_text(role),
        }
        for where, text in sources.items():
            for block in _instruction_blocks(text):
                asks = [word for word in HUMAN_READER_ASKS if word in block.lower()]
                if not asks:
                    continue
                assert any(
                    anchor in block for anchor in OVERVIEW_ANCHORS
                ), f"{where}: {asks} is asked for outside the Overview — {block[:160]!r}"


# --- handoff recorders --------------------------------------------------------------------------


def test_the_two_handoffs_are_recorded_on_the_two_receiving_roles(implementing: Built) -> None:
    """One recorder per receiving Agent, and each must claim the right filename.

    Registered on the Agent rather than on the graph because a node-level hook cannot see this: the
    input is assembled inside `Graph._build_node_input` as a `list[ContentBlock]`, handed to the agent
    and stored nowhere, so an agent-level `BeforeInvocationEvent` hook is the only place those bytes
    exist. Two recorders swapped would produce two files, each named after the wrong handoff — the
    deliverable would look complete and be wrong, which is why the filenames are asserted and not
    merely the count.
    """
    ledger, roles = implementing.ledger, implementing.roles

    for agent, filename, prompt_file in (
        (roles.architect_design, BUSINESS_TO_SA, "grounding/prompts/architect_design.md"),
        (roles.developer, SA_TO_DEV, "grounding/prompts/developer.md"),
    ):
        recorders = _hook_providers(agent, BeforeInvocationEvent, NodeInputRecorder)
        assert len(recorders) == 1, (agent.name, recorders)
        assert recorders[0].filename == filename
        assert recorders[0].prompt_file == prompt_file
        assert recorders[0].ledger is ledger

    # The Business Agent receives the stakeholder's prompt, which the run already records, and the
    # Executer receives the task gate's payload — neither is a role-to-role handoff.
    assert _hook_providers(roles.business, BeforeInvocationEvent, NodeInputRecorder) == []
    assert _hook_providers(roles.integration, BeforeInvocationEvent, NodeInputRecorder) == []


# --- the guardrail allowlists -------------------------------------------------------------------


def test_every_role_may_call_its_own_structured_output_tool(implementing: Built) -> None:
    """Strands delivers structured output as a tool named after the model, so the name must be admitted.

    With an allowlist holding only Lorekeeper tools every role would fail at its first turn with `tool
    'RequirementSet' is not permitted for role business`: the role could not emit the artifact it
    exists to produce, and fakes never catch it —
    they never exercise the structured-output path at all.
    """
    roles = implementing.roles

    for model, agent in (
        (ROLE_OUTPUT_MODELS["business"], roles.business),
        (ROLE_OUTPUT_MODELS["architect_design"], roles.architect_design),
        (ROLE_OUTPUT_MODELS["developer"], roles.developer),
        (INTEGRATION_OUTPUT_MODEL, roles.integration),
    ):
        guard = _guardrail_of(agent)
        guard.check_tool_name(model.__name__)  # must not raise


def test_each_role_may_call_the_lorekeeper_tools_it_was_given(tmp_path: Path) -> None:
    """The allowlist is derived from the scoped tool list, so the two cannot disagree.

    The architect and the Developer get the traversal tools (`trace_dependencies`, `find_call_chain`)
    - the Developer for the mandatory blast-radius step its prompt carries; the
    Business Agent and the Executer get the narrower discovery subset. Asserted through the real
    `Guardrail` objects with a real Lorekeeper-shaped tool list, because `scope_tools` drops any tool
    that is not a known Lorekeeper name — so a role handed the wrong subset would have an allowlist
    that quietly matched it.
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    tools = [_fake_lorekeeper_tool(name) for name in sorted(AUTHORITY_TOOLS)]
    roles = build_roles(settings, lorekeeper_tools=tools, ledger=ledger, require_sandbox=False)

    architect = _guardrail_of(roles.architect_design)
    for name in AUTHORITY_TOOLS:
        architect.check_tool_name(name)
    developer = _guardrail_of(roles.developer)
    for name in DEVELOPER_TOOLS:
        developer.check_tool_name(name)

    integration = roles.integration
    assert integration is not None, "this run implements code, so the integration pass was built"
    # The integration pass is the Developer construction and holds the Developer's
    # subset; the Business Agent alone keeps the narrow discovery subset.
    for name in DEVELOPER_TOOLS:
        _guardrail_of(integration).check_tool_name(name)
    guard = _guardrail_of(roles.business)
    for name in IMPLEMENTER_TOOLS:
        guard.check_tool_name(name)
    for traversal in AUTHORITY_TOOLS - IMPLEMENTER_TOOLS:
        with pytest.raises(GuardrailViolation, match="not permitted"):
            guard.check_tool_name(traversal)

    # A Lorekeeper `file_path` is a graph key, not an access: it names a file in a repository this
    # pipeline has no checkout of, so the path check must not refuse it.
    architect.check_call("get_file_components", {"file_path": "ts-station-service/src/A.java"})


def test_the_authority_roles_may_not_touch_the_filesystem(implementing: Built) -> None:
    """`workspace=None` on an authority role is a decision, not an omission.

    The `Guardrail` checks *where* a path lands rather than whether a call reads or writes, so giving
    either authority role a workspace-jailed file tool would widen it from "may touch nothing" to "may
    touch anything under the workspace" — which in the A/B harness is a whole corpus worktree, since
    the harness points `ledger["workspace"]` there.
    """
    ledger, roles = implementing.ledger, implementing.roles

    for agent in (roles.business, roles.architect_design):
        guard = _guardrail_of(agent)
        assert guard.workspace is None
        with pytest.raises(GuardrailViolation, match="may not touch the filesystem"):
            guard.check_paths({"path": ledger["workspace"]}, tool="file_editor")

    assert _guardrail_of(roles.developer).workspace == Path(ledger["workspace"]).resolve()
    # The Executer's root is the *container's* working directory, not a host path: the container is the
    # isolation boundary. On the image path the run workspace is mounted there —
    # `sandbox_session` creates the container with `runs/<id>/workspace` bound at SANDBOX_WORKING_DIR —
    # so the root and the mount target are the same constant by design. On
    # the attach path (`AA_SANDBOX_CONTAINER`) the product cannot add a mount to a container
    # that already exists and the mounts are the operator's.
    #
    # Deliberately not called a jail here, unlike the two roles above: every sandbox tool
    # is exempt from the path check, so the value is load-bearing as the mount
    # target, as the container's `-w` and as the anchor for a relative container path, and inert as a
    # boundary. `tests/unit/test_sandbox_wiring.py` is where that is asserted rather than described.
    # The integration pass is the Developer construction, so its host jail is the
    # run workspace (its `file_editor`'s); the sandbox tools, when a sandbox is given, are
    # `container_tools` anchored at `SANDBOX_WORKING_DIR` - pinned by the tests at the end of
    # this file. This fixture waives the sandbox, so the guard admits no sandbox tool here.
    integration_guard = _guardrail_of(roles.integration)
    assert integration_guard.workspace == Path(ledger["workspace"]).resolve()
    assert not SANDBOX_TOOLS & integration_guard.allowed_tools, "no sandbox, no sandbox tools"


# --- injected tools ----------------------------------------------------------------------------


def _fake_lorekeeper_tool(name: str) -> Any:
    """A stand-in for one MCP tool, carrying only the `tool_name` `scope_tools` reads."""
    from types import SimpleNamespace

    return SimpleNamespace(tool_name=name)


def _sample_extra_tool() -> Any:
    """A stand-in for a caller-injected capability, shaped like the real one.

    Its filesystem argument is spelled `path` on purpose: that is the contract
    `developer_allowed_tools` documents, and the assertion below is what enforces it.
    """
    from strands import tool

    @tool(name="clone_repository")
    def clone_repository_impl(service: str, path: str) -> str:
        """Fetch a repository into the workspace."""
        return f"{service} -> {path}"

    return clone_repository_impl


def test_an_ordinary_run_gets_no_injected_tools(tmp_path: Path) -> None:
    """The seam's whole safety property: default-off means the shipped tool surface is unchanged.

    Asserted as equality of the registry and the allowlist rather than "the extra one is absent",
    because a seam that quietly added anything — a helper, a stub, a renamed write tool — would be a
    product change made by a benchmark, which is the thing `extra_tools` exists not to be.
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    kwargs: dict[str, Any] = {
        "settings": settings,
        "model": BedrockModel(model_id="i", region_name="us-east-1"),
        "lorekeeper_tools": [],
        "workspace": Path(ledger["workspace"]),
    }

    default = build_developer(**kwargs)
    assert set(default.tool_registry.registry) == {WRITE_TOOL.tool_name}
    assert developer_allowed_tools({"search_code"}, implement_code=True) == {
        "search_code",
        WRITE_TOOL.tool_name,
    }

    injected = build_developer(**kwargs, extra_tools=[_sample_extra_tool()])
    assert set(injected.tool_registry.registry) == {WRITE_TOOL.tool_name, "clone_repository"}


def test_an_injected_tool_is_allowlisted_and_still_path_jailed(tmp_path: Path) -> None:
    """Both halves, because either alone is useless.

    Admitted by name, or the Guardrail refuses it before it runs — the failure mode that makes
    `scope_tools` and the allowlist a wall rather than a filter. And its `path` argument still
    inspected, or an allowlisted name would be reaching the filesystem unguarded, which is worse than
    not admitting it at all: `_PATH_KEYS` is why the argument must be called `path`.

    Injected tools are admitted whatever `implement_code` says: a caller that injects a tool is asking
    for it, and the write-tool branch is about the capability *this module* ships.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    extra = _sample_extra_tool()
    for implement_code in (False, True):
        allowed = developer_allowed_tools(
            {"search_code"}, {extra.tool_name}, implement_code=implement_code
        )
        guard = Guardrail(role="developer", allowed_tools=allowed, workspace=workspace)

        guard.check_tool_name(extra.tool_name)
        assert "path" in extra.tool_spec["inputSchema"]["json"]["properties"]
        guard.check_call(
            extra.tool_name, {"service": "ts-config-service", "path": str(workspace / "c")}
        )
        with pytest.raises(GuardrailViolation, match="outside the run workspace"):
            guard.check_call(extra.tool_name, {"service": "ts-config-service", "path": "/etc"})


def test_build_roles_threads_injected_tools_to_the_developer_only(
    tmp_path: Path, implementing: Built
) -> None:
    """Only the Developer takes them, and only when asked.

    The authority roles carry `workspace=None`, so a filesystem capability handed to one could not be
    used without dismantling that; the Executer is jailed to a container path.
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    extra = _sample_extra_tool()
    roles = build_roles(
        settings,
        lorekeeper_tools=[],
        ledger=ledger,
        extra_developer_tools=[extra],
        require_sandbox=False,
    )

    integration = roles.integration
    assert integration is not None
    assert extra.tool_name in roles.developer.tool_registry.registry
    # The integration pass is the Developer, so the Developer's injected tools reach
    # it too; the authority roles get none.
    assert extra.tool_name in integration.tool_registry.registry
    for agent in (roles.business, roles.architect_design):
        assert extra.tool_name not in agent.tool_registry.registry

    # And a run that does not ask holds exactly the product's own tools: `resolve_gap` is the Business
    # Agent's own, the architect has only its Lorekeeper subset (empty here, since none was passed).
    plain = implementing.roles
    # `dispatch_research` beside `resolve_gap` is the product's own too (the Business Agent
    # dispatches under the same default-on switch), not an
    # injected tool. `tests/unit/test_research_role.py` pins that the switch off leaves `resolve_gap`
    # alone beside the Lorekeeper subset. The three shared tools
    # are the product's own too - every authoring role and every fan-out child holds them on a ledger
    # that records `shared`, which `new_run` does; `test_the_authoring_roles_hold_the_shared_tools_and_
    # the_others_do_not` pins who holds them, and that the Executer does not.
    shared = set(SHARED_TOOLS)
    assert set(plain.business.tool_registry.registry) == {"resolve_gap", RESEARCH_TOOL} | shared
    # `dispatch_research` is the product's own (`AA_DISTRIBUTED_RESEARCH` on by default),
    # not an injected tool: it is the one name the architect holds beyond its Lorekeeper subset (empty
    # here, since none was passed) and the shared three. `tests/unit/test_research_role.py` pins that
    # the switch off leaves the registry the shared three alone.
    assert set(plain.architect_design.tool_registry.registry) == {RESEARCH_TOOL} | shared
    assert set(plain.developer.tool_registry.registry) == {WRITE_TOOL.tool_name} | shared
    assert shared <= set(integration.tool_registry.registry), "the integration pass is a Developer"


# --- retries -----------------------------------------------------------------------------------


def test_every_role_retries_a_transient_provider_failure(implementing: Built) -> None:
    """Every role retries a transient model failure: any role can take a read timeout.

    The SDK's default strategy retries throttling only, so a read timeout would reach
    the run level with nothing having tried again. `retry` is filled in rather
    than defaulted away in `build_developer` for the same reason: `Agent(retry_strategy=None)` means
    *one attempt, never retry*.
    """
    settings, ledger, roles = implementing

    for agent in (roles.business, roles.architect_design, roles.developer, roles.integration):
        # Private because the SDK keeps it private; the alternative is asserting nothing about the
        # wiring the retry depends on.
        strategy = agent._retry_strategy
        assert isinstance(strategy, TransientModelRetry), agent.name
        assert strategy.is_retryable(B3_READ_TIMEOUT) is True

    bare = build_developer(
        settings=settings,
        model=BedrockModel(model_id="i", region_name="us-east-1"),
        lorekeeper_tools=[],
        workspace=Path(ledger["workspace"]),
    )
    assert isinstance(bare._retry_strategy, TransientModelRetry)


# --- prompt caching ----------------------------------------------------------------------------

#: A real model id, because `CacheConfig(strategy="auto")` resolves against it — see
#: `test_a_model_id_that_does_not_look_like_claude_caches_only_the_tools`.
CACHEABLE_MODEL = "us.anthropic.claude-opus-5"


def _pinned_settings(tmp_path: Path, **extra: str) -> Settings:
    """Settings with **both** configuration sources pinned, for the caching tests.

    `config_path` resolves `autonomous_agent.toml` relative to the current working directory, so a
    checkout that happens to carry one would decide whether these tests see caching on or off. The same
    reasoning as `test_missing_lorekeeper_python_is_a_config_error`, applied to a setting whose default
    is the thing under test.
    """
    return _settings(
        tmp_path,
        **{
            "AA_AUTHORITY_MODEL": CACHEABLE_MODEL,
            "AA_IMPLEMENTER_MODEL": CACHEABLE_MODEL,
            **extra,
        },
    )


def _request_of(settings: Settings, role: str) -> dict[str, Any]:
    """The Bedrock request one role would actually send, rendered without calling Bedrock.

    `format_request` is the last point at which this pipeline's configuration is still inspectable:
    everything after it is boto3 and a bill. Driven with the role's real composed system prompt and a
    real tool spec, because a cache point's *placement* is the whole behaviour and neither an empty tool
    list nor a stub prompt would exercise it.
    """
    model = factory._model(settings, role)
    return model.format_request(
        [{"role": "user", "content": [{"text": "the upstream artifact"}]}],
        tool_specs=[WRITE_TOOL.tool_spec],
        system_prompt_content=[{"text": factory._authoring_prompt("architect_design")}],
    )


def test_a_roles_request_carries_cache_points_and_no_deprecation_warning(tmp_path: Path) -> None:
    """Prompt caching is asked for: the request names where the reusable prefix ends.

    Asserted on the rendered request rather than on the kwargs, because "the setting is set" and
    "Bedrock is told where the reusable prefix ends" are different claims and only the second one is
    billed differently. Two points, at the two boundaries that are actually stable per call: the end of
    `toolConfig.tools`, which Bedrock reads first and which the roles sharing a scope share; and the end
    of the last user message, placed by the SDK's automatic strategy, which makes the cached prefix
    tools + system + the whole conversation so far — what pays inside a role's own loop, where every
    grounding call re-sends the full history.

    No `UserWarning`, because `cache_prompt` is the deprecated spelling and it is the one that would
    look like it worked: `format_request` appends its cache point and warns, so a run would cache
    correctly today and stop when the deprecation lands.
    """
    settings = _pinned_settings(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        request = _request_of(settings, "architect_design")

    deprecations = [w for w in caught if issubclass(w.category, UserWarning)]
    assert deprecations == [], [str(w.message) for w in deprecations]

    assert request["toolConfig"]["tools"][-1] == {"cachePoint": {"type": "default"}}
    assert request["messages"][-1]["content"][-1] == {"cachePoint": {"type": "default"}}
    # Deliberately no third point on the system prompt. Since `_authoring_prompt` inlines the steering
    # file and the example document it is several thousand tokens — but the `toolConfig` boundary is
    # *outside* it and the automatic point on the last user turn is *inside* it, so it is already
    # covered at both ends, and a third point would spend one of the four a request gets to cache
    # bytes that are cached anyway.
    assert not any("cachePoint" in block for block in request["system"])


def test_a_model_id_that_does_not_look_like_claude_caches_only_the_tools(tmp_path: Path) -> None:
    """The one way this can silently under-deliver, pinned so it is a known property, not a bill.

    `CacheConfig(strategy="auto")` resolves through `BedrockModel._cache_strategy`, which asks whether
    `"claude" in model_id or "anthropic" in model_id`. An id that is a Claude model but does not *say*
    so — an application inference profile ARN, or a local alias — therefore gets no message cache point
    at all, only the SDK's warning log. `cache_tools` is unaffected because it needs no model detection.

    "auto" is kept over `strategy="anthropic"`, which skips the check, for the reason this codebase
    keeps `temperature` absent by default: a configuration change must not be able to turn a working
    call into a rejected one. Weaker caching is recoverable; a `ValidationException` mid-run is not.
    """
    settings = _pinned_settings(tmp_path, AA_AUTHORITY_MODEL="team-default-authority")
    request = _request_of(settings, "architect_design")

    assert request["toolConfig"]["tools"][-1] == {"cachePoint": {"type": "default"}}
    assert not any(
        "cachePoint" in block for message in request["messages"] for block in message["content"]
    )


def test_caching_off_builds_the_request_it_built_before_caching_existed(tmp_path: Path) -> None:
    """The off switch has to be reachable without editing code, and has to leave no trace.

    A `cachePoint` surviving anywhere with the flag off would mean the escape hatch does not actually
    escape — which matters because a cache point is a request-shape change, and the rejections it can
    cause (nothing available to cache, a TTL that increases) are the reason an operator would reach for
    the switch at all.
    """
    settings = _pinned_settings(tmp_path, AA_PROMPT_CACHE="0")
    request = _request_of(settings, "architect_design")
    assert not any("cachePoint" in tool for tool in request["toolConfig"]["tools"])
    assert not any(
        "cachePoint" in block for message in request["messages"] for block in message["content"]
    )
    assert not any("cachePoint" in block for block in request["system"])


# --- the per-story Developer: one child of a fan-out ---------------------------------------------
#
# `build_developer(story="S1")` builds one child of a
# `nodes/dev_pool.DevPool`, and `story` is the *whole* difference between the two shapes — one parameter
# rather than a second function, because every other line is the same for both and a copy would be free
# to drift.
#
# What the parameter changes is a **label**: `config.role_label("developer", "S1")` reaches the Agent's
# name, its `RoleActivityRecorder`, its `RoleHistoryRepair`, its `Guardrail` and its `TransientModelRetry`.
# Each of those keys something a peer must not share, and each is asserted separately below because each
# fails separately and with a different consequence — an accounting total that reads whichever peer
# finished last, a trace event nobody can attribute, a refusal that does not say which child aimed
# outside, and a retry ladder one peer's timeout can spend.
#
# What it must **not** change is capability: a child is neither more nor less able than the whole-run
# Developer, and the two `same_as` tests below are the statement of that.


class Slices(NamedTuple):
    """A whole-run Developer and one per-story child, from one run, one model and one tool list."""

    settings: Settings
    ledger: dict[str, Any]
    workspace: Path
    whole: Agent
    child: Agent


@pytest.fixture(scope="module")
def slices(tmp_path_factory: pytest.TempPathFactory) -> Slices:
    """Both shapes of `build_developer`, built from **identical arguments but for `story`**.

    That is the fixture's whole job: every test below reads a difference between the two and attributes it
    to the parameter, which is only sound if nothing else differed. Sharing one `BedrockModel` object is
    part of that and is also what keeps the cost down, for the reason `plan_only` and `implementing` are
    module-scoped — ~0.7-1.7s of boto3 client setup each. `developer_factory`'s own test builds its own
    models, because a model per child is one of the things it is about.

    `implement_code=True` because the plan-only shape has no write tool and an empty tool registry, so the
    capability comparisons would compare two empty sets and assert nothing. Real Lorekeeper tool stand-ins
    for the same reason: `developer_allowed_tools` derives the allowlist from their names, so an empty list
    would leave both allowlists holding only `file_editor`.
    """
    settings, ledger = _run(tmp_path_factory.mktemp("per-story"), implement_code=True)
    workspace = Path(ledger["workspace"]).resolve()
    common: dict[str, Any] = {
        "settings": settings,
        "model": BedrockModel(model_id="i", region_name="us-east-1"),
        "lorekeeper_tools": [_fake_lorekeeper_tool(name) for name in sorted(DEVELOPER_TOOLS)],
        "workspace": workspace,
        "ledger": ledger,
    }
    return Slices(
        settings=settings,
        ledger=ledger,
        workspace=workspace,
        whole=build_developer(**common),
        child=build_developer(**common, story="S1"),
    )


def test_the_whole_run_developer_is_unchanged_by_the_story_parameter(slices: Slices) -> None:
    """`story=None` is the default shape: the whole-run Developer.

    Both halves matter. The bare name is what every accounting key in the ledger and every `role` field in
    `trace.jsonl` already carries, so a label leaking onto the default shape would silently rename the
    keys `autonomous_agent/harness/accounting.py` prices. And this Agent **is** the receiving Agent of the
    `design_gate -> developer` handoff, so it keeps the `NodeInputRecorder` — the only place those bytes
    exist, since `Graph._build_node_input` assembles the input, hands it over and stores it nowhere.
    """
    assert slices.whole.name == "developer"
    recorders = _hook_providers(slices.whole, BeforeInvocationEvent, NodeInputRecorder)
    assert len(recorders) == 1, recorders
    assert recorders[0].filename == SA_TO_DEV


def test_a_per_story_developer_is_named_for_its_slice(slices: Slices) -> None:
    """The Agent's own `name`, so an SDK-level diagnostic says which child it is about."""
    assert slices.child.name == role_label("developer", "S1")
    assert slices.child.name == "developer[S1]"


def test_a_per_story_developer_carries_no_handoff_recorder(slices: Slices) -> None:
    """N recorders under one filename would leave `sa_to_dev.md` holding whichever slice won the race.

    The handoff is the **node's** input; each child is sent a *slice* of it. `handoffs.py` makes a second
    claim on a filename first-writer-wins rather than a crash, which is exactly why this would be silent:
    `sa_to_dev.md` would exist, look like a handoff record, and be one story's input while claiming to be
    what the node received. The dispatcher records the node's input once instead, through
    `handoffs.record_node_input`.
    """
    assert _hook_providers(slices.child, BeforeInvocationEvent, NodeInputRecorder) == []


def test_a_per_story_developer_is_jailed_to_the_same_workspace_under_its_own_label(
    slices: Slices,
) -> None:
    """The label names the child in a refusal; the workspace is deliberately **shared**.

    One run has one workspace: `nodes/diff.py` renders one diff of it, `nodes/workspace.py` verifies
    claimed paths against it, and nothing gives a child a sub-directory of its own. That is precisely why
    `dev_pool.check_wave_disjoint` exists — concurrent children writing one tree is the hazard the
    disjointness check is scoped to — so a test that found the children jailed apart would be finding a
    product change, not a safety improvement.
    """
    guard = _guardrail_of(slices.child)
    assert guard.role == "developer[S1]"
    assert guard.workspace == slices.workspace
    assert guard.workspace == _guardrail_of(slices.whole).workspace


def test_a_per_story_developer_records_its_activity_under_its_own_label(slices: Slices) -> None:
    """`RoleActivityRecorder` keys `activity_by_role`, `usage_by_role` and `context_by_role`.

    This is the label's most expensive omission: peers recording under the one name `developer`
    would publish one peer's tokens instead of the sum, because
    `_store_usage` stores a running total instead of adding to one — and which peer's depends on
    the order, so the figure is arbitrary rather than merely low. It is also the only money figure that
    survives a crash.
    """
    recorders = _hook_providers(slices.child, BeforeToolCallEvent, RoleActivityRecorder)
    assert [recorder.role for recorder in recorders] == ["developer[S1]"]
    assert [
        recorder.role
        for recorder in _hook_providers(slices.whole, BeforeToolCallEvent, RoleActivityRecorder)
    ] == ["developer"]


def test_a_per_story_developer_labels_its_history_repairs(slices: Slices) -> None:
    """`RoleHistoryRepair` labels its own trace events, and it is registered on a different event.

    `BeforeModelCallEvent` rather than `BeforeToolCallEvent`, which is why it needs its own assertion
    rather than riding on the recorder's: a label threaded to one hook and not the other would leave the
    repair of an orphaned `toolUse` attributed to
    whichever child a reader assumed.
    """
    repairs = _hook_providers(slices.child, BeforeModelCallEvent, RoleHistoryRepair)
    assert [repair.role for repair in repairs] == ["developer[S1]"]


def test_a_per_story_developers_retry_ladder_is_labelled_and_its_own(slices: Slices) -> None:
    """`TransientModelRetry` keys `ledger["model_retries"]` and names the exhaustion document it writes.

    Two children sharing one strategy is a hazard, and it fails in both directions: the
    attempt counter lives on the instance, so one child's timeout consumes the whole ladder (its peer then
    triggers `_document_exhaustion` and the run dies on a transport blip that was not its own), while a
    peer's success calls `_reset_retry_state` and yields more retries than the bound allows. Here that is
    asserted per label; `test_a_developer_factory_builds_a_distinct_agent_per_story` asserts the
    distinctness the factory is responsible for.
    """
    strategy = slices.child._retry_strategy
    assert isinstance(strategy, TransientModelRetry)
    assert strategy.role == "developer[S1]"
    assert slices.whole._retry_strategy.role == "developer"
    assert strategy is not slices.whole._retry_strategy


def test_a_per_story_developers_prompt_is_the_whole_run_prompt_plus_its_slice(
    slices: Slices,
) -> None:
    """Exact equality, not containment — the section is *appended*, and nothing above it is rewritten.

    Containment alone would pass a change that also edited `developer.md`, the authoring guidance or the
    run section for children only, which would make a child's instructions diverge from the role's with
    nothing saying so. The story section's own content is asserted through the facts it exists to state:
    the merge's id prefixing, so numbering from 1 is right rather than merely allowed.

    And the negative direction is the half that catches a leak: the whole-run Developer must not carry the
    section at all, or it would be told it is one of several agents on a run where it is the only one.
    """
    section = factory._developer_story_section("S1")
    # The divergence this test guards against is made once, on purpose and
    # by name - a child's authoring part is `_child_authoring_prompt()` (the role file without the
    # section `CHILD_DROPPED_SECTIONS` names, the guidance without the example document) and every
    # child's `child_start` trace event says so. Everything else is the whole-run prompt.
    whole = slices.whole.system_prompt or ""
    # The whole-run fallback guidelines name the run's toolchain too.
    authoring = factory._authoring_prompt("developer", toolchain=factory.MAVEN)
    assert whole.count(authoring) == 1
    # And two more, by name - the child's authoring part names the run's
    # toolchain and drops the whole-run sentences (`CHILD_BRIEF_EDITS`), and its run section states
    # the Delivery rule for one story (`CHILD_DELIVERY_BULLET`).
    lean = whole.replace(authoring, factory._child_authoring_prompt(factory.MAVEN))
    assert lean.count(factory._WHOLE_RUN_DELIVERY_BULLET) == 1
    lean = lean.replace(factory._WHOLE_RUN_DELIVERY_BULLET, factory.CHILD_DELIVERY_BULLET)
    # And a child's run section gives its toolchain's two examples.
    path_example, test_example = factory.RUN_EXAMPLES[factory.MAVEN.name]
    for was, now in (
        ("`src/app.py`", f"`{path_example}`"),
        ("a node id such as `test_thing.py::test_case`", f"a test id such as `{test_example}`"),
    ):
        assert lean.count(was) == 1, was
        lean = lean.replace(was, now)
    assert slices.child.system_prompt == f"{lean}\n{section}"
    assert "# Your slice of this run: story `S1`" in slices.child.system_prompt
    assert "`1` becomes `S1/1`" in slices.child.system_prompt
    assert "Your slice of this run" not in (slices.whole.system_prompt or "")


def test_a_per_story_developer_is_neither_more_nor_less_capable(slices: Slices) -> None:
    """Same tools, same allowlist: `story` is a label, and a label must not be a permission.

    Both places, for `test_a_plan_only_developer_has_no_write_tool_at_all`'s reason — a tool in the
    registry and not the allowlist is refused before it runs, and a name in the allowlist with no tool
    behind it is nothing at all — so a child that differed in either would be a capability change made by
    a naming parameter.
    """
    # But for the tools withheld from a child by name
    # (`factory.CHILD_WITHHELD_TOOLS`) and recorded on the child's `child_start` trace event.
    whole_tools = set(slices.whole.tool_registry.registry)
    assert set(slices.child.tool_registry.registry) == whole_tools - factory.CHILD_WITHHELD_TOOLS
    assert WRITE_TOOL.tool_name in slices.child.tool_registry.registry
    assert _guardrail_of(slices.child).allowed_tools == _guardrail_of(slices.whole).allowed_tools
    assert DEVELOPER_TOOLS <= _guardrail_of(slices.child).allowed_tools, (
        "an empty allowlist on both sides would make the comparison above vacuous, so the child's real "
        "Lorekeeper scope - the eight, traversal included since 19/09/2026 - is asserted too"
    )


def test_a_developer_factory_builds_a_distinct_agent_per_story(tmp_path: Path) -> None:
    """Three things a child must not share with a peer.

    The `TransientModelRetry` - see the retry test above for both directions of the
    failure. The `Agent`: `concurrent_invocation_mode` defaults to `THROW`, so a second concurrent
    `invoke_async` on one instance raises `ConcurrencyException`. The `BedrockModel` is **caution rather
    than evidence** — it holds a botocore client and boto3's guidance is one per thread.

    This test builds its own models on purpose, unlike `slices`: a model per child is what it is asserting.
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    build = developer_factory(
        settings,
        lorekeeper_tools=[],
        workspace=Path(ledger["workspace"]).resolve(),
        ledger=ledger,
    )
    assert callable(build)

    first, second = build("S1"), build("S2")

    assert first is not second
    assert (first.name, second.name) == ("developer[S1]", "developer[S2]")
    assert first._retry_strategy is not second._retry_strategy
    assert (first._retry_strategy.role, second._retry_strategy.role) == (
        "developer[S1]",
        "developer[S2]",
    )
    assert first.model is not second.model
    assert isinstance(first.model, BedrockModel) and isinstance(second.model, BedrockModel)
    # And the label reached the *accounting* while the model was resolved through the family: it is a
    # plain dict lookup over `ROLE_TIERS` and raises `KeyError` for `developer[S1]`, which is a crash one
    # forgotten `role_family` away in any caller.
    assert "i" in str(first.model.config)


def test_a_developer_factory_refuses_an_empty_story_id(tmp_path: Path) -> None:
    """`role_label` is strict at build time, and this is the case where that pays.

    It runs before any model call, so the trade the function documents — fail loudly rather than record
    under a name a reader cannot attribute — costs nothing here. The alternative is an Agent named
    `developer[]`, whose records `config.role_family` deliberately declines to fold (`[S1]`'s empty-head
    case, for the same reason), leaving a peer's whole spend in a key nobody sums.
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    build = developer_factory(
        settings, lorekeeper_tools=[], workspace=Path(ledger["workspace"]), ledger=ledger
    )
    with pytest.raises(ValueError, match="needs a slice id"):
        build("")


def test_build_roles_always_fills_the_developer_factory(
    tmp_path: Path, plan_only: Built, implementing: Built
) -> None:
    """Unconditionally, and **not** gated on `fan_out_developers` — the cheap half of an asymmetry.

    A closure constructs no model, no client and no container until the dispatcher calls it, so there is no
    plan-only-run cost to avoid; whereas an Executer built for a run that does not need one *demands* a
    container, which is why that field is conditional and this one is not. `graph.py` still decides the
    shape from the setting alone, so a run with the setting off never reaches this factory at all.

    `roles.developer` staying a bare `Agent` is the other half: roughly a dozen assertions in this file
    read `.tools`, `.hooks`, `.system_prompt`, `.model.config` and `._retry_strategy` off it, so it has to
    remain the object they describe — `build_graph` wraps it on the way into the graph and nothing here
    holds the wrapper, exactly as with the Executer.

    The product's default is **on**, so "the setting-off half" is
    the environment `_settings` pins (`AA_FAN_OUT_DEVELOPERS="0"`). The last assertion
    is a statement about that pin;
    `tests/unit/test_config_design_backlog.py::test_build_roles_always_supplies_a_developer_factory`
    proves the default-on shape reaches `build_graph` without the guard.
    """
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="0", AA_FAN_OUT_DEVELOPERS="1")
    assert settings.fan_out_developers is True
    fanning = build_roles(
        settings, lorekeeper_tools=[], ledger=new_run(settings, "fanning"), require_sandbox=False
    )

    for built_roles, setting in (
        (plan_only.roles, plan_only.settings.fan_out_developers),
        (implementing.roles, implementing.settings.fan_out_developers),
        (fanning, settings.fan_out_developers),
    ):
        assert callable(built_roles.developer_factory), setting
        assert isinstance(built_roles.developer, Agent), setting
        assert built_roles.developer.name == "developer", setting
    assert plan_only.settings.fan_out_developers is False, (
        "the two module fixtures are the setting-off half of this test; since 22/09/2026 the default "
        "is on, so `_settings` pins AA_FAN_OUT_DEVELOPERS=0 and this asserts the pin held"
    )


# --- the benchmark parity seams: default-off, harness-injected ---
#
# The A/B harness's arm X is this pipeline, and its agents' tool surface differs from the
# single agents' in two ways: the per-role Lorekeeper
# scoping and the absence of any repository-fetch capability. `build_roles` therefore carries
# two seams the product itself never exercises - `lorekeeper_full_scope` and `extra_role_tools`
# - both defaulting to the shipped behaviour. The tests below pin both directions: the widened
# shape when the harness asks, and the shipped shape when nobody does.

from strands import tool as _strands_tool


def _lk_tool(name: str) -> Any:
    @_strands_tool(name=name)
    def _impl(query: str) -> str:
        return "ok"

    return _impl


#: The whole advertised surface: the eight canonical reads plus the two doc tools the scoped
#: subsets deliberately drop. Built as fakes so no MCP server is needed.
_ALL_ADVERTISED = sorted(LOREKEEPER_READ_TOOLS | {"search_docs", "get_document"})


def test_full_scope_hands_every_advertised_lorekeeper_tool_to_every_role(tmp_path: Path) -> None:
    """`lorekeeper_full_scope=True`: no role is scoped, and the guardrail agrees in both sets.

    All ten names land in each role's tool registry, its allowlist, and its `read_only_tools` -
    the last one because `search_docs`/`get_document` sit outside `LOREKEEPER_READ_TOOLS`, and a
    granted Lorekeeper read whose `file_path`-shaped arguments the jail still checked would be
    refused at first use by every role that may touch no path.
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    roles = build_roles(
        settings,
        lorekeeper_tools=[_lk_tool(n) for n in _ALL_ADVERTISED],
        ledger=ledger,
        require_sandbox=False,
        lorekeeper_full_scope=True,
    )
    agents = {
        "business": roles.business,
        "architect": roles.architect_design,
        "developer": roles.developer,
        "executer": roles.integration,
    }
    for label, agent in agents.items():
        assert agent is not None, label
        registry = set(agent.tool_registry.registry)
        guardrail = _guardrail_of(agent)
        # A role is not handed the tools it never calls
        # (`ROLE_WITHHELD_TOOLS`); the names stay in its allowlist and its read-only set.
        withheld = ROLE_WITHHELD_TOOLS.get(agent.name, frozenset())
        # Only the integration pass is withheld a store tool - the
        # design roles hold every one.
        assert (label == "executer") == bool(withheld), label
        for name in _ALL_ADVERTISED:
            assert (name in registry) == (name not in withheld), f"{label}: {name} in its tools"
            assert name in guardrail.allowed_tools, f"{label} lost {name} from its allowlist"
            assert name in guardrail.read_only_tools, f"{label} would path-check {name}"


def test_without_the_flag_the_scoped_subsets_are_byte_unchanged(tmp_path: Path) -> None:
    """The same ten advertised tools, no flag: the shipped scoping still applies.

    Business sees exactly the implementer subset, the architect exactly the authority set, the
    Developer exactly its own (the eight), and the two doc tools reach nobody -
    the seam existing must not widen a run that did not ask.
    """
    settings, ledger = _run(tmp_path)
    roles = build_roles(
        settings,
        lorekeeper_tools=[_lk_tool(n) for n in _ALL_ADVERTISED],
        ledger=ledger,
        require_sandbox=False,
    )
    lk = lambda agent: set(agent.tool_registry.registry) & set(_ALL_ADVERTISED)
    # What a role is not handed lies outside its shipped scope.
    assert not ROLE_WITHHELD_TOOLS["business"] & IMPLEMENTER_TOOLS
    assert not ROLE_WITHHELD_TOOLS["architect_design"] & AUTHORITY_TOOLS
    assert lk(roles.business) == set(IMPLEMENTER_TOOLS)
    assert lk(roles.architect_design) == set(AUTHORITY_TOOLS)
    assert lk(roles.developer) == set(DEVELOPER_TOOLS)
    for agent in (roles.business, roles.architect_design, roles.developer):
        guardrail = _guardrail_of(agent)
        assert "search_docs" not in guardrail.allowed_tools
        assert "get_document" not in guardrail.allowed_tools


def test_the_developer_may_call_the_traversal_tools_and_the_business_agent_may_not(
    tmp_path: Path,
) -> None:
    """The Developer's scope is the eight read tools.

    The mandatory blast-radius step asks the Developer to `trace_dependencies` on every component a
    task touches, which a role holding only the five discovery tools cannot do - the prompt would be
    what `grounding/guidance.py` calls aspirational. So `DEVELOPER_TOOLS` is the whole read set,
    handed to the Developer in both places a capability lives (registry and allowlist), while the
    Business Agent and the Executer keep `IMPLEMENTER_TOOLS`: neither designs nor plans a change to
    existing code, so neither has a blast radius to establish. Asserted with all eight advertised,
    so a role scoped wrongly would show the difference rather than have nothing to lose.
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    roles = build_roles(
        settings,
        lorekeeper_tools=[_lk_tool(n) for n in sorted(LOREKEEPER_READ_TOOLS)],
        ledger=ledger,
        require_sandbox=False,
    )
    registry = lambda agent: set(agent.tool_registry.registry) & LOREKEEPER_READ_TOOLS
    allowed = lambda agent: set(_guardrail_of(agent).allowed_tools) & LOREKEEPER_READ_TOOLS

    assert registry(roles.developer) == set(DEVELOPER_TOOLS) == LOREKEEPER_READ_TOOLS
    assert allowed(roles.developer) == LOREKEEPER_READ_TOOLS
    assert registry(roles.architect_design) == LOREKEEPER_READ_TOOLS
    assert allowed(roles.architect_design) == LOREKEEPER_READ_TOOLS
    assert registry(roles.business) == set(IMPLEMENTER_TOOLS)
    assert allowed(roles.business) == set(IMPLEMENTER_TOOLS)
    assert (
        roles.integration is not None
    ), "this run implements code, so the integration pass was built"
    # The integration pass holds the Developer's eight, as the Developer does.
    assert registry(roles.integration) == set(DEVELOPER_TOOLS)
    assert allowed(roles.integration) == set(DEVELOPER_TOOLS)

    for traversal in LOREKEEPER_READ_TOOLS - IMPLEMENTER_TOOLS:
        _guardrail_of(roles.developer).check_tool_name(traversal)  # must not raise
        _guardrail_of(roles.integration).check_tool_name(traversal)  # must not raise
        with pytest.raises(GuardrailViolation, match="not permitted"):
            _guardrail_of(roles.business).check_tool_name(traversal)


def test_a_per_story_developer_holds_the_traversal_tools_too(tmp_path: Path) -> None:
    """`build_roles` hands `developer_factory` the same list as the whole-run Developer.

    A fan-out child plans a slice of the same code, so it needs the same traversal; a child scoped
    narrower than its parent would be the capability change `story` must never be (see
    `test_a_per_story_developer_is_neither_more_nor_less_capable`), made this time by the wiring
    rather than by the label. Ten advertised, so the two doc tools are shown to reach the child no
    more than they reach its parent.
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    roles = build_roles(
        settings,
        lorekeeper_tools=[_lk_tool(n) for n in _ALL_ADVERTISED],
        ledger=ledger,
        require_sandbox=False,
    )
    child = roles.developer_factory("S1")

    # Minus the tools withheld from a child.
    kept = LOREKEEPER_READ_TOOLS - factory.CHILD_WITHHELD_TOOLS
    assert {"trace_dependencies", "get_file_components", "search_code", "get_component"} <= kept
    assert set(child.tool_registry.registry) & set(_ALL_ADVERTISED) == kept
    assert set(child.tool_registry.registry) == (
        set(roles.developer.tool_registry.registry) - factory.CHILD_WITHHELD_TOOLS
    )
    assert _guardrail_of(child).allowed_tools == _guardrail_of(roles.developer).allowed_tools
    for traversal in LOREKEEPER_READ_TOOLS - IMPLEMENTER_TOOLS:
        _guardrail_of(child).check_tool_name(traversal)  # must not raise


# --- the shared agents workspace ------------------------------------------------------------------


def test_the_authoring_roles_hold_the_shared_tools_and_the_others_do_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The three shared tools reach exactly the roles that author.

    The Business Agent, the Solutions-Architect, the Developer and every fan-out child hold
    `shared_read`, `shared_write` and `shared_list` in both places a capability lives - the tool registry
    and the `Guardrail` allowlist - and in `read_only_tools`, the exemption from the path check. The
    exemption is load-bearing, not a courtesy: an authority role carries `workspace=None`, so a `path`
    argument on any tool it holds is refused unless the tool is named exempt; and the Developer's jail is
    `workspace/`, a *sibling* of `shared/`, so an un-exempt `stories/S-7.md` would be anchored to the
    wrong directory and refused by the tool. The tools jail themselves (`shared_workspace.resolve_inside`),
    so the guardrail admits an outside-looking path and the tool's own `error:` text is what the model
    sees.

    A researcher (its output is its digest) and the Executer (its container mounts `workspace/` only) do
    not hold them - asserted on the researcher closures `build_roles` actually wires, recovered from
    `build_dispatch_research` as `test_research_role` does, not on a `research_factory` call this test
    chose. And a ledger without `shared` - a recorded run, an older one - builds the roles without any of
    it, name for name.
    """
    captured: dict[str, Any] = {}
    real = factory.build_dispatch_research

    def capturing(build_researcher: Any, settings: Settings, ledger: Any, *, role: str) -> Any:
        captured[role] = build_researcher
        return real(build_researcher, settings, ledger, role=role)

    monkeypatch.setattr(factory, "build_dispatch_research", capturing)
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="1", AA_DISTRIBUTED_RESEARCH="1")
    ledger = new_run(settings, "shared-tools")
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False)
    child = roles.developer_factory("S1")
    shared = set(SHARED_TOOLS)
    assert shared == {"shared_read", "shared_write", "shared_list"}
    outside = str(tmp_path / "outside" / "secret.md")

    for label, agent in (
        ("business", roles.business),
        ("architect", roles.architect_design),
        ("developer", roles.developer),
        ("developer[S1]", child),
    ):
        assert shared <= set(agent.tool_registry.registry), label
        guard = _guardrail_of(agent)
        assert shared <= guard.allowed_tools, label
        assert shared <= guard.read_only_tools, label
        for name in SHARED_TOOLS:
            guard.check_tool_name(name)  # must not raise
        # Admitted with an outside-looking path, and handed on unchanged: the tool's own jail refuses
        # it, not the guardrail - which, for the two authority roles, still refuses the same path on
        # any tool it has not named.
        for name, args in (
            ("shared_read", {"path": "../../etc/passwd"}),
            ("shared_write", {"path": outside, "content": "x", "mode": "append"}),
            ("shared_list", {"prefix": "../"}),
        ):
            assert guard.check_call(name, args) == args, (label, name)
    for agent in (roles.business, roles.architect_design):
        guard = _guardrail_of(agent)
        assert guard.workspace is None, "an authority role still may touch no path of its own"
        with pytest.raises(GuardrailViolation, match="may not touch the filesystem"):
            guard.check_paths({"path": outside}, tool="file_editor")

    # One closure over the run's `shared/`, so what one role writes a child reads - and an escape comes
    # back as text, which is the refusal the exemption above defers to.
    write = roles.business.tool_registry.registry["shared_write"]
    read = child.tool_registry.registry["shared_read"]
    assert write("stories/S-7.md", "# Title: S-7\n") == "wrote 13 bytes to stories/S-7.md"
    page = shared_dir(ledger) / "stories" / "S-7.md"
    assert page.read_text(encoding="utf-8") == "# Title: S-7\n"
    assert read("stories/S-7.md") == "# Title: S-7\n"
    assert read("../../etc/passwd").startswith("error:")
    listing = roles.architect_design.tool_registry.registry["shared_list"]
    assert listing("stories/") == "stories/S-7.md (13 bytes)"

    # Who does not: the researcher of either dispatching role. (The integration pass holds them:
    # it is the Developer construction.)
    assert (
        roles.integration is not None
    ), "this run implements code, so the integration pass was built"
    assert shared <= set(roles.integration.tool_registry.registry)
    assert shared <= _guardrail_of(roles.integration).allowed_tools
    assert set(captured) == {
        "business",
        "architect_design",
    }, "one researcher factory per dispatcher"
    for label, agent in (
        ("business researcher", captured["business"](1, 1)),
        ("architect researcher", captured["architect_design"](1, 1)),
    ):
        assert not shared & set(agent.tool_registry.registry), label
        guard = _guardrail_of(agent)
        assert not shared & guard.allowed_tools, label
        for name in SHARED_TOOLS:
            with pytest.raises(GuardrailViolation, match="not permitted"):
                guard.check_tool_name(name)

    # A ledger that records no `shared` directory builds every role without the shared tools.
    older = {key: value for key, value in ledger.items() if key != "shared"}
    before = build_roles(settings, lorekeeper_tools=[], ledger=older, require_sandbox=False)
    for label, agent, plain in (
        ("business", roles.business, before.business),
        ("architect", roles.architect_design, before.architect_design),
        ("developer", roles.developer, before.developer),
        ("developer[S1]", child, before.developer_factory("S1")),
    ):
        assert not shared & set(plain.tool_registry.registry), label
        assert (
            set(plain.tool_registry.registry) == set(agent.tool_registry.registry) - shared
        ), label
        assert (
            _guardrail_of(plain).allowed_tools == _guardrail_of(agent).allowed_tools - shared
        ), label
        assert _guardrail_of(plain).read_only_tools == (
            _guardrail_of(agent).read_only_tools - shared
        ), label


def test_extra_role_tools_reach_every_role_and_are_not_read_only(tmp_path: Path) -> None:
    """`extra_role_tools` is `extra_developer_tools` generalised: every role, admitted by name.

    Not in `read_only_tools`, deliberately: an injected capability is not a Lorekeeper read, so
    whatever path-shaped arguments it declares stay checked. (The harness's `git_fetch` declares
    none, so the jail has nothing to inspect there - but the classification must not presume it.)
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    roles = build_roles(
        settings,
        lorekeeper_tools=[],
        ledger=ledger,
        require_sandbox=False,
        extra_role_tools=[_lk_tool("git_fetch")],
    )
    for label, agent in (
        ("business", roles.business),
        ("architect", roles.architect_design),
        ("developer", roles.developer),
        ("executer", roles.integration),
    ):
        assert agent is not None, label
        assert "git_fetch" in agent.tool_registry.registry, label
        guardrail = _guardrail_of(agent)
        assert "git_fetch" in guardrail.allowed_tools, label
        assert "git_fetch" not in guardrail.read_only_tools, label


def test_extra_role_tools_left_at_default_injects_nothing(implementing: Built) -> None:
    """The seam's off-shape.

    A build that does not name `extra_role_tools` is identical, per role, to one that passes
    the explicit empty list - registry and allowlist both - and no role carries the harness's
    two injected names (`git_fetch`, `bash`; `autonomous_agent.harness.arm_x_tools.BASH_TOOL_NAME`). The seam
    existing must not widen a run that did not ask, and if its default ever does, this is what
    fails. The teeth are real: `test_extra_role_tools_reach_every_role_and_are_not_read_only`
    above proves an injected tool lands in exactly these registries and allowlists.
    """
    settings, ledger, default = implementing
    explicit = build_roles(
        settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False, extra_role_tools=[]
    )
    for label, d_agent, e_agent in (
        ("business", default.business, explicit.business),
        ("architect", default.architect_design, explicit.architect_design),
        ("developer", default.developer, explicit.developer),
        ("executer", default.integration, explicit.integration),
    ):
        assert d_agent is not None and e_agent is not None, label
        d_registry = sorted(d_agent.tool_registry.registry)
        assert d_registry == sorted(e_agent.tool_registry.registry), label
        d_allowed = _guardrail_of(d_agent).allowed_tools
        assert sorted(d_allowed) == sorted(_guardrail_of(e_agent).allowed_tools), label
        for injected in ("git_fetch", "bash"):
            assert injected not in d_registry, (label, injected)
            assert injected not in d_allowed, (label, injected)


def test_authority_edits_gives_the_authority_roles_the_developers_write_shape(
    tmp_path: Path, implementing: Built
) -> None:
    """`authority_edits=True` (the acceptEdits parity): Business and the Architect
    get exactly what the Developer has - `file_editor` in the registry AND the allowlist, and a
    workspace jail instead of `workspace=None` - so their edits are auto-permitted inside the
    run workspace and refused outside it, which is what `--permission-mode acceptEdits` means
    to the agent arms. Default-off: the product's "an authority role may touch no path" bound
    is suspended only where the harness asks.
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    roles = build_roles(
        settings,
        lorekeeper_tools=[],
        ledger=ledger,
        require_sandbox=False,
        authority_edits=True,
    )
    workspace = Path(ledger["workspace"]).resolve()
    for label, agent in (("business", roles.business), ("architect", roles.architect_design)):
        assert WRITE_TOOL.tool_name in agent.tool_registry.registry, label
        guardrail = _guardrail_of(agent)
        assert WRITE_TOOL.tool_name in guardrail.allowed_tools, label
        assert guardrail.workspace == workspace, label
        guardrail.check_paths(
            {"command": "create", "path": str(workspace / "a.py"), "file_text": "x"}
        )
        with pytest.raises(GuardrailViolation, match="outside the run workspace"):
            guardrail.check_paths({"command": "create", "path": "/etc/passwd", "file_text": "x"})

    # And without the flag, the shipped bound stands: no tool, no name, no path at all.
    shipped = implementing.roles
    for label, agent in (
        ("business", shipped.business),
        ("architect", shipped.architect_design),
    ):
        assert WRITE_TOOL.tool_name not in agent.tool_registry.registry, label
        assert WRITE_TOOL.tool_name not in _guardrail_of(agent).allowed_tools, label
        assert _guardrail_of(agent).workspace is None, label


def test_soft_guardrails_reach_the_authority_roles_and_the_developer_family_is_soft_on_its_own(
    tmp_path: Path, implementing: Built
) -> None:
    """`soft_guardrails=True` (the acceptEdits parity's failure semantics): Business and the
    Architect get `Guardrail(soft=True)` - a jail refusal returns to the model as a cancelled tool call
    instead of ending the run, which is what a CLI arm gets from a denied edit under `acceptEdits` - and
    **unbounded** (`max_soft_refusals is None`), as a CLI arm's denied edits are. Default off: the
    shipped authority roles still halt, which is the traceability invariant.

    The whole Developer family - the whole-run Developer, each
    story child, the integration pass - is soft and **bounded** by `Settings.max_soft_refusals` whatever
    the flag says: a child that loops on refused
    commands spends its attempt one turn at a time, not the trial. The flag decides the authority roles
    alone.
    """
    settings, ledger = _run(tmp_path, implement_code=True)
    soft = build_roles(
        settings,
        lorekeeper_tools=[],
        ledger=ledger,
        require_sandbox=False,
        soft_guardrails=True,
    )
    for label, agent in (
        ("business", soft.business),
        ("architect", soft.architect_design),
    ):
        assert _guardrail_of(agent).soft is True, label
        assert _guardrail_of(agent).max_soft_refusals is None, f"{label}: the parity is unbounded"
    shipped = implementing.roles
    assert implementing.settings.max_soft_refusals == settings.max_soft_refusals
    for label, agent in (
        ("business", shipped.business),
        ("architect", shipped.architect_design),
    ):
        assert _guardrail_of(agent).soft is False, label
    for built in (soft, shipped):
        for label, agent in (
            ("developer", built.developer),
            ("developer[S-1]", built.developer_factory("S-1")),
            ("integration", built.integration),
        ):
            guard = _guardrail_of(agent)
            assert guard.soft is True, f"{label} is soft on its own (AA-293/AA-299)"
            assert guard.max_soft_refusals == settings.max_soft_refusals, label


def test_extra_read_only_tools_exempt_named_tools_from_the_path_jail_in_every_role(
    tmp_path: Path, implementing: Built
) -> None:
    """`extra_read_only_tools`: the harness's other MCP servers' tools are remote
    lookups like Lorekeeper's, so their names may be exempted from the path jail - in every
    role, by name only. Off by default: no role's `read_only_tools` carries an `mcp__` name."""
    settings, ledger = _run(tmp_path, implement_code=True)
    roles = build_roles(
        settings,
        lorekeeper_tools=[],
        ledger=ledger,
        require_sandbox=False,
        extra_role_tools=[_lk_tool("mcp__demo__search")],
        extra_read_only_tools=["mcp__demo__search"],
    )
    default = implementing.roles
    for label, agent, plain in (
        ("business", roles.business, default.business),
        ("architect", roles.architect_design, default.architect_design),
        ("developer", roles.developer, default.developer),
        ("executer", roles.integration, default.integration),
    ):
        assert agent is not None and plain is not None, label
        guardrail = _guardrail_of(agent)
        assert "mcp__demo__search" in guardrail.allowed_tools, label
        assert "mcp__demo__search" in guardrail.read_only_tools, label
        assert not any(n.startswith("mcp__") for n in _guardrail_of(plain).read_only_tools), label


def test_the_prompt_preamble_seam_is_off_by_default_and_prepends_when_set(
    implementing: Built,
) -> None:
    """`system_prompt_preamble`: the benchmark's Lorekeeper-first rule reaches every
    arm-X role as a prompt preamble. Off by default - a build that does not name it produces the
    prompts without it, byte for byte - and when set every role's prompt starts with it, the
    role's own prompt following unchanged after a blank line."""
    settings, ledger, default = implementing
    explicit = build_roles(
        settings,
        lorekeeper_tools=[],
        ledger=ledger,
        require_sandbox=False,
        system_prompt_preamble="",
    )
    rule = "Consult Lorekeeper first."
    ruled = build_roles(
        settings,
        lorekeeper_tools=[],
        ledger=ledger,
        require_sandbox=False,
        system_prompt_preamble=rule,
    )
    for label, d_agent, e_agent, r_agent in (
        ("business", default.business, explicit.business, ruled.business),
        ("architect", default.architect_design, explicit.architect_design, ruled.architect_design),
        ("developer", default.developer, explicit.developer, ruled.developer),
        ("executer", default.integration, explicit.integration, ruled.integration),
    ):
        assert d_agent is not None and e_agent is not None and r_agent is not None, label
        base = d_agent.system_prompt or ""
        assert base == (e_agent.system_prompt or ""), label
        assert not base.startswith(rule), label
        assert (r_agent.system_prompt or "") == f"{rule}\n\n{base}", label


# --- ContextBounder: one per role Agent, enabled by Settings.bound_context ------------------------


def test_every_role_agent_carries_one_context_bounder(
    implementing: Built, slices: Slices, tmp_path: Path
) -> None:
    """Every role — the four and each fan-out child — gets exactly one `ContextBounder`, labelled.

    It observes `AfterToolCallEvent`, which `RoleActivityRecorder` also observes (to count and to record
    `ok`), so its position relative to the recorder is not load-bearing the way recorder-before-Guardrail
    is; what is load-bearing is that a role without one keeps every tool result at full size, which is
    what the hook exists to cut. `enabled` follows `Settings.bound_context`, so a
    harness trial with `AA_BOUND_CONTEXT=false` builds the same roles with the hook inert.
    """
    from dataclasses import replace

    from strands.hooks import AfterToolCallEvent

    from autonomous_agent.context_hook import ContextBounder

    roles = implementing.roles
    for label, agent in (
        ("business", roles.business),
        ("architect_design", roles.architect_design),
        ("developer", roles.developer),
        (INTEGRATION_LABEL, roles.integration),
    ):
        bounders = _hook_providers(agent, AfterToolCallEvent, ContextBounder)
        assert [b.role for b in bounders] == [label], label
        assert bounders[0].enabled is True
        assert bounders[0].ledger is implementing.ledger
    child = _hook_providers(slices.child, AfterToolCallEvent, ContextBounder)
    assert [b.role for b in child] == ["developer[S1]"]
    settings, ledger = _run(tmp_path, implement_code=False)
    off = build_roles(
        replace(settings, bound_context=False),
        lorekeeper_tools=[],
        ledger=ledger,
        require_sandbox=False,
    )
    for agent in (off.business, off.architect_design, off.developer):
        (bounder,) = _hook_providers(agent, AfterToolCallEvent, ContextBounder)
        assert bounder.enabled is False


# --- the test preflight -----------------------------------------------------------------------------


def test_an_implementing_build_carries_the_preflight_agent(
    implementing: Built, plan_only: Built, tmp_path: Path
) -> None:
    """`RoleNodes.test_preflight` is the runner around one more Developer-family instance:
    the Developer's model tier and retry bound, the sandbox tools only,
    `PreflightReport` as its output, recording under `developer[test_preflight]` so every per-role
    reader folds it into the Developer's figures."""
    from autonomous_agent.guardrails.hooks import Guardrail
    from autonomous_agent.nodes.test_preflight import (
        TEST_PREFLIGHT_LABEL,
        TEST_PREFLIGHT_PROMPT,
        PreflightReport,
        TestPreflight,
    )

    runner = implementing.roles.test_preflight
    assert isinstance(runner, TestPreflight)
    agent = runner.agent
    assert agent.name == TEST_PREFLIGHT_LABEL == "developer[test_preflight]"
    assert "i" in str(agent.model.config), "the Developer's tier (its own BedrockModel)"
    assert agent._default_structured_output_model is PreflightReport
    assert agent.system_prompt.endswith(TEST_PREFLIGHT_PROMPT)
    assert "mvn" in TEST_PREFLIGHT_PROMPT and "Change no file" in TEST_PREFLIGHT_PROMPT
    # No Lorekeeper tool, no write tool: whatever the sandbox vends and nothing else (the test build
    # waives the sandbox, so here that is nothing at all).
    assert set(agent.tool_names) <= set(SANDBOX_TOOLS)
    guards = _hook_providers(agent, BeforeToolCallEvent, Guardrail)
    assert len(guards) == 1, "one Guardrail on the preflight instance"
    guard = guards[0]
    assert guard.role == TEST_PREFLIGHT_LABEL
    assert set(SANDBOX_TOOLS) <= guard.allowed_tools, "the shell tools, admitted by name"
    assert not (guard.allowed_tools & set(LOREKEEPER_READ_TOOLS)), "no Lorekeeper tool"
    assert PreflightReport.__name__ in guard.output_tools, "its own structured-output tool"
    assert runner.workspace == Path(implementing.ledger["workspace"])
    # Plan-only: no Executer, no preflight. And the switch off: an implementing build without one.
    assert plan_only.roles.test_preflight is None
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="1", AA_TEST_PREFLIGHT="false")
    off = build_roles(
        settings, lorekeeper_tools=[], ledger=new_run(settings, "off"), require_sandbox=False
    )
    assert off.integration is not None and off.test_preflight is None


# --- One Developer role — stories, then integration -------------------------------------------------


def test_build_roles_yields_no_executer_and_the_integration_pass_is_the_developer_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """There is no Executer role. `RoleNodes.integration` is the Developer construction run once
    over the whole tree: label `developer[integration]`, the Developer's Lorekeeper subset plus the
    write tool, the shared and blast-radius tools, the two sandbox tools as `container_tools`, a soft
    guard bounded by `Settings.max_soft_refusals`, the Developer's model tier and retry bound, and
    `IntegrationReport` as its output tool. No vocabulary carries an Executer role name."""
    from autonomous_agent.config import DEFAULT_ROLE_IMAGES, INTEGRATION_LABEL
    from autonomous_agent.roles.factory import integration_brief

    assert "executer" not in ROLE_TIERS and "executer" not in ROLE_OUTPUT_MODELS
    assert "executer" not in DEFAULT_ROLE_IMAGES
    assert not hasattr(factory, "_executer_git_rule") and not hasattr(factory, "_executer_sandbox")
    settings, ledger = _run(tmp_path, implement_code=True)
    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, sandbox=_docker_sandbox())
    assert not hasattr(roles, "executer")
    integration = roles.integration
    assert integration is not None and integration.name == INTEGRATION_LABEL
    assert "i" in str(integration.model.config), "the Developer's tier"
    assert integration._default_structured_output_model is IntegrationReport
    assert set(SANDBOX_TOOLS) <= set(integration.tool_names)
    assert WRITE_TOOL.tool_name in integration.tool_names
    assert set(SHARED_TOOLS) <= set(integration.tool_names)
    guard = _guardrail_of(integration)
    assert guard.role == INTEGRATION_LABEL
    assert guard.container_tools == set(SANDBOX_TOOLS)
    assert guard.soft is True and guard.max_soft_refusals == settings.max_soft_refusals
    assert guard.ledger is ledger
    assert IntegrationReport.__name__ in guard.output_tools
    assert guard.workspace == Path(ledger["workspace"]).resolve(), "the write tool's jail"
    assert guard.container_anchor == SANDBOX_WORKING_DIR, "a relative container path anchors there"
    prompt = integration.system_prompt or ""
    assert prompt == integration_brief(settings.max_soft_refusals)
    assert "Authoring guidance" not in prompt
    assert "build and test the generated MVP inside the sandbox" in prompt
    assert isinstance(integration._retry_strategy, TransientModelRetry)
    assert integration._retry_strategy.role == INTEGRATION_LABEL
    assert _hook_providers(integration, BeforeInvocationEvent, NodeInputRecorder) == []


def test_a_story_child_holds_the_sandbox_tools_as_container_tools_and_a_soft_bounded_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every story child (and the whole-run Developer) is built with the run's sandbox, so it
    holds `sandbox_shell` and `sandbox_file_editor` as `container_tools` beside `file_editor`, and its
    guard is soft and bounded. A plan-only build hands
    no sandbox to anyone and keeps every Developer without a shell."""
    settings, ledger = _run(tmp_path, implement_code=True)
    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    injected = _docker_sandbox()
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, sandbox=injected)
    for label, agent in (
        ("developer", roles.developer),
        ("developer[S-1]", roles.developer_factory("S-1")),
    ):
        assert agent.name == label
        assert agent.sandbox is injected or getattr(agent.sandbox, "inner", None) is injected, label
        assert set(SANDBOX_TOOLS) <= set(agent.tool_names), label
        assert WRITE_TOOL.tool_name in agent.tool_names, label
        guard = _guardrail_of(agent)
        assert set(SANDBOX_TOOLS) <= guard.allowed_tools, label
        assert guard.container_tools == set(SANDBOX_TOOLS), label
        assert guard.container_anchor == SANDBOX_WORKING_DIR, label
        assert guard.soft is True and guard.max_soft_refusals == settings.max_soft_refusals, label
        assert guard.check_call("sandbox_shell", {"command": "mvn -o -q -pl ts-x -am test"}) == {
            "command": "mvn -o -q -pl ts-x -am test"
        }
    plan_settings, plan_ledger = _run(tmp_path / "plan", implement_code=False)
    plan = build_roles(plan_settings, lorekeeper_tools=[], ledger=plan_ledger, sandbox=injected)
    for agent in (plan.developer, plan.developer_factory("S-1")):
        assert not set(SANDBOX_TOOLS) & set(agent.tool_names), "a plan-only run builds nothing"
        assert _guardrail_of(agent).container_tools == set()
    assert plan.integration is None


def test_the_run_section_states_the_four_steps_and_the_shared_tree_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The implementing run section carries the four steps (implement, build and test the
    changed modules with `mvn -o -q -pl <module> -am test` before ticking a test task, read the output
    and fix what you broke - repairing a preflight failure only when related, said so - and write the
    summary), the four nevers, Maven output under `/tmp/<story>/`, and the one shared tree rule
    (`implementer_tree_rule`) that the integration brief carries too; the plan-only section has none
    of it, and a Developer built without a shell is not promised one."""
    from autonomous_agent.roles.factory import implementer_tree_rule, integration_brief

    rule = implementer_tree_rule(2)
    assert "Never rewind the working tree" in rule and "refusal 2 of 2" in rule
    assert "`git show HEAD:<path>`" in rule and "already in your input" in rule
    assert "PREFLIGHT_FAILED_TESTS" in rule
    assert rule in integration_brief(2)
    settings, ledger = _run(tmp_path, implement_code=True)
    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, sandbox=_docker_sandbox())
    child = roles.developer_factory("S-7").system_prompt or ""
    assert implementer_tree_rule(settings.max_soft_refusals) in child
    for step in (
        "Implement",
        "build and run the tests of the modules you changed",
        "fix what you broke",
        "summary",
    ):
        assert step in child, step
    assert "mvn -o -q -pl <module> -am test" in child
    assert "/tmp/S-7/" in child
    assert "only when it is related to your change" in child
    assert "never the whole tree" in child.lower() or "Never build the whole tree" in child
    assert "full test command" in child and "another story's module" in child
    assert "integration pass" in child
    whole = roles.developer.system_prompt or ""
    assert "mvn -o -q -pl <module> -am test" in whole and "/tmp/developer/" in whole
    # Without a sandbox (the dry run, `--no-sandbox`) the shell is not promised.
    monkeypatch.undo()
    dry = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False)
    assert "sandbox_shell" not in (dry.developer_factory("S-7").system_prompt or "")
    assert implementer_tree_rule(settings.max_soft_refusals) in (dry.developer.system_prompt or "")
    plan_only = factory._developer_run_section(None, False, max_soft_refusals=3, shell=False)
    assert "mvn" not in plan_only and "Never rewind" not in plan_only


def _settings_events(ledger: dict[str, Any], label: str) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)
        if e.get("node") == "role" and e.get("phase") == "settings" and e.get("role") == label
    ]


def _run_recorder(agent: Any) -> None:
    """Fire the agent's `RoleSettingsRecorder` as its first model call would (a fake event, as
    `test_history.py` drives `RoleHistoryRepair`: a `BeforeModelCallEvent` needs a real `Agent`)."""
    from types import SimpleNamespace

    from autonomous_agent.role_settings import RoleSettingsRecorder

    recorders = [
        provider
        for entry in agent.hooks._registered_callbacks.get(BeforeModelCallEvent, [])
        if isinstance(provider := getattr(entry.callback, "__self__", None), RoleSettingsRecorder)
    ]
    assert len(recorders) == 1, (agent.name, recorders)
    recorders[0]._before_model_call(SimpleNamespace())


def test_every_role_that_runs_records_its_settings(tmp_path: Path) -> None:
    """One `role`/`settings` trace event per agent that **ran**, written by the `RoleSettingsRecorder`
    hook on its first model call (every container builds every role, so construction writes none).

    The event names the budget each agent ran with - `model_id`, `effort`, `max_tokens`,
    `read_timeout`, `thinking_display` - from the same `RoleModel` the `BedrockModel` was constructed
    from (`Settings.built_model`), so the record states the budget a run had. Building
    writes nothing; a fan-out child and a detail-segment Architect carry their own recorder, under
    their own labels; a second call writes nothing more.
    """
    settings, ledger, roles = _build(tmp_path, implement_code=False)
    assert _settings_events(ledger, "business") == [], "built, not run: no event (AA-466)"
    for role in ROLE_TIERS:
        _run_recorder(getattr(roles, role))
        _run_recorder(getattr(roles, role))  # the second call writes nothing more
        events = _settings_events(ledger, role)
        assert len(events) == 1, (role, events)
        model = settings.built_model(role)
        assert events[0] == {
            "node": "role",
            "phase": "settings",
            "role": role,
            "model_id": model.id,
            "effort": model.effort,
            "effort_note": model.effort_note,
            "max_tokens": model.max_tokens,
            "max_tokens_note": model.max_tokens_note,
            "read_timeout": model.read_timeout,
            "thinking_display": model.thinking_display,
            "thinking_note": model.thinking_note,
            "context_clear_at": settings.child_context_clear_at,
            "context_keep_turns": settings.child_context_keep_turns,
            # The retry budgets and their waits.
            **retry_budget_record(model.retry_attempts, model.service_retry_attempts),
            # The tool fields; this recorder is fired without an agent to read.
            "tools_held": None,
            "tool_definition_chars": None,
            "tools_withheld": [],
            "tools_withheld_chars": 0,
            "role_tools_chars": None,
            # What the role's fallback guidelines left out of its steering file.
            **factory.fallback_facts(role, factory.toolchain_for(settings.toolchain)),
        }
        # The default budget is the role's `ROLE_EFFORT_DEFAULTS` entry, or unset.
        assert events[0]["effort"] == ROLE_EFFORT_DEFAULTS.get(role, ""), "the default budget"
        assert events[0]["context_clear_at"] == 0, "clearing is off by default (AA-452)"
        assert events[0]["context_keep_turns"] == 8

    child_agent = roles.developer_factory("S-450")
    child_label = child_agent.name
    assert child_label == "developer[S-450]"
    assert _settings_events(ledger, child_label) == []
    _run_recorder(child_agent)
    (child,) = _settings_events(ledger, child_label)
    assert child["model_id"] == settings.built_model("developer").id
    assert child["max_tokens"] == settings.built_model("developer").max_tokens

    segment_agent = roles.architect_segment_factory(450)
    _run_recorder(segment_agent)
    (segment,) = _settings_events(ledger, segment_agent.name)
    assert segment["read_timeout"] == settings.built_model("architect_design").read_timeout


def test_a_set_effort_reaches_the_settings_event(tmp_path: Path) -> None:
    """The per-role variable is what the event reports, for that role and not its neighbours."""
    settings = _settings(tmp_path, AA_EFFORT_ARCHITECT_DESIGN="medium")
    ledger = new_run(settings, "r-effort")
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False)
    _run_recorder(roles.architect_design)
    _run_recorder(roles.business)
    (architect,) = _settings_events(ledger, "architect_design")
    assert architect["effort"] == "medium"
    (business,) = _settings_events(ledger, "business")
    # Business's own role default (`medium`), not the Architect's variable.
    assert business["effort"] == "medium"


# --- ContextWindow: fan-out children only, after RoleHistoryRepair ----------------------------------


def test_only_fan_out_children_carry_the_context_window_after_the_repair(
    implementing: Built, slices: Slices, tmp_path: Path
) -> None:
    """A Developer built with a story carries one `ContextWindow` on `BeforeModelCallEvent`, registered
    **after** its `RoleHistoryRepair` so the repair reads the history first; the single Developer, the
    integration pass, the test preflight and the authority roles carry none. The hook takes the two
    run-wide values from `Settings` (off by default), and a set threshold reaches both the hook and the
    child's `role`/`settings` event once the agent runs.
    """
    from autonomous_agent.context_window import ContextWindow
    from autonomous_agent.nodes.test_preflight import TEST_PREFLIGHT_LABEL

    before = [
        provider
        for entry in slices.child.hooks._registered_callbacks.get(  # type: ignore[attr-defined]
            BeforeModelCallEvent, []
        )
        if isinstance(
            provider := getattr(entry.callback, "__self__", None),
            RoleHistoryRepair | ContextWindow,
        )
    ]
    assert [type(p) for p in before] == [RoleHistoryRepair, ContextWindow]
    window = before[1]
    assert isinstance(window, ContextWindow)
    assert window.role == "developer[S1]"
    assert window.ledger is slices.ledger
    assert (
        (window.clear_at, window.keep_turns)
        == (
            slices.settings.child_context_clear_at,
            slices.settings.child_context_keep_turns,
        )
        == (0, 8)
    )

    roles = implementing.roles
    for label, agent in (
        ("business", roles.business),
        ("architect_design", roles.architect_design),
        ("developer", roles.developer),
        (INTEGRATION_LABEL, roles.integration),
        (TEST_PREFLIGHT_LABEL, roles.test_preflight.agent),
    ):
        assert _hook_providers(agent, BeforeModelCallEvent, ContextWindow) == [], label
        assert len(_hook_providers(agent, BeforeModelCallEvent, RoleHistoryRepair)) == 1, label
    assert _hook_providers(slices.whole, BeforeModelCallEvent, ContextWindow) == []

    settings = _settings(
        tmp_path, AA_CHILD_CONTEXT_CLEAR_AT="100000", AA_CHILD_CONTEXT_KEEP_TURNS="4"
    )
    ledger = new_run(settings, "r-context-window")
    built = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False)
    child = built.developer_factory("S-452")
    (window,) = _hook_providers(child, BeforeModelCallEvent, ContextWindow)
    assert (window.clear_at, window.keep_turns) == (100_000, 4)
    _run_recorder(child)  # the event is the first model call's, not construction's
    (event,) = _settings_events(ledger, "developer[S-452]")
    assert (event["context_clear_at"], event["context_keep_turns"]) == (100_000, 4)
    _run_recorder(built.business)
    (business,) = _settings_events(ledger, "business")
    assert (business["context_clear_at"], business["context_keep_turns"]) == (100_000, 4)
    assert _hook_providers(built.business, BeforeModelCallEvent, ContextWindow) == []
