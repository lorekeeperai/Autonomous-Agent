"""`roles/factory.py`: the researcher factory, its prompts, and the two roles' `dispatch_research`.

The role half of distributed research. `test_research_digest.py` drives the
leaf and `test_research_dispatch.py` the engine; what is driven here is the wiring `build_roles` does
with them and the Agent `research_factory` builds - the two places a paid run meets this feature.

**Two dispatching roles.** `research_factory`
takes the `family` a researcher's spend folds to and the `prompt` file it reads, and `build_roles` wires
the tool twice under the one switch: the Architect's researchers hold the eight read tools and
`architect_research.md`, the Business Agent's hold its own five discovery tools and `business_research.md`
(a researcher is the dispatching role asking a question in a fresh
conversation, so it holds that role's scope and no wider). The Developer and the Executer hold
nothing; with the switch off both dispatching roles are built without the tool and its section.

**The switch is pinned in both directions in every test.** `Settings.distributed_research` defaults on,
so a test that read the default would be asserting the default and not the wiring; `AA_DISTRIBUTED_RESEARCH`
is passed explicitly, and the off-shape is compared against the role's own composition
(`_authoring_prompt(role)` and its Lorekeeper names) rather than against a recorded string, so the
byte-identity claim survives an edit to the prompt file.

**Every Lorekeeper tool here is a `@tool` stand-in**, because the assertions read the Agent's own
`tool_registry` and a bare `SimpleNamespace` never registers. The researcher `build_roles` hands each tool
is recovered by intercepting `build_dispatch_research` at the module attribute the factory calls it
through - one capture per dispatching role, told apart by the `role=` it was built with - so the "nothing
else" claim is made about the closures the product wires and not about a second call with arguments this
file chose.

**Bounds.** No provider, no Lorekeeper, no model call: `BedrockModel` objects are built (that is the
~1 s per role `test_roles.py` measures) and never invoked. What a researcher does with a question is
unmeasured here.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from strands import Agent
from strands import tool as strands_tool
from strands.hooks import (
    AfterToolCallEvent,
    BeforeInvocationEvent,
    BeforeModelCallEvent,
    BeforeToolCallEvent,
)

from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.config import Settings, role_family
from autonomous_agent.context_hook import ContextBounder
from autonomous_agent.grounding.lorekeeper import (
    AUTHORITY_TOOLS,
    IMPLEMENTER_TOOLS,
    LOREKEEPER_READ_TOOLS,
)
from autonomous_agent.grounding.research import (
    BUSINESS_RESEARCH_ROLE,
    NOTES_BUDGET_CHARS,
    NOTES_BUDGET_TOKENS,
    RESEARCH_ROLE,
    RESEARCH_TOOL,
    ResearchDigest,
    research_label,
    research_role,
)
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation
from autonomous_agent.handoffs import NodeInputRecorder
from autonomous_agent.history import RoleHistoryRepair
from autonomous_agent.ledger import RunLedger, new_run
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import (
    BUSINESS_RESEARCH_PROMPT,
    RESEARCH_PROMPT,
    ROLE_WITHHELD_TOOLS,
    WRITE_TOOL,
    _architect_research_section,
    _business_research_section,
    build_roles,
    load_prompt,
    research_factory,
)
from autonomous_agent.roles.retry import TransientModelRetry
from autonomous_agent.shared_workspace import SHARED_TOOLS
from tests.unit import test_blast_radius

pytestmark = pytest.mark.unit

HEADING = "## Distributed research"
#: The two sections' full headings: each names what its role's research is *for*.
ARCHITECT_HEADING = "## Distributed research — how the blast-radius trace is run"
BUSINESS_HEADING = "## Distributed research — how the grounding is run"

#: The four traversal tools the Architect's researcher prompt routes through, and the only Lorekeeper
#: names it may cite.
ROUTE = frozenset({"search_code", "trace_dependencies", "find_call_chain", "get_file_components"})
#: The Business researcher's route is its whole scope: the five discovery tools, every one named.
# `space_blast_radius` is held (scope) but the prompts route
# through the product wrapper `blast_radius_of`, which fetches, caches and aggregates it — so the raw
# name is not part of the route a prompt must cite (test_space_blast_radius pins the wrapper sentence).
DISCOVERY = frozenset(IMPLEMENTER_TOOLS) - {"space_blast_radius"}

#: The whole advertised surface: the eight reads plus the two document tools the scopes drop.
ADVERTISED = sorted(LOREKEEPER_READ_TOOLS | {"search_docs", "get_document"})


# --- the harness --------------------------------------------------------------------------------


def _settings(tmp_path: Path, **extra: str) -> Settings:
    """Both configuration sources pinned, so the checkout's own `autonomous_agent.toml` decides nothing.

    `AA_DISTRIBUTED_RESEARCH` is *not* pinned here on purpose: every test passes it through `extra`, in
    the direction it is about, so no assertion below reads the default.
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
            **extra,
        }
    )


def _lk_tool(name: str) -> Any:
    """One Lorekeeper-shaped tool that really registers on an Agent."""

    @strands_tool(name=name)
    def _impl(query: str) -> str:
        return "ok"

    return _impl


def _eight() -> list[Any]:
    return [_lk_tool(name) for name in sorted(LOREKEEPER_READ_TOOLS)]


def _five() -> list[Any]:
    """The Business Agent's own Lorekeeper scope: the five discovery tools."""
    return [_lk_tool(name) for name in sorted(IMPLEMENTER_TOOLS)]


def _rule(text: str, number: int) -> str:
    """Rule `number` of a prompt's `## Rules you may not break`: from `<n>. ` to the next numbered rule."""
    rules = text[text.index("## Rules you may not break") :]
    match = re.search(
        rf"^{number}\. (.*?)(?=^\d+\. |^## |\Z)", rules, flags=re.MULTILINE | re.DOTALL
    )
    assert match is not None, f"no rule {number} in the prompt"
    return match.group(1)


def _sample_extra_tool() -> Any:
    """A caller-injected capability, shaped like the harness's (`test_roles._sample_extra_tool`)."""

    @strands_tool(name="clone_repository")
    def clone_repository_impl(service: str, path: str) -> str:
        """Fetch a repository into the workspace."""
        return f"{service} -> {path}"

    return clone_repository_impl


def _hook_providers(agent: Agent, event: type, kind: type) -> list[Any]:
    """The hook providers of one kind an Agent was built with, in registration order.

    The SDK keeps providers only as bound callbacks in a private registry (`test_roles._hook_providers`,
    copied rather than imported so this file's meaning does not move with that one's).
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


class Built(NamedTuple):
    settings: Settings
    ledger: RunLedger
    roles: Any


def _build(tmp_path: Path, *, switch: str, implement_code: bool = False, **kwargs: Any) -> Built:
    settings = _settings(
        tmp_path,
        AA_DISTRIBUTED_RESEARCH=switch,
        AA_IMPLEMENT_CODE="1" if implement_code else "0",
    )
    ledger = new_run(settings, f"research-role-{switch}")
    roles = build_roles(
        settings,
        lorekeeper_tools=kwargs.pop("lorekeeper_tools", _eight()),
        ledger=ledger,
        require_sandbox=False,
        **kwargs,
    )
    return Built(settings, ledger, roles)


# Module-scoped for the reason `test_roles.plan_only` is: each `build_roles` constructs one
# `BedrockModel` per role at ~1 s each, and the tests that share these only read the wiring.


@pytest.fixture(scope="module")
def switched_on(tmp_path_factory: pytest.TempPathFactory) -> Built:
    """An implementing build with the switch on: four roles, the eight read tools advertised."""
    return _build(tmp_path_factory.mktemp("research-on"), switch="1", implement_code=True)


@pytest.fixture(scope="module")
def switched_off(tmp_path_factory: pytest.TempPathFactory) -> Built:
    """The same build with the switch off."""
    return _build(tmp_path_factory.mktemp("research-off"), switch="0", implement_code=True)


# --- the Architect ------------------------------------------------------------------------------


def test_the_architect_holds_dispatch_research_only_when_the_switch_is_on(
    switched_on: Built, switched_off: Built
) -> None:
    """The tool is admitted and path-exempt for the Architect; off is byte-identical.

    Both halves of the allowlist are asserted through the real `Guardrail`: a name outside the
    allowlist is refused, and so is a path-shaped string inside a non-path argument of an authority
    role - `workspace=None`, so every path refuses. A research question that names a file is exactly
    that string, so the `check_call` below carries one.

    The Business Agent holds the tool too
    (`test_the_business_agent_holds_dispatch_research_only_when_the_switch_is_on`); the roles
    that must not move with the switch are the Developer and the Executer.
    """
    architect = switched_on.roles.architect_design
    assert RESEARCH_TOOL in architect.tool_registry.registry
    guard = _guardrail_of(architect)
    guard.check_tool_name(RESEARCH_TOOL)  # must not raise
    assert RESEARCH_TOOL in guard.read_only_tools, "a query naming a path would otherwise refuse"
    assert guard.workspace is None, "the Architect still may touch no path"
    queries = {"queries": ["trace ts-order-service/src/A.java upstream and name what breaks"]}
    assert guard.check_call(RESEARCH_TOOL, queries) == queries

    executer = switched_on.roles.integration
    assert executer is not None, "this build implements code, so the Executer was built"
    for label, agent in (
        ("developer", switched_on.roles.developer),
        ("executer", executer),
    ):
        assert RESEARCH_TOOL not in agent.tool_registry.registry, label
        with pytest.raises(GuardrailViolation, match="not permitted"):
            _guardrail_of(agent).check_tool_name(RESEARCH_TOOL)

    # Off: the Architect without research, reconstructed from its composition -
    # `_preamble_text("")` is empty, so the prompt is `_authoring_prompt` alone - and from the
    # Lorekeeper names it is handed.
    off = switched_off.roles.architect_design
    # Plus the three shared tools, which every authoring role
    # holds whichever way this switch is set - `test_roles` pins who holds them and who does not.
    assert set(off.tool_registry.registry) == set(LOREKEEPER_READ_TOOLS) | set(SHARED_TOOLS)
    assert off.system_prompt == factory._authoring_prompt(
        "architect_design", toolchain=factory.MAVEN
    )
    assert HEADING not in off.system_prompt
    off_guard = _guardrail_of(off)
    assert RESEARCH_TOOL not in off_guard.allowed_tools
    assert RESEARCH_TOOL not in off_guard.read_only_tools
    with pytest.raises(GuardrailViolation, match="not permitted"):
        off_guard.check_tool_name(RESEARCH_TOOL)

    # And on is off plus exactly the one tool, the one name and the one section.
    assert set(architect.tool_registry.registry) == set(off.tool_registry.registry) | {
        RESEARCH_TOOL
    }
    assert guard.allowed_tools == off_guard.allowed_tools | {RESEARCH_TOOL}
    assert guard.read_only_tools == off_guard.read_only_tools | {RESEARCH_TOOL}
    assert architect.system_prompt == factory._authoring_prompt(
        "architect_design", between=_architect_research_section(), toolchain=factory.MAVEN
    ), "on = the role file, the rule, then the guidance (AA-170)"

    # The non-dispatching roles do not move with the switch. The two builds have two run directories,
    # and the Developer's run section names its workspace, so that path is normalised before comparing.
    def _portable(built: Built, agent: Any) -> str:
        workspace = str(Path(built.ledger["workspace"]).resolve())
        return str(agent.system_prompt).replace(workspace, "<workspace>")

    for label, on_agent, off_agent in (
        ("developer", switched_on.roles.developer, switched_off.roles.developer),
        ("executer", executer, switched_off.roles.integration),
    ):
        assert _portable(switched_on, on_agent) == _portable(switched_off, off_agent), label
        assert set(on_agent.tool_registry.registry) == set(off_agent.tool_registry.registry), label


def test_the_architect_prompt_section_names_the_tool_and_the_overlap_rule(
    switched_on: Built,
) -> None:
    """One section, **between** the role file
    and the authoring guidance - beside the blast-radius step it qualifies, not after ~4,000 tokens of
    steering file - worded as a rule: appended after the guidance and phrased as a preference, a
    section is easily ignored.
    """
    prompt = switched_on.roles.architect_design.system_prompt
    assert prompt.count(HEADING) == 1
    # Rendered: the `{{shape_*}}` placeholders filled.
    role_file = factory.fill_shape_limits(load_prompt("architect_design"))
    assert prompt.startswith(role_file), "the role file comes first, unchanged"
    guidance_at = prompt.index("# Authoring guidance for")
    assert (
        len(role_file) < prompt.index(HEADING) < guidance_at
    ), "beside the step, before the guidance"
    assert prompt == factory._authoring_prompt(
        "architect_design", between=_architect_research_section(), toolchain=factory.MAVEN
    ), "composed in the one place a role prompt is composed"
    section = prompt[prompt.index(HEADING) : guidance_at].strip()
    assert section == _architect_research_section().strip(), "the section is the function's text"

    collapsed = " ".join(section.split())
    for needle in (
        "`dispatch_research`",
        "`overlap`",
        "`blast_radius",
        "`failed`",
        "`changed`",
        "`trace_dependencies`",
        "`find_call_chain`",
        "`get_file_components`",
    ):
        assert needle in collapsed, f"the section must name {needle}"
    assert "do not" in collapsed.lower(), "a rule, not a preference"
    assert "one `dispatch_research` call" in collapsed, "two or more traces go in one call"
    assert (
        "`depends_on`" in collapsed
    ), "the overlap rule names the two ways to carry a shared resource"
    assert "did not trace" in collapsed, "a failed job's query is the Architect's to trace or drop"
    assert len(section.strip().splitlines()) <= 20, "a section a model skims is no section"

    assert (
        HEADING not in role_file
    ), "the file carries the pointer, the composition carries the section"


def test_the_blast_radius_step_points_at_the_tool_and_stays_bounded() -> None:
    """The step itself names `dispatch_research` (true in both configurations: the sentence is
    conditional on the tool being among the Architect's tools) and keeps `test_blast_radius.py`'s
    25-line bound and its required names."""
    step = test_blast_radius._section(load_prompt("architect_design"))
    assert "`dispatch_research`" in step, "step 1 points at the tool"
    assert "Distributed research" in step, "and at the section that carries the rule"
    test_blast_radius.test_the_step_is_concise()
    test_blast_radius.test_the_step_names_only_tools_the_role_holds()
    test_blast_radius.test_both_role_prompts_carry_the_mandatory_blast_radius_step()


# --- the Business Agent ---------------------------------------------------------------------------


def test_the_business_agent_holds_dispatch_research_only_when_the_switch_is_on(
    switched_on: Built, switched_off: Built
) -> None:
    """The second dispatching role - admitted, path-exempt, told; off is byte-identical.

    The same three assertions as the Architect's, for the same reasons (a name outside the allowlist
    is refused; so is a path-shaped string inside a question of a `workspace=None` role). The
    off-shape is the Business Agent's own composition -
    `_authoring_prompt("business")` and `IMPLEMENTER_TOOLS | {"resolve_gap"}` - not a recorded string.
    """
    business = switched_on.roles.business
    assert RESEARCH_TOOL in business.tool_registry.registry
    guard = _guardrail_of(business)
    guard.check_tool_name(RESEARCH_TOOL)  # must not raise
    assert RESEARCH_TOOL in guard.read_only_tools, "a query naming a path would otherwise refuse"
    assert guard.workspace is None, "the Business Agent still may touch no path"
    queries = {"queries": ["what does ts-contacts-service/src/A.java do with a contact limit?"]}
    assert guard.check_call(RESEARCH_TOOL, queries) == queries

    executer = switched_on.roles.integration
    assert executer is not None
    for label, agent in (("developer", switched_on.roles.developer), ("executer", executer)):
        assert RESEARCH_TOOL not in agent.tool_registry.registry, label
        with pytest.raises(GuardrailViolation, match="not permitted"):
            _guardrail_of(agent).check_tool_name(RESEARCH_TOOL)

    # Off: the Business Agent without research - its five discovery tools plus `resolve_gap`,
    # and the role file then the guidance with nothing between.
    off = switched_off.roles.business
    # Plus the three shared tools, as for the Architect above.
    assert set(off.tool_registry.registry) == (
        set(IMPLEMENTER_TOOLS) | {"resolve_gap"} | set(SHARED_TOOLS)
    )
    assert off.system_prompt == factory._authoring_prompt("business")
    assert HEADING not in off.system_prompt
    off_guard = _guardrail_of(off)
    assert RESEARCH_TOOL not in off_guard.allowed_tools
    assert RESEARCH_TOOL not in off_guard.read_only_tools
    with pytest.raises(GuardrailViolation, match="not permitted"):
        off_guard.check_tool_name(RESEARCH_TOOL)

    # And on is off plus exactly the one tool, the one name and the one section.
    assert set(business.tool_registry.registry) == set(off.tool_registry.registry) | {RESEARCH_TOOL}
    assert guard.allowed_tools == off_guard.allowed_tools | {RESEARCH_TOOL}
    assert guard.read_only_tools == off_guard.read_only_tools | {RESEARCH_TOOL}
    assert business.system_prompt == factory._authoring_prompt(
        "business", between=_business_research_section()
    ), "on = the role file, the rule, then the guidance (AA-170's placement)"
    # The scoping is untouched: the tool joins the five, it does not widen them.
    for traversal in LOREKEEPER_READ_TOOLS - IMPLEMENTER_TOOLS:
        assert traversal not in business.tool_registry.registry, traversal
        with pytest.raises(GuardrailViolation, match="not permitted"):
            guard.check_tool_name(traversal)


def test_the_business_prompt_section_is_a_rule_beside_rule_one(switched_on: Built) -> None:
    """One section, **between** `business.md` and the guidance, worded as a rule, ≤ 20 lines.

    Placed where a rule has to sit to be followed (beside the step it qualifies, not
    after ~4,000 tokens of steering file). It says what the digests are to the Business Agent: the ids
    `existing_surfaces` cites, an `overlap` a surface several requirements share, a `gaps` entry a
    `resolve_gap` candidate and never evidence of absence, a digest nothing verified. The Architect's
    prompt and section are re-asserted unchanged, since the two are composed by the same function.
    """
    prompt = switched_on.roles.business.system_prompt
    assert prompt.count(HEADING) == 1
    assert prompt.count(BUSINESS_HEADING) == 1 and ARCHITECT_HEADING not in prompt
    role_file = load_prompt("business")
    assert prompt.startswith(role_file), "the role file comes first, unchanged"
    guidance_at = prompt.index("# Authoring guidance for")
    assert (
        len(role_file) < prompt.index(HEADING) < guidance_at
    ), "beside the rule, before the guidance"
    section = prompt[prompt.index(HEADING) : guidance_at].strip()
    assert section == _business_research_section().strip(), "the section is the function's text"
    assert section.startswith(BUSINESS_HEADING)

    collapsed = " ".join(section.split())
    for needle in (
        "`dispatch_research`",
        "`overlap`",
        "`gaps`",
        "`resolve_gap`",
        "`existing_surfaces`",
        "`search_code`",
        "`get_component`",
        "`logic`",
        "`failed`",
        "`not-started`",
    ):
        assert needle in collapsed, f"the section must name {needle}"
    assert "do not" in collapsed.lower(), "a rule, not a preference"
    assert "one `dispatch_research` call" in collapsed, "two or more questions go in one call"
    assert "not evidence of absence" in collapsed.lower(), "a gap is a question, not an answer"
    assert "verifies nothing" in collapsed, "a digest is a report"
    assert len(section.splitlines()) <= 20, "a section a model skims is no section"
    assert HEADING not in role_file, "the file carries the pointer, the composition the section"
    # It names only tools the Business Agent holds: no traversal tool the five do not include.
    cited = set(re.findall(r"`([a-z_]+)`", section)) & set(ADVERTISED)
    assert cited <= set(IMPLEMENTER_TOOLS), f"names a tool the role does not hold: {cited}"

    # `business.md` rule 1 points at the tool, conditionally, so the sentence is true in both
    # configurations - the Architect's step carries the same shape of pointer.
    rule_one = " ".join(_rule(role_file, 1).split())
    assert "`dispatch_research`" in rule_one, "rule 1 points at the tool"
    assert "Distributed research" in rule_one, "and at the section that carries the rule"
    assert "`dispatch_research`" not in _rule(role_file, 2)
    assert "`dispatch_research`" not in _rule(role_file, 3)

    # The Architect's half did not move.
    architect = switched_on.roles.architect_design.system_prompt
    assert architect == factory._authoring_prompt(
        "architect_design", between=_architect_research_section(), toolchain=factory.MAVEN
    )
    assert architect.count(ARCHITECT_HEADING) == 1 and BUSINESS_HEADING not in architect


# --- the researcher -----------------------------------------------------------------------------


def test_a_researcher_is_a_fresh_agent_with_the_lorekeeper_scope_and_nothing_else(
    tmp_path: Path,
) -> None:
    """`research_factory(...)(job, attempt)` is one fresh Agent per attempt, labelled to fold.

    Everything a researcher must not share with a peer is built inside the closure - the Agent, the
    `BedrockModel`, the `TransientModelRetry` - as in `developer_factory`; the label
    is `architect_design[research-<job>.<attempt>]` so its spend folds to the Architect and a retry does
    not overwrite the first attempt's usage. It holds the Lorekeeper tools handed in, is forced to a
    `ResearchDigest`, and is bounded by the same four hooks in the same order as every role: recorder
    before the Guardrail, or a refused call would go uncounted.
    """
    settings = _settings(tmp_path, AA_DISTRIBUTED_RESEARCH="1", AA_IMPLEMENT_CODE="0")
    ledger = new_run(settings, "researcher")
    build = research_factory(
        settings,
        family="architect_design",
        prompt=RESEARCH_PROMPT,
        lorekeeper_tools=_eight(),
        ledger=ledger,
        read_only_tools=set(LOREKEEPER_READ_TOOLS),
    )

    first = build(2, 1)
    second = build(2, 1)
    assert isinstance(first, Agent) and isinstance(second, Agent)
    assert first is not second
    assert first.model is not second.model, "one BedrockModel per researcher"
    assert first.name == second.name == "architect_design[research-2.1]" == research_label(2, 1)
    assert role_family(first.name) == "architect_design"
    assert build(3, 2).name == "architect_design[research-3.2]"

    assert set(first.tool_registry.registry) == set(LOREKEEPER_READ_TOOLS)
    assert first._default_structured_output_model is ResearchDigest
    assert first.system_prompt == load_prompt(RESEARCH_PROMPT)
    assert "# Authoring guidance" not in first.system_prompt, "it authors no artifact"

    guard = _guardrail_of(first)
    assert guard.role == RESEARCH_ROLE == "architect_research"
    assert guard.workspace is None
    assert guard.read_only_tools == set(LOREKEEPER_READ_TOOLS)
    guard.check_tool_name("ResearchDigest")  # its forced output, delivered as a tool
    for name in LOREKEEPER_READ_TOOLS:
        guard.check_tool_name(name)
    for refused in (WRITE_TOOL.tool_name, "bash", RESEARCH_TOOL):
        with pytest.raises(GuardrailViolation, match=f"not permitted for role {RESEARCH_ROLE}"):
            guard.check_tool_name(refused)
    # A Lorekeeper `file_path` is a graph key, not an access.
    assert guard.check_call("get_file_components", {"file_path": "x/y.java"}) == {
        "file_path": "x/y.java"
    }

    label = first.name
    (recorder,) = _hook_providers(first, BeforeToolCallEvent, RoleActivityRecorder)
    assert recorder.role == label
    (bounder,) = _hook_providers(first, AfterToolCallEvent, ContextBounder)
    assert bounder.role == label and bounder.enabled is settings.bound_context
    (repair,) = _hook_providers(first, BeforeModelCallEvent, RoleHistoryRepair)
    assert repair.role == label
    before_tool = [
        type(getattr(entry.callback, "__self__", None))
        for entry in first.hooks._registered_callbacks[BeforeToolCallEvent]  # type: ignore[attr-defined]
    ]
    assert before_tool.index(RoleActivityRecorder) < before_tool.index(Guardrail)
    assert _hook_providers(first, BeforeInvocationEvent, NodeInputRecorder) == []

    strategy = first._retry_strategy
    assert isinstance(strategy, TransientModelRetry)
    assert strategy.role == label
    assert strategy is not second._retry_strategy
    assert isinstance(second._retry_strategy, TransientModelRetry)


def test_a_business_researcher_holds_the_five_discovery_tools_and_folds_to_business(
    tmp_path: Path,
) -> None:
    """The same factory, three inputs apart - the family, the prompt file and the tools handed in.

    A Business researcher is the Business Agent asking one question in a fresh conversation, so it holds
    that role's Lorekeeper scope (`IMPLEMENTER_TOOLS`, the five) and no wider;
    its label folds its spend to `business`; its Guardrail is named `business_research` so a
    refusal says what kind of role was refused. Everything the Architect's researcher shares with it -
    the forced `ResearchDigest`, `workspace=None`, the four hooks - is the one closure's, and the
    Architect's own researcher is re-built beside it to show the parameters changed nothing there.
    """
    settings = _settings(tmp_path, AA_DISTRIBUTED_RESEARCH="1", AA_IMPLEMENT_CODE="0")
    ledger = new_run(settings, "business-researcher")
    build = research_factory(
        settings,
        family="business",
        prompt=BUSINESS_RESEARCH_PROMPT,
        lorekeeper_tools=_five(),
        ledger=ledger,
        read_only_tools=set(LOREKEEPER_READ_TOOLS),
    )

    researcher = build(1, 1)
    assert isinstance(researcher, Agent)
    assert researcher.name == "business[research-1.1]" == research_label(1, 1, family="business")
    assert role_family(researcher.name) == "business"
    assert build(2, 2).name == "business[research-2.2]"
    assert build(1, 1) is not researcher and build(1, 1).model is not researcher.model

    assert set(researcher.tool_registry.registry) == set(IMPLEMENTER_TOOLS)
    assert researcher._default_structured_output_model is ResearchDigest
    assert BUSINESS_RESEARCH_PROMPT == "business_research"
    assert researcher.system_prompt == load_prompt(BUSINESS_RESEARCH_PROMPT)
    assert researcher.system_prompt != load_prompt(
        RESEARCH_PROMPT
    ), "its own prompt, not the Architect's"
    assert "# Authoring guidance" not in researcher.system_prompt, "it authors no artifact"

    guard = _guardrail_of(researcher)
    assert guard.role == BUSINESS_RESEARCH_ROLE == "business_research"
    assert guard.workspace is None
    guard.check_tool_name("ResearchDigest")
    for name in IMPLEMENTER_TOOLS:
        guard.check_tool_name(name)
    for refused in ("trace_dependencies", "find_call_chain", "get_file_components"):
        with pytest.raises(
            GuardrailViolation, match=f"not permitted for role {BUSINESS_RESEARCH_ROLE}"
        ):
            guard.check_tool_name(refused)
    for refused in (WRITE_TOOL.tool_name, "bash", RESEARCH_TOOL, "resolve_gap"):
        with pytest.raises(GuardrailViolation, match="not permitted"):
            guard.check_tool_name(refused)
    assert guard.check_call("search_code", {"query": "ts-contacts-service/src/A.java"}) == {
        "query": "ts-contacts-service/src/A.java"
    }, "a Lorekeeper argument naming a path is a lookup key (defect 3)"

    label = researcher.name
    (recorder,) = _hook_providers(researcher, BeforeToolCallEvent, RoleActivityRecorder)
    assert recorder.role == label
    (bounder,) = _hook_providers(researcher, AfterToolCallEvent, ContextBounder)
    assert bounder.role == label
    (repair,) = _hook_providers(researcher, BeforeModelCallEvent, RoleHistoryRepair)
    assert repair.role == label
    assert isinstance(researcher._retry_strategy, TransientModelRetry)
    assert researcher._retry_strategy.role == label

    # The Architect's researcher, through the same factory with its own three inputs.
    architects = research_factory(
        settings,
        family="architect_design",
        prompt=RESEARCH_PROMPT,
        lorekeeper_tools=_eight(),
        ledger=ledger,
    )(1, 1)
    assert architects.name == "architect_design[research-1.1]" == research_label(1, 1)
    assert set(architects.tool_registry.registry) == set(LOREKEEPER_READ_TOOLS)
    assert architects.system_prompt == load_prompt(RESEARCH_PROMPT)
    assert _guardrail_of(architects).role == RESEARCH_ROLE == "architect_research"
    _guardrail_of(architects).check_tool_name("trace_dependencies")


def test_the_researcher_prompts_are_bounded_and_name_only_tools_their_role_holds() -> None:
    """Each prompt says what a researcher is and is not, its route, the digest, the null-result rule.

    Bounded at 30 lines because a researcher answers one question and reads its prompt on every
    attempt; every Lorekeeper name a prompt cites is one its researcher holds - the Architect's cites
    exactly the four traversal tools its route is made of (`AUTHORITY_TOOLS`), the Business one exactly
    the five discovery tools (`IMPLEMENTER_TOOLS` less `space_blast_radius`, fronted by
    `blast_radius_of`) - and both state the `notes` budget the code measures
    against, 10,000 tokens (roughly 40,000 characters), and that a longer answer is reported, never
    refused (a model writes to a stated limit and misses high), and neither states a cap.
    The scan `test_roles.py` runs over the prompt files is applied here too.
    """
    assert RESEARCH_PROMPT == "architect_research"
    assert BUSINESS_RESEARCH_PROMPT == "business_research"
    assert NOTES_BUDGET_TOKENS == 10_000 and NOTES_BUDGET_CHARS == 40_000
    for prompt, scope, route, employer in (
        (RESEARCH_PROMPT, AUTHORITY_TOOLS, ROUTE, "solutions-architect"),
        (BUSINESS_RESEARCH_PROMPT, IMPLEMENTER_TOOLS, DISCOVERY, "business agent"),
    ):
        text = load_prompt(prompt)
        lines = text.strip().splitlines()
        assert 1 <= len(lines) <= 30, f"{prompt}: the researcher prompt is {len(lines)} lines"

        for name in sorted(route) + ["ResearchDigest", "notes", "shared_resources"]:
            assert f"`{name}`" in text, f"{prompt}: the prompt must name `{name}`"
        collapsed = " ".join(text.split()).lower()
        assert "not evidence of absence" in collapsed, prompt
        assert employer in collapsed, f"{prompt}: it says whom it works for"
        assert "change" in collapsed, f"{prompt}: it says it changes nothing - the 'is not' half"
        assert (
            f"{NOTES_BUDGET_TOKENS:,} tokens" in collapsed
            and f"{NOTES_BUDGET_CHARS:,} characters" in collapsed
        ), f"{prompt}: the notes budget is stated"
        assert "never refused" in collapsed, f"{prompt}: a longer answer is reported, never refused"
        assert (
            "3,500" not in collapsed and "3500" not in collapsed
        ), f"{prompt}: the 3,500 cap is gone"
        assert (
            "2,000" not in collapsed and "2000" not in collapsed
        ), f"{prompt}: the 2,000 cap is gone"
        assert "600" not in collapsed, f"{prompt}: the 600 cap is gone"
        assert "verbatim" in collapsed, f"{prompt}: ids are copied, never retyped"

        backticked = set(re.findall(r"`([A-Za-z_]+)`", text))
        cited = backticked & set(ADVERTISED)
        assert cited <= set(scope), f"{prompt}: names a tool it does not hold: {cited - scope}"
        assert cited == set(
            route
        ), f"{prompt}: names Lorekeeper tools outside the route: {cited ^ route}"

        # The read-only rule is absent here too (`test_no_prompt_reimposes_the_read_only_rule`).
        assert "read-only" not in collapsed
        assert "never modify what exists" not in collapsed
        assert "only append" not in collapsed

    architect_text = " ".join(load_prompt(RESEARCH_PROMPT).split()).lower()
    assert "design" in architect_text, "the Architect's researcher says it designs nothing"
    business_text = " ".join(load_prompt(BUSINESS_RESEARCH_PROMPT).split()).lower()
    assert "requirement" in business_text, "the Business researcher says it authors no requirement"
    for traversal in LOREKEEPER_READ_TOOLS - IMPLEMENTER_TOOLS:
        assert traversal not in business_text, f"the Business researcher cannot {traversal}"


def test_no_injected_tool_reaches_a_researcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ "Nothing else": a dispatching role's extras stop at that role.

    `extra_role_tools` and `authority_edits` widen the Architect and the Business Agent (the harness's
    parity seams); the researcher `build_roles` wires under each is recovered from the closure handed to
    `build_dispatch_research` - one per dispatching role, told apart by `role=` - and holds that role's
    Lorekeeper scope alone: the eight for the Architect's, the five for the Business Agent's. Asserted on
    the closures the product wires, not on a second `research_factory` call with arguments this test
    chose. The full-scope seam is the one widening that *does* reach them - the whole advertised server,
    exempt from the path scan - so each researcher's scope is its role's, whichever way the seam is set.
    """
    captured: dict[str, Any] = {}
    real = factory.build_dispatch_research

    def capturing(build_researcher: Any, settings: Settings, ledger: Any, *, role: str) -> Any:
        assert role not in captured, f"two factories for {role}"
        captured[role] = build_researcher
        return real(build_researcher, settings, ledger, role=role)

    monkeypatch.setattr(factory, "build_dispatch_research", capturing)

    extra = _sample_extra_tool()
    built = _build(
        tmp_path / "scoped",
        switch="1",
        implement_code=True,
        extra_role_tools=[extra],
        authority_edits=True,
    )
    architect = built.roles.architect_design
    names = set(architect.tool_registry.registry)
    assert extra.tool_name in names and WRITE_TOOL.tool_name in names
    # The three shared tools are subtracted too - the authoring
    # roles hold them by design (`test_roles`), and a researcher, asserted below, does not.
    assert names - set(LOREKEEPER_READ_TOOLS) - set(SHARED_TOOLS) - {
        extra.tool_name,
        WRITE_TOOL.tool_name,
    } == {
        RESEARCH_TOOL
    }, "exactly one extra that is neither Lorekeeper, shared, injected nor the write tool"
    business = built.roles.business
    business_names = set(business.tool_registry.registry)
    assert extra.tool_name in business_names and WRITE_TOOL.tool_name in business_names
    assert business_names - set(IMPLEMENTER_TOOLS) - set(SHARED_TOOLS) - {
        extra.tool_name,
        WRITE_TOOL.tool_name,
        "resolve_gap",
    } == {RESEARCH_TOOL}, "and the Business Agent's one extra is the same tool"
    assert set(captured) == {"architect_design", "business"}, "one factory per dispatching role"

    for role, scope in (
        ("architect_design", LOREKEEPER_READ_TOOLS),
        ("business", IMPLEMENTER_TOOLS),
    ):
        researcher = captured[role](1, 1)
        assert isinstance(researcher, Agent)
        assert role_family(researcher.name) == role
        assert set(researcher.tool_registry.registry) == set(scope), role
        guard = _guardrail_of(researcher)
        for name in (
            extra.tool_name,
            WRITE_TOOL.tool_name,
            RESEARCH_TOOL,
            "resolve_gap",
            *SHARED_TOOLS,
        ):
            assert name not in researcher.tool_registry.registry, (role, name)
            assert name not in guard.allowed_tools, (role, name)
        assert guard.workspace is None, f"authority_edits widens the {role}, never a researcher"

    # Full scope: each researcher sees what its role sees, and the path scan exempts it all.
    captured.clear()
    full = _build(
        tmp_path / "full",
        switch="1",
        lorekeeper_tools=[_lk_tool(name) for name in ADVERTISED],
        lorekeeper_full_scope=True,
    )
    # Less the tools a role never calls
    # (`ROLE_WITHHELD_TOOLS`); the read-only set keeps every name.
    assert set(ADVERTISED) - ROLE_WITHHELD_TOOLS["architect_design"] <= set(
        full.roles.architect_design.tool_registry.registry
    )
    assert set(ADVERTISED) - ROLE_WITHHELD_TOOLS["business"] <= set(
        full.roles.business.tool_registry.registry
    )
    assert set(captured) == {"architect_design", "business"}
    for role, build in captured.items():
        wide = build(1, 1)
        withheld = ROLE_WITHHELD_TOOLS.get(research_role(role), frozenset())
        assert set(wide.tool_registry.registry) == set(ADVERTISED) - withheld, role
        assert set(ADVERTISED) <= _guardrail_of(wide).read_only_tools, role

    # And off builds no factory and no tool at all, for either role.
    captured.clear()
    off = _build(tmp_path / "off", switch="0")
    assert captured == {}
    assert RESEARCH_TOOL not in off.roles.architect_design.tool_registry.registry
    assert RESEARCH_TOOL not in off.roles.business.tool_registry.registry
