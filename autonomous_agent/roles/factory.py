"""Role construction: prompt + model tier + scoped tools + guardrail, per role.

**Each role is built once and runs once.** The Developer is a single graph node. There are four
Agents at most — Business, Solutions-Architect, Developer, and the Executer *only* when the run is
configured to implement code. Factories build further Agents **inside** a node while it runs, and
none adds a node: `developer_factory` (per-story Developers under the fan-out), `research_factory`
(one researcher per research job a `dispatch_research` tool runs - the Architect's and the Business
Agent's, each built with its own `family`, prompt and Lorekeeper scope) and
`architect_segment_factory(number)` (*Parallel Architect detail segments*: one
Solutions-Architect per in-flight detail segment, `_architect(label, model, retry)`'s construction
under `architect_design[segment-N]`; the primary Architect is the same construction under its own
name). Each is keyed by a `config.role_label` so its spend folds to its role.

Two properties of this module are structural rather than instructional, and both are deliberate:

- An authoring role's system prompt is `load_prompt(role)` plus `grounding.guidance.guidance_section`,
  composed in exactly one place (`_authoring_prompt`), so a role cannot be built without its
  authoring guidance.
- The Developer's write tool is conditional on `Settings.implement_code`. A plan-only run's Developer
  has no `file_editor` in its tool list *and* no `file_editor` in its guardrail allowlist, so it
  cannot write a file — see `build_developer`.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from strands import Agent
from strands.models import BedrockModel
from strands.sandbox import Sandbox

from autonomous_agent import project_config
from autonomous_agent.activity import RoleActivityRecorder, log_audit_event
from autonomous_agent.config import (
    BACKEND_AGENTCORE,
    DEFAULT_CHILD_SHELL_TIMEOUT_S,
    DEFAULT_INTEGRATION_SHELL_TIMEOUT_S,
    DEFAULT_MAX_SOFT_REFUSALS,
    INTEGRATION_LABEL,
    ROLE_TIERS,
    Settings,
    ShapeThresholds,
    role_family,
    role_label,
)
from autonomous_agent.containers import CONTAINER_NPM
from autonomous_agent.context_hook import ContextBounder
from autonomous_agent.context_window import ContextWindow
from autonomous_agent.contracts import Design, IntegrationReport, RequirementSet, TaskPlan
from autonomous_agent.conversation import whole_conversation
from autonomous_agent.graph import RoleNodes
from autonomous_agent.grounding.guidance import guidance_section, steering_text
from autonomous_agent.grounding.lorekeeper import (
    AUTHORITY_TOOLS,
    DEVELOPER_TOOLS,
    IMPLEMENTER_TOOLS,
    LOREKEEPER_READ_TOOLS,
    scope_tools,
    tool_name_of,
)
from autonomous_agent.grounding.research import (
    RESEARCH_TOOL,
    ResearchDigest,
    research_label,
    research_role,
)
from autonomous_agent.grounding.research_dispatch import build_dispatch_research
from autonomous_agent.grounding.run_spaces import SearchScopeDefault
from autonomous_agent.grounding.source_read import (
    SOURCE_READ_SECTION,
    build_source_read_tool,
)
from autonomous_agent.grounding.space_blast_radius import (
    CACHE_PRIVATE,
    CACHE_SHARED,
    build_blast_radius_tool,
    caller_for,
)
from autonomous_agent.guardrails.hooks import DEFAULT_EFS_ROOT, Guardrail, resolved_build_roots
from autonomous_agent.guardrails.tool_breaker import breaker_hooks
from autonomous_agent.handoffs import (
    ARCHITECT_PROMPT_FILE,
    BUSINESS_TO_SA,
    DEVELOPER_PROMPT_FILE,
    SA_TO_DEV,
    NodeInputRecorder,
)
from autonomous_agent.history import RoleHistoryRepair
from autonomous_agent.ledger import RunLedger, shared_dir
from autonomous_agent.nodes.segments import segment_output_models, sketch_schema_chars
from autonomous_agent.nodes.test_preflight import (
    TEST_PREFLIGHT_LABEL,
    PreflightReport,
    TestPreflight,
    fill_preflight_slots,
    parse_reports,
    preflight_task,
)
from autonomous_agent.role_settings import RoleSettingsRecorder
from autonomous_agent.roles.editor import make_editor
from autonomous_agent.roles.gap import build_resolve_gap
from autonomous_agent.roles.model import CompatibleBedrockModel
from autonomous_agent.roles.retry import TransientModelRetry, build_model_retry
from autonomous_agent.roles.sandbox import (
    SANDBOX_WORKING_DIR,
    LocalSandbox,
    build_sandbox,
    locked_sandbox,
)
from autonomous_agent.scope_basis import ScopeBasisHook
from autonomous_agent.shared_workspace import SHARED_PAGE_HEAD_CHARS, build_shared_tools
from autonomous_agent.toolchain import (
    MAVEN,
    MAVEN_LITERAL_MODULES_SENTENCE,
    NODE,
    NODE_YARN_SENTENCE,
    STATUS_SENTENCE,
    Toolchain,
    toolchain_for,
)

_PROMPT_DIR = Path(__file__).resolve().parent.parent / "grounding" / "prompts"

ROLE_OUTPUT_MODELS: dict[str, type[BaseModel]] = {
    "business": RequirementSet,
    "architect_design": Design,
    "developer": TaskPlan,
}
#: The integration pass's output tool: not a role of `ROLE_TIERS` - it is the
#: Developer run once more over the whole tree (`build_developer(integration=True)`, label
#: `config.INTEGRATION_LABEL`) - so it is named beside the map rather than in it.
INTEGRATION_OUTPUT_MODEL: type[BaseModel] = IntegrationReport

#: The prompt file of an Architect researcher (`grounding/prompts/architect_research.md`). Not a role
#: of `ROLE_TIERS` and not in `ROLE_OUTPUT_MODELS`: a researcher is an Agent the Architect's
#: `dispatch_research` tool builds inside the one `architect_design` node, so its model settings are
#: the Architect's (`research_factory`) and its output, `ResearchDigest`, is not a run artifact.
RESEARCH_PROMPT = "architect_research"
#: The prompt file of a Business researcher (`grounding/prompts/business_research.md`).
#: The same kind of file for the other dispatching role: a discovery
#: route over the five tools the Business Agent holds, not the blast-radius trace route of the
#: Architect's, since a researcher holds its dispatcher's scope and no wider.
BUSINESS_RESEARCH_PROMPT = "business_research"


#: The agents' tables of the project file:
#: `[agents.<name>]` holds each agent's prompt file (or an inline `system_prompt`), its
#: approved tools, the tools and tool-name prefixes withheld from it and whether a refusal is soft.
AGENT_STORY = "developer_story"
AGENT_INTEGRATION = "developer_integration"
AGENT_PREFLIGHT = "developer_test_preflight"
#: The researchers' tables, by the family (the dispatching role) they work for.
RESEARCH_AGENTS: dict[str, str] = {
    "business": "business_research",
    "architect_design": "architect_research",
}
#: A prompt name `load_prompt` takes -> the agent table that names its file.
PROMPT_AGENTS: dict[str, str] = {
    "business": "business",
    "architect_design": "architect_design",
    "developer": "developer",
    RESEARCH_PROMPT: "architect_research",
    BUSINESS_RESEARCH_PROMPT: "business_research",
}
#: Agents whose prompt file is a one-paragraph slot template: its final newline is not prompt text.
TEMPLATE_AGENTS: frozenset[str] = frozenset({AGENT_INTEGRATION, AGENT_PREFLIGHT})


def agents_document() -> dict[str, Any]:
    """The project file under the operator's file (`AA_CONFIG`, else the working directory's),
    resolved for the scope of the backend this process runs roles on. A contained role reads the
    project file its image carries; the operator's file is on the launching side only."""
    document = project_config.merged()
    backend = os.environ.get("AA_AGENT_BACKEND") or document.get("agent_backend") or "docker"
    try:
        environment: str | None = project_config.environment_for(str(backend))
    except ValueError:
        environment = None
    return project_config.resolve(document, environment)


def agent_table(name: str, document: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """`[agents.<name>]`: the project file's table with `document`'s keys over it. `document` is a
    resolved configuration document - `agents_document()` when not given; `{}` is the project file
    alone. A list an operator writes replaces the shipped list whole."""
    shipped: dict[str, Any] = project_config.default(("agents", name))
    source = agents_document() if document is None else document
    return {**shipped, **source.get("agents", {}).get(name, {})}


def _prompt_file(name: str, relative: str) -> str:
    path = Path(relative)
    if not path.is_absolute():
        path = project_config.PACKAGE_DIR / path
    if not path.exists():
        raise FileNotFoundError(f"no prompt file for agent {name!r} at {path}")
    return path.read_text(encoding="utf-8")


def agent_prompt(
    name: str,
    *,
    document: Mapping[str, Any] | None = None,
    toolchain: Toolchain | None = None,
) -> str:
    """The prompt text `[agents.<name>]` names: an inline `system_prompt` when one is written, else
    the file - `system_prompt_file_<toolchain>` when the table has one for `toolchain`, else
    `system_prompt_file` (relative to the package, or absolute). Slots are the caller's to fill."""
    table = agent_table(name, document)
    inline = table.get("system_prompt")
    if inline:
        return str(inline)
    relative = (
        table.get(f"system_prompt_file_{toolchain.name}") if toolchain is not None else None
    ) or table["system_prompt_file"]
    text = _prompt_file(name, str(relative))
    return text.removesuffix("\n") if name in TEMPLATE_AGENTS else text


def agent_section(name: str, key: str, document: Mapping[str, Any] | None = None) -> str:
    """One more piece of an agent's prompt: the table's inline `<key>`, else its `<key>_file`."""
    table = agent_table(name, document)
    inline = table.get(key)
    return str(inline) if inline else _prompt_file(name, str(table[f"{key}_file"]))


def approved_tools(
    name: str,
    tools: Sequence[Any],
    *,
    among: Iterable[str] | None = None,
    document: Mapping[str, Any] | None = None,
) -> list[Any]:
    """`tools` without the ones `[agents.<name>] tools` does not approve, in order. With `among`,
    only tools named there are judged: a store tool outside the shipped read set is one a caller's
    seam handed in (`lorekeeper_full_scope`) and the seam is its approval."""
    approved = set(agent_table(name, document)["tools"])
    judged = None if among is None else set(among)
    return [
        tool
        for tool in tools
        if tool_name_of(tool) in approved
        or (judged is not None and tool_name_of(tool) not in judged)
    ]


def approved_names(
    name: str, names: Iterable[str], document: Mapping[str, Any] | None = None
) -> set[str]:
    """The tool names of `names` that `[agents.<name>] tools` approves."""
    return set(names) & set(agent_table(name, document)["tools"])


def agent_soft(
    name: str, explicit: bool | None = None, document: Mapping[str, Any] | None = None
) -> bool:
    """Whether a refusal cancels the call instead of ending the stage: the caller's `explicit`
    choice when it made one, else `[agents.<name>] soft_guardrails`."""
    if explicit is not None:
        return explicit
    return bool(agent_table(name, document)["soft_guardrails"])


def load_prompt(name: str) -> str:
    """The prompt text of `name`: an agent's (`PROMPT_AGENTS`) as its table says, else the file
    `grounding/prompts/<name>.md`."""
    agent = PROMPT_AGENTS.get(name)
    if agent is not None:
        return agent_prompt(agent)
    path = _PROMPT_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"no prompt file for role {name!r} at {path}")
    return path.read_text(encoding="utf-8")


def _preamble_text(system_prompt_preamble: str) -> str:
    """`build_roles(system_prompt_preamble=...)` rendered: the text plus a blank line, or nothing.

    One helper so the four roles prepend the same way and an empty preamble - the product's
    default - leaves every prompt unchanged.
    """
    return f"{system_prompt_preamble}\n\n" if system_prompt_preamble else ""


def fill_shape_limits(text: str, thresholds: ShapeThresholds | None = None) -> str:
    """`text` with its `{{shape_*}}` placeholders replaced by `thresholds` (default `ShapeThresholds()`).

    Plain token replacement - the prompt carries other braces, so never `str.format`.
    """
    limits = thresholds or ShapeThresholds()
    for name, value in (
        ("shape_max_depth", limits.max_depth),
        ("shape_max_p0", limits.max_p0),
        ("shape_p0_max_files", limits.p0_max_files),
        ("shape_p0_max_tasks", limits.p0_max_tasks),
    ):
        text = text.replace("{{" + name + "}}", str(value))
    return text


def _authoring_prompt(
    role: str,
    *,
    between: str = "",
    thresholds: ShapeThresholds | None = None,
    toolchain: Toolchain | None = None,
) -> str:
    """One authoring role's whole system prompt: its role file, then its authoring guidance.

    The fallback guidelines reproduced are `fallback_guidelines(role,
    toolchain)` - the steering file's sections that hold whatever the run builds with, and the
    run's toolchain named when the builder passes it - not the file in full.

    `between` is the one section that is not the same in every run - the
    Architect's `## Distributed research` rule when `Settings.distributed_research` is on - and it is
    placed **between** the role file and the guidance, beside the blast-radius step it qualifies:
    appended *after* the guidance (several thousand tokens of steering file and example) the
    instruction is too far from the step to be followed. Empty by default.

    The single place the composition happens, so a role cannot be built with the role file alone.
    `grounding/prompts/<role>.md` says what the role is and what it must emit; `guidance_section`
    adds the search-Lorekeeper-first instruction, the checked-in steering file and a finished example
    of the document. The two halves are deliberately not merged into the prompt file: the guidance
    half is generated from `grounding.guidance.ROLE_GUIDANCE` and reads real files off disk at build
    time, so editing a steering file changes every role that uses it without touching a prompt.

    **Two things this composition changes, both worth knowing before editing either half.**

    *The steering file and the example document are reproduced verbatim, not referenced.* These roles
    have no filesystem: the two authority roles carry `workspace=None` and the `Guardrail` refuses
    every path it is given, so a file named in a prompt but not inlined is a file the model cannot
    read. A prompt that said "follow `guidance/steering/...`" would look correctly configured and
    deliver no guidance at all — which is why `grounding.guidance.read_repo_file` raises on a missing
    file rather than substituting a placeholder.

    *It makes a role's system prompt several thousand tokens.* That is a real cost
    per uncached call, and the prompt clears Bedrock's per-model minimum
    cacheable prefix on its own — 512 tokens on `us.anthropic.claude-opus-5`, 1,024 on Opus 4.8 and
    Sonnet 5, 4,096 on Opus 4.6 and Haiku 4.5, a threshold that is *not* monotonic across
    generations, and below which Bedrock declines to cache with no error at all. No new cache point is placed for it:
    `_model` opens the prefix at the `toolConfig` boundary via `cache_tools`, and
    `cache_config(strategy="auto")` keeps a point on the last user turn, so the enlarged system
    prompt sits *inside* a cached prefix rather than needing one of the four points a
    request gets. See `config.RoleModel.kwargs` for the full reasoning and for why neither point
    carries a TTL.
    """
    middle = f"\n\n{between.strip()}" if between.strip() else ""
    #: The shape limits the Architect is told are the ones its checks read.
    guidance = guidance_section(role, steering=fallback_guidelines(role, toolchain))
    return f"{fill_shape_limits(load_prompt(role), thresholds)}{middle}\n\n{guidance}"


#: The tools a fan-out child is not handed: tools no child calls, whose definitions would be part
#: of every child's first request. The names stay in the child's allowlist - a call to
#: one is an unknown tool, not a refusal - and every other role holds its own. What a child
#: does call stays: the store's searches, component and file lookups and traversal, the editor, the
#: shell, the shared workspace, `blast_radius_of` (which fetches a space's blast radius itself)
#: and the repository listing.
CHILD_WITHHELD_TOOLS: frozenset[str] = frozenset(
    project_config.default(("agents", AGENT_STORY, "withheld_tools"))
)
CHILD_WITHHELD_PREFIXES: tuple[str, ...] = tuple(
    project_config.default(("agents", AGENT_STORY, "withheld_prefixes"))
)
#: The parts of the Developer's brief a child's brief leaves out: the role file's section on
#: pre-existing failing tests (the run section, the preflight block and the story note each state the
#: rule) and the example document (`guidance_section(child=True)`).
CHILD_DROPPED_SECTIONS: tuple[str, ...] = ("## Pre-existing failing tests", "## Example")


def child_tools(
    tools: Sequence[Any], document: Mapping[str, Any] | None = None
) -> tuple[list[Any], list[str]]:
    """`tools` without the ones a fan-out child is not handed, and the names withheld, in order.
    The two lists are `[agents.developer_story]`'s."""
    table = agent_table(AGENT_STORY, document)
    names = frozenset(table["withheld_tools"])
    prefixes = tuple(table["withheld_prefixes"])
    held: list[Any] = []
    withheld: list[str] = []
    for tool in tools:
        name = tool_name_of(tool)
        if name in names or name.startswith(prefixes):
            withheld.append(name)
        else:
            held.append(tool)
    return held, withheld


#: The tools a role is not handed, by the label its Guardrail knows it under: tools the role
#: never calls, no prompt of the role names, no hook or gate reads off the role's list,
#: **and the shipped scope never hands it**
#: - each name reaches its role only when a caller widens the store's scope
#: (`lorekeeper_full_scope`), so the product's own scoped sets are untouched. What a role's
#: prompt names stays although uncalled (`find_call_chain` for the Architect and the Developer), as
#: does every tool of the shipped scope, everything of the whole-run Developer and of the
#: Architect's researchers. A fan-out
#: child has its own rule (`CHILD_WITHHELD_TOOLS`). The names stay in each allowlist: a
#: call to one is an unknown tool, not a refusal.
#:
#: A design role is withheld no store tool: these roles decide which parts of an estate a change
#: reaches, and any tool may be the one a run needs to find a part of it.
#: Their entries stay, empty, so the rule is stated rather than
#: implied. The integration pass designs nothing and keeps its entry; another tool server's
#: tools (`ROLE_WITHHELD_PREFIXES`) stay withheld from every role that is handed them.
DESIGN_ROLE_LABELS: tuple[str, ...] = (
    "business",
    research_role("business"),
    "architect_design",
    research_role("architect_design"),
)
#: A role label -> the agent table that holds its withheld lists.
AGENT_FOR_LABEL: dict[str, str] = {
    "business": "business",
    research_role("business"): RESEARCH_AGENTS["business"],
    "architect_design": "architect_design",
    research_role("architect_design"): RESEARCH_AGENTS["architect_design"],
    INTEGRATION_LABEL: AGENT_INTEGRATION,
}
ROLE_WITHHELD_TOOLS: dict[str, frozenset[str]] = {
    label: frozenset(project_config.default(("agents", agent, "withheld_tools")))
    for label, agent in AGENT_FOR_LABEL.items()
}
ROLE_WITHHELD_PREFIXES: dict[str, tuple[str, ...]] = {
    label: tuple(project_config.default(("agents", agent, "withheld_prefixes")))
    for label, agent in AGENT_FOR_LABEL.items()
    if project_config.default(("agents", agent, "withheld_prefixes"))
}


def role_tools(
    role: str, tools: Sequence[Any], document: Mapping[str, Any] | None = None
) -> tuple[list[Any], list[Any]]:
    """`tools` without the ones `role` is not handed, and the tools withheld, both in order.
    A role with no entry holds everything. The Architect's segment agents are built under
    the Architect's entry: one tool list, so their requests share its cached prefix."""
    agent = AGENT_FOR_LABEL.get(role)
    table = agent_table(agent, document) if agent is not None else {}
    names = frozenset(table.get("withheld_tools", ()))
    prefixes = tuple(table.get("withheld_prefixes", ()))
    held: list[Any] = []
    withheld: list[Any] = []
    for tool in tools:
        name = tool_name_of(tool)
        if name in names or (prefixes and name.startswith(prefixes)):
            withheld.append(tool)
        else:
            held.append(tool)
    return held, withheld


def _without_section(text: str, heading: str) -> str:
    """`text` without the section under `heading`: from that line to the next heading of its level or
    a higher one, or the end. Unchanged when no line is the heading."""
    lines = text.split("\n")
    try:
        start = lines.index(heading)
    except ValueError:
        return text
    level = len(heading) - len(heading.lstrip("#"))
    end = len(lines)
    for index in range(start + 1, len(lines)):
        marks = len(lines[index]) - len(lines[index].lstrip("#"))
        if 0 < marks <= level and lines[index][marks : marks + 1] == " ":
            end = index
            break
    return "\n".join(lines[:start] + lines[end:])


#: The sentences of the Developer's role file a fan-out child's brief does not carry,
#: as `(label, text in the file, text in a child's brief)`: each is the whole-run
#: Developer's - it runs once and alone, its plan is the whole design's and covers every story -
#: and the child's slice section says the opposite a few thousand characters later. The labels are
#: what a child's `child_start` event lists as `brief_edits`.
CHILD_BRIEF_EDITS: tuple[tuple[str, str, str], ...] = (
    (
        "only-developer",
        "You run **once**, and you are the only Developer in this run. The design's stories",
        "The design's stories",
    ),
    (
        "whole-design-plan",
        "implementation plan for the whole design.",
        "implementation plan for your story.",
    ),
    (
        "cover-the-whole-design",
        (
            "\n\nCover the whole design. Every requirement on the requirement pages "
            "(`requirements.md` lists them), and\nevery story the design contains (`stories.md` "
            "lists them), must appear in at least one task's citations."
        ),
        "",
    ),
    # The pages a child reads before planning are the ones its note names -
    # the whole run's delivery page and the whole blast-radius page are not among them.
    (
        "read-first-pages",
        (
            "`requirements.md` is the index), `delivery.md` (scope, build order, waves) and "
            "`design/blast_radius.md`.\nA Developer working one story of a fan-out receives its own "
            "**story note** naming exactly those pages;\n"
        ),
        "`requirements.md` is the index).\nYour **story note** names exactly the pages to read;\n",
    ),
)
#: The sections of the Developer's steering file a child's fallback guidelines leave out:
#: each names one language, one web framework, one test tool or one application's layout, whatever
#: the run builds with - and one tells the reader to run the whole suite after each task, which a
#: child's run section forbids.
CHILD_FALLBACK_DROPPED_SECTIONS: tuple[str, ...] = (
    "## Coding standards for this project",
    "## Testing",
    "## Definition of done",
)
#: What stands in their place: the same three subjects with no toolchain named.
CHILD_FALLBACK_GENERAL = (
    "## Code, tests and done\n\n"
    "- Match the surrounding code: its language and version, layout, naming, validation idioms, "
    "import order.\n"
    "- Test the happy path **and** the unhappy paths the requirements name, with the test tooling "
    "the code you change already uses.\n"
    "- Done: every task ticked and traced to the criteria it discharges; the tests of what you "
    "changed pass; no dead code, no TODO left behind, no unused dependency added.\n"
)


def child_fallback_guidelines(toolchain: Toolchain | None) -> str:
    """The Developer's fallback guidelines as a fan-out child reads them: the
    steering file without `CHILD_FALLBACK_DROPPED_SECTIONS`, then `CHILD_FALLBACK_GENERAL`, then
    one line naming the run's toolchain - or no such line when `toolchain` is `None`."""
    text = steering_text("developer")
    _warn_of_missing_sections("developer[<story>]", _missing(text, CHILD_FALLBACK_DROPPED_SECTIONS))
    for heading in CHILD_FALLBACK_DROPPED_SECTIONS:
        text = _without_section(text, heading)
    named = (
        f"- This run builds with `{toolchain.name}`: the build and test commands are in the run "
        "section below.\n"
        if toolchain is not None
        else ""
    )
    return f"{text.rstrip()}\n\n{CHILD_FALLBACK_GENERAL}{named}"


#: The sections of each authoring role's steering file its fallback guidelines leave out:
#: each names one language, one web framework, one
#: test tool or one application's files and routes, whatever the run builds with.
#: The Architect's and the whole-run Developer's are not left out - they are rewritten in
#: place (`FALLBACK_REWRITTEN_SECTIONS`); `developer` here is the whole-run
#: Developer, the one label that reads `fallback_guidelines("developer", ...)`; a child's three
#: are left out (`CHILD_FALLBACK_DROPPED_SECTIONS`, `child_fallback_guidelines`).
FALLBACK_DROPPED_SECTIONS: dict[str, tuple[str, ...]] = {
    "business": (),
    "architect_design": (),
    "developer": (),
}
#: Where a rewritten section places the line that names the run's toolchain
#: (`FALLBACK_TOOLCHAIN_LINE`); nothing stands there when the run names none.
FALLBACK_TOOLCHAIN_SLOT = "{toolchain_line}"
#: The sections of a design role's steering file its fallback guidelines give in other words
#: as `heading -> text under it`, each where the file has it: every
#: instruction of the file's section, said for the run's toolchain or for whatever the service
#: being changed is built with - where the file named one language, one web framework, one
#: validation library or one application's routes and files, the instruction stays and the
#: example does not. A design role falls back to these, and they are what
#: tells it how to treat the estate that is already there.
FALLBACK_REWRITTEN_SECTIONS: dict[str, dict[str, str]] = {
    "architect_design": {
        "## Respect the existing architecture": (
            f"{FALLBACK_TOOLCHAIN_SLOT}"
            "- Reuse the patterns, the layering and the storage of each service you change: a "
            "route goes where the service declares its routes, data access where its data access "
            "lives, on the storage it already uses.\n"
            "- Add no framework, database or dependency unless a requirement demands it. The "
            "language's standard library first, then what is already there.\n"
        ),
        "## Model data explicitly": (
            "- Request and response schemas are models of the validation library the service "
            "already uses, validated at the API boundary, never deep in the logic.\n"
            "- Precise types and constraints (a bounded number is declared with its bounds), so "
            "invalid input is rejected structurally.\n"
        ),
        "## Design the API to convention": (
            "- RESTful, resource-oriented routes, shaped like the routes the service already "
            "serves (a collection under the resource that owns it).\n"
            "- The status codes the service already returns, one per outcome: created, read, "
            "missing, invalid.\n"
            "- Response shapes consistent with the endpoints that exist.\n"
        ),
    },
    # The whole-run Developer's (a run without fan-out, label `developer`):
    # every instruction of the file's three sections, said for
    # whatever the code being changed is built with. The file's "run the whole suite after each
    # task" is "run the tests after each task, with the commands the run section allows": that
    # section refuses the project's full test command on some toolchains.
    "developer": {
        "## Coding standards for this project": (
            f"{FALLBACK_TOOLCHAIN_SLOT}"
            "- The language and the version the code you change is written in, with its typing "
            "in full on every function you add.\n"
            "- Validate input with the models of the validation library the service already "
            "uses, not hand-written `if` checks.\n"
            "- Follow the existing layout: storage where the service keeps its storage, routes "
            "where it declares its routes, and no web-framework or HTTP concern inside the "
            "storage layer.\n"
            "- Match the surrounding code: naming, docstrings, import order.\n"
        ),
        "## Testing": (
            "- The test tooling the code you change already uses.\n"
            "- Happy path **and** the unhappy paths the requirements name — an invalid value, "
            "an empty one, a resource that holds nothing yet, an unknown resource.\n"
            "- Run the tests after each task, with the commands the run section below allows; "
            "fix a failure before starting the next.\n"
        ),
        "## Definition of done": (
            "- Every task ticked and traced to the criteria it discharges; every story left "
            "short accounted for.\n"
            "- The tests pass and the service still starts.\n"
            "- No dead code, no TODO left behind, no unused dependency added.\n"
        ),
    },
}
#: What stands in the place of the dropped sections: the same subjects with no toolchain named.
#: The Architect has none - its sections are rewritten, not dropped - and the
#: whole-run Developer none; a child's is `CHILD_FALLBACK_GENERAL`.
FALLBACK_GENERAL: dict[str, str] = {
    "business": "",
    "architect_design": "",
    "developer": "",
}
#: The phrases of a steering file that are one application's, as `(text in the file, text in the
#: guidelines)`: Business's one example of a criterion with a number in it.
FALLBACK_EDITS: dict[str, tuple[tuple[str, str], ...]] = {
    "business": (("for up to 1,000 reviews", "for up to 1,000 items"),),
}
#: The line that names the run's toolchain, per role; Business has none - a requirement carries
#: no implementation detail, so its guidelines name nothing. The Architect's opens its section on
#: the existing architecture, where the file says what the service is built with.
FALLBACK_TOOLCHAIN_LINE: dict[str, str] = {
    "architect_design": (
        "- This run builds with `{name}`: design for the build and test tooling the code you "
        "change already uses.\n"
    ),
    "developer": (
        "- This run builds with `{name}`: the build and test commands are in the run section "
        "below.\n"
    ),
}


def _with_section(text: str, heading: str, body: str) -> str:
    """`text` with what stands under `heading` replaced by `body`: the heading, a blank line, the
    body, a blank line. Unchanged when no line is the heading."""
    if heading not in text.split("\n"):
        return text
    mark = "\x00"
    # The section's place, kept by a line no steering file holds while the section leaves.
    lines = text.split("\n")
    lines.insert(lines.index(heading), mark)
    kept = _without_section("\n".join(lines), heading)
    section = f"{heading}\n\n{body.rstrip()}\n"
    if f"{mark}\n" in kept:
        return kept.replace(f"{mark}\n", f"{section}\n", 1)
    # The file's last section - nothing follows the mark, not even a line break.
    return kept.replace(mark, section, 1)


#: The build's warnings about a steering file.
logger = logging.getLogger(__name__)


def _missing(text: str, headings: Iterable[str]) -> list[str]:
    """The `headings` no line of `text` is."""
    lines = text.split("\n")
    return [heading for heading in headings if heading not in lines]


def fallback_sections_missing(role: str) -> list[str]:
    """The headings `role`'s fallback guidelines are made by - the sections left out and the
    sections rewritten - that its steering file does not hold. Each such
    section goes out as the file has it, under whatever its heading now is, with the names of one
    toolchain and one application the rewrite exists to keep out; the line naming the run's
    toolchain then stands last. Empty for the files as shipped."""
    return _missing(
        steering_text(role),
        (*FALLBACK_DROPPED_SECTIONS.get(role, ()), *FALLBACK_REWRITTEN_SECTIONS.get(role, {})),
    )


def _warn_of_missing_sections(reader: str, missing: Sequence[str]) -> None:
    """One warning when a steering file lost a heading its fallback is made by: loud, never a
    raise - the role is still built, with that section as the file has it."""
    if missing:
        logger.warning(
            "fallback guidelines of %s: the steering file holds no heading %s; each such "
            "section is reproduced as the file has it (fallback_sections_missing)",
            reader,
            ", ".join(repr(heading) for heading in missing),
        )


def fallback_guidelines(role: str, toolchain: Toolchain | None) -> str:
    """An authoring role's fallback guidelines as its brief reproduces them:
    the steering file without `FALLBACK_DROPPED_SECTIONS[role]`, with
    `FALLBACK_REWRITTEN_SECTIONS[role]` in place of the file's text under those headings
    and with `FALLBACK_EDITS[role]` applied, then `FALLBACK_GENERAL[role]`, then one line naming
    the run's toolchain unless a rewritten section placed it - or no such line when `toolchain` is
    `None` or the role is Business.

    `developer` is the whole-run Developer, which reads its file's three
    sections rewritten like the Architect's; a child reads `child_fallback_guidelines`. A heading
    the file does not hold is logged as a warning (`fallback_sections_missing`); nothing raises."""
    _warn_of_missing_sections(role, fallback_sections_missing(role))
    return _fallback_text(role, toolchain)


def _fallback_text(role: str, toolchain: Toolchain | None) -> str:
    """`fallback_guidelines` without its warning, for a reader that only measures the text."""
    text = steering_text(role)
    line = FALLBACK_TOOLCHAIN_LINE.get(role, "")
    named = line.format(name=toolchain.name) if toolchain is not None and line else ""
    for heading in FALLBACK_DROPPED_SECTIONS.get(role, ()):
        text = _without_section(text, heading)
    placed = False
    for heading, body in FALLBACK_REWRITTEN_SECTIONS.get(role, {}).items():
        rewritten = _with_section(text, heading, body.replace(FALLBACK_TOOLCHAIN_SLOT, named))
        placed = placed or (FALLBACK_TOOLCHAIN_SLOT in body and rewritten != text)
        text = rewritten
    for old, new in FALLBACK_EDITS.get(role, ()):
        text = text.replace(old, new)
    general = FALLBACK_GENERAL.get(role, "")
    last = "" if placed else named
    tail = f"\n\n{general}{last}" if general or last else "\n"
    return f"{text.rstrip()}{tail}"


def fallback_facts(role: str, toolchain: Toolchain | None) -> dict[str, Any]:
    """What a role's fallback guidelines left out, for its `role`/`settings` event: the
    sections dropped, the sections given in other words, the toolchain named (`None`
    when none is), the size reproduced and the characters under the steering file in full
    (negative when the rewritten sections are longer than the file's)."""
    text = _fallback_text(role, toolchain)
    return {
        "fallback_sections_dropped": list(FALLBACK_DROPPED_SECTIONS.get(role, ())),
        "fallback_sections_rewritten": list(FALLBACK_REWRITTEN_SECTIONS.get(role, {})),
        # The headings above the steering file does not hold (renamed, removed).
        "fallback_sections_missing": fallback_sections_missing(role),
        "fallback_toolchain": (
            toolchain.name if toolchain is not None and role in FALLBACK_TOOLCHAIN_LINE else None
        ),
        "fallback_chars": len(text),
        "fallback_chars_cut": len(steering_text(role)) - len(text),
    }


#: The file path and the test id a child's run section gives as its examples, by toolchain.
#: The whole-run Developer's section keeps one language's (`src/app.py`,
#: `test_thing.py::test_case`).
RUN_EXAMPLES: dict[str, tuple[str, str]] = {
    MAVEN.name: ("src/main/java/svc/Service.java", "ServiceTest#rejectsAnEmptyName"),
    NODE.name: ("src/handlers/index.js", "index.test.js > rejects an empty name"),
}
#: And for a toolchain with none of its own: no language's suffix.
RUN_EXAMPLES_NEUTRAL: tuple[str, str] = ("<directory>/<file>", "<test file>: <test name>")
_WHOLE_RUN_EXAMPLES: tuple[str, str] = ("src/app.py", "test_thing.py::test_case")


#: A child's Delivery bullet: the whole-run Developer's states the run's scope - every
#: story, in the delivery order - which is not a child's; the two records and the refusal are.
CHILD_DELIVERY_BULLET = (
    "- **Delivery.** Your scope is your story. If you leave it unfinished — none of its tasks "
    "done, or some — add one entry to `unfinished` with the story id and the reason (`budget`, "
    "`blocked: <what>`, `design: <contradiction>`, or your own words); the plan is refused when "
    "an undone task has no entry, and when an entry stands with every task done. Record every "
    "departure from the design — a route, signature, shared type or order built differently from "
    "what your story page states — in `deviations` (where the design says it, what you built, "
    "why); in `design_said` name the story and the test-plan item or note section "
    "(`S-5 test_plan[3]`), never a quotation. An empty list is a claim that you built the story "
    "as designed.\n"
)


def child_brief_facts(toolchain: Toolchain | None, implement_code: bool = True) -> dict[str, Any]:
    """What a child's brief was cut by, for its `child_start` event: the edits of the
    role file by label (and `delivery` on an implementing run), the fallback sections left out and
    the toolchain the fallback names."""
    return {
        "brief_edits": [label for label, _, _ in CHILD_BRIEF_EDITS]
        + (["delivery"] if implement_code else []),
        "fallback_sections_dropped": list(CHILD_FALLBACK_DROPPED_SECTIONS),
        # The headings among them the steering file does not hold (renamed, removed).
        "fallback_sections_missing": _missing(
            steering_text("developer"), CHILD_FALLBACK_DROPPED_SECTIONS
        ),
        "fallback_toolchain": toolchain.name if toolchain is not None else None,
        # Whose examples the run section gives - the toolchain's, or neutral ones.
        "run_examples": (
            toolchain.name
            if toolchain is not None and toolchain.name in RUN_EXAMPLES
            else "neutral"
        ),
    }


def _child_authoring_prompt(toolchain: Toolchain | None = None) -> str:
    """`_authoring_prompt("developer")` for a fan-out child: the role file
    without `CHILD_DROPPED_SECTIONS`' first entry and without the one tool it names that a child does
    not hold, then the guidance without the example document; and without the whole-run Developer's
    sentences its slice contradicts
    (`CHILD_BRIEF_EDITS`), its fallback guidelines the ones that hold for any toolchain with the
    run's named (`child_fallback_guidelines`)."""
    role = _without_section(
        fill_shape_limits(agent_prompt(AGENT_STORY), None), CHILD_DROPPED_SECTIONS[0]
    )
    role = role.replace("; `find_call_chain` where the path matters", "")
    for _, old, new in CHILD_BRIEF_EDITS:
        role = role.replace(old, new)
    guidance = guidance_section(
        "developer", child=True, steering=child_fallback_guidelines(toolchain)
    )
    return f"{role.rstrip()}\n\n{guidance}"


def _model(settings: Settings, role: str) -> BedrockModel:
    """The model one role invokes, as configured.

    Per role rather than per tier, because "which model does the developer use" is a
    question an operator legitimately wants to answer independently of the designer.
    `RoleModel.kwargs` omits `temperature` when it is configured absent: newer models
    reject it as deprecated and fail the call rather than ignoring it.

    It also decides prompt caching, which is on by default and is why every role here gets
    `cache_config` and `cache_tools`. This is the right place for it and the Agents below need no
    change: what is cacheable about a role is exactly what `_model` already knows - a long static
    system prompt from `grounding/prompts/`, a fixed Lorekeeper tool set, and a per-call payload
    that is the upstream artifact. `RoleModel.kwargs` carries the full reasoning, including why no
    cache point is placed on the system prompt and why neither point carries a TTL.

    **The system prompt is not given a cache point of its own.** `_authoring_prompt` inlines
    the steering file and the example document, so an authoring role's system prompt is several
    thousand tokens; the `toolConfig` boundary
    (`cache_tools`) is *outside* it and the `strategy="auto"` point on the last user turn is
    *inside* it, so the prompt is covered by a cached prefix at both ends, and a
    third point would spend one of the four a request gets to cache bytes that are cached anyway.

    **`Settings.built_model` rather than `model_for`**, and the difference is one
    field: `read_timeout` is constructor-only on `BedrockConfig`, so a segmented role's timeout can only
    be lowered *here* — `nodes/segments.py` applies the per-segment `max_tokens` per call and cannot
    reach this one. `built_model` resolves it from the largest response the role can still be asked for
    on this run (`Settings.largest_response_tokens`), which is why it is one call and not a branch on
    `settings.segment_authoring`: an implementing Developer segments its plan and then writes code at its
    own ceiling, so *that* role keeps the timeout its own ceiling implies while the Architect, whose every
    call is a segment, gets a shorter one. With `segment_authoring` off `built_model` returns the very
    object `model_for` does.
    """
    # `CompatibleBedrockModel` rather than the SDK's class: the one difference is that it
    # never sends the forcing `tool_choice` Strands' structured-output mode falls back to, which this
    # provider refuses for this model (`roles/model.py`).
    return CompatibleBedrockModel(**settings.built_model(role).kwargs(settings.aws_region))


# The one tool that writes **code**, and - beside `shared_write`, which writes under the run's
# `shared/`, bounded by its own jail (`shared_workspace.py`) - the only tool any role has that is not
# a Lorekeeper read tool. `file_editor` is the SDK's own behind `roles/editor.make_editor` (same
# name and schema, clearer answers); with no
# explicit sandbox on the Developer's Agent it
# routes through that agent's host default (NotASandboxLocalEnvironment), so it creates real files
# on disk under the path the Guardrail jails. Given to the Developer only when the run is configured
# to implement code - see `build_developer`.
WRITE_TOOL = make_editor()

# What `DockerSandbox.get_tools()` (and the in-container `LocalSandbox`) auto-registers on any Agent
# it is passed to. Named here so a Developer's allowlist admits exactly the tools it is actually given
# and nothing else; every Developer-family agent of an implementing run - the
# whole-run Developer, each story child, the integration pass, the test preflight - holds them as
# `Guardrail.container_tools`.
SANDBOX_TOOLS = frozenset({"sandbox_shell", "sandbox_file_editor"})


def developer_allowed_tools(
    lorekeeper_tool_names: set[str],
    extra_tool_names: Iterable[str] = (),
    *,
    implement_code: bool,
) -> set[str]:
    """The Developer's tool allowlist: its Lorekeeper read subset, plus the write tool if it has one.

    The write tool's *name* has to be in here or the `Guardrail` would refuse it — and its path
    argument is spelled `path`, which the Guardrail already inspects, so admitting it by name does
    not admit it unguarded. An allowlisted name whose path arguments the jail could not read would
    be worse than no allowlist at all.

    `extra_tool_names` exists for the same reason and carries the same obligation: a caller that
    injects a tool (see `build_roles(extra_developer_tools=...)`) must have it admitted by name, and
    must spell its filesystem argument `path` — or one of `_PATH_KEYS` — or the jail will not see
    it. Default empty, so an ordinary run's allowlist is unchanged.

    **`implement_code=False` leaves the write tool out entirely**, and is keyword-only and required
    so no caller can get the permissive shape by forgetting an argument. It is the second half of a
    single guarantee: the Developer of a plan-only run is built without `file_editor` in its tool
    list, so it has nothing to call, *and* without `file_editor` in this allowlist, so a name that
    reached it another way is refused before the call runs. See `build_developer`.
    """
    allowed = set(lorekeeper_tool_names) | set(extra_tool_names)
    if implement_code:
        allowed.add(WRITE_TOOL.tool_name)
    return allowed


#: The Maven property a session's `MAVEN_ARGS` chains the run's snapshot under - `agent_main.
#: MAVEN_TAIL_PROPERTY`, restated because `agent_main` imports this module.
MAVEN_TAIL_PROPERTY = "maven.repo.local.tail"
_MAVEN_TAIL = re.compile(rf"-D{re.escape(MAVEN_TAIL_PROPERTY)}=(\S+)")


#: When a log is read. A `view` issued in the same turn as the shell call that writes the file
#: answers `does not exist`: one turn's tool calls run at the same time and the read finishes
#: first; the same path opens one turn later. Not a filesystem the editor cannot see - the
#: directory stays.
READ_LOG_NEXT_TURN = (
    "then read the log in your next turn - the tool calls of one turn run at the same time, so a "
    "read issued beside the command that writes a file does not find it"
)

#: How a Developer with a shell waits for a command it started in the background:
#: on the process id or a marker file. A loop around a process search by command line finds
#: its own shell - the loop's command line holds the pattern - and waits to its bound. The Guardrail's
#: `wait` rule refuses that loop; this bullet removes the motive.
#: The sentence itself, so the integration pass's brief - prose, not a bullet
#: list - carries the same words (`integration_brief`).
BACKGROUND_WAIT_SENTENCE = (
    "**Waiting for a command you started in the background**: wait on its process id (`$!` when "
    "you start it; `while kill -0 <pid> 2>/dev/null; do sleep 5; done`) or on a marker file it "
    "writes when it ends - never in a loop on a process-name search (`pgrep -f <pattern>`): the "
    "loop's own command line holds the pattern, so the search finds the loop and the wait runs to "
    "its bound."
)
BACKGROUND_WAIT_BULLET = f"- {BACKGROUND_WAIT_SENTENCE}\n"


def dependency_repository(
    settings: Settings,
    toolchain: Toolchain,
    *,
    sandbox: Any = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> str | None:
    """The directory this Developer's builds resolve dependencies from, **as its shell sees it**, or
    `None` when that is not known: the Maven local repository, or the npm cache
    under Node. Naming it spares a session a `find / -name …` for a jar (rule `find`).

    - **The shell is this process's** (`LocalSandbox`: a contained role, an AgentCore session) - the
      snapshot tail `agent_main.prepare_maven_snapshot` put into `MAVEN_ARGS` (where the run's
      dependencies are; the session's own repository behind it starts empty), else the session's own
      `<MAVEN_CONFIG or ~/.m2>/repository` when it exists; under Node `npm_config_cache`, else `~/.npm`
      when it exists.
    - **The shell is a container this process is outside of** (the in-process backend) - only a mount
      names a path there: the container side of `sandbox_cache_mount` when it is a `.m2`; under Node
      the product's own mount of `npm_cache_dir` at `CONTAINER_NPM` (`roles/sandbox.build_sandbox`).
    - No sandbox, or none of the above: `None`, and the run section says nothing.
    """
    if sandbox is None:
        return None
    env = os.environ if environ is None else environ
    maven = toolchain.name == MAVEN.name
    if isinstance(sandbox, LocalSandbox):
        base = home if home is not None else Path(env.get("HOME") or Path.home())
        if maven:
            tail = _MAVEN_TAIL.search(str(env.get("MAVEN_ARGS") or ""))
            if tail:
                return tail.group(1)
            configured = str(env.get("MAVEN_CONFIG") or "").strip()
            repository = (Path(configured) if configured else base / ".m2") / "repository"
            return str(repository) if repository.is_dir() else None
        named = next((v for k, v in env.items() if k.lower() == "npm_config_cache" and v), None)
        if named:
            return named
        return str(base / ".npm") if (base / ".npm").is_dir() else None
    mount = settings.sandbox_cache_mount
    if maven:
        inside = mount.rpartition(":")[2].rstrip("/") if mount else ""
        return f"{inside}/repository" if inside.rsplit("/", 1)[-1] == ".m2" else None
    return CONTAINER_NPM if not mount and settings.npm_cache_dir else None


def _dependency_bullet(dependency_path: str | None, toolchain: Toolchain) -> str:
    """The run section's bullet naming where dependencies are; `""` when no path is known."""
    if not dependency_path:
        return ""
    what = (
        f"the Maven local repository is `{dependency_path}` (a jar is at "
        "`<group as directories>/<artifact>/<version>/` under it)"
        if toolchain.name == MAVEN.name
        else f"the npm cache is `{dependency_path}`, and a repository's installed packages are in "
        "its own `node_modules/`"
    )
    return (
        f"- **Your dependencies are already on disk**: {what}. Look there for a library or its "
        "source, and never search the whole filesystem for one (`find / …` is refused before it "
        "runs).\n"
    )


#: What a story's Developer does with a test on the preflight's failing list: the role file's rule.
PREEXISTING_TEST_RULE = (
    "A test on the preflight's failing list is pre-existing: list it and leave it alone; repair it "
    "only when it is related to your change - your story's done condition runs its class - and say "
    "so (`implementation.repaired_tests`, with the reason)."
)


def _developer_build_steps(
    story: str | None, shell: bool, toolchain: Toolchain = MAVEN, *, multirepo: bool = False
) -> str:
    """The arm's brief as bullets of the implementing run section: the four steps, the
    four nevers and where Maven output goes - or, without a shell, the one sentence that says so.

    Step (2) carries the `-am` rule: the closure of a `-pl <module> -am` build includes the shared
    upstream modules, so every child's build would serialise behind every other's;
    with the run's Maven snapshot as the repository an upstream module resolves at its baseline
    without `-am`, which is only needed when the story changes an upstream module or depends on a
    sibling's change to one.

    `toolchain`: `MAVEN` (the default) renders the Maven text - the literal is kept as one string
    rather than templated through the dataclass; `NODE` renders `_node_build_steps`: the same four
    steps around
    `toolchain.test_literal` run inside the repository's own directory, and the nevers are the Node scope
    and install sentences `guardrails.hooks.node_scope_violation` / `node_install_violation` enforce, so
    prompt and guard state one rule. The no-shell sentence is toolchain-neutral and shared."""
    owned = "your story owns" if story else "the design assigns to the stories you build"
    declared = "your story's `writes_under`" if story else "the design's `writes_under`"
    tmp_dir = f"/tmp/{story}/" if story else "/tmp/developer/"
    if not shell:
        return (
            "- You have **no shell** on this run (no sandbox was given to this Developer): write the "
            "code and the tests, name the command that runs them in `test_command`, and leave running "
            "them to the integration pass, which builds and tests the tree after every story.\n"
        )
    if toolchain.name != MAVEN.name:
        return _node_build_steps(owned, tmp_dir, toolchain)
    if multirepo:
        return _maven_multirepo_build_steps(owned, declared, tmp_dir)
    return (
        "- **Four steps, in this order.** (1) **Implement** the tasks inside the files "
        f"{owned}. (2) Before you tick a task that writes or changes tests, **build and run the "
        "tests of the modules you changed** with `sandbox_shell`: `mvn -o -q -pl <module> -am test "
        "-Dtest=<Class> -DfailIfNoTests=false`, its output redirected under "
        f"`{tmp_dir}` (`> {tmp_dir}test.log 2>&1`, {READ_LOG_NEXT_TURN}) - never into the workspace. "
        # The status sentence the Node note carries too.
        f"{STATUS_SENTENCE} "
        "Add `-am` only when your story changes a module other modules depend on (`ts-common`) or "
        "depends on a sibling story's change to one; otherwise build without `-am` — upstream modules "
        "resolve from the run's snapshot at their baseline, and every `-am` build waits behind every "
        "other. "
        f"(3) **Read the output and fix what you broke.** {PREEXISTING_TEST_RULE} "
        "(4) **Write the summary**: tick the tasks, "
        "fill `verification` (`built`, `tests_run`, `tests_failed`, `failing`, `repaired` with each "
        "reason, `module_scope`), and account for what is left undone and why (`unfinished`).\n"
        "- **Never build the whole tree, never run the project's full test command, never build "
        f"another story's module.** A `mvn` without `-pl`, or with `-pl` naming a module outside "
        f"{declared}, is refused before it runs and costs you the turn. "
        # The scope rule reads the command as written - `-pl $m` names nothing.
        f"{MAVEN_LITERAL_MODULES_SENTENCE} The **integration pass** "
        "builds and tests the whole tree once, after every story.\n"
    )


def _maven_multirepo_build_steps(owned: str, declared: str, tmp_dir: str) -> str:
    """The Maven shell branch of `_developer_build_steps` on a multirepo workspace:
    the workspace is a trial root - the
    start repository as the directory named after it, every clone under `scratch/<repo>/` - and each
    repository is its own Maven project, so a test run is `mvn` **inside** the repository's directory,
    without `-pl` (which names a module of a reactor the repository does not have). The scope guard
    reads that directory, so prompt and guard state one rule."""
    return (
        "- **Four steps, in this order.** (1) **Implement** the tasks inside the files "
        f"{owned}. (2) Before you tick a task that writes or changes tests, **build and run the "
        "tests of the repositories you changed** with `sandbox_shell`. Each repository here is its "
        "own Maven project - the start repository is the directory named after it, every other "
        "repository you clone is under `scratch/<repo>/` - so run Maven **inside the repository's "
        "directory, without `-pl`**: `cd <start_repo> && mvn -o -q test -Dtest=<Class> "
        "-DfailIfNoTests=false` or `cd scratch/<repo> && mvn -o -q test -Dtest=<Class> "
        f"-DfailIfNoTests=false`, its output redirected under `{tmp_dir}` (`> {tmp_dir}test.log 2>&1`, "
        f"{READ_LOG_NEXT_TURN}) - never into the workspace. {STATUS_SENTENCE} Upstream modules "
        "resolve from the run's snapshot at their baseline. (3) **Read the output and fix what you "
        f"broke.** {PREEXISTING_TEST_RULE} (4) **Write the summary**: tick the "
        "tasks, fill `verification` (`built`, `tests_run`, `tests_failed`, `failing`, `repaired` with "
        "each reason, `module_scope`), and account for what is left undone and why (`unfinished`).\n"
        "- **Never build from the workspace root, never build a repository outside "
        f"{declared}, never write an aggregator `pom.xml` of your own** to reach one: a `mvn` run "
        "anywhere else is refused before it runs and costs you the turn. The **integration pass** "
        "builds and tests every repository once, after every story.\n"
    )


def _node_build_steps(owned: str, tmp_dir: str, toolchain: Toolchain) -> str:
    """The shell branch of `_developer_build_steps` under the Node toolchain:
    the workspace holds the start
    repository as the directory named after it and every clone under `scratch/<repo>/`, side by side, so
    the test command (`toolchain.test_literal`) runs inside the repository's own directory - `cd <start_repo>
    && …` or `cd scratch/<repo> && …` - never from the workspace root (no `package.json` there) and never
    over `scratch/` itself (the whole estate, `node_scope_violation`'s refusal). There is no `-am` sentence
    and no `ts-common`: a repository resolves its own dependencies into its `node_modules`. The nevers are
    the toolchain's own scope and install sentences, the text the guard's rules were written from.
    """
    test = toolchain.test_literal
    return (
        "- **Four steps, in this order.** (1) **Implement** the tasks inside the files "
        f"{owned}. (2) Before you tick a task that writes or changes tests, **build and run the "
        f"unit tests of the repository you changed** with `sandbox_shell`: `{test}` inside that "
        "repository's own directory - the start repository is the directory named after it in your "
        "workspace, every other repository you clone lands under `scratch/<repo>/` - so "
        f"`cd <start_repo> && {test}` or `cd scratch/<repo> && {test}` (when its `node_modules` is "
        "absent, install there first: `npm ci`, or the repository's own install command; "
        # The images carry a `yarn`, so a yarn repository installs as the gate does.
        f"{NODE_YARN_SENTENCE}), never from "
        "the workspace root and never over `scratch/` itself; its output redirected under "
        f"`{tmp_dir}` (`> {tmp_dir}test.log 2>&1`, {READ_LOG_NEXT_TURN}) - never into the workspace. "
        # The command bounds itself - `timeout -s KILL`, a log, no `head`/`tail`.
        f"{toolchain.timeout_sentence} "
        f"(3) **Read the output and fix what you broke.** {PREEXISTING_TEST_RULE} "
        "(4) **Write the summary**: tick the tasks, "
        "fill `verification` (`built`, `tests_run`, `tests_failed`, `failing`, `repaired` with each "
        "reason, `module_scope`), and account for what is left undone and why (`unfinished`).\n"
        "- **Never run tests under `scratch/` as a whole, never in another story's repository, never "
        f"`npm publish`, `npm link` or a global install.** {toolchain.scope_sentence} "
        f"{toolchain.install_sentence} A refused command costs you the turn. The **integration pass** "
        "runs the unit tests of every changed repository once, after every story.\n"
    )


def _estate_source_bullet(estate_source: str | None) -> str:
    """The clone source of a multirepo estate, for a child that cannot see the seed's
    preamble (an AgentCore session); `""` when unset."""
    if not estate_source:
        return ""
    return (
        "- **The organisation's other repositories are bare git repositories under "
        f"`{estate_source}`**: `git clone {estate_source}/<name>.git scratch/<name>` from the "
        "workspace root to read or change one; that clone is the deliverable for that repository.\n"
    )


#: The whole-run Developer's Delivery bullet (the reasoning is in `_developer_run_section`'s
#: docstring); a child's run section takes `CHILD_DELIVERY_BULLET` in its place.
_WHOLE_RUN_DELIVERY_BULLET = (
    "- **Delivery.** Your input's `delivery.order` lists every story of the design in build "
    "order, and this run's scope is every one of them. Build them in that order; stop only at a "
    "story boundary. For every story you do not finish — none of its tasks done, or some — add "
    "an entry to `unfinished` with the story id and the reason (`budget`, `blocked: <what>`, "
    "`design: <contradiction>`, or your own words). The plan is refused when a story with an "
    "undone task has no entry, and when an entry names a story whose tasks are all done; "
    "whether an unfinished story counts as *partial* or *not built* is computed from your "
    "`done` flags, not from the entry. Record every departure from the design — a route, "
    "signature, shared type or order built differently from what `design.md` states — in "
    "`deviations` (where the design says it, what you built, why). In `design_said`, name the "
    "story and the test-plan item or note section you departed from (`S-5 test_plan[3]`, "
    "`notes/pause-bank-architecture.md §7`); do not quote it. Deviations are reported and "
    "rendered, never judged; an empty list is a claim that you built the design as written.\n"
)


def _developer_run_section(
    workspace: Path | None,
    implement_code: bool,
    *,
    max_soft_refusals: int = DEFAULT_MAX_SOFT_REFUSALS,
    shell: bool = False,
    story: str | None = None,
    toolchain: Toolchain = MAVEN,
    estate_source: str | None = None,
    dependency_path: str | None = None,
) -> str:
    """The run-specific half of the Developer's system prompt: which of its two jobs this run is.

    A child's section (`story`) gives its toolchain's file path and test id
    as the two examples (`RUN_EXAMPLES`; neutral ones for a toolchain with none); the whole-run
    Developer's section keeps one language's.

    A Developer with a shell gets `BACKGROUND_WAIT_BULLET` after the dependency
    bullet, on every layout and toolchain - wait for a background command on its process id or a marker
    file, never in a loop on a process-name search.

    `dependency_path` (`dependency_repository`: the Maven local repository or the
    npm cache as the shell sees it) adds one bullet after the build steps of a Developer with a shell;
    `None` - not known - adds nothing.

    `estate_source` (`Settings.estate_source`, set for arm X on AgentCore) adds one
    bullet to the implementing branch naming the estate's bare repositories as the clone source; `None`
    adds nothing.

    The implementing branch carries
    the arm's brief - four steps (implement; build and run the tests of the modules you changed with
    `mvn -o -q -pl <module> -am test` before ticking a test task; read the output and fix what you broke,
    repairing a preflight failure only when related and saying so; write the summary), the four nevers
    (the whole tree, the full test command, another story's module, a rewind) and the shared tree rule
    (`implementer_tree_rule`, the text the integration brief carries too) - when `shell` is true, i.e. the
    Developer was built with a sandbox. Maven output goes under `/tmp/<story>/` (`/tmp/developer/` for the
    whole-run Developer), never into the shared workspace. Without a shell (the dry run, `--no-sandbox`)
    the section says so instead of promising one.

    `toolchain` is forwarded to `_developer_build_steps` and decides nothing else -
    the plan-only branch, the write rule, the tree rule and the artifact rules are the same under Maven
    and Node; `build_developer` passes `toolchain_for(settings.toolchain)`.

    Appended after the authoring guidance rather than written into `developer.md`, because it is the
    one part of that prompt which is not the same in every run. `developer.md` therefore states the
    task-list rules and points at "the run section below" instead of naming a default, so the file
    cannot drift out of agreement with the configuration.

    **Writes are specified workspace-relative.** An absolute path under the workspace is a
    ~90-character prefix reproduced from memory with no margin, and one wrong word in it is a write
    the Guardrail refuses with nowhere to correct it, since each role runs exactly once in an acyclic
    graph. `guardrails/hooks.py::_anchor` resolves a relative
    path against the run workspace and rewrites it to absolute before `file_editor` — which resolves
    against the process cwd — receives it, so the short form is the one the model cannot get wrong.
    Absolute is still accepted and checked identically. Every path in the
    `Implementation` artifact is workspace-relative too: one convention, and the second bullet says
    so out loud.

    **The `done` tick is settled against the acceptance criteria the task cites**:
    `design_gate` carries the requirements into
    this role's input. What the requirements are *for* is stated once, in `developer.md`, since
    it is true of a plan-only run too; only the tick is here, because only an implementing run ticks.

    **The Delivery paragraph states the run's scope — every story, in `delivery.order`.**
    It is stated as facts about what the gate does with the plan: `TaskPlan` refuses an
    `unfinished` set that disagrees with the ticks and `task_gate` refuses an entry naming a story
    the design does not declare, so the rule the model reads and the rule its plan is checked
    against are one text. The plan-only section carries the corresponding sentence — `unfinished`
    must be empty, because nothing is built by configuration — since the same validator refuses an
    entry on a plan whose `implemented` is false; `deviations` is the one list a planner may fill.
    Neither list is verified: an `unfinished` entry is the Developer's self-report of *scope*, as
    the tick is of *fulfilment*.

    **The tick is `done` on the structured task, and nothing else.**
    `TaskPlan._coherent` reads `done` and `implementation` only. `task_gate`
    writes `tasks.md` from `nodes/render.render_tasks`, whose checklist reads the box off `Task.done`,
    and `markdown` is the plan's Overview (purpose, approach, rationale, assumptions; target under ~400
    words), so a checkbox the model wrote would be a second copy of a claim it had already made —
    paid for in output tokens and read by nothing. The plan-only rule keeps both halves (every `done`
    false, no `implementation`); the implementing rule keeps its referent (the criteria the task
    cites).
    """
    if not implement_code:
        return (
            "# This run: **plan only**\n\n"
            "This run is configured not to implement code (`implement_code` is off), so your "
            "deliverable is `tasks.md` and nothing else.\n\n"
            "- Produce the task list as structured `tasks`, and the plan's Overview in `markdown`; "
            "the checklist in `tasks.md` is rendered from the tasks.\n"
            "- Leave **every** task unticked: `done` false on every structured task. Nothing was "
            "implemented, so a ticked task would be a claim about work nobody did.\n"
            "- Attach **no** `implementation`. The artifact is rejected if you set `done` true "
            "without one, and equally if you attach one without ticking anything.\n"
            "- You have **no write tool.** `file_editor` is not in your tool list and not in your "
            "allowlist, so an attempt to write a file is refused before it runs. Do not plan around "
            "writing one, and do not report having written one.\n"
            "- `unfinished` must be empty — nothing is built by configuration, so there is no "
            "unfinished work to account for — and `deviations` may record contradictions found "
            "while planning. In `design_said`, name the story and the test-plan item or note section "
            "(`S-5 test_plan[3]`, `notes/pause-bank-architecture.md §7`); do not quote it.\n"
        )
    # A child's two examples are its toolchain's; the whole-run Developer's
    # are one language's.
    path_example, test_example = (
        RUN_EXAMPLES.get(toolchain.name, RUN_EXAMPLES_NEUTRAL) if story else _WHOLE_RUN_EXAMPLES
    )
    return (
        "# This run: **plan and implement**\n\n"
        "This run is configured to implement code (`implement_code` is on), so plan first — the "
        "structured `tasks` that `tasks.md` is rendered from — and then build the plan.\n\n"
        f"- Write only inside `{workspace}`, using `file_editor` with **workspace-relative** paths — "
        f"`{path_example}`, not that whole prefix again. They are anchored to that directory before the "
        "tool runs. An absolute path under the workspace is still accepted, but relative is the "
        "normal form because there is nothing to reproduce, so a mistyped prefix cannot end the run. "
        "Any path outside the workspace, including one that climbs out with `..`, is refused before "
        "it runs.\n"
        f"- {implementer_tree_rule(max_soft_refusals)}\n"
        f"{_developer_build_steps(story, shell, toolchain, multirepo=bool(estate_source))}"
        f"{_dependency_bullet(dependency_path, toolchain) if shell else ''}"
        f"{BACKGROUND_WAIT_BULLET if shell else ''}"
        f"{_estate_source_bullet(estate_source)}"
        "- Mark each task done **as you complete it**: `done` true on the structured task. The "
        "checklist in `tasks.md` is rendered from those flags; you write no checkbox. Tick a task "
        "when the work satisfies the acceptance criteria that task cites — the criteria are in your "
        "input, so check them — not on the strength of the design alone.\n"
        "- Cover the work with tests, and give the command that runs them in `test_command`.\n"
        "- Attach an `Implementation` listing the files you added, the files you changed and the "
        "tests you added. Every path in it is **workspace-relative** — the same form as your writes "
        "above — and every path is checked against the filesystem and against the workspace's state "
        "before this run began, so list what you actually did and nothing else.\n"
        "- `files_added` is **only for files that did not exist before you started.** A file that "
        "was already there and that you edited goes in `files_modified` — that is not a lesser "
        "result, it is the honest one, and a change that adds no file at all is normal. An addition "
        "is checked against the workspace's prior state and fails if the file was already there; a "
        "modification fails if the content is unchanged. A file you only read, or merely mention in "
        "a manifest or a build file, belongs in neither.\n"
        "- `files_added`, `files_modified` and `tests_added` are **file paths only.** Never a test "
        f"name or a {'test' if story else 'node'} id such as `{test_example}` — that is not a file, so it fails the "
        "check even when the code behind it is correct. A test file counts in `tests_added` whether "
        "you created it or added cases to one that existed; if it existed, list it in "
        "`files_modified` too.\n"
        # A fan-out child's scope is its story, not every story in order.
        + (CHILD_DELIVERY_BULLET if story else _WHOLE_RUN_DELIVERY_BULLET)
    )


def implementer_tree_rule(max_soft_refusals: int = DEFAULT_MAX_SOFT_REFUSALS) -> str:
    """The one tree rule every implementing agent hears: a story child's run section and the
    integration brief carry this same text, so the two assignments of the role cannot drift.

    Three things, in the order the model needs them: the rule and the forms it covers (so the first
    refusal is not a surprise), what a refusal costs (one turn, and the N-th the agent's run - the bound
    `Settings.max_soft_refusals` sets, which is why it is a parameter), and the sentence that removes the
    motive: the preflight list is the baseline and it is already in the input as the
    `PREFLIGHT_FAILED_TESTS` line, so re-measuring it by moving the tree buys nothing.
    """
    return (
        "Never rewind the working tree: `git stash`, `checkout`, `switch`, `restore`, `reset` and "
        "`clean` are refused before they run, each refusal costs you the turn, and refusal "
        f"{max_soft_refusals} of {max_soft_refusals} ends your run - the workspace is the tree this "
        "run's diff is taken from and every story's work. Compare against the baseline with "
        "`git show HEAD:<path>` or `git diff`. The preflight list is your baseline: its results are "
        "already in your input (the `PREFLIGHT_FAILED_TESTS` line), so never re-measure the baseline "
        "by moving the tree."
    )


def integration_brief(
    max_soft_refusals: int = DEFAULT_MAX_SOFT_REFUSALS,
    toolchain: Toolchain = MAVEN,
    shell_timeout_s: int = DEFAULT_INTEGRATION_SHELL_TIMEOUT_S,
    *,
    multirepo: bool = False,
) -> str:
    """The integration pass's system prompt: the brief, with one lead sentence saying what ran
    before it and the shared tree
    rule - not `developer.md` and its authoring guidance, because this assignment's output is an
    `IntegrationReport`, not a document.

    **Its size is load-bearing** - every sentence is an instruction and the whole prompt is the
    cacheable prefix - so additions stay terse. What its sentences are for: `workspace_present`
    (a three-state field), the durability sentence (which directory an artifact records), `build_ok`
    as the exit status with `compiled` beside it, and the tree rule.

    The hygiene sentences after the repair sentence: the run's snapshot is the repository and the
    gate's is not the pass's (the Guardrail's `install` rule refuses a whole-tree install only after
    the turn is spent; the sentence removes the motive), and the test reports are read once, with one
    bounded command.

    Under Maven the run is scoped: `mvn -o -fae -pl <changed modules> -amd test` - the list arrives
    in the pass's input as the `## Changed modules` block `nodes/integration.changed_modules_block`
    appends - with the rule for the full reactor (only when `-amd` reaches more than half of it or
    the root `pom.xml` / a shared module changed), and a second whole-tree run must be justified in
    `IntegrationReport.build_scope`. No `-T`: a session's hard open-files limit can be 1,024, and on
    2 vCPU a second thread buys little. One parenthetical sentence after the Surefire read says the
    compiler is forked by `.mvn/maven.config` on AgentCore (`agent_server.write_maven_config` writes
    the file into the materialised tree under a hard open-files limit ≤ 4,096), so the pass does not
    re-run with `-Dmaven.compiler.fork=true` by hand.

    `toolchain`: only the hygiene sentences differ - the install rule, the test run and the report
    read; the head and tail around them are shared. Under `NODE` they are
    `toolchain.install_sentence`, `toolchain.whole_literal` in every changed repository (the start
    repository and each `scratch/<repo>` with a diff, inside its own directory) and one bounded JUnit
    read under `test/results/` or `junit*.xml`, with repaired tests named in the Node id shape
    `<repository>::<suite>::<test name>`.

    For both toolchains: the run is in the foreground, with `timeout` up to `shell_timeout_s`
    (`Settings.integration_shell_timeout_s`, 3,600 by default), never backgrounded (the Guardrail's
    `background` rule refuses `nohup … &`, `setsid` and a trailing `&` for every role);
    `design/conventions.md` is checked against what the stories built and every divergence reported
    in `IntegrationReport.convention_divergences` - the pass is the first place two stories' readings
    of one decision meet; the suites of independent repositories start together, one shell call per
    repository in the same turn, each reported under `IntegrationReport.by_repository` (the pass's
    sandbox gates its builds at `developer_concurrency` and the keyed lock serialises one
    repository's); and the pass's own notes and logs go under `.aa/` or `/tmp`, never elsewhere in
    the workspace (`.aa/` is on every diff writer's exclusion list).
    """
    if toolchain.name == MAVEN.name:
        hygiene = (
            "Never `mvn install` or `deploy`, never `-Dmaven.repo.local=…`: this session resolves from the "
            "run's Maven snapshot and installs nothing into any repository — the gate's is not yours; both "
            "are refused before they run. "
            # The scoped run.
            "Run `mvn -o -fae -pl <changed modules> -amd test` (the list is in your input; 2 vCPU, 1,024 open files); the full reactor (`mvn -o -fae test`) only when `-amd` reaches more than half of it or the root `pom.xml` / a shared module changed, and a second whole-tree run must be justified in `build_scope`;"
            " read Surefire with one bounded command "
            "(`grep -l -E '<(failure|error)' */target/surefire-reports/*.xml`), never a per-module loop. "
            # The compiler-fork note.
            "(On AgentCore the compiler is forked by `.mvn/maven.config`.) "
            # The status sentence the Node brief carries in its timeout note
            # and every child brief carries.
            f"{STATUS_SENTENCE} "
        )
    else:
        hygiene = (
            # Only the changed repositories; independent suites start in one turn.
            f"{toolchain.install_sentence} Install and run `{toolchain.whole_literal}` per changed "
            "repository (the start repository and each `scratch/<repo>` with a diff, inside its own "
            "directory) and read JUnit XML under `test/results/` or `junit*.xml` with one bounded "
            "command, never a "
            "per-file loop; name repaired tests `<repository>::<suite>::<test name>`. "
            # `timeout -s KILL`, a log, no `head`/`tail`.
            f"{toolchain.timeout_sentence} "
        )
    # The brief's text is the prompt file `[agents.developer_integration]`
    # names (or its inline `system_prompt`), with these slots.
    notes_rule = (
        # On a multirepo workspace the pass's own notes are not a change.
        "Your own notes go under `.aa/` or `/tmp`, never into a repository's tree or the "
        "workspace root: only the stories' changes belong in a repository's diff. "
        if multirepo
        # One repository: the pass's notes and logs stay out of the workspace's tree.
        else "Your own notes and logs go under `.aa/` or `/tmp`, never elsewhere in the workspace. "
    )
    text = agent_prompt(AGENT_INTEGRATION)
    for name, value in (
        ("hygiene", hygiene),
        ("shell_timeout_s", str(shell_timeout_s)),
        ("background_wait_sentence", BACKGROUND_WAIT_SENTENCE),
        ("working_dir", SANDBOX_WORKING_DIR),
        ("notes_rule", notes_rule),
        ("tree_rule", implementer_tree_rule(max_soft_refusals)),
    ):
        text = text.replace("{{" + name + "}}", value)
    return text


def _developer_story_section(story: str) -> str:
    """The extra section a *per-story* Developer gets, and nothing but a whole-run one gets.

    Appended after `_developer_run_section` for the same reason that section is appended after the
    authoring guidance: it is the part of this prompt that is not the same in every run — and here, not
    even the same for every Agent in one run.

    **Everything it says is a fact about the merge, not an exhortation.** Each numbered point exists
    because `nodes/dev_pool.py` does something specific with what comes back, and a child that did not
    know would produce a plan the merge has to repair in band:

    - ids are renumbered `<story>/<id>` (`dev_pool.ID_SEPARATOR`), so numbering from 1 is right rather
      than merely allowed, and a child inventing a globally-unique scheme of its own would make the
      merged ids unreadable;
    - a `depends_on` naming an id no slice holds is **dropped** with a finding
      (`dev_pool._resolve_dependency`), so a child guessing at a peer's numbering loses the edge;
    - `story_ids` is led by the owning story and a claim on an unassigned story is dropped, so citing
      another story buys nothing;
    - the reverse requirement-coverage check runs over the **union** of every slice
      (`task_gate`), so this child has to cover the requirements *its* story cites, and a requirement
      it leaves uncovered is not made good by a peer unless that peer's story cites it too.

    **And one thing it discloses rather than instructs.** This child is not sent `design.md`: its
    input is a **story
    note** (`dev_pool._story_note`) pointing at `stories/<id>.md` and the pages of the requirements it
    cites under the run's `shared/`. So the architect's prose — where a cross-story convention would
    live — is absent from its input, and the section says so: a child
    told it can see the whole design would look for what it has not got.
    The architect's Overview is on `design/overview.md`, which the hand-off note in
    the same input names, and nothing verifies the child read it.
    """
    return (
        f"# Your slice of this run: story `{story}`\n\n"
        f"You are **one of several Developer agents on this run**, and you own exactly one user "
        f"story: `{story}`. Your input holds a story note pointing at your story page "
        f"(`stories/{story}.md`) and the pages of the requirements it cites, not the architect's "
        f"`design.md` and not the other stories. The shared conventions you own and consume - the "
        f"decisions two or more stories must agree on - are on your story page and, whole, in "
        f"`design/conventions.md`. The blast-radius rows your story repairs are in your story note "
        f"and on your story page: plan from those, and read `design/blast_radius.md` - the whole "
        f"record - only when an edit of yours reaches a component they do not name. "
        f"The pipeline merges every agent's plan "
        f"into the single `tasks.md` this run delivers; no agent, including you, writes that file.\n\n"
        f"- Plan **only** story `{story}`. Do not plan, describe or report work for another story.\n"
        f"- Number your tasks from `1` as you normally would. The merge prefixes every id with your "
        f"story — `1` becomes `{story}/1` — so your numbering only has to be unique within your own "
        f"plan.\n"
        f"- `depends_on` may name **your own** task ids. You cannot know a peer's numbering, so do "
        f"not guess at one: a dependency naming an id no agent produced is dropped, and the ordering "
        f"claim goes with it.\n"
        f"- Put `{story}` in every task's `story_ids`. A claim on a story nobody was assigned is "
        f"dropped.\n"
        f"- Cover **every requirement your story cites.** Coverage is checked across all the agents' "
        f"plans together, so a requirement yours cites and your tasks miss is a gap no peer fills.\n"
        f"- Other agents may be writing this workspace at the same time. Touch only the paths your "
        f"own story needs; a file another story owns is not yours to edit, even to improve.\n"
    )


def build_blast_radius_tools(
    lorekeeper_tools: Sequence[Any], ledger: RunLedger | None, *, role: str
) -> list[Any]:
    """The `blast_radius_of` tool for one agent, or `[]`.

    Built over the advertised `space_blast_radius` MCP tool's own client (`space_blast_radius.caller_for`)
    and the run's shared workspace (`ledger["shared"]`), so every agent of the run - the Business Agent,
    the Architect and its segment agents, the Developer and its children, the researchers - reads and
    writes the one `shared/blast_radius/` set of pages. No advertised tool, or a ledger without a shared
    workspace builds nothing: the prompts'
    "when `blast_radius_of` is among your tools" clause carries the conditional. `role` is what the
    tool's trace event names; the per-agent `tool` events attribute each call exactly.
    """
    if ledger is None or "shared" not in ledger:
        return []
    caller = caller_for(lorekeeper_tools)
    if caller is None:
        return []
    # `cache_scope`: a container that fell back
    # to a private `shared/` (`agent_main.local_ledger`'s `shared_scope`) says so in every event; the
    # host's roles and a container given the mount are `shared`.
    scope = CACHE_PRIVATE if ledger.get("shared_scope") == "private" else CACHE_SHARED
    return [
        build_blast_radius_tool(
            shared_dir(ledger), caller, ledger=ledger, role=role, cache_scope=scope
        )
    ]


def _efs_surface(ledger: RunLedger | None) -> tuple[str, ...]:
    """The `efs` Guardrail rule's shared surface: the run's `shared/` and the run
    directory (the agent's own directory lives under it), or nothing for a ledger-less build - the rule
    then refuses every write under the mount, which a dry run never attempts."""
    if ledger is None or "shared" not in ledger or "run_dir" not in ledger:
        return ()
    return (str(ledger["shared"]), str(ledger["run_dir"]))


def build_developer(
    *,
    settings: Settings,
    model: BedrockModel,
    lorekeeper_tools: list[Any],
    workspace: Path | None,
    extra_tools: Sequence[Any] = (),
    retry: TransientModelRetry | None = None,
    ledger: RunLedger | None = None,
    story: str | None = None,
    read_only_tools: set[str] | None = None,
    soft_guardrail: bool = False,
    system_prompt_preamble: str = "",
    shared_tools: Sequence[Any] = (),
    blast_radius_tools: Sequence[Any] = (),
    sandbox: Sandbox | None = None,
    integration: bool = False,
    build_scope: Sequence[str] | None = None,
) -> Agent:
    """A Developer: `tasks.md`, and the code for it if this run implements code.

    The sandbox is wrapped per agent in `roles/sandbox.BuildLockedSandbox` under this
    agent's label - every `mvn` of the run takes one lock, `<workspace>/.aa-build.lock` - and `build_scope`
    reaches the `Guardrail`: a story child's `writes_under` (its `mvn` must name one of its own modules),
    `None` for the whole-run Developer and the integration pass.

    One builder for three assignments: `story is None and not integration` is the whole-run Developer,
    `story="S-1"` a fan-out child, `integration=True` the **integration pass** (label
    `config.INTEGRATION_LABEL`, prompt `integration_brief`, output `IntegrationReport`, no segments, no
    hand-off recorder). `sandbox` is the run's container (host path) or the
    in-container `LocalSandbox`; on an implementing run its two tools are vended onto the Agent by the SDK
    and admitted here by name as `Guardrail.container_tools`, with `SANDBOX_WORKING_DIR` as the anchor for
    a relative container path (the host jail stays `workspace`, the write tool's). Every Developer-family
    guard is **soft and bounded** by `Settings.max_soft_refusals`,
    so a refused build or rewind costs a turn and the N-th the agent's run; `soft_guardrail`
    is accepted for the callers that pass it and decides nothing. A plan-only run hands the Agent no
    sandbox and admits no sandbox tool, as it holds no write tool.

    **`story` is the whole difference between the two shapes this function builds**,
    and it is one parameter rather than a second function because every
    line below is the same for both and a copy would be free to drift:

    - `story is None` — **the one Developer of a run**, which is the default. It records under the bare name `developer` and it carries the
      `NodeInputRecorder`, because it *is* the receiving Agent of the `design_gate -> developer`
      handoff.
    - `story="S1"` — **one child of a `nodes/dev_pool.DevPool` fan-out.** It records under
      `config.role_label("developer", "S1")`, so nothing it spends lands in a peer's total, and it
      carries **no** `NodeInputRecorder`: the handoff is the *node's* input, the children are each sent
      a slice of it, and N recorders under one filename would leave `sa_to_dev.md` holding whichever
      slice was written first while claiming to be what the node received. The dispatcher records it
      once instead, through `handoffs.record_node_input`.

    The label reaches **four** places and all four are the point of it: the `RoleActivityRecorder`
    (which keys `activity_by_role`, `usage_by_role` and `context_by_role`), the `RoleHistoryRepair`
    (which labels its trace events), the `Guardrail` (which names the role in a refusal), and the
    `TransientModelRetry` (which keys `ledger["model_retries"]` and names the file
    `_document_exhaustion` writes). The Agent's own `name` is the label too, so an SDK-level diagnostic
    says which child it is about.

    **What the label must not reach is `Settings.model_for`**, which is a plain dict lookup over
    `ROLE_TIERS` and raises `KeyError` for `developer[S1]`. `model` and `retry` are
    therefore arguments here rather than resolved inside, and the
    dispatcher folds through `config.role_family` before asking for either. Stated because it is a
    crash rather than a degradation, and it is one line away in any caller that forgets.

    **The write tool is conditional on `settings.implement_code`, and that is the most important
    property of this function.** "Do not write any code" is not something the model is asked to
    respect: when the setting is false the Developer is constructed with no `file_editor` in
    `tools`, and `developer_allowed_tools(..., implement_code=False)` leaves the tool's name out of
    the `Guardrail` allowlist as well. So a plan-only run *cannot* write a file — there is nothing to
    call, and a call that arrived by any other route is refused by name before it runs. The
    guarantee is a property of the object graph rather than a sentence in a prompt, which is the
    only form of it that survives a model deciding to be helpful. `Settings.implement_code` defaults
    to false, so this is the ordinary shape of a run.

    `extra_tools` is an injection seam for a *caller* that has a capability this pipeline does not
    ship, and it is empty in every real run. It exists because the A/B harness's multi-repo layout
    serves each service as its own git remote, and the pipeline needs a way to materialise a peer.
    The capability itself stays in the harness
    (`autonomous_agent/harness/arm_x_tools.py`); what lives here is only the seam, because `scope_tools` drops any
    tool that is not a known Lorekeeper name and the `Guardrail` refuses any name outside the
    allowlist, so there is no other way in from outside. Injected tools bypass `scope_tools` by
    construction - they are not Lorekeeper tools - and are admitted to the allowlist by name below.
    They are admitted whatever `implement_code` says: a caller that injects a tool is asking for it,
    and the write-tool branch above is about the capability *this module* ships.

    `retry` is filled in rather than defaulted away: `Agent(retry_strategy=None)` means *one attempt,
    never retry*, so leaving it None here would silently drop the retry for any caller that
    did not pass a strategy. A strategy built without a ledger retries and cannot account for it.

    `shared_tools` is the run's `shared_read`, `shared_write`
    and `shared_list`, built once by `build_roles` over `ledger["shared"]` and handed here the way
    `lorekeeper_tools` is - in the tool list, admitted by name in the allowlist, **and named in
    `read_only_tools`**. That last is not a courtesy: the tools take a run-relative `path`
    (`stories/S-7.md`) that is relative to `shared/`, a *sibling* of this role's jail, so an un-exempt
    call would have it anchored to `workspace/` and refused by the tool's own jail
    (`shared_workspace.resolve_inside`). The tools bound themselves; the guardrail bounds the name.
    Empty by default.

    The system prompt is `developer.md`, then the authoring guidance, then `_developer_run_section` —
    role, then how to write the document, then which of the two jobs this run is.
    """
    # The tools `[agents.<this assignment>] tools` approves, of the product's own - the store
    # reads, the write tool, the shared and blast-radius tools, the sandbox's two. A caller's injected
    # tools (`extra_tools`, a full-scope store tool) are approved by the seam that handed them in.
    agent_name = (
        AGENT_INTEGRATION if integration else AGENT_STORY if story is not None else "developer"
    )
    lorekeeper_tools = approved_tools(agent_name, lorekeeper_tools, among=LOREKEEPER_READ_TOOLS)
    shared_tools = approved_tools(agent_name, shared_tools)
    blast_radius_tools = approved_tools(agent_name, blast_radius_tools)
    names = {tool_name_of(t) for t in lorekeeper_tools}
    extra_names = {tool_name_of(t) for t in extra_tools}
    # The blast-radius wrapper rides with the shared tools - in the list,
    # in the allowlist and in `read_only_tools`, for the reason the shared tools are there.
    shared_names = {tool_name_of(t) for t in shared_tools} | {
        tool_name_of(t) for t in blast_radius_tools
    }
    write_tools = approved_tools(agent_name, [WRITE_TOOL] if settings.implement_code else [])
    if integration and story is not None:
        raise ValueError("the integration pass is the whole tree's, not a story's")
    # The product's toolchain, resolved once
    # from `Settings.toolchain` and handed to the brief this agent reads *and* to the Guardrail that checks
    # its shell commands, so the rule the model is told and the rule it is held to are one toolchain's.
    toolchain = toolchain_for(settings.toolchain)
    # The sandbox's two tools: the SDK vends them onto the Agent from the object, so they are
    # admitted by name here - as `container_tools`, their paths the container's - and only on a run that
    # implements code, the branch the write tool already takes.
    sandbox_tool_names = (
        approved_names(agent_name, SANDBOX_TOOLS)
        if sandbox is not None and settings.implement_code
        else set()
    )
    # One composer, from `config.role_label`, so the name this Agent records under is built where the
    # convention is defined rather than spelled here. Strict on purpose: an empty story id raises at
    # build time, before any model call, which is the trade that function documents.
    #: The tool objects this agent's builder withheld, for its `role`/`settings` event.
    withheld_tools: list[Any] = []
    if integration:
        label = INTEGRATION_LABEL
        # The pass holds no tool of another server, nor the uncalled document read.
        lorekeeper_tools, withheld_store_tools = role_tools(label, lorekeeper_tools)
        extra_tools, withheld_extra_tools = role_tools(label, extra_tools)
        withheld_tools = [*withheld_store_tools, *withheld_extra_tools]
        output_model: type[BaseModel] = INTEGRATION_OUTPUT_MODEL
        output_models: tuple[type[BaseModel], ...] = ()
        system_prompt = _preamble_text(system_prompt_preamble) + integration_brief(
            settings.max_soft_refusals,
            toolchain=toolchain,
            shell_timeout_s=settings.integration_shell_timeout_s,
            multirepo=bool(settings.estate_source),
        )
    else:
        label = "developer" if story is None else role_label("developer", story)
        output_model = ROLE_OUTPUT_MODELS["developer"]
        output_models = segment_output_models("developer")
        # A child's brief and tool list hold what a child uses.
        withheld: list[str] = []
        if story is not None:
            handed = [*lorekeeper_tools, *extra_tools]
            lorekeeper_tools, withheld_store = child_tools(lorekeeper_tools)
            extra_tools, withheld_extra = child_tools(extra_tools)
            withheld = sorted({*withheld_store, *withheld_extra})
            # The same cut, as tool objects, sized on the child's `role`/`settings` event.
            withheld_tools = [t for t in handed if tool_name_of(t) in set(withheld)]
        authoring = (
            _child_authoring_prompt(toolchain)
            if story is not None
            # The whole-run Developer's fallback guidelines name the run's toolchain or
            # none, with its steering file's three sections, which a child's leave out.
            else _authoring_prompt("developer", toolchain=toolchain)
        )
        # `shell` says whether the role has a shell tool; the call builds prompt text and
        # starts no process.
        run_section = _developer_run_section(  # nosec B604
            workspace,
            settings.implement_code,
            max_soft_refusals=settings.max_soft_refusals,
            shell=bool(sandbox_tool_names),
            story=story,
            toolchain=toolchain,
            estate_source=settings.estate_source,
            dependency_path=dependency_repository(settings, toolchain, sandbox=sandbox),
        )
        system_prompt = (
            f"{_preamble_text(system_prompt_preamble)}{authoring}\n\n"
            f"{run_section}" + (f"\n{_developer_story_section(story)}" if story is not None else "")
        )
    # The run's build lock, around this agent's own sandbox object: `locked_sandbox` vends the
    # same two tools, bound to the wrapper, so every `mvn` the agent runs is serialised against the
    # run's other builds and a contended wait is a `build_lock` event under this label.
    agent_sandbox: Sandbox | None = (
        # The run's toolchain picks the keys - a Node build locks its repository, not
        # the whole tree.
        locked_sandbox(
            sandbox,
            ledger=ledger,
            role=label,
            workspace=workspace,
            toolchain=toolchain,
            # The per-call `timeout` cap - the integration pass's window is the
            # setting, a story child's `DEFAULT_CHILD_SHELL_TIMEOUT_S`; the whole-run Developer keeps
            # an uncapped shell (it builds the whole tree and has no fan-out sibling to starve).
            max_timeout_s=(
                float(settings.integration_shell_timeout_s)
                if integration
                else float(DEFAULT_CHILD_SHELL_TIMEOUT_S) if story is not None else None
            ),
            # The pass's per-repository suites run together, at most
            # `developer_concurrency` builds at once (no gate under `agentcore`, where it is `None`).
            build_width=settings.developer_concurrency if integration else None,
            # Every Developer-family agent's builds share the run's slots - at
            # most `max_concurrent_builds` in flight on the lock file, whatever their keys.
            max_builds=settings.max_concurrent_builds,
            # One build or test call of the pass is limited well under its window;
            # a child's limit is its cap above.
            build_call_max_s=float(settings.integration_call_max_s) if integration else None,
            # A selection that completed earlier in this session bounds its
            # repeats - a child's and the pass's alike; the lower of this and the clamp wins.
            repeat_multiple=float(settings.repeat_call_multiple),
            repeat_floor_s=float(settings.repeat_call_floor_s),
            # The storage mount the guard's `find` rule knows - a build
            # joined with a search rooted there has no selection.
            search_roots=(DEFAULT_EFS_ROOT,),
        )
        if sandbox is not None and settings.implement_code
        else None
    )
    tools = [*lorekeeper_tools, *write_tools, *extra_tools, *shared_tools, *blast_radius_tools]
    if story is not None and ledger is not None:
        # What this child starts from, on the trace - so a reader can see the cut.
        with contextlib.suppress(Exception):
            log_audit_event(
                ledger,
                {
                    "node": "developer",
                    "phase": "child_start",
                    "role": label,
                    "tools_held": len(tools) + len(sandbox_tool_names),
                    "tools_withheld": withheld,
                    "system_prompt_chars": len(system_prompt),
                    "sections_dropped": list(CHILD_DROPPED_SECTIONS),
                    # The plan sketch's output tool as this child's requests carry it.
                    "sketch_schema_chars": sketch_schema_chars("developer"),
                    # What the brief was cut by - the whole-run sentences, the fallback.
                    **child_brief_facts(toolchain, settings.implement_code),
                },
            )
    return Agent(
        # The conversation stays whole between this Agent's invocations (re-asks).
        conversation_manager=whole_conversation(),
        name=label,
        model=model,
        system_prompt=system_prompt,
        tools=tools,
        sandbox=agent_sandbox,
        retry_strategy=retry if retry is not None else build_model_retry(label),
        hooks=[
            # Before the Guardrail deliberately: both observe BeforeToolCallEvent and the
            # Guardrail refuses by raising, so only a callback registered ahead of it sees
            # the attempt. attempted - completed is what yields denied_tool_calls.
            RoleActivityRecorder(label, ledger),
            # `AfterToolCallEvent`, which the recorder above also observes (to count and to record `ok`),
            # so its place in this list is not load-bearing; what is is that it runs at all. It compacts,
            # caps and elides this role's tool traffic as it lands - see `context_hook.py` and
            # `Settings.bound_context` for the switch the harness measures it with.
            ContextBounder(label, ledger, enabled=settings.bound_context),
            # Answers a call of a tool withdrawn for the run and counts the failures of the tools
            # under the limit; nothing with `Settings.tool_failure_limit` 0.
            *breaker_hooks(label, ledger, settings),
            # Beside the recorder, and on a *different* event - `BeforeModelCallEvent` - so unlike
            # the pair around it, its position in this list is not load-bearing. It walks this
            # role's own conversation before each request and repairs a `toolUse` that no
            # `toolResult` answers: a failure the provider refuses the request for, invisible in
            # every counter the run keeps. It grants nothing and reaches nothing new; see
            # `history.py` for the mechanism, and for the unsanctioned mutation of SDK
            # state the repair is.
            RoleHistoryRepair(label, ledger),
            # `BeforeModelCallEvent`, first call only: the `role`/`settings` event, written here
            # rather than at construction so a role that is built and never run
            # - every role container builds the whole set - leaves no event. Position not load-bearing.
            RoleSettingsRecorder(
                label,
                ledger,
                settings.built_model(role_family(label)),
                settings,
                withheld=withheld_tools,
                # What the whole-run Developer's fallback guidelines left out (a child's
                # are on its `child_start` event; the integration pass has none).
                facts=(
                    fallback_facts("developer", toolchain)
                    if story is None and not integration
                    else None
                ),
            ),
            # A fan-out child only, and **after** the repair on the same `BeforeModelCallEvent`:
            # the repair reads the history first, then this clears the text of tool results older than
            # `keep_turns` once per crossing of `clear_at` tokens, keeping every id the repair relies on.
            # The single Developer, the integration pass and the preflight are built here too and get
            # none: the growth is the children's, and the
            # integration pass's history is the whole tree's build log, which it reads back. Inert at
            # the default `clear_at` 0.
            *(
                [
                    ContextWindow(
                        label,
                        ledger,
                        clear_at=settings.child_context_clear_at,
                        keep_turns=settings.child_context_keep_turns,
                    )
                ]
                if story is not None
                else []
            ),
            Guardrail(
                role=label,
                allowed_tools=developer_allowed_tools(
                    names, extra_names | shared_names, implement_code=bool(write_tools)
                )
                | sandbox_tool_names,
                workspace=workspace,
                output_model=output_model,
                output_models=output_models,
                # The sandbox's tools act inside the container:
                # exempt from the host path check, a relative path anchored to
                # the container's working directory rather than to the host jail.
                container_tools=set(sandbox_tool_names),
                container_root=SANDBOX_WORKING_DIR if sandbox_tool_names else None,
                # `file_editor` writes through this agent's sandbox, so beside a run
                # container (`DockerSandbox`, a foreign filesystem mounted at `/workspace`) its jailed host
                # paths are handed to the tool as container paths. A `LocalSandbox` runs in this process's
                # own filesystem, and without a sandbox the editor is on the host: no translation.
                sandbox_routed_tools=(
                    {WRITE_TOOL.tool_name}
                    if sandbox_tool_names and not isinstance(sandbox, LocalSandbox)
                    else set()
                ),
                build_scope=build_scope,
                # The workspace is a trial root exactly when the estate is named.
                multirepo=bool(settings.estate_source),
                # The `clone` rule's origin - the estate's bare repositories.
                estate_source=settings.estate_source,
                # The workspace's build roots, resolved once per run where the
                # tree is readable and kept on the ledger, so the `threads` rule does not depend on
                # this process seeing the tree. A Maven run's only.
                build_roots=(
                    resolved_build_roots(ledger, workspace)
                    if toolchain.name == MAVEN.name
                    else None
                ),
                # The scope and install rules a shell command is checked against are this toolchain's
                # - the one the brief above was rendered from.
                toolchain=toolchain,
                # The `background` rule's message names the integration pass's window.
                integration_shell_timeout_s=settings.integration_shell_timeout_s,
                # The `efs` rule's shared surface: the run's `shared/` and the agent's own run
                # directory are the only places under the EFS mount this agent may write.
                efs_allowed=_efs_surface(ledger),
                # Lorekeeper is a remote read-only graph: its `file_path` names a file
                # in a repository this pipeline has no checkout of, so it is a lookup
                # key rather than an access. See Guardrail.read_only_tools. `read_only_tools`
                # arrives as a parameter only from `build_roles`' full-scope seam, which widens
                # it to every advertised Lorekeeper name; every other caller gets the default.
                # The shared tools join it for the reason the docstring gives: their `path` is
                # relative to `shared/`, not to this jail, and the tool refuses its own escapes.
                read_only_tools=set(
                    read_only_tools if read_only_tools is not None else LOREKEEPER_READ_TOOLS
                )
                | shared_names,
                # Soft and bounded for the whole Developer family: a
                # refused build, rewind or path reaches the model as a cancelled call carrying the message
                # and its count, the N-th (`Settings.max_soft_refusals`) raises - a child's attempt fails
                # and the pool retries it, the integration pass is reported by its frame.
                soft=agent_soft(agent_name),
                max_soft_refusals=settings.max_soft_refusals,
                # Relocated reads: the ledger only so a `file_editor view` of a
                # path outside the workspace, corrected to the worktree file, is written to
                # `trace.jsonl` beside the recorder's raw `attempt` event. Children too - they are
                # built here.
                ledger=ledger,
            ),
            # Additive, and after the Guardrail rather than instead of it. The architect -> developer
            # handoff is a Graph-assembled `list[ContentBlock]` exactly like the business ->
            # architect one: `Graph._build_node_input` composes it, hands it to the agent and stores
            # it nowhere, so an agent-level `BeforeInvocationEvent` hook is the only place those
            # bytes exist.
            #
            # **`story is None` is the second condition, and it is load-bearing**: a
            # fan-out child is not the receiving Agent of that handoff, it is sent a *slice* of it, and
            # N children under one filename would leave `sa_to_dev.md` holding whichever slice was
            # written first while claiming to be what the node received. `handoffs.py:208` makes that
            # first-writer-wins rather than a crash, which is precisely why it would be silent. The
            # dispatcher records the node's input once instead - see `nodes/dev_pool.py`.
            *(
                [NodeInputRecorder(ledger, filename=SA_TO_DEV, prompt_file=DEVELOPER_PROMPT_FILE)]
                if ledger is not None and story is None and not integration
                else []
            ),
        ],
        structured_output_model=output_model,
        callback_handler=None,
    )


def child_shared_tools(
    shared_tools: Sequence[Any], ledger: RunLedger | None, story: str
) -> Sequence[Any]:
    """The shared-workspace tools of one story child: `shared_read` hands a long page in parts.

    What a child reads stays in its context for every later turn. So a child's
    `shared_read` returns a page over `SHARED_PAGE_HEAD_CHARS` as its head plus a note naming the
    page and the next `part`, read
    through the same tool - which runs in the agent's process over the run's `shared/`, the directory
    the child reads on every layout, so no path of the sandbox is involved. The child's own
    story page (`stories/<story>.md`) is whole. Each part handed is one trace event,
    `{"node": "shared_read", "phase": "head" | "part", "role", "path", "part", "parts", "chars",
    "handed_chars", "bound"}`. The run's own tools come back untouched when there are none, when the
    ledger records no shared workspace, or when the bound is 0.
    """
    if not shared_tools or ledger is None or "shared" not in ledger or SHARED_PAGE_HEAD_CHARS <= 0:
        return shared_tools
    label = role_label("developer", story)

    def record(handed: dict[str, Any]) -> None:
        log_audit_event(
            ledger,
            {
                "node": "shared_read",
                "phase": "head" if handed.get("part") == 1 else "part",
                "role": label,
                **handed,
                "bound": SHARED_PAGE_HEAD_CHARS,
            },
        )

    return build_shared_tools(
        shared_dir(ledger),
        head_chars=SHARED_PAGE_HEAD_CHARS,
        whole=(f"stories/{story}.md",),
        on_head=record,
    )


def developer_factory(
    settings: Settings,
    *,
    lorekeeper_tools: list[Any],
    workspace: Path | None,
    extra_tools: Sequence[Any] = (),
    ledger: RunLedger | None = None,
    read_only_tools: set[str] | None = None,
    soft_guardrail: bool = False,
    shared_tools: Sequence[Any] = (),
    blast_radius_tools: Sequence[Any] = (),
    sandbox: Sandbox | None = None,
) -> Callable[..., Agent]:
    """One callable that builds a per-story Developer on demand. The fan-out's constructor.

    `sandbox` - the run's container or the in-container `LocalSandbox` - is closed
    over like `shared_tools`, one object for every child, so each child holds the two sandbox tools as
    the whole-run Developer does (`build_developer`).

    **Why a factory and not N Agents.** `cli.py` calls `build_graph` before any role executes, so the
    story count does not exist when the roles are built — a design has not been written yet. The
    dispatcher learns it from its own input at run time and calls this once per story. That is also why
    the fan-out lives inside the `developer` node rather than as per-story graph nodes: there is nothing
    to create them from at build time, and the route check would halt any run with fewer
    stories than a fixed pool has nodes.

    **Everything a child must not share with a peer is built inside the closure**:

    - the `TransientModelRetry`, because the attempt counter lives on the instance. A shared one both
      starves peers (one child's single timeout consumes the whole ladder, so a peer triggers
      `_document_exhaustion` and the run dies on a peer's transport blip) and *unbounds* it in the
      other direction (a peer's success calls `_reset_retry_state`, so one call can be retried past
      the bound).
    - the `Agent` itself, because `Agent.concurrent_invocation_mode` defaults to
      `ConcurrentInvocationMode.THROW` and a second concurrent `invoke_async` on one instance raises
      `ConcurrencyException`, and `reset_usage_metrics` would append to the
      first invocation's metrics anyway.
    - the `BedrockModel`, as a caution: it holds a botocore client,
      boto3's own guidance is one client per thread, and a model per child costs one client
      construction on a path that is about to spend minutes in a provider.

    **The role label is folded before configuration is resolved, and that is a crash if forgotten.**
    `Settings.model_for` is a plain dict lookup over `ROLE_TIERS` and raises `KeyError` for
    `developer[S1]`, so the model and the retry bound are resolved through
    `config.role_family(label)` while the recorder, guardrail and retry *key* keep the label. One is
    configuration, the other is accounting, and they must not be the same string.

    `workspace` is the same directory for every child. That is deliberate: the run has one workspace,
    `nodes/diff.py` renders one diff of it, and `dev_pool.check_wave_disjoint` exists precisely because
    concurrent children share it. Nothing here gives a child a sub-directory of its own. So is
    `shared_tools`: one list, closed over here, so every child reads and writes the one
    `shared/` of the run - which is the point of a shared workspace - and holds exactly what the
    whole-run Developer holds.
    """
    family = role_family("developer")
    attempts = settings.model_for(family).retry_attempts
    service = settings.model_for(family).service_retry_attempts

    def build(story: str, writes_under: Sequence[str] | None = None) -> Agent:
        """One child; `writes_under` is its story's declared write set - its build scope. A
        story that declared none gets `()`: `-pl` still required, any module accepted."""
        label = role_label("developer", story)
        return build_developer(
            settings=settings,
            model=_model(settings, family),
            lorekeeper_tools=lorekeeper_tools,
            workspace=workspace,
            extra_tools=extra_tools,
            retry=build_model_retry(label, ledger, max_attempts=attempts, service_attempts=service),
            ledger=ledger,
            story=story,
            read_only_tools=read_only_tools,
            soft_guardrail=soft_guardrail,
            shared_tools=child_shared_tools(shared_tools, ledger, story),
            blast_radius_tools=blast_radius_tools,
            sandbox=sandbox,
            build_scope=tuple(writes_under) if writes_under is not None else (),
        )

    return build


def _architect_research_section() -> str:
    """The section the Architect gets when `Settings.distributed_research` is on, and only then.

    Passed to `_authoring_prompt(..., between=)` so it sits **between** the role file and the guidance,
    beside the `## Blast radius - a mandatory step` it qualifies (appended after the guidance it
    is too far from the step to be followed - see `_authoring_prompt`).
    `architect_design.md` itself carries one sentence pointing here; with the switch off nothing is
    inserted.

    **It is a rule, in the step's own voice.** Two or more components in scope means the three
    traversal tools are not the Architect's to run: one `dispatch_research` call. The overlap rule is
    stated here as well as in every tool result (`grounding.research.render_result`), deliberately
    twice: the result is read when the model decides what to do with an `overlap`, this section
    before it decides whether to dispatch at all. The last sentence restates a schema fact:
    `BlastRadius` refuses a `changed` id absent from `traced`, so a failed job leaves the Architect two
    honest moves - trace the query itself or leave the id out of `changed` - and neither is a halt:
    a failed research job never halts the run.
    """
    # The text is the file `[agents.architect_design] research_section_file` names.
    return agent_section("architect_design", "research_section")


def _business_research_section() -> str:
    """The section the Business Agent gets when `Settings.distributed_research` is on, and only then.

    The Business half of the research dispatch, placed where a rule has to be placed to be
    followed: through `_authoring_prompt("business", between=)`, between the role
    file and the guidance, beside rule 1 it qualifies. `business.md` rule 1 carries one sentence pointing
    here, true in both configurations; with the switch off nothing is inserted.

    **A rule, in rule 1's own voice**, and it says what the result is *to this role* - which is not what
    it is to the Architect. The Architect reconciles an `overlap` into a repair story; the Business Agent
    reconciles it into one shared surface cited once and one `logic` stating the shared rule.
    `gaps` - the `done` jobs whose digest named nothing - is what is missing, and the sentence
    here restates what `grounding.research.GAPS_INSTRUCTION` puts in every result: not evidence of
    absence, a `resolve_gap` candidate. Both are said twice on purpose, here before the model decides
    whether to dispatch and in the result when it decides what to do with what came back.
    """
    # The text is the file `[agents.business] research_section_file` names.
    return agent_section("business", "research_section")


def research_factory(
    settings: Settings,
    *,
    family: str,
    prompt: str,
    lorekeeper_tools: list[Any],
    ledger: RunLedger | None = None,
    read_only_tools: set[str] | None = None,
    soft_guardrail: bool = False,
    blast_radius_tools: Sequence[Any] = (),
) -> Callable[[int, int], Agent]:
    """One callable that builds a fresh researcher per `(job, attempt)`. The research dispatch's constructor.

    **One factory for both dispatching roles**: `family` is
    the role the researcher's spend folds to and its Guardrail is named after (`research_role`), `prompt`
    the file it reads, `lorekeeper_tools` the scope it holds. The Architect passes `architect_design`,
    `RESEARCH_PROMPT` and its eight; the Business Agent `business`, `BUSINESS_RESEARCH_PROMPT` and its
    five. Nothing else differs, which is why this is a parameter and not a second copy - and why this
    function holds the file's one researcher hook list.

    **Why a factory, and why fresh.** `grounding/research_dispatch.dispatch` builds one researcher per
    attempt of every job and runs up to `Settings.max_concurrent_researchers` of them at once, so the
    three things a peer must not share (`developer_factory`) are built inside the closure here for
    the same reasons: the `Agent` (a second concurrent `invoke_async` on one instance raises
    `ConcurrencyException`), the `TransientModelRetry` (the attempt counter lives on the instance, so a
    shared one starves and unbounds peers at once) and the `BedrockModel` (one botocore client per
    thread is boto3's own guidance). A researcher is also *meant* to hold no history - its whole value is
    that the trace's tool results never enter the dispatcher's conversation - so a fresh Agent per
    attempt is the design and not only a hazard avoided.

    **The label is folded through `role_family` before configuration is resolved**, as in
    `developer_factory`: `Settings.model_for` is a dict lookup over `ROLE_TIERS` and raises `KeyError` for
    `architect_design[research-1.1]`. The label itself - `grounding.research.research_label`, so the
    convention is spelled where it is defined - reaches the four places it must: the recorder (so
    `usage_by_role_family` folds the spend to the dispatching role and a retry does not overwrite the
    first attempt's figure), the history repair and the retry (which key their trace events and
    `ledger["model_retries"]` on it), and the Agent's `name`. The `Guardrail` is keyed on
    `research_role(family)` instead - `architect_research`, `business_research`: a refusal names *what
    kind of role* was refused, and every researcher of one dispatcher is the same kind.

    **A researcher holds `lorekeeper_tools` and nothing else**. No write tool - it changes nothing -
    and no `extra_role_tools`: an injected capability is the dispatcher's, asked for by the caller that
    injected it, and the dispatcher can call it itself. `build_roles` hands in the dispatching role's own
    Lorekeeper scope whichever way the full-scope seam is set (`authority_tools` for the Architect,
    `implementer_tools` for the Business Agent: widening a researcher would
    widen the role through a side door), and `lorekeeper_read_names` for the path-scan exemption, so
    `get_file_components`'s `file_path` is a graph key here exactly as it is for the Architect.
    `workspace=None`: a researcher may touch no path, as an authority role may not. The output model is
    `ResearchDigest`, forced, so the digest the engine reads off `result.structured_output` is the one
    the model was constrained to.

    No `NodeInputRecorder` (a researcher is not the receiving Agent of a handoff), no guidance section
    (it authors no artifact), no preamble (the harness's Lorekeeper-first rule is about the roles' own
    research; a researcher *is* the Lorekeeper-first step).
    """
    # `[agents.<family>_research] tools` approves what a researcher of this family holds.
    research_agent = RESEARCH_AGENTS.get(family)
    if research_agent is not None:
        lorekeeper_tools = approved_tools(
            research_agent, lorekeeper_tools, among=RESEARCH_FAMILIES[family][1]
        )
        blast_radius_tools = approved_tools(research_agent, blast_radius_tools)
    blast_names = {tool_name_of(t) for t in blast_radius_tools}
    names = {tool_name_of(t) for t in lorekeeper_tools} | blast_names
    # `role_tools` decides what this family's researchers are handed:
    # every store tool, for both families (a researcher is a design role).
    lorekeeper_tools, withheld_tools = role_tools(research_role(family), lorekeeper_tools)
    exempt = (
        set(read_only_tools if read_only_tools is not None else LOREKEEPER_READ_TOOLS) | blast_names
    )
    system_prompt = load_prompt(prompt)
    guardrail_role = research_role(family)

    def build(job: int, attempt: int) -> Agent:
        label = research_label(job, attempt, family=family)
        folded = role_family(label)
        return Agent(
            # The conversation stays whole between this Agent's invocations (re-asks).
            conversation_manager=whole_conversation(),
            name=label,
            model=_model(settings, folded),
            system_prompt=system_prompt,
            tools=[*lorekeeper_tools, *blast_radius_tools],
            retry_strategy=build_model_retry(
                label,
                ledger,
                max_attempts=settings.model_for(folded).retry_attempts,
                service_attempts=settings.model_for(folded).service_retry_attempts,
            ),
            hooks=[
                # The same four, in the same order and for the same reasons as every role above:
                # the recorder before the Guardrail so a refused call is counted, the bounder so
                # a trace result is compacted as it lands, the repair so an orphaned `toolUse`
                # cannot cost the attempt.
                RoleActivityRecorder(label, ledger),
                ContextBounder(label, ledger, enabled=settings.bound_context),
                # Answers a call of a tool withdrawn for the run and counts the failures of the tools
                # under the limit; nothing with `Settings.tool_failure_limit` 0.
                *breaker_hooks(label, ledger, settings),
                RoleHistoryRepair(label, ledger),
                RoleSettingsRecorder(
                    label, ledger, settings.built_model(folded), settings, withheld=withheld_tools
                ),
                Guardrail(
                    role=guardrail_role,
                    allowed_tools=set(names),
                    workspace=None,
                    output_model=ResearchDigest,
                    read_only_tools=set(exempt),
                    soft=soft_guardrail,
                    # A soft refusal is written to the run's trace, under the label of the role's
                    # tool events.
                    ledger=ledger,
                    trace_role=label,
                    # A researcher runs no build; the keyword keeps every guard of a run on the one
                    # toolchain `Settings` names.
                    toolchain=toolchain_for(settings.toolchain),
                ),
                # After the Guardrail - a `search_code` call that names no
                # `space_ids` is sent with the run's, and counted `defaulted`.
                SearchScopeDefault(label, ledger),
            ],
            structured_output_model=ResearchDigest,
            callback_handler=None,
        )

    return build


#: The dispatching roles and what their researchers hold: the prompt and the
#: Lorekeeper scope `build_roles` gives each - the Business Agent's researchers the five discovery
#: tools (`IMPLEMENTER_TOOLS`), the Architect's the eight authority reads (`AUTHORITY_TOOLS`).
RESEARCH_FAMILIES: dict[str, tuple[str, frozenset[str]]] = {
    "business": (BUSINESS_RESEARCH_PROMPT, IMPLEMENTER_TOOLS),
    "architect_design": (RESEARCH_PROMPT, AUTHORITY_TOOLS),
}


def researcher_factory_for(
    family: str,
    settings: Settings,
    lorekeeper_tools: list[Any],
    *,
    ledger: RunLedger | None = None,
    soft_guardrail: bool = False,
) -> Callable[[int, int], Agent]:
    """`research_factory` for one dispatching role, with the prompt and scope `build_roles` gives it.

    The entry point a researcher *container* uses (`agent_main`): inside the
    container there is no `build_roles` call - the role that dispatched is on the host - so the
    researcher is built from the family alone, through the same `research_factory` and the same
    `RESEARCH_FAMILIES` table, and comes out identical to the in-process one. A family that
    does not dispatch is a `ValueError` naming the two that do.
    """
    try:
        prompt, scope = RESEARCH_FAMILIES[family]
    except KeyError:
        known = ", ".join(sorted(RESEARCH_FAMILIES))
        raise ValueError(
            f"no researchers for role {family!r}; dispatching roles: {known}"
        ) from None
    return research_factory(
        settings,
        family=family,
        prompt=prompt,
        lorekeeper_tools=scope_tools(lorekeeper_tools, scope),
        ledger=ledger,
        read_only_tools=set(LOREKEEPER_READ_TOOLS),
        soft_guardrail=soft_guardrail,
        blast_radius_tools=build_blast_radius_tools(
            lorekeeper_tools, ledger, role=research_role(family)
        ),
    )


def _developer_sandbox(
    settings: Settings, sandbox: Sandbox | None, *, required: bool
) -> Sandbox | None:
    """The container the Developers build in: the one the run
    created, or an attach for a caller with no run to own it.

    **An injected sandbox is the normal path.** The run workspace has to be bind-mounted
    into the container for the Executer to build the code the Developer just wrote, which means the
    container is *created* rather than attached to — and a created container needs an owner whose scope
    spans the whole graph, which is the run. `cli.py` owns it there, on the same `with` discipline as
    the one long-lived Lorekeeper MCP client, and hands the result here. It is also why an injected
    sandbox satisfies `required`: it *is* the container, so demanding `AA_SANDBOX_CONTAINER` as well
    would refuse a run that had just started one.

    `None` means the caller owns no run — the dry-run path, and a harness that waives the sandbox
    entirely — so `build_sandbox` attaches to `AA_SANDBOX_CONTAINER` if one
    is named, refuses if only an image is configured (creating one needs a lifetime to remove it in, and
    that is exactly what this argument carries), and returns `None` when the caller waived it with
    `require_sandbox=False`. That last case is the A/B harness's `--no-sandbox`, which leaves the
    Executer built and unable to run a command, and is disclosed as a deviation rather than hidden.

    Either way the decision is made at role-construction time, before any model call: an operator with
    no container gets an error that costs nothing, not one that arrives after a paid design.
    """
    if sandbox is not None:
        return sandbox
    return build_sandbox(settings, required=required)


def dispatcher_for(settings: Settings, ledger: RunLedger) -> Any:
    """The dispatcher `Settings.agent_backend` names, built for this run.

    `docker` is `dispatcher.ContainerDispatcher`, the host-side launcher; `agentcore` is
    `extensions.agentcore.dispatcher.AgentCoreDispatcher`, the same surface over AgentCore Runtime
    sessions. **This is the one place the product imports `extensions/`**, and it does so inside the
    branch: with the default backend the package is never imported, so the host needs none of its
    extras. Both imports are late: `dispatcher` imports this module
    (the research families and, through `agent_main`, the builders), so a module-level import would be
    a cycle. The value of `agent_backend` was validated by `Settings.from_env`, so the `else` is docker.
    """
    if settings.agent_backend == BACKEND_AGENTCORE:
        from extensions.agentcore.dispatcher import AgentCoreDispatcher

        return AgentCoreDispatcher(settings, ledger)
    from autonomous_agent.dispatcher import ContainerDispatcher

    return ContainerDispatcher(settings, ledger)


def build_roles(
    settings: Settings,
    *,
    lorekeeper_tools: list[Any] | None = None,
    ledger: RunLedger | None = None,
    require_sandbox: bool = True,
    sandbox: Sandbox | None = None,
    extra_developer_tools: Sequence[Any] = (),
    lorekeeper_full_scope: bool = False,
    extra_role_tools: Sequence[Any] = (),
    authority_edits: bool = False,
    soft_guardrails: bool | None = None,
    extra_read_only_tools: Sequence[str] = (),
    system_prompt_preamble: str = "",
    dispatcher: Any | None = None,
    research_broker_dir: Path | None = None,
) -> RoleNodes:
    """Every role, wired against one run.

    **Contained roles.** With `settings.contained_roles` on and a ledger to root it
    in, the returned `RoleNodes` carries a `dispatcher.ContainerDispatcher` (the one given, else one
    built here - constructing it touches no process) and `graph.build_graph` runs every role node
    through it; the Agents built below are then the *description* of each role (what the tests read)
    and the container builds the same ones inside. The Executer's host sandbox is not required in that
    case (`required=False`: the shell runs inside `aa-executer`), so a box with only `AA_SANDBOX_IMAGE`
    configured is not refused at role construction.

    Three roles always, and the Executer only when `settings.implement_code` is true — see the
    comment at its construction. `RoleNodes.integration` is therefore `None` for a plan-only run, which
    `graph.py` reads as "do not wire an integration node".

    `sandbox` is the run's own container, created and removed by whoever owns the run — `cli.py` — and
    used only by the Executer. It is read *inside* the `implement_code` branch, so a plan-only run
    neither needs one nor is given one; see `_developer_sandbox` for what `None` still means.

    `extra_developer_tools` is threaded to `build_developer` untouched and defaults to empty, so a
    run that does not ask for it gets the product's tool list and allowlist. Only the Developer
    takes injected tools: the authority roles carry no workspace (`workspace=None`), so a capability
    that reaches the filesystem could not be used by them without dismantling that, and the Executer
    is jailed to a container path. See `build_developer` for why the seam exists.

    **The shared agents workspace.** When `ledger` records a `shared` directory -
    every run `ledger.new_run` creates - the three self-jailed tools of
    `shared_workspace.py` (`shared_read`, `shared_write`, `shared_list`) are built once over it and
    handed to the Business Agent, the Solutions-Architect, the Developer and, through
    `developer_factory`, every fan-out child: in their tool lists, in their allowlists, and in their
    `read_only_tools`, the exemption from the path check. The exemption is what makes the tools
    usable at all - an authority role has `workspace=None` and refuses every path it is shown, and the
    Developer's jail is a sibling of `shared/` - and it is safe because the tools resolve every path
    inside their own root and refuse an escape as text (`shared_workspace.resolve_inside`). The
    invariant "an authority role may touch no path" reads "no path outside the shared workspace,
    and that only through the shared tools". Researchers (a researcher's output is its digest) and
    the Executer (its container mounts `workspace/` alone) do **not** get them. A ledger without
    `shared` - the ledger-less dry run - builds every role without them.

    **The parity seams default to the shipped behaviour and
    exist for the A/B harness's arm X alone.** Its agents' tool surface differs from the single
    agents' in ways that would confound the orchestration ratio, so `run_arm_x` widens both; a report
    over such a run must say arm X ran a variant of the product, exactly as the `--no-sandbox` and
    multirepo deviations are disclosed:

    * `lorekeeper_full_scope=True` skips the per-role scoping: every role's tools, allowlist and
      `read_only_tools` become the whole advertised server — including `search_docs` and
      `get_document`, which sit outside `LOREKEEPER_READ_TOOLS` and would otherwise be
      path-checked at first use by a role that may touch no path.
    * `extra_role_tools` is `extra_developer_tools` generalised: appended to **every** role's tool
      list and admitted to every allowlist by name, and *not* classed read-only — an injected
      capability's path-shaped arguments, if it has any, stay checked.
    * `authority_edits=True` (the acceptEdits parity) gives Business and the
      Solutions-Architect exactly the Developer's write shape: `file_editor` in tools and
      allowlist, and a **workspace jail instead of `workspace=None`** — edits auto-permitted
      inside the run workspace, refused outside it, which is what `--permission-mode acceptEdits`
      means to the agent arms. This suspends "an authority role may touch no path" only where the
      harness asks; the Executer is untouched, since `sandbox_file_editor` already gives it the
      same semantics on its own (container) filesystem, and a host write tool would be refused by
      its container-path jail on every call.
    * `soft_guardrails=True` changes the host-side roles' refusal
      shape, not their bounds: a jail violation cancels the call with its message instead of
      raising, so a misaimed edit costs the role one turn rather than the trial - what a CLI
      arm gets from a denied edit under `acceptEdits`. The Executer is soft
      and bounded by `Settings.max_soft_refusals` on its own, whatever this flag says,
      and the flag decides the host-side roles alone.
    * `extra_read_only_tools` names injected tools the path jail should exempt the
      way it exempts Lorekeeper's: the harness's *other* MCP servers are remote services, so a
      `path`-shaped argument on one of their tools is a lookup key and not an access - the same
      reasoning `read_only_tools` records for Lorekeeper's `file_path`. Names only; the tools
      themselves still arrive through `extra_role_tools`. Empty by default, so the product's
      jail is untouched and an injected non-MCP capability stays checked.
    * `system_prompt_preamble` is prepended, plus a blank line, to every role's system
      prompt - the benchmark's Lorekeeper-first rule, the same words arm B receives as
      `--append-system-prompt`. Empty by default, so the shipped prompts do not change. It is a preamble and not an edit to the role files or
      the steering files because those are shipped inputs every run is authored against.
    """
    tools = lorekeeper_tools or []
    # One model per role. They may all resolve to the same id - that is the default,
    # and it is what makes a like-for-like comparison against a single agent possible.
    models = {role: _model(settings, role) for role in ROLE_TIERS}
    # Resolved once per role, beside the models and from the same `Settings`, because the retry
    # bound is configuration and not a property of the built `BedrockModel` — `RoleModel.kwargs`
    # deliberately omits it, since it configures this pipeline's retry hook rather than the SDK's
    # client. See `config.RETRY_ATTEMPTS_ENV` for why it is configurable at all.
    attempts = {role: settings.model_for(role).retry_attempts for role in ROLE_TIERS}
    # The budget of a model-service error, beside it.
    service = {role: settings.model_for(role).service_retry_attempts for role in ROLE_TIERS}
    # Resolved, because both consumers need it absolute: `file_editor` refuses a relative path
    # outright, and the Guardrail resolves what it is given before comparing.
    workspace = Path(ledger["workspace"]).resolve() if ledger else None
    contained = bool(settings.contained_roles and ledger is not None)
    # The product's toolchain, read from `Settings` and resolved once for every Guardrail built here. The Developer family
    # (`build_developer`) resolves its own and renders its briefs from it; the authority roles and the
    # preflight hold no build to scope, so for them the keyword only keeps every guard of one run on one
    # toolchain - the rule a `command` argument would be checked against is never the other toolchain's.
    toolchain = toolchain_for(settings.toolchain)

    # IMPLEMENTER_TOOLS is the narrow Lorekeeper read subset (discovery only);
    # AUTHORITY_TOOLS and DEVELOPER_TOOLS add graph traversal (trace_dependencies,
    # find_call_chain, get_file_components). The roles that design or plan a change to existing
    # code traverse the graph, because their prompts oblige them to establish its blast radius
    # first: the architect and the Developer. Business discovers components and the Executer builds; neither changes code, so
    # neither traverses. Three names for two sets is deliberate - the names say who gets what.
    # The full-scope seam collapses the distinction: every role sees everything advertised.
    if lorekeeper_full_scope:
        authority_tools = list(tools)
        developer_tools = list(tools)
        implementer_tools = list(tools)
    else:
        authority_tools = scope_tools(tools, AUTHORITY_TOOLS)
        developer_tools = scope_tools(tools, DEVELOPER_TOOLS)
        implementer_tools = scope_tools(tools, IMPLEMENTER_TOOLS)
    authority_names = {tool_name_of(t) for t in authority_tools}
    implementer_names = {tool_name_of(t) for t in implementer_tools}
    extra_role_names = {tool_name_of(t) for t in extra_role_tools}
    # The acceptEdits parity, resolved once for both authority roles. Empty additions and a None
    # workspace are exactly the shipped shape, so the seam being off changes nothing.
    authority_write_tools = [WRITE_TOOL] if authority_edits else []
    authority_write_names = {WRITE_TOOL.tool_name} if authority_edits else set()
    authority_workspace = workspace if authority_edits else None
    # What the path jail exempts. Under full scope that is every advertised name — the whole
    # server is a read-only graph, so a `file_path` argument on any of its tools is a lookup key —
    # unioned with the canonical eight so a dry-run's empty tool list still exempts the names the
    # roles are prompted about. Injected `extra_role_tools` are deliberately NOT here - unless the
    # harness names them in `extra_read_only_tools` (other MCP servers' tools, remote
    # lookups like Lorekeeper's own).
    lorekeeper_read_names = (
        {tool_name_of(t) for t in tools} | set(LOREKEEPER_READ_TOOLS)
        if lorekeeper_full_scope
        else set(LOREKEEPER_READ_TOOLS)
    ) | set(extra_read_only_tools)

    resolve_gap = build_resolve_gap(settings.mode, ledger)
    # **The shared agents workspace**: one closure over the run's `shared/`, built once
    # and handed to the three authoring constructions below and to `developer_factory` - the shape the
    # Lorekeeper lists take. `shared_names` goes into each allowlist **and** each `read_only_tools`; the
    # docstring says why the second is load-bearing. Keyed on the ledger carrying `shared` rather than
    # on a setting, because the directory is what the tools are over: a ledger without one
    # has nothing to share, and the roles are built without them - empty list, empty
    # names, no prompt change (the prompt files carry the section unconditionally).
    shared_tools: list[Any] = (
        build_shared_tools(shared_dir(ledger)) if ledger is not None and "shared" in ledger else []
    )
    shared_names = {tool_name_of(t) for t in shared_tools}

    # **Cached space blast radius**: one `blast_radius_of` per agent, all over the
    # one `shared/blast_radius/` of the run; the name joins every allowlist and `read_only_tools` beside
    # the shared tools. Empty when the server advertises no `space_blast_radius` or the ledger has no
    # shared workspace.
    def blast_tools_for(role: str) -> list[Any]:
        return build_blast_radius_tools(tools, ledger, role=role)

    business_blast_tools = blast_tools_for("business")
    developer_blast_tools = blast_tools_for("developer")
    blast_names = {tool_name_of(t) for t in [*business_blast_tools, *developer_blast_tools]}
    # **Distributed research**. When `settings.distributed_research` is on, two roles also
    # hold `dispatch_research`: a tool that runs each of several independent research questions as a
    # fresh researcher (`research_factory`) and hands back one digest per question plus the overlap and
    # the gaps between them - so a multi-hop trace's tool results land in a researcher's conversation
    # and not in the dispatcher's. Built here, once for both
    # roles and before either `Agent(...)`, so each construction below can take its three pieces: the
    # tool, its name for the allowlist **and** the path-scan exemption, and the prompt section. The
    # exemption is not optional: `check_paths` scans every string inside a non-`str` argument for a
    # separator and both roles have `workspace=None`, so without it a question naming
    # `ts-order-service/src/A.java` would refuse the call.
    #
    # The two tools differ in exactly what `research_factory` parameterises:
    # the Architect's researchers hold `authority_tools` (the eight) and read
    # `architect_research.md` under family `architect_design`; the Business Agent's hold
    # `implementer_tools` - its own five discovery tools, or the whole advertised list under the
    # full-scope seam, never wider - and read `business_research.md` under
    # family `business`. `role=` on `build_dispatch_research` is what the trace events and the ledger
    # records carry, so the report can say who asked; each closure has its own semaphore, and the roles
    # run in sequence, so the cap is never exceeded across them. Off, every piece is empty.
    # The graph is untouched
    # either way: the researchers run inside the dispatching node while it executes, as a fan-out child
    # runs inside the `developer` node.
    research_names: set[str] = set()
    business_research_tools: list[Any] = []
    business_research_section = ""
    architect_research_tools: list[Any] = []
    architect_research_section = ""
    if settings.distributed_research:
        research_names = {RESEARCH_TOOL}
        business_research_tools = [
            build_dispatch_research(
                research_factory(
                    settings,
                    family="business",
                    prompt=BUSINESS_RESEARCH_PROMPT,
                    lorekeeper_tools=implementer_tools,
                    ledger=ledger,
                    read_only_tools=lorekeeper_read_names,
                    soft_guardrail=agent_soft(RESEARCH_AGENTS["business"], soft_guardrails),
                    blast_radius_tools=blast_tools_for(research_role("business")),
                ),
                settings,
                ledger,
                role="business",
                # Only inside a container: the in-process call keeps the plain signature,
                # so every stand-in for `build_dispatch_research` with that signature fits.
                **({"broker_dir": research_broker_dir} if research_broker_dir is not None else {}),
            )
        ]
        business_research_section = _business_research_section()
        architect_research_tools = [
            build_dispatch_research(
                research_factory(
                    settings,
                    family="architect_design",
                    prompt=RESEARCH_PROMPT,
                    lorekeeper_tools=authority_tools,
                    ledger=ledger,
                    read_only_tools=lorekeeper_read_names,
                    soft_guardrail=agent_soft(RESEARCH_AGENTS["architect_design"], soft_guardrails),
                    blast_radius_tools=blast_tools_for(research_role("architect_design")),
                ),
                settings,
                ledger,
                role="architect_design",
                **({"broker_dir": research_broker_dir} if research_broker_dir is not None else {}),
            )
        ]
        architect_research_section = _architect_research_section()
    # **The design role reads source**. With `settings.design_source_read` on and a run workspace to
    # read, the Architect also holds `source_read`: one file of the working copy per call, read-only
    # and confined by the tool itself, so the role keeps `workspace=None`. Its three pieces, as the
    # research tool's: the tool, its name for the allowlist and the path-check exemption, and the
    # prompt section, which follows the research section. Off, or without a workspace, each is empty.
    architect_source_tools: list[Any] = []
    if settings.design_source_read and workspace is not None:
        architect_source_tools = approved_tools(
            "architect_design",
            [
                build_source_read_tool(
                    workspace,
                    build_output_dirs=toolchain.build_output_dirs,
                    excluded=(
                        [shared_dir(ledger)] if ledger is not None and "shared" in ledger else []
                    ),
                )
            ],
        )
    source_names = {tool_name_of(t) for t in architect_source_tools}
    architect_between = "\n\n".join(
        section.strip()
        for section in (architect_research_section, SOURCE_READ_SECTION if source_names else "")
        if section.strip()
    )
    # One strategy per Agent, never one shared: the SDK keeps the attempt counter on the strategy
    # object, so a shared instance would have concurrent roles spending one another's budget. See
    # roles/retry.py for why the SDK's own default is not enough — it retries throttling only, not
    # a read timeout.

    def unapproved_for(
        agent: str, store_names: set[str], scope: frozenset[str] = LOREKEEPER_READ_TOOLS
    ) -> set[str]:
        """The product's own tool names `[agents.<agent>] tools` does not approve: they
        leave the role's allowlist. A caller's injected tools and write tool are not judged."""
        product = (
            (store_names & scope) | {"resolve_gap"} | research_names | shared_names | blast_names
        )
        return product - approved_names(agent, product) - extra_role_names - authority_write_names

    # Each role is handed its `role_tools`, while
    # every allowlist above keeps the whole names, so a call to a withheld tool is an unknown tool.
    business_store_tools, business_withheld_store = role_tools("business", implementer_tools)
    business_extra_tools, business_withheld_extra = role_tools("business", extra_role_tools)
    architect_store_tools, architect_withheld_store = role_tools(
        "architect_design", authority_tools
    )
    architect_extra_tools, architect_withheld_extra = role_tools(
        "architect_design", extra_role_tools
    )
    # What each was not handed, for its `role`/`settings` event.
    business_withheld = [*business_withheld_store, *business_withheld_extra]
    architect_withheld = [*architect_withheld_store, *architect_withheld_extra]
    business = Agent(
        # The conversation stays whole between this Agent's invocations (re-asks).
        conversation_manager=whole_conversation(),
        name="business",
        model=models["business"],
        # `between=`: the rule sits beside rule 1, not after the guidance.
        system_prompt=_preamble_text(system_prompt_preamble)
        + _authoring_prompt(
            "business",
            between=business_research_section,
            # Business's fallback names no toolchain; one application's example leaves.
            toolchain=toolchain_for(settings.toolchain),
        ),
        tools=[
            # `[agents.business] tools` approves the product's own tools; an injected tool
            # and the write tool of `authority_edits` are approved by the seam that hands them in.
            *approved_tools("business", business_store_tools, among=IMPLEMENTER_TOOLS),
            *approved_tools("business", [resolve_gap, *business_research_tools]),
            *business_extra_tools,
            *authority_write_tools,
            *approved_tools("business", [*shared_tools, *business_blast_tools]),
        ],
        retry_strategy=build_model_retry(
            "business",
            ledger,
            max_attempts=attempts["business"],
            service_attempts=service["business"],
        ),
        hooks=[
            # Before the Guardrail deliberately: both observe BeforeToolCallEvent and the
            # Guardrail refuses by raising, so only a callback registered ahead of it sees
            # the attempt. attempted - completed is what yields denied_tool_calls.
            RoleActivityRecorder("business", ledger),
            # `AfterToolCallEvent`, which the recorder above also observes (to count and to record `ok`),
            # so its place in this list is not load-bearing; what is is that it runs at all. It compacts,
            # caps and elides this role's tool traffic as it lands - see `context_hook.py` and
            # `Settings.bound_context` for the switch the harness measures it with.
            ContextBounder("business", ledger, enabled=settings.bound_context),
            # Answers a call of a tool withdrawn for the run and counts the failures of the tools
            # under the limit; nothing with `Settings.tool_failure_limit` 0.
            *breaker_hooks("business", ledger, settings),
            # `BeforeModelCallEvent`: repairs an orphaned `toolUse` in this role's own conversation
            # before the request carrying it goes out, and records that it did.
            # Every role here has a `structured_output_model`, so
            # every role can reach the forced re-call that sends such a history. See `history.py`.
            RoleHistoryRepair("business", ledger),
            # `BeforeModelCallEvent`, first call only: the `role`/`settings` event, written here
            # rather than at construction so a role that is built and never run
            # - every role container builds the whole set - leaves no event. Position not load-bearing.
            RoleSettingsRecorder(
                "business",
                ledger,
                settings.built_model("business"),
                settings,
                withheld=business_withheld,
                facts=fallback_facts("business", toolchain_for(settings.toolchain)),
            ),
            # Arms the one scope
            # re-ask `RequirementSet`'s validator makes inside this run, and records it. Invocation
            # events only, so its place in this list is not load-bearing.
            ScopeBasisHook("business", ledger),
            Guardrail(
                role="business",
                allowed_tools=(
                    implementer_names
                    | {"resolve_gap"}
                    | research_names
                    | extra_role_names
                    | authority_write_names
                    | shared_names
                    | blast_names
                )
                - unapproved_for("business", implementer_names, IMPLEMENTER_TOOLS),
                workspace=authority_workspace,
                output_model=ROLE_OUTPUT_MODELS["business"],
                output_models=segment_output_models("business"),
                soft=agent_soft("business", soft_guardrails),
                # A soft refusal is written to the run's trace, under the label of the role's
                # tool events.
                ledger=ledger,
                trace_role="business",
                toolchain=toolchain,
                # Lorekeeper is a remote read-only graph: its `file_path` names a file
                # in a repository this pipeline has no checkout of, so it is a lookup
                # key rather than an access. See Guardrail.read_only_tools. `dispatch_research`
                # joins it for the reason the comment above the `research_*` values gives: its
                # arguments are questions, and a question may name a path. The shared tools join
                # it because this role has `workspace=None` and their `path` is a real one - under
                # `shared/`, which the tool itself confines it to (`shared_workspace.resolve_inside`).
                read_only_tools=set(lorekeeper_read_names)
                | research_names
                | shared_names
                | blast_names,
            ),
        ],
        structured_output_model=ROLE_OUTPUT_MODELS["business"],
        callback_handler=None,
    )

    # `workspace=None` on an authority role is a decision, not an omission: it is what keeps "an
    # authority role may touch no path outside the shared
    # workspace, and that only through the shared tools" true - `shared_read`/`shared_write`/`shared_list`
    # are named `read_only_tools` below and confine themselves to `shared/`.
    # The `Guardrail` checks *where* a path lands
    # and not whether a call reads or writes, so giving this role any workspace-jailed file tool
    # would widen it from "may touch nothing" to "may touch anything under the workspace" — which in
    # the A/B harness is a whole corpus worktree, since the harness points `ledger["workspace"]`
    # there. **That widening is exactly what `authority_edits=True` does, knowingly**
    # (the harness's acceptEdits parity):
    # under the seam this role's workspace is the run workspace and `file_editor` is granted. The
    # sentences below describe the shipped default. The way a workspace is made legible to a role
    # that has none is to render it into the
    # node's input instead: bounded, deterministic, the same bytes for the same workspace
    # (`nodes/diff.py`, consumed by the run
    # report). Its limit is worth knowing: a diff shows what changed, never the code
    # around it, so conventions come from Lorekeeper.
    #
    # The Architect's `dispatch_research` is the second of the two built above the Business Agent
    # (`architect_research_*`, family `architect_design`, the eight read tools); see the comment there.
    def _architect(label: str, model: BedrockModel, retry: Any) -> Agent:
        """One Solutions-Architect Agent recording under `label`.

        The primary role is `_architect("architect_design", ...)`;
        `architect_segment_factory` below calls it once per in-flight
        detail segment with `architect_design[segment-N]`, its own `BedrockModel` and its own retry
        ladder — for the reasons `developer_factory` gives. Everything else —
        the prompt, the tool lists and allowlists, the `Guardrail(role="architect")`, the bounder, the
        repair, the hand-off recorder — is closed over once, so a segment Architect can be neither more
        nor less capable than the role it stands in for.
        """
        return Agent(
            # The conversation stays whole between this Agent's invocations (re-asks).
            conversation_manager=whole_conversation(),
            name=label,
            model=model,
            # `between=`: the rule sits beside the blast-radius step, not after the guidance.
            system_prompt=_preamble_text(system_prompt_preamble)
            + _authoring_prompt(
                "architect_design",
                between=architect_between,
                thresholds=settings.shape_thresholds,
                # The Architect's fallback names the run's toolchain, not another's.
                toolchain=toolchain_for(settings.toolchain),
            ),
            tools=[
                # `[agents.architect_design] tools`, as the Business Agent's above.
                *approved_tools(
                    "architect_design", architect_store_tools, among=LOREKEEPER_READ_TOOLS
                ),
                *approved_tools("architect_design", architect_research_tools),
                *architect_extra_tools,
                *authority_write_tools,
                *approved_tools("architect_design", [*shared_tools, *blast_tools_for(label)]),
                # Last, so every tool before it keeps its place in the request with the setting on.
                *architect_source_tools,
            ],
            retry_strategy=retry,
            hooks=[
                # Before the Guardrail deliberately: both observe BeforeToolCallEvent and the
                # Guardrail refuses by raising, so only a callback registered ahead of it sees
                # the attempt. attempted - completed is what yields denied_tool_calls.
                RoleActivityRecorder(label, ledger),
                # `AfterToolCallEvent`, which the recorder above also observes (to count and to record `ok`),
                # so its place in this list is not load-bearing; what is is that it runs at all. It compacts,
                # caps and elides this role's tool traffic as it lands - see `context_hook.py` and
                # `Settings.bound_context` for the switch the harness measures it with.
                ContextBounder(label, ledger, enabled=settings.bound_context),
                # Answers a call of a tool withdrawn for the run and counts the failures of the tools
                # under the limit; nothing with `Settings.tool_failure_limit` 0.
                *breaker_hooks(label, ledger, settings),
                # `BeforeModelCallEvent`: repairs an orphaned `toolUse` in this role's own conversation
                # before the request carrying it goes out, and records that it did. See `history.py`.
                # This is the heaviest call the pipeline makes, so it is the last role to want a
                # silent way to spend a design and deliver nothing.
                RoleHistoryRepair(label, ledger),
                RoleSettingsRecorder(
                    label,
                    ledger,
                    settings.built_model("architect_design"),
                    settings,
                    withheld=architect_withheld,
                    facts=fallback_facts("architect_design", toolchain_for(settings.toolchain)),
                ),
                Guardrail(
                    role="architect",
                    allowed_tools=(
                        authority_names
                        | research_names
                        | extra_role_names
                        | authority_write_names
                        | shared_names
                        | blast_names
                        | source_names
                    )
                    - unapproved_for("architect_design", authority_names),
                    workspace=authority_workspace,
                    output_model=ROLE_OUTPUT_MODELS["architect_design"],
                    output_models=segment_output_models("architect_design"),
                    soft=agent_soft("architect_design", soft_guardrails),
                    # A soft refusal is written to the run's trace, under the label of the role's
                    # tool events.
                    ledger=ledger,
                    trace_role="architect_design",
                    toolchain=toolchain,
                    # Lorekeeper is a remote read-only graph: its `file_path` names a file
                    # in a repository this pipeline has no checkout of, so it is a lookup
                    # key rather than an access. See Guardrail.read_only_tools. `dispatch_research`
                    # joins it for the reason the comment above the `research_*` values gives: its
                    # arguments are questions, and a question may name a path. The shared tools join
                    # it because this role has `workspace=None` and their `path` is a real one - under
                    # `shared/`, which the tool itself confines it to (`shared_workspace.resolve_inside`).
                    # `source_read` joins it on the same ground: it reads, and confines its `path`
                    # to the working copy itself (`source_read.resolve_source`).
                    read_only_tools=set(lorekeeper_read_names)
                    | research_names
                    | shared_names
                    | blast_names
                    | source_names,
                ),
                # Additive, and after the Guardrail rather than instead of it. This is the only place the
                # business role's handoff exists as bytes: the Graph builds this node's input as a
                # `list[ContentBlock]` and stores it nowhere, so nothing downstream can recover it. See
                # `handoffs.NodeInputRecorder`. A ledger-less `build_roles` (the dry-run path) simply
                # records nothing.
                *(
                    [
                        NodeInputRecorder(
                            ledger, filename=BUSINESS_TO_SA, prompt_file=ARCHITECT_PROMPT_FILE
                        )
                    ]
                    if ledger is not None
                    else []
                ),
            ],
            structured_output_model=ROLE_OUTPUT_MODELS["architect_design"],
            callback_handler=None,
        )

    architect_design = _architect(
        "architect_design",
        models["architect_design"],
        build_model_retry(
            "architect_design",
            ledger,
            max_attempts=attempts["architect_design"],
            service_attempts=service["architect_design"],
        ),
    )

    def architect_segment_factory(number: int) -> Agent:
        """The Architect that details one batch of the design under a dependency-ordered fan-out.

        `nodes/segments.author_in_segments` calls this once per in-flight segment when
        `Settings.segment_width` > 1; `role_family` folds `architect_design[segment-N]` into the
        Architect's totals while each segment's spend, activity and context stay attributable, exactly
        the researcher convention (`research_label`). Built on demand for `developer_factory`'s reason:
        the batch count does not exist until the sketch call has answered.
        """
        label = role_label("architect_design", f"segment-{int(number)}")
        return _architect(
            label,
            _model(settings, "architect_design"),
            build_model_retry(
                label,
                ledger,
                max_attempts=attempts["architect_design"],
                service_attempts=service["architect_design"],
            ),
        )

    # The Developers' sandbox: the run's container on the host path (`cli._run_sandbox`
    # created it with `runs/<id>/workspace` bound at `SANDBOX_WORKING_DIR`; `sandbox` here), an attach
    # for a caller with no run (`AA_SANDBOX_CONTAINER`), or none when the caller waived it (`--no-sandbox`,
    # the dry run) or the roles are contained (the shell is local inside the developer image -
    # `agent_main._local_sandbox`). Resolved inside the `implement_code` branch:
    # a plan-only run builds nothing, so it needs no container at all. One object for the
    # whole-run Developer, every story child and the integration pass - a `DockerSandbox` is a stateless
    # `docker exec` wrapper, so sharing it is safe; the SDK vends each Agent its own tool objects from it.
    developer_sandbox: Sandbox | None = (
        _developer_sandbox(settings, sandbox, required=require_sandbox and not contained)
        if settings.implement_code
        else None
    )
    developer = build_developer(
        settings=settings,
        model=models["developer"],
        lorekeeper_tools=developer_tools,
        workspace=workspace,
        extra_tools=[*extra_developer_tools, *extra_role_tools],
        retry=build_model_retry(
            "developer",
            ledger,
            max_attempts=attempts["developer"],
            service_attempts=service["developer"],
        ),
        ledger=ledger,
        read_only_tools=lorekeeper_read_names,
        system_prompt_preamble=system_prompt_preamble,
        shared_tools=shared_tools,
        blast_radius_tools=developer_blast_tools,
        sandbox=developer_sandbox,
    )
    # The integration pass: the
    # Developer construction run once more, over the whole tree, after the fan-out.
    # Built only for a run that implements code, and left out entirely
    # otherwise: a plan-only run's deliverable is three documents, so
    # there is no build to run and no container to demand. The same builder as every story child - the
    # same tools, guard shape (soft, bounded, the sandbox tools as `container_tools`), hooks, model tier
    # and retry bound - with the integration brief as its prompt and `IntegrationReport` as its output;
    # `graph.py` wraps it in `nodes/integration.IntegrationNode` so a failure inside it is reported, not
    # fatal. Its own `BedrockModel` and retry ladder, `developer_factory`'s hazards (a shared attempt
    # counter starves and unbounds; a shared Agent cannot run twice).
    integration: Agent | None = None
    if settings.implement_code:
        integration = build_developer(
            settings=settings,
            model=_model(settings, "developer"),
            lorekeeper_tools=developer_tools,
            workspace=workspace,
            extra_tools=[*extra_developer_tools, *extra_role_tools],
            retry=build_model_retry(
                INTEGRATION_LABEL,
                ledger,
                max_attempts=attempts["developer"],
                service_attempts=service["developer"],
            ),
            ledger=ledger,
            read_only_tools=lorekeeper_read_names,
            system_prompt_preamble=system_prompt_preamble,
            shared_tools=shared_tools,
            blast_radius_tools=blast_tools_for(INTEGRATION_LABEL),
            sandbox=developer_sandbox,
            integration=True,
        )

    if contained and dispatcher is None and ledger is not None:
        dispatcher = dispatcher_for(settings, ledger)

    # The test preflight: one more Developer-family
    # **instance**, not a fourth role - the Developer's model tier, retry bound and hooks, the sandbox's
    # two tools and nothing else (no Lorekeeper, no write tool), a prompt that measures and changes
    # nothing, and `PreflightReport` as its output - recording under `developer[test_preflight]`
    # so every per-role reader (`role_family`) folds it into
    # the Developer's image, model and figures, as a fan-out child's records fold into the Developer's. Built only on an implementing run with the switch on, and
    # wrapped in its runner only against a run (a ledger): the ledger-less dry-run build has no workspace
    # to measure. The runner holds the **built** Agent - the description every test reads, as
    # `roles.integration` is - and `graph.build_graph` substitutes the dispatcher's stand-in on a contained
    # run (`TestPreflight.contain`), at the same moment it substitutes every other role node, so the
    # measurement happens in the Executer's image with `/workspace` mounted.
    test_preflight: TestPreflight | None = None
    if settings.implement_code and settings.test_preflight and ledger is not None:
        preflight_agent: Any = Agent(
            # The conversation stays whole between this Agent's invocations (re-asks).
            conversation_manager=whole_conversation(),
            name=TEST_PREFLIGHT_LABEL,
            # The Developer's tier: its own `BedrockModel`, as every Developer-family agent has.
            model=_model(settings, "developer"),
            # The toolchain's prompt - a Node preflight installs before it measures.
            system_prompt=_preamble_text(system_prompt_preamble)
            + fill_preflight_slots(agent_prompt(AGENT_PREFLIGHT, toolchain=toolchain), toolchain),
            tools=[],
            sandbox=(
                locked_sandbox(
                    developer_sandbox,
                    ledger=ledger,
                    role=TEST_PREFLIGHT_LABEL,
                    workspace=workspace,
                    # The preflight's builds key like the children's.
                    toolchain=toolchain,
                )
                if developer_sandbox is not None
                else None
            ),
            retry_strategy=build_model_retry(
                TEST_PREFLIGHT_LABEL,
                ledger,
                max_attempts=attempts["developer"],
                service_attempts=service["developer"],
            ),
            hooks=[
                RoleActivityRecorder(TEST_PREFLIGHT_LABEL, ledger),
                ContextBounder(TEST_PREFLIGHT_LABEL, ledger, enabled=settings.bound_context),
                # Answers a call of a tool withdrawn for the run and counts the failures of the tools
                # under the limit; nothing with `Settings.tool_failure_limit` 0.
                *breaker_hooks(TEST_PREFLIGHT_LABEL, ledger, settings),
                RoleHistoryRepair(TEST_PREFLIGHT_LABEL, ledger),
                RoleSettingsRecorder(
                    TEST_PREFLIGHT_LABEL, ledger, settings.built_model("developer"), settings
                ),
                Guardrail(
                    role=TEST_PREFLIGHT_LABEL,
                    allowed_tools=approved_names(AGENT_PREFLIGHT, SANDBOX_TOOLS),
                    workspace=Path(SANDBOX_WORKING_DIR),
                    output_model=PreflightReport,
                    container_tools=approved_names(AGENT_PREFLIGHT, SANDBOX_TOOLS),
                    # The same toolchain as the children's and the integration pass's: the
                    # preflight's install rule is the run's.
                    toolchain=toolchain,
                    # The Developer family's refusal shape: the same image and shell
                    # with a narrower task, and a hard refusal here loses the baseline measurement.
                    soft=agent_soft(AGENT_PREFLIGHT),
                    max_soft_refusals=settings.max_soft_refusals,
                    ledger=ledger,
                    # The `efs` rule's shared surface, the children's and the integration pass's.
                    efs_allowed=_efs_surface(ledger),
                ),
            ],
            structured_output_model=PreflightReport,
            callback_handler=None,
        )
        test_preflight = TestPreflight(
            preflight_agent,
            ledger,
            # The toolchain's reports: surefire under Maven, JUnit XML under Node.
            parse=functools.partial(parse_reports, toolchain=toolchain_for(settings.toolchain)),
            task=preflight_task(toolchain),
            # The shape a reported id is validated against.
            toolchain=toolchain,
            # Whether a reported build recipe is published.
            build_recipe=settings.build_recipe,
        )
    return RoleNodes(
        business=business,
        architect_design=architect_design,
        developer=developer,
        integration=integration,
        # The tools as handed in: the design gate's consumers lookup borrows the
        # advertised `search_code`'s client from them.
        lorekeeper_tools=list(lorekeeper_tools or []),
        dispatcher=dispatcher if contained else None,
        architect_segment_factory=architect_segment_factory,
        test_preflight=test_preflight,
        # Built unconditionally, and **not** gated on `settings.fan_out_developers`, which is the
        # cheaper half of a deliberate asymmetry with `integration` above. A closure costs nothing and
        # constructs no model, no client and no container until the dispatcher calls it, so there is no
        # plan-only-run cost to avoid; whereas an integration pass built for a run that does not need one
        # *demands a container*. `graph.py` still decides the shape from the setting alone, so a run
        # with the setting off has no dispatcher in its graph and never reaches this.
        developer_factory=developer_factory(
            settings,
            lorekeeper_tools=developer_tools,
            workspace=workspace,
            extra_tools=[*extra_developer_tools, *extra_role_tools],
            ledger=ledger,
            read_only_tools=lorekeeper_read_names,
            shared_tools=shared_tools,
            blast_radius_tools=developer_blast_tools,
            sandbox=developer_sandbox,
        ),
    )
