"""Run configuration.

Every `DEFAULT_*` name below is an alias reading `autonomous_agent/defaults.toml`
(`project_config.default`), the "default" rung of each ladder described here. `Settings.from_env`
reads that file for the run's environment - `local` (the `docker` backend) or `agentcore`, by
`AA_AGENT_BACKEND`, then `agent_backend` of the operator's file - so a key the project file writes
under `[agentcore]` is the default there, and the operator's `autonomous_agent.toml` may carry
`[local]` / `[agentcore]` tables whose keys replace its global keys in that environment
(`operator_layer`). Environment variables win. Every setting has a file key, `mode`, `runs_dir`,
`execution_timeout`, `execution_ceiling` and `aws_region` included.

Each authoring role — Business, Solutions-Architect, Developer — runs **exactly once** per run:
`graph.py` builds a directed *acyclic* graph with one node per role, so there is no iteration cap
and no review loop to bound. See `autonomous_agent/graph.py` and `tests/unit/test_graph_shape.py`.

Whether the Developer writes code at all is configuration, and it is **off by default**:

    env var    AA_IMPLEMENT_CODE
    file       implement_code            top level of autonomous_agent.toml
    default    false

With it off, a run produces `requirements.md`, `design.md` and `tasks.md` and touches no source
file: the Developer is built without a write tool and nothing builds or tests code, so a plan-only
run needs no container.

Model selection is per role, resolved highest-wins:

    per-role env var  AA_MODEL_<ROLE>            e.g. AA_MODEL_DEVELOPER
    per-role file     [models.<role>] id         in autonomous_agent.toml
    tier env var      AA_AUTHORITY_MODEL / AA_IMPLEMENTER_MODEL
    file default      [models] default
    role default      ROLE_MODEL_DEFAULTS[role]
    session model     ANTHROPIC_DEFAULT_OPUS_MODEL     only for a role absent from the table

so a project that wants a cheap implementer tier says so in one place. A project that sets nothing
runs each role on its `ROLE_MODEL_DEFAULTS` model, at its `ROLE_EFFORT_DEFAULTS` effort and its
`DEFAULT_MAX_TOKENS_BY_ROLE` output ceiling, on every backend. On a model `effort_capable` says
takes no effort, a per-role effort is refused and a global one dropped (`RoleModel.effort_note`).
Temperature resolves the same way and is separately expressible as *absent*, because some
models reject the parameter outright rather than ignoring it.

The tier variables say "all authority roles, one value"; a per-role setting overrides them and
neither is required.

Bedrock prompt caching resolves the same way, and is **on** unless something turns it off:

    per-role env var  AA_PROMPT_CACHE_<ROLE>     e.g. AA_PROMPT_CACHE_DEVELOPER
    per-role file     [models.<role>] cache      in autonomous_agent.toml
    global env var    AA_PROMPT_CACHE
    file default      [models] cache
    default           on

Unlike temperature, "off" here means *send no cache argument at all* rather than send a
null one, so a run with caching off builds a request with no cache field in it. See
`RoleModel.kwargs` for which boundaries are cached and why no TTL is set.

The reasoning budget resolves the same way (`AA_EFFORT_<ROLE>` → `[models.<role>] effort` →
`AA_EFFORT` → `[models] effort` → `ROLE_EFFORT_DEFAULTS.get(role, "")`): a level of
`EFFORT_LEVELS` is sent as `output_config.effort`; unset sends nothing. See `EFFORT_ENV` and
`EFFORT_CAPABLE`.

The build container resolves the same way, and there are **two** ways to name one because
they mean different things:

    env var    AA_SANDBOX_CONTAINER    file  sandbox_container    a *running* container to attach to
    env var    AA_SANDBOX_IMAGE        file  sandbox_image        an *image* to create one from
    env var    AA_SANDBOX_CACHE_MOUNT  file  sandbox_cache_mount  HOST:CONTAINER, opt-in, no default

`sandbox_container` **wins when both are set**. Only one of the two can mount this run's
workspace — see `roles/sandbox.py`, where `sandbox_session` creates a container with
`runs/<id>/workspace/` bound at `/workspace` and removes it afterwards, while a container named
here is the operator's to create, mount and remove, and its contents are not this run's tree.

`sandbox_cache_mount` is a second bind mount for a warm dependency cache (`~/.m2`, a pip wheel
cache), and it is **absent by default and opt-in on purpose**: the container runs model-authored
commands, so the mount set is the blast radius, and a second host path widens it. Parsed strictly
into `HOST:CONTAINER` with both halves absolute, for the same reason `_flag` refuses a typo - a
mount that looks configured and silently does not mount is worse than an error.

The Lorekeeper interpreter resolves the same way, highest-wins:

    env var    LOREKEEPER_PYTHON
    file       lorekeeper_python         top level of autonomous_agent.toml

It is required, with no default: there is no sensible guess at where another project's
venv lives, and a wrong guess would launch an interpreter that cannot import
`lorekeeper` and fail at the first MCP call rather than at configuration time. It is
deliberately **not** a `LOREKEEPER_*` key in `.env`: Lorekeeper's own config model sets
`env_prefix = "LOREKEEPER_"` and forbids extras, so a key in that namespace which is not
one of *its* fields fails every Lorekeeper command, not just this project's.
"""

from __future__ import annotations

import math
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from botocore.config import Config as BotocoreConfig
from strands.models import CacheConfig

from autonomous_agent import project_config

Mode = Literal["autonomous", "interactive"]
#: The build toolchain the Developer family builds and tests with: `maven`, the default, or `node`.
#: A `Literal`, `Mode`'s pattern, so the AgentCore overrides schema renders it as an enum;
#: `autonomous_agent.toolchain.toolchain_for` resolves the word to its literals and sentences.
ToolchainName = Literal["maven", "node"]

#: Every role that invokes a model, and the tier it belongs to. The tier only
#: decides which `AA_*_MODEL` tier variable applies; a per-role setting overrides it.
#:
#: `resolve_models` iterates this mapping, so a `[models.<name>]` table, a `[role_images]` key or an
#: `AA_ROLE_IMAGE_<NAME>` variable for a name that is not a role here is unread. The Developer's
#: integration pass runs under the Developer's tier, model, image and retry bound as
#: `developer[integration]`.
ROLE_TIERS: dict[str, str] = {
    "business": "authority",
    "architect_design": "authority",
    "developer": "implementer",
}

#: The three roles that author a document under `grounding.guidance`, in the order they run.
#: Named here because two other modules need the same list and neither should own it: `graph.py`
#: wires one node per entry, and the run report reports one guidance record per entry.
AUTHORING_ROLES = ("business", "architect_design", "developer")


def _default(path: str, environment: str | None = None) -> Any:
    """The project file's value at `path`: what every `DEFAULT_*` name below is.
    `autonomous_agent/defaults.toml` is the one place a default is written; none of these names is
    a literal."""
    return project_config.default(path, environment)


def _role_default(
    role: str, key: str, *, global_key: str | None = None, listed_only: bool = False
) -> Any:
    """A role's default of one `[models]` key: `[models.<role>] <key>` of the project file where it is
    written, else `[models] <global_key or key>` - or `None` with `listed_only`, for the tables that
    list only the roles that differ (`DEFAULT_READ_TIMEOUT_BY_ROLE`)."""
    return _role_default_in(_default("models"), role, key, global_key, listed_only)


def _role_default_in(
    models: Mapping[str, Any], role: str, key: str, global_key: str | None, listed_only: bool
) -> Any:
    per_role = models.get(role)
    if isinstance(per_role, Mapping) and key in per_role:
        return per_role[key]
    return None if listed_only else models.get(global_key or key)


def _family_table(key: str) -> dict[str, Any]:
    """One column of `[model_families.<family>]` of the project file, by family."""
    return {family: table[key] for family, table in _default("model_families").items()}


#: The brackets that separate a role from the slice of work one *instance* of it did:
#: `developer[S1]`. Named rather than spelled at each call site, because the shape has to be composed
#: in one place and parsed in another and the two must agree by construction — see `role_label`.
ROLE_LABEL_OPEN = "["
ROLE_LABEL_CLOSE = "]"


def role_label(role: str, slice_id: str) -> str:
    """`developer` + `S1` -> `developer[S1]`: the name **one instance** of a role records under.

    Everything this pipeline records per role is keyed on the role *string*:
    `activity.ACTIVITY_KEY`, `USAGE_KEY` and `CONTEXT_KEY` in the ledger, `role` on every
    `trace.jsonl` audit event, and the `seq` those events pair on. Two Agents sharing one role name
    would overwrite each other there - `_store_usage` stores a running total rather than adding to
    one - so each instance records under a label of its own and the totals stay summable.

    **Strict here, liberal in `role_family`.** This runs at *build* time, before any model call, so
    an empty role or an empty slice raises. The parser folds everything it can instead: a label it
    declines to recognise is a peer's spend dropped from its role's total.

    A `slice_id` containing a bracket of its own is accepted: `role_family` and `role_slice` take
    the outermost pair, so it round-trips.
    """
    if not role:
        raise ValueError("a role label needs a role name; got an empty string")
    if ROLE_LABEL_OPEN in role or ROLE_LABEL_CLOSE in role:
        raise ValueError(
            f"a role name may not contain {ROLE_LABEL_OPEN!r} or {ROLE_LABEL_CLOSE!r}: {role!r}"
        )
    if not slice_id:
        raise ValueError(f"a role label for {role!r} needs a slice id; got an empty string")
    return f"{role}{ROLE_LABEL_OPEN}{slice_id}{ROLE_LABEL_CLOSE}"


def role_family(label: str) -> str:
    """The role a recorded name belongs to: `developer[S1]` -> `developer`, `developer` -> `developer`.

    **The one function every per-role reader folds through**, so that a fan-out child's records reach
    its role's total instead of sitting in a key nobody sums. `activity.usage_by_role_family` and
    `context_by_role_family` are built on it, `nodes/terminal.py`'s guidance table groups its rows by
    it, and `harness/accounting.attribute_to_configured_model` resolves a model through it —
    because a child priced against no model is a token nobody charged for.

    **Deliberately liberal, and this is the half that has to be got right.** Anything of the shape
    `<something>[<anything>]` folds to `<something>`, including an empty slice: the cost of declining
    a label is a peer's spend dropped from its role's figure, which is the defect the convention
    exists to remove, and the cost of folding one string too many is that two records a reader can
    still see separately in `usage_by_role` are added together. Those are not symmetric.

    Anything **not** of that shape is returned unchanged, which is the rule rather than a list of
    cases: every role name without brackets, a name that opens a bracket and never closes it
    (`developer[S1`, a truncated write), and a name whose part *before* the bracket is empty (`[S1]`).
    The last is the one worth stating a reason for — folding it would merge unrelated records under a
    single empty key, which is worse than leaving it visible as the anomaly it is.

    Never raises: it runs inside readers that are already documented not to, and a non-string is
    stringified rather than refused, because `trace.jsonl` and `ledger.json` are JSON and a `role`
    field is whatever was written there.
    """
    text = str(label)
    if not text.endswith(ROLE_LABEL_CLOSE):
        return text
    head, _, _ = text.partition(ROLE_LABEL_OPEN)
    # `head == text` means there was no opening bracket at all, so the trailing `]` is just a
    # character in the name; `not head` is the `[S1]` case above.
    if head == text or not head:
        return text
    return head


def role_slice(label: str) -> str | None:
    """The slice a labelled role name names: `developer[S1]` -> `S1`. `None` when it carries none.

    `None` rather than `""` for an unlabelled role, because "this record is one role's whole run" and
    "this record is a slice whose id was empty" are different findings and a caller that has to tell
    them apart cannot do it from a falsy string. The outermost pair is taken, so a slice id containing
    a bracket comes back whole; see `role_label`.
    """
    text = str(label)
    family = role_family(text)
    if family == text:
        return None
    return text[len(family) + len(ROLE_LABEL_OPEN) : -len(ROLE_LABEL_CLOSE)]


#: The Developer's integration pass: the one role run once more over the whole tree after the fan-out.
#: Its slice and its label - `developer[integration]` - so every per-role reader folds it into the
#: Developer's image, model and figures (`role_family`) while `usage_by_role` keeps it apart, as it does a
#: fan-out child's. The graph node that runs it is `nodes.integration.INTEGRATION_NODE` (`integration`).
INTEGRATION_SLICE = "integration"
INTEGRATION_LABEL = role_label("developer", INTEGRATION_SLICE)
#: The Developers' build lock: a file at the root of the run workspace - `/workspace/.aa-build.lock`
#: in every container, the mount's own file on the host - that `roles/sandbox.BuildLockedSandbox` holds an exclusive
#: `fcntl.flock` on around every `mvn`/`mvnw` command, so one build runs at a time per run. Named here, where
#: `nodes/diff.py` can exclude it from the run's change set without importing the sandbox.
BUILD_LOCK_FILE = ".aa-build.lock"


#: Read from the working directory. Machine-specific, so it is gitignored and
#: `autonomous_agent.example.toml` is the documented template.
CONFIG_FILENAME = "autonomous_agent.toml"
CONFIG_PATH_ENV = "AA_CONFIG"

#: The interpreter's own model, which is what an operator means by "use the model I
#: am already using". Read from the environment rather than hardcoded so it tracks
#: whatever the session actually is.
SESSION_MODEL_ENV = "ANTHROPIC_DEFAULT_OPUS_MODEL"

_UNSET = object()

#: Output ceiling per model call. Set here rather than left to the SDK default, because on a
#: model that thinks by default this bounds **thinking plus response text together**: with too
#: small a ceiling the budget goes on reasoning and the call ends on `MaxTokensReachedException`
#: before the role emits its artifact. Every role here produces a structured artifact after a few
#: grounding calls, so a five-figure ceiling is right: large enough that thinking never crowds out
#: the artifact, small enough to bound a runaway turn.
DEFAULT_MAX_TOKENS = _default("models.unlisted_role_max_tokens")

#: The output ceiling of the three whole-artifact roles when nothing is configured, on every backend.
#: The rung below `[models] max_tokens` and above `DEFAULT_MAX_TOKENS`. `read_timeout` follows by
#: `thinking_read_timeout_floor`; segment and sketch ceilings are separate settings.
DEFAULT_MAX_TOKENS_BY_ROLE: dict[str, int] = {
    role: _role_default(role, "max_tokens") for role in ROLE_TIERS
}

#: The last rung of the model-id ladder for these roles, ahead of the session model: Bedrock
#: inference-profile ids. Keyed by role, not tier - `business` and `architect_design` share a tier
#: and may differ here. A role outside the table still falls back to `SESSION_MODEL_ENV`.
ROLE_MODEL_DEFAULTS: dict[str, str] = {
    role: _role_default(role, "id", global_key="default") for role in ROLE_TIERS
}

#: Global switch for Bedrock prompt caching. Env-overridable because it is a cost/behaviour
#: trade-off rather than a customer requirement - and defaulted **on**: without it every turn
#: re-bills the whole prefix at the full input price.
PROMPT_CACHE_ENV = "AA_PROMPT_CACHE"
DEFAULT_PROMPT_CACHE = _default("models.cache")

#: Whether the Developer implements the task plan it just wrote, or stops at `tasks.md`.
#:
#: **Off by default.** A run's deliverable is the three documents; writing code is an extra the
#: operator asks for. `roles.factory` gives the Developer no write tool at all when this is false,
#: so a plan-only run *cannot* touch a file and needs no sandbox container.
#:
#: Env-overridable, because it is an operator's choice about one run rather than a customer
#: requirement about every run.
IMPLEMENT_CODE_ENV = "AA_IMPLEMENT_CODE"
DEFAULT_IMPLEMENT_CODE = _default("implement_code")

#: Whether the `developer` node is one Agent for the whole design, or one Agent per user story.
#:
#: `graph.py` reads it at build time and wraps the Developer node in `nodes/dev_pool.DevPool` or
#: does not, so a run with it off has no dispatcher in its graph at all and
#: `AA_FAN_OUT_DEVELOPERS=false` gives the single Developer exactly.
#:
#: It buys per-story context isolation and per-story attribution (`usage_by_role` gains a
#: `developer[<story>]` key per child). How many children run at once is
#: `MAX_CONCURRENT_DEVELOPERS_ENV` below, and `DEVELOPER_RETRIES_ENV` carries the retry count
#: beside it. Both are ints parsed exactly as `segment_batch` is — env over file, `bool` refused,
#: below the minimum refused rather than clamped — because a cap of zero starts no child while
#: every gate reports success, and a negative retry count means nothing.
#:
#: Two sources, environment over the config file, parsed by `_flag`.
FAN_OUT_DEVELOPERS_ENV = "AA_FAN_OUT_DEVELOPERS"
DEFAULT_FAN_OUT_DEVELOPERS = _default("fan_out_developers")

#: Contained roles. On, every role
#: node - and every fan-out child and researcher - runs as `python -m autonomous_agent.agent_main`
#: inside a container built from its role's image, launched and tracked by one host-side
#: `dispatcher.ContainerDispatcher`, and what bounds it is its mount set. Off is the in-process path:
#: the same graph, `add_node` lines, node names, payload keys, halt reasons and exit
#: codes. Two sources, highest wins, parsed by `_flag` for the same reason as every other switch here:
#: `AA_CONTAINED_ROLES=flase` falling through to the default would silently run the roles on the host
#: while the operator believes them contained. A `RoleNodes` without a dispatcher (a stand-in graph,
#: the ledger-less dry run) runs in process whatever this says and records that once
#: (`graph.build_graph`, a `container`/`in_process` trace event) - visible, never silent.
CONTAINED_ROLES_ENV = "AA_CONTAINED_ROLES"
DEFAULT_CONTAINED_ROLES = _default("contained_roles")
#: The image each role runs in when contained: `AA_ROLE_IMAGE_<ROLE>` (the role name upper-cased,
#: `AA_ROLE_IMAGE_ARCHITECT_DESIGN`), or the `[role_images]` table of the config file, or these tags -
#: the ones `autonomous_agent/images/build.sh` builds. A fan-out child and a researcher run in their
#: family's image (`role_family`). An empty override counts as unset, the repository's convention.
ROLE_IMAGE_ENV_PREFIX = "AA_ROLE_IMAGE_"
DEFAULT_ROLE_IMAGES: dict[str, str] = _default("role_images")
#: The wall-clock bound on one agent container, seconds; unset (the default) means the remaining
#: graph budget (`execution_timeout_seconds` less what the run has used) bounds each launch, so no
#: container outlives the run that started it. Parsed by `_count` with a floor of 1: a zero would
#: kill every container at launch while every node reported a timeout.
AGENT_TIMEOUT_ENV = "AA_AGENT_TIMEOUT_S"

#: Which process boundary the contained roles run behind. `docker` - the host-side
#: `ContainerDispatcher` starts one hardened container per agent, the default - or `agentcore` - every
#: agent is a session of an Amazon Bedrock AgentCore Runtime sharing one EFS file system
#: (`extensions.agentcore.dispatcher.AgentCoreDispatcher`, imported only then, at the one seam in
#: `roles/factory.dispatcher_for`). Read only when `contained_roles` is on. Two sources, environment
#: first; parsed strictly by `_agent_backend`, `_thinking_display`'s shape: a third word raises rather
#: than falling through to docker, because a run that *looked* contained-on-AgentCore and was not would
#: spend on the wrong estate. The names are also `extensions.agentcore.constants.BACKEND_*`; a test
#: keeps the two copies equal.
AGENT_BACKEND_ENV = "AA_AGENT_BACKEND"
BACKEND_DOCKER = "docker"
BACKEND_AGENTCORE = "agentcore"
AGENT_BACKENDS: tuple[str, ...] = (BACKEND_DOCKER, BACKEND_AGENTCORE)
DEFAULT_AGENT_BACKEND = _default("agent_backend")

#: How many Developer children the dispatcher runs at once on a fan-out run.
#:
#: **At least 1, refused rather than clamped at 0** for `SEGMENT_BATCH_ENV`'s reason: a cap of zero
#: is not a smaller pool but no pool, a dispatcher that starts no child while every story stays
#: `not-started` and no gate says why. A `bool` is refused because `max_concurrent_developers = true`
#: in a config file would otherwise read as a cap of one. The cap is an upper bound: the P0 gate and
#: the write-set holds bound the width first.
#:
#: Parsed and validated on every backend, **not applied under `agent_backend = "agentcore"`** —
#: `Settings.developer_concurrency` reads `None` there and the dispatcher's child gate admits every
#: ready story at once (`dispatcher.concurrency_gate`); records carry `UNBOUNDED` where the number
#: stands. The AgentCore runtime's concurrent-session quota is the remaining bound.
MAX_CONCURRENT_DEVELOPERS_ENV = "AA_MAX_CONCURRENT_DEVELOPERS"
DEFAULT_MAX_CONCURRENT_DEVELOPERS = _default("max_concurrent_developers")

#: How many *more* times a failed Developer child is re-run as a fresh agent before its story is marked
#: `error` and the dispatcher starts no new child. Two more attempts is three in all.
#: **At least 0**: no retry is a coherent policy (fail on the first
#: failure), so zero is legal here where it is not for the cap; a negative count is refused. Each
#: retry is a paid model call.
DEVELOPER_RETRIES_ENV = "AA_DEVELOPER_RETRIES"
DEFAULT_DEVELOPER_RETRIES = _default("developer_retries")

#: Whether the Solutions-Architect may distribute its blast-radius research to researcher agents:
#: a `dispatch_research` tool on the Architect that runs one fresh researcher Agent
#: per independent question, each holding the Architect's Lorekeeper scope and nothing else, each
#: returning a digest — so the multi-hop trace of two services runs in parallel and its tool results
#: never enter the Architect's own conversation.
#:
#: **Off leaves the Architect without the tool**: no tool in its list or allowlist, no prompt
#: section, no researcher built.
#:
#: Two sources, highest wins, parsed by `_flag` — `segment_authoring`'s shape, for its reason: a
#: misspelling that fell through to the default would run the distributed shape for an operator
#: measuring the single-conversation one.
DISTRIBUTED_RESEARCH_ENV = "AA_DISTRIBUTED_RESEARCH"
DEFAULT_DISTRIBUTED_RESEARCH = _default("distributed_research")

#: How many researcher agents one Architect runs at once: one `asyncio.Semaphore`
#: shared by every `dispatch_research` call of the run, so two calls emitted in one turn cannot
#: exceed it together. **At least 1, refused rather than clamped at 0** for the developer
#: cap's reason: a cap of zero is not a smaller pool but no pool, a dispatch that starts no
#: researcher while every query stays unanswered and the Architect reads an empty result as an
#: answer. A `bool` is refused because `max_concurrent_researchers = true` in a config file would
#: otherwise read as a cap of one.
#:
#: Under `agent_backend = "agentcore"` the width is `DEFAULT_AGENTCORE_RESEARCHER_CONCURRENCY`
#: whatever this says; this cap applies elsewhere.
MAX_CONCURRENT_RESEARCHERS_ENV = "AA_MAX_CONCURRENT_RESEARCHERS"
DEFAULT_MAX_CONCURRENT_RESEARCHERS = _default("max_concurrent_researchers")

#: The width a record carries where a cap number would stand when the backend applies none.
#: Under `agentcore` the Developer-child gate admits every entrant, so the fan-out record's
#: `max_concurrent` and every trace event that names the cap carry this word - **a word, never a
#: number**, so a report reads the width that was applied and never a figure that was not.
#: `width_label` is the one place that renders it; `Settings.developer_concurrency` is where `None`
#: (this marker's value) comes from. `researcher_concurrency` is a number on every backend.
UNBOUNDED = "unbounded"


def width_label(cap: int | None) -> int | str:
    """The width as a record carries it: the cap number, or `UNBOUNDED` for `None`.

    `None` is what `Settings.developer_concurrency` reads under `agentcore`; every other backend
    hands in its validated cap and reads it back unchanged.
    """
    return UNBOUNDED if cap is None else cap


#: How many *more* times a failed research job — an attempt that raised, returned no digest or ran
#: past `research_timeout` — is re-run as a fresh researcher before the job is `failed`, its query
#: and reason recorded, and the dispatch starts no new job. One more attempt is two in
#: all. **At least 0**: no retry is a coherent policy (fail on the
#: first failure), so zero is legal here where it is not for the cap; a negative count is refused.
#: Each retry is a paid conversation.
RESEARCH_RETRIES_ENV = "AA_RESEARCH_RETRIES"
DEFAULT_RESEARCH_RETRIES = _default("research_retries")

#: The wall clock one research attempt may take, in seconds, before it counts as failed and is
#: retried: `asyncio.wait_for` around the researcher's `invoke_async`. **At
#: least 1, refused rather than clamped at 0**: a timeout of zero is not a shorter wait but no wait,
#: every attempt failing before its first Lorekeeper call while the dispatch reports each as timed
#: out. A wall clock, not a token budget: a job that was about to answer when it fires is paid for
#: and retried. A `bool` is refused for the cap's reason.
RESEARCH_TIMEOUT_ENV = "AA_RESEARCH_TIMEOUT"
DEFAULT_RESEARCH_TIMEOUT_S = _default("research_timeout")

#: The researcher width under `agent_backend = "agentcore"`, whatever
#: `max_concurrent_researchers` says - one rule on that backend, not a second ladder.
DEFAULT_AGENTCORE_RESEARCHER_CONCURRENCY = _default(
    "max_concurrent_researchers", project_config.environment_for(BACKEND_AGENTCORE)
)

#: How many research jobs one dispatching role may start per run, and how many dispatches it may make
#: (read by `research_dispatch.ResearchBudget`). Env -> top-level key
#: (`research_max_jobs` / `research_max_dispatches`) -> default; at least 1, through `_count`.
RESEARCH_MAX_JOBS_ENV = "AA_RESEARCH_MAX_JOBS"
DEFAULT_RESEARCH_MAX_JOBS = _default("research_max_jobs")
RESEARCH_MAX_DISPATCHES_ENV = "AA_RESEARCH_MAX_DISPATCHES"
DEFAULT_RESEARCH_MAX_DISPATCHES = _default("research_max_dispatches")

#: The switches and limits of the document and flow behaviours, each env -> top-level key of the same
#: name -> default. The switches go through `_flag`; the counts through `_count` with 0 legal (the
#: behaviour is off, or the cap is lifted); the ratio through `_ratio`, 0 turning its question off.
#: `research_business_digests`: the Business researchers' digests are handed to the Architect.
RESEARCH_BUSINESS_DIGESTS_ENV = "AA_RESEARCH_BUSINESS_DIGESTS"
DEFAULT_RESEARCH_BUSINESS_DIGESTS = _default("research_business_digests")
#: `research_jobs_per_repository`: jobs of one dispatch per repository its questions name.
RESEARCH_JOBS_PER_REPOSITORY_ENV = "AA_RESEARCH_JOBS_PER_REPOSITORY"
DEFAULT_RESEARCH_JOBS_PER_REPOSITORY = _default("research_jobs_per_repository")
#: `design_source_read`: the Architect holds a read-only tool over the working copy.
DESIGN_SOURCE_READ_ENV = "AA_DESIGN_SOURCE_READ"
DEFAULT_DESIGN_SOURCE_READ = _default("design_source_read")
#: `merge_module_chain_max`: stories of one in-module dependency chain merged into one story.
MERGE_MODULE_CHAIN_MAX_ENV = "AA_MERGE_MODULE_CHAIN_MAX"
DEFAULT_MERGE_MODULE_CHAIN_MAX = _default("merge_module_chain_max")
#: `criteria_per_clause_max`: criteria per clause of the ask above which the Business Agent is asked
#: once.
CRITERIA_PER_CLAUSE_MAX_ENV = "AA_CRITERIA_PER_CLAUSE_MAX"
DEFAULT_CRITERIA_PER_CLAUSE_MAX = _default("criteria_per_clause_max")
#: `description_budget_reask`: a story description over its budget is asked for once, alone.
DESCRIPTION_BUDGET_REASK_ENV = "AA_DESCRIPTION_BUDGET_REASK"
DEFAULT_DESCRIPTION_BUDGET_REASK = _default("description_budget_reask")
#: `tool_failure_limit`: identical failures after which a derived tool is withdrawn for the run.
TOOL_FAILURE_LIMIT_ENV = "AA_TOOL_FAILURE_LIMIT"
DEFAULT_TOOL_FAILURE_LIMIT = _default("tool_failure_limit")
#: `held_request_seconds`: the longest wait inside a request a story may state without a finding.
HELD_REQUEST_SECONDS_ENV = "AA_HELD_REQUEST_SECONDS"
DEFAULT_HELD_REQUEST_SECONDS = _default("held_request_seconds")
#: `build_recipe`: the test preflight publishes a build recipe; sessions and the gate use it.
BUILD_RECIPE_ENV = "AA_BUILD_RECIPE"
DEFAULT_BUILD_RECIPE = _default("build_recipe")

#: The design-shape thresholds (read by `shape.py`): the longest
#: `depends_on` chain in stories, the P0 count, the P0 stories' `writes_under` entries, the tasks of a
#: P0 story and of any story. Env -> `[design.shape] max_depth|max_p0|p0_max_files|p0_max_tasks|max_tasks`
#: -> default; at least 1, through `_count`, a refusal naming its source.
SHAPE_MAX_DEPTH_ENV = "AA_SHAPE_MAX_DEPTH"
DEFAULT_SHAPE_MAX_DEPTH = _default("design.shape.max_depth")
SHAPE_MAX_P0_ENV = "AA_SHAPE_MAX_P0"
DEFAULT_SHAPE_MAX_P0 = _default("design.shape.max_p0")
SHAPE_P0_MAX_FILES_ENV = "AA_SHAPE_P0_MAX_FILES"
DEFAULT_SHAPE_P0_MAX_FILES = _default("design.shape.p0_max_files")
SHAPE_P0_MAX_TASKS_ENV = "AA_SHAPE_P0_MAX_TASKS"
DEFAULT_SHAPE_P0_MAX_TASKS = _default("design.shape.p0_max_tasks")
SHAPE_MAX_TASKS_ENV = "AA_SHAPE_MAX_TASKS"
DEFAULT_SHAPE_MAX_TASKS = _default("design.shape.max_tasks")

#: The phase floors of the fan-out budget, seconds (read by `budget.py`):
#: `fanout_budget_s(depth) = depth x story floor + integration floor`. Env -> top-level key
#: (`story_floor_s` / `integration_floor_s`) -> default; at least 0 (0 = no floor for that phase).
STORY_FLOOR_ENV = "AA_STORY_FLOOR_S"
DEFAULT_STORY_FLOOR_S = _default("story_floor_s")
INTEGRATION_FLOOR_ENV = "AA_INTEGRATION_FLOOR_S"
DEFAULT_INTEGRATION_FLOOR_S = _default("integration_floor_s")

#: The most the fan-out may extend the run's budget to, seconds. Unset is `None`:
#: the ceiling equals `execution_timeout_seconds`, so no extension unless a launcher allows one. A value
#: below the budget is raised to the budget, recorded nowhere. Environment only, `AA_EXECUTION_TIMEOUT`'s
#: source; at least 1.
EXECUTION_CEILING_ENV = "AA_EXECUTION_CEILING"

#: How many times a Developer-family `Guardrail` refuses a tool call *softly* before a refusal ends
#: the stage. The guard is built `soft=True`: the first N−1 refusals reach the model as a cancelled
#: tool call carrying the refusal and its count (`refusal 1 of 3 …`) and the role keeps its turn; the
#: N-th is raised hard, so a model looping on refused commands still ends the stage. Every refusal is
#: one `guardrail`/`refused` trace event. **At least 1, refused rather than clamped at 0** for the caps'
#: reason: a bound of zero is not "no soft refusals" but a shape no code path takes (the first refusal
#: would have to be both soft and hard); `AA_MAX_SOFT_REFUSALS=1` makes the first refusal hard, with
#: the event recorded. A `bool` is refused because `max_soft_refusals = true` in a config file would
#: read as a bound of one. The authority roles' refusals stay hard; this knob reaches the Developer
#: family's guards (the whole-run Developer, every story child, the integration pass
#: `developer[integration]` and `developer[test_preflight]`).
MAX_SOFT_REFUSALS_ENV = "AA_MAX_SOFT_REFUSALS"
DEFAULT_MAX_SOFT_REFUSALS = _default("max_soft_refusals")

#: Whether every role Agent carries a `context_hook.ContextBounder` — the `AfterToolCallEvent` hook
#: that compacts Lorekeeper results to one line per node (every component id verbatim), caps shell
#: output to its head and tail and elides the heredoc bodies of the files the Developer writes, at the
#: moment each lands in the conversation.
#:
#: **On by default, and a switch rather than a set of knobs.** The caps are constants in
#: `context_bounds`, so the only thing to configure is whether the hook is inert:
#: `AA_BOUND_CONTEXT=false` lets a trial measure what the hook saves.
#:
#: Two sources, highest wins, parsed by `_flag` - `implement_code`'s shape, for the same reason: a
#: misspelt value falling through to the default would run the bounded shape for an operator who asked
#: for the unbounded one.
BOUND_CONTEXT_ENV = "AA_BOUND_CONTEXT"
DEFAULT_BOUND_CONTEXT = _default("bound_context")

#: The context size, in prompt tokens, at which a fan-out child's **old tool results are cleared**.
#: Read by `context_window.ContextWindow`, registered on the Developer children only: after a model
#: call whose prompt (`activity.context_tokens` of its usage) reached this many tokens, the next
#: request goes out with every `toolResult` older than the last `child_context_keep_turns` assistant
#: turns replaced by a one-line stub - ids, `toolUse` blocks, Lorekeeper results and the latest `view`
#: per file kept - and not again until the size has fallen below the threshold and reached it once
#: more. A step, not a rolling window, because every rewrite of an old message invalidates the prompt
#: cache from that point.
#:
#: **0 is off**: nothing is cleared. **Negative raises** - a threshold the
#: size can never fall below would clear on the first call and never again - and so does a value that
#: is not a whole number, `true` included (`_count`'s refusals). Also `child_context_clear_at` in
#: `autonomous_agent.toml`; env wins.
CHILD_CONTEXT_CLEAR_AT_ENV = "AA_CHILD_CONTEXT_CLEAR_AT"
DEFAULT_CHILD_CONTEXT_CLEAR_AT = _default("child_context_clear_at")

#: How many of the most recent assistant turns a clearing leaves intact. The
#: results of those turns are what the child is working from right now; everything older is one stub
#: naming the tool and the chars it replaced, so the model knows what to call again. **At least 1,
#: refused rather than clamped at 0**: the turn the model has not yet answered must never be cleared,
#: and a count of zero would ask for exactly that. A `bool` is refused for `_count`'s reason. Read only
#: when `child_context_clear_at` is above 0. Also `child_context_keep_turns` in `autonomous_agent.toml`;
#: env wins.
CHILD_CONTEXT_KEEP_TURNS_ENV = "AA_CHILD_CONTEXT_KEEP_TURNS"
DEFAULT_CHILD_CONTEXT_KEEP_TURNS = _default("child_context_keep_turns")

#: The integration pass's shell window: the largest `timeout` its `sandbox_shell` accepts for one
#: call, in seconds. The SDK's shell tool hands the model's `timeout` (120 s by default) straight to
#: the sandbox, and `LocalSandbox.default_timeout_s` (the run's `execution_timeout_seconds`) bounds
#: only a call that names none. The Guardrail's `background` rule refuses a backgrounded whole-tree
#: run for every role; with this window the whole-tree `mvn -o -fae test` runs in the foreground with
#: `timeout` up to this many seconds. `roles/sandbox.BuildLockedSandbox.max_timeout_s` caps the
#: model's argument under `INTEGRATION_LABEL`; a story child's cap is
#: `DEFAULT_CHILD_SHELL_TIMEOUT_S`, not a setting (a child builds its own modules with `-pl`). **At least
#: 1**, refused at 0 and for a `bool` (`_count`). Also `integration_shell_timeout` in
#: `autonomous_agent.toml`; env wins.
INTEGRATION_SHELL_TIMEOUT_ENV = "AA_INTEGRATION_SHELL_TIMEOUT"
DEFAULT_INTEGRATION_SHELL_TIMEOUT_S = _default("integration_shell_timeout")
#: A story child's shell window: the largest `timeout` one `sandbox_shell` call of a fan-out
#: child accepts. Not a setting: a child builds the modules its story owns (`mvn -o -q -pl <module> -am
#: test`), which takes minutes.
DEFAULT_CHILD_SHELL_TIMEOUT_S = _default("child_shell_timeout_s")

#: The limit of one build or test call in the integration pass, seconds. The pass's
#: shell window allows up to `DEFAULT_INTEGRATION_SHELL_TIMEOUT_S` for one call, and a hung test run is
#: ended only by the limit the agent chose. A larger
#: requested `timeout` on a build or test line (`build_commands.needs_build_lock`'s reading) is clamped
#: to this, the result carries `timeout_clamped_from` and the trace one `shell_timeout`/`clamped`
#: event. A call that is no build keeps the window; a Developer child's limit
#: (`DEFAULT_CHILD_SHELL_TIMEOUT_S`) is separate. A value at or above the window clamps nothing.
#: **At least 1**, refused at 0 and for a `bool` (`_count`). Also `integration_call_max_s` in
#: `autonomous_agent.toml`; env wins.
INTEGRATION_CALL_MAX_ENV = "AA_INTEGRATION_CALL_MAX_S"
DEFAULT_INTEGRATION_CALL_MAX_S = _default("integration_call_max_s")

#: A build or test call is bounded by what the same selection took earlier in the session or,
#: from the test preflight, in the run: `max(floor, multiple x the longest earlier completed run)`
#: when that is lower than the limit asked for - every Developer-family agent, under both sandboxes.
#: The selection is
#: `build_commands.build_selection`'s: the directory, the tool, its goals or script, the modules and
#: whether the run is narrowed to named tests - not which, nor the log redirections; an install has
#: none. The multiple cannot bound a short earlier run (a first run that failed in a second, then
#: the real one), so the floor does. A first
#: run of a selection, an install and a call that is no build keep the limit asked for; each call the
#: bound ends doubles the selection's next bound, so a run that is slow and not hung completes on a
#: later try. A floor at or above the agent's window bounds nothing. **At least 1** each, refused at
#: 0 and for a `bool` (`_count`). Also `repeat_call_multiple` and `repeat_call_floor_s` in
#: `autonomous_agent.toml`; env wins.
REPEAT_CALL_MULTIPLE_ENV = "AA_REPEAT_CALL_MULTIPLE"
DEFAULT_REPEAT_CALL_MULTIPLE = _default("repeat_call_multiple")
REPEAT_CALL_FLOOR_ENV = "AA_REPEAT_CALL_FLOOR_S"
DEFAULT_REPEAT_CALL_FLOOR_S = _default("repeat_call_floor_s")

#: How many builds and test runs are in flight at once across the keys of the build lock.
#: The lock's keys are per repository, so builds of different repositories run together and
#: this bounds how many. A slot is one
#: more byte range of the lock file (`roles/sandbox.BuildLockedSandbox.max_builds`), taken after the keys
#: and released with them, so the bound holds across the containers of a run. **Default: half the cores
#: this process may run on, at least 1** (`default_max_concurrent_builds`: 4 on 8 cores, 1 on 2).
#: **At least 1**, refused at 0 and for a `bool` (`_count`). Also `max_concurrent_builds` in
#: `autonomous_agent.toml`; env wins.
MAX_CONCURRENT_BUILDS_ENV = "AA_MAX_CONCURRENT_BUILDS"


def default_max_concurrent_builds(cores: int | None = None) -> int:
    """`max(1, cores // 2)`: `cores` is the CPUs this process may run on (its affinity where the
    platform tells it, else the machine's count) - a test suite is itself several processes wide."""
    if cores is None:
        try:
            cores = len(os.sched_getaffinity(0))
        except AttributeError, OSError:
            cores = os.cpu_count() or 1
    return max(1, cores // 2)


#: Whether an authoring role emits its artifact in **one** model response, or as a sketch call
#: followed by one detail call per batch of items.
#:
#: **On by default.** A whole design in one response is tens of thousands of output tokens, minutes
#: of streaming after the thinking that precedes it, which outlasts a read timeout. Segmented, each
#: response is one batch of stories.
#:
#: Two sources, highest wins, parsed by `_flag` — `bound_context`'s shape, for its reason: a
#: misspelling that fell through to the default would make two trials identical while claiming to
#: differ in exactly this.
SEGMENT_AUTHORING_ENV = "AA_SEGMENT_AUTHORING"
DEFAULT_SEGMENT_AUTHORING = _default("segment_authoring")

#: How many items one detail call emits — three stories, or three of one story's tasks.
#:
#: Three rather than one because a batch is one model call with its own prompt and its own prefill of
#: the sketch, so a batch of one pays that overhead per item; and rather than ten because the whole
#: point is a response that finishes comfortably inside `DEFAULT_SEGMENT_MAX_TOKENS`.
#:
#: Configurable, and **refused rather than clamped at 0**: zero items per call is not a smaller batch
#: but no batch at all, which would assemble an artifact missing every item while every call reported
#: success. `_batch_size` raises, naming its source.
SEGMENT_BATCH_ENV = "AA_SEGMENT_BATCH"
DEFAULT_SEGMENT_BATCH = _default("segment_batch")

#: How many emitted identifiers the design gate looks up by name across the estate, per story:
#: one `search_code` per identifier through the
#: Architect's own MCP client, the rest recorded as `truncated`. A count: 0 is refused, not clamped.
#: Per story, so a design of many stories is not cut at the first stories' names.
EMITS_LOOKUP_MAX_ENV = "AA_EMITS_LOOKUP_MAX"
DEFAULT_EMITS_LOOKUP_MAX = _default("emits_lookup_max")
#: The ceiling of the same lookup over the whole design: after the per-story cap,
#: at most this many identifiers are looked up, one per story in turn, the rest recorded as
#: `truncated_design`. A count: 0 is refused, not clamped.
EMITS_LOOKUP_DESIGN_MAX_ENV = "AA_EMITS_LOOKUP_DESIGN_MAX"
DEFAULT_EMITS_LOOKUP_DESIGN_MAX = _default("emits_lookup_design_max")

#: How many seed spaces the requirements gate pre-fetches the blast radius for, both directions:
#: the start repository
#: first, then the requirements' surfaces; the rest is `prefetch_truncated`. A count: 0 is refused.
BLAST_RADIUS_PREFETCH_MAX_ENV = "AA_BLAST_RADIUS_PREFETCH_MAX"
DEFAULT_BLAST_RADIUS_PREFETCH_MAX = _default("blast_radius_prefetch_max")

#: How many of the design's detail segments the Solutions-Architect authors at once.
#:
#: `nodes/segments.author_in_segments` runs the design's detail batches as a dependency-ordered pool:
#: a batch whose stories depend on no story of an unanswered batch is ready, ready batches run
#: concurrently up to this width — each on its own Architect Agent — and a dependent batch waits.
#: The default is the fan-out's own cap, `DEFAULT_MAX_CONCURRENT_DEVELOPERS`; the dependency graph
#: binds first. A width of 1 runs batch after batch in document order. The plan side always runs
#: at 1.
#:
#: **Refused rather than clamped at 0**, for `SEGMENT_BATCH_ENV`'s reason: a width of zero is not a
#: narrower pool but no pool, an engine that starts no detail call while the sketch reports success.
#: A `bool` is refused because `segment_width = true` in a config file would otherwise read as a width
#: of one.
SEGMENT_WIDTH_ENV = "AA_SEGMENT_WIDTH"
DEFAULT_SEGMENT_WIDTH = _default("segment_width")

#: Whether an implementing run measures the workspace's failing tests **before** the Developer changes
#: anything. On, one more Developer-family agent - `developer[test_preflight]`, the Developer's
#: image, model and sandbox with a narrower task - runs the
#: tests beside the authoring roles, and its baseline (`shared/baseline_tests.md`) reaches the
#: Developer family as one input block: a test that failed at preflight is pre-existing and is repaired
#: only when it directly covers a file the job changes. Off: no
#: preflight agent, no block, no `test_preflight`/`test_repairs` events. Two sources, `_flag`, a typo
#: raises, for `CONTAINED_ROLES_ENV`'s reason. Read only on an implementing run: a plan-only run
#: builds nothing and has no baseline to take.
TEST_PREFLIGHT_ENV = "AA_TEST_PREFLIGHT"
DEFAULT_TEST_PREFLIGHT = _default("test_preflight")
#: A **host** directory holding a Maven local repository (`<dir>/repository`, and a `settings.xml` when
#: the operator wants it offline), bind-mounted read-write at the image's `MAVEN_CONFIG`
#: (`/home/agent/.m2`) into the containers that build
#: and into no other. Absent by default: an ordinary run has no seeded repository and
#: resolves online. The benchmark harness sets it to the trial's seeded copy (`cache-x-1/m2`), so the
#: builds resolve offline instead of downloading every dependency.
#: Two sources, `_text_setting`'s shape: a string path, an
#: empty value is absent, a non-string in the file raises.
MAVEN_CACHE_DIR_ENV = "AA_MAVEN_CACHE_DIR"
#: Which toolchain the Developer family builds and tests with:
#: `maven` - `mvn -o -q -pl <module> -am test` per story, `mvn -o -fae test` on
#: the integration pass, surefire reports, the Maven cache at `CONTAINER_M2` - or `node` - `npm run
#: test:unit` inside each cloned repository, JUnit/TAP reports, the npm cache at `CONTAINER_NPM`,
#: `/opt/node24/bin` first on the PATH (`autonomous_agent.toolchain`). Two sources, environment
#: first; parsed strictly by `_toolchain`, `_agent_backend`'s shape: a third word raises rather than
#: falling through to Maven, because a run that *looked* like a Node run and built with Maven would
#: spend on the wrong corpus. The harness sets it per
#: corpus (`abx_harness.arm_x_settings`); the names are also the keys of
#: `autonomous_agent.toolchain.TOOLCHAINS`, and a test keeps the two equal.
TOOLCHAIN_ENV = "AA_TOOLCHAIN"
TOOLCHAIN_NAMES: tuple[ToolchainName, ...] = ("maven", "node")
DEFAULT_TOOLCHAIN: ToolchainName = _default("toolchain")
#: A **host** directory holding an npm cache (`_cacache/` inside), the Node counterpart of
#: `MAVEN_CACHE_DIR_ENV`: bind-mounted read-write at `CONTAINER_NPM`
#: (`/home/agent/.npm`) into the building containers under `toolchain = "node"`, so installs resolve
#: from the shared cache instead of pulling every package per repository.
#: Absent by default: an ordinary run installs online into an empty
#: per-container cache. The benchmark harness sets it to the trial's cache (`cache-x-1/npm`) for a
#: Node corpus. Two sources, `_text_setting`'s shape: a string path, an empty value is absent, a
#: non-string in the file raises.
NPM_CACHE_DIR_ENV = "AA_NPM_CACHE_DIR"

#: The directory of a multirepo estate's bare repositories, for an AgentCore arm X:
#: when set, the Developer's implementing brief names it as the clone source (`git clone <src>/<name>.git
#: scratch/<name>`) - on AgentCore a child is its own session, the seed prompt's preamble reaches only
#: the Business role and the harness's clone tool reaches no session. Absent by default;
#: `_text_setting`'s shape.
ESTATE_SOURCE_ENV = "AA_ESTATE_SOURCE"

#: A file listing the estate's repository names, one per line (`<name>` or `<name>.git`), readable by
#: the process the design gate runs in: `AA_ESTATE_SOURCE` may be a path only a
#: container can read, and then the consumers lookup cannot know the run's corpus
#: (`grounding/consumers.run_corpus` prefers this listing). Absent by default; `_text_setting`'s shape.
ESTATE_NAMES_FILE_ENV = "AA_ESTATE_NAMES_FILE"

#: The output ceiling for one detail segment's call. `thinking_read_timeout_floor` derives the
#: call's read timeout from it.
#:
#: **Not configurable, and the asymmetry with `max_tokens` is deliberate.** A role's ceiling is a knob
#: because an operator may run a model with a different limit; a *segment's* is a property of what a
#: segment emits — one batch of items, thinking plus JSON, with nothing bounding the thinking.
#: `Settings.segment_response_tokens` clamps it to the role's own `max_tokens`. See
#: `Settings.segment_model`.
DEFAULT_SEGMENT_MAX_TOKENS = _default("segment_max_tokens")

#: The output ceiling for the **sketch** call - the artifact minus its items: every skeleton plus the
#: whole `blast_radius`, `guidance` and the Overview - which grows with the design and the research,
#: not with `segment_batch`. `max_tokens` bounds thinking plus response text together and nothing
#: bounds the thinking from above, so a sketch's size is thinking-dominated and not predictable from
#: the design. `sketch_response_tokens` clamps it to the role's own `max_tokens`. Not a setting, for
#: `DEFAULT_SEGMENT_MAX_TOKENS`'s reason: a property of what the call emits.
DEFAULT_SKETCH_MAX_TOKENS = _default("sketch_max_tokens")

#: The roles that author their artifact in segments when `segment_authoring` is on: the Architect's
#: design and the Developer's plan (`graph.py` wires both; with the fan-out on it is each child's own
#: story, `nodes/dev_pool.DevPool._authored`). Business is not here — it writes no per-item
#: artifact, so it has nothing to segment.
#:
#: Spelled here rather than read off `nodes/segments.SegmentSpec.role` because that module imports this
#: one and nothing in this file may import upwards; `AUTHORING_ROLES` is the same trade for the same
#: reason. `Settings.largest_response_tokens` is the only reader, and it is where the list stops being
#: the whole answer: a role in this tuple may still make an un-segmented call.
SEGMENTED_ROLES = ("architect_design", "developer")

#: The build container, named two ways because they are two different things: a running
#: container to attach to, or an image to create one from. `sandbox_container` wins when both are
#: set - see the module docstring and `roles/sandbox.py`.
#:
#: Spelled as constants rather than inline literals because each one has to appear in two places -
#: the lookup and the error message an operator reads - and a message naming a variable the code
#: does not read is worse than no message. `AA_SANDBOX_CACHE_MOUNT` is the one that has to say so
#: out loud, because its value can be malformed.
SANDBOX_CONTAINER_ENV = "AA_SANDBOX_CONTAINER"
SANDBOX_IMAGE_ENV = "AA_SANDBOX_IMAGE"
SANDBOX_CACHE_MOUNT_ENV = "AA_SANDBOX_CACHE_MOUNT"

#: Seconds botocore waits for the next byte of a streamed Bedrock response before raising
#: `ReadTimeoutError`.
#:
#: **What this bounds is silence, not length.** Streaming is on, so the timeout applies per read
#: rather than to the whole response: a call that streams for twenty minutes never trips it.
#: Extended thinking is what produces the gap - the model emits little or nothing while it thinks -
#: and the longest silent gap a call can produce scales with the output ceiling it was given
#: (`max_tokens` covers **thinking plus response text**), not with the size of its context. The
#: context makes the call slow to start; the ceiling decides how long it may stay silent. A summary
#: of the thinking (`THINKING_DISPLAY_ENV`) shortens the gaps without bounding them;
#: `thinking_read_timeout_floor` makes the ceiling and the timeout agree for every display.
#:
#: The Architect is the heaviest call in the pipeline: a long system prompt (the guidance section
#: inlines its steering file and a full example design), the whole `requirements.md`, the Lorekeeper
#: tool schemas, and - by the time it writes the design - every Lorekeeper result it read on the way.
#: Its default therefore differs (`DEFAULT_READ_TIMEOUT_BY_ROLE`, below).
#:
#: **Set explicitly because the SDK's own default stops applying the moment anything is passed.**
#: `BedrockModel` uses `read_timeout=120` when it builds its own botocore config, but *merges* a
#: caller-supplied one - so a config passed for any other reason silently reverts the timeout to
#: botocore's 60 s. Passing it here means the value is stated rather than inherited from whichever
#: branch of that merge ran.
#:
#: The default is a fraction of the graph's own budget, so a genuinely hung call still fails inside
#: the run rather than consuming it. Raising the timeout alone makes a hung call cost every role
#: more of the run, and lowering the output ceiling alone brings back `MaxTokensReachedException`.
READ_TIMEOUT_ENV = "AA_READ_TIMEOUT"

#: The roles whose default read timeout is not `DEFAULT_READ_TIMEOUT_S`, and what it is instead:
#: the roles the project file lists a `read_timeout` for. A code default rather than a line in an
#: untracked environment file, so the test suite sees the value.
#:
#: **Where it sits in the ladder** (`resolve_models`): after `AA_READ_TIMEOUT_<ROLE>`, the
#: `[models.<role>]` table and `AA_READ_TIMEOUT`; before `[models] read_timeout` and
#: `DEFAULT_READ_TIMEOUT_S`. So anything an operator says about this role, or about every role in
#: the environment, still wins; a file-wide `[models] read_timeout` sets the roles without an entry
#: here and leaves a listed role at its own value - an operator who wants a listed role at the
#: file's value names the role.
DEFAULT_READ_TIMEOUT_BY_ROLE: dict[str, int] = {
    role: _role_default(role, "read_timeout", listed_only=True)
    for role in ROLE_TIERS
    if _role_default(role, "read_timeout", listed_only=True) is not None
}

#: Whether the model's thinking is visible on the wire, and the environment variable that changes it
#: (`AA_THINKING_DISPLAY`, or `AA_THINKING_DISPLAY_<ROLE>` for one role). `"summarized"` - the default
#: - asks Bedrock to stream a summary of the thinking; `"omitted"` asks for the
#: provider's own default explicitly; `none` (or `off`) sends no `thinking` field at all.
#:
#: With no `thinking` field, or with `"omitted"`, **the socket carries nothing at all while the model
#: thinks**: no `messageStart`, no delta, then the whole reasoning block arrives in a single event
#: (`reasoningContent` text of length 0 plus a signature) and the response text streams after
#: it. With `"summarized"` summary deltas flow throughout the thinking phase.
#:
#: Bedrock accepts `"summarized"` and `"omitted"` and nothing else (any other word is a
#: ValidationException naming the two). A summarized reasoning block replays in the next request
#: with its signature intact, so a role that makes many tool-use calls can carry it. The summary
#: itself is billed as output tokens.
#:
#: `READ_TIMEOUT_ENV` bounds silence, and with thinking summarised the gaps are shorter but not
#: *bounded*: a summary is far shorter than the thinking it summarises.
#: `thinking_read_timeout_floor` reconciles `max_tokens` with `read_timeout` for every display.
THINKING_DISPLAY_ENV = "AA_THINKING_DISPLAY"
DEFAULT_THINKING_DISPLAY = _default("models.thinking_display")

#: What `THINKING_DISPLAY_ENV` accepts: Bedrock's two values, and the words that mean "send no
#: `thinking` field" - the escape hatch for a model or a gateway that rejects the key.
#: They resolve to `""`, which is how `RoleModel.thinking_display`
#: spells absent, the same way `temperature=None` spells it. An *empty* setting is unset rather than
#: off, as everywhere else in this module. Anything else raises rather than falling through to the
#: default, for `_flag`'s reason: a typo that quietly selected the silent shape would bring read
#: timeouts with nothing about the run looking wrong.
THINKING_DISPLAYS = frozenset({"summarized", "omitted"})
_THINKING_DISPLAY_OFF_WORDS = frozenset({"none", "off"})

#: The reasoning budget of a role, and the environment variable that sets it (`AA_EFFORT`, or
#: `AA_EFFORT_<ROLE>` for one role; `effort` under `[models]` / `[models.<role>]` in the file). One of
#: `EFFORT_LEVELS` - `low`, `medium`, `high`, `xhigh`, `max` - or `""`, which sends
#: nothing.
#:
#: **Why a word and not a token budget.** Bedrock accepts `additionalModelRequestFields =
#: {"output_config": {"effort": <level>}}`, alone or beside `thinking: {"type": "adaptive", ...}`; a
#: top-level `effort` key is refused and so is `thinking: {"type": "enabled", "budget_tokens": N}`.
#: So the one reasoning budget the model takes on
#: Bedrock is `output_config.effort`, and `RoleModel.kwargs` nests it under `output_config` next to
#: the `thinking` entry. It does not move `max_tokens` - the ceiling still bounds thinking plus text
#: together - so `thinking_read_timeout_floor` and every timeout are unchanged by it.
#:
#: Anything outside the allowlist raises naming its source, `_thinking_display`'s reason: a typo that
#: quietly fell through to "send nothing" would run the unbudgeted shape with nothing looking wrong.
EFFORT_ENV = "AA_EFFORT"
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT = ""

#: The last rung of the effort ladder per role; a role absent here reads `DEFAULT_EFFORT`.
ROLE_EFFORT_DEFAULTS: dict[str, str] = {role: _role_default(role, "effort") for role in ROLE_TIERS}

#: Whether a model family takes `output_config.effort`, keyed by the canonical family name
#: (`effort_capable` normalises an id to it). A family not listed is assumed to.
EFFORT_CAPABLE: dict[str, bool] = _family_table("effort")

#: `pricing.card_for`'s normalisation, reimplemented here because `pricing` is not imported by config;
#: `global.` is stripped too - capability does not depend on the routing.
_MODEL_GEO_PREFIXES = ("us.", "eu.", "apac.", "us-gov.", "global.")
_MODEL_VERSION_STAMP = re.compile(r"-\d{8}-v\d+(?::\d+)?$")


def model_family(model_id: str) -> str:
    """`us.anthropic.claude-haiku-4-5-20251001-v1:0` -> `claude-haiku-4-5`: lower-cased, the geo
    prefix, the `anthropic.` vendor segment, a trailing `[1m]` tier and a dated version stamp removed.
    """
    name = model_id.strip().lower()
    for prefix in _MODEL_GEO_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    name = name.removeprefix("anthropic.").removesuffix("[1m]")
    return _MODEL_VERSION_STAMP.sub("", name)


def effort_capable(model_id: str) -> bool:
    """Whether `model_id` takes `output_config.effort`: `EFFORT_CAPABLE` of its family, True when the
    family is not listed."""
    return EFFORT_CAPABLE.get(model_family(model_id), True)


def _family_word(model_id: str) -> str:
    """`haiku` - the family word after `claude-`."""
    return model_family(model_id).removeprefix("claude-").split("-", 1)[0]


def _effort_unsupported_note(model_id: str) -> str:
    """`effort_unsupported: haiku`."""
    return f"effort_unsupported: {_family_word(model_id)}"


#: Whether a model family takes `thinking: {"type": "adaptive", ...}`, keyed like `EFFORT_CAPABLE`.
#: A family that refuses it is listed false; a family not listed is assumed to take it.
ADAPTIVE_THINKING_CAPABLE: dict[str, bool] = _family_table("adaptive_thinking")


def adaptive_thinking_capable(model_id: str) -> bool:
    """Whether `model_id` takes adaptive `thinking`: `ADAPTIVE_THINKING_CAPABLE` of its family, True
    when the family is not listed."""
    return ADAPTIVE_THINKING_CAPABLE.get(model_family(model_id), True)


def _thinking_unsupported_note(model_id: str) -> str:
    """`thinking_unsupported: haiku`."""
    return f"thinking_unsupported: {_family_word(model_id)}"


#: The output ceiling a model family accepts for `maxTokens`, keyed like `EFFORT_CAPABLE`; a family not
#: listed is not clamped. A request above a family's ceiling is refused by the provider.
MAX_OUTPUT_TOKENS: dict[str, int] = {
    family: ceiling for family, ceiling in _family_table("max_output_tokens").items() if ceiling
}


def max_output_tokens(model_id: str) -> int | None:
    """The output ceiling of `model_id`'s family, or None when none is listed."""
    return MAX_OUTPUT_TOKENS.get(model_family(model_id))


#: The slowest output rate a call is assumed to sustain, in tokens per second, and the prefill
#: allowance added on top of it. The headroom covers time-to-first-token, which a rate
#: does not: a large prompt has to be read before the first token exists.
MIN_OUTPUT_TOKENS_PER_S = _default("models.min_output_tokens_per_s")
READ_TIMEOUT_PREFILL_HEADROOM_S = _default("models.read_timeout_headroom_s")


def thinking_read_timeout_floor(max_tokens: int) -> int:
    """Seconds a role needs before `read_timeout` can cut its own thinking off mid-call.

    `max_tokens` bounds thinking *plus* response text, so a role may go without sending anything
    for as long as its whole output ceiling takes to generate. The two settings are therefore one
    setting in two halves: a ceiling whose generation time exceeds the timeout names a call that
    cannot finish inside its own timeout.

    Ceiling division rather than `math.ceil` because both operands are integers and this module imports
    no maths.

    Applied as a floor to **every** role, whatever its thinking display - a summary shortens the gaps
    between socket reads without bounding them: `resolve_models` raises a too-small timeout to this
    value rather than refusing it - `MIN_MODEL_RETRY_ATTEMPTS`'s argument, that this function
    resolves configuration and does not end runs.
    """
    return -(-max_tokens // MIN_OUTPUT_TOKENS_PER_S) + READ_TIMEOUT_PREFILL_HEADROOM_S


#: How many times one role's model call may be issued in total, retries included, and the environment
#: variable that changes it (`AA_MODEL_RETRY_ATTEMPTS`, or `AA_MODEL_RETRY_ATTEMPTS_<ROLE>` for one
#: role). **2 means the call is made once and retried once.**
#:
#: A retry is **one model call re-issued with the same input**, never a second developer round or
#: a second opinion. `roles/retry.py` reads no environment itself; the value arrives as a parameter
#: from here.
RETRY_ATTEMPTS_ENV = "AA_MODEL_RETRY_ATTEMPTS"
DEFAULT_MODEL_RETRY_ATTEMPTS = _default("models.retry_attempts")

#: The floor, applied after resolution. `0` or a negative value would mean "do not make the call at
#: all", which is not a retry policy and would fail every run silently at its first model call; a
#: misconfiguration should cost a retry, never the run. Clamped rather than refused because
#: `Settings.from_env` is not the place to end a run — and unlike the sandbox keys, an out-of-range
#: attempt count has an obviously correct nearest meaning.
MIN_MODEL_RETRY_ATTEMPTS = _default("models.min_retry_attempts")

#: The total attempts of one model call that meets a **model-service error** -
#: "service unavailable" (503) or throttling (429), `roles.retry.CLASS_TRANSIENT` - retries included,
#: and the variable that changes it (`AA_MODEL_SERVICE_RETRY_ATTEMPTS`, `..._<ROLE>` for one role,
#: `service_retry_attempts` under `[models]`). Its own budget beside `RETRY_ATTEMPTS_ENV` because the
#: two failures cost differently: a refused request fails in seconds and re-sends nothing that was
#: paid for, a read timeout has already waited out the role's `read_timeout`.
#: Never under the role's `retry_attempts`: a launch that raises the general budget raises
#: this one with it. The waits are `roles.retry.SERVICE_RETRY_*` (not configurable).
SERVICE_RETRY_ATTEMPTS_ENV = "AA_MODEL_SERVICE_RETRY_ATTEMPTS"
DEFAULT_MODEL_SERVICE_RETRY_ATTEMPTS = _default("models.service_retry_attempts")
DEFAULT_READ_TIMEOUT_S = _default("models.read_timeout")

#: Where per-execution artifacts land: the handoff prompts between roles, and the files the
#: Developers wrote. Env- and file-overridable because it is a machine-local path rather than a
#: customer requirement.
#:
#: The project file holds no artifacts directory, so this alias is the empty string and the setting
#: is a must-have: `AA_ARTIFACTS_DIR`, else `artifacts_dir` in the operator's file, else a
#: `ValueError` naming both (`project_config.must_have_refusal`). A hosted run reads the
#: `[agentcore]` scope's root under the shared mount. The alias is read at call time in both places
#: that consume it (the field's `default_factory` and the `from_env` fallback), so a caller - the
#: test suite's `conftest.py` - that sets the name decides.
#:
#: **This constant's own name *is* the environment variable's name**: the variable an operator
#: exports, the key `README.md` documents, and the identifier the code falls back to are one
#: string. The lookup in `from_env` spells `"AA_ARTIFACTS_DIR"` as a **string literal**, so a typo
#: there is not a `NameError` - it is a lookup that always misses and an override that is silently
#: ignored; `test_config.py::test_the_environment_variable_is_named_by_its_literal_string` sets
#: the variable by its literal name and asserts it wins.
#:
#: Nothing creates this directory at import time; `ledger._make_execution_dir` makes it when a run
#: actually needs one - with `exist_ok=False`, so a name it cannot claim becomes a suffixed sibling
#: rather than two runs sharing a directory. It is also **not** required to sit inside
#: `runs/<id>/workspace/`: that jail bounds what a model-driven role may write, while this root is
#: written by the pipeline itself.
AA_ARTIFACTS_DIR = _default("artifacts_dir")

#: One execution's directory name: `<ddmmyyyy>T<hhmm>_<task-id>`, e.g.
#: `17082026T1042_propagate-shared-entity-v2`.
#:
#: **UTC**: a directory name is a *record*, so two machines in different zones must not disagree
#: about which of two runs came first, nor name a directory twice in a DST-repeated hour.
#:
#: The day-first order **does not sort chronologically** - `17082026T1042` sorts before
#: `01092026T0900`.
EXECUTION_DIR_STAMP = "%d%m%YT%H%M"

_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_FALSE_WORDS = frozenset({"0", "false", "no", "off"})


def _flag(value: object, source: str) -> bool | None:
    """Parse a boolean setting from either source, or None when it is unset.

    Accepts a real TOML boolean and the usual words, and **raises** on anything else. A typo such
    as `AA_PROMPT_CACHE=flase` falling through to a default would leave the pipeline quietly
    paying the uncached price, which is the exact failure this setting exists to remove - and an
    unparsed value that impersonates the default is worse than an error, because nothing about
    the run looks wrong. The source is named because there are four of them.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if not value.strip():
            return None
        word = value.strip().lower()
        if word in _TRUE_WORDS:
            return True
        if word in _FALSE_WORDS:
            return False
    # ValueError, not TypeError, for the same reason as `[models]` below: callers of this module
    # catch ValueError, so a lone TypeError from a malformed config file would escape.
    raise ValueError(f"{source} must be a boolean like true or false, got {value!r}")


def _count(value: object, source: str, *, minimum: int, noun: str, floor: str) -> int | None:
    """Parse a whole-number setting from either source, or None when it is unset.

    Accepts a TOML integer and a decimal string, and **raises** on anything else, including a value
    below `minimum` — a count is the one kind of setting here that refuses rather than clamps, because
    every count so far has a value that silently produces nothing (`segment_batch` 0 assembles an
    artifact missing every item; `max_concurrent_developers` 0 starts no child) while every call
    reports success. `noun` names what is counted in the type message; `floor` is the minimum in
    words for the range message, so each caller's error reads as its own setting's.

    `bool` is refused explicitly because `isinstance(True, int)` is True in Python, so `segment_batch =
    true` in a config file would otherwise resolve to a batch of one.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
            f"{source} must be a whole number of {noun}, got {value!r}"
        )
    if isinstance(value, str):
        if not value.strip():
            return None
        try:
            number = int(value.strip())
        except ValueError:
            raise ValueError(f"{source} must be a whole number of {noun}, got {value!r}") from None
    else:
        number = value
    if number < minimum:
        raise ValueError(f"{source} must be at least {floor}, got {number}")
    return number


def _first_flag(sources: tuple[tuple[object, str], ...], default: bool) -> bool:
    """The first set source's `_flag`, else `default`."""
    for raw, source in sources:
        if (parsed := _flag(raw, source)) is not None:
            return parsed
    return default


def _ratio(value: object, source: str) -> float | None:
    """Parse a ratio setting from either source, or None when it is unset.

    Accepts a TOML number and a decimal string, and **raises** on anything else: a `bool`, a
    negative number, and a value that is not finite, which no measured ratio could ever exceed
    or fall below as written.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
            f"{source} must be a number, got {value!r}"
        )
    if isinstance(value, str):
        if not value.strip():
            return None
        try:
            number = float(value.strip())
        except ValueError:
            raise ValueError(f"{source} must be a number, got {value!r}") from None
    else:
        number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{source} must be a finite number of at least 0, got {value!r}")
    return number


def _first_ratio(sources: tuple[tuple[object, str], ...], default: float) -> float:
    """The first set source's `_ratio`, else `default`."""
    for raw, source in sources:
        if (number := _ratio(raw, source)) is not None:
            return number
    return default


def _first_count(
    sources: tuple[tuple[object, str], ...],
    default: int,
    *,
    minimum: int,
    noun: str,
    floor: str,
) -> int:
    """The first set source's `_count`, else `default`: the two-source loop of
    `segment_width` and the research counts, once."""
    for raw, source in sources:
        if (number := _count(raw, source, minimum=minimum, noun=noun, floor=floor)) is not None:
            return number
    return default


def _shape_table(file_config: Mapping[str, Any]) -> Mapping[str, Any]:
    """The config file's `[design.shape]` table, `{}` when absent; a `design` or
    `design.shape` that is not a table is refused naming it."""
    design = file_config.get("design")
    if design is None:
        return {}
    if not isinstance(design, dict):
        raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
            f"design in the config file must be a table, got {design!r}"
        )
    shape = design.get("shape")
    if shape is None:
        return {}
    if not isinstance(shape, dict):
        raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
            f"design.shape in the config file must be a table, got {shape!r}"
        )
    return shape


def _batch_size(value: object, source: str) -> int | None:
    """Parse a batch size from either source, or None when it is unset.

    `_count` at a minimum of 1 — see `SEGMENT_BATCH_ENV` for why 0 raises: a batch of zero items
    assembles an artifact missing every item while every call it makes reports success, so the mistake
    is invisible in the output it produces.
    """
    return _count(value, source, minimum=1, noun="items", floor="1 item per call")


def _thinking_display(value: object, source: str) -> str | None:
    """Parse a thinking-display setting from either source, or None when it is unset.

    `""` is a value here rather than an absence - it means "send no `thinking` field" - so the off
    words spell it and an empty string still means unset, the reading `_flag` and every `or` chain in
    `resolve_models` already give an empty environment variable. Raises on anything else for `_flag`'s
    reason, sharpened by what this setting does: `AA_THINKING_DISPLAY=summarised` falling through to
    the default would be harmless, but `=ommitted` falling through to *its* own default would not, and
    the two typos are indistinguishable from here.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
            f"{source} must be a string, got {value!r}"
        )
    word = value.strip().lower()
    if not word:
        return None
    if word in _THINKING_DISPLAY_OFF_WORDS:
        return ""
    if word in THINKING_DISPLAYS:
        return word
    accepted = ", ".join(sorted(THINKING_DISPLAYS | _THINKING_DISPLAY_OFF_WORDS))
    raise ValueError(f"{source} must be one of {accepted}, got {value!r}")


def _effort(value: object, source: str) -> str | None:
    """Parse a reasoning-effort setting from either source, or None when it is unset.

    `_thinking_display`'s shape without its off words: an empty string is unset (the reading every
    `or` chain gives an empty environment variable), case and surrounding space do not matter, and
    any word outside `EFFORT_LEVELS` raises naming its source rather than falling through to the
    default. Unset *is* off here - `""` sends no `output_config` - so no second spelling is needed.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
            f"{source} must be a string, got {value!r}"
        )
    word = value.strip().lower()
    if not word:
        return None
    if word in EFFORT_LEVELS:
        return word
    accepted = ", ".join(EFFORT_LEVELS)
    raise ValueError(f"{source} must be one of {accepted}, got {value!r}")


def _agent_backend(value: object, source: str) -> str | None:
    """Parse the backend word from either source, or None when it is unset.

    `_thinking_display`'s shape: an empty string is unset (the reading every `or` chain gives an empty
    environment variable), case and surrounding space do not matter, and any other word raises naming
    its source - `AA_AGENT_BACKEND=agentcor` must not run on docker and report nothing about it.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
            f"{source} must be a string, got {value!r}"
        )
    word = value.strip().lower()
    if not word:
        return None
    if word in AGENT_BACKENDS:
        return word
    raise ValueError(f"{source} must be one of {', '.join(AGENT_BACKENDS)}, got {value!r}")


def _toolchain(value: object, source: str) -> ToolchainName | None:
    """Parse the toolchain word from either source, or None when it is unset.

    `_agent_backend`'s shape: an empty string is unset (the reading every `or` chain gives an empty
    environment variable), case and surrounding space do not matter, and any other word raises naming
    its source - `AA_TOOLCHAIN=nodejs` must not build with Maven and report nothing about it.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
            f"{source} must be a string, got {value!r}"
        )
    word = value.strip().lower()
    if not word:
        return None
    for name in TOOLCHAIN_NAMES:
        if word == name:
            return name
    raise ValueError(f"{source} must be one of {', '.join(TOOLCHAIN_NAMES)}, got {value!r}")


#: How much every agent emits over OpenTelemetry: `AA_OBSERVABILITY_DETAIL`, then the top-level key
#: `observability_detail` of the
#: config file, parsed strictly by `parse_observability_detail`. `off` installs no sink and opens no
#: span whatever the environment says; `summary` emits one span per launch and one
#: record per `trace.jsonl` event; `detailed` - **the default** - adds
#: the per-call spans, the readable record messages and the agent arms' stream records. The words
#: and the parser live here, beside every other setting word, because `activity` imports this module
#: and `observability` imports `activity`; `autonomous_agent.observability` re-exports them.
OBSERVABILITY_DETAIL_ENV = "AA_OBSERVABILITY_DETAIL"
OBSERVABILITY_DETAILS: tuple[str, ...] = ("off", "summary", "detailed")
DEFAULT_OBSERVABILITY_DETAIL = _default("observability_detail")


def parse_observability_detail(value: object, source: str) -> str | None:
    """The detail word from either source, or `None` when it is unset (`_agent_backend`'s shape).

    An empty string is unset (the reading every `or` chain gives an empty environment variable), case
    and surrounding space do not matter, and any other word raises naming its source -
    `AA_OBSERVABILITY_DETAIL=verbose` must not run silent and report nothing about it.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
            f"{source} must be a string, got {value!r}"
        )
    word = value.strip().lower()
    if not word:
        return None
    if word in OBSERVABILITY_DETAILS:
        return word
    raise ValueError(f"{source} must be one of {', '.join(OBSERVABILITY_DETAILS)}, got {value!r}")


def _role_images(
    env: Mapping[str, str],
    file_config: Mapping[str, Any],
    defaults: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The image per role: `AA_ROLE_IMAGE_<ROLE>`, then the config file's
    `[role_images]` table, then `DEFAULT_ROLE_IMAGES`; an empty value in either counts as unset.

    Every role of `ROLE_TIERS` gets an entry, so `Settings.role_image` never falls through to a default
    at the point of use - the resolution happens here, once, where the other two-source settings do.
    A `[role_images]` value that is not a table, or an entry that is not a string, is a `ValueError`
    for `_flag`'s reason: a config file that impersonates the default is worse than an error.
    """
    table = file_config.get("role_images")
    if table is None:
        table = {}
    if not isinstance(table, Mapping):
        raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
            f"[role_images] in the config file must be a table of role = image, got {table!r}"
        )
    out: dict[str, str] = {}
    for role, default in (DEFAULT_ROLE_IMAGES if defaults is None else defaults).items():
        from_env = env.get(ROLE_IMAGE_ENV_PREFIX + role.upper()) or ""
        from_file = table.get(role)
        if from_file is not None and not isinstance(from_file, str):
            raise ValueError(
                f"role_images.{role} in the config file must be an image name, got {from_file!r}"
            )
        out[role] = from_env.strip() or (from_file or "").strip() or default
    return out


def _text_setting(
    env: Mapping[str, str], file_config: Mapping[str, Any], env_key: str, file_key: str
) -> str | None:
    """One optional string setting: environment first, then the config file, then absent.

    The same two-source, highest-wins shape as everything else here. `ValueError`, not
    `TypeError`: a TOML array or table here is a malformed *file*, not a bad argument, and callers
    of this module catch ValueError - a lone TypeError would escape to a traceback.

    An empty string reads as absent, so `AA_SANDBOX_IMAGE=` in a shell profile unsets it rather
    than configuring an image named "".
    """
    value = env.get(env_key) or file_config.get(file_key)
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004
            f"{file_key} in the config file must be a string, got {type(value).__name__}"
        )
    return value


def _file_text(file_config: Mapping[str, Any], key: str) -> str | None:
    """A string key of the config file, `None` when absent or empty; another type is a `ValueError`."""
    value = file_config.get(key)
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
            f"{key} in the config file must be a string, got {type(value).__name__}"
        )
    return value


def _cache_mount(value: str | None) -> str | None:
    """Validate an opt-in `HOST_PATH:CONTAINER_PATH` dependency-cache mount, or None.

    Refused rather than defaulted for the reason `_flag` refuses `flase`: this is the one sandbox
    setting whose value can be *shaped* wrong, and a container runtime handed a relative or
    one-sided `-v` argument either fails the whole `run` or creates an anonymous volume - so a
    malformed value produces either a dead run or a mount that silently is not the cache. Checked
    here, at configuration time, rather than in `roles/sandbox.py`, so the error arrives before a
    model has been paid for.

    Split with `rpartition` rather than `split`, because a Windows-style or otherwise
    colon-bearing host path is the caller's business; only the last colon separates the two sides.
    """
    if value is None:
        return None
    host, _, container = value.rpartition(":")
    if not (host and container and Path(host).is_absolute() and Path(container).is_absolute()):
        raise ValueError(
            f"{SANDBOX_CACHE_MOUNT_ENV} (or sandbox_cache_mount in {CONFIG_FILENAME}) must be "
            f"HOST_PATH:CONTAINER_PATH with both paths absolute, e.g. "
            f"/home/you/.m2:/root/.m2 - got {value!r}"
        )
    return value


def _temperature(raw: str | None) -> float | None:
    """Parse a temperature string. An empty value means omit the parameter, not zero.

    Newer models reject `temperature` as deprecated and fail the call rather than
    ignoring it, so "send nothing" has to be expressible. Zero is a real
    temperature and stays distinguishable from absent.
    """
    if raw is None or not raw.strip():
        return None
    return float(raw)


@dataclass(frozen=True)
class RoleModel:
    """What one role invokes, and how."""

    id: str
    #: None means send no `temperature` at all, and is the default: every
    #: current-generation Claude model rejects the parameter rather than ignoring it.
    temperature: float | None = None
    #: Output ceiling per call. Set explicitly, and generously, because it bounds
    #: **thinking plus response text together** on a model that thinks by default.
    max_tokens: int = DEFAULT_MAX_TOKENS
    #: Whether to mark cacheable prefixes on this role's Bedrock requests. True sends
    #: `cache_config` and `cache_tools`; False sends **neither key**, which is the same
    #: "absent has to be expressible" discipline `temperature` follows above - off means
    #: a request with no cache field, not a null setting the provider still reads.
    prompt_cache: bool = DEFAULT_PROMPT_CACHE
    #: Seconds botocore will wait for the next byte of the response stream. See
    #: `READ_TIMEOUT_ENV` for why this is set explicitly and why the SDK's own default does not
    #: apply once anything is passed, and `DEFAULT_READ_TIMEOUT_BY_ROLE` for the roles whose
    #: default is not this field's. `resolve_models` always passes it explicitly.
    read_timeout: int = DEFAULT_READ_TIMEOUT_S
    #: Whether this role's thinking is visible on the wire: `"summarized"`, `"omitted"`, or `""` for
    #: "send no `thinking` field at all" - absent has to be expressible here for `prompt_cache`'s
    #: reason above. See `THINKING_DISPLAY_ENV` for what each display puts on the wire
    #: and `thinking_read_timeout_floor` for the timeout every display has to cover.
    thinking_display: str = DEFAULT_THINKING_DISPLAY
    #: The role's reasoning budget: one of `EFFORT_LEVELS`, or `""` for "send no `output_config`" -
    #: the default. See `EFFORT_ENV` for why `output_config.effort` is the one budget the model
    #: takes on Bedrock.
    effort: str = DEFAULT_EFFORT
    #: Why a global or default effort was dropped for this role's model - `effort_unsupported: haiku` -
    #: or `""`. Carried on the `role/settings` event.
    effort_note: str = ""
    #: Why a global or default thinking display was dropped for this role's model -
    #: `thinking_unsupported: haiku` - or `""`. Carried on the `role/settings` event.
    thinking_note: str = ""
    #: Why `max_tokens` was lowered to the model's output ceiling - `clamped: haiku output ceiling 64000` -
    #: or `""` (`MAX_OUTPUT_TOKENS`). Carried on the `role/settings` event.
    max_tokens_note: str = ""
    #: Total model attempts for this role, retries included. See `RETRY_ATTEMPTS_ENV`. **Not** part
    #: of `kwargs` below: it configures this pipeline's retry hook, not the `BedrockModel`.
    retry_attempts: int = DEFAULT_MODEL_RETRY_ATTEMPTS
    #: Total attempts of a call that meets a model-service error (503, throttling), never
    #: under `retry_attempts`. See `SERVICE_RETRY_ATTEMPTS_ENV`.
    service_retry_attempts: int = DEFAULT_MODEL_SERVICE_RETRY_ATTEMPTS
    #: Why no model resolved, if none did. Carried rather than raised at resolution
    #: time so the guidance survives to the point of use.
    unset_reason: str = ""

    def kwargs(self, region: str) -> dict[str, Any]:
        """Arguments for a `BedrockModel`, omitting temperature and caching when absent.

        Raises when no model resolved. The check lives here rather than in
        `Settings.from_env` so that holding configuration does not require a model:
        most of this package's callers want `runs_dir` or `mode` and never invoke
        anything, and making them supply a model id to read a path would be
        coupling for its own sake. This is still the first point at which the
        absence matters.
        """
        if not self.id:
            raise ValueError(self.unset_reason or "no model configured for this role")
        out: dict[str, Any] = {
            "model_id": self.id,
            "region_name": region,
            "max_tokens": self.max_tokens,
            # Only `read_timeout` is set. `connect_timeout` and `retries` are left to botocore:
            # this pipeline owns model-call retries itself
            # (`roles.retry.build_model_retry`, with backoff) where they can be traced
            # and attributed to a role. Adding a second, invisible retry layer underneath would
            # make one logged attempt mean an unknown number of paid calls.
            "boto_client_config": BotocoreConfig(read_timeout=self.read_timeout),
        }
        if self.temperature is not None:
            out["temperature"] = self.temperature
        # `additional_request_fields` carries two optional entries and is built only when at least one
        # is set, so a role with both unset sends no such key at all.
        fields: dict[str, Any] = {}
        if self.thinking_display and adaptive_thinking_capable(self.id):
            # Never on a model that refuses adaptive thinking, whatever the field.
            # `type: "adaptive"` is the shape the models this pipeline runs on take - they
            # reject `budget_tokens` - and it is what they already do when the field is
            # absent, so this adds the `display` and changes nothing else about how they think.
            fields["thinking"] = {"type": "adaptive", "display": self.thinking_display}
        if self.effort and effort_capable(self.id):
            # Never on a model that takes no effort, whatever the field holds.
            # Nested under `output_config`, beside `thinking`: the one place Bedrock takes a reasoning
            # budget (a top-level `effort` is refused - see `EFFORT_ENV`).
            fields["output_config"] = {"effort": self.effort}
        if fields:
            out["additional_request_fields"] = fields
        if self.prompt_cache:
            # Two cache points, at the two boundaries that are actually stable across the several
            # calls one role makes. Nothing else here is stable: the per-call payload is the
            # upstream artifact, which differs every time by construction.
            #
            # `cache_tools` puts a point at the end of `toolConfig.tools`. Bedrock reads points in
            # the order toolConfig, system, messages, so this is the outermost prefix - and the
            # only one a *freshly built* Agent can hit, because its system prompt and first user
            # message are new. That is the fan-out case: concurrent Developers are
            # new Agents sharing one tool set (the implementer Lorekeeper subset plus the write
            # tool). The Lorekeeper MCP specs are large enough that this prefix clears Bedrock's
            # minimum cacheable size on its own (see below).
            #
            # `cache_config(strategy="auto")` hands placement in the messages to the SDK, which
            # keeps exactly one point on the last user message and strips stale ones, so the
            # cached prefix is toolConfig + system + the whole conversation so far. This is what
            # pays inside a role's own loop: every role makes several grounding calls before
            # emitting its artifact, and each of those turns re-sends the full history and the
            # static system prompt. `strategy="auto"` degrades to a log line rather than an error
            # on a model that does not support caching, so configuring a non-Claude Bedrock model
            # id stays a working configuration.
            #
            # **No third point on the system prompt.** The non-deprecated way to place one is a
            # `SystemContentBlock` with `cachePoint`: a system boundary adds a few hundred tokens
            # to a prefix the tools
            # boundary already opens - against a hard budget of four cache points per request,
            # shared across toolConfig, system and messages. `cache_prompt` is not used at all:
            # it is deprecated and `format_request` emits a `UserWarning` telling callers to place
            # a `cachePoint` block instead.
            #
            # **No TTL on either**, i.e. Bedrock's default 5 minutes, and that is a correctness
            # choice before it is an economic one. Bedrock rejects a longer TTL that *follows* a
            # shorter one in the toolConfig -> system -> messages order - recorded in
            # `BedrockModel._honor_placed_cache_point` as verified against the API - so with two
            # independently settable TTLs one ordering yields a rejected request rather than
            # weaker caching. Leaving both implicit makes them equal by construction, which
            # satisfies the non-increasing rule without any caller having to know it. Five minutes
            # is also the right window on the merits: a whole run is minutes end to end, the
            # Developer fan-out is concurrent, and a 1h entry is billed at a higher write
            # multiplier that a run this short would never earn back.
            #
            # Two ways this can under-deliver silently:
            #
            # - Bedrock declines to cache a prefix below its per-model minimum (1,024 tokens for
            #   the Claude Sonnet/Opus class, 2,048 for the Haiku class) and simply reports no
            #   cache write. The tool prefixes above clear it; a role narrowed to one or two
            #   tools could stop engaging with no
            #   error, and the token counters in the trace log are the only place it would show.
            # - `strategy="auto"` asks `BedrockModel._cache_strategy`, which decides by looking
            #   for "claude" or "anthropic" *in the model id*. A Claude model reached through an
            #   application inference profile ARN or a local alias gets no message cache point,
            #   only a warning log - `cache_tools` still applies, because it needs no detection.
            #   `strategy="anthropic"` would skip that check, and is deliberately not used: it
            #   would send a cachePoint to a provider that may reject it, and
            #   changing a setting must not be
            #   able to turn a working call into a failed one.
            out["cache_config"] = CacheConfig(strategy="auto")
            out["cache_tools"] = "default"
        return out


#: The run mode, the runs directory, the graph budget and the region. Their defaults are the project
#: file's, like every other; the file keys are `mode`, `runs_dir`, `execution_timeout` (and
#: `execution_ceiling`, 0 = the budget itself) and `aws_region`.
DEFAULT_MODE: Mode = _default("mode")
DEFAULT_RUNS_DIR = _default("runs_dir")
DEFAULT_EXECUTION_TIMEOUT_S = _default("execution_timeout")
#: The project file holds no region (a must-have: `AWS_REGION` or the
#: operator's `aws_region`), so this alias is the empty string; read at call time.
DEFAULT_AWS_REGION = _default("aws_region")
MODES: tuple[str, ...] = ("autonomous", "interactive")

#: The two widths are plain scoped settings: the `Settings` fields carry
#: the value resolved for the run's environment - `max_concurrent_developers = 0` (unbounded) and
#: a researcher width of its own under `[agentcore]` of the project file - and
#: an operator's own scope key or the environment variable applies on either backend.
UNBOUNDED_WIDTH = 0


def config_environment(env: Mapping[str, str], file_config: Mapping[str, Any]) -> str:
    """The scope of the project file a run reads - `local` or `agentcore`: the backend named by
    `AA_AGENT_BACKEND`, else the operator file's global `agent_backend`, else the project file's."""
    backend = DEFAULT_AGENT_BACKEND
    for raw, source in (
        (env.get(AGENT_BACKEND_ENV), AGENT_BACKEND_ENV),
        (file_config.get("agent_backend"), "agent_backend in the config file"),
    ):
        if (named := _agent_backend(raw, source)) is not None:
            backend = named
            break
    return project_config.environment_for(backend)


def _without(document: dict[str, Any], path: tuple[str, ...]) -> None:
    node: Any = document
    for part in path[:-1]:
        node = node.get(part) if isinstance(node, dict) else None
        if not isinstance(node, dict):
            return
    node.pop(path[-1], None)


def operator_layer(file_config: Mapping[str, Any], environment: str) -> dict[str, Any]:
    """The operator's file as one environment reads it: its global keys with
    its own `[<environment>]` table laid over them, both scope tables removed.

    A global key the **project file** scopes for this environment is dropped first, so the project's
    scope value stands (resolution happens on the merged document)
    - the operator overrides it by writing the key in their own scope table. The result is what the
    "file" rung of every ladder below reads; the project file itself is the "default" rung
    (`scoped_default`).
    """
    base = {
        key: project_config.deep_merge({}, value) if isinstance(value, Mapping) else value
        for key, value in file_config.items()
        if key not in project_config.SCOPE_TABLES
    }
    project_scope = project_config.load_defaults().get(environment) or {}
    for path in project_config.leaf_paths(project_scope):
        _without(base, path)
    own = file_config.get(environment)
    if own is None:
        return base
    if not isinstance(own, Mapping):
        raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
            f"[{environment}] in the config file must be a table"
        )
    return project_config.deep_merge(base, own)


def scoped_default(path: str, constant: Any, environment: str | None) -> Any:
    """The default rung of a ladder in one environment: `constant` (the global alias, so a caller who
    replaces the name still decides) unless the project file's scope table names another value."""
    if environment is None:
        return constant
    try:
        scoped = _default(path, environment)
        if scoped == _default(path):
            return constant
    except KeyError:
        return constant
    return scoped


def config_path(env: Mapping[str, str]) -> Path:
    return project_config.operator_path(env)


def load_config_file(env: Mapping[str, str]) -> dict[str, Any]:
    """Parse the TOML config, or return an empty mapping when there is none.

    A missing file is the normal case and not an error; a malformed one is, because
    silently ignoring it would run the pipeline on models nobody chose.
    """
    path = config_path(env)
    if not path.exists():
        return {}
    if path.suffix == project_config.JSON_SUFFIX:
        # The operator's overlay as it travels into a container or a session
        # (`input/operator.json`, named by `AA_CONFIG` there) - the loader's own reading of it.
        return project_config.load_operator(env)
    try:
        # `"rb"` and **no `encoding=`**, both required rather than chosen. `tomllib.load` takes a
        # binary file object (TOML is UTF-8 by specification, so it decodes internally and rejects a
        # text stream with a `TypeError`), and `open(..., "rb", encoding="utf-8")` is a `ValueError`
        # before the file is even touched. So this is the one `open()` in the package that must *not*
        # state an encoding.
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path} is not valid TOML: {exc}") from exc


def resolve_models(
    env: Mapping[str, str],
    file_config: Mapping[str, Any],
    *,
    environment: str | None = None,
) -> dict[str, RoleModel]:
    """One `RoleModel` per role in `ROLE_TIERS`, by the precedence in the module docstring.

    `environment` is the scope of the project file whose `[models]` keys are the
    default rung: a key the project file writes under `[<environment>.models…]` replaces the global
    alias there. `None` - a direct caller - reads the aliases alone.
    """
    scoped_models: Mapping[str, Any] = _default("models", environment) if environment else {}
    global_models: Mapping[str, Any] = _default("models") if environment else {}

    def code_default(
        role: str,
        key: str,
        constant: Any,
        *,
        global_key: str | None = None,
        listed_only: bool = False,
    ) -> Any:
        """`constant`, unless the environment's scope names another default for this role's key."""
        if environment is None:
            return constant
        scoped = _role_default_in(scoped_models, role, key, global_key, listed_only)
        if scoped == _role_default_in(global_models, role, key, global_key, listed_only):
            return constant
        return scoped

    models = file_config.get("models") or {}
    if not isinstance(models, dict):
        # ValueError, not TypeError: nobody passed a wrong type to this function - a
        # config file holds the wrong shape. Every other configuration failure here
        # raises ValueError, and callers catch that; a lone TypeError would escape.
        raise ValueError("[models] in the config file must be a table")  # noqa: TRY004

    file_default_id = models.get("default")
    file_default_temp = models.get("temperature", _UNSET)
    session_model = env.get(SESSION_MODEL_ENV, "")

    resolved: dict[str, RoleModel] = {}
    for role, tier in ROLE_TIERS.items():
        per_role = models.get(role) or {}
        if not isinstance(per_role, dict):
            raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
                f"[models.{role}] in the config file must be a table"
            )

        model_id = (
            env.get(f"AA_MODEL_{role.upper()}")
            or per_role.get("id")
            or env.get(f"AA_{tier.upper()}_MODEL")
            or file_default_id
            or code_default(role, "id", ROLE_MODEL_DEFAULTS.get(role), global_key="default")
            or session_model
        )
        unset_reason = (
            ""
            if model_id
            else (
                f"no model for role {role!r}. Set AA_MODEL_{role.upper()}, or "
                f"[models.{role}] id in {CONFIG_FILENAME}, or a [models] default, or "
                f"AA_{tier.upper()}_MODEL, or {SESSION_MODEL_ENV} to use the session's model"
            )
        )

        # Temperature: per-role env, per-role file, global env, file default, then absent.
        # `_UNSET` distinguishes "not configured" from "configured as absent", which
        # matters because absent is a real choice for models that reject the parameter.
        #
        # **Absent is the default.** Current-generation models fail a call that carries
        # `temperature` with `ValidationException:
        # 'temperature' is deprecated for this model`. Sending nothing is valid on every model, and a
        # model that wants a temperature can still be given one.
        raw_env = env.get(f"AA_TEMPERATURE_{role.upper()}")
        if raw_env is not None:
            temperature = _temperature(raw_env)
        elif "temperature" in per_role:
            temperature = per_role["temperature"]
        elif env.get("AA_TEMPERATURE") is not None:
            temperature = _temperature(env.get("AA_TEMPERATURE"))
        elif file_default_temp is not _UNSET:
            temperature = file_default_temp  # type: ignore[assignment]
        else:
            # `temperature = ""` in the project file means none is sent.
            scoped_temperature = code_default(role, "temperature", "")
            temperature = None if scoped_temperature == "" else float(scoped_temperature)

        # Same precedence as the rest, with no "absent" case: the parameter is required and
        # a default that is too small fails the call rather than degrading it.
        max_tokens = int(
            env.get(f"AA_MAX_TOKENS_{role.upper()}")
            or per_role.get("max_tokens")
            or env.get("AA_MAX_TOKENS")
            or models.get("max_tokens")
            or code_default(role, "max_tokens", DEFAULT_MAX_TOKENS_BY_ROLE.get(role))
            or DEFAULT_MAX_TOKENS
        )
        # Whatever rung set it, never above the model's own output ceiling - Bedrock
        # refuses the call rather than clamping it (`MAX_OUTPUT_TOKENS`). Before the `read_timeout` floor,
        # which is derived from the clamped figure.
        max_tokens_note = ""
        ceiling = max_output_tokens(str(model_id or ""))
        if ceiling is not None and max_tokens > ceiling:
            max_tokens = ceiling
            max_tokens_note = f"clamped: {_family_word(str(model_id))} output ceiling {ceiling}"

        # Prompt caching: same highest-wins precedence as everything above, with "on" as the
        # default rather than an absent case - the argument is either sent or not sent, so there
        # is no third state to express. Ordered rather than chained so the precedence in the
        # module docstring is one readable list, and so each source can be named in its own error.
        prompt_cache = code_default(role, "cache", DEFAULT_PROMPT_CACHE)
        role_cache_env = f"{PROMPT_CACHE_ENV}_{role.upper()}"
        for raw, source in (
            (env.get(role_cache_env), role_cache_env),
            (per_role.get("cache"), f"[models.{role}] cache"),
            (env.get(PROMPT_CACHE_ENV), PROMPT_CACHE_ENV),
            (models.get("cache"), "[models] cache"),
        ):
            if (parsed := _flag(raw, source)) is not None:
                prompt_cache = parsed
                break

        # Thinking display: the same ordered five-level ladder as prompt caching, and the same
        # reason for the shape - each source is named in its own error.
        # On a model that refuses adaptive thinking (`adaptive_thinking_capable`)
        # a per-role display raises and a global or default one is dropped to `""`, noted.
        thinking_display = code_default(role, "thinking_display", DEFAULT_THINKING_DISPLAY)
        thinking_source = ""
        role_thinking_env = f"{THINKING_DISPLAY_ENV}_{role.upper()}"
        role_thinking_file = f"[models.{role}] thinking_display"
        for raw, source in (
            (env.get(role_thinking_env), role_thinking_env),
            (per_role.get("thinking_display"), role_thinking_file),
            (env.get(THINKING_DISPLAY_ENV), THINKING_DISPLAY_ENV),
            (models.get("thinking_display"), "[models] thinking_display"),
        ):
            if (display := _thinking_display(raw, source)) is not None:
                thinking_display, thinking_source = display, source
                break
        thinking_note = ""
        if thinking_display and model_id and not adaptive_thinking_capable(str(model_id)):
            if thinking_source in (role_thinking_env, role_thinking_file):
                raise ValueError(
                    f"{thinking_source} = {thinking_display!r}, but the model of role {role!r} "
                    f"({model_family(str(model_id))}) does not take adaptive thinking; "
                    "unset it, set it to none, or choose a model that thinks"
                )
            thinking_display, thinking_note = "", _thinking_unsupported_note(str(model_id))

        # Reasoning effort: the same ordered ladder as the thinking display, for the same reasons.
        # Unset is `""` - send no `output_config`.
        # The last rung is `ROLE_EFFORT_DEFAULTS`, and a model that takes no
        # effort (`effort_capable`) refuses a per-role source and drops a global or default one, noted.
        effort = code_default(role, "effort", ROLE_EFFORT_DEFAULTS.get(role, DEFAULT_EFFORT))
        effort_source = ""
        role_effort_env = f"{EFFORT_ENV}_{role.upper()}"
        role_effort_file = f"[models.{role}] effort"
        for raw, source in (
            (env.get(role_effort_env), role_effort_env),
            (per_role.get("effort"), role_effort_file),
            (env.get(EFFORT_ENV), EFFORT_ENV),
            (models.get("effort"), "[models] effort"),
        ):
            if (level := _effort(raw, source)) is not None:
                effort, effort_source = level, source
                break
        effort_note = ""
        if effort and model_id and not effort_capable(str(model_id)):
            if effort_source in (role_effort_env, role_effort_file):
                raise ValueError(
                    f"{effort_source} = {effort!r}, but the model of role {role!r} "
                    f"({model_family(str(model_id))}) does not take output_config.effort; "
                    "unset it or choose an effort-capable model"
                )
            effort, effort_note = DEFAULT_EFFORT, _effort_unsupported_note(str(model_id))

        # Same precedence and the same no-absent-case as `max_tokens` - the parameter is always
        # sent, so there is no third state to express - plus one level `max_tokens` does not have:
        # a per-role code default between the environment and the file-wide `[models] read_timeout`.
        # See `READ_TIMEOUT_ENV` for why the value is set rather than left to the SDK
        # and `DEFAULT_READ_TIMEOUT_BY_ROLE` for the per-role default.
        read_timeout = int(
            env.get(f"{READ_TIMEOUT_ENV}_{role.upper()}")
            or per_role.get("read_timeout")
            or env.get(READ_TIMEOUT_ENV)
            or code_default(
                role, "read_timeout", DEFAULT_READ_TIMEOUT_BY_ROLE.get(role), listed_only=True
            )
            or models.get("read_timeout")
            or code_default("", "read_timeout", DEFAULT_READ_TIMEOUT_S)
        )
        # `read_timeout` is a cap on thinking rather than on silence between chunks, so the
        # configured value has to cover the whole output ceiling or the call cannot finish inside its
        # own timeout. Raised, not refused, for every thinking display - summarising shortens the
        # gaps without bounding them; see `thinking_read_timeout_floor`.
        read_timeout = max(read_timeout, thinking_read_timeout_floor(max_tokens))

        # Same five-level precedence as `max_tokens` (and as `read_timeout` less its per-role code
        # default), then clamped to the floor —
        # see `RETRY_ATTEMPTS_ENV` and `MIN_MODEL_RETRY_ATTEMPTS` for why
        # an out-of-range value is corrected rather than refused. A non-numeric value falls back to the
        # default for the same reason: this function resolves configuration and does not end runs.
        try:
            retry_attempts = int(
                env.get(f"{RETRY_ATTEMPTS_ENV}_{role.upper()}")
                or per_role.get("retry_attempts")
                or env.get(RETRY_ATTEMPTS_ENV)
                or models.get("retry_attempts")
                or code_default(role, "retry_attempts", DEFAULT_MODEL_RETRY_ATTEMPTS)
            )
        except TypeError, ValueError:
            retry_attempts = DEFAULT_MODEL_RETRY_ATTEMPTS
        retry_attempts = max(retry_attempts, MIN_MODEL_RETRY_ATTEMPTS)
        # The model-service budget, same precedence, never under the general one.
        try:
            service_retry_attempts = int(
                env.get(f"{SERVICE_RETRY_ATTEMPTS_ENV}_{role.upper()}")
                or per_role.get("service_retry_attempts")
                or env.get(SERVICE_RETRY_ATTEMPTS_ENV)
                or models.get("service_retry_attempts")
                or code_default(
                    role, "service_retry_attempts", DEFAULT_MODEL_SERVICE_RETRY_ATTEMPTS
                )
            )
        except TypeError, ValueError:
            service_retry_attempts = DEFAULT_MODEL_SERVICE_RETRY_ATTEMPTS
        service_retry_attempts = max(service_retry_attempts, retry_attempts)

        resolved[role] = RoleModel(
            id=str(model_id or ""),
            temperature=temperature,
            max_tokens=max_tokens,
            max_tokens_note=max_tokens_note,
            prompt_cache=prompt_cache,
            read_timeout=read_timeout,
            thinking_display=thinking_display,
            thinking_note=thinking_note,
            effort=effort,
            effort_note=effort_note,
            retry_attempts=retry_attempts,
            service_retry_attempts=service_retry_attempts,
            unset_reason=unset_reason,
        )
    return resolved


@dataclass(frozen=True)
class ShapeThresholds:
    """The five design-shape thresholds as one value: `Settings.shape_thresholds`
    builds it, `shape.py` reads it. See `SHAPE_MAX_DEPTH_ENV`."""

    max_depth: int = DEFAULT_SHAPE_MAX_DEPTH
    max_p0: int = DEFAULT_SHAPE_MAX_P0
    p0_max_files: int = DEFAULT_SHAPE_P0_MAX_FILES
    p0_max_tasks: int = DEFAULT_SHAPE_P0_MAX_TASKS
    max_tasks: int = DEFAULT_SHAPE_MAX_TASKS


@dataclass(frozen=True)
class Settings:
    lorekeeper_python: Path
    runs_dir: Path = field(default_factory=lambda: Path(DEFAULT_RUNS_DIR))
    artifacts_dir: Path = field(default_factory=lambda: Path(AA_ARTIFACTS_DIR))
    lorekeeper_module: str = "lorekeeper.cli"
    #: Whether the Developer writes the code for the plan it produced. See `IMPLEMENT_CODE_ENV`.
    implement_code: bool = DEFAULT_IMPLEMENT_CODE
    #: Whether the `developer` node is one Agent per user story instead of one for the whole design.
    #: See `FAN_OUT_DEVELOPERS_ENV`. The concurrency cap is
    #: `max_concurrent_developers` below, not this.
    fan_out_developers: bool = DEFAULT_FAN_OUT_DEVELOPERS
    #: How many Developer children run at once on a fan-out run. See `MAX_CONCURRENT_DEVELOPERS_ENV`;
    #: 0 is refused, not clamped.
    max_concurrent_developers: int = DEFAULT_MAX_CONCURRENT_DEVELOPERS
    #: How many more times a failed Developer child is re-run before its story is `error`. See
    #: `DEVELOPER_RETRIES_ENV`; 0 is legal, a negative is refused.
    developer_retries: int = DEFAULT_DEVELOPER_RETRIES
    #: Whether the Solutions-Architect distributes its blast-radius research to researcher agents
    #: through a `dispatch_research` tool. See `DISTRIBUTED_RESEARCH_ENV`.
    #: The concurrency cap is `max_concurrent_researchers` below, not this.
    distributed_research: bool = DEFAULT_DISTRIBUTED_RESEARCH
    #: How many researcher agents one Architect runs at once. See `MAX_CONCURRENT_RESEARCHERS_ENV`;
    #: 0 is refused, not clamped.
    max_concurrent_researchers: int = DEFAULT_MAX_CONCURRENT_RESEARCHERS
    #: How many more times a failed research job is re-run before it is `failed` and the dispatch
    #: stops. See `RESEARCH_RETRIES_ENV`; 0 is legal, a negative is refused.
    research_retries: int = DEFAULT_RESEARCH_RETRIES
    #: The wall clock one research attempt may take, in seconds. See `RESEARCH_TIMEOUT_ENV`; 0 is
    #: refused, not clamped.
    research_timeout: int = DEFAULT_RESEARCH_TIMEOUT_S
    #: How many soft refusals a Developer-family guardrail grants before the N-th is raised hard. See
    #: `MAX_SOFT_REFUSALS_ENV`; 0 is refused, not clamped; at 1 the first refusal is hard, recorded.
    max_soft_refusals: int = DEFAULT_MAX_SOFT_REFUSALS
    #: Whether every role Agent bounds its tool traffic through `context_hook.ContextBounder`.
    #: See `BOUND_CONTEXT_ENV`; the caps themselves are `context_bounds`' constants, not settings.
    bound_context: bool = DEFAULT_BOUND_CONTEXT
    #: The prompt size at which a fan-out child's old tool results are cleared once; 0 = off. See
    #: `CHILD_CONTEXT_CLEAR_AT_ENV`; a negative is refused. Run-wide: every role's `settings` event
    #: records it, only the Developer children carry the hook that reads it.
    child_context_clear_at: int = DEFAULT_CHILD_CONTEXT_CLEAR_AT
    #: How many recent assistant turns a clearing keeps intact. See `CHILD_CONTEXT_KEEP_TURNS_ENV`;
    #: 0 is refused, not clamped.
    child_context_keep_turns: int = DEFAULT_CHILD_CONTEXT_KEEP_TURNS
    #: The largest per-call `timeout` the integration pass's `sandbox_shell` accepts, seconds. See
    #: `INTEGRATION_SHELL_TIMEOUT_ENV`; 0 is refused, not clamped. Named in the `background` rule's message
    #: and the integration brief.
    integration_shell_timeout_s: int = DEFAULT_INTEGRATION_SHELL_TIMEOUT_S
    #: The limit of one build or test call in the integration pass, seconds. See
    #: `INTEGRATION_CALL_MAX_ENV`; 0 is refused, not clamped.
    integration_call_max_s: int = DEFAULT_INTEGRATION_CALL_MAX_S
    #: The bound of a build or test call whose selection completed earlier in the session or,
    #: from the test preflight, in the run: this many
    #: times the longest earlier run, and never under the floor, seconds. See
    #: `REPEAT_CALL_MULTIPLE_ENV`; 0 is refused, not clamped.
    repeat_call_multiple: int = DEFAULT_REPEAT_CALL_MULTIPLE
    repeat_call_floor_s: int = DEFAULT_REPEAT_CALL_FLOOR_S
    #: How many builds and test runs hold a slot of the build lock at once. See
    #: `MAX_CONCURRENT_BUILDS_ENV`; 0 is refused, not clamped.
    max_concurrent_builds: int = field(default_factory=default_max_concurrent_builds)
    #: Whether an authoring role writes its artifact in a sketch call plus one detail call per batch,
    #: instead of one response. See `SEGMENT_AUTHORING_ENV`; the per-segment ceiling is
    #: `DEFAULT_SEGMENT_MAX_TOKENS` and is not a setting.
    segment_authoring: bool = DEFAULT_SEGMENT_AUTHORING
    #: How many items one detail call emits. See `SEGMENT_BATCH_ENV`; 0 is refused, not clamped.
    segment_batch: int = DEFAULT_SEGMENT_BATCH
    #: How many emitted identifiers the design gate looks up by name. See `EMITS_LOOKUP_MAX_ENV`.
    emits_lookup_max: int = DEFAULT_EMITS_LOOKUP_MAX
    #: The same lookup's ceiling per design. See `EMITS_LOOKUP_DESIGN_MAX_ENV`.
    emits_lookup_design_max: int = DEFAULT_EMITS_LOOKUP_DESIGN_MAX
    #: How many seed spaces the requirements gate pre-fetches. See `BLAST_RADIUS_PREFETCH_MAX_ENV`.
    blast_radius_prefetch_max: int = DEFAULT_BLAST_RADIUS_PREFETCH_MAX
    #: How many of the design's detail segments run at once, each on its own Architect Agent. See
    #: `SEGMENT_WIDTH_ENV`; 0 is refused, not clamped; 1 is the sequential engine.
    segment_width: int = DEFAULT_SEGMENT_WIDTH
    #: The design-shape thresholds. See `SHAPE_MAX_DEPTH_ENV`; read together as
    #: `shape_thresholds`.
    shape_max_depth: int = DEFAULT_SHAPE_MAX_DEPTH
    shape_max_p0: int = DEFAULT_SHAPE_MAX_P0
    shape_p0_max_files: int = DEFAULT_SHAPE_P0_MAX_FILES
    shape_p0_max_tasks: int = DEFAULT_SHAPE_P0_MAX_TASKS
    shape_max_tasks: int = DEFAULT_SHAPE_MAX_TASKS
    #: Research jobs per dispatching role per run, and dispatches per role. See
    #: `RESEARCH_MAX_JOBS_ENV`; 0 is refused.
    research_max_jobs: int = DEFAULT_RESEARCH_MAX_JOBS
    research_max_dispatches: int = DEFAULT_RESEARCH_MAX_DISPATCHES
    #: The Business researchers' digests are handed to the Architect. See
    #: `RESEARCH_BUSINESS_DIGESTS_ENV`.
    research_business_digests: bool = DEFAULT_RESEARCH_BUSINESS_DIGESTS
    #: Jobs of one dispatch per repository its questions name; 0 lifts the repository cap. See
    #: `RESEARCH_JOBS_PER_REPOSITORY_ENV`.
    research_jobs_per_repository: int = DEFAULT_RESEARCH_JOBS_PER_REPOSITORY
    #: The Architect holds a read-only tool over the working copy. See `DESIGN_SOURCE_READ_ENV`.
    design_source_read: bool = DEFAULT_DESIGN_SOURCE_READ
    #: Stories of one in-module dependency chain merged into one; 0 merges none. See
    #: `MERGE_MODULE_CHAIN_MAX_ENV`.
    merge_module_chain_max: int = DEFAULT_MERGE_MODULE_CHAIN_MAX
    #: Criteria per clause of the ask above which the Business Agent is asked once; 0 never asks.
    #: See `CRITERIA_PER_CLAUSE_MAX_ENV`.
    criteria_per_clause_max: float = DEFAULT_CRITERIA_PER_CLAUSE_MAX
    #: A story description over its budget is asked for once, alone. See
    #: `DESCRIPTION_BUDGET_REASK_ENV`.
    description_budget_reask: bool = DEFAULT_DESCRIPTION_BUDGET_REASK
    #: Identical failures after which a derived tool is withdrawn for the run; 0 withdraws none.
    #: See `TOOL_FAILURE_LIMIT_ENV`.
    tool_failure_limit: int = DEFAULT_TOOL_FAILURE_LIMIT
    #: Seconds a story may wait inside a request before the design gate notes it; 0 never notes.
    #: See `HELD_REQUEST_SECONDS_ENV`.
    held_request_seconds: int = DEFAULT_HELD_REQUEST_SECONDS
    #: The test preflight publishes a build recipe; sessions and the gate use it. See
    #: `BUILD_RECIPE_ENV`.
    build_recipe: bool = DEFAULT_BUILD_RECIPE
    #: The fan-out budget's floors per story level and for the integration pass, seconds.
    #: See `STORY_FLOOR_ENV`; 0 is legal.
    story_floor_s: int = DEFAULT_STORY_FLOOR_S
    integration_floor_s: int = DEFAULT_INTEGRATION_FLOOR_S
    execution_timeout_seconds: int = DEFAULT_EXECUTION_TIMEOUT_S
    #: The most the fan-out may extend the budget to. See `EXECUTION_CEILING_ENV`:
    #: `None` equals `execution_timeout_seconds`; `from_env` raises a value below the budget to the
    #: budget, recorded nowhere.
    execution_ceiling_seconds: int | None = None
    aws_region: str = field(default_factory=lambda: DEFAULT_AWS_REGION)
    #: One entry per role in ROLE_TIERS.
    models: dict[str, RoleModel] = field(default_factory=dict)
    #: A **running** container the build attaches to. The operator owns its lifetime, its
    #: mounts and therefore what is actually built in it. Wins over `sandbox_image`.
    sandbox_container: str | None = None
    #: An **image** the pipeline creates its own container from, with this run's workspace bound at
    #: `/workspace`. This is the only one of the two that makes `IntegrationReport.build_ok` an exit status
    #: **about this run's code**: it decides *which tree* the build command exited 0 about, and the exit
    #: status is all `build_ok` says — `IntegrationReport.compiled` is the field that speaks about the
    #: code. See `roles/sandbox.py::sandbox_session`.
    sandbox_image: str | None = None
    #: An optional second bind mount, `HOST:CONTAINER`, for a warm dependency cache. Absent by
    #: default because it widens the blast radius of model-authored commands to a second host path.
    sandbox_cache_mount: str | None = None
    #: See `CONTAINED_ROLES_ENV`: on by default; off is the in-process path.
    contained_roles: bool = DEFAULT_CONTAINED_ROLES
    #: See `TEST_PREFLIGHT_ENV`: the baseline test run before the Developer; on by default.
    test_preflight: bool = DEFAULT_TEST_PREFLIGHT
    #: See `MAVEN_CACHE_DIR_ENV`: the host Maven repository the building containers mount.
    maven_cache_dir: Path | None = None
    #: `{relpath under .m2/: text}` - the multirepo Maven
    #: overrides, which `agent_main.prepare_maven_snapshot` writes into the session's own `.m2` when it
    #: chains `maven_cache_dir` as the tail (AgentCore). Set by the harness's `arm_x_settings` only; no
    #: environment variable or toml key. Empty by default.
    maven_overrides: Mapping[str, str] = field(default_factory=dict)
    #: See `TOOLCHAIN_ENV`: `maven` by default; `node` builds with npm inside each
    #: cloned repository.
    toolchain: ToolchainName = DEFAULT_TOOLCHAIN
    #: See `NPM_CACHE_DIR_ENV`: the host npm cache the building containers mount
    #: under `toolchain = "node"`; `maven_cache_dir`'s shape.
    npm_cache_dir: Path | None = None
    #: See `ESTATE_SOURCE_ENV`: the estate's bare-repository directory, or `None`.
    estate_source: str | None = None
    #: See `ESTATE_NAMES_FILE_ENV`: the estate's names, host-readable, or `None`.
    estate_names_file: str | None = None
    #: See `ROLE_IMAGE_ENV_PREFIX`; read through `role_image`, never directly, so a child's label folds.
    role_images: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_ROLE_IMAGES))
    #: See `AGENT_TIMEOUT_ENV`; `None` is the remaining graph budget.
    agent_timeout_s: int | None = None
    #: See `AGENT_BACKEND_ENV`: `docker` by default; `agentcore` runs every agent
    #: as an AgentCore Runtime session. Only the dispatcher class changes; the graph does not.
    agent_backend: str = DEFAULT_AGENT_BACKEND
    #: See `OBSERVABILITY_DETAIL_ENV`: `off` / `summary` / `detailed`, default `detailed`.
    #: The run's word travels in `settings.json` to every container and session, so one run cannot
    #: mix levels across its agents; `agent_protocol.container_settings` leaves it as the host's.
    observability_detail: str = DEFAULT_OBSERVABILITY_DETAIL
    mode: Mode = DEFAULT_MODE

    def model_for(self, role: str) -> RoleModel:
        try:
            return self.models[role]
        except KeyError:
            known = ", ".join(sorted(self.models))
            raise KeyError(f"no model configured for role {role!r}; configured: {known}") from None

    def role_image(self, label: str) -> str:
        """The image the role behind `label` runs in when contained.

        Folds through `role_family`, so `developer[S-3]` and `architect_design[research-2.1]` read
        their family's image: a child and a researcher are the same code as their role with a narrower
        task, and an image per label would be a tag nobody built. A label of no family is a `KeyError`
        naming what is configured, `model_for`'s shape.
        """
        family = role_family(label)
        try:
            return self.role_images[family]
        except KeyError:
            known = ", ".join(sorted(self.role_images))
            raise KeyError(
                f"no image configured for role {family!r}; configured: {known}"
            ) from None

    @property
    def developer_concurrency(self) -> int | None:
        """The Developer-child width the dispatcher applies: `None` (unbounded) when
        `max_concurrent_developers` is 0, else the cap.

        Unbounded is the project file's default under `agentcore` (`[agentcore]
        max_concurrent_developers = 0`): every ready, disjoint, P0-gated story starts at once, the gate
        `dispatcher.concurrency_gate` builds from this value is `Unbounded`, and every record that
        carries the width carries `UNBOUNDED` (`width_label`); the runtime's concurrent-session quota
        is the remaining bound. An operator's `[agentcore]` key or `AA_MAX_CONCURRENT_DEVELOPERS`
        re-caps it.
        """
        # The field is the resolved setting - the project file's value for the run's environment,
        # an operator's scope key or `AA_MAX_CONCURRENT_DEVELOPERS` - and 0 is the unbounded width.
        if self.max_concurrent_developers == UNBOUNDED_WIDTH:
            return None
        return max(1, self.max_concurrent_developers)

    @property
    def researcher_concurrency(self) -> int:
        """The researcher width the dispatcher applies: `max_concurrent_researchers`, at least 1.

        The project file's default under `agentcore` is `DEFAULT_AGENTCORE_RESEARCHER_CONCURRENCY`,
        and the research record's `cap` carries it. An operator's `[agentcore]` key or
        `AA_MAX_CONCURRENT_RESEARCHERS` re-caps it.
        """
        # The field is the resolved setting: the project file's value for the run's environment
        # by default.
        return max(1, self.max_concurrent_researchers)

    @property
    def shape_thresholds(self) -> ShapeThresholds:
        """The five `shape_*` settings as one frozen value."""
        return ShapeThresholds(
            max_depth=self.shape_max_depth,
            max_p0=self.shape_max_p0,
            p0_max_files=self.shape_p0_max_files,
            p0_max_tasks=self.shape_p0_max_tasks,
            max_tasks=self.shape_max_tasks,
        )

    def segment_response_tokens(self, role: str) -> int:
        """The output ceiling for one of this role's segment calls: `DEFAULT_SEGMENT_MAX_TOKENS`, clamped.

        `min`, for `segment_model`'s reason applied to its other field: the per-segment ceiling only
        ever *lowers*, so a role an operator configured below the constant keeps their figure rather
        than being raised to this module's. Raising it would make `largest_response_tokens` report
        more than the role's own `max_tokens`, and `built_model` would then hand back a model whose
        `read_timeout` is below `max_tokens / MIN_OUTPUT_TOKENS_PER_S` - a call that cannot finish
        inside its own timeout.
        """
        return min(self.model_for(role).max_tokens, DEFAULT_SEGMENT_MAX_TOKENS)

    def sketch_response_tokens(self, role: str) -> int:
        """The output ceiling for one of this role's **sketch** calls: `DEFAULT_SKETCH_MAX_TOKENS`, clamped.

        `min` for `segment_response_tokens`' reason: the ceiling only ever *lowers*, so a role an
        operator configured below the constant keeps its own figure and sketches under its own
        ceiling. The sketch is the one call of a segmented role that is not batch-sized (see
        `DEFAULT_SKETCH_MAX_TOKENS`), which is why it has a figure of its own between the detail
        ceiling and the role's.
        """
        return min(self.model_for(role).max_tokens, DEFAULT_SKETCH_MAX_TOKENS)

    def segment_model(self, role: str) -> RoleModel:
        """The role's model as one *segment* invokes it: its own id, sized for one batch.

        Two fields move and nothing else does. `max_tokens` becomes `segment_response_tokens`,
        `DEFAULT_SEGMENT_MAX_TOKENS` for every role configured at or above it, because a detail call
        emits one batch of items rather than a whole artifact; and `read_timeout` becomes the floor
        that ceiling implies (`thinking_read_timeout_floor`).

        The id, the temperature, the prompt-cache and thinking-display settings and the retry bound are
        the role's own, because a segment is the same role making a smaller call — a segment on a
        different model would be a second model-selection ladder nobody configured.

        `min` rather than a plain assignment on **both** fields, so this only ever *lowers*: a role
        deliberately configured below the segment ceiling or its floor keeps its own value, since this
        resolves a ceiling and does not overrule an operator, and `resolve_models` has already applied
        the role's own floor. The two stay a pair — the timeout is the floor of the ceiling this returns,
        not of the module constant — so a clamped role is not built with a timeout for a call it will
        never be asked to make. The role's `RoleModel` is frozen and untouched, so the
        single-response path (`segment_authoring` off) resolves the role's own model.
        """
        model = self.model_for(role)
        segment = self.segment_response_tokens(role)
        return replace(
            model,
            max_tokens=segment,
            read_timeout=min(model.read_timeout, thinking_read_timeout_floor(segment)),
        )

    def largest_response_tokens(self, role: str) -> int:
        """The largest single response this role can still be asked for on *this* run.

        A timeout is per *construction* while segmentation is per *call*: `BedrockModel` is built
        once and reads `read_timeout` from its botocore config, so lowering it lowers it for every
        call that role makes — and being in `SEGMENTED_ROLES` does not mean every call is a segment
        call:

        * `architect_design` with `segment_authoring` on makes a sketch call and one detail call per
          batch of stories and nothing else, so its sketch ceiling is the whole answer for it.
        * `developer` with `segment_authoring` on segments the *plan* — but with `implement_code` also on it
          then writes the code in turns that are not segments, and the role's own ceiling is what bounds
          those by configuration. Feeding the segment figure to `thinking_read_timeout_floor` there would
          resolve a `read_timeout` **below** `max_tokens / MIN_OUTPUT_TOKENS_PER_S`, a call that cannot
          finish inside its own timeout. So the code phase, not the plan, decides that role's timeout:
          a generous `read_timeout` costs slower stall detection, a mean one ends the run.
        * a fan-out child is this same role on this same run (`roles.factory.developer_factory` folds the
          label through `role_family` before resolving configuration), so it reads this rule unchanged and
          needs no case of its own: a child on an implementing run writes code too.

        With `segment_authoring` off this is the role's own `max_tokens` for every role, which is what
        makes `built_model` a no-op on that path — and so is a role configured at or below the segment
        ceiling, because `segment_response_tokens` clamps and this never exceeds the role's own
        ceiling.
        """
        ceiling = self.model_for(role).max_tokens
        if not self.segment_authoring or role not in SEGMENTED_ROLES:
            return ceiling
        # The code phase is not segmented, so an implementing Developer is still asked for a
        # whole-ceiling response.
        if role == "developer" and self.implement_code:
            return ceiling
        # The largest call a segmented role makes is its **sketch**, not a detail call.
        # See `DEFAULT_SKETCH_MAX_TOKENS`.
        return self.sketch_response_tokens(role)

    def built_model(self, role: str) -> RoleModel:
        """The role's model as the `BedrockModel` is *constructed* from it: `segment_model`'s other half.

        `segment_model` computes both halves of the per-segment ceiling, and `nodes/segments.py` can
        apply only one of them — `BedrockModel.update_config` validates against `BedrockConfig`, which
        has no `boto_client_config`, so `read_timeout` is constructor-only. This is where the other
        half lands, and `roles.factory._model` is its one caller.

        **`max_tokens` is deliberately not touched here.** The ceiling is per call and
        `_size_for_one_batch` lowers it per call, which is exactly what lets an implementing Developer
        segment its plan and still write code at its own ceiling. Only the timeout is a construction-time
        figure, so only the timeout is resolved here.

        `min`, and `largest_response_tokens` as the input: this only ever *lowers* a timeout, and a role
        an operator configured below the floor keeps its own value — `segment_model`'s semantics, for its
        reason. A role whose largest response is its own ceiling is returned **unchanged**, the same
        frozen object `resolve_models` built.
        """
        model = self.model_for(role)
        largest = self.largest_response_tokens(role)
        if largest >= model.max_tokens:
            return model
        return replace(
            model,
            read_timeout=min(model.read_timeout, thinking_read_timeout_floor(largest)),
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        # Loaded before the interpreter is resolved, because the file is one of the two
        # places it can come from.
        # The operator's file is
        # read for the run's environment - its `[local]` or `[agentcore]` table over its global keys -
        # and every default below is the project file's value for that environment (`scoped`).
        raw_file_config = load_config_file(e)
        environment = config_environment(e, raw_file_config)
        file_config = operator_layer(raw_file_config, environment)

        def scoped(path: str, constant: Any) -> Any:
            return scoped_default(path, constant, environment)

        def text(env_key: str, file_key: str) -> str | None:
            return _text_setting(e, file_config, env_key, file_key) or scoped(file_key, "") or None

        lk = (
            e.get("LOREKEEPER_PYTHON")
            or file_config.get("lorekeeper_python")
            or scoped("lorekeeper_python", "")
        )
        if not lk:
            raise ValueError(
                "LOREKEEPER_PYTHON must point at the interpreter of the Lorekeeper venv, "
                "e.g. ../Lorekeeper/.venv/bin/python - set the environment variable, or put "
                'lorekeeper_python = "/abs/path/to/Lorekeeper/.venv/bin/python" at the top of '
                "autonomous_agent.toml"
            )
        if not isinstance(lk, str):
            # A TOML array or table here would otherwise reach `Path()` and fail somewhere far
            # from the file that caused it. ValueError, not TypeError, for the same reason as
            # `[models]` below: nobody passed a wrong type to this function - a config file holds
            # the wrong shape, and callers catch ValueError, so a lone TypeError would escape.
            raise ValueError(  # noqa: TRY004
                f"lorekeeper_python in the config file must be a string, got {type(lk).__name__}"
            )
        # The variable's name is a literal here because it is also `AA_ARTIFACTS_DIR`'s own
        # identifier, so there is no constant left to reference; see that constant's note for the
        # typo this risks and the test that catches it.
        artifacts = (
            e.get("AA_ARTIFACTS_DIR")
            or file_config.get("artifacts_dir")
            or scoped("artifacts_dir", AA_ARTIFACTS_DIR)
        )
        if artifacts == "":
            # A must-have. The project file holds no artifacts directory; hosted runs read
            # the scope's.
            raise ValueError(project_config.must_have_refusal("artifacts_dir", e))
        if not isinstance(artifacts, str):
            # Same reason as `lorekeeper_python` above: a TOML array or table would otherwise
            # reach `Path()` and fail somewhere far from the file that caused it, and callers
            # catch ValueError, so a lone TypeError would escape.
            raise ValueError(  # noqa: TRY004
                f"artifacts_dir in the config file must be a string, "
                f"got {type(artifacts).__name__}"
            )
        # The region is a must-have - the variable, else the operator's file,
        # else the alias (the project file's, which holds none); an empty one is refused here by
        # name, so no provider call, probe or container is ever handed an empty region.
        aws_region = (
            e.get("AWS_REGION")
            or _file_text(file_config, "aws_region")
            or scoped("aws_region", DEFAULT_AWS_REGION)
        )
        if not aws_region:
            raise ValueError(project_config.must_have_refusal("aws_region", e))
        if "AA_MODE" in e:
            mode, mode_source = e["AA_MODE"], "AA_MODE"
        else:
            mode = file_config.get("mode") or scoped("mode", DEFAULT_MODE)
            mode_source = "mode in the config file"
        if mode not in MODES:
            raise ValueError(f"{mode_source} must be autonomous or interactive, got {mode!r}")
        # Same two-source, highest-wins shape as everything above, and parsed by `_flag` for the
        # same reason prompt caching is: `AA_IMPLEMENT_CODE=treu` falling through to the default
        # would silently produce a plan-only run for an operator who asked for code, and a run that
        # looks configured and is not is worse than an error.
        implement_code = scoped("implement_code", DEFAULT_IMPLEMENT_CODE)
        for raw, source in (
            (e.get(IMPLEMENT_CODE_ENV), IMPLEMENT_CODE_ENV),
            (file_config.get("implement_code"), "implement_code in the config file"),
        ):
            if (parsed := _flag(raw, source)) is not None:
                implement_code = parsed
                break
        # Same two sources, same order, same `_flag`, same reason: `AA_FAN_OUT_DEVELOPERS=treu` falling
        # through to the default would silently run the other shape for an operator who asked for
        # this one, and a run that looks configured and is not is worse than an error. See
        # `FAN_OUT_DEVELOPERS_ENV` for what the setting decides — the
        # concurrency cap is `max_concurrent_developers`, parsed below.
        fan_out_developers = scoped("fan_out_developers", DEFAULT_FAN_OUT_DEVELOPERS)
        for raw, source in (
            (e.get(FAN_OUT_DEVELOPERS_ENV), FAN_OUT_DEVELOPERS_ENV),
            (file_config.get("fan_out_developers"), "fan_out_developers in the config file"),
        ):
            if (parsed := _flag(raw, source)) is not None:
                fan_out_developers = parsed
                break
        # Same two sources, same order, same `_flag`. See `BOUND_CONTEXT_ENV`: the switch exists so a
        # harness trial can turn the hook off and measure it, so a misspelling that fell through to
        # the default would make two trials identical while claiming to differ.
        bound_context = scoped("bound_context", DEFAULT_BOUND_CONTEXT)
        for raw, source in (
            (e.get(BOUND_CONTEXT_ENV), BOUND_CONTEXT_ENV),
            (file_config.get("bound_context"), "bound_context in the config file"),
        ):
            if (parsed := _flag(raw, source)) is not None:
                bound_context = parsed
                break
        # The two child-context values, `max_concurrent_developers`' shape: two
        # sources, env first, through `_count`. See `CHILD_CONTEXT_CLEAR_AT_ENV` for why 0 is legal (off)
        # and only a negative raises there, and `CHILD_CONTEXT_KEEP_TURNS_ENV` for why 0 raises here.
        child_context_clear_at = scoped("child_context_clear_at", DEFAULT_CHILD_CONTEXT_CLEAR_AT)
        for raw, source in (
            (e.get(CHILD_CONTEXT_CLEAR_AT_ENV), CHILD_CONTEXT_CLEAR_AT_ENV),
            (
                file_config.get("child_context_clear_at"),
                "child_context_clear_at in the config file",
            ),
        ):
            threshold = _count(raw, source, minimum=0, noun="tokens", floor="0 tokens (off)")
            if threshold is not None:
                child_context_clear_at = threshold
                break
        # The integration pass's shell window, the same shape: two sources, env
        # first, through `_count`; 0 would refuse every call, so it is refused here.
        integration_shell_timeout_s = scoped(
            "integration_shell_timeout", DEFAULT_INTEGRATION_SHELL_TIMEOUT_S
        )
        for raw, source in (
            (e.get(INTEGRATION_SHELL_TIMEOUT_ENV), INTEGRATION_SHELL_TIMEOUT_ENV),
            (
                file_config.get("integration_shell_timeout"),
                "integration_shell_timeout in the config file",
            ),
        ):
            window = _count(raw, source, minimum=1, noun="seconds", floor="1 second")
            if window is not None:
                integration_shell_timeout_s = window
                break
        # One build or test call of the integration pass, the same shape.
        integration_call_max_s = scoped("integration_call_max_s", DEFAULT_INTEGRATION_CALL_MAX_S)
        for raw, source in (
            (e.get(INTEGRATION_CALL_MAX_ENV), INTEGRATION_CALL_MAX_ENV),
            (
                file_config.get("integration_call_max_s"),
                "integration_call_max_s in the config file",
            ),
        ):
            limit = _count(raw, source, minimum=1, noun="seconds", floor="1 second")
            if limit is not None:
                integration_call_max_s = limit
                break
        # A repeated selection's bound, the same shape, twice.
        repeat_call_multiple = scoped("repeat_call_multiple", DEFAULT_REPEAT_CALL_MULTIPLE)
        for raw, source in (
            (e.get(REPEAT_CALL_MULTIPLE_ENV), REPEAT_CALL_MULTIPLE_ENV),
            (
                file_config.get("repeat_call_multiple"),
                "repeat_call_multiple in the config file",
            ),
        ):
            multiple = _count(raw, source, minimum=1, noun="times", floor="1 time")
            if multiple is not None:
                repeat_call_multiple = multiple
                break
        repeat_call_floor_s = scoped("repeat_call_floor_s", DEFAULT_REPEAT_CALL_FLOOR_S)
        for raw, source in (
            (e.get(REPEAT_CALL_FLOOR_ENV), REPEAT_CALL_FLOOR_ENV),
            (
                file_config.get("repeat_call_floor_s"),
                "repeat_call_floor_s in the config file",
            ),
        ):
            seconds = _count(raw, source, minimum=1, noun="seconds", floor="1 second")
            if seconds is not None:
                repeat_call_floor_s = seconds
                break
        # The builds in flight at once, the same shape; 0 would run no build.
        # `max_concurrent_builds = 0` in the project file means half the cores.
        max_concurrent_builds = (
            scoped("max_concurrent_builds", 0) or default_max_concurrent_builds()
        )
        for raw, source in (
            (e.get(MAX_CONCURRENT_BUILDS_ENV), MAX_CONCURRENT_BUILDS_ENV),
            (
                file_config.get("max_concurrent_builds"),
                "max_concurrent_builds in the config file",
            ),
        ):
            slots = _count(raw, source, minimum=1, noun="builds", floor="1 build at a time")
            if slots is not None:
                max_concurrent_builds = slots
                break
        child_context_keep_turns = scoped(
            "child_context_keep_turns", DEFAULT_CHILD_CONTEXT_KEEP_TURNS
        )
        for raw, source in (
            (e.get(CHILD_CONTEXT_KEEP_TURNS_ENV), CHILD_CONTEXT_KEEP_TURNS_ENV),
            (
                file_config.get("child_context_keep_turns"),
                "child_context_keep_turns in the config file",
            ),
        ):
            turns = _count(raw, source, minimum=1, noun="turns", floor="1 turn")
            if turns is not None:
                child_context_keep_turns = turns
                break
        # Same two sources, same order, same `_flag` — `bound_context`'s shape. See
        # `SEGMENT_AUTHORING_ENV`: a misspelling that fell through to the default would run the
        # segmented shape for an operator measuring the other one.
        segment_authoring = scoped("segment_authoring", DEFAULT_SEGMENT_AUTHORING)
        for raw, source in (
            (e.get(SEGMENT_AUTHORING_ENV), SEGMENT_AUTHORING_ENV),
            (file_config.get("segment_authoring"), "segment_authoring in the config file"),
        ):
            if (parsed := _flag(raw, source)) is not None:
                segment_authoring = parsed
                break
        # Same two sources and the same order, through `_batch_size` rather than `_flag` because the
        # value is a count: see `SEGMENT_BATCH_ENV` for why 0 raises instead of resolving.
        segment_batch = scoped("segment_batch", DEFAULT_SEGMENT_BATCH)
        for raw, source in (
            (e.get(SEGMENT_BATCH_ENV), SEGMENT_BATCH_ENV),
            (file_config.get("segment_batch"), "segment_batch in the config file"),
        ):
            if (size := _batch_size(raw, source)) is not None:
                segment_batch = size
                break
        # The consumers lookup's cap, through `_count` at a minimum of 1 for the
        # same reason: zero lookups is no lookup, and the event would read `looked_up: 0` as if measured.
        emits_lookup_max = scoped("emits_lookup_max", DEFAULT_EMITS_LOOKUP_MAX)
        for raw, source in (
            (e.get(EMITS_LOOKUP_MAX_ENV), EMITS_LOOKUP_MAX_ENV),
            (file_config.get("emits_lookup_max"), "emits_lookup_max in the config file"),
        ):
            if (
                cap := _count(raw, source, minimum=1, noun="identifiers", floor="1 identifier")
            ) is not None:
                emits_lookup_max = cap
                break
        # The lookup's ceiling per design, the same shape.
        emits_lookup_design_max = scoped("emits_lookup_design_max", DEFAULT_EMITS_LOOKUP_DESIGN_MAX)
        for raw, source in (
            (e.get(EMITS_LOOKUP_DESIGN_MAX_ENV), EMITS_LOOKUP_DESIGN_MAX_ENV),
            (
                file_config.get("emits_lookup_design_max"),
                "emits_lookup_design_max in the config file",
            ),
        ):
            if (
                cap := _count(raw, source, minimum=1, noun="identifiers", floor="1 identifier")
            ) is not None:
                emits_lookup_design_max = cap
                break
        # The pre-fetch's seed cap, the same shape.
        blast_radius_prefetch_max = scoped(
            "blast_radius_prefetch_max", DEFAULT_BLAST_RADIUS_PREFETCH_MAX
        )
        for raw, source in (
            (e.get(BLAST_RADIUS_PREFETCH_MAX_ENV), BLAST_RADIUS_PREFETCH_MAX_ENV),
            (
                file_config.get("blast_radius_prefetch_max"),
                "blast_radius_prefetch_max in the config file",
            ),
        ):
            if (
                cap := _count(raw, source, minimum=1, noun="seed spaces", floor="1 seed")
            ) is not None:
                blast_radius_prefetch_max = cap
                break
        # The design's detail-segment width: the same two sources, the same order, through
        # `_count` at a floor of 1 — see `SEGMENT_WIDTH_ENV` for why 0 and a `bool` raise.
        segment_width = scoped("segment_width", DEFAULT_SEGMENT_WIDTH)
        for raw, source in (
            (e.get(SEGMENT_WIDTH_ENV), SEGMENT_WIDTH_ENV),
            (file_config.get("segment_width"), "segment_width in the config file"),
        ):
            width = _count(raw, source, minimum=1, noun="segments", floor="1 segment at a time")
            if width is not None:
                segment_width = width
                break
        # The two fan-out counts, `segment_batch`'s shape exactly: two sources, env
        # first, through `_count` because each is a value that can be *shaped* wrong and fail silently.
        # See `MAX_CONCURRENT_DEVELOPERS_ENV` for the cap (0 is the unbounded width), and
        # `DEVELOPER_RETRIES_ENV` for why 0 is legal there and only a negative raises.
        max_concurrent_developers = scoped(
            "max_concurrent_developers", DEFAULT_MAX_CONCURRENT_DEVELOPERS
        )
        for raw, source in (
            (e.get(MAX_CONCURRENT_DEVELOPERS_ENV), MAX_CONCURRENT_DEVELOPERS_ENV),
            (
                file_config.get("max_concurrent_developers"),
                "max_concurrent_developers in the config file",
            ),
        ):
            cap = _count(
                raw, source, minimum=UNBOUNDED_WIDTH, noun="developers", floor="0 (unbounded)"
            )
            if cap is not None:
                max_concurrent_developers = cap
                break
        developer_retries = scoped("developer_retries", DEFAULT_DEVELOPER_RETRIES)
        for raw, source in (
            (e.get(DEVELOPER_RETRIES_ENV), DEVELOPER_RETRIES_ENV),
            (file_config.get("developer_retries"), "developer_retries in the config file"),
        ):
            retries = _count(raw, source, minimum=0, noun="retries", floor="0 retries")
            if retries is not None:
                developer_retries = retries
                break
        # The distributed-research switch, `segment_authoring`'s shape: same two
        # sources, same order, same `_flag`. See `DISTRIBUTED_RESEARCH_ENV`: a misspelling
        # that fell through to the default would run the distributed shape for an operator measuring
        # the other one.
        distributed_research = scoped("distributed_research", DEFAULT_DISTRIBUTED_RESEARCH)
        for raw, source in (
            (e.get(DISTRIBUTED_RESEARCH_ENV), DISTRIBUTED_RESEARCH_ENV),
            (file_config.get("distributed_research"), "distributed_research in the config file"),
        ):
            if (parsed := _flag(raw, source)) is not None:
                distributed_research = parsed
                break
        # The three distributed-research counts, the fan-out counts' shape
        # exactly: two sources, env first, through `_count`. See `MAX_CONCURRENT_RESEARCHERS_ENV`
        # and `RESEARCH_TIMEOUT_ENV` for why 0 raises on those two, and `RESEARCH_RETRIES_ENV` for
        # why 0 is legal there and only a negative raises.
        max_concurrent_researchers = scoped(
            "max_concurrent_researchers", DEFAULT_MAX_CONCURRENT_RESEARCHERS
        )
        for raw, source in (
            (e.get(MAX_CONCURRENT_RESEARCHERS_ENV), MAX_CONCURRENT_RESEARCHERS_ENV),
            (
                file_config.get("max_concurrent_researchers"),
                "max_concurrent_researchers in the config file",
            ),
        ):
            cap = _count(raw, source, minimum=1, noun="researchers", floor="1 researcher at a time")
            if cap is not None:
                max_concurrent_researchers = cap
                break
        research_retries = scoped("research_retries", DEFAULT_RESEARCH_RETRIES)
        for raw, source in (
            (e.get(RESEARCH_RETRIES_ENV), RESEARCH_RETRIES_ENV),
            (file_config.get("research_retries"), "research_retries in the config file"),
        ):
            retries = _count(raw, source, minimum=0, noun="retries", floor="0 retries")
            if retries is not None:
                research_retries = retries
                break
        research_timeout = scoped("research_timeout", DEFAULT_RESEARCH_TIMEOUT_S)
        for raw, source in (
            (e.get(RESEARCH_TIMEOUT_ENV), RESEARCH_TIMEOUT_ENV),
            (file_config.get("research_timeout"), "research_timeout in the config file"),
        ):
            seconds = _count(raw, source, minimum=1, noun="seconds", floor="1 second")
            if seconds is not None:
                research_timeout = seconds
                break
        # The design-and-fan-out budget settings: `_count` in the same two-source
        # shape; the shape thresholds read `[design.shape]`. See `SHAPE_MAX_DEPTH_ENV`.
        shape_table = _shape_table(file_config)
        shape: dict[str, int] = {}
        for key, env_name, default in (
            ("max_depth", SHAPE_MAX_DEPTH_ENV, DEFAULT_SHAPE_MAX_DEPTH),
            ("max_p0", SHAPE_MAX_P0_ENV, DEFAULT_SHAPE_MAX_P0),
            ("p0_max_files", SHAPE_P0_MAX_FILES_ENV, DEFAULT_SHAPE_P0_MAX_FILES),
            ("p0_max_tasks", SHAPE_P0_MAX_TASKS_ENV, DEFAULT_SHAPE_P0_MAX_TASKS),
            ("max_tasks", SHAPE_MAX_TASKS_ENV, DEFAULT_SHAPE_MAX_TASKS),
        ):
            shape[key] = _first_count(
                (
                    (e.get(env_name), env_name),
                    (shape_table.get(key), f"design.shape.{key} in the config file"),
                ),
                scoped(f"design.shape.{key}", default),
                minimum=1,
                noun="items",
                floor="1",
            )
        budget: dict[str, int] = {}
        for key, env_name, default, minimum, noun, floor in (
            (
                "research_max_jobs",
                RESEARCH_MAX_JOBS_ENV,
                DEFAULT_RESEARCH_MAX_JOBS,
                1,
                "jobs",
                "1 job",
            ),
            (
                "research_max_dispatches",
                RESEARCH_MAX_DISPATCHES_ENV,
                DEFAULT_RESEARCH_MAX_DISPATCHES,
                1,
                "dispatches",
                "1 dispatch",
            ),
            ("story_floor_s", STORY_FLOOR_ENV, DEFAULT_STORY_FLOOR_S, 0, "seconds", "0 seconds"),
            (
                "integration_floor_s",
                INTEGRATION_FLOOR_ENV,
                DEFAULT_INTEGRATION_FLOOR_S,
                0,
                "seconds",
                "0 seconds",
            ),
        ):
            budget[key] = _first_count(
                (
                    (e.get(env_name), env_name),
                    (file_config.get(key), f"{key} in the config file"),
                ),
                scoped(key, default),
                minimum=minimum,
                noun=noun,
                floor=floor,
            )
        # The document and flow settings: env first, then the operator file, then the project
        # file's value for the environment. See `RESEARCH_BUSINESS_DIGESTS_ENV`.

        def two_sources(key: str, env_name: str) -> tuple[tuple[object, str], ...]:
            return (
                (e.get(env_name), env_name),
                (file_config.get(key), f"{key} in the config file"),
            )

        switches: dict[str, bool] = {
            key: _first_flag(two_sources(key, env_name), scoped(key, default))
            for key, env_name, default in (
                (
                    "research_business_digests",
                    RESEARCH_BUSINESS_DIGESTS_ENV,
                    DEFAULT_RESEARCH_BUSINESS_DIGESTS,
                ),
                ("design_source_read", DESIGN_SOURCE_READ_ENV, DEFAULT_DESIGN_SOURCE_READ),
                (
                    "description_budget_reask",
                    DESCRIPTION_BUDGET_REASK_ENV,
                    DEFAULT_DESCRIPTION_BUDGET_REASK,
                ),
                ("build_recipe", BUILD_RECIPE_ENV, DEFAULT_BUILD_RECIPE),
            )
        }
        limits: dict[str, int] = {
            key: _first_count(
                two_sources(key, env_name),
                scoped(key, default),
                minimum=0,
                noun=noun,
                floor="0",
            )
            for key, env_name, default, noun in (
                (
                    "research_jobs_per_repository",
                    RESEARCH_JOBS_PER_REPOSITORY_ENV,
                    DEFAULT_RESEARCH_JOBS_PER_REPOSITORY,
                    "jobs",
                ),
                (
                    "merge_module_chain_max",
                    MERGE_MODULE_CHAIN_MAX_ENV,
                    DEFAULT_MERGE_MODULE_CHAIN_MAX,
                    "stories",
                ),
                (
                    "tool_failure_limit",
                    TOOL_FAILURE_LIMIT_ENV,
                    DEFAULT_TOOL_FAILURE_LIMIT,
                    "failures",
                ),
                (
                    "held_request_seconds",
                    HELD_REQUEST_SECONDS_ENV,
                    DEFAULT_HELD_REQUEST_SECONDS,
                    "seconds",
                ),
            )
        }
        criteria_per_clause_max = _first_ratio(
            two_sources("criteria_per_clause_max", CRITERIA_PER_CLAUSE_MAX_ENV),
            float(scoped("criteria_per_clause_max", DEFAULT_CRITERIA_PER_CLAUSE_MAX)),
        )
        if "AA_EXECUTION_TIMEOUT" in e:
            execution_timeout_seconds = int(e["AA_EXECUTION_TIMEOUT"])
        else:
            execution_timeout_seconds = _first_count(
                ((file_config.get("execution_timeout"), "execution_timeout in the config file"),),
                scoped("execution_timeout", DEFAULT_EXECUTION_TIMEOUT_S),
                minimum=1,
                noun="seconds",
                floor="1 second",
            )
        # `execution_ceiling = 0` in the project file means unset: the ceiling is the budget.
        ceiling = None
        for raw, source in (
            (e.get(EXECUTION_CEILING_ENV), EXECUTION_CEILING_ENV),
            (file_config.get("execution_ceiling"), "execution_ceiling in the config file"),
        ):
            ceiling = _count(raw, source, minimum=1, noun="seconds", floor="1 second")
            if ceiling is not None:
                break
        if ceiling is None:
            ceiling = scoped("execution_ceiling", 0) or None
        execution_ceiling_seconds = (
            None if ceiling is None else max(ceiling, execution_timeout_seconds)
        )
        # The soft-refusal bound, the counts' shape exactly: two sources,
        # env first, through `_count` at a floor of 1. See `MAX_SOFT_REFUSALS_ENV` for why 0 raises.
        max_soft_refusals = scoped("max_soft_refusals", DEFAULT_MAX_SOFT_REFUSALS)
        for raw, source in (
            (e.get(MAX_SOFT_REFUSALS_ENV), MAX_SOFT_REFUSALS_ENV),
            (file_config.get("max_soft_refusals"), "max_soft_refusals in the config file"),
        ):
            bound = _count(raw, source, minimum=1, noun="refusals", floor="1 refusal")
            if bound is not None:
                max_soft_refusals = bound
                break
        # The contained-roles switch, `segment_authoring`'s shape: two sources,
        # env first, `_flag`, a misspelling raises. See `CONTAINED_ROLES_ENV` for what off means.
        contained_roles = scoped("contained_roles", DEFAULT_CONTAINED_ROLES)
        for raw, source in (
            (e.get(CONTAINED_ROLES_ENV), CONTAINED_ROLES_ENV),
            (file_config.get("contained_roles"), "contained_roles in the config file"),
        ):
            if (parsed := _flag(raw, source)) is not None:
                contained_roles = parsed
                break
        # The test preflight: the same two-source `_flag`
        # shape; see `TEST_PREFLIGHT_ENV` for what off means.
        test_preflight = scoped("test_preflight", DEFAULT_TEST_PREFLIGHT)
        for raw, source in (
            (e.get(TEST_PREFLIGHT_ENV), TEST_PREFLIGHT_ENV),
            (file_config.get("test_preflight"), "test_preflight in the config file"),
        ):
            if (parsed := _flag(raw, source)) is not None:
                test_preflight = parsed
                break
        maven_cache = text(MAVEN_CACHE_DIR_ENV, "maven_cache_dir")
        npm_cache = text(NPM_CACHE_DIR_ENV, "npm_cache_dir")
        estate_source = text(ESTATE_SOURCE_ENV, "estate_source")
        estate_names_file = text(ESTATE_NAMES_FILE_ENV, "estate_names_file")
        role_images = _role_images(e, file_config, scoped("role_images", DEFAULT_ROLE_IMAGES))
        # `agent_timeout_s = 0` in the project file means unset: the remaining run budget.
        agent_timeout_s: int | None = scoped("agent_timeout_s", 0) or None
        for raw, source in (
            (e.get(AGENT_TIMEOUT_ENV), AGENT_TIMEOUT_ENV),
            (file_config.get("agent_timeout_s"), "agent_timeout_s in the config file"),
        ):
            seconds = _count(raw, source, minimum=1, noun="seconds", floor="1 second")
            if seconds is not None:
                agent_timeout_s = seconds
                break
        # The backend behind the contained roles: `contained_roles`'s two-source
        # shape, the word parsed strictly by `_agent_backend`. See `AGENT_BACKEND_ENV`.
        agent_backend = scoped("agent_backend", DEFAULT_AGENT_BACKEND)
        for raw, source in (
            (e.get(AGENT_BACKEND_ENV), AGENT_BACKEND_ENV),
            (file_config.get("agent_backend"), "agent_backend in the config file"),
        ):
            if (backend := _agent_backend(raw, source)) is not None:
                agent_backend = backend
                break
        # The toolchain the Developer family builds with: `agent_backend`'s
        # two-source shape, the word parsed strictly by `_toolchain`. See `TOOLCHAIN_ENV`.
        toolchain: ToolchainName = scoped("toolchain", DEFAULT_TOOLCHAIN)
        for raw, source in (
            (e.get(TOOLCHAIN_ENV), TOOLCHAIN_ENV),
            (file_config.get("toolchain"), "toolchain in the config file"),
        ):
            if (chain := _toolchain(raw, source)) is not None:
                toolchain = chain
                break
        # How much every agent emits over OpenTelemetry: `agent_backend`'s two-source
        # shape, the word parsed strictly by `parse_observability_detail`. See `OBSERVABILITY_DETAIL_ENV`.
        observability_detail = scoped("observability_detail", DEFAULT_OBSERVABILITY_DETAIL)
        for raw, source in (
            (e.get(OBSERVABILITY_DETAIL_ENV), OBSERVABILITY_DETAIL_ENV),
            (file_config.get("observability_detail"), "observability_detail in the config file"),
        ):
            if (detail := parse_observability_detail(raw, source)) is not None:
                observability_detail = detail
                break
        return cls(
            lorekeeper_python=Path(lk),
            contained_roles=contained_roles,
            agent_backend=agent_backend,
            observability_detail=observability_detail,
            test_preflight=test_preflight,
            maven_cache_dir=Path(maven_cache) if maven_cache else None,
            toolchain=toolchain,
            npm_cache_dir=Path(npm_cache) if npm_cache else None,
            estate_source=estate_source or None,
            estate_names_file=estate_names_file or None,
            role_images=role_images,
            agent_timeout_s=agent_timeout_s,
            runs_dir=Path(
                e["AA_RUNS_DIR"]
                if "AA_RUNS_DIR" in e
                else _file_text(file_config, "runs_dir") or scoped("runs_dir", DEFAULT_RUNS_DIR)
            ),
            artifacts_dir=Path(artifacts),
            implement_code=implement_code,
            fan_out_developers=fan_out_developers,
            bound_context=bound_context,
            child_context_clear_at=child_context_clear_at,
            child_context_keep_turns=child_context_keep_turns,
            integration_shell_timeout_s=integration_shell_timeout_s,
            integration_call_max_s=integration_call_max_s,
            repeat_call_multiple=repeat_call_multiple,
            repeat_call_floor_s=repeat_call_floor_s,
            max_concurrent_builds=max_concurrent_builds,
            segment_authoring=segment_authoring,
            segment_batch=segment_batch,
            emits_lookup_max=emits_lookup_max,
            emits_lookup_design_max=emits_lookup_design_max,
            blast_radius_prefetch_max=blast_radius_prefetch_max,
            segment_width=segment_width,
            max_concurrent_developers=max_concurrent_developers,
            developer_retries=developer_retries,
            distributed_research=distributed_research,
            max_concurrent_researchers=max_concurrent_researchers,
            research_retries=research_retries,
            research_timeout=research_timeout,
            max_soft_refusals=max_soft_refusals,
            shape_max_depth=shape["max_depth"],
            shape_max_p0=shape["max_p0"],
            shape_p0_max_files=shape["p0_max_files"],
            shape_p0_max_tasks=shape["p0_max_tasks"],
            shape_max_tasks=shape["max_tasks"],
            research_max_jobs=budget["research_max_jobs"],
            research_max_dispatches=budget["research_max_dispatches"],
            research_business_digests=switches["research_business_digests"],
            research_jobs_per_repository=limits["research_jobs_per_repository"],
            design_source_read=switches["design_source_read"],
            merge_module_chain_max=limits["merge_module_chain_max"],
            criteria_per_clause_max=criteria_per_clause_max,
            description_budget_reask=switches["description_budget_reask"],
            tool_failure_limit=limits["tool_failure_limit"],
            held_request_seconds=limits["held_request_seconds"],
            build_recipe=switches["build_recipe"],
            story_floor_s=budget["story_floor_s"],
            integration_floor_s=budget["integration_floor_s"],
            execution_timeout_seconds=execution_timeout_seconds,
            execution_ceiling_seconds=execution_ceiling_seconds,
            aws_region=aws_region,
            models=resolve_models(e, file_config, environment=environment),
            # Both sandbox settings are two-source. The precedence between the *two
            # settings* (container beats image) lives in `roles/sandbox.py`, at the point of use,
            # because it decides behaviour rather than a value.
            sandbox_container=text(SANDBOX_CONTAINER_ENV, "sandbox_container"),
            sandbox_image=text(SANDBOX_IMAGE_ENV, "sandbox_image"),
            sandbox_cache_mount=_cache_mount(text(SANDBOX_CACHE_MOUNT_ENV, "sandbox_cache_mount")),
            mode=mode,  # type: ignore[arg-type]
        )
