"""The files one agent launch exchanges with its container: files, never a socket.

Per launch the host writes `<run>/agents/<agent-id>/input/` and mounts the directory read-write at
`/agent` (`containers.CONTAINER_AGENT_DIR`):

* `task.json` - the node's task in the message envelope `handoffs.node_input_messages` renders, so
  the Agent inside receives the same bytes an Agent node on the host would have;
* `settings.json` - the `Settings` the container needs (`container_settings`: the host's, with the
  paths and switches a container cannot honour rewritten - see that function);
* `ledger.json` - the run ledger's stash (`ledger_subset`: the run id, the mode, the id lists, the
  requirement briefs and the design, the two hand-off stashes the roles read);
* `agent.json` - the `AgentSpec`: kind (`role`, `child`, `researcher`), role, label, attempt, story
  or job.

The container's entry point (`agent_main`) writes back `output.json` (`AgentOutput`: `ok`, the
artifact's model name, the artifact or the failure), `trace.jsonl` (its recorder's events, tailed by
the host) and `usage.json` (its local ledger's per-role counters); `research/` is the file broker's
directory. Everything here is pure: reading and writing JSON under one directory, no process.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent.config import RoleModel, Settings, role_slice
from autonomous_agent.containers import CONTAINER_LOREKEEPER_PYTHON
from autonomous_agent.handoffs import node_input_messages
from autonomous_agent.ledger import RunLedger

INPUT_DIR = "input"
TASK_FILE = "task.json"
SETTINGS_FILE = "settings.json"
LEDGER_FILE = "ledger.json"
SPEC_FILE = "agent.json"
OUTPUT_FILE = "output.json"
TRACE_FILE = "trace.jsonl"
USAGE_FILE = "usage.json"
#: The operator's overlay as it travels: `project_config.forwardable`'s answer, written into
#: the input directory by the dispatcher and named by `AA_CONFIG` where the agent runs.
OPERATOR_FILE = "operator.json"
#: The container's stderr tail, written by the host after every exit: it holds the leaf of a
#: failure that `output.json` wraps.
STDERR_FILE = "stderr.txt"
RESEARCH_DIR = "research"

KIND_ROLE = "role"
KIND_CHILD = "child"
KIND_RESEARCHER = "researcher"
#: The test preflight: a Developer *instance* with a narrower task - run the workspace's tests once
#: before anyone changes it - launched beside the authoring roles in the Developer's image, so a
#: kind of its own the way a child and a researcher are.
KIND_PREFLIGHT = "preflight"
KINDS: tuple[str, ...] = (KIND_ROLE, KIND_CHILD, KIND_RESEARCHER, KIND_PREFLIGHT)

#: The ledger keys a container is handed: identity, the id lists the gates fill, and the two stashes
#: the roles read (`nodes/req_gate.REQUIREMENTS_KEY`, `nodes/design_gate.DESIGN_KEY` - spelled here
#: rather than imported so this leaf imports no node).
LEDGER_STASH_KEYS: tuple[str, ...] = (
    "run_id",
    "mode",
    "implement_code",
    "started_at",
    "requirement_ids",
    "story_ids",
    "task_ids",
    "models_by_role",
    "requirements",
    "design",
    "delivery",
    #: The run's space ids (`grounding/run_spaces.RUN_SPACES_KEY`), so a contained
    #: researcher's `search_code` default and every contained role read the list the host resolved.
    "run_spaces",
    #: The workspace's build roots (`guardrails/hooks.BUILD_ROOTS_KEY`), resolved
    #: where the tree was readable, so a guard that cannot see the workspace reads the list.
    "build_roots",
    #: The scope record of the requirements gate (`nodes/scope.SCOPE_KEY`). The Architect's sketch
    #: reads it for its scope rounds, contained or not.
    "scope",
    #: The names the pre-fetched blast-radius pages call affected
    #: (`grounding/prefetch.REACH_AFFECTED_KEY`) - the names only, never the pre-fetch record -
    #: for the order of the design role's one look at its finished design.
    "reach_affected",
    #: What the test preflight measured per build or test selection
    #: (`run_durations.RUN_DURATIONS_KEY`), so a contained or hosted Developer session's shell
    #: bounds a first run of a selection the preflight completed.
    "selection_durations",
    #: The accepted sketch and the finished detail batches of a design launch
    #: that a model-service error ended (`nodes/stage_keep.KEPT_KEY`), read by the host from the
    #: failed launch's agent directory; present only while that stage is tried once more.
    "stage_kept",
)
#: Where the container's own ledger points (relative to `/agent`).
AGENT_RUNS_SUBDIR = "runs"
AGENT_ARTIFACTS_SUBDIR = "artifacts"


@dataclass(frozen=True)
class AgentSpec:
    """One launch: what kind of agent, for which role, under which label and attempt."""

    kind: str
    role: str
    label: str
    attempt: int = 1
    story: str | None = None
    job: int | None = None
    of: int | None = None
    image: str = ""
    timeout_s: int | None = None
    #: A story child's build scope - its story's `writes_under`; `None` for every other kind and
    #: for a child whose launch carries no scope.
    scope: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.scope is not None and not isinstance(self.scope, tuple):
            object.__setattr__(self, "scope", tuple(str(s) for s in self.scope))
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.kind == KIND_CHILD and not self.story:
            raise ValueError("a child names its story")
        if self.kind == KIND_RESEARCHER and self.job is None:
            raise ValueError("a researcher names its job")
        if self.attempt < 1:
            raise ValueError("attempt counts from 1")

    @property
    def ident(self) -> str:
        """The id part of the container name: the story, `<role>-<job>`, `<role>-preflight`, the label's
        slice for a role run under one (`developer[integration]` -> `integration`), or the role."""
        if self.kind == KIND_CHILD:
            return str(self.story)
        if self.kind == KIND_RESEARCHER:
            return f"{self.role}-{self.job}"
        if self.kind == KIND_PREFLIGHT:
            return f"{self.role}-preflight"
        return role_slice(self.label) or self.role

    def to_json(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        if self.scope is not None:
            data["scope"] = list(self.scope)
        return data

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> AgentSpec:
        known = {f.name for f in dataclasses.fields(cls)}
        fields: dict[str, Any] = {k: v for k, v in data.items() if k in known}
        return cls(**fields)


@dataclass(frozen=True)
class AgentOutput:
    """What the container wrote back: the artifact as JSON (validated again on the host against the
    kind's model), or the failure in words. `model` is the artifact's class name."""

    ok: bool
    model: str = ""
    artifact: dict[str, Any] | None = None
    failure: str = ""
    #: The message text when the agent answered in prose rather than through the output tool: the
    #: host rebuilds the in-process `AgentResult` from it, so the gate's parser gets the same input.
    text: str = ""
    #: The failure's class beside its words - `{class, error_name, status_code}`
    #: (`roles.retry.failure_record`), `None` on success and in an output that carries none,
    #: where the host falls back to the text.
    failure_record: dict[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> AgentOutput:
        return cls(
            ok=bool(data.get("ok", False)),
            model=str(data.get("model", "")),
            artifact=data.get("artifact") if isinstance(data.get("artifact"), dict) else None,
            failure=str(data.get("failure", "")),
            text=str(data.get("text", "")),
            failure_record=(
                dict(data["failure_record"])
                if isinstance(data.get("failure_record"), dict)
                else None
            ),
        )


@dataclass(frozen=True)
class AgentInput:
    spec: AgentSpec
    task: list[dict[str, Any]]
    settings: Settings
    ledger_stash: dict[str, Any] = field(default_factory=dict)


def settings_to_json(settings: Settings) -> dict[str, Any]:
    """A `Settings` as JSON: paths as strings, `RoleModel`s as objects, mappings as dicts."""
    data = dataclasses.asdict(settings)
    for key in ("lorekeeper_python", "runs_dir", "artifacts_dir"):
        data[key] = str(data[key])
    data["role_images"] = dict(settings.role_images)
    data["maven_overrides"] = dict(settings.maven_overrides)
    return data


def settings_from_json(data: Mapping[str, Any]) -> Settings:
    """The inverse of `settings_to_json`; unknown keys are refused, so the two cannot drift silently."""
    names = {f.name for f in dataclasses.fields(Settings)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"settings.json carries unknown keys {sorted(unknown)}")
    kwargs: dict[str, Any] = dict(data)
    for key in ("lorekeeper_python", "runs_dir", "artifacts_dir"):
        if key in kwargs:
            kwargs[key] = Path(kwargs[key])
    kwargs["models"] = {
        role: RoleModel(**model) for role, model in (kwargs.get("models") or {}).items()
    }
    return Settings(**kwargs)


def container_settings(
    settings: Settings,
    *,
    agent_dir: Path | None = None,
    maven_cache_dir: Path | None = None,
) -> Settings:
    """The `Settings` a container runs under: the host's, with what a container cannot honour rewritten.

    `lorekeeper_python` is the in-image server's interpreter; `runs_dir`/`artifacts_dir` sit under
    `/agent`; the host sandbox settings are unset (the Developer's shell is local inside its image);
    `contained_roles` is off (nothing inside a container launches containers); `fan_out_developers` is
    off (a child *is* one Developer, and the dispatcher scheduling children stays on the host).
    Everything else - the models, the segment switch and batch, the research switch and caps, the
    context bound, the mode, the budget - is the host's, so the agent inside is built exactly as it
    would have been on the host.

    The shared-mount variant: with `agent_dir` given - the agent's directory on the shared mount,
    `/mnt/aa/runs/<run>/agents/<id>` - `runs_dir` and `artifacts_dir` sit under it instead of
    `/agent`, and `maven_cache_dir` is exactly as given (the host's path names nothing in a
    session; `None` when the caller has none), the same switches off. `write_agent_input` calls
    without `agent_dir`, so the docker backend never sees the variant. A `maven_cache_dir` without
    an `agent_dir` is refused rather than silently ignored.
    """
    if agent_dir is None:
        if maven_cache_dir is not None:
            raise ValueError("maven_cache_dir is part of the EFS variant: give agent_dir with it")
        base = Path("/agent")
    elif not agent_dir.is_absolute():
        raise ValueError(f"agent_dir must be absolute on the shared mount, got {agent_dir}")
    else:
        base = agent_dir
    rewritten: dict[str, Any] = {
        "lorekeeper_python": Path(CONTAINER_LOREKEEPER_PYTHON),
        "runs_dir": base / AGENT_RUNS_SUBDIR,
        "artifacts_dir": base / AGENT_ARTIFACTS_SUBDIR,
        "sandbox_container": None,
        "sandbox_image": None,
        "sandbox_cache_mount": None,
        "contained_roles": False,
        "fan_out_developers": False,
    }
    if agent_dir is not None:
        rewritten["maven_cache_dir"] = maven_cache_dir
    return dataclasses.replace(settings, **rewritten)


def ledger_subset(ledger: RunLedger) -> dict[str, Any]:
    """The `LEDGER_STASH_KEYS` present in `ledger`, JSON-checked (a value that is not JSON is dropped
    rather than failing the launch - the stash is guidance, and every reader of it never raises)."""
    out: dict[str, Any] = {}
    for key in LEDGER_STASH_KEYS:
        if key not in ledger:
            continue
        try:
            json.dumps(ledger[key])
        except TypeError, ValueError:
            continue
        out[key] = ledger[key]
    return out


def write_agent_input(
    agent_dir: Path, *, spec: AgentSpec, task: Any, settings: Settings, ledger: RunLedger
) -> Path:
    """Write the four input files; returns the input directory. Creates `agent_dir` and `research/`."""
    inp = agent_dir / INPUT_DIR
    inp.mkdir(parents=True, exist_ok=True)
    (agent_dir / RESEARCH_DIR).mkdir(exist_ok=True)
    _dump(inp / TASK_FILE, node_input_messages(task))
    _dump(inp / SETTINGS_FILE, settings_to_json(container_settings(settings)))
    _dump(inp / LEDGER_FILE, ledger_subset(ledger))
    _dump(inp / SPEC_FILE, spec.to_json())
    # A design role without the workspace is handed the host's reading of it (the start
    # repository, the run's surfaces). Imported here: the module reads the gate's own helpers.
    from autonomous_agent.grounding import handed_layout

    handed_layout.write_for(agent_dir, spec, settings, ledger)
    return inp


def read_agent_input(agent_dir: Path) -> AgentInput:
    inp = agent_dir / INPUT_DIR
    spec = AgentSpec.from_json(_load(inp / SPEC_FILE))
    task = _load(inp / TASK_FILE)
    if not isinstance(task, list):
        raise ValueError(  # noqa: TRY004 - malformed input data, not a bad argument
            f"{TASK_FILE} must hold a list of messages"
        )
    settings = settings_from_json(_load(inp / SETTINGS_FILE))
    stash = _load(inp / LEDGER_FILE)
    return AgentInput(
        spec=spec,
        task=task,
        settings=settings,
        ledger_stash=stash if isinstance(stash, dict) else {},
    )


def write_agent_output(agent_dir: Path, output: AgentOutput) -> Path:
    """Atomic: written beside, then renamed, so a host tailing the directory never reads a half file."""
    target = agent_dir / OUTPUT_FILE
    tmp = agent_dir / (OUTPUT_FILE + ".tmp")
    tmp.write_text(json.dumps(output.to_json(), indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def read_agent_output(agent_dir: Path) -> AgentOutput | None:
    """The container's `output.json`, or `None` when absent or unreadable - the caller's failure path."""
    path = agent_dir / OUTPUT_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    if not isinstance(data, dict):
        return None
    return AgentOutput.from_json(data)


def _dump(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
