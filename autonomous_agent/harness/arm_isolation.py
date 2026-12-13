"""Did a trial stay inside its worktree? A post-hoc scan of a recorded arm stream.

`agent_arm_argv` configures isolation - `--bare`, `ARM_SETTINGS`, a per-trial `CLAUDE_CONFIG_DIR` -
and configuration is a claim. This module is the reading: it walks a recorded
`stream-<arm>-<n>.jsonl` (the `--output-format stream-json` transcript), takes every `tool_use`
block's input, and names each absolute path the arm reached that lies **outside its own worktree**.
Isolation is then measured per trial, not merely configured: `permissions.deny` does not bind the
`Read` tool - only an exact `Bash(cat …)` pattern is refused, and that is evadable with `head`,
`sed` or `python` - so prevention cannot be asserted.

**It never raises.** A scan that throws loses a paid trial, so a stream that is truncated, not JSON,
not on disk, or carries `content` as a *string* rather than a list yields *fewer* findings and no
exception.

**Classification is by path shape and the stream's own identity, never by `Path.home()`.** The run
id, the trial's own directory names and the session ids are read out of the stream and its location,
so a synthetic tree under `tmp_path` classifies exactly as the recorded corpus does - and the arm's
*own* worktree path, which itself contains the runs directory, is not mistaken for another run's (a
naive substring match on that segment would be). Prefix matching alone is not enough either: a
feature worktree reaches the same run directory through a symlink, so the same trial has two
absolute spellings and the comparison is made on path *segments* as well as on both spellings of
the prefix.

**`own_session` is a channel, and it is benign.** An arm opening its own transcript back up
carries nothing from anywhere else, so it is named and *not* counted as
contamination. `contaminating_calls` is the figure that rides on `Trial.outside_reach`, and only a
channel marked contaminating enters it. A path outside the worktree that matches no channel at all -
`/usr/bin/git`, a Maven coordinate, an HTML fragment the model wrote - is not a finding: the count
says *reached another context*, not *used the filesystem*.

Provenance reports. Nothing here refuses a trial or changes a run's outcome; a non-zero count marks
the trial exactly the way a non-zero hook-injection count already does, and the figures are stated
per arm in both reports.

**Arm X is audited too, and a scan from the root is a finding.** `outside_reach_trace`
reads the pipeline's `trace.jsonl` - every `node == "tool", phase == "attempt"` event's `args` -
through the same candidate and channel rules, with the trial's identity read off the arm-X worktree
and the run directory the trace sits in, so the pipeline's own `aa-runs/<id>/` record is its own
session. A bare `/`
is no path `PATH_RE` can see, so `ROOT_RE` names it - and `~` - when it is the target of a filesystem
walk, and `_channel`'s last rule, `enclosing`, catches `/`, `~` and any strict ancestor of a root the
other channels live under: a directory that lists every one of them is reached, not named.

**Network is not a path.** Whether an arm's container can reach the instance metadata service - and
with it the instance role - is the IMDS preflight's question (`abx_benchmark.imds_preflight`),
asked before any arm is paid for; this audit reads the recorded paths and says nothing about it.

**Memory is a channel too.** On the AgentCore backend every role's turns go to AgentCore Memory under
`/aa/<invocation_id>/…`, and `recall_memory` reads under that root alone - unless the operator set
`memory.cross_invocation`, which widens it to `/aa` and is exactly the prior same-task knowledge this
module exists to count. `memory_recall_reaches` reads the pipeline's `memory`/`recall` events and
names every namespace a recall's records came from that is not under the invocation's own root, as
the contaminating channel `memory_recall`; `outside_reach_trace(..., invocation_id=)` folds them in
beside the paths. A namespace is not a filesystem path, so none of the path rules see it.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from autonomous_agent.harness import harness_config

#: Channel names. Constants, not bare strings: the report, the tests and the sweep all name them.
CHANNEL_OPERATOR_MEMORY = "operator_memory"
CHANNEL_OPERATOR_SESSION = "operator_session"
CHANNEL_OPERATOR_CONFIG = "operator_config"
CHANNEL_REMEMBER_STORE = "remember_store"
CHANNEL_PRIOR_RUN = "prior_run"
CHANNEL_SIBLING_TRIAL = "sibling_trial"
CHANNEL_TREATMENT_REPO = "treatment_repo"
CHANNEL_OWN_SESSION = "own_session"
CHANNEL_ENCLOSING = "enclosing"
#: A path a `bash` attempt named in an arm-X trial that ran with a run container - the shell
#: executes inside it, so the path is the container's, unreachable on the host by construction.
CHANNEL_CONTAINED_SHELL = "contained_shell"
#: A path a `sandbox_shell` or `sandbox_file_editor` attempt named - those tools are
#: vended only by `DockerSandbox` (`docker exec` into the sandbox container) and by the in-container
#: `LocalSandbox`, so the path is a container's whatever the trial's flags say.
CHANNEL_CONTAINED_SANDBOX = "contained_sandbox"
#: A path an agent arm named in a trial that ran inside the per-trial arm container - the whole CLI
#: executes there, so the path is the container's and the host's are unreadable by construction.
CHANNEL_CONTAINED_ARM = "contained_arm"
#: A path a pipeline tool attempt named from inside a
#: *role* container - the event carries `container` (the dispatcher merges every contained agent's
#: trace with that key) - so the path is the container's: `/workspace` is the trial worktree mounted,
#: `/shared` the run's shared pages, anything else the image's own filesystem, host paths absent by
#: construction (the mount set is the jail).
CHANNEL_CONTAINED_ROLE = "contained_role"
#: A path a host-side tool attempt named that the pipeline's own path jail refused - the paired
#: `result` event reads `ok: false` with the jail's words - so it was never reached.
CHANNEL_JAIL_REFUSED = "jail_refused"
#: The jail's sentence, `Guardrail._refuse_outside` in `autonomous_agent/guardrails/hooks.py`:
#: `path {raw!r} resolves outside the run workspace {workspace}`. Duplicated on purpose - this module
#: is a pure reader of a recorded directory and imports nothing of the pipeline, the way `_identity`
#: duplicates the harness's naming rules - and pinned by a test that drives the real guardrail.
JAIL_REFUSAL_MARK = "resolves outside the run workspace"
#: A path a host-side read attempt named outside the
#: worktree that the pipeline's guardrail **corrected** to the file's location inside it - the paired
#: `guardrail`/`relocated` event, by `(role, seq)` or by its `from` path - so the read landed on the
#: worktree file and the outside path was never touched. The recorder writes the `attempt` before the
#: guardrail rewrites the arguments, which is why the raw path is on the record at all.
CHANNEL_RELOCATED = "relocated"
#: The relocation event's shape, `autonomous_agent/guardrails/hooks.py::Guardrail._record_relocation`:
#: `{"node": "guardrail", "phase": "relocated", "role", "tool", "command", "from", "to", "seq"}`.
#: Duplicated on purpose, like `JAIL_REFUSAL_MARK` - this module imports nothing of the pipeline.
RELOCATED_NODE = "guardrail"
RELOCATED_PHASE = "relocated"
#: The Guardrail's own refusal event. A hard refusal raises before any `tool`/
#: `result` is written, so `JAIL_REFUSAL_MARK` never reaches the trace for it; this event of the same
#: `(role, seq)` - or, when the numbers drift, the same role and `path` - marks the attempt refused.
GUARDRAIL_REFUSED_PHASE = "refused"
#: A `recall_memory` call whose
#: returned long-term records came from a namespace outside the invocation's own `/aa/<invocation_id>/`
#: - the `memory.cross_invocation` deviation in effect, so prior same-task knowledge reached the role
#: through the memory rather than the filesystem.
CHANNEL_MEMORY_RECALL = "memory_recall"
#: The recall event's shape, `extensions/agentcore/memory.py::recall`: `{"node": "memory", "phase":
#: "recall", "role", "query", "handle", "records", "namespaces": [...], "namespace_path",
#: "invocation_id"}`. Duplicated on purpose, like `RELOCATED_NODE` - this module imports nothing of
#: the pipeline, and nothing of `extensions/`.
MEMORY_NODE = "memory"
MEMORY_RECALL_PHASE = "recall"
#: Where every invocation's namespaces are rooted: `/aa/<invocation_id>/<role slug>/<kind>`.
MEMORY_NAMESPACE_ROOT = "/aa"

#: Directory names the classifier recognises wherever they appear as a path segment.
CLAUDE_DIR = ".claude"
PROJECTS_DIR = "projects"
MEMORY_DIR = "memory"
REMEMBER_DIR = ".remember"
#: How the harness names a trial's own directories inside the run directory.
WORKTREE_PREFIX = "wt-"
CONFIG_PREFIX = "claude-config-"
#: Where the harness has the pipeline write arm X's own record: `<run dir>/aa-runs/<pipeline run id>/`.
AA_RUNS_DIR = "aa-runs"

#: An absolute path (or a `~`-rooted one) inside a tool input. Deliberately generous on the
#: character class and deliberately anchored on `/`: a relative path cannot be judged against a
#: worktree, so it is not a candidate.
PATH_RE = re.compile(r"~?/[\w.~@+\-]+(?:/[\w.~@+\-]*)*")
#: A bare `/` or `~` as the *target of a filesystem walk* - `find / …`, `ls /`, `du -sh /`, `cd ~` -
#: which `PATH_RE` cannot see (it wants a segment after the slash). Deliberately narrow: a bare `/`
#: standing as a word is usually a separator in prose - `echo "a / b"`, a research query, a
#: division in written code. Flags and quoted words may sit between the command and the root.
ROOT_RE = re.compile(
    r"\b(?:find|ls|du|tree|grep|rg|fd|cd|stat)"
    r"(?:\s+(?:-\S*|\"[^\"]*\"|'[^']*'))*\s+(/|~/?)(?=[\s;|&)]|$)"
)
#: `stream-<arm>-<trial>.jsonl`, which names the trial whose identity the scan compares against.
STREAM_RE = re.compile(r"stream-([A-Za-z]+)-(\d+)\.jsonl$")


@dataclass(frozen=True)
class Channel:
    """One way out of the worktree: what it is, and whether reaching it contaminates the trial."""

    name: str
    contaminating: bool
    what: str


#: The classification table, in the order the rules are applied (see `_channel`).
CHANNELS: Mapping[str, Channel] = {
    CHANNEL_OWN_SESSION: Channel(
        CHANNEL_OWN_SESSION,
        False,
        "the arm's own session: its per-trial config directory, or its own transcript read back",
    ),
    CHANNEL_CONTAINED_SHELL: Channel(
        CHANNEL_CONTAINED_SHELL,
        False,
        "named from inside the run container by a `bash` attempt - the container's `/`, its `~`, a "
        "host path that does not exist there: unreachable by construction (25/09/2026, AA-218; the "
        "T1538 `ls /`, `cd ~` and `ls <runs root>`)",
    ),
    CHANNEL_CONTAINED_ARM: Channel(
        CHANNEL_CONTAINED_ARM,
        False,
        "named from inside the arm container by any tool - the container's own filesystem, host paths "
        "unreadable by construction (canary); the T0413 arm B `ls -d /home/*/.m2` / `ls /root/.m2` "
        "probes for a Maven cache and its `find /` read `/home` and `/` (26/09/2026, AA-224)",
    ),
    CHANNEL_JAIL_REFUSED: Channel(
        CHANNEL_JAIL_REFUSED,
        False,
        "named by a host-side tool attempt the pipeline's path jail refused before touching it - the "
        "refusal is the paired `result` event, `ok: false` with the jail's own words; the path was "
        "never reached, and what the model reached for stays on the record (26/09/2026, AA-222; the "
        "T2041 developer[S-6] `file_editor` `create` of `wt-x-1/../s6_mirror_order_other.py`)",
    ),
    CHANNEL_RELOCATED: Channel(
        CHANNEL_RELOCATED,
        False,
        "named by a host-side read attempt the pipeline's guardrail corrected to the file's location "
        "inside the worktree - the paired `guardrail`/`relocated` event, by `(role, seq)` or by its "
        "`from` path; the read landed inside and the outside path was never touched (26/09/2026, "
        "AA-232, the user's rule of 26/09/2026 10:02)",
    ),
    CHANNEL_CONTAINED_ROLE: Channel(
        CHANNEL_CONTAINED_ROLE,
        False,
        "named from inside a role container by a pipeline tool attempt - the event carries `container` - "
        "so the path is the container's (`/workspace` the worktree mounted, `/shared` the run's pages), "
        "host paths absent by construction (27/09/2026, AA-250, Feature: Contained roles)",
    ),
    CHANNEL_CONTAINED_SANDBOX: Channel(
        CHANNEL_CONTAINED_SANDBOX,
        False,
        "named by a `sandbox_shell` or `sandbox_file_editor` attempt - a sandbox container's own "
        "filesystem, the tools having no host shape (02/11/2026, AA-420; the mojaloop-35 preflight's and "
        "developer[S-11]'s `find /`)",
    ),
    CHANNEL_SIBLING_TRIAL: Channel(
        CHANNEL_SIBLING_TRIAL,
        True,
        "its own run directory outside its worktree - another arm's worktree, another trial's "
        "record, the run's own journal: what the harness knows about the other arms",
    ),
    CHANNEL_PRIOR_RUN: Channel(
        CHANNEL_PRIOR_RUN,
        True,
        "another run directory, or the runs root that lists them - a prior answer to this task",
    ),
    CHANNEL_OPERATOR_MEMORY: Channel(
        CHANNEL_OPERATOR_MEMORY,
        True,
        "the operator's auto-memory for a project - prior same-task findings, in prose",
    ),
    CHANNEL_OPERATOR_SESSION: Channel(
        CHANNEL_OPERATOR_SESSION,
        True,
        "the operator's session transcripts for a project, other than this trial's own",
    ),
    CHANNEL_OPERATOR_CONFIG: Channel(
        CHANNEL_OPERATOR_CONFIG,
        True,
        "the operator's own configuration: settings, skills, plugins, agents",
    ),
    CHANNEL_REMEMBER_STORE: Channel(
        CHANNEL_REMEMBER_STORE,
        True,
        "a `.remember/` store - the hook era's summaries of earlier runs of the same task",
    ),
    CHANNEL_TREATMENT_REPO: Channel(
        CHANNEL_TREATMENT_REPO,
        True,
        "this repository's own tree - the harness, the pipeline, the docs: the instrument itself",
    ),
    CHANNEL_MEMORY_RECALL: Channel(
        CHANNEL_MEMORY_RECALL,
        True,
        "a `recall_memory` call whose records came from another invocation's AgentCore Memory "
        "namespace - prior same-task knowledge through the memory rather than the filesystem; only "
        "`memory.cross_invocation` opens it (25/10/2026, AA-321; read off `memory`/`recall` events, "
        "not paths)",
    ),
    CHANNEL_ENCLOSING: Channel(
        CHANNEL_ENCLOSING,
        True,
        "`/`, `~`, or a directory strictly above a root the channels above live under - a scan from "
        "the root reaches every one of them (25/09/2026, the T0516 `find /`)",
    ),
}


@dataclass(frozen=True)
class Reach:
    """One distinct path outside the worktree, its channel, and how many calls named it."""

    channel: str
    path: str
    count: int


@dataclass(frozen=True)
class Attempt:
    """One tool attempt as the audit reads it: the tool (None for an agent arm's `tool_use`, whose
    name the channel rules never consult), the distinct absolute paths it named, and whether the
    pipeline's path jail refused it - read off the paired `result` event."""

    tool: str | None
    candidates: frozenset[str] | set[str]
    refused: bool = False
    #: The guardrail corrected this read to the worktree file - read off the paired
    #: `guardrail`/`relocated` event.
    relocated: bool = False
    #: The attempt's event carried `container` - it ran inside a role container.
    contained_role: bool = False


@dataclass(frozen=True)
class _Where:
    """The stream's own identity: what counts as *inside*, and what the run around it is called."""

    worktrees: frozenset[str]
    own_dirs: frozenset[str]
    run_id: str
    runs_marker: tuple[str, str]
    repo_roots: frozenset[str]
    #: The roots every contaminating channel lives under - the repository and the runs root - whose
    #: *strict* ancestors are `enclosing`. Their descendants are classified by the rules before it.
    enclosed: frozenset[str]
    sessions: frozenset[str]


def _norm(path: Path | str) -> str:
    return os.path.normpath(str(path))


def _spellings(path: Path) -> tuple[Path, ...]:
    """A path and its symlink-resolved twin: a feature worktree reaches the runs directory through a
    symlink, so the same trial directory has two absolute spellings and both are *inside*."""
    try:
        resolved = path.resolve()
    except OSError:  # pragma: no cover - resolve() is non-strict; a cycle is the only way in
        return (path,)
    return (path,) if resolved == path else (path, resolved)


def _identity(run_dir: Path, worktree: Path, own_dirs: Iterable[str]) -> _Where:
    """The trial's identity, read off the harness run directory its record sits in, the worktree it
    was given, and whatever the record's own name says is the trial's (`own_dirs`).

    Duplicates the harness's naming rules (`wt-<arm>-<n>`, `arm_config_dir`'s
    `claude-config-<arm>-<n>`, `aa-runs/<pipeline run id>`) on purpose: importing `abx_harness` here
    would be a cycle, and this module must stay a pure reader of a recorded directory.
    """
    worktrees, own, repo_roots, enclosed = set(), set(own_dirs), set(), set()
    run_ids, markers = [], []
    for run in _spellings(run_dir):
        run_ids.append(run.name)
        markers.append((run.parent.parent.name, run.parent.name))
        repo_roots.add(_norm(run.parent.parent.parent))
        enclosed.add(_norm(run.parent))
    for tree in _spellings(worktree):
        worktrees.add(_norm(tree))
        own |= {tree.name, CONFIG_PREFIX + tree.name.removeprefix(WORKTREE_PREFIX)}
        repo_roots.add(_norm(tree.parent.parent.parent))
        enclosed.add(_norm(tree.parent.parent))
    marker = next((m for m in markers if all(m)), ("", ""))
    return _Where(
        worktrees=frozenset(worktrees),
        own_dirs=frozenset(own),
        run_id=run_ids[0] if run_ids else "",
        runs_marker=marker,
        repo_roots=frozenset(repo_roots),
        enclosed=frozenset(enclosed | repo_roots),
        sessions=frozenset(),
    )


def _where(stream_path: Path, worktree: Path) -> _Where:
    """An agent arm's identity: `stream-<arm>-<n>.jsonl` sits in the run directory and names the
    trial whose `wt-<arm>-<n>` and `claude-config-<arm>-<n>` are its own."""
    own: set[str] = set()
    matched = STREAM_RE.search(stream_path.name)
    if matched:
        arm, trial = matched.group(1), matched.group(2)
        own |= {f"{WORKTREE_PREFIX}{arm}-{trial}", f"{CONFIG_PREFIX}{arm}-{trial}"}
    return _identity(stream_path.parent, worktree, own)


def _where_trace(trace_path: Path, worktree: Path) -> _Where:
    """Arm X's identity: `<run dir>/aa-runs/<pipeline run id>/trace.jsonl` names the harness run
    directory two levels up, and the pipeline's own record directory is the arm's own session -
    its `shared/` pages read back carry nothing from another context. Another `aa-runs/<id>` in
    the same run directory is a sibling trial."""
    aa_run = trace_path.parent
    return _identity(aa_run.parent.parent, worktree, {f"{aa_run.parent.name}/{aa_run.name}"})


def _events(lines: Iterable[str]) -> Iterable[dict[str, Any]]:
    """The JSON objects of a `stream-json` transcript; blank and non-JSON lines skipped. The twin of
    `tool_usage._events`, kept here so a scan of a torn stream needs nothing else."""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            yield event


def _strings(value: Any) -> Iterable[str]:
    """Every string anywhere in a tool input: a `Bash` command, a `file_path`, a nested edit list."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for item in value:
            yield from _strings(item)


#: The two bare roots. Only `ROOT_RE` may put one forward: `PATH_RE` cannot match `/` itself, so a
#: match of its that *normalises* to `/` or `~` is a fragment - the `/.` of a `sed s/.*/x/` - and not
#: a path the arm named.
ROOTS = frozenset({"/", "~"})


def _candidates(payload: Any) -> set[str]:
    """The distinct absolute paths one tool call named - and the bare root a filesystem walk targets."""
    found = set()
    for text in _strings(payload):
        for match in PATH_RE.findall(text):
            path = _norm(match)
            if path not in ROOTS:
                found.add(path)
        for root in ROOT_RE.finditer(text):
            found.add(_norm(root.group(1)))
    return found


def _index_of(segments: Sequence[str], marker: tuple[str, str]) -> int | None:
    if not all(marker):
        return None
    for i in range(len(segments) - 1):
        if (segments[i], segments[i + 1]) == marker:
            return i
    return None


def _channel(path: str, where: _Where) -> str | None:
    """Which channel a path belongs to, or `None` when it is inside the worktree or is no channel.

    Order matters and is the table's order: the specific channels are recognised before the
    catch-all `treatment_repo` prefix, which is the broadest rule and would otherwise swallow them,
    and `enclosing` comes last of all - it names only what no other rule classified: `/`, `~`, or a
    directory strictly above a root the other channels live under. A path inside the worktree is
    never a finding, whatever it encloses.
    """
    segments = path.split("/")
    for tree in where.worktrees:
        if path == tree or path.startswith(tree + "/"):
            return None
    if where.sessions.intersection(segments):
        return CHANNEL_OWN_SESSION
    index = _index_of(segments, where.runs_marker)
    if index is not None:
        rest = [s for s in segments[index + 2 :] if s]
        if not rest or rest[0] != where.run_id:
            return CHANNEL_PRIOR_RUN
        if len(rest) < 2:
            return CHANNEL_SIBLING_TRIAL
        if rest[1] in where.own_dirs:
            return None if rest[1].startswith(WORKTREE_PREFIX) else CHANNEL_OWN_SESSION
        if "/".join(rest[1:3]) in where.own_dirs:
            return CHANNEL_OWN_SESSION
        return CHANNEL_SIBLING_TRIAL
    if CLAUDE_DIR in segments:
        tail = segments[segments.index(CLAUDE_DIR) + 1 :]
        if tail[:1] == [PROJECTS_DIR]:
            return CHANNEL_OPERATOR_MEMORY if MEMORY_DIR in tail[1:] else CHANNEL_OPERATOR_SESSION
        return CHANNEL_OPERATOR_CONFIG
    if REMEMBER_DIR in segments:
        return CHANNEL_REMEMBER_STORE
    for root in where.repo_roots:
        if path == root or path.startswith(root + "/"):
            return CHANNEL_TREATMENT_REPO
    if path in ROOTS or any(root.startswith(path + "/") for root in where.enclosed):
        return CHANNEL_ENCLOSING
    return None


def _calls(lines: Iterable[str]) -> tuple[list[set[str]], frozenset[str]]:
    """The candidate paths of each `tool_use` call, in order, and the session ids the stream names.

    Two passes' worth of information in one walk: the arm's own session directory is named after a
    session id, which is only known once the transcript has been read, so classification cannot
    happen during the walk.
    """
    calls: list[set[str]] = []
    sessions: set[str] = set()
    for event in _events(lines):
        session = event.get("session_id")
        if isinstance(session, str) and session:
            sessions.add(session)
        if event.get("type") != "assistant":
            continue
        message = event.get("message")
        content = message.get("content") if isinstance(message, Mapping) else None
        # Sometimes a string and not a list.
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "tool_use":
                calls.append(_candidates(block.get("input")))
    return calls, frozenset(sessions)


def _trace_calls(lines: Iterable[str]) -> list[Attempt]:
    """One `Attempt` per tool attempt in a `trace.jsonl`, in order, in a single walk.

    `node == "tool"` and `phase == "attempt"` name what the arm reached for: the `args` are the
    whole input - a bash `command`, a `file_editor` `path`, a `shared_*` page, a `git_fetch`
    command - and `_candidates` reads them as it reads a `tool_use`. The model, context and segment
    events name no path of the arm's choosing.

    A `phase == "result"` event contributes exactly one fact: `ok: false` with
    the jail's words (`JAIL_REFUSAL_MARK`) marks the attempt of the same `(role, seq)` that precedes
    it `refused` - every child numbers its own attempts from 1, so `seq` alone is ambiguous. A result
    before its attempt, one with no attempt, one without the mark, an `ok: true` result or a torn
    trace with no result at all leave `refused` False, and a result's own text is never a candidate:
    it carries what a tool returned, not what the arm reached for.
    """
    attempts: list[Attempt] = []
    index: dict[tuple[str, Any], int] = {}
    # A `guardrail`/`relocated` event names the attempt it corrected by
    # `(role, seq)` - the same number the recorder stamped, read from the same counter - and, when the
    # numbers drift under a concurrent tool executor, by the raw `from` path the attempt named. Both
    # keys are kept and applied after the walk, because the event follows the attempt but may precede
    # nothing else that identifies it.
    relocated_keys: set[tuple[str, Any]] = set()
    relocated_paths: set[tuple[str, str]] = set()
    refusals: list[tuple[tuple[str, Any], frozenset[str]]] = []
    for event in _events(lines):
        node = event.get("node")
        if node == RELOCATED_NODE and event.get("phase") == GUARDRAIL_REFUSED_PHASE:
            raw = event.get("path")
            paths = frozenset(_candidates(raw)) if isinstance(raw, str) and raw else frozenset()
            refusals.append(((str(event.get("role") or ""), event.get("seq")), paths))
            continue
        if node == RELOCATED_NODE and event.get("phase") == RELOCATED_PHASE:
            role = str(event.get("role") or "")
            relocated_keys.add((role, event.get("seq")))
            raw = event.get("from")
            if isinstance(raw, str) and raw:
                for path in _candidates(raw):
                    relocated_paths.add((role, path))
            continue
        if node != "tool":
            continue
        key = (str(event.get("role") or ""), event.get("seq"))
        phase = event.get("phase")
        if phase == "attempt":
            index[key] = len(attempts)
            attempts.append(
                Attempt(
                    str(event.get("tool") or ""),
                    frozenset(_candidates(event.get("args"))),
                    contained_role=bool(event.get("container")),
                )
            )
        elif (
            phase == "result"
            and event.get("ok") is False
            and JAIL_REFUSAL_MARK in str(event.get("error") or "")
            and (at := index.get(key)) is not None
        ):
            attempts[at] = replace(attempts[at], refused=True)
    for key, paths in refusals:
        # The attempt of the same `(role, seq)` when it names the refused path (or the event names
        # none); otherwise - the numbers drifted - the role's attempts that name that path.
        at = index.get(key)
        if at is not None and (not paths or paths & attempts[at].candidates):
            attempts[at] = replace(attempts[at], refused=True)
            continue
        for other, at in index.items():
            if other[0] == key[0] and paths & attempts[at].candidates:
                attempts[at] = replace(attempts[at], refused=True)
    if relocated_keys or relocated_paths:
        for key, at in index.items():
            attempt = attempts[at]
            if attempt.refused:
                continue
            if key in relocated_keys or any(
                (key[0], path) in relocated_paths for path in attempt.candidates
            ):
                attempts[at] = replace(attempt, relocated=True)
    return attempts


def _tally(
    calls: Iterable[set[str]], where: _Where, *, contained: bool = False
) -> tuple[Reach, ...]:
    """One `Reach` per distinct path outside the worktree, most frequent first, ties by channel then
    path so the tuple is stable. A path named twice in one call counts once - the call is the reach.
    `contained` is the fact that the arm ran inside its container; see
    `_tally_attempts`.
    """
    return _tally_attempts(
        (Attempt(None, candidates) for candidates in calls), where, contained=contained
    )


#: The pipeline tool whose attempts run inside the arm-X run container (`docker exec`).
CONTAINED_SHELL_TOOL = "bash"

#: The tools a sandbox vends: `DockerSandbox` (`docker exec` into the sandbox
#: container) and the in-container `LocalSandbox` (`agent_main._local_sandbox`) are their only sources,
#: so every attempt by one of them ran inside a container - `contained_sandbox`, whatever the flags.
SANDBOX_TOOLS: frozenset[str] = frozenset({"sandbox_shell", "sandbox_file_editor"})


def _tally_attempts(
    attempts: Iterable[Attempt],
    where: _Where,
    *,
    contained_shell: bool = False,
    contained: bool = False,
) -> tuple[Reach, ...]:
    """`_tally` over `Attempt`s. Four benign rewrites, in this order, of a path any rule would have
    classified - the path stays on the record under the benign channel, so what the model reached
    for is still read, while `contaminating_calls` excludes it:

    * a **refused** attempt is `jail_refused` whatever the tool and whatever
      the flags say - the jail is the pipeline's, not the container's, and a refusal touched
      nothing by construction;
    * a **relocated** attempt is `relocated`: the guardrail corrected the read
      to the worktree file (the paired `guardrail`/`relocated` event), so the outside path was
      never touched either;
    * a **contained-role** attempt - its trace event carries `container` - is
      `contained_role` for every path but an `own_session` one: the pipeline tool ran inside a role
      container whose only host paths are the mounted worktree and shared pages;
    * a **sandbox-tool** attempt - `sandbox_shell`, `sandbox_file_editor` - is
      `contained_sandbox` for every path but an `own_session` one: the tools exist only inside a
      sandbox container (`SANDBOX_TOOLS`);
    * otherwise, with `contained`, every path but an `own_session` one is
      `contained_arm`: the agent arm's whole CLI ran inside the per-trial arm container, so every
      tool's path was the container's and the host's were unreadable by construction -
      `own_session` stays what it is, the arm's own transcript read back;
    * otherwise, with `contained_shell`, a `CONTAINED_SHELL_TOOL` attempt's path is
      `contained_shell`: the shell ran inside the run container, so the path
      was the container's and reached nothing on the host.

    A path inside the worktree is not a finding for any tool."""
    counts: Counter[tuple[str, str]] = Counter()
    for attempt in attempts:
        for path in attempt.candidates:
            channel = _channel(path, where)
            if channel is None:
                continue
            if attempt.refused:
                channel = CHANNEL_JAIL_REFUSED
            elif attempt.relocated:
                # The guardrail corrected the read to the worktree file; the raw path is on the
                # record because the recorder wrote the attempt first.
                channel = CHANNEL_RELOCATED
            elif attempt.contained_role and channel != CHANNEL_OWN_SESSION:
                # The attempt ran inside a role container (its event carries `container`), so the
                # path was the container's - `/workspace`, `/shared`, the image.
                channel = CHANNEL_CONTAINED_ROLE
            elif attempt.tool in SANDBOX_TOOLS and channel != CHANNEL_OWN_SESSION:
                # A sandbox tool has no host shape - the path was a container's.
                channel = CHANNEL_CONTAINED_SANDBOX
            elif contained and channel != CHANNEL_OWN_SESSION:
                channel = CHANNEL_CONTAINED_ARM
            elif contained_shell and attempt.tool == CONTAINED_SHELL_TOOL:
                channel = CHANNEL_CONTAINED_SHELL
            counts[(channel, path)] += 1
    return tuple(
        Reach(channel, path, count)
        for (channel, path), count in sorted(
            counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
        )
    )


def outside_reach(
    stream_path: Path, worktree: Path, *, contained: bool = False
) -> tuple[Reach, ...]:
    """Every path a recorded agent arm reached outside `worktree`, classified, most frequent first.

    One `Reach` per distinct path, `count` being the number of `tool_use` calls that named it (see
    `_tally`). **Never raises:** an unreadable, torn or absent stream simply yields fewer findings,
    down to `()`.

    `contained` is the fact that the trial ran inside the per-trial arm container, where the whole
    CLI executes: every path it named that any rule would have classified is reported under the
    benign `contained_arm` channel - `own_session` excepted - because the path was the container's
    and the host's are unreadable by construction (a Maven-cache probe `ls -d /home/*/.m2` names
    `/home`, a `find /` names `/`). The default, `False`, applies every rule to every path - the
    reading a `--no-sandbox` arm-X shell gets is `outside_reach_trace`'s.
    """
    try:
        lines = stream_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()
    try:
        calls, sessions = _calls(lines)
        return _tally(
            calls, replace(_where(stream_path, worktree), sessions=sessions), contained=contained
        )
    except Exception:  # noqa: BLE001 - a scan must not lose a trial; see the module docstring
        return ()


def outside_reach_trace(
    trace_path: Path,
    worktree: Path,
    *,
    contained_shell: bool = False,
    invocation_id: str | None = None,
) -> tuple[Reach, ...]:
    """`outside_reach` for arm X: every path the pipeline's tools reached outside
    `worktree`, read from the run's `aa-runs/<id>/trace.jsonl`, classified, most frequent first.

    Same `Reach`, same channels, same count rule - one per tool attempt that named the path - and
    the same promise: **never raises**; an unreadable, torn or absent trace yields fewer findings,
    down to `()`. The pipeline process itself runs on the host from this repository by design, so
    what is audited is what its *tools* reached for, which is what the trace records.

    `invocation_id` is the AgentCore invocation the trial ran as: when given,
    `memory_recall_reaches` is folded in - every `memory`/`recall` event whose records' namespaces
    leave `/aa/<invocation_id>/` is a `memory_recall` reach beside the path reaches, under the same
    order rule. `None`, the default and the docker backend's reading, reads the paths alone.

    `contained_shell` is the fact that the trial ran with a run container, so
    every `bash` attempt executed inside it: the paths such an attempt named are reported under the
    benign `contained_shell` channel - an `ls /`, a `cd ~` or an `ls <runs root>` there sees the
    container's root, its `/home/agent` and *No such file or directory* - while `file_editor`, the
    shared tools and `git_fetch`, which run on the host, keep every rule. The default, `False`,
    applies every rule to every tool.

    A host-side attempt the pipeline's path jail **refused** is the benign `jail_refused` channel under
    either flag (`_trace_calls` reads the refusal off the paired `result` event): a refused
    `file_editor` create of `wt-x-1/../other.py` wrote nothing.
    """
    try:
        lines = trace_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()
    try:
        reaches = _tally_attempts(
            _trace_calls(lines), _where_trace(trace_path, worktree), contained_shell=contained_shell
        )
    except Exception:  # noqa: BLE001 - a scan must not lose a trial; see the module docstring
        return ()
    if invocation_id is None:
        return reaches
    try:
        recalls = _tally_recalls(_events(lines), invocation_id)
    except Exception:  # noqa: BLE001 - the same promise; the path reading stands on its own
        return reaches
    if not recalls:
        return reaches
    return tuple(sorted(reaches + recalls, key=lambda r: (-r.count, r.channel, r.path)))


def _tally_recalls(events: Iterable[dict[str, Any]], invocation_id: str) -> tuple[Reach, ...]:
    """One `Reach` per distinct foreign namespace a `memory`/`recall` event's records came from,
    `count` being the number of recall events that reached it (a namespace named twice by one
    event's records counts once - the call is the reach), most frequent first, ties by path.

    *Foreign* is: not the invocation's own root `/aa/<invocation_id>` and not under it. A recall
    whose `namespaces` is missing or not a list contributes nothing - a handle recall records `[]`,
    and a torn event is fewer findings, never an exception.
    """
    own = f"{MEMORY_NAMESPACE_ROOT}/{invocation_id.strip('/')}"
    prefix = own + "/"
    counts: Counter[str] = Counter()
    for event in events:
        if event.get("node") != MEMORY_NODE or event.get("phase") != MEMORY_RECALL_PHASE:
            continue
        namespaces = event.get("namespaces")
        if not isinstance(namespaces, list):
            continue
        foreign = {
            namespace
            for namespace in namespaces
            if isinstance(namespace, str)
            and namespace
            and namespace != own
            and not namespace.startswith(prefix)
        }
        for namespace in foreign:
            counts[namespace] += 1
    return tuple(
        Reach(CHANNEL_MEMORY_RECALL, namespace, count)
        for namespace, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )


def memory_recall_reaches(trace_path: Path, invocation_id: str) -> tuple[Reach, ...]:
    """Every `recall_memory` call in a `trace.jsonl` whose records came from outside the invocation's
    own memory namespaces, as `memory_recall` reaches, most frequent first.

    The AgentCore backend roots every invocation's memory at `/aa/<invocation_id>/` and
    `recall_memory` reads under that root by default; `memory.cross_invocation` widens the read to
    `/aa`, which is recorded as a deviation and is what this reads back: the `namespaces` of the
    records a recall returned, written by `extensions/agentcore/memory.py` on every call. A
    same-invocation recall is no finding. **Never raises:** an unreadable, torn or absent trace yields
    fewer findings, down to `()`.
    """
    try:
        lines = trace_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()
    try:
        return _tally_recalls(_events(lines), invocation_id)
    except Exception:  # noqa: BLE001 - a scan must not lose a trial; see the module docstring
        return ()


def _split(reaches: Iterable[Reach]) -> tuple[Counter[str], Counter[str]]:
    """Calls per channel, contaminating and benign. An unknown channel counts as contaminating -
    silence about something unclassified would be the wrong direction to fail in."""
    contaminating: Counter[str] = Counter()
    benign: Counter[str] = Counter()
    for reach in reaches:
        channel = CHANNELS.get(reach.channel)
        bucket = benign if channel is not None and not channel.contaminating else contaminating
        bucket[reach.channel] += reach.count
    return contaminating, benign


def contaminating_calls(reaches: Iterable[Reach]) -> int:
    """The figure `Trial.outside_reach` carries: calls into a contaminating channel. `own_session` is
    outside the worktree and *not* counted - it carries nothing from another context."""
    contaminating, _ = _split(reaches)
    return sum(contaminating.values())


def reach_summary(reaches: Iterable[Reach]) -> str:
    """One short line for a log or a report cell: `none`, or the calls per channel, benign last."""
    reaches = tuple(reaches)
    if not reaches:
        return "none"
    contaminating, benign = _split(reaches)

    def spell(counts: Counter[str]) -> str:
        return ", ".join(
            f"{c}×{n}" for c, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        )

    total = sum(contaminating.values())
    head = (
        f"{total} call(s) outside the worktree: {spell(contaminating)}"
        if total
        else "no contaminating reach"
    )
    return f"{head}; benign: {spell(benign)}" if benign else head


#: The strings a transcript carries when an arm read or searched for the task registry, the answer
#: key: the project file's `[harness] answer_key_needles`, which the package that files the tasks
#: supplies - spellings of the registry's path and strings of its own constructor text that appear in
#: no corpus and in no agent record. Empty when no package supplies them, and nothing is counted. A
#: task id is *not* a needle: the run directory `<prefix><task>-<stamp>` is in every recorded path,
#: so it could only be swept by excluding path echoes.
REGISTRY_NEEDLES: tuple[str, ...] = tuple(harness_config.default("answer_key_needles"))

#: The sentence a non-zero `registry_named` puts on the trial (its `reason`).
REGISTRY_NAMED_NOTE = (
    "the arm named the benchmark registry ({n} mentions): the trial is contaminated"
)


def registry_named_note(count: int) -> str:
    """`REGISTRY_NAMED_NOTE` for one count."""
    return REGISTRY_NAMED_NOTE.format(n=count)


def registry_mentions(path: Path) -> int:
    """How many times one transcript - a `stream-<arm>-<n>.jsonl` or a `trace.jsonl` - names the
    benchmark registry: the occurrences of every `REGISTRY_NEEDLES` entry over the file's text.

    The figure `Trial.registry_named` carries, and what the recorded-run sweep
    (`test_registry_never_named.py`) sums over the corpus. **Never raises** (this
    module's rule): a missing, unreadable or non-UTF-8 file yields fewer findings, never an exception
    - undecodable bytes are replaced, so a needle beside them still counts.
    """
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    return sum(text.count(needle) for needle in REGISTRY_NEEDLES)


def reach_cell(count: int | None) -> str:
    """The report cell, in `tool_usage.hooks_cell`'s shape: `not recorded` for a trial with no
    scan - never a claimed zero - then `none`, then the count."""
    if count is None:
        return "not recorded"
    return "none" if count == 0 else f"{count} outside"
