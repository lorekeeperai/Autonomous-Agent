"""The prompts one role actually hands the next, captured to the execution artifacts directory.

Two handoffs are worth a human's time, and **neither exists as a string anywhere in this codebase**.
`status.md` reports what the pipeline concluded and the documents under `runs/<id>/` hold each role's
*output*; this module records the **input** — the bytes the Solutions-Architect received
from the Business Agent, and the bytes the Developer received from the Solutions-Architect. A design
that answers a requirement nobody sent, or a task plan built from a design the developer never saw, is
only diagnosable from those.

Both are assembled inside `Graph._build_node_input` (`strands/multiagent/graph.py:1153`) as a
`list[ContentBlock]` — the seed task, then one block per satisfied incoming edge — and passed straight
to the agent. They are stored nowhere and no node can see them. The only control point that sees the
real bytes is an agent-level hook: `BeforeInvocationEvent` carries `.messages`, and is writable by
hooks precisely because it *is* the input. Hence one `NodeInputRecorder` per receiving role.

**Each role runs exactly once, so there is exactly one prompt per handoff**: two files,
`business_to_sa.md` and `sa_to_dev.md`,
each the verbatim input of the single invocation of one role. There are no per-iteration
files; nothing writes them.

**Nothing here may raise into the pipeline.** These are observational writes on the path of a paid
run: a full disk, a read-only mount or a ledger without an artifacts directory must cost the run its audit
trail, not its work. So every entry point catches broadly and degrades to a trace event, the same
trade `nodes.diff.render_workspace_diff` and `cli._drive_or_halt` make for the same reason.

**One handoff can be recorded by a *node* rather than by the receiving Agent, and that is the one
exception to the paragraph above about hooks.** When the
`developer` node is a `nodes/dev_pool.DevPool` there is no single receiving Agent to hang a hook on —
there are N children, each sent a *slice* of what the node received — and the design requires the
recorder be "one, on the dispatcher, not on the children", because N children under one filename
would leave `sa_to_dev.md` holding whichever slice happened to be written first while claiming to be
the node's input. A `MultiAgentBase` has no hook registry, so "on the dispatcher" cannot mean a hook:
`record_node_input` is the write path called directly, and `node_input_messages` is what makes the two
routes produce the same bytes.

That equivalence follows from the SDK, and it is the whole claim to
the two routes being one instrument. `Agent._convert_prompt_to_messages` wraps a `list[ContentBlock]`
as exactly `[{"role": "user", "content": prompt}]` (`strands/agent/agent.py:1608`) and a `str` as
`[{"role": "user", "content": [{"text": prompt}]}]` (`agent.py:1592`), and `_run_loop` passes that
list straight into `BeforeInvocationEvent(messages=current_messages)` (`agent.py:1307-1311`) before
anything appends to the conversation — so the first firing's `messages` is that wrapper and nothing
else. `node_input_messages` reproduces both cases, so a fan-out run's `sa_to_dev.md` is the same
document a single-Developer run's is, assembled one envelope earlier.

**And a fan-out run writes a third file, which makes "two files" above true only of a default run.**
`sa_to_dev.md` is what the *node* received, and on a fan-out **no child received it** — each was sent one
story plus the requirement brief. A record that showed only the node's input would be this module's own
failure mode one layer in: an input assembled and stored nowhere. `record_slice_inputs` writes every slice
to `SA_TO_DEV_SLICES`, one section per story, from **one** writer and with **no** story id in a path — see
that constant for why the second half of that sentence is not incidental.

**One block of the two aggregate files is a manifest rather than the bytes.** The block
carrying a recorded artifact — a `RequirementSet`, a `Design` or a `TaskPlan`, recognised by
`artifact_manifest` with the gates' *own* shape predicates — is replaced by a pointer to the file
that holds those bytes plus a per-field byte and item summary. That block is nearly the whole of
either file, and it duplicates
`requirements.json` and `design.json` in **the run's own directory, which is a sibling tree and not
this one**, because `artifacts_dir` and the run directory are
configured separately — burying the part of the record that is only here: the stakeholder's task,
the SDK's assembly, which blocks arrived. Only the `.md` rendering of an artifact is written into
this directory too (`write_spec_artifact` writes to both roots), which is why the manifest names the
`.json` and the `.md` differently: the second is *beside this record*, the first is not.
**This saves disk and makes the record readable; it saves
no model tokens.** These files are written *after* the call and are never sent to a model, so no
figure here is a claim about a prompt, a context window or a timeout. Two places keep the bytes: `SA_TO_DEV_SLICES`, because
a slice is composed for one child and recorded in no artifact file, so there would be nothing to point at;
and any block whose manifest cannot be built, which degrades to the verbatim rendering — a bigger record,
never a lost one.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from strands.hooks import BeforeInvocationEvent, HookProvider, HookRegistry

from autonomous_agent.ledger import RunLedger, append_trace, write_execution_artifact
from autonomous_agent.nodes.base import extract_json_object

#: The two aggregate files a human opens. Names are part of the deliverable, so they are constants
#: rather than literals at the write sites.
BUSINESS_TO_SA = "business_to_sa.md"
SA_TO_DEV = "sa_to_dev.md"

#: The per-story slices a fan-out actually sent, one file per run beside `sa_to_dev.md`.
#:
#: With `fan_out_developers` on, `sa_to_dev.md` is the input the *node* received and **no child received it**:
#: each was sent one story and the requirement brief. So the file a human opens shows a design nobody was
#: given, and what each child was actually asked would be recoverable only by re-deriving it from the code.
#:
#: **One file, a fixed name, one writer.** Never a path built from a story id: a model-supplied story
#: id must not reach a path. The stories are sections *inside*
#: the file instead, labelled through the message `role`, which `_blocks` renders as each section's heading.
#:
#: What each child is sent is a **story note** —
#: `dev_pool._story_note`, a few hundred characters naming the pages it is to `shared_read` — not a slice
#: of the design. The sections are the notes, and the page's title says so.
SA_TO_DEV_SLICES = "sa_to_dev.slices.md"

_HANDOFF_DIR = "handoffs"

#: Referenced, never inlined. The system prompt is a static file in the checkout that is identical
#: across every run; pasting ~880 tokens of it into each recording would bury the part that differs.
ARCHITECT_PROMPT_FILE = "grounding/prompts/architect_design.md"
DEVELOPER_PROMPT_FILE = "grounding/prompts/developer.md"

#: Who handed what to whom, keyed by the file a human opens. A title rather than a bare filename
#: because the recording is read on its own, out of the directory listing that would otherwise supply
#: the context. Unknown filenames fall back to the handoff label, which is never wrong, only terse.
_TITLES = {
    BUSINESS_TO_SA: "Business -> Solutions-Architect: what the architect actually received",
    SA_TO_DEV: "Solutions-Architect -> Developer: what the developer actually received",
    SA_TO_DEV_SLICES: (
        "Solutions-Architect -> Developer, per story: the story notes each fan-out child actually "
        "received"
    ),
}

#: Artifact model name -> the file the run records it in, and the document it is rendered as.
#:
#: Both spellings, because they answer different questions and a reader of the record may want either:
#: `design.json` is the artifact a gate validated and the next node parsed, `design.md` is the document a
#: human reads, written into *this* directory by `write_spec_artifact` so it is beside the record.
#:
#: **The order is load-bearing.** `req_gate._is_requirement_set` matches an object with a `requirements`
#: key, and the Developer's payload wrapper carries one (the requirement brief) beside the design — so a
#: wrapper tested against `RequirementSet` first would be classified as one and never reach `Design`.
#: Most specific first; the fallback is the loosest predicate, which is the one that exists to catch a
#: `RequirementSet` whose `requirements` list a role left empty.
ARTIFACT_FILES: Mapping[str, tuple[str, str]] = {
    "Design": ("design.json", "design.md"),
    "TaskPlan": ("tasks.json", "tasks.md"),
    "RequirementSet": ("requirements.json", "requirements.md"),
}

#: How deep a manifest's field table goes, and how many rows it may have.
#:
#: Two levels because the interesting
#: fact about a large design is how much of it is `design.markdown` and how much `design.stories`, and a
#: one-level table would report only `design`. Deeper would recurse into the items themselves, which is
#: `verbosity.py`'s job and is per-item rather than per-field. The row cap is not a shape any artifact
#: approaches (a `Design` renders 6 rows); it is here because this runs on model output, where a
#: shape nobody anticipated must cost a truncated table rather than a 10,000-row one.
_MANIFEST_DEPTH = 2
_MANIFEST_MAX_ROWS = 40

_TRACE_NODE = "handoffs"

#: The one place this module can report a failure once the trace log itself is unwritable.
#: Nothing else in `autonomous_agent` logs, because everything else has the ledger; a swallowed
#: exception with no record at all would be worse than the inconsistency.
logger = logging.getLogger(__name__)


def _artifacts_root(ledger: RunLedger) -> Path | None:
    """This execution's artifacts directory, or None when the ledger has no such field.

    None rather than a raise, and None rather than inventing a directory: a ledger without
    `artifacts_dir` has nowhere correct to write, and
    `write_execution_artifact` documents why guessing one is wrong. Recording nothing is the honest
    outcome.
    """
    try:
        raw = ledger["artifacts_dir"]
    except KeyError, TypeError:
        return None
    if not raw:
        return None
    try:
        return Path(str(raw)).resolve()
    except OSError:  # pragma: no cover - an unresolvable path is simply not a place to write
        return None


def _note(ledger: RunLedger, event: dict[str, Any]) -> None:
    """Record why a recording did not happen, without becoming the failure itself.

    `append_trace` needs `ledger["run_dir"]` and an openable file, so it can fail for the same
    reasons the artifact write just did. A recorder that raised while reporting that it could not
    record would defeat the whole point.
    """
    try:
        append_trace(ledger, {"node": _TRACE_NODE, **event})
    # See the module docstring: this must never raise. No `noqa` needed - BLE001 exempts a blind
    # except that logs.
    except Exception:
        logger.debug("could not append handoff trace event %r", event, exc_info=True)


def _fence(text: str) -> str:
    """A fence longer than any backtick run inside `text`.

    A design document is markdown and can contain fenced code and a textual diagram, so a fixed
    three-backtick fence would end the block early and make the recording misrepresent what the
    agent was sent.
    """
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def _fenced(text: str) -> str:
    fence = _fence(text)
    return f"{fence}\n{text}\n{fence}"


def _shape_predicates() -> list[tuple[str, Callable[[dict[str, Any]], bool]]]:
    """The **gates' own** shape predicates, in `ARTIFACT_FILES` order.

    Reused rather than restated. A second spelling of "this object is a `Design`" could recognise a
    block the gate parsing the very same bytes does not, and then the record would name an artifact
    file the run never wrote - which is the one way a pointer can lie.

    Imported at call time, not at module scope, because `nodes.task_gate` imports `nodes.dev_pool`,
    which imports this module: a top-level import would be a cycle. The cost is one dict lookup per
    call on an observational path; the alternative is a fourth copy of three one-line predicates.
    """
    from autonomous_agent.nodes.design_gate import _is_design
    from autonomous_agent.nodes.req_gate import _is_requirement_set
    from autonomous_agent.nodes.task_gate import _is_task_plan

    return [
        ("Design", _is_design),
        ("TaskPlan", _is_task_plan),
        ("RequirementSet", _is_requirement_set),
    ]


def _json_bytes(value: Any) -> int:
    """UTF-8 bytes of `value` re-serialised as compact JSON.

    The field's *content*, deliberately not its slice of the block: the upstream spelling carries the
    model's own indentation and escaping, and a figure that moved with those would not compare run to
    run. The block's own total, which the manifest states beside this table, is measured exactly.
    """
    return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))


def _summary_rows(obj: Mapping[str, Any], prefix: str = "", depth: int = 1) -> list[str]:
    """One table row per field: its dotted path, its bytes, and its item count where it has one.

    Items rather than only bytes because the two say different things about the same field - 69 KB
    across 18 stories is a design, 69 KB in one story is a field a role padded - and the item count is
    what makes `verbosity.py`'s per-item figures readable beside this.
    """
    rows: list[str] = []
    for key, value in obj.items():
        path = f"{prefix}{key}"
        items = f"{len(value):,}" if isinstance(value, (list, dict)) else "-"
        rows.append(f"| `{path}` | {_json_bytes(value):,} | {items} |")
        if isinstance(value, dict) and depth < _MANIFEST_DEPTH:
            rows.extend(_summary_rows(value, prefix=f"{path}.", depth=depth + 1))
    return rows


def _artifact_pointers(
    obj: Mapping[str, Any], shapes: list[tuple[str, Callable[[dict[str, Any]], bool]]]
) -> tuple[list[str], list[str]]:
    """Every artifact this object carries, as `(recorded files, rendered documents)`.

    The object itself **and** its top-level values, because the Developer's payload is a wrapper: the
    design is one key of it and the requirement brief another, so a manifest naming only what the
    outermost shape matched would point at one of the two artifacts the block carried.

    First matching shape wins per candidate - the predicates are keys-present tests, so an object can
    satisfy more than one - and order comes from `ARTIFACT_FILES`, where it is load-bearing. The
    returned lists are in that order too, rather than in the order the shapes were met, so two runs
    whose payloads nest the same artifacts differently read the same.
    """
    found: set[str] = set()
    candidates = [obj, *(value for value in obj.values() if isinstance(value, dict))]
    for candidate in candidates:
        for name, recognises in shapes:
            if recognises(dict(candidate)):
                found.add(name)
                break
    return (
        [ARTIFACT_FILES[name][0] for name in ARTIFACT_FILES if name in found],
        [ARTIFACT_FILES[name][1] for name in ARTIFACT_FILES if name in found],
    )


def artifact_manifest(block: Any) -> str | None:
    """A pointer and a field summary for a block carrying a recorded artifact; None for anything else.

    None is the "record this block verbatim" answer, and it is the answer for every input this cannot
    read: a block with no text, text with no decodable object, an object no gate would recognise as an
    artifact, and any exception at all from the parsing or the summarising. Degrading towards the bytes
    is the only safe direction - a manifest that failed closed would replace the single record of what a
    role was sent with nothing, to save disk.

    **This saves disk and makes the record readable. It saves no model tokens.** The file it is written
    into is produced after the model call has returned and is never sent to a model; see the module
    docstring for the two places the verbatim rendering is kept.
    """
    try:
        if not (isinstance(block, dict) and isinstance(block.get("text"), str)):
            return None
        text: str = block["text"]
        shapes = _shape_predicates()
        artifact = extract_json_object(text, lambda data: any(p(data) for _, p in shapes))
        if artifact is None:
            return None
        recorded, rendered = _artifact_pointers(artifact, shapes)
        if not recorded:  # pragma: no cover - the predicate that matched is one of `shapes`
            return None
        rows = _summary_rows(artifact)
        truncated = len(rows) - _MANIFEST_MAX_ROWS
        if truncated > 0:
            rows = rows[:_MANIFEST_MAX_ROWS]
        files = ", ".join(f"`{name}`" for name in recorded)
        documents = ", ".join(f"`{name}`" for name in rendered)
        return (
            f"_Recorded artifact, summarised rather than reproduced: "
            f"{len(text.encode('utf-8')):,} B. What it carries is recorded in the run's own directory as "
            f"{files} and rendered as {documents} beside this record — the pointer names where the "
            f"full text is rather than claiming these bytes are that file's, because a payload may "
            f"narrow an artifact (the Developer's requirement brief is three fields of each "
            f"requirement). Field bytes below are each value re-serialised as compact JSON, so they "
            f"measure the content rather than the upstream spacing._\n\n"
            f"| field | bytes | items |\n| --- | --- | --- |\n"
            + "\n".join(rows)
            + "\n"
            + (f"\n_{truncated:,} further field(s) not listed._\n" if truncated > 0 else "")
        )
    except Exception:  # noqa: BLE001 - observational; see this function's docstring
        return None


def _blocks(messages: Any, *, manifest: bool) -> list[str]:
    """Every content block of every message, rendered in order.

    A block without `"text"` is an image, a tool use or a reasoning block. It is named rather than
    dropped, because a recording that silently omits part of the input is the same defect
    `nodes.diff`'s `DIFF_UNAVAILABLE` exists to avoid: a partial view read as a complete one.

    With `manifest` on, a block carrying a recorded artifact becomes `artifact_manifest`'s pointer and
    field summary instead of its bytes. The block count and every heading are untouched either way, so
    the two routes this module keeps equivalent stay equivalent and no reader has to count blocks
    against a different total.
    """
    rendered: list[str] = []
    for index, message in enumerate(messages, start=1):
        role = "unknown"
        content: Any = ()
        if isinstance(message, dict):
            role = str(message.get("role", "unknown"))
            content = message.get("content") or ()
        for position, block in enumerate(content, start=1):
            heading = f"### Message {index} ({role}), block {position}"
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                summary = artifact_manifest(block) if manifest else None
                rendered.append(f"{heading}\n\n{summary or _fenced(block['text'])}")
            else:
                keys = ", ".join(sorted(block)) if isinstance(block, dict) else type(block).__name__
                rendered.append(f"{heading}\n\n_non-text block, not reproduced: {keys}_")
    return rendered


#: The paragraph that stops the page's own "verbatim" claim from overreaching. Added to the page only
#: when the manifest path is on, so `SA_TO_DEV_SLICES` carries no such paragraph.
_MANIFEST_NOTE = (
    "**One kind of block is not reproduced.** A block carrying a recorded artifact - a "
    "`RequirementSet`, a `Design` or a `TaskPlan`, recognised by the same shape predicate the gates "
    "parse it with - is replaced by a manifest: a pointer to the file in the run's own directory that "
    "holds those bytes, plus a per-field byte and item summary. Measured on a real run, that one "
    "block was 99,472 B of a 101,276 B `business_to_sa.md` and 201,113 B of a 202,916 B "
    "`sa_to_dev.md`, duplicating `requirements.json` and `design.json` in the run's own directory - a "
    "sibling tree rather than this one, since `artifacts_dir` is configured separately - and "
    "burying what is only here. **This saves disk and makes this record readable; it saves no model "
    "tokens** - this file is written after the model call returned and is never sent to a model."
)


def _input_page(messages: Any, prompt_file: str, title: str, *, manifest: bool) -> str:
    body = _blocks(messages, manifest=manifest)
    return (
        f"# {title}\n\n"
        f"The body below is the **verbatim** input Strands assembled for the receiving node and "
        f"handed to the model. Nothing in this pipeline builds it: `Graph._build_node_input` "
        f"composes the stakeholder's seed task plus one block per satisfied incoming edge into a "
        f"`list[ContentBlock]`, passes it straight to the agent, and stores it nowhere - so an "
        f"agent-level `BeforeInvocationEvent` hook is the only place these bytes exist.\n\n"
        f"The agent's system prompt is **not** reproduced here: it is the static file "
        f"`{prompt_file}`, identical in every run, and inlining it would bury the part that "
        f"differs.\n\n"
        + (f"{_MANIFEST_NOTE}\n\n" if manifest else "")
        + f"## Input ({len(body)} content block(s))\n\n"
        + "\n\n".join(body)
        + "\n"
    )


class NodeInputRecorder(HookProvider):
    """Write one receiving role's input messages to the execution artifacts directory.

    One instance per receiving Agent: `NodeInputRecorder(ledger, filename=BUSINESS_TO_SA,
    prompt_file=ARCHITECT_PROMPT_FILE)` on the architect, and the `SA_TO_DEV` /
    `DEVELOPER_PROMPT_FILE` pair on the developer. Registered on the Agent rather than on the graph,
    because a node-level hook cannot see this: the input is built inside the Graph and only the agent
    is ever handed it.

    Two firing quirks of `BeforeInvocationEvent` are handled deliberately:

    - The deprecated `Agent.structured_output_async` fires it with `messages=None`
      (`strands/agent/agent.py:962`). Nothing to record, so nothing is written - and specifically no
      empty file, because an empty recording of a role's input reads as "the role was sent nothing".
    - `Agent._run_loop` fires it once per pass of its message loop, so a single node execution can
      raise it more than once. The **first** firing is the handoff; later ones carry the accumulating
      conversation, which is this agent's own work rather than the upstream role's. So the first
      recording claims `filename` and any later one is filed under
      `handoffs/<stem>/invocation-<n>.md` - kept rather than discarded, and kept out of the file a
      human opens.
    """

    def __init__(
        self,
        ledger: RunLedger,
        *,
        filename: str,
        prompt_file: str,
        handoff: str = "",
        manifest: bool = True,
    ) -> None:
        self.ledger = ledger
        self.filename = filename
        self.prompt_file = prompt_file
        #: Whether a block carrying a recorded artifact is summarised rather than reproduced.
        #:
        #: On by default because both aggregate records want it and both reach this class through a
        #: different route - the hook and `record_node_input` - so a default of off would have to be
        #: turned on twice. The one caller that passes false is `record_slice_inputs`, whose reason is
        #: a property of a slice rather than a preference: see that function.
        self.manifest = manifest
        #: The trace label, and the directory later firings land in. Defaulted from the filename so
        #: the three names cannot drift out of agreement at a call site.
        self.handoff = handoff or Path(filename).stem
        self.directory = f"{_HANDOFF_DIR}/{self.handoff}"
        self.title = _TITLES.get(filename, f"{self.handoff}: what the receiving role was sent")

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(BeforeInvocationEvent, self._before_invocation)

    def _before_invocation(self, event: BeforeInvocationEvent) -> None:
        self.record(event.messages)

    def record(self, messages: Any) -> None:
        """Write one page for `messages`. The whole of what the hook does, minus the event.

        Split out so a *node* can record its own input (`record_node_input`) through the identical
        first-writer-wins, overflow and trace logic rather than a second copy of it. The hook is a
        one-line adapter, so the two routes are one instrument.
        """
        try:
            if not messages:
                return
            root = _artifacts_root(self.ledger)
            if root is None:
                return
            page = _input_page(messages, self.prompt_file, self.title, manifest=self.manifest)
            primary = root / self.filename
            if not primary.exists():
                write_execution_artifact(self.ledger, self.filename, page)
                relative = self.filename
            else:
                existing = len(list((root / self.directory).glob("invocation-*.md")))
                relative = f"{self.directory}/invocation-{existing + 2}.md"
                write_execution_artifact(self.ledger, relative, page)
            _note(self.ledger, {"phase": "exit", "handoff": self.handoff, "file": relative})
        except Exception as exc:  # noqa: BLE001 - observational; see the module docstring
            _note(
                self.ledger,
                {
                    "phase": "failed",
                    "handoff": self.handoff,
                    "why": f"{type(exc).__name__}: {exc}",
                },
            )


def node_input_messages(task: Any) -> list[dict[str, Any]]:
    """A graph node's `task` in the message envelope the receiving `Agent` would have put it in.

    Only the envelope: the blocks are the same objects, so nothing here can alter what a reader sees.
    The two shapes are the SDK's own, read from `Agent._convert_prompt_to_messages` and cited in the
    module docstring — a `list[ContentBlock]` becomes one user message whose content *is* the list
    (`agent.py:1608`), and a `str` becomes one user message with one text block (`agent.py:1592`). A
    `Graph` hands a node a list of blocks in every case but a directly-invoked entry point, which gets
    the bare string, so those two are the shapes that actually occur.

    A list that already holds whole messages is returned as-is, because that is also what the SDK does
    with one (`agent.py:1600-1602`) and because it makes this function safe to call twice.

    Anything else becomes a single text block of its `str()`. That is a degradation rather than a
    guess: `_blocks` renders an unrecognised block as `_non-text block, not reproduced_`, so a shape
    nobody anticipated is reported as unreproduced instead of being silently dropped — and this
    function cannot raise, which is the property its caller needs, because a recorder that raised
    would cost the run rather than the recording.
    """
    if isinstance(task, str):
        return [{"role": "user", "content": [{"text": task}]}]
    if isinstance(task, list):
        if all(isinstance(item, dict) and "role" in item and "content" in item for item in task):
            return list(task)
        return [{"role": "user", "content": list(task)}]
    return [{"role": "user", "content": [{"text": str(task)}]}]


def record_node_input(
    ledger: RunLedger, task: Any, *, filename: str, prompt_file: str, handoff: str = ""
) -> None:
    """Record a *node's* input, for a node that has no Agent to hang a `NodeInputRecorder` on.

    The dispatcher's route, and the only caller is `nodes/dev_pool.py`. A `MultiAgentBase` has no hook
    registry, so the recorder is constructed here and driven directly — which costs one throwaway
    object and buys the derived `handoff`, `directory` and `title` staying in the one place that
    computes them, instead of a second call site free to spell them differently.

    Cannot raise: `NodeInputRecorder.record` catches broadly and degrades to a trace event, and
    `node_input_messages` has no failure mode. That matters more here than on the hook path, because
    this runs inside a dispatcher whose whole contract is to return a result rather than raise.
    """
    NodeInputRecorder(ledger, filename=filename, prompt_file=prompt_file, handoff=handoff).record(
        node_input_messages(task)
    )


def record_slice_inputs(
    ledger: RunLedger, slices: Sequence[tuple[str, Any]], *, prompt_file: str
) -> None:
    """Record every per-story input a fan-out sent: one file, one section per story. Cannot raise.

    `slices` is `[(story id, that child's task)]` in assignment order — each task is the
    node's input plus that child's **story note** (`dev_pool._story_note`), small, so the record is small.
    Each becomes one message whose `role` carries the story id, because `_blocks` renders the role as the
    section heading — so the story a section belongs to is **stated** rather than inferred from position,
    and no story id reaches a path. See `SA_TO_DEV_SLICES` for why this file exists at all.

    An empty `slices` writes nothing, which is the honest outcome for a run that fanned out to nothing
    rather than an empty file claiming otherwise — the choice `_before_invocation` already makes for
    `messages=None`.

    **`manifest=False`, and that is a property of a slice rather than a preference.**
    The two aggregate records replace a recorded-artifact block with a pointer because those bytes are
    already in the same run directory, in `design.json`. A slice is not: it is the design narrowed to
    one story, composed here for one child, and written to no artifact file — `design.json` holds every
    story, which is precisely what the child was **not** sent. A pointer would name a file that does not
    contain what this record exists to show, so this file keeps the bytes. A story note is not a
    recorded artifact either, so `artifact_manifest` has nothing to point at.
    """
    messages = [
        {"role": f"child developer[{story}]", "content": node_input_messages(task)[0]["content"]}
        for story, task in slices
    ]
    NodeInputRecorder(
        ledger,
        filename=SA_TO_DEV_SLICES,
        prompt_file=prompt_file,
        handoff="sa_to_dev_slices",
        manifest=False,
    ).record(messages)
