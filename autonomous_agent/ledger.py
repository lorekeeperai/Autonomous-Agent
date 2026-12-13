"""Run state and on-disk artifacts.

The ledger is the object handed to Strands as `invocation_state`, so it must stay
JSON-serializable: Strands persists it in the graph checkpoint across interrupt/resume.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autonomous_agent.config import EXECUTION_DIR_STAMP, Settings
from autonomous_agent.shared_workspace import resolve_inside

RunLedger = dict[str, Any]

#: The run directory's subdirectories. `implementation.json` and `tasks.json` sit at the top of
#: the run directory beside `requirements.json` and `design.json`. `workspace/` is the only
#: directory the Developer's own tools may write into. `shared/` is the one directory every
#: authoring role reaches, and only through the three self-jailed tools of `shared_workspace.py` —
#: a role's `workspace` jail is untouched by it, which is why it is a sibling and not a subdirectory.
_SUBDIRS = ("workspace", "shared")

#: The three documents a run's **authoring roles** produce. Named here rather than spelled at each
#: gate so the run directory, the artifacts directory and `HALT.md`'s trail cannot disagree about
#: what a run is supposed to contain — and it stays exactly three, in this order, because
#: `grounding/guidance.py` joins it positionally against `AUTHORING_ROLES`
#: (`tests/unit/test_guidance.py::test_the_artifact_names_cannot_drift`). One role, one document.
SPEC_ARTIFACTS = ("requirements.md", "design.md", "tasks.md")

#: The run's **input**, recorded as a document beside the three above. Deliberately **not** a
#: member of `SPEC_ARTIFACTS`: no role authors it, nothing searched Lorekeeper for how to write it,
#: and the positional join above would break if it were. It is the text the Business Agent
#: received, written before the graph is invoked so a run that halts at the first gate still records
#: what it was asked, and written through `write_spec_artifact` so it lands in **both** roots like
#: every other document a human is handed.
RUN_INPUT_DOCUMENT = "prompt.md"

#: Every name `write_spec_artifact` accepts: the three authored documents plus the input one. This is
#: the single statement of what a run's document set is; `SPEC_ARTIFACTS` is the single statement of
#: what its *roles* produce, and the two are different questions.
RUN_DOCUMENTS = (*SPEC_ARTIFACTS, RUN_INPUT_DOCUMENT)


def execution_dir_name(task_id: str, started_at: float, *, suffix: int = 0) -> str:
    """`<ddmmyyyy>T<hhmm>_<task-id>`, e.g. `17082026T1042_propagate-shared-entity-v2`.

    `started_at` is a POSIX timestamp taken by the caller, not read here, so the name a run
    gets is a property of when the *run* started rather than of when this function happened
    to be called - and so a test asserting the name is not asserting the wall clock.

    UTC; see `EXECUTION_DIR_STAMP` for why, and for the known cost that day-first names do
    not sort chronologically.
    """
    stamp = datetime.fromtimestamp(started_at, tz=UTC).strftime(EXECUTION_DIR_STAMP)
    return f"{stamp}_{task_id}" + (f"-{suffix}" if suffix else "")


def _make_execution_dir(root: Path, task_id: str, started_at: float) -> Path:
    """Create and return this execution's artifacts directory, never reusing one.

    **`exist_ok=False`, deliberately.** Minute resolution plus a task id is not unique in
    normal use: `--dry-run` and a `blocked` arm-X trial both return in seconds, so ten
    executions of one task can land in the same minute. Merging two executions' handoff
    prompts into one directory would make both unreadable, which is the same failure the
    harness documents about a shared `trace.jsonl`. So a collision takes the next free
    `-2`, `-3` ... and stays visible in the name rather than silently overwriting.
    """
    # 0 means no suffix; the first collision is `-2`, so the names read as "the second
    # execution of this task in this minute" rather than starting at a confusing `-1`.
    for suffix in (0, *range(2, 101)):
        candidate = root / execution_dir_name(task_id, started_at, suffix=suffix)
        try:
            candidate.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return candidate
    raise RuntimeError(
        f"100 executions of {task_id!r} already share this minute under {root}; "
        f"refusing to guess which directory is meant"
    )


def new_run(
    settings: Settings,
    run_id: str,
    *,
    task_id: str = "",
    started_at: float | None = None,
) -> RunLedger:
    """Create a run's directories and its ledger.

    `task_id` and `started_at` name the per-execution artifacts directory and are
    keyword-only with defaults.

    `task_id` falls back to `run_id`, because **the pipeline has no concept of a task**: a
    CLI run is identified by `cli-<sha1(prompt)[:8]>`, and only the benchmark harness knows
    a task id. The harness passes `task.id`; the CLI passes nothing and gets its run id.

    `started_at` is taken from the caller for the same reason `execution_dir_name` does not
    read a clock - and because the harness already has the trial's true start time.
    """
    run_dir = settings.runs_dir / run_id
    for sub in _SUBDIRS:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    started = time.time() if started_at is None else started_at
    artifacts = _make_execution_dir(settings.artifacts_dir, task_id or run_id, started)
    return {
        "run_id": run_id,
        "mode": settings.mode,
        # Recorded because it changes what a run *is*: with it false the run's deliverable is three
        # documents and nothing writes a source file, and a reader of `ledger.json` must not have to
        # infer that from the absence of an implementation.
        "implement_code": bool(settings.implement_code),
        "run_dir": str(run_dir),
        "workspace": str(run_dir / "workspace"),
        # The shared agents workspace, resolved by `shared_dir`. Recorded rather than
        # derived from `run_dir` downstream for the same reason `artifacts_dir` is: a resumed run
        # rehydrates this dict and must find the directory the roles already wrote into.
        "shared": str(run_dir / "shared"),
        # **Recorded, never recomputed.** `resume` rehydrates this dict from `ledger.json` and
        # never calls `new_run`, so storing the resolved path is what makes a resumed run write
        # into the *original* execution directory. Deriving it from the clock anywhere
        # downstream would silently produce a second directory on every resume.
        #
        # A `str`, not a `Path`: the ledger is handed to Strands as `invocation_state` and must
        # stay JSON-serializable, the same constraint `run_dir` and `workspace` are under. That is a
        # rule about the keys *this* code writes; the SDK writes its own and does not follow it, which
        # is what `ledger_document` exists for.
        "artifacts_dir": str(artifacts.resolve()),
        "started_at": started,
        # The three joins the gates check against, each written by the gate that first validates the
        # artifact carrying it: `req_gate` -> requirement ids, `design_gate` -> story ids,
        # `task_gate` -> task ids.
        "requirement_ids": [],
        "story_ids": [],
        "task_ids": [],
        # **Which model each role ran, recorded at run time and never re-derived.** Strands
        # stores no model id on any result or metrics object - it reaches only an OTel span
        # attribute - so configuration is the *only* source for it, and configuration is
        # mutable. A cost figure computed later by re-reading `autonomous_agent.toml` prices
        # the run against whatever the file says *then*. Recording it here makes the run
        # self-describing, which is what lets the benchmark attribute tokens to a price list.
        #
        # A `{str: str}` map, so the ledger stays JSON-serializable for the graph checkpoint.
        "models_by_role": {role: model.id for role, model in sorted(settings.models.items())},
    }


def shared_dir(ledger: RunLedger) -> Path:
    """The run's shared agents workspace, `<run>/shared/`, resolved.

    Raises `KeyError` with a message on a ledger that records no `shared` directory, for the
    reason `write_execution_artifact` does for `artifacts_dir`: a run whose ledger records no shared
    directory must not have one invented for it, because the point of recording the path is that it is
    computed once and every role of the run reads the same one.
    """
    try:
        recorded = ledger["shared"]
    except KeyError:
        raise KeyError(
            "this ledger records no 'shared' directory: it predates the shared agents workspace "
            "(24/09/2026), and a shared directory is recorded by new_run, never invented later"
        ) from None
    return Path(recorded).resolve()


#: What `ledger.json` carries in place of a value that cannot be serialised, naming the type so a
#: reader can tell *what* was there. A marker rather than an omission, because a key that simply
#: vanished would be indistinguishable from one nothing ever wrote.
UNSERIALISABLE_VALUE = "<not serialisable: {type}>"


def ledger_document(ledger: RunLedger) -> str:
    """`ledger.json`'s bytes. **Never raises for a value the product did not put in the ledger.**

    **The ledger is not only the product's.** `cli.drive` hands it to `graph.invoke_async` as
    `invocation_state` **by reference**, so from the first model call onwards it also holds whatever
    the SDK writes there — `agent` (an `Agent`), `event_loop_cycle_id` (a `UUID`),
    `event_loop_cycle_span`, `event_loop_cycle_trace` and `request_state` — and a plain
    `json.dumps(ledger)` raises `TypeError` on those. This write is also the disk copy of the run's
    accounting: `activity.py` counts into the ledger **dict** as each model call completes.

    **`default=` rather than a list of keys to drop.** Naming the SDK's keys would put a second copy
    of its internals in this file; asking the encoder is a question about *this* value and needs no
    knowledge of the SDK at all. The substitution is visible in the document: a reader of
    `ledger.json` sees `"agent": "<not serialisable: Agent>"`.

    **Two things it does not cover.** `default=` is consulted for a **value** the encoder cannot
    handle and never for a **key**, so a non-string key still raises `TypeError: keys must be str,
    int, float, bool or None`; and a circular reference still raises `ValueError: Circular reference
    detected`, because `default=` is never reached for one. `skipkeys=True` is not used: it would
    *drop* a bad key silently.

    The ledger is still lent to the SDK: the gates read `invocation_state`, `dev_pool` copies it per
    child, and `terminal._unverified` reads the ledger *through* it. The write itself can still
    fail: a disk failure is still a failure, which is why the halt paths keep their own guards.
    """
    return json.dumps(ledger, indent=2, default=_named_type)


def _named_type(value: Any) -> str:
    return UNSERIALISABLE_VALUE.format(type=type(value).__name__)


def write_artifact(ledger: RunLedger, relative_path: str, content: str) -> Path:
    run_dir = Path(ledger["run_dir"]).resolve()
    target = (run_dir / relative_path).resolve()
    if not target.is_relative_to(run_dir):
        raise ValueError(f"Path traversal attempt blocked: {relative_path!r} escapes run_dir")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def write_shared(ledger: RunLedger, relative: str, text: str) -> Path:
    """Write one page under the run's shared agents workspace, `<run>/shared/<relative>`, whole.

    `write_artifact`'s sibling for what the **gates** put
    under `shared/` — the requirement pages, the story pages, the indexes, the notes' targets — where
    the roles reach the same directory through `shared_workspace.build_shared_tools`. Same jail as
    theirs, on purpose: `relative` is run-relative (`requirements/R7.md`) and goes through
    `shared_workspace.resolve_inside`, so an empty or absolute path, a `..` component or a symlink out
    is refused (`SharedPathError`, a `ValueError`) and a page can only land where a `shared_read` of
    the same string would find it. Parents are created, because `requirements/` and `stories/` do not
    exist until the first page does.

    **Replaced whole, never written in place.** A temporary file beside the target and `os.replace`,
    the way `shared_write`'s `overwrite` does it: the roles read these pages *while* a gate may be
    re-rendering one (the dispatcher re-renders the backlog on every child start), and a reader must
    see the old page or the new one, never a torn one. `encoding="utf-8"` stated, as every text write
    here is (`tests/unit/test_text_encoding.py`).

    Raises: `KeyError` from `shared_dir` for a ledger that records no `shared` directory — one must
    not be invented for it — and `OSError` for what the file system refuses. The never-raise
    guarantee is the caller's, as it is for `write_artifact`: the gates wrap this in the guard that
    already covers their other observational writes.
    """
    target = resolve_inside(shared_dir(ledger), relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp, target)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise
    return target


def write_execution_artifact(ledger: RunLedger, relative_path: str, content: str) -> Path:
    """Like `write_artifact`, but rooted at this execution's artifacts directory.

    Two roots exist on purpose. `write_artifact` writes the run's *working* record under
    `runs/<id>/` - the files the pipeline itself reads back, such as `design.json` and the
    review verdicts. This writes the *reviewable* record under
    `<artifacts_dir>/<ddmmyyyy>T<hhmm>_<task-id>/`, which is for a human auditing what each
    role handed the next.

    Same traversal guard, for the same reason: the relative path is assembled from model-
    supplied values (a story id reaches it), so `..` has to be refused rather than trusted.

    Returns the path written. Raises `KeyError` if the ledger records no artifacts directory:
    one must not be silently invented, because the path is computed once.
    """
    root = Path(ledger["artifacts_dir"]).resolve()
    # `..` is refused outright, not merely checked for escape. The `is_relative_to` test below
    # stops a path leaving the root but **not** one moving around inside it: a story id of
    # `../../etc/passwd` makes `handoffs/sa_to_dev/iteration-1/../../etc/passwd.md`, which
    # resolves to `<root>/handoffs/etc/passwd.md` - inside the root, so the escape check passes
    # and the file lands silently in the wrong place. Components of this path come from model
    # output (a story id reaches it), so "inside the root" is not a strong enough property; the
    # path must also mean what it says.
    if ".." in Path(relative_path).parts:
        raise ValueError(f"Path traversal attempt blocked: {relative_path!r} contains '..'")
    target = (root / relative_path).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Path traversal attempt blocked: {relative_path!r} escapes {root}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def write_spec_artifact(ledger: RunLedger, name: str, markdown: str) -> tuple[Path, Path | None]:
    """Write one of the run's documents to **both** roots, and say where they landed.

    `requirements.md`, `design.md`, `tasks.md` and `prompt.md` are each written twice, on purpose,
    because the two roots answer different questions:

    - `runs/<id>/<name>` is the pipeline's working record — what the next gate and `HALT.md`'s
      artifact trail read back. This one must succeed; a run that cannot write its own record has a
      broken run directory and should fail loudly.
    - `<artifacts_dir>/<ddmmyyyy>T<hhmm>_<task-id>/<name>` is the **deliverable**: the copy a human
      is handed, beside the handoff prompts for the same execution. It is done here, once, so three
      separate gates cannot drift on where a document goes.

    The second write degrades rather than raises, and returns `None` for its path: it is an
    observational copy of bytes already safely on disk, and a ledger without `artifacts_dir`, a
    full disk or a read-only mount must cost a run its deliverable copy, not its work.
    The reason is recorded in the trace. Same trade as `handoffs`, for the same reason.

    `name` must be one of `RUN_DOCUMENTS`: the path is otherwise assembled from a caller's string
    into two roots, and the guard keeps that list the single statement of what a run produces.
    """
    if name not in RUN_DOCUMENTS:
        raise ValueError(f"{name!r} is not one of the run's documents: {', '.join(RUN_DOCUMENTS)}")
    run_copy = write_artifact(ledger, name, markdown)
    try:
        return run_copy, write_execution_artifact(ledger, name, markdown)
    # Deliberately broad: the point is the failures nobody enumerated, on a write that is not the
    # pipeline's own record. `noqa` because BLE001 exempts a blind except that logs, and this one
    # records to the trace instead - which is the same thing with a better reader.
    except Exception as exc:  # noqa: BLE001
        try:
            append_trace(
                ledger,
                {
                    "node": "artifacts",
                    "phase": "failed",
                    "document": name,
                    "why": f"{type(exc).__name__}: {exc}",
                },
            )
        # S110 as well as BLE001, and both deliberately: the trace log is the thing that has just
        # failed, so there is no channel left to report the failure to report the failure. The
        # document itself is already on disk, which is the outcome that matters.
        except Exception:  # noqa: BLE001, S110
            pass
        return run_copy, None


#: The two marker lines that bracket the verbatim prompt, and the whole delimiting mechanism.
#:
#: **Visible prose, not HTML comments.** Many markdown previewers show HTML comments, and a
#: delimiter a reader cannot see is a delimiter they cannot check. These are ordinary bold lines -
#: they render, they are obvious in a preview and in `cat` alike, and they are still an exact machine
#: boundary because nothing else in the document can produce them.
#:
#: **Two markers, not a `---` rule.** A prompt may contain a `---` of its own (the multi-repository
#: harness appends an environment preamble to the task text with a rule between them), so a rule is
#: not reliably the boundary; and the closing marker says where the prompt *stops*, so a truncated
#: file can be told from a short prompt.
#:
#: The layout is exact and `prompt_from_document` depends on it: `PROMPT_BEGIN`, a blank line, the
#: prompt (which always ends in a newline), then `PROMPT_END` as the file's last line. The blank line
#: after the opening marker is this file's own layout rather than part of the prompt, which is why the
#: reader consumes it explicitly instead of stripping whitespace and hoping.
PROMPT_BEGIN = (
    "**▼ BEGIN PROMPT — every line below this one, down to the END marker, is verbatim input ▼**"
)
PROMPT_END = (
    "**▲ END PROMPT — every line above this one, back to the BEGIN marker, is verbatim input ▲**"
)


def prompt_from_document(text: str) -> str | None:
    """The verbatim prompt out of a rendered `prompt.md`, or `None` if it is not delimited.

    **The one reader, so the contract has one implementation**, and it is what the tests assert
    against.

    `None` rather than a guess when either marker is missing: returning an undelimited document's
    whole body would be a silent claim that the framing prose was part of the ask.

    **First `BEGIN`, last `END`.** A prompt is arbitrary text and may contain either marker line; taking
    the outermost pair recovers it whole, which is the outcome that loses nothing. `prompt_document` says
    in the document itself when that has happened, rather than letting a truncation pass unremarked.
    """
    opening = PROMPT_BEGIN + "\n\n"
    closing = "\n" + PROMPT_END
    if opening not in text or closing not in text:
        return None
    # `+ "\n"` restores the prompt's own final newline, which `closing` consumed. The prompt sits
    # *directly* above the END marker with no blank line between them, so the newline that ends the
    # prompt's last line is the same newline that begins `closing`.
    return text.split(opening, 1)[1].rsplit(closing, 1)[0] + "\n"


def prompt_composition(prompt: str, appended: str) -> tuple[str, str] | None:
    """`(the ask, what a caller appended to it)`, or `None` when nothing was appended.

    **The split is declared by the caller, never inferred here.** The whole prompt arrives
    as one string and there is nothing in it that marks where a task's own text stops and a caller's
    ambient setup begins; the benchmark harness knows exactly, because it wrote `task.prompt +
    prompt_suffix` itself, so it says so. Guessing - by looking for a `---`, or for the words "Working
    environment" - would put a harness's wording inside the product and be wrong the first time either
    changed.

    `None` when `appended` is empty (the ordinary product path, where the prompt *is* the ask) and also
    when `appended` is not actually a suffix of `prompt`. That second case is a caller bug, and
    reporting no split beats reporting a wrong one: the document then describes the block as
    undifferentiated, which is true of the bytes even when the caller's claim about them was not.
    """
    if not appended or not prompt.endswith(appended):
        return None
    return prompt[: len(prompt) - len(appended)], appended


def prompt_document(
    ledger: RunLedger,
    prompt: str,
    *,
    source: str = "",
    reference: str | None = None,
    appended: str = "",
) -> str:
    """Render `prompt.md`: what the Business Agent was given, and where in the file to find it.

    **Everything this document has to say is said before the prompt, in visible prose, and nothing
    follows the prompt at all.** A reader previewing markdown sees HTML comments, and prose *below*
    the prompt makes the end of the input ambiguous in exactly the place it must not be. So: title,
    provenance, a line map, then `PROMPT_BEGIN`, the prompt, `PROMPT_END`, end of file.

    **The line map is computed, not written.** It names the line each section starts on, which cannot be
    hardcoded because the framing's own length would change it - so the framing is assembled with
    placeholders, the numbers are derived from the assembled layout, and only then substituted.
    Substitution cannot shift anything, because every entry is one line whatever its digits.

    Verbatim is still the point, and the only change permitted is a closing newline the prompt did not
    have. Nothing is re-wrapped, re-quoted or fenced: a fence was the obvious alternative and is wrong
    because a prompt may contain a fence of its own, and a document that renders as a lie is worse than
    one that renders oddly.

    `appended` is the tail of `prompt` that the *caller* added to the task's own text - the benchmark
    harness's environment preamble is the only such caller today. It moves no bytes; it lets the map say
    where the ask stops. See `prompt_composition`.
    """
    empty = not prompt.strip()
    body = (
        "_(the trigger produced no prompt text: this is recorded rather than left as an empty file,"
        " because an absent file and an empty one are different findings)_\n"
        if empty
        else prompt if prompt.endswith("\n") else prompt + "\n"
    )
    body_lines = body.splitlines()
    split = prompt_composition(body, appended)
    ask_lines = len(split[0].splitlines()) if split else 0

    header = " · ".join(
        (
            f"**Source:** {f'`{source}`' if source else '—'}",
            f"**Reference:** {f'`{reference}`' if reference else '—'}",
            f"**Mode:** {ledger.get('mode') or '—'}",
            f"**Implementing code:** {'yes' if ledger.get('implement_code') else 'no'}",
        )
    )
    # `{B}` and `{E}` are the two marker line numbers; `{P0}`/`{P1}` the prompt's first and last; and
    # `{A1}`/`{S0}` the last line of the ask and the first of any appended setup. Placeholders because
    # the framing below is what determines them.
    out: list[str] = [
        f"# Prompt — `{ledger.get('run_id') or '—'}`",
        "",
        header,
        "",
        "**This is the run's input, not one of its deliverables.** It is the text the Business Agent",
        "received, recorded before the graph was invoked so that a run which halts at the very first",
        "gate still says what it was asked. No role authored it, no guidance search shaped it, and",
        "nothing in this pipeline has interpreted it here — the requirements the run derived from it",
        "are in `requirements.md`, what the run planned is in `design.md` and `tasks.md`, and what",
        "became of any of it is in `status.md`.",
        "",
        "## Where everything in this file is",
        "",
        "| lines | what |",
        "|---|---|",
        "| 1–{MAPEND} | this framing. No role saw any of it. |",
        "| {B} | the **BEGIN PROMPT** marker |",
    ]
    if split:
        out += [
            f"| {{P0}}–{{A1}} | **the ask** — the request as it was filed ({ask_lines:,} lines) |",
            (
                f"| {{S0}}–{{P1}} | **setup appended by the caller that started this run** —"
                f" the benchmark harness's `Working environment.` note, saying where the other"
                f" repositories are served and what they are called"
                f" ({len(body_lines) - ask_lines:,} lines) |"
            ),
        ]
    else:
        out += [
            (
                f"| {{P0}}–{{P1}} | **the prompt**, in full"
                f" ({len(body_lines):,} line{'' if len(body_lines) == 1 else 's'}) |"
            )
        ]
    out += [
        "| {E} | the **END PROMPT** marker, and the last line of the file |",
        "",
        (
            f"The prompt is **lines {{P0}} to {{P1}}**: {len(body):,} characters on"
            f" {len(body_lines):,} line{'' if len(body_lines) == 1 else 's'}."
            + (
                ""
                if split
                else " **All of it is the ask** — nothing was appended to it by the caller that"
                " started this run, so there is no setup section to separate out."
            )
        ),
        "The blank line directly under the BEGIN marker belongs to this file's layout, not to the",
        "prompt. Nothing appears after the END marker, so the prompt's last line is the file's",
        "second-to-last.",
        "",
        "## None of this file is a system prompt",
        "",
        "Everything between the markers travelled in the **user turn**. A single-agent arm receives it",
        "as the argument to `claude -p` (with no `--system-prompt` or `--append-system-prompt` flag",
        "until 18/09/2026; since then the benchmark's grounded arm B also carries a Lorekeeper-first",
        "rule as `--append-system-prompt`, and the ungrounded arm A none - neither is this text);",
        "the pipeline hands it to the Business Agent as the message to act on. The model",
        "therefore treats all of it as something the user said — it is not privileged, and it can be",
        "argued with or ignored like any other sentence in a request.",
        "",
        "The **actual** system prompts are not in this file and never will be. Each role's is built in",
        "`autonomous_agent/roles/factory.py` (`system_prompt=_authoring_prompt(<role>)`, with that",
        "role's steering file and a worked example inlined), and a single-agent arm gets whatever",
        "default system prompt its CLI supplies. This document records the run's **input**, which is a",
        "different thing from the instructions the pipeline wraps around each role.",
        "",
    ]
    if split:
        out += [
            "So the useful distinction inside the block is not user-versus-system. It is **the ask**",
            "versus **ambient setup appended by the caller**: the second reads like a system prompt",
            "because its content is environmental rather than a request, but mechanically it is just",
            "more sentences in the same user message.",
            "",
        ]
    out += [
        "## Reading it back",
        "",
        "The markers are the boundary, **not** the horizontal rules — the prompt may contain rules of",
        "its own, and the run of 2026-08-20 contained two. Use",
        "`autonomous_agent.ledger.prompt_from_document`, which is the single implementation of this",
        "split, rather than parsing the file by hand.",
        "",
    ]
    if PROMPT_BEGIN in body or PROMPT_END in body:
        out += [
            "> **Note:** this prompt contains one of the marker lines itself. Nothing has been escaped",
            "> or altered; the prompt is everything from the **first** BEGIN marker to the **last** END",
            "> marker, which is what `prompt_from_document` takes.",
            "",
        ]

    # The map's own numbers, derived from the layout just assembled. `out` currently ends with a blank
    # line, and the BEGIN marker is the line after it.
    begin_line = len(out) + 1
    first = begin_line + 2  # +1 for the marker's own line, +1 for the blank line under it
    last = first + len(body_lines) - 1
    numbers = {
        "MAPEND": str(len(out)),
        "B": str(begin_line),
        "E": str(last + 1),
        "P0": str(first),
        "P1": str(last),
        "A1": str(first + ask_lines - 1),
        "S0": str(first + ask_lines),
    }
    out = [line.format_map(numbers) if "{" in line else line for line in out]
    return "\n".join(out) + f"\n{PROMPT_BEGIN}\n\n{body}{PROMPT_END}\n"


def write_prompt_document(
    ledger: RunLedger,
    prompt: str,
    *,
    source: str = "",
    reference: str | None = None,
    appended: str = "",
) -> tuple[Path, Path | None]:
    """Write `prompt.md` to both roots, through the one writer that knows about both.

    Separate from `prompt_document` so the rendering can be asserted without a run directory, and
    routed through `write_spec_artifact` rather than `write_artifact` because the deliverable copy is
    the whole point: a human handed `requirements.md`, `design.md` and `tasks.md` from the artifacts
    directory can read the ask they came from without being given the run directory as well.
    """
    return write_spec_artifact(
        ledger,
        RUN_INPUT_DOCUMENT,
        prompt_document(ledger, prompt, source=source, reference=reference, appended=appended),
    )


#: The key every trace event is stamped under: epoch seconds, the key and the
#: clock the session record's rows (`launches.jsonl`, the dispatcher's `"at": self._wall()`) carry.
TRACE_STAMP_KEY = "at"
#: The clock of the stamp. A module attribute read at call time, so a test freezes every writer at
#: once with `monkeypatch.setattr(ledger, "trace_clock", ...)`. `None` writes no stamp: the root
#: `conftest.py` sets it for every test, so a test that compares a whole event names the keys the
#: writer under test chose, and a test of the stamp sets its own clock.
trace_clock: Callable[[], float] | None = time.time
#: Decimals of the stamp: a tenth of a second orders the events of roles running side by side and
#: costs 20 bytes a line; the durations themselves are the events' `elapsed_s`, to the millisecond.
TRACE_STAMP_DECIMALS = 1


def stamp_trace_event(event: dict[str, Any]) -> dict[str, Any]:
    """`event` with `at` - when it was written - or `event` itself when it already carries one (a
    session's event tailed into the run's trace keeps the session's stamp, not the moment of the
    copy). A copy, never a mutation of the caller's dictionary. **Never raises**: a clock that
    fails costs the stamp, not the line."""
    clock = trace_clock
    if clock is None or TRACE_STAMP_KEY in event:
        return event
    try:
        return {**event, TRACE_STAMP_KEY: round(float(clock()), TRACE_STAMP_DECIMALS)}
    except Exception:  # noqa: BLE001 - see the docstring
        return event


def append_trace(ledger: RunLedger, event: dict[str, Any]) -> None:
    r"""Append one event to the run's `trace.jsonl`. **Raises; the never-raise guarantee is upstream.**

    The line is stamped here (`stamp_trace_event`), so an event of a role running in-process
    carries `at` like one of a session - role walls, the design gate's time and the critical path
    are read from the events on either backend.

    Deliberately keeps no `try` of its own. `activity.log_audit_event` is the wrapper that swallows a
    failure here and states that guarantee for its three callers, and `write_spec_artifact` and
    `handoffs` carry their own.

    **`encoding="utf-8"` is stated.** `.open("a")` defaults to `locale.getpreferredencoding()`, so
    without it the bytes of the audit log would depend on the ambient `LANG`. `json.dumps` is
    `ensure_ascii=True` here, so every byte it emits is ASCII; with `ensure_ascii=False` and no
    stated encoding, a write under `LC_ALL=C` would raise `UnicodeEncodeError`, which
    `log_audit_event` would swallow, and the audit record would lose lines silently.
    `tests/unit/test_text_encoding.py` keeps the encoding stated.
    """
    with (Path(ledger["run_dir"]) / "trace.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(stamp_trace_event(event)) + "\n")


def read_trace(ledger: RunLedger) -> list[dict[str, Any]]:
    path = Path(ledger["run_dir"]) / "trace.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
