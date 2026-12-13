"""The two role-to-role handoff recordings, on a real ledger and a real filesystem.

`status.md` reports what the pipeline concluded and `runs/<id>/` holds each role's *output*; these
recordings hold the **input** — the bytes the Solutions-Architect received from the
Business Agent, and the bytes the Developer received from the Solutions-Architect. Both are assembled
inside `Graph._build_node_input` as a `list[ContentBlock]`, handed straight to the agent and stored
nowhere, so an agent-level `BeforeInvocationEvent` hook is the only place they exist.

**Each role runs exactly once, so there is exactly one prompt per handoff.**

Hermetic by construction: `NodeInputRecorder` takes a hook event, so nothing here needs a model, a
container or the network. `started_at` is fixed in every ledger below, because the artifacts directory
is named from it — a test that let it default would be asserting against the wall clock.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from strands.hooks import BeforeInvocationEvent

from autonomous_agent.config import Settings
from autonomous_agent.handoffs import (
    ARCHITECT_PROMPT_FILE,
    BUSINESS_TO_SA,
    DEVELOPER_PROMPT_FILE,
    SA_TO_DEV,
    SA_TO_DEV_SLICES,
    NodeInputRecorder,
    _fenced,
    artifact_manifest,
)
from autonomous_agent.ledger import new_run, read_trace

#: A fixed start time (10:42 UTC), so the execution directory name is fixed too.
STARTED_AT = 1787049720.0

#: The two handoffs, as `(filename, prompt file, receiving role)`. Parametrised rather than written
#: twice because the recorder is one class configured two ways: a test that only covered the
#: architect's would leave the developer's untested.
HANDOFFS = [
    (BUSINESS_TO_SA, ARCHITECT_PROMPT_FILE),
    (SA_TO_DEV, DEVELOPER_PROMPT_FILE),
]


def _ledger(tmp_path: Path, *, task_id: str = "task-a") -> dict[str, Any]:
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        }
    )
    return new_run(settings, "run-1", task_id=task_id, started_at=STARTED_AT)


def _artifacts(ledger: dict[str, Any]) -> Path:
    return Path(ledger["artifacts_dir"])


def _event(messages: Any) -> BeforeInvocationEvent:
    # `agent` is only carried, never read by this recorder, so a bare object keeps the test off the
    # Agent constructor (which would want a model and a region).
    return BeforeInvocationEvent(agent=cast(Any, object()), messages=messages)


def _recorder(ledger: dict[str, Any], filename: str, prompt_file: str) -> NodeInputRecorder:
    return NodeInputRecorder(ledger, filename=filename, prompt_file=prompt_file)


def _text(text: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": [{"text": text}]}]


# --- the aggregate file each handoff writes -----------------------------------------------------


@pytest.mark.parametrize(("filename", "prompt_file"), HANDOFFS)
def test_the_first_firing_writes_the_file_a_human_opens(
    tmp_path: Path, filename: str, prompt_file: str
) -> None:
    """One file per handoff, at the top of the execution directory, holding the verbatim input.

    The **first** firing is the handoff: `Agent._run_loop` raises `BeforeInvocationEvent` once per
    pass of its message loop, so later firings carry the accumulating conversation, which is this
    agent's own work rather than the upstream role's. Claiming the plain filename for the first one is
    what makes the file a human opens the one that answers "what was this role actually sent".

    The system prompt is referenced by filename and never inlined: it is a static file in the checkout,
    identical in every run, and pasting ~880 tokens of it into each recording would bury the part that
    differs.
    """
    ledger = _ledger(tmp_path)
    _recorder(ledger, filename, prompt_file)._before_invocation(
        _event(
            [
                {
                    "role": "user",
                    "content": [
                        {"text": "Original Task: build the thing"},
                        # `{"decision":"go"}` rather than a `{"status": ...}` payload on purpose:
                        # `status` is a `RequirementSet`'s own key, so that object would be a
                        # *recorded artifact* and this block would be a manifest instead of the
                        # verbatim bytes this test is about. The manifest path has its own tests
                        # below.
                        {"text": '\nFrom req_gate:\n  - Agent: {"decision":"go"}'},
                    ],
                }
            ]
        )
    )

    page = (_artifacts(ledger) / filename).read_text()
    assert "Original Task: build the thing" in page
    assert '"decision":"go"' in page
    assert prompt_file in page
    assert "2 content block(s)" in page
    assert "**verbatim**" in page

    events = [e for e in read_trace(ledger) if e["node"] == "handoffs"]
    assert events == [
        {"node": "handoffs", "phase": "exit", "handoff": Path(filename).stem, "file": filename}
    ]


@pytest.mark.parametrize(("filename", "prompt_file"), HANDOFFS)
def test_a_later_firing_is_kept_beside_the_handoff_rather_than_over_it(
    tmp_path: Path, filename: str, prompt_file: str
) -> None:
    """Later firings are kept, and kept out of the file a human opens.

    Discarding them would lose the role's own turns; overwriting the first would replace the handoff
    with the conversation that followed it, which is the failure this numbering exists to prevent —
    the file would still be there, still look right, and no longer be the input the upstream role sent.
    The first collision is `invocation-2`, so the name reads as "the second invocation".
    """
    ledger = _ledger(tmp_path)
    recorder = _recorder(ledger, filename, prompt_file)
    recorder._before_invocation(_event(_text("the handoff")))
    recorder._before_invocation(_event(_text("a later turn")))
    recorder._before_invocation(_event(_text("a third turn")))

    stem = Path(filename).stem
    assert "the handoff" in (_artifacts(ledger) / filename).read_text()
    assert "a later turn" not in (_artifacts(ledger) / filename).read_text()
    assert "a later turn" in (_artifacts(ledger) / f"handoffs/{stem}/invocation-2.md").read_text()
    assert "a third turn" in (_artifacts(ledger) / f"handoffs/{stem}/invocation-3.md").read_text()

    files = [e["file"] for e in read_trace(ledger) if e["node"] == "handoffs"]
    assert files == [
        filename,
        f"handoffs/{stem}/invocation-2.md",
        f"handoffs/{stem}/invocation-3.md",
    ]


def test_the_two_handoffs_do_not_share_a_directory(tmp_path: Path) -> None:
    """The overflow directory is derived from the filename, so the two recorders cannot collide.

    `handoff` defaults to `Path(filename).stem`, which is what keeps the three names — the file, the
    trace label and the overflow directory — in agreement without a call site restating them. Two
    recorders sharing one directory would interleave the architect's later turns with the developer's
    and number them against each other's count.
    """
    ledger = _ledger(tmp_path)
    for filename, prompt_file in HANDOFFS:
        recorder = _recorder(ledger, filename, prompt_file)
        assert recorder.handoff == Path(filename).stem
        recorder._before_invocation(_event(_text(f"{filename} first")))
        recorder._before_invocation(_event(_text(f"{filename} second")))

    root = _artifacts(ledger)
    assert (root / "handoffs/business_to_sa/invocation-2.md").read_text().count(
        f"{BUSINESS_TO_SA} second"
    ) == 1
    assert (root / "handoffs/sa_to_dev/invocation-2.md").read_text().count(
        f"{SA_TO_DEV} second"
    ) == 1


def test_an_explicit_handoff_label_overrides_the_filename_stem(tmp_path: Path) -> None:
    """The seam a caller can use to record a third handoff without minting a `_TITLES` entry.

    An unknown filename falls back to a title built from the label, which is never wrong, only terse —
    the recording is read on its own, out of the directory listing that would otherwise supply context.
    """
    ledger = _ledger(tmp_path)
    recorder = NodeInputRecorder(
        ledger,
        filename="extra.md",
        prompt_file="grounding/prompts/business.md",
        handoff="dev_to_ex",
    )
    assert recorder.handoff == "dev_to_ex"
    assert recorder.directory == "handoffs/dev_to_ex"
    recorder._before_invocation(_event(_text("body")))
    page = (_artifacts(ledger) / "extra.md").read_text()
    assert page.startswith("# dev_to_ex: what the receiving role was sent")


# --- the cases where nothing should be written --------------------------------------------------


@pytest.mark.parametrize("messages", [None, []])
def test_an_event_with_no_messages_records_nothing_at_all(tmp_path: Path, messages: Any) -> None:
    """Nothing, and specifically **not an empty file**.

    The deprecated `Agent.structured_output_async` fires `BeforeInvocationEvent` with `messages=None`
    (`strands/agent/agent.py:962`), so this is a live path on every structured-output call. An empty
    `business_to_sa.md` would read as "the architect was sent nothing", which is a stronger and wronger
    claim than the absence of a file.
    """
    ledger = _ledger(tmp_path)
    for filename, prompt_file in HANDOFFS:
        _recorder(ledger, filename, prompt_file)._before_invocation(_event(messages))
    assert list(_artifacts(ledger).iterdir()) == []
    assert [e for e in read_trace(ledger) if e["node"] == "handoffs"] == []


def test_a_ledger_with_no_artifacts_dir_records_nothing_and_raises_nothing(
    tmp_path: Path,
) -> None:
    """A resumed run whose `ledger.json` predates `artifacts_dir` has nowhere correct to write.

    `None` rather than a raise, and `None` rather than inventing a directory: `write_execution_artifact`
    documents why guessing one is wrong, and this is an observational write on the path of a paid run.
    Recording nothing is the honest outcome, and it must be silent — a recorder that raised here would
    cost the run its work to protect its audit trail.
    """
    ledger = _ledger(tmp_path)
    root = _artifacts(ledger)
    del ledger["artifacts_dir"]

    for filename, prompt_file in HANDOFFS:
        _recorder(ledger, filename, prompt_file)._before_invocation(_event(_text("hello")))

    assert list(root.iterdir()) == []
    assert [e for e in read_trace(ledger) if e["node"] == "handoffs"] == []


def test_a_blank_artifacts_dir_is_treated_as_absent(tmp_path: Path) -> None:
    """An empty string would resolve to the *working directory*, which is the checkout in this suite.

    `_artifacts_root` returns None for a falsy value for exactly that reason: `Path("").resolve()` is
    the cwd, so the recording would land beside the source tree rather than nowhere.
    """
    ledger = _ledger(tmp_path)
    root = _artifacts(ledger)
    ledger["artifacts_dir"] = ""
    _recorder(ledger, BUSINESS_TO_SA, ARCHITECT_PROMPT_FILE)._before_invocation(
        _event(_text("hello"))
    )
    assert list(root.iterdir()) == []


# --- rendering ----------------------------------------------------------------------------------


def test_a_non_text_block_is_named_rather_than_silently_dropped(tmp_path: Path) -> None:
    """A recording that omits part of the input is a partial view that reads as a complete one.

    The same defect `nodes.diff`'s `DIFF_UNAVAILABLE` exists to avoid. An image, a tool use or a
    reasoning block cannot be reproduced as text, so it is named — and the block count in the heading
    includes it, which is what stops a reader concluding the model was sent two blocks when it was
    sent three.
    """
    ledger = _ledger(tmp_path)
    _recorder(ledger, BUSINESS_TO_SA, ARCHITECT_PROMPT_FILE)._before_invocation(
        _event(
            [
                {
                    "role": "user",
                    "content": [
                        {"text": "the requirements"},
                        {"image": {"format": "png"}},
                        {"toolUse": {"name": "search_code"}},
                        "not even a dict",
                    ],
                }
            ]
        )
    )

    page = (_artifacts(ledger) / BUSINESS_TO_SA).read_text()
    assert "the requirements" in page
    assert "_non-text block, not reproduced: image_" in page
    assert "_non-text block, not reproduced: toolUse_" in page
    assert "_non-text block, not reproduced: str_" in page
    assert "4 content block(s)" in page


def test_every_message_and_block_is_labelled_with_its_position(tmp_path: Path) -> None:
    """The input is a conversation, so a reader has to be able to tell whose turn a block was.

    A message with no `role` is labelled `unknown` rather than guessed at, and a message that is not a
    dict at all contributes nothing — neither may raise, because this runs inside a `BeforeInvocationEvent`
    on a paid call.
    """
    ledger = _ledger(tmp_path)
    _recorder(ledger, SA_TO_DEV, DEVELOPER_PROMPT_FILE)._before_invocation(
        _event(
            [
                {"role": "user", "content": [{"text": "first"}, {"text": "second"}]},
                {"content": [{"text": "roleless"}]},
                "not a message",
                {"role": "assistant", "content": [{"text": "third"}]},
            ]
        )
    )

    page = (_artifacts(ledger) / SA_TO_DEV).read_text()
    assert "### Message 1 (user), block 1" in page
    assert "### Message 1 (user), block 2" in page
    assert "### Message 2 (unknown), block 1" in page
    assert "### Message 4 (assistant), block 1" in page
    assert "4 content block(s)" in page


def test_the_fence_is_longer_than_any_backtick_run_in_the_text() -> None:
    """A design document is markdown and can contain fenced code and a textual diagram.

    A fixed three-backtick fence would end the block at the *document's* own fence, and everything
    after it would render as prose — so the recording would misrepresent what the agent was sent, which
    is the one thing this file exists to get right. The fence is one backtick longer than the longest
    run inside, with three as the floor.
    """
    assert _fenced("plain") == "```\nplain\n```"
    assert _fenced("before\n```\ncode\n```\nafter") == "````\nbefore\n```\ncode\n```\nafter\n````"
    assert _fenced("a ````` b") == "``````\na ````` b\n``````"
    # An inline single backtick must not inflate the fence past the floor.
    assert _fenced("call `f()`") == "```\ncall `f()`\n```"


def test_a_prompt_containing_a_fence_is_still_reproduced_verbatim(tmp_path: Path) -> None:
    """The renderer and the fence chooser, together, on the input that motivated the chooser."""
    ledger = _ledger(tmp_path)
    design = "# Design\n\n```mermaid\ngraph TD\n  A --> B\n```\n"
    _recorder(ledger, SA_TO_DEV, DEVELOPER_PROMPT_FILE)._before_invocation(_event(_text(design)))
    page = (_artifacts(ledger) / SA_TO_DEV).read_text()
    assert f"````\n{design}\n````" in page


# --- the manifest: a pointer to the artifact, not a second copy of it ---------------------------
#
# A recorded artifact block would be a second copy of `requirements.json` or `design.json`, which sit
# in the same run's directory, and it is nearly the whole size of the record. **The saving is disk
# and readability, not tokens**: this record is written after the call
# and is never sent to a model, so nothing below is a claim about a prompt.


def _design_payload() -> dict[str, Any]:
    """The `design_gate` payload the Developer is handed: the buildable design plus the brief.

    The real shape, wrapper included, because the wrapper is why recognition cannot just look at the
    outermost object: it carries `requirements` (the brief) and `design` (the artifact), and only the
    nested one has a `stories` key.
    """
    return {
        "design": {
            "markdown": "# Design Overview\n\nARCHITECT PROSE, reproduced nowhere in a manifest.",
            "stories": [
                {"id": "S1", "title": "Add the company registry", "description": "Create it."},
                {"id": "S2", "title": "Stamp the company on a booking", "description": "Do it."},
            ],
            "guidance": {"queries": ["company"], "sources": ["lk::a"], "fallback_used": False},
        },
        "requirements": [{"id": "R1", "statement": "WHEN a company joins THE estate SHALL ..."}],
    }


def _artifact_block(payload: dict[str, Any]) -> dict[str, Any]:
    """One content block, spelled the way `Graph._build_node_input` spells an upstream payload."""
    return {"text": f"\nFrom design_gate:\n  - Agent: {json.dumps(payload)}"}


def _json_bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def test_an_artifact_block_becomes_a_pointer_and_a_field_summary(tmp_path: Path) -> None:
    """The artifact is in the run directory already; a second 200 KB copy here buries the record.

    What replaces it has to answer the two questions the bytes answered — *which* artifact was sent,
    and *how big* each of its fields was — because "not reproduced" on its own would make the record
    the partial view read as a complete one that `nodes.diff`'s `DIFF_UNAVAILABLE` exists to avoid. So:
    a pointer to the file that holds the bytes, and a per-field byte and item count.
    """
    ledger = _ledger(tmp_path)
    payload = _design_payload()
    _recorder(ledger, SA_TO_DEV, DEVELOPER_PROMPT_FILE)._before_invocation(
        _event(
            [
                {
                    "role": "user",
                    "content": [
                        {"text": "Original Task: build the thing"},
                        _artifact_block(payload),
                    ],
                }
            ]
        )
    )
    page = (_artifacts(ledger) / SA_TO_DEV).read_text()

    manifest = page.split("### Message 1 (user), block 2", 1)[1]
    # The pointer, both spellings of the artifact: the recorded JSON and the rendered document.
    assert "_Recorded artifact, summarised rather than reproduced:" in manifest
    assert "`design.json`" in manifest
    assert "`design.md`" in manifest
    # The per-field summary, with the item counts that make a field's weight readable.
    assert "| field | bytes | items |" in manifest
    assert f"| `design` | {_json_bytes(payload['design']):,} | 3 |" in manifest
    assert f"| `design.markdown` | {_json_bytes(payload['design']['markdown']):,} | - |" in manifest
    assert f"| `design.stories` | {_json_bytes(payload['design']['stories']):,} | 2 |" in manifest
    # Two levels: the wrapper's fields and the artifact's own, which is where the weight is. A third
    # would recurse into the items, which is `verbosity.py`'s measurement rather than this one.
    assert "| `design.guidance` |" in manifest
    assert "`design.guidance.queries`" not in manifest
    assert f"| `requirements` | {_json_bytes(payload['requirements']):,} | 1 |" in manifest
    # Not the bytes themselves.
    assert "ARCHITECT PROSE" not in page
    assert '"title"' not in page
    # The blocks are still all there and still counted, and the non-artifact one is untouched.
    assert "2 content block(s)" in page
    assert "Original Task: build the thing" in page
    # The one claim the figures above must not be read as.
    assert "saves no model tokens" in page

    events = [e for e in read_trace(ledger) if e["node"] == "handoffs"]
    assert [e["file"] for e in events] == [SA_TO_DEV]


def test_a_non_artifact_block_is_still_verbatim(tmp_path: Path) -> None:
    """Only a recorded artifact has a file to point at; everything else is the record or nothing.

    The stakeholder's prompt, the SDK's own section headers and an object that merely decodes are
    reproduced verbatim — `artifact_manifest` returns None for them, so only an artifact block has
    a rendering of its own.
    """
    ledger = _ledger(tmp_path)
    blocks = [
        {"text": "Original Task: run the business for several railway companies at once."},
        {"text": "\nInputs from previous nodes:"},
        # Decodable, and not an artifact: a stakeholder who writes `{"reach": 123}` has put a JSON
        # object in the prompt, which is `extract_json_object`'s own motivating case.
        {"text": '\nFrom req_gate:\n  - Agent: {"reach": 123}'},
    ]
    for block in blocks:
        assert artifact_manifest(block) is None
    # Nothing without a `text` can carry an artifact, and none of these may raise.
    for other in [{"image": {"format": "png"}}, {"toolUse": {"name": "search_code"}}, "a string"]:
        assert artifact_manifest(other) is None
    assert artifact_manifest(None) is None

    _recorder(ledger, BUSINESS_TO_SA, ARCHITECT_PROMPT_FILE)._before_invocation(
        _event([{"role": "user", "content": blocks}])
    )
    page = (_artifacts(ledger) / BUSINESS_TO_SA).read_text()
    for block in blocks:
        assert _fenced(block["text"]) in page


def test_the_story_note_record_holds_each_childs_note_verbatim(tmp_path: Path) -> None:
    """`sa_to_dev.slices.md` records what each fan-out child was sent, verbatim — a
    **story note** per child, small, naming the pages the child is to read.

    The record keeps the bytes because a note is not a
    recorded artifact, so `artifact_manifest` has nothing to point at.
    """
    from autonomous_agent.handoffs import record_slice_inputs

    ledger = _ledger(tmp_path)
    note = (
        "# Hand-off for story S1: Add the company registry\n\n## Read these first\n\n"
        "- `stories/S1.md` — your story\n- `requirements/R1.md` — requirement R1\n"
    )
    record_slice_inputs(
        ledger,
        [
            (
                "S1",
                [
                    {"text": "Original Task: build it"},
                    {"text": "\nFrom design_gate:\n  - Agent: # Hand-off from design_gate\n"},
                    {"text": note},
                ],
            )
        ],
        prompt_file=DEVELOPER_PROMPT_FILE,
    )
    page = (_artifacts(ledger) / SA_TO_DEV_SLICES).read_text(encoding="utf-8")
    assert page.startswith("# ") and "story note" in page.splitlines()[0]
    assert "child developer[S1]" in page
    assert _fenced(note) in page, "the note is recorded verbatim"
    assert "Original Task: build it" in page
    assert "`design.json`" not in page
    events = [e for e in read_trace(ledger) if e["node"] == "handoffs"]
    assert [e["file"] for e in events] == [SA_TO_DEV_SLICES]

    # A recorded-artifact block is the bytes too and never a manifest: the slice record points at
    # no file.
    older = _ledger(tmp_path / "older", task_id="task-b")
    record_slice_inputs(
        older, [("S1", [_artifact_block(_design_payload())])], prompt_file=DEVELOPER_PROMPT_FILE
    )
    older_page = (_artifacts(older) / SA_TO_DEV_SLICES).read_text(encoding="utf-8")
    assert "ARCHITECT PROSE" in older_page and "`design.json`" not in older_page


# --- failure is a trace note, never an exception ------------------------------------------------


def test_a_failure_anywhere_inside_becomes_a_trace_note_instead_of_propagating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """These are observational writes on the path of a paid run, so they must not be able to end one.

    A full disk, a read-only mount or a ledger without an artifacts directory must cost the run its audit
    trail, not its work — the same trade `nodes.diff.render_workspace_diff` and `cli._drive_or_halt`
    make. The note names the exception type and its message, because "the recording did not happen" on
    its own tells a reader nothing about which of those it was.
    """
    from autonomous_agent import handoffs

    def explode(*args: Any, **kwargs: Any) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(handoffs, "write_execution_artifact", explode)
    ledger = _ledger(tmp_path)

    # Must not raise.
    _recorder(ledger, BUSINESS_TO_SA, ARCHITECT_PROMPT_FILE)._before_invocation(
        _event(_text("the handoff"))
    )

    notes = [e for e in read_trace(ledger) if e["node"] == "handoffs"]
    assert len(notes) == 1
    assert notes[0]["phase"] == "failed"
    assert notes[0]["handoff"] == "business_to_sa"
    assert notes[0]["why"] == "OSError: No space left on device"
    assert not (_artifacts(ledger) / BUSINESS_TO_SA).exists()


def test_a_recorder_that_cannot_even_trace_stays_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`append_trace` needs an openable file, so it can fail for the same reason the write just did.

    A recorder that raised while reporting that it could not record would defeat the whole point, so
    `_note` catches broadly and falls back to a `logger.debug` — the one place this module logs,
    because everything else here has the ledger.
    """
    from autonomous_agent import handoffs

    def explode(*args: Any, **kwargs: Any) -> None:
        raise OSError("read-only file system")

    monkeypatch.setattr(handoffs, "write_execution_artifact", explode)
    monkeypatch.setattr(handoffs, "append_trace", explode)
    ledger = _ledger(tmp_path)

    # Must not raise, and must leave nothing behind.
    _recorder(ledger, SA_TO_DEV, DEVELOPER_PROMPT_FILE)._before_invocation(
        _event(_text("the handoff"))
    )
    assert read_trace(ledger) == []


def test_an_unwritable_record_costs_the_record_and_not_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The module's standing property, on the manifest path — which has two failure modes of its own.

    The manifest parses model output and reads a ledger, on the path of a paid run, so it has to fail
    in the one direction that costs the run nothing. Two ways it can fail, and they degrade
    differently on purpose:

    - the **write** fails: a trace note and no file. The manifest decides what is
      written, not what happens when writing is impossible.
    - the **manifest** cannot be built: the block is recorded **verbatim** instead. That is a bigger
      file, never a lost one — the opposite trade would lose the only record of what a role was sent
      in order to save disk, which is the wrong way round for an observational write.
    """
    from autonomous_agent import handoffs

    def explode(*args: Any, **kwargs: Any) -> None:
        raise OSError("No space left on device")

    payload = _design_payload()
    messages = [{"role": "user", "content": [_artifact_block(payload)]}]

    monkeypatch.setattr(handoffs, "write_execution_artifact", explode)
    unwritable = _ledger(tmp_path / "unwritable")
    # Must not raise.
    _recorder(unwritable, SA_TO_DEV, DEVELOPER_PROMPT_FILE)._before_invocation(_event(messages))
    notes = [e for e in read_trace(unwritable) if e["node"] == "handoffs"]
    assert [(n["phase"], n["why"]) for n in notes] == [
        ("failed", "OSError: No space left on device")
    ]
    assert not (_artifacts(unwritable) / SA_TO_DEV).exists()
    monkeypatch.undo()

    monkeypatch.setattr(handoffs, "extract_json_object", explode)
    unsummarisable = _ledger(tmp_path / "unsummarisable")
    # Must not raise either, and must still record the input.
    _recorder(unsummarisable, SA_TO_DEV, DEVELOPER_PROMPT_FILE)._before_invocation(_event(messages))
    page = (_artifacts(unsummarisable) / SA_TO_DEV).read_text()
    assert "ARCHITECT PROSE" in page
    assert "| field | bytes | items |" not in page, "no manifest was built, so none is claimed"
    assert [e["phase"] for e in read_trace(unsummarisable) if e["node"] == "handoffs"] == ["exit"]


def test_a_recorder_registers_itself_for_the_only_event_that_carries_the_input() -> None:
    """`BeforeInvocationEvent` is writable by hooks precisely because it *is* the input.

    Asserted because a recorder registered for anything else would silently record nothing on every
    run: there is no other control point that sees these bytes, and the failure would look exactly like
    a handoff that never happened.
    """
    registered: list[Any] = []

    class Registry:
        def add_callback(self, event: type, callback: Any) -> None:
            registered.append((event, callback))

    recorder = NodeInputRecorder({}, filename=BUSINESS_TO_SA, prompt_file=ARCHITECT_PROMPT_FILE)
    recorder.register_hooks(cast(Any, Registry()))
    assert [event for event, _ in registered] == [BeforeInvocationEvent]
    assert registered[0][1].__self__ is recorder
