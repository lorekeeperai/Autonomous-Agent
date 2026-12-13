"""Run state and on-disk artifacts, on a real filesystem.

The ledger is the dict handed to Strands as `invocation_state`, so everything the *product* puts in it
must stay JSON-serializable: Strands persists it in the graph checkpoint across interrupt/resume, which
is why `json.dumps` appears in two tests below rather than being taken on trust. The product's
discipline says nothing
about what **Strands** writes into the same dict, and it writes five keys of its own, one an `Agent`. The
last section of this file covers that; `ledger.ledger_document` is what persisting the ledger goes
through.

`_SUBDIRS` is `("workspace", "shared")`: `workspace/` is the Developer's jail, and `shared/` is the
directory the authoring roles reach through the three shared tools and nothing else, recorded as
`ledger["shared"]` and resolved by `shared_dir`. With one
Developer and one of each artifact there is nothing to put in any other directory.
`write_spec_artifact` is
where "save the document to the artifacts directory once completed" is discharged —
once, for all three documents, so three separate gates cannot drift on where a document goes.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.ledger import (
    PROMPT_BEGIN,
    PROMPT_END,
    RUN_DOCUMENTS,
    RUN_INPUT_DOCUMENT,
    SPEC_ARTIFACTS,
    UNSERIALISABLE_VALUE,
    append_trace,
    execution_dir_name,
    ledger_document,
    new_run,
    prompt_composition,
    prompt_document,
    prompt_from_document,
    read_trace,
    shared_dir,
    write_artifact,
    write_execution_artifact,
    write_prompt_document,
    write_shared,
    write_spec_artifact,
)

#: A fixed instant, so every asserted directory name is a property of the code rather than of when
#: the suite ran: 10:42 UTC on the day of the worked example in `execution_dir_name`'s docstring.
#: Chosen with a UTC hour that differs from most local ones, so a `.astimezone()` regression shows
#: up as a wrong name instead of passing on the CI box and failing in Europe.
FIXED_STARTED_AT = 1786963320.0
FIXED_STAMP = "17082026T1042"


def _settings(tmp_path: Path) -> Settings:
    """Both output roots pinned into `tmp_path`, and both are load-bearing.

    `AA_ARTIFACTS_DIR` is here for the same reason `AA_RUNS_DIR` is, and the reason is written out
    in `test_config.py::test_missing_lorekeeper_python_is_a_config_error`: these paths are resolved
    against the **working directory**, so a test that leaves either at its default writes into
    whatever directory pytest was launched from - which for this suite is the checkout. `new_run`
    creates an execution directory unconditionally, so unpinned, a bare
    `pytest tests/unit/test_ledger.py` would leave real `artifacts/17082026T1042_run-1*` directories
    behind in the source tree.
    """
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        }
    )


def test_new_run_creates_only_the_workspace_and_the_shared_directory(tmp_path: Path) -> None:
    """`workspace/` and `shared/` are the whole run tree: the Developer's jail and the directory the
    authoring roles reach through the shared tools. Nothing else is created up front.

    There is no `implementations/` and no `reviews/`: there is one
    Developer and one of each artifact, so `implementation.json` and `tasks.json` sit at the top of the
    run directory beside `requirements.json` and `design.json`. Asserted as absence as well as
    presence, because `HALT.md`'s artifact trail lists what exists, so an empty directory would point a
    human at nothing. `shared/` is created empty here and filled by the gates and the roles as the
    run goes.
    """
    led = new_run(_settings(tmp_path), "run-1")
    run_dir = Path(led["run_dir"])
    assert Path(led["workspace"]).is_dir()
    assert sorted(p.name for p in run_dir.iterdir()) == ["shared", "workspace"]


def test_new_run_creates_the_shared_directory(tmp_path: Path) -> None:
    """`shared/` beside `workspace/`, recorded as `ledger["shared"]`
    (a `str`, like every path the product writes into the ledger, so the checkpoint round-trips) and
    resolved by `shared_dir`. A ledger without the field gets a `KeyError` that says so rather
    than an invented directory — the same rule `write_execution_artifact` follows for `artifacts_dir`.
    """
    led = new_run(_settings(tmp_path), "run-1")
    run_dir = Path(led["run_dir"])
    assert led["shared"] == str(run_dir / "shared")
    assert Path(led["shared"]).is_dir()
    assert not any(Path(led["shared"]).iterdir())
    assert Path(led["shared"]) != Path(led["workspace"])
    assert shared_dir(led) == (run_dir / "shared").resolve()
    assert shared_dir(led).is_absolute()
    json.dumps(led)
    with pytest.raises(KeyError, match="shared"):
        shared_dir({k: v for k, v in led.items() if k != "shared"})


def test_the_ledger_records_the_three_joins_and_stays_json_serialisable(tmp_path: Path) -> None:
    """The key set is a contract: `resume` rehydrates this dict, and the gates read it by subscript.

    `requirement_ids`, `story_ids` and `task_ids` are the three joins the gates check against, each
    written by the gate that first validates the artifact carrying it — `req_gate`, `design_gate`,
    `task_gate`. They start empty rather than absent so a gate that runs before its predecessor read
    something gets `[]` instead of a `KeyError` inside a node.

    There is no `iteration` and no `story_waves`: there is no loop to count and no fan-out to schedule.
    Asserted as absence because a reader of either would otherwise fail
    far from here.
    """
    led = new_run(_settings(tmp_path), "run-1", started_at=FIXED_STARTED_AT)
    assert set(led) == {
        "run_id",
        "mode",
        "implement_code",
        "run_dir",
        "workspace",
        "shared",
        "artifacts_dir",
        "started_at",
        "requirement_ids",
        "story_ids",
        "task_ids",
        "models_by_role",
    }
    assert led["requirement_ids"] == []
    assert led["story_ids"] == []
    assert led["task_ids"] == []
    assert "iteration" not in led
    assert "story_waves" not in led
    json.dumps(led)  # invocation_state is checkpointed by Strands; must round-trip


def test_the_ledger_records_whether_the_run_implements_code(tmp_path: Path) -> None:
    """Recorded because it changes what a run *is*, and a reader must not have to infer it.

    With it false the deliverable is three documents and nothing writes a source file, so an absent
    `implementation.json` is the expected outcome rather than a missing one — and a reader of
    `ledger.json` should not have to tell those apart by absence.
    """
    plain = new_run(_settings(tmp_path / "off"), "run-1")
    assert plain["implement_code"] is False

    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "on" / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "on" / "artifacts"),
            "AA_IMPLEMENT_CODE": "1",
        }
    )
    assert new_run(settings, "run-2")["implement_code"] is True


def test_write_artifact_is_confined_to_the_run_dir(tmp_path: Path) -> None:
    led = new_run(_settings(tmp_path), "run-1")
    p = write_artifact(led, "design.md", "# design")
    assert p.read_text() == "# design"
    assert p.parent == Path(led["run_dir"])


def test_trace_appends_one_json_object_per_line(tmp_path: Path) -> None:
    led = new_run(_settings(tmp_path), "run-1")
    append_trace(led, {"node": "business", "phase": "exit"})
    append_trace(led, {"node": "architect_design", "phase": "enter"})
    events = read_trace(led)
    assert [e["node"] for e in events] == ["business", "architect_design"]


def test_write_artifact_rejects_path_traversal(tmp_path: Path) -> None:
    led = new_run(_settings(tmp_path), "run-1")
    with pytest.raises(ValueError):
        write_artifact(led, "../escape.txt", "content")


def test_write_artifact_rejects_absolute_path(tmp_path: Path) -> None:
    led = new_run(_settings(tmp_path), "run-1")
    with pytest.raises(ValueError):
        write_artifact(led, "/tmp/escape.txt", "content")


def test_write_shared_is_jailed_to_the_shared_directory_and_replaces_whole(tmp_path: Path) -> None:
    """`write_shared`: `write_artifact`'s sibling for the
    gates' pages under `shared/`, jailed by `shared_workspace.resolve_inside` — the same rule the
    roles' `shared_write` is under — creating parents, and replacing the file whole (temporary file
    plus `os.replace`), so a role reading the page concurrently sees the old or the new one, never a
    torn one. A ledger that records no `shared` directory gets `shared_dir`'s `KeyError`, not a
    directory invented for it."""
    led = new_run(_settings(tmp_path), "run-1")
    page = write_shared(led, "requirements/R7.md", "# R7: the first page\n")
    assert page == shared_dir(led) / "requirements" / "R7.md"
    assert page.read_text(encoding="utf-8") == "# R7: the first page\n"
    assert write_shared(led, "requirements/R7.md", "# R7: replaced\n") == page
    assert page.read_text(encoding="utf-8") == "# R7: replaced\n"
    assert [q.name for q in page.parent.iterdir()] == ["R7.md"], "no temporary file left behind"
    for outside in ("../escape.md", "/tmp/escape.md", "requirements/../escape.md", ""):
        with pytest.raises(ValueError):
            write_shared(led, outside, "x")
    assert sorted(q.name for q in shared_dir(led).rglob("*")) == ["R7.md", "requirements"]
    with pytest.raises(KeyError, match="shared"):
        write_shared({k: v for k, v in led.items() if k != "shared"}, "x.md", "x")


def test_the_execution_directory_name_is_day_first_utc_and_task_stamped(tmp_path: Path) -> None:
    """The whole name, asserted against a fixed instant rather than against the wall clock.

    `started_at` is a caller-supplied POSIX timestamp precisely so this assertion is possible: a
    test that let the function read a clock could only check the shape, and the two decisions worth
    protecting are the *order* of the fields (day-first, which does not sort chronologically) and
    the *zone* (UTC, so two machines cannot disagree about which run came first). Both are silent
    when wrong - a name is still produced either way.
    """
    assert (
        execution_dir_name("propagate-shared-entity-v2", FIXED_STARTED_AT)
        == "17082026T1042_propagate-shared-entity-v2"
    )
    led = new_run(
        _settings(tmp_path),
        "run-1",
        task_id="propagate-shared-entity-v2",
        started_at=FIXED_STARTED_AT,
    )
    created = Path(led["artifacts_dir"])
    assert created.name == "17082026T1042_propagate-shared-entity-v2"
    assert created.is_dir(), "the directory is created, not merely named"


def test_the_task_id_falls_back_to_the_run_id(tmp_path: Path) -> None:
    """The pipeline has no concept of a task, so the CLI passes nothing and must still get a name.

    Only the benchmark harness knows a task id; a CLI run is identified by `cli-<sha1(prompt)[:8]>`.
    An empty `task_id` reaching the name would produce a trailing-underscore directory that says
    nothing about which run wrote it, which is the one thing the name exists to say.
    """
    led = new_run(_settings(tmp_path), "cli-9f2a1b3c", started_at=FIXED_STARTED_AT)
    assert Path(led["artifacts_dir"]).name == f"{FIXED_STAMP}_cli-9f2a1b3c"


def test_two_executions_in_one_minute_do_not_share_a_directory(tmp_path: Path) -> None:
    """Minute resolution plus a task id is not unique, so a collision must be visible in the name.

    A `--dry-run` and a `blocked` trial both return in seconds, so several executions of one task
    genuinely land in the same minute. Merging their handoff prompts into one directory would make
    every one of them unreadable - the same failure the harness documents about a shared
    `trace.jsonl`. The first collision is `-2`, so the suffix reads as "the second execution",
    rather than an off-by-one `-1`.
    """
    settings = _settings(tmp_path)
    first = new_run(settings, "run-1", task_id="same-task", started_at=FIXED_STARTED_AT)
    second = new_run(settings, "run-2", task_id="same-task", started_at=FIXED_STARTED_AT)
    assert Path(first["artifacts_dir"]).name == f"{FIXED_STAMP}_same-task"
    assert Path(second["artifacts_dir"]).name == f"{FIXED_STAMP}_same-task-2"
    assert first["artifacts_dir"] != second["artifacts_dir"]


def test_the_artifacts_path_is_recorded_absolute_and_stays_json_serialisable(
    tmp_path: Path,
) -> None:
    """Recorded rather than recomputed, and as a `str` - both constraints, in one place.

    Recorded because `resume` rehydrates the ledger from `ledger.json` and never calls `new_run`:
    anything deriving this path from the clock downstream would mint a second directory on every
    resume. Absolute because a resumed run's working directory is not guaranteed to be the original
    one. And a `str`, not a `Path`, because the ledger is handed to Strands as `invocation_state`
    and checkpointed - `json.dumps` on a `Path` raises, so this would fail at interrupt time, i.e.
    exactly when a human is already waiting.
    """
    led = new_run(_settings(tmp_path), "run-1", started_at=FIXED_STARTED_AT)
    assert isinstance(led["artifacts_dir"], str)
    assert Path(led["artifacts_dir"]).is_absolute()
    assert led["started_at"] == FIXED_STARTED_AT
    assert isinstance(led["started_at"], float)
    json.dumps(led)  # the checkpoint's round-trip, with the artifacts keys present


def test_write_execution_artifact_creates_nested_handoff_paths(tmp_path: Path) -> None:
    """The overflow handoff path is two levels deep and nothing pre-creates it.

    `handoffs/<stem>/invocation-<n>.md` is written by `NodeInputRecorder` for every firing after the
    first, so the parents have to be made on the way rather than by whoever happens to write first -
    and it lands under the *execution* root, not `runs/<id>/`, which is what makes the two records
    separable when a human reads one of them.
    """
    led = new_run(_settings(tmp_path), "run-1", task_id="t", started_at=FIXED_STARTED_AT)
    written = write_execution_artifact(led, "handoffs/sa_to_dev/invocation-2.md", "# brief")
    assert written.read_text() == "# brief"
    assert written.relative_to(Path(led["artifacts_dir"])) == Path(
        "handoffs/sa_to_dev/invocation-2.md"
    )


def test_write_execution_artifact_refuses_to_escape_its_root(tmp_path: Path) -> None:
    """The relative path is assembled from caller-supplied values, so `..` is reachable input.

    The same guard `write_artifact` has, for the same reason - and it has to be tested separately
    because it checks a *different* root: a path that is safely inside `runs/<id>/` may still be
    outside the execution directory. `..` is refused outright rather than merely checked for escape,
    because the escape test stops a path leaving the root but not one moving around inside it.
    """
    led = new_run(_settings(tmp_path), "run-1", task_id="t", started_at=FIXED_STARTED_AT)
    with pytest.raises(ValueError, match="Path traversal"):
        write_execution_artifact(led, "../../escape.md", "content")
    with pytest.raises(ValueError, match="Path traversal"):
        write_execution_artifact(led, "/tmp/escape.md", "content")


def test_write_execution_artifact_refuses_a_ledger_that_has_no_artifacts_dir(
    tmp_path: Path,
) -> None:
    """A ledger without the field must fail, not invent a directory.

    The path is computed exactly once, in `new_run`, and recorded; that is the whole mechanism by
    which a resumed run writes where the original run wrote. A fallback here would quietly restore
    the failure the recording exists to prevent, and would do it on the resume path, which is the
    one nobody runs by accident.
    """
    led = new_run(_settings(tmp_path), "run-1", started_at=FIXED_STARTED_AT)
    del led["artifacts_dir"]
    with pytest.raises(KeyError):
        write_execution_artifact(led, "sa_to_dev.md", "content")


# --- write_spec_artifact: the run's three documents, written to both roots -----------------------


@pytest.mark.parametrize("name", list(RUN_DOCUMENTS))
def test_a_spec_document_is_written_to_both_roots_and_both_paths_are_returned(
    tmp_path: Path, name: str
) -> None:
    """Twice, on purpose, because the two roots answer different questions.

    `runs/<id>/<name>` is the pipeline's working record - what the next gate and `HALT.md`'s artifact
    trail read back. `<artifacts_dir>/<ddmmyyyy>T<hhmm>_<task-id>/<name>` is the **deliverable**: the
    copy a human is handed, beside the handoff prompts for the same execution. That second write is
    what "save it in the artifacts directory once completed" means, and it happens here, once, so the
    three gates that produce these documents cannot drift on where one goes.

    Both paths are returned rather than one, because the caller has to be able to say which copies
    exist: the artifacts half degrades to `None` (see below), and a gate that only knew the run path
    could not tell a run that produced a deliverable from one that did not.
    """
    led = new_run(_settings(tmp_path), "run-1", task_id="t", started_at=FIXED_STARTED_AT)
    markdown = f"# {name}\n\ncontent\n"

    run_copy, artifacts_copy = write_spec_artifact(led, name, markdown)

    assert run_copy == Path(led["run_dir"]) / name
    assert run_copy.read_text() == markdown
    assert artifacts_copy is not None
    assert artifacts_copy == Path(led["artifacts_dir"]) / name
    assert artifacts_copy.read_text() == markdown
    assert read_trace(led) == [], "nothing failed, so nothing is noted"


def test_the_three_documents_are_the_only_names_accepted(tmp_path: Path) -> None:
    """`RUN_DOCUMENTS` is the single statement of what a run produces, and this is what makes it one.

    The path is otherwise assembled from a caller's string into two roots. A gate that asked for
    `requirements.MD`, `tasks.markdown` or a name it built from model output would put a file in the
    deliverable directory that `HALT.md`'s artifact trail does not list and no reader expects.

    Both tuples are pinned, because they are **different tuples** and the difference
    is load-bearing: `SPEC_ARTIFACTS` is what the authoring roles produce, one document per role, and
    `grounding/guidance.py` joins it positionally against `AUTHORING_ROLES`; `RUN_DOCUMENTS` adds
    `prompt.md`, which no role authors, and is what may be written to a path. Widening the first would
    silently give the guidance table a fourth row with no role behind it.
    """
    led = new_run(_settings(tmp_path), "run-1", started_at=FIXED_STARTED_AT)
    assert SPEC_ARTIFACTS == ("requirements.md", "design.md", "tasks.md")
    assert RUN_DOCUMENTS == ("requirements.md", "design.md", "tasks.md", "prompt.md")
    assert RUN_INPUT_DOCUMENT not in SPEC_ARTIFACTS, "no role authors the prompt"
    for rejected in ("status.md", "requirements.MD", "../escape.md", "requirements.json"):
        with pytest.raises(ValueError, match="is not one of the run's documents"):
            write_spec_artifact(led, rejected, "# content")


# --- prompt.md: the run's input, written as a document -------------------------------------------


def test_the_prompt_document_reproduces_the_prompt_verbatim_between_the_markers(
    tmp_path: Path,
) -> None:
    """Verbatim is the whole point of this document, so this is the assertion that matters.

    The prompt used here is hostile on purpose and every part of it earns its place: a markdown
    heading (a fence-or-quote rendering would mangle it), a `---` of its own, trailing whitespace on a
    line, an internal blank line, and no closing newline — the one difference the document is allowed
    to introduce.

    **This splits on the sentinels, not on `PROMPT_RULE`.**
    A rule marks one end only: nothing says where the prompt *stops*, so
    a truncated file is indistinguishable from a short prompt, and the `---` in the prompt above is
    exactly the reason the last rule cannot be the boundary either. A prompt can hold a rule of its
    own: the multirepo harness appends an environment
    preamble to the task text with one between them.
    """
    led = new_run(_settings(tmp_path), "run-1", task_id="t", started_at=FIXED_STARTED_AT)
    prompt = "# Do the thing\n\nwith trailing space   \n\n---\n\nand a second half"

    run_copy, artifacts_copy = write_prompt_document(led, prompt, source="cli", reference="MVP-4")

    document = run_copy.read_text()
    assert prompt_from_document(document) == prompt + "\n", "verbatim, between the two markers"
    # Both boundaries are stated, and the rule survives as decoration rather than as the contract.
    assert PROMPT_BEGIN in document and PROMPT_END in document
    # **Nothing below the prompt, and no hidden commentary**: no trailer under the prompt, and no
    # HTML comments, which many markdown previewers show unstyled.
    assert document.endswith(PROMPT_END + "\n"), "the END marker is the file's last line"
    assert "<!--" not in document, "no HTML comments; every explanation is visible prose"
    assert artifacts_copy is not None, "the deliverable copy is the reason this goes through both"
    assert artifacts_copy.read_text() == document
    assert run_copy.name == "prompt.md"


def test_a_prompt_containing_the_markers_is_still_recovered_whole(tmp_path: Path) -> None:
    """A prompt is arbitrary text and may contain the sentinels; nothing is escaped.

    Escaping them would break the one promise this document makes. So the rule is first `BEGIN`, last
    `END` — which recovers the prompt entire — and the header says so, because a silent truncation here
    would misreport the ask a whole run was derived from.
    """
    led = new_run(_settings(tmp_path), "run-1", task_id="t", started_at=FIXED_STARTED_AT)
    prompt = f"before\n{PROMPT_END}\nafter\n{PROMPT_BEGIN}\nand more"

    run_copy, _ = write_prompt_document(led, prompt)

    document = run_copy.read_text()
    assert prompt_from_document(document) == prompt + "\n", "recovered whole despite the collision"
    assert "contains one of the marker lines itself" in document, "and the reader is told"


def test_the_prompt_document_states_the_size_of_what_it_delimits(tmp_path: Path) -> None:
    """Two numbers, so a reader can tell a whole block from a truncated one without any tooling.

    This is the half an end marker alone does not give: the markers say *where* the prompt stops, and
    the counts say whether everything that was supposed to be between them still is.
    """
    led = new_run(_settings(tmp_path), "run-1", task_id="t", started_at=FIXED_STARTED_AT)

    document = prompt_document(led, "one\ntwo\nthree")

    # 14, not 13: the count is over what is actually between the sentinels, which includes the one
    # closing newline this document is allowed to add. Counting the prompt as it arrived would have
    # made the number disagree with the block it describes for every prompt lacking a final newline -
    # i.e. for every prompt typed at a shell.
    assert "14 characters on 3 lines" in document
    assert prompt_from_document(document) == "one\ntwo\nthree\n"


def test_a_document_from_a_build_without_markers_is_not_guessed_at() -> None:
    """`None`, not the whole body.

    A `prompt.md` from a build without markers has no sentinels. Returning its body would claim this
    document's framing prose was part of the ask — a wrong answer dressed as a right one, which is
    worse here than no answer, because the caller is trying to establish what a run was asked.
    """
    assert prompt_from_document("# Prompt — `r`\n\n---\n\nthe ask\n") is None
    assert prompt_from_document("") is None


def test_the_prompt_document_records_where_the_ask_came_from(tmp_path: Path) -> None:
    """The header is provenance, and it is read off the run's own ledger rather than passed twice.

    A reader holding only the deliverable directory has the three documents and the ask — so
    the ask has to say which trigger produced it and what the run was configured to do with it.
    """
    settings = replace(_settings(tmp_path), implement_code=True)
    led = new_run(settings, "run-1", task_id="t", started_at=FIXED_STARTED_AT)

    document = prompt_document(led, "ship it", source="jira", reference="MVP-9")

    assert document.startswith("# Prompt — `run-1`\n")
    assert "**Source:** `jira`" in document
    assert "**Reference:** `MVP-9`" in document
    assert f"**Mode:** {settings.mode}" in document
    assert "**Implementing code:** yes" in document
    assert (
        "not one of its deliverables" in document
    ), "the document must not read as something a role authored"


def test_the_prompt_document_never_raises_on_a_ledger_that_says_little(tmp_path: Path) -> None:
    """Written before the graph is invoked, so a header that raised would cost the run its record.

    Every field degrades to a dash. `{}` is not a shape the product produces — it is the floor: if
    rendering survives an empty dict it survives a ledger from an older build, a hand-made one in a
    test, and a rehydrated one whose keys have moved.
    """
    assert "# Prompt — `—`" in prompt_document({}, "ask")
    assert "**Source:** —" in prompt_document({}, "ask")
    assert "**Reference:** —" in prompt_document({}, "ask", source="cli")
    assert "**Implementing code:** no" in prompt_document({}, "ask")


def test_an_empty_prompt_is_recorded_as_empty_rather_than_left_as_a_blank_file(
    tmp_path: Path,
) -> None:
    """An absent document and an empty one are different findings, so neither may look like the other.

    This is the same rule the build line and the halt writers follow: say what is established. A file
    whose body is nothing at all reads as a write that half failed.
    """
    led = new_run(_settings(tmp_path), "run-1", task_id="t", started_at=FIXED_STARTED_AT)

    run_copy, _ = write_prompt_document(led, "   \n\n  ")

    assert "the trigger produced no prompt text" in run_copy.read_text()


def test_a_failed_artifacts_copy_degrades_to_a_trace_note_and_keeps_the_run_copy(
    tmp_path: Path,
) -> None:
    """The deliverable copy is observational; the run's own record is not. Only one of them may fail.

    A ledger from before `artifacts_dir` existed, a full disk or a read-only mount must cost a run its
    deliverable copy, not its work - the same trade `handoffs` makes, for the same reason. So the
    second write returns `None`, records why in the trace, and **does not raise**; the first is already
    on disk, which is the outcome that matters, and the document is still recoverable from
    `runs/<id>/`.

    Driven by deleting `artifacts_dir` rather than by monkeypatching, because that is the real
    reachable case: `resume` rehydrates the ledger from a `ledger.json` that may predate the field.
    """
    led = new_run(_settings(tmp_path), "run-1", task_id="t", started_at=FIXED_STARTED_AT)
    artifacts_root = Path(led["artifacts_dir"])
    del led["artifacts_dir"]

    run_copy, artifacts_copy = write_spec_artifact(led, "design.md", "# design\n")

    assert artifacts_copy is None
    assert run_copy.read_text() == "# design\n", "the run-dir copy is still on disk"
    assert run_copy == Path(led["run_dir"]) / "design.md"
    assert list(artifacts_root.iterdir()) == []

    notes = [e for e in read_trace(led) if e["node"] == "artifacts"]
    assert len(notes) == 1
    assert notes[0]["phase"] == "failed"
    assert notes[0]["document"] == "design.md"
    assert notes[0]["why"].startswith("KeyError")


def test_a_broken_run_directory_still_fails_loudly(tmp_path: Path) -> None:
    """The asymmetry is the point: the run-dir half raises, so only the *copy* is best-effort.

    A run that cannot write its own record has a broken run directory and should fail where the cause
    is still visible. Degrading both halves would leave a run that reported success with no document
    anywhere - the silent third outcome this pipeline forbids.
    """
    led = new_run(_settings(tmp_path), "run-1", started_at=FIXED_STARTED_AT)
    led["run_dir"] = str(tmp_path / "runs" / "run-1" / "not-a-dir")
    (tmp_path / "runs" / "run-1" / "not-a-dir").write_text("a file, not a directory")
    with pytest.raises(OSError):
        write_spec_artifact(led, "tasks.md", "# tasks\n")
    # And no deliverable copy was made either: the run-dir write comes first precisely so a broken
    # run directory cannot leave the artifacts directory holding the only copy of a document.
    assert not (Path(led["artifacts_dir"]) / "tasks.md").exists()


def test_the_framing_states_the_line_each_section_starts_on(tmp_path: Path) -> None:
    """The map has to agree with the file it describes, and it cannot be hardcoded.

    The framing's own length decides where the prompt starts, so the numbers are derived from the
    assembled layout and substituted in. This walks the rendered document and checks every claim
    against it - the one check that catches an off-by-one introduced by adding a sentence upstairs,
    which is the failure this design invites and the reason the map is worth having at all.
    """
    import re

    led = new_run(_settings(tmp_path), "run-1", task_id="t", started_at=FIXED_STARTED_AT)
    ask = "first line of the ask\nsecond line\n"
    setup = "\n\n---\nWorking environment. Here.\n"

    document = prompt_document(led, ask + setup, source="cli", appended=setup)
    lines = document.splitlines()

    claimed = {}
    for row in lines:
        cells = re.match(r"\| (\d+)(?:–(\d+))? \| (.+?) \|$", row)
        if cells:
            lo, hi, what = cells.groups()
            claimed[what] = (int(lo), int(hi or lo))

    begin = lines.index(PROMPT_BEGIN) + 1
    end = lines.index(PROMPT_END) + 1
    body = prompt_from_document(document)
    assert body is not None
    first, last = begin + 2, begin + 1 + len(body.splitlines())

    assert claimed["the **BEGIN PROMPT** marker"] == (begin, begin)
    assert claimed["the **END PROMPT** marker, and the last line of the file"] == (end, end)
    assert end == len(lines), "the map claims END is last; it must be"
    assert claimed["this framing. No role saw any of it."] == (1, begin - 1)
    ask_row = next(v for k, v in claimed.items() if k.startswith("**the ask**"))
    setup_row = next(v for k, v in claimed.items() if k.startswith("**setup appended"))
    assert ask_row == (first, first + len(ask.splitlines()) - 1)
    assert setup_row == (ask_row[1] + 1, last)
    # and the lines the map points at really are the prompt
    assert lines[first - 1] == "first line of the ask"
    assert lines[last - 1] == "Working environment. Here."


def test_the_document_separates_the_ask_from_setup_a_caller_appended(tmp_path: Path) -> None:
    """The ask and the caller's ambient setup are named apart, from a declared split.

    The question a reader asks is "is the second half a system prompt?", and the honest
    answer needs two facts stated: the whole block is one *user* turn, and within it part of the text
    is the request while the rest was appended by whatever started the run. Only the caller knows where
    that boundary is — the benchmark harness builds `task.prompt + prompt_suffix` itself — so it is
    passed in rather than sniffed out of the text.
    """
    led = new_run(_settings(tmp_path), "run-1", task_id="t", started_at=FIXED_STARTED_AT)
    ask = "make the split configurable per train category\n"
    setup = "\n\n---\nWorking environment. You are in a checkout of `ts-travel-service`.\n"

    document = prompt_document(led, ask + setup, source="cli", appended=setup)

    assert "**the ask** — the request as it was filed" in document
    assert "**setup appended by the caller that started this run**" in document
    # and the whole thing is still recovered verbatim: naming the halves moves no bytes
    assert prompt_from_document(document) == ask + setup


def test_a_prompt_with_nothing_appended_says_all_of_it_is_the_ask(tmp_path: Path) -> None:
    """The product path appends nothing, and silence there would read as an unanswered question.

    `autonomous-agent run --prompt …` has no preamble, so a reader must be told that the absence of a
    setup section is the ordinary case rather than something the document failed to work out.
    """
    led = new_run(_settings(tmp_path), "run-1", task_id="t", started_at=FIXED_STARTED_AT)

    document = prompt_document(led, "ship the thing\n", source="cli")

    assert "**All of it is the ask**" in document
    assert "**setup appended" not in document, "no setup section when nothing was appended"


def test_the_document_denies_that_any_of_it_is_a_system_prompt(tmp_path: Path) -> None:
    """Stated, because the intuitive answer is the wrong one and a reader arrives with it.

    Everything between the markers travelled in the user turn — `claude -p` for the single-agent arms,
    with no `--system-prompt` flag in `agent_arm_argv`, and the message to act on for the pipeline. The real
    system prompts are built per role in `roles/factory.py` and are not in this file, so the document
    says where they are rather than leaving a reader to assume the appended setup is one.
    """
    document = prompt_document({"run_id": "r"}, "ask\n")

    assert "## None of this file is a system prompt" in document
    assert "travelled in the **user turn**" in document
    assert "`autonomous_agent/roles/factory.py`" in document


def test_a_caller_that_misdeclares_the_split_gets_no_split_rather_than_a_wrong_one() -> None:
    """`appended` that is not a suffix of the prompt is a caller bug, and silence beats a lie.

    Reporting a boundary computed from a false claim would put a character count in the document that
    points into the middle of a sentence. Reporting none describes the block as undifferentiated — true
    of the bytes, whatever the caller believed about them.
    """
    assert prompt_composition("the ask\n", "not a suffix") is None
    assert prompt_composition("the ask\n", "") is None
    assert prompt_composition("ask then setup", "then setup") == ("ask ", "then setup")

    document = prompt_document({"run_id": "r"}, "the ask\n", appended="not a suffix")
    assert "**All of it is the ask**" in document


# --- ledger_document: persisting a dict a third party has been writing to -------------------------
#
# The ledger "must stay JSON-serializable" — and it is not
# the product alone that decides. `cli.drive` hands it to `graph.invoke_async` as `invocation_state`
# **by reference**, so from the first model call it also holds whatever the SDK writes there, and
# `tests/integration/test_cli.py` characterises that against the real SDK: five keys, one an `Agent`.
# The writes after the graph are the only thing that puts the run's own accounting on disk, so
# every write of the ledger goes through `ledger_document`.


def test_a_value_the_product_never_put_there_does_not_cost_the_whole_document() -> None:
    """At the seam: one unserialisable value must not take every figure with it."""

    class Opaque:
        pass

    ledger = {"run_id": "r1", "billed_tokens": 4242, "task_ids": ["T-1"], "agent": Opaque()}

    document = ledger_document(ledger)

    back = json.loads(document)
    assert back["billed_tokens"] == 4242, "the run's own figures survive"
    assert back["task_ids"] == ["T-1"]
    assert back["agent"] == UNSERIALISABLE_VALUE.format(type="Opaque")


def test_the_marker_names_the_type_rather_than_dropping_the_key() -> None:
    """**Not an omission**, because a key that vanished would be indistinguishable from one nothing ever
    wrote — this repo's standing rule about a value that cannot be told apart from a real observation.
    Naming the type is what lets a reader of `ledger.json` say what was there."""
    document = ledger_document({"run_id": "r1", "started_at": object()})

    assert "started_at" in json.loads(document), "the key is present"
    assert json.loads(document)["started_at"] == "<not serialisable: object>"


def test_a_ledger_the_sdk_never_touched_is_unchanged_by_this() -> None:
    """The ordinary case, and it must be byte-for-byte what `json.dumps(..., indent=2)` produces:
    `default=` is consulted only for a value the encoder cannot handle, so a clean ledger never reaches
    it. Asserted against the plain call rather than against a golden string, so the claim is a
    comparison rather than a copy."""
    ledger = {"run_id": "r1", "requirement_ids": ["R-1"], "models_by_role": {"business": "opus"}}
    assert ledger_document(ledger) == json.dumps(ledger, indent=2)


def test_nesting_is_tolerated_at_any_depth() -> None:
    """`request_state` is a nested dict the SDK creates and leaves in place, so the substitution has to
    work below the top level as well — the encoder's `default=` does, and this is what says so."""
    document = ledger_document({"run_id": "r1", "request_state": {"span": object(), "n": 1}})

    back = json.loads(document)
    assert back["request_state"]["n"] == 1
    assert back["request_state"]["span"] == UNSERIALISABLE_VALUE.format(type="object")


def test_the_document_is_valid_json_for_every_shape_the_sdk_leaves_behind() -> None:
    """Driven from the five keys the characterisation test measured, with stand-ins for the types.

    The point is not the types themselves but that **no key list is involved**: this function asks the
    encoder about each value, so a sixth key from a future SDK needs no change here. A fix built on
    naming the SDK's keys would have to be edited for it, silently, or it would raise again.
    """
    import uuid

    ledger = {
        "run_id": "r1",
        "agent": object(),
        "event_loop_cycle_id": uuid.uuid4(),
        "event_loop_cycle_span": object(),
        "event_loop_cycle_trace": object(),
        "request_state": {},
        "a_sixth_key_nobody_has_seen_yet": {1, 2, 3},
    }

    back = json.loads(ledger_document(ledger))
    assert back["run_id"] == "r1"
    assert back["a_sixth_key_nobody_has_seen_yet"] == UNSERIALISABLE_VALUE.format(type="set")
