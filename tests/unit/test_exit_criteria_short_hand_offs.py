"""End-to-end test of short hand-offs backed by shared files.

One test, six numbered assertion groups:

1. `story_page` on a long story renders the user's `# Title:` line, the nine `##`
   headings in the fixed order and the description verbatim (per-service subsections and mermaid block
   included);
2. a validated `req_gate` on the stubbed pipeline writes `requirements.md`, one `requirements/R<n>.md`
   per requirement and `guidance/business.md` under `shared/`, records one `req_gate`/`shared_pages`
   event (`pages`, `files`) and returns a note under 4,000 characters — `# Hand-off from req_gate` —
   that names every file it wrote, literally or through the directory sentence
   (`read \\`requirements/R1.md\\` when you need R1`), and pastes no statement or criterion;
3. an accepted `design_gate` over the same ledger writes `design/overview.md`, `design/blast_radius.md`,
   `design/guidance.md`, `delivery.md`, `stories.md` and one `stories/S-<id>.md` per story, stashes the
   buildable design under `ledger["design"]`, records one `design_gate`/`shared_pages` event (`count`,
   `files`, no `exit`) and returns a note — `# Hand-off from design_gate` — that carries no story
   description, no Overview and no JSON;
4. `DevPool` over that ledger, with the note as its input, fans out to every story; each child's task is
   the node's input untouched plus its own story note, naming its own story page and the pages of the
   requirements it cites and none of the other story's page or text; every page a note names is on disk;
   and the merged plan passes `task_gate` as JSON — the Executer-facing hand-off is not file-backed;
5. the recorded hand-off pages are the notes: `sa_to_dev.md` holds the design_gate note (no design, no
   `design.json` manifest) and `sa_to_dev.slices.md` one story note per child;
6. `architect_design.md` §Your work and `developer.md` §Your input describe the input as a note plus
   pages and require the `shared_read`; the fan-out child's section does not say "requirement brief";
   README, `docs/architecture.md` (the hand-off section and `trace.jsonl`) and docs/operator-guide.md carry the
   bracket with its measured figure (51,448 characters).

Groups 2 to 5 drive the real gates and the real dispatcher over one ledger, in the order a run would, so
each group is met by the pipeline rather than by a hand-written trace. The `req_gate` pages event counts
under `pages`, the `design_gate` one under `count`, and both carry `files`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from autonomous_agent.config import Settings
from autonomous_agent.contracts import Design
from autonomous_agent.handoffs import SA_TO_DEV, SA_TO_DEV_SLICES
from autonomous_agent.ledger import new_run, read_trace, shared_dir
from autonomous_agent.nodes.base import extract_json_object, payload_of
from autonomous_agent.nodes.design_gate import (
    DESIGN_KEY,
    HANDOFF_NOTE_HEADING,
    build_design_gate,
    defer_review_time_items,
)
from autonomous_agent.nodes.dev_pool import DEVELOPER_NODE, DevPool
from autonomous_agent.nodes.req_gate import NOTE_HEADING, build_req_gate
from autonomous_agent.nodes.shared_pages import (
    SHARED_PATHS,
    requirement_path,
    story_page,
    story_path,
)
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import HALT_REASON_KEY
from autonomous_agent.roles.factory import _developer_story_section, load_prompt
from tests.unit.test_design_gate import design, story
from tests.unit.test_dev_pool import _fan_out_of, _node_blocks, _NotePool, slice_of
from tests.unit.test_req_gate import THREE
from tests.unit.test_shared_pages import (
    S9_DESCRIPTION,
    S9_TITLE,
    STORY_HEADINGS,
    _headings,
    s9,
    s9_radius,
)
from tests.unit.test_task_gate import task

ROOT = Path(__file__).resolve().parents[2]

#: The `- \`path\` — what it holds` bullets of a note: the files and directories it names.
_NAMED = re.compile(r"^- `([^`]+)` — ", flags=re.MULTILINE)


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_IMPLEMENT_CODE": "0",
        }
    )


async def test_exit_criteria_short_hand_offs(tmp_path: Path) -> None:
    # --- 1. The story page is the user's format --------------------------------------------------------
    page = story_page(s9(), s9_radius())
    assert page.splitlines()[0] == f"# Title: {S9_TITLE}"
    assert _headings(page) == STORY_HEADINGS
    assert STORY_HEADINGS == [
        "## Description",
        "## Requirement IDs",
        "## Depends On",
        "## Integration Points",
        "## Shared Conventions",
        "## Test Plan",
        "## Measurable Done",
        "## Priority and Effort",
        "## Writes Under",
        "## Blast Radius Impacts",
    ]
    assert S9_DESCRIPTION in page, "the description verbatim"
    assert (
        page.index("## Description") < page.index(S9_DESCRIPTION) < page.index("## Requirement IDs")
    )
    assert "### ts-inside-payment-service" in page and "```mermaid" in page

    # --- 2. req_gate writes pages and hands over a note ---------------------------------------------------
    settings = _settings(tmp_path)
    led = new_run(settings, "exit-criteria-short-hand-offs")
    shared = shared_dir(led)
    validated = await build_req_gate(led).invoke_async(json.dumps(THREE), led)
    architect_note = payload_of(validated.results["req_gate"])
    (req_pages,) = [
        e for e in read_trace(led) if e["node"] == "req_gate" and e["phase"] == "shared_pages"
    ]
    assert req_pages == {
        "node": "req_gate",
        "phase": "shared_pages",
        "pages": 5,
        "files": [
            SHARED_PATHS.requirements_index,
            requirement_path("R1"),
            requirement_path("R2"),
            requirement_path("R3"),
            f"{SHARED_PATHS.guidance_dir}business.md",
        ],
    }
    for relative in req_pages["files"]:
        assert (shared / relative).is_file(), relative
    for req in THREE["requirements"]:
        requirement_page = (shared / requirement_path(req["id"])).read_text(encoding="utf-8")
        assert requirement_page.startswith(f"# {req['id']}: {req['statement']}\n")
        assert f"1. **{req['id']}.1** {req['acceptance_criteria'][0]}" in requirement_page
    assert NOTE_HEADING == "# Hand-off from req_gate"
    assert architect_note.startswith(NOTE_HEADING + "\n")
    assert len(architect_note) < 4_000, len(architect_note)
    assert "**Verdict:** validated R1–R3 (3 requirements)" in architect_note
    assert "## Guidance for you" in architect_note
    assert "## Files in the shared workspace" in architect_note
    named = set(_NAMED.findall(architect_note))
    directories = {entry for entry in named if entry.endswith("/")}
    for relative in req_pages["files"]:
        assert relative in named or any(relative.startswith(d) for d in directories), relative
    assert (
        "- `requirements/` — one file per requirement; read `requirements/R1.md` when you need R1"
        in architect_note
    )
    for req in THREE["requirements"]:
        assert req["statement"] not in architect_note
        assert req["acceptance_criteria"][0] not in architect_note
    assert "`shared_read`" in architect_note
    assert led["requirement_ids"] == ["R1", "R2", "R3"], "what the rest of the run joins on"

    # --- 3. design_gate writes the design as files, stashes it, hands over a note -------------------------
    first = story("S-1", reqs=["R1"]).model_copy(
        update={
            "title": "Add the company registry",
            "description": "DESCRIPTION-S-1: create the registry.",
        }
    )
    second = story("S-2", ["S-1"], reqs=["R2", "R3"]).model_copy(
        update={
            "title": "Stamp the company on a booking",
            "description": "DESCRIPTION-S-2: read the registry, stamp the booking.",
        }
    )
    subject = design(first, second, markdown="## Overview\n\nOVERVIEW: one registry, one stamp.\n")
    accepted = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)
    developer_note = payload_of(accepted.results["design_gate"])
    buildable, _ = defer_review_time_items(subject)
    expected_files = {
        SHARED_PATHS.design_overview,
        SHARED_PATHS.blast_radius,
        SHARED_PATHS.design_guidance,
        SHARED_PATHS.design_conventions,
        SHARED_PATHS.delivery,
        SHARED_PATHS.stories_index,
        story_path("S-1"),
        story_path("S-2"),
    }
    (design_pages,) = [
        e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == "shared_pages"
    ]
    assert design_pages["count"] == len(expected_files) == 8
    assert set(design_pages["files"]) == expected_files
    assert "exit" not in design_pages
    for relative in expected_files:
        assert (shared / relative).is_file(), relative
    assert (shared / story_path("S-1")).read_text(encoding="utf-8").splitlines()[0] == (
        "# Title: Add the company registry"
    )
    assert (shared / story_path("S-2")).read_text(encoding="utf-8") == story_page(
        buildable.stories[1], buildable.blast_radius
    )
    assert "OVERVIEW: one registry, one stamp." in (
        shared / SHARED_PATHS.design_overview
    ).read_text(encoding="utf-8")
    assert "| S-2 | Stamp the company on a booking |" in (
        shared / SHARED_PATHS.stories_index
    ).read_text(encoding="utf-8")
    assert Design.model_validate(led[DESIGN_KEY]) == buildable, "the ledger holds the design"
    assert HANDOFF_NOTE_HEADING == "# Hand-off from design_gate"
    assert developer_note.startswith(HANDOFF_NOTE_HEADING + "\n")
    assert len(developer_note) < 4_000, len(developer_note)
    assert "DESCRIPTION-S-1" not in developer_note and "DESCRIPTION-S-2" not in developer_note
    assert "OVERVIEW:" not in developer_note
    assert extract_json_object(developer_note) is None, "no JSON: the design is not in the payload"
    assert HALT_REASON_KEY not in developer_note
    assert "- `stories/` — one file per story; read `stories/S-1.md` when you need S-1" in (
        developer_note
    )
    assert (
        "- `requirements/` — one file per requirement; read `requirements/R1.md` when you need R1"
        in developer_note
    )
    for relative in (
        SHARED_PATHS.design_overview,
        SHARED_PATHS.blast_radius,
        SHARED_PATHS.design_guidance,
        SHARED_PATHS.delivery,
        SHARED_PATHS.stories_index,
    ):
        assert f"- `{relative}` — " in developer_note, relative

    # --- 4. The dispatcher reads the ledger and hands each child a story note --------------------------
    plans = {
        "S-1": slice_of("S-1", task("1", stories=["S-1"], reqs=["R1"])),
        "S-2": slice_of("S-2", task("1", stories=["S-2"], reqs=["R2", "R3"])),
    }
    blocks = _node_blocks(developer_note)
    pool = _NotePool(plans)
    fanned = await DevPool(pool, led).invoke_async(blocks)
    record = _fan_out_of(fanned)
    assert record["assigned"] == ["S-1", "S-2"]
    assert record["complete"] is True
    notes: dict[str, str] = {}
    for sid, other in (("S-1", "S-2"), ("S-2", "S-1")):
        child_task = pool.children[sid].seen_task
        assert child_task[:4] == blocks, "the node's input, the hand-off note included, untouched"
        assert len(child_task) == 5, "plus the story note as its own block"
        note = child_task[4]["text"]
        notes[sid] = note
        assert note.startswith(f"# Hand-off for story {sid}: ")
        assert f"- `{story_path(sid)}` — " in note
        for relative in (
            SHARED_PATHS.blast_radius,
            SHARED_PATHS.design_guidance,
        ):
            assert f"- `{relative}` — " in note, (sid, relative)
        # The whole-run delivery page is named, not ordered to be read first.
        assert f"`{SHARED_PATHS.delivery}`" in note, (sid, SHARED_PATHS.delivery)
        assert "`shared_read`" in note and "before planning" in note
        assert f"only story {sid}" in note
        assert story_path(other) not in note, "no other story's page"
        assert f"DESCRIPTION-{other}" not in note, "no other story's text"
        assert (
            f"DESCRIPTION-{sid}" not in note
        ), "no story text, its own included: the page holds it"
        assert "OVERVIEW:" not in note
        for relative in _NAMED.findall(note):
            assert (shared / relative).is_file(), (sid, relative)
    assert f"- `{requirement_path('R1')}` — " in notes["S-1"]
    assert requirement_path("R2") not in notes["S-1"] and requirement_path("R3") not in notes["S-1"]
    assert f"- `{requirement_path('R2')}` — " in notes["S-2"]
    assert f"- `{requirement_path('R3')}` — " in notes["S-2"]
    assert requirement_path("R1") not in notes["S-2"]
    # task_gate -> Executer: the merged plan is JSON in, JSON out, and no note.
    merged_text = payload_of(fanned.results[DEVELOPER_NODE])
    assert '"tasks"' in merged_text and "# Hand-off" not in merged_text
    planned = await build_task_gate(led, settings).invoke_async(merged_text, led)
    gate_payload = json.loads(payload_of(planned.results["task_gate"]))
    assert HALT_REASON_KEY not in gate_payload, gate_payload
    assert gate_payload["tasks"] == ["S-1/1", "S-2/1"], "the merged ids, as before"

    # --- 5. The recorded hand-off pages are the notes -------------------------------------------------
    artifacts = Path(led["artifacts_dir"])
    sa_to_dev = (artifacts / SA_TO_DEV).read_text(encoding="utf-8")
    assert HANDOFF_NOTE_HEADING in sa_to_dev
    assert "DESCRIPTION-S-1" not in sa_to_dev and "OVERVIEW:" not in sa_to_dev
    # No manifest: there is no recorded artifact in the input to point at, so the note is verbatim.
    assert "_Recorded artifact, summarised rather than reproduced:" not in sa_to_dev
    assert "| field | bytes | items |" not in sa_to_dev
    slices = (artifacts / SA_TO_DEV_SLICES).read_text(encoding="utf-8")
    assert "story note" in slices.splitlines()[0]
    assert slices.count("# Hand-off for story") == 2
    assert "child developer[S-1]" in slices and "child developer[S-2]" in slices
    assert "DESCRIPTION-S-1" not in slices and "DESCRIPTION-S-2" not in slices
    assert "_Recorded artifact, summarised rather than reproduced:" not in slices

    # --- 6. The prompts and the documents carry the sentences ----------------------------------------
    work = load_prompt("architect_design").split("## Your work", 1)[1].split("\n## ", 1)[0]
    assert "hand-off note" in work
    assert "`shared/requirements/`" in work and "`requirements.md`" in work
    assert "`shared_read`" in work
    your_input = load_prompt("developer").split("## Your input", 1)[1].split("\n## ", 1)[0]
    assert "hand-off note plus pages" in your_input
    assert "story note" in your_input
    assert "`shared_read`" in your_input
    assert "`stories/S-<id>.md`" in your_input and "`requirements/R<n>.md`" in your_input
    child_section = _developer_story_section("S-7")
    assert "requirement brief" not in child_section, "the child is handed a story note, not a brief"
    assert "story note" in child_section and "`stories/S-7.md`" in child_section
    assert "not the architect's `design.md`" in child_section, "the disclosure is kept"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    architecture = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    claude = (ROOT / "docs/operator-guide.md").read_text(encoding="utf-8")
    for label, text in (
        ("README.md", readme),
        ("docs/architecture.md", architecture),
        ("docs/operator-guide.md", claude),
    ):
        assert "hand-off note" in text, label
        assert 'ledger["design"]' in text, label
    trace_section = architecture.split("## `trace.jsonl`", 1)[1].split("\n## ", 1)[0]
    assert "`shared_pages`" in trace_section
    assert "`req_gate`/`shared_pages`" in trace_section
    assert "`design_gate`/`shared_pages`" in trace_section
    rendered = architecture.split("## The rendered documents", 1)[1].split("\n## ", 1)[0]
    assert "hand-off note" in rendered and "`shared/`" in rendered
    readme_row = readme.split("\n| `sa_to_dev.md` |", 1)[1].split("\n", 1)[0]
    assert "hand-off note" in readme_row and "`shared/`" in readme_row
    assert "| `sa_to_dev.md` |" in readme and "| `sa_to_dev.slices.md` |" in readme
