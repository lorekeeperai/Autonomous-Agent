"""A child's note orders no read of the whole run's delivery page, its run section's
examples are the run's toolchain's, and every authoring role's fallback guidelines name the run's
toolchain or none.

`delivery.md` holds the whole run's build order and waves, while a child builds one story whose
own dependencies are on its story page. A child's run section gives the file path and test id of
the run's toolchain as its examples. The fallback guidelines of Business, the Architect and the
whole-run Developer name no language, web framework, test tool or application other than the
run's.
"""

from pathlib import Path
from typing import Any

from autonomous_agent.config import Settings
from autonomous_agent.contracts import BlastRadius, Design, GuidanceRecord, UserStory
from autonomous_agent.grounding.guidance import guidance_section, steering_text
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes import dev_pool
from autonomous_agent.nodes.shared_pages import SHARED_PATHS, story_note
from autonomous_agent.roles.factory import (
    CHILD_BRIEF_EDITS,
    FALLBACK_DROPPED_SECTIONS,
    FALLBACK_REWRITTEN_SECTIONS,
    RUN_EXAMPLES,
    RUN_EXAMPLES_NEUTRAL,
    _authoring_prompt,
    _child_authoring_prompt,
    _developer_run_section,
    build_roles,
    child_fallback_guidelines,
    fallback_guidelines,
    load_prompt,
)
from autonomous_agent.toolchain import MAVEN, NODE, TOOLCHAINS

#: What the steering files name that is one toolchain's or one application's.
_ONE_TOOLCHAIN = ("Python", "Pydantic", "FastAPI", "pytest", "TestClient", "uvicorn", "app/")
_ONE_APPLICATION = ("reviews", "rating", "/products/")
_WHOLE_RUN_EXAMPLES = ("`src/app.py`", "`test_thing.py::test_case`")


def _story(sid: str, depends_on: list[str] | None = None) -> UserStory:
    return UserStory.model_validate(
        {
            "id": sid,
            "title": f"Story {sid}",
            "description": f"TEXT-{sid}",
            "requirement_ids": ["R1"],
            "priority": "P0",
            "depends_on": depends_on or [],
            "integration_points": [],
            "test_plan": ["assert it"],
            "measurable_done": "it holds",
            "writes_under": [f"svc-{sid.lower()}/src/"],
        }
    )


def _design() -> Design:
    return Design(
        markdown="# Design",
        stories=[_story("S-1"), _story("S-2", ["S-1"]), _story("S-3", ["S-1", "S-2"])],
        guidance=GuidanceRecord(queries=["q"], sources=["s"], summary="g", fallback_used=False),
        blast_radius=BlastRadius.model_validate(
            {"changed": ["svc-a@main::a.B.c"], "traced": ["svc-a@main::a.B.c"], "summary": "one"}
        ),
    )


def _built(tmp_path: Path, **env: str) -> tuple[Any, Any]:
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_IMPLEMENT_CODE": "1",
            **env,
        }
    )
    ledger = new_run(settings, "r1")
    roles = build_roles(
        settings,
        lorekeeper_tools=[],
        ledger=ledger,
        require_sandbox=False,
        lorekeeper_full_scope=True,
    )
    return roles, ledger


def _fallback(prompt: str) -> str:
    return prompt.split("## Fallback guidelines", 1)[1].split("\n## Example", 1)[0]


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_a_childs_note_orders_no_read_of_the_delivery_page() -> None:
    design = _design()
    alone = dev_pool._story_note(design.stories[0], design, ["R1"])
    reads = alone.split("## Read these first", 1)[1].split("\n## ", 1)[0]
    assert SHARED_PATHS.delivery not in reads
    assert "read it with `shared_read` before planning" not in alone
    # The path stays, with when to open it.
    assert alone.count(f"`{SHARED_PATHS.delivery}`") == 1
    assert "Story S-1 depends on no other story" in alone
    assert "you need not read it" in alone

    dependent = dev_pool._story_note(design.stories[2], design, ["R1"])
    assert (
        SHARED_PATHS.delivery
        not in dependent.split("## Read these first", 1)[1].split("\n## ", 1)[0]
    )
    assert "Story S-3 depends on S-1, S-2" in dependent
    assert f"open `{SHARED_PATHS.delivery}` with `shared_read` only when" in dependent
    assert "whether their wave is before yours" in dependent
    # The page-level note has no delivery line either; every other read stands.
    note = story_note(design.stories[0], ["R1"], ["Plan only this story."])
    assert SHARED_PATHS.delivery not in note
    for kept in ("stories/S-1.md", "requirements/R1.md", SHARED_PATHS.design_guidance):
        assert kept in note, kept


def test_a_childs_brief_names_the_pages_its_note_names(tmp_path: Path) -> None:
    roles, ledger = _built(tmp_path)
    assert roles.developer_factory is not None
    child = _flat(roles.developer_factory("S-1", ["svc-a/src"]).system_prompt or "")
    whole = _flat(roles.developer.system_prompt or "")
    ordered = "`delivery.md` (scope, build order, waves) and `design/blast_radius.md`."
    assert ordered in whole and ordered not in child
    assert "Your **story note** names exactly the pages to read" in child
    label = "read-first-pages"
    assert label in [name for name, _, _ in CHILD_BRIEF_EDITS]
    role = load_prompt("developer")
    for name, old, new in CHILD_BRIEF_EDITS:
        assert role.count(old) == 1 and len(new) < len(old), name
    event = next(e for e in read_trace(ledger) if e.get("phase") == "child_start")
    assert label in event["brief_edits"]
    assert event["run_examples"] == "maven"


def test_a_childs_run_section_examples_follow_the_toolchain() -> None:
    assert set(RUN_EXAMPLES) == set(TOOLCHAINS)
    kwargs: dict[str, Any] = {"shell": True}
    for toolchain in (MAVEN, NODE):
        path, test_id = RUN_EXAMPLES[toolchain.name]
        mine = _developer_run_section(Path("/w"), True, story="S-1", toolchain=toolchain, **kwargs)
        assert f"`{path}`, not that whole prefix again" in mine
        assert f"such as `{test_id}`" in mine
        for other in _WHOLE_RUN_EXAMPLES:
            assert other not in mine, other
        # The whole-run Developer's run section carries no child wording.
        whole = _developer_run_section(Path("/w"), True, story=None, toolchain=toolchain, **kwargs)
        for example in _WHOLE_RUN_EXAMPLES:
            assert example in whole, example
        assert path not in whole and test_id not in whole
    assert RUN_EXAMPLES[MAVEN.name][0].endswith(".java")
    assert RUN_EXAMPLES[NODE.name][0].endswith(".js")
    # A toolchain with no examples of its own gets neutral ones: no language's suffix.
    for example in RUN_EXAMPLES_NEUTRAL:
        assert not any(suffix in example for suffix in (".py", ".java", ".js"))
    # Only those two phrases are a child's own: put back, the section differs from the whole-run
    # Developer's in the Delivery bullet and the child's own build steps, and nowhere else.
    mine = _developer_run_section(Path("/w"), True, story="S-1", toolchain=MAVEN, **kwargs)
    path, test_id = RUN_EXAMPLES[MAVEN.name]
    before = mine.replace(f"`{path}`", "`src/app.py`").replace(
        f"a test id such as `{test_id}`", "a node id such as `test_thing.py::test_case`"
    )
    assert before != mine
    whole = _developer_run_section(Path("/w"), True, story=None, toolchain=MAVEN, **kwargs)
    whole_lines = set(whole.splitlines())
    for line in before.splitlines():
        if "file_editor" in line or "file paths only" in line:
            assert line in whole_lines, line


def test_every_authoring_roles_fallback_names_the_runs_toolchain_or_nothing(
    tmp_path: Path,
) -> None:
    for role in ("business", "architect_design", "developer"):
        file = steering_text(role)
        for toolchain in (MAVEN, NODE, None):
            text = fallback_guidelines(role, toolchain)
            for word in (*_ONE_TOOLCHAIN, *_ONE_APPLICATION):
                assert word not in text, (role, word)
            for heading in FALLBACK_DROPPED_SECTIONS[role]:
                assert heading in file and heading not in text, (role, heading)
            # The Architect's three sections are rewritten in place for the
            # run's toolchain, not dropped, so its guidelines are no shorter than the file.
            rewritten = FALLBACK_REWRITTEN_SECTIONS.get(role, {})
            for heading in rewritten:
                assert heading in file and heading in text, (role, heading)
            assert (len(text) < len(file)) is (not rewritten), role
            named = "This run builds with"
            if role == "business" or toolchain is None:
                # Requirements carry no implementation detail: no toolchain is named to Business.
                assert named not in text, role
            else:
                assert f"{named} `{toolchain.name}`" in text, role
    # What holds whatever the run builds with stays, word for word.
    design = fallback_guidelines("architect_design", NODE)
    for kept in (
        "## Make error handling part of the design",
        "## Keep it simple and testable",
        "## What each field carries",
        "Add no framework, database or dependency unless a requirement demands it",
        "validated at the API boundary",
    ):
        assert kept in design, kept
    business = fallback_guidelines("business", MAVEN)
    assert "## Acceptance criteria in EARS notation" in business
    assert "with numbers in them" in business and "200 ms" in business
    # The whole-run Developer's hold its file's three sections, rewritten; a
    # child's are the short ones.
    assert fallback_guidelines("developer", NODE) != child_fallback_guidelines(NODE)
    assert "## Code, tests and done" in child_fallback_guidelines(NODE)

    for name in ("maven", "node"):
        roles, _ = _built(tmp_path / name, AA_TOOLCHAIN=name)
        prompts = {
            "business": roles.business.system_prompt or "",
            "architect_design": roles.architect_design.system_prompt or "",
            "developer": roles.developer.system_prompt or "",
        }
        for role, prompt in prompts.items():
            fallback = _fallback(prompt)
            for word in _ONE_TOOLCHAIN:
                assert word not in fallback, (role, word)
            assert "the parts of" in prompt and "given here in full" not in prompt, role
            assert (f"This run builds with `{name}`" in fallback) is (role != "business"), role
            # The example document is the role's, whole.
            assert "## Example `" in prompt, role


def test_the_whole_run_developer_differs_only_in_its_fallback(tmp_path: Path) -> None:
    roles, _ = _built(tmp_path)
    prompt = roles.developer.system_prompt or ""
    # Its authoring part: the role file, then the guidance with the file in full.
    was = f"{load_prompt('developer')}\n\n{guidance_section('developer')}"
    file = "`autonomous_agent/guidance/steering/engineering-implementation-guidelines.md`"
    now = (
        _authoring_prompt("developer", toolchain=MAVEN)
        .replace(fallback_guidelines("developer", MAVEN), steering_text("developer"), 1)
        .replace(
            f"the parts of {file} that hold whatever the run builds with, given here",
            f"the contents of {file}, given here in full",
            1,
        )
    )
    assert _flat(now) == _flat(was)
    # Its run section is the whole-run one, with its own examples and scope.
    run = prompt.split("# This run: **plan and implement**", 1)[1]
    for example in _WHOLE_RUN_EXAMPLES:
        assert example in run, example
    assert "this run's scope is every one of them" in _flat(run)
    assert prompt.count(_authoring_prompt("developer", toolchain=MAVEN)) == 1
    # A child's authoring part is the smaller one: its fallback is
    # its own short text, which the whole-run Developer does not read.
    assert len(_child_authoring_prompt(MAVEN)) < len(
        _authoring_prompt("developer", toolchain=MAVEN)
    )
    assert child_fallback_guidelines(MAVEN) not in prompt
    assert child_fallback_guidelines(MAVEN) in _child_authoring_prompt(MAVEN)
    assert fallback_guidelines("developer", MAVEN).strip() in prompt


def test_a_role_records_what_its_fallback_left_out(tmp_path: Path) -> None:
    from autonomous_agent.roles.factory import fallback_facts

    for role in ("business", "architect_design", "developer"):
        facts = fallback_facts(role, NODE)
        assert facts["fallback_sections_dropped"] == list(FALLBACK_DROPPED_SECTIONS[role])
        assert facts["fallback_toolchain"] == (None if role == "business" else "node")
        assert facts["fallback_chars"] == len(fallback_guidelines(role, NODE))
        assert facts["fallback_chars_cut"] == len(steering_text(role)) - facts["fallback_chars"]
