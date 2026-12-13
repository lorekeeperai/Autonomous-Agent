"""Pre-fetched blast radius.

The pipeline fetches the pages the
task evidently needs — the start repository (the run's workspace directory name) and every space a
requirement's `existing_surfaces` names, both directions — inside `req_gate`, through the tool's own
`_resolve_all`, so an agent's later `blast_radius_of` is a cache hit; every role is pointed at the pages.
Bounded, recorded, never a stop.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.config import (
    BLAST_RADIUS_PREFETCH_MAX_ENV,
    DEFAULT_BLAST_RADIUS_PREFETCH_MAX,
    Settings,
)
from autonomous_agent.grounding import space_blast_radius as sbr
from autonomous_agent.grounding.prefetch import (
    PREFETCH_KEY,
    PREFETCH_NODE,
    PREFETCH_TRUNCATED,
    UNRESOLVED,
    page_facts,
    prefetch_blast_radius,
    repositories_caller_for,
    resolve_spaces,
    seed_spaces,
)
from autonomous_agent.ledger import RunLedger, new_run, read_trace
from autonomous_agent.nodes.req_gate import build_req_gate
from tests.unit.test_scope import requirement, requirement_set

REPOSITORIES = ["alpha-service@main", "beta-ui@main", "gamma-events@main", "ops-console@main"]

PAGE = """# Blast radius: {space} ({direction}, max_depth 3)

_2 affected service(s) · 5 direct caller edge(s) · 40 seed(s) (10 routes, 30 types){truncated} · read 3 space(s)_

## Affected services

| Service | Direct edges | Seams hit | Entry routes | Nodes |
| --- | --- | --- | --- | --- |
| beta-ui@main | 3 | route:GET:/x | - | 4 |
| gamma-events@main | 2 | route:POST:/y | - | 2 |

### beta-ui@main
"""


class _Caller:
    def __init__(self, *, errors: set[str] | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.errors = errors or set()

    def __call__(self, space_id: str, direction: str) -> str:
        self.calls.append((space_id, direction))
        if space_id in self.errors:
            return f"error: unknown_space {space_id}"
        truncated = " · truncated (limits hit: max_depth)" if direction == "upstream" else ""
        return PAGE.format(space=space_id, direction=direction, truncated=truncated)


def _ledger(tmp_path: Path, workspace: str = "alpha-service") -> RunLedger:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, "r1")
    # The arm-X layout: the workspace is the start repository's checkout.
    led["workspace"] = str(Path(led["run_dir"]) / "workspace" / workspace)
    Path(led["workspace"]).mkdir(parents=True, exist_ok=True)
    return led


def test_seed_spaces_resolve_the_workspace_name_and_the_surfaces() -> None:
    rs = requirement_set(
        requirement(
            "R1", existing_surfaces=["beta-ui@main::screens.History", "alpha-service@main::a#1"]
        ),
        requirement("R2", existing_surfaces=["unknown-thing@main::x", "gamma-events@main"]),
    )
    seeds, unresolved = seed_spaces(rs, "alpha-service", REPOSITORIES)
    # The start repository first, then the surfaces in order, each once; a name the estate lacks is unresolved.
    assert seeds == ["alpha-service@main", "beta-ui@main", "gamma-events@main"]
    assert unresolved == ["unknown-thing"]
    # A mono run: the workspace is the corpus root, resolved to nothing — recorded, not fatal.
    seeds, unresolved = seed_spaces(rs, "train-ticket", REPOSITORIES)
    assert seeds == ["beta-ui@main", "alpha-service@main", "gamma-events@main"]
    assert unresolved == ["train-ticket", "unknown-thing"]
    assert resolve_spaces(["Beta-UI", "beta-ui@main", "nope"], REPOSITORIES) == (
        ["beta-ui@main"],
        ["nope"],
    )


def test_page_facts_read_the_header_and_the_affected_table() -> None:
    facts = page_facts(
        PAGE.format(
            space="alpha-service@main",
            direction="upstream",
            truncated=" · truncated (limits hit: max_depth)",
        )
    )
    assert facts == {"affected_services": ["beta-ui@main", "gamma-events@main"], "truncated": True}
    assert page_facts("error: unknown_space x") == {"affected_services": [], "truncated": False}
    assert page_facts("") == {"affected_services": [], "truncated": False}


def test_prefetch_writes_both_directions_under_the_tools_names_and_a_later_call_hits_the_cache(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path)
    caller = _Caller()
    record = prefetch_blast_radius(
        led, ["alpha-service@main", "beta-ui@main"], caller, cap=8, width=2
    )
    root = Path(led["shared"])
    for space in ("alpha-service@main", "beta-ui@main"):
        for direction in sbr.DIRECTIONS:
            assert sbr.page_path(root, space, direction).is_file(), (space, direction)
    assert sorted(caller.calls) == sorted(
        (s, d) for s in ("alpha-service@main", "beta-ui@main") for d in sbr.DIRECTIONS
    )
    assert record["seeds"] == ["alpha-service@main", "beta-ui@main"]
    assert len(record["pages"]) == 4 and {p["state"] for p in record["pages"]} == {"fetched"}
    assert record["affected"] == ["beta-ui@main", "gamma-events@main"]
    assert record["unresolved"] == [] and record["truncated_seeds"] == []
    assert led[PREFETCH_KEY] == record
    events = [e for e in read_trace(led) if e["node"] == PREFETCH_NODE]
    assert [e["phase"] for e in events] == ["fetched"] * 4 + ["done"]
    first = events[0]
    assert first["space_id"] == "alpha-service@main" and first["direction"] in sbr.DIRECTIONS
    assert first["page"] == f"blast_radius/{sbr.page_name(first['space_id'], first['direction'])}"
    assert first["affected_services"] == ["beta-ui@main", "gamma-events@main"]
    done = events[-1]
    assert (
        done["seeds"] == 2
        and done["pages"] == 4
        and done["affected"] == ["beta-ui@main", "gamma-events@main"]
    )
    # An agent's later call is a cache hit: the tool reads the page and calls nothing.
    tool = sbr.build_blast_radius_tool(root, caller, ledger=led, role="architect_design")
    before = len(caller.calls)
    answer = tool(["alpha-service@main"], "downstream")
    assert "1 cached, 0 fetched" in answer and len(caller.calls) == before
    # A second pre-fetch of the same seeds reads the pages: `cached`, no call.
    again = prefetch_blast_radius(led, ["alpha-service@main"], caller, cap=8, width=2)
    assert {p["state"] for p in again["pages"]} == {"cached"} and len(caller.calls) == before


def test_the_cap_truncates_and_an_unknown_name_is_unresolved(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    caller = _Caller(errors={"ops-console@main"})
    record = prefetch_blast_radius(
        led,
        ["alpha-service@main", "ops-console@main", "beta-ui@main"],
        caller,
        cap=2,
        width=2,
        unresolved=["nope"],
    )
    assert record["truncated_seeds"] == ["beta-ui@main"]
    assert any(f["kind"] == PREFETCH_TRUNCATED for f in record["findings"])
    assert any(f["kind"] == UNRESOLVED and "nope" in f["text"] for f in record["findings"])
    errors = [p for p in record["pages"] if p["state"] == "error"]
    assert len(errors) == 2 and {p["space_id"] for p in errors} == {"ops-console@main"}
    done = next(e for e in read_trace(led) if e["node"] == PREFETCH_NODE and e["phase"] == "done")
    assert done["truncated_seeds"] == ["beta-ui@main"] and done["unresolved"] == ["nope"]
    assert done["errors"] == 2


async def test_req_gate_prefetches_and_stashes_and_skips_without_a_caller(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    rs = requirement_set(requirement("R1", existing_surfaces=["beta-ui@main::screens.History"]))
    caller = _Caller()
    gate = build_req_gate(
        led, blast_caller=caller, repositories=lambda: REPOSITORIES, prefetch_max=8
    )
    await gate.invoke_async(rs.model_dump_json(), led)
    assert led[PREFETCH_KEY]["seeds"] == ["alpha-service@main", "beta-ui@main"]
    assert min(caller.calls) == ("alpha-service@main", "downstream")
    phases = [e["phase"] for e in read_trace(led) if e["node"] == "req_gate"]
    assert phases[-1] == "exit", "the exit event stays last"
    # Without a caller: one `done` event saying skipped, no page, no stash of pages.
    quiet = _ledger(tmp_path / "quiet")
    await build_req_gate(quiet).invoke_async(rs.model_dump_json(), quiet)
    events = [e for e in read_trace(quiet) if e["node"] == PREFETCH_NODE]
    assert (
        len(events) == 1
        and events[0]["phase"] == "done"
        and events[0]["skipped"] == "no space_blast_radius caller"
    )
    assert not (Path(quiet["shared"]) / sbr.PAGES_DIR).exists()
    # A repositories listing that fails is recorded, the seeds fall back to the surfaces' spelling.
    broken = _ledger(tmp_path / "broken")

    def boom() -> list[str]:
        raise RuntimeError("down")

    await build_req_gate(
        broken, blast_caller=_Caller(), repositories=boom, prefetch_max=8
    ).invoke_async(rs.model_dump_json(), broken)
    done = next(
        e for e in read_trace(broken) if e["node"] == PREFETCH_NODE and e["phase"] == "done"
    )
    # The surfaces' own spellings are the seeds: the workspace's own directory
    # name is never recorded `unresolved` - the failed listing is what the event says.
    assert done["repositories_error"].startswith("RuntimeError") and done["seeds"] == 1
    assert done["unresolved"] == []


def test_repositories_caller_for_borrows_the_advertised_tool_client() -> None:
    class _Client:
        def call_tool_sync(
            self, tool_use_id: str, name: str, arguments: Any = None, **kw: Any
        ) -> Any:
            assert name == "list_repositories"
            return {
                "status": "success",
                "content": [{"text": json.dumps([{"space_id": s} for s in REPOSITORIES])}],
            }

    tool = SimpleNamespace(tool_name="list_repositories", mcp_client=_Client())
    caller = repositories_caller_for(
        [SimpleNamespace(tool_name="search_code", mcp_client=_Client()), tool]
    )
    assert caller is not None and caller() == REPOSITORIES
    assert repositories_caller_for([SimpleNamespace(tool_name="search_code")]) is None


def test_the_setting_is_plumbed_and_documented() -> None:
    base = {"LOREKEEPER_PYTHON": "/x"}
    assert (
        BLAST_RADIUS_PREFETCH_MAX_ENV == "AA_BLAST_RADIUS_PREFETCH_MAX"
        and DEFAULT_BLAST_RADIUS_PREFETCH_MAX == 8
    )
    assert Settings.from_env(base).blast_radius_prefetch_max == 8
    assert (
        Settings.from_env({**base, BLAST_RADIUS_PREFETCH_MAX_ENV: "3"}).blast_radius_prefetch_max
        == 3
    )
    try:
        Settings.from_env({**base, BLAST_RADIUS_PREFETCH_MAX_ENV: "0"})
    except ValueError as exc:
        assert BLAST_RADIUS_PREFETCH_MAX_ENV in str(exc)
    else:  # pragma: no cover
        raise AssertionError("0 must be refused")
    root = Path(__file__).resolve().parents[2]
    example = (root / "autonomous_agent.example.toml").read_text(encoding="utf-8")
    assert (
        f"blast_radius_prefetch_max = {DEFAULT_BLAST_RADIUS_PREFETCH_MAX}" in example
        and BLAST_RADIUS_PREFETCH_MAX_ENV in example
    )
    assert re.search(
        r"\| `AA_BLAST_RADIUS_PREFETCH_MAX` \| `8` \|",
        (root / "README.md").read_text(encoding="utf-8"),
    )


# --- the hand-off ----------------------------------------------------------------------------------

from autonomous_agent.contracts import BlastRadius, Design, UserStory
from autonomous_agent.grounding.prefetch import prefetch_block, prefetch_lines
from autonomous_agent.grounding.research_dispatch import research_prompt
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.dev_pool import _story_note
from autonomous_agent.nodes.shared_pages import SHARED_PATHS, blast_radius_page
from autonomous_agent.roles.factory import load_prompt
from tests.unit.test_design_gate import GUIDANCE as DESIGN_GUIDANCE

STASH: dict[str, Any] = {
    "seeds": ["alpha-service@main", "beta-ui@main"],
    "pages": [
        {
            "space_id": "alpha-service@main",
            "direction": "upstream",
            "state": "fetched",
            "page": "blast_radius/alpha-service@main.upstream.md",
            "affected_services": ["beta-ui@main", "gamma-events@main"],
            "truncated": True,
        },
        {
            "space_id": "alpha-service@main",
            "direction": "downstream",
            "state": "fetched",
            "page": "blast_radius/alpha-service@main.downstream.md",
            "affected_services": [],
            "truncated": False,
        },
        {
            "space_id": "beta-ui@main",
            "direction": "upstream",
            "state": "error",
            "page": "blast_radius/beta-ui@main.upstream.md",
            "affected_services": [],
            "truncated": False,
        },
    ],
    "affected": ["beta-ui@main", "gamma-events@main"],
    "unresolved": [],
    "truncated_seeds": [],
    "errors": 1,
    "findings": [],
}


def _design_with(*stories: UserStory) -> Design:
    return Design(
        markdown="# d",
        stories=list(stories),
        guidance=DESIGN_GUIDANCE,
        blast_radius=BlastRadius(summary="purely additive"),
    )


def _plain_story(sid: str) -> UserStory:
    return UserStory(
        id=sid,
        requirement_ids=["R1"],
        title="t",
        description="d",
        test_plan=["one"],
        measurable_done="done",
    )


def test_prefetch_block_lists_the_pages_once_and_skips_errors() -> None:
    lines = prefetch_lines(STASH)
    assert lines[0].startswith("Blast radius pages already fetched for this run")
    assert (
        "- `blast_radius/alpha-service@main.upstream.md` — alpha-service@main upstream: affected beta-ui@main, gamma-events@main (truncated)"
        in lines
    )
    assert not any(
        "beta-ui@main upstream" in line for line in lines
    ), "an error page is not offered"
    assert lines[-1].startswith("Affected services across them: beta-ui@main, gamma-events@main")
    assert "dismissed by name in `blast_radius.summary`" in lines[-1]
    assert prefetch_block(STASH) == "\n".join(lines)
    assert prefetch_lines(None) == [] and prefetch_lines({"pages": []}) == []


async def test_the_three_notes_carry_the_pages_block(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    rs = requirement_set(requirement("R1", existing_surfaces=["beta-ui@main::screens.History"]))
    result = await build_req_gate(
        led, blast_caller=_Caller(), repositories=lambda: REPOSITORIES
    ).invoke_async(rs.model_dump_json(), led)
    architect_note = payload_of(result.results["req_gate"])
    assert "Blast radius pages already fetched for this run" in architect_note
    assert (
        "- `blast_radius/alpha-service@main.upstream.md` — alpha-service@main upstream"
        in architect_note
    )
    assert "Affected services across them: beta-ui@main, gamma-events@main" in architect_note
    design = _design_with(_plain_story("S-1"))
    result = await build_design_gate(led).invoke_async(design.model_dump_json(), led)
    children_note = payload_of(result.results["design_gate"])
    assert "Blast radius pages already fetched for this run" in children_note
    assert "`blast_radius/beta-ui@main.downstream.md`" in children_note
    story_note = _story_note(design.stories[0], design, ["R1"], prefetch=led[PREFETCH_KEY])
    assert "Blast radius pages already fetched for this run" in story_note
    assert "Affected services across them" in story_note
    # Without a stash nothing is added to the notes.
    assert "Blast radius pages already fetched" not in _story_note(
        design.stories[0], design, ["R1"]
    )
    page = (Path(led["shared"]) / SHARED_PATHS.blast_radius).read_text(encoding="utf-8")
    assert page.startswith("# Blast radius\n\n## Pre-fetched pages\n")
    assert (
        "| blast_radius/alpha-service@main.upstream.md | alpha-service@main | upstream | beta-ui@main, gamma-events@main | yes |"
        in page
    )


def test_the_researchers_brief_carries_the_pages_block() -> None:
    plain = research_prompt(2, 7, "trace X")
    assert (
        plain
        == "Research question 2 of 7 from the Solutions-Architect:\n\ntrace X\n\nAnswer with a ResearchDigest."
    )
    briefed = research_prompt(2, 7, "trace X", preamble=prefetch_block(STASH))
    assert briefed.startswith("Blast radius pages already fetched for this run")
    assert briefed.endswith(plain)
    assert research_prompt(1, 1, "q", preamble="") == research_prompt(1, 1, "q")


def test_both_role_prompts_say_the_pages_are_prefetched_within_the_cap() -> None:
    heading = "## Blast radius — a mandatory step"
    for role in ("architect_design", "developer"):
        text = load_prompt(role)
        start = text.index(heading)
        after = text[start + len(heading) :]
        following = re.search(r"^## ", after, flags=re.MULTILINE)
        section = heading + (after if following is None else after[: following.start()])
        collapsed = " ".join(section.split())
        assert "pages are pre-fetched and named in your input" in collapsed, role
        assert "dismissed by name in `blast_radius.summary` with a reason" in collapsed, role
        assert (
            len(section.strip().splitlines()) <= 25
        ), f"{role}: {len(section.strip().splitlines())} lines"


def test_the_blast_radius_page_opens_with_the_prefetched_pages() -> None:
    radius = BlastRadius(summary="purely additive")
    with_pages = blast_radius_page(radius, prefetch=STASH)
    assert with_pages.startswith(
        "# Blast radius\n\n## Pre-fetched pages\n\n| Page | Seed | Direction | Affected services | Truncated |"
    )
    assert (
        "| blast_radius/beta-ui@main.upstream.md | beta-ui@main | upstream | error | no |"
        in with_pages
    )
    assert blast_radius_page(radius) == blast_radius_page(radius, prefetch=None)
    assert "## Pre-fetched pages" not in blast_radius_page(radius)
