"""Cached space blast radius - the `blast_radius_of` tool.

The tool is a closure over one run's shared
workspace and a `caller` seam; the tests fill the seam with fakes and read the pages and the trace.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import autonomous_agent
from autonomous_agent import context_bounds
from autonomous_agent.containers import CONTAINER_LOREKEEPER_PYTHON
from autonomous_agent.grounding import space_blast_radius as sbr
from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.shared_workspace import write_text_atomic


def _ledger(tmp_path: Path) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    shared = run / "shared"
    shared.mkdir(exist_ok=True)
    return {"run_id": "t", "run_dir": str(run), "shared": str(shared), "mode": "autonomous"}


def _trace(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    path = Path(ledger["run_dir"]) / "trace.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class _Caller:
    """A fake Lorekeeper: records every call, answers `# <space> <direction>` or an error."""

    def __init__(self, *, errors: set[str] | None = None, barrier: threading.Barrier | None = None):
        self.calls: list[tuple[str, str]] = []
        self.errors = errors or set()
        self.barrier = barrier
        self._lock = threading.Lock()

    def __call__(self, space_id: str, direction: str) -> str:
        with self._lock:
            self.calls.append((space_id, direction))
        if self.barrier is not None:
            self.barrier.wait(timeout=5)
        if space_id in self.errors:
            return f"error: unknown_space {space_id}"
        return f"# {space_id} {direction}\n\n- caller: route\n"


def _tool(tmp_path: Path, caller: Any, **kwargs: Any) -> tuple[Any, dict[str, Any], Path]:
    ledger = _ledger(tmp_path)
    root = Path(ledger["shared"])
    tool = sbr.build_blast_radius_tool(
        root, caller, ledger=ledger, role="architect_design", **kwargs
    )
    return tool, ledger, root


def test_page_name_sanitises_and_carries_the_direction() -> None:
    assert (
        sbr.page_name("ts-travel-service@master", "upstream")
        == "ts-travel-service@master.upstream.md"
    )
    assert sbr.page_name("a b/c\\d:e", "downstream") == "a_b_c_d_e.downstream.md"
    assert sbr.PAGES_DIR == "blast_radius"
    assert sbr.BLAST_RADIUS_TOOL == "blast_radius_of"
    assert sbr.RAW_TOOL == "space_blast_radius"


def test_a_present_page_is_served_and_lorekeeper_is_not_called(tmp_path: Path) -> None:
    caller = _Caller()
    tool, _ledger, root = _tool(tmp_path, caller)
    page = root / sbr.PAGES_DIR / sbr.page_name("ts-a@master", "upstream")
    page.parent.mkdir(parents=True)
    page.write_text("# cached report\n", encoding="utf-8")
    text = tool(space_ids=["ts-a@master"])
    assert caller.calls == []
    assert "## ts-a@master (cached)" in text
    assert "# cached report" in text
    assert f"shared/{sbr.PAGES_DIR}/ts-a@master.upstream.md" in text


def test_misses_are_fetched_concurrently_and_stored_verbatim(tmp_path: Path) -> None:
    barrier = threading.Barrier(2)  # both misses must be in flight at once, or the wait times out
    caller = _Caller(barrier=barrier)
    tool, _ledger, root = _tool(tmp_path, caller, width=2)
    text = tool(space_ids=["ts-a@master", "ts-b@master"])
    assert sorted(caller.calls) == [("ts-a@master", "upstream"), ("ts-b@master", "upstream")]
    for space in ("ts-a@master", "ts-b@master"):
        page = root / sbr.PAGES_DIR / sbr.page_name(space, "upstream")
        assert page.read_text(encoding="utf-8") == f"# {space} upstream\n\n- caller: route\n"
        assert f"## {space} (fetched)" in text
    # a second call is served from the pages: no further Lorekeeper call
    again = tool(space_ids=["ts-b@master", "ts-a@master"])
    assert len(caller.calls) == 2
    assert again.index("## ts-b@master (cached)") < again.index("## ts-a@master (cached)")


def test_an_error_for_one_space_is_isolated_and_not_stored(tmp_path: Path) -> None:
    caller = _Caller(errors={"ts-bad@master"})
    tool, _ledger, root = _tool(tmp_path, caller)
    text = tool(space_ids=["ts-ok@master", "ts-bad@master"])
    assert "## ts-ok@master (fetched)" in text
    assert "## ts-bad@master (error)" in text and "unknown_space" in text
    assert not (root / sbr.PAGES_DIR / sbr.page_name("ts-bad@master", "upstream")).exists()
    assert (root / sbr.PAGES_DIR / sbr.page_name("ts-ok@master", "upstream")).exists()
    # the error is retried next time, the success is not refetched
    tool(space_ids=["ts-ok@master", "ts-bad@master"])
    assert caller.calls.count(("ts-bad@master", "upstream")) == 2
    assert caller.calls.count(("ts-ok@master", "upstream")) == 1


def test_the_aggregate_keeps_the_asked_order_and_names_the_pages(tmp_path: Path) -> None:
    caller = _Caller()
    tool, _ledger, _root = _tool(tmp_path, caller)
    text = tool(space_ids=["ts-z@master", "ts-a@master", "ts-z@master"], direction="downstream")
    lines = text.splitlines()
    assert lines[0] == "# Blast radius — 2 spaces: 0 cached, 2 fetched, 0 errors"
    assert f"- ts-z@master: shared/{sbr.PAGES_DIR}/ts-z@master.downstream.md (fetched)" in lines
    assert text.index("## ts-z@master (fetched)") < text.index("## ts-a@master (fetched)")
    assert text.count("## ts-z@master") == 1, "duplicates are asked once"
    assert caller.calls == [("ts-z@master", "downstream"), ("ts-a@master", "downstream")] or sorted(
        caller.calls
    ) == [("ts-a@master", "downstream"), ("ts-z@master", "downstream")]


def test_empty_ids_and_an_unknown_direction_are_error_text(tmp_path: Path) -> None:
    caller = _Caller()
    tool, _ledger, _root = _tool(tmp_path, caller)
    assert tool(space_ids=[]).startswith("error:")
    assert tool(space_ids=["ts-a@master"], direction="sideways").startswith("error:")
    assert caller.calls == []

    # a caller that raises is an error section, never an exception
    def boom(space_id: str, direction: str) -> str:
        raise RuntimeError("socket closed")

    tool2, _, _ = _tool(tmp_path / "two", boom)
    text = tool2(space_ids=["ts-a@master"])
    assert "## ts-a@master (error)" in text and "socket closed" in text


def test_one_trace_event_per_call(tmp_path: Path) -> None:
    caller = _Caller(errors={"ts-bad@master"})
    tool, ledger, _root = _tool(tmp_path, caller, width=3)
    tool(space_ids=["ts-a@master", "ts-bad@master"])
    tool(space_ids=["ts-a@master"])
    events = [e for e in _trace(ledger) if e.get("node") == sbr.TRACE_NODE]
    assert len(events) == 2
    first, second = events
    assert first["phase"] == "exit" and first["role"] == "architect_design"
    assert first["spaces"] == ["ts-a@master", "ts-bad@master"]
    assert first["fetched"] == ["ts-a@master"] and first["errors"] == ["ts-bad@master"]
    assert first["cached"] == [] and first["width"] == 3 and first["chars"] > 0
    assert second["cached"] == ["ts-a@master"] and second["fetched"] == []


def test_the_family_is_capped_like_a_shared_read() -> None:
    assert context_bounds.BLAST_RADIUS_TOOLS == (sbr.BLAST_RADIUS_TOOL, sbr.RAW_TOOL)
    page = "y" * 50_000
    assert len(context_bounds.cap_shared_read(page)) <= context_bounds.SHARED_READ_MAX_CHARS


def test_write_text_atomic_replaces_whole(tmp_path: Path) -> None:
    target = tmp_path / "pages" / "p.md"
    write_text_atomic(target, "one")
    write_text_atomic(target, "two")
    assert target.read_text(encoding="utf-8") == "two"
    assert [p.name for p in target.parent.iterdir()] == ["p.md"], "no temp file left behind"


# --- every agent holds it; the prompts open with it ----------------------------------------------


def _fake_raw_tool(calls: list[dict[str, Any]], *, error: bool = False) -> Any:
    """A stand-in for the advertised `space_blast_radius` MCPAgentTool: `tool_name` + `mcp_client`."""
    from types import SimpleNamespace

    class _Client:
        def call_tool_sync(
            self, tool_use_id: str, name: str, arguments: Any = None, **kw: Any
        ) -> Any:
            calls.append({"id": tool_use_id, "name": name, "arguments": dict(arguments or {})})
            if error:
                return {"status": "error", "content": [{"text": "unknown_space: nope"}]}
            return {
                "status": "success",
                "content": [{"text": f"# {arguments['space_id']}\n"}, {"text": "- more\n"}],
            }

    spec = {
        "inputSchema": {"json": {"properties": {"space_id": {}, "format": {}, "direction": {}}}}
    }
    return SimpleNamespace(tool_name=sbr.RAW_TOOL, mcp_client=_Client(), tool_spec=spec)


def _lk(name: str) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(tool_name=name)


def test_the_read_sets_carry_space_blast_radius_and_preflight_requires_it() -> None:
    from autonomous_agent.grounding.lorekeeper import (
        AUTHORITY_TOOLS,
        DEVELOPER_TOOLS,
        IMPLEMENTER_TOOLS,
        LOREKEEPER_READ_TOOLS,
        CorpusNotIngested,
        preflight,
    )

    assert sbr.RAW_TOOL in LOREKEEPER_READ_TOOLS
    assert sbr.RAW_TOOL in AUTHORITY_TOOLS and sbr.RAW_TOOL in DEVELOPER_TOOLS
    assert sbr.RAW_TOOL in IMPLEMENTER_TOOLS
    assert "trace_dependencies" not in IMPLEMENTER_TOOLS, "Business still holds no traversal"
    without = [_lk(n) for n in sorted(LOREKEEPER_READ_TOOLS - {sbr.RAW_TOOL})]
    try:
        preflight(without, lambda: [{"space_id": "s"}])
    except CorpusNotIngested as exc:
        assert sbr.RAW_TOOL in str(exc)
    else:  # pragma: no cover - the assertion is the point
        raise AssertionError("preflight accepted a server without space_blast_radius")


def test_the_caller_calls_the_advertised_tool_through_its_client() -> None:
    calls: list[dict[str, Any]] = []
    caller = sbr.caller_for([_lk("search_code"), _fake_raw_tool(calls)])
    assert caller is not None
    text = caller("ts-a@master", "downstream")
    assert text == "# ts-a@master\n- more\n"
    assert calls[0]["name"] == sbr.RAW_TOOL
    assert calls[0]["arguments"] == {
        "space_id": "ts-a@master",
        "format": "markdown",
        "direction": "downstream",
    }
    assert sbr.caller_for([_lk("search_code")]) is None, "no advertised tool, no caller"
    erroring = sbr.caller_for([_fake_raw_tool([], error=True)])
    assert erroring is not None and erroring("ts-a@master", "upstream").startswith("error:")


def _roles_with(tmp_path: Path, tools: list[Any]) -> Any:
    from autonomous_agent.config import Settings
    from autonomous_agent.roles.factory import build_roles
    from tests.unit.test_roles import _settings as roles_settings  # type: ignore[attr-defined]

    ledger = _ledger(tmp_path)
    ledger["workspace"] = str(Path(ledger["run_dir"]) / "workspace")
    Path(ledger["workspace"]).mkdir(exist_ok=True)
    settings: Settings = roles_settings(tmp_path) if callable(roles_settings) else roles_settings
    return build_roles(settings, lorekeeper_tools=tools, ledger=ledger, require_sandbox=False)


def _guardrail(agent: Any) -> Any:
    from tests.unit.test_roles import _guardrail_of  # type: ignore[attr-defined]

    return _guardrail_of(agent)


def test_every_role_child_and_researcher_holds_the_tool_in_tools_allowlist_and_read_only(
    tmp_path: Path,
) -> None:
    from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS

    calls: list[dict[str, Any]] = []
    tools = [_lk(n) for n in sorted(LOREKEEPER_READ_TOOLS - {sbr.RAW_TOOL})] + [
        _fake_raw_tool(calls)
    ]
    roles = _roles_with(tmp_path, tools)
    agents = {
        "business": roles.business,
        "architect_design": roles.architect_design,
        "developer": roles.developer,
        "child S-1": roles.developer_factory("S-1"),
        "segment 2": roles.architect_segment_factory(2),
    }
    for label, agent in agents.items():
        # the wrapper is a real Strands tool, so the registry holds it; the fake Lorekeeper tools are
        # stand-ins the registry ignores, so the raw tool is checked on the Guardrail's sets alone
        assert sbr.BLAST_RADIUS_TOOL in agent.tool_names, label
        guard = _guardrail(agent)
        assert (
            sbr.BLAST_RADIUS_TOOL in guard.allowed_tools and sbr.RAW_TOOL in guard.allowed_tools
        ), label
        assert (
            sbr.BLAST_RADIUS_TOOL in guard.read_only_tools and sbr.RAW_TOOL in guard.read_only_tools
        ), label


def test_researchers_hold_the_tool_too(tmp_path: Path) -> None:
    from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
    from autonomous_agent.roles.factory import researcher_factory_for
    from tests.unit.test_roles import _settings as roles_settings  # type: ignore[attr-defined]

    ledger = _ledger(tmp_path)
    tools = [_lk(n) for n in sorted(LOREKEEPER_READ_TOOLS - {sbr.RAW_TOOL})] + [_fake_raw_tool([])]
    settings = roles_settings(tmp_path) if callable(roles_settings) else roles_settings
    for family in ("business", "architect_design"):
        agent = researcher_factory_for(family, settings, tools, ledger=ledger)(1, 1)
        assert sbr.BLAST_RADIUS_TOOL in agent.tool_names, family
        guard = _guardrail(agent)
        assert sbr.BLAST_RADIUS_TOOL in guard.allowed_tools and sbr.RAW_TOOL in guard.allowed_tools
        assert (
            sbr.BLAST_RADIUS_TOOL in guard.read_only_tools and sbr.RAW_TOOL in guard.read_only_tools
        )


def test_researchers_hold_no_shared_tools_even_with_a_shared_ledger(tmp_path: Path) -> None:
    """The /shared mount serves the wrapper's pages only —
    a researcher's scope gains no `shared_read`/`shared_write`/`shared_list`."""
    from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
    from autonomous_agent.roles.factory import researcher_factory_for
    from autonomous_agent.shared_workspace import SHARED_TOOLS
    from tests.unit.test_roles import _settings as roles_settings  # type: ignore[attr-defined]

    ledger = _ledger(tmp_path)
    tools = [_lk(n) for n in sorted(LOREKEEPER_READ_TOOLS - {sbr.RAW_TOOL})] + [_fake_raw_tool([])]
    settings = roles_settings(tmp_path) if callable(roles_settings) else roles_settings
    for family in ("business", "architect_design"):
        agent = researcher_factory_for(family, settings, tools, ledger=ledger)(1, 1)
        names = set(agent.tool_names)
        assert sbr.BLAST_RADIUS_TOOL in names, family
        assert not (names & set(SHARED_TOOLS)), f"{family}: {sorted(names & set(SHARED_TOOLS))}"
        guard = _guardrail(agent)
        assert not (set(guard.allowed_tools) & set(SHARED_TOOLS)), family


def test_the_event_carries_the_cache_scope_and_the_unstored_pages(tmp_path: Path) -> None:
    """`cache: shared` by default, `cache: private` when the container fell back to its own
    directory; a page the tool could not store is named in `unstored` instead of vanishing."""
    tool, ledger, _root = _tool(tmp_path, _Caller())
    tool(space_ids=["ts-a@master"])
    tool_private, ledger_private, _root_private = _tool(
        tmp_path / "p", _Caller(), cache_scope=sbr.CACHE_PRIVATE
    )
    tool_private(space_ids=["ts-a@master"])
    shared_event = [e for e in _trace(ledger) if e.get("node") == sbr.TRACE_NODE][-1]
    private_event = [e for e in _trace(ledger_private) if e.get("node") == sbr.TRACE_NODE][-1]
    assert shared_event["cache"] == sbr.CACHE_SHARED == "shared"
    assert private_event["cache"] == sbr.CACHE_PRIVATE == "private"
    assert shared_event["unstored"] == [] and private_event["unstored"] == []
    # An unwritable pages directory: the fetch still answers, the event names the unstored page.
    blocked = tmp_path / "ro" / "shared"
    blocked.mkdir(parents=True)
    (blocked / sbr.PAGES_DIR).write_text("not a directory")
    ledger_ro = {**_ledger(tmp_path / "ro"), "shared": str(blocked)}
    tool_ro = sbr.build_blast_radius_tool(blocked, _Caller(), ledger=ledger_ro, role="business")
    text = tool_ro(space_ids=["ts-a@master"])
    event = [e for e in _trace(ledger_ro) if e.get("node") == sbr.TRACE_NODE][-1]
    assert "# ts-a@master upstream" in text and "page not stored" in text
    assert event["fetched"] == ["ts-a@master"] and event["unstored"] == ["ts-a@master"]


# --- herd-safe fetch -------------------------------------------------------------------------------


class _BlockingCaller(_Caller):
    """A fake Lorekeeper whose first call blocks until `release` is set - the claimant in flight."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()
        self.entered = threading.Event()

    def __call__(self, space_id: str, direction: str) -> str:
        self.entered.set()
        assert self.release.wait(timeout=10), "the test never released the claimant"
        return super().__call__(space_id, direction)


def _two_tools(tmp_path: Path, caller: Any, **kwargs: Any) -> tuple[Any, Any, dict[str, Any], Path]:
    """Two tool instances over ONE pages directory - two containers, or two agents, of one run."""
    ledger = _ledger(tmp_path)
    root = Path(ledger["shared"])
    a = sbr.build_blast_radius_tool(
        root, caller, ledger=ledger, role="architect_research", **kwargs
    )
    b = sbr.build_blast_radius_tool(
        root, caller, ledger=ledger, role="architect_research", **kwargs
    )
    return a, b, ledger, root


def test_two_concurrent_misses_over_one_directory_fetch_once(tmp_path: Path) -> None:
    """The first caller claims `<page>.fetching`; the second finds the marker, waits, and serves the
    page as `cached` with `waited` - one Lorekeeper call for two agents that missed together."""
    caller = _BlockingCaller()
    a, b, ledger, root = _two_tools(tmp_path, caller, poll_s=0.02, wait_s=10.0)
    out: dict[str, str] = {}
    first = threading.Thread(target=lambda: out.__setitem__("a", a(space_ids=["ts-x@master"])))
    first.start()
    assert caller.entered.wait(timeout=5), "the claimant never reached the caller"
    marker = sbr.marker_path(root, "ts-x@master", "upstream")
    assert marker.exists(), "the claimant left no marker while fetching"
    second = threading.Thread(target=lambda: out.__setitem__("b", b(space_ids=["ts-x@master"])))
    second.start()
    import time as _time

    _time.sleep(0.1)  # the second instance is polling on the marker
    caller.release.set()
    first.join(timeout=10)
    second.join(timeout=10)
    assert caller.calls == [("ts-x@master", "upstream")], "exactly one fetch"
    assert not marker.exists(), "the marker is released after the page is written"
    assert "(fetched)" in out["a"] and "(cached)" in out["b"]
    events = [e for e in _trace(ledger) if e.get("node") == sbr.TRACE_NODE]
    by_state = {tuple(e["fetched"]): e for e in events}
    fetched = by_state[("ts-x@master",)]
    waited = next(e for e in events if e["cached"] == ["ts-x@master"])
    assert fetched["waited"] == [] and waited["waited"] == ["ts-x@master"]


def test_a_stale_marker_is_taken_over(tmp_path: Path) -> None:
    caller = _Caller()
    tool, ledger, root = _tool(tmp_path, caller, poll_s=0.02, wait_s=5.0)
    marker = sbr.marker_path(root, "ts-old@master", "upstream")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("")
    stale = os.stat(marker).st_mtime - 60.0
    os.utime(marker, (stale, stale))
    text = tool(space_ids=["ts-old@master"])
    assert caller.calls == [("ts-old@master", "upstream")], "a stale marker does not stop the fetch"
    assert "(fetched)" in text and not marker.exists()
    assert sbr.page_path(root, "ts-old@master", "upstream").is_file()
    event = [e for e in _trace(ledger) if e.get("node") == sbr.TRACE_NODE][-1]
    assert event["fetched"] == ["ts-old@master"] and event["waited"] == []


def test_a_failed_fetch_clears_the_marker_and_stores_no_page(tmp_path: Path) -> None:
    caller = _Caller(errors={"ts-bad@master"})
    tool, ledger, root = _tool(tmp_path, caller, poll_s=0.02, wait_s=5.0)
    text = tool(space_ids=["ts-bad@master"])
    assert "(error)" in text
    assert not sbr.marker_path(root, "ts-bad@master", "upstream").exists()
    assert not sbr.page_path(root, "ts-bad@master", "upstream").exists()
    # A peer arriving afterwards fetches for itself rather than waiting on nothing.
    peer = _Caller()
    tool2 = sbr.build_blast_radius_tool(
        root, peer, ledger=ledger, role="business", poll_s=0.02, wait_s=5.0
    )
    tool2(space_ids=["ts-bad@master"])
    assert peer.calls == [("ts-bad@master", "upstream")]


def test_a_timed_out_wait_falls_back_to_fetching(tmp_path: Path) -> None:
    """A fresh marker nobody releases (a claimant that hangs) holds a peer for at most `wait_s`; then
    the peer takes the marker over and fetches."""
    caller = _Caller()
    tool, ledger, root = _tool(tmp_path, caller, poll_s=0.02, wait_s=0.2)
    marker = sbr.marker_path(root, "ts-hung@master", "upstream")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("")
    text = tool(space_ids=["ts-hung@master"])
    assert caller.calls == [("ts-hung@master", "upstream")]
    assert "(fetched)" in text and not marker.exists()
    event = [e for e in _trace(ledger) if e.get("node") == sbr.TRACE_NODE][-1]
    assert event["fetched"] == ["ts-hung@master"] and event["waited"] == []


def test_marker_constants_and_path() -> None:
    assert sbr.MARKER_SUFFIX == ".fetching" and sbr.POLL_S == 0.5 and sbr.WAIT_S == 120.0
    root = Path("/r")
    assert sbr.marker_path(root, "ts-a@master", "upstream") == root / sbr.PAGES_DIR / (
        sbr.page_name("ts-a@master", "upstream") + sbr.MARKER_SUFFIX
    )


def test_no_advertised_tool_builds_no_wrapper(tmp_path: Path) -> None:
    from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS

    roles = _roles_with(tmp_path, [_lk(n) for n in sorted(LOREKEEPER_READ_TOOLS - {sbr.RAW_TOOL})])
    for agent in (roles.business, roles.architect_design, roles.developer):
        assert sbr.BLAST_RADIUS_TOOL not in agent.tool_names
        assert sbr.BLAST_RADIUS_TOOL not in _guardrail(agent).allowed_tools


def test_the_prompts_open_the_blast_radius_step_with_the_tool() -> None:
    from autonomous_agent.roles.factory import (
        _architect_research_section,
        _business_research_section,
    )

    prompts = Path("autonomous_agent/grounding/prompts")
    for name in (
        "architect_design",
        "developer",
        "architect_research",
        "business",
        "business_research",
    ):
        text = (prompts / f"{name}.md").read_text(encoding="utf-8")
        assert f"`{sbr.BLAST_RADIUS_TOOL}`" in text, name
        assert "28/09/2026" in text, name
    for section in (_architect_research_section(), _business_research_section()):
        assert f"`{sbr.BLAST_RADIUS_TOOL}`" in section
    # The researcher prompts say the page is the run's
    # shared one and usually already present - read it, do not re-fetch.
    for name in ("architect_research", "business_research"):
        text = (prompts / f"{name}.md").read_text(encoding="utf-8")
        assert "usually already present" in text, name


# --- build.sh: the operator's Lorekeeper, and a smoke that lists the tools -------------------------

ROOT = Path(autonomous_agent.__file__).resolve().parent.parent
IMAGES = ROOT / "autonomous_agent" / "images"


#: The two scripts that copy a Lorekeeper checkout into an image: the role images and the arm image.
BUILD_SCRIPTS = ("autonomous_agent/images/build.sh", "autonomous_agent/harness/arm_image/build.sh")


def _print_source(
    repo: Path, home: Path, script: str = BUILD_SCRIPTS[0], **env: str
) -> subprocess.CompletedProcess[str]:
    """`build.sh --print-source` from a copy of the script inside `repo`, with `HOME` = `home` (the
    toml's `~`), a bare PATH and no `AA_LOREKEEPER_SRC` unless given - no docker is needed."""
    return subprocess.run(
        ["bash", str(repo / script), "--print-source"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home), **env},
        timeout=60,
    )


def _checkout(path: Path, *, lorekeeper: bool = True) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "pyproject.toml").write_text("[project]\nname = 'lorekeeper'\n")
    (path / "README.md").write_text("fixture\n")
    if lorekeeper:
        (path / "lorekeeper").mkdir(exist_ok=True)
    (path / ".venv" / "bin").mkdir(parents=True, exist_ok=True)
    (path / ".venv" / "bin" / "python").write_text("")
    return path


def test_build_sh_derives_the_source_from_the_toml_and_refuses_an_invalid_one(
    tmp_path: Path,
) -> None:
    """The images carry the Lorekeeper the operator runs. `$AA_LOREKEEPER_SRC` first, else the
    checkout `autonomous_agent.toml`'s `lorekeeper_python` belongs to (`<checkout>/.venv/bin/python`,
    `~` expanded, a commented line ignored), else the sibling checkout; the provenance is printed;
    a source without `pyproject.toml` and `lorekeeper/` is refused with exit 2 before docker is
    even looked for. Exercised on a copy of the script over a temporary layout."""
    repo = tmp_path / "repo"
    for script in BUILD_SCRIPTS:
        assert subprocess.run(["bash", "-n", str(ROOT / script)], check=False).returncode == 0
        (repo / script).parent.mkdir(parents=True)
        shutil.copy(ROOT / script, repo / script)
    home = tmp_path / "home"
    operator = _checkout(home / "tmp" / "Lorekeeper")
    toml = repo / "autonomous_agent.toml"
    toml.write_text(
        '#lorekeeper_python = "~/elsewhere/Lorekeeper/.venv/bin/python"\n'
        'lorekeeper_python="~/tmp/Lorekeeper/.venv/bin/python"\n'
    )

    # 1. The toml wins over a sibling and names its provenance - in both scripts.
    sibling = _checkout(tmp_path / "Lorekeeper")
    for script in BUILD_SCRIPTS:
        got = _print_source(repo, home, script)
        assert got.returncode == 0, (script, got.stderr)
        assert (
            f"build.sh: lorekeeper source: {operator} (autonomous_agent.toml lorekeeper_python)"
            in got.stdout + got.stderr
        ), script

    # 2. The environment wins over the toml.
    other = _checkout(tmp_path / "other")
    got = _print_source(repo, home, AA_LOREKEEPER_SRC=str(other))
    assert got.returncode == 0, got.stderr
    assert f"build.sh: lorekeeper source: {other} (AA_LOREKEEPER_SRC)" in got.stdout + got.stderr

    # 3. No toml line → the sibling checkout beside the repository.
    toml.write_text('#lorekeeper_python = "~/tmp/Lorekeeper/.venv/bin/python"\n')
    got = _print_source(repo, home)
    assert got.returncode == 0, got.stderr
    assert f"build.sh: lorekeeper source: {sibling} (sibling checkout)" in got.stdout + got.stderr

    # 4. A toml pointing at a venv whose checkout has no `lorekeeper/` is refused, path and lack named.
    broken = _checkout(home / "broken", lorekeeper=False)
    toml.write_text('lorekeeper_python = "~/broken/.venv/bin/python"\n')
    got = _print_source(repo, home)
    assert got.returncode == 2
    assert (
        str(broken) in got.stderr
        and "lorekeeper/" in got.stderr
        and "AA_LOREKEEPER_SRC" in got.stderr
    )

    # 5. Nothing anywhere: refused, the remedy named.
    toml.unlink()
    shutil.rmtree(sibling)
    got = _print_source(repo, home)
    assert got.returncode == 2 and "AA_LOREKEEPER_SRC" in got.stderr


def test_build_sh_required_tools_equal_the_product_set_and_the_smoke_lists_tools() -> None:
    """The script's `required_tools` array is `LOREKEEPER_READ_TOOLS`, name for name, and `smoke()`
    hands exactly that list to `python -m autonomous_agent.harness.arm_store_probe --smoke-image`,
    whose handshake sends initialize, `initialized` and `tools/list` to the in-image
    server (`CONTAINER_LOREKEEPER_PYTHON -m lorekeeper.cli serve`, stdin held open until the list
    is read), fails the image when a required name is missing and prints the count it advertised."""
    from autonomous_agent.harness import arm_store_probe as probe

    build = (IMAGES / "build.sh").read_text()
    body = "\n".join(line for line in build.splitlines() if not line.lstrip().startswith("#"))
    match = re.search(r"(?ms)^required_tools=\((.*?)\)", body)
    assert match, "build.sh declares required_tools=(…)"
    assert set(match.group(1).split()) == set(LOREKEEPER_READ_TOOLS)
    smoke = re.search(r"(?ms)^smoke\(\)\s*\{\n(.*?)^\}", body)
    assert smoke, "build.sh defines smoke()"
    block = smoke.group(1)
    assert "-m autonomous_agent.harness.arm_store_probe --smoke-image" in block
    assert '--require "${required_tools[@]}"' in block and "required_tools" in block
    assert "printf" not in block and "probe_requests" not in body
    methods = [json.loads(r)["method"] for r in probe.PROBE_REQUESTS]
    assert methods == ["initialize", "notifications/initialized", "tools/list"]
    smoke_cmd = probe.smoke_argv(runtime="docker", image="x")
    assert smoke_cmd[-4:] == [CONTAINER_LOREKEEPER_PYTHON, "-m", "lorekeeper.cli", "serve"]
    assert (
        "advertises" in probe.SMOKE_MISSING_TEMPLATE and "AA_LOREKEEPER_SRC" in probe.SMOKE_REMEDY
    )
    assert "--print-source" in body, "the derivation is reachable without docker"
