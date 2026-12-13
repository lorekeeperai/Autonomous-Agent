"""The run's space ids are resolved once and handed to every role.

Every role's input carries the same id list; no corpus or no listing is no list and no change; a
researcher's `search_code` call that names no `space_ids` is sent with the run's ids and counted
`defaulted`; a list the agent wrote is never overridden; an id the server refuses falls back to
the unfiltered call.
"""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent

from autonomous_agent import agent_protocol
from autonomous_agent.agent_main import local_ledger
from autonomous_agent.config import ESTATE_NAMES_FILE_ENV, Settings
from autonomous_agent.contracts import BlastRadius, Design, UserStory
from autonomous_agent.grounding import run_spaces
from autonomous_agent.grounding.consumers import search_caller_for
from autonomous_agent.grounding.prefetch import repositories_caller_for
from autonomous_agent.grounding.research_dispatch import research_prompt
from autonomous_agent.grounding.run_spaces import (
    RUN_SPACES_KEY,
    SearchScopeDefault,
    research_preamble,
    resolve_run_spaces,
    run_space_ids,
    space_ids_lines,
    with_space_ids,
)
from autonomous_agent.harness import flow_facts
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes import design_gate, dev_pool, req_gate
from tests.unit.test_aa651_lookup_space_ids import STORE, _Client, _members_root, _tools

RUN_IDS = ["alpha-service@main", "beta-reports@main", "beta-reports@release"]
NAMES = ("alpha-service", "beta-reports", "gamma-ui")


def _ledger(tmp_path: Path, *, names: tuple[str, ...] = NAMES) -> tuple[Any, Settings]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    env = {"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path / "runs")}
    if names:
        file = tmp_path / "estate-names.txt"
        file.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
        env[ESTATE_NAMES_FILE_ENV] = str(file)
    settings = Settings.from_env(env)
    led = new_run(settings, "r1")
    led["workspace"] = str(_members_root(tmp_path / "trial"))
    return led, settings


def _resolve(led: Any, settings: Settings, client: _Client) -> dict[str, Any]:
    return resolve_run_spaces(
        led,
        repositories_caller_for(_tools(client)),
        estate_source=settings.estate_source,
        estate_names_file=settings.estate_names_file,
    )


# --- resolved once ---------------------------------------------------------------------------------


def test_the_ids_are_resolved_once_and_recorded(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    client = _Client()
    record = _resolve(led, settings, client)
    assert record["space_ids"] == RUN_IDS and record["unmatched"] == ["gamma-ui"]
    assert led[RUN_SPACES_KEY] is record and run_space_ids(led) == RUN_IDS
    # A second resolution reads the record, never the store.
    assert _resolve(led, settings, client) is record
    assert [name for name, _ in client.calls] == ["list_repositories"]
    events = [e for e in read_trace(led) if e["node"] == "run_spaces"]
    assert len(events) == 1
    assert (events[0]["phase"], events[0]["space_ids"], events[0]["spaces_unmatched"]) == (
        "resolved",
        3,
        1,
    )
    assert "skipped" not in events[0]


def test_no_corpus_or_no_listing_is_no_list(tmp_path: Path) -> None:
    # No corpus: the listing is not even read.
    led, settings = _ledger(tmp_path, names=())
    client = _Client()
    record = _resolve(led, settings, client)
    assert record["space_ids"] == [] and record["skipped"] == run_spaces.SKIPPED_NO_CORPUS
    assert client.calls == []
    assert [e for e in read_trace(led) if e["node"] == "run_spaces"] == []
    # No listing caller.
    led2, settings2 = _ledger(tmp_path / "two")
    record2 = resolve_run_spaces(led2, None, estate_names_file=settings2.estate_names_file)
    assert record2["space_ids"] == [] and record2["skipped"] == run_spaces.SKIPPED_NO_LISTING

    # A listing that fails.
    def broken() -> list[str]:
        raise RuntimeError("store down")

    led3, settings3 = _ledger(tmp_path / "three")
    record3 = resolve_run_spaces(led3, broken, estate_names_file=settings3.estate_names_file)
    assert record3["space_ids"] == [] and "store down" in record3["skipped"]
    for ledger in (led, led2, led3):
        assert space_ids_lines(ledger) == [] and with_space_ids("ask", ledger) == "ask"


def test_a_listing_that_does_not_cover_the_run_is_no_list(tmp_path: Path) -> None:
    # A members root whose start repository the store does not hold.
    led, settings = _ledger(tmp_path)
    record = _resolve(led, settings, _Client(store=["beta-reports@main", "zeta-foreign@main"]))
    assert record["space_ids"] == [] and record["skipped"] == run_spaces.SKIPPED_NOT_COVERED
    # A single repository: one directory sharing a name with a foreign space is a coincidence.
    mono = tmp_path / "mono"
    for name in (".git", "docs", "src", "tests", "tools"):
        (mono / name).mkdir(parents=True)
    led2, _ = _ledger(tmp_path / "two", names=())
    led2["workspace"] = str(mono)
    client = _Client(store=["docs@main", "zeta-foreign@main"])
    record2 = resolve_run_spaces(led2, repositories_caller_for(_tools(client)))
    assert record2["space_ids"] == [] and record2["skipped"] == run_spaces.SKIPPED_NOT_COVERED
    # The same repository when the store holds its directories.
    led3, _ = _ledger(tmp_path / "three", names=())
    led3["workspace"] = str(mono)
    client3 = _Client(store=["docs@main", "src@main", "tests@main", "zeta-foreign@main"])
    record3 = resolve_run_spaces(led3, repositories_caller_for(_tools(client3)))
    assert record3["space_ids"] == ["docs@main", "src@main", "tests@main"]
    assert record3["unmatched"] == ["tools"]


# --- every role's input ----------------------------------------------------------------------------


def _story() -> UserStory:
    return UserStory(
        id="S-1",
        requirement_ids=["R1"],
        title="t",
        description="d",
        test_plan=["one"],
        measurable_done="done",
        writes_under=["alpha-service/src/"],
    )


def _design() -> Design:
    from tests.unit.test_design_gate import GUIDANCE

    return Design(
        markdown="# d",
        stories=[_story()],
        guidance=GUIDANCE,
        blast_radius=BlastRadius(summary="purely additive"),
    )


def test_every_role_input_carries_the_same_list(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    _resolve(led, settings, _Client())
    [line] = space_ids_lines(led)
    listed = ", ".join(f"`{s}`" for s in RUN_IDS)
    assert listed in line and "`space_ids`" in line and "`search_code`" in line
    # The Business Agent: the entry prompt.
    business = with_space_ids("Add a refund.", led)
    assert business.startswith("Add a refund.") and line in business
    # Interrupt responses are not a prompt.
    responses = [{"interruptResponse": {"interruptId": "i", "response": "yes"}}]
    assert with_space_ids(responses, led) is responses
    # The Developer: the design gate's hand-off note.
    developer = design_gate._handoff_note(_design(), ["R1"], run_spaces=led[RUN_SPACES_KEY])
    assert line in developer
    # A child: its story note.
    child = dev_pool._story_note(_story(), _design(), ["R1"], run_spaces=led[RUN_SPACES_KEY])
    assert line in child
    # A researcher: the preamble of its question, with the promise only it is given.
    preamble = research_preamble("", led)
    assert listed in preamble and "names no `space_ids` is sent with exactly these" in preamble
    assert "sent with exactly these" not in line
    prompt = research_prompt(1, 2, "what reaches x?", preamble)
    assert prompt.startswith(preamble) and "what reaches x?" in prompt
    assert research_preamble("PAGES", led).startswith("PAGES\n\n")
    # Without a record every one of them is unchanged.
    assert line not in design_gate._handoff_note(_design(), ["R1"])
    assert line not in dev_pool._story_note(_story(), _design(), ["R1"])
    assert research_preamble("", {}) == "" and research_preamble("PAGES", None) == "PAGES"


def test_the_architects_hand_off_names_the_list() -> None:
    """`req_gate`'s hand-off note takes the run's spaces from the ledger, beside the pages."""
    tree = ast.parse(Path(req_gate.__file__).read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", "") == "space_ids_lines"
        and [getattr(a, "id", "") for a in node.args] == ["ledger"]
    ]
    assert calls


def test_the_entry_point_and_the_graph_are_wired() -> None:
    from autonomous_agent import cli, dispatcher, graph
    from autonomous_agent.grounding import research_dispatch

    assert "with_space_ids(prompt, ledger)" in Path(cli.__file__).read_text(encoding="utf-8")
    assert "resolve_run_spaces(" in Path(graph.__file__).read_text(encoding="utf-8")
    assert "research_preamble(" in Path(dispatcher.__file__).read_text(encoding="utf-8")
    assert "research_preamble(" in Path(research_dispatch.__file__).read_text(encoding="utf-8")


def test_a_contained_agent_is_handed_the_record(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    _resolve(led, settings, _Client())
    assert RUN_SPACES_KEY in agent_protocol.LEDGER_STASH_KEYS
    stash = json.loads(json.dumps(agent_protocol.ledger_subset(led)))
    inside = local_ledger(tmp_path / "agent", stash)
    assert run_space_ids(inside) == RUN_IDS


def test_the_design_gate_uses_the_runs_ids_and_reads_no_second_listing(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    client = _Client()
    _resolve(led, settings, client)
    caller = search_caller_for(_tools(client))

    def never() -> list[str]:
        raise AssertionError("the listing is read once per run")

    ids, unmatched, error = design_gate._run_space_ids(
        {"alpha-service"}, never, caller, led[RUN_SPACES_KEY]
    )
    assert (ids, unmatched, error) == (RUN_IDS, ["gamma-ui"], None)
    # Without a record the gate's note carries no spaces.
    ids2, _, _ = design_gate._run_space_ids({"alpha-service"}, lambda: list(STORE), caller, None)
    assert ids2 == ["alpha-service@main"]


# --- the researchers' default ----------------------------------------------------------------------


def _researcher(family: str, led: Any, settings: Settings, client: _Client) -> Any:
    from autonomous_agent.roles.factory import researcher_factory_for

    return researcher_factory_for(family, settings, _tools(client), ledger=led)(1, 1)


def test_a_researcher_of_either_family_carries_the_default(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    for family in ("business", "architect_design"):
        agent = _researcher(family, led, settings, _Client())
        probe = BeforeToolCallEvent(
            agent=agent,
            selected_tool=None,
            tool_use={"toolUseId": "p", "name": "none", "input": {}},
            invocation_state={},
        )
        kinds = [
            type(getattr(cb, "__self__", None)).__name__
            for cb in agent.hooks.get_callbacks_for(probe)
        ]
        assert "SearchScopeDefault" in kinds
        # After the recorder and the Guardrail: the attempt is recorded as the agent wrote it.
        assert kinds.index("SearchScopeDefault") > kinds.index("Guardrail")
        assert kinds.index("SearchScopeDefault") > kinds.index("RoleActivityRecorder")


def _before(
    hook: SearchScopeDefault, args: dict[str, Any], *, use_id: str = "t1", tool: Any = None
) -> Any:
    client = _Client()
    selected = tool if tool is not None else _tools(client)[0]
    event = BeforeToolCallEvent(
        agent=SimpleNamespace(),  # type: ignore[arg-type]
        selected_tool=selected,
        tool_use={"toolUseId": use_id, "name": "search_code", "input": args},
        invocation_state={},
    )
    hook._before_tool_call(event)
    return event


def test_a_call_that_names_no_space_ids_is_sent_with_the_runs(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    _resolve(led, settings, _Client())
    hook = SearchScopeDefault("architect_design[research-1.1]", led)
    written = {"query": "paid_event"}
    event = _before(hook, written)
    assert event.tool_use["input"] == {"query": "paid_event", "space_ids": RUN_IDS}
    # The block the agent wrote is left as written.
    assert written == {"query": "paid_event"}
    # An empty or null list names none.
    assert (
        _before(hook, {"query": "q", "space_ids": []}, use_id="t2").tool_use["input"]["space_ids"]
        == RUN_IDS
    )
    assert (
        _before(hook, {"query": "q", "space_ids": None}, use_id="t3").tool_use["input"]["space_ids"]
        == RUN_IDS
    )
    # An explicit list is never overridden; another tool is never touched.
    own = {"query": "q", "space_ids": ["zeta-foreign@main"]}
    assert _before(hook, own, use_id="t4").tool_use["input"] is own
    other = BeforeToolCallEvent(
        agent=SimpleNamespace(),  # type: ignore[arg-type]
        selected_tool=None,
        tool_use={"toolUseId": "t5", "name": "get_component", "input": {"component_id": "c"}},
        invocation_state={},
    )
    hook._before_tool_call(other)
    assert other.tool_use["input"] == {"component_id": "c"}
    events = [e for e in read_trace(led) if e["node"] == "search_scope"]
    assert [e["phase"] for e in events] == ["defaulted"] * 3
    assert {e["role"] for e in events} == {"architect_design[research-1.1]"}
    assert {e["space_ids"] for e in events} == {3}


def test_nothing_is_defaulted_without_a_list_or_an_advertised_parameter(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path, names=())
    _resolve(led, settings, _Client())
    hook = SearchScopeDefault("business[research-1.1]", led)
    assert _before(hook, {"query": "q"}).tool_use["input"] == {"query": "q"}
    # A server that does not advertise `space_ids` is called as written.
    led2, settings2 = _ledger(tmp_path / "two")
    _resolve(led2, settings2, _Client())
    hook2 = SearchScopeDefault("business[research-1.1]", led2)
    older = _tools(_Client(), advertised=False)[0]
    assert _before(hook2, {"query": "q"}, tool=older).tool_use["input"] == {"query": "q"}
    assert [e for e in read_trace(led2) if e["node"] == "search_scope"] == []
    # A ledger-less build defaults nothing and raises nothing.
    assert _before(SearchScopeDefault("x", None), {"query": "q"}).tool_use["input"] == {
        "query": "q"
    }


def test_a_refused_id_falls_back_to_the_call_as_written(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    _resolve(led, settings, _Client())
    hook = SearchScopeDefault("architect_design[research-2.1]", led)
    event = _before(hook, {"query": "one"})
    after = AfterToolCallEvent(
        agent=SimpleNamespace(),  # type: ignore[arg-type]
        selected_tool=None,
        tool_use=event.tool_use,
        invocation_state={},
        result={
            "toolUseId": "t1",
            "status": "error",
            "content": [{"text": "Unknown space_id(s): gone@main"}],
        },
    )
    hook._after_tool_call(after)
    # The call is asked again without the ids, and nothing is defaulted afterwards.
    assert after.retry is True and hook.refused is True
    assert after.tool_use["input"] == {"query": "one"}
    again = BeforeToolCallEvent(
        agent=SimpleNamespace(),  # type: ignore[arg-type]
        selected_tool=_tools(_Client())[0],
        tool_use=after.tool_use,
        invocation_state={},
    )
    hook._before_tool_call(again)
    assert again.tool_use["input"] == {"query": "one"}
    assert _before(hook, {"query": "two"}, use_id="t9").tool_use["input"] == {"query": "two"}
    phases = [e["phase"] for e in read_trace(led) if e["node"] == "search_scope"]
    assert phases == ["defaulted", "refused"]
    # Any other error is the agent's to read: no retry.
    hook2 = SearchScopeDefault("architect_design[research-3.1]", led)
    event2 = _before(hook2, {"query": "one"}, use_id="u1")
    after2 = AfterToolCallEvent(
        agent=SimpleNamespace(),  # type: ignore[arg-type]
        selected_tool=None,
        tool_use=event2.tool_use,
        invocation_state={},
        result={"toolUseId": "u1", "status": "error", "content": [{"text": "timeout"}]},
    )
    hook2._after_tool_call(after2)
    assert after2.retry is False and hook2.refused is False


def test_the_default_is_applied_inside_a_real_tool_call(tmp_path: Path) -> None:
    """Through the SDK's executor: the server receives the ids, the conversation keeps the call."""
    from strands import Agent, tool
    from strands.models import BedrockModel
    from strands.tools.executors._executor import ToolExecutor

    led, settings = _ledger(tmp_path)
    _resolve(led, settings, _Client())
    received: list[dict[str, Any]] = []

    @tool(name="search_code")
    def search_code(query: str, space_ids: list[str] | None = None) -> str:
        """Search.

        Args:
            query: The query.
            space_ids: The spaces.
        """
        received.append({"query": query, "space_ids": space_ids})
        return "ok"

    agent = Agent(
        model=BedrockModel(model_id="stand-in", region_name="us-east-1"),
        tools=[search_code],
        hooks=[SearchScopeDefault("architect_design[research-1.1]", led)],
        callback_handler=None,
    )
    written = {"toolUseId": "t1", "name": "search_code", "input": {"query": "paid_event"}}

    async def run() -> None:
        async for _ in ToolExecutor._stream(agent, written, [], {}):  # type: ignore[arg-type]
            pass

    asyncio.run(run())
    assert received == [{"query": "paid_event", "space_ids": RUN_IDS}]
    assert written["input"] == {"query": "paid_event"}


# --- the record --------------------------------------------------------------------------------------


def test_the_exploration_block_counts_defaulted_beside_scoped_and_unscoped(tmp_path: Path) -> None:
    calls = [
        ("search_code", {"query": "a", "space_ids": ["alpha-service@main"]}),
        ("search_code", {"query": "b"}),
        ("search_code", {"query": "c"}),
        ("search_code", {"query": "d"}),
    ]
    block = flow_facts.exploration_from_calls(calls, [], defaulted=2)
    assert block["search_code_calls"] == 4
    assert block["search_code_scoped"] == 1
    assert block["search_code_defaulted"] == 2
    assert block["search_code_unscoped"] == 1
    assert block["search_code_scope"] == "scoped 1 of 4, defaulted 2"
    # Without a default the block and its phrase are unchanged.
    plain = flow_facts.exploration_from_calls(calls, [])
    assert (plain["search_code_defaulted"], plain["search_code_unscoped"]) == (0, 3)
    assert plain["search_code_scope"] == "scoped 1 of 4"
    assert "search_code_defaulted" in flow_facts.EXPLORATION_KEYS
    # From a trace: per role and over the whole trace.
    role = "architect_design[research-1.1]"
    events: list[dict[str, Any]] = [
        {
            "node": "tool",
            "phase": "attempt",
            "role": role,
            "tool": "search_code",
            "args": {"query": "b"},
        },
        {"node": "search_scope", "phase": "defaulted", "role": role, "tool": "search_code"},
        {
            "node": "tool",
            "phase": "attempt",
            "role": role,
            "tool": "search_code",
            "args": {"query": "c"},
        },
        {
            "node": "tool",
            "phase": "attempt",
            "role": "architect_design",
            "tool": "search_code",
            "args": {"query": "a", "space_ids": ["alpha-service@main"]},
        },
    ]
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    by_role = flow_facts.exploration_from_trace(trace)
    assert by_role is not None
    assert by_role[role]["search_code_scope"] == "scoped 0 of 2, defaulted 1"
    assert by_role[role]["search_code_unscoped"] == 1
    assert by_role["architect_design"]["search_code_scope"] == "scoped 1 of 1"
    whole = flow_facts.exploration_of_whole_trace(trace)
    assert whole is not None and whole["search_code_scope"] == "scoped 1 of 3, defaulted 1"


def test_the_product_does_not_name_the_benchmark_directory() -> None:
    source = Path(run_spaces.__file__).read_text(encoding="utf-8")
    assert "bench" + "marks" not in source
