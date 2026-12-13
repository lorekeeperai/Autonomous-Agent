"""The design gate's lookups name the run's spaces.

An unfiltered `search_code` reads every space of the store; naming `space_ids` costs one read per
space named. The gate resolves the corpus's space ids once (`list_repositories` against the corpus
names of `run_corpus`), passes them on every consumers lookup, never sends an id the listing does
not hold, and makes the unfiltered call when it cannot know the corpus, the listing, or whether
the server takes the parameter.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.config import ESTATE_NAMES_FILE_ENV, Settings
from autonomous_agent.contracts import BlastRadius, Design, UserStory
from autonomous_agent.grounding.consumers import (
    CONSUMERS_PHASE,
    corpus_space_ids,
    scoped_caller,
    search_caller_for,
)
from autonomous_agent.grounding.prefetch import repositories_caller_for
from autonomous_agent.harness import flow_facts
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from tests.unit.test_design_gate import GUIDANCE

#: A store of two corpora: the run's (`alpha-service`, `beta-reports` on two branches) and another's.
STORE = [
    "alpha-service@main",
    "beta-reports@main",
    "beta-reports@release",
    "zeta-foreign@main",
    "omega-other@master",
]
HITS = "beta-reports@main::handlers.onPaid#2\n"


class _Client:
    """A stand-in MCP client: records every call, answers the listing and the search."""

    def __init__(self, store: list[str] = STORE, refuse_filtered: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.store = store
        self.refuse_filtered = refuse_filtered

    def call_tool_sync(self, tool_use_id: str, name: str, arguments: Any = None, **kw: Any) -> Any:
        args = dict(arguments or {})
        self.calls.append((name, args))
        if name == "list_repositories":
            text = "[" + ",".join(f'{{"space_id":"{s}","space_kind":"code"}}' for s in self.store)
            return {"status": "success", "content": [{"text": text + "]"}]}
        if self.refuse_filtered and "space_ids" in args:
            return {"status": "error", "content": [{"text": "Unknown space_id(s): gone@main"}]}
        return {"status": "success", "content": [{"text": HITS}]}

    def searches(self) -> list[dict[str, Any]]:
        return [args for name, args in self.calls if name == "search_code"]


def _tools(client: _Client, *, advertised: bool = True) -> list[Any]:
    properties: dict[str, Any] = {"query": {"type": "string"}}
    if advertised:
        properties["space_ids"] = {"type": "array", "items": {"type": "string"}}
    spec = {"name": "search_code", "inputSchema": {"json": {"properties": properties}}}
    return [
        SimpleNamespace(tool_name="search_code", mcp_client=client, tool_spec=spec),
        SimpleNamespace(tool_name="list_repositories", mcp_client=client),
    ]


def test_corpus_names_resolve_to_the_listed_ids_and_the_rest_is_counted() -> None:
    ids, unmatched = corpus_space_ids({"alpha-service", "beta-reports", "gamma-ui"}, STORE)
    # Listing order; a name with several branches keeps all of them; another corpus's are left out.
    assert ids == ["alpha-service@main", "beta-reports@main", "beta-reports@release"]
    assert unmatched == ["gamma-ui"]
    assert corpus_space_ids(None, STORE) == ([], [])
    assert corpus_space_ids({"alpha-service"}, []) == ([], ["alpha-service"])


def test_the_caller_sends_space_ids_only_when_given_and_advertised() -> None:
    client = _Client()
    caller = search_caller_for(_tools(client))
    assert caller is not None and getattr(caller, "accepts_space_ids", False) is True
    assert caller("paid_event") == HITS
    assert client.searches()[-1] == {"query": "paid_event"}
    scoped = scoped_caller(caller, ["alpha-service@main", "beta-reports@main"])
    assert scoped("paid_event") == HITS
    assert client.searches()[-1] == {
        "query": "paid_event",
        "space_ids": ["alpha-service@main", "beta-reports@main"],
    }
    # A server that does not advertise the parameter is called unfiltered, whatever is resolved.
    older = _Client()
    plain = search_caller_for(_tools(older, advertised=False))
    assert plain is not None and getattr(plain, "accepts_space_ids", True) is False
    assert scoped_caller(plain, ["alpha-service@main"])("paid_event") == HITS
    assert older.searches() == [{"query": "paid_event"}]
    # So is a plain one-argument caller, and any caller without ids.
    seen: list[str] = []
    bare = scoped_caller(lambda term: seen.append(term) or HITS, ["alpha-service@main"])
    assert bare("x") == HITS and seen == ["x"]
    assert scoped_caller(caller, []) is caller


def test_a_refused_id_falls_back_to_the_unfiltered_call_once() -> None:
    client = _Client(refuse_filtered=True)
    caller = search_caller_for(_tools(client))
    assert caller is not None
    scoped = scoped_caller(caller, ["gone@main"])
    assert scoped("one") == HITS and scoped("two") == HITS
    # The first term is asked filtered, refused, asked again whole; the second goes unfiltered at once.
    assert client.searches() == [
        {"query": "one", "space_ids": ["gone@main"]},
        {"query": "one"},
        {"query": "two"},
    ]
    assert getattr(scoped, "refused", False) is True


def _members_root(root: Path) -> Path:
    (root / "alpha-service" / ".git").mkdir(parents=True)
    (root / "alpha-service" / "src").mkdir()
    (root / "alpha-service" / "src" / "a.js").write_text(
        "paid_event refund_event", encoding="utf-8"
    )
    return root


def _gate_event(
    tmp_path: Path, client: _Client, *, names: tuple[str, ...] = (), listing: bool = True
) -> dict[str, Any]:
    env = {"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path / "runs")}
    if names:
        file = tmp_path / "estate-names.txt"
        file.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
        env[ESTATE_NAMES_FILE_ENV] = str(file)
    settings = Settings.from_env(env)
    led = new_run(settings, "r1")
    led["requirement_ids"] = ["R1"]
    led[REQUIREMENTS_KEY] = [{"id": "R1", "statement": "s", "acceptance_criteria": ["R1.1 so"]}]
    led["workspace"] = str(_members_root(tmp_path / "trial"))
    story: dict[str, Any] = {
        "id": "S-1",
        "requirement_ids": ["R1"],
        "title": "t",
        "description": "d",
        "test_plan": ["one"],
        "measurable_done": "done",
        "writes_under": ["alpha-service/src/"],
        "emits": ["paid_event", "event:refund_event"],
    }
    design = Design(
        markdown="# d",
        stories=[UserStory(**story)],
        guidance=GUIDANCE,
        blast_radius=BlastRadius(summary="purely additive"),
    )
    tools = _tools(client)
    gate = build_design_gate(
        led,
        search_caller=search_caller_for(tools),
        repositories=repositories_caller_for(tools) if listing else None,
        settings=settings,
    )
    import asyncio

    asyncio.run(gate.invoke_async(design.model_dump_json(), led))
    return next(
        e
        for e in read_trace(led)
        if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    )


def test_the_gate_names_only_the_runs_spaces_on_every_lookup(tmp_path: Path) -> None:
    client = _Client()
    event = _gate_event(tmp_path, client, names=("alpha-service", "beta-reports", "gamma-ui"))
    searches = client.searches()
    assert len(searches) == 2
    assert all(
        s["space_ids"] == ["alpha-service@main", "beta-reports@main", "beta-reports@release"]
        for s in searches
    )
    # The listing is read once per gate, whatever the number of lookups.
    assert [name for name, _ in client.calls].count("list_repositories") == 1
    # The event carries the count, never the list; the name with no space is counted.
    assert event["space_ids"] == 3
    assert event["spaces_unmatched"] == 1
    assert event["space_filtered"] is True
    assert sorted(event["consumers"]) == ["beta-reports"]
    facts = flow_facts._consumers([event])
    assert facts is not None
    assert (facts["space_ids"], facts["spaces_unmatched"], facts["space_filtered"]) == (3, 1, True)


def test_no_corpus_keeps_the_unfiltered_call(tmp_path: Path) -> None:
    client = _Client()
    # A members root without a listing or an estate source: the corpus is unknown.
    event = _gate_event(tmp_path, client)
    assert all("space_ids" not in s for s in client.searches()) and client.searches()
    assert "list_repositories" not in [name for name, _ in client.calls]
    assert event["space_ids"] == 0 and event["space_filtered"] is False


def test_no_listing_keeps_the_unfiltered_call(tmp_path: Path) -> None:
    client = _Client()
    event = _gate_event(tmp_path, client, names=("alpha-service", "beta-reports"), listing=False)
    assert all("space_ids" not in s for s in client.searches()) and client.searches()
    assert event["space_filtered"] is False


def test_a_store_that_spells_the_designs_surface_differently_is_not_filtered(
    tmp_path: Path,
) -> None:
    # The corpus names one space of the store by coincidence, but not the design's own surface: the
    # corpus and the store do not demonstrably name the same things, so nothing is narrowed.
    client = _Client(store=["beta-reports@main", "zeta-foreign@main"])
    event = _gate_event(tmp_path, client, names=("alpha-service", "beta-reports"))
    assert all("space_ids" not in s for s in client.searches()) and client.searches()
    assert event["space_filtered"] is False and event["spaces_unmatched"] == 1


def test_a_refusal_is_recorded_as_unfiltered(tmp_path: Path) -> None:
    client = _Client(refuse_filtered=True)
    event = _gate_event(tmp_path, client, names=("alpha-service", "beta-reports"))
    assert event["space_filtered"] is False and event["space_ids"] == 3
    assert sorted(event["consumers"]) == ["beta-reports"]


def test_a_record_before_the_fields_reads_none() -> None:
    facts = flow_facts._consumers([{"node": "blast_radius", "phase": "consumers"}])
    assert facts is not None and facts["space_ids"] is None and facts["space_filtered"] is None
