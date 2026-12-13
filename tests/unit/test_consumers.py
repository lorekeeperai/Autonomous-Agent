"""Emits and consumers by name.

The graph has no edge for events, tables, files or configuration — the *names* do. A story may say what
it emits (`UserStory.emits`); the design gate collects the emitted identifiers (plus every `push`
integration point's `api`), looks each up with `search_code` through the Architect's own MCP client
(`search_caller_for`, the `blast_radius_of` pattern), keeps the hits whose surface lies outside the
stories' own, writes `shared/design/consumers.md` and records `blast_radius`/`consumers` with the
finding `reach_consumer_unaddressed`. Bounded by `AA_EMITS_LOOKUP_MAX`; without a caller the event says
`skipped`. Measured and recorded — never a refusal, never an order to touch the consumer.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.config import (
    DEFAULT_EMITS_LOOKUP_MAX,
    EMITS_LOOKUP_MAX_ENV,
    Settings,
)
from autonomous_agent.contracts import (
    EMITS_MAX_CHARS,
    EMITS_MAX_ITEMS,
    BlastRadius,
    Design,
    IntegrationPoint,
    UserStory,
)
from autonomous_agent.grounding.consumers import (
    CONSUMERS_PHASE,
    REACH_CONSUMER_UNADDRESSED,
    consumers_by_name,
    emits_findings,
    emitted_identifiers,
    render_consumers_page,
    search_caller_for,
)
from autonomous_agent.ledger import RunLedger, new_run, read_trace
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.scope import SCOPE_KEY
from autonomous_agent.nodes.shared_pages import SHARED_PATHS
from autonomous_agent.roles.factory import load_prompt
from tests.unit.test_design_gate import GUIDANCE

HEADING = "## Blast radius — a mandatory step"


def _story(sid: str, **overrides: Any) -> UserStory:
    base: dict[str, Any] = {
        "id": sid,
        "requirement_ids": ["R1"],
        "title": "t",
        "description": "d",
        "test_plan": ["one"],
        "measurable_done": "done",
        "writes_under": ["alpha-service/src/"],
    }
    return UserStory(**{**base, **overrides})


def _design(*stories: UserStory) -> Design:
    return Design(
        markdown="# d",
        stories=list(stories),
        guidance=GUIDANCE,
        blast_radius=BlastRadius(summary="purely additive"),
    )


def _ledger(tmp_path: Path) -> RunLedger:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, "r1")
    led["requirement_ids"] = ["R1"]
    led[REQUIREMENTS_KEY] = [{"id": "R1", "statement": "s", "acceptance_criteria": ["R1.1 so"]}]
    return led


#: What a `search_code` answer looks like to the gate: text with component ids in it, inside and
#: outside the stories' surfaces. The parser reads ids, not the server's JSON shape.
RESULTS: dict[str, str] = {
    "transfer_out": json.dumps(
        {
            "results": [
                {"id": "alpha-service@main::lib.events.publish#1", "type": "function"},
                {
                    "id": "reporting-events-processor@main::handlers.onTransferOut#2",
                    "type": "function",
                },
                {"id": "ops-console@main::screens.History", "type": "class"},
            ]
        }
    ),
    "POST /transfers/{id}/return": "# hits\n- alpha-service@main::routes.returns#1\n",
    "ReturnLapsed": "no results",
}


def _caller(calls: list[str]) -> Any:
    def caller(identifier: str) -> str:
        calls.append(identifier)
        return RESULTS.get(identifier, "")

    return caller


def test_emits_is_optional_and_bounded_by_findings() -> None:
    plain = _story("S-1")
    assert plain.emits == []
    data = plain.model_dump(mode="json")
    del data["emits"]
    assert UserStory.model_validate(data).emits == []
    assert UserStory.model_validate({**data, "emits": None}).emits == []
    many = _story(
        "S-1",
        emits=[f"event_{n}" for n in range(EMITS_MAX_ITEMS + 2)] + ["x" * (EMITS_MAX_CHARS + 1)],
    )
    assert len(many.emits) == EMITS_MAX_ITEMS + 3, "loads whole; the bound is a finding"
    findings = emits_findings(_design(many))
    assert len(findings) == 2
    assert all(f.startswith("emits_oversize") for f in findings)
    assert emits_findings(_design(plain)) == []


def test_emitted_identifiers_are_emits_plus_push_apis_deduplicated() -> None:
    s1 = _story(
        "S-1",
        emits=["transfer_out", "ReturnLapsed", "transfer_out"],
        integration_points=[
            IntegrationPoint(
                service="bus",
                api="POST /transfers/{id}/return",
                direction="push",
                evidence="bus@main::a#1",
            ),
            IntegrationPoint(
                service="ledger", api="GET /x", direction="pull", evidence="ledger@main::b#1"
            ),
        ],
    )
    s2 = _story("S-2", emits=["ReturnLapsed"])
    assert emitted_identifiers(_design(s1, s2)) == [
        ("transfer_out", "S-1"),
        ("ReturnLapsed", "S-1"),
        ("POST /transfers/{id}/return", "S-1"),
    ]


def test_consumers_by_name_keeps_outside_hits_drops_inside_and_honours_the_cap() -> None:
    calls: list[str] = []
    identifiers = [
        ("transfer_out", "S-1"),
        ("POST /transfers/{id}/return", "S-1"),
        # The cap is per story, so the third identifier is the same story's.
        ("ReturnLapsed", "S-1"),
    ]
    report = consumers_by_name(identifiers, _caller(calls), own_surfaces={"alpha-service"}, cap=2)
    assert calls == ["transfer_out", "POST /transfers/{id}/return"], "the cap stops the lookup"
    assert report.truncated == ["ReturnLapsed"]
    assert report.looked_up == 2
    # Inside hits dropped, outside hits kept, grouped by surface with the identifier that reached them.
    assert report.consumers == {
        "ops-console": {"transfer_out": ["ops-console@main::screens.History"]},
        "reporting-events-processor": {
            "transfer_out": ["reporting-events-processor@main::handlers.onTransferOut#2"]
        },
    }
    assert report.inside_hits == 2
    page = render_consumers_page(report, identifiers)
    assert page.startswith("# Consumers by name")
    assert "| transfer_out | S-1 | reporting-events-processor, ops-console |" in page or (
        "| transfer_out | S-1 | ops-console, reporting-events-processor |" in page
    )
    assert "ReturnLapsed" in page and "not looked up" in page

    # A caller that raises is one identifier's error, not the run's.
    def boom(identifier: str) -> str:
        raise RuntimeError("down")

    errored = consumers_by_name(identifiers[:1], boom, own_surfaces=set(), cap=5)
    assert errored.errors == {"transfer_out": "RuntimeError: down"} and errored.consumers == {}


def test_search_caller_for_borrows_the_advertised_tool_client() -> None:
    calls: list[dict[str, Any]] = []

    class _Client:
        def call_tool_sync(
            self, tool_use_id: str, name: str, arguments: Any = None, **kw: Any
        ) -> Any:
            calls.append({"name": name, "arguments": dict(arguments or {})})
            return {
                "status": "success",
                "content": [{"text": "a@m::x#1\n"}, {"text": "b@m::y#2\n"}],
            }

    tool = SimpleNamespace(tool_name="search_code", mcp_client=_Client())
    other = SimpleNamespace(tool_name="get_component", mcp_client=_Client())
    caller = search_caller_for([other, tool])
    assert caller is not None
    assert caller("transfer_out") == "a@m::x#1\nb@m::y#2\n"
    assert calls[0]["name"] == "search_code" and calls[0]["arguments"]["query"] == "transfer_out"
    assert search_caller_for([other]) is None
    assert (
        search_caller_for([SimpleNamespace(tool_name="search_code")]) is None
    ), "no client, no caller"

    class _Erroring(_Client):
        def call_tool_sync(self, *a: Any, **kw: Any) -> Any:
            return {"status": "error", "content": [{"text": "boom"}]}

    erroring = search_caller_for([SimpleNamespace(tool_name="search_code", mcp_client=_Erroring())])
    assert erroring is not None and erroring("x").startswith("error:")


async def test_the_gate_writes_the_page_and_the_event_and_names_unaddressed_consumers(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path)
    led[SCOPE_KEY] = {
        "terms": [
            {
                "requirement": "R1",
                "term": "a message",
                "kind": "channel",
                "resolution": "in_scope",
                "evidence": ["reporting-events-processor@main"],
                "reason": "r",
            }
        ],
        "counts": {},
        "findings": [],
    }
    calls: list[str] = []
    design = _design(
        _story(
            "S-1",
            emits=["transfer_out"],
            integration_points=[
                IntegrationPoint(
                    service="bus",
                    api="POST /transfers/{id}/return",
                    direction="push",
                    evidence="bus@main::a#1",
                )
            ],
        ),
        _story("S-2", emits=["ReturnLapsed"]),
    )
    gate = build_design_gate(led, search_caller=_caller(calls), emits_lookup_max=10)
    await gate.invoke_async(design.model_dump_json(), led)
    events = [
        e
        for e in read_trace(led)
        if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    ]
    assert len(events) == 1
    event = events[0]
    assert event["identifiers"] == 3 and event["looked_up"] == 3 and event["truncated"] == []
    assert sorted(event["consumers"]) == ["ops-console", "reporting-events-processor"]
    # reporting-events-processor is named by an in-scope term; ops-console by nobody.
    unaddressed = [f for f in event["findings"] if f["kind"] == REACH_CONSUMER_UNADDRESSED]
    assert len(unaddressed) == 1 and "ops-console" in unaddressed[0]["text"]
    assert "transfer_out" in unaddressed[0]["text"]
    page = (Path(led["run_dir"]) / "shared" / SHARED_PATHS.design_consumers).read_text(
        encoding="utf-8"
    )
    assert page.startswith("# Consumers by name") and "ops-console" in page
    # The exit event carries the finding kinds beside the blast-radius findings.
    exit_event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e.get("phase") == "exit"
    )
    assert REACH_CONSUMER_UNADDRESSED in exit_event["consumers_findings"]


async def test_without_a_caller_the_event_says_skipped(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    design = _design(_story("S-1", emits=["transfer_out"]))
    await build_design_gate(led).invoke_async(design.model_dump_json(), led)
    events = [
        e
        for e in read_trace(led)
        if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    ]
    assert (
        len(events) == 1
        and events[0]["skipped"] == "no search_code caller"
        and events[0]["identifiers"] == 1
    )
    assert not (Path(led["run_dir"]) / "shared" / SHARED_PATHS.design_consumers).exists()
    # A design that emits nothing records the count and looks nothing up — no caller needed.
    quiet = _ledger(tmp_path / "quiet")
    await build_design_gate(quiet, search_caller=_caller([])).invoke_async(
        _design(_story("S-1")).model_dump_json(), quiet
    )
    event = next(
        e
        for e in read_trace(quiet)
        if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    )
    assert event["identifiers"] == 0 and event["looked_up"] == 0


def test_the_setting_is_plumbed_and_the_architect_prompt_asks_for_emits() -> None:
    base = {"LOREKEEPER_PYTHON": "/x"}
    assert EMITS_LOOKUP_MAX_ENV == "AA_EMITS_LOOKUP_MAX" and DEFAULT_EMITS_LOOKUP_MAX == 24
    assert Settings.from_env(base).emits_lookup_max == 24
    assert Settings.from_env({**base, EMITS_LOOKUP_MAX_ENV: "5"}).emits_lookup_max == 5
    try:
        Settings.from_env({**base, EMITS_LOOKUP_MAX_ENV: "0"})
    except ValueError as exc:
        assert "AA_EMITS_LOOKUP_MAX" in str(exc)
    else:  # pragma: no cover - the assertion is the point
        raise AssertionError("0 must be refused, not clamped")
    text = load_prompt("architect_design")
    start = text.index(HEADING)
    after = text[start + len(HEADING) :]
    following = re.search(r"^## ", after, flags=re.MULTILINE)
    section = HEADING + (after if following is None else after[: following.start()])
    collapsed = " ".join(section.split())
    assert (
        "`emits`" in collapsed
        and "name what the change produces for other code to consume" in collapsed
    )
    assert len(section.strip().splitlines()) <= 25
    example = (Path(__file__).resolve().parents[2] / "autonomous_agent.example.toml").read_text(
        encoding="utf-8"
    )
    assert (
        f"emits_lookup_max = {DEFAULT_EMITS_LOOKUP_MAX}" in example
        and EMITS_LOOKUP_MAX_ENV in example
    )
