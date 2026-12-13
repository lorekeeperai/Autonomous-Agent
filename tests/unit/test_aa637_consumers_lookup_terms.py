"""The consumers lookup searches the name, once, within a design ceiling.

`search_term` strips the kind (`kind:name`) and a parenthetical gloss; one client answers every
lookup, a term asked once however many identifiers share it; `AA_EMITS_LOOKUP_DESIGN_MAX` bounds the
design and names what it cut; an `emits` entry whose leaf name occurs in no existing file of the
surfaces its story writes is recorded as introduced and not looked up; the event carries `lookup_s`.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import (
    DEFAULT_EMITS_LOOKUP_DESIGN_MAX,
    EMITS_LOOKUP_DESIGN_MAX_ENV,
    Settings,
)
from autonomous_agent.contracts import BlastRadius, Design, IntegrationPoint, UserStory
from autonomous_agent.grounding.consumers import (
    CONSUMERS_PHASE,
    LOOKUP_WIDTH,
    consumers_by_name,
    introduced_identifiers,
    leaf_of,
    render_consumers_page,
    search_caller_for,
    search_term,
)
from autonomous_agent.ledger import RunLedger, new_run, read_trace
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from tests.unit.test_design_gate import GUIDANCE

REPO = Path(__file__).resolve().parents[2]
HIT = "beta-reports@main::handlers.onPaid#2\n"


@pytest.mark.parametrize(
    ("identifier", "term"),
    [
        ("event:payment.returned (emitted on the returns topic)", "payment.returned"),
        ("class:RefundState", "RefundState"),
        ("field:OrderView.refundState", "OrderView.refundState"),
        ("route:/api/v1/orders/refunds/{id}", "/api/v1/orders/refunds/{id}"),
        ("config:REFUNDS.EMAIL_FROM", "REFUNDS.EMAIL_FROM"),
        (
            "com.example.shared.OrderView (shared DTO of two services)",
            "com.example.shared.OrderView",
        ),
        ("POST /orders/{id}/refund", "POST /orders/{id}/refund"),
        ("POST /orders handler pattern -> POST /refunds", "POST /orders"),
        ("Mailer.send as used by the notifier", "Mailer.send"),
        ("orders, orderLines inserts", "orders"),
        (
            "billing.SecurityConfig.configure(HttpSecurity)",
            "billing.SecurityConfig.configure(HttpSecurity)",
        ),
        ("Registry::lookup", "Registry::lookup"),
        ("https://example.test/hook", "https://example.test/hook"),
        ("refund_requested", "refund_requested"),
        ("  ", ""),
    ],
)
def test_search_term_strips_the_kind_and_the_gloss(identifier: str, term: str) -> None:
    assert search_term(identifier) == term


def test_leaf_of_is_the_last_name_of_a_term() -> None:
    assert leaf_of("com.example.shared.OrderView") == "OrderView"
    assert leaf_of("/api/v1/orders/refunds/{id}") == "refunds"
    assert leaf_of("POST /orders/{id}/refund") == "refund"
    assert leaf_of("billing.SecurityConfig.configure(HttpSecurity)") == "configure"
    assert leaf_of("refund_requested") == "refund_requested"
    assert leaf_of("{id}") == ""


def test_the_search_uses_the_term_and_the_report_keeps_the_identifier() -> None:
    calls: list[str] = []

    def caller(term: str) -> str:
        calls.append(term)
        return HIT

    identifier = "event:payment.returned (emitted on the returns topic)"
    report = consumers_by_name([(identifier, "S-1")], caller, own_surfaces=set(), cap=5)
    assert calls == ["payment.returned"]
    assert report.consumers == {
        "beta-reports": {identifier: ["beta-reports@main::handlers.onPaid#2"]}
    }
    assert report.searched == {identifier: "payment.returned"}
    page = render_consumers_page(report, [(identifier, "S-1")])
    assert "searched as `payment.returned`" in page


def test_identifiers_sharing_a_term_make_one_call() -> None:
    calls: list[str] = []

    def caller(term: str) -> str:
        calls.append(term)
        return HIT

    identifiers = [("class:RefundState", "S-1"), ("RefundState (the enum)", "S-2")]
    report = consumers_by_name(identifiers, caller, own_surfaces=set(), cap=5)
    assert calls == ["RefundState"]
    assert report.looked_up == 2 and report.calls == 1
    assert sorted(report.consumers["beta-reports"]) == sorted(i for i, _ in identifiers)


class _Client:
    """A stand-in MCP client: counts its starts (store loads) and its calls, from any thread."""

    def __init__(self) -> None:
        self.starts = 0
        self.calls: list[str] = []
        self.threads: set[int] = set()
        self._lock = threading.Lock()

    def start(self) -> None:
        self.starts += 1

    def call_tool_sync(self, _use_id: str, _name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.calls.append(arguments["query"])
            self.threads.add(threading.get_ident())
        return {"status": "success", "content": [{"text": HIT}]}


class _Tool:
    tool_name = "search_code"

    def __init__(self, client: _Client) -> None:
        self.mcp_client = client


def test_forty_lookups_go_through_one_client_and_never_start_another() -> None:
    client = _Client()
    client.start()
    caller = search_caller_for([_Tool(client)])
    assert caller is not None
    identifiers = [(f"event:name_{i}", f"S-{i % 4}") for i in range(40)]
    report = consumers_by_name(
        identifiers, caller, own_surfaces=set(), cap=24, design_cap=48, width=LOOKUP_WIDTH
    )
    assert client.starts == 1, "one loaded client for the whole gate"
    assert sorted(client.calls) == sorted(f"name_{i}" for i in range(40))
    assert report.looked_up == 40 and report.calls == 40
    assert LOOKUP_WIDTH > 1 and len(client.threads) <= LOOKUP_WIDTH
    # The batch is assembled in identifier order whatever order the calls returned in.
    assert list(report.consumers["beta-reports"]) == [i for i, _ in identifiers]


def test_a_failing_term_in_a_batch_is_that_identifiers_error() -> None:
    def caller(term: str) -> str:
        if term == "b":
            raise RuntimeError("boom")
        return HIT

    report = consumers_by_name(
        [("a", "S-1"), ("b", "S-1"), ("c", "S-1")], caller, own_surfaces=set(), cap=5, width=3
    )
    assert report.errors == {"b": "RuntimeError: boom"}
    assert sorted(report.consumers["beta-reports"]) == ["a", "c"]


def test_the_design_ceiling_truncates_round_robin_and_names_what_it_cut() -> None:
    calls: list[str] = []

    def caller(term: str) -> str:
        calls.append(term)
        return ""

    identifiers = [("a1", "S-1"), ("a2", "S-1"), ("a3", "S-1"), ("b1", "S-2"), ("b2", "S-2")]
    report = consumers_by_name(identifiers, caller, own_surfaces=set(), cap=2, design_cap=3)
    # Per story first, then the ceiling over the rest, one identifier per story in turn.
    assert calls == ["a1", "a2", "b1"]
    assert report.truncated == ["a3"] and report.truncated_design == ["b2"]
    assert report.looked_up == 3
    page = render_consumers_page(report, identifiers)
    assert "| b2 | S-2 | not looked up (design ceiling reached) |" in page
    assert "| a3 | S-1 | not looked up (cap reached) |" in page
    assert "1 not looked up (design ceiling)" in page
    # No ceiling given: the per-story cap alone.
    assert consumers_by_name(identifiers, caller, own_surfaces=set(), cap=2).truncated_design == []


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


def _mono(root: Path) -> Path:
    """A workspace that is one repository: `alpha-service` declares `OrderView` and `paid_event`."""
    (root / ".git").mkdir(parents=True)
    src = root / "alpha-service" / "src"
    src.mkdir(parents=True)
    (src / "OrderView.java").write_text("class OrderView { String paid_event; }", encoding="utf-8")
    (root / "alpha-service" / "node_modules" / "dep").mkdir(parents=True)
    (root / "alpha-service" / "node_modules" / "dep" / "x.js").write_text(
        "RefundState", encoding="utf-8"
    )
    (root / "beta-reports").mkdir()
    return root


def test_an_identifier_no_file_of_the_storys_surfaces_holds_is_introduced(tmp_path: Path) -> None:
    root = _mono(tmp_path / "wt")
    design = _design(
        _story(
            "S-1",
            emits=[
                "class:RefundState",
                "field:OrderView.refundState",
                "class:OrderView",
                "paid_event",
            ],
        )
    )
    # `RefundState` and `refundState` occur in no existing file of alpha-service (dependency trees
    # are not read); `OrderView` and `paid_event` do.
    assert introduced_identifiers(design, str(root)) == [
        "class:RefundState",
        "field:OrderView.refundState",
    ]


def test_introduced_is_never_guessed(tmp_path: Path) -> None:
    root = _mono(tmp_path / "wt")
    emits = ["class:RefundState"]
    # No workspace, an unreadable one, a story that declares no write path: nothing is skipped.
    assert introduced_identifiers(_design(_story("S-1", emits=emits)), None) == []
    assert introduced_identifiers(_design(_story("S-1", emits=emits)), str(tmp_path / "no")) == []
    assert (
        introduced_identifiers(_design(_story("S-1", emits=emits, writes_under=[])), str(root))
        == []
    )
    # A `push` integration point's `api` names an existing surface: always looked up.
    point = IntegrationPoint(
        service="beta-reports",
        api="class:RefundState",
        direction="push",
        evidence="beta-reports@main::handlers.onPaid",
    )
    named = _design(_story("S-1", emits=emits, integration_points=[point]))
    assert introduced_identifiers(named, str(root)) == []
    # A members root whose repository is not cloned yet cannot be read: not skipped.
    members = tmp_path / "trial"
    (members / "alpha-service" / ".git").mkdir(parents=True)
    away = _design(_story("S-1", emits=emits, writes_under=["gamma-ui/src/x.js"]))
    assert introduced_identifiers(away, str(members)) == []
    # A new module of a single repository holds no file at all: its names are introduced.
    new_module = _design(_story("S-1", emits=emits, writes_under=["delta-new/src/"]))
    assert introduced_identifiers(new_module, str(root)) == ["class:RefundState"]


def test_introduced_identifiers_are_not_looked_up_and_are_named() -> None:
    calls: list[str] = []

    def caller(term: str) -> str:
        calls.append(term)
        return HIT

    identifiers = [("class:RefundState", "S-1"), ("paid_event", "S-1")]
    report = consumers_by_name(
        identifiers, caller, own_surfaces=set(), cap=5, introduced=["class:RefundState"]
    )
    assert calls == ["paid_event"] and report.introduced == ["class:RefundState"]
    assert report.looked_up == 1
    page = render_consumers_page(report, identifiers)
    assert "| class:RefundState | S-1 | not looked up (introduced by this design) |" in page


def _ledger(tmp_path: Path) -> RunLedger:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, "r1")
    led["requirement_ids"] = ["R1"]
    led[REQUIREMENTS_KEY] = [{"id": "R1", "statement": "s", "acceptance_criteria": ["R1.1 so"]}]
    return led


async def test_the_gate_records_terms_ceiling_introduced_and_lookup_s(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    led["workspace"] = str(_mono(tmp_path / "wt"))
    calls: list[str] = []

    def caller(term: str) -> str:
        calls.append(term)
        return HIT

    design = _design(
        _story("S-1", emits=["class:RefundState", "event:paid_event", "class:OrderView"]),
        _story("S-2", emits=["topic:OrderView"], writes_under=["alpha-service/src/"]),
    )
    gate = build_design_gate(
        led, search_caller=caller, emits_lookup_max=10, emits_lookup_design_max=2
    )
    await gate.invoke_async(design.model_dump_json(), led)
    event = next(
        e
        for e in read_trace(led)
        if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    )
    assert event["identifiers"] == 4
    assert event["introduced"] == ["class:RefundState"]
    # Round-robin under the ceiling of 2: S-1's first remaining identifier, then S-2's.
    assert sorted(calls) == ["OrderView", "paid_event"]
    assert event["truncated_design"] == ["class:OrderView"]
    assert event["looked_up"] == 2 and event["calls"] == 2
    assert event["design_cap"] == 2
    assert isinstance(event["lookup_s"], float) and event["lookup_s"] >= 0
    page = (Path(led["run_dir"]) / "shared" / event["page"]).read_text(encoding="utf-8")
    assert "not looked up (design ceiling reached)" in page
    assert "not looked up (introduced by this design)" in page


def test_the_design_ceiling_is_a_setting() -> None:
    base = {"LOREKEEPER_PYTHON": "/x"}
    assert EMITS_LOOKUP_DESIGN_MAX_ENV == "AA_EMITS_LOOKUP_DESIGN_MAX"
    assert DEFAULT_EMITS_LOOKUP_DESIGN_MAX == 48
    assert Settings.from_env(base).emits_lookup_design_max == 48
    assert (
        Settings.from_env({**base, EMITS_LOOKUP_DESIGN_MAX_ENV: "7"}).emits_lookup_design_max == 7
    )
    with pytest.raises(ValueError, match="AA_EMITS_LOOKUP_DESIGN_MAX"):
        Settings.from_env({**base, EMITS_LOOKUP_DESIGN_MAX_ENV: "0"})


def test_the_design_ceiling_is_documented() -> None:
    example = (REPO / "autonomous_agent.example.toml").read_text(encoding="utf-8")
    assert f"emits_lookup_design_max = {DEFAULT_EMITS_LOOKUP_DESIGN_MAX}" in example
    assert EMITS_LOOKUP_DESIGN_MAX_ENV in example
    assert f"`{EMITS_LOOKUP_DESIGN_MAX_ENV}`" in (REPO / "README.md").read_text(encoding="utf-8")
    # The guide's sentences are pinned by `test_exit_criteria_scope_resolution.py`, one of its readers.


def test_flow_facts_carries_the_new_fields() -> None:
    from autonomous_agent.harness.flow_facts import _consumers

    event = {
        "node": "blast_radius",
        "phase": CONSUMERS_PHASE,
        "identifiers": 5,
        "looked_up": 2,
        "calls": 2,
        "truncated": [],
        "truncated_design": ["x"],
        "introduced": ["y", "z"],
        "design_cap": 48,
        "lookup_s": 12.5,
    }
    block = _consumers([event])
    assert block is not None
    assert block["lookup_s"] == 12.5 and block["calls"] == 2
    assert block["truncated_design"] == ["x"] and block["introduced"] == ["y", "z"]
    # A run recorded without the fields reads `None`, never a guess.
    old = _consumers([{"node": "blast_radius", "phase": CONSUMERS_PHASE, "looked_up": 3}])
    assert old is not None and old["lookup_s"] is None and old["introduced"] is None
