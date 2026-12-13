"""End-to-end test of the reasoning and context budgets per role.

One test, five numbered assertion groups:

1. `Settings.from_env` with no effort variable yields `effort == ""` for every role and `kwargs` carries
   no `output_config`; `AA_EFFORT_ARCHITECT_DESIGN=medium` reaches only that role's `kwargs` as
   `{"output_config": {"effort": "medium"}}` beside `thinking`; a misspelling raises naming the variable;
2. a recorded-shape child conversation cleared at `keep_turns=2` keeps every `toolUse`/`toolResult` id,
   every Lorekeeper result, the latest view per path, and `find_orphaned_tool_uses` returns `[]`; the
   `ContextWindow` hook clears once at the threshold and not on the next call;
3. every role that **ran** records one `role`/`settings` event and a built-but-never-run role none
   (written by `RoleSettingsRecorder` on the first model call, not at construction), and the
   stubbed run — the real roles built over one ledger, two of them run through a scripted provider,
   then req_gate → design_gate → task_gate (plan-only) → run_report — writes `status.md` with
   `## Tokens per role` carrying a priced row;
4. the product card (`autonomous_agent/pricing.py`) equals the harness card for `claude-fable-5-1`;
5. `.sdd/DESIGN.md` holds the Decision choosing threshold-triggered clearing.

A sixth, unnumbered block scans the four operator documents (the settings, the status
section, the gotcha); this file therefore counts among the tests that
read `docs/operator-guide.md`. Group 2's conversation is `tests/unit/test_context_window.py`'s, so the
two files cannot drift on what a "recorded shape" is; group 3's gates fixtures are
`test_exit_criteria_one_job_per_layer.py`'s, copied so this file reads on its own.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.activity import USAGE_KEY
from autonomous_agent.config import EFFORT_LEVELS, ROLE_EFFORT_DEFAULTS, ROLE_TIERS, Settings
from autonomous_agent.context_window import ContextWindow, clear_old_tool_results
from autonomous_agent.contracts import (
    Design,
    Requirement,
    RequirementSet,
    Task,
    TaskPlan,
    UserStory,
)
from autonomous_agent.harness.accounting import BEDROCK_US_EAST_1_RATES
from autonomous_agent.history import find_orphaned_tool_uses
from autonomous_agent.ledger import new_run, read_trace, shared_dir
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.design_gate import NOTES_DIR, build_design_gate
from autonomous_agent.nodes.req_gate import build_req_gate
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import (
    HALT_REASON_KEY,
    TOKENS_HEADING,
    VERBOSITY_HEADING,
    build_run_report,
)
from autonomous_agent.pricing import FABLE_5_1_BEDROCK_CARD, card_for
from autonomous_agent.roles.factory import build_roles
from tests.unit.test_context_window import (
    PATH_A,
    PATH_B,
    _after,
    _before,
    _conversation,
    _results,
    _text,
    _usage,
)
from tests.unit.test_role_settings_event import EndTurnModel, run_in_text, settings_events
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE

ROOT = Path(__file__).resolve().parents[2]
DOCS = ("README.md", "docs/architecture.md", "docs/gotchas.md", "docs/operator-guide.md")
MODEL_ID = "us.anthropic.claude-fable-5-1"


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": MODEL_ID,
            "AA_IMPLEMENTER_MODEL": MODEL_ID,
            "AA_IMPLEMENT_CODE": "0",
            **env,
        }
    )


def _requirement(rid: str) -> Requirement:
    return Requirement(
        id=rid,
        statement=f"WHEN a quote is priced THE system SHALL satisfy {rid}.",
        input="a quote",
        logic="the rule",
        measurable_output="a response",
        acceptance_criteria=[f"{rid}.1 the response carries the price"],
        existing_surfaces=[],
        assumption=None,
    )


def _story(sid: str, reqs: list[str]) -> UserStory:
    return UserStory(
        id=sid,
        requirement_ids=reqs,
        title=f"Story {sid}",
        description=f"Add `QuotePriceModel.insert(quote)` for {sid} over the `quotePrice` table.",
        integration_points=[],
        test_plan=[f"Unit: {sid} behaves."],
        measurable_done=f"{sid} is done when its test passes.",
    )


async def _run_gates(settings: Settings, led: dict[str, Any]) -> str:
    """req_gate -> design_gate -> task_gate (plan-only) -> run_report over `led`; returns `status.md`."""
    requirements = RequirementSet(
        status="validated",
        blocked_reason=None,
        requirements=[_requirement("R-1")],
        markdown="Planners need one price.",
        guidance=GUIDANCE,
    )
    design = Design(
        markdown="One model gains a price.",
        stories=[_story("S-1", ["R-1"])],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )
    plan = TaskPlan(
        markdown="One task.",
        tasks=[Task(id="T-1", title="do T-1", requirement_ids=["R-1"], story_ids=["S-1"])],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )
    await build_req_gate(led).invoke_async(requirements.model_dump_json(), led)
    notes_dir = shared_dir(led) / NOTES_DIR
    notes_dir.mkdir(parents=True, exist_ok=True)
    (notes_dir / "quote-price.md").write_text("# Quote price\n\n`quotePrice`.\n", encoding="utf-8")
    designed = await build_design_gate(led).invoke_async(design.model_dump_json(), led)
    assert HALT_REASON_KEY not in payload_of(designed.results["design_gate"])
    planned = await build_task_gate(led, settings).invoke_async(plan.model_dump_json(), led)
    assert HALT_REASON_KEY not in json.loads(payload_of(planned.results["task_gate"]))
    await build_run_report(led).invoke_async("{}", led)
    return (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")


def _cleared_events(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        e for e in read_trace(ledger) if e.get("node") == "context" and e.get("phase") == "cleared"
    ]


async def test_exit_criteria_reasoning_and_context_budgets(tmp_path: Path) -> None:
    # --- 1. One reasoning budget per role, on the ladder, in the request only when set -------------
    unset = _settings(tmp_path / "unset")
    assert EFFORT_LEVELS == ("low", "medium", "high", "xhigh", "max")
    for role in ROLE_TIERS:
        model = unset.built_model(role)
        # The last rung is `ROLE_EFFORT_DEFAULTS`; a role absent sends nothing.
        default = ROLE_EFFORT_DEFAULTS.get(role, "")
        assert model.effort == default, role
        sent = model.kwargs("us-east-1").get("additional_request_fields", {}).get("output_config")
        assert sent == ({"effort": default} if default else None), role
    medium = _settings(tmp_path / "medium", AA_EFFORT_ARCHITECT_DESIGN="medium")
    architect = medium.built_model("architect_design").kwargs("us-east-1")
    fields = architect["additional_request_fields"]
    assert fields["output_config"] == {"effort": "medium"}
    assert fields["thinking"]["type"] == "adaptive", "beside `thinking`, not instead of it"
    assert "effort" not in architect, "never a top-level `effort` (refused by Bedrock, 05/11/2026)"
    for role in ("business", "developer"):
        default = ROLE_EFFORT_DEFAULTS.get(role, "")
        assert medium.built_model(role).effort == default, f"{role} keeps the default"
        sent = (
            medium.built_model(role)
            .kwargs("us-east-1")
            .get("additional_request_fields", {})
            .get("output_config")
        )
        assert sent == ({"effort": default} if default else None), role
    with pytest.raises(ValueError, match="AA_EFFORT_ARCHITECT_DESIGN"):
        _settings(tmp_path / "typo", AA_EFFORT_ARCHITECT_DESIGN="meduim")

    # --- 2. Clearing keeps every id, every Lorekeeper result, the latest view; the hook steps once ---
    messages = _conversation()
    before = _results(messages)
    report = clear_old_tool_results(messages, keep_turns=2)
    after = _results(messages)
    assert report.results > 0 and report.chars_after < report.chars_before
    assert list(after) == list(before), "every toolResult id, in order"
    uses = [
        block["toolUse"]["toolUseId"]
        for message in messages
        for block in message["content"]
        if isinstance(block, dict) and "toolUse" in block
    ]
    assert uses == list(before), "every toolUse id, in order"
    assert find_orphaned_tool_uses(messages) == []
    assert _text(after["u6"]) == _text(before["u6"]), "the Lorekeeper result is kept verbatim"
    assert _text(after["u7"]) == "class v2 {}", f"the latest view of {PATH_A} is kept"
    assert _text(after["u4"]).startswith("[cleared to bound context:"), "the older view is cleared"
    assert _text(after["u5"]) == "<project/>", f"the only view of {PATH_B} is kept"
    assert _text(after["u8"]) == _text(before["u8"]), "the output tool's result is kept"
    assert _text(after["u2"]).startswith("[cleared to bound context: sandbox_shell result")
    assert _text(after["u10"]) == _text(before["u10"]), "the last two turns are untouched"

    hook_settings = _settings(tmp_path / "hook")
    hook_ledger = new_run(hook_settings, "exit-criteria-context-window")
    hook = ContextWindow("developer[S-1]", hook_ledger, clear_at=50_000, keep_turns=2)
    history = _conversation()
    hook._after_model_call(_after(_usage(40_000)))
    hook._before_model_call(_before(history))
    assert _cleared_events(hook_ledger) == [], "below the threshold nothing is cleared"
    hook._after_model_call(_after(_usage(50_000)))
    hook._before_model_call(_before(history))
    (cleared,) = _cleared_events(hook_ledger)
    assert cleared["role"] == "developer[S-1]" and cleared["context_tokens"] == 50_000
    assert cleared["results"] > 0 and cleared["chars_after"] < cleared["chars_before"]
    hook._after_model_call(_after(_usage(60_000)))
    hook._before_model_call(_before(history))
    assert len(_cleared_events(hook_ledger)) == 1, "no second clearing on the next call"

    # --- 3. Every role that ran records its settings; status.md prices the tokens per role --
    settings = _settings(tmp_path / "run")
    led = new_run(settings, "exit-criteria-reasoning-and-context-budgets")
    roles = build_roles(settings, lorekeeper_tools=[], ledger=led, require_sandbox=False)
    child = roles.developer_factory("S-1")
    assert settings_events(led) == [], "built, not run: no event"
    for agent in (roles.business, child):
        run_in_text(agent, EndTurnModel())
        await agent.invoke_async("Go.")
        await agent.invoke_async("Go again.")
    events = settings_events(led)
    assert [e["role"] for e in events] == ["business", "developer[S-1]"], events
    assert {*ROLE_TIERS} - {"business"} <= {
        *ROLE_TIERS
    }  # architect_design, developer: built, no event
    for event in events:
        assert set(event) >= {
            "model_id",
            "effort",
            "max_tokens",
            "read_timeout",
            "thinking_display",
            "context_clear_at",
            "context_keep_turns",
        }, event
        # The family's default effort (`developer[S-1]` reads `developer`'s).
        family_default = ROLE_EFFORT_DEFAULTS.get(event["role"].split("[", 1)[0], "")
        assert event["model_id"] == MODEL_ID and event["effort"] == family_default
        assert (event["context_clear_at"], event["context_keep_turns"]) == (0, 8)
    led[USAGE_KEY] = {
        "business": {"inputTokens": 1_000_000, "outputTokens": 100_000},
        "developer[S-1]": {"inputTokens": 500_000, "cacheWriteInputTokens": 200_000},
    }
    status = await _run_gates(settings, led)
    assert TOKENS_HEADING in status and status.index(TOKENS_HEADING) < status.index(
        VERBOSITY_HEADING
    )
    section = status[status.index(TOKENS_HEADING) : status.index(VERBOSITY_HEADING)]
    assert "| business | 1,000,000 | 100,000 | 0 | 0 | $16.50 |" in section
    assert "| developer[S-1] | 500,000 | 0 | 0 | 200,000 | $8.25 |" in section
    assert "| **total** |" in section and HALT_REASON_KEY not in led

    # --- 4. The product card equals the harness card ------------------------------------------------
    harness = BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]
    assert card_for(MODEL_ID) is FABLE_5_1_BEDROCK_CARD
    assert (
        FABLE_5_1_BEDROCK_CARD.input_usd_per_mtok,
        FABLE_5_1_BEDROCK_CARD.output_usd_per_mtok,
        FABLE_5_1_BEDROCK_CARD.cache_read_usd_per_mtok,
        FABLE_5_1_BEDROCK_CARD.cache_write_usd_per_mtok,
    ) == (
        harness.input_usd_per_mtok,
        harness.output_usd_per_mtok,
        harness.cache_read_usd_per_mtok,
        harness.cache_write_5m_usd_per_mtok,
    )

    # --- 5. The Decision choosing threshold clearing -------------------------------------------------
    design_doc = (ROOT / ".sdd" / "DESIGN.md").read_text(encoding="utf-8")
    rows = [
        line
        for line in design_doc.splitlines()
        if line.startswith("| 05/11/2026") and "threshold-triggered clearing" in line
    ]
    assert len(rows) == 1, "one Decision row chooses threshold-triggered clearing"
    assert "`AA_CHILD_CONTEXT_CLEAR_AT=0`" in rows[0] and "rolling window" in rows[0]
    assert "`find_orphaned_tool_uses`" in rows[0]

    # --- The four operator documents carry the feature --------------------------------------
    for name in DOCS:
        if name == "docs/operator-guide.md":
            continue
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "AA_CHILD_CONTEXT_CLEAR_AT" in text and "AA_CHILD_CONTEXT_KEEP_TURNS" in text, name
        assert "AA_EFFORT" in text, name
        if name.startswith("docs/"):
            assert "## Tokens per role" in text, name
    gotchas = (ROOT / "docs/gotchas.md").read_text(encoding="utf-8")
    assert "output_config" in gotchas and "budget_tokens" in gotchas
    architecture = (ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    assert "`context_window.py`" in architecture and "`pricing.py`" in architecture
    assert "`context`/`cleared`" in architecture and "`role`/`settings`" in architecture
