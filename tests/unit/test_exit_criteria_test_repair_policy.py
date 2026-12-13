"""Test-repair policy across arms, end to end.

Every arm logs the number of failing tests during preflight, repairs one only when it directly
relates to the files its job changes, and says so in the log.

Groups (1)–(6) re-run the unit tests that pin each criterion, in one place and one order, so a regression
in any of them fails here too; group (7) reads the documents.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.ledger import new_run
from autonomous_agent.nodes.test_preflight import (
    TEST_PREFLIGHT_LABEL,
    PreflightReport,
    TestPreflight,
)
from autonomous_agent.roles.factory import SANDBOX_TOOLS, build_roles
from tests.harness import test_test_repair_rule as harness
from tests.unit import test_containers, test_dispatcher, test_graph_shape
from tests.unit import test_preflight_gate as gate
from tests.unit import test_test_preflight as core
from tests.unit import test_test_preflight_runner as runner
from tests.unit import test_test_repair_renderings as renderings

ROOT = Path(__file__).resolve().parents[2]
DATE = "28/09/2026"
#: The documents the bracket must reach, and the paragraphs each must carry: one dated paragraph per
#: needle group (README: the `## Run` test-preflight paragraph).
#: The documents whose paragraph carries no date.
UNDATED = ("README.md",)
DOCUMENTS: dict[str, tuple[tuple[str, ...], ...]] = {
    "README.md": (("test_preflight", "AA_TEST_PREFLIGHT"),),
    "docs/architecture.md": (("PreflightGate", "classify_repairs"),),
    "docs/gotchas.md": (("TEST_REPAIR_RULE", "preflight"),),
    "autonomous_agent/grounding/prompts/developer.md": (("baseline_tests.md", "repaired_tests"),),
}


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a-model",
            "AA_IMPLEMENTER_MODEL": "i-model",
            "AA_CONTAINED_ROLES": "false",
            **env,
        }
    )


def test_exit_criteria_test_repair_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for group in (
        "g1",
        "g2",
        "g2b",
        "g2c",
        "g3",
        "g3b",
        "g4",
        "g4b",
        "g4c",
        "g4d",
        "g4e",
        "g5",
        "g6",
        "g6b",
    ):
        (tmp_path / group).mkdir()
    # (1) The rule names both marker lines and the three prohibitions; arm A is sent it alone and arm B
    #     behind the two Lorekeeper rules; the deviation follows the blast-radius one in both entry points.
    harness.test_the_rule_names_the_marks_and_the_prohibitions()
    harness.test_arm_a_gets_the_rule_alone_and_arm_b_behind_the_lorekeeper_rules(
        tmp_path / "g1", monkeypatch
    )
    harness.test_the_deviation_follows_the_blast_radius_one_in_both_entry_points()
    # (2) An implementing build carries `executer[test_preflight]` with the two sandbox tools and
    #     `PreflightReport`; a plan-only build, or the switch off, carries none.
    settings = _settings(tmp_path / "g2", AA_IMPLEMENT_CODE="1")
    roles = build_roles(
        settings, lorekeeper_tools=[], ledger=new_run(settings, "g2"), require_sandbox=False
    )
    preflight = roles.test_preflight
    assert isinstance(preflight, TestPreflight)
    assert preflight.agent.name == TEST_PREFLIGHT_LABEL == "developer[test_preflight]"
    assert set(preflight.agent.tool_names) <= set(SANDBOX_TOOLS)
    assert preflight.agent._default_structured_output_model is PreflightReport
    plan_only = _settings(tmp_path / "g2b")
    assert (
        build_roles(
            plan_only, lorekeeper_tools=[], ledger=new_run(plan_only, "g2b"), require_sandbox=False
        ).test_preflight
        is None
    )
    off = _settings(tmp_path / "g2c", AA_IMPLEMENT_CODE="1", AA_TEST_PREFLIGHT="false")
    assert (
        build_roles(
            off, lorekeeper_tools=[], ledger=new_run(off, "g2c"), require_sandbox=False
        ).test_preflight
        is None
    )
    # (3) A graph with a preflight wraps the developer node in `PreflightGate` and its Executer frame
    #     carries the runner; the same graph without one is byte-identical in shape.
    test_graph_shape.test_a_preflight_wraps_the_developer_and_reaches_the_executer_and_its_absence_changes_nothing(
        tmp_path / "g3"
    )
    test_graph_shape.test_a_contained_run_hands_the_preflight_the_dispatcher(tmp_path / "g3b")
    # (4) The runner turns surefire XML into a page, a `done` event and the block the Developer and the
    #     Executer receive; the gate appends it once and delegates to every shape.
    runner.test_surefire_wins_over_the_report_and_the_page_is_written(tmp_path / "g4")
    runner.test_skips_an_empty_workspace_without_a_call(tmp_path / "g4b")
    gate.test_the_gate_appends_the_block_once_and_delegates_to_every_shape(tmp_path / "g4c")
    gate.test_the_executer_frame_classifies_after_the_build(tmp_path / "g4d")
    renderings.test_status_md_carries_the_preflight_line_and_the_repairs_line(tmp_path / "g4e")
    # (5) `classify_repairs` on a 17-failure shape reads 2 related / 15 unrelated, and the harness's `Trial`
    #     round-trips both fields and renders the two rows.
    core.test_classify_repairs_reads_t1807s_shape()
    harness.test_the_classification_over_the_gate_reads_t1807s_shape()
    harness.test_the_trial_fields_round_trip_and_the_report_renders_the_rows(tmp_path / "g5")
    # (6) Every building kind - the preflight, the children, the integration pass - mounts the Maven
    #     cache and the authority roles and the researchers do not.
    test_containers.test_agent_mounts_render_caches_after_the_workspace(tmp_path / "g6")
    test_dispatcher.test_every_building_kind_mounts_the_maven_cache(tmp_path / "g6b")


def test_the_documents_carry_the_dated_paragraphs() -> None:
    # (7) Every document names the feature in one paragraph; outside docs/ the paragraph is dated.
    for relative, groups in DOCUMENTS.items():
        text = (ROOT / relative).read_text(encoding="utf-8")
        paragraphs = [p for p in text.split("\n\n") if p.strip()]
        dated = not (relative.startswith("docs/") or relative in UNDATED)
        for needles in groups:
            hits = [
                p for p in paragraphs if (DATE in p or not dated) and all(n in p for n in needles)
            ]
            assert hits, f"{relative}: no paragraph naming {needles}"
