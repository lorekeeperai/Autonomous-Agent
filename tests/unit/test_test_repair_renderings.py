"""Prompts and renderings of the test-repair policy.

The Developer is told the rule in its own prompt and its story note; the declared repairs reach
`tasks.md`; `status.md` carries the `PREFLIGHT_FAILED_TESTS` line and the baseline-repairs line under
the build line - and nothing at all on a run without a baseline. No Bedrock: prompt files, a `TaskPlan`
and a ledger with recorded events.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from autonomous_agent.config import Settings
from autonomous_agent.contracts import BlastRadius, Implementation, RepairedTest, Task, TaskPlan
from autonomous_agent.ledger import RunLedger, append_trace, new_run
from autonomous_agent.nodes.render import render_tasks
from autonomous_agent.nodes.terminal import build_run_report
from autonomous_agent.nodes.test_preflight import (
    BASELINE_KEY,
    BASELINE_PAGE,
    PREFLIGHT_MARK,
    TEST_REPAIRS_KEY,
    Baseline,
)
from autonomous_agent.roles.factory import load_prompt
from tests.unit.test_render import _guidance

REPAIRED = [
    RepairedTest(
        test="com.ts.contacts.ContactServiceTest#limit",
        related_file="ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java",
        reason="the test exercises the new contacts limit",
    )
]


def _plan(*, repaired: list[RepairedTest]) -> TaskPlan:
    return TaskPlan(
        markdown="Build it.",
        tasks=[
            Task(
                id="1",
                title="Raise the limit",
                requirement_ids=["1.1"],
                story_ids=["S-1"],
                steps=["edit the service"],
                done=True,
            )
        ],
        guidance=_guidance(fallback_file="autonomous_agent/guidance/steering/tasks.md"),
        blast_radius=BlastRadius(summary="purely additive"),
        implementation=Implementation(
            requirement_ids=["1.1"],
            files_modified=[
                "ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java"
            ],
            tests_added=[
                "ts-contacts-service/src/test/java/com/ts/contacts/ContactServiceTest.java"
            ],
            test_command="mvn -pl ts-contacts-service test",
            repaired_tests=repaired,
        ),
    )


def test_the_developer_prompt_states_the_rule() -> None:
    text = load_prompt("developer")
    assert "## Pre-existing failing tests" in text
    section = text.split("## Pre-existing failing tests", 1)[1].split("\n## ", 1)[0]
    for needle in (
        BASELINE_PAGE,
        PREFLIGHT_MARK,
        "directly covers a file",
        "implementation.repaired_tests",
        "related_file",
        "reason",
    ):
        assert needle in section, needle
    lowered = section.lower()
    assert "never" in lowered and "delete" in lowered and "disable" in lowered, "the prohibitions"
    # The section follows the blast-radius step and precedes nothing that pins the file's tail.
    assert text.index("## Blast radius") < text.index("## Pre-existing failing tests")


def test_tasks_md_lists_the_declared_repairs() -> None:
    text = render_tasks(_plan(repaired=REPAIRED))
    implementation = text.split("## Implementation", 1)[1].split("\n## ", 1)[0]
    assert "**Repaired pre-existing tests:**" in implementation
    assert "`com.ts.contacts.ContactServiceTest#limit`" in implementation
    assert "ContactService.java" in implementation
    assert "the test exercises the new contacts limit" in implementation
    # None declared: the line says so rather than vanishing, because "nothing repaired" is a claim.
    text = render_tasks(_plan(repaired=[]))
    implementation = text.split("## Implementation", 1)[1].split("\n## ", 1)[0]
    assert "**Repaired pre-existing tests:** none" in implementation


def _ledger(tmp_path: Path) -> RunLedger:
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_IMPLEMENT_CODE": "1",
        }
    )
    led = new_run(settings, "r1")
    append_trace(
        led,
        {
            "node": "req_gate",
            "phase": "exit",
            "status": "validated",
            "requirements": [{"id": "1", "statement": "s", "acceptance_criteria": ["c"]}],
            "requirement_ids": ["1"],
        },
    )
    append_trace(
        led,
        {
            "node": "task_gate",
            "phase": "exit",
            "tasks": [
                {"id": "1", "title": "Raise the limit", "requirement_ids": ["1.1"], "done": True}
            ],
            "implemented": True,
            "implementation": {
                "requirement_ids": ["1.1"],
                "files_added": [],
                "files_modified": [
                    "ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java"
                ],
                "tests_added": [
                    "ts-contacts-service/src/test/java/com/ts/contacts/ContactServiceTest.java"
                ],
                "test_command": "mvn test",
                "repaired_tests": [r.model_dump() for r in REPAIRED],
            },
            "unverified": {},
            "deviations": [],
        },
    )
    return led


def _status(led: RunLedger, payload: dict[str, Any]) -> str:
    node = build_run_report(led)
    asyncio.run(node.invoke_async(f"From executer:\n{json.dumps(payload)}", invocation_state=led))
    return (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")


REPORT = {
    "build_ok": False,
    "compiled": True,
    "workspace_present": True,
    "tests_passed": 40,
    "tests_failed": 15,
    "status_markdown": "15 pre-existing failures remain",
    "failures": ["com.ts.contacts.AccountControllerTest#m0"],
}


def test_status_md_carries_the_preflight_line_and_the_repairs_line(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    baseline = Baseline(
        failed=[f"com.ts.contacts.AccountControllerTest#m{i}" for i in range(15)]
        + ["com.ts.contacts.ContactServiceTest#limit", "com.ts.contacts.ContactServiceTest#page"],
        tests_total=55,
        command="mvn -B -fae test",
        source="surefire",
    )
    led[BASELINE_KEY] = baseline.as_dict()
    led[TEST_REPAIRS_KEY] = {
        "related": [
            "com.ts.contacts.ContactServiceTest#limit",
            "com.ts.contacts.ContactServiceTest#page",
        ],
        "unrelated": ["com.ts.contacts.AccountControllerTest#m0"],
        "incidental": [],
        "declared": [r.model_dump() for r in REPAIRED],
        "build_files": [],
        "baseline_failing_now": [
            f"com.ts.contacts.AccountControllerTest#m{i}" for i in range(1, 15)
        ],
        "baseline_failed": 17,
        "repaired": 3,
        "changed_files": 3,
        "source": "surefire",
    }
    text = _status(led, REPORT)
    assert baseline.preflight_line() in text, "the marker line every arm logs"
    assert "**Baseline repairs:** 2 related · 1 unrelated (policy violation: " in text
    assert "`com.ts.contacts.AccountControllerTest#m0`" in text
    assert "· 0 incidental" in text
    assert "14 of the 17 pre-existing failures still fail" in text
    # The lines sit under the build line, before the documents.
    assert text.index("**Build:**") < text.index(PREFLIGHT_MARK) < text.index("## Documents")
    # The declared repairs, with their files and reasons, in the implementation section.
    implementation = text.split("## Implementation", 1)[1]
    assert "**Repaired pre-existing tests:**" in implementation
    assert "the test exercises the new contacts limit" in implementation
    # A baseline of zero, no repairs: the line says so and nothing is a violation.
    led2 = _ledger(tmp_path / "zero")
    led2[BASELINE_KEY] = Baseline(failed=[], tests_total=55, source="surefire").as_dict()
    led2[TEST_REPAIRS_KEY] = {
        "related": [],
        "unrelated": [],
        "incidental": [],
        "declared": [],
        "build_files": [],
        "baseline_failing_now": [],
        "baseline_failed": 0,
        "repaired": 0,
        "changed_files": 1,
        "source": "surefire",
    }
    text = _status(led2, REPORT)
    assert "PREFLIGHT_FAILED_TESTS: 0 — none" in text
    assert "**Baseline repairs:** none" in text and "policy violation" not in text


def test_status_md_is_unchanged_without_a_baseline(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    text = _status(led, REPORT)
    assert PREFLIGHT_MARK not in text and "Baseline repairs" not in text
    # A preflight that measured nothing but a build that ran: no line either - `None` is not a zero.
    led2 = _ledger(tmp_path / "nb")
    text2 = _status(led2, REPORT)
    assert text2.count("\n") == text.count("\n")
    # A baseline without a classification (the integration pass did not finish): the marker line alone,
    # and the repairs line says the build did not classify.
    led3 = _ledger(tmp_path / "half")
    led3[BASELINE_KEY] = Baseline(failed=["a.T#m"], tests_total=1, source="report").as_dict()
    text3 = _status(led3, REPORT)
    assert "PREFLIGHT_FAILED_TESTS: 1 — a.T#m" in text3
    assert "**Baseline repairs:** not classified" in text3


def _record(**over: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "related": [],
        "unrelated": [],
        "incidental": [],
        "declared": [],
        "build_files": [],
        "baseline_failing_now": [],
        "baseline_failed": 3,
        "repaired": 0,
        "changed_files": 359,
        "source": "surefire",
    }
    record.update(over)
    return record


DECLARED_THREE = [
    {
        "test": "com.ts.contacts.ContactServiceTest#limit",
        "related_file": "ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java",
        "reason": "the limit",
    },
    {
        "test": "com.ts.contacts.ContactServiceTest#page",
        "related_file": "ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java",
        "reason": "the page",
    },
    {
        "test": "com.ts.price.PriceServiceImplTest#testFindById",
        "related_file": "ts-price-service/src/main/java/com/ts/price/PriceServiceImpl.java",
        "reason": "the price",
    },
]


def test_status_md_names_a_missing_integration_report(tmp_path: Path) -> None:
    """A `status.md` built from an integration pass that produced no report, over repairs the
    Developers declared: a missing report is said, and the declarations shown.
    """
    led = _ledger(tmp_path)
    baseline = Baseline(
        failed=[
            "com.ts.contacts.ContactServiceTest#limit",
            "com.ts.contacts.ContactServiceTest#page",
            "com.ts.price.PriceServiceImplTest#testFindById",
        ],
        tests_total=55,
        source="surefire",
    )
    led[BASELINE_KEY] = baseline.as_dict()
    led[TEST_REPAIRS_KEY] = _record(
        declared=DECLARED_THREE,
        baseline_failing_now=list(baseline.failed),
        executer_report="missing",
    )
    text = _status(led, {"text": "A failure in the new company code."})
    line = next(l for l in text.splitlines() if l.startswith("**Baseline repairs:**"))
    assert line.startswith(
        "**Baseline repairs:** unverified — the integration pass produced no report"
    )
    assert "no build verdict says which pre-existing failures still fail" in line
    assert (
        "the Developers declared 3 repaired pre-existing tests, unverified by the integration pass"
        in line
    )
    assert "`ContactServiceTest` ×2" in line and "`PriceServiceImplTest` ×1" in line
    assert "none" not in line and "still fail." not in line
    assert baseline.preflight_line() in text
    # none declared: said as such
    led2 = _ledger(tmp_path / "zero")
    led2[BASELINE_KEY] = baseline.as_dict()
    # This spelling and the one above render the same line.
    led2[TEST_REPAIRS_KEY] = _record(integration_report="missing")
    line2 = next(
        l
        for l in _status(led2, {"text": "prose"}).splitlines()
        if l.startswith("**Baseline repairs:**")
    )
    assert line2.startswith(
        "**Baseline repairs:** unverified — the integration pass produced no report"
    )
    assert line2.endswith("; the Developers declared none.")
    # no record at all (the stage raised before the classification): `not classified`, and the
    # declarations the trace holds are still shown
    led3 = _ledger(tmp_path / "half")
    led3[BASELINE_KEY] = baseline.as_dict()
    line3 = next(
        l for l in _status(led3, REPORT).splitlines() if l.startswith("**Baseline repairs:**")
    )
    assert line3.startswith("**Baseline repairs:** not classified")
    assert (
        "the Developers declared 1 repaired pre-existing test, unverified by the integration pass"
        in line3
    )
    assert "`ContactServiceTest` ×1" in line3
    # a present report: the classified line
    led4 = _ledger(tmp_path / "present")
    led4[BASELINE_KEY] = baseline.as_dict()
    led4[TEST_REPAIRS_KEY] = _record(
        related=["com.ts.contacts.ContactServiceTest#limit"],
        declared=DECLARED_THREE,
        baseline_failing_now=baseline.failed[1:],
        repaired=1,
        integration_report="present",
    )
    text4 = _status(led4, REPORT)
    assert (
        "**Baseline repairs:** 1 related · 0 unrelated · 0 incidental — 2 of the 3 pre-existing "
        "failures still fail." in text4
    )
    # many classes: bounded, with the remainder counted
    many = [
        {
            "test": f"com.x.Class{i}Test#m",
            "related_file": f"svc/src/main/java/com/x/Class{i}.java",
            "reason": "",
        }
        for i in range(12)
    ]
    led5 = _ledger(tmp_path / "many")
    led5[BASELINE_KEY] = Baseline(failed=[d["test"] for d in many], source="surefire").as_dict()
    led5[TEST_REPAIRS_KEY] = _record(
        declared=many, integration_report="missing", baseline_failed=12
    )
    line5 = next(
        l
        for l in _status(led5, {"text": "prose"}).splitlines()
        if l.startswith("**Baseline repairs:**")
    )
    assert "declared 12 repaired pre-existing tests" in line5 and "(+4 more classes)" in line5
    assert line5.count("×1") == 8


def test_exit_criteria_status_md_names_a_missing_integration_report(tmp_path: Path) -> None:
    """A missing integration report is never faked: said as missing, with the declarations shown."""
    led = _ledger(tmp_path)
    baseline = Baseline(
        failed=[d["test"] for d in DECLARED_THREE], tests_total=55, source="surefire"
    )
    led[BASELINE_KEY] = baseline.as_dict()
    led[TEST_REPAIRS_KEY] = _record(
        declared=DECLARED_THREE,
        baseline_failing_now=list(baseline.failed),
        executer_report="missing",
    )
    text = _status(led, {"text": "A failure in the new company code."})
    line = next(l for l in text.splitlines() if l.startswith("**Baseline repairs:**"))
    assert "unverified" in line and "the integration pass produced no report" in line
    assert "declared 3 repaired pre-existing tests" in line and "`ContactServiceTest` ×2" in line
    assert "none" not in line
    gotchas = (Path(__file__).resolve().parents[2] / "docs/gotchas.md").read_text()
    assert "produced no report" in gotchas
