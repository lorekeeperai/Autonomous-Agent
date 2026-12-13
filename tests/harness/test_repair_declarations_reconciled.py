"""Repair declarations reconciled.

The harness side: every journal row whose gate ran carries `baseline_repairs.reconciliation` — the gate's
`newly_passing` against the declared repairs (and, for arm X, the product's still-failing and observed
lists) compared on the full id, or on `Class#method` where one side carries no package, short-key
collisions listed under `ambiguous`; `flow_facts` counts it, the report's repairs cell appends it only when
present. No Bedrock, no docker.
"""

from __future__ import annotations

import json
from pathlib import Path

from autonomous_agent.contracts import Verification, split_test_ids
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.test_repairs import (
    RECONCILIATION_KEY,
    reconcile,
    record_test_repairs,
    repaired_tests_of_stream,
)
from autonomous_agent.nodes.test_preflight import TEST_REPAIRS_KEY


def _assistant(text: str) -> str:
    return json.dumps(
        {
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
        }
    )


def test_reconcile_compares_on_the_full_id_and_lists_collisions() -> None:
    out = reconcile(["p.A#m", "q.A#m", "p.B#n", "p.C#k"], declared=["A#m", "p.B#n", "D#z", "p.B#n"])
    assert out["matched"] == ["p.B#n"]
    assert out["undeclared"] == ["p.A#m", "p.C#k", "q.A#m"]
    assert out["declared_not_newly_passing"] == ["A#m", "D#z"]
    assert out["ambiguous"] == ["A#m"], "one short id, two qualified tests: listed, never merged"
    assert "declared_still_failing" not in out and "observed_not_newly_passing" not in out
    assert out["counts"] == {
        "matched": 1,
        "undeclared": 3,
        "declared_not_newly_passing": 2,
        "ambiguous": 1,
    }
    assert isinstance(out["key"], str) and "Class#method" in out["key"]
    # A qualified gate id meets an unqualified declaration: matched.
    one = reconcile(["p.A#m"], declared=["A#m"])
    assert one["matched"] == ["p.A#m"] and one["undeclared"] == []
    assert one["declared_not_newly_passing"] == [] and one["ambiguous"] == []
    # Arm X's lists: still failing and observed split the declared-but-not-newly-passing bucket.
    x = reconcile(
        ["p.A#m"],
        declared=["p.A#m", "p.B#n", "p.C#k", "p.D#z"],
        still_failing=["p.B#n", "p.E#e"],
        observed=["p.A#m", "p.C#k"],
    )
    assert x["declared_still_failing"] == ["p.B#n"]
    assert x["declared_outside_baseline"] == [
        "p.D#z"
    ], "neither newly passing, still failing nor observed"
    assert x["observed_not_newly_passing"] == ["p.C#k"]
    assert x["newly_passing_not_observed"] == []
    assert x["counts"]["declared_outside_baseline"] == 1
    # Nothing newly passing and nothing declared is a recorded zero, not an absence.
    assert reconcile([], declared=[])["counts"]["matched"] == 0


def test_record_test_repairs_writes_the_reconciliation_for_both_arm_kinds(tmp_path: Path) -> None:
    # Agent arm: the stream's declarations against the gate; no still-failing split (the gate records a count).
    stream = tmp_path / "stream-b-1.jsonl"
    stream.write_text(
        _assistant(
            "REPAIRED_TEST: com.ts.ContactServiceTest#limit — related to "
            "ts-contacts-service/src/main/java/com/ts/ContactService.java: covers it"
        )
        + "\n"
    )
    patch = (
        "diff --git a/ts-contacts-service/src/main/java/com/ts/ContactService.java "
        "b/ts-contacts-service/src/main/java/com/ts/ContactService.java\n"
    )
    b = Trial(task_id="t", arm="b", trial=1, status="ok")
    b.score.gate_ran = True
    b.score.detail["gate"] = {
        "newly_passing": ["com.ts.ContactServiceTest#limit", "com.ts.OtherTest#z"],
        "current_failures": 3,
    }
    record_test_repairs(b, stream=stream, ledger=None, diff=patch)
    rec = b.baseline_repairs[RECONCILIATION_KEY]
    assert rec["matched"] == ["com.ts.ContactServiceTest#limit"]
    assert rec["undeclared"] == ["com.ts.OtherTest#z"]
    assert rec["declared_not_newly_passing"] == [] and rec["ambiguous"] == []
    assert "declared_still_failing" not in rec and "observed_not_newly_passing" not in rec
    assert (
        Trial.from_dict(json.loads(json.dumps(b.as_dict()))).baseline_repairs == b.baseline_repairs
    )
    # Arm X: the product's record (a comma-joined declaration included) against the gate.
    record = {
        "related": ["a.T#m1", "a.T#m2", "a.U#u"],
        "unrelated": [],
        "incidental": [],
        "declared": [
            {"test": "a.T#m1, m2", "related_file": "svc/src/main/java/a/T.java", "reason": "r"},
            {"test": "a.V#v", "related_file": "svc/src/main/java/a/V.java", "reason": "r"},
            {"test": "a.W#w", "related_file": "svc/src/main/java/a/W.java", "reason": "r"},
        ],
        "build_files": [],
        "baseline_failing_now": ["a.V#v", "a.X#x"],
        "baseline_failed": 6,
        "repaired": 3,
        "changed_files": 4,
        "source": "surefire",
        "integration_report": "present",
    }
    x = Trial(task_id="t", arm="x", trial=1, status="ok")
    x.score.gate_ran = True
    x.score.detail["gate"] = {"newly_passing": ["a.T#m1", "a.T#m2", "a.Y#y"], "current_failures": 2}
    record_test_repairs(x, stream=None, ledger={TEST_REPAIRS_KEY: record}, diff="")
    assert [d["test"] for d in x.baseline_repairs["declared"]] == [
        "a.T#m1",
        "a.T#m2",
        "a.V#v",
        "a.W#w",
    ]
    rec = x.baseline_repairs[RECONCILIATION_KEY]
    assert rec["matched"] == ["a.T#m1", "a.T#m2"] and rec["undeclared"] == ["a.Y#y"]
    assert rec["declared_not_newly_passing"] == ["a.V#v", "a.W#w"]
    assert rec["declared_still_failing"] == ["a.V#v"]
    assert rec["declared_outside_baseline"] == ["a.W#w"]
    assert rec["observed_not_newly_passing"] == ["a.U#u"]
    assert rec["newly_passing_not_observed"] == ["a.Y#y"]
    assert x.baseline_repairs["integration_report"] == "present", "every other key survives"
    # A gate that did not run: the record is carried, nothing is reconciled, no claimed zero.
    quiet = Trial(task_id="t", arm="x", trial=1, status="ok")
    record_test_repairs(quiet, stream=None, ledger={TEST_REPAIRS_KEY: record}, diff="")
    assert RECONCILIATION_KEY not in quiet.baseline_repairs
    # A journal row without the key reads back without it.
    old = Trial.from_dict({**x.as_dict(), "baseline_repairs": {"related": [], "declared": []}})
    assert RECONCILIATION_KEY not in old.baseline_repairs


def test_flow_facts_counts_and_the_report_cell_appends_only_when_present() -> None:
    old = {"related": ["a"], "unrelated": [], "incidental": [], "declared": [], "build_files": []}
    before = flow_facts._repairs_facts(old)
    assert before is not None
    assert before["counts"] == {
        "related": 1,
        "unrelated": 0,
        "incidental": 0,
        "declared": 0,
        "build_files": 0,
    }
    rec = reconcile(["p.A#m", "p.B#n"], declared=["p.A#m", "p.C#k"])
    new = {**old, RECONCILIATION_KEY: rec}
    after = flow_facts._repairs_facts(new)
    assert after is not None
    assert after["counts"]["reconciliation"] == rec["counts"]
    assert after[RECONCILIATION_KEY] == rec
    t = Trial(task_id="t", arm="x", trial=1, status="ok", baseline_repairs=old)
    assert abx_benchmark._baseline_repairs_cell(t) == "1 / 0 / 0", "byte-identical without the key"
    t.baseline_repairs = new
    assert abx_benchmark._baseline_repairs_cell(t) == (
        "1 / 0 / 0 · reconciled: 1/2 declared, 1 undeclared, 1 declared not newly passing"
    )


# --- multi-id REPAIRED_TEST lines, every clause together -----------------------------------

ARM_A_LINE = (
    "REPAIRED_TEST: UserServiceImplTest#testFindByUserId1, #testFindByUserId2, #testDeleteUser1, "
    "#testDeleteUser2, #testUpdateUser1 — related to "
    "ts-user-service/src/main/java/user/service/impl/UserServiceImpl.java: replaced the invalid "
    "`Mockito.any(UUID.class).toString()` matcher with `anyString()`"
)
ARM_A_IDS = [
    "UserServiceImplTest#testFindByUserId1",
    "UserServiceImplTest#testFindByUserId2",
    "UserServiceImplTest#testDeleteUser1",
    "UserServiceImplTest#testDeleteUser2",
    "UserServiceImplTest#testUpdateUser1",
]
USER_SERVICE_IMPL = "ts-user-service/src/main/java/user/service/impl/UserServiceImpl.java"


def test_a_multi_id_repaired_test_line_yields_one_declaration_per_id() -> None:
    declared = repaired_tests_of_stream([_assistant("Done.\n" + ARM_A_LINE)])
    assert [d["test"] for d in declared] == ARM_A_IDS
    assert {d["related_file"] for d in declared} == {USER_SERVICE_IMPL}
    assert all(d["reason"].startswith("replaced the invalid") for d in declared)
    # One id per line stays one id; `none` is nothing; a repeated id is once, in order of first appearance.
    lines = [
        _assistant("REPAIRED_TEST: none"),
        _assistant("REPAIRED_TEST: a.T#m — related to svc/src/main/java/a/T.java: covers it"),
        _assistant("REPAIRED_TEST: a.T#m, a.U#u - related to svc/src/main/java/a/T.java"),
        _assistant("REPAIRED_TEST: `b.V#v`, `#w` – related to `svc/src/main/java/b/V.java`: two"),
    ]
    declared = repaired_tests_of_stream(lines)
    assert declared == [
        {"test": "a.T#m", "related_file": "svc/src/main/java/a/T.java", "reason": "covers it"},
        {"test": "a.U#u", "related_file": "svc/src/main/java/a/T.java", "reason": ""},
        {"test": "b.V#v", "related_file": "svc/src/main/java/b/V.java", "reason": "two"},
        {"test": "b.V#w", "related_file": "svc/src/main/java/b/V.java", "reason": "two"},
    ]


def test_exit_criteria_repair_declarations_reconciled() -> None:
    """Checks every clause of the reconciliation."""
    # The product side (its own tests in tests/unit/test_repair_declarations.py).
    assert split_test_ids("A#m1, #m2, m3") == ["A#m1", "A#m2", "A#m3"]
    assert [
        r.test
        for r in Verification.model_validate(
            {"repaired": [{"test": "a.T#m1, m2", "reason": "r"}]}
        ).repaired
    ] == ["a.T#m1", "a.T#m2"]
    # The stream line.
    assert len(repaired_tests_of_stream([_assistant(ARM_A_LINE)])) == 5
    assert repaired_tests_of_stream([_assistant("REPAIRED_TEST: none")]) == []
    # An old row renders the old cell byte-identically; the record is counted by flow_facts.
    old = {"related": ["a"], "unrelated": [], "incidental": [], "declared": [], "build_files": []}
    assert (
        abx_benchmark._baseline_repairs_cell(
            Trial(task_id="t", arm="x", trial=1, status="ok", baseline_repairs=old)
        )
        == "1 / 0 / 0"
    )
    facts = flow_facts._repairs_facts({**old, RECONCILIATION_KEY: reconcile(["a"], declared=["a"])})
    assert facts is not None and facts["counts"]["reconciliation"]["matched"] == 1
