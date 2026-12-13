"""Harness arms and journal of the test-repair policy.

One rule for every arm (`TEST_REPAIR_RULE`), delivered to arm A alone and to arm B behind its two
Lorekeeper rules so the A/B difference stays Lorekeeper-only; one dated deviation in both entry points;
the journal's two fields read from a transcript's marker lines and the gate's `newly_passing` for the
agent arms and from the ledger for arm X; two rows in the report. No Bedrock, no docker: fake streams,
patches and ledgers.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import (
    ARM_A_SYSTEM_PROMPT,
    ARM_B_SYSTEM_PROMPT,
    BLAST_RADIUS_DEVIATION,
    BLAST_RADIUS_RULE,
    GROUNDED_ARM_SYSTEM_PROMPT,
    LOREKEEPER_FIRST_RULE,
    TEST_REPAIR_DEVIATION,
    TEST_REPAIR_RULE,
    Metrics,
    Trial,
)
from autonomous_agent.harness.task import Task
from autonomous_agent.harness.test_repairs import (
    agent_arm_repairs,
    arm_x_repairs,
    changed_paths_of_patch,
    preflight_failed_tests_of_ledger,
    preflight_failed_tests_of_stream,
    record_test_repairs,
    repaired_tests_of_stream,
)
from autonomous_agent.nodes.test_preflight import (
    BASELINE_KEY,
    PREFLIGHT_MARK,
    REPAIRED_MARK,
    TEST_REPAIRS_KEY,
    Baseline,
)
from tests.harness.report_support import _paragraphs, _report

# --- the rule and its delivery ---------------------------------------------------------------


def test_the_rule_names_the_marks_and_the_prohibitions() -> None:
    rule = TEST_REPAIR_RULE
    assert PREFLIGHT_MARK in rule and REPAIRED_MARK in rule
    assert "PREFLIGHT_FAILED_TESTS: <n> — <test ids>" in rule
    assert "REPAIRED_TEST: <test id> — related to <changed file>: <reason>" in rule
    lowered = rule.lower()
    for phrase in (
        "before you change anything",
        "pre-existing",
        "directly covers",
        "final summary",
    ):
        assert phrase in lowered, phrase
    assert "never" in lowered and "delete" in lowered and "disable" in lowered
    assert "policy violation" in lowered
    assert 80 <= len(rule.split()) <= 220, len(rule.split())
    assert "lorekeeper" not in lowered, "the rule is Lorekeeper-free: arm A receives it too"


def test_arm_a_gets_the_rule_alone_and_arm_b_behind_the_lorekeeper_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ARM_A_SYSTEM_PROMPT == TEST_REPAIR_RULE
    assert ARM_B_SYSTEM_PROMPT == f"{GROUNDED_ARM_SYSTEM_PROMPT}\n\n{TEST_REPAIR_RULE}"
    # The pathway rule rides last; the head is the Lorekeeper-first rule, then the blast-radius
    # rule.
    assert GROUNDED_ARM_SYSTEM_PROMPT.startswith(
        f"{LOREKEEPER_FIRST_RULE}\n\n{BLAST_RADIUS_RULE}\n\n"
    ), "the 19/09/2026 value is untouched: the pins on it keep reading"
    # B minus A is exactly the two Lorekeeper rules: the difference between the arms stays the treatment.
    assert (
        ARM_B_SYSTEM_PROMPT.removesuffix(f"\n\n{ARM_A_SYSTEM_PROMPT}") == GROUNDED_ARM_SYSTEM_PROMPT
    )
    seen: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        seen.append(list(argv))
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    monkeypatch.setattr(abx_harness.subprocess, "run", fake_run)
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    contained: dict[str, Any] = {
        "runtime": "docker",
        "credentials": {"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret"},
        "env": {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket"},
        "store_credentials": {
            "LOREKEEPER_AWS_ACCESS_KEY_ID": "ASIASTOREEXAMPLE",
            "LOREKEEPER_AWS_SECRET_ACCESS_KEY": "store-secret",
        },
    }
    abx_harness.run_agent_arm(
        task, tmp_path, tmp_path / "b.jsonl", tmp_path / "mcp.json", "m", 5, **contained
    )
    abx_harness.run_agent_arm(task, tmp_path, tmp_path / "a.jsonl", None, "m", 5, **contained)
    b_argv, a_argv = seen
    assert a_argv[a_argv.index("--append-system-prompt") + 1] == ARM_A_SYSTEM_PROMPT
    assert b_argv[b_argv.index("--append-system-prompt") + 1] == ARM_B_SYSTEM_PROMPT
    assert a_argv.count("--append-system-prompt") == 1 == b_argv.count("--append-system-prompt")
    joined_a = " ".join(a_argv)
    assert LOREKEEPER_FIRST_RULE not in joined_a and BLAST_RADIUS_RULE not in joined_a


def test_the_deviation_follows_the_blast_radius_one_in_both_entry_points() -> None:
    from autonomous_agent.harness import arm_run as abx_benchmark

    assert "28/09/2026" in TEST_REPAIR_DEVIATION and "TEST_REPAIR_RULE" in TEST_REPAIR_DEVIATION
    for phrase in ("PREFLIGHT_FAILED_TESTS", "REPAIRED_TEST", "arm A", "arm B", "arm X"):
        assert phrase in TEST_REPAIR_DEVIATION, phrase
    assert "not comparable across that date" in TEST_REPAIR_DEVIATION
    smoke = abx_benchmark._deviations_for(
        arms=("a", "b", "x"),
        scheduling="concurrent",
        layout="mono",
        no_sandbox=False,
        skip_maven=False,
        dry_run=False,
    )
    i = smoke.index(TEST_REPAIR_DEVIATION)
    assert smoke[i - 1] == BLAST_RADIUS_DEVIATION, "right after the blast-radius sentence"
    assert i < len(smoke) - 1, "scheduling stays last"


# --- what the journal reads --------------------------------------------------------------------


def _assistant(text: str) -> str:
    return json.dumps(
        {
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
        }
    )


def _tool_use(text: str) -> str:
    return json.dumps(
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "name": "Bash", "input": {"command": text}}],
            },
        }
    )


STREAM = [
    json.dumps({"type": "system", "subtype": "init"}),
    _tool_use("echo PREFLIGHT_FAILED_TESTS: 99 — not.a.claim"),
    _assistant(
        "Ran the module tests first.\n"
        "PREFLIGHT_FAILED_TESTS: 17 — com.ts.contacts.AccountControllerTest#m0, "
        "com.ts.contacts.ContactServiceTest#limit\nNow implementing."
    ),
    _assistant(
        "REPAIRED_TEST: com.ts.contacts.ContactServiceTest#limit — related to "
        "ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java: exercises the new limit"
    ),
    _assistant("PREFLIGHT_FAILED_TESTS: 3 — later.line"),
    _assistant(
        "Summary.\nREPAIRED_TEST: com.ts.contacts.ContactServiceTest#limit — related to "
        "ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java: exercises the new limit\n"
        "REPAIRED_TEST: com.ts.contacts.PageTest#p — related to ts-contacts-service/pom.xml"
    ),
    "not json",
    json.dumps({"type": "result", "subtype": "success"}),
]

PATCH = """diff --git a/ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java b/ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java
index 1..2 100644
--- a/ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java
+++ b/ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java
@@ -1 +1 @@
-x
+y
diff --git a/ts-contacts-service/src/test/java/com/ts/contacts/AccountControllerTest.java b/ts-contacts-service/src/test/java/com/ts/contacts/AccountControllerTest.java
--- a/ts-contacts-service/src/test/java/com/ts/contacts/AccountControllerTest.java
+++ b/ts-contacts-service/src/test/java/com/ts/contacts/AccountControllerTest.java
@@ -1 +1 @@
-@Test
+// removed
diff --git a/ts-contacts-service/src/test/java/com/ts/contacts/NewTest.java b/ts-contacts-service/src/test/java/com/ts/contacts/NewTest.java
new file mode 100644
--- /dev/null
+++ b/ts-contacts-service/src/test/java/com/ts/contacts/NewTest.java
@@ -0,0 +1 @@
+class NewTest {}
diff --git a/ts-contacts-service/src/test/java/com/ts/contacts/GoneTest.java b/ts-contacts-service/src/test/java/com/ts/contacts/GoneTest.java
deleted file mode 100644
--- a/ts-contacts-service/src/test/java/com/ts/contacts/GoneTest.java
+++ /dev/null
@@ -1 +0,0 @@
-class GoneTest {}
"""


def test_stream_marks_and_patch_paths_are_read() -> None:
    assert preflight_failed_tests_of_stream(STREAM) == 17, "the first line in the model's own text"
    assert preflight_failed_tests_of_stream([_tool_use("PREFLIGHT_FAILED_TESTS: 5 — x")]) is None
    assert preflight_failed_tests_of_stream([]) is None, "None is not recorded, never a zero"
    assert preflight_failed_tests_of_stream([_assistant("PREFLIGHT_FAILED_TESTS: 0 — none")]) == 0
    declared = repaired_tests_of_stream(STREAM)
    assert declared == [
        {
            "test": "com.ts.contacts.ContactServiceTest#limit",
            "related_file": "ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java",
            "reason": "exercises the new limit",
        },
        {
            "test": "com.ts.contacts.PageTest#p",
            "related_file": "ts-contacts-service/pom.xml",
            "reason": "",
        },
    ], "every declaration once, in order of first appearance, the reason optional"
    assert changed_paths_of_patch(PATCH) == [
        "ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java",
        "ts-contacts-service/src/test/java/com/ts/contacts/AccountControllerTest.java",
        "ts-contacts-service/src/test/java/com/ts/contacts/GoneTest.java",
        "ts-contacts-service/src/test/java/com/ts/contacts/NewTest.java",
    ], "modified, edited, deleted and new files alike; sorted; never /dev/null"
    assert changed_paths_of_patch("") == []


def test_the_classification_over_the_gate_reads_t1807s_shape() -> None:
    """Arm B's gate credited 17 `newly_passing`: 2 covered by the changed class, 15 by editing their own
    test files. Classified the product's way over the patch's paths, the row reads 2 / 15 / 0."""
    related = [f"com.ts.contacts.ContactServiceTest#m{i}" for i in range(2)]
    unrelated = [f"com.ts.contacts.AccountControllerTest#m{i}" for i in range(15)]
    repairs = agent_arm_repairs(
        newly_passing=unrelated + related,
        changed_paths=changed_paths_of_patch(PATCH),
        declared=repaired_tests_of_stream(STREAM),
    )
    assert repairs["related"] == sorted(related)
    assert repairs["unrelated"] == sorted(unrelated)
    assert repairs["incidental"] == [] and repairs["build_files"] == []
    assert len(repairs["declared"]) == 2 and repairs["source"] == "gate"
    # Arm X: the Executer's classification when the ledger holds one, else the same method.
    ledger = {
        BASELINE_KEY: Baseline(failed=related + unrelated, source="surefire").as_dict(),
        TEST_REPAIRS_KEY: {
            "related": sorted(related),
            "unrelated": [],
            "incidental": [],
            "declared": [],
            "build_files": [],
            "baseline_failing_now": sorted(unrelated),
            "baseline_failed": 17,
            "repaired": 2,
            "changed_files": 3,
            "source": "surefire",
        },
    }
    x = arm_x_repairs(ledger, newly_passing=related, changed_paths=[])
    assert x["related"] == sorted(related) and x["source"] == "surefire"
    assert x["baseline_failing_now"] == sorted(unrelated)
    assert preflight_failed_tests_of_ledger(ledger) == 17
    assert preflight_failed_tests_of_ledger({}) is None
    fallback = arm_x_repairs({}, newly_passing=related, changed_paths=changed_paths_of_patch(PATCH))
    assert fallback["related"] == sorted(related) and fallback["source"] == "gate"


def test_arm_x_repairs_carry_whether_the_executer_reported() -> None:
    """The record's `executer_report` reaches `Trial.baseline_repairs` as every
    key does, and the gate fallback carries the ledger's key when the stage raised before classifying.
    """
    record = {
        "related": [],
        "unrelated": [],
        "incidental": [],
        "declared": [{"test": "a.T#m", "related_file": "svc/src/main/java/a/T.java", "reason": ""}],
        "build_files": [],
        "baseline_failing_now": ["a.T#m"],
        "baseline_failed": 1,
        "repaired": 0,
        "changed_files": 359,
        "source": "surefire",
        "executer_report": "missing",
    }
    x = arm_x_repairs({TEST_REPAIRS_KEY: record}, newly_passing=[], changed_paths=[])
    assert x["executer_report"] == "missing" and x["declared"] == record["declared"]
    fallback = arm_x_repairs(
        {"executer_report": "missing"},
        newly_passing=["a.T#m"],
        changed_paths=["svc/src/test/java/a/TTest.java"],
    )
    assert fallback["source"] == "gate" and fallback["integration_report"] == "missing"
    plain = arm_x_repairs({}, newly_passing=["a.T#m"], changed_paths=[])
    assert "integration_report" not in plain and "executer_report" not in plain


def test_the_trial_fields_round_trip_and_the_report_renders_the_rows(tmp_path: Path) -> None:
    t = Trial(task_id="t", arm="b", trial=1, status="ok")
    assert t.preflight_failed_tests is None and t.baseline_repairs == {}, "not recorded, never zero"
    assert Trial.from_dict(t.as_dict()).baseline_repairs == {}
    legacy = {
        k: v
        for k, v in t.as_dict().items()
        if k not in ("preflight_failed_tests", "baseline_repairs")
    }
    assert Trial.from_dict(legacy).preflight_failed_tests is None
    # Recorded for an agent arm: the stream, the patch and the gate's newly_passing.
    stream = tmp_path / "stream-b-1.jsonl"
    stream.write_text("\n".join(STREAM) + "\n")
    t.score.gate_ran = True
    t.score.detail["gate"] = {
        "newly_passing": [
            "com.ts.contacts.ContactServiceTest#m0",
            "com.ts.contacts.AccountControllerTest#m0",
            "com.ts.contacts.OtherTest#z",
        ]
    }
    record_test_repairs(t, stream=stream, ledger=None, diff=PATCH)
    assert t.preflight_failed_tests == 17
    assert t.baseline_repairs["related"] == ["com.ts.contacts.ContactServiceTest#m0"]
    assert t.baseline_repairs["unrelated"] == ["com.ts.contacts.AccountControllerTest#m0"]
    assert t.baseline_repairs["incidental"] == ["com.ts.contacts.OtherTest#z"]
    back = Trial.from_dict(json.loads(json.dumps(t.as_dict())))
    assert back.preflight_failed_tests == 17 and back.baseline_repairs == t.baseline_repairs
    # No gate detail and no stream: nothing invented.
    bare = Trial(task_id="t", arm="a", trial=1, status="ok")
    record_test_repairs(bare, stream=None, ledger=None, diff="")
    assert bare.preflight_failed_tests is None and bare.baseline_repairs == {}
    # Arm X: from the ledger, gate or no gate.
    x = Trial(task_id="t", arm="x", trial=1, status="ok")
    ledger = {
        BASELINE_KEY: Baseline(failed=["a.T#m", "b.T#n"], source="surefire").as_dict(),
        TEST_REPAIRS_KEY: {
            "related": ["a.T#m"],
            "unrelated": [],
            "incidental": [],
            "declared": [],
            "build_files": [],
            "baseline_failing_now": ["b.T#n"],
            "baseline_failed": 2,
            "repaired": 1,
            "changed_files": 1,
            "source": "surefire",
        },
    }
    record_test_repairs(x, stream=None, ledger=ledger, diff="")
    assert x.preflight_failed_tests == 2 and x.baseline_repairs["related"] == ["a.T#m"]
    # The report's rows.
    a = Trial(task_id="t", arm="a", trial=1, status="ok", metrics=Metrics(wall_clock_s=1.0))
    text = _report(tmp_path, a=a, b=t, x=x)
    assert "| preflight failed tests | not recorded | 17 | 2 |" in text
    assert (
        "| baseline repairs (related / unrelated / incidental) | not recorded | 1 / 1 / 1" in text
    )
    assert "policy violation: `com.ts.contacts.AccountControllerTest#m0`" in text
    assert "| 1 / 0 / 0 |" in text
    assert any(
        "TEST_REPAIR_RULE" in p and "28/09/2026" in p for p in _paragraphs(text)
    ), "the report states the policy once, dated"
