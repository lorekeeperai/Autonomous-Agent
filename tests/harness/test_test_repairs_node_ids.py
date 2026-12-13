"""Ids in the journal: Node test ids are `<repository>::<suite>::<test name>`.

The reconciliation matches an id carrying `::` on equality alone, on both sides of every comparison,
and keeps the `Class#method`/package logic for Maven ids; `split_test_ids` splits a
comma-joined list of `::` ids on its commas. The agent arms' test-repair rule is rendered per toolchain
(`test_repair_rule`, `arm_system_prompt`), `run_agent_arm` sends the rendering of the run's toolchain, and
the three constants stay equal to the maven rendering for the recorded-run sweeps and the argv pins. No
Bedrock, no docker: a fake `subprocess.run` records the launch argv.

The stream reader keeps the internal spaces of an id carrying `::`:
the `REPAIRED_TEST:` and `PREFLIGHT_FAILED_TESTS:` readers of `autonomous_agent/harness/test_repairs.py` read a Node id
whole - its title is a sentence - split a list on commas only and end it at the dash or the bracketed
annotation; a Maven line goes through the Maven tokeniser byte for byte.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.contracts import split_test_ids
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import (
    ARM_A_SYSTEM_PROMPT,
    ARM_B_SYSTEM_PROMPT,
    GROUNDED_ARM_SYSTEM_PROMPT,
    TEST_REPAIR_RULE,
    Trial,
    arm_system_prompt,
)
from autonomous_agent.harness.task import Task
from autonomous_agent.harness.test_repairs import (
    _REPAIRED_LINE,
    RECONCILIATION_KEY,
    preflight_failed_ids_of_stream,
    preflight_failed_tests_of_stream,
    reconcile,
    record_test_repairs,
    repaired_tests_of_stream,
)

MAVEN_SHAPE = "`Class#method`"
NODE_SHAPE = "`<repository>::<suite>::<test name>`"


def _counts_agree(out: dict[str, Any]) -> None:
    assert out["counts"] == {k: len(v) for k, v in out.items() if isinstance(v, list)}


# --- split_test_ids: the comma split, nothing borrowed ---------------------------------------------


def test_split_test_ids_keeps_a_list_of_node_ids_as_written() -> None:
    assert split_test_ids("r::s::a, r::s::b") == ["r::s::a", "r::s::b"]
    # A title with a dot and spaces survives: nothing is split on the dot or the spaces.
    title = "central-ledger::handlers::ratio 1.5 is kept"
    assert split_test_ids(f"{title}, r::s::b") == [title, "r::s::b"]
    # One id is one entry; the wrapping backticks and a trailing period go, as for a Maven id.
    assert split_test_ids("r::s::a") == ["r::s::a"]
    assert split_test_ids("`r::s::a`.") == ["r::s::a"]
    # Nothing borrows a class: no `#` anywhere, so a bare piece stays bare.
    assert split_test_ids("r::s::a, b") == ["r::s::a", "b"]
    # A repeated id is kept once.
    assert split_test_ids("r::s::a, r::s::a") == ["r::s::a"]


# --- reconcile: `::` ids on equality alone ---------------------------------------------------------


def test_reconcile_matches_node_ids_on_equality_alone() -> None:
    same = reconcile(["r::s::a"], declared=["r::s::a"])
    assert same["matched"] == ["r::s::a"]
    assert same["undeclared"] == [] and same["declared_not_newly_passing"] == []
    assert same["ambiguous"] == []
    _counts_agree(same)
    # Another repository's test of the same suite and name is a different test.
    other = reconcile(["r::s::a"], declared=["other::s::a"])
    assert other["matched"] == []
    assert other["undeclared"] == ["r::s::a"]
    assert other["declared_not_newly_passing"] == ["other::s::a"]
    assert other["ambiguous"] == []
    _counts_agree(other)
    # A title with a dot is never shortened on the dot and never read as a qualified class: the bare
    # title, its last dotted piece and a Maven-looking short id match nothing and make nothing ambiguous.
    for short in ("ratio 1.5", "5", "a.b"):
        out = reconcile(["r::s::ratio 1.5", "q::s::x.a.b"], declared=[short])
        assert out["matched"] == [], short
        assert out["undeclared"] == ["q::s::x.a.b", "r::s::ratio 1.5"], short
        assert out["declared_not_newly_passing"] == [short], short
        assert out["ambiguous"] == [], short
        _counts_agree(out)
    # The other direction: a bare gate id never matches a declared `::` id by its last dotted piece.
    reverse = reconcile(["b"], declared=["r::s::a.b"])
    assert reverse["matched"] == [] and reverse["undeclared"] == ["b"]
    assert reverse["declared_not_newly_passing"] == ["r::s::a.b"] and reverse["ambiguous"] == []
    # Two `::` ids ending in the same dotted piece are two tests, not an ambiguous short key.
    two = reconcile(["r::s::x.m", "q::s::y.m"], declared=["m"])
    assert two["ambiguous"] == [] and two["declared_not_newly_passing"] == ["m"]
    assert two["undeclared"] == ["q::s::y.m", "r::s::x.m"]
    # Arm X's lists split the same way, on equality.
    x = reconcile(
        ["r::s::a"],
        declared=["r::s::a", "r::s::b", "r::s::c"],
        still_failing=["r::s::b", "r::s::z"],
        observed=["r::s::a", "r::s::d"],
    )
    assert x["matched"] == ["r::s::a"]
    assert x["declared_still_failing"] == ["r::s::b"]
    assert x["declared_outside_baseline"] == ["r::s::c"]
    assert x["observed_not_newly_passing"] == ["r::s::d"]
    assert x["newly_passing_not_observed"] == []
    assert x["ambiguous"] == []
    _counts_agree(x)


def test_maven_logic_is_untouched_beside_node_ids() -> None:
    out = reconcile(
        ["p.A#m", "q.A#m", "p.B#n", "r::s::a", "r::s::x.m"],
        declared=["A#m", "p.B#n", "r::s::a", "m", "x.m"],
    )
    # `p.B#n` vs `p.B#n`: equal full ids; `r::s::a`: equal full ids.
    assert out["matched"] == ["p.B#n", "r::s::a"]
    # Two qualified tests share the short id `A#m`: listed, never merged.
    assert out["ambiguous"] == ["A#m"]
    assert out["undeclared"] == ["p.A#m", "q.A#m", "r::s::x.m"]
    # `m` and `x.m` are Maven-shaped declarations; neither reaches the `::` id.
    assert out["declared_not_newly_passing"] == ["A#m", "m", "x.m"]
    _counts_agree(out)
    # A qualified gate id meets an unqualified declaration: matched.
    one = reconcile(["p.A#m", "r::s::a"], declared=["A#m"])
    assert one["matched"] == ["p.A#m"] and one["undeclared"] == ["r::s::a"]
    assert one["declared_not_newly_passing"] == [] and one["ambiguous"] == []
    # The Maven-only shape of `test_repair_declarations_reconciled.py`, byte-identical.
    pinned = reconcile(
        ["p.A#m", "q.A#m", "p.B#n", "p.C#k"], declared=["A#m", "p.B#n", "D#z", "p.B#n"]
    )
    assert pinned["matched"] == ["p.B#n"]
    assert pinned["undeclared"] == ["p.A#m", "p.C#k", "q.A#m"]
    assert pinned["declared_not_newly_passing"] == ["A#m", "D#z"]
    assert pinned["ambiguous"] == ["A#m"]
    # The key states both rules: the Maven comparison and the `::` clause.
    key = out["key"]
    assert "Class#method" in key and "ambiguous" in key
    assert '"::"' in key and "<repository>::<suite>::<test name>" in key
    assert "equality alone" in key


def _assistant(text: str) -> str:
    return json.dumps(
        {
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
        }
    )


def test_record_test_repairs_reconciles_node_ids_end_to_end(tmp_path: Path) -> None:
    stream = tmp_path / "stream-b-1.jsonl"
    stream.write_text(
        _assistant("REPAIRED_TEST: r::s::a — related to f: why") + "\n", encoding="utf-8"
    )
    trial = Trial(task_id="t", arm="b", trial=1, status="ok")
    trial.score.gate_ran = True
    trial.score.detail["gate"] = {"newly_passing": ["r::s::a"], "current_failures": 1}
    record_test_repairs(trial, stream=stream, ledger=None, diff="diff --git a/f b/f\n")
    assert [d["test"] for d in trial.baseline_repairs["declared"]] == ["r::s::a"]
    rec = trial.baseline_repairs[RECONCILIATION_KEY]
    assert rec["matched"] == ["r::s::a"]
    assert rec["undeclared"] == [] and rec["declared_not_newly_passing"] == []
    assert rec["ambiguous"] == []
    _counts_agree(rec)
    # The record round-trips the journal.
    again = Trial.from_dict(json.loads(json.dumps(trial.as_dict())))
    assert again.baseline_repairs == trial.baseline_repairs


# --- the agent arms' rule per toolchain ------------------------------------------------------------


def test_test_repair_rule_renders_the_toolchains_id_shape() -> None:
    maven = abx_harness.test_repair_rule("maven")
    assert maven == TEST_REPAIR_RULE
    assert MAVEN_SHAPE in maven and "::" not in maven
    node = abx_harness.test_repair_rule("node")
    assert NODE_SHAPE in node and "Class#method" not in node
    # The two renderings differ in the id-shape clause only.
    assert node != maven
    assert node.replace(NODE_SHAPE, MAVEN_SHAPE) == maven
    assert maven.replace(MAVEN_SHAPE, NODE_SHAPE) == node
    assert node.count(NODE_SHAPE) == 1 == maven.count(MAVEN_SHAPE)
    assert abx_harness.TEST_REPAIR_ID_SHAPES == {"maven": MAVEN_SHAPE, "node": NODE_SHAPE}
    with pytest.raises(ValueError) as refused:
        abx_harness.test_repair_rule("go")
    assert "go" in str(refused.value)
    assert "maven" in str(refused.value) and "node" in str(refused.value)


def test_arm_system_prompt_per_arm_and_toolchain() -> None:
    assert arm_system_prompt("a", "maven") == ARM_A_SYSTEM_PROMPT
    assert arm_system_prompt("b", "maven") == ARM_B_SYSTEM_PROMPT
    node_b = arm_system_prompt("b", "node")
    assert node_b.startswith(GROUNDED_ARM_SYSTEM_PROMPT)
    assert node_b.endswith(abx_harness.test_repair_rule("node"))
    assert node_b == f"{GROUNDED_ARM_SYSTEM_PROMPT}\n\n{abx_harness.test_repair_rule('node')}"
    node_a = arm_system_prompt("a", "node")
    assert node_a == abx_harness.test_repair_rule("node")
    # B minus A is still exactly the two Lorekeeper rules, under either toolchain.
    assert node_b.removesuffix(f"\n\n{node_a}") == GROUNDED_ARM_SYSTEM_PROMPT
    assert "lorekeeper" not in node_a.lower()
    with pytest.raises(ValueError) as refused:
        arm_system_prompt("x", "maven")
    assert "x" in str(refused.value)
    with pytest.raises(ValueError):
        arm_system_prompt("a", "go")


#: The injected launch of `test_lorekeeper_first.py`: the runtime, the trial's credentials and the store
#: identity, so nothing reaches a daemon or a credential chain.
_CONTAINED: dict[str, Any] = {
    "runtime": "docker",
    "credentials": {"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret"},
    "env": {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket"},
    "store_credentials": {
        "LOREKEEPER_AWS_ACCESS_KEY_ID": "ASIASTOREEXAMPLE",
        "LOREKEEPER_AWS_SECRET_ACCESS_KEY": "store-secret",
    },
}


def _appended(argv: list[str]) -> str:
    assert argv.count("--append-system-prompt") == 1
    return argv[argv.index("--append-system-prompt") + 1]


def test_run_agent_arm_sends_the_toolchains_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        seen.append(list(argv))
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    monkeypatch.setattr(abx_harness.subprocess, "run", fake_run)
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    mcp = tmp_path / "mcp.json"
    abx_harness.run_agent_arm(
        task, tmp_path, tmp_path / "b.jsonl", mcp, "m", 5, toolchain="node", **_CONTAINED
    )
    abx_harness.run_agent_arm(
        task, tmp_path, tmp_path / "a.jsonl", None, "m", 5, toolchain="node", **_CONTAINED
    )
    # The default call still sends the constants.
    abx_harness.run_agent_arm(task, tmp_path, tmp_path / "b2.jsonl", mcp, "m", 5, **_CONTAINED)
    abx_harness.run_agent_arm(task, tmp_path, tmp_path / "a2.jsonl", None, "m", 5, **_CONTAINED)
    node_b, node_a, maven_b, maven_a = (_appended(argv) for argv in seen)
    assert node_b == arm_system_prompt("b", "node")
    assert node_a == arm_system_prompt("a", "node")
    assert NODE_SHAPE in node_a and NODE_SHAPE in node_b
    assert maven_b == ARM_B_SYSTEM_PROMPT and maven_a == ARM_A_SYSTEM_PROMPT
    assert maven_a == arm_system_prompt("a", "maven") and maven_b == arm_system_prompt("b", "maven")


def test_both_trial_loops_hand_the_gates_toolchain_to_run_agent_arm() -> None:
    """Where the gate's word reaches the launch: every `run_agent_arm(...)` call in `run_trial` and
    `run_multirepo_trial` passes `toolchain=gate.toolchain`, and the default of the parameter is `maven`
    so a caller that names no toolchain sends the Maven rendering."""
    assert inspect.signature(abx_harness.run_agent_arm).parameters["toolchain"].default == "maven"
    tree = ast.parse(inspect.getsource(abx_harness))
    calls: dict[str, list[str]] = {}
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.name not in (
            # The two trial bodies (`run_trial` and its twin drive them).
            "_mono_trial_phases",
            "_multirepo_trial_phases",
        ):
            continue
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "run_agent_arm"
            ):
                passed = {kw.arg: ast.unparse(kw.value) for kw in node.keywords if kw.arg}
                calls.setdefault(fn.name, []).append(passed.get("toolchain", "<absent>"))
    assert calls == {
        "_mono_trial_phases": ["gate.toolchain"],
        "_multirepo_trial_phases": ["gate.toolchain"],
    }


# --- the stream readers: a Node id with spaces is read whole ----------------------------------------


def _tool_use(command: str) -> str:
    return json.dumps(
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t", "name": "Bash", "input": {"command": command}}
                ],
            },
        }
    )


#: A Node id as `node_gate.test_id` writes it for a jest title: four words after the second `::`.
QUOTE_ID = "quoting-service::quotes handlers POST::returns 202 for a valid quote"
MISSING_PAYEE_ID = "quoting-service::quotes handlers POST::returns 400 when the payee is missing"
VALIDATE_ID = "quoting-service::quotes model::validate"
QUOTES_JS = "src/handlers/quotes.js"


def test_a_repaired_line_keeps_the_spaces_of_a_node_id() -> None:
    line = f"REPAIRED_TEST: {QUOTE_ID} — related to {QUOTES_JS}: the handler returns 202 (was 200)"
    assert repaired_tests_of_stream([_assistant("Done.\n" + line)]) == [
        {"test": QUOTE_ID, "related_file": QUOTES_JS, "reason": "the handler returns 202 (was 200)"}
    ]
    # Every dash spelling, backticks around the id, no reason: the id is still whole.
    for dash in ("-", "–", "—"):
        [one] = repaired_tests_of_stream(
            [_assistant(f"REPAIRED_TEST: `{QUOTE_ID}` {dash} related to `{QUOTES_JS}`")]
        )
        assert one == {"test": QUOTE_ID, "related_file": QUOTES_JS, "reason": ""}, dash
    # A title with dots, slashes and a parenthesised phrase followed by more words is one id: the
    # bracketed group is an annotation only when it closes the list, right before the dash.
    odd = "central-ledger::src/handlers/transfers.js::ratio 1.5 of a (partial) fulfil is kept"
    [one] = repaired_tests_of_stream(
        [_assistant(f"REPAIRED_TEST: {odd} — related to src/handlers/transfers.js")]
    )
    assert one["test"] == odd
    # A `::` id without spaces is read whole too, and `none` is nothing.
    [one] = repaired_tests_of_stream([_assistant("REPAIRED_TEST: r::s::a — related to f: why")])
    assert one == {"test": "r::s::a", "related_file": "f", "reason": "why"}
    assert repaired_tests_of_stream([_assistant("REPAIRED_TEST: none")]) == []
    # A line without the `related to` trailer is not a declaration, as for a Maven id.
    assert repaired_tests_of_stream([_assistant(f"REPAIRED_TEST: {QUOTE_ID}")]) == []
    # A line inside a tool call is a command, not a claim.
    assert repaired_tests_of_stream([_tool_use(f"echo '{line}'")]) == []


def test_a_repaired_line_with_several_node_ids_splits_on_commas_only() -> None:
    ids = [QUOTE_ID, MISSING_PAYEE_ID, VALIDATE_ID]
    line = f"REPAIRED_TEST: {', '.join(ids)} (quoting-service) — related to {QUOTES_JS}: one fix"
    declared = repaired_tests_of_stream([_assistant(line)])
    assert [d["test"] for d in declared] == ids
    assert {d["related_file"] for d in declared} == {QUOTES_JS}
    assert {d["reason"] for d in declared} == {"one fix"}
    # Two bracketed groups, square brackets, a comma without a space and a plain dash behave the same;
    # the groups never become ids.
    line = f"REPAIRED_TEST: {QUOTE_ID},{VALIDATE_ID} [quoting-service] (2 tests) - related to {QUOTES_JS}"
    assert [d["test"] for d in repaired_tests_of_stream([_assistant(line)])] == [
        QUOTE_ID,
        VALIDATE_ID,
    ]
    # A trailing bracketed phrase of the last title is read as the annotation - a rule
    # a Node title cannot escape; the ids before it are untouched.
    line = f"REPAIRED_TEST: {QUOTE_ID}, r::s::handles an empty body (regression) — related to {QUOTES_JS}"
    assert [d["test"] for d in repaired_tests_of_stream([_assistant(line)])] == [
        QUOTE_ID,
        "r::s::handles an empty body",
    ]
    # Across lines: once per id, in order of first appearance, each with its own line's file and reason.
    lines = [
        _assistant(f"REPAIRED_TEST: {VALIDATE_ID} — related to src/model/quotes.js: schema"),
        _assistant(line),
    ]
    declared = repaired_tests_of_stream(lines)
    assert [d["test"] for d in declared] == [VALIDATE_ID, QUOTE_ID, "r::s::handles an empty body"]
    assert declared[0] == {
        "test": VALIDATE_ID,
        "related_file": "src/model/quotes.js",
        "reason": "schema",
    }


def test_a_preflight_line_lists_node_ids_whole() -> None:
    lines = [_assistant("PREFLIGHT_FAILED_TESTS: 2 — r::s::ratio 1.5, r::s::other name")]
    assert preflight_failed_ids_of_stream(lines) == ["r::s::ratio 1.5", "r::s::other name"]
    assert preflight_failed_tests_of_stream(lines) == 2
    # A Node list ends at a second spaced dash or at the bracketed annotation closing it; the ids keep
    # their spaces, dots and slashes; a comma without a space still separates.
    lines = [
        _assistant(
            f"PREFLIGHT_FAILED_TESTS: 3 — {QUOTE_ID},{MISSING_PAYEE_ID}, "
            "central-ledger::src/x.js::ratio 1.5 (all pre-existing) — none repaired"
        )
    ]
    assert preflight_failed_ids_of_stream(lines) == [
        QUOTE_ID,
        MISSING_PAYEE_ID,
        "central-ledger::src/x.js::ratio 1.5",
    ]
    # Every dash spelling, or none, between the count and the ids.
    for sep in (" — ", " – ", " - ", " ", "—"):
        assert preflight_failed_ids_of_stream(
            [_assistant(f"PREFLIGHT_FAILED_TESTS: 1{sep}r::s::a b")]
        ) == ["r::s::a b"], repr(sep)
    # A Maven list is tokenised as the Maven `REPAIRED_TEST` ids are: `[^\s,]+` pieces joined by
    # commas, ending at the first space not followed by one, so a trailing remark is not an id.
    maven = "PREFLIGHT_FAILED_TESTS: 212 — a.ATest#t1, a.ATest#t2 (and 210 more)"
    assert preflight_failed_ids_of_stream([_assistant(maven)]) == ["a.ATest#t1", "a.ATest#t2"]
    assert preflight_failed_ids_of_stream(
        [_assistant("PREFLIGHT_FAILED_TESTS: 2 — A#m1, #m2")]
    ) == [
        "A#m1",
        "A#m2",
    ]
    # `none`, a bare count: an empty list; no line, or a line only inside a tool call: not recorded.
    assert preflight_failed_ids_of_stream([_assistant("PREFLIGHT_FAILED_TESTS: 0 — none")]) == []
    assert preflight_failed_ids_of_stream([_assistant("PREFLIGHT_FAILED_TESTS: 0")]) == []
    assert preflight_failed_ids_of_stream([]) is None
    assert (
        preflight_failed_ids_of_stream([_tool_use("echo PREFLIGHT_FAILED_TESTS: 5 — x::y::z")])
        is None
    )
    # The first line in the model's own text, as for the count.
    first = [
        _tool_use("echo PREFLIGHT_FAILED_TESTS: 9 — not::a::claim"),
        _assistant("PREFLIGHT_FAILED_TESTS: 1 — r::s::first one"),
        _assistant("PREFLIGHT_FAILED_TESTS: 1 — r::s::later"),
    ]
    assert preflight_failed_ids_of_stream(first) == ["r::s::first one"]
    assert preflight_failed_tests_of_stream(first) == 1


#: The Maven shapes exactly as `test_repaired_test_annotation.py` and
#: `test_repair_declarations_reconciled.py` pin them, with their expectations.
USER_SERVICE_IMPL = "ts-user-service/src/main/java/user/service/impl/UserServiceImpl.java"
ARM_B_LINE = (
    "`REPAIRED_TEST: UserServiceImplTest#testSaveUser, #testGetAllUsers1, #testFindByUserId1, "
    "#testFindByUserId2, #testDeleteUser1, #testDeleteUser2, #testUpdateUser1, #testUpdateUser2 "
    f"(ts-user-service) — related to {USER_SERVICE_IMPL}: misplaced Mockito matchers "
    "(`any(UUID.class).toString()`), unmocked `DiscoveryClient`"
)
ARM_B_IDS = [
    "UserServiceImplTest#testSaveUser",
    "UserServiceImplTest#testGetAllUsers1",
    "UserServiceImplTest#testFindByUserId1",
    "UserServiceImplTest#testFindByUserId2",
    "UserServiceImplTest#testDeleteUser1",
    "UserServiceImplTest#testDeleteUser2",
    "UserServiceImplTest#testUpdateUser1",
    "UserServiceImplTest#testUpdateUser2",
]
MAVEN_LINES = [
    "REPAIRED_TEST: none",
    "REPAIRED_TEST: a.T#m — related to svc/src/main/java/a/T.java: covers it",
    "REPAIRED_TEST: a.T#m, a.U#u - related to svc/src/main/java/a/T.java",
    "REPAIRED_TEST: `b.V#v`, `#w` – related to `svc/src/main/java/b/V.java`: two",
    "REPAIRED_TEST: a.T#m [ts-a] - related to svc/src/main/java/a/T.java: covers it",
    "REPAIRED_TEST: b.V#v, #w (ts-b) (2 tests) – related to svc/src/main/java/b/V.java",
    "REPAIRED_TEST: c.X#x — related to svc/src/main/java/c/X.java",
]
MAVEN_DECLARED = [
    {"test": "a.T#m", "related_file": "svc/src/main/java/a/T.java", "reason": "covers it"},
    {"test": "a.U#u", "related_file": "svc/src/main/java/a/T.java", "reason": ""},
    {"test": "b.V#v", "related_file": "svc/src/main/java/b/V.java", "reason": "two"},
    {"test": "b.V#w", "related_file": "svc/src/main/java/b/V.java", "reason": "two"},
    {"test": "c.X#x", "related_file": "svc/src/main/java/c/X.java", "reason": ""},
]
#: The Maven tokeniser, byte for byte: the Maven path is this pattern.
MAVEN_PATTERN = (
    r"REPAIRED_TEST:\s*(?P<tests>[^\s,]+(?:\s*,\s*[^\s,]+)*)\s*"
    r"(?:[\(\[][^\)\]]*[\)\]]\s*)*(?:—|–|-)+\s*related to\s*"
    r"(?P<file>[^\s:]+)\s*(?::\s*(?P<reason>.*?))?\s*$"
)


def test_maven_lines_are_read_exactly_as_before() -> None:
    assert _REPAIRED_LINE.pattern == MAVEN_PATTERN
    declared = repaired_tests_of_stream([_assistant("Summary.\n" + ARM_B_LINE)])
    assert [d["test"] for d in declared] == ARM_B_IDS
    assert {d["related_file"] for d in declared} == {USER_SERVICE_IMPL}
    assert all(d["reason"].startswith("misplaced Mockito matchers") for d in declared)
    assert repaired_tests_of_stream([_assistant(line) for line in MAVEN_LINES]) == MAVEN_DECLARED
    # A Maven line whose reason mentions a method reference carries `::` after the mark and is read by
    # the Node pattern - which ends the id list where the Maven one does, so the declarations are equal.
    reference = "REPAIRED_TEST: A#m1, #m2 (x) — related to f: uses Foo::bar"
    assert repaired_tests_of_stream([_assistant(reference)]) == [
        {"test": "A#m1", "related_file": "f", "reason": "uses Foo::bar"},
        {"test": "A#m2", "related_file": "f", "reason": "uses Foo::bar"},
    ]
    # Space-separated Maven ids are no id list, with or without `::` further on: dropped.
    assert repaired_tests_of_stream([_assistant("REPAIRED_TEST: A#m1 A#m2 — related to f")]) == []
    # The count reader is unchanged.
    assert (
        preflight_failed_tests_of_stream([_assistant("PREFLIGHT_FAILED_TESTS: 17 — a.T#m")]) == 17
    )
    assert preflight_failed_tests_of_stream([_assistant("PREFLIGHT_FAILED_TESTS: 0 — none")]) == 0
    assert (
        preflight_failed_tests_of_stream([_tool_use("echo PREFLIGHT_FAILED_TESTS: 5 — x")]) is None
    )
    assert preflight_failed_tests_of_stream([]) is None


def test_record_test_repairs_reconciles_a_node_id_with_spaces_end_to_end(tmp_path: Path) -> None:
    stream = tmp_path / "stream-b-1.jsonl"
    stream.write_text(
        _assistant(f"PREFLIGHT_FAILED_TESTS: 2 — {QUOTE_ID}, {MISSING_PAYEE_ID}")
        + "\n"
        + _assistant(
            f"Fixed.\nREPAIRED_TEST: {QUOTE_ID} (quoting-service) — related to {QUOTES_JS}: 202"
        )
        + "\n",
        encoding="utf-8",
    )
    trial = Trial(task_id="t", arm="b", trial=1, status="ok")
    trial.score.gate_ran = True
    trial.score.detail["gate"] = {
        "newly_passing": [QUOTE_ID, MISSING_PAYEE_ID],
        "current_failures": 0,
    }
    record_test_repairs(
        trial, stream=stream, ledger=None, diff=f"diff --git a/{QUOTES_JS} b/{QUOTES_JS}\n"
    )
    assert trial.preflight_failed_tests == 2
    assert trial.baseline_repairs["declared"] == [
        {"test": QUOTE_ID, "related_file": QUOTES_JS, "reason": "202"}
    ]
    # Declared against a file in the change: related, by the product's own rule.
    assert trial.baseline_repairs["related"] == [QUOTE_ID]
    rec = trial.baseline_repairs[RECONCILIATION_KEY]
    assert rec["matched"] == [QUOTE_ID]
    assert rec["undeclared"] == [MISSING_PAYEE_ID]
    assert rec["declared_not_newly_passing"] == [] and rec["ambiguous"] == []
    _counts_agree(rec)
    # The record round-trips the journal with the spaces intact.
    again = Trial.from_dict(json.loads(json.dumps(trial.as_dict())))
    assert again.baseline_repairs == trial.baseline_repairs
    assert again.preflight_failed_tests == 2
