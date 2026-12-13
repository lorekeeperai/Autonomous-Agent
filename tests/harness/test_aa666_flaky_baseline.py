"""An outcome that changes in a module the run did not touch is ``flaky_baseline``.

An order-dependent test of an untouched module can read as an ``incidental`` repair on one run
(failing at the baseline, passing at the end) and as a new failure on the next (passing at the
baseline, failing at the end): noise in both lists. On a row whose patch names what the run
touched, a test id of ``incidental`` or of ``failing_new`` whose module holds no changed path is
moved to ``baseline_repairs.flaky_baseline`` - ``{id, module, was}`` - and leaves ``incidental``,
``failing_new`` and ``integration_only_failures``. A touched module's ids, a module that did not
compile, an id no module can be found for and a row without a patch are unchanged. A record, not a
verdict.

No model, no docker.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.test_repairs import (
    FLAKY_BASELINE_KEY,
    INTEGRATION_ONLY_KEY,
    RECONCILIATION_KEY,
    record_test_repairs,
)
from autonomous_agent.nodes.test_preflight import TEST_REPAIRS_KEY

QUIET = "pkg.auth.LoginTest#opens"
BUSY = "pkg.pay.PayTest#refund"
QUIET_NEW = "pkg.auth.TokenTest#issues — a matcher leaked by another test. Not repaired."
BUSY_NEW = "pkg.pay.PayTest#charge: boom"
MODULE_NEW = "mod-users — did not compile: `error: Source option 7 is no longer supported.`"
PATCH = (
    "diff --git a/mod-pay/src/main/java/pkg/pay/Pay.java b/mod-pay/src/main/java/pkg/pay/Pay.java\n"
)


def _tree(tmp_path: Path) -> Path:
    tree = tmp_path / "workspace"
    for module, cls in (
        ("mod-auth", "pkg/auth/LoginTest"),
        ("mod-auth", "pkg/auth/TokenTest"),
        ("mod-pay", "pkg/pay/PayTest"),
        ("mod-other", "pkg/other/LoginTest"),
    ):
        path = tree / module / "src" / "test" / "java" / f"{cls}.java"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("class X {}\n", encoding="utf-8")
    (tree / "mod-users").mkdir(exist_ok=True)
    return tree


def _record(**extra: Any) -> dict[str, Any]:
    return {
        "related": [],
        "unrelated": [],
        "incidental": [QUIET, BUSY, "pkg.gone.GoneTest#x"],
        "declared": [],
        "build_files": [],
        "baseline_failing_now": [],
        "failing_new": [QUIET_NEW, BUSY_NEW, MODULE_NEW],
        "source": "surefire",
        **extra,
    }


def _x(tmp_path: Path, diff: str, *, tree: bool = True) -> dict[str, Any]:
    trial = Trial(task_id="t", arm="x", trial=1, status="ok")
    trial.score.gate_ran = True
    trial.score.detail["gate"] = {
        "ran": True,
        "regressions": [],
        "newly_passing": [BUSY],
        "by_service": {"mod-pay": {"tests": 3, "failures": 1, "newly_passing": [BUSY]}},
    }
    before = (trial.status, trial.score.gate_ran, trial.score.no_regressions)
    ledger: dict[str, Any] = {TEST_REPAIRS_KEY: _record()}
    if tree:
        ledger["workspace"] = str(_tree(tmp_path))
    record_test_repairs(trial, stream=None, ledger=ledger, diff=diff)
    assert (trial.status, trial.score.gate_ran, trial.score.no_regressions) == before
    row = Trial.from_dict(json.loads(json.dumps(trial.as_dict())))
    assert row.baseline_repairs == trial.baseline_repairs
    return trial.baseline_repairs


def test_ids_of_an_untouched_module_are_flaky_baseline(tmp_path: Path) -> None:
    repairs = _x(tmp_path, PATCH)
    assert repairs[FLAKY_BASELINE_KEY] == [
        {"id": QUIET, "module": "mod-auth", "was": "incidental"},
        {"id": "pkg.auth.TokenTest#issues", "module": "mod-auth", "was": "failing_new"},
    ]
    # A touched module's ids and an id no module is found for stay where they were.
    assert repairs["incidental"] == [BUSY, "pkg.gone.GoneTest#x"]
    assert repairs["failing_new"] == [BUSY_NEW, MODULE_NEW], "a module entry is no flaky test"
    assert repairs[INTEGRATION_ONLY_KEY] == [{"id": "mod-users", "module": "mod-users"}]
    # The reconciliation was made over the record as the run wrote it.
    assert QUIET in repairs[RECONCILIATION_KEY]["observed_not_newly_passing"]
    facts = flow_facts._repairs_facts(repairs)
    assert facts is not None and facts["counts"]["flaky_baseline"] == 2
    assert facts["counts"]["incidental"] == 2


def test_a_row_without_a_patch_or_a_tree_marks_nothing(tmp_path: Path) -> None:
    unpatched = _x(tmp_path, "")
    assert FLAKY_BASELINE_KEY not in unpatched
    assert unpatched["incidental"] == [QUIET, BUSY, "pkg.gone.GoneTest#x"]
    assert len(unpatched["failing_new"]) == 3
    blind = _x(tmp_path / "blind", PATCH, tree=False)
    assert blind[FLAKY_BASELINE_KEY] == [], "judged, none placed: the gated module is touched"
    assert blind["incidental"] == [QUIET, BUSY, "pkg.gone.GoneTest#x"]


def test_the_gates_rows_place_an_id_without_a_tree(tmp_path: Path) -> None:
    trial = Trial(task_id="t", arm="a", trial=1, status="ok")
    trial.score.gate_ran = True
    trial.score.detail["gate"] = {
        "newly_passing": [QUIET, BUSY],
        "by_service": {
            "mod-auth": {"newly_passing": [QUIET]},
            "mod-pay": {"newly_passing": [BUSY]},
        },
    }
    stream = tmp_path / "stream-a-1.jsonl"
    stream.write_text("", encoding="utf-8")
    patch = PATCH + "diff --git a/mod-pay/pom.xml b/mod-pay/pom.xml\n"
    record_test_repairs(trial, stream=stream, ledger=None, diff=patch)
    repairs = trial.baseline_repairs
    assert repairs[FLAKY_BASELINE_KEY] == [{"id": QUIET, "module": "mod-auth", "was": "incidental"}]
    assert QUIET not in repairs["incidental"]
    assert BUSY in [*repairs["related"], *repairs["unrelated"], *repairs["incidental"]]


def test_the_harness_tree_places_an_id_when_the_ledger_names_none(tmp_path: Path) -> None:
    trial = Trial(task_id="t", arm="x", trial=1, status="ok")
    trial.score.gate_ran = True
    trial.score.detail["gate"] = {"ran": True, "regressions": [], "newly_passing": []}
    ledger = {TEST_REPAIRS_KEY: _record(), "workspace": "/nowhere/session/workspace"}
    record_test_repairs(trial, stream=None, ledger=ledger, diff=PATCH, tree=_tree(tmp_path))
    assert [f["id"] for f in trial.baseline_repairs[FLAKY_BASELINE_KEY]] == [
        QUIET,
        "pkg.auth.TokenTest#issues",
    ]


def test_a_repository_qualified_id_is_placed_by_its_repository(tmp_path: Path) -> None:
    trial = Trial(task_id="t", arm="a", trial=1, status="ok")
    trial.score.gate_ran = True
    quiet, busy = "repo-a::suite one::a test title", "repo-b::s::t"
    trial.score.detail["gate"] = {"newly_passing": [quiet, busy], "by_service": {}}
    stream = tmp_path / "stream-a-1.jsonl"
    stream.write_text("", encoding="utf-8")
    record_test_repairs(
        trial, stream=stream, ledger=None, diff="diff --git a/repo-b/lib/x.js b/repo-b/lib/x.js\n"
    )
    assert trial.baseline_repairs[FLAKY_BASELINE_KEY] == [
        {"id": quiet, "module": "repo-a", "was": "incidental"}
    ]
