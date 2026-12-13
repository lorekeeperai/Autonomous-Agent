"""Tests for the harness's own decisions.

Everything here is hermetic - no Bedrock, no corpus, no MCP server, no container. The six things
it pins are the six on which the harness could silently disagree with the product, or with itself:

* **The overrides in `arm_x_settings`**, especially `AA_IMPLEMENT_CODE`. Arm X writing no code
  while arm B writes code is not a small difference; it is the difference between measuring
  orchestration and measuring a configuration flag.
* **`summarise` refusing to score what it cannot compare.** Trials invalidated by the
  instrument must not aggregate to `{"trials": 0}`, indistinguishable from a run that never
  started.
* **The role and node names the harness restates.** Both `NODE_TO_ROLE` and `_ARM_X_MODEL_ROLES`
  are hard-coded copies of names owned by `autonomous_agent.config`, kept hard-coded because this
  module imports the pipeline lazily so that a machine set up to run arm B alone still works. A
  test is then the only thing standing between a rename and a silently mis-attributed token count.
* **The counter audit reporting rather than reconciling.** A classifier testing for the wrong
  tool-name convention would leave `mcp_calls_executed` at 0 with no second record to
  contradict it. Every arm-X trial carries the live counters beside an independent recount
  from its own `trace.jsonl`; these tests pin that a disagreement is named out loud, that it
  costs the trial nothing, and that "nothing was instrumented" never reads as agreement.
* **Who owns the Executer's container.** The product creates one per run with the
  run workspace bind-mounted, and `cli.py` owns that lifetime - a harness that drives `drive()`
  directly owns it too, or arm X's Executer builds the container's contents instead of the trial's
  workspace. The lifecycle is injected here, so entering it, leaving it, and surviving a failed
  teardown are all pinned without a Docker daemon.
* **Which instrument produced a token count.** Usage read once off the `GraphResult` is absent
  for a crashed trial, which never produces one. The harvest `activity.py` writes into
  the ledger as the run goes is the fallback; these tests pin that it is used only where the graph
  produced nothing, that the two are compared where both exist, that a floor is never reported as a
  completed trial's cost, and that no part of this accounting can cost the trial it describes.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Self

import pytest

from autonomous_agent import processes
from autonomous_agent.harness.abx_harness import (
    _ARM_X_MODEL_ROLES,
    ARM_NAMING,
    AUDITED_COUNTERS,
    AUDITED_TOKEN_COUNTERS,
    BUDGET_STOPPED_STATUS,
    GRAPH_NOT_COMPLETED_STATUS,
    HALTED_STATUS,
    LEGACY_ARM_NAMING,
    NO_LOREKEEPER_ARM,
    PIPELINE_ARM,
    PRICING_AGGREGATE,
    PRICING_BASIS_GRAPH,
    PRICING_BASIS_HARVEST,
    PRICING_PER_MODEL,
    PRICING_UNPRICED,
    SANDBOX_ATTACHED,
    SANDBOX_MOUNTED,
    SANDBOX_NONE,
    SANDBOX_UNRECORDED,
    SINGLE_AGENT_ARM,
    TRIAL_STATUSES,
    Completion,
    CostCeiling,
    Gate,
    Trial,
    _agent_arm_rationale,
    _apply_gate,
    _arm_x_rationale,
    _counter_audit,
    _evidence_from_run,
    _fan_out_record,
    _guidance_by_role,
    _harvested_usage,
    _trial_cost_usd,
    _usage_audit,
    _write_execution_manifest,
    agent_arm_argv,
    already_recorded,
    arm_x_settings,
    arm_x_spend,
    container_runtime_refusal,
    cost_ceiling_inert_warning,
    cost_ceiling_refusal,
    cost_ceiling_stop,
    counter_audit_warning,
    delivery_completion,
    graph_not_completed_warning,
    harvest_outranks_graph,
    lorekeeper_advertisement_refusal,
    mcp_preflight_refusal,
    modelled_spend,
    operator_install_note,
    pipeline_settings_refusal,
    preflight_echo,
    pricing_usage,
    provider_provenance,
    read_run_meta,
    record_bedrock_cost,
    run_arm_x,
    run_trial,
    sandbox_image_refusal,
    sandbox_preflight_refusal,
    sandbox_provenance,
    summarise,
    trial_budget_inert_warning,
    usage_audit_warning,
    write_run_meta,
)
from autonomous_agent.harness.accounting import (
    BEDROCK_PRICED_REGION,
    NODE_TO_ROLE,
    TOKEN_SOURCE_GRAPH,
    TOKEN_SOURCE_ROLE_HARVEST,
    TOKEN_SOURCE_UNMEASURED,
    TOKEN_SOURCE_UNRECORDED,
    Metrics,
    ModelUsage,
    UnknownModelRate,
    Usage,
    attribute_to_configured_model,
    first_party_cost_usd,
    modelled_cost_usd,
    per_model_cost_usd,
    token_log_line,
)
from autonomous_agent.harness.corpus import Corpus
from autonomous_agent.harness.maven import GateResult
from autonomous_agent.harness.scoring import NO_RATIONALE_RECORDED, OVERREACH_NOTES, Score
from autonomous_agent.harness.task import Task
from autonomous_agent.nodes.delivery import (
    BUILT,
    DELIVERY_ACCOUNT_KEY,
    DeliveryAccount,
    StoryVerdict,
)

# The two product names these tests write into a stand-in ledger. Imported rather than spelled as
# literals for the reason `abx_harness.LEDGER_FAN_OUT`'s own import states: a rename in `dev_pool` must
# fail loudly here, not quietly produce a fixture the harness would then read as "no fan-out". This
# is not the lazy-import exception the module docstring describes - `autonomous_agent.harness.abx_harness` below already
# imports the pipeline eagerly, so no machine that can import this file lacks it.
from autonomous_agent.nodes.dev_pool import FAN_OUT_COMPLETE, LEDGER_FAN_OUT
from tests.harness import arm_x_pipeline_support
from tests.harness.arm_x_pipeline_support import (
    _SANDBOX_HANDLE,
    _lifecycle,
    _one_arm_x,
    _Recorder,
)
from tests.harness.launch_support import SAMPLE_TASK
from tests.harness.recorded_runs import measure, pinned_run, sweep, sweep_journal_rows

#: The fixture, collected under this module too.
stubbed_pipeline = arm_x_pipeline_support.stubbed_pipeline

#: The recorded run whose ten rows three tests below pin exactly, frozen by id. A pinned read of
#: a run this checkout does not hold skips as a missing fixture (`recorded_runs.pinned_run`).
GEN4 = ("gen4-local-validation-v1",)

#: Enough environment for `Settings.from_env` to resolve without a real machine. The interpreter
#: path is never executed here - only stored on the `Settings` - so a placeholder is honest.
#: Contained roles are pinned **off** here, because the harness tests are about
#: the run container, the `bash` `exec` and the in-process roles' tool surface, none of which exist under
#: contained roles; the contained shape has its own test (`test_arm_x_contained.py`).
_MIN_ENV = {"LOREKEEPER_PYTHON": "/nonexistent/python", "AA_CONTAINED_ROLES": "false"}


def _trial(
    arm: str,
    trial: int,
    *,
    status: str = "ok",
    implement_code: bool | None = True,
    touched: list[str] | None = None,
) -> Trial:
    """One journal-shaped trial. `touched` is what the harness read out of git, i.e. the diff."""
    t = Trial(task_id="t", arm=arm, trial=trial, status=status)
    t.metrics.implement_code = implement_code
    t.metrics.wall_clock_s = 10.0
    t.score.touched = touched or []
    # **Both halves of the gate verdict, explicitly.** `Score.compiled` defaults to `None` and falls
    # back to `gate_ran`, so a fixture that set only `gate_ran` would pass *through the
    # compatibility fallback* rather than through the shape a run writes. A fixture carries both;
    # the fallback has its own tests below.
    t.score.gate_ran = True
    t.score.compiled = True
    return t


def _usage(**counts: int) -> Usage:
    """One arm's token counts, for the comparisons that need two of them and no run at all.

    The splat is `int`-only by design - every caller passes token counters - while `Usage` also has
    `list`, `bool` and `str` fields, so no signature can describe this helper without either
    widening it to `Any` (losing the one thing it does check) or enumerating the counters twice.
    The ignore is narrow and names the reason rather than silencing the call site wholesale.
    """
    return Usage(**counts)  # type: ignore[arg-type]  # int-only by design; see the docstring


# --- the overrides the harness applies to the product's configuration -------


def test_the_harness_forces_implementation_on_and_it_is_an_override() -> None:
    """Arm X must write code, whatever the ambient environment or the config file says.

    Asserted in both directions on purpose. The pipeline's own default is checked in the same test
    so that the assertion is "the harness overrides this", not merely "this happens to be true":
    if `DEFAULT_IMPLEMENT_CODE` ever became True, the second half fails and someone has to decide
    whether the override is still needed, rather than the harness quietly relying on a default it
    does not control.
    """
    from autonomous_agent.config import Settings

    hostile = {**_MIN_ENV, "AA_IMPLEMENT_CODE": "0"}
    assert arm_x_settings(Path("/tmp/runs"), Path("/tmp/artifacts"), hostile).implement_code is True
    assert (
        Settings.from_env(hostile).implement_code is False
    ), "the product no longer defaults to plan-only; re-read why arm_x_settings overrides it"


def test_arm_x_settings_runs_the_graph_under_the_harness_budget() -> None:
    """The fourth override: the graph's budget is the harness's arm-X budget, so the
    product's clock (8,700 s) still fires 300 s before the harness cap (9,000 s); an operator's
    explicit `AA_EXECUTION_TIMEOUT` wins for both."""
    from autonomous_agent.harness.abx_harness import ARM_X_EXECUTION_BUDGET_S, EXECUTION_TIMEOUT_ENV

    settings = arm_x_settings(Path("/tmp/runs"), Path("/tmp/artifacts"), dict(_MIN_ENV))
    assert settings.execution_timeout_seconds == ARM_X_EXECUTION_BUDGET_S == 8700
    raised = {**_MIN_ENV, EXECUTION_TIMEOUT_ENV: "7200"}
    assert (
        arm_x_settings(Path("/tmp/runs"), Path("/tmp/artifacts"), raised).execution_timeout_seconds
        == 7200
    )


def test_arm_x_settings_runs_the_graph_under_the_trial_cap() -> None:
    """An explicit per-trial cap derives the budget the graph runs under.

    `run_arm_x` passes its `timeout_s` as `cap_s`; the budget is the cap minus the harness overhead
    allowance, so the product's clock still fires 300 s before the cap when `--agent-timeout` is given.
    The operator's own `AA_EXECUTION_TIMEOUT` wins; no cap keeps the default figures."""
    from autonomous_agent.harness.abx_harness import (
        ARM_X_OVERHEAD_ALLOWANCE_S,
        EXECUTION_TIMEOUT_ENV,
    )

    capped = arm_x_settings(Path("/tmp/runs"), Path("/tmp/artifacts"), dict(_MIN_ENV), cap_s=28_800)
    assert capped.execution_timeout_seconds == 28_800 - ARM_X_OVERHEAD_ALLOWANCE_S == 28_500
    raised = {**_MIN_ENV, EXECUTION_TIMEOUT_ENV: "7200"}
    assert (
        arm_x_settings(
            Path("/tmp/runs"), Path("/tmp/artifacts"), raised, cap_s=28_800
        ).execution_timeout_seconds
        == 7200
    )


def test_arm_x_settings_defaults_the_sandbox_to_the_gate_image() -> None:
    """The fifth override: with neither sandbox setting in the environment or the
    toml, arm X builds in the gate's image, so the Executer builds under the JDK the gate scores under
    and a bare launch is not refused for a missing image.
    Asserted in both directions, as the `implement_code` override is: the product's own default
    stays `None` - a plain `autonomous-agent run` is not the benchmark and still refuses an implementing
    run with no sandbox - so if it ever moves, someone decides whether this override is still needed.
    """
    from autonomous_agent.config import Settings
    from autonomous_agent.harness.maven import MAVEN_IMAGE

    settings = arm_x_settings(Path("/tmp/runs"), Path("/tmp/artifacts"), dict(_MIN_ENV))
    assert settings.sandbox_image == MAVEN_IMAGE == "maven:3.9.9-amazoncorretto-21"
    assert settings.sandbox_container is None
    assert (
        Settings.from_env(dict(_MIN_ENV)).sandbox_image is None
    ), "the product now defaults the sandbox image; re-read why arm_x_settings defaults it"


def test_arm_x_settings_keeps_an_operators_sandbox_image(tmp_path: Path) -> None:
    """An operator's image wins over the default - from the environment or from the toml, because
    `Settings.sandbox_image` is two-source and the decision is taken on the resolved `Settings`."""
    from autonomous_agent.config import CONFIG_PATH_ENV, SANDBOX_IMAGE_ENV

    from_env = arm_x_settings(
        Path("/tmp/runs"),
        Path("/tmp/artifacts"),
        {**_MIN_ENV, SANDBOX_IMAGE_ENV: "maven:3.9-eclipse-temurin-21"},
    )
    assert from_env.sandbox_image == "maven:3.9-eclipse-temurin-21"
    toml = tmp_path / "autonomous_agent.toml"
    toml.write_text('sandbox_image = "maven:3.8-openjdk-8"\n', encoding="utf-8")
    from_file = arm_x_settings(
        Path("/tmp/runs"), Path("/tmp/artifacts"), {**_MIN_ENV, CONFIG_PATH_ENV: str(toml)}
    )
    assert from_file.sandbox_image == "maven:3.8-openjdk-8"


def test_arm_x_settings_keeps_an_operators_sandbox_container(tmp_path: Path) -> None:
    """A container wins too, and no image is written beside it: `sandbox_container` wins over
    `sandbox_image` in the product, so a default image next to an operator's container would be
    dead configuration that misdescribes the attach path as the mount path."""
    from autonomous_agent.config import CONFIG_PATH_ENV, SANDBOX_CONTAINER_ENV

    from_env = arm_x_settings(
        Path("/tmp/runs"), Path("/tmp/artifacts"), {**_MIN_ENV, SANDBOX_CONTAINER_ENV: "aa-sandbox"}
    )
    assert from_env.sandbox_container == "aa-sandbox" and from_env.sandbox_image is None
    toml = tmp_path / "autonomous_agent.toml"
    toml.write_text('sandbox_container = "aa-executer"\n', encoding="utf-8")
    from_file = arm_x_settings(
        Path("/tmp/runs"), Path("/tmp/artifacts"), {**_MIN_ENV, CONFIG_PATH_ENV: str(toml)}
    )
    assert from_file.sandbox_container == "aa-executer" and from_file.sandbox_image is None


def test_the_recorded_sandbox_image_is_what_arm_x_resolves_to() -> None:
    """`run-meta.json`'s `sandbox_image` is the image `arm_x_settings` would
    resolve: the operator's when set, the gate's image when neither setting is present, `None` on the
    attach path (a container has no image of the trial's choosing) and `None` when Settings cannot
    resolve - `pipeline_settings_refusal` owns that verdict, and a record must not guess."""
    from autonomous_agent.config import CONFIG_PATH_ENV, SANDBOX_CONTAINER_ENV, SANDBOX_IMAGE_ENV
    from autonomous_agent.harness.abx_harness import arm_x_sandbox_image
    from autonomous_agent.harness.maven import MAVEN_IMAGE

    assert arm_x_sandbox_image(dict(_MIN_ENV)) == MAVEN_IMAGE
    assert arm_x_sandbox_image({**_MIN_ENV, SANDBOX_IMAGE_ENV: "img"}) == "img"
    assert arm_x_sandbox_image({**_MIN_ENV, SANDBOX_CONTAINER_ENV: "box"}) is None
    assert arm_x_sandbox_image({CONFIG_PATH_ENV: "/nonexistent/aa-188.toml"}) is None


def test_both_output_roots_are_the_harnesss_own() -> None:
    """The two directories a trial writes to are the harness's to choose, not the shell's."""
    env = {**_MIN_ENV, "AA_RUNS_DIR": "/somewhere/else", "AA_ARTIFACTS_DIR": "/somewhere/else"}
    settings = arm_x_settings(Path("/tmp/runs"), Path("/tmp/artifacts"), env)
    assert settings.runs_dir == Path("/tmp/runs")
    assert settings.artifacts_dir == Path("/tmp/artifacts")


# --- plan-only is not comparable, and must not be aggregated ----------------


def test_a_plan_only_arm_x_trial_is_excluded_from_scoring_and_reported() -> None:
    """The whole point: a plan cannot be scored against an implementation.

    A plan-only trial completes (`status == "ok"`) and leaves no diff, so it must not be
    averaged in as a real 0, and the summary names the cause.
    """
    trials = [
        _trial("b", 1, touched=["ts-order-service"]),
        _trial("x", 1, implement_code=False),
    ]
    out = summarise(trials)

    assert out["x"]["trials"] == 0, "a plan-only trial must not be scored"
    plan_only = out["x"]["plan_only"]
    assert plan_only["n"] == 1
    assert plan_only["excluded_from_scoring"] == 1
    assert plan_only["with_scoreable_diff"] == 0
    assert "implement_code=false" in plan_only["not_comparable"]
    # The trial is still visible as attempted and as `ok`: excluded from the ratios, not erased.
    assert out["x"]["trials_attempted"] == 1
    assert out["x"]["by_status"] == {"ok": 1}
    # Arm B has no such switch, so it gets no block at all rather than a zeroed one.
    assert "plan_only" not in out["b"]
    assert out["b"]["trials"] == 1


def test_an_implementing_arm_x_is_scored_normally_and_carries_no_plan_only_block() -> None:
    """The normal case. The guard must be invisible when it does not apply."""
    out = summarise([_trial("x", 1, touched=["ts-order-service"]), _trial("x", 2)])
    assert out["x"]["trials"] == 2
    assert "plan_only" not in out["x"]


def test_a_journal_that_predates_the_flag_is_still_scored() -> None:
    """`implement_code is None` means "not recorded", which is not the same claim as `False`.

    A journal row may carry no such key. Treating those rows as plan-only would
    unscore them; treating them as implementing is correct, because a pipeline
    that records nothing about the switch wrote code.
    """
    out = summarise([_trial("x", 1, implement_code=None, touched=["ts-order-service"])])
    assert out["x"]["trials"] == 1
    assert "plan_only" not in out["x"]


def test_the_trial_log_line_says_plan_only() -> None:
    """The operator sees it while the run is still going, not only in the final summary."""
    m = Metrics()
    m.implement_code = False
    assert "PLAN ONLY" in token_log_line("t", "x", 1, m)
    m.implement_code = True
    assert "PLAN ONLY" not in token_log_line("t", "x", 1, m)


# --- the metrics the pipeline's shape decides ----------------------------------


def test_review_iterations_is_gone_rather_than_zeroed() -> None:
    """There is no review loop, so there is no number to report.

    A field that always reads 0 is worse than an absent one: a reader takes it for a measurement.
    This asserts absence from the dataclass *and* from the serialised form, because the journal is
    what a later report is written from.
    """
    assert "review_iterations" not in {f.name for f in dataclasses.fields(Metrics)}
    assert "review_iterations" not in Metrics().as_dict()


def test_a_recorded_journal_row_still_loads_and_its_review_count_is_dropped() -> None:
    """Backwards compatibility in exactly one direction: stored files must load, not round-trip.

    A recorded `trials.jsonl` may carry `review_iterations`, and `test_accounting.py`
    reads one that does. Ignoring the key is deliberate - there is nothing to migrate it to.
    """
    recorded = {
        "wall_clock_s": 285.8,
        "usage": {"input_tokens": 658, "output_tokens": 12628},
        "developer_invocations": 3,
        "review_iterations": 2,
        "stories_planned": 4,
    }
    m = Metrics.from_dict(recorded)
    assert m.developer_invocations == 3
    assert m.stories_planned == 4
    assert m.implement_code is None, "an old row cannot claim anything about implementation"
    assert "review_iterations" not in m.as_dict()


def test_the_new_structural_metrics_round_trip() -> None:
    """`as_dict` -> `from_dict` is where a field is silently lost."""
    m = Metrics(
        tasks_planned=7,
        stories_planned=3,
        implement_code=True,
        guidance_by_role={"business": "lorekeeper", "developer": "steering-file"},
    )
    back = Metrics.from_dict(m.as_dict())
    assert back.tasks_planned == 7
    assert back.stories_planned == 3
    assert back.implement_code is True
    assert back.guidance_by_role == {"business": "lorekeeper", "developer": "steering-file"}


# --- names this module restates and must not drift from ---------------------


def test_the_node_role_map_covers_exactly_the_pipelines_roles() -> None:
    """Every role that spends tokens is attributable, and no gate is.

    `usage_by_role` silently drops a node id it does not know, so a renamed node does not fail -
    it just stops being counted, and arm X looks cheaper. That is the failure this pins. The
    reverse direction matters too: a deterministic gate in this map would attribute its (absent)
    usage to a role and hide the anomaly of a gate reporting tokens at all.
    """
    from autonomous_agent.config import INTEGRATION_LABEL, ROLE_TIERS, role_family
    from autonomous_agent.nodes.integration import INTEGRATION_NODE

    # The build stage is the Developer's integration pass - node `integration`,
    # attributed to `developer[integration]`, which folds to the Developer - so the values fold through
    # `role_family` to the roles; the `executer` entry stays for `GraphResult`s recorded under that name.
    assert {role_family(role) for role in NODE_TO_ROLE.values()} <= set(ROLE_TIERS) | {"executer"}
    assert set(ROLE_TIERS) - {"executer"} <= {role_family(r) for r in NODE_TO_ROLE.values()}
    assert NODE_TO_ROLE[INTEGRATION_NODE] == INTEGRATION_LABEL
    # Every other node id *is* its role id.
    assert all(node == role for node, role in NODE_TO_ROLE.items() if node != INTEGRATION_NODE)
    for gate in ("req_gate", "design_gate", "task_gate", "run_report", "escalate"):
        assert gate not in NODE_TO_ROLE


def test_the_per_role_model_env_vars_match_the_pipelines_roles() -> None:
    """A role missing here silently runs on the config file instead of the benchmark's model.

    That is a confound rather than a crash: arm B on Opus 5 against an arm X on a
    mixed tier makes any cost delta a measurement of model choice.
    """
    from autonomous_agent.config import ROLE_TIERS

    assert set(_ARM_X_MODEL_ROLES) == {role.upper() for role in ROLE_TIERS}


# --- reading the run's own record -------------------------------------------


def _write_trace(run_dir: Path, events: list[dict[str, Any]]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def test_guidance_provenance_is_read_from_the_trace(tmp_path: Path) -> None:
    """Which roles found guidance in Lorekeeper and which fell back to the steering file."""
    _write_trace(
        tmp_path,
        [
            {"node": "req_gate", "phase": "exit", "status": "validated"},
            {"node": "guidance", "phase": "exit", "role": "business", "fallback_used": False},
            {
                "node": "guidance",
                "phase": "exit",
                "role": "architect_design",
                "fallback_used": True,
            },
            {"node": "guidance", "phase": "exit", "role": "developer"},
        ],
    )
    assert _guidance_by_role({"run_dir": str(tmp_path)}) == {
        "business": "lorekeeper",
        "architect_design": "steering-file",
        # An event that reached the trace without saying which. Not merged with either answer.
        "developer": "unrecorded",
    }


def test_a_role_that_never_reached_its_gate_is_absent_rather_than_defaulted(tmp_path: Path) -> None:
    """Absence is a third state, and it is the one a halted run produces."""
    _write_trace(
        tmp_path,
        [{"node": "guidance", "phase": "exit", "role": "business", "fallback_used": False}],
    )
    assert _guidance_by_role({"run_dir": str(tmp_path)}) == {"business": "lorekeeper"}


def test_guidance_provenance_never_raises(tmp_path: Path) -> None:
    """It runs after a paid trial: a broken trace may cost this metric and nothing else."""
    assert _guidance_by_role({}) == {}
    assert _guidance_by_role({"run_dir": str(tmp_path / "does-not-exist")}) == {}
    (tmp_path / "trace.jsonl").write_text("not json\n\n{}\n[]\n")
    assert _guidance_by_role({"run_dir": str(tmp_path)}) == {}


def test_evidence_is_read_from_the_designs_stories(tmp_path: Path) -> None:
    """`integration_points` sits on each story, and reading only the top level returns [].

    An empty `evidence_cited` reads as "the architect cited nothing", so a harness looking in the
    wrong place is indistinguishable from a design that named no component.
    """
    (tmp_path / "design.json").write_text(
        json.dumps(
            {
                "markdown": "# design",
                "stories": [
                    {
                        "id": "S1",
                        "integration_points": [
                            {"evidence": "repo@main::A.f"},
                            {"evidence": "repo@main::B.g"},
                        ],
                    },
                    # The same component cited twice is one claim, not two.
                    {"id": "S2", "integration_points": [{"evidence": "repo@main::A.f"}]},
                ],
            }
        )
    )
    assert _evidence_from_run(tmp_path) == ["repo@main::A.f", "repo@main::B.g"]


def test_evidence_still_reads_a_design_written_by_the_older_pipeline(tmp_path: Path) -> None:
    """A recorded run may hold `integration_points` at the top level."""
    (tmp_path / "design.json").write_text(
        json.dumps({"integration_points": [{"evidence": "repo@main::Old.h"}]})
    )
    assert _evidence_from_run(tmp_path) == ["repo@main::Old.h"]


def test_evidence_survives_an_unreadable_or_absent_design(tmp_path: Path) -> None:
    """Descriptive metric, live run: it must never abort a trial that has been paid for."""
    assert _evidence_from_run(tmp_path) == []
    (tmp_path / "design.json").write_text("{not json")
    assert _evidence_from_run(tmp_path) == []
    (tmp_path / "design.json").write_text('"a string, not an object"')
    assert _evidence_from_run(tmp_path) == []


# --- auditing arm X's counters against an independent recount ---------------
#
# A classifier that tests for arm B's `mcp__` tool-name convention leaves arm X's
# `mcp_calls_executed` structurally 0, with no second record to contradict it. These tests pin
# the detector, not the classifier - a recount that disagrees with the live counters must be
# visible whatever the cause, and must cost nothing when it does.


def _instrumented_ledger(**counts: int) -> dict[str, Any]:
    """A ledger shaped exactly as `RoleActivityRecorder` leaves one: `{role: {counter: n}}`.

    Uses the recorder's own ledger vocabulary (`tool_calls_attempted`, `model_calls`), not
    `Metrics`', because `activity_totals` is what translates between the two - and if that
    translation is what breaks, a fixture written in the destination vocabulary would hide it.
    """
    return {"run_dir": "/nonexistent", "activity_by_role": {"business": dict(counts)}}


#: The live counters `_instrumented_ledger` above produces, in `Metrics`' vocabulary: 9 attempts,
#: 8 completions (so one denial), 5 Lorekeeper calls, 1 failed, 4 model calls.
_LIVE = {
    "tool_calls": 8,
    "denied_tool_calls": 1,
    "mcp_calls_executed": 5,
    "mcp_calls_failed": 1,
    "turns": 4,
}
_BUSY_LEDGER = _instrumented_ledger(
    tool_calls_attempted=9, tool_calls=8, mcp_calls_executed=5, mcp_calls_failed=1, model_calls=4
)


def test_the_audited_counters_are_exactly_the_ones_the_harness_publishes() -> None:
    """`AUDITED_COUNTERS` restates five field names, so a rename must fail here.

    An audit over a counter nobody publishes checks nothing, and a published counter left out of
    the audit is unaudited. `tool_calls_attempted` is deliberately in neither set: it
    is the input to the `denied_tool_calls` subtraction rather than a reported figure, and the
    recount contract does not require it - auditing it would make every trial report a
    disagreement, and an alarm that always fires is one nobody reads.
    """
    fields = {f.name for f in dataclasses.fields(Metrics)}
    assert set(AUDITED_COUNTERS) <= fields
    assert "tool_calls_attempted" not in AUDITED_COUNTERS
    assert "tool_calls_attempted" not in fields


def test_agreement_between_the_live_counters_and_the_recount_is_recorded() -> None:
    """The normal case, and it has to be recorded rather than inferred from silence."""
    audit = _counter_audit(_BUSY_LEDGER, recount=lambda ledger: dict(_LIVE))

    assert audit["audited"] is True
    assert audit["measured"] is True
    assert audit["agrees"] is True
    assert audit["disagreements"] == {}
    # Both records are kept, not just the verdict: a later reader has to be able to re-do the
    # comparison from the journal without re-running anything.
    assert audit["recount"] == _LIVE
    assert audit["live"]["mcp_calls_executed"] == 5
    # ...including the counter that is not audited, so nothing is lost by not comparing it.
    assert audit["live"]["tool_calls_attempted"] == 9
    assert counter_audit_warning("t", "x", 1, audit) == ""


def test_the_h9_shape_is_caught_and_both_values_are_named() -> None:
    """A live counter reading 0 while the per-call record says 5 is the whole point.

    A classifier that cannot match the in-process tool names leaves
    `mcp_calls_executed` structurally incapable of leaving zero. The recount comes from the
    per-call events instead, so the two disagree and the disagreement names both numbers.
    """
    blind = _instrumented_ledger(
        tool_calls_attempted=9, tool_calls=8, mcp_calls_executed=0, model_calls=4
    )
    audit = _counter_audit(blind, recount=lambda ledger: {**_LIVE, "mcp_calls_failed": 0})

    assert audit["agrees"] is False
    # Exactly the one counter, and nothing else: the four that agree must not be swept into the
    # alarm, or the operator cannot see which number is in doubt.
    assert audit["disagreements"] == {"mcp_calls_executed": {"live": 0, "recount": 5}}
    # The live figure is still what the trial recorded. The audit does not overwrite it:
    # "reconciling" the two would remove the evidence of the disagreement.
    assert audit["live"]["mcp_calls_executed"] == 0

    warning = counter_audit_warning("local-validation-v1", "x", 3, audit)
    assert "COUNTER DISAGREEMENT" in warning
    assert "mcp_calls_executed" in warning and "live=0" in warning and "recount=5" in warning
    # Named so the operator can find the trial it belongs to, beside the accounting line.
    assert "[local-validation-v1] arm x trial 3" in warning


def test_a_counter_the_recount_does_not_produce_is_a_disagreement_not_a_zero() -> None:
    """A recount missing a key reads as `null`, not as "it counted none".

    Both are disagreements when the live side has a number, but only one of them is a defect in
    the counter rather than in the recount, and a reader must be able to tell which.
    """
    audit = _counter_audit(_BUSY_LEDGER, recount=lambda ledger: {"tool_calls": 8})
    assert audit["disagreements"]["turns"] == {"live": 4, "recount": None}
    assert "recount=None" in counter_audit_warning("t", "x", 1, audit)


def test_a_disagreement_does_not_raise_and_leaves_the_trial_untouched() -> None:
    """Provenance reports; traceability halts. The trial is paid for and its status stands.

    Asserted on a `Trial` rather than on the dict, because the failure worth preventing is a
    future version that "fixes" a disagreement by downgrading the trial - which would discard a
    paid deliverable over an accounting field.
    """
    t = _trial("x", 1, touched=["ts-order-service"])
    t.counter_audit = _counter_audit(_BUSY_LEDGER, recount=lambda ledger: {**_LIVE, "turns": 99})

    assert t.counter_audit["agrees"] is False
    assert t.status == "ok"
    assert t.metrics.implement_code is True
    # Still scored, and still scored the same way: the audit is beside the measurement, not a
    # judgement on it.
    assert summarise([t])["x"]["trials"] == 1


def test_the_audit_never_raises_when_the_recount_does() -> None:
    """It runs after a paid trial, so a broken recount may cost the audit and nothing else.

    This is also the path taken on a checkout where `activity.recount_from_trace` is absent:
    the import happens inside the audit, so a missing function degrades to `audited: False`
    with the reason attached rather than breaking the harness at import time - including for
    arm B, which needs none of this.
    """

    def boom(ledger: dict[str, Any]) -> dict[str, int]:
        raise RuntimeError("trace.jsonl is half-written")

    audit = _counter_audit(_BUSY_LEDGER, recount=boom)
    assert audit["audited"] is False
    assert "RuntimeError" in audit["detail"] and "half-written" in audit["detail"]

    warning = counter_audit_warning("t", "x", 1, audit)
    assert "NOT AUDITED" in warning and "RuntimeError" in warning


def test_an_uninstrumented_run_is_marked_unmeasured_rather_than_agreeing() -> None:
    """Two empty records do not disagree, and calling that agreement would be an error.

    `activity_totals` returns `{}` - not zeros - for a ledger that never saw a recorder, while
    `recount_from_trace` returns **zeros** for a run with no per-call log. Both spellings mean
    "nothing was instrumented", so neither may read as a disagreement and neither may read as a
    measurement: the zeros on such a trial are an absence of instrumentation rather than an
    observation about the pipeline, and `agrees: true` alone would be taken for evidence that the
    counters are sound. Both spellings are asserted, because the harness does not own which one
    the pipeline returns.
    """

    def _returning(counters: dict[str, int]) -> Any:
        return lambda ledger: dict(counters)

    for empty in ({}, dict.fromkeys(AUDITED_COUNTERS, 0)):
        audit = _counter_audit({"run_dir": "/nonexistent"}, recount=_returning(empty))
        assert audit["audited"] is True
        assert audit["measured"] is False
        assert audit["disagreements"] == {}
        assert "NOT MEASURED" in counter_audit_warning("t", "x", 1, audit)


def test_a_recount_that_counted_calls_the_live_counters_never_saw_is_a_finding() -> None:
    """The other half of the asymmetry, and the one that must never be silenced.

    An uninstrumented ledger against a recount holding real numbers is not "nothing happened" -
    it is the per-call log contradicting the counters outright, with the counter
    missing rather than merely wrong.
    """
    audit = _counter_audit({"run_dir": "/nonexistent"}, recount=lambda ledger: dict(_LIVE))
    assert audit["measured"] is True
    assert audit["agrees"] is False
    assert audit["disagreements"]["mcp_calls_executed"] == {"live": None, "recount": 5}
    assert "COUNTER DISAGREEMENT" in counter_audit_warning("t", "x", 1, audit)


def test_a_trial_with_no_ledger_records_no_audit_and_warns_about_nothing() -> None:
    """A `blocked` trial never got a ledger: there is no record to audit and nothing to say.

    Distinct from an audit that ran and found nothing instrumented, which warns. Also the arm-B
    and dry-run case, where the field is never set at all - a warning there would fire on every
    arm-B trial forever, which is how a real one stops being read.
    """
    assert _counter_audit({}) == {}
    assert counter_audit_warning("t", "b", 1, {}) == ""
    fresh = Trial(task_id="t", arm="b", trial=1, status="ok")
    assert fresh.counter_audit == {}
    assert counter_audit_warning("t", "b", 1, fresh.counter_audit) == ""


def test_the_warning_survives_a_malformed_audit() -> None:
    """It is printed from the journal as well as from memory, so its input is untrusted."""
    assert "unreadable" in counter_audit_warning("t", "x", 1, {"audited": True, "disagreements": 7})


def test_a_trial_carrying_a_counter_audit_round_trips_through_the_journal() -> None:
    """`as_dict` -> JSON -> `from_dict` is where a field is silently lost."""
    t = _trial("x", 2)
    t.counter_audit = _counter_audit(_BUSY_LEDGER, recount=lambda ledger: {**_LIVE, "turns": 99})

    back = Trial.from_dict(json.loads(json.dumps(t.as_dict())))
    assert back.counter_audit == t.counter_audit
    assert back.counter_audit["disagreements"] == {"turns": {"live": 4, "recount": 99}}
    # And the warning is reproducible from the journal alone, which is what makes the audit
    # worth persisting rather than only printing.
    assert "COUNTER DISAGREEMENT" in counter_audit_warning("t", "x", 2, back.counter_audit)


def test_a_journal_row_written_before_the_audit_existed_still_loads() -> None:
    """Backwards compatibility in one direction: stored files must load, not round-trip.

    A recorded `trials.jsonl` row may lack this field, and every one of them is
    read by a resume, a re-summarise, or a report. A required key here would invalidate the
    recorded rows - the same rule `Metrics.from_dict` follows for `review_iterations`.
    """
    # A journal row deliberately without "arm_naming": `from_dict` translates its arm
    # ("b", a legacy pipeline id, loads as "x") and the field under test must survive.
    row = {"task_id": "t", "arm": "b", "trial": 1, "status": "ok", "metrics": {}, "score": {}}
    assert Trial.from_dict(row).counter_audit == {}

    # Skip rather than error when the recorded run is absent: a missing *fixture* is not a
    # failing *assertion*. The read goes through `recorded_runs.pinned_run`, which is
    # what skips; the run id is frozen in `GEN4` and the ten-row claim is exact about it.
    loaded = [Trial.from_dict(row.payload) for row in pinned_run(GEN4[0]).journal_rows()]
    assert len(loaded) == 10
    assert all(t.counter_audit == {} for t in loaded)
    # These rows carry no `arm_naming`, so their legacy arm ids
    # ("a"/"b" on disk) are translated on load ("a" -> "b", "b" -> "x") and stamped as legacy.
    assert {t.arm for t in loaded} <= {"b", "x"}
    assert all(t.arm_naming == LEGACY_ARM_NAMING for t in loaded)


# --- legacy arm ids: journals without `arm_naming` load under the current ids --------
#
# Such journals store `"arm": "0"|"a"|"b"` and those values COLLIDE with the current vocabulary - a
# legacy `"a"` is arm B, and a legacy `"b"` is arm X. Stored files must load, not round-trip:
# these three tests hold that in place.


def test_a_pre_rename_journal_row_translates_its_arm_exactly_once() -> None:
    """A row with no `arm_naming` uses the legacy ids, and its letter means something else.

    The objects are the same; only the letters differ (0->a, a->b, b->x). The row is stamped
    `LEGACY_ARM_NAMING` so nothing downstream mistakes it for a current-vocabulary row, and
    `disk_arm` still names the letter the trial's on-disk artifacts (`wt-*`, `diff-*`,
    `stream-*`) were written under.
    """
    for old, new in (("0", "a"), ("a", "b"), ("b", "x")):
        row = {"task_id": "t", "arm": old, "trial": 1, "status": "ok", "metrics": {}, "score": {}}
        t = Trial.from_dict(row)
        assert t.arm == new, f"pre-rename {old!r} must load as {new!r}"
        assert t.arm_naming == LEGACY_ARM_NAMING
        assert t.disk_arm == old, "artifact names keep the letter they were written with"


def test_a_current_journal_row_loads_verbatim_and_round_trips() -> None:
    """A row carrying `arm_naming` is loaded as written, which is what makes reloads idempotent."""
    t = _trial("x", 1)
    assert t.arm_naming == ARM_NAMING
    assert t.disk_arm == "x", "a current row's artifacts are under its own letter"
    payload = json.loads(json.dumps(t.as_dict()))
    assert payload["arm_naming"] == ARM_NAMING, "every row written now records its vocabulary"
    back = Trial.from_dict(payload)
    assert back.arm == "x" and back.arm_naming == ARM_NAMING


def test_a_translated_row_reserialised_is_never_translated_twice() -> None:
    """The collision case. A re-saved legacy row carries the key, so a second load must keep the
    once-translated letter rather than walking it another step along the map."""
    legacy = {"task_id": "t", "arm": "a", "trial": 1, "status": "ok", "metrics": {}, "score": {}}
    once = Trial.from_dict(legacy)
    assert once.arm == "b"
    again = Trial.from_dict(json.loads(json.dumps(once.as_dict())))
    assert again.arm == "b", "translated twice: a re-saved legacy row walked b -> x"
    assert again.arm_naming == LEGACY_ARM_NAMING, "the stamp survives the round trip"
    assert again.disk_arm == "a", "and it still names the on-disk letter"


def test_the_audit_defaults_to_the_products_own_recount(tmp_path: Path) -> None:
    """No injected recount means `activity.recount_from_trace`, and nothing else.

    Deliberately asserts only that the wiring resolves and that the audit reports itself as
    having run: the *content* of the recount is `autonomous_agent/activity.py`'s to test
    (`tests/unit/test_activity.py`), and duplicating those assertions here would pin this
    harness to an event shape it does not own.
    """
    activity = pytest.importorskip("autonomous_agent.activity")
    if not hasattr(activity, "recount_from_trace"):
        pytest.skip(
            "activity.recount_from_trace has not landed yet - until it does the audit degrades "
            "to audited=False, which test_the_audit_never_raises_when_the_recount_does covers"
        )
    # The event shape belongs to `autonomous_agent/activity.py`, so it is spelled with that
    # module's own constants: a rename there fails here at import rather than silently recounting
    # nothing.
    _write_trace(
        tmp_path,
        [
            {"node": activity.TRACE_NODE_MODEL, "phase": activity.PHASE_CALL, "role": "business"},
            {"node": activity.TRACE_NODE_TOOL, "phase": activity.PHASE_ATTEMPT, "tool": "abc"},
            {
                "node": activity.TRACE_NODE_TOOL,
                "phase": activity.PHASE_RESULT,
                "tool": "search_code",
                "ok": True,
            },
            # A gate exit sharing the same log. Counting lines rather than matching on
            # `node`/`phase` would inflate the recount and manufacture a disagreement.
            {"node": "req_gate", "phase": "exit", "status": "validated"},
        ],
    )
    audit = _counter_audit({"run_dir": str(tmp_path), "activity_by_role": {}})
    assert audit["audited"] is True, audit.get("detail")
    # One completed tool call, one of them Lorekeeper's, one model call - re-derived from the log
    # by the product's own function, with no counter involved.
    assert audit["recount"]["tool_calls"] == 1
    assert audit["recount"]["mcp_calls_executed"] == 1
    assert audit["recount"]["turns"] == 1
    # An empty `activity_by_role` is an instrumented ledger whose counters are all zero, so this
    # is a live-vs-recount disagreement and the audit says so rather than preferring either.
    assert audit["agrees"] is False
    assert audit["disagreements"]["mcp_calls_executed"] == {"live": 0, "recount": 1}


def test_a_failed_arm_x_trial_still_leaves_a_halt_md(tmp_path: Path) -> None:
    """The pipeline's hard floor holds for a harness that bypasses `run_pipeline`.

    A run that dies on an exception - the Architect's design call lost to Bedrock read timeouts,
    say - must not end in neither `status.md` nor `HALT.md`: a run directory holding
    `requirements.json`, `requirements.md`, `seed.json`, `trace.jsonl` and nothing saying why it
    stopped is the one outcome the requirements document forbids outright.

    `cli._drive_or_halt` writes the halt for every caller that goes through `run_pipeline`, but
    this harness drives `drive()` directly to keep the `GraphResult`, so it bypasses that
    guarantee along with the entry point. `_write_halt` supplies it, and it calls the product's own
    `write_pipeline_halt` rather than formatting a second opinion about what a halt looks like.
    """
    from autonomous_agent.harness.abx_harness import _write_halt

    ledger: dict[str, Any] = {"run_id": "b-1", "run_dir": str(tmp_path), "implement_code": True}
    _write_halt(ledger, RuntimeError("Read timed out."))

    halt = (tmp_path / "HALT.md").read_text()
    assert "pipeline_error" in halt
    assert "RuntimeError" in halt and "Read timed out." in halt
    # The trace gets the same event the product records, so a reader joining on `trace.jsonl`
    # sees the halt whether the run was driven by the CLI or by this harness.
    assert '"reason": "pipeline_error"' in (tmp_path / "trace.jsonl").read_text()


def test_a_trial_the_harness_stopped_is_not_called_a_defect_in_the_pipeline(tmp_path: Path) -> None:
    """The harness's own cap firing is a cancellation, not a pipeline defect.

    `write_pipeline_halt`'s prose calls what it reports "unhandled" and "a defect in the pipeline
    or an infrastructure failure". On this path a `TimeoutError` is *this harness* stopping the
    trial — nothing else here raises one — so that is the wrong document, and because the harness
    drives `drive()` rather than `run_pipeline`, `cli._drive_or_halt`'s cancellation branch never
    runs here: `_write_halt` is what routes a timeout to the cancellation halt.

    The journal reads `status: "timeout"`, `exceeded Ns`; this is about the document the trial
    leaves behind for a human.
    """
    from autonomous_agent.harness.abx_harness import _write_halt
    from autonomous_agent.nodes.terminal import RUN_CANCELLED

    ledger: dict[str, Any] = {"run_id": "b-2", "run_dir": str(tmp_path), "implement_code": True}
    _write_halt(ledger, TimeoutError("the harness stopped this trial after 3900s"))

    halt = (tmp_path / "HALT.md").read_text()
    assert f"# Run halted — {RUN_CANCELLED}" in halt
    assert "pipeline_error" not in halt, "nobody claimed this was the pipeline's fault"
    assert "a defect in the pipeline" not in halt
    assert "cancelled from outside" in halt
    assert "the harness stopped this trial after 3900s" in halt, "the cap is still quoted"
    trace = (tmp_path / "trace.jsonl").read_text()
    assert f'"reason": "{RUN_CANCELLED}"' in trace
    assert '"halt": "written"' in trace


def test_a_cap_that_fires_after_the_report_does_not_put_a_second_document_beside_it(
    tmp_path: Path,
) -> None:
    """The other half `write_cancellation_halt` brings: it declines rather than overwrites.

    A cap firing in the window after `run_report` has written `status.md` must not leave **two**
    terminal artifacts in one run directory — `abx_benchmark.py` reports the first one it finds.
    A run that already reported keeps its report; the cancellation goes to the trace, where it is
    not competing with a true document.
    """
    from autonomous_agent.harness.abx_harness import _write_halt

    ledger: dict[str, Any] = {"run_id": "b-3", "run_dir": str(tmp_path), "implement_code": True}
    report = "# Run status — `b-3`\n\nthis trial finished before the cap fired\n"
    (tmp_path / "status.md").write_text(report)

    _write_halt(ledger, TimeoutError("the harness stopped this trial after 3900s"))

    assert not (tmp_path / "HALT.md").exists()
    assert (tmp_path / "status.md").read_text() == report
    assert '"halt": "declined"' in (tmp_path / "trace.jsonl").read_text()


def test_writing_the_halt_never_costs_a_paid_trial(tmp_path: Path) -> None:
    """A failed write about a failure must not become the failure.

    `_write_halt` runs on the one path where a trial has already been paid for and has already
    gone wrong, so it swallows its own errors exactly as `_write_execution_manifest` does. Here the
    ledger has no `run_dir` at all, which is the shape a `blocked` trial returns.
    """
    from autonomous_agent.harness.abx_harness import _write_halt

    _write_halt({}, RuntimeError("boom"))


# --- the Executer's container: whose it is, and what a trial says about it ----
#
# `build_sandbox` creates one container per run with the workspace bind-mounted, so arm X's
# Executer builds the code the Developer has just written, and `cli.py` owns that lifetime.
# This harness deliberately bypasses `cli.py` (it drives `drive()` to keep the
# `GraphResult`), so it owes the same ownership, and these tests are what say it discharges it.
#
# The lifecycle is the injected seam, exactly as `cli._sandbox_lifecycle` is for the product's own
# tests: nothing here needs a container runtime, an image or a daemon.


def test_arm_x_builds_its_roles_as_the_parity_variant(
    tmp_path: Path, stubbed_pipeline: _Recorder
) -> None:
    """Every arm-X trial widens the roles to the agent arms' surface.

    Two kwargs, both asserted here because both are the variant: `lorekeeper_full_scope=True`
    (every role sees the whole advertised server, as `mcp__lorekeeper` grants the agent arms) and
    one injected `git_fetch` tool (their `Bash(git clone:*)`/`Bash(git ls-remote:*)`), closed over
    a scratch directory OUTSIDE the worktree - a clone inside it would be diffed and scored as
    authored work. A report over such a run must say arm X ran a variant of the product.
    """
    rec = stubbed_pipeline
    _one_arm_x(tmp_path, rec, require_sandbox=False)
    (kwargs,) = rec.build_roles
    assert kwargs["lorekeeper_full_scope"] is True
    assert (
        kwargs["authority_edits"] is True
    ), "the acceptEdits parity: every host-side role edits inside the workspace jail"
    assert (
        kwargs["soft_guardrails"] is True
    ), "the b1 lesson: a jail refusal costs the role a turn, not the trial"
    names = {getattr(t, "tool_name", getattr(t, "name", "")) for t in kwargs["extra_role_tools"]}
    assert names == {
        "git_fetch",
        "bash",
    }, "the parity pair: the scoped fetch and, since the fourth decision, the blanket shell"
    scratch = tmp_path / "wt" / ".parity-scratch"
    assert scratch.is_dir(), (
        "the b1 lesson: the scratch lives INSIDE the worktree so the file_editor jail can "
        "reach what git_fetch lands there; the git exclude keeps it out of the score"
    )


@pytest.mark.parametrize(
    ("env", "expected"),
    [({"AA_FAN_OUT_DEVELOPERS": "false"}, False), ({}, True)],
    ids=["fan-out pinned off", "fan-out default"],
)
def test_an_arm_x_trial_records_whether_the_developer_fanned_out(
    tmp_path: Path,
    stubbed_pipeline: _Recorder,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    expected: bool,
) -> None:
    """The configuration a figure has to be quoted with, recorded per trial.

    `Trial` carries `layout` and `sandbox` because each changes what a
    number means; `fan_out_developers` changes what the *Developer* is - one Agent or one per story.
    It is recorded here rather than read
    back from the ledger, because the product does not write it: the fan-out leaves
    `ledger["developer_fan_out"]` only when it actually fans out, so absence there cannot tell "off"
    from "on and lost before it recorded". This is what the harness *configured*, which is the
    question a control arm needs answered.

    Read from `Settings`, not from the environment, so a value the product would refuse never reads
    as a quiet `False` here. The product's default is on (`DEFAULT_FAN_OUT_DEVELOPERS = True`), so
    an unpinned trial records `True` and the explicit `false` is the control: the harness records
    what `Settings` resolved, whatever the default is.
    """
    monkeypatch.delenv("AA_FAN_OUT_DEVELOPERS", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    metrics = _one_arm_x(tmp_path, stubbed_pipeline)[0]
    assert metrics.fan_out_developers is expected


# --- the fan-out's own completeness record, captured from the ledger ---------
#
# `Metrics.fan_out_developers` above says the harness *configured* a fan-out. It cannot say which
# stories that fan-out delivered. The harness drives `drive()` rather than `run_pipeline`, so no
# `ledger.json` is written, and `ledger[LEDGER_FAN_OUT]` - the only per-story account of the
# fan-out's own completeness - would die with the process. These tests are what say the record
# reaches `trials.jsonl`.


def _fan_out(**over: Any) -> dict[str, Any]:
    """A fan-out record shaped like the product's, i.e. `DevPool._record`'s own keys.

    Hand-written rather than produced by running a `DevPool`: what these tests are about is that the
    harness copies whatever is under the key *without an opinion*, so the fixture deliberately holds
    fields the harness has no name for (`wave_limit`, `proposed_wave`, `overlaps`) beside the ones a
    report quotes.
    """
    record: dict[str, Any] = {
        FAN_OUT_COMPLETE: False,
        "assigned": {"developer[S1]": ["S1"], "developer[S2]": ["S2"]},
        "declared": 3,
        "produced": ["S1"],
        "missing": {"S2": "GuardrailViolation: file_editor outside the jail"},
        "wave": ["S1", "S2"],
        "tail": [],
        "wave_limit": 5,
        "proposed_wave": ["S1", "S2"],
        "overlaps": [["S1", "S2"]],
        "findings": ["S2 produced no plan", "1 story is in no slice"],
    }
    record.update(over)
    return record


def _arm_x_with_fan_out_record(
    tmp_path: Path,
    rec: _Recorder,
    monkeypatch: pytest.MonkeyPatch,
    record: Any,
) -> tuple[Any, ...]:
    """One arm-X trial whose graph writes `record` into the ledger, as `DevPool` does.

    Patched on `autonomous_agent.cli` for the reason `stubbed_pipeline` states - `run_arm_x` imports
    `drive` inside itself, so this exercises the real import path. It replaces the fixture's own
    stand-in rather than undoing it: `monkeypatch.undo()` here would unwind the *fixture's* patches
    too (same `MonkeyPatch` instance) and spawn a real Lorekeeper subprocess in a hermetic suite.
    """
    import autonomous_agent.cli as cli_mod

    async def _drive(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        ledger[LEDGER_FAN_OUT] = record

    monkeypatch.setattr(cli_mod, "drive", _drive)
    return _one_arm_x(tmp_path, rec)


def test_an_arm_x_trial_carries_the_fan_outs_completeness_record(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record in the ledger reaches the journal row.

    Read off the ledger `run_arm_x` returns rather than threaded out of it, exactly as
    `counter_audit` is and for the same reason - the ledger is the run's own record.
    """
    record = _fan_out()
    ledger = _arm_x_with_fan_out_record(tmp_path, stubbed_pipeline, monkeypatch, record)[1]

    assert ledger[LEDGER_FAN_OUT] is record, "the ledger must carry it out of `run_arm_x`"
    captured = _fan_out_record(ledger)
    assert captured == record
    assert captured[FAN_OUT_COMPLETE] is False
    assert captured["missing"] == {"S2": "GuardrailViolation: file_editor outside the jail"}


def test_the_captured_fan_out_record_is_a_copy_and_not_the_ledgers_own_object(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Copied as data, nested lists included, so nothing downstream can edit the run's record."""
    record = _fan_out()
    ledger = _arm_x_with_fan_out_record(tmp_path, stubbed_pipeline, monkeypatch, record)[1]

    captured = _fan_out_record(ledger)
    captured["findings"].append("written by the harness")

    assert record["findings"] == ["S2 produced no plan", "1 story is in no slice"]


def test_the_record_is_copied_verbatim_including_the_fields_the_harness_has_no_opinion_about() -> (
    None
):
    """No reshaping and no re-keying: the report's author decides what a field means, not this file.

    `wave_limit` is `dev_pool.WAVE_LIMIT`, which is a module constant the harness cannot configure,
    and `findings` is free prose. Both are asserted here because a reader who has to correct for the
    instrument's interpretation has lost the measurement.
    """
    record = _fan_out(wave_limit=5, findings=["exactly this string, unedited"])

    captured = _fan_out_record({LEDGER_FAN_OUT: record})

    assert captured == record
    assert set(captured) == set(record), "no key added, none dropped"
    assert captured["wave_limit"] == 5
    assert captured["findings"] == ["exactly this string, unedited"]
    assert captured["overlaps"] == [["S1", "S2"]], "nested lists survive as lists"


def test_a_trial_with_the_fan_out_off_carries_no_record_rather_than_a_dict_of_nulls(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`{}` is "the product wrote no record", which is what a default run means.

    A dict of nulls would be the harness measuring an absence it never looked for - the distinction
    `sandbox` (`SANDBOX_UNRECORDED` vs `SANDBOX_NONE`) and `counter_audit` (`{}` vs
    `measured: False`) already make. Asserted beside a trial that *has* a record so that the two
    stay distinguishable in the journal, which is the whole point.
    """
    monkeypatch.delenv("AA_FAN_OUT_DEVELOPERS", raising=False)
    off = _one_arm_x(tmp_path, stubbed_pipeline)[1]

    assert LEDGER_FAN_OUT not in off, "a default run's graph writes no record"
    assert _fan_out_record(off) == {}
    assert _fan_out_record(off) != _fan_out_record({LEDGER_FAN_OUT: _fan_out()})


def test_a_ledger_missing_the_key_entirely_does_not_raise() -> None:
    """Every non-fan-out trial takes this path, and an empty ledger is what a `blocked` trial has."""
    assert _fan_out_record({}) == {}
    assert _fan_out_record({"run_dir": "/nonexistent", "task_ids": []}) == {}


@pytest.mark.parametrize(
    "value",
    ["not a mapping", 7, [{"complete": True}], None],
    ids=["str", "int", "list", "null"],
)
def test_a_malformed_value_under_the_key_does_not_raise_and_does_not_corrupt_the_trial(
    value: Any,
) -> None:
    """A record the harness cannot read is a finding about the record, not a lost trial.

    It reads back as `captured: False` with the type attached rather than as `{}`, because `{}`
    already means "no fan-out ran" and reusing it would make a broken record indistinguishable from
    a default run. `captured` is a key `DevPool._record` never writes, so a reader can tell the two
    apart without knowing this file - the same discipline as `counter_audit`'s `audited: False`.
    """
    captured = _fan_out_record({LEDGER_FAN_OUT: value})

    assert captured["captured"] is False
    assert type(value).__name__ in captured["detail"]
    assert FAN_OUT_COMPLETE not in captured, "it must never read as a completeness claim"
    # And a trial carrying it is still a journal row: JSON-serialisable and round-tripping.
    t = _trial("x", 1)
    t.developer_fan_out = captured
    assert Trial.from_dict(json.loads(json.dumps(t.as_dict()))).developer_fan_out == captured


def test_a_trial_carrying_a_fan_out_record_round_trips_through_the_journal() -> None:
    """`as_dict` -> JSON -> `from_dict` is where a field is silently lost.

    The nested containers are the half that a `dict(...)` shallow copy or a flattening `as_dict`
    would drop, and they are where the per-story attribution lives.
    """
    t = _trial("x", 2)
    t.developer_fan_out = _fan_out_record({LEDGER_FAN_OUT: _fan_out()})

    back = Trial.from_dict(json.loads(json.dumps(t.as_dict())))

    assert back.developer_fan_out == t.developer_fan_out
    assert back.developer_fan_out["assigned"] == {"developer[S1]": ["S1"], "developer[S2]": ["S2"]}
    assert back.developer_fan_out["missing"]["S2"].startswith("GuardrailViolation")
    assert back.developer_fan_out["findings"] == [
        "S2 produced no plan",
        "1 story is in no slice",
    ]


def test_a_journal_row_written_before_the_fan_out_record_still_loads() -> None:
    """Stored files must load, not round-trip - the rule `counter_audit` and `usage_audit` follow.

    A journal row may lack this key, and `{}` there means "this journal could not say", not
    "that trial's fan-out was empty". Nothing migrates.
    """
    # A journal row deliberately without "arm_naming": `from_dict` translates its arm
    # ("b", a legacy pipeline id, loads as "x") and the field under test must survive.
    row = {"task_id": "t", "arm": "b", "trial": 1, "status": "ok", "metrics": {}, "score": {}}
    assert Trial.from_dict(row).developer_fan_out == {}
    assert Trial(task_id="t", arm="b", trial=1, status="ok").developer_fan_out == {}


def test_reading_the_fan_out_record_can_never_cost_a_paid_trial(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reporting read runs after the money is spent, so a fault in it may cost the read only.

    Forced two ways, because they fail in different places: a ledger whose `get` raises (the read
    itself), and a record holding a value nothing can serialise - which is the one a real ledger
    could reach, since `cli.drive` passes it as `invocation_state` and Strands writes an `Agent` into
    it (see `ledger.ledger_document`). The second is caught here rather than in `append_journal`,
    where it would have cost the trial its whole row; `run_arm_x` still returns a `Metrics` and a
    status. Same discipline as `_counter_audit`, `accounting.token_log_line` and
    `_write_execution_manifest`.
    """

    class _Exploding(dict[str, Any]):
        def get(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("the ledger refused the read")

    assert _fan_out_record(_Exploding())["captured"] is False
    assert "RuntimeError" in _fan_out_record(_Exploding())["detail"]

    class _AnAgentStandIn:
        """Not JSON-serialisable, exactly as the `Agent` a real ledger carries is not."""

    hostile = {"complete": True, "sdk_handle": _AnAgentStandIn()}
    metrics, ledger, status, _reason, _sandbox, _audit = _arm_x_with_fan_out_record(
        tmp_path, stubbed_pipeline, monkeypatch, hostile
    )

    assert isinstance(metrics, Metrics)
    assert status in TRIAL_STATUSES
    assert _fan_out_record(ledger)["captured"] is False


def test_every_arm_x_call_site_captures_the_fan_out_record(tmp_path: Path) -> None:
    """The wiring, not the reader - a read no call site performs captures nothing.

    An AST scan rather than a run, because the two call sites are `run_trial` and
    `run_multirepo_trial`, and reaching either needs a corpus, a git daemon and money. Derived from
    the module's own source for the reason `test_the_journal_status_vocabulary_...` states: a third
    arm-X call site that forgets the capture then fails here rather than producing empty rows.
    """
    import ast

    from autonomous_agent.harness import abx_harness

    def _calls(body: list[ast.stmt]) -> set[str]:
        return {
            node.func.id
            for stmt in body
            for node in ast.walk(stmt)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }

    tree = ast.parse(Path(abx_harness.__file__).read_text())
    drivers = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name != "run_arm_x"
        and "run_arm_x" in _calls(node.body)
    ]

    # The two trial bodies (`run_trial` and `run_multirepo_trial` drive them).
    assert {node.name for node in drivers} == {"_mono_trial_phases", "_multirepo_trial_phases"}
    for node in drivers:
        called = _calls(node.body)
        assert (
            "_fan_out_record" in called
        ), f"{node.name} drives arm X and captures no fan-out record"
        # Beside the audit it is journalled next to, so the two cannot drift apart at one site.
        assert "_counter_audit" in called


# --- the completion flag and the delivery figures ------------------------------------------------


#: The two recorded runs whose delivery figures are pinned, frozen by id. A pinned
#: read of a run this checkout does not hold skips as a missing fixture (`recorded_runs.pinned_run`).
MULTI_COMPANY_RUN = "smoketest-multi-company-v1-20092026T1303"
REWARDS_V2_RUN = "smoketest-rewards-programme-v2-19092026T1736"


def _account(*, built: int, partial: int, not_built: int, tasks_done: int, tasks_total: int) -> Any:
    """A `DeliveryAccount.as_dict()` as `task_gate` writes it to the ledger - the product's own shape,
    built through the product's own type so a field rename there fails here rather than producing a
    fixture the harness reads as "no account"."""
    return DeliveryAccount(
        stories=[StoryVerdict("S-1", BUILT, 1, 1, "")],
        built=built,
        partial=partial,
        not_built=not_built,
        tasks_done=tasks_done,
        tasks_total=tasks_total,
        prefix=True,
        stopped_at="",
        unattributed_tasks=[],
        deviations=0,
    ).as_dict()


def _plan(tmp_path: Path, tasks: list[dict[str, Any]]) -> Path:
    """An arm-X run directory holding a `tasks.json` with exactly these tasks."""
    aa_run = tmp_path / "aa-runs" / "t-x-1"
    aa_run.mkdir(parents=True)
    (aa_run / "tasks.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    return aa_run


def test_complete_and_the_delivery_figures_round_trip_through_the_journal() -> None:
    """`as_dict` -> JSON -> `from_dict` is where a field is silently lost.

    `False` is the value that matters: a round-trip that lost the key would load `None`, and a
    reader could not tell a run that built two of eighteen stories from an agent-arm row.
    """
    t = _trial("x", 1)
    t.complete = False
    t.metrics.stories_built = 2
    t.metrics.stories_partial = 0
    t.metrics.stories_not_built = 16
    t.metrics.tasks_done = 24

    row = json.loads(json.dumps(t.as_dict()))
    # The journal's own key is this module's literal, not the product's ledger key.
    assert row["complete"] is False
    back = Trial.from_dict(row)

    assert back.complete is False
    assert back.metrics.stories_built == 2
    assert back.metrics.stories_partial == 0
    assert back.metrics.stories_not_built == 16
    assert back.metrics.tasks_done == 24

    t.complete = True
    assert Trial.from_dict(json.loads(json.dumps(t.as_dict()))).complete is True


def test_a_journal_row_written_before_complete_existed_loads_as_none_not_false() -> None:
    """Stored files must load, not round-trip - the rule `counter_audit` follows.

    A journal row may lack the flag, and `None` there means "this row cannot say", never
    "that run was incomplete". The four figures follow `implement_code`'s discipline: absent is
    `None`, and a zero is a measurement this row never made.
    """
    row = {"task_id": "t", "arm": "b", "trial": 1, "status": "ok", "metrics": {}, "score": {}}
    loaded = Trial.from_dict(row)
    assert loaded.complete is None
    assert loaded.metrics.stories_built is None
    assert loaded.metrics.stories_partial is None
    assert loaded.metrics.stories_not_built is None
    assert loaded.metrics.tasks_done is None
    # And the same through `Metrics` alone, with every other key present - the four are not
    # defaulted to 0 by a `.get(key, 0)` the way the always-present counters are.
    m = Metrics.from_dict(Metrics().as_dict() | {"tasks_planned": 117})
    assert (m.stories_built, m.stories_partial, m.stories_not_built, m.tasks_done) == (
        None,
        None,
        None,
        None,
    )


def test_an_agent_arm_trial_has_no_completion_flag() -> None:
    """Arms A and B have no plan to be complete against; nothing sets the flag there, so a fresh
    trial and a loaded row both read `None` - not `False`, which would say "measured incomplete"."""
    for arm in (SINGLE_AGENT_ARM, NO_LOREKEEPER_ARM):
        t = _trial(arm, 1)
        assert t.complete is None
        assert t.metrics.stories_built is None
        assert t.metrics.tasks_done is None
        back = Trial.from_dict(json.loads(json.dumps(t.as_dict())))
        assert back.complete is None
        assert back.metrics.stories_not_built is None


def test_completion_is_read_from_the_ledgers_account_when_present(tmp_path: Path) -> None:
    """A run's `ledger["delivery_account"]` is the record; the plan on disk is the fallback.

    The plan beside it is deliberately *complete* so the test can tell which source was read: a
    harness that consulted `tasks.json` first would return `True` here.
    """
    aa_run = _plan(tmp_path, [{"id": "T1", "done": True, "story_ids": ["S-1"]}])
    ledger = {
        DELIVERY_ACCOUNT_KEY: _account(
            built=2, partial=1, not_built=15, tasks_done=24, tasks_total=117
        )
    }

    c = delivery_completion(ledger, aa_run)

    assert isinstance(c, Completion)
    assert c.source == "ledger"
    assert c.complete is False
    assert (c.stories_built, c.stories_partial, c.stories_not_built) == (2, 1, 15)
    assert (c.tasks_done, c.tasks_total) == (24, 117)

    whole = {
        DELIVERY_ACCOUNT_KEY: _account(
            built=18, partial=0, not_built=0, tasks_done=117, tasks_total=117
        )
    }
    assert delivery_completion(whole, None).complete is True
    assert delivery_completion(whole, None).source == "ledger"


def test_completion_falls_back_to_tasks_json_when_the_ledger_has_no_account(tmp_path: Path) -> None:
    """A run without the account: the plan's own ticks are the record there.

    One story built, one partial, one not built, and one task naming no story: the figures follow
    `nodes.delivery.delivery_account`'s reading of `story_ids` x `done`, and the flag is
    `all(done)` over every task, the unattributed one included.
    """
    aa_run = _plan(
        tmp_path,
        [
            {"id": "T1", "done": True, "story_ids": ["S-1"]},
            {"id": "T2", "done": True, "story_ids": ["S-1"]},
            {"id": "T3", "done": True, "story_ids": ["S-2"]},
            {"id": "T4", "done": False, "story_ids": ["S-2"]},
            {"id": "T5", "done": False, "story_ids": ["S-3"]},
            {"id": "T6", "done": True, "story_ids": []},
        ],
    )

    c = delivery_completion({}, aa_run)

    assert c.source == "tasks.json"
    assert c.complete is False
    assert (c.stories_built, c.stories_partial, c.stories_not_built) == (1, 1, 1)
    assert (c.tasks_done, c.tasks_total) == (4, 6)

    # Every task done reads complete; a plan whose tasks name no story at all yields `0/0/0` and
    # the flag from the tasks alone rather than a story count invented from nothing.
    done = _plan(tmp_path / "done", [{"id": "T1", "done": True, "story_ids": ["S-1"]}])
    assert delivery_completion({}, done).complete is True
    unattributed = _plan(
        tmp_path / "flat", [{"id": "T1", "done": True}, {"id": "T2", "done": True}]
    )
    flat = delivery_completion({}, unattributed)
    assert flat.complete is True
    assert (flat.stories_built, flat.stories_partial, flat.stories_not_built) == (0, 0, 0)
    assert (flat.tasks_done, flat.tasks_total) == (2, 2)


def test_completion_never_raises_on_a_malformed_account_or_an_unreadable_plan(
    tmp_path: Path,
) -> None:
    """A reporting read after the money is spent may cost the read only - `_fan_out_record`'s rule.

    Forced every way it can go wrong: a ledger whose `get` raises, an account that is not a mapping
    or holds no readable counts (which falls through to the plan, not to `unrecorded`), no run
    directory, a missing plan, a plan that is not JSON, and a plan without a task list. None of them
    is a `False` - an unreadable record is `None`, never "measured incomplete".
    """

    class _Exploding(dict[str, Any]):
        def get(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("the ledger refused the read")

    unrecorded = Completion(None, None, None, None, None, None, "unrecorded")
    assert delivery_completion(_Exploding(), None) == unrecorded
    assert delivery_completion({}, None) == unrecorded
    assert delivery_completion({}, tmp_path / "no-such-run") == unrecorded

    aa_run = tmp_path / "aa-runs" / "t-x-1"
    aa_run.mkdir(parents=True)
    (aa_run / "tasks.json").write_text("{not json", encoding="utf-8")
    assert delivery_completion({}, aa_run) == unrecorded
    (aa_run / "tasks.json").write_text(json.dumps({"tasks": "seventeen"}), encoding="utf-8")
    assert delivery_completion({}, aa_run) == unrecorded
    (aa_run / "tasks.json").write_text(json.dumps(["not", "a", "plan"]), encoding="utf-8")
    assert delivery_completion({}, aa_run) == unrecorded

    # A malformed account falls back to the plan, so a run that wrote a bad record and a good plan
    # still gets its figures from the plan rather than nothing.
    plan = _plan(tmp_path / "good", [{"id": "T1", "done": False, "story_ids": ["S-1"]}])
    for bad in ("a string", None, 17, {"built": "two", "partial": 0, "not_built": 0}, {"built": 1}):
        c = delivery_completion({DELIVERY_ACCOUNT_KEY: bad}, plan)
        assert c.source == "tasks.json", f"{bad!r} should fall back to the plan"
        assert c.complete is False
        assert (c.stories_built, c.stories_partial, c.stories_not_built) == (0, 0, 1)
    # ...and with no plan either, `unrecorded` - and `True` is not an `int` here.
    assert delivery_completion({DELIVERY_ACCOUNT_KEY: "a string"}, None) == unrecorded
    boolish = {"built": True, "partial": 0, "not_built": 0, "tasks_done": 1, "tasks_total": 1}
    assert delivery_completion({DELIVERY_ACCOUNT_KEY: boolish}, None) == unrecorded


def test_the_recorded_multi_company_run_reads_not_complete_with_its_figures() -> None:
    """A pinned run whose arm X ended `ok`, `PASS`, recall 1/43, after its Developer
    built 2 of 18 stories and ticked 24 of 117 tasks. Pinned, so the figures are exact: a pinned
    read may assert what it measured on the run it names."""
    (aa_run,) = pinned_run(MULTI_COMPANY_RUN).aa_runs()

    c = delivery_completion({}, aa_run)

    assert c.source == "tasks.json"
    assert c.complete is False
    assert c.stories_built == 2
    assert c.stories_partial == 0
    assert c.stories_not_built == 16
    assert c.tasks_done == 24
    assert c.tasks_total == 117


def test_the_recorded_rewards_v2_run_reads_complete() -> None:
    """A pinned run that ticked every task, so its flag is `True` - the other wording the
    report's Conclusion must be able to produce, and the check that the derivation does not read
    every recorded run as incomplete."""
    (aa_run,) = pinned_run(REWARDS_V2_RUN).aa_runs()

    c = delivery_completion({}, aa_run)

    assert c.source == "tasks.json"
    assert c.complete is True
    assert c.stories_partial == 0
    assert c.stories_not_built == 0
    assert c.tasks_done == c.tasks_total


def test_every_arm_x_call_site_sets_the_completion_flag() -> None:
    """The wiring, not the reader - `test_every_arm_x_call_site_captures_the_fan_out_record`'s shape.

    Both drivers of `run_arm_x` must call `delivery_completion` and assign `t.complete` and the four
    `Metrics` figures from it; a third arm-X call site that forgets would journal `None` for a paid
    trial, which is exactly the row an agent arm writes.
    """
    import ast

    from autonomous_agent.harness import abx_harness

    def _calls(body: list[ast.stmt]) -> set[str]:
        return {
            node.func.id
            for stmt in body
            for node in ast.walk(stmt)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }

    def _assigned_attributes(body: list[ast.stmt]) -> set[str]:
        return {
            target.attr
            for stmt in body
            for node in ast.walk(stmt)
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Attribute)
        }

    tree = ast.parse(Path(abx_harness.__file__).read_text(encoding="utf-8"))
    drivers = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name != "run_arm_x"
        and "run_arm_x" in _calls(node.body)
    ]

    # The two trial bodies (`run_trial` and `run_multirepo_trial` drive them).
    assert {node.name for node in drivers} == {"_mono_trial_phases", "_multirepo_trial_phases"}
    for node in drivers:
        assert "delivery_completion" in _calls(
            node.body
        ), f"{node.name} drives arm X and reads no completion"
        assigned = _assigned_attributes(node.body)
        for attr in (
            "complete",
            "stories_built",
            "stories_partial",
            "stories_not_built",
            "tasks_done",
        ):
            assert attr in assigned, f"{node.name} never sets {attr}"
        # Beside the fan-out record it is journalled next to, so the two cannot drift at one site.
        assert "_fan_out_record" in _calls(node.body)


def test_an_implementing_arm_x_trial_holds_one_container_across_the_whole_graph(
    tmp_path: Path, stubbed_pipeline: _Recorder
) -> None:
    """The container is created once, handed to `build_roles`, and outlives the graph.

    All four assertions are one property from different sides. `build_roles` accepts a
    `sandbox=`; without one arm X's Executer falls back to attach-only and
    builds whatever the named container already holds - `IntegrationReport.build_ok` would be a
    statement about a stranger's tree. And a sandbox is a *handle* to a live container, so wrapping only
    `build_roles` would hand the Executer a container that had already been removed: the block has
    to still be open when the graph runs, which is what `events_at_drive` pins.
    """
    rec = stubbed_pipeline
    metrics, ledger, status, reason, sandbox, _ = _one_arm_x(tmp_path, rec)

    assert (status, reason) == ("ok", "")
    # Exactly one container for the trial, entered and left once - not one per role.
    assert rec.events == ["enter", "exit"]
    assert len(rec.lifecycles) == 1
    # ...and still open when the graph was driven.
    assert rec.events_at_drive == ["enter"]

    assert len(rec.build_roles) == 1
    built = rec.build_roles[0]
    assert built["sandbox"] is _SANDBOX_HANDLE, "the Executer must be built against the container"
    assert built["require_sandbox"] is True

    # The lifecycle is given this trial's own workspace and run id: the workspace is what gets
    # mounted, and the harness points it at the corpus worktree rather than `runs/<id>/workspace`.
    _, lifecycle_ledger, required = rec.lifecycles[0]
    assert lifecycle_ledger["workspace"] == str((tmp_path / "wt").resolve())
    assert lifecycle_ledger["run_id"] == "t-x-1"
    assert required is True

    assert sandbox == SANDBOX_MOUNTED
    assert metrics.implement_code is True
    assert ledger["implement_code"] is True


def test_no_sandbox_never_creates_a_container(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--no-sandbox` is a documented deviation and must stay exactly the one it documents.

    Under it there is no container, the Executer is built but unable to
    run a command, and scoring is unaffected because the harness runs the tests itself. So the
    lifecycle is not *entered* and not even constructed - an `AA_SANDBOX_IMAGE` left in the
    operator's shell must not quietly start a container for a run that asked for none: a setting
    nobody asked to be enforced may not override an explicit waiver.
    """
    monkeypatch.setenv("AA_SANDBOX_IMAGE", "some/image:latest")
    rec = stubbed_pipeline
    *_, status, reason, sandbox, _audit = _one_arm_x(tmp_path, rec, require_sandbox=False)

    assert (status, reason) == ("ok", "")
    assert rec.events == [] and rec.lifecycles == []
    assert rec.build_roles[0]["sandbox"] is None
    assert rec.build_roles[0]["require_sandbox"] is False
    assert sandbox == SANDBOX_NONE


def test_a_container_that_cannot_be_removed_does_not_lose_the_trial(
    tmp_path: Path, stubbed_pipeline: _Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed `docker rm` is a cleanup problem. The trial has been paid for and must be scored.

    The same discipline `token_log_line` is wrapped in inside `main()`: an exception on the way out
    of a finished trial would propagate through `run_trial` and abort the loop, losing not just
    this trial but every remaining trial of a paid run. It is swallowed and *reported*, because a
    leaked container is something an operator has to go and remove by hand.
    """
    rec = stubbed_pipeline
    metrics, _, status, reason, sandbox, _audit = _one_arm_x(
        tmp_path,
        rec,
        lifecycle=_lifecycle(
            rec, exit_error=RuntimeError("Error response from daemon: no such id")
        ),
    )

    assert (status, reason) == ("ok", "")
    assert sandbox == SANDBOX_MOUNTED
    assert metrics.wall_clock_s > 0
    err = capsys.readouterr().err
    assert "NOT removed" in err and "no such id" in err


def test_the_container_is_removed_when_the_graph_fails(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every exit path leads through teardown, including the one nobody enumerated.

    A read timeout out of Bedrock leaves a trial journalled `error`. A container left running
    with a workspace mounted into it would be the second cost of the same failure.
    """
    import autonomous_agent.cli as cli_mod

    async def _boom(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        raise RuntimeError("Read timed out.")

    monkeypatch.setattr(cli_mod, "drive", _boom)
    rec = stubbed_pipeline
    _, ledger, status, reason, sandbox, _ = _one_arm_x(tmp_path, rec)

    assert status == "error" and "Read timed out." in reason
    assert rec.events == ["enter", "exit"]
    assert sandbox == SANDBOX_MOUNTED
    # And the run still explains itself, which is the floor `_write_halt` exists to hold.
    assert (Path(ledger["run_dir"]) / "HALT.md").exists()


def test_a_plan_only_arm_x_creates_no_container(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No Executer, no build stage, nothing to build in.

    `run_arm_x` forces `AA_IMPLEMENT_CODE` on, so this is belt and braces on top of that - but it
    is the same branch `cli._run_sandbox` and `build_roles` take from the same setting, and a
    container created, paid for and removed with nothing ever run inside it would be a cost the
    trial cannot use.
    """
    from autonomous_agent.harness import abx_harness

    real = abx_harness.arm_x_settings

    def plan_only(
        runs_dir: Path,
        artifacts_dir: Path,
        env: Any = None,
        *,
        cap_s: int | None = None,
        sandbox_container: str | None = None,
        contained: bool | None = None,
        maven_cache_dir: Path | None = None,  # the sixth override
    ) -> Any:
        settings = real(
            runs_dir,
            artifacts_dir,
            env,
            cap_s=cap_s,
            sandbox_container=sandbox_container,
            maven_cache_dir=maven_cache_dir,
            contained=contained,
        )
        return dataclasses.replace(settings, implement_code=False)

    monkeypatch.setattr(abx_harness, "arm_x_settings", plan_only)
    rec = stubbed_pipeline
    metrics, _, status, _, sandbox, _ = _one_arm_x(tmp_path, rec)

    assert status == "ok"
    assert rec.events == [] and rec.lifecycles == []
    assert sandbox == SANDBOX_NONE
    assert metrics.implement_code is False


def test_the_provenance_distinguishes_a_mounted_container_from_an_attached_one() -> None:
    """Three states, because `IntegrationReport.build_ok` means something different in each.

    Mounted: the Executer built this trial's workspace. Attached: it built whatever the operator's
    container holds, which nothing here can promise is this trial's code. None: it built nothing at
    all. A `Build: failed` in a report is only readable against which of the three it was.
    """
    attached = SimpleNamespace(sandbox_container="aa-box", sandbox_image="img")
    created = SimpleNamespace(sandbox_container=None, sandbox_image="img")

    # A container wins over an image in `sandbox_session`, so the record must agree with it.
    assert sandbox_provenance(attached, "handle") == SANDBOX_ATTACHED
    assert sandbox_provenance(created, "handle") == SANDBOX_MOUNTED
    # No handle means no container, whatever the configuration says.
    assert sandbox_provenance(attached, None) == SANDBOX_NONE
    assert sandbox_provenance(created, None) == SANDBOX_NONE


def test_the_sandbox_provenance_round_trips_through_the_journal() -> None:
    """`as_dict` -> JSON -> `from_dict` is where a field is silently lost."""
    t = _trial("x", 1, touched=["ts-order-service"])
    t.sandbox = SANDBOX_MOUNTED
    assert t.as_dict()["sandbox"] == SANDBOX_MOUNTED
    assert Trial.from_dict(json.loads(json.dumps(t.as_dict()))).sandbox == SANDBOX_MOUNTED


def test_a_journal_row_written_before_the_sandbox_field_still_loads() -> None:
    """Stored files must load, not round-trip - the rule `counter_audit` and `Metrics` follow.

    A recorded row may lack the field, and every one of them is read by a resume, a
    re-summarise or a report. Proven against a real journal rather than a hand-written row,
    because the shape that has to keep loading is the one on disk.
    """
    # A journal row deliberately without "arm_naming": `from_dict` translates its arm
    # ("b", a legacy pipeline id, loads as "x") and the field under test must survive.
    row = {"task_id": "t", "arm": "b", "trial": 1, "status": "ok", "metrics": {}, "score": {}}
    assert Trial.from_dict(row).sandbox == SANDBOX_UNRECORDED

    # Skip rather than error when the recorded run is absent: a missing *fixture* is not a
    # failing *assertion*. The read goes through `recorded_runs.pinned_run`, which is
    # what skips; the run id is frozen in `GEN4` and the ten-row claim is exact about it.
    loaded = [Trial.from_dict(row.payload) for row in pinned_run(GEN4[0]).journal_rows()]
    assert len(loaded) == 10
    # Not `none`: those trials ran `--no-sandbox`, but the journal does not say so and the harness
    # must not put words in its mouth. "Unrecorded" and "no container" are different findings.
    assert all(t.sandbox == SANDBOX_UNRECORDED for t in loaded)
    # These rows carry no `arm_naming`, so their legacy arm ids
    # ("a"/"b" on disk) are translated on load ("a" -> "b", "b" -> "x") and stamped as legacy.
    assert {t.arm for t in loaded} <= {"b", "x"}
    assert all(t.arm_naming == LEGACY_ARM_NAMING for t in loaded)


# --- the preflight: refuse before spending, but only what is really unrunnable ---


def test_the_preflight_accepts_an_image_only_configuration() -> None:
    """A runnable configuration is not refused.

    `AA_SANDBOX_IMAGE` alone is the *better* of the two shapes - it is the one that mounts this
    run's workspace - so the check accepts it as it accepts the attach path.
    """
    assert sandbox_preflight_refusal({"AA_SANDBOX_IMAGE": "maven:3.9-eclipse-temurin-21"}) == ""


def test_the_preflight_accepts_a_container_only_configuration() -> None:
    """A deployment that names a container is accepted."""
    assert sandbox_preflight_refusal({"AA_SANDBOX_CONTAINER": "aa-sandbox"}) == ""


def test_the_preflight_accepts_the_documented_waiver() -> None:
    """`--no-sandbox` asks for no container, so there is nothing to check and nothing to refuse."""
    assert sandbox_preflight_refusal({}, no_sandbox=True) == ""


def test_the_preflight_passes_a_bare_launch_because_the_harness_defaults_the_image() -> None:
    """Neither variable set and no waiver is not a refusal: `arm_x_settings` writes the gate's
    image into the trial's Settings, so a bare launch has a sandbox (without it `sandbox_session`
    would raise `SandboxRequired` at role construction). What the operator
    gets is one line naming the default, and nothing when a sandbox of their own is configured.
    """
    from autonomous_agent.config import SANDBOX_CONTAINER_ENV, SANDBOX_IMAGE_ENV
    from autonomous_agent.harness.abx_harness import sandbox_default_note
    from autonomous_agent.harness.maven import MAVEN_IMAGE

    assert sandbox_preflight_refusal(dict(_MIN_ENV)) == ""
    note = sandbox_default_note(dict(_MIN_ENV))
    assert MAVEN_IMAGE in note and SANDBOX_IMAGE_ENV in note and SANDBOX_CONTAINER_ENV in note
    assert sandbox_default_note({**_MIN_ENV, SANDBOX_IMAGE_ENV: "img"}) == ""
    assert sandbox_default_note({**_MIN_ENV, SANDBOX_CONTAINER_ENV: "box"}) == ""
    assert (
        sandbox_default_note(dict(_MIN_ENV), no_sandbox=True) == ""
    ), "the waiver means no sandbox"


def test_the_preflight_still_refuses_a_run_that_could_not_start() -> None:
    """A configuration whose toml half cannot be read is unknowable, and the
    first arm-X trial would fail the same way after the agent arms were paid. The wording names both
    variables, the default the harness would otherwise apply, and the resolver's own failure - never a
    bare "neither is set", which is not a refusal at all."""
    from autonomous_agent.config import CONFIG_PATH_ENV
    from autonomous_agent.harness.maven import MAVEN_IMAGE

    refusal = sandbox_preflight_refusal({CONFIG_PATH_ENV: "/nonexistent/aa-188.toml"})
    assert refusal
    assert "AA_SANDBOX_IMAGE" in refusal and "AA_SANDBOX_CONTAINER" in refusal
    assert MAVEN_IMAGE in refusal and "LOREKEEPER_PYTHON" in refusal


def test_the_preflight_spells_the_variables_the_way_the_product_does() -> None:
    """The names are imported, not restated, so the two cannot drift.

    A harness checking `AA_SANDBOX_CONTAINER` while the product reads something else is a refusal
    that fires on a runnable run, or worse, one that does not fire on an unrunnable one.
    """
    from autonomous_agent.config import CONFIG_PATH_ENV, SANDBOX_CONTAINER_ENV, SANDBOX_IMAGE_ENV

    assert sandbox_preflight_refusal({SANDBOX_IMAGE_ENV: "img"}) == ""
    assert sandbox_preflight_refusal({SANDBOX_CONTAINER_ENV: "box"}) == ""
    refusal = sandbox_preflight_refusal({CONFIG_PATH_ENV: "/nonexistent/aa-188.toml"})
    assert SANDBOX_IMAGE_ENV in refusal and SANDBOX_CONTAINER_ENV in refusal


# --- the pre-spend preflight wall ---------------------------------------------
#
# The expensive blockers are *ordering* gaps: MCP advertisement checked only
# per arm-X trial (after arm-B spend), the only docker probe removed by `--skip-maven`, a missing
# LOREKEEPER_PYTHON surfacing at the first arm-X trial with misleading text, images never probed
# at all. Every check below is a pure function on the `sandbox_preflight_refusal` /
# `cost_ceiling_refusal` pattern: free, container-free, testable without a run.


class _FakeTool:
    def __init__(self, name: str) -> None:
        self.tool_name = name


class _FakeMCP:
    """Open-able like `MCPClient`, advertising exactly `names` and answering `list_repositories`
    with one space (the preflight calls it). No server, no subprocess."""

    def __init__(self, names: Any) -> None:
        self._names = names

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> Literal[False]:
        return False

    def list_tools_sync(self) -> list[_FakeTool]:
        return [_FakeTool(n) for n in self._names]

    def call_tool_sync(
        self, tool_use_id: str, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        return {"content": [{"text": json.dumps([{"space_id": "s1"}])}]}


def test_the_advertisement_refusal_names_exactly_what_is_missing() -> None:
    """The comparison refuses a missing tool and accepts the advertised set."""
    from autonomous_agent.grounding.lorekeeper import AUTHORITY_TOOLS

    assert lorekeeper_advertisement_refusal(_FakeMCP(AUTHORITY_TOOLS)) == ""
    dropped, *kept = sorted(AUTHORITY_TOOLS)
    line = lorekeeper_advertisement_refusal(_FakeMCP(kept))
    assert "did not advertise" in line and dropped in line


def test_the_advertisement_check_has_one_definition_shared_by_trial_and_preflight() -> None:
    """One definition, two callers, so the per-trial check and the preflight cannot drift."""
    import inspect

    from autonomous_agent.harness import abx_harness as mod

    assert inspect.getsource(mod).count("def lorekeeper_advertisement_refusal") == 1
    assert "lorekeeper_advertisement_refusal(" in inspect.getsource(mod.run_arm_x)
    # The preflight reaches it through `lorekeeper_health_check`, which also
    # makes the functional call; the pin follows the definition rather than the caller.
    assert "lorekeeper_advertisement_refusal(" in inspect.getsource(mod.lorekeeper_health_check)
    assert "lorekeeper_health_check(" in inspect.getsource(mod.mcp_preflight_refusal)


def test_the_mcp_preflight_is_silent_when_no_grounded_arm_is_selected() -> None:
    """Arm A needs no Lorekeeper, so a pure-arm-A run gains no new way to be refused.

    The injected stand-in would fail loudly on any use - `object()` is not a context manager -
    so this also proves the preflight opens nothing it does not need.
    """
    assert mcp_preflight_refusal(("a",), client=object()) == ""


def test_the_mcp_preflight_refuses_a_missing_tool_before_any_trial_is_paid() -> None:
    """With cheapest-first arm order, a renamed tool detected only per arm-X trial would be found
    after every agent-arm trial was paid. The same comparison runs pre-spend."""
    from autonomous_agent.grounding.lorekeeper import AUTHORITY_TOOLS

    assert mcp_preflight_refusal(("b", "x"), client=_FakeMCP(AUTHORITY_TOOLS)) == ""
    line = mcp_preflight_refusal(("b",), client=_FakeMCP(()))
    assert "did not advertise" in line


def test_the_mcp_preflight_reports_a_server_that_cannot_answer() -> None:
    """A dead server: the handshake itself fails, pre-spend.

    The same shape as a `.mcp.json` whose command is a python that exits 1: exit 2 before any trial.
    """

    class _Dead:
        def __enter__(self) -> Self:
            raise OSError("no such file: dead-server")

        def __exit__(self, *exc: object) -> Literal[False]:
            return False

    line = mcp_preflight_refusal(("b",), client=_Dead())
    assert "dead-server" in line


def test_the_settings_preflight_names_the_real_missing_variable() -> None:
    """`Settings.from_env` raising at the first arm-X trial would come after arm-B spend and
    the Maven baseline. Asked pre-spend, the resolver's own words name LOREKEEPER_PYTHON."""
    from autonomous_agent.config import CONFIG_PATH_ENV

    away = {CONFIG_PATH_ENV: "/nonexistent/aa-b37.toml"}
    assert "LOREKEEPER_PYTHON" in pipeline_settings_refusal(away)
    assert pipeline_settings_refusal({**_MIN_ENV, **away}) == ""


def test_the_sandbox_refusal_names_the_settings_failure_not_a_bare_absence() -> None:
    """A toml-configured sandbox behind an unresolvable Settings must not read
    "neither env var is set", which sends the operator to set variables that are not the
    problem. The refusal carries the resolver's failure."""
    from autonomous_agent.config import CONFIG_PATH_ENV

    refusal = sandbox_preflight_refusal({CONFIG_PATH_ENV: "/nonexistent/aa-b37.toml"})
    assert "LOREKEEPER_PYTHON" in refusal


def test_the_runtime_refusal_covers_the_build_sandbox_even_when_the_gate_is_skipped() -> None:
    """`--skip-maven` removes the gate's docker probe, so an unusable docker would
    surface at the first arm-X trial's sandbox creation, after agent-arm spend; it is probed pre-spend.
    """
    assert (
        container_runtime_refusal("/usr/bin/docker", gate_enabled=True, arm_x_needs_sandbox=True)
        == ""
    )
    assert container_runtime_refusal(None, gate_enabled=False, arm_x_needs_sandbox=False) == ""
    gate_only = container_runtime_refusal(None, gate_enabled=True, arm_x_needs_sandbox=False)
    assert "--skip-maven" in gate_only
    sandbox = container_runtime_refusal(None, gate_enabled=False, arm_x_needs_sandbox=True)
    # The Developers and the integration pass build in it.
    assert "Developers" in sandbox and "--no-sandbox" in sandbox
    # ...and the gate's waiver is not offered as a fix for a need it cannot waive.
    assert "--skip-maven" not in sandbox


def test_the_image_preflight_refuses_a_missing_image_and_never_pulls() -> None:
    """A configured image name is probed. Refused with the pull command *named* -
    a preflight must not change machine state, so nothing here ever runs `pull`."""
    from autonomous_agent.config import SANDBOX_IMAGE_ENV

    calls: list[list[str]] = []

    def probe_missing(argv: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return processes.completed(argv, 1, "", "No such image")

    line = sandbox_image_refusal(
        "/usr/bin/docker", {SANDBOX_IMAGE_ENV: "maven:3.9"}, probe=probe_missing
    )
    assert "maven:3.9" in line and "pull" in line
    assert calls and all("pull" not in argv for argv in calls)


def test_the_image_preflight_passes_a_present_image_and_a_running_container() -> None:
    from autonomous_agent.config import SANDBOX_CONTAINER_ENV, SANDBOX_IMAGE_ENV

    def probe_ok(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return processes.completed(argv, 0, "true\n", "")

    assert (
        sandbox_image_refusal("/usr/bin/docker", {SANDBOX_IMAGE_ENV: "img"}, probe=probe_ok) == ""
    )
    assert (
        sandbox_image_refusal("/usr/bin/docker", {SANDBOX_CONTAINER_ENV: "box"}, probe=probe_ok)
        == ""
    )


def test_the_image_preflight_requires_a_named_container_to_be_running() -> None:
    """`AA_SANDBOX_CONTAINER` is the attach shape: a container that exists but is stopped would
    fail at the first arm-X trial exactly as a missing one would."""
    from autonomous_agent.config import SANDBOX_CONTAINER_ENV

    def probe_stopped(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return processes.completed(argv, 0, "false\n", "")

    line = sandbox_image_refusal(
        "/usr/bin/docker", {SANDBOX_CONTAINER_ENV: "box"}, probe=probe_stopped
    )
    assert "box" in line


def test_the_image_preflight_probes_the_default_image_on_a_bare_launch() -> None:
    """With neither setting present the sandbox is the harness default, so that is
    what is probed - it is what `sandbox_session` would create from - and a box without it is refused
    with the pull command named, exactly as a configured image is. "Nothing configured" is not
    another check's verdict: `sandbox_preflight_refusal` passes it, so an unprobed `image ok` would be
    the small lie the echo exists to avoid."""
    from autonomous_agent.harness.maven import MAVEN_IMAGE

    calls: list[list[str]] = []

    def probe_missing(argv: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return processes.completed(argv, 1, "", "No such image")

    line = sandbox_image_refusal("/usr/bin/docker", dict(_MIN_ENV), probe=probe_missing)
    assert MAVEN_IMAGE in line and "pull" in line and "default" in line
    assert calls == [["/usr/bin/docker", "image", "inspect", MAVEN_IMAGE]]

    def probe_ok(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return processes.completed(argv, 0, "", "")

    assert sandbox_image_refusal("/usr/bin/docker", dict(_MIN_ENV), probe=probe_ok) == ""


def test_the_image_preflight_stays_out_of_the_way_when_not_its_turn() -> None:
    """No runtime, a waiver, or nothing configured: each is another check's refusal to make.
    The probe would raise if touched, proving nothing is probed on these paths."""
    from autonomous_agent.config import CONFIG_PATH_ENV, SANDBOX_IMAGE_ENV

    def probe_boom(argv: list[str]) -> subprocess.CompletedProcess[str]:
        raise AssertionError(f"probed {argv}")

    assert sandbox_image_refusal(None, {SANDBOX_IMAGE_ENV: "img"}, probe=probe_boom) == ""
    assert (
        sandbox_image_refusal(
            "/usr/bin/docker", {SANDBOX_IMAGE_ENV: "img"}, no_sandbox=True, probe=probe_boom
        )
        == ""
    )
    assert (
        sandbox_image_refusal(
            "/usr/bin/docker", {CONFIG_PATH_ENV: "/nonexistent/aa-b37.toml"}, probe=probe_boom
        )
        == ""
    )


def test_run_meta_is_merge_written_and_absent_tolerant(tmp_path: Path) -> None:
    """The run-meta slot: independent writers add keys without erasing each
    other's, a corrupt file reads as `{}` - under-claim, never invent."""
    assert read_run_meta(tmp_path) == {}
    write_run_meta(tmp_path, {"preflight": {"mcp": "ok"}})
    write_run_meta(tmp_path, {"provider": "not recorded"})
    meta = read_run_meta(tmp_path)
    assert meta["preflight"] == {"mcp": "ok"}
    assert meta["provider"] == "not recorded"
    # The helper writes the one run record, not a second file beside it.
    assert not (tmp_path / "run_meta.json").exists()
    (tmp_path / "run-meta.json").write_text("not json")
    assert read_run_meta(tmp_path) == {}


def test_the_preflight_echo_names_every_check_it_ran() -> None:
    """One line, every verdict, so a mixed a+b+x run states what was checked before spending."""
    line = preflight_echo({"corpus": "ok", "mcp": "skipped (no grounded arm)"})
    assert line.startswith("preflight:")
    assert "corpus ok" in line
    assert "mcp skipped (no grounded arm)" in line


# --- the provider is recorded, never pinned -----------------------------------
#
# `run_agent_arm` passes no `env=` and nothing forces `CLAUDE_CODE_USE_BEDROCK`, so the routing
# is recorded: a journal must be able to prove which provider a paid figure came from. These
# tests pin the record: the facts are copied verbatim at run start, absence reads as absence,
# the record is per run rather than per arm or trial, and arm X's manifest carries the same
# dict plus the one in-process fact only it has.


def test_provider_provenance_copies_the_routing_facts_verbatim() -> None:
    env = {"CLAUDE_CODE_USE_BEDROCK": "1", "AWS_REGION": "eu-west-1"}
    record = provider_provenance(env, "us.anthropic.claude-opus-5-20260501-v1:0")
    assert record["claude_code_use_bedrock"] == "1"
    assert record["aws_region"] == "eu-west-1"
    assert record["model"] == "us.anthropic.claude-opus-5-20260501-v1:0"
    # Recorded beside the routing region because `modelled_spend` prices every arm on this one
    # list: the mismatch above moves no modelled figure, but a reader comparing the report to a
    # bill needs both regions on the record rather than in this suite's head.
    assert record["bedrock_priced_region"] == BEDROCK_PRICED_REGION


def test_provider_provenance_records_absence_as_absence_never_a_guess() -> None:
    record = provider_provenance({}, None)
    assert record["claude_code_use_bedrock"] is None
    assert record["aws_region"] is None
    assert record["model"] is None


def test_provider_provenance_is_about_the_box_not_an_arm_or_a_trial() -> None:
    """The record is provenance about the box at run start, written once per run.

    Pinned by shape: no `arm`, no `trial` key, so the journal cannot acquire a per-trial copy of
    a per-run fact and the record stays joinable to every row of its run equally.
    """
    record = provider_provenance({"CLAUDE_CODE_USE_BEDROCK": "0"}, None)
    assert set(record) == {
        "claude_code_use_bedrock",
        "aws_region",
        "bedrock_priced_region",
        "model",
    }


def test_both_mains_write_the_provider_record_once_per_run() -> None:
    """Each entry point writes run-meta exactly once, from `main`, carrying the provider key.

    An AST scan (the `test_every_arm_x_call_site_captures_the_fan_out_record` pattern) because no
    test in this repo drives a `main`: a second `write_run_meta` call appearing inside a trial
    loop would turn the per-run record into a per-trial one, and this is what fails first.
    """
    import ast

    from autonomous_agent.harness import abx_harness

    for mod in (abx_harness,):
        tree = ast.parse(Path(str(mod.__file__)).read_text())
        writers = [
            (fn.name, node)
            for fn in tree.body
            if isinstance(fn, ast.FunctionDef)
            for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "write_run_meta"
        ]
        assert [name for name, _ in writers] == ["main"], mod.__name__
        keys = {
            key.value
            for arg in writers[0][1].args
            if isinstance(arg, ast.Dict)
            for key in arg.keys
            if isinstance(key, ast.Constant)
        }
        assert {"preflight", "provider"} <= keys, mod.__name__


def test_the_operator_install_note_names_what_the_arms_would_inherit(tmp_path: Path) -> None:
    """Provenance, not closure.

    `--setting-sources` is absent from the agent argv, so both arms inherit the box's Claude
    config. The note records that exposure per run; it changes no argv and no figure.
    """
    home = tmp_path
    cfg = home / ".claude"
    (cfg / "plugins" / "repos").mkdir(parents=True)
    (cfg / "settings.json").write_text(json.dumps({"hooks": {"SessionStart": [{"hooks": []}]}}))
    note = operator_install_note({}, home)
    assert "plugins/" in note
    assert "hooks in settings.json" in note
    assert "--setting-sources" in note, "the note names the standing decision, not a defect"


def test_a_clean_or_absent_install_produces_no_note(tmp_path: Path) -> None:
    assert operator_install_note({}, tmp_path) == "", "no config directory at all"
    cfg = tmp_path / ".claude"
    (cfg / "plugins").mkdir(parents=True)  # empty plugins dir: nothing to inherit
    (cfg / "settings.json").write_text(json.dumps({"model": "opus"}))  # settings, no hooks
    assert operator_install_note({}, tmp_path) == ""


def test_the_install_note_respects_claude_config_dir_and_survives_bad_json(
    tmp_path: Path,
) -> None:
    """CLAUDE_CONFIG_DIR relocates the whole config; an unreadable settings file is named
    rather than silently read as hook-free - the note must under-claim in neither direction."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "settings.json").write_text("{not json")
    note = operator_install_note({"CLAUDE_CONFIG_DIR": str(elsewhere)}, tmp_path)
    assert "unreadable settings.json" in note
    assert str(elsewhere) in note, "the note names the directory it actually read"


def test_both_mains_record_the_gate_baseline_counts_in_the_run_meta_write() -> None:
    """The baseline's counts ride each entry point's single run-meta write.

    The same AST discipline as `test_both_mains_write_the_provider_record_once_per_run` (which
    keeps pinning that the write is single and in `main`): no test drives a `main`, so the shape
    is what can be asserted. The keys sit in a conditional nested dict — a run whose gate never
    computed a baseline records nothing rather than a zero — so this scan walks every dict
    inside the one call, not only the top-level literal.
    """
    import ast

    from autonomous_agent.harness import abx_harness

    for mod in (abx_harness,):
        tree = ast.parse(Path(str(mod.__file__)).read_text())
        calls = [
            node
            for fn in tree.body
            if isinstance(fn, ast.FunctionDef) and fn.name == "main"
            for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "write_run_meta"
        ]
        assert len(calls) == 1, mod.__name__
        keys = {
            key.value
            for arg in calls[0].args
            for node in ast.walk(arg)
            if isinstance(node, ast.Dict)
            for key in node.keys
            if isinstance(key, ast.Constant)
        }
        assert {"gate_baseline_tests", "gate_baseline_failures"} <= keys, mod.__name__
        # The mono-confound deviation rides the same single write, conditionally - a run
        # without the confound records no key rather than an empty list.
        assert "deviations" in keys, mod.__name__


def test_arm_x_excludes_its_documents_and_both_mains_record_the_list() -> None:
    """The capture-side exclude runs per trial; the semantics are recorded per run.

    `run_arm_x` must call `exclude_pipeline_documents` beside `prepare_scratch` (the
    `lorekeeper_advertisement_refusal` source-pin pattern), and each entry point's single
    run-meta write must carry `invariant_exclusions` - conditionally, so an a+b run records
    nothing it did not apply - which is what lets a re-render say which invariant semantics a
    run was scored under instead of guessing.
    """
    import ast
    import inspect

    from autonomous_agent.harness import abx_harness
    from autonomous_agent.harness.arm_x_tools import PIPELINE_DOCUMENT_NAMES

    assert set(PIPELINE_DOCUMENT_NAMES) == {
        "tasks.md",
        "requirements.md",
        "design.md",
        "status.md",
        "HALT.md",
    }, "the decided five names (2026-08-28); changing the set is a new re-registration"
    assert "exclude_pipeline_documents(" in inspect.getsource(abx_harness.run_arm_x)

    for mod in (abx_harness,):
        tree = ast.parse(Path(str(mod.__file__)).read_text())
        calls = [
            node
            for fn in tree.body
            if isinstance(fn, ast.FunctionDef) and fn.name == "main"
            for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "write_run_meta"
        ]
        assert len(calls) == 1, mod.__name__
        keys = {
            key.value
            for arg in calls[0].args
            for node in ast.walk(arg)
            if isinstance(node, ast.Dict)
            for key in node.keys
            if isinstance(key, ast.Constant)
        }
        assert "invariant_exclusions" in keys, mod.__name__


def test_the_execution_manifest_records_the_provider_beside_the_models(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Arm X's `execution.json` carries the run-meta record's dict plus `Settings.aws_region`.

    Both read `os.environ` - deliberately the same source as the smoketest's
    `CLAUDE_CODE_USE_BEDROCK` row, so the two records cannot disagree about the box - and
    `settings_aws_region` is the in-process fact only arm X has: the region the pipeline's own
    `Settings` resolved.
    """
    from autonomous_agent.harness.task import Task

    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    ledger = run_arm_x(
        Task(id="t", title="t", prompt="do the thing", hypothesis="h"),
        "t-x-1",
        tmp_path / "aa-runs",
        worktree,
        60,
        artifacts_dir=tmp_path / "artifacts",
        manifest_extra={"arm": "x", "trial": 1, "model": "us.anthropic.claude-opus-5"},
        sandbox_lifecycle=_lifecycle(stubbed_pipeline),
    )[1]

    manifest = json.loads((Path(str(ledger["artifacts_dir"])) / "execution.json").read_text())
    provider = manifest["provider"]
    assert provider["claude_code_use_bedrock"] == "1"
    assert provider["aws_region"] == "eu-west-1"
    assert provider["model"] == "us.anthropic.claude-opus-5"
    assert provider["settings_aws_region"] == "eu-west-1"


def test_the_manifest_survives_a_settings_stand_in_without_a_region(tmp_path: Path) -> None:
    """`getattr`, never attribute access: a stand-in Settings costs the field, not the manifest.

    And an empty `model` in `extra` - the manifest writes `model or ""` - records as None, the
    same "no model resolved" the run-meta record states, never as a resolved empty string.
    """
    ledger = {"artifacts_dir": str(tmp_path / "exec"), "run_id": "r"}
    _write_execution_manifest(ledger, {"model": ""}, settings=object())
    payload = json.loads((tmp_path / "exec" / "execution.json").read_text())
    assert payload["provider"]["settings_aws_region"] is None
    assert payload["provider"]["model"] is None


# --- the tokens a trial that produced no GraphResult still spent --------------
#
# Arm X's usage read once, off the Strands `GraphResult`, is absent for a trial that raises -
# `billed_tokens` would be 0 with `partial` true while the money was certainly spent.
# `activity.py` writes the counters and the usage into the ledger as they happen, so both
# survive the crash.
#
# These tests pin the four decisions, not the arithmetic (`usage_from_role_harvest` owns that and
# `test_accounting.py` tests it): the graph result still wins when it exists, the harvest is used
# when it does not, the two are compared and a gap is named out loud, and neither the comparison
# nor the harvest may cost a paid trial.


def _fake_graph_result(per_node: dict[str, dict[str, int]], graph_level: dict[str, int]) -> Any:
    """A stand-in for the Strands `GraphResult` `drive` returns, shaped as `accounting` reads it.

    Graph-level `accumulated_usage` carries the uncached pair only - Strands never forwards a cache
    key - so the cache counters come from the per-node results, which is the split
    `usage_from_graph_result` reads.

    **`status` is not decoration.** `_incomplete_graph_verdict` reads it,
    and `terminal.graph_outcome` reads an unreadable status as **not completed** - a false failure is
    recoverable and a false success is published. An object with no
    status is a shape no real `GraphResult` has; `Status.COMPLETED` is what a completed graph carries.
    """
    from strands.multiagent.base import Status

    return SimpleNamespace(
        status=Status.COMPLETED,
        accumulated_usage=dict(graph_level),
        results={
            node: SimpleNamespace(accumulated_usage=dict(counts))
            for node, counts in per_node.items()
        },
        execution_order=[SimpleNamespace(node_id=node) for node in per_node],
    )


#: One role's harvested figures, in the Strands spellings `activity.usage_by_role` returns.
_HARVEST = {
    "business": {
        "inputTokens": 1000,
        "outputTokens": 20,
        "cacheReadInputTokens": 5,
        "cacheWriteInputTokens": 7,
    }
}
#: A `GraphResult` reporting exactly what `_HARVEST` harvested, so the two records agree.
_AGREEING_RESULT = _fake_graph_result(
    {"business": dict(_HARVEST["business"])}, {"inputTokens": 1000, "outputTokens": 20}
)


def _returning_harvest(harvest: dict[str, dict[str, int]]) -> Any:
    return lambda ledger: {role: dict(counts) for role, counts in harvest.items()}


def test_a_crashed_trial_takes_the_harvested_usage_rather_than_a_zero(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trial raises, no `GraphResult` survives, and the tokens are still recorded.

    The figure is the per-role harvest `activity.py` wrote into the ledger as the run went, so it
    survives the raise exactly as the behavioural counters do. It is a **floor** - every
    completed model call, missing whatever was in flight - and it says so twice: `partial` stays
    true and `token_source` names the instrument, so no reader can mistake it for a total.
    """
    import autonomous_agent.cli as cli_mod

    async def _boom(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        raise RuntimeError("Read timed out.")

    monkeypatch.setattr(cli_mod, "drive", _boom)
    metrics, _, status, reason, _, audit = _one_arm_x(
        tmp_path, stubbed_pipeline, harvest=_returning_harvest(_HARVEST)
    )

    assert status == "error" and "Read timed out." in reason
    # 1000 input + 20 output + 5 cache read + 7 cache write, from the one role that ran.
    assert metrics.usage.billed_tokens == 1032
    assert metrics.usage.token_source == TOKEN_SOURCE_ROLE_HARVEST
    assert metrics.usage.partial is True, "the harvest is a floor and must keep saying so"
    assert metrics.usage.by_role["business"]["input_tokens"] == 1000

    # The graph produced nothing, so there is no second record to compare against - and `None` is
    # not `agrees: False`: nothing disagreed, there was simply only one witness.
    assert audit["audited"] is True
    assert audit["source"] == TOKEN_SOURCE_ROLE_HARVEST
    assert audit["graph"] is None
    assert audit["harvest"]["input_tokens"] == 1000
    assert audit["agrees"] is None
    assert audit["measured"] is True

    warning = usage_audit_warning("local-validation-v1", "x", 3, audit)
    assert "HARVESTED" in warning and "floor" in warning
    assert "[local-validation-v1] arm x trial 3" in warning


def test_a_completed_trial_still_takes_the_graph_result(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `GraphResult` is authoritative and the harvest never outranks it.

    Asserted with the two records deliberately disagreeing, because that is the only shape in
    which "which one won" is visible at all: the published figure has to be the graph's 3,000
    input tokens and not the harvest's 1,000.
    """
    import autonomous_agent.cli as cli_mod

    async def _completed(graph: Any, prompt: str, ledger: Any, respond: Any) -> Any:
        return _fake_graph_result(
            {
                "business": {
                    "inputTokens": 3000,
                    "cacheReadInputTokens": 5,
                    "cacheWriteInputTokens": 7,
                }
            },
            {"inputTokens": 3000, "outputTokens": 20},
        )

    monkeypatch.setattr(cli_mod, "drive", _completed)
    metrics, _, status, _, _, audit = _one_arm_x(
        tmp_path, stubbed_pipeline, harvest=_returning_harvest(_HARVEST)
    )

    assert status == "ok"
    assert metrics.usage.input_tokens == 3000
    assert metrics.usage.token_source == TOKEN_SOURCE_GRAPH
    assert audit["source"] == TOKEN_SOURCE_GRAPH
    # Both records are kept, so the comparison can be re-done from the journal without re-running
    # anything - the same reason `counter_audit` keeps `live` beside `recount`.
    assert audit["graph"]["input_tokens"] == 3000
    assert audit["harvest"]["input_tokens"] == 1000
    assert audit["agrees"] is False
    assert audit["disagreements"]["input_tokens"] == {"graph": 3000, "harvest": 1000}
    assert audit["billed_tokens"] == {"graph": 3032, "harvest": 1032}


def test_agreement_between_the_graph_and_the_harvest_is_recorded_and_silent(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The good case, recorded rather than inferred from the absence of a warning.

    It is the evidence that the harvest is wired correctly: the two instruments
    reaching the same number.
    """
    import autonomous_agent.cli as cli_mod

    async def _completed(graph: Any, prompt: str, ledger: Any, respond: Any) -> Any:
        return _AGREEING_RESULT

    monkeypatch.setattr(cli_mod, "drive", _completed)
    _, _, status, _, _, audit = _one_arm_x(
        tmp_path, stubbed_pipeline, harvest=_returning_harvest(_HARVEST)
    )

    assert status == "ok"
    assert audit["agrees"] is True
    assert audit["disagreements"] == {}
    assert usage_audit_warning("t", "x", 1, audit) == ""


def test_a_usage_disagreement_warns_and_leaves_the_trial_untouched() -> None:
    """Provenance reports; traceability halts. The trial is paid for and its status stands.

    A systematic gap between the graph's total and the harvested floor is how an accounting
    bug announces itself. So the gap is named, in both
    directions, and neither number is reconciled into the other.
    """
    t = _trial("x", 1, touched=["ts-order-service"])
    t.usage_audit = _usage_audit(
        _usage(input_tokens=3000), _usage(input_tokens=1000), source=TOKEN_SOURCE_GRAPH
    )

    assert t.usage_audit["agrees"] is False
    assert t.status == "ok"
    assert summarise([t])["x"]["trials"] == 1, "the audit is beside the measurement, not on it"

    warning = usage_audit_warning("local-validation-v1", "x", 2, t.usage_audit)
    assert "USAGE DISAGREEMENT" in warning
    assert "graph=3000" in warning and "harvest=1000" in warning
    assert "shortfall" in warning, "the harvest below the graph is the expected direction"

    # ...and the other direction: the per-call record saw tokens the
    # authoritative total did not.
    excess = _usage_audit(
        _usage(input_tokens=1000), _usage(input_tokens=3000), source=TOKEN_SOURCE_GRAPH
    )
    assert "excess" in usage_audit_warning("t", "x", 1, excess)


def test_neither_source_produced_a_figure_is_not_a_free_trial() -> None:
    """Two silent instruments do not agree, and their zeros are not an observation.

    The same distinction the counter audit makes, for the same reason: a zero from an instrument
    that could not have produced anything else is a defect, not a measurement.
    """
    audit = _usage_audit(None, _usage(), source=TOKEN_SOURCE_UNMEASURED)
    assert audit["audited"] is True
    assert audit["measured"] is False
    assert audit["agrees"] is None
    assert "NOT MEASURED" in usage_audit_warning("t", "x", 1, audit)


def test_a_broken_harvest_does_not_lose_the_trial(
    tmp_path: Path, stubbed_pipeline: _Recorder
) -> None:
    """The harvest runs after a paid trial, so a fault in it may cost the harvest and nothing else.

    This is also the path a checkout takes where `activity.usage_by_role` is absent: the import
    happens inside `_harvested_usage`, so a missing function degrades to `audited: False` with the
    reason attached rather than breaking the harness at import time - including for arm B, which
    needs none of this.
    """

    def boom(ledger: Any) -> dict[str, dict[str, int]]:
        raise RuntimeError("the ledger is half-written")

    metrics, _, status, reason, _, audit = _one_arm_x(tmp_path, stubbed_pipeline, harvest=boom)

    assert (status, reason) == ("ok", "")
    assert metrics.usage.billed_tokens == 0
    assert metrics.usage.partial is True, "no harvest means the zero is still a floor of nothing"
    assert audit["audited"] is False
    assert "RuntimeError" in audit["detail"] and "half-written" in audit["detail"]
    assert "NOT AUDITED" in usage_audit_warning("t", "x", 1, audit)


def test_the_harvest_never_raises_and_says_why() -> None:
    """`_harvested_usage` is the seam, and it returns a reason instead of raising it."""

    def boom(ledger: Any) -> dict[str, dict[str, int]]:
        raise KeyError("usage_by_role")

    usage, detail = _harvested_usage({}, boom)
    assert usage is None
    assert "KeyError" in detail


def test_the_usage_audit_never_raises() -> None:
    """Handed something that is not a `Usage` at all, it reports rather than propagates."""
    audit = _usage_audit("not a usage", _usage(), source=TOKEN_SOURCE_GRAPH)
    assert audit["audited"] is False
    assert audit["detail"]


def test_the_usage_warning_survives_a_malformed_audit() -> None:
    """It is printed from the journal as well as from memory, so its input is untrusted."""
    malformed = {
        "audited": True,
        "measured": True,
        "graph": {"input_tokens": 1},
        "harvest": {"input_tokens": 2},
        "disagreements": 7,
    }
    assert "unreadable" in usage_audit_warning("t", "x", 1, malformed)
    # Nothing recorded - arm B, a dry run, a `blocked` trial, a row without the audit - is silence.
    assert usage_audit_warning("t", "b", 1, {}) == ""


def test_the_harvest_reads_the_products_own_figures(tmp_path: Path) -> None:
    """No injected reader means `activity.usage_by_role`, and nothing else.

    Spelled with the product's own ledger key so a rename there fails here rather than silently
    harvesting nothing. The *content* of the
    harvest belongs to `autonomous_agent/activity.py` (`tests/unit/test_activity.py`) and the
    arithmetic to `usage_from_role_harvest` (`tests/harness/test_accounting.py`); this pins only that
    the wiring reaches them.
    """
    activity = pytest.importorskip("autonomous_agent.activity")
    if not hasattr(activity, "usage_by_role"):
        pytest.skip(
            "activity.usage_by_role has not landed yet - until it does the harvest degrades to "
            "audited=False, which test_a_broken_harvest_does_not_lose_the_trial covers"
        )
    ledger = {"run_dir": str(tmp_path), activity.USAGE_KEY: {"business": {"inputTokens": 3}}}
    usage, detail = _harvested_usage(ledger)
    assert detail == ""
    assert usage is not None
    assert usage.input_tokens == 3
    assert usage.token_source == TOKEN_SOURCE_ROLE_HARVEST

    # An uninstrumented ledger is the other half: `{}` from the harvest is "not measured", which
    # is a different claim from a measured zero and is labelled as one.
    empty, _ = _harvested_usage({"run_dir": str(tmp_path)})
    assert empty is not None
    assert empty.billed_tokens == 0
    assert empty.token_source == TOKEN_SOURCE_UNMEASURED


def test_the_audited_token_counters_are_the_ones_the_usage_publishes() -> None:
    """A comparison over a counter nobody reports checks nothing; a missed one is unaudited."""
    from autonomous_agent.harness.accounting import Usage

    assert set(AUDITED_TOKEN_COUNTERS) <= {f.name for f in dataclasses.fields(Usage)}
    # The two derived figures are deliberately not compared field-by-field: they are sums of the
    # four above, so they can only repeat a disagreement already named. `billed_tokens` is
    # reported as a pair instead, because it is the headline number a report quotes.
    assert "billed_tokens" not in AUDITED_TOKEN_COUNTERS
    assert "total_input_tokens" not in AUDITED_TOKEN_COUNTERS


def test_a_trial_carrying_a_usage_audit_round_trips_through_the_journal() -> None:
    """`as_dict` -> JSON -> `from_dict` is where a field is silently lost."""
    t = _trial("x", 2)
    t.usage_audit = _usage_audit(
        _usage(input_tokens=3000), _usage(input_tokens=1000), source=TOKEN_SOURCE_GRAPH
    )

    back = Trial.from_dict(json.loads(json.dumps(t.as_dict())))
    assert back.usage_audit == t.usage_audit
    assert back.usage_audit["disagreements"]["input_tokens"] == {"graph": 3000, "harvest": 1000}
    # ...and the warning is reproducible from the journal alone, which is what makes the audit
    # worth persisting rather than only printing.
    assert "USAGE DISAGREEMENT" in usage_audit_warning("t", "x", 2, back.usage_audit)


def test_a_journal_row_written_before_the_usage_audit_still_loads() -> None:
    """Stored files must load, not round-trip - the rule every field here follows.

    Proven against the recorded GEN4 journal rather than a hand-written row, because the
    shape that has to keep loading is the one on disk. Three of those ten rows carry
    `billed_tokens: 0`, and nothing in them can say what was spent.
    """
    # A journal row deliberately without "arm_naming": `from_dict` translates its arm
    # ("b", a legacy pipeline id, loads as "x") and the field under test must survive.
    row = {"task_id": "t", "arm": "b", "trial": 1, "status": "ok", "metrics": {}, "score": {}}
    assert Trial.from_dict(row).usage_audit == {}

    # Skip rather than error when the recorded run is absent: a missing *fixture* is not a
    # failing *assertion*. The read goes through `recorded_runs.pinned_run`, which is
    # what skips; the run id is frozen in `GEN4` and the ten-row claim is exact about it.
    loaded = [Trial.from_dict(row.payload) for row in pinned_run(GEN4[0]).journal_rows()]
    assert len(loaded) == 10
    assert all(t.usage_audit == {} for t in loaded)
    # And every one of them reads as "the row does not say", not as a claim about either
    # instrument: none of them had a `token_source` to record.
    assert all(t.metrics.usage.token_source == TOKEN_SOURCE_UNRECORDED for t in loaded)
    # These rows carry no `arm_naming`, so their legacy arm ids
    # ("a"/"b" on disk) are translated on load ("a" -> "b", "b" -> "x") and stamped as legacy.
    assert {t.arm for t in loaded} <= {"b", "x"}
    assert all(t.arm_naming == LEGACY_ARM_NAMING for t in loaded)


def test_a_crashed_trials_tokens_are_reported_beside_the_scores_and_never_inside_them() -> None:
    """The `summarise` decision: recovered spend is reported, not aggregated.

    A crashed trial has real token counts, and there are exactly two places they could go.
    Inside `billed_tokens_total` they would understate cost-per-delivered-result while
    overstating the cost of a result that was delivered. So they go in their own block, which
    names the statuses they came from and the instrument that produced them, and every ratio
    above it stays a ratio over completed trials.
    """
    done = _trial("x", 1, touched=["ts-order-service"])
    done.metrics.usage.input_tokens = 100
    done.metrics.usage.token_source = TOKEN_SOURCE_GRAPH
    crashed = _trial("x", 2, status="error")
    crashed.metrics.usage.input_tokens = 500
    crashed.metrics.usage.partial = True
    crashed.metrics.usage.token_source = TOKEN_SOURCE_ROLE_HARVEST

    out = summarise([done, crashed])["x"]

    assert out["trials"] == 1
    assert out["billed_tokens_total"] == 100, "a crashed trial's tokens are not a completed cost"
    assert out["billed_tokens_partial"] is False
    spend = out["unscored_spend"]
    assert spend["billed_tokens_total"] == 500
    assert spend["with_tokens"] == 1
    assert spend["billed_tokens_by_status"] == {"error": 500}
    assert spend["token_sources"] == [TOKEN_SOURCE_ROLE_HARVEST]
    assert spend["partial"] is True
    assert "floor" in spend["not_a_completed_cost"]


def test_the_unscored_spend_block_is_absent_when_there_is_nothing_to_report() -> None:
    """A column that always reads zero is one a reader takes for a measurement.

    The same rule `_plan_only` follows. Two cases have nothing to say: an arm whose every trial
    completed, and one whose failures recovered no tokens at all - so re-summarising a journal
    of such rows must not sprout a block of zeros.
    """
    out = summarise([_trial("x", 1, touched=["ts-order-service"])])
    assert "unscored_spend" not in out["x"]

    lost = _trial("x", 2, status="error")
    assert "unscored_spend" not in summarise([lost])["x"]
    # ...and the trial is still visible as attempted, which is `_outcomes`' job, not this one.
    assert summarise([lost])["x"]["by_status"] == {"error": 1}


def test_a_run_that_lost_every_trial_still_reports_what_it_spent() -> None:
    """A run whose every trial crashed reports its attempts and its money.

    `_outcomes` makes the attempts visible, so the summary is not `{"trials": 0}`,
    indistinguishable from a run that never started; the recovered block reports the tokens.
    Neither is dressed up as a score.
    """
    crashed = _trial("x", 1, status="error")
    crashed.metrics.usage.input_tokens = 700
    crashed.metrics.usage.token_source = TOKEN_SOURCE_ROLE_HARVEST
    out = summarise([crashed])["x"]

    assert out["trials"] == 0
    assert out["by_status"] == {"error": 1}
    assert out["unscored_spend"]["billed_tokens_total"] == 700
    # No scored figure exists to be confused with it: the block is the only token count here.
    assert "billed_tokens_total" not in out


def test_a_silent_harvest_beside_a_billing_graph_is_its_own_finding() -> None:
    """A completed trial whose harvest recorded nothing gets its own sentence.

    Such a trial has a sound figure and a broken fallback: the *next* trial that raises would
    lose its tokens. Read out of four identical shortfalls that is invisible.
    """
    audit = _usage_audit(_usage(input_tokens=3000), _usage(), source=TOKEN_SOURCE_GRAPH)
    assert audit["measured"] is True, "the graph measured plenty; it is the harvest that is silent"
    assert audit["agrees"] is False

    warning = usage_audit_warning("t", "x", 1, audit)
    assert "HARVEST IS SILENT" in warning
    assert "3000" in warning


#
# --- A fan-out child's harvest survives this harness intact ---
#
# The harness reads its money figure from `activity.usage_by_role(ledger)`, which under a per-story
# fan-out is keyed `developer[S1]`… rather than `developer`. Two things have to hold and neither is
# obvious from reading one file: `usage_from_role_harvest` sums across entries, so the flat counters are
# right however many entries a role has; and `attribute_to_configured_model` resolves through
# `config.role_family`, so the *priced* view does not silently lose them. This is the assertion at the
# harness boundary, where the number is actually published.
#

#: Five labelled peers, 15,000 input tokens in all - under one shared role name only one
#: entry's 5,000 would be recorded.
_FANOUT_HARVEST = {
    f"developer[S{n}]": {
        "inputTokens": 1000 * n,
        "outputTokens": 100 * n,
        "cacheReadInputTokens": 10000 * n,
    }
    for n in range(1, 6)
}


def test_a_labelled_harvest_reaches_the_journal_with_every_token_it_measured(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The crash path, which is the one the harvest exists for, with five labelled instances.

    15,000 input and 150,000 cache-read tokens across five entries: the flat counters are their sum,
    and the per-instance split survives into `by_role` rather than being folded away — a trial journal
    that recorded only the total could not say which story cost what.
    """
    import autonomous_agent.cli as cli_mod

    async def _boom(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        raise RuntimeError("Read timed out.")

    monkeypatch.setattr(cli_mod, "drive", _boom)
    metrics, _, status, _, _, audit = _one_arm_x(
        tmp_path, stubbed_pipeline, harvest=_returning_harvest(_FANOUT_HARVEST)
    )

    assert status == "error"
    assert (
        metrics.usage.input_tokens == 15000
    ), "and not 5,000, which is what one shared key records"
    assert metrics.usage.cache_read_tokens == 150000
    assert metrics.usage.output_tokens == 1500
    assert sorted(metrics.usage.by_role) == [f"developer[S{n}]" for n in range(1, 6)]
    assert audit["harvest"]["input_tokens"] == 15000


def test_the_journal_round_trips_a_labelled_role_key(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`Metrics.from_dict` is what re-reads `trials.jsonl` when a generation is summarised later, so a
    key it could not carry would lose the split between writing it and reading it back."""
    import autonomous_agent.cli as cli_mod

    async def _boom(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(cli_mod, "drive", _boom)
    metrics, _, _, _, _, _ = _one_arm_x(
        tmp_path, stubbed_pipeline, harvest=_returning_harvest(_FANOUT_HARVEST)
    )

    back = Metrics.from_dict(json.loads(json.dumps(dataclasses.asdict(metrics))))
    assert back.usage.by_role["developer[S3]"]["input_tokens"] == 3000
    assert back.usage.input_tokens == 15000


#
# --- a halted arm-X trial is not a completion, and must never be scored as one ---
#
# `run_arm_x` sets `status, reason = "ok", ""` *before* it invokes the graph, so a run that halted at a
# gate - no `tasks.md`, no `status.md`, a `HALT.md` addressed to a human - must be re-labelled, or it
# is journalled `ok` and averaged into cost, tokens and the gate ratio.
#
# **Deriving the status from `GraphResult.status` does not detect it.** `escalate` is a `FunctionNode` that
# returns `{"halted": True, "reason": ...}` normally, so the graph's own status is `COMPLETED` for all six
# gate-routed reasons. Detection has to read the run directory, which is why these tests drive `run_arm_x`
# against a `drive` stand-in that leaves the documents a real halt leaves rather than asserting on a stub.
#
# **"HALT.md exists -> halted" is the wrong rule.** `_write_halt` puts
# a `HALT.md` in the run directory on the timeout path and on the error path, so that rule would
# relabel every timeout and every crash - destroying the `timeout` status `_outcomes.timeouts` reports.
# So the first two tests below pin the timeout and the error, and the third the halt, in that order.


def _drive_leaving(
    *documents: str, reason: str = "", trace_line: str | None = None, result: Any = None
) -> Any:
    """A `drive` stand-in that leaves the run directory in the state a halted run leaves.

    `escalate` does exactly two things this harness can read: it writes `HALT.md`, and it appends one
    `{"node": "escalate", "phase": "exit", "reason": ...}` event to `trace.jsonl`. Both are reproduced
    here rather than stubbed out, so what the tests exercise is the real join between the two.

    `trace_line` is the raw text to append instead of that event, which is how a torn final line - what a
    kill mid-write leaves - is exercised without corrupting a file by hand.

    `result` is what `drive` **returns**, which the harness's second detector reads - see
    `_graph_result`. `None` is the default because that is what every other stand-in in this module
    yields, and because `None` is what the real `run_arm_x` holds on the two paths that raised.
    """

    async def _drive(graph: Any, prompt: str, ledger: Any, respond: Any) -> Any:
        run_dir = Path(str(ledger["run_dir"]))
        run_dir.mkdir(parents=True, exist_ok=True)
        for name in documents:
            (run_dir / name).write_text(f"# {name} — written by the stand-in\n")
        if reason or trace_line is not None:
            line = (
                trace_line
                if trace_line is not None
                else json.dumps({"node": "escalate", "phase": "exit", "reason": reason})
            )
            with (run_dir / "trace.jsonl").open("a") as fh:
                fh.write(line + "\n")
        return result

    return _drive


def test_a_timed_out_trial_keeps_its_timeout_status_despite_its_halt_md(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timeout is not a halt.

    `_write_halt` gives a harness-cancelled trial the product's own `write_cancellation_halt`, so a
    timed-out trial's run directory holds a `HALT.md`. A detector that read the document's
    presence alone would relabel it `halted` - and `_outcomes.timeouts` is the block that reports the
    wall clock and the on-disk work of a trial the *instrument* cut off.
    """
    import autonomous_agent.cli as cli_mod

    async def _hang(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        raise TimeoutError("the harness stopped this trial")

    monkeypatch.setattr(cli_mod, "drive", _hang)
    _, ledger, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert (Path(ledger["run_dir"]) / "HALT.md").exists(), "the premise: the document is there"
    assert status == "timeout", "a trial the harness stopped is not a trial a gate refused"
    assert status != HALTED_STATUS
    assert "exceeded" in reason


def test_a_crashed_trial_keeps_its_error_status_despite_its_halt_md(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error is not a halt: the same rule on the other `_write_halt` path.

    An `error` trial's run directory holds a `HALT.md` too. Relabelling it would move real spend
    out of `billed_tokens_by_status["error"]`, and a figure would silently change meaning.
    """
    import autonomous_agent.cli as cli_mod

    async def _boom(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        raise RuntimeError("Read timed out.")

    monkeypatch.setattr(cli_mod, "drive", _boom)
    _, ledger, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert (Path(ledger["run_dir"]) / "HALT.md").exists()
    assert status == "error" and "Read timed out." in reason


def test_a_run_directory_with_no_terminal_document_stays_ok(
    tmp_path: Path, stubbed_pipeline: _Recorder
) -> None:
    """No terminal document at all is not a halt.

    `stubbed_pipeline`'s `drive` writes no terminal document, which is the shape every other
    `run_arm_x` test in this module runs under. "Neither document is there" is not a halt: it is a
    stand-in that did not write one, and on a real run it is the silent third outcome the product's own
    `cli._drive_or_halt` reports - not something this harness may reinterpret as a gate's refusal.
    """
    _, ledger, status, reason = _one_arm_x(tmp_path, stubbed_pipeline)[:4]

    run_dir = Path(ledger["run_dir"])
    assert not (run_dir / "HALT.md").exists() and not (run_dir / "status.md").exists()
    assert (status, reason) == ("ok", "")


def test_a_trial_that_halted_is_not_journalled_ok(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run refused at a gate is journalled `halted`, not as a completion.

    `partial_fan_out` is the reason used here, but nothing in the detector is specific to it.
    The reason has to travel into the journal:
    "arm X halted" and "arm X halted because it was paid for stories it did not deliver" are different
    findings, and only one of them tells an operator what to do next.
    """
    import autonomous_agent.cli as cli_mod

    monkeypatch.setattr(cli_mod, "drive", _drive_leaving("HALT.md", reason="partial_fan_out"))
    metrics, ledger, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert status == HALTED_STATUS
    assert "partial_fan_out" in reason
    # Everything else about the trial is still measured: a halt is an outcome, not an absence.
    assert metrics.wall_clock_s > 0
    assert (Path(ledger["run_dir"]) / "HALT.md").exists()


def test_the_halt_reason_is_read_from_the_trace_and_not_scraped_from_the_document(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trace is the record; `HALT.md` is prose addressed to a human.

    Same discipline as `_guidance_by_role`, which reads the gate's own trace event rather than the
    document the role wrote. Asserted by making the two disagree: the document names a reason the trace
    does not, and the journal must carry the trace's.
    """
    import autonomous_agent.cli as cli_mod

    async def _drive(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        run_dir = Path(str(ledger["run_dir"]))
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "HALT.md").write_text("# Run halted — design_rejected\n")
        with (run_dir / "trace.jsonl").open("a") as fh:
            fh.write(
                json.dumps({"node": "escalate", "phase": "exit", "reason": "tasks_rejected"}) + "\n"
            )

    monkeypatch.setattr(cli_mod, "drive", _drive)
    *_, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert status == HALTED_STATUS
    assert "tasks_rejected" in reason
    assert "design_rejected" not in reason


def _routed_halt_reasons() -> list[str]:
    """The product's gate-routed halt reasons, derived from `terminal.py` rather than listed here.

    `KEPT_THROUGH_COMPLETION` is the enumeration of exactly those reasons - the ones a completion does
    **not** supersede, because each is a deterministic refusal whose document is the only copy - and its
    own comment states the count. Derived rather than restated for the reason
    `tests/unit/test_terminal_nodes.py` derives the product's halt vocabulary from the source: a seventh
    routed reason then fails a test here rather than arriving as a trial silently journalled `ok`.
    """
    from autonomous_agent.nodes.terminal import KEPT_THROUGH_COMPLETION

    return sorted(KEPT_THROUGH_COMPLETION)


@pytest.mark.parametrize("halt_reason", _routed_halt_reasons())
def test_every_gate_routed_halt_reason_is_detected(
    halt_reason: str,
    tmp_path: Path,
    stubbed_pipeline: _Recorder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All six, because a detector that knows five is a detector that scores the sixth."""
    import autonomous_agent.cli as cli_mod

    monkeypatch.setattr(cli_mod, "drive", _drive_leaving("HALT.md", reason=halt_reason))
    *_, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert status == HALTED_STATUS
    assert halt_reason in reason


def test_a_halted_trial_round_trips_through_the_journal() -> None:
    """`as_dict` -> JSON -> `from_dict` passes a status through verbatim, and must keep doing so."""
    t = _trial("x", 1, status=HALTED_STATUS)
    t.reason = "the pipeline halted at a gate: partial_fan_out"
    back = Trial.from_dict(json.loads(json.dumps(t.as_dict())))
    assert back.status == HALTED_STATUS
    assert back.reason == t.reason


def test_a_halted_trial_is_not_scored_but_stays_visible_as_attempted() -> None:
    """A halted trial is excluded from the scores and stays visible.

    `summarise` scores `status == "ok"` only, so the halt is excluded by that filter - and
    `_outcomes` keeps it visible, because an invalidated trial
    aggregated away to `{"trials": 0}` is indistinguishable from a run that never started.
    """
    out = summarise([_trial("x", 1, status=HALTED_STATUS, touched=["ts-order-service"])])["x"]

    assert (
        out["trials"] == 0
    ), "a halt produced no status.md and no tasks.md; there is nothing to score"
    assert out["trials_attempted"] == 1
    assert out["by_status"] == {HALTED_STATUS: 1}


def test_a_halt_is_not_counted_as_a_timeout() -> None:
    """The `timeouts` block is evidence about the harness's own clock, and a halt is not evidence of it."""
    out = summarise([_trial("x", 1, status=HALTED_STATUS), _trial("x", 2, status="timeout")])["x"]

    assert out["timeouts"]["n"] == 1
    assert out["by_status"] == {HALTED_STATUS: 1, "timeout": 1}


def test_a_halted_trials_spend_is_still_reported() -> None:
    """It halted at a gate, which means it paid for every role up to that gate.

    `_unscored_spend`'s filter is the declared complement of what `summarise` scores, so the
    money appears under the `halted` status automatically rather than
    vanishing into a block that knows only a fixed list of statuses.
    """
    halted = _trial("x", 1, status=HALTED_STATUS)
    halted.metrics.usage.input_tokens = 4000
    halted.metrics.usage.token_source = TOKEN_SOURCE_ROLE_HARVEST
    spend = summarise([halted])["x"]["unscored_spend"]

    assert spend["billed_tokens_by_status"] == {HALTED_STATUS: 4000}
    assert spend["with_tokens"] == 1


def test_a_completed_run_with_only_status_md_stays_ok(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The healthy shape, and the one every paid arm-X completion has."""
    import autonomous_agent.cli as cli_mod

    monkeypatch.setattr(cli_mod, "drive", _drive_leaving("status.md"))
    *_, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert (status, reason) == ("ok", "")


def test_both_terminal_documents_present_stays_ok(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory holding both is a resumed run, and the completion is the later of the two.

    `terminal_artifact_written` answers `"status.md and HALT.md"` for it, which the product documents as
    the state a run -> cancel -> resume sequence reaches. This harness runs one attempt per run
    directory, so it should never see it - and if it does, the completion is not something to overwrite
    with a refusal an earlier attempt recorded.
    """
    import autonomous_agent.cli as cli_mod

    monkeypatch.setattr(
        cli_mod, "drive", _drive_leaving("status.md", "HALT.md", reason="design_rejected")
    )
    *_, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert (status, reason) == ("ok", "")


def test_an_unreadable_run_directory_neither_crashes_nor_becomes_a_halt(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """Two shapes of "could not look", and neither may invent an outcome.

    The two answer differently: a `run_dir`
    pointing at a **file** makes `(run_dir / "status.md").exists()` return False - `ENOTDIR` is
    swallowed - so the product's own check answers `None`, "neither document". A `run_dir` that cannot be
    turned into a path at all answers `TERMINAL_ARTIFACT_UNKNOWN`, and *that* is the case worth
    reporting: the check could not look, which is not the same claim as a run that did not halt.
    """
    import autonomous_agent.cli as cli_mod

    # A file where the directory should be: nothing found, nothing claimed.
    async def _repoint(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        broken = tmp_path / "not-a-directory"
        broken.write_text("x")
        ledger["run_dir"] = str(broken)

    monkeypatch.setattr(cli_mod, "drive", _repoint)
    *_, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)
    assert (status, reason) == ("ok", "")

    # ...and the shape the product answers `unknown` for, which is recorded out loud.
    async def _unreadable(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        ledger["run_dir"] = {"not": "a path"}

    monkeypatch.setattr(cli_mod, "drive", _unreadable)
    second = tmp_path / "second"
    second.mkdir()
    *_, status, reason, _, _ = _one_arm_x(second, stubbed_pipeline)
    assert (status, reason) == ("ok", "")
    assert "could not be read" in capsys.readouterr().err


def test_a_torn_final_trace_line_yields_a_halt_with_an_unrecorded_reason(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kill mid-write costs the reason, and it may not cost the outcome.

    The same rule `load_journal` and `_guidance_by_role` follow: skip the torn line, keep
    everything the file did say. The document is in the directory and there is no `status.md` beside it,
    so the run halted - and the reason says in as many words that it was not recovered rather than
    naming one the trace does not support.
    """
    import autonomous_agent.cli as cli_mod

    monkeypatch.setattr(
        cli_mod,
        "drive",
        _drive_leaving("HALT.md", trace_line='{"node": "escalate", "phase": "exit", "reas'),
    )
    *_, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert status == HALTED_STATUS
    assert "not recorded" in reason


def test_a_raising_terminal_artifact_check_cannot_cost_the_trial(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """Nothing added to `run_arm_x` may raise: it runs on a trial that has already been paid for.

    The product's own function promises never to raise, and this asserts the harness does not depend on
    that promise - the same belt-and-braces `main` puts around `token_log_line`, for the same reason: a
    report about a trial must never be able to lose the trial.
    """
    import autonomous_agent.cli as cli_mod
    import autonomous_agent.nodes.terminal as terminal_mod

    monkeypatch.setattr(cli_mod, "drive", _drive_leaving("HALT.md", reason="design_rejected"))

    def _boom(ledger: Any) -> str:
        raise RuntimeError("the run directory moved")

    monkeypatch.setattr(terminal_mod, "terminal_artifact_written", _boom)
    metrics, _, status, _, sandbox, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert status in TRIAL_STATUSES
    assert metrics.wall_clock_s > 0
    assert sandbox == SANDBOX_MOUNTED
    assert "the run directory moved" in capsys.readouterr().err


def test_the_journal_status_vocabulary_is_a_constant_the_module_cannot_depart_from() -> None:
    """`Trial.status`'s inventory is data, with this test behind it.

    This derives the statuses the module actually *writes* from its own source - an undeclared one
    then fails here rather than arriving silently in a journal a report is written from.

    Every status this module produces is assigned to a local named `status`, which is what makes the
    scan total; the statuses written as named constants have no literal to
    find, which is why they are added back before the comparison.

    **The bound.** A status written only through a *local* name -
    `status, reason = stopped, stop_reason`, which is how `graph_not_completed` reaches the journal - is
    invisible to an AST scan for literals, so the add-back set is hand-maintained and a value could in
    principle be declared, added back, and never written. What the test does guarantee is two
    directions: a literal this module writes but the tuple does not declare
    fails the second assertion, and a value the tuple declares that is neither written as a literal nor
    named here fails the third.
    """
    import ast

    from autonomous_agent.harness import abx_harness

    tree = ast.parse(Path(abx_harness.__file__).read_text())
    written: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.keyword)
            and node.arg == "status"
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            written.add(node.value.value)
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            # `status = "..."` and `status, reason = "...", "..."`, which is the form `run_arm_x` uses.
            if (
                isinstance(target, ast.Name)
                and target.id == "status"
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                written.add(node.value.value)
            if not isinstance(target, ast.Tuple) or not isinstance(node.value, ast.Tuple):
                continue
            for name, value in zip(target.elts, node.value.elts):
                if (
                    isinstance(name, ast.Name)
                    and name.id == "status"
                    and isinstance(value, ast.Constant)
                    and isinstance(value.value, str)
                ):
                    written.add(value.value)

    #: The statuses written as named constants rather than as literals, which the scan cannot see.
    #: `stopped` is written by `abx_benchmark.close_stopped_run` for a trial a signal cut, through
    #: the constant.
    named = {
        HALTED_STATUS,
        BUDGET_STOPPED_STATUS,
        GRAPH_NOT_COMPLETED_STATUS,
        abx_harness.STOPPED_STATUS,
    }

    assert written, "the scan found no status literal at all, so it is measuring nothing"
    assert written <= set(TRIAL_STATUSES), f"undeclared status(es): {written - set(TRIAL_STATUSES)}"
    assert written | named == set(TRIAL_STATUSES)
    assert len(TRIAL_STATUSES) == len(set(TRIAL_STATUSES))
    # Eight, and the count is asserted rather
    # than described so that a ninth has to be a decision.
    assert len(TRIAL_STATUSES) == 8


#
# --- arm X needs a dollar ceiling, and it is enforced between trials ---
#
# Arm X's only in-flight bound is wall clock, and a trial that spends fast stays inside the clock.
# In-flight enforcement for
# arm X would mean changing the product, so the ceiling is checked **between** trials: a trial already
# running is never interrupted, and the next one is refused before it starts.
#
# Two hazards these tests pin:
#
# * **A guard that can never fire.** `Metrics.cost_usd` is `None` for every arm-X trial, structurally -
#   its only writer is `parse_stream`, which is arm B's transcript reader - beside a populated
#   `usage.billed_tokens`. A ceiling reading that field would be inert forever. So the trial is
#   priced from `usage`, and an unpriceable trial is a **named
#   non-figure** rather than a $0.00 that reads as free.
# * **A ceiling checked against a floor.** Arm X's token counts are a harvest - every completed model
#   call, missing whatever was in flight - so the spend the guard compares is a lower bound and the
#   ceiling can be overshot. The block and the help text have to say so, or the flag implies a guarantee
#   it cannot give. It is also a *modelled* Bedrock-list figure, which is not the same instrument as
#   a provider-billed ceiling and is not comparable with it.


#: One MTok of input at whatever the pinned Bedrock list price is. Every dollar figure below is a
#: multiple of this rather than a literal, so a price-list change moves the fixture and not the test:
#: what is asserted is the decision, and `test_accounting.py` owns the arithmetic.
_MTOK_USD = modelled_cost_usd(Usage(input_tokens=1_000_000))


def _arm_x_spent(
    trial: int,
    *,
    mtoks: float = 1.0,
    status: str = "ok",
    partial: bool = False,
    models: list[ModelUsage] | None = None,
) -> Trial:
    """One recorded arm-X trial that spent `mtoks` MTok of input, priced from its usage.

    `cost_usd` is deliberately left `None`: that is what every real arm-X row carries, and a fixture
    that filled it in would test a field the guard must not read.
    """
    t = _trial("x", trial, status=status, touched=["ts-order-service"])
    t.metrics.usage.input_tokens = int(1_000_000 * mtoks)
    t.metrics.usage.partial = partial
    if models is not None:
        t.metrics.usage.models = models
    assert t.metrics.cost_usd is None
    return t


def test_the_ceiling_refuses_the_next_arm_x_trial_once_the_projection_reaches_it() -> None:
    """The guard itself: stop when `spent + estimate >= ceiling`, and say the arithmetic out loud.

    Both numbers are in the refusal because "the run stopped early" is not actionable and "it had spent
    $x of a $y ceiling and the next trial was estimated at $z" is: the operator's next decision is
    whether to raise the ceiling or accept the trials they have.
    """
    done = [_arm_x_spent(1), _arm_x_spent(2)]
    # Two MTok spent, one MTok estimated for the next trial, ceiling at 2.5: 3 >= 2.5, so refuse.
    stop = cost_ceiling_stop(CostCeiling(ceiling_usd=2.5 * _MTOK_USD), done, PIPELINE_ARM)

    assert stop
    assert f"{2 * _MTOK_USD:.4f}" in stop, "the spend so far has to be in the refusal"
    assert f"{2.5 * _MTOK_USD:.4f}" in stop, "...and so does the ceiling it was compared against"

    # ...and the same journal against a ceiling the projection does not reach starts the next trial.
    assert cost_ceiling_stop(CostCeiling(ceiling_usd=4 * _MTOK_USD), done, PIPELINE_ARM) == ""


def test_the_projection_prefers_the_flag_then_the_largest_priced_trial() -> None:
    """Three terms, in order, because the degenerate one can overshoot by a trial and must be stated.

    With no flag the estimate is the largest arm-X trial recorded so far, which is the most expensive
    thing the next trial could plausibly cost. With neither a flag nor a priced trial it is 0.0, and the
    guard degenerates to "stop once the ceiling is already spent" - i.e. it can overshoot by one trial.
    That is a real bound of a between-trials guard and is named in the flag's help rather than hidden.
    """
    done = [_arm_x_spent(1, mtoks=1.0), _arm_x_spent(2, mtoks=3.0)]
    ceiling = 6 * _MTOK_USD

    # 4 spent + 3 (the largest recorded) = 7 >= 6.
    assert cost_ceiling_stop(CostCeiling(ceiling_usd=ceiling), done, PIPELINE_ARM)
    # ...and with the flag given, the flag is the estimate: 4 + 1 = 5 < 6.
    assert (
        cost_ceiling_stop(CostCeiling(ceiling_usd=ceiling, trial_usd=_MTOK_USD), done, PIPELINE_ARM)
        == ""
    )
    # Nothing spent and nothing to estimate from: the ceiling is not reached, so the first trial runs.
    assert cost_ceiling_stop(CostCeiling(ceiling_usd=ceiling), [], PIPELINE_ARM) == ""


def test_the_ceiling_is_never_consulted_for_arm_b() -> None:
    """Arm X's between-trials ceiling must never stop an agent arm.

    The agent arms carry no `--max-budget-usd` (see `test_arm_b.py`), so their only per-trial
    guard is the clock — and arm X's ceiling must never reach them: it
    prices a Bedrock-list-modelled floor, and stopping an agent arm on it would bound the arms
    on two different instruments nobody could compare.
    """
    over = [_arm_x_spent(1, mtoks=10.0)]
    ceiling = CostCeiling(ceiling_usd=_MTOK_USD)

    assert cost_ceiling_stop(ceiling, over, PIPELINE_ARM), "the premise: arm X is over its ceiling"
    assert cost_ceiling_stop(ceiling, over, SINGLE_AGENT_ARM) == ""
    assert cost_ceiling_stop(ceiling, over, NO_LOREKEEPER_ARM) == ""

    # And arm B's argv carries no ceiling of its own. Mirrors `test_arm_b.py`.
    argv = agent_arm_argv(prompt="p", worktree=Path("/tmp/wt"), mcp_config=None, model=None)
    assert "--max-budget-usd" not in argv


def test_a_trial_already_in_flight_is_never_interrupted() -> None:
    """The design constraint: enforcement is between trials, so the trial that crosses the line finishes.

    In-flight enforcement would mean changing the pipeline, and interrupting a
    paid trial mid-graph would buy a partial artifact set and lose the money anyway. So the crossing
    trial keeps `ok` and its **full** priced cost - nothing is truncated or pro-rated - and the *next*
    trial is the one refused.
    """
    crossed = _arm_x_spent(1, mtoks=3.0)
    ceiling = CostCeiling(ceiling_usd=2 * _MTOK_USD)

    assert crossed.status == "ok"
    assert _trial_cost_usd(crossed) == pytest.approx(3 * _MTOK_USD)
    assert summarise([crossed])["x"]["trials"] == 1, "the trial that overshot is still a completion"
    assert cost_ceiling_stop(ceiling, [crossed], PIPELINE_ARM)


def test_a_prevented_trial_is_neither_a_completion_nor_a_failure() -> None:
    """It never ran, so it may not read as either - and it must round-trip through the journal.

    The empty `Score()` is what makes it safe: `touched` is empty so there is no scoreable diff, and
    `gate_ran` is False so `no_regressions` is False. A prevented trial can never read as gate-clean.
    """
    t = Trial(
        task_id="t",
        arm=PIPELINE_ARM,
        trial=4,
        status=BUDGET_STOPPED_STATUS,
        reason="arm-X ceiling reached: spent $9.0000 of $9.0000",
    )

    assert t.metrics.usage.billed_tokens == 0
    assert t.metrics.usage.token_source == TOKEN_SOURCE_UNRECORDED
    assert t.score.touched == [] and t.score.no_regressions is False

    back = Trial.from_dict(json.loads(json.dumps(t.as_dict())))
    assert back.status == BUDGET_STOPPED_STATUS
    assert back.reason == t.reason
    assert back.metrics.usage.billed_tokens == 0

    out = summarise([_arm_x_spent(1), t])["x"]
    assert out["trials"] == 1, "a prevented trial is not scored"
    assert out["by_status"] == {"ok": 1, BUDGET_STOPPED_STATUS: 1}
    assert out["timeouts"]["n"] == 0, "the money ran out; the clock did not"


def test_a_generation_stopped_by_the_ceiling_does_not_read_as_a_short_run() -> None:
    """`trials: 2` from a run asked for 5 is otherwise indistinguishable from `--trials 2`.

    An instrument's own decision must not be aggregated away into something that looks
    like a configured measurement - so the stop is reported beside the scores, with the arithmetic that
    produced it and a sentence saying what the missing trials mean.
    """
    ceiling = CostCeiling(ceiling_usd=2 * _MTOK_USD)
    prevented = Trial(task_id="t", arm=PIPELINE_ARM, trial=3, status=BUDGET_STOPPED_STATUS)
    out = summarise([_arm_x_spent(1), _arm_x_spent(2), prevented], ceiling=ceiling)["x"]

    block = out["cost_ceiling"]
    assert block["stopped"] is True
    assert block["at_trial"] == 3
    assert block["trials_prevented"] == 1
    assert block["ceiling_usd"] == pytest.approx(2 * _MTOK_USD)
    assert block["spend_usd"] == pytest.approx(2 * _MTOK_USD)
    assert block["pricing"] == PRICING_AGGREGATE
    assert block["spend_is_floor"] is False
    assert "--trials" in block["not_a_short_run"]

    # A generation that ran to completion gets no block at all: a column that always reads "not
    # stopped" is one a reader takes for a measurement. Same rule as `plan_only` and `unscored_spend`.
    assert "cost_ceiling" not in summarise([_arm_x_spent(1)], ceiling=ceiling)["x"]
    assert "cost_ceiling" not in summarise([_arm_x_spent(1)], ceiling=ceiling)["b"]


def test_the_guard_is_inert_and_invisible_when_no_ceiling_is_given() -> None:
    """The default. No flag means no ceiling: nothing is stopped and no block is reported."""
    done = [_arm_x_spent(1, mtoks=100.0)]
    assert cost_ceiling_stop(CostCeiling(), done, PIPELINE_ARM) == ""
    assert "cost_ceiling" not in summarise(done)["x"]


def test_a_prevented_trial_is_not_counted_in_the_unscored_spend() -> None:
    """It spent nothing, and `unscored_spend`'s two counts are a sentence about missing money.

    `n` against `with_tokens` is documented as how much of this arm's cost remains inferable only from
    wall clock. A trial that never started inflates the first without the second, which would make that
    sentence false by exactly one trial.
    """
    crashed = _arm_x_spent(1, status="error")
    crashed.metrics.usage.token_source = TOKEN_SOURCE_ROLE_HARVEST
    prevented = Trial(task_id="t", arm=PIPELINE_ARM, trial=2, status=BUDGET_STOPPED_STATUS)

    spend = summarise([crashed, prevented])["x"]["unscored_spend"]
    assert spend["n"] == 1, "the prevented trial has no unmeasured spend to account for"
    assert spend["with_tokens"] == 1
    assert spend["billed_tokens_by_status"] == {"error": 1_000_000}


def test_an_absent_cost_never_reads_as_zero_and_never_crashes_the_guard() -> None:
    """Three shapes of "cannot be priced", and none of them may become $0.00.

    A zero would be indistinguishable from a trial that spent nothing: a figure
    an instrument could not produce must stay distinguishable from a figure it measured. So the trial is
    reported as unpriced and the spend record says how many of its trials are in that state.
    """
    # 1. `cost_usd is None`, which is every real arm-X trial. Priced from usage regardless.
    plain = _arm_x_spent(1)
    assert plain.metrics.cost_usd is None
    assert _trial_cost_usd(plain) == pytest.approx(_MTOK_USD)

    # 2. `usage.models == []`, an arm-X trial without attribution. The aggregate is the
    #    right answer here, and `per_model_cost_usd` is what must not be called: it raises.
    assert plain.metrics.usage.models == []
    with pytest.raises(ValueError):
        per_model_cost_usd(plain.metrics.usage)

    # 3. An unpinned model id, which is what a model missing from the price table looks like.
    unknown = _arm_x_spent(
        2,
        models=[
            ModelUsage(
                model_id="us.anthropic.claude-opus-9",
                canonical_model="claude-opus-9",
                input_tokens=1_000_000,
            )
        ],
    )
    with pytest.raises(UnknownModelRate):
        per_model_cost_usd(unknown.metrics.usage)
    assert _trial_cost_usd(unknown) is None, "unpriced is a named non-figure, never 0.0"

    spend = arm_x_spend([unknown])
    assert spend.usd == 0.0, "an unpriceable trial contributes nothing rather than a guessed figure"
    assert spend.trials_unpriced == 1, "...and the gap is counted, so the 0.0 is not read as free"
    assert spend.pricing == PRICING_UNPRICED

    # **A stated bound, not a silent one: a ceiling cannot bound spend it cannot price.** With nothing
    # priceable the guard decides "start the trial" rather than raising or inventing a figure - the
    # alternative is refusing a run because a model id is new, which is a worse failure than an
    # unenforced ceiling. What must not happen is the gap disappearing, so when the guard *does* fire it
    # says how many trials are missing from the figure it fired on.
    assert cost_ceiling_stop(CostCeiling(ceiling_usd=_MTOK_USD), [unknown], PIPELINE_ARM) == ""
    stop = cost_ceiling_stop(
        CostCeiling(ceiling_usd=_MTOK_USD), [unknown, _arm_x_spent(3)], PIPELINE_ARM
    )
    assert stop
    assert "unpriced" in stop and "1 trial(s) could not be priced" in stop


def test_a_priced_per_model_trial_is_labelled_as_such() -> None:
    """The precedence `token_log_line` already follows: per-model where the breakdown exists."""
    attributed = _arm_x_spent(
        1,
        models=[
            ModelUsage(
                model_id="us.anthropic.claude-opus-5",
                canonical_model="claude-opus-5",
                input_tokens=1_000_000,
            )
        ],
    )
    spend = arm_x_spend([attributed])
    assert spend.pricing == PRICING_PER_MODEL
    assert spend.usd == pytest.approx(per_model_cost_usd(attributed.metrics.usage))
    assert spend.trials_unpriced == 0


def test_a_floor_is_counted_toward_the_spend_and_flagged_as_one() -> None:
    """A harvested figure is a lower bound, so a ceiling checked against it can be overshot.

    Counted rather than dropped - a floor is the best evidence there is that money was spent - and
    flagged, because a ceiling that implies a guarantee it cannot give is worse than no ceiling.
    """
    floor = _arm_x_spent(1, partial=True)
    floor.metrics.usage.token_source = TOKEN_SOURCE_ROLE_HARVEST
    spend = arm_x_spend([floor])

    assert spend.usd == pytest.approx(_MTOK_USD), "a floor still counts toward the spend"
    assert spend.is_floor is True

    prevented = Trial(task_id="t", arm=PIPELINE_ARM, trial=2, status=BUDGET_STOPPED_STATUS)
    block = summarise([floor, prevented], ceiling=CostCeiling(ceiling_usd=_MTOK_USD))["x"][
        "cost_ceiling"
    ]
    assert block["spend_is_floor"] is True
    assert "floor" in block["not_a_short_run"]
    assert "floor" in cost_ceiling_stop(CostCeiling(ceiling_usd=_MTOK_USD), [floor], PIPELINE_ARM)


def test_a_prevented_trial_does_not_block_its_own_retry_on_resume() -> None:
    """A resume with a raised ceiling must re-run what the ceiling prevented.

    `already` is the resume key - `(arm, trial)` pairs not to spend again - and a prevented trial is
    recorded in the journal without having run. Left in the set, `--arm-x-budget-usd 20` on a resume
    would skip exactly the trials the operator raised the ceiling to buy.
    """
    done = _arm_x_spent(1)
    prevented = Trial(task_id="t", arm=PIPELINE_ARM, trial=2, status=BUDGET_STOPPED_STATUS)

    assert already_recorded([done, prevented]) == {(PIPELINE_ARM, 1)}
    # ...and a trial that really did run, in any other status, is still not re-charged.
    for status in ("ok", "blocked", "error", "timeout", HALTED_STATUS):
        row = _trial("x", 3, status=status)
        assert (PIPELINE_ARM, 3) in already_recorded([row])


def test_a_non_positive_ceiling_is_refused_before_anything_is_spent() -> None:
    """Operator error, reported pre-spend, which is what exit code 2 means in this module.

    A ceiling of 0 or less is not a ceiling: it stops the first trial before the run does anything, so
    the operator has typed something they did not mean. Refusing costs nothing; accepting it produces a
    run directory with one prevented row and no measurement.
    """
    assert cost_ceiling_refusal(None, None) == ""
    assert cost_ceiling_refusal(6.0, 1.0) == ""
    for bad in (0.0, -1.0):
        assert "--arm-x-budget-usd" in cost_ceiling_refusal(bad, None)
        assert "--arm-x-trial-budget-usd" in cost_ceiling_refusal(None, bad)


def test_a_trial_budget_at_or_above_the_ceiling_is_refused_before_anything_is_spent() -> None:
    """A pair that passes both `<= 0` checks and buys nothing.
    The projection is `spent + estimate >= ceiling`, so with $0.00 spent a per-trial figure at or
    above the ceiling refuses arm X's first trial at runtime - a journalled `budget_stopped` row and
    a generation that bought no arm-X measurement, with no upfront notice. The `<= 0` precedent's own
    words apply: whoever typed the pair meant something else, so it is refused before anything is
    spent, naming both flags, the projection rule, and the repair.
    """
    for trial_usd in (6.0, 7.0):  # equal to the ceiling and above it are both refused
        refusal = cost_ceiling_refusal(6.0, trial_usd)
        assert "--arm-x-budget-usd" in refusal
        assert "--arm-x-trial-budget-usd" in refusal
        assert "spent + estimate >= ceiling" in refusal
        assert "well below" in refusal
    # Strictly below the ceiling the pair is usable; the ceiling alone always was.
    assert cost_ceiling_refusal(6.0, 5.99) == ""
    assert cost_ceiling_refusal(6.0, None) == ""


def test_a_trial_budget_with_no_ceiling_warns_that_it_bounds_nothing() -> None:
    """`cost_ceiling_stop` returns `""` before reading the flag, so the flag alone is inert.
    `--arm-x-trial-budget-usd` is only the projection term in `spent + estimate >= ceiling`; with no
    ceiling that check never runs, so an operator who types a per-trial bound gets no bound and no
    notice. Stated on stderr rather than refused - the `cost_ceiling_inert_warning` precedent: an
    unenforced bound is announced, not fatal, because the run is otherwise exactly what was asked
    for.
    """
    line = trial_budget_inert_warning(None, 2.0)
    assert "--arm-x-trial-budget-usd" in line
    assert "--arm-x-budget-usd" in line
    # Every configuration where the flag is enforceable - or absent - stays silent.
    assert trial_budget_inert_warning(6.0, 2.0) == ""
    assert trial_budget_inert_warning(6.0, None) == ""
    assert trial_budget_inert_warning(None, None) == ""


def test_a_prevented_trial_a_resume_went_on_to_run_is_no_longer_a_stop() -> None:
    """A resume after a ceiling stop, driven on a money-free dry run of `main`.

    Sequence: `--arm-x-budget-usd 3` stops the generation at trial 2 and journals the prevented row;
    the operator raises the ceiling and resumes; `already_recorded` correctly re-runs trial 2, so the
    journal ends up holding **both** rows for `(b, 2)` - the append-only journal keeps the earlier
    attempt's account, which is the same rule every other field here follows.

    What that must not do is leave the resumed generation reporting `stopped: true` with nothing
    missing: the record is kept, and the later fact wins where the two describe the same trial.
    """
    ran = _arm_x_spent(2)
    prevented = Trial(task_id="t", arm=PIPELINE_ARM, trial=2, status=BUDGET_STOPPED_STATUS)
    ceiling = CostCeiling(ceiling_usd=3.0)

    assert "cost_ceiling" in summarise([prevented], ceiling=ceiling)["x"]
    assert "cost_ceiling" not in summarise([prevented, ran], ceiling=ceiling)["x"]

    # ...and a generation still holding an unretried stop reports it, at the first trial missing.
    later = Trial(task_id="t", arm=PIPELINE_ARM, trial=3, status=BUDGET_STOPPED_STATUS)
    block = summarise([prevented, ran, later], ceiling=ceiling)["x"]["cost_ceiling"]
    assert block["at_trial"] == 3
    assert block["trials_prevented"] == 1


#
# --- the *product's* own execution budget: a graph that returned without completing ---
#
# This needs the **opposite instrument** to the halt detector above. `run_arm_x` sets
# `status, reason = "ok", ""` before it invokes the graph, and Strands' `set_execution_timeout` **returns
# rather than raises**: `GraphState.should_continue` fails, `_execute_graph` sets `Status.FAILED` and
# returns, and `invoke_async` hands back a `GraphResult`. The harness sees no exception, so unless
# it reads that result the trial is **scored** - averaged into cost, tokens, the gate ratio and
# every derived multiple - with no `status.md`, no `tasks.md` and usually no code.
#
# **This is the path a slow trial is designed to take, not an exotic one.** Arm X's own cap is the
# product's declared budget plus `ARM_X_OVERHEAD_ALLOWANCE_S`, deliberately, so the product's clock is
# meant to fire first.
#
# **The two halves are disjoint, and neither instrument can see the other's case.** A gate refusal leaves
# the graph `COMPLETED` with a `HALT.md` in the run directory, so `_halt_verdict` catches it and
# `GraphResult.status` cannot. A graph that exhausted its own budget leaves `ledger.json`, `seed.json` and
# `workspace/` and **neither terminal document**, so `_halt_verdict` correctly reads "not a halt" and
# only the result object can say. The two checks run side by side, and
# `test_a_gate_refusal_is_still_detected_beside_the_graph_check`
# is the pin that the graph check does not shadow the directory one.


def _graph_result(
    status: Any = None,
    *,
    failed_nodes: int = 0,
    executed: tuple[str, ...] = ("business", "req_gate"),
    execution_time_ms: int = 3_601_000,
) -> Any:
    """A `GraphResult` stand-in, shaped as `terminal.graph_outcome` and `accounting` both read one.

    The real `Status` enum rather than a string of this module's own: the product compares against
    `Status.COMPLETED.value`, so a stand-in that spelled its own status would pin the harness against a
    vocabulary Strands owns - which is the same reason `_routed_halt_reasons` derives its list from
    `terminal.py` instead of listing it.

    `results` is empty and `accumulated_usage` is `{}` because that is the honest shape of a graph that
    gave up part-way: `graph_outcome` reads per-node statuses out of the first and `accounting` reads
    cache tokens out of the second, and a trial stopped mid-run has nothing to put in either.
    """
    from strands.multiagent.base import Status

    return SimpleNamespace(
        status=Status.FAILED if status is None else status,
        failed_nodes=failed_nodes,
        execution_order=[SimpleNamespace(node_id=name) for name in executed],
        results={},
        execution_time=execution_time_ms,
        accumulated_usage={},
    )


def test_a_graph_that_did_not_complete_is_not_journalled_ok(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The product's own clock fires, nothing raises, and the trial is not scored as `ok`.

    The reason has to carry what the *object* knows and stop there. `graph_outcome`'s docstring is
    explicit that a timed-out result is `status=FAILED, failed_nodes=0` and is indistinguishable on the
    object alone from a node-execution cap the product never sets, because Strands drops
    `should_continue`'s reason string - it is on no attribute of the result. So the stop shape is asserted
    and the budget is offered as what the configuration implies, and the journal says which is which.
    """
    import autonomous_agent.cli as cli_mod

    # Pinned rather than inherited, so the figure the reason quotes is this test's and not the shell's.
    monkeypatch.setenv("AA_EXECUTION_TIMEOUT", "1234")
    monkeypatch.setattr(cli_mod, "drive", _drive_leaving(result=_graph_result()))
    metrics, ledger, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert status == GRAPH_NOT_COMPLETED_STATUS, "a graph that gave up is not a completion"
    # Every figure below is one the result object actually carried.
    assert "failed" in reason, "the status the graph itself reported"
    assert "3601.0 s" in reason, "the graph's own execution_time..."
    assert "1234 s" in reason, "...against the budget this run declared"
    assert "req_gate" in reason, "and the nodes it had got through"
    # ...and the two words that keep the inference honest.
    assert "asserted" in reason and "inferred" in reason
    # A stop is an outcome, not an absence: everything else about the trial is still measured.
    assert metrics.wall_clock_s > 0
    assert ledger["run_dir"]


def test_a_gate_refusal_is_still_detected_beside_the_graph_check(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two checks are additive.

    A gate refusal leaves the graph `COMPLETED` (`escalate` is a `FunctionNode` that *returns*
    `{"halted": True, ...}`), so the graph check must not fire on it and `_halt_verdict` must still run.
    Two ways to get this wrong, both of which fail here: firing on a completed graph, and moving the
    directory check behind a `status != "ok"` gate the graph check has already tripped.
    """
    from strands.multiagent.base import Status

    import autonomous_agent.cli as cli_mod

    monkeypatch.setattr(
        cli_mod,
        "drive",
        _drive_leaving("HALT.md", reason="partial_fan_out", result=_graph_result(Status.COMPLETED)),
    )
    *_, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert status == HALTED_STATUS, "the directory check is still the instrument for a gate refusal"
    assert status != GRAPH_NOT_COMPLETED_STATUS
    assert "partial_fan_out" in reason, "and the gate's own reason still reaches the journal"


def test_a_healthy_trial_is_untouched_by_the_graph_check(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shape every paid arm-X completion has, and the one the detector must be invisible to."""
    from strands.multiagent.base import Status

    import autonomous_agent.cli as cli_mod

    monkeypatch.setattr(
        cli_mod, "drive", _drive_leaving("status.md", result=_graph_result(Status.COMPLETED))
    )
    _, ledger, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert (status, reason) == ("ok", "")
    # ...and no halt document was invented for a run that completed.
    assert not (Path(ledger["run_dir"]) / "HALT.md").exists()


def test_the_products_own_halt_document_is_written_for_a_graph_that_gave_up(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A graph that did not complete leaves a `HALT.md`, as the timeout path does through `_write_halt`.

    This harness bypasses `run_pipeline` to keep
    the `GraphResult` - the only place a token count survives a crash - so it owes what it bypassed, and
    the floor it owes here is that a run ends in `status.md` or `HALT.md` and never in nothing.
    `write_incomplete_halt` is the product's own writer, so the document a benchmark trial leaves is
    byte-identical in shape to the one a CLI run would have left, and the trace event a consumer filters
    on lands too.
    """
    import autonomous_agent.cli as cli_mod
    from autonomous_agent.nodes.terminal import GRAPH_NOT_COMPLETED

    monkeypatch.setattr(cli_mod, "drive", _drive_leaving(result=_graph_result()))
    _, ledger, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert status == GRAPH_NOT_COMPLETED_STATUS
    halt = (Path(ledger["run_dir"]) / "HALT.md").read_text()
    assert f"# Run halted — {GRAPH_NOT_COMPLETED}" in halt
    # The product's own account of the same facts, addressed to a human rather than to a journal.
    assert "execution limits" in halt
    trace = (Path(ledger["run_dir"]) / "trace.jsonl").read_text()
    assert '"phase": "not_completed"' in trace
    assert '"halt": "written"' in trace
    # And the journal's own sentence is worded from what actually landed, not from what was attempted.
    assert "HALT.md was written" in reason


def test_a_trial_with_no_graph_result_at_all_keeps_the_status_it_already_had(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two paths that leave `result is None`, asserted rather than trusted.

    `graph_outcome(None)` answers `unexpected_status`, i.e. **not completed**, so an ungated check would
    relabel a crash and a harness timeout as the product's own budget firing, and it would destroy
    the `timeout` status that `_outcomes` reports. Both directions are here
    because they are two different `except` clauses in `run_arm_x`.
    """
    import autonomous_agent.cli as cli_mod

    async def _boom(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        raise RuntimeError("Read timed out.")

    monkeypatch.setattr(cli_mod, "drive", _boom)
    *_, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)
    assert status == "error" and "Read timed out." in reason

    async def _hang(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        raise TimeoutError("the harness stopped this trial")

    monkeypatch.setattr(cli_mod, "drive", _hang)
    second = tmp_path / "second"
    second.mkdir()
    *_, status, reason, _, _ = _one_arm_x(second, stubbed_pipeline)
    assert status == "timeout" and "exceeded" in reason


def test_the_spend_of_a_stopped_graph_is_reported_and_a_prevented_trials_is_not() -> None:
    """One test for both halves, because the distinction is exactly what could silently collapse.

    A graph that ran to its own budget has spent **the most of any failing run** - `cli.py` says so in as
    many words - so its tokens must appear in `unscored_spend`. `budget_stopped` is the opposite case and
    is excluded from that block's `n` on stated grounds: the ceiling refused to *start* it, so it has no
    unmeasured spend to account for, and counting it would make "n minus with_tokens is how much of this
    arm's cost is inferable only from wall clock" false by one trial. Asserting both here is what stops
    an edit adding this status to the exclusion beside it.
    """
    stopped = _trial("x", 1, status=GRAPH_NOT_COMPLETED_STATUS)
    stopped.metrics.usage.input_tokens = 9000
    stopped.metrics.usage.token_source = TOKEN_SOURCE_ROLE_HARVEST
    prevented = Trial(task_id="t", arm=PIPELINE_ARM, trial=2, status=BUDGET_STOPPED_STATUS)
    prevented.metrics.usage.input_tokens = 11  # never spent; here to prove it is not counted

    spend = summarise([stopped, prevented])["x"]["unscored_spend"]

    assert spend["billed_tokens_by_status"] == {GRAPH_NOT_COMPLETED_STATUS: 9000}
    assert spend["with_tokens"] == 1
    assert spend["n"] == 1, "the prevented trial has no unmeasured spend to account for"
    assert BUDGET_STOPPED_STATUS not in spend["billed_tokens_by_status"]


def test_a_stopped_graph_is_not_counted_as_a_harness_timeout() -> None:
    """The `timeouts` block is evidence about **this harness's** cap and may not be widened.

    The product's clock and the harness's cap are two different instruments measuring two different
    decisions, and the whole reason arm X's cap is the declared budget plus an allowance is so that they
    fire in a known order. Conflating them would corrupt what the block means: killed trials, with
    their wall clocks and their on-disk work.
    """
    out = summarise(
        [
            _trial("x", 1, status=GRAPH_NOT_COMPLETED_STATUS),
            _trial("x", 2, status="timeout"),
        ]
    )["x"]

    assert out["timeouts"]["n"] == 1, "one harness timeout, not two"
    assert out["by_status"] == {GRAPH_NOT_COMPLETED_STATUS: 1, "timeout": 1}


def test_a_stopped_graph_is_not_scored_but_stays_visible_as_attempted() -> None:
    """A graph that did not complete is excluded from the scores and stays visible.

    `summarise` scores `status == "ok"` only, so the exclusion is automatic - and that is the assertion.
    What must not happen is the trial vanishing: `{"trials": 0}` with nothing naming the cause is
    indistinguishable from a run that never started, which is what `_outcomes` prevents.
    """
    out = summarise(
        [_trial("x", 1, status=GRAPH_NOT_COMPLETED_STATUS, touched=["ts-order-service"])]
    )["x"]

    assert out["trials"] == 0, "there is no status.md and no tasks.md; there is nothing to score"
    assert out["trials_attempted"] == 1
    assert out["by_status"] == {GRAPH_NOT_COMPLETED_STATUS: 1}


def test_a_stopped_graph_round_trips_through_the_journal() -> None:
    """`as_dict` -> JSON -> `from_dict` passes a status through verbatim, and must keep doing so.

    The journal carries `status` and
    `reason` as strings, so this value needs no schema change and every recorded row still loads.
    """
    t = _trial("x", 1, status=GRAPH_NOT_COMPLETED_STATUS)
    t.reason = "the graph returned without completing and raised nothing: status 'failed'"
    back = Trial.from_dict(json.loads(json.dumps(t.as_dict())))
    assert back.status == GRAPH_NOT_COMPLETED_STATUS
    assert back.reason == t.reason


def test_a_stopped_graph_stays_already_recorded_on_a_resume() -> None:
    """It ran, and it was paid for - so a resume must not buy it again.

    The opposite of `budget_stopped`, which is excluded from `already_recorded` precisely because it never
    ran: leaving that one in would make a raised ceiling skip the trials it was raised to buy. This trial
    spent the most of any failing shape, so re-running it would spend that money twice and journal two rows
    for one ordinal.
    """
    stopped = _trial("x", 1, status=GRAPH_NOT_COMPLETED_STATUS)
    prevented = Trial(task_id="t", arm=PIPELINE_ARM, trial=2, status=BUDGET_STOPPED_STATUS)

    assert already_recorded([stopped, prevented]) == {(PIPELINE_ARM, 1)}


def test_a_raising_graph_reader_cannot_cost_the_trial(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """Nothing added to `run_arm_x` may raise: it runs on a trial that has already been paid for.

    `graph_outcome` is documented as unable to raise, and this asserts the harness does not *depend* on
    somebody else's promise - the same belt-and-braces `main` puts around `token_log_line` and
    `_halt_verdict` puts around `terminal_artifact_written`. It fails before there is a verdict at all, so
    the bound is stated in the assertion: the trial keeps whatever status it had, which here is `ok`. A
    check that could not look may not invent an outcome, and defaulting to `graph_not_completed` would
    relabel every healthy trial the day that import broke.

    **Two separate tests rather than one with `monkeypatch.undo()`**:
    `stubbed_pipeline` patches through the *same* `MonkeyPatch` instance, so `undo()` inside the test
    would unwind the fixture's own patches - un-stubbing `lorekeeper_client` and starting a real
    Lorekeeper stdio server inside what is meant to be a hermetic suite.
    """
    import autonomous_agent.cli as cli_mod
    import autonomous_agent.nodes.terminal as terminal_mod

    monkeypatch.setattr(cli_mod, "drive", _drive_leaving(result=_graph_result()))

    def _boom_outcome(result: Any, *, budget_s: int | None = None) -> Any:
        raise RuntimeError("the result object moved")

    monkeypatch.setattr(terminal_mod, "graph_outcome", _boom_outcome)
    metrics, _, status, _, sandbox, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert status in TRIAL_STATUSES, "a trial must always be journalled with a status"
    assert metrics.wall_clock_s > 0
    assert sandbox == SANDBOX_MOUNTED
    assert "could not be determined" in capsys.readouterr().err


def test_a_raising_halt_writer_cannot_cost_the_trial(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other helper, which fails *after* the verdict - so the status stands and the prose must not lie.

    `write_incomplete_halt` is also documented as unable to raise. What matters beyond surviving it is that
    the journal's reason is worded from what landed: claiming "HALT.md was written" over a directory with
    none would be false.
    """
    import autonomous_agent.cli as cli_mod
    import autonomous_agent.nodes.terminal as terminal_mod

    monkeypatch.setattr(cli_mod, "drive", _drive_leaving(result=_graph_result()))

    def _boom_write(ledger: Any, outcome: Any) -> str | None:
        raise RuntimeError("the run directory moved")

    monkeypatch.setattr(terminal_mod, "write_incomplete_halt", _boom_write)
    metrics, ledger, status, reason, _, _ = _one_arm_x(tmp_path, stubbed_pipeline)

    assert status == GRAPH_NOT_COMPLETED_STATUS, "the verdict was already made and stands"
    assert "no HALT.md landed" in reason
    assert not (Path(ledger["run_dir"]) / "HALT.md").exists(), "the premise: nothing landed"
    assert metrics.wall_clock_s > 0


#
# --- and it needs its own reporting block, for the reason the ceiling stop has one -------------------
#
# Excluding a trial from the scores is only half the job. `_outcomes.by_status` would carry the count and
# `_unscored_spend` the money, and neither answers the question an operator has: a generation where 3 of 5
# arm-X trials hit the product's budget reports `trials: 2` and every ratio over it, which on stdout reads
# exactly like a deliberate `--trials 2` run that scored fine.
# `_cost_ceiling` is the pattern for the answer - including its rule of returning `{}` when the case does
# not arise, because a block that always reads zero is a column a reader takes for a measurement.


def _stopped(trial: int, *, reason: str = "") -> Trial:
    """One journalled `graph_not_completed` row."""
    t = _trial("x", trial, status=GRAPH_NOT_COMPLETED_STATUS)
    t.reason = reason or f"the graph returned without completing and raised nothing (trial {trial})"
    return t


def test_a_generation_that_lost_trials_to_the_products_budget_reports_it() -> None:
    """`trials: 1` of an asked-for 3 has to say *why*, or it reads as a run configured for one.

    The ordinals are what makes it actionable: they say from where the paired design this run was started
    to make stops existing. And the graph's own figures reach the block only inside the journalled reason,
    verbatim - `Trial` has no field for `execution_time_ms` or the stop shape, and re-parsing prose the
    writer already had the facts for
    would be a second opinion about them.
    """
    out = summarise(
        [
            _trial("x", 1, touched=["ts-order-service"]),
            _stopped(2, reason="status 'failed', stop shape 'limit', 3601.0 s"),
            _stopped(3),
        ]
    )["x"]

    assert out["trials"] == 1, "the premise: two of the three are not scored"
    block = out["graph_not_completed"]
    assert block["n"] == 2
    assert block["at_trials"] == [2, 3]
    # Ordered by trial, so `reasons` reads against `at_trials` position by position.
    assert "3601.0 s" in block["reasons"][0], "the graph's own figures, verbatim from the journal"
    assert "trial 3" in block["reasons"][1]
    assert len(block["reasons"]) == 2
    prose = block["not_a_configured_trial_count"]
    assert "--trials" in prose
    # The fact that keeps a reader from calling it an anomaly: the harness cap is deliberately looser than
    # the product's budget, so this is the path a slow trial is *designed* to take.
    assert "designed" in prose
    # **And the remedy it names has to be the one the code actually does.** These trials ran and spent,
    # so a resume keeps them and buys nothing
    # (`test_a_stopped_graph_stays_already_recorded_on_a_resume`); the prose must not say "resume this
    # run directory". The block is rendered and read here: a substring assertion passes happily on a
    # sentence that is present and wrong.
    assert "will not re-run them" in prose


def test_a_generation_where_every_trial_completed_carries_no_such_block() -> None:
    """The rule `_plan_only`, `_unscored_spend` and `_cost_ceiling` all state, for the same reason."""
    out = summarise([_trial("x", 1, touched=["x"]), _trial("b", 1, touched=["x"])])

    assert "graph_not_completed" not in out["x"]
    assert "graph_not_completed" not in out["b"], "arm B has no graph and can never take this path"


def test_the_block_survives_a_generation_that_scored_nothing_at_all() -> None:
    """The no-rows branch of `summarise`, which is exactly the case the block is most needed in.

    A generation where *every* arm-X trial hit the product's budget reports `trials: 0` -
    indistinguishable from a run that never started - so this is the branch where the block earns its keep.
    Both branches are asserted because they are two separate spread sites, and one of them is easy to miss.
    """
    out = summarise([_stopped(1), _stopped(2)])["x"]

    assert out["trials"] == 0
    assert out["graph_not_completed"]["n"] == 2
    assert out["trials_attempted"] == 2


def test_the_operator_is_warned_on_stderr_about_a_generation_the_budget_took() -> None:
    """stdout is the machine channel; a lost paired comparison has to reach the human channel too.

    The same judgement `plan_only` and `cost_ceiling` already get in `main`'s summary walk: a generation
    losing trials this way invalidates the comparison as thoroughly as a plan-only arm X does. A free
    function rather than prose inline in `main`, following `counter_audit_warning`, so it is testable
    without a corpus - and `""` when there is nothing to say, so it can never fire on a healthy arm.
    """
    block = summarise([_trial("x", 1, touched=["x"]), _stopped(2), _stopped(3)])["x"][
        "graph_not_completed"
    ]
    line = graph_not_completed_warning("x", block)

    assert "WARNING" in line and "arm x" in line
    assert "2 trial(s)" in line
    assert "2, 3" in line, "which trials, so the operator knows what is missing"
    assert block["not_a_configured_trial_count"] in line
    # Nothing to say for every healthy arm, every arm-B block and every journal row without the
    # status - the `_counter_audit_warning` rule, because a warning that fires always is not a warning.
    assert graph_not_completed_warning("x", {}) == ""


# --- one price list, both arms, inside the artifact --------------------------
#
# `trials.json`'s `cost_usd_total` is the agent CLI's own
# `total_cost_usd`: arm B only (its writer is `parse_stream`) and computed on **Anthropic's
# first-party list** even though `CLAUDE_CODE_USE_BEDROCK=1` sends the traffic to Bedrock.
# A cost multiple computed from it against a Bedrock-priced arm X would divide numbers on two
# price lists.
#
# So each arm carries a `modelled_cost` block, priced for every arm by the same
# `modelled_spend` the arm-X ceiling uses. `cost_usd_total` is untouched, deliberately - a modelled
# figure must not land in the field that holds a billed one.


def _priced(arm: str, trial: int, *, mtoks: float = 1.0, cost_usd: float | None = None) -> Trial:
    """One scoreable trial of `arm` with `mtoks` MTok of input recorded.

    `cost_usd` is the *billed* field and is left `None` unless a test is specifically about arm B's
    first-party figure: that is what every real arm-X row carries, and the modelled block must not
    read it.
    """
    t = _trial(arm, trial, touched=["ts-order-service"])
    t.metrics.usage.input_tokens = int(1_000_000 * mtoks)
    t.metrics.cost_usd = cost_usd
    return t


def test_both_arms_carry_a_modelled_cost_on_the_same_price_list() -> None:
    """Two dollar figures a reader may divide without mixing lists.

    Asserted as an *equality against the pricer*, not as a plausible-looking number, because a
    figure's provenance must not be left for a reader to reconstruct. Both arms go through
    `modelled_spend`, so the ratio between the two `usd_total`s is on one list by construction.
    """
    out = summarise([_priced("b", 1, mtoks=1.0, cost_usd=1.5), _priced("x", 1, mtoks=3.0)])

    assert out["b"]["modelled_cost"]["usd_total"] == pytest.approx(_MTOK_USD)
    assert out["x"]["modelled_cost"]["usd_total"] == pytest.approx(3 * _MTOK_USD)
    # The point of the pair: a multiple, from the artifact, with no second price list in it.
    multiple = out["x"]["modelled_cost"]["usd_total"] / out["b"]["modelled_cost"]["usd_total"]
    assert multiple == pytest.approx(3.0)
    for arm in ("b", "x"):
        block = out[arm]["modelled_cost"]
        assert block["pricing"] == PRICING_AGGREGATE
        assert block["priced_for"] == 1 and block["unpriced"] == 0
        assert block["is_floor"] is False


def test_the_billed_and_the_modelled_cost_can_never_be_read_as_the_same_number() -> None:
    """`cost_usd_total` is the billed figure, is on the other list, and says so beside itself.

    The premise is asserted first: the two lists really do differ, by `BEDROCK_IN_REGION_PREMIUM`. If
    they ever coincided this test would pass vacuously, which is the shape of an enforcement that
    cannot fire.
    """
    usage = Usage(input_tokens=1_000_000)
    assert first_party_cost_usd(usage) != pytest.approx(modelled_cost_usd(usage)), (
        "the premise: arm B's recorded cost is on a different list from the modelled one, which is "
        "why a multiple across the two fields measures the price lists"
    )

    out = summarise([_priced("b", 1, cost_usd=1.5), _priced("x", 1)])

    # Untouched, to the cent: the billed field keeps holding the billed figure only.
    assert out["b"]["cost_usd_total"] == 1.5
    assert out["b"]["cost_usd_measured_for"] == 1
    assert out["x"]["cost_usd_total"] is None, "arm X has no billed figure and must not gain one"
    assert out["x"]["cost_usd_measured_for"] == 0
    # ...and the modelled figure is a different number in a differently-named place.
    assert out["b"]["modelled_cost"]["usd_total"] != 1.5
    # The trap is named in the artifact rather than left to a reader's discipline, and the sentence is
    # read out of the rendered block rather than assumed - a substring assertion passes happily on a
    # sentence that is present and wrong.
    same_list = out["b"]["modelled_cost"]["same_list_as"]
    assert "cost_usd_total above is NOT on this list" in same_list
    assert "first-party" in same_list and "CLAUDE_CODE_USE_BEDROCK" in same_list
    assert "not an invoice" in out["b"]["modelled_cost"]["not_a_billed_figure"]


def test_an_arm_nothing_could_be_priced_for_reports_no_modelled_cost_rather_than_zero() -> None:
    """A non-figure is named, never rendered as $0.00.

    A zero here would read as an arm that spent nothing, which is a different claim from an arm whose
    model ids have no pinned rate card.
    """
    unknown = _priced("x", 1)
    unknown.metrics.usage.models = [
        ModelUsage(
            model_id="us.anthropic.claude-opus-9",
            canonical_model="claude-opus-9",
            input_tokens=1_000_000,
        )
    ]
    with pytest.raises(UnknownModelRate):
        per_model_cost_usd(unknown.metrics.usage)

    block = summarise([unknown])["x"]["modelled_cost"]
    assert block["usd_total"] is None, "unpriceable is a named non-figure, never 0.0"
    assert block["pricing"] == PRICING_UNPRICED
    assert block["priced_for"] == 0
    assert block["unpriced"] == 1, "the gap is counted, so the absent figure is not read as free"

    # A partially priceable arm reports the figure *and* the gap, which is the case a single number
    # cannot express: `usd_total` is then a sum over a subset of the trials the ratios above are over.
    mixed = summarise([unknown, _priced("x", 2)])["x"]["modelled_cost"]
    assert mixed["usd_total"] == pytest.approx(_MTOK_USD)
    assert (mixed["priced_for"], mixed["unpriced"]) == (1, 1)


def test_a_modelled_cost_summed_over_a_harvest_is_flagged_as_a_floor() -> None:
    """A harvested token count misses whatever was in flight, so the sum over it is a lower bound.

    Carried as a field beside the figure and not only in the prose, for the reason `ArmXSpend.is_floor`
    exists: a floor that travels without its flag is read as a total.
    """
    floor = _priced("x", 1)
    floor.metrics.usage.partial = True
    floor.metrics.usage.token_source = TOKEN_SOURCE_ROLE_HARVEST

    block = summarise([floor, _priced("x", 2)])["x"]["modelled_cost"]
    assert block["usd_total"] == pytest.approx(2 * _MTOK_USD), "a floor still counts toward the sum"
    assert block["is_floor"] is True, "...and one floor makes the whole sum a floor"
    assert "floor wherever is_floor is true" in block["not_a_billed_figure"]

    assert summarise([_priced("x", 2)])["x"]["modelled_cost"]["is_floor"] is False


def test_the_modelled_cost_is_additive_and_absent_where_nothing_was_scored() -> None:
    """The `modelled_cost` block is additive: every other key of the arm block is unmoved.

    Every key a consumer may read is asserted unchanged in the same test, because "additive"
    is a property of the *whole* block - the failure this guards is a change
    that quietly reroutes `cost_usd_total` through the pricer.
    """
    rows = [_priced("b", 1, cost_usd=2.0), _priced("x", 1)]
    out = summarise(rows)

    assert out["b"]["trials"] == 1
    assert out["b"]["cost_usd_total"] == 2.0
    assert out["b"]["billed_tokens_total"] == 1_000_000
    assert out["b"]["gate_passed"] == "1/1"
    assert out["b"]["wall_clock_s_total"] == 10.0
    assert isinstance(out["b"]["modelled_cost"], dict), "a new nested key, not a changed one"

    # The no-rows branch is a separate spread site and gains nothing: a `modelled_cost` of `None` over
    # zero trials is a column that always reads nothing, which a reader takes for a measurement. What
    # such a run spent is already reported by `unscored_spend`, outside every ratio.
    empty = summarise([_trial("x", 1, status="error")])["x"]
    assert empty["trials"] == 0
    assert "modelled_cost" not in empty


def test_splitting_the_pricer_off_the_arm_filter_left_the_ceiling_unchanged() -> None:
    """`modelled_spend` prices what it is handed; `arm_x_spend` is the arm filter in front of it.

    A general pricer that applied the arm test would leave `summarise` reporting arm B's modelled
    cost as `None`, and a ceiling without the test would charge arm B's spend against arm X's
    budget. Both halves asserted.
    """
    arm_b = _priced("b", 1)
    arm_x = _priced("x", 1)
    prevented = Trial(task_id="t", arm=PIPELINE_ARM, trial=2, status=BUDGET_STOPPED_STATUS)

    # The pricer applies no filter of its own: every row it is handed is priced, whatever its arm.
    assert modelled_spend([arm_b]).usd == pytest.approx(_MTOK_USD)
    assert modelled_spend([arm_b, arm_x]).trials_priced == 2

    # The ceiling's view: arm B's spend is not arm X's, and a trial that never ran is
    # neither a priced zero nor an unpriced trial.
    assert arm_x_spend([arm_b]).trials_priced == 0
    assert arm_x_spend([arm_b, arm_x]).usd == pytest.approx(_MTOK_USD)
    assert arm_x_spend([arm_x, prevented]).trials_priced == 1
    assert arm_x_spend([arm_x, prevented]).trials_unpriced == 0


# --- a ceiling that cannot price anything has to say so ----------------------
#
# Three arm-X trials on a model with no pinned rate card, against a $1.00
# ceiling, give `usd=0.0, priced=0, unpriced=3, pricing='unpriced'` and a `cost_ceiling_stop` of `""`
# on every trial - so the ceiling never fires.
#
# `cost_ceiling_stop` starts the trial deliberately: refusing a paid generation because a model
# id has no rate card is the worse of the two failures. But the sentence counting
# `trials_unpriced` is built inside the branch that fires, so the fully-unpriceable case would
# say nothing: a guard that can only ever produce one verdict, indistinguishable by silence from
# a guard that was simply not reached. A warning says it.


def _unpriceable(trial: int) -> Trial:
    """One arm-X trial whose model has no pinned rate card, i.e. one `_trial_cost_usd` returns `None`."""
    t = _arm_x_spent(trial)
    t.metrics.usage.models = [
        ModelUsage(
            model_id="us.anthropic.claude-opus-9",
            canonical_model="claude-opus-9",
            input_tokens=1_000_000,
        )
    ]
    assert _trial_cost_usd(t) is None
    return t


def test_a_ceiling_that_could_price_nothing_warns_instead_of_staying_silent() -> None:
    """The operator typed a dollar bound, gets no bound, and hears about it.

    The decision is asserted in the same test as the warning: the ceiling still starts every
    trial, and the exit code is still 0.
    """
    trials = [_unpriceable(1), _unpriceable(2), _unpriceable(3)]
    ceiling = CostCeiling(ceiling_usd=1.0)

    spend = arm_x_spend(trials)
    assert (spend.usd, spend.trials_priced, spend.trials_unpriced) == (0.0, 0, 3)
    assert spend.pricing == PRICING_UNPRICED
    assert cost_ceiling_stop(ceiling, trials, PIPELINE_ARM) == "", "the decision is unchanged"

    line = cost_ceiling_inert_warning(ceiling, trials)
    assert "WARNING" in line
    assert "--arm-x-budget-usd $1.0000" in line, "the ceiling that was set, so it is recognisable"
    assert "3 arm-X trial(s) could be priced" in line, "how many trials are outside the figure"
    assert PRICING_UNPRICED in line
    assert "$0.0000 is a non-figure, not a free run" in line, "the H9 sentence, in the warning"
    assert "no pinned rate card" in line, "the cause, because that is what the operator can fix"
    assert "stated bound and not a failure" in line, "not a crash report: the decision was correct"


def test_the_inert_warning_is_silent_everywhere_the_ceiling_could_have_worked() -> None:
    """A warning that fires on a healthy run is not a warning - the `_counter_audit_warning` rule.

    Four silences, and the fourth is the one worth having: a ceiling with *some* priceable trials can
    still bound the generation, and if it fires the refusal already counts the gap. Warning there would
    duplicate a sentence that exists and is better placed.
    """
    priceable = [_arm_x_spent(1)]

    # No ceiling: the default, and nothing is said.
    assert cost_ceiling_inert_warning(CostCeiling(), [_unpriceable(1)]) == ""
    # A ceiling that was simply not reached.
    assert cost_ceiling_inert_warning(CostCeiling(ceiling_usd=100 * _MTOK_USD), priceable) == ""
    # No arm-X trials at all - an arm-B-only run, and a journal with nothing to price is not a journal
    # that could not be priced.
    assert cost_ceiling_inert_warning(CostCeiling(ceiling_usd=1.0), []) == ""
    assert cost_ceiling_inert_warning(CostCeiling(ceiling_usd=1.0), [_priced("b", 1)]) == ""
    # And the partial case: the ceiling is enforceable, so the stop's own text owns the gap.
    mixed = [_unpriceable(1), _arm_x_spent(2)]
    assert cost_ceiling_inert_warning(CostCeiling(ceiling_usd=1.0), mixed) == ""
    assert "1 trial(s) could not be priced" in cost_ceiling_stop(
        CostCeiling(ceiling_usd=_MTOK_USD), mixed, PIPELINE_ARM
    )


def test_a_trial_the_ceiling_prevented_cannot_make_the_ceiling_look_inert() -> None:
    """A prevented row is excluded from both counts, so it can neither trigger nor suppress the warning.

    It never ran and priced nothing, so counting it as unpriced would report an inert ceiling for a
    ceiling that had just fired - which is the exact inversion of what this line says.
    """
    fired = [
        _arm_x_spent(1),
        Trial(task_id="t", arm=PIPELINE_ARM, trial=2, status=BUDGET_STOPPED_STATUS),
    ]
    assert cost_ceiling_inert_warning(CostCeiling(ceiling_usd=_MTOK_USD), fired) == ""


# --- `gate_ran` means the gate ran -------------------------------------------
#
# `Score.gate_ran` says the gate ran and `Score.compiled` says the code compiled, so a reader
# auditing "did the validation gate run on this trial?"
# out of `trials.jsonl` can separate "no container runtime" from "broken code" - the two states
# the product's own eight-state build line exists to keep apart.
#
# `no_regressions` is `ran and compiled and not regressions`, which is exactly
# the sibling harness's `Validation.no_regressions` and `maven.GateResult.no_regressions`.
# The split is in the *record*, and the test that matters most is the one proving no recorded
# figure moves.


def _gated(monkeypatch: pytest.MonkeyPatch, result: GateResult) -> Trial:
    """Run `_apply_gate` against a stubbed gate. No Maven, no container, no corpus."""
    monkeypatch.setattr("autonomous_agent.harness.abx_harness.run_gate", lambda *a, **k: result)
    t = Trial(task_id="t", arm=PIPELINE_ARM, trial=1, status="ok")
    _apply_gate(t, Path("/tmp/tree"), SAMPLE_TASK, Gate(enabled=True, runtime="podman"))
    return t


def test_the_record_separates_a_gate_that_could_not_run_from_code_that_did_not_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three gate outcomes, three distinguishable records, and one pass condition."""
    ran_but_broken = _gated(monkeypatch, GateResult(ran=True, compiled=False))
    assert ran_but_broken.score.gate_ran is True, "the gate ran; that is what the field now means"
    assert ran_but_broken.score.compiled is False
    assert ran_but_broken.score.no_regressions is False, "and it still does not read as clean"

    never_ran = _gated(monkeypatch, GateResult(ran=False, compiled=False))
    assert never_ran.score.gate_ran is False
    assert never_ran.score.compiled is False
    assert never_ran.score.no_regressions is False

    # The two are separable in the journal itself, not only through `detail["gate"]`.
    assert ran_but_broken.as_dict()["score"]["gate_ran"] != never_ran.as_dict()["score"]["gate_ran"]

    clean = _gated(monkeypatch, GateResult(ran=True, compiled=True))
    assert (clean.score.gate_ran, clean.score.compiled) == (True, True)
    assert clean.score.no_regressions is True
    # `detail["gate"]` carries the split too.
    assert clean.score.detail["gate"]["ran"] is True
    assert clean.score.detail["gate"]["compiled"] is True


def test_a_gate_that_never_ran_states_no_compile_verdict_rather_than_a_false_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--skip-maven` and a gate that raised leave `compiled` as `None`, and `null` in the journal.

    Nothing built the tree, so there is no compile verdict to state either way, and a `false` there
    would be a measured-looking claim about code no gate touched. `no_regressions` is False by
    `gate_ran` alone, which is the term that carries that guarantee.
    """
    skipped = Trial(task_id="t", arm=PIPELINE_ARM, trial=1, status="ok")
    _apply_gate(skipped, Path("/tmp/tree"), SAMPLE_TASK, Gate(enabled=False))
    assert skipped.score.compiled is None
    assert skipped.score.as_dict()["compiled"] is None
    assert skipped.score.no_regressions is False
    assert "--skip-maven" in skipped.score.gate_summary

    def _boom(*_a: object, **_k: object) -> GateResult:
        raise OSError("[Errno 524] no xattr on this mount")

    monkeypatch.setattr("autonomous_agent.harness.abx_harness.run_gate", _boom)
    raised = Trial(task_id="t", arm=PIPELINE_ARM, trial=2, status="ok")
    _apply_gate(raised, Path("/tmp/tree"), SAMPLE_TASK, Gate(enabled=True, runtime="podman"))
    assert raised.score.gate_ran is False and raised.score.compiled is None
    assert raised.score.no_regressions is False
    assert "gate could not run" in raised.score.gate_summary

    # An empty `Score` - a trial the cost ceiling prevented - is the same shape, and round-trips.
    assert Score().compiled is None
    back = Score.from_dict(json.loads(json.dumps(Score().as_dict())))
    assert back.compiled is None and back.no_regressions is False


def test_a_journal_row_written_before_the_compile_split_still_reads_as_gate_clean() -> None:
    """**The backward-compat trap, and the reason `from_dict` defaults `compiled` to `gate_ran`.**

    A row on disk may have `gate_ran: true` meaning "ran AND compiled" and no `compiled` key. Defaulting
    the field to `False` would make `no_regressions` False for every one of them and move every
    recorded `gate_passed` ratio. `test_accounting.py` reads every recorded `trials.jsonl`
    and loads every row, so this is not hypothetical.
    """
    pre_split = {"gate_ran": True, "regressions": [], "touched": ["ts-order-service"]}
    assert "compiled" not in pre_split, "the premise: the key did not exist when these were written"

    loaded = Score.from_dict(pre_split)
    assert loaded.compiled is True, "gate_ran true meant ran AND compiled when this was written"
    assert loaded.no_regressions is True, "so the recorded ratio is unchanged"

    # The inverse under-claims deliberately: a `gate_ran: false` without `compiled` cannot say whether the gate
    # failed to run or the code failed to compile, and False keeps `no_regressions` False either way.
    old_false = Score.from_dict({"gate_ran": False, "regressions": []})
    assert old_false.compiled is False and old_false.no_regressions is False

    # A row that records `compiled: false` does so on purpose, and the fallback must not
    # coalesce it back to `gate_ran` - that would conflate the two. This is the difference
    # between `payload.get(k, default)` and `payload.get(k) or default`.
    post_split = Score.from_dict({"gate_ran": True, "compiled": False, "regressions": []})
    assert post_split.compiled is False
    assert post_split.no_regressions is False, "the gate ran, the code did not compile: not clean"

    # And the ratio `summarise` publishes, over a row without `compiled`, is still a pass.
    row = Trial(task_id="t", arm=PIPELINE_ARM, trial=1, status="ok")
    row.metrics.implement_code = True
    row.score = Score.from_dict(pre_split)
    assert summarise([row])["x"]["gate_passed"] == "1/1"

    # **The second half of the fallback, and it is not reachable through `from_dict` at all.** A `Score`
    # *constructed in code* with `gate_ran=True` and no `compiled` is the same shape, and fixtures
    # outside this file build exactly that. Deserialisation never sees them, so `compiled_verdict`
    # is what keeps them honest.
    built_in_code = Score(invariants={"x": True}, gate_ran=True, regressions=[])
    assert built_in_code.compiled is None, "the constructor default: nothing was stated"
    assert built_in_code.compiled_verdict is True, "and an unstated verdict reads as `gate_ran` did"
    assert built_in_code.no_regressions is True


@sweep("journals")
def test_every_recorded_journal_re_derives_its_own_gate_verdict() -> None:
    """The same claim against the files on disk rather than a hand-written payload.

    The shape that has to keep loading is the one recorded, and this is the assertion `from_dict`'s
    fallback exists for: for every row of every recorded journal, the `no_regressions`
    the harness recomputes today equals the one written into the file. A `compiled` default of `False`
    fails this on the first `gate_ran: true` row, which is what makes it a mutation test as well as a
    regression one.

    The read goes through `recorded_runs.sweep_journal_rows`, branching on each
    row's `has_gate_verdict` and `has_compiled` evidence, and skips only on an empty corpus.
    `measure("journal verdicts", …)`
    prints verdict_rows/pre_split_rows as a `note:` line and lists them in the terminal summary;
    the re-derivation is asserted on every verdict row found, a row without `compiled` is counted and
    reported when absent, and only `checked` - at least one gate verdict - is required.
    """
    checked = pre_split_rows = 0
    for row in sweep_journal_rows():
        if not row.has_gate_verdict:
            continue
        recorded = row.payload["score"]
        checked += 1
        if not row.has_compiled:
            pre_split_rows += 1
        assert (
            Score.from_dict(recorded).no_regressions is recorded["no_regressions"]
        ), f"{row.run_id} line {row.line}: a recorded gate verdict changed meaning when it was re-read"
    assert checked, "no journal row carried a gate verdict; this test would pass vacuously"
    measure("journal verdicts", verdict_rows=checked, pre_split_rows=pre_split_rows)
    if not pre_split_rows:
        print(
            "note: no pre-split verdict row on disk; the `compiled` fallback was unexercised here"
        )


# --- the scored predicate, partial work, and the overreach notes --------------------------------
#
# `Trial.scored` is the one predicate that decides which rows enter the
# statistics; a timed-out trial's diff-derived figures stay in the journal and are listed under
# `timeouts.partial_work`, captured for reading and never averaged; and every service an arm touched
# outside the task's reference set carries a two-sentence note whose second sentence is the arm's own
# recorded account.


def _agent_stream(*events: dict[str, Any] | str) -> list[str]:
    """Transcript lines; a bare string stands for a line a killed `claude` left half-written."""
    return [e if isinstance(e, str) else json.dumps(e) for e in events]


def _assistant(*blocks: dict[str, Any]) -> dict[str, Any]:
    return {"type": "assistant", "message": {"content": list(blocks)}}


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _edit(tool: str, path: str) -> dict[str, Any]:
    return {"type": "tool_use", "name": tool, "input": {"file_path": path, "content": "x"}}


def test_scored_is_the_one_predicate_and_is_journalled() -> None:
    """`scored` is `status == "ok" and implement_code is not False`, written on every row, derived on load."""
    assert _trial("b", 1).scored is True
    assert _trial("x", 1, implement_code=None).scored is True, "an arm that has no switch is scored"
    assert _trial("x", 2, implement_code=False).scored is False, "a plan-only arm X is not"
    for status in TRIAL_STATUSES:
        assert _trial("b", 3, status=status).scored is (status == "ok"), status

    row = _trial("a", 1, status="timeout").as_dict()
    assert row["scored"] is False
    # Derived on load: a tampered value is ignored, and a row without the key loads.
    row["scored"] = True
    assert Trial.from_dict(row).scored is False
    legacy = {"task_id": "t", "arm": "b", "trial": 1, "status": "ok", "metrics": {}, "score": {}}
    assert Trial.from_dict(legacy).scored is True


def test_summarise_lists_a_timed_out_trials_partial_work_beside_the_scores_and_never_inside_them() -> (
    None
):
    """The timed-out trial's recall, correct recall, overreach and gate verdict are captured for reading.

    They appear once, under `timeouts.partial_work`, and nowhere in `trials`, `gate_passed` or any
    total - the same discipline `_unscored_spend` applies to its tokens.
    """
    done = _trial("a", 1, touched=["ts-common", "ts-user-service"])
    done.score.expected = ["ts-common", "ts-user-service", "ts-order-service"]
    done.metrics.usage.input_tokens = 100
    killed = _trial("a", 2, status="timeout", touched=["ts-common", "ts-extra"])
    killed.reason = "exceeded 5400s"
    killed.score.expected = list(done.score.expected)
    killed.score.detail["gate"] = {
        "ran": True,
        "by_service": {"ts-common": {"built": "success", "compiled": True, "regressions": []}},
    }
    killed.metrics.usage.input_tokens = 900
    killed.metrics.wall_clock_s = 5400.0

    block = summarise([done, killed])["a"]
    assert block["trials"] == 1, "the timed-out trial is not scored"
    assert block["gate_passed"] == "1/1"
    assert block["billed_tokens_total"] == 100, "and its tokens stay out of the scored total"
    timeouts = block["timeouts"]
    assert timeouts["n"] == 1 and timeouts["with_scoreable_diff"] == 1
    assert timeouts["partial_work"] == [
        {
            "trial": 2,
            "touched": ["ts-common", "ts-extra"],
            "recall": 0.333,
            "correct_recall": 0.333,
            "overreach_count": 1,
            "gate_clean": True,
        }
    ]
    assert "not scored" in timeouts["not_scored"]
    assert "captured for reading" in timeouts["not_scored"]
    # And the shape is stable: no timeout means an empty list, not a missing key.
    assert summarise([done])["a"]["timeouts"]["partial_work"] == []


def test_the_agent_arm_rationale_is_the_last_text_before_the_first_edit_under_the_service(
    tmp_path: Path,
) -> None:
    """Arms A and B leave one account of themselves: the transcript. The note quotes the text block
    that immediately preceded the first `Write`/`Edit`/`MultiEdit` on a path under the service."""
    wt = tmp_path / "wt"
    (wt / "ts-extra").mkdir(parents=True)
    lines = _agent_stream(
        _assistant(_text("Reading the estate first.")),
        _assistant(
            _text("The shared contract goes in ts-common."),
            _edit("Write", str(wt / "ts-common/A.java")),
        ),
        _assistant(_text("Notifications also need the points delta, so I extend ts-extra.")),
        _assistant(_edit("Edit", str(wt / "ts-extra/N.java"))),
        _assistant(
            _text("Later text is not the reason."), _edit("Edit", str(wt / "ts-extra/M.java"))
        ),
        "not json at all",
    )
    assert (
        _agent_arm_rationale(lines, (wt,), "ts-extra")
        == "Notifications also need the points delta, so I extend ts-extra."
    )
    assert (
        _agent_arm_rationale(lines, (wt,), "ts-common") == "The shared contract goes in ts-common."
    )
    # A relative path is resolved against a root; a service never edited has no rationale; a `Read`
    # is not an edit.
    relative = _agent_stream(
        _assistant(
            _text("why"),
            {"type": "tool_use", "name": "Read", "input": {"file_path": "ts-x/A.java"}},
        ),
        _assistant(_text("because"), _edit("MultiEdit", "ts-x/A.java")),
    )
    assert _agent_arm_rationale(relative, (wt,), "ts-x") == "because"
    assert _agent_arm_rationale(lines, (wt,), "ts-never") == ""
    # A path under a second root (the multirepo scratch) counts too.
    scratch = tmp_path / "scratch"
    other = _agent_stream(
        _assistant(_text("cloned it"), _edit("Write", str(scratch / "ts-y/B.java")))
    )
    assert _agent_arm_rationale(other, (wt, scratch), "ts-y") == "cloned it"
    assert _agent_arm_rationale(other, (wt,), "ts-y") == ""


def test_the_arm_x_rationale_is_the_first_task_naming_a_path_under_the_service(
    tmp_path: Path,
) -> None:
    """Arm X's account is its plan: the first task whose title or steps name the service."""
    aa_run = tmp_path / "aa-run"
    aa_run.mkdir()
    (aa_run / "tasks.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "id": "1",
                        "title": "Shared primitives",
                        "steps": ["1.1 Add ts-common/util/RewardPoints.java"],
                    },
                    {
                        "id": "2",
                        "title": "Notify on points change",
                        "steps": ["2.1 Edit ts-extra/src/main/java/N.java"],
                    },
                    {"id": "3", "title": "More on ts-extra", "steps": ["3.1 tests"]},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert _arm_x_rationale(aa_run, "ts-extra") == "Notify on points change"
    assert _arm_x_rationale(aa_run, "ts-common") == "Shared primitives"
    assert _arm_x_rationale(aa_run, "ts-never") == ""
    assert (
        _arm_x_rationale(tmp_path / "missing", "ts-extra") == ""
    ), "no plan, no account - never raises"
    (aa_run / "tasks.json").write_text("{broken", encoding="utf-8")
    assert _arm_x_rationale(aa_run, "ts-extra") == ""


def test_run_trial_writes_an_overreach_note_per_extra_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mono driver, with every seam that needs a corpus or money stood in: a stand-in agent arm
    that edits one reference service and one extra service, a diff and a git read to match, no gate.
    """
    from autonomous_agent.harness import abx_harness

    task = Task(
        id="t",
        title="t",
        prompt="p",
        hypothesis="h",
        modules=("ts-common",),
        expect_touched=("ts-common",),
    )
    corpus = Corpus(name="c", clone_url="u", branch="master", pinned_sha="0" * 40)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    diff = (
        "--- a/ts-common/A.java\n+++ b/ts-common/A.java\n+a\n"
        "--- a/ts-extra/N.java\n+++ b/ts-extra/N.java\n+n1\n+n2\n-old\n"
    )

    def fake_agent(
        task_: Task, worktree: Path, stream_path: Path, *_: Any, **__: Any
    ) -> tuple[Metrics, str, str]:
        stream_path.write_text(
            "\n".join(
                _agent_stream(
                    _assistant(
                        _text("Points must reach the e-mails, so ts-extra renders them."),
                        _edit("Write", str(worktree / "ts-extra/N.java")),
                    ),
                )
            ),
            encoding="utf-8",
        )
        return Metrics(), "ok", ""

    # The mono dispatcher clones (`make_clone`/`remove_clone`); see
    # `test_contained_arms.py::test_every_arms_worktree_is_an_independent_clone`.
    monkeypatch.setattr(
        abx_harness, "make_clone", lambda root, dest, sha, overlay=None: dest.mkdir(parents=True)
    )
    monkeypatch.setattr(abx_harness, "remove_clone", lambda dest: None)
    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    monkeypatch.setattr(abx_harness, "capture_diff", lambda worktree, sha, **_k: diff)
    monkeypatch.setattr(
        abx_harness, "touched_services", lambda worktree, baseline=None: ["ts-common", "ts-extra"]
    )

    t = run_trial(
        task,
        "a",
        1,
        run_dir,
        corpus,
        tmp_path / "root",
        Gate(enabled=False),
        None,
        60,
        artifacts_dir=tmp_path / "art",
    )

    assert t.scored is True
    assert t.score.overreach == ["ts-extra"] and t.score.overreach_count == 1
    note = t.score.detail[OVERREACH_NOTES]["ts-extra"]
    assert note.count(". ") <= 1, f"more than two sentences: {note!r}"
    assert "1 file changed (+2/\u22121) in `ts-extra`: ts-extra/N.java" in note
    assert "not built by the gate" in note, "no gate ran, so the service has no verdict"
    assert "Points must reach the e-mails, so ts-extra renders them" in note
    assert "ts-common" not in t.score.detail[OVERREACH_NOTES], "a reference service gets no note"
    # Journalled and reloadable, with the derived keys dropped and re-derived.
    reloaded = Trial.from_dict(json.loads(json.dumps(t.as_dict())))
    assert reloaded.score.detail[OVERREACH_NOTES] == t.score.detail[OVERREACH_NOTES]
    assert reloaded.score.overreach_count == 1 and reloaded.scored is True

    # A trial with nothing outside the reference set carries no notes key at all - the same rule
    # `ground_truth_unavailable` follows: never a field that reads "fine" on a healthy trial.
    monkeypatch.setattr(
        abx_harness, "touched_services", lambda worktree, baseline=None: ["ts-common"]
    )
    clean = run_trial(
        task,
        "a",
        2,
        run_dir,
        corpus,
        tmp_path / "root",
        Gate(enabled=False),
        None,
        60,
        artifacts_dir=tmp_path / "art",
    )
    assert OVERREACH_NOTES not in clean.score.detail

    # And an arm whose transcript holds no text before the edit gets the recorded-nothing sentence.
    def mute_agent(
        task_: Task, worktree: Path, stream_path: Path, *_: Any, **__: Any
    ) -> tuple[Metrics, str, str]:
        stream_path.write_text(
            "\n".join(_agent_stream(_assistant(_edit("Write", str(worktree / "ts-extra/N.java"))))),
            encoding="utf-8",
        )
        return Metrics(), "timeout", "exceeded 60s"

    monkeypatch.setattr(abx_harness, "run_agent_arm", mute_agent)
    monkeypatch.setattr(
        abx_harness, "touched_services", lambda worktree, baseline=None: ["ts-common", "ts-extra"]
    )
    killed = run_trial(
        task,
        "a",
        3,
        run_dir,
        corpus,
        tmp_path / "root",
        Gate(enabled=False),
        None,
        60,
        artifacts_dir=tmp_path / "art",
    )
    assert killed.scored is False, "a timed-out trial keeps its notes but is not scored"
    assert killed.score.detail[OVERREACH_NOTES]["ts-extra"].endswith(NO_RATIONALE_RECORDED)


@sweep("journals")
def test_every_recorded_journal_row_loads_with_scored_derived_and_correct_recall_unrecorded() -> (
    None
):
    """A journal row without the fields loads: `scored` is derived from the row's own status and
    switch, and a row with no per-service verdict has a `correct_recall` of `None` -
    never a fabricated figure.

    `measure("journal scoring", rows=…, with_verdict=…)` prints both counts as a `note:`
    line and lists them in the terminal summary; the test asserts only that rows exist, and each
    row's own property.
    """
    rows = sweep_journal_rows()
    with_verdict = 0
    for row in rows:
        if row.error:
            continue
        t = Trial.from_dict(row.payload)
        assert t.scored is (row.status == "ok" and t.metrics.implement_code is not False), row.path
        gate = t.score.detail.get("gate") or {}
        if isinstance(gate, dict) and "by_service" in gate:
            with_verdict += 1
        else:
            assert (
                t.score.correct_recall is None
            ), f"{row.path}:{row.line} fabricated a correct recall"
            assert t.score.correct_touched is None, f"{row.path}:{row.line}"
    assert rows, "no journal row on disk; this test would pass vacuously"
    measure("journal scoring", rows=len(rows), with_verdict=with_verdict)


def test_the_gate_runs_under_the_gate_lock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Concurrent arms share one `.m2`, which two `mvn` runs may not: `_apply_gate`
    holds `GATE_LOCK` while `run_gate` runs, and the gate's verdict is recorded as without the lock.
    """
    import threading

    from autonomous_agent.harness import abx_harness
    from autonomous_agent.harness.maven import GateResult

    def held_by_another_thread(lock: abx_harness.GateSlots) -> bool:
        seen: list[bool] = []

        def probe() -> None:
            got = lock.acquire(timeout=0.05)
            seen.append(not got)
            if got:
                lock.release()

        t = threading.Thread(target=probe)
        t.start()
        t.join()
        return seen[0]

    held: list[bool] = []

    def fake_run_gate(*args: object, **kwargs: object) -> GateResult:
        held.append(held_by_another_thread(abx_harness.GATE_LOCK))
        return GateResult(ran=True, compiled=True, summary="12 tests; 0 failing")

    monkeypatch.setattr(abx_harness, "run_gate", fake_run_gate)
    trial = Trial(task_id="t", arm="b", trial=1, status="ok")
    task = SimpleNamespace(modules=("ts-common",))
    _apply_gate(trial, tmp_path, task, Gate(enabled=True, runtime="/usr/bin/docker"))  # type: ignore[arg-type]
    assert held == [True]
    assert not held_by_another_thread(abx_harness.GATE_LOCK), "released afterwards"
    assert trial.score.gate_ran and trial.score.compiled
    assert trial.score.gate_summary == "12 tests; 0 failing"


# --- Cache baseline recorded --------------------------------------------------------------------------


def test_the_cache_baseline_digest_round_trips_and_an_old_row_reads_empty() -> None:
    """Every row carries the digest of the snapshot its arm was seeded from;
    a row without the field reads `""` - "the row does not say", never a claim."""
    t = _trial("x", 1)
    assert t.cache_baseline_digest == "", "the field's default is the not-said value"
    t.cache_baseline_digest = "a" * 64
    payload = json.loads(json.dumps(t.as_dict()))
    assert payload["cache_baseline_digest"] == "a" * 64
    assert Trial.from_dict(payload).cache_baseline_digest == "a" * 64

    old = {
        "task_id": "t",
        "arm": "x",
        "trial": 1,
        "status": "ok",
        "metrics": {},
        "score": {},
        "arm_naming": ARM_NAMING,
    }
    assert Trial.from_dict(old).cache_baseline_digest == ""


def test_record_cache_baseline_reads_the_runs_meta_under_either_name(tmp_path: Path) -> None:
    """The digest a row carries is the run's, read back from the run's own meta - `run-meta.json`
    (the smoke test's name) first, then `run_meta.json` (the harness's) - so a row never invents a
    snapshot; no meta, an `unset` record or an unreadable file all read `""`. Never raises."""
    from autonomous_agent.harness.abx_harness import cache_baseline_digest_of, record_cache_baseline

    t = _trial("a", 1)
    record_cache_baseline(t, tmp_path)
    assert t.cache_baseline_digest == "", "no meta at all"

    (tmp_path / "run-meta.json").write_text(
        json.dumps({"arm_cache_baseline": {"digest": "b" * 64, "kinds": {}}}), encoding="utf-8"
    )
    record_cache_baseline(t, tmp_path)
    assert t.cache_baseline_digest == "b" * 64

    harness = tmp_path / "harness"
    harness.mkdir()
    (harness / "run_meta.json").write_text(
        json.dumps({"arm_cache_baseline": {"digest": "c" * 64}}), encoding="utf-8"
    )
    assert cache_baseline_digest_of(harness) == "c" * 64

    unset = tmp_path / "unset"
    unset.mkdir()
    (unset / "run-meta.json").write_text(
        json.dumps({"arm_cache_baseline": "unset"}), encoding="utf-8"
    )
    assert cache_baseline_digest_of(unset) == ""

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "run-meta.json").write_text("{not json", encoding="utf-8")
    assert cache_baseline_digest_of(broken) == ""


def test_summarise_refuses_to_pool_rows_from_different_snapshots() -> None:
    """Two rows of one arm seeded from different snapshots are two generations: the aggregate names
    both digests, says they are not the same snapshot, and prices nothing across them."""
    one, two = _trial("x", 1), _trial("x", 2)
    for t in (one, two):
        t.metrics.usage = Usage(input_tokens=1_000, output_tokens=100)
    one.cache_baseline_digest, two.cache_baseline_digest = "a" * 64, "b" * 64

    mixed = summarise([one, two])["x"]
    assert mixed["cache_baseline_digests"] == ["a" * 64, "b" * 64]
    assert mixed["same_snapshot"] is False
    assert mixed["modelled_cost"]["usd_total"] is None
    assert "not_pooled" in mixed["modelled_cost"]
    assert "a" * 12 in mixed["modelled_cost"]["not_pooled"]
    assert "b" * 12 in mixed["modelled_cost"]["not_pooled"]

    two.cache_baseline_digest = "a" * 64
    same = summarise([one, two])["x"]
    assert same["cache_baseline_digests"] == ["a" * 64] and same["same_snapshot"] is True
    assert same["modelled_cost"]["usd_total"] is not None
    assert "not_pooled" not in same["modelled_cost"]

    # Rows that cannot say (`""`) pool with each other - one run, one unrecorded snapshot - and an arm
    # with no scored row records nothing about snapshots at all.
    old = _trial("b", 1)
    old.metrics.usage = Usage(input_tokens=1_000, output_tokens=100)
    assert summarise([old])["b"]["cache_baseline_digests"] == [""]
    assert summarise([old])["b"]["same_snapshot"] is True
    assert "cache_baseline_digests" not in summarise([_trial("b", 1, status="timeout")])["b"]


def test_contained_arms_deviation_renders_the_snapshot_clause(tmp_path: Path) -> None:
    """The recorded sentence is `CONTAINED_ARMS_DEVIATION` with its Maven clause replaced by what the
    run read: the constant stays the template.
    """
    from autonomous_agent.harness.abx_harness import (
        CONTAINED_ARMS_DEVIATION,
        contained_arms_deviation,
    )
    from autonomous_agent.harness.arm_cache import (
        MAVEN_CLAUSE_TEMPLATE,
        cache_baseline_deviation,
        describe_baseline,
    )

    assert MAVEN_CLAUSE_TEMPLATE in CONTAINED_ARMS_DEVIATION
    unset = contained_arms_deviation(None)
    assert unset == CONTAINED_ARMS_DEVIATION.replace(
        MAVEN_CLAUSE_TEMPLATE, "Maven ran online: no snapshot was seeded"
    )
    assert unset != CONTAINED_ARMS_DEVIATION

    base = tmp_path / "snap"
    (base / "m2" / "repository").mkdir(parents=True)
    (base / "m2" / "repository" / "a.jar").write_bytes(b"x")
    record = describe_baseline(base)
    assert record is not None
    seeded = contained_arms_deviation(record)
    assert cache_baseline_deviation(record) in seeded
    assert MAVEN_CLAUSE_TEMPLATE not in seeded
    assert seeded.startswith("since 25/09/2026 the agent arms run inside a throwaway container")


# --- arm X priced over the ledger harvest ----------------------------------------------------------

#: A pinned run whose arm-X harvest counted the researcher Agents while its graph
#: did not. A pinned read that skips when this checkout does not hold the directory.
T1045_RUN = "smoketest-multi-company-v1-26092026T1045"
_FABLE = "us.anthropic.claude-fable-5-1"
#: That run's arm-X `usage_audit`, verbatim: the graph (four role Agents) and the harvest (plus researchers).
_T1045_GRAPH = {
    "input_tokens": 2_896,
    "output_tokens": 1_182_698,
    "cache_read_tokens": 157_420_009,
    "cache_creation_tokens": 4_369_336,
}
_T1045_HARVEST = {
    "input_tokens": 3_210,
    "output_tokens": 1_457_595,
    "cache_read_tokens": 161_250_678,
    "cache_creation_tokens": 5_135_530,
}


def _counted(counts: Mapping[str, int], source: str) -> Usage:
    return Usage(
        input_tokens=counts["input_tokens"],
        output_tokens=counts["output_tokens"],
        cache_read_tokens=counts["cache_read_tokens"],
        cache_creation_tokens=counts["cache_creation_tokens"],
        token_source=source,
    )


def _arm_x_row(
    graph: Mapping[str, int] = _T1045_GRAPH,
    harvest: Mapping[str, int] | None = _T1045_HARVEST,
    *,
    trial: int = 1,
    models: Sequence[str] = (_FABLE,),
) -> Trial:
    """An arm-X row the way `run_arm_x` hands it to `record_bedrock_cost`: the graph usage attributed to
    its configured model(s), and the usage audit beside it (none when `harvest` is None)."""
    t = _trial(PIPELINE_ARM, trial)
    usage = _counted(graph, TOKEN_SOURCE_GRAPH)
    if len(models) == 1:
        attribute_to_configured_model(usage, {"developer": models[0]})
    else:
        usage.models = [
            ModelUsage(model_id=m, output_tokens=graph["output_tokens"] // len(models))
            for m in models
        ]
    t.metrics.usage = usage
    if harvest is not None:
        t.usage_audit = _usage_audit(
            usage, _counted(harvest, TOKEN_SOURCE_ROLE_HARVEST), source=TOKEN_SOURCE_GRAPH
        )
    return t


def test_a_row_whose_harvest_outranks_its_graph_is_priced_over_the_harvest() -> None:
    """Audited, measured, harvest billed >= graph billed, one model -> priced over the harvest, the
    graph figure beside it, `pricing_basis` `role_harvest`; the row's own usage stays the graph's; the
    ceiling's pricer agrees; everything round-trips through the journal."""
    assert PRICING_BASIS_GRAPH == TOKEN_SOURCE_GRAPH
    assert PRICING_BASIS_HARVEST == TOKEN_SOURCE_ROLE_HARVEST
    t = _arm_x_row()
    assert harvest_outranks_graph(t)
    assert (t.bedrock_cost_usd_graph, t.pricing_basis) == (None, "")

    record_bedrock_cost(t, model=_FABLE)

    graph_usd = per_model_cost_usd(t.metrics.usage)
    priced, basis = pricing_usage(t)
    assert basis == PRICING_BASIS_HARVEST and priced.token_source == TOKEN_SOURCE_ROLE_HARVEST
    assert priced.billed_tokens == 167_847_013
    assert t.bedrock_cost_usd_graph == graph_usd
    assert t.bedrock_cost_usd == per_model_cost_usd(priced)
    assert t.bedrock_cost_usd is not None and t.bedrock_cost_usd > graph_usd
    assert t.pricing_basis == PRICING_BASIS_HARVEST and t.pricing_source
    # The journal keeps the graph's counters: the harvest is a pricing basis, not a rewrite.
    assert t.metrics.usage.billed_tokens == 162_974_939
    assert t.metrics.usage.token_source == TOKEN_SOURCE_GRAPH
    # The ceiling's view prices the same usage, so the journal and `arm_x_spend` cannot disagree.
    assert _trial_cost_usd(t) == t.bedrock_cost_usd
    assert modelled_spend([t]).usd == t.bedrock_cost_usd

    back = Trial.from_dict(json.loads(json.dumps(t.as_dict())))
    assert (back.bedrock_cost_usd, back.bedrock_cost_usd_graph, back.pricing_basis) == (
        t.bedrock_cost_usd,
        t.bedrock_cost_usd_graph,
        PRICING_BASIS_HARVEST,
    )
    assert pricing_usage(back)[0].billed_tokens == 167_847_013

    # An equal harvest does not outrank the graph: the graph basis, equal figures.
    same = _arm_x_row(harvest=_T1045_GRAPH)
    assert not harvest_outranks_graph(same)
    record_bedrock_cost(same, model=_FABLE)
    assert same.pricing_basis == PRICING_BASIS_GRAPH
    assert same.bedrock_cost_usd == same.bedrock_cost_usd_graph == graph_usd


def test_the_graph_prices_the_row_when_the_harvest_does_not_outrank_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Otherwise: a smaller harvest, no audit, an audit that did not run or measured nothing, a
    mixed-model row, a harvest the pricer refuses - all priced over the graph."""
    smaller = {**_T1045_GRAPH, "output_tokens": _T1045_GRAPH["output_tokens"] - 1}
    unmeasured = _arm_x_row()
    unmeasured.usage_audit = {**unmeasured.usage_audit, "measured": False}
    not_audited = _arm_x_row()
    not_audited.usage_audit = {"audited": False, "source": TOKEN_SOURCE_GRAPH, "detail": "none"}
    cases = {
        "smaller": _arm_x_row(harvest=smaller),
        "no audit": _arm_x_row(harvest=None),
        "unmeasured": unmeasured,
        "not audited": not_audited,
        "mixed": _arm_x_row(models=(_FABLE, "us.anthropic.claude-opus-5")),
    }
    for name, t in cases.items():
        assert not harvest_outranks_graph(t), name
        record_bedrock_cost(t, model=_FABLE)
        assert t.pricing_basis == PRICING_BASIS_GRAPH, name
        assert t.bedrock_cost_usd == t.bedrock_cost_usd_graph, name
        assert pricing_usage(t) == (t.metrics.usage, PRICING_BASIS_GRAPH), name
    assert cases["smaller"].bedrock_cost_usd == per_model_cost_usd(cases["smaller"].metrics.usage)

    # A harvest the pricer refuses falls back to the graph figure and the graph basis.
    from autonomous_agent.harness import abx_harness

    real = abx_harness.per_model_cost_usd

    def refuses_the_harvest(usage: Usage, *args: Any) -> float:
        if usage.token_source == TOKEN_SOURCE_ROLE_HARVEST:
            raise UnknownModelRate("no card")
        return real(usage, *args)

    monkeypatch.setattr(abx_harness, "per_model_cost_usd", refuses_the_harvest)
    refused = _arm_x_row()
    record_bedrock_cost(refused, model=_FABLE)
    assert refused.pricing_basis == PRICING_BASIS_GRAPH
    assert refused.bedrock_cost_usd == refused.bedrock_cost_usd_graph == real(refused.metrics.usage)
    monkeypatch.undo()

    # A row without the fields: `""` and `None`, priced over its own usage.
    older = Trial.from_dict(
        {k: v for k, v in _arm_x_row().as_dict().items() if k not in ("pricing_basis",)}
    )
    assert (older.pricing_basis, older.bedrock_cost_usd_graph) == ("", None)
    assert pricing_usage(older)[0] is older.metrics.usage
    assert _trial_cost_usd(older) == per_model_cost_usd(older.metrics.usage)

    # An agent arm has no graph: no graph figure, and the basis is its own instrument's name.
    agent = _trial(SINGLE_AGENT_ARM, 1)
    agent.metrics.usage = _counted(_T1045_GRAPH, TOKEN_SOURCE_UNRECORDED)
    record_bedrock_cost(agent, model=_FABLE)
    assert agent.bedrock_cost_usd_graph is None and agent.pricing_basis == TOKEN_SOURCE_UNRECORDED
    assert agent.bedrock_cost_usd == modelled_cost_usd(agent.metrics.usage)


def test_the_crash_path_floor_reads_role_harvest_with_no_graph_figure() -> None:
    """No `GraphResult` survived: the row's usage is already the harvest (a floor), there is no graph
    figure, the basis says so, and `modelled_spend` still calls the sum a floor."""
    t = _trial(PIPELINE_ARM, 1, status="error")
    floor = _counted(_T1045_HARVEST, TOKEN_SOURCE_ROLE_HARVEST)
    floor.partial = True
    attribute_to_configured_model(floor, {"developer": _FABLE})
    t.metrics.usage = floor
    t.usage_audit = _usage_audit(None, floor, source=TOKEN_SOURCE_ROLE_HARVEST)
    assert not harvest_outranks_graph(t)

    record_bedrock_cost(t, model=_FABLE)

    assert t.pricing_basis == PRICING_BASIS_HARVEST and t.bedrock_cost_usd_graph is None
    assert t.bedrock_cost_usd == per_model_cost_usd(floor)
    priced, basis = pricing_usage(t)
    assert priced is floor and basis == PRICING_BASIS_HARVEST
    assert modelled_spend([t]).is_floor

    # Nothing billed: `None`, never 0.0, on both figures.
    empty = _trial(PIPELINE_ARM, 2)
    empty.metrics.usage = Usage(token_source=TOKEN_SOURCE_GRAPH)
    record_bedrock_cost(empty, model=_FABLE)
    assert (empty.bedrock_cost_usd, empty.bedrock_cost_usd_graph) == (None, None)


def test_summarise_follows_the_pricing_basis() -> None:
    """The arm block's `billed_tokens_total`, `billed_tokens_sources`, `pricing_bases` and
    `modelled_cost.basis` / `usd_total` are all counted over the basis each row was priced on."""
    harvested = _arm_x_row()
    record_bedrock_cost(harvested, model=_FABLE)
    block = summarise([harvested])[PIPELINE_ARM]
    assert block["billed_tokens_total"] == 167_847_013
    assert block["billed_tokens_sources"] == [PRICING_BASIS_HARVEST]
    assert block["pricing_bases"] == [PRICING_BASIS_HARVEST]
    assert block["modelled_cost"]["basis"] == PRICING_BASIS_HARVEST
    assert block["modelled_cost"]["usd_total"] == harvested.bedrock_cost_usd

    graphed = _arm_x_row(harvest={**_T1045_GRAPH, "output_tokens": 0}, trial=2)
    record_bedrock_cost(graphed, model=_FABLE)
    both = summarise([harvested, graphed])[PIPELINE_ARM]
    assert both["billed_tokens_total"] == 167_847_013 + 162_974_939
    assert both["pricing_bases"] == [PRICING_BASIS_GRAPH, PRICING_BASIS_HARVEST]
    assert both["modelled_cost"]["basis"] == f"{PRICING_BASIS_GRAPH}; {PRICING_BASIS_HARVEST}"
    assert both["modelled_cost"]["usd_total"] == pytest.approx(
        (harvested.bedrock_cost_usd or 0) + (graphed.bedrock_cost_usd or 0), abs=1e-3
    )

    # A row without the fields summarises over its own usage.
    older = _arm_x_row(harvest=None)
    old_block = summarise([older])[PIPELINE_ARM]
    assert old_block["billed_tokens_total"] == 162_974_939
    assert old_block["pricing_bases"] == [""]
    assert old_block["modelled_cost"]["basis"] == PRICING_BASIS_GRAPH


def test_t1045_arm_x_row_reprices_over_the_harvest() -> None:
    """The pinned row, re-priced from its own journal line on the static
    table (which reproduces the price-list figure it recorded): $168.4491 over the graph, $195.1605 over
    the harvest, 167,847,013 billed tokens in the summary."""
    rows = [Trial.from_dict(r.payload) for r in pinned_run(T1045_RUN).journal_rows()]
    (row,) = [t for t in rows if t.arm == PIPELINE_ARM]
    recorded = row.bedrock_cost_usd
    assert (row.pricing_basis, row.bedrock_cost_usd_graph) == ("", None)
    assert row.usage_audit["billed_tokens"] == {"graph": 162_974_939, "harvest": 167_847_013}
    assert harvest_outranks_graph(row)

    record_bedrock_cost(row, model=_FABLE)

    assert row.pricing_basis == PRICING_BASIS_HARVEST
    assert row.bedrock_cost_usd_graph == recorded == 168.4491
    assert row.bedrock_cost_usd == 195.1605
    assert summarise([row])[PIPELINE_ARM]["billed_tokens_total"] == 167_847_013
    print(
        measure(
            "t1045 arm x repriced",
            graph_usd=row.bedrock_cost_usd_graph,
            harvest_usd=row.bedrock_cost_usd,
            billed_tokens=summarise([row])[PIPELINE_ARM]["billed_tokens_total"],
        )
    )


def test_arm_x_starts_the_test_preflight_before_the_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stubbed_pipeline: _Recorder
) -> None:
    """`run_arm_x` starts the roles' preflight runner on
    the running loop right before `drive`, as `cli.run_pipeline` does; a stub `roles` is a no-op."""
    import autonomous_agent.cli as cli_mod
    import autonomous_agent.roles.factory as factory_mod

    class Runner:
        def __init__(self) -> None:
            self.started_in_loop: list[bool] = []

        def start(self) -> bool:
            self.started_in_loop.append(asyncio.get_running_loop().is_running())
            return len(self.started_in_loop) == 1

    runner = Runner()
    roles = SimpleNamespace(test_preflight=runner, dispatcher=None)
    monkeypatch.setattr(factory_mod, "build_roles", lambda settings, **kwargs: roles)
    order: list[str] = []

    async def _drive(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        order.append(f"drive after {len(runner.started_in_loop)} start(s)")

    monkeypatch.setattr(cli_mod, "drive", _drive)
    _one_arm_x(tmp_path, stubbed_pipeline, require_sandbox=False)
    assert runner.started_in_loop == [True], "started once, on the running loop"
    assert order == ["drive after 1 start(s)"]


def _in_memory_tracer(monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(
        trace, "get_tracer", lambda name, *args, **kwargs: provider.get_tracer(name)
    )
    return exporter


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def test_run_trial_spans_and_replays_the_arm_stream_per_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every trial runs under one `aa.trial` span with the arm and the task
    on it; a docker agent arm's finished stream is replayed as one record per line at `detailed`,
    none at `summary`; `off` opens no span. The arm path itself (`run_agent_arm`) is not involved.
    """
    from autonomous_agent.harness import abx_harness

    monkeypatch.setenv("AGENT_OBSERVABILITY_ENABLED", "true")
    exporter = _in_memory_tracer(monkeypatch)
    logger = logging.getLogger("aa.trace")
    handler = _Records()
    logger.addHandler(handler)
    try:
        task = Task(
            id="t",
            title="t",
            prompt="p",
            hypothesis="h",
            modules=("ts-common",),
            expect_touched=("ts-common",),
        )
        corpus = Corpus(name="c", clone_url="u", branch="master", pinned_sha="0" * 40)
        lines = _agent_stream(
            _assistant(_text("Reading."), _edit("Write", "ts-common/A.java")),
            _assistant(_text("Done.")),
        )

        def fake_agent(
            task_: Task, worktree: Path, stream_path: Path, *_: Any, **__: Any
        ) -> tuple[Metrics, str, str]:
            stream_path.write_text("\n".join(lines), encoding="utf-8")
            return Metrics(), "ok", ""

        monkeypatch.setattr(
            abx_harness,
            "make_clone",
            lambda root, dest, sha, overlay=None: dest.mkdir(parents=True),
        )
        monkeypatch.setattr(abx_harness, "remove_clone", lambda dest: None)
        monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
        monkeypatch.setattr(abx_harness, "capture_diff", lambda worktree, sha, **_k: "")
        monkeypatch.setattr(
            abx_harness, "touched_services", lambda worktree, baseline=None: ["ts-common"]
        )

        def trial(name: str, detail: str, **kwargs: Any) -> Trial:
            run_dir = tmp_path / name
            run_dir.mkdir()
            return run_trial(
                task,
                "a",
                1,
                run_dir,
                corpus,
                tmp_path / "root",
                Gate(enabled=False),
                None,
                60,
                artifacts_dir=tmp_path / "art",
                observability_detail=detail,
                **kwargs,
            )

        t = trial("detailed", "detailed")
        assert t.status == "ok"
        (span,) = [s for s in exporter.get_finished_spans() if s.name == "aa.trial"]
        assert span.attributes["aa.arm"] == "a" and span.attributes["aa.task"] == "t"
        assert span.attributes["aa.role"] == "harness" and span.attributes["aa.kind"] == "trial"
        assert span.attributes["aa.attempt"] == "1" and span.attributes["aa.run_id"] == "detailed"
        assert span.attributes["aa.invocation_id"] == "detailed", "no invocation: the run id"
        assert span.attributes["session.id"] == "detailed"
        stream = [r for r in handler.records if hasattr(r, "aa.stream_type")]
        assert len(stream) == len(lines), "one record per stream line, replayed after the arm"
        assert all(
            getattr(r, "aa.arm") == "a" and getattr(r, "aa.role") == "harness" for r in stream
        )
        assert getattr(stream[0], "aa.tool") == "Write"
        # The invocation id, when the orchestrator passed one, is the span's and the records'.
        exporter.clear()
        handler.records.clear()
        trial("with-invocation", "detailed", invocation_id="aa-inv-7")
        (span,) = [s for s in exporter.get_finished_spans() if s.name == "aa.trial"]
        assert span.attributes["aa.invocation_id"] == "aa-inv-7"
        assert span.attributes["aa.run_id"] == "with-invocation"
        assert span.attributes["session.id"] == "aa-inv-7"
        assert all(
            getattr(r, "aa.invocation_id") == "aa-inv-7"
            for r in handler.records
            if hasattr(r, "aa.stream_type")
        )
        # summary: the span, no stream records.
        exporter.clear()
        handler.records.clear()
        trial("summary", "summary")
        assert len([s for s in exporter.get_finished_spans() if s.name == "aa.trial"]) == 1
        assert [r for r in handler.records if hasattr(r, "aa.stream_type")] == []
        # off: nothing, whatever the environment says.
        exporter.clear()
        trial("off", "off")
        assert exporter.get_finished_spans() == ()
        assert [r for r in handler.records if hasattr(r, "aa.stream_type")] == []
        # Not enabled: nothing either; the stream file is still the arm's record of truth.
        monkeypatch.delenv("AGENT_OBSERVABILITY_ENABLED")
        t = trial("unset", "detailed")
        assert exporter.get_finished_spans() == () and t.status == "ok"
        assert (tmp_path / "unset" / "stream-a-1.jsonl").read_text().splitlines() == lines
    finally:
        logger.removeHandler(handler)
