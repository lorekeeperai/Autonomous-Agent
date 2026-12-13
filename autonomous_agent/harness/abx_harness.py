"""A/B harness: the role pipeline (arm X) against a single agent (arm B).

    python -m autonomous_agent.harness.abx_harness --task train-ticket-8-group-change --arm both --trials 5
    python -m autonomous_agent.harness.abx_harness --task train-ticket-8-group-change --arm x --trials 5
    python -m autonomous_agent.harness.abx_harness --task <a task with a start_repo> --layout multirepo --arm both
    python -m autonomous_agent.harness.abx_harness --task train-ticket-8-group-change --arm b --dry-run

**Arm names.** The ungrounded single agent is **arm A**, the grounded single agent is **arm B**
and the pipeline is **arm X**. A journal that carries no ``arm_naming`` key holds the older letters
(0 / A / B) and its arm ids are translated on load (``Trial.from_dict``); on-disk artifact and
directory names keep the letters they were written with (``Trial.disk_arm``). The grounding ratio
is ``B ÷ A`` and the orchestration ratio is ``X ÷ B``.

Design constraints this module enforces, because getting any of them wrong
produces a number that looks credible and is not.

* **One variable.** Both arms receive the same requirement, the same empty
  workspace and the same Lorekeeper grounding over MCP. Arm B is a single agent
  with all eight read tools; arm X is the pipeline, whose roles are scoped to
  subsets of the same eight. What differs is orchestration - a Business role
  behind a requirements gate, a Solutions-Architect behind a design gate, a
  Developer behind a task gate, each running exactly once - and nothing else. An
  arm-B that lacked the graph would be measuring Lorekeeper again, which the
  sibling harness already did.
* **Arm X is run with implementation enabled, which is not the product's
  default.** `Settings.implement_code` defaults to False: a plain run plans the
  work and writes no code. Every score here is computed from the diff, and arm B
  always implements, so the default would compare a plan against an
  implementation and report the difference as orchestration. `run_arm_x` sets
  `AA_IMPLEMENT_CODE` explicitly and `summarise` refuses to aggregate any trial
  that reached it plan-only regardless - see `_plan_only`.
* **Identical scoring.** Neither arm's self-report is trusted. The harness lists
  the workspace, runs the tests it finds, and applies the task's invariant to
  what is on disk. Arm X's own ``status.md`` is deliberately ignored, and stays
  ignored: it is a self-report. *(The harness reads whether that file **exists**,
  which is a different thing: a lone ``HALT.md`` means the run refused at a gate
  and there is nothing to score - see ``_halt_verdict`` - while the contents of
  either document are scored by nothing. Its sibling reads the ``GraphResult``
  instead, because a graph that exhausted the **product's** own execution budget
  leaves *neither* document and so nothing in the directory to find -
  ``_incomplete_graph_verdict``. The two are additive and neither can see the
  other's case.)* The run workspace is bind-mounted into a container the pipeline
  creates for itself, so ``IntegrationReport.build_ok`` - the build command's exit
  status - and ``IntegrationReport.compiled`` - the claim about the code - both
  describe this run's code rather than whatever the container already held, which
  makes them meaningful and still does not make either a score, because arm B has
  no equivalent and a build is not a requirement met.
  **The container's lifetime is this harness's to own**, because ``cli.py`` owns it for a
  normal run and this harness deliberately bypasses ``cli.py`` (see ``run_arm_x``): the
  trial creates one, hands it to ``build_roles``, holds it open across the graph and removes
  it on every exit path - ``arm_x_sandbox``. And because that changes which tree those two
  fields are about, every trial records which of the three shapes it had
  (``mounted`` / ``attached`` / ``none``) in ``Trial.sandbox``, so a later reader can tell a
  failing build line caused by the ``--no-sandbox`` deviation from a real one. The build
  line renders **eight** states, three of them ``failed (...)``, and only
  ``failed (did not compile)`` says the generated code is broken.
* **Raw output is persisted before it is parsed.** A trial costs money; a parse
  costs nothing. Arm B's stream and arm X's ledger and trace are written to the
  run directory first, and every metric is derived from those files.
* **Arm X's per-execution artifacts land under the harness's run directory**, one
  ``<ddmmyyyy>T<hhmm>_<task-id>/`` per trial, holding the role handoff record, an
  ``execution.json`` naming the trial that produced it and the developer tree copied out
  before teardown. ``AA_ARTIFACTS_DIR`` is set for that reason: unset, it falls back to the
  constant of the same name (``config.AA_ARTIFACTS_DIR``), a single absolute machine-wide
  directory outside the checkout, so every trial of every run would pool its executions into
  that one place - location would no longer tell two trials apart, and nothing would sit
  beside the journal entry that scored it. Arm B has no equivalent and is given none - a
  single agent has no handoffs, and a differently shaped directory would invite a
  comparison the two arms cannot support.
* **Trials are isolated.** Each gets its own workspace and its own run id. Arm
  X's CLI derives a run id from ``sha1(prompt)`` and reuses the directory, which
  would append every trial's events onto one ``trace.jsonl`` and corrupt the
  traceability matrix - so the harness always supplies its own unique id.
* **Attempts are counted separately from completions**, for every capability an
  arm is granted, because a permission layer that silently refuses a tool turns
  an instrumented arm into an uninstrumented one that still looks busy.
* **No counter is trusted on its own word.** Every arm-X trial carries a
  ``counter_audit``: the live in-memory behavioural counters beside an independent
  recount of the same calls from the run's own ``trace.jsonl``, and whether the two
  agree: a classifier that tests for the wrong tool-name convention reads 0, and
  only a second record can contradict that zero. A disagreement is printed
  beside the trial's accounting line and never reconciled; arm B needs none of this,
  because its transcript already *is* the independent record. See ``_counter_audit``.
* **A partial measurement says so.** Every role is a graph node, so arm X's total
  is a total - but the harness still counts the Developer's executions off the
  execution order and marks the usage partial if it sees one with no tokens, which
  would mean the plumbing regressed.
* **A trial that crashed still spent money, and it says how much.** A raising or
  timed-out trial never produces a ``GraphResult`` to read usage from. The per-role
  figures ``activity.py`` harvests into the ledger as the run goes survive the crash
  exactly as the behavioural counters do, so ``run_arm_x`` falls back to them and stamps
  ``Usage.token_source`` with which instrument produced the number. **The
  ``GraphResult`` still wins wherever it exists**, the harvest is a floor and
  labelled one, and where both exist they are compared: a systematic gap between
  them is how an accounting bug announces itself, so it is reported per trial
  and never reconciled - the same discipline as ``counter_audit``. See
  ``_harvested_usage`` and ``_usage_audit``.
* **Neither arm is measured against a budget smaller than the one it declares.**
  A per-trial cap that fires inside an arm's normal duration is the instrument
  scoring itself. The default is per arm and arm X's is derived from the product's
  own declaration (`Settings.execution_timeout_seconds`) - see ``default_timeout_s``.
* **A timeout is an outcome, not an absence.** ``summarise`` still scores only
  ``status == "ok"``, but it reports the timeouts beside them and says whether
  they left a diff the harness could score. **And there are two clocks, kept apart:**
  ``timeout`` is this harness's own ``asyncio.wait_for`` cap, ``graph_not_completed``
  is the *pipeline's* execution budget returning a non-completed ``GraphResult``
  without raising. Each has its own status and its own reporting block, because arm
  X's cap is deliberately the looser of the two and conflating them would corrupt
  what either one means.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fnmatch
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Generator, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from autonomous_agent import processes
from autonomous_agent.harness import harness_config

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mcp import StdioServerParameters

from autonomous_agent import observability, project_config
from autonomous_agent.activity import activity_totals
from autonomous_agent.arm_provider import ARM_PROVIDER_ENV as _ARM_PROVIDER_ENV
from autonomous_agent.arm_provider import DEFAULT_MODEL_ID as _DEFAULT_MODEL_ID
from autonomous_agent.arm_provider import provider_region, provider_region_or_empty
from autonomous_agent.config import BACKEND_AGENTCORE, BACKEND_DOCKER, ROLE_MODEL_DEFAULTS
from autonomous_agent.grounding import mcp_servers

# The module, not the function: `run_agent_arm` takes a `store_credentials` *mapping* through its
# seam, so the resolver is reached as `arm_credentials.store_credentials` and the two names
# cannot shadow each other.
from autonomous_agent.harness import (
    arm_credentials,
    build_recipe,
    maven_repo_gate,
    outside_gate,
    run_record,
    run_stopped,
    trial_outcome,
)
from autonomous_agent.harness.accounting import (
    BEDROCK_PRICED_REGION,
    RESEARCHERS_ROW,
    STATIC_TABLE_SOURCE,
    TOKEN_SOURCE_GRAPH,
    TOKEN_SOURCE_ROLE_HARVEST,
    TOKEN_SOURCE_STREAM_ACCUMULATION,
    Metrics,
    Usage,
    aggregate_cost_usd,
    attribute_to_configured_model,
    harvest_rows,
    modelled_cost_usd,
    node_order,
    parse_stream,
    per_model_cost_usd,
    rate_source_for,
    token_log_line,
    usage_by_role,
    usage_from_graph_result,
    usage_from_role_harvest,
    usage_with_counters,
)
from autonomous_agent.harness.arm_cache import (
    ARM_CACHE_BASELINE_KEY,
    ARM_CACHE_BASELINE_UNSET,
    MAVEN_CLAUSE_TEMPLATE,
    MAVEN_SETTINGS_NAME,
    BaselineRecord,
    TrialCache,
    baseline_dir,
    cache_baseline_deviation,
    cache_mounts,
    describe_baseline,
    digest_of_meta,
    seed_trial_cache,
)
from autonomous_agent.harness.arm_container import (
    CONTAINER_ESTATE,
    CONTAINER_ETC,
    CONTAINER_WORKSPACE,
    CONTEXT_BOUND_FLAG,
    ArmMounts,
    arm_image,
    bedrock_domains,
    container_env,
    container_run_argv,
    context_bound_setting,
    exec_argv,
    kill_argv,
    read_boundary_of,
    read_boundary_setting,
    run_launch,
    sandboxed_settings_document,
)
from autonomous_agent.harness.arm_credentials import (
    STORE_KEYS,
    STORE_LOCAL_KEY,
    STS_DURATION_MAX_S,
    STS_DURATION_MIN_S,
    CredentialSource,
    SessionFactory,
    store_environment,
    trial_credentials,
)
from autonomous_agent.harness.arm_isolation import (
    Reach,
    contaminating_calls,
    outside_reach,
    outside_reach_trace,
    reach_summary,
    registry_mentions,
    registry_named_note,
)
from autonomous_agent.harness.arm_mcp import (
    bridge_file_name,
    container_argv,
    is_bridge_entry,
    lorekeeper_config_name,
    lorekeeper_server_document,
    other_config_name,
    write_container_mcp_configs,
)
from autonomous_agent.harness.arm_x_tools import (
    BASH_TIMEOUT_S,
    PIPELINE_DOCUMENT_NAMES,
    build_bash_tool,
    build_clone_tool,
    build_git_fetch_tool,
    exclude_pipeline_documents,
    expanded_server,
    other_mcp_clients,
    other_server_tools,
    prepare_scratch,
)
from autonomous_agent.harness.corpus import (
    CORPUS_DIR_ENV,
    Corpus,
    Member,
    capture_diff,
    corpus_present,
    corpus_root,
    ensure_corpus,
    get_corpus,
    make_clone,
    make_worktree,
    remove_clone,
    remove_worktree,
    touched_services,
    touched_services_from_patch,
)
from autonomous_agent.harness.corpus_overlay import JAVA21_OVERLAY
from autonomous_agent.harness.gate_slots import GateSlots
from autonomous_agent.harness.maven import (
    DEFAULT_MAVEN_TIMEOUT_S,
    LOCAL_RUNTIME,
    MAVEN_IMAGE,
    RUNTIME_ENV,
    BaselineUnusable,
    GateResult,
    added_modules,
    baseline_modules,
    baseline_outcomes,
    changed_outside_modules,
    find_container_runtime,
    reference_reactor_modules,
    restore_ownership,
    run_gate,
    touched_reference_modules,
)
from autonomous_agent.harness.node_gate import (
    NODE_IMAGE,
    BaselineMemory,
    BaselinePrewarm,
    baseline_cache_path,
    baseline_outcomes_node,
    baseline_output_tail,
    baseline_record,
    baseline_source,
    fill_baseline_exit,
    recompute_baseline_node,
    run_node_gate,
    ungated_rows,
)
from autonomous_agent.harness.node_gate import coverage_of as gate_coverage_of
from autonomous_agent.harness.node_gate import settle as settle_gate
from autonomous_agent.harness.run_stop import (
    ARM_API_ERROR_PREFIX,
    GATE_SKIPPED_API_ERROR,
    RUN_STOP,
    RunStopped,
    api_error_stop_reason,
    arm_api_error,
    drive_unless_stopped,
    ended_before_first_turn,
    stopped_reason,
)
from autonomous_agent.harness.scoring import (
    OVERREACH_NOTES,
    Score,
    diff_stats_by_service,
    invariant_ground_truth_refusal,
    missing_scorer,
    overreach_note,
    score_diff,
)
from autonomous_agent.harness.task import Task, foreign_corpus_refusal, get_task
from autonomous_agent.harness.test_repairs import record_test_repairs
from autonomous_agent.harness.tool_usage import (
    LOREKEEPER,
    SERVER_CONNECTED,
    TOOLS_RECORD,
    ToolUsage,
    expired_credential_errors,
    hook_injections,
    mcp_server_statuses,
    tool_log_line,
    usage_from_stream,
    usage_from_trace,
)

# The ledger key `delivery_completion` reads and the three verdicts its plan-derived figures are
# counted in, and the ledger key `_fan_out_record` reads. Eager, and imported rather than spelled
# as literals: a rename in `dev_pool` must not quietly capture nothing, and as an import it is an
# `ImportError` before any money is spent. The **journal's** own keys stay literals in
# `Trial.as_dict` - a product rename must not move a schema that is already on disk.
from autonomous_agent.nodes.delivery import BUILT, DELIVERY_ACCOUNT_KEY, NOT_BUILT, PARTIAL
from autonomous_agent.nodes.dev_pool import LEDGER_FAN_OUT
from autonomous_agent.nodes.diff import DIFF_ORIGIN_KEY

# The other pipeline name this module needs at **import** time, because `TRIAL_STATUSES` is a module
# constant and a status resolved inside a function could not be in it. Eager rather than lazy like every
# other `autonomous_agent` name here, and it adds no new class of dependency: `activity_totals` above is
# already an eager import of the same package, and `autonomous_agent.activity` itself imports Strands.
# Imported rather than spelled as a literal so that a rename in the product fails here loudly - see
# `GRAPH_NOT_COMPLETED_STATUS`. The *functions* that read a `GraphResult` are still imported lazily
# inside `_incomplete_graph_verdict`, which is what lets a test monkeypatch them on the product's module.
from autonomous_agent.nodes.terminal import GRAPH_NOT_COMPLETED

if TYPE_CHECKING:
    # The work root's record, for annotations only - `extensions` is imported at the module level
    # by no product module; `choose_storage` imports the chooser function-locally.
    from extensions.agentcore.local_tree import WorkRoot

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / harness_config.default("runs_dir")
JOURNAL_NAME = "trials.jsonl"

#: Environment variable the pipeline reads for its own whole-graph budget, named here so the
#: harness cannot drift from `autonomous_agent/config.py`. The harness *sets* this variable for
#: an arm-X trial (`arm_x_settings`) as well as reading it, so the graph's clock and the harness
#: cap agree by construction.
EXECUTION_TIMEOUT_ENV = "AA_EXECUTION_TIMEOUT"

#: **The graph budget an arm-X trial runs under when the operator sets no `AA_EXECUTION_TIMEOUT`.**
#: It is the harness's own figure, separate from the product's field default
#: (`Settings.execution_timeout_seconds`): a plain `autonomous-agent run` is not the benchmark.
#: Arm X is never capped below the budget its graph runs under, because `arm_x_settings` writes
#: this same value into the trial's `Settings`. The default per-trial cap is
#: `ARM_X_EXECUTION_CEILING_S` plus `ARM_X_OVERHEAD_ALLOWANCE_S`; this stays the initial budget.
ARM_X_EXECUTION_BUDGET_S: int = harness_config.default("arm_x_budget_s")

#: **The most an arm-X graph budget may be extended to by default.** The initial budget stays
#: `ARM_X_EXECUTION_BUDGET_S`; the fan-out extends it to `depth x story floor + integration floor`
#: within this ceiling, so the default per-trial cap is this plus `ARM_X_OVERHEAD_ALLOWANCE_S`.
#: `arm_x_settings` writes it as `AA_EXECUTION_CEILING` = the trial's cap minus the allowance.
ARM_X_EXECUTION_CEILING_S: int = harness_config.default("arm_x_ceiling_s")

#: Clock the harness spends on an arm-X trial *outside* the graph's own timeout: listing
#: the MCP server's tools, `new_run`, `build_roles`, and the teardown that closes the
#: client. It makes the product's `set_execution_timeout` what fires on a slow run
#: rather than this cap; the harness cap is only a backstop against a hang.
#:
#: The graph's own timeout **does not raise**: `GraphState.should_continue` fails,
#: `_execute_graph` sets `Status.FAILED` and *returns*, and `invoke_async` hands back a
#: `GraphResult(status=FAILED)` with neither `status.md` nor `HALT.md` in the run directory.
#: This harness drives `cli.drive()` directly to keep the `GraphResult` (see `run_arm_x`), so
#: `_incomplete_graph_verdict` reads it: the trial is journalled `GRAPH_NOT_COMPLETED_STATUS`,
#: excluded from every score, and given the product's own `HALT.md` through
#: `terminal.write_incomplete_halt`.
#:
#: Two failures look identical in the journal and are not the same thing: a gate refusal returns
#: `COMPLETED` with a `HALT.md` in the directory, and only `_halt_verdict` can see it; a graph that
#: exhausted its own budget leaves *neither* terminal document, and only the result object can see
#: it. The two checks run in order, each gated on the status still being `"ok"`, so neither can
#: relabel the other's finding.
ARM_X_OVERHEAD_ALLOWANCE_S: int = harness_config.default("arm_x_overhead_s")
#: Seconds creating arm X's run container and killing a container may take (docker only).
_RUN_CONTAINER_CREATE_TIMEOUT_S: int = harness_config.default(
    "run_container_create_timeout_s", "docker"
)
_CONTAINER_KILL_TIMEOUT_S: int = harness_config.default("container_kill_timeout_s", "docker")

#: Both agent arms' cap; arm A shares it by design, not fallthrough (see `default_timeout_s`).
#: Deliberately **not** derived from arm X's: neither agent arm is the product and neither
#: declares a budget of its own, so the cap is empirical, and the two caps are independent
#: instruments with no ordering promised between them - the invariant that matters is that arm X
#: is never capped below what the pipeline declares, and that lives in `default_timeout_s`.
#:
#: This clock is the agent arms' **only** per-trial guard: they carry no dollar ceiling (see
#: `agent_arm_argv`), so a hung `claude` subprocess sits until this cap kills it. Only arm X
#: carries a dollar bound (`--arm-x-budget-usd`), enforced **between trials** by this harness
#: against a Bedrock-list-modelled figure over recorded token counts (a harvested floor on a
#: crashed or timed-out trial; it can be overshot by one trial) - see `cost_ceiling_stop`.
DEFAULT_AGENT_TIMEOUT_S: int = harness_config.default("agent_arm_timeout_s", "docker")
#: The agent arms' default cap under the `agentcore` backend, larger than the docker default
#: because shell work on the shared mount is slower there. `--agent-timeout` wins over both;
#: run-meta records which default applied (`agent_timeout_default_s`, `agent_timeout_source`).
DEFAULT_AGENT_TIMEOUT_AGENTCORE_S: int = harness_config.default("agent_arm_timeout_s", "agentcore")

# --- which arms exist, as names rather than as literals at each branch -------
#
# The arms are named so the dispatch guard can be exhaustive instead of a default: an arm id
# this module does not know is refused rather than run as the pipeline. Journals written under
# the older letters are translated on load (see `LEGACY_ARM_MAP` and `Trial.from_dict`).

#: The arm ids that are one agent-CLI subprocess. Both go through `run_agent_arm`; they differ only in
#: whether it is handed an MCP config. Order is the order they should be *spent* in - see
#: `abx_benchmark.ARM_ORDER`, which is the same order for the same reason.
NO_LOREKEEPER_ARM = "a"
SINGLE_AGENT_ARM = "b"
AGENT_ARMS = (NO_LOREKEEPER_ARM, SINGLE_AGENT_ARM)

#: The arm id that runs this product's graph.
PIPELINE_ARM = "x"

#: Every arm this module can run. Not a superset of what either entry point *offers*:
#: `abx_harness.main`'s own `--arm` flag takes only `b`/`x`/`both`, which keeps `trials.json`'s
#: shape. Arm A is offered by `abx_benchmark.py` alone and reaches this module through `run_trial`.
KNOWN_ARMS = (NO_LOREKEEPER_ARM, SINGLE_AGENT_ARM, PIPELINE_ARM)

# --- the legacy arm letters, as data a loader can act on ----------------------
#
# Legacy journals store `"arm": "0"|"a"|"b"`, and those values COLLIDE with the vocabulary above:
# a legacy `"a"` is arm B and a legacy `"b"` is arm X, so reading a legacy row's letter at face
# value swaps two arms' figures. Rows that carry no `arm_naming` key are translated once on load
# and are stamped as translated so nothing mistakes them for current-vocabulary rows.

#: The arm vocabulary journal rows are written under.
ARM_NAMING = "abx-2026-08-28"
#: What a translated legacy row carries in memory instead, so nothing mistakes it for a row
#: that was written under the current vocabulary.
LEGACY_ARM_NAMING = "0ab-legacy"
#: Legacy id -> current id.
LEGACY_ARM_MAP = {"0": "a", "a": "b", "b": "x"}
#: Current id -> the letter a legacy run's FILES were written under (wt-*, diff-*, stream-*).
LEGACY_DISK_ARM = {"a": "0", "b": "a", "x": "b"}


def _unknown_arm(arm: str) -> str:
    """The refusal text for an arm id `run_trial` does not know.

    The message says what happened and which arms the caller may ask for.
    """
    return (
        f"unknown arm {arm!r}: this harness runs {', '.join(repr(a) for a in KNOWN_ARMS)}. "
        f"Before 2026-08-20 an unrecognised arm silently ran arm X - the pipeline, at roughly ten "
        f"times the cost - and wrote into arm X's own run directory, so this is refused rather "
        f"than defaulted."
    )


# --- what kind of container arm X's build stage had, recorded per trial -------
#
# The container shape decides which tree the build report (`IntegrationReport.build_ok`, the build
# command's exit status, and `IntegrationReport.compiled`, the claim about the code) is about, so it
# is recorded in the journal beside the trial it describes. A reader who finds a failing build line
# in a report can tell which shape produced it - a real build failure, a build of somebody else's
# tree, or no build at all.

#: A container this harness created for the trial, with the trial's own workspace bind-mounted.
#: `build_ok`'s exit status and `compiled`'s claim are both about the code the trial produced.
SANDBOX_MOUNTED = "mounted"
#: A container an operator was already running (`AA_SANDBOX_CONTAINER`), attached to. Its mounts
#: are the operator's, so nothing here can promise either field describes this trial's code.
SANDBOX_ATTACHED = "attached"
#: No container: `--no-sandbox`, or a plan-only trial with no build stage to need one. The build
#: stage cannot run a command, so neither field describes anything.
SANDBOX_NONE = "none"
#: Arm X ran with `AA_CONTAINED_ROLES` on - the build shell ran inside a role container with the
#: trial worktree mounted by the product's own dispatcher, so the harness held no handle and
#: created no container; `build_ok` is the report of a build that ran in that image.
SANDBOX_CONTAINED = "contained"
#: Arm X ran with `AA_AGENT_BACKEND=agentcore` - every role, fan-out child and researcher a session
#: of an AgentCore Runtime through the product's `AgentCoreDispatcher`, the harness itself inside the
#: orchestrator session with no container of its own; `build_ok` is the report of a build that ran in
#: the developer runtime's image. Its figures are not poolable with the shapes above.
SANDBOX_AGENTCORE = "agentcore"
#: Not recorded. An agent arm (which has no build stage), a dry run, and every journal row that
#: lacks the field. Deliberately distinct from `SANDBOX_NONE`: "the journal does not say" and
#: "there was no container" are different findings.
SANDBOX_UNRECORDED = ""


# --- what a journal row's `status` may say ------------------------------------
#
# The vocabulary is data: `TRIAL_STATUSES` below holds every status this module writes.

#: The pipeline refused at a gate and wrote `HALT.md`: a deterministic refusal addressed to a human,
#: with no `status.md`, no `tasks.md` and usually no code. **Not a completion, and not a failure of the
#: harness either** - which is why it is neither `ok` nor `error`. A halted trial is never scored.
#: See `_halt_verdict`.
HALTED_STATUS = "halted"
#: The arm-X dollar ceiling refused to *start* this trial. Nothing ran and nothing was spent, so it is
#: not `error` or `timeout` (both of which are pipeline failures, and `timeout` is evidence about the
#: clock reported in its own block), and it is not `blocked` either - that is `--dry-run`'s, and reusing
#: it would make "the plumbing was validated" indistinguishable from "the money ran out". See
#: `cost_ceiling_stop`.
BUDGET_STOPPED_STATUS = "budget_stopped"
#: **The product's own graph budget fired**: `invoke_async` returned a `GraphResult` whose status is not
#: `COMPLETED`, having raised nothing. Not `timeout` - that status is this harness's own `asyncio.wait_for`
#: cap and `_outcomes.timeouts` is the evidence block about *that* clock, so the product's clock is
#: kept out of it. Not `error` either:
#: nothing raised and nothing is wrong with the harness. See `_incomplete_graph_verdict`.
#:
#: **The product's own word for this fact, imported rather than spelled**, so a rename there fails loudly
#: here instead of leaving a status the product does not write. It is what `cli._drive_or_halt`
#: journals for a run through `run_pipeline`, and reusing it keeps one term for one
#: fact across the product, the halt document, `trace.jsonl` and this journal.
GRAPH_NOT_COMPLETED_STATUS = GRAPH_NOT_COMPLETED
#: **The run was stopped by a signal while this trial was live** (`autonomous_agent.harness.run_stopped`):
#: the harness journalled what the trial had - its session's usage and
#: cost when the session had ended or returned its harvest in time, an estimate from its stream
#: otherwise - with the stage it was cut at (`artifacts.stopped_stage`). Not `error`: nothing failed,
#: the operator stopped it. Never scored, and a resume by `--run-id` runs the trial again
#: (`already_recorded`); `load_journal` then reads the later row and drops this one.
STOPPED_STATUS = run_stopped.STOPPED_STATUS
#: Every value `Trial.status` may hold.
TRIAL_STATUSES = (
    "ok",
    "blocked",
    "error",
    "timeout",
    HALTED_STATUS,
    BUDGET_STOPPED_STATUS,
    GRAPH_NOT_COMPLETED_STATUS,
    STOPPED_STATUS,
)


def declared_execution_budget_s(
    env: Mapping[str, str] | None = None, *, cap_s: int | None = None, explicit_cap: bool = True
) -> int:
    """The graph budget an arm-X trial runs under: the operator's, else the cap's, else the harness's.

    `AA_EXECUTION_TIMEOUT` if set and numeric - the same variable `Settings.from_env` reads, so
    a benchmark run and the run it measures agree - else `ARM_X_EXECUTION_BUDGET_S`. The value
    returned here is also what `arm_x_settings` writes into the trial's `Settings`, so the graph's
    clock and the harness cap (`default_timeout_s("x")`) cannot disagree.
    Needs no import and no credentials, so `--help` can always print the default.

    `cap_s` - the trial's own wall-clock cap, passed by `run_arm_x` - is the second source: when
    the operator set no variable and an explicit cap is given, the budget is the cap minus
    `ARM_X_OVERHEAD_ALLOWANCE_S` (floored at 1 s), so the graph's clock fires before the cap for
    an explicit `--agent-timeout` as well as for the default. `default_timeout_s` calls this
    without a cap, so the derivation cannot become circular.
    """
    e = os.environ if env is None else env
    raw = e.get(EXECUTION_TIMEOUT_ENV)
    if raw:
        with contextlib.suppress(ValueError):
            return int(raw)
    # The default cap keeps the default budget - the room up to the ceiling is the phase-aware
    # extension's; an explicit cap sets the budget.
    #: "explicit" is the parser's fact (`explicit_cap_keyword`), never the value.
    if cap_s is not None and explicit_cap:
        return max(cap_s - int(harness_config.value("arm_x_overhead_s")), 1)
    return int(harness_config.value("arm_x_budget_s"))


def declared_execution_ceiling_s(
    env: Mapping[str, str] | None = None, *, cap_s: int | None = None, explicit_cap: bool = True
) -> int:
    """The ceiling an arm-X graph budget may be extended to: the trial's cap
    minus `ARM_X_OVERHEAD_ALLOWANCE_S` (floored at 1 s) when a cap is given, else
    `ARM_X_EXECUTION_CEILING_S`; never below the declared budget (`Settings.from_env` clamps the same
    way), so the graph's clock still fires before the cap."""
    budget = declared_execution_budget_s(env, cap_s=cap_s, explicit_cap=explicit_cap)
    if cap_s is not None:
        return max(cap_s - int(harness_config.value("arm_x_overhead_s")), 1, budget)
    return max(int(harness_config.value("arm_x_ceiling_s")), budget)


class ExplicitCapKeyword(TypedDict, total=False):
    """`explicit_cap`, present only when False - typed so `**` unpacks checked."""

    explicit_cap: bool


def explicit_cap_keyword(agent_timeout: int | None) -> ExplicitCapKeyword:
    """The keyword both entry points hand a trial: `{}` when the operator gave
    `--agent-timeout` (a cap is explicit by default, whatever its value), else
    `explicit_cap=False`, so the default cap keeps the initial budget."""
    return {} if agent_timeout is not None else {"explicit_cap": False}


def explicit_cap_forward(explicit_cap: bool) -> ExplicitCapKeyword:
    """`explicit_cap` onward only when False, so an explicit trial's call carries no extra keyword."""
    return {} if explicit_cap else {"explicit_cap": False}


def default_timeout_s(
    arm: str, env: Mapping[str, str] | None = None, *, backend: str | None = None
) -> int:
    """The per-trial wall-clock cap for `arm`, when `--agent-timeout` is not given.

    `backend`: the agent arms read `DEFAULT_AGENT_TIMEOUT_AGENTCORE_S` under `agentcore` and
    `DEFAULT_AGENT_TIMEOUT_S` otherwise (`None` = docker); arm X's rule does not depend on it.

    **The arms do not share a default, on purpose.** One number cannot be right for
    both: arm X's duration is set by the budget its graph runs under, while an agent arm's is
    far shorter. So arm X's is the ceiling its graph budget may reach plus the harness overhead
    outside it, and the agent arms' is empirical. `--agent-timeout` still overrides both, for
    every arm, because a deliberate common bound is a legitimate thing to ask for.

    **Arm A shares arm B's cap**: it is the same subprocess with one flag fewer. An unknown arm
    raises here instead of quietly borrowing a cap. No ordering between the agent arms' cap and
    arm X's is promised: they are independent instruments.
    """
    if arm == PIPELINE_ARM:
        # The ceiling's cap, or the operator's larger budget's.
        return declared_execution_ceiling_s(env) + int(harness_config.value("arm_x_overhead_s"))
    if arm in AGENT_ARMS:
        # The scope key of the project file, under the operator's overlay.
        scope = BACKEND_AGENTCORE if backend == BACKEND_AGENTCORE else BACKEND_DOCKER
        return int(harness_config.value("agent_arm_timeout_s", scope))
    raise ValueError(_unknown_arm(arm))


@dataclass
class Trial:
    task_id: str
    arm: str
    trial: int
    #: One of `TRIAL_STATUSES`, which is where the vocabulary is defined and where each value's
    #: meaning is written down.
    status: str
    reason: str = ""
    #: Which arm-id vocabulary this row's `arm` is stated in. `ARM_NAMING` for every row this
    #: module writes; `LEGACY_ARM_NAMING` for a legacy row whose id `from_dict` translated on
    #: load. A vocabulary name rather than a bool, so another vocabulary gets its own value.
    arm_naming: str = ARM_NAMING
    #: mono | multirepo. Recorded per trial because it changes what the numbers mean:
    #: in mono one grep reaches the whole estate, so a discovery cost measured there is
    #: not the cost a real estate charges.
    layout: str = "mono"
    #: **Arm X only**, and `SANDBOX_UNRECORDED` everywhere else: which kind of container the
    #: build stage had (the `SANDBOX_*` constants). Recorded per trial for the same reason
    #: `layout` is: it changes what a number means. `IntegrationReport.build_ok` (the build command's
    #: exit status) and `IntegrationReport.compiled` (the claim about the code) describe this trial's
    #: workspace only in the `mounted` shape, so no failing build line is readable without it. See
    #: the constants above.
    sandbox: str = SANDBOX_UNRECORDED
    #: **Agent arms only**, `""` everywhere else: where the arm's reads were bounded -
    #: `container` (the per-trial container alone; the CLI's read block off) or `cli` (the CLI's block on
    #: top of the container). `""` is "unrecorded": arm X has no CLI document,
    #: and a journal without the field cannot say. Recorded per trial for the reason `sandbox` is: it
    #: changes what a denial count means - a `cli` trial's denials are not pooled with a `container` one's.
    read_boundary: str = ""
    #: **Agent arms only**: the context bound the arm was launched with, in tokens
    #: (`--autocompact`, from `AA_ARM_CONTEXT_BOUND`); `None` is no bound - switched off, arm X, or a
    #: journal without the field. A bounded session's cost and turns are not pooled with an unbounded one's.
    context_bound: int | None = None
    metrics: Metrics = field(default_factory=Metrics)
    score: Score = field(default_factory=Score)
    #: Raw artifacts this trial produced, relative to the run directory.
    artifacts: dict[str, str] = field(default_factory=dict)
    #: **Arm X only**, and empty for every other trial: the live behavioural counters, the
    #: independent recount of the same numbers from `trace.jsonl`, and whether the two agree.
    #: See `_counter_audit` for the shape and for why arm B has none. Kept here rather than on
    #: `Metrics` because `Metrics`' fields are per-arm *measurements* and this is a statement
    #: about the instrument that produced them.
    counter_audit: dict[str, Any] = field(default_factory=dict)
    #: **Arm X only**, and empty for every other trial: the token counts the `GraphResult`
    #: reported beside the ones harvested per role from the ledger, which of the two the trial
    #: published, and whether they agree. Beside `counter_audit` for the same reason and at the
    #: same level - it is a statement about the instrument, not a measurement - and separate from
    #: it because the two audit different records and either can be sound while the other is not.
    #: See `_usage_audit`.
    usage_audit: dict[str, Any] = field(default_factory=dict)
    #: **Arm X only**, and empty for every other trial: the fan-out's own account of which stories it
    #: was assigned and which of them produced a plan, copied verbatim out of `ledger[LEDGER_FAN_OUT]`.
    #: Beside the two audits above at the same level and for the same reason - `Metrics`' fields are
    #: per-arm measurements and this is a statement about what the run's Developer *was*. Empty for a
    #: default run, where the product writes no record; `Metrics.fan_out_developers` is what tells that
    #: apart from a fan-out lost before it recorded. See `_fan_out_record`.
    developer_fan_out: dict[str, Any] = field(default_factory=dict)
    #: **Arm X only**, `None` everywhere else: did the Developer's one pass deliver every
    #: story of the design? `False` when any story is partial or not built - read from
    #: `ledger["delivery_account"]` on a run that wrote one, derived from the run's `tasks.json` as
    #: `all(done)` on a run without one. `None` for arms A and B, which have no plan to be
    #: complete against, for a journal row without the field, and for an arm X whose
    #: record the harness could not read: an unreadable record is not a measured incompleteness. A
    #: statement about *scope*, as the ticks are about fulfilment, and like them reported, never
    #: verified. See `delivery_completion`.
    complete: bool | None = None
    #: Which tools and MCP servers this trial used, how often, in what order, and whether
    #: Lorekeeper came first (`autonomous_agent/harness/tool_usage.py`, `ToolUsage.as_dict`).
    #: `{}` on a row without the field or a trial whose derivation failed - never invented.
    #: An observation beside the figures, entering none of them.
    tool_usage: dict[str, Any] = field(default_factory=dict)
    #: How many calls this trial made into a context outside its own worktree - the operator's
    #: auto-memory, another run's directory, this repository's own tree
    #: (`autonomous_agent/harness/arm_isolation.py`). Beside `tool_usage`'s `hook_injections` and read the same way:
    #: **`None` is *not recorded*, never a claimed zero** - a journal row without the field reads
    #: `None`. The benign `own_session` channel is excluded, so a non-zero
    #: figure always means another context was read. Isolation is measured per trial, not merely
    #: configured: `agent_arm_argv` configures it, this is the reading. Arm X is read
    #: too, from its `aa-runs/<id>/trace.jsonl` (`arm_isolation.outside_reach_trace`).
    outside_reach: int | None = None
    #: How many times this trial's transcript named the task registry,
    #: the answer key (`arm_isolation.registry_mentions`, the same stream or
    #: `trace.jsonl` the reach scan read, counted inside `_record_outside_reach`). **`None` is *not
    #: recorded*, never a claimed zero**: a row without the field, and a trial whose
    #: transcript was not scanned. A non-zero count marks an `ok` trial `error` with
    #: `arm_isolation.REGISTRY_NAMED_NOTE` - a contaminated control is not a control.
    registry_named: int | None = None
    #: This trial's usage priced on the Bedrock list the harness held when the money was spent
    #: (`record_bedrock_cost`) - per model where the row names its models, the
    #: Opus-5 aggregate otherwise. **`None` is *unpriceable*, never a free trial**: nothing billed, or
    #: a model with no card anywhere. Arms A, B and X alike; the agent arms keep the CLI's `cost_usd`
    #: (first-party list) beside it.
    bedrock_cost_usd: float | None = None
    #: Which list priced `bedrock_cost_usd`: `accounting.rate_source_for` - `price-list-api
    #: <yyyy-mm-dd>`, `price-list-api (cached dd/mm/yyyy)`, or the static table's name. `""` on a row
    #: without the field, which is "the row does not say", never a claim.
    pricing_source: str = ""
    #: The same row priced over the `GraphResult`'s counters, kept beside `bedrock_cost_usd` whenever
    #: arm X's graph billed anything. `None` on an agent arm (no graph), on the crash-path floor (no
    #: graph survived), on a row where the graph billed nothing, and on a row without the field.
    bedrock_cost_usd_graph: float | None = None
    #: The token record `bedrock_cost_usd` was counted over: `role_harvest`
    #: (`PRICING_BASIS_HARVEST`: the ledger harvest, which also holds the researcher Agents) or
    #: `graph_result` (`PRICING_BASIS_GRAPH`) on arm X; an agent arm's own `token_source`. `""` on a row
    #: without the field - "the row does not say", priced over its own usage.
    #: `stream_accumulation` (`PRICING_BASIS_ESTIMATE`) on an agent arm whose token record is a
    #: partial stream - the row then carries `bedrock_cost_estimate_usd` and no `bedrock_cost_usd`.
    pricing_basis: str = ""
    #: An **estimate**, never a cost: the row's
    #: usage priced at the arm's configured model's card (`accounting.aggregate_cost_usd`) when its token
    #: record is a `stream_accumulation` - a timed-out or crashed agent arm's partial stream, which
    #: over-counts. Such a row leaves
    #: `bedrock_cost_usd` None, so no sum reads the figure; the report labels it. `None` on every other
    #: row, on a partial stream nothing priced (no card, nothing billed) and on a row without the field.
    bedrock_cost_estimate_usd: float | None = None
    #: The digest of the dependency snapshot this trial's arm was seeded from
    #: (`record_cache_baseline`, read back from the run's meta so a row never
    #: invents one) - `arm_cache.describe_baseline`'s sha256 over the `m2/repository` manifest. `""`
    #: on a row without the field and on a run that seeded no snapshot: "the row does not say".
    #: Two rows with different digests are two generations and are never pooled (`summarise`).
    cache_baseline_digest: str = ""
    #: How many tests failed at the arm's preflight, before it changed anything
    #: (`autonomous_agent/harness/test_repairs.py`): an agent arm's first
    #: `PREFLIGHT_FAILED_TESTS:` line, arm X's `baseline_tests`. **`None` is *not recorded*, never a
    #: claimed zero**: a row without the field, an arm that wrote no line, a run that measured none.
    preflight_failed_tests: int | None = None
    #: What the arm did with the pre-existing failures: the gate's `newly_passing` - or arm X's own
    #: classification - split into `related` / `unrelated` (a policy violation) / `incidental`, with the
    #: arm's `declared` repairs, the changed `build_files` and the `source`. `{}` is *not recorded*.
    baseline_repairs: dict[str, Any] = field(default_factory=dict)
    #: How arm X's test preflight ended (`test_repairs.preflight_record_of_ledger`):
    #: `{status: ok | failed | skipped, at}` and on a failure `class` and `error_name`. The row's
    #: `status` is not moved by it - the gate measures its own baseline. `{}` on an agent arm's row,
    #: on a run without a preflight and on a row without the field; written only when set.
    preflight: dict[str, Any] = field(default_factory=dict)
    #: An agent arm that ended on a model-service error after doing work
    #: (`autonomous_agent.harness.trial_outcome`): `{service_status, turn, work_gated, work_scored}` - the row stays
    #: `error` (the arm did not finish) and says its tree was still gated and scored. `{}` on every
    #: other row; written only when set, so every other row keeps its keys.
    partial: dict[str, Any] = field(default_factory=dict)

    @property
    def scored(self) -> bool:
        """Does this row enter the statistics? `status == "ok"` and not a plan-only arm X.

        **The one predicate, in one place.** `summarise` and the benchmark both select on it, so
        the journal's summary block and the reports cannot disagree about which trials were scored.
        A trial that is not scored keeps every diff-derived figure it
        recorded - `recall`, `correct_recall`, `overreach`, the gate verdict - in its row: they are
        *captured for reading* (`_outcomes` lists a timeout's under `timeouts.partial_work`) and
        never averaged. Written
        into every row by `as_dict` and derived again on load, never read back.
        """
        return self.status == "ok" and self.metrics.implement_code is not False

    @property
    def disk_arm(self) -> str:
        """The letter this trial's on-disk artifacts were written under (`wt-*`, `diff-*`, `stream-*`).

        Equal to `arm` for every row written under the current vocabulary. A legacy row's
        run directory keeps the letters it was recorded with - journal rows are translated on
        load and no file is migrated - so any
        reader opening `diff-{arm}-{n}.patch` or `stream-{arm}-{n}.jsonl` for a loaded trial must
        go through this, not through `arm`, or it opens a different arm's artifact on
        every legacy run.
        """
        return LEGACY_DISK_ARM[self.arm] if self.arm_naming != ARM_NAMING else self.arm

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "arm": self.arm,
            # Written on every row, so a reader can tell a row stated in the current vocabulary
            # from a legacy one without guessing from the letters - which collide.
            "arm_naming": self.arm_naming,
            "trial": self.trial,
            "status": self.status,
            # Derived (`Trial.scored`), written so a reader of `trials.jsonl` need not know the
            # predicate; ignored by `from_dict`, which derives it again.
            "scored": self.scored,
            "reason": self.reason,
            "layout": self.layout,
            "sandbox": self.sandbox,
            "read_boundary": self.read_boundary,
            "context_bound": self.context_bound,
            "metrics": self.metrics.as_dict(),
            "score": self.score.as_dict(),
            "artifacts": self.artifacts,
            "counter_audit": self.counter_audit,
            "usage_audit": self.usage_audit,
            # Derived from the audit - the harvest's billed tokens beside
            # `metrics.usage.billed_tokens` (the graph's on arm X); `None` without a harvest.
            "billed_tokens_harvest": harvest_billed_tokens(self.usage_audit),
            # A literal, not `LEDGER_FAN_OUT`: the journal's schema is this module's and must not
            # move if the product renames its ledger key. The two are the same word, so one
            # search term finds both `ledger.json` and the journal.
            "developer_fan_out": self.developer_fan_out,
            # A literal for the same reason: the product's key is `delivery_account`, the journal's is
            # the flag itself, and a rename of either must not move the other.
            "complete": self.complete,
            "tool_usage": self.tool_usage,
            "outside_reach": self.outside_reach,
            # Beside it, the same `None` rule.
            "registry_named": self.registry_named,
            # The Bedrock-list price and the list that priced it.
            "bedrock_cost_usd": self.bedrock_cost_usd,
            "pricing_source": self.pricing_source,
            # The graph-priced figure and the basis.
            "bedrock_cost_usd_graph": self.bedrock_cost_usd_graph,
            "pricing_basis": self.pricing_basis,
            # The partial-stream estimate.
            "bedrock_cost_estimate_usd": self.bedrock_cost_estimate_usd,
            # The seeded snapshot's digest.
            "cache_baseline_digest": self.cache_baseline_digest,
            "preflight_failed_tests": self.preflight_failed_tests,
            "baseline_repairs": self.baseline_repairs,
            **({"partial": self.partial} if self.partial else {}),
            **({"preflight": self.preflight} if self.preflight else {}),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Trial:
        """Rebuild from the journal.

        ``as_dict`` injects derived keys (``billed_tokens``, ``invariant_held``,
        ``gate_passed``) that are properties, so feeding the serialised form
        straight back to a constructor would raise. Both nested types filter by
        their declared fields for exactly that reason.
        """
        # A row with no `arm_naming` key holds the legacy letters (0->a, a->b, b->x) - a legacy
        # `"a"` is arm B - so it is translated exactly once, here, and stamped
        # `LEGACY_ARM_NAMING` so nothing downstream mistakes it for a current-vocabulary row and
        # `disk_arm` can still name the files it was written beside. A payload that carries the
        # key is loaded verbatim, whatever it says: that is what makes a reload idempotent, and
        # a re-serialised legacy row (which carries the key) is never translated twice.
        if "arm_naming" in payload:
            arm, arm_naming = payload["arm"], payload["arm_naming"]
        else:
            arm = LEGACY_ARM_MAP.get(payload["arm"], payload["arm"])
            arm_naming = LEGACY_ARM_NAMING
        return cls(
            task_id=payload["task_id"],
            arm=arm,
            arm_naming=arm_naming,
            trial=payload["trial"],
            status=payload["status"],
            reason=payload.get("reason", ""),
            layout=payload.get("layout", "mono"),
            # May be absent (an older journal, an agent arm, a dry run). It loads as
            # `SANDBOX_UNRECORDED` rather than as `SANDBOX_NONE`: the journal does not say, and
            # nothing is inferred here.
            sandbox=payload.get("sandbox") or SANDBOX_UNRECORDED,
            # May be absent; `""` is "cannot say", never `cli` or `container` - the same rule as
            # `sandbox` above.
            read_boundary=str(payload.get("read_boundary") or ""),
            # May be absent: `None`, the reading of a launch without a bound.
            context_bound=(
                payload["context_bound"] if isinstance(payload.get("context_bound"), int) else None
            ),
            metrics=Metrics.from_dict(payload.get("metrics") or {}),
            score=Score.from_dict(payload.get("score") or {}),
            artifacts=payload.get("artifacts") or {},
            # May be absent (an older journal, an agent arm, a dry run) - hence `or {}` rather
            # than a required key.
            counter_audit=payload.get("counter_audit") or {},
            # May be absent, and `{}` means "no audit ran" rather than "the two sources
            # agreed". Same rule as `counter_audit` above.
            usage_audit=payload.get("usage_audit") or {},
            # May be absent, and is for every trial whose run did not fan out. `{}` is "this row
            # cannot say", never "that fan-out delivered nothing".
            developer_fan_out=payload.get("developer_fan_out") or {},
            # May be absent, and `None` is "this row cannot say", never `False`:
            # `abx_benchmark._rerender` re-derives it from the run's plan
            # when one is on disk. `.get` with no default, so nothing here invents a verdict.
            complete=payload.get("complete"),
            tool_usage=payload.get("tool_usage") or {},
            # May be absent, where `None` is "this row cannot say" and not a zero - the same rule
            # `sandbox` and `complete` follow, and the reason the report prints `not recorded`
            # rather than `none` for those rows.
            outside_reach=payload.get("outside_reach"),
            # May be absent: `None` is "not recorded".
            registry_named=payload.get("registry_named"),
            # May be absent: `None` and `""` are "this row
            # does not say", and `_priced` falls back to the modelled figure for such a row.
            bedrock_cost_usd=payload.get("bedrock_cost_usd"),
            pricing_source=payload.get("pricing_source") or "",
            # May be absent: `None` and `""` are "this
            # row does not say", and `pricing_usage` prices such a row over its own usage.
            bedrock_cost_usd_graph=payload.get("bedrock_cost_usd_graph"),
            pricing_basis=payload.get("pricing_basis") or "",
            # May be absent: `None` is "this row does not say".
            bedrock_cost_estimate_usd=payload.get("bedrock_cost_estimate_usd"),
            # May be absent: `""` is "this row does not say", never a snapshot.
            cache_baseline_digest=payload.get("cache_baseline_digest") or "",
            preflight_failed_tests=payload.get("preflight_failed_tests"),
            baseline_repairs=payload.get("baseline_repairs") or {},
            # Absent from every row that is not such an arm: `{}`.
            partial=(dict(payload["partial"]) if isinstance(payload.get("partial"), dict) else {}),
            # May be absent, and is on agent arms: `{}`.
            preflight=(
                dict(payload["preflight"]) if isinstance(payload.get("preflight"), dict) else {}
            ),
        )


def append_journal(run_dir: Path, trial: Trial) -> None:
    """Record a finished trial immediately, and durably.

    Append-only, flushed and fsynced: a trial that has been paid for must survive
    the process that produced it, and a run must be readable while it is still
    going.
    """
    with (run_dir / JOURNAL_NAME).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(trial.as_dict()) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def load_journal(run_dir: Path) -> list[Trial]:
    path = run_dir / JOURNAL_NAME
    if not path.exists():
        return []
    done: list[Trial] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            done.append(Trial.from_dict(json.loads(line)))
        # A torn final line is what a kill mid-write leaves. Skipping it costs
        # one trial; refusing to parse would cost the whole resume.
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            print(f"journal: skipping unreadable entry ({exc})", file=sys.stderr)
    # A trial a signal cut and a resume ran again has two rows; the later one
    # is the trial's. The file keeps both - the cut attempt's cost stays on the record.
    return [
        t
        for i, t in enumerate(done)
        if t.status != STOPPED_STATUS
        or not any(o.arm == t.arm and o.trial == t.trial for o in done[i + 1 :])
    ]


# --- arm B: a single agent, same grounding ----------------------------------


def run_backend(env: Mapping[str, str] | None = None) -> str:
    """The backend this run's declarations are read for: `AA_AGENT_BACKEND` of `env` (the process
    environment by default), else `agent_backend` of the project file under the operator's file;
    `docker` when neither names a known backend."""
    environ = os.environ if env is None else env
    named = environ.get(project_config.BACKEND_ENV) or project_config.merged(env).get(
        "agent_backend"
    )
    word = str(named or "").strip().lower()
    return BACKEND_AGENTCORE if word == BACKEND_AGENTCORE else BACKEND_DOCKER


def declared_servers(
    env: Mapping[str, str] | None = None, backend: str | None = None
) -> dict[str, mcp_servers.ServerDeclaration]:
    """The project file's `[mcp_servers.<name>]` declarations as the run's backend resolves them:
    a table under `[local]` or `[agentcore]` counts for that backend alone. `backend` defaults to
    `run_backend(env)`."""
    return mcp_servers.load(env, backend or run_backend(env))


def write_mcp_config(path: Path, project: Path | None = None) -> Path:
    """Arm B's grounding record, `run_dir/mcp.json`: Lorekeeper over stdio.

    With a hosted Lorekeeper declared in the project file the record is the signing bridge as this
    process would start it (`python -m <bridge module> <bridge arguments>`), whatever `.mcp.json`
    says.
    From ``<project>/.mcp.json`` when the operator's file is there (the docker backend on the
    operator's box) - read, not restated, so arm B cannot drift from the server arm X's roles talk
    to. Otherwise the in-image server declaration, `arm_mcp.lorekeeper_server_document({})`: an
    installed package has no `.mcp.json` beside it. The configuration the arm receives is
    `write_container_mcp_configs`' document under the docker runtime and the AgentCore launcher
    alike; `run_agent_arm` reads this file as the grounding signal, and the run keeps it as the
    record of what arm B was grounded by.
    """
    hosted = declared_servers()[mcp_servers.LOREKEEPER]
    declared_file = declared_mcp_file(project)
    if hosted.hosted:
        bridge = {
            "command": sys.executable,
            "args": ["-m", mcp_servers.BRIDGE_MODULE, *mcp_servers.bridge_args(hosted)],
            "env": {},
        }
        document: dict[str, Any] = {"mcpServers": {LOREKEEPER_SERVER_NAME: bridge}}
    elif declared_file is not None and declared_file.exists():
        declared = json.loads(declared_file.read_text(encoding="utf-8"))["mcpServers"][
            LOREKEEPER_SERVER_NAME
        ]
        document = {"mcpServers": {LOREKEEPER_SERVER_NAME: declared}}
    else:
        document = lorekeeper_server_document({})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path


#: The server name `.mcp.json` gives the grounding server; everything else in it is an *other*
#: server. Arm A is not granted this name and is granted every other.
LOREKEEPER_SERVER_NAME: str = harness_config.default("mcp.lorekeeper_server_name")
#: The second config file the agent arms receive, beside `mcp.json`: every other server.
OTHER_MCP_CONFIG_NAME = "mcp-other.json"

#: The Lorekeeper-first rule. Arm B receives
#: it as `--append-system-prompt`; every arm-X role receives it as a system-prompt preamble through
#: `build_roles(system_prompt_preamble=...)`, a default-off seam; arm A - the control - receives
#: nothing. The product's shipped prompts already search Lorekeeper first;
#: this adds *precedence*: Lorekeeper overrides every other guidance, and other servers only
#: enrich where it lacks. One constant so the two grounded arms are told the same words.
LOREKEEPER_FIRST_RULE: str = harness_config.prompt_text("prompts/lorekeeper_first_rule.md")

#: The deviation every entry point records in its pre-spend run-meta write: what separates the
#: two agent arms, and what arm X's roles carry.
LOREKEEPER_FIRST_DEVIATION = (
    "since 18/09/2026 arms A and B differ in three Lorekeeper-only respects - the Lorekeeper MCP "
    "config file, arm A's `mcp__lorekeeper` deny rule, and arm B's appended Lorekeeper-first "
    "system prompt (`LOREKEEPER_FIRST_RULE`: consult Lorekeeper first, it overrides every other "
    "guidance, other servers only enrich where it lacks) - and arm X's roles carry the same rule "
    "as a prompt preamble; every arm may use the other MCP servers `.mcp.json` names; agent-arm "
    "figures are not comparable across that date"
)

#: The blast-radius rule for arm B: the product's
#: `## Blast radius — a mandatory step` (the Solutions-Architect's and the Developer's role prompts)
#: re-stated for one agent that designs, plans and implements in a single session. Arm B receives it
#: behind the Lorekeeper-first rule in `GROUNDED_ARM_SYSTEM_PROMPT`; arm X is *not* given it - its
#: roles already carry the product's step and its `Design`/`TaskPlan` schema refuses an artifact
#: without the `blast_radius` record, so a copy in the preamble would restate its own prompts; arm A -
#: the control, with no Lorekeeper - is told nothing. Arm B writes no `design.md`, so the rule asks for
#: the blast radius in the final message, which its kept `stream-b-<n>.jsonl` transcript holds.
BLAST_RADIUS_RULE: str = harness_config.prompt_text("prompts/blast_radius_rule.md")

#: The pathway rule for arm B: read the candidate repositories' code for the *mechanism* by which
#: the start repository's data reaches them before excluding one. Corpus-neutral; it says search,
#: read, record - never change (overreach is the opposite failure and stays scored). Separate from
#: `LOREKEEPER_FIRST_RULE`, which is also every arm-X role's preamble; arm X gets the habit through
#: its own role prompts. Arm A - the control - is told nothing.
PATHWAY_RULE: str = harness_config.prompt_text("prompts/pathway_rule.md")

#: The search-scope rule for arm B. One store may hold more than the estate a task lives in, and a
#: `search_code` call without `space_ids` reads all of it. `list_repositories` returns `space_id`,
#: `space_kind`, `repo_url`, `last_commit_sha`, `last_ingested_at` and `component_count` per space -
#: no field, group or filter says which estate a space belongs to - so the rule keys on a channel
#: the arm already reads: the repositories its working environment lists
#: (`multirepo.contained_preamble` / `environment_preamble`, and `mono_preamble` on the mono
#: layout), matched against the repository part of each listed id. No id is written here and no
#: corpus is named. Arm X's roles carry one sentence in their own prompts; arm A - no Lorekeeper -
#: is told nothing.
SEARCH_SCOPE_RULE: str = harness_config.prompt_text("prompts/search_scope_rule.md")

#: Arm B's Lorekeeper rules as one value, one blank line between: Lorekeeper-first, the
#: blast-radius rule, the pathway rule that qualifies it, and the search-scope rule last.
GROUNDED_ARM_SYSTEM_PROMPT = (
    f"{LOREKEEPER_FIRST_RULE}\n\n{BLAST_RADIUS_RULE}\n\n{PATHWAY_RULE}\n\n{SEARCH_SCOPE_RULE}"
)

#: The test-repair rule, an instruction to **every** agent arm: measure the failing tests before
#: changing anything and log them, repair a pre-existing one only when the job's change covers it
#: and log that too, never touch an unrelated one. Lorekeeper-free on purpose, so arm A - the
#: control - receives it as well and the A/B difference stays Lorekeeper-only. Arm X's roles carry
#: the product's own preflight baseline instead (`nodes/test_preflight.py`); this constant is the
#: agent arms' copy of the same policy.
#:
#: The rule is one template rendered per toolchain by `test_repair_rule`: the only clause that
#: differs is the id shape the arm is asked to write - `Class#method` for a Maven corpus,
#: `<repository>::<suite>::<test name>` (`node_gate.test_id`) for a Node one - so the journal's
#: `REPAIRED_TEST` reader and the reconciliation see the gate's own ids. `TEST_REPAIR_RULE` equals
#: the maven rendering.
TEST_REPAIR_ID_SHAPES: dict[str, str] = {
    "maven": "`Class#method`",
    "node": "`<repository>::<suite>::<test name>`",
}
_TEST_REPAIR_RULE_TEMPLATE: str = harness_config.prompt_text("prompts/test_repair_rule.md")


def test_repair_rule(toolchain: str) -> str:
    """The agent arms' test-repair rule with `toolchain`'s id shape (`TEST_REPAIR_ID_SHAPES`); every
    other word identical. `ValueError` naming the known toolchains for any other word."""
    shape = TEST_REPAIR_ID_SHAPES.get(toolchain)
    if shape is None:
        known = ", ".join(sorted(TEST_REPAIR_ID_SHAPES))
        raise ValueError(
            f"unknown toolchain {toolchain!r} for the test-repair rule (known: {known})"
        )
    return _TEST_REPAIR_RULE_TEMPLATE.format(shape=shape)


def arm_system_prompt(arm: str, toolchain: str) -> str:
    """What an agent arm is sent as `--append-system-prompt`: arm `a` the test-repair rule alone, arm `b`
    its Lorekeeper rules (`GROUNDED_ARM_SYSTEM_PROMPT`) then the rule, so B minus A stays
    exactly the treatment under either toolchain. `ValueError` for any other arm or toolchain.

    The rules are the files `[harness.arms.<arm>] system_prompt_files` names, in
    that order, one blank line between; `{shape}` in a file is the toolchain's test-id shape."""
    test_repair_rule(toolchain)  # refuses an unknown toolchain in its own words
    if arm not in AGENT_ARMS:
        raise ValueError(
            f"unknown agent arm {arm!r} for the appended system prompt (known: {', '.join(AGENT_ARMS)})"
        )
    shape = TEST_REPAIR_ID_SHAPES[toolchain]
    files = harness_config.value(f"arms.{arm}.system_prompt_files")
    return "\n\n".join(harness_config.prompt_text(f).replace("{shape}", shape) for f in files)


def arm_x_surface() -> dict[str, Any]:
    """Arm X's tool surface and forced settings, from `[harness.arms.x]` under the operator's overlay:
    `implement_code`, `lorekeeper_full_scope`, `extra_tools` (the harness tools added to
    every role, by name: `git_fetch`, `bash`), `authority_edits`, `soft_guardrails` and the
    `system_prompt_preamble` text of the file the table names (empty for no file)."""
    table = harness_config.value("arms.x")
    preamble_file = table.get("system_prompt_preamble_file") or ""
    return {
        "implement_code": bool(table["implement_code"]),
        "lorekeeper_full_scope": bool(table["lorekeeper_full_scope"]),
        "extra_tools": list(table["extra_tools"]),
        "authority_edits": bool(table["authority_edits"]),
        "soft_guardrails": bool(table["soft_guardrails"]),
        "system_prompt_preamble": (
            harness_config.prompt_text(preamble_file) if preamble_file else ""
        ),
    }


def arm_x_preamble() -> str:
    """The rule every arm-X role's prompt starts with (`arm_x_surface()["system_prompt_preamble"]`)."""
    return str(arm_x_surface()["system_prompt_preamble"])


#: The maven rendering of the test-repair rule.
TEST_REPAIR_RULE = test_repair_rule("maven")
#: What arm A is sent as `--append-system-prompt`: the rule alone.
ARM_A_SYSTEM_PROMPT = arm_system_prompt(NO_LOREKEEPER_ARM, "maven")
#: What arm B is sent: its Lorekeeper rules (`GROUNDED_ARM_SYSTEM_PROMPT`), then the rule.
ARM_B_SYSTEM_PROMPT = arm_system_prompt(SINGLE_AGENT_ARM, "maven")

#: The deviation for the blast-radius rule, recorded beside `LOREKEEPER_FIRST_DEVIATION` by every
#: entry point as its own sentence.
BLAST_RADIUS_DEVIATION = (
    "since 19/09/2026 arm B's appended system prompt also carries the blast-radius rule "
    "(`BLAST_RADIUS_RULE`: trace every change to existing code in Lorekeeper, repair every dependent "
    "it would break, state the blast radius in the final message); arm X's roles carry the product's "
    "own mandatory step in their prompts and a required `blast_radius` record in their "
    "`Design`/`TaskPlan` schema; arm A is told nothing; agent-arm figures are not comparable across "
    "that date"
)


#: The deviation for the pathway rule, recorded right after `BLAST_RADIUS_DEVIATION` by every
#: entry point as its own sentence.
PATHWAY_DEVIATION = (
    "since 06/11/2026 arm B's appended system prompt also carries the pathway rule (`PATHWAY_RULE`: "
    "graph answers are a lower bound; before excluding a repository ask how the change reaches it "
    "today - search the estate by the names the change emits, clone and read the candidate; "
    "Lorekeeper to find, code to understand, Lorekeeper to confirm; record every exclusion with its "
    "evidence); arm X's roles carry the same habit in their own prompts; arm A is told nothing; "
    "agent-arm figures are not comparable across that date"
)

#: The deviation for the search-scope rule, recorded right after `PATHWAY_DEVIATION` by every
#: entry point as its own sentence.
SEARCH_SCOPE_DEVIATION = (
    "since 10/11/2026 arm B's appended system prompt also carries the search-scope rule "
    "(`SEARCH_SCOPE_RULE`: every `search_code` call passes `space_ids` naming spaces of the estate "
    "the arm works in - the `list_repositories` ids, verbatim, of the repositories its working "
    "environment lists - and an unscoped search only after a scoped one found nothing, with the "
    "reason); arm X's roles carry the same habit in their own prompts; arm A is told nothing; each "
    "arm's `exploration` records `search_code_calls` / `search_code_scoped` / `search_code_unscoped`; "
    "agent-arm figures are not comparable across that date"
)

#: The deviation for the mono layout's listing, recorded right after `SEARCH_SCOPE_DEVIATION` by
#: every entry point: a mono trial's prompt ends with a working-environment block.
MONO_LISTING_DEVIATION = (
    "since 10/11/2026 (AA-659) on the mono layout the prompt of every arm - A, B and X alike - ends "
    "with a working-environment block that lists the corpus's services by name "
    "(`multirepo.mono_preamble`: names only, the listing the multi-repository preambles end with; "
    "written to `environment-preamble.txt`), and `SEARCH_SCOPE_RULE` keys on that listing on both "
    "layouts - its clause for an environment that lists none is gone; the multi-repository preambles "
    "are unchanged; mono figures of any arm are not comparable across that date"
)

#: The deviation for the agent arms' cost brief, recorded right after `MONO_LISTING_DEVIATION` by
#: every entry point: the prompt of every agent arm ends with the brief.
ARM_COST_BRIEF_DEVIATION = (
    "since 12/11/2026 (AA-796, AA-797, AA-831, AA-841) the prompt of every agent arm - A and B alike, on both layouts "
    "and both backends - ends, after its working-environment block, with a cost brief "
    "(`multirepo.ARM_COST_BRIEF` through `multirepo.arms_text`: read the lines needed, a line range "
    "or a search, rather than print a whole file; issue reads, searches and lookups that do not "
    "depend on each other together in one turn; between whole-tree builds compile and test only "
    "the modules changed and those that use what changed, and build the whole tree at most once, "
    "at the end; let a whole-tree build continue past a module that fails, so that one run reports "
    "every failure); what the agent arms were sent is "
    "`environment-preamble-arms.txt` on every run, and arm X is sent `environment-preamble.txt` "
    "without the brief; agent-arm figures are not comparable across that date"
)


def mono_services(root: Path, pinned_sha: str, service_glob: str) -> list[str]:
    """The names `multirepo.mono_preamble` lists: the top-level directories of the corpus
    at its pin that match `service_glob`, sorted. Read from the pin's tree (`git ls-tree`), so the
    names are the trial's whatever the checkout holds; a pin git cannot read falls back to the
    checkout's own directories, and a root that is not there is no names. Never raises."""
    names: list[str] = []
    try:
        listed = subprocess.run(
            ["git", "ls-tree", "-d", "--name-only", pinned_sha],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if listed.returncode == 0:
            names = listed.stdout.splitlines()
        else:
            names = [p.name for p in root.iterdir() if p.is_dir()]
    except OSError:
        return []
    return sorted(n for n in names if n and fnmatch.fnmatchcase(n, service_glob))


#: The deviation for the test-repair rule, recorded by every entry point as its own sentence.
TEST_REPAIR_DEVIATION = (
    "since 28/09/2026 every agent arm's appended system prompt carries the test-repair rule "
    "(`TEST_REPAIR_RULE`: run the tests before changing anything and log `PREFLIGHT_FAILED_TESTS: <n> — "
    "<ids>`, repair a pre-existing failing test only when it directly covers a changed file and log "
    "`REPAIRED_TEST: ...`, never repair an unrelated one) - arm A the rule alone, arm B behind its two "
    "Lorekeeper rules, so the A/B difference stays Lorekeeper-only - and arm X's Developer and Executer "
    "carry the product's own preflight baseline; every arm's journal row records "
    "`preflight_failed_tests` and `baseline_repairs`; agent-arm figures are not comparable across that "
    "date"
)

#: The deviation for the contained arms, recorded by every entry point: the arms' wall clock, cost
#: and reach all depend on the shell being a container's, the worktree a one-commit clone and Maven
#: offline.
CONTAINED_ARMS_DEVIATION = (
    "since 25/09/2026 the agent arms run inside a throwaway container per trial (`aa-arm:2026-09`: "
    "four mount kinds - the worktree, the trial's `CLAUDE_CONFIG_DIR`, its seeded dependency caches, "
    "its own MCP files read-only - an allow-listed environment, and an independent history-free "
    "clone as the worktree) and arm X's shell tool runs inside a run container its Executer attaches "
    "to; Maven runs offline when `AA_ARM_CACHE_BASELINE` is seeded; the isolation audit covers every "
    "arm and is expected to read zero; agent-arm and arm-X figures are a new generation and are not "
    "poolable across that date"
)


#: The sandbox image arm X builds in when the operator named neither `AA_SANDBOX_IMAGE` nor
#: `AA_SANDBOX_CONTAINER`, per toolchain: the
#: gate's own image each time - `MAVEN_IMAGE` for a Maven corpus, `NODE_IMAGE` for a Node one.
#: `autonomous_agent.toolchain.Toolchain.default_sandbox_image`
#: holds the same literals by value (the product never imports the harness).
DEFAULT_SANDBOX_IMAGES: dict[str, str] = {"maven": MAVEN_IMAGE, "node": NODE_IMAGE}


def _toolchain_word(toolchain: str) -> str:
    """`toolchain` when it names a gate the harness has (`maven` | `node`), else a `ValueError` naming
    the known ones - the word comes from the corpus, never from text (`container_path`'s rule)."""
    if toolchain not in DEFAULT_SANDBOX_IMAGES:
        known = ", ".join(sorted(DEFAULT_SANDBOX_IMAGES))
        raise ValueError(f"unknown toolchain {toolchain!r}; known: {known}")
    return toolchain


def default_sandbox_image(toolchain: str) -> str:
    """The image `arm_x_settings` writes for `toolchain` when the operator named no sandbox - the
    gate's own (`DEFAULT_SANDBOX_IMAGES`). A `ValueError` for a word neither toolchain owns."""
    return DEFAULT_SANDBOX_IMAGES[_toolchain_word(toolchain)]


def npm_cache_deviation(record: BaselineRecord | None) -> str:
    """The Node clause of the contained-arms deviation - the counterpart of
    `arm_cache.cache_baseline_deviation`, as a reading: what the trials' `npm/` was seeded from.
    Installs stay online whatever was seeded (there is no offline npm snapshot), so a seeded cache
    is `seeded`, never `offline`: `npm cache seeded from
    snapshot <short>; npm online` when the snapshot holds files under `npm/`, `npm online: snapshot
    <short> holds no npm/` for one without (an empty directory seeds nothing and reads as none), and
    `npm online: no snapshot was seeded` when none was named."""
    if record is None:
        return "npm online: no snapshot was seeded"
    npm = record.kinds.get("npm")
    if npm is None or npm.files == 0:
        return f"npm online: snapshot {record.short} holds no npm/"
    return f"npm cache seeded from snapshot {record.short}; npm online"


def contained_arms_deviation(record: BaselineRecord | None, toolchain: str = "maven") -> str:
    """`CONTAINED_ARMS_DEVIATION` with its Maven clause replaced by what the run read:
    `Maven ran offline from snapshot <digest[:12]> (<m2 bytes>
    bytes, newest file <date>)` when a snapshot was seeded, `Maven ran online: no snapshot was seeded`
    when none was. The constant is the template; both entry points record
    this rendering, never the template, so a deviation list says what happened rather than restating
    a rule. `arm_cache.cache_baseline_deviation` owns the clause.

    `toolchain` is the run's (`Gate.toolchain`);
    for `node` the clause is `npm_cache_deviation`'s - what the `npm/` was seeded from, installs online
    - so a Node run's deviation list names no Maven."""
    clause = (
        cache_baseline_deviation(record)
        if _toolchain_word(toolchain) == "maven"
        else npm_cache_deviation(record)
    )
    return CONTAINED_ARMS_DEVIATION.replace(MAVEN_CLAUSE_TEMPLATE, clause)


def cache_baseline_line(record: BaselineRecord | None, toolchain: str = "maven") -> str:
    """The one launch line about the snapshot: `cache baseline: snapshot
    <digest[:12]> - m2 <files> files, <bytes> bytes, newest <date>; Maven offline`, or
    `cache baseline: unset - Maven online`. Printed by both entry points before the first trial.

    For a Node corpus (`toolchain="node"`) the line reads the npm kind -
    `cache baseline: unset - npm online`, `cache baseline: snapshot <short> - npm cache seeded from the
    snapshot (<files> files, <bytes> bytes); npm online`, or `… - no npm/ in the snapshot; npm online`
    - and never `offline`, since installs stay online."""
    if _toolchain_word(toolchain) == "node":
        if record is None:
            return "cache baseline: unset - npm online"
        npm = record.kinds.get("npm")
        if npm is None or npm.files == 0:
            return f"cache baseline: snapshot {record.short} - no npm/ in the snapshot; npm online"
        return (
            f"cache baseline: snapshot {record.short} - npm cache seeded from the snapshot "
            f"({npm.files:,} files, {npm.bytes:,} bytes); npm online"
        )
    if record is None:
        return "cache baseline: unset - Maven online"
    m2 = record.kinds.get("m2")
    files = m2.files if m2 is not None else 0
    clause = cache_baseline_deviation(record)
    newest = (
        clause.rsplit("newest file ", 1)[1].rstrip(")") if "newest file " in clause else "unknown"
    )
    return (
        f"cache baseline: snapshot {record.short} - m2 {files:,} files, {record.m2_bytes:,} bytes, "
        f"newest {newest}; Maven {'offline' if record.maven_offline else 'online'}"
    )


def declared_mcp_file(project: Path | None = None) -> Path | None:
    """The file whose MCP servers the arms are handed: `[harness.mcp] mcp_json` under the
    operator's overlay, relative to the project root (`.mcp.json` by default; an absolute path is read
    as given); `None` when the setting is empty - no file is read."""
    name = str(harness_config.value("mcp.mcp_json") or "")
    if not name:
        return None
    root = project or Path(__file__).resolve().parents[2]
    return root / name


def _declared_mcp_servers(project: Path | None = None) -> dict[str, dict[str, Any]]:
    """`.mcp.json`'s `mcpServers`, or `{}` when the file is absent (the Lorekeeper preflight
    reports that absence in its own words; an other-servers read must not pre-empt it)."""
    path = declared_mcp_file(project)
    if path is None or not path.exists():
        return {}
    declared = json.loads(path.read_text(encoding="utf-8")).get("mcpServers") or {}
    return {name: dict(cfg) for name, cfg in declared.items()}


def _declared_other_servers() -> dict[str, mcp_servers.ServerDeclaration]:
    """The project file's declarations of servers other than Lorekeeper: a stdio server with a
    `command` or a hosted server, under a name that is not Lorekeeper-like."""
    return {
        name: decl
        for name, decl in declared_servers().items()
        if not is_lorekeeper_like(name) and (decl.hosted or decl.command)
    }


def _declared_entry(decl: mcp_servers.ServerDeclaration) -> dict[str, Any]:
    """A declaration in `.mcp.json`'s entry form: its own command, or the signing bridge as a
    module of this interpreter for a hosted server."""
    if decl.hosted:
        return {
            "command": sys.executable,
            "args": ["-m", mcp_servers.BRIDGE_MODULE, *mcp_servers.bridge_args(decl)],
            "env": {},
        }
    entry: dict[str, Any] = {"command": decl.command, "args": list(decl.args)}
    if decl.env:
        entry["env"] = dict(decl.env)
    return entry


def servers_of_arm(servers: Mapping[str, Any], arm: str) -> dict[str, Any]:
    """`servers` without those the project file declares for other arms than `arm`. A server the
    project file does not declare - one of `.mcp.json` - goes to every arm."""
    declared = _declared_other_servers()
    return {
        name: config
        for name, config in servers.items()
        if name not in declared or arm in declared[name].arms
    }


def other_mcp_servers(
    project: Path | None = None, arm: str | None = None
) -> dict[str, dict[str, Any]]:
    """Every server other than `lorekeeper`: the set the arms are granted, or `arm`'s own.

    The `.mcp.json` servers that are not Lorekeeper-like, granted to every arm, overlaid by the
    project file's `[mcp_servers.<name>]` declarations of other servers, each granted to the arms
    it lists; a name in both comes from the project file. With `arm`, only the servers that arm is
    granted. The run records what was granted (`mcp_surface`). Ambient servers the operator did
    not list - plugins, user-scope config - are deliberately not here: the agent arms keep
    `--strict-mcp-config`, and an inherited surface would be unrecorded and unavailable to the
    in-process arm X, so `X ÷ B` would stop isolating orchestration.
    """
    servers = {n: c for n, c in _declared_mcp_servers(project).items() if not is_lorekeeper_like(n)}
    for name, decl in _declared_other_servers().items():
        servers[name] = _declared_entry(decl)
    return servers if arm is None else servers_of_arm(servers, arm)


def is_lorekeeper_like(name: str) -> bool:
    """A server name that starts with `lorekeeper`, whatever its case.

    `lorekeeper` itself, and for example `lorekeeper-gw` - a proxy to a Lorekeeper gateway.
    Such a server is Lorekeeper reached another way, so it is
    never an *other* server: granted to arm A it would put Lorekeeper in the no-Lorekeeper control
    and `B ÷ A` would isolate nothing.
    """
    return name.strip().lower().startswith(LOREKEEPER_SERVER_NAME)


def excluded_lorekeeper_like(project: Path | None = None) -> list[str]:
    """The servers of `.mcp.json` and of the project file `other_mcp_servers` leaves out as
    Lorekeeper-like, the canonical `lorekeeper` entry aside - what the log line and `mcp_surface`
    record as `excluded`."""
    names = {*_declared_mcp_servers(project), *declared_servers()}
    return sorted(n for n in names if is_lorekeeper_like(n) and n != LOREKEEPER_SERVER_NAME)


def write_other_mcp_config(
    path: Path, *, project: Path | None = None, arm: str | None = None
) -> Path | None:
    """`mcp-other.json` with every other server - `arm`'s own when it is given - or `None` (and
    no file) when there is none."""
    servers = other_mcp_servers(project)
    if arm is not None:
        servers = servers_of_arm(servers, arm)
    if not servers:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mcpServers": servers}, indent=2), encoding="utf-8")
    return path


def arm_other_config_name(arm: str) -> str:
    """`mcp-other-arm-<arm>.json`: the other servers of an arm that is not granted all of them."""
    return f"mcp-other-arm-{arm}.json"


def write_arm_other_mcp_config(run_dir: Path, arm: str) -> Path | None:
    """The other-servers file `arm` reads, or `None` when it is granted none: the run's
    `mcp-other.json` when the arm is granted every other server, else a file of its own, so no
    arm reads a server declared for another."""
    servers = other_mcp_servers()
    if servers_of_arm(servers, arm) == servers:
        return write_other_mcp_config(run_dir / OTHER_MCP_CONFIG_NAME)
    return write_other_mcp_config(run_dir / arm_other_config_name(arm), arm=arm)


def _arms_of(name: str, arms: Sequence[str]) -> list[str]:
    """The arms among `arms` (every arm when empty) that server `name` is granted to."""
    selected = list(arms) or list(mcp_servers.ARMS)
    return [arm for arm in selected if name in servers_of_arm({name: None}, arm)]


def other_servers_line(servers: Mapping[str, Any], excluded: Sequence[str] = ()) -> str:
    """The stderr line naming the other servers, printed once per run beside the health line;
    a server declared for some arms is followed by them, and the line also names the
    Lorekeeper-like servers left out."""
    if not servers:
        line = (
            "other MCP servers: none (every non-lorekeeper server in .mcp.json would be "
            "granted to every arm)"
        )
    else:
        some = {
            name: _arms_of(name, ())
            for name in servers
            if len(_arms_of(name, ())) < len(mcp_servers.ARMS)
        }
        if some:
            names = ", ".join(
                f"{name} (arms {', '.join(some[name]) or 'none'})" if name in some else name
                for name in sorted(servers)
            )
            grant = "granted to every arm unless its arms are named"
        else:
            names, grant = ", ".join(sorted(servers)), "granted to every arm"
        line = (
            f"other MCP servers: {names} ({grant}; arm A is not granted {LOREKEEPER_SERVER_NAME})"
        )
    if excluded:
        line += f"; excluded as Lorekeeper-like: {', '.join(excluded)}"
    return line


def _failure_messages(exc: BaseException, seen: set[int]) -> list[str]:
    """The messages of everything an exception carries: the members of a group, then its cause or
    the exception it was raised while handling."""
    if id(exc) in seen:
        return []
    seen.add(id(exc))
    carried: list[BaseException] = []
    if isinstance(exc, BaseExceptionGroup):
        carried.extend(exc.exceptions)
    behind = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    if behind is not None:
        carried.append(behind)
    found: list[str] = []
    for inner in carried:
        text = " ".join(str(inner).split())
        if text and not isinstance(inner, BaseExceptionGroup):
            found.append(text)
        found.extend(_failure_messages(inner, seen))
    return found


def failure_text(exc: BaseException) -> str:
    """`<type>: <message>` of a failed handshake, followed by the messages behind it that it does
    not already say - an MCP client reports a server's JSON-RPC error as the cause of a generic
    initialization failure, or inside a group, and that message is what names the fix."""
    text = f"{type(exc).__name__}: {exc}"
    for message in _failure_messages(exc, set()):
        if message not in text:
            text += f"; caused by: {message}"
    return text


def other_mcp_refusal(
    servers: Mapping[str, Mapping[str, Any]],
    *,
    env: Mapping[str, str] | None = None,
    arms: Sequence[str] = (),
) -> str:
    """`""` when every other server opens and lists its tools, else one sentence naming the first
    that does not and the arms it is granted to. Runs for every selection - arm A is granted them
    too - and spends nothing."""
    e = os.environ if env is None else env
    from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS

    for name, cfg in servers.items():
        try:
            (client,) = other_mcp_clients({name: cfg}, e)
            with client:
                advertised = [getattr(t, "tool_name", "") for t in client.list_tools_sync()]
        except Exception as exc:  # noqa: BLE001 - any failure is the same pre-spend fact
            own = _arms_of(name, arms)
            if len(own) == len(list(arms) or mcp_servers.ARMS):
                granted, source = ", ".join(arms) or "every arm", ".mcp.json"
                if name in _declared_other_servers():
                    source = f"[mcp_servers.{name}]"
            else:
                granted = ", ".join(f"arm {arm}" for arm in own) or "no selected arm"
                source = f"[mcp_servers.{name}]"
            return (
                f"other MCP server {name!r} could not answer the pre-spend handshake "
                f"({failure_text(exc)}). It is granted to {granted} through {source}, "
                f"so a run would start every trial with a tool that cannot answer - refused before "
                f"any trial was paid for. Fix the server or remove it from {source}."
            )
        # A server under any name that vends Lorekeeper's own tools is Lorekeeper reached
        # another way: this catches a proxy the name test (`is_lorekeeper_like`) does not.
        lorekeeper_tools = sorted(
            {n.rsplit("__", 1)[-1] for n in advertised if n} & set(LOREKEEPER_READ_TOOLS)
        )
        if lorekeeper_tools:
            return (
                f"other MCP server {name!r} advertises Lorekeeper's own tools "
                f"({', '.join(lorekeeper_tools)}): it is Lorekeeper reached another way, and "
                f"granted to arm A - the no-Lorekeeper control - it would put Lorekeeper in that "
                f"arm unrecorded, so B ÷ A would isolate nothing. Refused before any trial was paid "
                f"for. Name it lorekeeper-<something> so the harness excludes it, or remove it "
                f"from .mcp.json."
            )
    return ""


def mcp_surface(
    arms: Sequence[str],
    other_names: Sequence[str],
    excluded: Sequence[str] = (),
    *,
    other_by_arm: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Per arm, the MCP servers granted and not granted - the run-meta record of the surface.

    `other_by_arm`: each arm's own other servers; an arm it does not name holds `other_names`.

    The key is `not_granted`, not `denied`: a server an arm was never given is not a
    refused call, and the word *denied* is reserved for one (`Metrics.denied_tool_calls`).
    `abx_sections._surface_sentences` reads a record under either key.
    """
    out: dict[str, dict[str, list[str]]] = {}
    for arm in arms:
        others = list((other_by_arm or {}).get(arm, other_names))
        if arm == NO_LOREKEEPER_ARM:
            out[arm] = {"granted": list(others), "not_granted": [LOREKEEPER_SERVER_NAME]}
        else:
            out[arm] = {"granted": [LOREKEEPER_SERVER_NAME, *others], "not_granted": []}
        # The Lorekeeper-like servers `other_mcp_servers` left out, recorded only when there
        # were any.
        if excluded:
            out[arm]["excluded"] = list(excluded)
    return out


def _entry_transport(config: Mapping[str, Any]) -> str:
    """`http` for a `.mcp.json` entry with a `url` or of type `http`, else `stdio`."""
    hosted = bool(config.get("url")) or config.get("type") == mcp_servers.HTTP
    return mcp_servers.HTTP if hosted else mcp_servers.STDIO


def mcp_server_types(
    servers: Mapping[str, Mapping[str, Any]],
    env: Mapping[str, str] | None = None,
    backend: str | None = None,
) -> dict[str, dict[str, str]]:
    """Per server, its `transport` (`stdio` / `http`) and `target` (`gateway` / `runtime` / `""`)
    - the run-meta record of what kind of server each arm read: Lorekeeper first, then `servers`,
    the other servers granted (`other_mcp_servers`).

    Lorekeeper and a server the project file declares take both from the declaration as the run's
    backend resolves it (`declared_servers`); the target of a stdio server is `""`. A `.mcp.json`
    server is `http` when its entry has a `url` or is of type `http`, with no target.
    """
    declared = declared_servers(env, backend)
    out: dict[str, dict[str, str]] = {}
    for name in (LOREKEEPER_SERVER_NAME, *servers):
        decl = declared.get(name)
        if decl is not None and (name == LOREKEEPER_SERVER_NAME or decl.hosted or decl.command):
            target = mcp_servers.target_of(decl) if decl.hosted else ""
            out[name] = {"transport": decl.transport, "target": target}
        else:
            out[name] = {"transport": _entry_transport(servers.get(name) or {}), "target": ""}
    return out


def granted_line(task_id: str, arm: str, trial: int, other_names: Sequence[str]) -> str:
    """The stderr line at trial start naming the MCP servers this arm holds."""
    granted = ([] if arm == NO_LOREKEEPER_ARM else [LOREKEEPER_SERVER_NAME]) + list(other_names)
    not_granted = [LOREKEEPER_SERVER_NAME] if arm == NO_LOREKEEPER_ARM else []
    return (
        f"[{task_id}] arm {arm} trial {trial}: mcp servers granted: "
        f"{', '.join(granted) or 'none'}; not granted: {', '.join(not_granted) or 'none'}"
    )


def _usage_of_stream(stream: Path, arm: str, other_names: Sequence[str]) -> ToolUsage:
    lines = stream.read_text(encoding="utf-8").splitlines() if stream.exists() else []
    return usage_from_stream(
        lines, other_servers=other_names, lorekeeper_denied=(arm == NO_LOREKEEPER_ARM)
    )


def _usage_of_trace(aa_run: Path, other_names: Sequence[str]) -> ToolUsage:
    from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS

    path = aa_run / "trace.jsonl"
    events = (
        [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if path.exists()
        else []
    )
    return usage_from_trace(
        events, lorekeeper_tools=LOREKEEPER_READ_TOOLS, other_servers=other_names
    )


def _record_tool_usage(t: Trial, run_dir: Path, task_id: str, usage: ToolUsage) -> None:
    """`tools-<arm>-<n>.json` beside the transcript, the journal field, one stderr line.

    A derivation or write fault is a warning and an empty record, never a lost trial: this runs
    after the arm has been paid for, on the same rule `token_log_line` follows.
    """
    try:
        path = run_dir / TOOLS_RECORD.format(arm=t.arm, trial=t.trial)
        payload = usage.as_dict()
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        t.tool_usage = payload
        t.artifacts["tools"] = path.name
    except Exception as exc:  # noqa: BLE001 - see the docstring
        print(
            f"> warning: tool usage for arm {t.arm} trial {t.trial} not recorded ({exc!r})",
            file=sys.stderr,
        )
        return
    print(tool_log_line(task_id, t.arm, t.trial, usage), file=sys.stderr)


def _record_outside_reach(
    t: Trial,
    stream: Path,
    worktree: Path,
    *,
    scan: Callable[..., tuple[Reach, ...]] = outside_reach,
    contained_shell: bool = False,
    contained: bool = False,
) -> None:
    """The isolation scan of one arm's transcript: the count on the trial, and the mark.

    `contained`: the agent-arm trial ran inside its per-trial arm container -
    the whole CLI does, `run_agent_arm` launching the container or raising before anything is paid
    for - so every path it named is the container's; passed to `scan` as `contained=True` only when
    set, in the `contained_shell` shape below.

    `contained_shell`: the arm-X trial ran with a run container, so its `bash`
    attempts executed inside it; passed to `scan` as `contained_shell=True` only when set, so a scan
    with the two-argument signature is called without it.

    A trial that reached another context
    is an `error` and not an `ok`, because a contaminated control is not a control - and a trial that
    already failed or timed out keeps its status and gains the fact in its reason. The benign
    `own_session` channel does not mark anything; `arm_isolation.reach_summary` names every channel,
    including that one, in the reason and in the log line, so the row says *what* was reached.

    A scan or write fault is a warning and `None` - *not recorded* - never a lost trial: this runs
    after the arm has been paid for, on the same rule `_record_tool_usage` follows.

    For the pipeline arm `stream` is the trial's `aa-runs/<id>/trace.jsonl` and
    `scan` is `arm_isolation.outside_reach_trace`; the rule, the line and the fault handling are the
    same. The scan reads a host-side attempt the pipeline's path jail refused as
    the benign `jail_refused` channel (`arm_isolation.JAIL_REFUSAL_MARK` in the paired `ok: false`
    result), and the summary names it beside `contained_shell`.

    The same transcript is
    also counted for the benchmark registry's names (`arm_isolation.registry_mentions`) and the count
    journalled as `Trial.registry_named`; a non-zero count marks an `ok` trial `error` with
    `REGISTRY_NAMED_NOTE` and appends the sentence to any other status's reason. `None` stays `None` on
    the same two paths as `outside_reach` (no transcript, a scan fault).
    """
    if not stream.is_file():
        # Nothing was read, so nothing is claimed: `None` stays, and the report says *not recorded*.
        print(
            f"> warning: outside reach for arm {t.arm} trial {t.trial} not recorded "
            f"(no transcript at {stream})",
            file=sys.stderr,
        )
        return
    try:
        flags: dict[str, bool] = {}
        if contained_shell:
            flags["contained_shell"] = True
        if contained:
            flags["contained"] = True
        reaches = scan(stream, worktree, **flags)
        count = contaminating_calls(reaches)
        summary = reach_summary(reaches)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        print(
            f"> warning: outside reach for arm {t.arm} trial {t.trial} not recorded ({exc!r})",
            file=sys.stderr,
        )
        return
    t.outside_reach = count
    print(f"> arm {t.arm} trial {t.trial}: outside the worktree: {summary}", file=sys.stderr)
    notes: list[str] = []
    if count:
        notes.append(f"arm reached outside its worktree: {summary}")
    # The same transcript,
    # read once more for the benchmark registry's names (`arm_isolation.REGISTRY_NEEDLES`); the count
    # rides beside `outside_reach` and a non-zero one marks the trial the same way. `registry_mentions`
    # never raises, so this runs for every scanned transcript.
    named = registry_mentions(stream)
    t.registry_named = named
    if named:
        print(f"> arm {t.arm} trial {t.trial}: {registry_named_note(named)}", file=sys.stderr)
        notes.append(registry_named_note(named))
    for note in notes:
        if t.status == "ok":
            t.status, t.reason = "error", note
        else:
            t.reason = f"{t.reason}; {note}" if t.reason else note


#: `Trial.pricing_basis` on arm X - the two instruments, in `accounting`'s own
#: vocabulary rather than a second one of this module's: one name per fact.
PRICING_BASIS_GRAPH = TOKEN_SOURCE_GRAPH
PRICING_BASIS_HARVEST = TOKEN_SOURCE_ROLE_HARVEST
#: An agent arm's partial stream: the row carries `bedrock_cost_estimate_usd`, no
#: `bedrock_cost_usd`. The same word as the row's `usage.token_source`.
PRICING_BASIS_ESTIMATE = TOKEN_SOURCE_STREAM_ACCUMULATION


def harvest_outranks_graph(t: Trial) -> bool:
    """Does this row's ledger harvest bill more than its `GraphResult` did?

    True when the row's `usage_audit` ran (`audited`) and measured something, both records exist, the
    harvest's billed tokens are **more than** the graph's, and the graph usage names at most one model.
    A tie stays on the graph, which is authoritative wherever it exists: an agreeing row reads
    `graph_result`.
    The graph holds only the role Agents while the harvest also holds every
    researcher Agent `dispatch_research` started, so on a run whose roles dispatched research the
    harvest is the larger and the more complete record. A mixed-model row stays on the graph: its split
    between models cannot be carried onto the harvest's numbers (`accounting.usage_with_counters`).
    Never raises - a malformed audit is `False`, and the row is priced over the graph.
    """
    try:
        audit = t.usage_audit or {}
        if not (audit.get("audited") and audit.get("measured")):
            return False
        billed = audit.get("billed_tokens") or {}
        graph, harvest = billed.get("graph"), billed.get("harvest")
        if graph is None or harvest is None or not isinstance(audit.get("harvest"), Mapping):
            return False
        if t.metrics.usage.token_source != TOKEN_SOURCE_GRAPH:
            return False
        if len({m.model_id for m in t.metrics.usage.models}) > 1:
            return False
        return int(harvest) > int(graph)
    except Exception:  # noqa: BLE001 - a malformed audit is "not outranked", never a crash
        return False


def _harvest_usage(t: Trial) -> Usage | None:
    """The row's graph usage carrying the harvest's four counters, or `None` when the harvest does not
    outrank the graph or cannot be read. Never raises."""
    if not harvest_outranks_graph(t):
        return None
    try:
        return usage_with_counters(
            t.metrics.usage, t.usage_audit["harvest"], token_source=TOKEN_SOURCE_ROLE_HARVEST
        )
    except Exception:  # noqa: BLE001 - see harvest_outranks_graph
        return None


def pricing_usage(t: Trial) -> tuple[Usage, str]:
    """`(usage, basis)`: the token record this row is priced over, and its name.

    **The one reader of the decision `record_bedrock_cost` took**, so the journal's `bedrock_cost_usd`,
    the ceiling's `arm_x_spend`, `summarise`'s totals and both reports count one row on one record. A
    row priced over the harvest (`pricing_basis` `role_harvest` beside a `GraphResult`) is re-derived
    from its own audit - the journal keeps the graph's counters on `metrics.usage` and the harvest's in
    `usage_audit`, never a third copy; every other row - the crash-path floor, an agent arm, a row
    without the field - is its own `metrics.usage`, named by its `token_source`. Never raises.
    """
    usage = t.metrics.usage
    if t.pricing_basis == PRICING_BASIS_HARVEST and usage.token_source != TOKEN_SOURCE_ROLE_HARVEST:
        harvested = _harvest_usage(t)
        if harvested is not None:
            return harvested, PRICING_BASIS_HARVEST
    return usage, usage.token_source


def _bedrock_priced(
    usage: Usage, model: str | None, *, at_named_model: bool = False
) -> tuple[float | None, str]:
    """`(usd, source)` for one usage on the list the harness holds.

    With `at_named_model`, a usage that names no models is priced at the named
    model's card (`accounting.aggregate_cost_usd`; the row's `models_configured[0]`, else `model` - the
    run's configured id) with `rate_source_for` that model as its source, and at the Opus-5 aggregate
    only when no model is named at all. `record_bedrock_cost`'s estimate branch is the one caller: a
    `stream_accumulation` record names no model of its own, and every other model-less row keeps the
    Opus-5 aggregate and the static table's name.
    """
    named = usage.models_configured[0] if usage.models_configured and not usage.models else model
    fallback = rate_source_for(named) if named else STATIC_TABLE_SOURCE
    try:
        if usage.billed_tokens <= 0:
            return None, fallback
        if usage.models:
            usd = per_model_cost_usd(usage)
            return usd, "; ".join(dict.fromkeys(rate_source_for(m.model_id) for m in usage.models))
        if at_named_model and named:
            return aggregate_cost_usd(usage, named), rate_source_for(named)
        return modelled_cost_usd(usage), STATIC_TABLE_SOURCE
    except Exception:  # noqa: BLE001 - ValueError and UnknownModelRate are the two expected ones
        return None, fallback


def record_bedrock_cost(t: Trial, *, model: str | None = None) -> None:
    """The Bedrock-priced cost of one finished trial and the list that priced it, on the row. Called
    beside every `_record_outside_reach` call - arms A, B and X alike - after the arm has been paid for.

    Per-model (`per_model_cost_usd`) when the row names its models - arm B's `modelUsage`, arm X's
    configured model as `attribute_to_configured_model` assigned it - so the card the harness
    installed for the run (`accounting.install_rate_cards`, from the Price List API when it answered)
    is what prices it; the Opus-5 aggregate (`modelled_cost_usd`) otherwise, which is the static
    table's arithmetic and is labelled so. **`None`, never 0.0**, when nothing was billed or a pricer
    raised (`UnknownModelRate`: a model with no card anywhere is not priced as another one).
    `pricing_source` is `rate_source_for` over the row's models (distinct sources joined), else over
    `model` - the run's configured id - and the static table's name when the aggregate did the
    arithmetic. Never raises: no accounting may cost the run.

    An arm-X row whose harvest outranks
    its graph (`harvest_outranks_graph`) is priced over the harvest - the researcher Agents are in the
    ledger and never in the `GraphResult` - with `pricing_basis` `role_harvest` and the graph-priced
    figure kept as `bedrock_cost_usd_graph`; a harvest the pricer refuses leaves the graph figure and
    basis. Every other row is priced over its own usage, `pricing_basis` naming that
    usage's `token_source` - `graph_result` on arm X, `role_harvest` on the crash-path floor (which has
    no graph figure). Both calls run after `run_arm_x` set `usage_audit`, so the audit is on the row.

    A row whose token record is a
    `stream_accumulation` - a timed-out or crashed agent arm's salvaged partial stream, which
    over-counts - **never journals `bedrock_cost_usd`**. Its figure, priced at
    the named model's card (`_bedrock_priced` with `at_named_model`; the Opus-5 aggregate only when no
    model is named), lands in `bedrock_cost_estimate_usd`, `pricing_basis` reads `stream_accumulation`
    (`PRICING_BASIS_ESTIMATE`) and `pricing_source` names the card.
    """
    usage = t.metrics.usage
    if usage.token_source == TOKEN_SOURCE_STREAM_ACCUMULATION:
        estimate, source = _bedrock_priced(usage, model, at_named_model=True)
        t.bedrock_cost_usd, t.bedrock_cost_usd_graph = None, None
        t.bedrock_cost_estimate_usd, t.pricing_source = estimate, source
        t.pricing_basis = PRICING_BASIS_ESTIMATE
        return
    usd, source = _bedrock_priced(usage, model)
    t.bedrock_cost_usd_graph = usd if usage.token_source == TOKEN_SOURCE_GRAPH else None
    harvested = _harvest_usage(t)
    if harvested is not None:
        harvest_usd, harvest_source = _bedrock_priced(harvested, model)
        if harvest_usd is not None:
            t.bedrock_cost_usd, t.pricing_source = harvest_usd, harvest_source
            t.pricing_basis = PRICING_BASIS_HARVEST
            return
    t.bedrock_cost_usd, t.pricing_source = usd, source
    t.pricing_basis = usage.token_source


#: The two names a run's meta goes by on disk (`run_record`): the record every
#: writer writes, and the legacy name a recorded run may hold.
#: `cache_baseline_digest_of` reads the first it finds, in this order.
RUN_META_NAMES = run_record.RUN_RECORD_NAMES


def cache_baseline_digest_of(run_dir: Path) -> str:
    """The digest of the snapshot this run's arms were seeded from, read from the run's own meta:
    `arm_cache_baseline` -> `digest`, under either meta name. `""` when the run
    seeded none (`unset`), has no meta, or its meta is unreadable - "the run does not say". Never raises.
    """
    for name in RUN_META_NAMES:
        path = run_dir / name
        if not path.is_file():
            continue
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - an unreadable meta is "not recorded", never a crash
            return ""
        return digest_of_meta(loaded) if isinstance(loaded, dict) else ""
    return ""


def record_cache_baseline(t: Trial, run_dir: Path) -> None:
    """Write the run's snapshot digest onto one finished trial's row.
    Called beside every `record_bedrock_cost` call - arms A, B and X alike -
    so every row of a run carries the same digest, read from the run's meta rather than recomputed:
    the snapshot is described once per run, before the first copy, and a row never invents one.
    Never raises: no accounting may cost the run."""
    try:
        t.cache_baseline_digest = cache_baseline_digest_of(run_dir)
    except Exception:  # noqa: BLE001 - a bookkeeping read must not cost the run its row
        t.cache_baseline_digest = ""


#: The model the agent arms run on when `--model` is omitted: a Bedrock *inference-profile* id,
#: defined in `autonomous_agent/arm_provider.py` and imported here under the same name. The shell's
#: `ANTHROPIC_DEFAULT_OPUS_MODEL` is *recorded* by the provider provenance code and not *used* to
#: choose a model. Arm X follows this constant only when `--model` is typed (`export_role_models`
#: puts it in `AA_MODEL_<ROLE>` for every role); otherwise it runs `config.ROLE_MODEL_DEFAULTS`.
#: Defined before `ARM_SETTINGS`, which needs it at import time.
DEFAULT_MODEL_ID = _DEFAULT_MODEL_ID


#: The provider routing the agent arms carry, with its fallback values. Read from the process
#: environment where set (a Claude Code session exports them, a bare shell may not), so an
#: operator who moves region or model moves both arms with it rather than half of one. It is the
#: product's object (see `DEFAULT_MODEL_ID` above).
ARM_PROVIDER_ENV: Mapping[str, str] = _ARM_PROVIDER_ENV


def arm_settings_document(env: Mapping[str, str] | None = None) -> str:
    """The inline `--settings` document both agent arms carry. Pure, and never raises.

    A function so the fallback can be read in a test without a shell: `arm_settings_document({})`
    is the recorded defaults, `arm_settings_document({"AWS_REGION": "eu-west-1"})` is an operator
    who moved. `ARM_SETTINGS` is this over the process environment, computed once at import.
    """
    source = os.environ if env is None else env
    arms = harness_config.value("arms")  # `[harness.arms]`, shared by arms A and B
    return json.dumps(
        {
            # The operator's hooks would inject their own text into an arm's session and journal
            # the session into the corpus checkout, so no hook runs in an arm.
            "disableAllHooks": bool(arms["disable_all_hooks"]),
            # What `--bare` takes away and nothing else would put back.
            # The region is a must-have (the variable, else the operator's `aws_region`); this
            # document never raises, so an unset one reads empty here and is refused by
            # `provider_region_refusal` before any arm is launched.
            "env": {
                key: (
                    provider_region_or_empty(source)
                    if key == "AWS_REGION"
                    else source.get(key) or default
                )
                for key, default in ARM_PROVIDER_ENV.items()
            },
            # The harness's constant rather than the shell's: `resolve_model` already refuses a
            # CLI alias for every arm, and `--model` on the command line wins over this. It is
            # here so an arm is routed even if that flag is ever dropped.
            "model": DEFAULT_MODEL_ID,
            # The same mode the argv asks for (`--permission-mode acceptEdits`), so the document
            # alone cannot leave an arm stricter than the flag beside it. The operator's own
            # `defaultMode` is not read under `--bare`.
            "permissions": {"defaultMode": str(arms["permission_mode"])},
        }
    )


#: The cache mounts the sandbox may read, in `arm_cache`'s order.
CACHE_ALLOW_READ: tuple[str, ...] = tuple(
    path
    for path in harness_config.default("arms.sandbox.allow_read")
    if path != CONTAINER_WORKSPACE
)


def contained_arm_settings(
    env: Mapping[str, str] | None = None,
    *,
    inner_sandbox: bool = True,
    read_boundary: str | None = None,
) -> str:
    """`arm_settings_document(env)` wrapped in `arm_container.sandboxed_settings_document`.

    Pure. The egress allow-list follows the base document's own `AWS_REGION` - the process
    environment where set, the recorded default otherwise - so an operator who moves region moves
    the sandbox's Bedrock and STS hosts with the routing rather than half of it.

    `read_boundary` is `container` (no CLI read block, no `Read(//)`/`Read(~/)` rule - the per-trial
    container is the boundary) or `cli` (the CLI's own read block and deny rules); `None` reads
    `AA_ARM_READ_BOUNDARY` off `env` - the process environment when `env` is `None`, the same source the
    base document reads - with `container` the default. The low-level builder's own default is `cli`.
    """
    base = arm_settings_document(env)
    region = json.loads(base)["env"]["AWS_REGION"]
    boundary = (
        read_boundary
        if read_boundary is not None
        else read_boundary_setting(env if env is not None else os.environ)
    )
    return sandboxed_settings_document(
        base,
        allowed_domains=bedrock_domains(region),
        allow_read=CACHE_ALLOW_READ,
        inner_sandbox=inner_sandbox,
        read_boundary=boundary,
    )


def trial_read_boundary(*, inner_sandbox: bool) -> str:
    """The read boundary a trial launched under: read off the very document
    `run_agent_arm` hands the CLI for that `inner_sandbox` reading, so `Trial.read_boundary` records the
    policy the arm ran with and not a second look at the environment."""
    return read_boundary_of(
        ARM_SETTINGS if inner_sandbox else contained_arm_settings(inner_sandbox=False)
    )


def trial_context_bound() -> int | None:
    """The context bound a trial launched under: `AA_ARM_CONTEXT_BOUND` read off the
    process environment, the source `run_agent_arm` reads when its caller hands no `env` - which is how
    both trial loops call it - so `Trial.context_bound` is the figure the argv carried."""
    return context_bound_setting(os.environ)


ARM_SETTINGS = contained_arm_settings()


# --- the contained arms -------------------------------------------------------

#: The `LOREKEEPER_*` variables arm B's in-image server needs to reach the store, and nothing
#: else: never every `LOREKEEPER_*` of the harness shell, never
#: `LOREKEEPER_PYTHON` (the image's `python3` runs the server) nor `LOREKEEPER_AWS_PROFILE` (the
#: container has no `~/.aws`; it authenticates with the trial's credential variables). The local
#: store directory is the alternative to the S3 bucket, so it rides only when no bucket is named -
#: and `arm_mcp.lorekeeper_server_document` still refuses it when it names a host path.
#: The product's definition (`credentials.STORE_KEYS`): one tuple, so the
#: dispatcher's role containers and arm B's container receive the same store keys and cannot drift.
LOREKEEPER_S3_STORE_KEYS: tuple[str, ...] = STORE_KEYS
LOREKEEPER_LOCAL_STORE_KEY = STORE_LOCAL_KEY


class ContainerRuntimeUnavailable(RuntimeError):
    """No container runtime, so no contained arm: never a launch on the host shell."""


class LorekeeperStoreUnconfigured(RuntimeError):
    """A grounded arm was asked for and the harness environment names no knowledge store."""


#: The store keys, selected explicitly from `env`; empty values count as unset - the product's
#: `credentials.store_environment` under the harness's name, so what arm B's in-image server
#: receives and what a contained role's receives is one function.
lorekeeper_store_env = store_environment


def lorekeeper_store_refusal(env: Mapping[str, str], arms: Sequence[str]) -> str:
    """`""` unless a grounded agent arm is selected and `env` names no store for its server.

    The in-image server sees only what `lorekeeper_store_env` selects - the host's `lorekeeper.toml`
    and `.env` are not in the container - so a shell that carries no `LOREKEEPER_S3_KB_BUCKET` (or
    `LOREKEEPER_LOCAL_KB_DIR`) would pay an arm-B trial whose grounding answers every call with
    "no knowledge store is configured". Refused before the trial, in the variables' own names.
    """
    if SINGLE_AGENT_ARM not in arms:
        return ""
    store = lorekeeper_store_env(env)
    if store.get("LOREKEEPER_S3_KB_BUCKET") or store.get(LOREKEEPER_LOCAL_STORE_KEY):
        return ""
    return (
        f"arm {SINGLE_AGENT_ARM}'s Lorekeeper server runs inside the trial's container and reads "
        f"its store from the container's environment only, and the harness environment names "
        f"none: export LOREKEEPER_S3_KB_BUCKET (with LOREKEEPER_AWS_REGION, and "
        f"LOREKEEPER_S3_VECTOR_BUCKET for embeddings) or {LOREKEEPER_LOCAL_STORE_KEY} under "
        f"/workspace or /home/agent. The host server's lorekeeper.toml and .env are not mounted."
    )


def trial_slug(worktree: Path) -> str:
    """`<arm>-<trial>` from a `wt-<arm>-<trial>` worktree - the same derivation `arm_config_dir`
    makes, and for the same reason: the launcher is blind to the arm letter and reads the trial's
    identity off the directory the dispatcher named."""
    return worktree.name.removeprefix("wt-")


def _arm_and_trial(slug: str) -> tuple[str, int]:
    """`("b", 1)` from `b-1`; a name with no trailing number is the whole slug and trial 1."""
    arm, dash, number = slug.rpartition("-")
    if dash and number.isdigit():
        return arm, int(number)
    return slug, 1


def arm_cache_dir(worktree: Path) -> Path:
    """The trial's dependency caches, `cache-<arm>-<trial>` beside its worktree."""
    return worktree.parent / f"cache-{trial_slug(worktree)}"


def placeholder_trial_cache(worktree: Path) -> TrialCache:
    """The
    `TrialCache` shape of `arm_cache_dir(worktree)` **without creating it** - the placeholder path the
    arm's `MAVEN_ARGS`/`NPM_CONFIG_CACHE`/`GOMODCACHE` are built against under a local-first launch,
    which the arm server substitutes with its own `<work root>/<launch id>/cache` (`arm_server.
    _substitute_cache`). `seeded` is false: nothing was copied anywhere."""
    root = arm_cache_dir(worktree)
    return TrialCache(m2=root / "m2", npm=root / "npm", go=root / "go", seeded=False)


def local_first_launch_cache(
    worktree: Path,
    *,
    m2_overrides: Mapping[str, str] | None = None,
    snapshot_lookup: Callable[[], Path | None] | None = None,
) -> dict[str, Any]:
    """The `cache` a local-first agent-arm launch names - the EFS placeholder of the trial
    cache and the snapshot to chain (`arm_cache_snapshot`). With
    non-empty `m2_overrides` (`multirepo_m2_overrides`) the key `m2_overrides` rides too, so
    the arm server writes them into its local cache - docker seeds them through `seed_trial_cache`, and
    on AgentCore no host-side cache exists to hold them. Empty or `None` → the two keys only.
    """
    cache: dict[str, Any] = {
        "placeholder": str(arm_cache_dir(worktree)),
        "snapshot": arm_cache_snapshot(snapshot_lookup),
    }
    if m2_overrides:
        cache["m2_overrides"] = dict(m2_overrides)
    return cache


def arm_cache_snapshot(lookup: Callable[[], Path | None] | None = None) -> str | None:
    """The Maven snapshot a local-first arm chains onto (`efs.current_snapshot(EFS_ROOT)`,
    `/mnt/aa/m2/current` resolved) as a string, or `None` when there is none - and `None` too when the
    lookup raises: the operator box has no `/mnt/aa`, and a missing snapshot is the arm server's
    `how: empty`, never a failed trial. `lookup` is the seam a test injects."""
    try:
        if lookup is None:
            from extensions.agentcore import efs

            found = efs.current_snapshot(efs.EFS_ROOT)
        else:
            found = lookup()
    except Exception:  # noqa: BLE001 - see the docstring: no snapshot is a fact, not a failure
        return None
    return str(found) if found else None


_DOCKER_NAME_ILLEGAL = re.compile(r"[^A-Za-z0-9_.-]")


def container_name(run_id: str, slug: str) -> str:
    """`aa-<arm>-<trial>-<8 hex of the run id>`: docker-legal, and names the run and the trial.

    The run id is hashed rather than spelled because a docker name is `[a-zA-Z0-9][a-zA-Z0-9_.-]*`
    and a run id may carry anything; eight hex characters keep two runs' containers apart without a
    name a `docker ps` column cannot show.
    """
    digest = hashlib.sha1(run_id.encode("utf-8")).hexdigest()[:8]
    return f"aa-{_DOCKER_NAME_ILLEGAL.sub('-', slug)}-{digest}"


def _other_servers_of(other_mcp_config: Path | None) -> dict[str, dict[str, Any]]:
    """The `mcpServers` of the other-servers file the dispatcher wrote, or `{}` when there is none."""
    if other_mcp_config is None or not other_mcp_config.is_file():
        return {}
    servers = json.loads(other_mcp_config.read_text(encoding="utf-8")).get("mcpServers") or {}
    return {name: dict(cfg) for name, cfg in servers.items()}


def remove_operator_memory(worktree: Path) -> bool:
    """Delete `<worktree>/.remember` when present; True when something was removed.

    A linked worktree normally has none - the `remember` plugin keys a worktree's store to its
    main checkout - so this is a guard for the trial's own throwaway tree; what keeps the plugin
    out of an arm is `ARM_SETTINGS`. Never raises: a guard must not lose a trial.
    """
    store = worktree / ".remember"
    if not store.is_dir():
        return False
    shutil.rmtree(store, ignore_errors=True)
    return not store.exists()


def auto_memory_dir(main_checkout: Path) -> Path:
    """The Claude Code auto-memory directory a session in `main_checkout` would be handed.

    `<config root>/projects/<slug>/memory`, where the slug is the absolute path with every
    non-alphanumeric character replaced by `-` and the config root is `CLAUDE_CONFIG_DIR` when the
    operator set one, else `~/.claude`. Example: `/home/ec2-user/.cache/lorekeeper-corpora/train-ticket` ->
    `-home-ec2-user--cache-lorekeeper-corpora-train-ticket`, the doubled dash being the `/` and the
    `.` of `.cache`. **The path is derived, not looked up** - it is named in a notice, never read
    and never written, and `run_agent_arm` points the arm's own root somewhere else entirely.
    """
    root = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    slug = re.sub(r"[^A-Za-z0-9]", "-", str(main_checkout))
    return root / "projects" / slug / "memory"


def operator_memory_notice(worktree: Path) -> str:
    """The sentence naming the operator's own stores for a linked worktree, or `""`.

    Two stores, both **reported, never deleted** - they are the operator's data:

    * `<main checkout>/.remember/`, the `remember` plugin's store. Named only when it exists.
    * the **auto-memory** directory for that same main checkout, always named. Auto-memory is
      not a hook, so disabling hooks does not withhold it: `--bare` and a per-trial
      `CLAUDE_CONFIG_DIR` do, and this line says, per trial, which directory was withheld.

    Both are resolved from the main checkout, the way the plugin itself resolves it: from the
    worktree's `.git` *file* (`gitdir: <main>/.git/worktrees/<name>`), with no subprocess. An
    ordinary checkout (`.git` is a directory - its own store, `remove_operator_memory`'s case), a
    non-repository or an unreadable pointer all say nothing, because there is no main checkout to
    key a slug off. Never raises.
    """
    try:
        pointer = worktree / ".git"
        if not pointer.is_file():
            return ""
        text = pointer.read_text(encoding="utf-8").strip()
        if not text.startswith("gitdir:"):
            return ""
        gitdir = Path(text[len("gitdir:") :].strip())
        if not gitdir.is_absolute():
            gitdir = (worktree / gitdir).resolve()
        # <main>/.git/worktrees/<name> -> <main>
        if gitdir.parent.name != "worktrees" or gitdir.parent.parent.name != ".git":
            return ""
        main = gitdir.parent.parent.parent
        store = main / ".remember"
        auto = auto_memory_dir(main)
        parts = []
        if store.is_dir():
            parts.append(f"operator memory at {store}: present, unreachable (hooks disabled)")
        state = "present" if auto.is_dir() else "absent"
        parts.append(f"auto-memory at {auto}: {state}, not handed over (--bare, own config dir)")
        return "; ".join(parts)
    except Exception:  # noqa: BLE001 - see the docstring
        return ""


def agent_arm_argv(
    *,
    prompt: str,
    worktree: Path,
    mcp_config: Path | None,
    model: str | None,
    extra_dirs: tuple[Path, ...] = (),
    other_mcp_config: Path | None = None,
    system_prompt: str | None = None,
    settings_document: str | None = None,
    context_bound: int | None = None,
) -> list[str]:
    """The CLI arguments for one arm-B **or arm-A** trial.

    `context_bound` is the session's context bound in tokens: the CLI's own
    `--autocompact <tokens>` (its `--help`: "Auto-compact window size (auto, or 100k-1M tokens)"),
    appended last. `None` adds nothing. `run_agent_arm`
    passes `AA_ARM_CONTEXT_BOUND`'s reading, the same for both arms.

    `settings_document` is the inline `--settings` JSON; `None` is
    `ARM_SETTINGS`, the document with Claude's inner sandbox on. `run_agent_arm` passes the
    `inner_sandbox=False` shape when the canary measured bubblewrap unavailable.

    **`mcp_config=None` is arm A**: the same agent with no Lorekeeper MCP server configured. The
    arms differ in Lorekeeper-only respects and in nothing else:

    * **`--strict-mcp-config` stays for arm A.** Strict with no config is not the same as no
      strictness: without it arm A would inherit whatever MCP servers the operator's own config
      defines, and the arm that is supposed to have *no* grounding would silently acquire some.
    * **`mcp__lorekeeper` stays in `--allowedTools` for arm A**, where it is a **dead grant** -
      there is no server for it to reach, and arm A's `--disallowedTools` names `mcp__lorekeeper`,
      which wins over the grant.
    * `other_mcp_config` (every non-`lorekeeper` server in `.mcp.json`, written by
      `write_other_mcp_config`) is passed to **both** agent arms - alone for arm A, beside the
      Lorekeeper file for arm B, one `--mcp-config` flag with several paths. The surface is
      exactly what run-meta's `mcp_surface` records.

    Nothing of the operator's install reaches an arm: `--bare` withholds the settings sources,
    auto-memory, ancestor `CLAUDE.md` files and plugins, and the `--settings` document supplies the
    provider routing, the model and the permission mode explicitly. Slash commands are disabled and
    the configured `--disallowedTools` are refused at the tool boundary. `Bash` is granted whole,
    so an arm can build and test its own change; file edits are admitted by `--permission-mode
    acceptEdits`. There is no dollar ceiling: the caller's timeout is the only per-trial guard.
    """
    # The tool lists, the permission mode and the CLI switches are `[harness.arms]`; the arm is
    # A when it is handed no Lorekeeper config, B otherwise.
    arms = harness_config.value("arms")
    arm = NO_LOREKEEPER_ARM if mcp_config is None else SINGLE_AGENT_ARM
    disallowed = [str(tool) for tool in arms[arm]["disallowed_tools"]]
    configs = [str(p) for p in (mcp_config, other_mcp_config) if p is not None]
    args = [
        "-p",
        prompt,
        "--output-format",
        str(arms["output_format"]),
        "--verbose",
        # Never inherit ambient MCP servers: without this the arm is grounded in
        # whatever the developer's own config happens to define.
        *(["--strict-mcp-config"] if arms["strict_mcp_config"] else []),
        # A clean start, in one flag. `--bare` closes five channels at once: auto-memory
        # (`memory_paths` disappears from the arm's init line), ancestor `CLAUDE.md` discovery
        # (a trial worktree may sit under a checkout that has one), plugin sync, LSP and keychain
        # reads.
        *(["--bare"] if arms["bare"] else []),
        # It goes **before** `--settings` because the document is what makes the cut safe: the
        # provider routing the settings sources would supply is in `ARM_SETTINGS` (hooks off,
        # the Bedrock environment, the model, the permission mode).
        "--settings",
        settings_document if settings_document is not None else ARM_SETTINGS,
        # The second line behind `--bare`: a `Skill` call is refused as a recoverable denial,
        # `Task` likewise, slash commands are dead - so an instruction injected into the session
        # cannot turn the trial into a skill's process instead of the task.
        *(["--disable-slash-commands"] if arms["disable_slash_commands"] else []),
        "--disallowedTools",
        *disallowed,
        "--permission-mode",
        str(arms["permission_mode"]),
        "--add-dir",
        str(worktree),
        # The whole Lorekeeper server - a dead grant for arm A, deliberately - and blanket
        # `Bash`, so an arm can run its build tool to check its own change (a scoped grant
        # answers `mvn --version` with a headless permission denial). No Write/Edit/Read:
        # `acceptEdits` is what admits file edits.
        "--allowedTools",
        *(str(tool) for tool in arms["allowed_tools"]),
    ]
    # The one conditional flag, and therefore the one thing separating arm B from arm A. With no
    # extra dirs it sits immediately after the `--allowedTools` values, so for arm B the tool
    # list ends at `--mcp-config`. For arm A there is no such terminator and the list is ended
    # by the next flag instead.
    for extra in extra_dirs:
        args += ["--add-dir", str(extra)]
    if configs:
        args += ["--mcp-config", *configs]
    # After the config files and before the model, so the allowlist still ends at
    # `--mcp-config`. `run_agent_arm` passes the Lorekeeper-first rule for the grounded arm only.
    if system_prompt:
        args += ["--append-system-prompt", system_prompt]
    if model:
        args += ["--model", model]
    # Last, so the position of every other argument is the same with and without it.
    if context_bound is not None:
        args += [CONTEXT_BOUND_FLAG, str(context_bound)]
    return args


def arm_config_dir(worktree: Path) -> Path:
    """The arm's own `CLAUDE_CONFIG_DIR`: `claude-config-<arm>-<trial>` beside its worktree.

    Derived from the worktree's name rather than from an arm letter, because **this function's
    caller does not know which arm it is running** - `run_agent_arm` takes `mcp_config=None` for
    arm A and is deliberately blind to the letter, and adding it as a parameter would make the
    caller's arm identity a new concept in a function whose whole point is not to have one. Trial
    worktrees are `run_dir / f"wt-{arm}-{trial}"` (`run_trial`, `run_multirepo_trial`), so stripping
    the prefix gives `<arm>-<trial>` and the result lands beside the arm's own stream.
    In the multirepo layout the arm's cwd is a repository inside the trial root, so the directory
    lands in that trial root instead - still one per trial, still under the run directory.
    """
    return worktree.parent / f"claude-config-{worktree.name.removeprefix('wt-')}"


def run_agent_arm(
    task: Task,
    worktree: Path,
    stream_path: Path,
    mcp_config: Path | None,
    model: str | None,
    timeout_s: int,
    *,
    prompt_suffix: str = "",
    extra_dirs: tuple[Path, ...] = (),
    other_mcp_config: Path | None = None,
    config_dir: Path | None = None,
    runtime: str | None = None,
    image: str | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    credentials: Mapping[str, str] | None = None,
    store_credentials: Mapping[str, str] | None = None,
    store_session: CredentialSource | None = None,
    store_session_factory: SessionFactory | None = None,
    env: Mapping[str, str] | None = None,
    inner_sandbox: bool = True,
    launcher: Any | None = None,
    invocation_id: str | None = None,
    toolchain: str = "maven",
    workdir: str | None = None,
    estate: Path | None = None,
    origin: Mapping[str, Any] | None = None,
    diff_path: Path | None = None,
    exit_record: dict[str, Any] | None = None,
    run_dir: Path | None = None,
    m2_overrides: Mapping[str, str] | None = None,
) -> tuple[Metrics, str, str]:
    """One arm-B **or arm-A** trial: a single agent CLI invocation, inside a throwaway container.

    Returns ``(metrics, status, reason)``. Status travels as a return value
    rather than as an attribute smuggled onto ``Metrics``, so the dataclass keeps
    one shape and the journal cannot acquire a field nobody declared.

    **`mcp_config=None` runs arm A** - the same agent with no Lorekeeper MCP server. It is one
    function rather than two on purpose: the arms differ by a single flag, and a second copy of
    this body is how the two would drift into differing by more. The caller decides which arm it
    is asking for; nothing here inspects an arm id.

    `run_dir` is the run directory the launch document, the exit file and the container MCP config
    files are written to and the `run_id` is read from; `None` is `worktree.parent`. The multirepo
    trial hands it under local-first, where the trial root sits under the work root and its parent
    is not the run directory.

    `origin`, `diff_path` and `exit_record` ride to `_agent_arm_session` for a launcher trial whose
    tree the arm server materialises on its own disk - the worktree given here is then the
    **placeholder** path the argv, the environment and the settings document are built against, and
    need not exist; the config and cache directories still land beside its name.

    `workdir` is the arm's working directory **relative to the worktree** - the multirepo trial mounts
    the trial root as the workspace and runs the CLI in `/workspace/<start repository>` (`-w`; under a
    launcher the session's `cwd` is `worktree / workdir`), so `--add-dir <trial root>/scratch` is
    covered by the one worktree mount and the derived names (`trial_slug`, the run directory, the
    config, cache and MCP files) are the trial's. `estate` is the multirepo layout's bare-mirror
    directory, bound read-only at `CONTAINER_ESTATE` (docker only - a launcher's session shares the
    file system); `None` for every mono trial.

    `toolchain` is the run's (`Gate.toolchain`, handed down by both trial loops) and selects the id
    shape of the appended test-repair rule through `arm_system_prompt`; the default is `maven`.

    With a `launcher` (`extensions.agentcore.arm_launch.ArmLauncher`) the trial is one **session of
    the arm runtime** instead of a container - no runtime is looked for, no credentials are frozen (the
    session's execution role is the arm's Bedrock identity, and a grounded arm's in-image server runs
    under it too), the argv is `agent_arm_argv`'s as it is (the worktree, the config dir and the MCP
    files are EFS paths both sides see at the same place, so there is no `/workspace` rewrite), the
    environment is the container's allow-list with the EFS config dir as `CLAUDE_CONFIG_DIR` and the
    trial's caches named through `MAVEN_ARGS`/`NPM_CONFIG_CACHE`/`GOMODCACHE`, and the launcher writes
    the stream where this function would have; everything after the stream - the hook, Lorekeeper and
    expired-credential checks - is the same code. `invocation_id` names the orchestrator invocation
    the session belongs to (the run directory's name when absent).

    `config_dir` is the arm's `CLAUDE_CONFIG_DIR`, defaulting to `arm_config_dir`'s
    directory beside the worktree - a keyword rather than an arm letter, for the reason in that
    function's docstring.

    **The arm runs in a per-trial container**, so no host path outside its mounts exists for it and
    the harness's environment is never handed over whole. This function composes:

    * the trial's identity (`trial_slug`: `<arm>-<trial>` off the `wt-` directory the dispatcher
      named; the run id is the run directory's name);
    * the config dir (`arm_config_dir`), the caches (`arm_cache.seed_trial_cache` into
      `arm_cache_dir`, from `AA_ARM_CACHE_BASELINE` or empty), the per-trial MCP files
      (`arm_mcp.write_container_mcp_configs`: arm B's in-image Lorekeeper server with the store keys
      `lorekeeper_store_env` selects, and the other servers the dispatcher's file names) - the four
      mount kinds of `arm_container.ArmMounts`, and no other host path;
    * the `claude` argv `agent_arm_argv` builds, rewritten to container paths by
      `arm_mcp.container_argv` (which refuses any host path no mount covers);
    * the environment `arm_container.container_env` builds from an allow-list: the trial's
      credentials (`credentials`, else `arm_credentials.trial_credentials` - STS `AssumeRole` when
      `AA_ARM_ROLE_ARN` is set, session named for the trial, duration the cap bounded to STS's
      limits, else the harness session's frozen keys), the region, the model, and for arm B the
      store keys;
    * `arm_container.container_run_argv`: `docker run --rm --read-only --user 1000:1000 --cap-drop
      ALL ...`, named `container_name(run_id, slug)`, labelled `aa.run_id=<run id>`.

    `runtime` is the container runtime (`find_container_runtime()` when `None`); **no runtime is a
    `ContainerRuntimeUnavailable`, never a launch on the host shell**. `image` is `AA_ARM_IMAGE` or
    the default. `runner` is the `subprocess.run` seam: the launch and, on a timeout, the `docker
    kill` both go through it. `env` is the mapping the harness *selects* from (image, cache baseline,
    store keys, role ARN, region) - the process environment by default - and is never handed to the
    container. The stream is stdout, salvaged from a `TimeoutExpired`; the timeout kills the
    **container**, which ends the whole process tree.

    **A grounded arm carries two identities and is checked for its server.** The container's Bedrock
    session is not the store's identity, so inside the `grounded` branch
    only, `arm_credentials.store_credentials` freezes the store's identity (`store_credentials` a
    ready-made mapping, else `store_session`/`store_session_factory` the seams beside `credentials`)
    and it rides in the container environment under `LOREKEEPER_AWS_*` beside the store keys; the
    file `write_container_mcp_configs` writes still receives the store keys only and names the
    identity by `${LOREKEEPER_AWS_*}` expansion, so no secret reaches the run directory. After the
    trial, a grounded trial whose transcript reports the Lorekeeper server anything but `connected`
    is an `error` with the fact as its reason - the hook-injection shape: a trial already `error` or
    `timeout` keeps its status and gains the sentence. Arm A is never checked for Lorekeeper.

    **An expired frozen session is named.** After the Lorekeeper check, in the same `_flagged` shape
    and for every arm, `tool_usage.expired_credential_errors` counts the CLI's own expired-token
    events in the stream and a non-zero count applies `Bedrock rejected the arm's frozen credentials
    as expired (<n> expired-token message(s) in the stream): the trial outlived its session` - an
    `ok` becomes `error`, a `timeout` keeps its status and gains the sentence. The refusal that
    prevents it sits in `abx_benchmark.credential_preflight`, before any container is paid for.
    """
    e = os.environ if env is None else env
    grounded = mcp_config is not None
    # The run directory is the caller's when it says so (a local-first trial root
    # lives under the work root, not under the run directory); `worktree.parent` otherwise.
    run_dir = worktree.parent if run_dir is None else Path(run_dir)
    slug = trial_slug(worktree)
    arm, trial = _arm_and_trial(slug)
    run_id = run_dir.name

    # The two refusals, before a directory is made or a call is spent: no runtime, no trial
    # (a host launch is the exposure the container closes); no
    # store named, no grounded trial (the in-image server reads only what it is handed).
    # Under a launcher the trial is an AgentCore session and no runtime is probed.
    rt = None if launcher is not None else (runtime or find_container_runtime())
    if not rt and launcher is None:
        raise ContainerRuntimeUnavailable(
            f"no working container runtime: arms A and B run the claude CLI inside a per-trial "
            f"container since 25/09/2026 and are never launched on the host shell. Pass "
            f"--container-runtime /abs/path or set {RUNTIME_ENV}."
        )
    store: dict[str, str] | None = None
    lorekeeper_env: dict[str, str] | None = None
    if grounded:
        refusal = lorekeeper_store_refusal(e, (SINGLE_AGENT_ARM,))
        if refusal:
            raise LorekeeperStoreUnconfigured(refusal)
        store = lorekeeper_store_env(e)
        # The store's own frozen identity - `LOREKEEPER_AWS_PROFILE`'s, else the
        # harness session's - keyed `LOREKEEPER_AWS_*` for the container environment, where the
        # server document's `${LOREKEEPER_AWS_*}` expansions resolve it. Merged into the mapping
        # `container_env` receives and never into `store`, the file-side mapping. Resolved here,
        # before a directory is made: no credentials is `CredentialsUnavailable`, not a paid trial
        # with a dead server.
        if launcher is not None:
            # The session's execution role is the store identity too - nothing is frozen, and no
            # `LOREKEEPER_AWS_*` value reaches the launch file on the shared file system.
            lorekeeper_env = dict(store)
        else:
            store_identity = (
                dict(store_credentials)
                if store_credentials is not None
                else arm_credentials.store_credentials(
                    e, session=store_session, session_factory=store_session_factory
                )
            )
            lorekeeper_env = {**store, **store_identity}

    # Nothing of the operator's memory plugin in the arm's tree, and one line when the shared
    # store exists - unreachable with hooks off. The same line names the auto-memory directory
    # the arm is not being handed. A clone has no main checkout and so no such directory to
    # withhold; the notice is then empty.
    if remove_operator_memory(worktree):
        print(f"[{task.id}] removed {worktree / '.remember'} before launch", file=sys.stderr)
    notice = operator_memory_notice(worktree)
    if notice:
        print(f"[{task.id}] {notice}", file=sys.stderr)

    # The arm's own session state, per trial, beside its stream, mounted at the
    # container's `CLAUDE_CONFIG_DIR`. Created before the launch: a fresh
    # configuration directory costs no onboarding prompt, but it has to be a directory - and a bind
    # mount of a missing source would make docker create it as root.
    config = arm_config_dir(worktree) if config_dir is None else config_dir
    config.mkdir(parents=True, exist_ok=True)
    # A local-first launch (a launcher with an `origin`) seeds
    # nothing here - no `cache-<arm>-<trial>` reaches the run directory on EFS. The environment is
    # built against the placeholder path and the launch names it with the snapshot to chain; the arm
    # server makes the cache on its own disk and substitutes the placeholder. `-s` rides when the
    # baseline holds a `settings.xml`, the one file the server copies from the snapshot. Every other
    # launch - docker, or a launcher without an origin - seeds the trial cache.
    cache: TrialCache
    launch_cache: dict[str, Any] | None = None
    cache_settings: bool | None = None
    if launcher is not None and origin is not None:
        baseline = baseline_dir(e)
        cache = placeholder_trial_cache(worktree)
        cache_settings = baseline is not None and (baseline / "m2" / MAVEN_SETTINGS_NAME).is_file()
        launch_cache = local_first_launch_cache(worktree, m2_overrides=m2_overrides)
    else:
        cache = seed_trial_cache(
            baseline_dir(e), arm_cache_dir(worktree), m2_overrides=m2_overrides
        )
    # A hosted Lorekeeper: the document starts the signing bridge from a per-trial copy - mounted
    # under `/etc/arm` beside the document in a container, read from the run directory by a session.
    hosted_lorekeeper: list[str] | None = None
    bridge_copy = run_dir / bridge_file_name(arm, trial)
    other_servers = _other_servers_of(other_mcp_config)
    if grounded:
        backend = BACKEND_AGENTCORE if launcher is not None else BACKEND_DOCKER
        declared = mcp_servers.load(e, backend)[mcp_servers.LOREKEEPER]
        if declared.hosted:
            hosted_lorekeeper = mcp_servers.bridge_args(declared)
    configs = write_container_mcp_configs(
        run_dir,
        arm,
        trial,
        lorekeeper=grounded,
        other=other_servers,
        lorekeeper_env=store,
        # Under a launcher the session's execution role is the store identity - the document
        # names no credential, the server inherits the session's container-credential variables.
        ambient_identity=launcher is not None,
        hosted_lorekeeper=hosted_lorekeeper,
        bridge_location=(
            str(bridge_copy) if launcher is not None else f"{CONTAINER_ETC}/{bridge_copy.name}"
        ),
    )
    lorekeeper_file = run_dir / lorekeeper_config_name(arm, trial) if grounded else None
    other_file: Path | None = run_dir / other_config_name(arm, trial)
    if other_file not in configs:
        other_file = None
    mounts = ArmMounts(
        worktree=worktree,
        config_dir=config,
        caches=tuple(cache_mounts(cache)),
        mcp_configs=(
            (*configs, bridge_copy)
            if hosted_lorekeeper is not None or any(map(is_bridge_entry, other_servers.values()))
            else configs
        ),
        estate=estate,
    )

    host_args = agent_arm_argv(
        prompt=task.prompt + prompt_suffix,
        worktree=worktree,
        mcp_config=lorekeeper_file,
        model=model,
        extra_dirs=extra_dirs,
        other_mcp_config=other_file,
        # The Lorekeeper-first rule and, behind it, the blast-radius rule
        # ride with the grounded arm only: arm A, the control, is told nothing about the treatment.
        # The test-repair rule rides with both: arm A the rule alone, arm B behind the two -
        # rendered with the run's toolchain id shape (`arm_system_prompt`).
        system_prompt=arm_system_prompt(
            SINGLE_AGENT_ARM if grounded else NO_LOREKEEPER_ARM, toolchain
        ),
        # The canary's bubblewrap measurement decides whether Claude's inner
        # sandbox block rides; `True` is the `ARM_SETTINGS` document itself.
        settings_document=(
            ARM_SETTINGS if inner_sandbox else contained_arm_settings(inner_sandbox=False)
        ),
        # The context bound, the same for both arms and for both backends.
        context_bound=context_bound_setting(e),
    )
    if launcher is not None:
        # One session of the arm runtime; see the docstring.
        stdout, status, reason, elapsed = _agent_arm_session(
            launcher,
            host_args=host_args,
            run_dir=run_dir,
            arm=arm,
            trial=trial,
            worktree=worktree,
            config=config,
            cache=cache,
            lorekeeper_env=lorekeeper_env,
            env=e,
            model=model,
            stream_path=stream_path,
            timeout_s=timeout_s,
            invocation_id=invocation_id or run_id,
            toolchain=toolchain,
            workdir=workdir,
            origin=origin,
            diff_path=diff_path,
            exit_record=exit_record,
            launch_cache=launch_cache,
            cache_settings=cache_settings,
        )
    else:
        assert rt is not None  # resolved above: the launcher-less path needs a runtime
        # The arm may read its own `/tmp` - the per-container tmpfs, shared with
        # nothing - beside `/workspace`; appended container-side, never a host path.
        readable = tuple(str(path) for path in harness_config.value("container.readable"))
        command = ["claude", *container_argv(host_args, mounts, readable=readable)]

        # The trial's credentials, short-lived and named for it when a role is set; the region and the
        # model beside them. `AWS_REGION` rides with `trial_credentials`' result and is split off here
        # because `container_env` admits the three credential keys and nothing else.
        creds = (
            dict(credentials)
            if credentials is not None
            else trial_credentials(
                e,
                session_name=f"{run_id}-{slug}",
                duration_s=min(max(timeout_s, STS_DURATION_MIN_S), STS_DURATION_MAX_S),
            )
        )
        region = creds.pop("AWS_REGION", None) or provider_region(e)
        model_id = model or e.get("ANTHROPIC_DEFAULT_FABLE_MODEL") or DEFAULT_MODEL_ID
        name = container_name(run_id, slug)
        argv = container_run_argv(
            runtime=rt,
            image=image or arm_image(e),
            name=name,
            run_id=run_id,
            mounts=mounts,
            env=container_env(
                credentials=creds,
                region=region,
                model_id=model_id,
                lorekeeper=lorekeeper_env,
                # The toolchain's PATH - `/opt/node24/bin` first for a Node corpus.
                toolchain=toolchain,
            ),
            command=command,
            # The start clone inside the trial root for a multirepo arm.
            workdir=f"{CONTAINER_WORKSPACE}/{workdir}" if workdir else CONTAINER_WORKSPACE,
        )

        # `run_launch` - `subprocess.run` plus the launch environment.
        run = run_launch if runner is None else runner
        started = time.time()
        stdout, status, reason = "", "ok", ""
        try:
            # No `cwd` (the container's is `-w /workspace`). The container's environment is the
            # `-e` allow-list the argv **names**; the values travel beside
            # it (`LaunchArgv.launch_env`) and `run_launch` starts the docker client under the
            # harness's own environment plus exactly those - never in the argument vector.
            # While the container runs, a stop of the run kills it - the kill
            # the cap below uses - and the row says the harness stopped it.
            with RUN_STOP.stopper(lambda: _kill_container(run, rt, name, task.id)):
                proc = run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
            stdout = proc.stdout
            if proc.returncode != 0:
                status, reason = "error", (proc.stderr or "")[-2000:]
                if RUN_STOP.requested:
                    reason = stopped_reason(RUN_STOP.reason)
        except subprocess.TimeoutExpired as exc:
            # A timed-out trial has still been paid for, so its partial stdout is
            # salvaged from the exception and parsed like any other. The kill ends the container and
            # with it every process inside - nothing the arm started can outlive its trial.
            status, reason = "timeout", f"exceeded {timeout_s}s"
            raw = exc.stdout or ""
            stdout = raw.decode() if isinstance(raw, bytes) else raw
            _kill_container(run, rt, name, task.id)
        elapsed = time.time() - started

        # Persisted before parsing: re-running costs money, re-parsing does not.
        stream_path.parent.mkdir(parents=True, exist_ok=True)
        stream_path.write_text(stdout, encoding="utf-8")

    # An operator hook that spoke into the arm's context makes the trial an `error`,
    # not an `ok`: a contaminated control is not a control. A
    # trial that already failed or timed out keeps its status and gains the fact in its reason.
    lines = stdout.splitlines()
    injected = hook_injections(lines)
    if injected:
        status, reason = _flagged(
            status, reason, f"operator hook injected {injected} event(s) into the arm's context"
        )

    m = parse_stream(lines)
    m.wall_clock_s = elapsed

    # A stream that ended with an API error before any model turn - the CLI
    # refused the model, the provider refused the request - is an `error` whose reason is the API's
    # own message, whatever the container's stderr said; `abx_benchmark` stops the run on it
    # (`--stop-on-arm-api-error`).
    api_error = arm_api_error(lines)
    if api_error:
        status, reason = "error", f"{ARM_API_ERROR_PREFIX}{api_error}"
    # An `error` whose stream ended on an API error after model turns names
    # the service's status, the turn and the API's message. The status is the arm's exit and
    # does not move.
    status, reason = trial_outcome.with_service_error(status, reason, lines)

    # A grounded trial whose transcript reports the Lorekeeper server anything
    # but `connected` - or reports no server at all - is an `error`, never a scored `ok`: it would
    # be an ungrounded trial labelled arm B. Arm A holds
    # no Lorekeeper and is not checked; every server's status is recorded by `usage_from_stream`
    # in `tools-<arm>-<n>.json`, report-only. The same shape as the hook check above.
    if grounded:
        lorekeeper_status = mcp_server_statuses(lines).get(LOREKEEPER)
        if lorekeeper_status != SERVER_CONNECTED:
            status, reason = _flagged(
                status,
                reason,
                f"{LOREKEEPER} MCP server {lorekeeper_status or 'absent'} inside the container",
            )

    # A stream carrying the CLI's own expired-token events - the synthetic
    # assistant it writes per refused Bedrock call, the `is_error` result it exits on - names the
    # cause the container's exit does not: the CLI exits non-zero with an empty stderr once Bedrock
    # answers `403 The security token included in the request is expired`. Every arm, the same
    # shape as the two checks above: an `ok` with the marks becomes `error`, a `timeout` keeps its
    # status and gains the sentence. The model quoting the words, or a tool result carrying them,
    # is not counted (`tool_usage.expired_credential_errors`).
    expired = expired_credential_errors(lines)
    if expired:
        status, reason = _flagged(
            status,
            reason,
            f"Bedrock rejected the arm's frozen credentials as expired ({expired} expired-token "
            "message(s) in the stream): the trial outlived its session",
        )
    return m, status, reason


def _api_error_arm_exit(t: Trial) -> bool:
    """The arm-exit handling of an agent arm that ended with an API error before its first turn:
    true for such a row - its trial then runs no
    gate, the diff being empty by construction - and the stop of the run is requested here, as soon
    as the arm returned, unless the option is off (`RUN_STOP.stop_on_arm_api_error`,
    `--no-stop-on-arm-api-error`). Never raises."""
    if not ended_before_first_turn(t.status, t.reason):
        return False
    stop_reason = api_error_stop_reason(t, enabled=RUN_STOP.stop_on_arm_api_error)
    if stop_reason and RUN_STOP.request(stop_reason):
        print(f"[{t.task_id}] stopping the run: {stop_reason}", file=sys.stderr)
    return True


def _skip_gate_without_change(t: Trial, diff: str, *, api_error_exit: bool = False) -> bool:
    """The gate decision of a trial that changed nothing: true - no gate, no
    gate slot - for the row that ended on an API error before its first turn
    (`GATE_SKIPPED_API_ERROR`) and for any trial that did not end
    `ok` with an empty diff (`trial_outcome.GATE_SKIPPED_NO_CHANGE`); its recall then reads as not
    measured, with the reason on the score. Call it after `score_diff`. Never raises."""
    if api_error_exit:
        # No model turn, so an empty diff - nothing to judge against a baseline;
        # `gate_ran` stays false, as for every gate that did not run.
        t.score.gate_summary = GATE_SKIPPED_API_ERROR
    elif trial_outcome.ended_without_change(t.status, diff):
        t.score.gate_summary = trial_outcome.GATE_SKIPPED_NO_CHANGE
    elif run_stopped.STOP.signalled:
        # A signal stopped the run; a session that ends after it starts no
        # gate. Its diff is real, so its recall stays measured.
        t.score.gate_summary = run_stopped.GATE_SKIPPED_STOPPED
        return True
    else:
        return False
    t.score.recall_reason = trial_outcome.recall_reason_no_change(t.status)
    return True


def _record_partial_work(t: Trial, stream: Path | None) -> None:
    """`Trial.partial` for an agent arm that ended on a model-service error after doing work:
    read from its stream once the gate has run, so the row says whether what the arm left
    was gated. Nothing for any other row; never raises."""
    if t.status != "error" or stream is None:
        return
    try:
        found = trial_outcome.service_error_after_work(
            stream.read_text(encoding="utf-8", errors="replace").splitlines()
        )
    except OSError:
        return
    if found is not None:
        t.partial = trial_outcome.partial_record(found, gate_ran=t.score.gate_ran)


def _backend_keyword(backend: str | None) -> dict[str, Any]:
    """`{"backend": backend}` when a backend was named, else nothing - so a docker trial's
    `arm_x_settings` call, and every stand-in a test injects for it, carries no `backend` keyword.
    """
    return {"backend": backend} if backend is not None else {}


def _toolchain_keywords(toolchain: str, npm_cache_dir: Path | None) -> dict[str, Any]:
    """`{"toolchain": …, "npm_cache_dir": …}` for a trial whose toolchain is not maven, else nothing
    - `_backend_keyword`'s shape, for the same reason: a Maven trial's
    `arm_x_settings` call carries neither keyword. `npm_cache_dir` is the contained trial's seeded
    `npm/`, or `None` for the run-container shape, which mounts it itself."""
    if toolchain == "maven":
        return {}
    return {"toolchain": toolchain, "npm_cache_dir": npm_cache_dir}


def _cache_environment(cache: Any, *, settings_present: bool | None = None) -> dict[str, str]:
    """The trial's seeded caches named through the tools' own variables: the docker shape
    bind-mounts them under the agent home; a session reads them where they are on EFS. `MAVEN_ARGS`
    (Maven 3.9+) carries the local repository and, when the snapshot seeded one, the offline
    `settings.xml`; npm and Go take theirs by environment.

    `settings_present` says whether `-s <m2>/settings.xml` rides when the cache is a
    placeholder nothing was seeded into (the arm server copies the snapshot's file to that path);
    `None` asks the file system, which is right for a seeded cache."""
    out: dict[str, str] = {}
    m2 = getattr(cache, "m2", None)
    if m2 is not None:
        args = [f"-Dmaven.repo.local={Path(m2) / 'repository'}"]
        settings_xml = Path(m2) / "settings.xml"
        if settings_xml.exists() if settings_present is None else settings_present:
            args.append(f"-s {settings_xml}")
        out["MAVEN_ARGS"] = " ".join(args)
    npm = getattr(cache, "npm", None)
    if npm is not None:
        out["NPM_CONFIG_CACHE"] = str(npm)
    go = getattr(cache, "go", None)
    if go is not None:
        out["GOMODCACHE"] = str(go)
    return out


def _agent_arm_session(
    launcher: Any,
    *,
    host_args: Sequence[str],
    run_dir: Path,
    arm: str,
    trial: int,
    worktree: Path,
    config: Path,
    cache: Any,
    lorekeeper_env: Mapping[str, str] | None,
    env: Mapping[str, str],
    model: str | None,
    stream_path: Path,
    timeout_s: int,
    invocation_id: str,
    toolchain: str = "maven",
    workdir: str | None = None,
    origin: Mapping[str, Any] | None = None,
    diff_path: Path | None = None,
    exit_record: dict[str, Any] | None = None,
    launch_cache: Mapping[str, Any] | None = None,
    cache_settings: bool | None = None,
) -> tuple[str, str, str, float]:
    """`run_agent_arm`'s launch under the agentcore backend: `(stdout, status, reason,
    elapsed)` from one session of the arm runtime. The status vocabulary is the container path's -
    `ok`, `error` with the tail, `timeout` with `exceeded <cap>s`. `toolchain` selects the
    session's `PATH` as the container path's does.

    With `origin` the launch carries it, the worktree path as
    `tree_placeholder` and `diff_path`, and the arm server materialises the tree on its own disk;
    `exit_record`, when given, receives the server's exit record (`ArmResult.exit`) so the caller can
    read `published`. Without `origin` the launch carries none of the three.

    `launch_cache` (`{placeholder, snapshot}`) rides as the
    launch's `cache` beside the origin keys, and `cache_settings` decides the `-s` clause of
    `MAVEN_ARGS` for the placeholder cache (`_cache_environment`).
    """
    region = provider_region(env)
    model_id = model or env.get("ANTHROPIC_DEFAULT_FABLE_MODEL") or DEFAULT_MODEL_ID
    session_env = {
        **container_env(
            credentials=None,
            region=region,
            model_id=model_id,
            lorekeeper=lorekeeper_env,
            toolchain=toolchain,
        ),
        "CLAUDE_CONFIG_DIR": str(config),
        **_cache_environment(cache, settings_present=cache_settings),
    }
    started = time.time()
    result = launcher.launch(
        run_dir=run_dir,
        arm=arm,
        trial=trial,
        argv=["claude", *host_args],
        # The start clone inside the trial root for a multirepo arm.
        cwd=worktree / workdir if workdir else worktree,
        env=session_env,
        stream_path=stream_path,
        timeout_s=timeout_s,
        invocation_id=invocation_id,
        **(
            {
                "origin": origin,
                "tree_placeholder": str(worktree),
                "diff_path": diff_path,
                **({"cache": dict(launch_cache)} if launch_cache is not None else {}),
            }
            if origin is not None
            else {}
        ),
    )
    elapsed = time.time() - started
    if exit_record is not None:
        exit_record.update(getattr(result, "exit", None) or {})
    if result.status == "timeout":
        status, reason = "timeout", f"exceeded {timeout_s}s"
    elif result.status != "exited" or result.returncode != 0:
        tail = result.stderr_tail or f"the arm session ended {result.status} ({result.returncode})"
        status, reason = "error", tail[-2000:]
        if RUN_STOP.requested and result.status == "killed":  # the launcher's `should_stop`
            reason = stopped_reason(RUN_STOP.reason)
    else:
        status, reason = "ok", ""
    try:
        stdout = Path(stream_path).read_text(encoding="utf-8")
    except OSError:
        stdout = ""
    return stdout, status, reason, elapsed


def _flagged(status: str, reason: str, note: str) -> tuple[str, str]:
    """A post-hoc finding applied to a paid trial's verdict:
    an `ok` trial becomes an `error` carrying the note as its reason; a trial already `error` or
    `timeout` keeps its status and gains the note in its reason. Never a third status."""
    if status == "ok":
        return "error", note
    return status, (f"{reason}; {note}" if reason else note)


def contained_roles_requested(env: Mapping[str, str]) -> bool:
    """What `AA_CONTAINED_ROLES` says in `env`, the product's default when unset.
    Parsed by the product's own `_flag`, so a misspelling raises here as it would at `autonomous-agent
    run`, before any trial is paid for."""
    from autonomous_agent.config import CONTAINED_ROLES_ENV, DEFAULT_CONTAINED_ROLES, _flag

    parsed = _flag(env.get(CONTAINED_ROLES_ENV), CONTAINED_ROLES_ENV)
    return DEFAULT_CONTAINED_ROLES if parsed is None else parsed


#: The disclosed deviation of a contained arm-X trial:
#: the harness's extra tool surface is built for in-process roles and does not reach the role
#: containers, so the `X ÷ B` one-tool-surface rule does not hold for such a trial.
CONTAINED_ROLES_DEVIATION = (
    "arm X ran with AA_CONTAINED_ROLES on (27/09/2026): every role, fan-out child and researcher in its "
    "own container through the product's dispatcher, no harness run container. The harness's other MCP "
    "servers, its parity `bash`, `git_fetch` and the Lorekeeper-first preamble are built for in-process "
    "roles and did not reach the role containers, so the X ÷ B one-tool-surface rule does not hold for "
    "this generation; figures do not pool with in-process arm-X figures."
)


def _kill_container(
    run: Callable[..., subprocess.CompletedProcess[str]], runtime: str, name: str, task_id: str
) -> None:
    """`docker kill <name>` through the same runner; a kill that fails is a warning, never a lost
    trial - the container may already be gone (`--rm`), and the trial is paid for either way."""
    try:
        run(
            kill_argv(runtime, name),
            capture_output=True,
            text=True,
            timeout=_CONTAINER_KILL_TIMEOUT_S,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001 - see the docstring
        print(f"[{task_id}] warning: could not kill container {name} ({exc!r})", file=sys.stderr)


# --- arm X: the role pipeline -----------------------------------------------


def arm_x_runtime(
    runtime: str | None, gate_runtime: str | None, *, require_sandbox: bool
) -> str | None:
    """The runtime an arm-X trial's run container is created with, or `None` for the waived shape.

    `--no-sandbox` (`require_sandbox=False`) waives every container and is the
    only way to `None`; otherwise the caller's runtime, else the gate's, else a
    `ContainerRuntimeUnavailable` **before the trial starts** - a host shell is never the fallback
    for a trial that asked for a container.
    """
    if not require_sandbox:
        return None
    rt = runtime or gate_runtime
    if rt is None:
        raise ContainerRuntimeUnavailable(
            "arm X needs a container runtime for its run container and none was found; "
            "pass --no-sandbox to waive every container, or install docker (AA-207)"
        )
    return rt


def _maven_overrides_keyword(m2_overrides: Mapping[str, str] | None) -> dict[str, Any]:
    """`{"maven_overrides": ...}` for `arm_x_settings` only when non-empty, so every other
    trial's call (and every stand-in a test injects) carries no such keyword."""
    return {"maven_overrides": dict(m2_overrides)} if m2_overrides else {}


def _estate_source_keyword(estate_source: str | None) -> dict[str, Any]:
    """`{"estate_source": …}` when set (arm X on AgentCore), else nothing - so every other
    `arm_x_settings` call, and every stand-in a test injects, carries no such keyword."""
    return {"estate_source": estate_source} if estate_source else {}


#: The trial's listing of the estate's repository names, beside its runs.
ESTATE_NAMES_FILE = "estate-names.txt"


def _estate_names_keyword(estate: Path | None, runs_dir: Path) -> dict[str, Any]:
    """`{"estate_names_file": …}` for a trial whose estate is a directory on this host:
    the names of its `<name>.git` mirrors, sorted, one per line, written to
    `runs_dir/estate-names.txt` - the host-side design gate cannot read the in-container
    `estate_source`. Nothing, and no file, without such a directory or when it cannot be written.
    The multi-repository trial names its estate on every path, so the listing
    exists without a run container too (`--no-sandbox`), where no `estate_source` is set at all."""
    try:
        if estate is None or not estate.is_dir():
            return {}
        names = sorted(p.name.removesuffix(".git") for p in estate.iterdir() if p.is_dir())
        if not names:
            return {}
        runs_dir.mkdir(parents=True, exist_ok=True)
        listing = runs_dir / ESTATE_NAMES_FILE
        listing.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    except OSError:
        return {}
    return {"estate_names_file": str(listing)}


def arm_x_settings(
    runs_dir: Path,
    artifacts_dir: Path,
    env: Mapping[str, str] | None = None,
    *,
    cap_s: int | None = None,
    sandbox_container: str | None = None,
    contained: bool | None = None,
    maven_cache_dir: Path | None = None,
    backend: str | None = None,
    toolchain: str = "maven",
    npm_cache_dir: Path | None = None,
    estate_source: str | None = None,
    estate_names_file: str | None = None,
    explicit_cap: bool = True,
    maven_overrides: Mapping[str, str] | None = None,
) -> Any:
    """The `Settings` one arm-X trial runs under: the ambient environment plus the overrides below.

    * **`AA_RUNS_DIR`** - one run directory per trial, under the harness's own run.
    * **`AA_ARTIFACTS_DIR`** - unset, it falls back to the constant of the same name
      (`config.AA_ARTIFACTS_DIR`), one absolute machine-wide directory outside the checkout, so an
      inheriting harness would pool every trial of every run into it: two trials could no longer be
      told apart by location, and an execution directory would not sit beside the journal entry
      that scored it.
    * **`AA_IMPLEMENT_CODE` - forced on, overriding a product default.**
      `Settings.implement_code` is False by default: a plain `autonomous-agent run` produces
      `requirements.md`, `design.md` and `tasks.md` and writes no code. But every score in this
      harness is computed from the diff - recall against `expect_touched`, the task invariant, the
      Maven gate - and arm B always writes code. Left at the default, a benchmark would compare a
      plan against an implementation and score arm X 0 on all of it. Forced rather than inherited
      from the shell for the same reason: a stale
      `AA_IMPLEMENT_CODE=0` must not be able to invalidate a paid run. `summarise` still refuses
      to aggregate a plan-only trial, as a backstop for a journal this function did not produce.
    * **`AA_EXECUTION_TIMEOUT` - the graph budget, from `declared_execution_budget_s`.**
      The operator's own value when set, else `ARM_X_EXECUTION_BUDGET_S` rather than the
      product's default - the same value the harness cap is derived from, so the graph's
      clock fires before the cap by construction and a trial can never be killed by the
      harness inside the budget its graph was given. `cap_s` - the trial's
      cap, which `run_arm_x` passes - derives the budget as the cap minus
      `ARM_X_OVERHEAD_ALLOWANCE_S` when the operator set no variable, so the ordering holds under
      an explicit `--agent-timeout` too.
    * **The execution ceiling** (`declared_execution_ceiling_s`) - the room the fan-out may extend
      the budget into.
    * **`AA_TOOLCHAIN`** - `toolchain`, the run's (`Gate.toolchain`); `toolchain_for` refuses a word
      neither toolchain owns before any `Settings` are built. It decides the default sandbox image
      and which cache directory is written: `AA_MAVEN_CACHE_DIR` (`maven_cache_dir`, the trial's
      seeded `m2/`) only under maven and `AA_NPM_CACHE_DIR` (`npm_cache_dir`, the trial's seeded
      `npm/`) only under node - the product mounts the cache its toolchain reads. `None` (the
      run-container shape, which mounts the cache itself) writes nothing.
    * **`AA_SANDBOX_IMAGE` - the gate's image, when the operator set no sandbox.**
      `Settings.sandbox_image` and `sandbox_container` are two-source (environment or toml) and both
      default to `None`. Decided on the *resolved* `Settings`, never on the
      environment alone: when neither names a sandbox, the toolchain's gate image
      (`default_sandbox_image`: `MAVEN_IMAGE`, or `NODE_IMAGE` for node) is written into the dict
      and the settings re-resolved, so the trial builds under the toolchain the gate scores under.
      An operator's image or container wins
      untouched, and a container gets no image beside it (the product prefers the container, and a
      default image next to it would misdescribe the attach path). The product's own default stays
      `None`: a plain `autonomous-agent run` is not the benchmark and still refuses an implementing run
      with no sandbox.
    * `sandbox_container`, `contained`, `estate_source`, `estate_names_file` and `backend` are each
      written under the product's variable when given; `maven_overrides` is set on the resolved
      `Settings` (it travels in `settings.json`, not in the environment).

    Returns `Settings` - typed `Any` only because `autonomous_agent` is imported lazily
    throughout this module, so a machine set up to run arm B alone can still use it.
    """
    from autonomous_agent.config import (
        AGENT_BACKEND_ENV,
        CONTAINED_ROLES_ENV,
        ESTATE_NAMES_FILE_ENV,
        ESTATE_SOURCE_ENV,
        EXECUTION_CEILING_ENV,
        IMPLEMENT_CODE_ENV,
        MAVEN_CACHE_DIR_ENV,
        NPM_CACHE_DIR_ENV,
        SANDBOX_CONTAINER_ENV,
        SANDBOX_IMAGE_ENV,
        TOOLCHAIN_ENV,
        Settings,
    )
    from autonomous_agent.toolchain import toolchain_for

    # The product's own resolver validates the word - a `ValueError` naming the
    # known toolchains - so the harness and the product cannot disagree about which words exist.
    toolchain_for(toolchain)
    resolved = {
        **(os.environ if env is None else env),
        "AA_RUNS_DIR": str(runs_dir),
        "AA_ARTIFACTS_DIR": str(artifacts_dir),
        IMPLEMENT_CODE_ENV: "true" if arm_x_surface()["implement_code"] else "false",
        EXECUTION_TIMEOUT_ENV: str(
            declared_execution_budget_s(env, cap_s=cap_s, explicit_cap=explicit_cap)
        ),
        # The room the fan-out may extend the budget into.
        EXECUTION_CEILING_ENV: str(
            declared_execution_ceiling_s(env, cap_s=cap_s, explicit_cap=explicit_cap)
        ),
        TOOLCHAIN_ENV: toolchain,
    }
    if sandbox_container:
        # The harness created this trial's run container itself and names it
        # here, so the Executer *attaches* - `sandbox_container` wins over `sandbox_image` in the
        # product, which is the precedence this override relies on.
        resolved[SANDBOX_CONTAINER_ENV] = sandbox_container
    if contained is not None:
        # The trial's decision, not the environment's default - `run_arm_x`
        # decides from the runtime it was given, so a `--no-sandbox` trial resolves uncontained.
        resolved[CONTAINED_ROLES_ENV] = "true" if contained else "false"
    if maven_cache_dir is not None and toolchain == "maven":
        resolved[MAVEN_CACHE_DIR_ENV] = str(maven_cache_dir)
    if npm_cache_dir is not None and toolchain == "node":
        resolved[NPM_CACHE_DIR_ENV] = str(npm_cache_dir)
    if estate_source is not None:
        # The estate's bare repositories, named in the Developer's brief (AgentCore).
        resolved[ESTATE_SOURCE_ENV] = estate_source
    if estate_names_file is not None:
        # The estate's names in a file the host-side design gate can read.
        resolved[ESTATE_NAMES_FILE_ENV] = estate_names_file
    if backend is not None:
        # The trial's backend - `agentcore` for a trial the orchestrator session runs, every
        # launch a session of a role runtime through the product's `AgentCoreDispatcher`;
        # `docker` otherwise. Absent, the environment stands.
        resolved[AGENT_BACKEND_ENV] = backend
    settings = Settings.from_env(resolved)
    if settings.sandbox_container is None and settings.sandbox_image is None:
        settings = Settings.from_env(
            {**resolved, SANDBOX_IMAGE_ENV: default_sandbox_image(toolchain)}
        )
    if maven_overrides:
        # The multirepo overrides for AgentCore sessions,
        # which chain the snapshot behind their own `.m2` - `agent_main.prepare_maven_snapshot` writes
        # each there. Not an environment variable: it travels in `settings.json` only.
        settings = replace(settings, maven_overrides=dict(maven_overrides))
    return settings


def arm_x_sandbox_image(
    env: Mapping[str, str] | None = None, toolchain: str = "maven"
) -> str | None:
    """The image arm X's sandbox is created from, as `arm_x_settings` would resolve it
    - the value `run-meta.json` records as `sandbox_image`.

    The operator's `AA_SANDBOX_IMAGE`/`sandbox_image` when set; the `toolchain`'s gate image
    (`default_sandbox_image`: `MAVEN_IMAGE`, or `NODE_IMAGE` for a Node corpus) when
    neither sandbox setting is present; `None` when `AA_SANDBOX_CONTAINER`/`sandbox_container` names a
    container to attach to (that path has no image of the trial's choosing); and `None` when
    `Settings` cannot resolve - `pipeline_settings_refusal` owns that verdict, and a record must not
    guess an image for a run that could not start.
    Pure over an injected environment, never raises for one.
    """
    fallback = default_sandbox_image(toolchain)
    try:
        from autonomous_agent.config import Settings

        settings = Settings.from_env(dict(os.environ if env is None else env))
    except Exception:  # noqa: BLE001 - absence of proof, not proof of absence
        return None
    if settings.sandbox_container:
        return None
    return str(settings.sandbox_image or fallback)


def sandbox_default_note(
    env: Mapping[str, str] | None = None, *, no_sandbox: bool = False, toolchain: str = "maven"
) -> str:
    """One line for the operator when arm X's sandbox is the harness default, else `""`.

    Printed once, pre-spend, beside the preflight verdicts: this is how the operator learns
    which image arm X builds in and that
    setting either variable would change it. `""` when a sandbox of their own is configured (from
    either source), when `--no-sandbox` waived the container - there is no default to speak of -
    or when `Settings` cannot resolve (`pipeline_settings_refusal` names that). Pure, never raises
    for an environment. For a Node corpus the line names `NODE_IMAGE` and the Node gate.
    """
    word = _toolchain_word(toolchain)
    if no_sandbox:
        return ""
    try:
        from autonomous_agent.config import SANDBOX_CONTAINER_ENV, SANDBOX_IMAGE_ENV, Settings

        settings = Settings.from_env(dict(os.environ if env is None else env))
    except Exception:  # noqa: BLE001 - another check's verdict
        return ""
    if settings.sandbox_container or settings.sandbox_image:
        return ""
    if word == "node":
        return (
            f"sandbox: neither {SANDBOX_IMAGE_ENV} nor {SANDBOX_CONTAINER_ENV} is set, so arm X's "
            f"Developers build in {NODE_IMAGE} - the Node gate's own image, the harness default for a "
            f"Node corpus since 02/11/2026 - with each trial's workspace bind-mounted; set either to "
            f"change it"
        )
    return (
        f"sandbox: neither {SANDBOX_IMAGE_ENV} nor {SANDBOX_CONTAINER_ENV} is set, so arm X's "
        f"Executer builds in {MAVEN_IMAGE} - the Maven gate's own image, the harness default since "
        f"24/09/2026 - with each trial's workspace bind-mounted; set either to change it"
    )


def _write_execution_manifest(
    ledger: Mapping[str, Any], extra: Mapping[str, Any], settings: Any = None
) -> None:
    """Record which trial produced this execution's artifacts directory. Never raises.

    `settings` is the trial's resolved `Settings`, for the one provider fact only arm X has
    in-process (`aws_region` as `Settings.from_env` resolved it); read with `getattr` so a
    stand-in costs the field and never the manifest.

    **The directory name is not enough to identify a trial.** `new_run` names it
    `<ddmmyyyy>T<hhmm>_<task-id>` and refuses to reuse one, so a collision takes `-2`,
    `-3`, ... - and minute resolution plus a task id collides routinely here: `--dry-run`
    and a `blocked` arm X both return in seconds, so five trials of one task can share a
    minute. Nothing in `...-3/` then says whether it was trial 3, and the mapping from
    handoff prompts back to the journal entry that scored them is lost.

    Written from the ledger the run wrote plus the facts only the harness knows (arm,
    trial, layout, the resolved model, the harness's own run id), for the same reason
    `run_arm_x` prices tokens off `models_by_role`: the run's own record beats re-deriving
    anything later. Wrapped so a manifest cannot lose a paid trial - it is written after
    `new_run` and before the graph is driven, so an interrupted trial still leaves one.
    """
    try:
        root = Path(str(ledger["artifacts_dir"]))
        payload = {
            **extra,
            "run_id": ledger.get("run_id", ""),
            "started_at": ledger.get("started_at"),
            "artifacts_dir": str(root),
            "aa_run_dir": ledger.get("run_dir", ""),
            # Recorded so the directory says whether it holds an implementation or only a plan.
            # `developer/` is absent either way when nothing was written, and the difference
            # between "wrote no code" and "was not allowed to" is not otherwise recoverable here.
            "implement_code": ledger.get("implement_code"),
            # The per-role model ids the run itself resolved. `model` in `extra` is what the
            # harness asked for and may be absent; this is what ran.
            "models_by_role": ledger.get("models_by_role") or {},
            # Where the traffic went, recorded never pinned. `provider_provenance`
            # reads `os.environ` - deliberately the same source as the benchmark's
            # `CLAUDE_CODE_USE_BEDROCK` row, so the two records cannot disagree about the box.
            "provider": {
                **provider_provenance(os.environ, extra.get("model") or None),
                "settings_aws_region": getattr(settings, "aws_region", None),
            },
        }
        root.mkdir(parents=True, exist_ok=True)
        (root / "execution.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print(
            f"artifacts: execution.json not written ({type(exc).__name__}: {exc})", file=sys.stderr
        )


def _write_halt(ledger: dict[str, Any], exc: BaseException) -> None:
    """Give a failed arm-X trial the `HALT.md` the product would have written. Never raises.

    The pipeline's hard floor is that a run ends in `status.md` or `HALT.md` with no silent third
    outcome. `cli._drive_or_halt` discharges the floor for every caller that goes through
    `run_pipeline`; this harness drives `drive()` directly, because `run_pipeline` discards the
    `GraphResult`, which is the only place a token count survives (see `run_arm_x`'s docstring), so
    it writes the halt itself with the product's own `write_pipeline_halt`.

    Wrapped like `_write_execution_manifest`, and for the same reason: a run directory that cannot
    explain itself is bad, and losing a paid trial to a failed write about a failure is worse.

    **A `TimeoutError` takes the other writer.** On this path a `TimeoutError` is always *this
    harness's own* `asyncio.wait_for` cap firing - nothing else here raises one - and a trial the
    harness stopped is a cancellation (`RUN_CANCELLED`), not a pipeline error, so
    `write_cancellation_halt` writes it. That writer **declines** when a terminal artifact already
    exists - a cap firing after `status.md` landed puts no second terminal document beside a true
    report - and it records the cancellation in `trace.jsonl` on every outcome, so a declined write
    is still on the record. It does not change the journal: the trial is still `status: "timeout"`
    with `exceeded Ns`, which is the harness's own account of the same event.
    """
    try:
        from autonomous_agent.nodes.terminal import write_cancellation_halt, write_pipeline_halt

        if isinstance(exc, TimeoutError):
            write_cancellation_halt(ledger, exc)
            return
        write_pipeline_halt(ledger, exc)
    except Exception as write_exc:  # noqa: BLE001
        print(
            f"arm x: HALT.md not written ({type(write_exc).__name__}: {write_exc}); "
            f"the failure itself is journalled as the trial's reason",
            file=sys.stderr,
        )


def sandbox_provenance(settings: Any, sandbox: Any) -> str:
    """Which of the three container shapes this trial actually got.

    Derived from the handle the session yielded rather than from the configuration alone, because
    the two can disagree: `--no-sandbox` waives a container that `AA_SANDBOX_IMAGE` would otherwise
    have created, and no handle means no container whatever the environment says. Configuration only
    decides between the two shapes that *do* have one, and it decides it the same way
    `roles/sandbox.py` does - an attached container wins over an image.

    `getattr` rather than attribute access so a `Settings` without the field, or a stand-in,
    degrades to `mounted` instead of raising inside a paid trial's bookkeeping.
    """
    if sandbox is None:
        # The roles ran as AgentCore sessions - no handle on this side either; read before the
        # contained-roles flag such a trial also carries.
        if getattr(settings, "agent_backend", "docker") == BACKEND_AGENTCORE:
            return SANDBOX_AGENTCORE
        # No host handle because the Executer's shell ran inside its own image.
        if getattr(settings, "contained_roles", False):
            return SANDBOX_CONTAINED
        return SANDBOX_NONE
    if getattr(settings, "sandbox_container", None):
        return SANDBOX_ATTACHED
    return SANDBOX_MOUNTED


def _sandbox_lifecycle(
    settings: Any, ledger: Mapping[str, Any], *, required: bool = True
) -> AbstractContextManager[Any]:
    """The Executer's container as a context manager, scoped to one trial.

    One line, and the **only** place this harness spells the lifecycle's signature - deliberately
    the same shape as `cli._sandbox_lifecycle`, which is the product's own. It is also the seam the
    tests replace, which is what keeps a suite that exercises an implementing arm-X trial hermetic:
    no image, no daemon, no `docker`.

    Both arguments come from the ledger and neither is optional. The **workspace** is what gets
    bind-mounted, and here it is the trial's corpus worktree rather than `runs/<id>/workspace`,
    because `run_arm_x` repoints `ledger["workspace"]` at the worktree so the Developer can edit the
    corpus at all. The **run id** only names the container, but passing it matters more here than in
    the product: `sandbox_session` otherwise names the container after the workspace's *parent*
    directory, which is the run id for a workspace `new_run` built and `wt-x-3`'s parent for this
    harness's.

    Imported late for the same reason `run_arm_x` imports everything late: `roles/sandbox.py`
    reaches a container runtime, and a machine set up to run arm B alone must not need it.
    """
    from autonomous_agent.roles.sandbox import sandbox_session

    return sandbox_session(
        settings,
        Path(str(ledger["workspace"])),
        run_id=str(ledger.get("run_id") or ""),
        required=required,
    )


def _close_sandbox(session: AbstractContextManager[Any], exc: BaseException | None) -> None:
    """Remove the container, and never let that cost the trial.

    **A container that cannot be removed is a cleanup problem; a trial that has been paid for is
    money.** By the time this runs the arm has finished, its diff is about to be captured and its
    row is about to be journalled, so an exception escaping here would propagate through
    `run_trial` to `main` and abort the loop - losing this trial *and* every remaining trial of a
    paid run. That is the same reasoning `token_log_line` is wrapped in inside `main()`, and the
    same one `_write_execution_manifest` and `_write_halt` already state.

    Swallowed but **reported**: a leaked container has to be reaped by hand, and an operator who is
    not told is the operator who finds out from `docker ps` a week later. The exception in flight is
    handed to the session so it can see that the trial failed; a `True` return is not honoured,
    because cleanup may not suppress the failure the trial is about to be journalled with.
    """
    try:
        if exc is None:
            session.__exit__(None, None, None)
        else:
            session.__exit__(type(exc), exc, exc.__traceback__)
    # Deliberately broad and deliberately terminal - see the docstring.
    except Exception as failure:  # noqa: BLE001
        print(
            f"sandbox: container NOT removed ({type(failure).__name__}: {failure}); remove it by "
            f"hand - the trial itself is unaffected and is journalled as it stands",
            file=sys.stderr,
        )


@contextlib.contextmanager
def arm_x_sandbox(
    settings: Any,
    ledger: Mapping[str, Any],
    *,
    required: bool = True,
    lifecycle: Callable[..., AbstractContextManager[Any]] | None = None,
) -> Iterator[Any]:
    """Own the Executer's container for exactly as long as one arm-X trial needs it.

    Yields the sandbox handle to pass to `build_roles(sandbox=...)`, or `None` when this trial is to
    have no container. **`cli.py` owns this for a normal run and this harness does not go through
    `cli.py`** - it drives `drive()` directly to keep the `GraphResult`, which is the only place a
    token count survives - so it owns the lifetime here, exactly as `_write_halt` does for `HALT.md`.
    Without a handle `build_roles` falls back to attach-only and arm X's Executer would build the
    container's contents rather than the trial's workspace.

    Two branches produce no container at all, both decided *before* the lifecycle is constructed:

    * **`required=False`, i.e. `--no-sandbox`.** No container, an Executer that cannot run a
      command, scoring unaffected because the harness runs the tests itself. Checked first, so an
      `AA_SANDBOX_IMAGE` left in the operator's shell cannot quietly start one for a run that asked
      for none.
    * **A plan-only trial.** No Executer is built and the graph has no build stage, so a container
      would be created, paid for and removed with nothing ever run inside it. `run_arm_x` forces
      `AA_IMPLEMENT_CODE` on, so this is belt and braces - but it is the same branch from the same
      setting that `graph.py`, `build_roles` and `cli._run_sandbox` all take.

    Creation failures are **not** caught: a missing daemon or an unbuildable image is an operator
    error, it surfaces before any model call, and `main`'s preflight is what stops a run reaching
    one. Only teardown is allowed to fail quietly - see `_close_sandbox`.
    """
    if not required or not getattr(settings, "implement_code", True):
        yield None
        return
    if getattr(settings, "contained_roles", False):
        # The Executer's shell runs inside its
        # own image (`aa-executer`, the workspace mounted by the product's dispatcher), so this
        # harness creates no Executer container either - `cli._run_sandbox` makes the same choice.
        yield None
        return
    make = lifecycle if lifecycle is not None else _sandbox_lifecycle
    session = make(settings, ledger, required=required)
    sandbox = session.__enter__()
    try:
        yield sandbox
    except BaseException as exc:
        _close_sandbox(session, exc)
        raise
    else:
        _close_sandbox(session, None)


def run_arm_x(
    task: Task,
    run_id: str,
    runs_dir: Path,
    worktree: Path,
    timeout_s: int,
    *,
    artifacts_dir: Path,
    manifest_extra: Mapping[str, Any] | None = None,
    prompt_suffix: str = "",
    require_sandbox: bool = True,
    extra_developer_tools: Sequence[Any] = (),
    sandbox_lifecycle: Callable[..., AbstractContextManager[Any]] | None = None,
    harvested_usage: Callable[[dict[str, Any]], dict[str, dict[str, int]]] | None = None,
    runtime: str | None = None,
    image: str | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    env: Mapping[str, str] | None = None,
    backend: str | None = None,
    invocation_id: str | None = None,
    toolchain: str = "maven",
    estate_source: str | None = None,
    estate: Path | None = None,
    contained_roles: bool | None = None,
    workspace_origin: Mapping[str, Any] | None = None,
    diff_origin: Mapping[str, Any] | None = None,
    explicit_cap: bool = True,
    m2_overrides: Mapping[str, str] | None = None,
) -> tuple[Metrics, dict[str, Any], str, str, str, dict[str, Any]]:
    """One arm-X trial: the pipeline, driven in process.

    `workspace_origin` - the
    corpus root, the pin and the origin patch(es) a session materialises the tree from - is recorded
    as `ledger[LEDGER_ORIGIN_KEY]` beside `workspace` when given; the AgentCore dispatcher reads it to
    hand every building session an `origin`. Left `None`, the ledger carries no origin.

    `toolchain` is the run's (`Gate.toolchain`,
    handed down by both trial loops) - written into the trial's `Settings` as `AA_TOOLCHAIN` with the
    toolchain's gate image as the default sandbox and its cache (`m2/` as `AA_MAVEN_CACHE_DIR` for
    maven, `npm/` as `AA_NPM_CACHE_DIR` for node) for a contained arm X, and put on the run container's
    `PATH` (`container_path`: `/opt/node24/bin` first for node). The default is `maven`.

    Returns ``(metrics, ledger, status, reason, sandbox, usage_audit)``.

    ``sandbox`` is which container shape the Executer got - see `sandbox_provenance` and the
    `SANDBOX_*` constants. It is returned rather than inferred by the caller because only this
    function resolves the trial's `Settings`, and only it sees whether the session yielded a handle.

    ``usage_audit`` is returned for the same kind of reason and is the one thing here a caller
    could not recompute: it holds the ``GraphResult``'s token counts beside the harvested ones,
    and the ``GraphResult`` is discarded when this function returns (`_usage_audit`). ``{}`` when
    the trial stopped before there was anything to audit, which is the `blocked` path.
    ``harvested_usage`` is the injected seam for the harvest itself - `activity.usage_by_role` by
    default.

    **The trial runs with implementation enabled**, which the product does not do by default - see
    ``arm_x_settings``. A plan-only arm X has no diff, and every score here is diff-derived.

    **The Executer's container is created here and outlives the graph** (`arm_x_sandbox`). The
    product creates one per run with the run workspace bind-mounted, and `cli.py`
    owns that lifetime; this function bypasses `cli.py` and therefore owns it instead.
    ``sandbox_lifecycle`` is the injected seam for that, so a test can exercise
    an implementing trial with no image and no daemon.

    ``artifacts_dir`` is required and keyword-only, not defaulted: the pipeline's own default is
    one absolute machine-wide directory outside the checkout, so a defaulting harness would drop
    this trial's handoff record into a directory shared with every other trial and every other
    run, unlinked from the run it belongs to. The harness must state where it goes, per trial.
    ``manifest_extra`` carries the facts the pipeline has no name for - arm, trial, layout,
    model, the harness run id - into ``execution.json``.

    ``extra_developer_tools`` is empty for the mono layout, which is the shipped tool surface. The
    multirepo layout passes a clone tool (``arm_x_tools.build_clone_tool``), because reading a peer
    repository costs a clone there and the pipeline ships with no way to pay it; arm B is given
    ``Bash`` for the same reason. Any report over a multirepo run must say arm X was a variant of the
    product, exactly as the ``--no-sandbox`` deviation is disclosed.

    Driven through ``drive`` rather than ``run_pipeline`` for one reason: the
    latter discards the ``GraphResult``, which is the only place any token count
    survives. ``preflight`` is also bypassed - not to skip the check but because
    it cannot pass against the real server (it matches content blocks on a
    ``type`` key the SDK does not send, and expects a dict where a JSON array
    arrives). The harness performs the equivalent check itself, below.
    """
    from autonomous_agent.cli import console_respond, drive
    from autonomous_agent.graph import build_graph
    from autonomous_agent.grounding.lorekeeper import lorekeeper_client, tool_name_of
    from autonomous_agent.ledger import new_run, write_prompt_document
    from autonomous_agent.roles.factory import build_roles
    from autonomous_agent.triggers.base import Seed

    # The overrides are `arm_x_settings`'s; the trial's cap rides along so the graph budget is
    # the cap minus the allowance.
    # One run container per trial, created here, before any model call,
    # **when the caller names a runtime**. `wt-x-1` is its `/workspace`, the trial's seeded caches
    # ride under the agent home, there is no config dir; its name goes to the pipeline as
    # `AA_SANDBOX_CONTAINER` so the Executer attaches, and the harness `bash` tool `exec`s into it.
    # `runtime=None` is the uncontained shape - the host shell in the worktree, which `--no-sandbox`
    # documents; the dispatcher (`run_trial`)
    # is where a missing runtime on a containerised trial is refused (`arm_x_runtime`), so the
    # production path never reaches here uncontained by accident. The container is named after the
    # harness run directory and the trial slug, as the agent arms' are, so two trials never collide.
    run = runner if runner is not None else run_launch  # with the launch environment
    run_container: str | None = None
    # Under the agentcore backend there is
    # no docker in the session - no run container, no runtime, no image check; the roles run as sessions
    # through the product's `AgentCoreDispatcher` (`AA_AGENT_BACKEND=agentcore` in the settings below).
    agentcore = backend == BACKEND_AGENTCORE
    rt: str | None = None if agentcore else (runtime if require_sandbox else None)
    environ = os.environ if env is None else env
    # Contained roles: with the product's switch on
    # and a runtime to run under, every role runs in its own container through the product's own
    # dispatcher, so the harness creates **no run container** and names no `AA_SANDBOX_CONTAINER`; the
    # images are checked before any spend (`cli.images_preflight`), and the dispatcher's sweep is the
    # trial's last act. `--no-sandbox` (no runtime) waives containment too, as it waives every
    # container, and says so through the settings it resolves (`contained=False`).
    # `contained_roles` is the caller's word when given - the multirepo trial says
    # `False`, because the product's role containers mount no estate; `None` is the environment's request.
    roles_contained = (
        contained_roles_requested(environ) if contained_roles is None else contained_roles
    )
    contained_x = agentcore or (rt is not None and roles_contained)
    # The trial's seeded caches (`cache-x-1/`) exist under both container shapes:
    # the run container mounts them itself; a contained arm X hands the
    # product `AA_MAVEN_CACHE_DIR=<cache>/m2` (`arm_x_settings(maven_cache_dir=)`), and the dispatcher
    # mounts it into the Executer's and the preflight's containers, so a contained build downloads
    # nothing the cache holds.
    #
    # Under agentcore arm X makes **no**
    # per-trial copy - `cache-x-1/` is not seeded. The sessions are handed `<baseline>/m2`, the EFS
    # snapshot in place (`AA_ARM_CACHE_BASELINE=<root>/m2/current`, named by the orchestrator), which
    # Maven 3.9 reads as a chained local repository (`-Dmaven.repo.local.tail`) without copying
    # the snapshot over EFS per run; no baseline hands `None` and the sessions stay online.
    cache = (
        seed_trial_cache(baseline_dir(environ), arm_cache_dir(worktree), m2_overrides=m2_overrides)
        if rt is not None
        else None
    )
    snapshot = baseline_dir(environ) if agentcore else None
    if rt is not None and not contained_x:
        assert cache is not None
        # The multirepo estate's bare mirrors, read-only at `CONTAINER_ESTATE`,
        # so the shells clone a peer with the file protocol; `None` everywhere else.
        mounts = ArmMounts(
            worktree=worktree, config_dir=None, caches=tuple(cache_mounts(cache)), estate=estate
        )
        run_container = container_name(worktree.parent.name, trial_slug(worktree))
        created = run(
            container_run_argv(
                runtime=rt,
                image=image or arm_image(environ),
                name=run_container,
                run_id=run_id,
                mounts=mounts,
                env=container_env(
                    credentials=None,
                    region=provider_region(environ),
                    model_id=DEFAULT_MODEL_ID,
                    toolchain=toolchain,
                ),
                keep_alive=True,
            ),
            capture_output=True,
            text=True,
            timeout=_RUN_CONTAINER_CREATE_TIMEOUT_S,
            check=False,
        )
        if created.returncode != 0:
            raise ContainerRuntimeUnavailable(
                f"[{task.id}] could not create arm X's run container {run_container}: "
                f"{(created.stderr or '')[-2000:]}"
            )
    # The cache the product is handed is the toolchain's - the Maven repository
    # (snapshot or trial copy) under maven, the trial's `npm/` under node (no snapshot: installs stay
    # online, and the orchestrator names no baseline for a Node corpus); never both.
    settings = arm_x_settings(
        runs_dir,
        artifacts_dir,
        cap_s=timeout_s,
        sandbox_container=run_container,
        contained=contained_x if (rt is not None or agentcore) else False,
        maven_cache_dir=(
            (
                snapshot / "m2"
                if (agentcore and snapshot is not None)
                else cache.m2 if (contained_x and cache is not None) else None
            )
            if toolchain == "maven"
            else None
        ),
        # The keywords travel only when a backend was named or the toolchain is not maven, so a docker
        # Maven trial's call - and every stand-in `arm_x_settings` a test injects - carries neither.
        **_backend_keyword(backend),
        **_toolchain_keywords(
            toolchain, cache.npm if (contained_x and cache is not None) else None
        ),
        # Only when set.
        **_estate_source_keyword(estate_source),
        # Only for an estate on this host, wherever the trial knows one - with or without a run
        # container.
        **_estate_names_keyword(estate, runs_dir),
        **explicit_cap_forward(explicit_cap),
        # AgentCore sessions only, and only when non-empty - docker's trial
        # cache is the session's `.m2` and already holds them (`seed_trial_cache` above).
        **_maven_overrides_keyword(m2_overrides if agentcore and toolchain == "maven" else None),
    )
    if contained_x and not agentcore:
        from autonomous_agent.cli import images_preflight

        images_preflight(
            settings,
            runtime=rt,
            runner=lambda argv: run(argv, capture_output=True, text=True, check=False).returncode,
        )
    client = lorekeeper_client(settings)
    # The other MCP servers: the same set the agent arms receive as `mcp-other.json`,
    # opened here for the trial and handed to every role, so `X ÷ B` keeps one tool surface.
    others = other_mcp_clients(servers_of_arm(other_mcp_servers(), PIPELINE_ARM), os.environ)

    started = time.time()
    with client, contextlib.ExitStack() as other_stack:
        if run_container is not None and rt is not None:
            # Removed on every exit path - the stack unwinds after the Executer's session closed.
            other_stack.callback(_kill_container, run, rt, run_container, task.id)
        for other in others:
            other_stack.enter_context(other)
        # The comparison is `lorekeeper_advertisement_refusal`, shared with the pre-spend
        # preflight so the two cannot drift. Kept per trial even though the preflight
        # already ran it once: a server can die mid-run. The check lists the tools
        # itself; `build_roles` needs them too, so they are fetched once more below - one extra
        # stdio round trip against a multi-minute trial, paid for keeping the shared check whole.
        reason = lorekeeper_advertisement_refusal(client)
        if reason:
            # Assigned rather than returned as a bare literal so that **every** status this module
            # produces reaches the journal through a local named `status`.
            status = "blocked"
            return (
                Metrics(wall_clock_s=time.time() - started),
                {},
                status,
                reason,
                # Nothing was created and nothing attached: the trial stopped before there was a
                # workspace to mount. `unrecorded`, not `none` - see the constants.
                SANDBOX_UNRECORDED,
                # No ledger, no roles, no model call: there is nothing to audit and no zero to
                # explain. `{}` is "no audit ran", exactly as it is for `counter_audit`.
                {},
            )
        # The second fetch the comment above pays for: the advertised tools, for `build_roles`.
        tools = client.list_tools_sync()
        # Already prefixed `mcp__<server>__<tool>` by the client; classed read-only like
        # Lorekeeper's - a remote server's `path`-shaped argument is a lookup key, not an access.
        other_tools = other_server_tools(others)

        # `task_id` and `started_at` are supplied because the pipeline cannot supply them.
        # It has no concept of a task - a CLI run is `cli-<sha1(prompt)[:8]>` - so only the
        # harness knows the task id that names the artifacts directory. And the trial's true
        # start is `started` above, taken before the MCP handshake: inside this trial's clock,
        # which `new_run`'s own `time.time()` would not be.
        ledger = new_run(settings, run_id, task_id=task.id, started_at=started)
        # Written now rather than after the graph, so an interrupted or timed-out trial still
        # leaves its artifacts directory identifiable.
        _write_execution_manifest(ledger, {"task_id": task.id, **(manifest_extra or {})}, settings)
        # Point the pipeline's jailed workspace at this trial's corpus worktree. Both
        # `build_roles` (which jails `file_editor`) and `nodes.workspace` (which verifies the
        # Developer's claimed paths) read this one key, so overriding it is what lets arm X edit
        # the corpus at all - its Guardrail refuses any path outside it. The empty directory
        # `new_run` created is left unused rather than deleted, because the ledger's own
        # artifacts sit beside it.
        ledger["workspace"] = str(worktree.resolve())
        if workspace_origin is not None:
            # Where a session rebuilds this tree from; a copy, never the caller's mapping.
            ledger[LEDGER_ORIGIN_KEY] = dict(workspace_origin)
        if diff_origin is not None:
            # The origin overlay's patch(es), which the pipeline's own diff leaves out.
            ledger[DIFF_ORIGIN_KEY] = dict(diff_origin)
        if agentcore:
            # The orchestrator invocation this trial belongs to - what `AgentCoreDispatcher`
            # scopes its sessions and memory under (`ledger.get("invocation_id") or run_id`).
            ledger["invocation_id"] = invocation_id or run_id

        status, reason = "ok", ""
        result: Any = None
        # **The container is created before the roles and removed after the graph**, and both halves
        # matter. Before, because the Executer is constructed *with* the sandbox and cannot be given
        # one afterwards; after, because a sandbox is a handle to a live container, so a block that
        # closed around `build_roles` alone would hand the Executer something already removed. What
        # gets bind-mounted is `ledger["workspace"]`, repointed just above at this trial's corpus
        # worktree - which is the whole point: unmounted, the Executer builds the image's contents
        # and `IntegrationReport.build_ok` says nothing about this trial. Two configurations create
        # nothing at all (`--no-sandbox`, and a plan-only trial); see `arm_x_sandbox`.
        with arm_x_sandbox(
            settings, ledger, required=require_sandbox, lifecycle=sandbox_lifecycle
        ) as sandbox:
            # Recorded from the handle rather than from the configuration, and recorded per trial:
            # it decides what `build_ok` means for this row of the journal.
            sandbox_kind = sandbox_provenance(settings, sandbox)
            # Every role is a graph node, so `RoleNodes` is passed to `build_graph` untouched;
            # the Developer's usage arrives like any other role's, and `developer_invocations` is
            # read off the execution order below.
            # The roles' tool surface matches the agent arms' - the whole Lorekeeper server (their
            # `mcp__lorekeeper` grant) and a scoped git-fetch tool. The scratch sits INSIDE the
            # worktree and git-excluded: beside it, the file_editor jail could not reach what
            # git_fetch landed; the exclude keeps it out of capture_diff and
            # touched_services, so a fetched repository never scores as authored work.
            parity_scratch = prepare_scratch(worktree)
            # The pipeline's own root-level documents
            # leave the score the same way the scratch does - excluded at capture - so the
            # Developer's instructed `tasks.md` (and any authority role's misplaced copy under
            # `authority_edits`) does not fail `no_new_service` as a product change. The
            # authoritative copies live in `aa-runs/`. `main` records the list in `run_meta.json`
            # once per run.
            exclude_pipeline_documents(worktree)
            # The roles get the agent arms' blanket shell, cwd at the worktree - so X and B
            # are compared on one tool surface.
            parity_bash = (
                build_bash_tool(
                    worktree,
                    exec_argv=functools.partial(
                        exec_argv, rt, run_container, timeout_s=BASH_TIMEOUT_S
                    ),
                    runner=run,
                )
                if run_container is not None and rt is not None
                else build_bash_tool(worktree)
            )
            # The surface arm X's roles are given is `[harness.arms.x]`.
            surface = arm_x_surface()
            harness_tools = {
                "git_fetch": lambda: build_git_fetch_tool(parity_scratch),
                "bash": lambda: parity_bash,
            }
            unknown = sorted(set(surface["extra_tools"]) - set(harness_tools))
            if unknown:
                raise ValueError(
                    f"[harness.arms.x] extra_tools names {', '.join(unknown)}; the harness builds "
                    f"{', '.join(sorted(harness_tools))}"
                )
            roles = build_roles(
                settings,
                lorekeeper_tools=tools,
                ledger=ledger,
                require_sandbox=require_sandbox,
                # The container itself. Absent, `build_roles` falls back to attaching to whatever
                # `AA_SANDBOX_CONTAINER` names.
                sandbox=sandbox,
                extra_developer_tools=extra_developer_tools,
                lorekeeper_full_scope=surface["lorekeeper_full_scope"],
                extra_role_tools=[
                    *(harness_tools[name]() for name in surface["extra_tools"]),
                    *other_tools,
                ],
                extra_read_only_tools=[tool_name_of(t) for t in other_tools],
                # The same rule arm B carries as `--append-system-prompt`, so the two
                # grounded arms are told the same words; the shipped product's prompts are untouched.
                system_prompt_preamble=surface["system_prompt_preamble"],
                # The acceptEdits parity: every host-side role
                # edits through a workspace-jailed file_editor, as the agent arms edit inside
                # their worktree under --permission-mode acceptEdits.
                authority_edits=surface["authority_edits"],
                # A jail refusal cancels the call with its message
                # (the model retries) instead of ending the run - the CLI arms' acceptEdits
                # denial semantics.
                soft_guardrails=surface["soft_guardrails"],
            )
            if getattr(roles, "dispatcher", None) is not None:
                # Contained roles: nothing this trial launched outlives it.
                from autonomous_agent.cli import sweep_containers

                other_stack.callback(sweep_containers, roles)
            graph = build_graph(roles, ledger, settings)
            # Verbatim, exactly as arm B receives it: the task's prompt and the layout's
            # working-environment block (`prompt_suffix` - the multirepo preamble, or
            # the mono listing), so neither arm is told anything the other is not.
            seed = Seed(prompt=task.prompt + prompt_suffix, source="cli", reference=run_id)
            # Persisted here because this harness drives `drive()` rather than
            # `run_pipeline`, which is what would otherwise write it: a run directory that
            # does not record what was asked cannot be audited.
            (Path(ledger["run_dir"]) / "seed.json").write_text(
                json.dumps({"prompt": seed.prompt, "source": seed.source, "reference": run_id}),
                encoding="utf-8",
            )
            # `prompt.md`, for the same reason and from the same seed: the product writes
            # it in `run_pipeline`, which this harness does not use. `appended` lets the
            # document say where the task's own text stops and this harness's environment
            # preamble begins - only the harness knows, and `prompt_document` refuses to guess.
            write_prompt_document(
                ledger,
                seed.prompt,
                source=seed.source,
                reference=run_id,
                appended=prompt_suffix,
            )

            async def _drive_with_preflight() -> Any:
                # The test preflight: started on the
                # running loop right before the graph, as `cli.run_pipeline` starts it, so arm X's
                # baseline is measured beside the Business Agent. A stub `roles` is a no-op.
                from autonomous_agent.nodes.test_preflight import start_test_preflight

                start_test_preflight(roles)
                return await drive(graph, seed.prompt, ledger, console_respond)

            try:
                # The drive is also cancelled when the run is stopped
                # (`RUN_STOP`, an agent arm that ended with an API error before its first turn) -
                # the cancellation the cap uses, journalled `error` with the stop's reason.
                result = asyncio.run(
                    asyncio.wait_for(
                        drive_unless_stopped(_drive_with_preflight(), RUN_STOP), timeout_s
                    )
                )
            except TimeoutError:
                status, reason = "timeout", f"exceeded {timeout_s}s"
                _write_halt(
                    ledger, TimeoutError(f"the harness stopped this trial after {timeout_s}s")
                )
            except RunStopped as exc:
                status, reason = "error", stopped_reason(str(exc))
                _write_halt(ledger, exc)
            # Deliberately broad: a run that crashes is a measurement about arm X, so
            # it is journalled as `error` with its exception rather than taking the
            # harness down and losing the trials already paid for. Caught **inside** the
            # container's block, so a failed trial leaves the same teardown path as a
            # successful one rather than propagating out of it.
            except Exception as exc:  # noqa: BLE001
                status, reason = "error", f"{type(exc).__name__}: {exc}"
                _write_halt(ledger, exc)

    elapsed = time.time() - started
    m = Metrics(wall_clock_s=elapsed)
    if result is not None:
        m.usage = usage_from_graph_result(result)
        # The ledger's per-label harvest splits the preflight's spend out of the
        # integration node's figure, so `by_role` names the three Developer assignments.
        m.usage.by_role = usage_by_role(result, harvest=ledger.get("usage_by_role"))
        m.node_order = node_order(result)
    # Usage rides the same path as the behavioural counters: both are read
    # here, after the `try/except`, from the ledger rather than from the `GraphResult` -
    # because a trial that raised or timed out has a ledger and no `GraphResult`.
    # The harvest is read on *every* trial, not only the failed ones, so that the two records can
    # be compared where both exist; it is used only where the graph produced nothing.
    graph_usage = m.usage if result is not None else None
    harvest_usage, harvest_detail = _harvested_usage(ledger, harvested_usage)
    # **The `GraphResult` is authoritative and the harvest never outranks it.** A completed trial
    # has a total; the harvest is a floor (every completed model call, missing whatever was in
    # flight), and `Usage.token_source` is what keeps the two distinguishable on disk.
    if result is None and harvest_usage is not None:
        m.usage = harvest_usage
    # Computed before the attribution below, deliberately: the audit compares what the two
    # instruments measured, and `attribute_to_configured_model` adds a *priced* view of the figure
    # already chosen. Installing the harvest first is what lets that pricing apply to it at all -
    # a crashed trial's floor is priceable per role.
    usage_audit = _usage_audit(
        graph_usage,
        harvest_usage,
        detail=harvest_detail,
        source=getattr(m.usage, "token_source", ""),
        # The per-role records, so a disagreement names its rows.
        graph_by_role=m.usage.by_role if result is not None else None,
        harvest_by_role=getattr(harvest_usage, "by_role", None),
    )
    # Which model each role actually ran, taken from the ledger the run wrote rather than from
    # `Settings` here: the ledger is the run's own record, so a trial re-summarised later is
    # priced against the configuration it ran under and not against whatever the config file
    # says by then. Applied even when `result is None` - a timed-out or crashed trial still
    # spent tokens on a known model, and dropping the provenance is how a figure becomes
    # unattributable.
    #
    # **`models_by_role` is keyed on the bare role and `usage.by_role` may not be.** An
    # instance of a role that fanned out records under `config.role_label(role, slice)`, so the two
    # sides of this lookup can disagree - and an entry that resolves to nothing is *dropped*.
    # `attribute_to_configured_model` folds through `config.role_family` for exactly that: the flat
    # counters are summed by `usage_from_role_harvest` whatever the keys are, and
    # the per-instance split stays in the journal.
    configured = ledger.get("models_by_role")
    if isinstance(configured, dict) and configured:
        attribute_to_configured_model(m.usage, {str(k): str(v) for k, v in configured.items()})
    # Read from the execution order: the Developer is
    # one graph node, and what is worth measuring is that it ran **once**. 0 means the run
    # halted before it; >1 would mean the graph revisited a node, which the shape forbids and
    # which would inflate the flat graph-level token counters (see `usage_from_graph_result`).
    m.developer_invocations = sum(1 for node in m.node_order if node == "developer")
    # The cross-check: the Developer's tokens
    # reach the graph result by the ordinary path, so a run that invoked it and billed nothing
    # is recorded as partial rather than read as a cheap arm X.
    if m.developer_invocations and m.usage.billed_tokens == 0:
        m.usage.partial = True
        m.usage.unaccounted_invocations = m.developer_invocations
    # **No `GraphResult` survives a timeout or a crash, so nothing the graph measured is here.**
    # The figure above is then the harvested floor, and the flag is
    # unconditional: `usage_from_role_harvest` already sets it, and it must also hold on the path
    # where the harvest itself was unavailable and the zero really is all there is. The invocation
    # count is unknown here, so this records "floor" without inventing a number for it.
    elif result is None:
        m.usage.partial = True
    # Behavioural counters, so arm X reports what arm B reports rather than a zero that reads
    # as "the pipeline used no tools". `parse_stream` derives arm B's from its transcript; arm X
    # has none, so `RoleActivityRecorder` counts them per role into the ledger and this flattens
    # them. See `autonomous_agent/activity.py` for why `denied_tool_calls` is a subtraction.
    activity = activity_totals(ledger)
    m.tool_calls = activity.get("tool_calls", 0)
    m.denied_tool_calls = activity.get("denied_tool_calls", 0)
    m.mcp_calls_executed = activity.get("mcp_calls_executed", 0)
    m.mcp_calls_failed = activity.get("mcp_calls_failed", 0)
    m.turns = activity.get("turns", 0)
    # Arm X's structure, read from the ledger the run itself wrote rather than from the
    # artifacts on disk: the ledger is the run's own record and survives a halt, and `design.md`
    # / `tasks.md` are the roles' narration of the same facts. `stories_planned` comes from
    # the story list itself.
    m.stories_planned = len(ledger.get("story_ids") or [])
    m.tasks_planned = len(ledger.get("task_ids") or [])
    # The run's own record of whether it was allowed to write code, not the harness's intention:
    # `run_arm_x` forces `AA_IMPLEMENT_CODE` on, and reading the ledger back is what would catch
    # that having failed to take effect. `None` if the key is missing, which is a ledger this
    # harness did not produce - not a claim that the run planned only.
    recorded_implement = ledger.get("implement_code")
    m.implement_code = bool(recorded_implement) if recorded_implement is not None else None
    # The opposite provenance to the line above, deliberately: the harness's own `Settings`, because
    # the product records this setting nowhere. `ledger["developer_fan_out"]` is written only when a
    # fan-out runs, so reading the ledger would make "off" and "on but lost before it recorded"
    # the same answer - and telling those apart is the entire point of a control arm.
    m.fan_out_developers = bool(settings.fan_out_developers)
    m.guidance_by_role = _guidance_by_role(ledger)
    # **A halt is not a completion.** `status` is set to "ok" before the graph is invoked, and a
    # run that refused at a gate returns normally - so without the checks below it would be
    # journalled `ok` and *scored*, with no `status.md`, no `tasks.md` and usually no code.
    #
    # **Both checks are gated on `status == "ok"`.** `_write_halt`
    # puts a `HALT.md` in this directory on the timeout path and on the error path, so an
    # ungated detector would relabel every timeout and every crash. `GraphResult.status` alone is
    # no substitute for the directory check: `escalate` is a `FunctionNode` that *returns*
    # `{"halted": True, ...}`, so the graph reports `COMPLETED` for the gate-routed reasons.
    #
    # **The graph check comes first.** The product's own graph budget does not raise -
    # `set_execution_timeout` makes
    # `should_continue` fail, and `_execute_graph` sets `Status.FAILED` and *returns* - so a run that
    # exhausted it reaches this line with no exception, `status` still `"ok"`, and neither terminal
    # document in its run directory. `_halt_verdict` reads the **directory** and correctly calls that "not
    # a halt"; only the `GraphResult` says anything (`_incomplete_graph_verdict`).
    #
    # Once `status` is no longer `"ok"` the directory
    # check below is skipped, so the two instruments can never both fire on one trial and neither can
    # relabel the other's finding. A gate refusal leaves the graph `COMPLETED`, so the graph check does
    # not fire on it and `_halt_verdict` still runs.
    #
    # **`result is not None` is a second gate and not redundant.** The crash and timeout
    # paths leave it `None` and both have already set a status - but
    # `graph_outcome(None)` answers `unexpected_status`, i.e. "not completed", so an ungated check would
    # journal `graph_not_completed` for a trial whose graph result this harness never held.
    if status == "ok" and result is not None:
        stopped, stop_reason = _incomplete_graph_verdict(
            ledger,
            result,
            # The budget the product declared for *this* trial, read off the trial's own `Settings`
            # exactly as `cli.run_pipeline` reads it, so the halt and the journal quote the number an
            # operator would change. `getattr` because nothing in this block may raise and
            # `arm_x_settings` is a seam a test replaces.
            getattr(settings, "execution_timeout_seconds", None),
        )
        if stopped:
            status, reason = stopped, stop_reason
    if status == "ok":
        halted, halt_reason = _halt_verdict(ledger)
        if halted:
            status, reason = halted, halt_reason
    return m, dict(ledger), status, reason, sandbox_kind, usage_audit


#: Where an authoring role's document guidance came from, in `Metrics.guidance_by_role`'s
#: vocabulary. `grounding/guidance.py` requires every authoring role to search Lorekeeper first
#: and to fall back to a checked-in steering file only when that search finds nothing specific -
#: so which of the two happened is a fact about grounding, which is what this harness holds
#: constant across the arms and therefore has to be able to see.
GUIDANCE_LOREKEEPER = "lorekeeper"
GUIDANCE_FALLBACK = "steering-file"
#: A guidance event that reached the trace without saying which. Distinct from a role being
#: absent from the mapping, which means it never reached its gate at all.
GUIDANCE_UNRECORDED = "unrecorded"


def _guidance_by_role(ledger: Mapping[str, Any]) -> dict[str, str]:
    """`{role: where its guidance came from}`, joined from the run's own trace log.

    The `node: "guidance"` events are written by `grounding.guidance.record_guidance`, from the
    deterministic gate that validated the role's artifact rather than by the role itself - so
    this is the gate's record of the role's report, which is the same discipline as reading
    traceability from the trace instead of from a document.

    **Never raises, and never fabricates an entry.** It runs after a paid trial, so an
    unreadable or half-written trace costs this one descriptive metric and nothing else; and a
    role that never reached its gate is simply absent, because "no guidance recorded" and "fell
    back to the steering file" are different findings and a default would merge them.

    **The role is kept exactly as recorded.** A labelled instance (`developer[S1]`) is not folded into
    its role here, so every label the trace carries is visible - unlike `nodes/terminal.py`'s provenance
    table, which has one row per authoring role and folds an instance into its role. The journal can
    therefore name an instance the run report names only by its role, and neither is wrong.
    """
    out: dict[str, str] = {}
    try:
        path = Path(str(ledger["run_dir"])) / "trace.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
    except KeyError, OSError, TypeError, ValueError:
        return out
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("node") != "guidance":
            continue
        role = str(event.get("role") or "")
        if not role:
            continue
        used = event.get("fallback_used")
        out[role] = (
            GUIDANCE_UNRECORDED
            if used is None
            else (GUIDANCE_FALLBACK if used else GUIDANCE_LOREKEEPER)
        )
    return out


# --- did this trial halt? -----------------------------------------------------


def _escalate_halt_reason(ledger: Mapping[str, Any]) -> str:
    """The reason `escalate` recorded in this run's own trace log, or `""`. Never raises.

    Reads the trace the way `_guidance_by_role` does - same ledger-`Mapping` parameter, same torn-line
    tolerance, same refusal to fabricate. `autonomous_agent.ledger.read_trace` is not used: it raises
    `KeyError` on a ledger with no `run_dir` and `json.JSONDecodeError` on a torn final line, and this
    runs after a paid trial where nothing may raise.

    The event is `{"node": "escalate", "phase": "exit", "reason": ...}`, written by `build_escalate`
    beside the `HALT.md` it renders. The document is not read: the trace is the run's own record and
    the document is prose addressed to a human.

    Last event wins. `escalate` runs at most once per attempt - the graph is acyclic - so there is
    normally exactly one; on a resumed directory the last is the current attempt's.
    """
    try:
        path = Path(str(ledger["run_dir"])) / "trace.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
    except KeyError, OSError, TypeError, ValueError:
        return ""
    found = ""
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("node") != "escalate" or event.get("phase") != "exit":
            continue
        reason = event.get("reason")
        if isinstance(reason, str) and reason:
            found = reason
    return found


def _halt_verdict(ledger: Mapping[str, Any]) -> tuple[str, str]:
    """`(HALTED_STATUS, reason)` when this run's directory says the pipeline refused, else `("", "")`.

    **Called only where `run_arm_x`'s status is still `"ok"`** - see the call site for the timeout and
    crash paths that gate protects. Never raises: it runs after a paid trial, so a directory it cannot
    read costs the label and nothing else, and the trial is journalled as it stands.

    Four answers from `terminal_artifact_written`, the product's own check, which distinguishes every
    case that matters here and never raises:

    * **neither document** - not a halt: the run stopped for a reason nobody recorded, and no gate's
      refusal is invented for it.
    * **`status.md`** - a completion, which is the healthy shape.
    * **both** - a resumed directory, where the completion is the later of the two; an earlier attempt's
      refusal does not relabel a completion.
    * **the unknown sentinel** - the check could not look, which is a different claim from "did not
      halt". Reported on stderr and never converted into an outcome.

    Which leaves `HALT.md` alone, and then the reason is read from the trace. The six gate-routed
    reason constants are imported rather than spelled, so a rename in the product fails loudly here
    instead of leaving a detector that matches nothing. Two reasons it does not recognise still count as
    a halt, because the fact that decides the outcome is the directory - a halt document with no
    completion beside it - and not the label:

    * **an unreadable reason** (a torn final trace line, which is what a kill mid-write leaves) is named
      as not recorded rather than guessed at.
    * **a reason outside the six** can only be one of the four written at run level, on paths the
      caller's `status == "ok"` gate excludes. If one turns up here it is named in the journal rather
      than mapped onto one of the six.
    """
    try:
        from autonomous_agent.nodes.terminal import (
            BLOCKED_REQUIREMENTS,
            DESIGN_REJECTED,
            HALT_DOCUMENT,
            MALFORMED_PAYLOAD,
            NOTHING_IMPLEMENTED,
            PARTIAL_FAN_OUT,
            STATUS_DOCUMENT,
            TASKS_REJECTED,
            TERMINAL_ARTIFACT_UNKNOWN,
            terminal_artifact_written,
        )

        written = terminal_artifact_written(dict(ledger))
    # Broad and terminal: the product's call is documented as never raising, and a fault here must
    # not cost the paid trial.
    except Exception as exc:  # noqa: BLE001
        print(
            f"arm x: whether this trial halted could not be determined "
            f"({type(exc).__name__}: {exc}); it is journalled as it stands",
            file=sys.stderr,
        )
        return "", ""
    # The sentinel is checked first: it is a *string* that names neither document, so a test for
    # `HALT_DOCUMENT not in written` would match it and return the same "did not halt" as a genuinely
    # empty directory - the one thing it exists to be distinguishable from.
    if written == TERMINAL_ARTIFACT_UNKNOWN:
        print(
            f"arm x: whether this trial halted could not be determined - {written}; it is journalled "
            f"as it stands",
            file=sys.stderr,
        )
        return "", ""
    if written is None or STATUS_DOCUMENT in written or HALT_DOCUMENT not in written:
        return "", ""
    routed = (
        BLOCKED_REQUIREMENTS,
        DESIGN_REJECTED,
        MALFORMED_PAYLOAD,
        NOTHING_IMPLEMENTED,
        PARTIAL_FAN_OUT,
        TASKS_REJECTED,
    )
    name = _escalate_halt_reason(ledger)
    if not name:
        detail = "reason not recorded (no readable escalate event in this run's trace.jsonl)"
    elif name not in routed:
        detail = (
            f"{name} - which is not one of the {len(routed)} reasons this harness knows a gate to "
            f"route, so read {HALT_DOCUMENT} itself"
        )
    else:
        detail = name
    return HALTED_STATUS, f"the pipeline halted and wrote {HALT_DOCUMENT}: {detail}"


# --- ...and did the graph even finish? ----------------------------------------
#
# `_halt_verdict` above reads the run **directory**; this reads the `GraphResult`. Neither can see the
# other's case, so both run, in this order:
#
# * a **gate refusal** returns normally from `escalate` (a `FunctionNode` returning
#   `{"halted": True, ...}`), so the graph's status is `COMPLETED` and only the directory says anything;
# * the **product's own execution budget** does not raise - `GraphState.should_continue` fails,
#   `_execute_graph` sets `Status.FAILED` and *returns* - and the run directory it leaves holds
#   `ledger.json`, `seed.json` and `workspace/` with **neither terminal document**, so the directory
#   check reads it as "not a halt" and only the result object says anything.
#
# A slow trial takes this path: arm X's cap is the product's declared budget plus
# `ARM_X_OVERHEAD_ALLOWANCE_S`, so the product's clock fires first. Such a trial is not scored: it has
# no `status.md`, no `tasks.md` and usually no code.


def _incomplete_graph_reason(outcome: Any, *, written: str | None) -> str:
    """The journal's account of a graph that returned without completing. Never raises.

    Every figure here is one the `GraphOutcome` carried, and the sentence says which claims are
    **asserted** and which are **inferred**: a timed-out result is `status=FAILED, failed_nodes=0` and is
    indistinguishable, on the object alone, from a node-execution cap the product never sets. Strands
    logs `should_continue`'s `"Execution timed out: 3600s"` at debug level; it is on no attribute of the
    state and no field of the result. So "it timed out" is not claimed as a fact; the stop shape is, and
    the budget is offered as what this run's configuration implies. The one number that corroborates is
    the elapsed time against the declared budget, reported as two figures rather than folded into a
    verdict.

    `written` is what the product's halt writer returned, so the closing clause is worded from what
    **landed** rather than from what was attempted.
    """
    from autonomous_agent.nodes.terminal import (
        HALT_DOCUMENT,
        STOP_LIMIT,
        STOP_NODE_FAILURE,
        STOP_UNCLASSIFIED,
        STOP_UNEXPECTED_STATUS,
    )

    # Keyed on the product's own `stop` constants rather than on literals: a rename there fails here
    # rather than silently matching nothing.
    shapes = {
        STOP_LIMIT: (
            "asserted: it stopped at one of its own execution limits and no node reported FAILED; "
            "inferred: this run configures only the execution budget, so that is the limit it hit - "
            "the stop reason string is on no attribute of the result, Strands drops it"
        ),
        STOP_NODE_FAILURE: (
            "asserted: a node returned a FAILED result, which only a MultiAgentBase executor can do; "
            "inferred: nothing - the result names the failure"
        ),
        STOP_UNCLASSIFIED: (
            "asserted: the graph reported a failed status; inferred: nothing - the failed-node count "
            "was unreadable, so whether a node failed or a limit fired is not established"
        ),
        STOP_UNEXPECTED_STATUS: (
            "asserted: the status was neither completed nor failed, or could not be read; "
            "inferred: nothing - a status this harness has never seen is a finding, not a shape"
        ),
    }
    elapsed = (
        "not reported"
        if outcome.execution_time_ms is None
        else f"{outcome.execution_time_ms / 1000:.1f} s"
    )
    budget = "not recorded" if outcome.budget_s is None else f"{outcome.budget_s} s"
    failed = "not reported" if outcome.failed_count is None else str(outcome.failed_count)
    document = (
        f"{HALT_DOCUMENT} was written by the product's own writer"
        if written is not None
        else (
            f"no {HALT_DOCUMENT} landed - either it was declined because a terminal document was "
            f"already there, or the write itself failed; the run's trace.jsonl records which"
        )
    )
    return (
        f"the graph returned without completing and raised nothing: status {outcome.status!r}, "
        f"stop shape {outcome.stop!r} ({shapes.get(outcome.stop, 'no shape recorded')}), "
        f"{elapsed} of graph execution against the {budget} this run declared, "
        f"failed nodes: {failed}, executed: {', '.join(outcome.executed) or '(none)'}. "
        f"Nothing here is scored: there is no status.md and no tasks.md. {document}."
    )


def _incomplete_graph_verdict(
    ledger: dict[str, Any], result: Any, budget_s: int | None
) -> tuple[str, str]:
    """`(GRAPH_NOT_COMPLETED_STATUS, reason)` when the graph did not complete, else `("", "")`.

    **The decision is the product's, not this module's.** `terminal.graph_outcome` reads the result and
    `outcome.completed` is the comparison, the same two lines `cli._drive_or_halt` uses. Nothing here
    spells `"completed"`, and an unreadable status counts as not-completed, which is `graph_outcome`'s
    own rule: a false failure is recoverable and a false success is published.

    **It also writes the halt document**: this harness drives `drive()` rather than `run_pipeline` -
    the `GraphResult` is the only place a token count survives a crash - so it writes the `HALT.md`
    that `cli._drive_or_halt` would have written; a run directory must hold a terminal document.
    `write_incomplete_halt` is the product's own writer for this: it **declines** rather than
    overwrites, it reports a `status.md` that contradicts the graph rather than resolving it, and it
    records the outcome in `trace.jsonl` on every path including the declined one.

    Called only where `run_arm_x`'s status is still `"ok"` and only where a result exists; see the call
    site for both gates. Never raises - it runs after a paid trial.
    """
    try:
        from autonomous_agent.nodes.terminal import graph_outcome, write_incomplete_halt

        outcome = graph_outcome(result, budget_s=budget_s)
    # Broad and terminal: the product's call is documented as never raising, and a fault here must not
    # cost the paid trial. Reported, never converted into an outcome: the trial is journalled as it
    # stands, which on this path means `ok` - a status this check could not establish is not invented.
    except Exception as exc:  # noqa: BLE001
        print(
            f"arm x: whether the graph completed could not be determined "
            f"({type(exc).__name__}: {exc}); it is journalled as it stands",
            file=sys.stderr,
        )
        return "", ""
    if outcome.completed:
        return "", ""
    written: str | None = None
    try:
        written = write_incomplete_halt(ledger, outcome)
    # The writer is documented as unable to raise; this guard covers the case where it does. `written`
    # stays `None` because no document landed - and the reason below is worded from it.
    except Exception:  # noqa: BLE001, S110
        pass
    return GRAPH_NOT_COMPLETED_STATUS, _incomplete_graph_reason(outcome, written=written)


# --- auditing arm X's own counters ------------------------------------------
#
# A counter can be silently wrong - a classifier that tests for the wrong tool-name prefix leaves
# `mcp_calls_executed` at zero on every trial. The defence is a **second, independent record of the
# same thing**: `autonomous_agent.activity` counts per-call events into `trace.jsonl` and re-derives
# the totals from them (`recount_from_trace`), so every arm-X trial carries both numbers and whether
# they agree.
#
# **Arm B is not audited.** Its counters already come from an independent record - the `stream-json`
# transcript on disk - and `accounting.parse_stream` *is* the recount, run over an artifact that
# outlives the trial. The arm audited is the one whose counters exist only in memory while it runs.

#: The counters this audit compares, and exactly the five `run_arm_x` publishes onto `Metrics`
#: from the live hooks. Restated here rather than derived from `Metrics`' fields because
#: `Metrics` carries measurements that have nothing to do with activity (`wall_clock_s`,
#: `tasks_planned`).
#:
#: Both sources also report `tool_calls_attempted`, which is **not** audited, because it is the
#: input to the `denied_tool_calls` subtraction rather than a figure this harness publishes -
#: `Metrics` has no such field, so no report can be wrong about it. A divergence in the attempt
#: count surfaces in `denied_tool_calls`, which *is* audited, unless it cancels against an
#: identical divergence in completions - and in that case both published counters are right.
AUDITED_COUNTERS = (
    "tool_calls",
    "denied_tool_calls",
    "mcp_calls_executed",
    "mcp_calls_failed",
    "turns",
)


def _counter_audit(
    ledger: dict[str, Any],
    recount: Callable[[dict[str, Any]], dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Arm X's live counters against an independent recount of the same calls.

    ``{"audited": bool, "measured": bool, "live": {...}, "recount": {...}, "agrees": bool,
    "disagreements": {counter: {"live": v, "recount": v}}}``, or
    ``{"audited": False, "detail": "..."}`` when the recount could not be performed at all.

    ``live`` is `activity_totals(ledger)` - the in-memory hook counters, and **authoritative**:
    they are what the trial recorded and what `Metrics` published. ``recount`` is
    `activity.recount_from_trace(ledger)`, re-derived from the per-call events in the run's
    `trace.jsonl`. A disagreement is therefore a finding about the instrument, reported and never
    reconciled here: silently preferring either number is how a wrong counter survives.

    ``measured`` is false when *neither* source produced a figure. It is separate from ``agrees``
    on purpose - two empty dicts do not disagree, and calling that agreement would turn "nothing
    was instrumented" into evidence that the instrument is sound.

    ``recount`` the parameter is injectable so the audit is testable without a run, and resolved
    lazily so that a checkout where `recount_from_trace` is absent or raising degrades to
    ``audited: False`` with the reason attached, rather than taking the whole harness - including
    arm B, which needs none of this - down at import time.

    **Never raises.** It runs on a trial that has already been paid for, after the arm has
    finished, so a fault in the audit may cost the audit and nothing else. Same discipline as
    `accounting.token_log_line` and `_write_execution_manifest`.
    """
    if not ledger:
        # No ledger at all is what a `blocked` trial returns - the arm never started, so there
        # is no record to audit and nothing to say about one. Distinct from an audit that ran
        # and found nothing instrumented, which is `measured: False` and does warn.
        return {}
    try:
        live = dict(activity_totals(ledger))
        fn = recount
        if fn is None:
            from autonomous_agent.activity import recount_from_trace

            fn = recount_from_trace
        recounted = dict(fn(ledger))
        disagreements: dict[str, Any] = {}
        for counter in AUDITED_COUNTERS:
            # `.get` with no default: an absent key is reported as `null` rather than as 0, so
            # "the recount does not produce this counter" stays distinguishable from "it counted
            # none". Both are disagreements when the other side has a number; only one of them
            # is a defect in the counter rather than in the recount.
            recorded, audited = live.get(counter), recounted.get(counter)
            # The two sources spell "nothing was instrumented" differently, and that is not a
            # disagreement. `activity_totals` returns `{}` for a ledger that never saw a
            # recorder; `recount_from_trace` returns zeros for a run with no per-call log.
            # An absent live counter is a finding only against a recount that counted something.
            if recorded is None and not audited:
                continue
            if recorded != audited:
                disagreements[counter] = {"live": recorded, "recount": audited}
        return {
            "audited": True,
            # Neither source produced a figure: `{}` from the live counters, and nothing but
            # zeros from a log with no per-call events. Not a measurement, and separate from
            # `agrees` so that it cannot be read as one.
            "measured": bool(live) or any(recounted.values()),
            "live": live,
            "recount": recounted,
            "agrees": not disagreements,
            # Always present, even empty: `{}` here is the measured statement "the two records
            # agree on every audited counter", which is different from the key being absent
            # because no audit ran.
            "disagreements": disagreements,
        }
    except Exception as exc:  # noqa: BLE001 - see the docstring; a paid trial outranks its audit
        return {"audited": False, "detail": f"{type(exc).__name__}: {exc}"}


#: The one key `_fan_out_record` adds, and it is only ever on a *failure* path: `DevPool._record`
#: never writes it, so a reader of `trials.jsonl` can tell "the harness could not read the record"
#: from a record without knowing this module. The same job `counter_audit`'s `audited: False` does.
FAN_OUT_UNCAPTURED = "captured"


def _fan_out_record(ledger: Mapping[str, Any]) -> dict[str, Any]:
    """The fan-out's own completeness record, copied off the ledger as data.

    ``{}`` when the run wrote none, the product's record verbatim when it did, and
    ``{"captured": False, "detail": "..."}`` when there was something under the key this could not
    read. It has **no opinion about any field**: `complete`, `declared`, `produced`, `missing`,
    `assigned`, `wave`, `tail`, `wave_limit` and `findings` arrive as `dev_pool.DevPool` wrote them
    and the report's author decides what they mean.

    `Metrics.fan_out_developers` records that the harness *configured* a fan-out;
    `ledger[LEDGER_FAN_OUT]` is the only per-story account of which stories that fan-out delivered.
    This harness drives `drive()` rather than `cli.run_pipeline` (see `run_arm_x`), and only the CLI
    writes `ledger.json` - so the record reaches a file only through this copy.

    ``{}`` for a default run is the *product's* silence, not a measurement: `DevPool` writes the key
    only when a fan-out runs, so absence cannot tell "off" from "on and lost before it recorded" -
    `Metrics.fan_out_developers` is what answers that, and it is read from `Settings`.

    Read from the ledger at the arm-X call sites rather than threaded out of `run_arm_x`, as
    `_counter_audit` is: `dict(ledger)` carries the key out, and the ledger is the run's own record.

    **Copied through JSON rather than by reference or by `deepcopy`** (a tuple would become a list;
    the record holds none): nothing downstream can edit the run's own dict, and a value nothing can
    serialise is caught *here* instead of raising inside `append_journal`, where it would cost the
    paid trial its whole journal row - `cli.drive` passes the ledger as `invocation_state`, so a real
    ledger holds an `Agent` under five SDK keys and `json.dumps` on it raises (see
    `ledger.ledger_document`).

    **Never raises.** It runs after the money is spent, so a fault in it may cost the record and
    nothing else.
    """
    absent = object()
    try:
        record = ledger.get(LEDGER_FAN_OUT, absent)
        if record is absent:
            return {}
        if not isinstance(record, Mapping):
            # Present and not a mapping is a finding about the product's record, and reporting it as
            # `{}` would file it under "this run had no fan-out". `None` lands here too:
            # `DevPool` writes a dict or nothing.
            return {
                FAN_OUT_UNCAPTURED: False,
                "detail": f"{LEDGER_FAN_OUT} holds a {type(record).__name__},"
                f" not a mapping: {record!r:.200}",
            }
        copied: dict[str, Any] = json.loads(json.dumps(dict(record)))
        return copied
    except Exception as exc:  # noqa: BLE001 - see the docstring; a paid trial outranks its record
        return {FAN_OUT_UNCAPTURED: False, "detail": f"{type(exc).__name__}: {exc}"}


#: Where `delivery_completion` found its figures: the product's own account on the ledger, the run's
#: plan on disk, or nowhere - so a reader of a `Completion` knows whether it holds what `task_gate`
#: recorded or what the harness re-derived from ticks.
COMPLETION_FROM_LEDGER = "ledger"
COMPLETION_FROM_PLAN = "tasks.json"
COMPLETION_UNRECORDED = "unrecorded"

#: The five keys of `nodes.delivery.DeliveryAccount.as_dict()` this module reads. Field names of the
#: product's record, not the verdict vocabulary (`BUILT`/`PARTIAL`/`NOT_BUILT` label one story; these
#: count them), so literals rather than the imported constants.
_ACCOUNT_COUNTS = ("built", "partial", "not_built", "tasks_done", "tasks_total")


@dataclass(frozen=True)
class Completion:
    """What one arm-X pass delivered against its design, as far as the run's own record says.

    `complete` becomes `Trial.complete`; the four counts land on `Metrics`; `tasks_total` rides along
    for the report's `24/117` wording (it equals `Metrics.tasks_planned` on every run that recorded
    one). Every figure is `None` when `source` is `COMPLETION_UNRECORDED` - never a 0 or a `False`,
    which would be the harness asserting a delivery it did not read.
    """

    complete: bool | None
    stories_built: int | None
    stories_partial: int | None
    stories_not_built: int | None
    tasks_done: int | None
    tasks_total: int | None
    source: str


_UNRECORDED_COMPLETION = Completion(None, None, None, None, None, None, COMPLETION_UNRECORDED)


def delivery_completion(ledger: Mapping[str, Any], aa_run: Path | None) -> Completion:
    """Did arm X's Developer deliver every story, and how much of the plan did it tick? **Never raises.**

    Two sources, in order. `ledger[DELIVERY_ACCOUNT_KEY]` is the product's own account, written by
    `task_gate`, and is read when it is a mapping whose five counts are readable (`complete` is then
    `partial == 0 and not_built == 0`, exactly `DeliveryAccount.complete`). When the key is absent or
    malformed the run's own `tasks.json` is read instead and the figures are re-derived from
    `story_ids` x `done` the way `nodes.delivery.delivery_account` reads them: a story is built when
    every task naming it is done, not built when none is, partial otherwise; a task naming no story
    counts in the task totals and towards no story; a plan whose tasks name no story at all yields
    `0/0/0` and the flag from the tasks alone. `complete` there is `all(done)`. When neither source
    is readable everything is `None` and `source` says so.

    A trial can end `ok` with `status.md` written while its Developer built only some of the design's
    stories; these figures are what carries that into the journal. **Reported, never verified**: every
    count here is the Developer's own tick counted.

    **Never raises**: it runs after the money is spent, so a fault in it may cost the record and
    nothing else. The catch is broad - a ledger whose `get` raises, a plan that is not JSON, a task
    that is not a mapping - and every failure lands on `_UNRECORDED_COMPLETION`, whose `None`s cannot
    be mistaken for a measured incompleteness.
    """
    try:
        account = ledger.get(DELIVERY_ACCOUNT_KEY)
        from_account = _completion_from_account(account)
        if from_account is not None:
            return _with_partial(from_account, ledger.get(LEDGER_PARTIAL), _verdicts_of(account))
        if aa_run is None:
            return _UNRECORDED_COMPLETION
        from_plan = _completion_from_plan(aa_run / "tasks.json")
        if from_plan is None:
            return _UNRECORDED_COMPLETION
        return _with_partial(from_plan, ledger.get(LEDGER_PARTIAL))
    except Exception:  # noqa: BLE001 - see the docstring; a paid trial outranks its record
        return _UNRECORDED_COMPLETION


#: The product's scored-partial record (`nodes.integration.PARTIAL_KEY`), a literal like the
#: account's counts: `{"stories": [...], "why": ..., "landing": [{story, error}]}`.
LEDGER_PARTIAL = "partial"


def _verdicts_of(account: Any) -> dict[str, str]:
    """`story_id -> verdict` from the account's `stories`; `{}` when unreadable."""
    stories = account.get("stories") if isinstance(account, Mapping) else None
    return {
        str(v.get("story_id")): str(v.get("verdict"))
        for v in (stories if isinstance(stories, list) else ())
        if isinstance(v, Mapping)
    }


def _with_partial(
    completion: Completion, partial: Any, verdicts: Mapping[str, str] | None = None
) -> Completion:
    """`completion` with the ledger's partial record counted: a story whose patch did not land
    (`landing`) is partial, a story the budget left unstarted (`stories`) at least not built, and the
    trial is not complete. Unchanged without a readable record.

    A landing story is counted **once** — moved out of `built` (or `not_built`) into `partial`, by the
    account's per-story `verdicts` when it has them, else from `built` first.

    A story under `recovered` (a later landing delivered every change of its refused patch) is built,
    never partial; a record whose landings were all recovered, with no unbuilt story and no `why`,
    leaves `completion` as it is.
    """
    if not isinstance(partial, Mapping):
        return completion
    recovered = {
        str(e.get("story")) for e in partial.get("recovered") or () if isinstance(e, Mapping)
    }
    landing = {
        str(e.get("story")) for e in partial.get("landing") or () if isinstance(e, Mapping)
    } - recovered
    unbuilt = {str(sid) for sid in partial.get("stories") or ()} - landing
    if recovered and not landing and not unbuilt and not partial.get("why"):
        return completion
    built = completion.stories_built or 0
    partial_n = completion.stories_partial or 0
    not_built = completion.stories_not_built or 0
    moved: list[str] = []
    if verdicts:
        for sid in sorted(landing):
            if verdicts.get(sid) == "built" and built:
                built -= 1
            elif verdicts.get(sid) == "not_built" and not_built:
                not_built -= 1
            elif verdicts.get(sid) == "partial":
                continue
            moved.append(sid)
    else:
        moved = sorted(landing)[partial_n:]
        for _ in moved:
            if built:
                built -= 1
            elif not_built:
                not_built -= 1
    partial_n += len(moved)
    return replace(
        completion,
        complete=False,
        stories_built=built,
        stories_partial=partial_n,
        stories_not_built=max(not_built, len(unbuilt)),
    )


def _completion_from_account(account: Any) -> Completion | None:
    """The product's account copied, or `None` when there is nothing readable under the key.

    Readable means a mapping with all five counts present as non-negative `int`s - a `bool` is not
    one (`isinstance(True, int)` holds, and a `True` under `built` is a malformed record, not one
    story). Anything less falls through to the plan rather than to `unrecorded`, so a run that wrote
    a bad account and a good plan still gets its figures from the plan.
    """
    if not isinstance(account, Mapping):
        return None
    counts = {key: _count(account.get(key)) for key in _ACCOUNT_COUNTS}
    built, partial, not_built = counts["built"], counts["partial"], counts["not_built"]
    tasks_done, tasks_total = counts["tasks_done"], counts["tasks_total"]
    if (
        built is None
        or partial is None
        or not_built is None
        or tasks_done is None
        or tasks_total is None
    ):
        return None
    return Completion(
        complete=partial == 0 and not_built == 0,
        stories_built=built,
        stories_partial=partial,
        stories_not_built=not_built,
        tasks_done=tasks_done,
        tasks_total=tasks_total,
        source=COMPLETION_FROM_LEDGER,
    )


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _completion_from_plan(path: Path) -> Completion | None:
    """The figures re-derived from a `tasks.json`, or `None` when it is missing, not JSON, or not a plan.

    A plan is a mapping with a list of mapping tasks under `tasks`; anything else is unreadable as a
    whole rather than partly counted, because a half-read plan would publish figures no record holds.
    `done` counts only when it is exactly `True` (the `delivery_account` reading), and `story_ids`
    only for its string entries.
    """
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    tasks = plan.get("tasks") if isinstance(plan, Mapping) else None
    if not isinstance(tasks, list) or not all(isinstance(task, Mapping) for task in tasks):
        return None
    flags_by_story: dict[str, list[bool]] = {}
    tasks_done = 0
    for task in tasks:
        done = task.get("done") is True
        tasks_done += int(done)
        raw_ids = task.get("story_ids")
        for story_id in raw_ids if isinstance(raw_ids, list) else []:
            if isinstance(story_id, str):
                flags_by_story.setdefault(story_id, []).append(done)
    verdicts = [_story_verdict(flags) for flags in flags_by_story.values()]
    return Completion(
        complete=tasks_done == len(tasks),
        stories_built=verdicts.count(BUILT),
        stories_partial=verdicts.count(PARTIAL),
        stories_not_built=verdicts.count(NOT_BUILT),
        tasks_done=tasks_done,
        tasks_total=len(tasks),
        source=COMPLETION_FROM_PLAN,
    )


def _story_verdict(flags: list[bool]) -> str:
    """`nodes.delivery.delivery_account`'s reading of one story's ticks: every task done is built,
    none is not built, anything between is partial. `flags` is never empty here - a story is in the
    map only because a task named it."""
    if all(flags):
        return BUILT
    if not any(flags):
        return NOT_BUILT
    return PARTIAL


def counter_audit_warning(task_id: str, arm: str, trial: int, audit: Mapping[str, Any]) -> str:
    """One stderr line about a counter audit, or ``""`` when there is nothing to say.

    Printed beside `accounting.token_log_line` so an operator sees a disagreeing counter while
    the run is still going, rather than in a report written from the journal later.

    **Advisory only.** It never raises and the caller never lets it change the trial's `status`:
    the trial is paid for and its deliverable is unaffected by which of two counts is right.
    """
    try:
        return _counter_audit_warning(task_id, arm, trial, audit)
    except Exception as exc:  # noqa: BLE001 - a warning about accounting must not become one
        return f"[{task_id}] arm {arm} trial {trial}: > WARNING: counter audit unreadable ({exc!r})"


def _counter_audit_warning(task_id: str, arm: str, trial: int, audit: Mapping[str, Any]) -> str:
    # No audit recorded: arm B (which has an independent record already), a dry run, or a
    # journal row without the field. Silent for all three.
    if not audit:
        return ""
    prefix = f"[{task_id}] arm {arm} trial {trial}:"
    if not audit.get("audited"):
        return (
            f"{prefix} > WARNING: counters NOT AUDITED "
            f"({audit.get('detail') or 'no reason recorded'}) - the live counters stand "
            f"unchecked, so treat them as unverified rather than confirmed."
        )
    disagreements = audit.get("disagreements") or {}
    if disagreements:
        detail = "; ".join(
            f"{counter} live={(values or {}).get('live')!r} "
            f"recount={(values or {}).get('recount')!r}"
            for counter, values in sorted(disagreements.items())
        )
        return (
            f"{prefix} > WARNING: COUNTER DISAGREEMENT on {len(disagreements)} of "
            f"{len(AUDITED_COUNTERS)} counter(s): {detail}. The live counters are what this "
            f"trial recorded and are authoritative; the recount from trace.jsonl is the audit, "
            f"so a difference means one of the two is wrong. Not reconciled, and the trial's "
            f"status is unaffected - defect H9 was a counter that read 0 for 10 paid trials "
            f"with nothing contradicting it."
        )
    if not audit.get("measured"):
        return (
            f"{prefix} > WARNING: counters NOT MEASURED - neither the live hooks nor the "
            f"recount produced any figure, so the zeros on this trial are an absence of "
            f"instrumentation and not an observation about the pipeline."
        )
    return ""


# --- auditing arm X's token counts against the harvest -----------------------
#
# Arm X's usage is read off the Strands `GraphResult`, and a trial that raises or times out returns
# none - `billed_tokens` would be 0 with `partial` true while the money was spent. So there is a
# second record, written as the run goes: `activity.py` harvests each role's `accumulated_usage`
# into the ledger after every model call, so `activity.usage_by_role(ledger)` survives a crash as
# the behavioural counters do, and `accounting.usage_from_role_harvest` turns it into a `Usage`
# that stamps itself a floor.
#
# Two rules for the pair of sources:
#
# * **The `GraphResult` wins wherever it exists.** It is a total; the harvest is a floor.
#   `Usage.token_source` travels with the number instead of the reader inferring it.
# * **Where both exist they are compared, and a difference is reported and never reconciled.**

#: The counters the two token records are compared on: the four flat fields `Usage` bills from,
#: each with a published rate attached. `billed_tokens` and `total_input_tokens` are not here -
#: they are sums of these four, so comparing them could only repeat a disagreement
#: already named; the pair is reported whole instead, because it is the figure a report quotes.
AUDITED_TOKEN_COUNTERS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_creation_tokens",
)


def _harvested_usage(
    ledger: dict[str, Any],
    harvest: Callable[[dict[str, Any]], dict[str, dict[str, int]]] | None = None,
) -> tuple[Usage | None, str]:
    """`(a Usage built from the per-role harvest, "")`, or `(None, why not)`.

    ``harvest`` is `activity.usage_by_role` by default - the per-role token figures the run wrote
    into its ledger as it went - and is injectable so the crash path is testable without a run.
    Resolved lazily, as `_counter_audit` resolves `recount_from_trace`: a checkout where it is
    absent degrades to a reason instead of failing at import time and taking arm B with it.

    ``activity.usage_totals`` is **not** used: `usage_from_role_harvest` sums the per-role figures
    itself, so the record holds one spelling of the total.

    **A harvest that captured nothing still returns a `Usage`**, stamped
    `TOKEN_SOURCE_UNMEASURED` - "the harvest was consulted and held nothing" is a finding, and a
    different one from a measured zero. `None` is reserved for the harvest being *unavailable*,
    which the caller reports.

    **Never raises.** It runs on a trial that has already been paid for, so a fault here may cost
    the accounting and nothing else.
    """
    try:
        # `dict` rather than `Mapping`, matching `_counter_audit` and the product's own
        # `RunLedger`: the two functions read the same object, so they take the same type.
        fn: Callable[[dict[str, Any]], dict[str, dict[str, int]]] | None = harvest
        if fn is None:
            from autonomous_agent.activity import usage_by_role as harvested_by_role

            fn = harvested_by_role
        return usage_from_role_harvest(fn(ledger)), ""
    except Exception as exc:  # noqa: BLE001 - see the docstring; a paid trial outranks its audit
        return None, f"{type(exc).__name__}: {exc}"


def _token_counters(usage: Any) -> dict[str, int] | None:
    """`{counter: n}` for the four audited fields, or `None` when there is no record at all.

    `None` means "this instrument produced nothing", which is what a crashed trial's `GraphResult`
    is. It stays distinguishable from a dict of zeros, which is a measurement.
    """
    if usage is None:
        return None
    return {counter: int(getattr(usage, counter)) for counter in AUDITED_TOKEN_COUNTERS}


def _usage_audit(
    graph: Any | None,
    harvest: Any | None,
    *,
    detail: str = "",
    source: str = "",
    graph_by_role: Mapping[str, Any] | None = None,
    harvest_by_role: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The `GraphResult`'s token counts beside the harvested ones, and whether they agree.

    With both per-role records (``graph_by_role`` - the row's `metrics.usage.by_role` - and
    ``harvest_by_role`` - the ledger's per-label harvest), a disagreeing audit also carries `by_role`:
    `{row: {"graph", "harvest", "difference"}}` in billed tokens for every row the two differ on
    (`_role_differences`), so the excess or shortfall is named and not only measured. Absent when
    either record is, and when no row differs.

    ``{"audited": bool, "source": <Usage.token_source of the figure published>, "measured": bool,
    "graph": {...} | None, "harvest": {...} | None, "billed_tokens": {"graph": n | None,
    "harvest": n | None}, "agrees": bool | None, "disagreements": {counter: {"graph": v,
    "harvest": v}}}``, or ``{"audited": False, "source": ..., "detail": "..."}`` when there was no
    second record to compare against.

    ``graph`` is authoritative wherever it is not `None`; ``harvest`` is a floor. Both are kept
    rather than only the verdict, so a later reader can re-do the comparison from `trials.jsonl`
    without re-running anything.

    ``agrees`` is `None` when only one record exists, which is the normal shape of a crashed trial:
    nothing disagreed, there was simply one witness.

    ``measured`` is false when neither record holds a single non-zero count, so the zeros on such a
    trial read as an absence of instrumentation rather than as a free trial.

    **Never raises**, for the reason in `_harvested_usage`: this runs after the money is spent.
    """
    try:
        if harvest is None:
            return {
                "audited": False,
                "source": source,
                "detail": detail or "no harvested usage was available to audit against",
            }
        graph_counters = _token_counters(graph)
        harvest_counters = _token_counters(harvest)
        disagreements: dict[str, Any] = {}
        if graph_counters is not None and harvest_counters is not None:
            for counter in AUDITED_TOKEN_COUNTERS:
                if graph_counters[counter] != harvest_counters[counter]:
                    disagreements[counter] = {
                        "graph": graph_counters[counter],
                        "harvest": harvest_counters[counter],
                    }
        audit: dict[str, Any] = {
            "audited": True,
            # Which instrument produced the figure this trial published, in `accounting`'s own
            # vocabulary.
            "source": source,
            "measured": any(
                value
                for counters in (graph_counters, harvest_counters)
                if counters is not None
                for value in counters.values()
            ),
            "graph": graph_counters,
            "harvest": harvest_counters,
            "billed_tokens": {
                "graph": None if graph is None else int(graph.billed_tokens),
                "harvest": int(harvest.billed_tokens),
            },
            "agrees": (
                None if graph_counters is None or harvest_counters is None else not disagreements
            ),
            # Always present, even empty: `{}` here is the measured statement "the two records
            # agree on every audited counter", which is different from the key being absent
            # because no audit ran.
            "disagreements": disagreements,
        }
        if detail:
            audit["detail"] = detail
        if disagreements and graph_by_role is not None and harvest_by_role is not None:
            by_role = _role_differences(graph_by_role, harvest_by_role)
            if by_role:
                audit["by_role"] = by_role
        return audit
    except Exception as exc:  # noqa: BLE001 - see the docstring
        return {"audited": False, "source": source, "detail": f"{type(exc).__name__}: {exc}"}


def _role_differences(
    graph_by_role: Mapping[str, Any], harvest_by_role: Mapping[str, Any]
) -> dict[str, dict[str, int]]:
    """`{row: {"graph": n, "harvest": n, "difference": harvest - graph}}` in billed tokens, for every
    per-role row the two records differ on.

    The harvest is folded by `accounting.harvest_rows`; the graph side is the row's `by_role` without
    its `researchers` row, which `accounting.usage_by_role` took from the harvest (the graph never
    holds a researcher). A row only one side has reads 0 on the other.
    """

    def billed(counts: Any) -> int:
        if not isinstance(counts, Mapping):
            return 0
        return sum(int(counts.get(counter) or 0) for counter in AUDITED_TOKEN_COUNTERS)

    graph = {
        str(role): billed(counts)
        for role, counts in graph_by_role.items()
        if str(role) != RESEARCHERS_ROW
    }
    harvest = {role: billed(counts) for role, counts in harvest_rows(harvest_by_role).items()}
    return {
        role: {
            "graph": graph.get(role, 0),
            "harvest": harvest.get(role, 0),
            "difference": harvest.get(role, 0) - graph.get(role, 0),
        }
        for role in sorted({*graph, *harvest})
        if graph.get(role, 0) != harvest.get(role, 0)
    }


def _excess_is_the_researchers(by_role: Any, graph_billed: int, harvest_billed: int) -> bool:
    """Whether the harvest exceeds the graph by exactly the researchers' row and no other per-role
    row differs - the routine shape of a run whose roles dispatched research.
    """
    if not isinstance(by_role, Mapping) or set(by_role) != {RESEARCHERS_ROW}:
        return False
    row = by_role[RESEARCHERS_ROW]
    difference = row.get("difference") if isinstance(row, Mapping) else None
    excess = harvest_billed - graph_billed
    return isinstance(difference, int) and excess > 0 and difference == excess


def harvest_billed_tokens(audit: Any) -> int | None:
    """The billed tokens of the per-role harvest a row's `usage_audit` recorded, or `None` - no
    audit, an unaudited row, a malformed one. What a row whose cost is priced over the harvest was
    priced over, beside `metrics.usage.billed_tokens` (the graph's)."""
    if not isinstance(audit, Mapping) or not audit.get("audited"):
        return None
    billed = audit.get("billed_tokens")
    harvest = billed.get("harvest") if isinstance(billed, Mapping) else None
    return harvest if isinstance(harvest, int) and not isinstance(harvest, bool) else None


def usage_audit_warning(task_id: str, arm: str, trial: int, audit: Mapping[str, Any]) -> str:
    """One stderr line about a trial's token accounting, or ``""`` when there is nothing to say.

    A harvest that exceeds the graph by exactly the researchers' row, no other row differing, is a
    `note:` naming the row - not a `WARNING: USAGE DISAGREEMENT`.

    Printed beside `accounting.token_log_line` and `counter_audit_warning`, so an operator sees a
    harvested floor or a disagreeing pair while the run is still going rather than in a report
    written from the journal later.

    **Advisory only.** It never raises and the caller never lets it change the trial's `status`:
    the trial is paid for and its deliverable is unaffected by which of two counts is right.
    """
    try:
        return _usage_audit_warning(task_id, arm, trial, audit)
    except Exception as exc:  # noqa: BLE001 - a warning about accounting must not become one
        return f"[{task_id}] arm {arm} trial {trial}: > WARNING: usage audit unreadable ({exc!r})"


def _usage_audit_warning(task_id: str, arm: str, trial: int, audit: Mapping[str, Any]) -> str:
    # No audit recorded: arm B (whose usage comes from its own transcript), a dry run, a `blocked`
    # trial, or a journal row without the field. Silent for all four.
    if not audit:
        return ""
    prefix = f"[{task_id}] arm {arm} trial {trial}:"
    if not audit.get("audited"):
        return (
            f"{prefix} > WARNING: usage NOT AUDITED "
            f"({audit.get('detail') or 'no reason recorded'}) - the published token count stands "
            f"unchecked against the per-role harvest, so treat it as unverified rather than "
            f"confirmed. A trial that produced no GraphResult and no harvest has no token "
            f"measurement at all, whatever its zeros look like."
        )
    if not audit.get("measured"):
        return (
            f"{prefix} > WARNING: usage NOT MEASURED - neither the GraphResult nor the per-role "
            f"harvest produced a single token, so the zeros on this trial are an absence of "
            f"instrumentation and not a free trial. Defect H10 is exactly this shape."
        )
    billed = audit.get("billed_tokens") or {}
    if audit.get("graph") is None:
        return (
            f"{prefix} > WARNING: usage HARVESTED, not measured by the graph - this trial produced "
            f"no GraphResult (it crashed or timed out), so its "
            f"{billed.get('harvest')!r} billed tokens are the per-role floor: every completed "
            f"model call, missing whatever was in flight when it died. Real spend, a lower bound, "
            f"and not comparable with a completed trial's total - summarise reports it outside "
            f"every scored figure. Before this it read as 0 (defect H10)."
        )
    disagreements = audit.get("disagreements") or {}
    if disagreements:
        detail = "; ".join(
            f"{counter} graph={(values or {}).get('graph')!r} "
            f"harvest={(values or {}).get('harvest')!r}"
            for counter, values in sorted(disagreements.items())
        )
        graph_billed, harvest_billed = billed.get("graph") or 0, billed.get("harvest") or 0
        # A silent harvest beside a billing graph is its own finding: the crash-path fallback is
        # not working on a trial where the crash path was not needed, so a trial that raises in
        # this state would record no tokens. It gets its own sentence.
        if graph_billed and not harvest_billed:
            return (
                f"{prefix} > WARNING: the per-role HARVEST IS SILENT - the GraphResult billed "
                f"{graph_billed} tokens and the harvest accounts for none, so this trial's figure "
                f"is sound and the fallback behind it is not. A trial that crashes while the "
                f"harvest is in this state records no spend at all (defect H10)."
            )
        # The direction is named. A shortfall is the expected sign - the harvest misses whatever
        # the final turn was billed for - and an excess is a per-call record holding tokens the
        # authoritative total never saw. Both are reported; only one of them is routine.
        direction = "shortfall" if harvest_billed <= graph_billed else "excess"
        # The rows the two records differ on, signed harvest - graph, and which record the row's
        # cost is priced over (`harvest_outranks_graph`).
        by_role = audit.get("by_role") or {}
        if _excess_is_the_researchers(by_role, graph_billed, harvest_billed):
            # The one excess with a known owner on every run that dispatched research - said as a
            # note, so the warning keeps its meaning for the others.
            return (
                f"{prefix} > note: usage - the per-role harvest accounts for {harvest_billed} "
                f"billed tokens and the GraphResult for {graph_billed}; the excess of "
                f"{harvest_billed - graph_billed} is exactly the `{RESEARCHERS_ROW}` row (the "
                f"researcher Agents report to the ledger and never to the graph) and no other "
                f"row differs. The cost of this row is priced over the harvest (`pricing_basis` "
                f"`role_harvest`, `billed_tokens_harvest` on the row; the graph-priced figure "
                f"stays as `bedrock_cost_usd_graph`)."
            )
        per_role = (
            " Per role (harvest - graph, billed tokens): "
            + "; ".join(
                f"{role} {int((values or {}).get('difference') or 0):+d}"
                for role, values in sorted(by_role.items())
            )
            + "."
            if by_role
            else ""
        )
        cost = (
            "The cost of this row is priced over the harvest, the larger record (`pricing_basis` "
            "`role_harvest`; the graph-priced figure stays as `bedrock_cost_usd_graph`): the "
            "researcher Agents report to the ledger and never to the graph."
            if harvest_billed > graph_billed
            else "The cost of this row is priced over the GraphResult (`pricing_basis` "
            "`graph_result`), which is authoritative for a completed trial."
        )
        return (
            f"{prefix} > WARNING: USAGE DISAGREEMENT ({direction}) on {len(disagreements)} of "
            f"{len(AUDITED_TOKEN_COUNTERS)} counter(s): {detail}. The GraphResult billed "
            f"{graph_billed} tokens and the per-role harvest accounts for {harvest_billed}."
            f"{per_role} The "
            f"GraphResult is authoritative for a completed trial and the harvest is the audit, so "
            f"a shortfall means calls the harvest missed and an excess means calls the graph's own "
            f"total did not see. {cost} Not reconciled, and the trial's status is unaffected."
        )
    return ""


# --- trial orchestration ----------------------------------------------------


#: The write tools an agent arm edits through. A `Read` is not evidence the arm meant to change a
#: file, so it is not an edit here.
_AGENT_EDIT_TOOLS = frozenset({"Write", "Edit", "MultiEdit"})


def _under_service(file_path: str, roots: Sequence[Path], service: str) -> bool:
    """Does `file_path`, as the transcript spells it, fall under `<root>/<service>/` for any root?

    Compared both as spelled and after symlink resolution, because the transcript records whatever
    the CLI was handed and a worktree may sit behind a symlink; a relative path is joined onto each
    root in turn. Roots are plural for the multirepo layout, where the start repository and the
    cloned peers live under two directories.
    """
    path = Path(file_path)
    for root in roots:
        full = path if path.is_absolute() else root / path
        for base in (root, root.resolve()):
            for candidate in (full, full.resolve()):
                try:
                    rel = candidate.relative_to(base)
                except ValueError:
                    continue
                if rel.parts and rel.parts[0] == service:
                    return True
    return False


def _agent_arm_rationale(stream_lines: Sequence[str], roots: Sequence[Path], service: str) -> str:
    """The arm's own stated reason for touching `service`, from its `stream-json` transcript.

    The last assistant `text` block before the first `Write`/`Edit`/`MultiEdit` whose `file_path`
    falls under the service - the sentence the agent wrote as it turned to that directory. `""` when
    the transcript holds no such edit or no text before it. The arm's account, unverified; the note
    that quotes it says so. Never raises: a truncated line (a killed `claude`) is skipped.
    """
    last_text = ""
    for line in stream_lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("type") != "assistant":
            continue
        message = event.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                last_text = block["text"]
            elif block.get("type") == "tool_use" and block.get("name") in _AGENT_EDIT_TOOLS:
                arguments = block.get("input")
                target = arguments.get("file_path") if isinstance(arguments, dict) else None
                if isinstance(target, str) and _under_service(target, roots, service):
                    return last_text.strip()
    return ""


def _arm_x_rationale(aa_run_dir: Path, service: str) -> str:
    """Arm X's account of touching `service`: the title of the first task in its `tasks.json`
    whose title or steps name the service (as a whole word, so `ts-order-service` never matches
    `ts-order-other-service`). `""` when no task does, when the plan is missing or unreadable.
    Never raises - a reporting read after the money is spent."""
    try:
        plan = json.loads((aa_run_dir / "tasks.json").read_text(encoding="utf-8"))
    except OSError, ValueError:
        return ""
    tasks = plan.get("tasks") if isinstance(plan, dict) else None
    if not isinstance(tasks, list):
        return ""
    names = re.compile(rf"(?<![\w-]){re.escape(service)}(?![\w-])")
    for task in tasks:
        if not isinstance(task, dict):
            continue
        raw_steps = task.get("steps")
        steps: list[Any] = raw_steps if isinstance(raw_steps, list) else []
        if any(names.search(str(text)) for text in [task.get("title", ""), *steps]):
            return str(task.get("title", "")).strip()
    return ""


def _overreach_notes(
    score: Score, diff: str, rationale_for: Callable[[str], str]
) -> dict[str, str]:
    """One two-sentence note per service outside the reference set (`scoring.overreach_note`), or
    `{}` when the arm touched none - the same rule `ground_truth_unavailable` follows: never a field
    that reads "fine" on a healthy trial."""
    if not score.overreach:
        return {}
    stats = diff_stats_by_service(diff)
    gate = score.detail.get("gate")
    by_service = gate.get("by_service") if isinstance(gate, dict) else None
    verdicts = by_service if isinstance(by_service, dict) else {}
    notes: dict[str, str] = {}
    for service in score.overreach:
        try:
            rationale = rationale_for(service)
        except Exception:  # noqa: BLE001 - a reporting read must not cost the paid trial its note
            rationale = ""
        notes[service] = overreach_note(
            service, stats.get(service), verdicts.get(service), rationale
        )
    return notes


def _record_overreach_notes(
    t: Trial, diff: str, *, stream: Path | None, roots: Sequence[Path], aa_run: Path | None
) -> None:
    """Attach the overreach notes to a scored-or-not trial, reading the arm's own record for the
    rationale: arm X's `tasks.json` when `aa_run` is given, else the agent arm's transcript at
    `stream`. Runs after `score_diff` and `_apply_gate`, before teardown, and never raises - the
    trial has been paid for, so a fault here is recorded on the row rather than losing the row."""

    def rationale_for(service: str) -> str:
        if aa_run is not None:
            return _arm_x_rationale(aa_run, service)
        if stream is not None and stream.is_file():
            return _agent_arm_rationale(
                stream.read_text(encoding="utf-8").splitlines(), roots, service
            )
        return ""

    try:
        notes = _overreach_notes(t.score, diff, rationale_for)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        t.score.detail[f"{OVERREACH_NOTES}_error"] = f"{type(exc).__name__}: {exc}"
        return
    if notes:
        t.score.detail[OVERREACH_NOTES] = notes


def _evidence_from_run(run_dir: Path) -> list[str]:
    """Component ids the pipeline cited, read from its own design artifact.

    Descriptive only. Recorded because "which components did the architect claim as
    evidence" is worth comparing against what the diff actually touched, but nothing is
    scored on it: a design may cite a component it correctly decides not to change.

    Integration points are read from both places a design can hold them: the top-level
    `integration_points` list and each story's own `integration_points`.
    """
    path = run_dir / "design.json"
    if not path.exists():
        return []
    try:
        design = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError, OSError:
        return []
    if not isinstance(design, dict):
        return []
    points: list[Any] = list(design.get("integration_points") or [])
    for story in design.get("stories") or []:
        if isinstance(story, dict):
            points.extend(story.get("integration_points") or [])
    out: list[str] = []
    for point in points:
        if not isinstance(point, dict):
            continue
        ev = point.get("evidence")
        if isinstance(ev, str):
            out.append(ev)
        elif isinstance(ev, list):
            out.extend(str(x) for x in ev)
    # De-duplicated, order preserved: several stories legitimately cite the same component, and
    # `evidence_cited` is a set of claims rather than a count of mentions.
    return list(dict.fromkeys(out))


def _export_developer_artifacts(
    ledger: Mapping[str, Any],
    workspace: Path,
    *,
    repo_names: Sequence[str] = (),
    default_repo: str = "",
) -> None:
    """Copy what arm X's developers wrote into its artifacts directory. Never raises.

    Called before teardown, as `capture_diff` is: the worktree is deleted in a `finally`, and
    re-running the trial to recover a file costs real money.

    `workspace` is the corpus worktree, not `runs/<id>/workspace` - `run_arm_x` overrides
    `ledger["workspace"]` to point the pipeline's jail at the worktree, so that is where the
    developers' files are and the directory `new_run` created stays empty.

    **Arm X only.** Arm B is one agent with no roles, so it has no handoff prompts to sit
    beside these files.

    Wrapped, including the counting: `export_developer_tree` promises not to raise, but a
    missing or half-written `autonomous_agent.harness.corpus` raises on *import*, and an exception escaping
    here would propagate through `run_trial` to `main`, aborting the loop and losing every
    remaining trial of a paid run.
    """
    dest_root = str(ledger.get("artifacts_dir") or "")
    if not dest_root:
        print(
            "artifacts: arm X recorded no artifacts_dir, so the developer tree was not exported",
            file=sys.stderr,
        )
        return
    try:
        from autonomous_agent.harness.corpus import export_developer_tree

        exported = export_developer_tree(
            workspace,
            Path(dest_root) / "developer",
            repo_names=tuple(repo_names),
            default_repo=default_repo,
        )
        n_files = sum(len(paths) for paths in exported.values())
        message = (
            f"artifacts: exported {n_files} developer file(s) across {len(exported)} repo(s) "
            f"to {dest_root}/developer"
        )
    except Exception as exc:  # noqa: BLE001
        message = f"artifacts: developer tree NOT exported ({type(exc).__name__}: {exc})"
    print(message, file=sys.stderr)


@dataclass
class Gate:
    """The validation gate's configuration for one run, resolved once.

    Held as an object rather than threaded as separate arguments because they are only
    meaningful together: a runtime with no baseline cannot judge a regression, and a
    baseline with no runtime cannot be computed. It also says which gate: `toolchain`, `npm`
    and `pins` are the Node gate's, and their defaults are the Maven gate's.
    """

    enabled: bool
    runtime: str | None = None
    m2: Path | None = None
    baseline: dict[str, str] = field(default_factory=dict)
    #: The Maven baseline's module record (`maven.baseline_modules`): the module of every
    #: baseline id and each module's build status. `None` for a cached baseline that holds no
    #: such record, which is not recomputed for it.
    baseline_modules: dict[str, Any] | None = None
    timeout_s: int = DEFAULT_MAVEN_TIMEOUT_S
    #: `maven` (the default) or `node`: decides whether `run_multirepo_trial` reassembles a
    #: reactor for `_apply_gate` or hands the touched repositories to `_apply_node_gate`.
    toolchain: str = "maven"
    #: The Node gate's shared install cache, `<cache>/.npm` - the counterpart of `m2`.
    npm: Path | None = None
    #: The polyrepo corpus's members by repository name: `baseline_outcomes_node` needs each
    #: repository's pin, and `run_node_gate` records a repository without one as unjudgeable.
    pins: Mapping[str, Member] = field(default_factory=dict)
    #: The run's memory of unusable Node baselines: one per `Gate`, so one per run - the second
    #: and third arms' gates read a repository's verdict here instead of repeating the install,
    #: and nothing of it survives the run (never a file, never process-wide).
    baseline_memory: BaselineMemory = field(default_factory=BaselineMemory)
    #: `{repository: node | maven | none}` of a registered estate: non-empty makes
    #: `run_multirepo_trial` gate each changed repository by its own toolchain.
    member_toolchains: Mapping[str, str] = field(default_factory=dict)
    #: The Maven baseline of a module set, computed (and cached) when asked: outcomes and the
    #: module record. Set for a task that declares no modules, which is then gated on the modules
    #: its diff changes (`_apply_gate_on_changed`); `None` gates the task's declared modules.
    baseline_for_modules: (
        Callable[[tuple[str, ...]], tuple[dict[str, str], dict[str, Any] | None]] | None
    ) = None
    #: Where the Node gate's copies and baseline clones are made: the session's local disk chosen
    #: pre-spend by `gate_scratch.choose_gate_scratch` on AgentCore; `None` = the run directory,
    #: every docker run's shape.
    scratch: Path | None = None
    #: The run's early-baseline worker: one per `Gate`, so one per run, idle unless
    #: `_apply_node_gate` finds the gate phase widened (`GATE_LOCK.width > 1`) under a
    #: container runtime.
    prewarm: BaselinePrewarm = field(default_factory=BaselinePrewarm)
    #: `--early-baselines`: the worker also runs at gate width 1, each early computation on its
    #: own package cache under the run directory (`EARLY_BASELINES_DIR`). Off by default; refused
    #: pre-spend without a container runtime (`early_baselines_refusal`).
    early_baselines: bool = False


def _copy_tree_without_metadata(src: Path, dst: Path, *, skip: set[str]) -> int:
    """Copy `src` into `dst` recursively, replicating **no** metadata. Returns file count.

    `shutil.copytree` cannot be used here, whatever `copy_function` is passed: the checkout can
    live on an S3/NFS mount that refuses extended-attribute writes with `[Errno 524]`, and
    `copytree` writes xattrs in two places - `copy2` per file *and* `copystat` per directory, the
    second through no parameter. It copies everything first and raises `shutil.Error` only at the
    end, so a correct tree would still abort the trial.

    Nothing downstream needs metadata: Maven reads source files, not mtimes.
    """
    copied = 0
    dst.mkdir(parents=True, exist_ok=True)
    for entry in src.iterdir():
        if entry.name in skip:
            continue
        target = dst / entry.name
        if entry.is_dir() and not entry.is_symlink():
            copied += _copy_tree_without_metadata(entry, target, skip=skip)
        elif entry.is_file() and not entry.is_symlink():
            # `copy`, not `copy2`: bytes and permission bits, no timestamps and no xattrs.
            shutil.copy(entry, target)
            copied += 1
    return copied


#: Held while `run_gate` runs. The arms of one run may execute concurrently
#: (`abx_orchestrator`), and every gate shares one `.m2` - two `mvn` runs resolving into the same
#: local repository at once is not safe. The gate runs after the arm's own clock has stopped
#: (`Metrics.wall_clock_s` is taken inside `run_agent_arm` / `run_arm_x`), so waiting here moves
#: no figure. A `GateSlots` of width 1 by default: a lock's contract (`acquire`/`release`/`locked`,
#: the context manager), plus `slot()` measuring how long a gate waited, and a width the
#: benchmark sets pre-spend from `AA_GATE_WIDTH` (`gate_slots.gate_width`) and writes into run-meta.
#: Every gate row carries `wait_s` and `width` (`_apply_gate`, `_apply_node_gate`).
GATE_LOCK = GateSlots()


def _clock_text(seconds: float) -> str:
    """The duration rule for a stderr line: `N s` under a minute, `mm:ss` under an hour, `h:mm:ss`
    from an hour (`autonomous_agent.harness.flow_gantt.fmt_duration`'s shape, spelled here so the harness does not
    import that renderer)."""
    total = round(seconds)
    if total < 60:
        return f"{total} s"
    minutes, secs = divmod(total, 60)
    if total < 3600:
        return f"{minutes:02d}:{secs:02d}"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def _record_slot(trial: Trial, slot: Any) -> None:
    """`wait_s`/`width` beside `GateResult.as_dict()` in `detail["gate"]`, and `gate_started_at` -
    the moment the gate took its slot, ISO-8601 UTC - with `gate_requested_at`, the wait earlier:
    with one gate at a time the `gate.<arm>` start mark is the request, and the gate really
    started `wait_s` later. Absent for a slot that noted no moment."""
    row = trial.score.detail["gate"]
    row["wait_s"] = float(slot.waited_s)
    row["width"] = int(slot.width)
    taken_at = float(getattr(slot, "taken_at", 0.0) or 0.0)
    if taken_at > 0:
        started = datetime.fromtimestamp(taken_at, UTC)
        requested = started - timedelta(seconds=max(float(slot.waited_s), 0.0))
        row["gate_started_at"] = started.isoformat(timespec="milliseconds")
        row["gate_requested_at"] = requested.isoformat(timespec="milliseconds")


def _reference_modules(tree: Path, task: Task) -> tuple[str, ...] | None:
    """The reactor's modules at the corpus's pin, read from `tree`'s own repository; `None` - no
    module is named as added - when the corpus or the commit cannot be read. Never raises: it runs
    before a gate over a trial that is already paid for."""
    try:
        return reference_reactor_modules(tree, get_corpus(task.corpus).pinned_sha)
    except Exception:  # noqa: BLE001 - an unknown corpus or pin only means "no reference"
        return None


def _apply_gate(trial: Trial, tree: Path, task: Task, gate: Gate, *, diff: str = "") -> None:
    """Run the differential gate against `tree` and record it on the trial.

    `diff` is the arm's patch: the pin's modules it touches that the test command does not reach
    are named on the row (`not_run`), never run.

    Skipping leaves `gate_ran` false, so `no_regressions` is false too: a skipped gate must not
    read as clean.

    `gate_ran` and `compiled` are recorded separately: a gate that ran against code that did not
    compile journals `gate_ran: true, compiled: false`, distinct from a gate that could not run.
    `no_regressions` is the conjunction of all three facts.
    """
    if not gate.enabled:
        trial.score.gate_summary = "--skip-maven: validation gate not run"
        return
    if gate.baseline_for_modules is not None and not task.modules:
        _apply_gate_on_changed(trial, tree, task, gate, diff=diff)
        return
    try:
        # The modules the arm added to the reactor are built and tested too.
        reference = _reference_modules(tree, task)
        added = added_modules(tree, reference)
        with GATE_LOCK.slot() as slot:
            result: GateResult = run_gate(
                tree,
                task.modules,
                gate.m2 or Path(".m2"),
                gate.timeout_s,
                gate.baseline,
                gate.runtime,
                added=added,
                touched=touched_reference_modules(reference, diff),
                baseline_modules=gate.baseline_modules,
            )
    # Broad on purpose: a trial has already been paid for by the time the gate runs, so a gate
    # that cannot run is a fact to record about the gate, not grounds for discarding the run - an
    # exception escaping `run_trial` would lose the `Trial` object before it is journalled, and
    # arm X's token counts with it.
    #
    # `gate_ran` stays False: a gate that could not run must never be indistinguishable from one
    # that passed. `compiled` stays `None` on this path and on the `--skip-maven` one above:
    # nothing built the tree, so there is no compile verdict to state either way.
    except Exception as exc:  # noqa: BLE001
        trial.score.gate_summary = f"gate could not run: {type(exc).__name__}: {exc}"
        trial.score.detail["gate_error"] = f"{type(exc).__name__}: {exc}"
        return
    trial.score.gate_ran = result.ran
    trial.score.compiled = result.compiled
    trial.score.regressions = result.regressions
    trial.score.gate_summary = result.summary
    trial.score.detail["gate"] = result.as_dict()
    _record_slot(trial, slot)


#: The summary of a diff that changes no module of the build.
NO_CHANGED_MODULE = "the diff changes no module of the build - nothing to build"


def _apply_gate_on_changed(
    trial: Trial, tree: Path, task: Task, gate: Gate, *, diff: str = ""
) -> None:
    """Gate a task that declares no modules on the modules of the build its diff changes.

    The modules are the pin's reactor modules holding a changed path; their baseline is asked of
    `gate.baseline_for_modules` inside a gate slot (it runs Maven on the shared repository) and
    the gate then runs as for a task that declares them. What the diff changes outside every
    module is not built: it is listed on the row (`detail["gate_modules"]`) and at the end of the
    summary. A diff that changes no module runs no build, and a baseline that cannot be computed
    is a gate that could not run.
    """
    reference = _reference_modules(tree, task)
    modules = touched_reference_modules(reference, diff)
    outside = changed_outside_modules(reference, diff)
    trial.score.detail["gate_modules"] = {
        "source": "diff",
        "gated": list(modules),
        "not_gated": list(outside),
    }
    if not modules:
        trial.score.gate_summary = NO_CHANGED_MODULE
    else:
        assert gate.baseline_for_modules is not None
        try:
            with GATE_LOCK.slot():
                baseline, record = gate.baseline_for_modules(modules)
        except Exception as exc:  # noqa: BLE001 - the trial is paid for; the row says why
            trial.score.gate_summary = f"gate could not run: baseline: {type(exc).__name__}: {exc}"
            trial.score.detail["gate_error"] = f"baseline: {type(exc).__name__}: {exc}"
            return
        _apply_gate(
            trial,
            tree,
            replace(task, modules=modules),
            replace(gate, baseline=baseline, baseline_modules=record, baseline_for_modules=None),
            diff=diff,
        )
    if outside:
        trial.score.gate_summary += f"; not gated: {', '.join(outside)} (not modules of the build)"


#: The deviation a Node corpus's run records: Node rows are never pooled with Maven rows. Both
#: entry points append it for a `node` toolchain and never for `maven`.
NODE_GATE_DEVIATION = (
    "Node runs (02/11/2026): the gate is the Node differential gate (node_gate.py) over the "
    "repositories the arm touched, baselines per repository at gate time; a new figure generation, "
    "never pooled with Maven rows"
)


def _apply_node_gate(
    trial: Trial,
    repos: Mapping[str, Path],
    task: Task,
    gate: Gate,
    run_dir: Path,
    arm: str,
    trial_n: int,
) -> None:
    """Run the Node differential gate over `repos` (the arm's clones) and record it on the trial.

    The Node counterpart of `_apply_gate`, recording the same five facts the same way -
    `gate_ran`, `compiled`, `regressions`, `gate_summary`, `detail["gate"]` - so every consumer of the
    journal reads a Node row as it reads a Maven one. What differs is what runs: `run_node_gate` copies
    each repository to `run_dir/gate-<arm>-<trial>/<repo>/` (the arm's clone is its deliverable and
    gains neither an install nor a test report), installs and tests it one repository at a time under
    `GATE_LOCK` (one shared `.npm`, as the Maven gates share one `.m2`), and asks `baseline_for` for
    that repository's baseline only then - `baseline_outcomes_node` at the pin, cached under
    `runs/_baselines/node-baseline-<repo>-<sha12>-v4.json` (lazily per repository, never upfront for
    the corpus), consulting `gate.baseline_memory` first so an unusable verdict of an earlier arm's
    gate is raised at once rather than re-installed. The copies are removed afterwards, on every
    path; they are made under `gate.scratch` when the benchmark chose a local disk for them
    (AgentCore), the baseline clone with them (`work_dir=`), the results still under `_baselines`.
    The slot's `wait_s`/`width` ride in `detail["gate"]` and every progress event of the gate - a
    repository's start and end, a baseline's start and end - is one stderr line,
    `[<task>] gate <arm>: …`, which on AgentCore is the orchestrator's CloudWatch log and the only live
    sign of a gate at work. `detail["gate"]["baselines"]` records every baseline the gate asked for -
    `{<repo>: {tests, failing, source, elapsed_s, cached, prewarmed}}`, or `error` for one that could
    not be computed.

    Skipping and failing are recorded exactly as `_apply_gate` records them: a skipped gate leaves
    `gate_ran` false so it never reads as clean, and a gate that cannot run is a fact about the gate -
    the trial has been paid for - not grounds for losing the run. The corpus root is resolved inside
    the guarded block for the same reason: an unregistered corpus name must land in `gate_error`, not
    escape `run_multirepo_trial`.
    """
    if not gate.enabled:
        trial.score.gate_summary = "--skip-maven: validation gate not run"
        return
    baselines = run_dir.parent / "_baselines"
    npm = gate.npm or run_dir.parent / ".npm"
    # The copies go under the gate's scratch when one was chosen (AgentCore: the session's local
    # disk), else under the run directory, every docker run's shape.
    gate_dir = (gate.scratch or run_dir) / f"gate-{arm}-{trial_n}"
    # `run_node_gate` returns before asking for any baseline when it has no runtime, so the closure
    # never runs with `None`; the `or ""` only states that to the type checker.
    runtime = gate.runtime or ""
    prefix = f"[{task.id}] gate {arm}:"

    # What each baseline computation reported (`baseline_end`, by repository) and the record of
    # every baseline this gate asked for - the row's `baselines`.
    computed: dict[str, Mapping[str, Any]] = {}
    records: dict[str, dict[str, Any]] = {}
    prewarmed: list[str] = []

    def progress(repository: str, phase: str, fields: Mapping[str, Any]) -> None:
        if phase == "baseline_end" and "error" not in fields:
            computed[repository] = dict(fields)
        # One line per event, never raising - a print must not cost the gate.
        with contextlib.suppress(Exception):
            print(f"{prefix} {_gate_progress_text(repository, phase, fields)}", file=sys.stderr)

    try:
        root = corpus_root(get_corpus(task.corpus))

        def baseline_for(repo: str) -> dict[str, str]:
            return baseline_outcomes_node(
                root,
                gate.pins[repo],
                baselines,
                runtime,
                npm,
                gate.timeout_s,
                memory=gate.baseline_memory,
                progress=progress,
                work_dir=gate.scratch,
            )

        def recorded_baseline_for(repo: str) -> dict[str, str]:
            # The gate's own request, recorded whether it computed, read or could not.
            try:
                found = baseline_for(repo)
            except BaselineUnusable as exc:
                records[repo] = _unusable_baseline_record(str(exc), repo in prewarmed)
                raise
            with contextlib.suppress(Exception):
                records[repo] = _baseline_record(
                    repo, found, computed.get(repo), baselines, gate, repo in prewarmed
                )
            return found

        def recompute_baseline(repo: str, why: str) -> dict[str, str] | None:
            # The gate found the cached record worth less than its row; a record that was computed
            # again replaces the one this gate was first answered with.
            found = recompute_baseline_node(
                root,
                gate.pins[repo],
                baselines,
                runtime,
                npm,
                gate.timeout_s,
                why=why,
                memory=gate.baseline_memory,
                progress=progress,
                work_dir=gate.scratch,
            )
            if found is not None:
                with contextlib.suppress(Exception):
                    records[repo] = {
                        **_baseline_record(
                            repo, found, computed.get(repo), baselines, gate, repo in prewarmed
                        ),
                        "recomputed": why,
                    }
            return found

        def early_baseline_for(repo: str) -> dict[str, str]:
            # The worker's request at width 1 - the same computation, lock and cache file, on a
            # package cache of its own (npm's, and inside it yarn's and corepack's) that no running
            # gate reads or writes, discarded when the computation ends.
            own_cache = run_dir / EARLY_BASELINES_DIR / repo
            try:
                return baseline_outcomes_node(
                    root,
                    gate.pins[repo],
                    baselines,
                    runtime,
                    own_cache,
                    gate.timeout_s,
                    memory=gate.baseline_memory,
                    progress=progress,
                    work_dir=gate.scratch,
                )
            finally:
                shutil.rmtree(own_cache, ignore_errors=True)
                with contextlib.suppress(OSError):
                    own_cache.parent.rmdir()  # only once the last early cache is gone

        # With a widened gate phase the baselines this arm's diff needs and the cache lacks start
        # now, in the run's worker, while this gate waits for its slot and runs.
        prewarmed.extend(
            _prewarm_baselines(gate, repos, baselines, baseline_for, early_baseline_for)
        )
        with GATE_LOCK.slot() as slot:
            result: GateResult = run_node_gate(
                repos,
                gate.pins,
                recorded_baseline_for,
                gate_dir,
                gate.runtime,
                npm,
                gate.timeout_s,
                progress=progress,
                # The source each baseline was read from, so a row of another source is re-read
                # or marked incomparable instead of compared id by id.
                baseline_source_for=lambda repo: records.get(repo, {}).get("source"),
                baseline_recompute=recompute_baseline,
                # The closing lines each baseline's run kept, so a row that failed on the
                # network as its baseline did is named as such.
                baseline_tail_for=lambda repo: records.get(repo, {}).get("output_tail"),
            )
    except Exception as exc:  # noqa: BLE001 - as `_apply_gate`: the trial is paid for
        trial.score.gate_summary = f"gate could not run: {type(exc).__name__}: {exc}"
        trial.score.detail["gate_error"] = f"{type(exc).__name__}: {exc}"
        return
    finally:
        shutil.rmtree(gate_dir, ignore_errors=True)
    trial.score.gate_ran = result.ran
    trial.score.compiled = result.compiled
    trial.score.regressions = result.regressions
    trial.score.gate_summary = result.summary
    trial.score.detail["gate"] = result.as_dict()
    # Whether the baseline of an `exit_nonzero` row exited non-zero as well.
    fill_baseline_exit(trial.score.detail["gate"].get("by_service") or {}, baselines, gate.pins)
    _record_slot(trial, slot)
    if prewarmed:
        trial.score.detail["gate"]["prewarmed"] = prewarmed
    # The parts whose tests cannot run on this platform, `[]` for none.
    trial.score.detail["gate"]["ungated"] = ungated_rows(
        trial.score.detail["gate"].get("by_service")
    )
    # Always present on a gate that ran, `{}` when it asked for no baseline.
    trial.score.detail["gate"]["baselines"] = {name: records[name] for name in sorted(records)}


def _published_recipe(recipe_dir: Path | None) -> dict[str, dict[str, str]]:
    """The build properties per repository a pipeline run recorded in `recipe_dir`; `{}` for an
    agent arm, with the `build_recipe` setting off, or without a readable file. Never raises."""
    if recipe_dir is None:
        return {}
    try:
        from autonomous_agent.config import Settings

        if not Settings.from_env(dict(os.environ)).build_recipe:
            return {}
    except Exception:  # noqa: BLE001 - settings that do not resolve leave the gate as it was
        return {}
    return build_recipe.read(recipe_dir)


def _apply_estate_gate(
    trial: Trial,
    repos: Mapping[str, Path],
    task: Task,
    gate: Gate,
    run_dir: Path,
    arm: str,
    trial_n: int,
    *,
    recipe_dir: Path | None = None,
) -> None:
    """Gate the changed repositories of a registered estate, each by its own toolchain, and record
    one row.

    `gate.member_toolchains` says which is which: the Node repositories go through `_apply_node_gate`
    as a Node corpus's do; each Maven repository through `maven_repo_gate.gate_repository` - a copy
    of its pinned clone against a copy of the arm's clone, one at a time under `GATE_LOCK` on the
    gate's Maven repository cache; a repository without a toolchain is listed test-less. The rows
    are then settled together (`node_gate.settle`): totals, flags, summary and `coverage` - verified
    k of n, the unmeasured and the test-less repositories by name - are over all of them, whatever
    their number. A gate that cannot run is a fact about the gate, as everywhere.

    `recipe_dir` is the pipeline's run directory of the trial, `None` for an agent arm: the build
    properties recorded there for a Maven repository ride on its baseline and its changed build
    alike, and a repository the recipe does not name is built with the start repository's."""
    if not gate.enabled:
        trial.score.gate_summary = "--skip-maven: validation gate not run"
        return
    recipe = _published_recipe(recipe_dir)
    start_repo = getattr(task, "start_repo", None)
    kinds = gate.member_toolchains
    node = {name: path for name, path in repos.items() if kinds.get(name) == "node"}
    maven_repos = {name: path for name, path in repos.items() if kinds.get(name) == "maven"}
    rows: dict[str, dict[str, Any]] = {}
    extras: dict[str, Any] = {}
    if node:
        _apply_node_gate(trial, node, task, gate, run_dir, arm, trial_n)
        recorded = trial.score.detail.get("gate")
        if not isinstance(recorded, dict):
            return  # the Node gate could not run: `gate_error` and the summary say so
        rows.update(recorded.get("by_service") or {})
        extras = {k: v for k, v in recorded.items() if k not in GateResult().as_dict()}
    gate_dir = (gate.scratch or run_dir) / f"gate-{arm}-{trial_n}-maven"
    try:
        if maven_repos:
            pinned = corpus_root(get_corpus(task.corpus))
            m2 = gate.m2 or run_dir.parent / ".m2"
            with GATE_LOCK.slot() as slot:
                prepare = maven_repo_gate.Preparation(
                    pinned=pinned,
                    members=sorted(name for name, kind in kinds.items() if kind == "maven"),
                    changed=maven_repos,
                    scratch=gate_dir / "prepared",
                    cache=m2,
                    runtime=gate.runtime or "",
                    timeout_s=gate.timeout_s,
                )
                for name in sorted(maven_repos):
                    print(f"[{task.id}] gate {arm}: {name} (maven) started", file=sys.stderr)
                    baseline_tree = gate_dir / f"{name}-baseline"
                    changed_tree = gate_dir / name
                    _copy_tree_without_metadata(pinned / name, baseline_tree, skip={".git"})
                    _copy_tree_without_metadata(maven_repos[name], changed_tree, skip={".git"})
                    rows[name] = maven_repo_gate.gate_repository(
                        name,
                        baseline_tree,
                        changed_tree,
                        runtime=gate.runtime or "",
                        cache=m2,
                        timeout_s=gate.timeout_s,
                        prepare=prepare,
                        properties=build_recipe.properties_of(recipe, name, start_repo),
                        recipe_source=build_recipe.source_of(recipe, name, start_repo)
                        or build_recipe.OWN_ENTRY,
                    )
                    print(
                        f"[{task.id}] gate {arm}: {name} (maven) {rows[name]['built']}, "
                        f"{rows[name]['tests']} tests",
                        file=sys.stderr,
                    )
            if not node:
                extras["wait_s"] = float(slot.waited_s)
                extras["width"] = int(slot.width)
        for name in sorted(repos):
            if name not in rows:
                rows[name] = maven_repo_gate.no_toolchain_row()
        result = settle_gate(GateResult(ran=True, by_service=rows))
        # A registered estate records its coverage whatever the number of changed repositories.
        result.coverage = gate_coverage_of(rows)
    except Exception as exc:  # noqa: BLE001 - as `_apply_gate`: the trial is paid for
        trial.score.gate_summary = f"gate could not run: {type(exc).__name__}: {exc}"
        trial.score.detail["gate_error"] = f"{type(exc).__name__}: {exc}"
        return
    finally:
        shutil.rmtree(gate_dir, ignore_errors=True)
    trial.score.gate_ran = result.ran
    trial.score.compiled = result.compiled
    trial.score.regressions = result.regressions
    trial.score.gate_summary = result.summary
    trial.score.detail["gate"] = {**extras, **result.as_dict()}
    trial.score.detail["gate"]["toolchains"] = {
        name: kinds.get(name, "none") for name in sorted(rows)
    }


def _baseline_record(
    repo: str,
    found: Mapping[str, str],
    reported: Mapping[str, Any] | None,
    baselines: Path,
    gate: Gate,
    prewarmed: bool,
) -> dict[str, Any]:
    """One repository's entry of the gate row's `baselines`:
    `node_gate.baseline_record` of the outcomes the gate was answered with. `reported` is the
    `baseline_end` event of a computation made for this gate (by its own request or its early
    worker) - its `source` and `elapsed_s`, `cached: false`; without one the answer was read:
    `cached: true`, 0 s, the source from the baseline's sidecar (`baseline_source`). Either way a
    baseline that left nothing to read carries its sidecar's `output_tail`."""
    tail = baseline_output_tail(baselines, gate.pins[repo])
    if reported is not None:
        source = reported.get("source")
        return baseline_record(
            repo,
            found,
            source=source if isinstance(source, str) else None,
            elapsed_s=float(reported.get("elapsed_s") or 0.0),
            cached=False,
            prewarmed=prewarmed,
            output_tail=tail,
        )
    return baseline_record(
        repo,
        found,
        source=baseline_source(baselines, gate.pins[repo]),
        elapsed_s=0.0,
        cached=True,
        prewarmed=prewarmed,
        output_tail=tail,
    )


#: How much of an unusable baseline's first line its record keeps - the progress line's cut.
BASELINE_ERROR_CHARS = 160


def _unusable_baseline_record(message: str, prewarmed: bool) -> dict[str, Any]:
    """The `baselines` entry of a repository whose baseline could not be computed: no
    counts, the first line of the reason as `error` (the row's `baseline_error` holds all of it)."""
    first = message.splitlines()[0] if message else ""
    return {
        "tests": None,
        "failing": None,
        "source": None,
        "elapsed_s": None,
        "cached": False,
        "prewarmed": prewarmed,
        "error": first[:BASELINE_ERROR_CHARS],
    }


#: Under the run directory: the package caches of the early baselines `--early-baselines` starts
#: at gate width 1, one directory per repository, each removed when its
#: computation ends and the folder with the last of them.
EARLY_BASELINES_DIR = "early-baselines-cache"


def early_baselines_refusal(runtime: str | None) -> str | None:
    """Why `--early-baselines` cannot be honoured under `runtime`, else `None`.
    Only a container runtime qualifies: every gate and baseline run is then its own
    container, with its own network namespace. In-process (`LOCAL_RUNTIME`, the AgentCore gate) a
    baseline beside a running gate shares the namespace, and a baseline that lost a port to the
    gate would be cached red - refused before spend, never worked around."""
    if runtime and runtime != LOCAL_RUNTIME:
        return None
    return (
        f"--early-baselines needs a container runtime, not {runtime or 'none'!r}: in-process a "
        "baseline beside a running gate shares its network namespace, and one that lost a port "
        "to the gate would be cached red"
    )


def _prewarm_baselines(
    gate: Gate,
    repos: Mapping[str, Path],
    baselines: Path,
    baseline_for: Callable[[str], dict[str, str]],
    early_baseline_for: Callable[[str], dict[str, str]] | None = None,
) -> list[str]:
    """Start, in `gate.prewarm`, the baselines of `repos` that have a pin and no cache file, and
    return their names; `[]` - nothing started, every baseline computed inside
    the gate - at the default width of 1 and under the in-process runtime.

    A baseline beside a running gate is a second install and test run on the same box, sharing the
    install cache the serialised gates never shared: the operator allows that by widening the gate
    phase (`--gate-width`), never by default. In-process (`LOCAL_RUNTIME`, AgentCore) the two runs
    would also share one network namespace, and a baseline that lost a port to a gate would be
    cached red. The worker calls `baseline_for`, the gate's own closure, so the cache file has one
    writer path. Never raises.

    At width 1 with `gate.early_baselines` (`--early-baselines`) the worker
    starts too, calling `early_baseline_for` - the same computation on a package cache of its own,
    so the shared cache keeps its one user. Above width 1 nothing changes, with or without the
    option; in-process nothing starts either way.
    """
    try:
        if not gate.runtime or gate.runtime == LOCAL_RUNTIME:
            return []
        if GATE_LOCK.width > 1:
            worker = baseline_for
        elif gate.early_baselines and early_baseline_for is not None:
            worker = early_baseline_for
        else:
            return []
        wanted = [
            name
            for name in sorted(repos)
            if name in gate.pins and not baseline_cache_path(baselines, gate.pins[name]).exists()
        ]
        return gate.prewarm.submit(wanted, worker)
    except Exception:  # noqa: BLE001 - an early start that cannot be made costs nothing
        return []


def _gate_progress_text(repository: str, phase: str, fields: Mapping[str, Any]) -> str:
    """The text after `[<task>] gate <arm>:` for one `node_gate.Progress` event:
    `<repo> start` · `<repo> end built=<built> tests=<n> elapsed=<clock>` · `baseline <repo> start` ·
    `baseline <repo> end tests=<n> elapsed=<clock>` (or `… end error=<first line> elapsed=<clock>`);
    `unmeasured` in place of `tests=1` when the event's `source` is `exit_code`.
    """
    subject = f"baseline {repository}" if phase.startswith("baseline") else repository
    if phase.endswith("start"):
        return f"{subject} start"
    parts = [f"{subject} end"]
    if "built" in fields:
        parts.append(f"built={fields['built']}")
    if "error" in fields:
        first = str(fields["error"]).splitlines()[0] if str(fields["error"]) else ""
        parts.append(f"error={first[:160]}")
    if fields.get("source") == "exit_code":
        # The exit code alone was read - no test was counted.
        parts.append("unmeasured")
    elif "tests" in fields:
        parts.append(f"tests={fields['tests']}")
    if "elapsed_s" in fields:
        parts.append(f"elapsed={_clock_text(float(fields['elapsed_s']))}")
    return " ".join(parts)


@dataclass
class Estate:
    """A running multi-repo estate: N bare repos served over ``git://``."""

    bare: Path
    services: list[str]
    daemon: Any


def multirepo_m2_overrides(corpus_root: Path, toolchain: str) -> dict[str, str]:
    """The trial-cache files a
    multirepo trial of a Maven corpus needs - the corpus root pom with the build overlay
    (`corpus_overlay.JAVA21_OVERLAY`), at its own coordinates - or `{}` (another toolchain, no root
    pom, or a pom naming no coordinates)."""
    if toolchain != "maven":
        return {}
    pom = corpus_root / "pom.xml"
    if not pom.is_file():
        return {}
    from autonomous_agent.harness.corpus_overlay import parent_pom_override

    override = parent_pom_override(pom.read_text(encoding="utf-8"), JAVA21_OVERLAY)
    return dict([override]) if override else {}


# --- a trial in two phases: the session, then its gate --------------------------------------------
#
# The two trial bodies are generators: they run up to the captured diff, `yield`
# the trial as it stands - session ended, usage priced, diff on disk - and on the next step score it,
# gate it and tear it down. `finish_trial` drives one to its end, which is `run_trial`;
# `--defer-gates` (`abx_benchmark`) takes the first step on the arm's worker and hands the second
# to the arm's gate worker (`abx_orchestrator.DeferredGates`), so the next trial starts meanwhile.
#
# Nothing of trial n is reused by trial n+1 - every name carries the trial number: the tree
# (`wt-<arm>-<n>`), the caches (`cache-<arm>-<n>`), the CLI's configuration directory
# (`claude-config-<arm>-<n>`), the arm's and arm X's run container (`container_name(run, <arm>-<n>)`),
# the stream, the diff, the origin patch, arm X's run directory (`<task>-x-<n>`), the gate's copies
# (`gate-<arm>-<n>`) and the reassembled reactor (`mono-<arm>-<n>`). What the trials share is what the
# arms already share and serialise: the journal, the corpus checkout, the gate slots and the baseline.

#: What a trial body is: it yields the trial once, when its session has ended and its diff is
#: captured, and returns it scored, gated and torn down.
TrialPhases = Generator[Trial, None, Trial]

#: The disclosed deviation of a run with `--defer-gates` on and two or more trials per arm,
#: appended by the benchmark before the scheduling sentence: a separate condition for
#: comparisons - the gate of an arm's trial ran beside that arm's next trial.
DEFERRED_GATES_DEVIATION = (
    "gates deferred (`--defer-gates`, AA-866, 13/11/2026): an arm's next trial started as soon as "
    "the previous trial's session had ended and its diff was captured, and that trial's gate and "
    "scoring ran on the arm's gate worker beside it — every trial after an arm's first measured its "
    "wall clock while a gate's containers ran on the same box, so its wall-clock figures do not "
    "pool with a run whose gates were not deferred; tokens, cost, recall and the gate's verdicts "
    "are unaffected, and the journal holds each trial once, when its gate finished"
)


def finish_trial(phases: TrialPhases) -> Trial:
    """Drive a trial body to its end and return the trial - both steps on the calling thread.
    A body that ends before it yields
    (nothing to gate) is finished by the first step."""
    try:
        next(phases)
        next(phases)
    except StopIteration as done:
        trial = done.value
        if not isinstance(trial, Trial):
            raise TypeError("a trial body ended without returning its trial") from None
        return trial
    phases.close()
    raise RuntimeError("a trial body yielded twice: it has one point between session and gate")


def trial_phases(
    task: Task,
    arm: str,
    trial: int,
    run_dir: Path,
    corpus: Corpus,
    root: Path,
    gate: Gate,
    model: str | None,
    timeout_s: int,
    *,
    estate: Estate | None = None,
    **keywords: Any,
) -> TrialPhases:
    """`run_trial`'s arguments, its trial as a two-phase body: the mono body, or the
    multirepo one when `estate` is set - with the keywords `run_trial` hands that twin (the three it
    drops are dropped here too). The caller takes the first step where the session may run and the
    second wherever the gate may wait (`abx_benchmark`, `--defer-gates`)."""
    if estate is not None:
        for mono_only in ("observability_detail", "env", "work_root_chooser"):
            keywords.pop(mono_only, None)
        return _multirepo_trial_phases(
            task, arm, trial, run_dir, corpus, root, estate, gate, model, timeout_s, **keywords
        )
    return _mono_trial_phases(
        task, arm, trial, run_dir, corpus, root, gate, model, timeout_s, **keywords
    )


def run_multirepo_trial(
    task: Task,
    arm: str,
    trial: int,
    run_dir: Path,
    corpus: Corpus,
    root: Path,
    estate: Estate,
    gate: Gate,
    model: str | None,
    timeout_s: int,
    *,
    artifacts_dir: Path,
    require_sandbox: bool = True,
    keep_worktree: bool = True,
    launcher: Any | None = None,
    backend: str | None = None,
    invocation_id: str | None = None,
    runtime: str | None = None,
    inner_sandbox: bool = True,
    storage: Storage | None = None,
    explicit_cap: bool = True,
) -> Trial:
    """One trial against the split estate: the arm starts inside one repository.

    Differs from the mono path in four ways, each forced by the layout:
    the arm gets a clone of its starting repository instead of the whole tree;
    both arms are told how to reach the others, in a preamble appended verbatim to each;
    repositories cloned are counted from the filesystem rather than the transcript,
    because a refused clone still leaves a `git clone` in the stream; and the diff is
    collected across every repository the arm cloned, shaped like a monorepo diff so the
    scorers need not know which layout produced it.

    `storage` is the run's policy (`abx_benchmark` chooses it pre-spend).
    Under `local-first` every arm's trial root
    is made under the work root (`worktree_for(..., layout="multirepo")`); arm X's `run_arm_x` gets a
    `workspace_origin` with `members` on AgentCore; an agent arm under a launcher gets **no clone
    before the launch** - the launch carries the members origin, the harness scores the diff the arm
    server published and rebuilds the touched repositories once under its root for the gate and the
    kept tree. `None` or `mounted`: the run directory, the clone, `collect`.
    """
    return finish_trial(
        _multirepo_trial_phases(
            task,
            arm,
            trial,
            run_dir,
            corpus,
            root,
            estate,
            gate,
            model,
            timeout_s,
            artifacts_dir=artifacts_dir,
            require_sandbox=require_sandbox,
            keep_worktree=keep_worktree,
            launcher=launcher,
            backend=backend,
            invocation_id=invocation_id,
            runtime=runtime,
            inner_sandbox=inner_sandbox,
            storage=storage,
            explicit_cap=explicit_cap,
        )
    )


def _multirepo_trial_phases(
    task: Task,
    arm: str,
    trial: int,
    run_dir: Path,
    corpus: Corpus,
    root: Path,
    estate: Estate,
    gate: Gate,
    model: str | None,
    timeout_s: int,
    *,
    artifacts_dir: Path,
    require_sandbox: bool = True,
    keep_worktree: bool = True,
    launcher: Any | None = None,
    backend: str | None = None,
    invocation_id: str | None = None,
    runtime: str | None = None,
    inner_sandbox: bool = True,
    storage: Storage | None = None,
    explicit_cap: bool = True,
) -> TrialPhases:
    """`run_multirepo_trial`'s body in two phases: everything up to the
    captured diff, one `yield` of the trial as it stands, then scoring, the gate and the
    teardown. `finish_trial` drives it to its end."""
    # The overlaid root pom in every arm's Maven cache, at its coordinates - a split
    # repository's `<parent>` resolves there, not to the snapshot's un-overlaid copy. `{}` for Node.
    m2_overrides = multirepo_m2_overrides(root, gate.toolchain)
    m2_keyword: dict[str, Any] = {"m2_overrides": m2_overrides} if m2_overrides else {}
    from autonomous_agent.harness import multirepo as multirepo_mod

    t = Trial(task_id=task.id, arm=arm, trial=trial, status="ok", layout="multirepo")
    run_stopped.LIVE.start(t)  #: live until its row is journalled
    trial_root = worktree_for(run_dir, arm, trial, storage, layout="multirepo")
    # The arm's own record, for the overreach notes: the transcript for arms A/B, the run directory
    # for arm X. Declared before the branch for the same reason `ledger` is.
    stream_path: Path | None = None
    aa_run: Path | None = None
    # On AgentCore every role, child and arm is its own session, so neither the
    # loopback daemon nor the harness-side clone tool reaches them; every arm reads the contained text
    # with the real EFS paths there (`BareRemote` serves the estate).
    on_agentcore = backend == multirepo_mod.AGENTCORE_BACKEND
    # An agent arm whose tree the arm server materialises on its own disk - a launcher,
    # the agentcore backend and a local-first policy. Arm X's roles materialise from the origin on
    # AgentCore whatever the policy, so its origin needs no such flag.
    local_first = (
        on_agentcore
        and storage is not None
        and storage.policy == STORAGE_LOCAL_FIRST
        and storage.local_work is not None
    )
    local_first_arm = local_first and arm in AGENT_ARMS and launcher is not None
    members_origin: dict[str, Any] | None = (
        _multirepo_origin(estate, task.start_repo, multirepo_mod.members_of)
        if on_agentcore
        else None
    )
    if local_first_arm:
        # No clone before the launch: the root is a name the launch is built against and the place
        # the tree is rebuilt afterwards; `cwd`/`scratch` are where that rebuild puts them.
        cwd, scratch = trial_root / task.start_repo, trial_root / "scratch"
    else:
        cwd, scratch = multirepo_mod.prepare_workspace(estate.daemon, task.start_repo, trial_root)
    # On AgentCore every session links `/workspace` to its local root (the start clone at
    # `/workspace/<start>`, `scratch/` beside it), so the preambles name the session's view of the
    # scratch; the estate stays the real bare path (every runtime mounts it at the same place).
    session_scratch = f"{CONTAINER_WORKSPACE}/scratch" if on_agentcore else str(scratch)
    # On the docker backend arm X runs in its run container (the mono layout's)
    # with the estate mounted read-only, so its text is the agent arms' container-path text;
    # only `--no-sandbox` (no container at all) keeps the loopback daemon and the host paths.
    x_in_run_container = not on_agentcore and require_sandbox
    if on_agentcore:
        preamble = multirepo_mod.contained_preamble(
            task.start_repo, estate.services, estate=str(estate.bare), scratch=session_scratch
        )
    elif x_in_run_container:
        preamble = multirepo_mod.contained_preamble(
            task.start_repo,
            estate.services,
            estate=CONTAINER_ESTATE,
            scratch=f"{CONTAINER_WORKSPACE}/scratch",
        )
    else:
        preamble = multirepo_mod.environment_preamble(
            task.start_repo, estate.daemon, estate.services, scratch
        )
    (run_dir / "environment-preamble.txt").write_text(preamble, encoding="utf-8")
    # The agent arms are contained and the loopback daemon is out of their reach,
    # so their text names the estate's bare mirrors - at the container paths under docker (the
    # read-only `ArmMounts.estate` bind, the trial root at the workspace), at the real paths under a
    # launcher (the shared file system is at the same place on both sides). Arm X keeps `preamble`.
    if launcher is None and not on_agentcore:
        arms_layout = multirepo_mod.contained_preamble(
            task.start_repo,
            estate.services,
            estate=CONTAINER_ESTATE,
            scratch=f"{CONTAINER_WORKSPACE}/scratch",
        )
    else:
        # The arms' text keeps the trial root's real path — the arm server substitutes
        # `tree_placeholder` (that path) with the session's local root in every argv element, and it
        # links no `/workspace` (only the Developer-family sessions do); arm X's roles read
        # `session_scratch`.
        arms_layout = multirepo_mod.contained_preamble(
            task.start_repo, estate.services, estate=str(estate.bare), scratch=str(scratch)
        )
    # The agent arms' text ends with the cost brief; arm X's does not.
    arms_preamble = multirepo_mod.arms_text(arms_layout)
    (run_dir / "environment-preamble-arms.txt").write_text(arms_preamble, encoding="utf-8")
    evidence: list[str] = []
    # Declared before the branch so the export below can be conditioned on the arm rather
    # than on whether a name happens to be bound.
    ledger: dict[str, Any] = {}
    api_error_exit = False  # set by an agent arm's exit handling
    other_names = sorted(servers_of_arm(other_mcp_servers(), arm))
    print(granted_line(task.id, arm, trial, other_names), file=sys.stderr)
    try:
        if arm in AGENT_ARMS:
            # Arm B gets the Lorekeeper server; arm A gets `None` and is otherwise identical.
            # `write_mcp_config` is not called at all for arm A - not called and its result
            # discarded - so an arm-A run leaves no `mcp.json` it could be accused of having read.
            mcp_config = write_mcp_config(run_dir / "mcp.json") if arm == SINGLE_AGENT_ARM else None
            other_config = write_arm_other_mcp_config(run_dir, arm)
            stream = run_dir / f"stream-{arm}-{trial}.jsonl"
            stream_path = stream
            # The trial root is the arm's workspace and the start clone its working
            # directory - the scratch beside the clone is then under the one worktree mount,
            # and the derived names
            # (`trial_slug`, `run_dir = worktree.parent`, config, cache and MCP files) are the trial's.
            # Under local-first the root is the placeholder (not created), the launch
            # carries the members origin and `diff_path`, and the server's exit record comes back
            # through `exit_record`; the three keywords are absent otherwise (`_local_first_keywords`).
            exit_record: dict[str, Any] = {}
            diff_path = run_dir / f"diff-{arm}-{trial}.patch"
            t.metrics, t.status, t.reason = run_agent_arm(
                task,
                trial_root,
                stream,
                mcp_config,
                model,
                timeout_s,
                prompt_suffix=arms_preamble,
                extra_dirs=(scratch,),
                workdir=task.start_repo,
                estate=estate.bare,
                other_mcp_config=other_config,
                launcher=launcher,
                invocation_id=invocation_id,
                toolchain=gate.toolchain,
                **m2_keyword,
                # The canary's measurement, as the mono path hands it - without it the CLI
                # sandbox is on, and where bubblewrap cannot create a namespace every `Bash` fails.
                inner_sandbox=inner_sandbox,
                # The run directory rides with the origin - the trial root's
                # parent is the work root under local-first, and the arm server refuses a launch file there.
                **_local_first_keywords(
                    members_origin if local_first_arm else None, diff_path, exit_record, run_dir
                ),
            )
            # An API error before the first turn stops the run and skips this arm's gate.
            api_error_exit = _api_error_arm_exit(t)
            t.read_boundary = trial_read_boundary(inner_sandbox=inner_sandbox)
            t.context_bound = trial_context_bound()
            t.artifacts = {"stream": stream.name, "trial_root": trial_root.name}
            _record_tool_usage(t, run_dir, task.id, _usage_of_stream(stream, arm, other_names))
            # The jail is the whole trial root, not the one repository the arm started in: every
            # repository it cloned lives under there and none of them is a reach outside.
            # `contained`: as in `run_trial` - `run_agent_arm` ran the container or raised.
            _record_outside_reach(t, stream, trial_root, contained=True)
            record_bedrock_cost(t, model=model)
            record_cache_baseline(t, run_dir)
        elif arm != PIPELINE_ARM:
            raise ValueError(_unknown_arm(arm))
        else:
            run_id = f"{task.id}-{PIPELINE_ARM}-{trial}"
            # The jail is the whole trial root, not one repository: the arm may
            # legitimately edit any repository it cloned, and all of them live under
            # this directory. Narrower would forbid the work; wider would stop the
            # Guardrail meaning anything.
            # The layout charges a clone to read a peer, and the pipeline ships with nothing that
            # can pay it - arm B gets `Bash` for this. The capability is the harness's, not the
            # product's: `extra_developer_tools` defaults to empty, so no other run is affected.
            # The run container of the mono layout, resolved the same
            # way - `None` on AgentCore and under `--no-sandbox`, else the dispatcher's runtime or the
            # gate's, else a refusal before the trial starts. Without it arm X's `bash` would run
            # on the host and read the host's filesystem.
            arm_x_rt = (
                None
                if on_agentcore
                else arm_x_runtime(runtime, gate.runtime, require_sandbox=require_sandbox)
            )
            # What a session rebuilds this root from - the start mirror, its HEAD and
            # every member of the estate; on AgentCore only, as `run_trial` hands it,
            # so a docker call carries no such keyword.
            origin_keyword: dict[str, Any] = (
                {"workspace_origin": members_origin} if members_origin is not None else {}
            )
            t.metrics, ledger, t.status, t.reason, t.sandbox, t.usage_audit = run_arm_x(
                task,
                run_id,
                run_dir / "aa-runs",
                trial_root,
                timeout_s,
                artifacts_dir=artifacts_dir,
                **explicit_cap_forward(explicit_cap),
                manifest_extra={
                    "arm": arm,
                    # The vocabulary the letter above is stated in - a manifest outlives the
                    # vocabulary it was written under, exactly as the journal does.
                    "arm_naming": ARM_NAMING,
                    "trial": trial,
                    "layout": "multirepo",
                    "model": model or "",
                    "harness_run_id": run_dir.name,
                },
                prompt_suffix=preamble,
                require_sandbox=require_sandbox,
                # A harness-side tool does not reach AgentCore's role sessions (they clone
                # with the file protocol, as the preamble says). Nor is it needed in the run
                # container, whose shells clone from the read-only estate mount; `--no-sandbox` keeps it.
                extra_developer_tools=(
                    []
                    if on_agentcore or arm_x_rt is not None
                    else [build_clone_tool(estate.daemon, estate.services, scratch)]
                ),
                backend=backend,
                invocation_id=invocation_id,
                # The gate's toolchain reaches the settings and the run container.
                toolchain=gate.toolchain,
                **m2_keyword,
                # The children's brief names the clone source - the real path on AgentCore,
                # the estate mount's in the run container.
                estate_source=(
                    str(estate.bare)
                    if on_agentcore
                    else CONTAINER_ESTATE if arm_x_rt is not None else None
                ),
                runtime=arm_x_rt,
                # Named on every path, `--no-sandbox` included - `run_arm_x`
                # mounts it only into a run container, and lists its names for the design gate.
                estate=estate.bare,
                # The run-container shape - the product's default would put the
                # roles in role containers, which mount no estate, so no peer could be cloned.
                contained_roles=None if on_agentcore else False,
                **origin_keyword,
            )
            aa_run = Path(ledger.get("run_dir") or (run_dir / "aa-runs" / run_id))
            evidence = _evidence_from_run(aa_run)
            # Arm X only, and read from the ledger the run wrote rather than threaded out of
            # `run_arm_x`: `dict(ledger)` shares the counter map, so this sees exactly the
            # numbers that were copied onto `t.metrics` there. See `_counter_audit`.
            t.counter_audit = _counter_audit(ledger)
            # And out of the same ledger, for the same reason: which stories the Developer's fan-out
            # actually delivered. `{}` on a run that did not fan out. See `_fan_out_record`.
            t.developer_fan_out = _fan_out_record(ledger)
            # And what the pass delivered against its design: the product's account when
            # the run wrote one, else the plan's own ticks. `None` throughout when neither is readable
            # - never `False`, which would say "measured incomplete". See `delivery_completion`.
            completion = delivery_completion(ledger, aa_run)
            t.complete = completion.complete
            t.metrics.stories_built = completion.stories_built
            t.metrics.stories_partial = completion.stories_partial
            t.metrics.stories_not_built = completion.stories_not_built
            t.metrics.tasks_done = completion.tasks_done
            t.artifacts = {
                "aa_run_dir": str(aa_run),
                "trial_root": trial_root.name,
                # Read out of the ledger rather than recomputed, exactly as `aa_run_dir` is:
                # the collision suffix means the harness cannot derive the name it got.
                "artifacts_dir": str(ledger.get("artifacts_dir") or ""),
            }
            _record_tool_usage(t, run_dir, task.id, _usage_of_trace(aa_run, other_names))
            # The same jail as the agent arms' above: the whole trial root. The run
            # container makes every `bash` attempt's path the container's, as on the mono layout.
            _record_outside_reach(
                t,
                aa_run / "trace.jsonl",
                trial_root,
                scan=outside_reach_trace,
                contained_shell=arm_x_rt is not None,
            )
            record_bedrock_cost(t, model=model)
            record_cache_baseline(t, run_dir)

        # Where the root really is and which policy placed it there; `trial_root`
        # keeps its name in `artifacts` (every reader resolves it against the run directory).
        t.artifacts["worktree_path"] = str(trial_root)
        if storage is not None:
            t.artifacts["storage_policy"] = storage.policy
            t.artifacts["storage_reason"] = storage.reason
        if local_first_arm:
            # The diff the arm server published (repository-prefixed, `multi_patch` -
            # `collect`'s shape), else nothing and the row says which; the clones from the exit
            # record's walk of the session's root; then the root rebuilt once here - fresh clones from
            # the estate with the diff landed - for the gate's copies, the overreach roots and the kept
            # tree. `collect` is not re-run: the published diff is the trial's.
            from extensions.agentcore.local_tree import repos_of

            diff, t.artifacts["diff_source"] = _published_diff(diff_path, exit_record)
            touched = [repo for repo in repos_of(diff) if repo]
            materialised = exit_record.get("materialised")
            seen_repos = materialised.get("repos") if isinstance(materialised, Mapping) else None
            names = {str(r) for r in seen_repos} if isinstance(seen_repos, list) else set()
            t.metrics.repos_cloned = len(names - {task.start_repo})
            t.metrics.cloned_repo_names = sorted(names - {task.start_repo})
            t.artifacts["tree_rebuilt"] = _rebuild_multirepo_root(
                estate, task.start_repo, members_origin, trial_root, diff
            )
            cloned = multirepo_mod.cloned_repos(cwd, scratch, estate.services)
        else:
            # The repository map once per trial - `collect` and the Maven
            # reassembly read it rather than walking the scratch again (a walk of an installed
            # clone's dependency tree is slow over EFS).
            cloned = multirepo_mod.cloned_repos(cwd, scratch, estate.services)
            t.metrics.repos_cloned = len(set(cloned) - {task.start_repo})
            t.metrics.cloned_repo_names = sorted(set(cloned) - {task.start_repo})

            diff, touched = multirepo_mod.collect(cwd, scratch, estate.services, repos=cloned)
        (run_dir / f"diff-{arm}-{trial}.patch").write_text(diff, encoding="utf-8")
        if arm == PIPELINE_ARM:
            # `trial_root` is the jail, so every repository the arm cloned or edited is under
            # it; the service list is what turns a path into a `<repo>/` bucket.
            _export_developer_artifacts(ledger, trial_root, repo_names=estate.services)
        run_stopped.LIVE.session_ended(t)  #: priced, the diff on disk
        yield t  # the session has ended and its diff is on disk (`trial_phases`)
        t.score = score_diff(
            diff, touched, task.expect_touched, task.invariant, root, corpus.pinned_sha
        )
        t.score.detail["evidence_cited"] = evidence[:20]

        # The estate is split for the arm's benefit, not the compiler's: Maven still
        # needs the reactor. Reassembly copies each edited repository over its directory
        # in a fresh worktree at the pin, which changes nothing the arm saw.
        if _skip_gate_without_change(t, diff, api_error_exit=api_error_exit):
            pass  # nothing changed - no gate, no gate slot, recall not measured
        elif gate.enabled:
            if gate.member_toolchains:
                # A registered estate - each changed repository (and the one
                # the arm started in) by its own toolchain, one row.
                repos = {n: p for n, p in cloned.items() if n in touched or n == task.start_repo}
                _apply_estate_gate(t, repos, task, gate, run_dir, arm, trial, recipe_dir=aa_run)
            elif gate.toolchain == "node":
                # A Node corpus has no reactor to rebuild and the clone is
                # the arm's deliverable, so the Node gate judges copies of the repositories the arm
                # touched plus the one it started in - no `mono-<arm>-<trial>` worktree, no overlay.
                repos = {n: p for n, p in cloned.items() if n in touched or n == task.start_repo}
                _apply_node_gate(t, repos, task, gate, run_dir, arm, trial)
            else:
                mono = run_dir / f"mono-{arm}-{trial}"
                make_worktree(root, mono, corpus.pinned_sha, overlay=JAVA21_OVERLAY)
                try:
                    for svc, repo in sorted(cloned.items()):
                        target = mono / svc
                        if not target.exists():
                            continue
                        shutil.rmtree(target)
                        _copy_tree_without_metadata(repo, target, skip={".git"})
                    _apply_gate(t, mono, task, gate, diff=diff)
                finally:
                    remove_worktree(root, mono)
        outside_gate.record(t, diff)  #: the tests the arm added that no gate ran
        _record_partial_work(t, stream_path)
        record_test_repairs(
            t,
            stream=stream_path,
            ledger=ledger if arm == PIPELINE_ARM else None,
            diff=diff,
            tree=trial_root,  # places a test id in its repository
        )
        # Arm X's container wrote into the trial root as root; hand it back to the
        # operator so the kept tree is theirs. The gate ran on the reassembled copy.
        t.artifacts["ownership"] = restore_ownership(trial_root, gate.runtime)
        # After the gate, so a note can quote the service's verdict; before teardown, because the
        # transcript and the plan are read from the run directory, which outlives it either way.
        _record_overreach_notes(
            t, diff, stream=stream_path, roots=(trial_root, scratch), aa_run=aa_run
        )
    finally:
        # Kept by default - the tree is the arm's deliverable, and a patch is not
        # browsable; `--remove-worktrees` removes it. Recorded either way.
        if keep_worktree:
            t.artifacts["worktree_kept"] = "yes"
        else:
            t.artifacts["worktree_kept"] = "removed"
            shutil.rmtree(trial_root, ignore_errors=True)
    return t


#: The span every trial runs under and
#: the role the harness's attributes carry. The arm's own session (a docker container, an AgentCore
#: session) opens its own `aa.launch` span; this one is the harness's view of the trial.
TRIAL_SPAN_NAME = "aa.trial"
HARNESS_ROLE = "harness"


def trial_observation(
    run_dir: Path,
    arm: str,
    trial: int,
    task_id: str,
    invocation_id: str | None,
    observability_detail: str | None,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, dict[str, str] | None]:
    """The detail this trial is observed at and its span attributes - `None` when nothing observes it.

    The detail is the caller's word (the benchmark resolves it once), else `AA_OBSERVABILITY_DETAIL`
    in the environment, else the default; a bad environment word is the default, not a failed trial
    (the benchmark refuses it before spend; a harness driven otherwise should not die here). Nothing
    is observed when the detail is `off` or `observability_enabled(environ)` is false, and a
    credential-shaped id costs the observation, never the trial.
    """
    env = os.environ if environ is None else environ
    try:
        detail = observability_detail or observability.resolve_detail(env)
    except ValueError:
        detail = observability.DETAIL_DETAILED
    if detail == observability.DETAIL_OFF or not observability.observability_enabled(env):
        return detail, None
    try:
        attributes = observability.launch_attributes(
            invocation_id=invocation_id or run_dir.name,
            run_id=run_dir.name,
            role=HARNESS_ROLE,
            kind="trial",
            arm=arm,
            task=task_id,
            attempt=trial,
        )
    except ValueError as exc:
        print(f"observability: trial {arm}-{trial} unobserved - {exc}", file=sys.stderr)
        return detail, None
    return detail, attributes


# --- where arm X's tree lives -------------------------------------------------------------------
#
# On AgentCore the run directory is EFS, and a tree
# there costs a per-file NFS round trip on every `npm ci`, every jest run and every `rm -rf`.
# Under the agentcore backend
# arm X's worktree is made under the orchestrator session's local disk instead -
# `choose_work_root(env).path / <run_dir name> / wt-x-<trial>` - and everything downstream takes the
# path it is given. Docker keeps the run directory (local disk already);
# a session without 2 GiB free keeps the run directory
# with the chooser's reason. Recorded in run-meta as `storage_policy`, `storage_reason`,
# `local_work`, `worktrees`, and said pre-spend beside the gate-scratch line.

#: The ledger key the AgentCore dispatcher reads the origin from (`AgentCoreDispatcher.LEDGER_ORIGIN_KEY`).
LEDGER_ORIGIN_KEY = "workspace_origin"
#: `storage_policy` values.
STORAGE_LOCAL_FIRST = "local-first"
STORAGE_MOUNTED = "mounted"
#: `storage_reason` when the backend or the layout, not the disk, decided.
STORAGE_REASON_DOCKER = "docker backend"
#: A `storage_reason` no run writes: the multirepo layout reads `local-first` on
#: AgentCore like the mono one. Read by the readers of run-meta files that carry it.
STORAGE_REASON_MULTIREPO = "multirepo layout"


@dataclass(frozen=True)
class Storage:
    """Where this run's arm-X tree lives and why: `policy` (`STORAGE_LOCAL_FIRST` | `STORAGE_MOUNTED`),
    `reason` (empty for a local choice without a skipped candidate; otherwise why the run directory
    was taken) and `local_work` (the chosen `WorkRoot`, `None` when mounted)."""

    policy: str
    reason: str
    local_work: WorkRoot | None

    def as_meta(self) -> dict[str, Any]:
        """The run-meta keys (`storage_policy`, `storage_reason`, `local_work`)."""
        return {
            "storage_policy": self.policy,
            "storage_reason": self.reason,
            "local_work": self.local_work.as_dict() if self.local_work is not None else None,
        }

    def line(self) -> str:
        """The pre-spend stderr line, beside the gate-scratch one."""
        if self.local_work is not None:
            work = self.local_work
            return (
                f"local work: {work.path} ({work.fstype}, "
                f"{work.free_bytes / 1024**3:.1f} GiB free)"
            )
        return f"local work: run directory — {self.reason}"


def choose_storage(
    backend: str | None,
    layout: str,
    env: Mapping[str, str],
    *,
    chooser: Callable[[Mapping[str, str]], WorkRoot | None] | None = None,
) -> Storage:
    """The run's storage policy: `mounted` under docker without probing a disk; otherwise the first
    work root with room (`local-first`) or `mounted` with every skipped candidate's reason.
    `chooser` defaults to `local_tree.choose_work_root`. The
    multirepo layout probes like the mono one - `layout` does not decide."""
    del layout  # every layout reads the same answer; the parameter is the callers' shape
    # `[harness] storage_policy` by scope - `mounted` locally, `local-first` on AgentCore.
    scope = BACKEND_AGENTCORE if backend == BACKEND_AGENTCORE else BACKEND_DOCKER
    if harness_config.value("storage_policy", scope) != STORAGE_LOCAL_FIRST:
        reason = STORAGE_REASON_DOCKER if scope == BACKEND_DOCKER else "storage_policy setting"
        return Storage(policy=STORAGE_MOUNTED, reason=reason, local_work=None)
    from extensions.agentcore import local_tree

    work = (chooser or local_tree.choose_work_root)(env)
    if work is None:
        # `choose_work_root` carries the skipped candidates' reasons only on the root it chose; a
        # refusal names the candidates it tried and the floor they missed.
        tried = ", ".join(str(c) for c in local_tree.default_candidates(env))
        reason = (
            f"no work root with {local_tree.WORK_MIN_FREE_BYTES / 1024**3:.1f} GiB free or "
            f"writable among: {tried}"
        )
        return Storage(policy=STORAGE_MOUNTED, reason=reason, local_work=None)
    return Storage(policy=STORAGE_LOCAL_FIRST, reason=work.reason, local_work=work)


def worktree_for(
    run_dir: Path, arm: str, trial: int, storage: Storage | None, *, layout: str = "mono"
) -> Path:
    """Where `run_trial` makes `wt-<arm>-<trial>`: under the work root, named after the run, for
    arm X when `storage` is local-first; under the run directory otherwise (every arm, every
    backend). On the `multirepo` layout
    every arm's trial root goes under the work root when local-first - an agent arm's root is where
    its tree is rebuilt after the launch (`_rebuild_multirepo_root`)."""
    name = f"wt-{arm}-{trial}"
    if (
        (arm == PIPELINE_ARM or layout == "multirepo")
        and storage is not None
        and storage.policy == STORAGE_LOCAL_FIRST
        and storage.local_work is not None
    ):
        return storage.local_work.path / run_dir.name / name
    return run_dir / name


def planned_worktrees(
    run_dir: Path, arms: Sequence[str], storage: Storage | None, *, layout: str = "mono"
) -> dict[str, str]:
    """Run-meta's `worktrees` before the first trial: each arm's trial-1 tree, as `worktree_for`
    places it for `layout` (every arm under the work root on the multirepo layout).
    `_one_trial` records the path actually used on every row (`artifacts.worktree_path`).
    """
    return {arm: str(worktree_for(run_dir, arm, 1, storage, layout=layout)) for arm in arms}


# --- the agent arms local-first -----------------------------------------------------------------
#
# Under the agentcore backend on the mono layout an
# agent arm's tree is never made here: the launch carries an *origin* (the corpus root, the pin, the
# build overlay as a patch), the arm server materialises it on the session's disk, substitutes the
# placeholder path - `run_dir / wt-<arm>-<trial>`, the name the argv, the environment and the
# settings document are built against, so `claude-config-<arm>-<trial>` and `cache-<arm>-<trial>`
# land beside it on EFS - and publishes `diff-<arm>-<trial>.patch` where `capture_diff`
# writes it on docker. The harness then scores from that diff (`touched_services_from_patch`) and
# rebuilds the tree once, on the orchestrator's local disk, for the readers that need one: the gate,
# `restore_ownership`, the kept worktree.

#: `Trial.artifacts["diff_source"]` for an agentcore agent arm: the server published the diff, or
#: why the row scores an empty one.
DIFF_SOURCE_PUBLISHED = "published by the arm server"


def _agent_arm_origin(
    run_dir: Path, root: Path, pin: str, arm: str, trial: int | str
) -> dict[str, Any]:
    """The origin an agentcore agent arm materialises from: the corpus root, the pin and the build
    overlay as one patch - arm X's `origin-x-<trial>.patch` when that trial already cut it, else cut
    here from a throw-away local clone and written as `origin-<arm>-<trial>.patch` (only when
    non-empty, as arm X's is)."""
    patches: list[str] = []
    shared = run_dir / f"origin-{PIPELINE_ARM}-{trial}.patch"
    own = run_dir / f"origin-{arm}-{trial}.patch"
    if shared.is_file():
        patches.append(str(shared))
    elif own.is_file():
        patches.append(str(own))
    else:
        with tempfile.TemporaryDirectory(prefix="aa-origin-") as scratch:
            clone = make_clone(root, Path(scratch) / "tree", pin, overlay=JAVA21_OVERLAY)
            overlay_patch = capture_diff(clone, pin)
        if overlay_patch:
            own.write_text(overlay_patch, encoding="utf-8")
            patches.append(str(own))
    return {"source": str(root), "pin": pin, "patches": patches}


def _local_first_keywords(
    origin: Mapping[str, Any] | None,
    diff_path: Path,
    exit_record: dict[str, Any],
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """`run_agent_arm`'s local-first keywords when an origin exists, else nothing - so a
    docker trial's call, and every stand-in a test injects for it, carries none of them
    (`_backend_keyword`'s shape). `run_dir`, when given, rides with them -
    the launch document and the MCP configs are the run directory's while the trial root is the
    work root's."""
    if origin is None:
        return {}
    keywords: dict[str, Any] = {
        "origin": origin,
        "diff_path": diff_path,
        "exit_record": exit_record,
    }
    if run_dir is not None:
        keywords["run_dir"] = run_dir
    return keywords


def _published_diff(diff_path: Path, exit_record: Mapping[str, Any]) -> tuple[str, str]:
    """`(diff, source)`: the file at `diff_path` when the exit record says `published.how ==
    "patch"` and the file reads, else `""` with the reason - a discarded publish names it, a record
    without one (a dead or refused session) says so."""
    # The one word the arm server writes for a published diff (`local_tree.PUBLISH_PATCH`); imported
    # function-locally (see `choose_storage`).
    from extensions.agentcore.constants import PUBLISH_PATCH

    published = exit_record.get("published")
    if not isinstance(published, Mapping):
        return "", "no publish record: the arm session wrote no exit record with `published`"
    if published.get("how") != PUBLISH_PATCH:
        return "", f"publish {published.get('how')!s}: {published.get('destination', '')}"
    try:
        return diff_path.read_text(encoding="utf-8"), DIFF_SOURCE_PUBLISHED
    except OSError as exc:
        return "", f"published diff unreadable at {diff_path}: {type(exc).__name__}: {exc}"


def _rebuilt_tree_for(run_dir: Path, arm: str, trial: int, storage: Storage | None) -> Path:
    """Where the agent arm's tree is rebuilt after the launch: under the orchestrator's work root,
    named after the run, when the storage is local-first; the run directory otherwise."""
    name = f"wt-{arm}-{trial}"
    if (
        storage is not None
        and storage.policy == STORAGE_LOCAL_FIRST
        and storage.local_work is not None
    ):
        return storage.local_work.path / run_dir.name / name
    return run_dir / name


def _rebuild_agent_arm_tree(root: Path, pin: str, dest: Path, diff: str) -> str:
    """The pin plus the overlay at `dest`, with `diff` applied; the verdict (`applied`, `empty diff`,
    `apply failed: …`, `clone failed: …`) for the row. Never raises: the trial is paid for, and a
    tree that could not be rebuilt is a fact about the gate's input, not grounds to lose the row."""
    try:
        make_clone(root, dest, pin, overlay=JAVA21_OVERLAY)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        return f"clone failed: {type(exc).__name__}: {exc}"
    if not diff:
        return "empty diff"
    proc = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=diff,
        cwd=dest,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        return f"apply failed: {(proc.stderr or proc.stdout)[-400:].strip()}"
    return "applied"


# --- the multirepo trial local-first ------------------------------------------------------------
#
# The multirepo layout's trial root
# is on the orchestrator's local disk like the mono one, and its sessions materialise from a
# *members* origin: the start repository's bare mirror, its HEAD, no patches, and one
# `Member` per service of the estate so a session (or the rebuild below) can clone a peer the arm
# reaches for. The published diff is `multi_patch`'s - `collect`'s shape - so landing it is
# `land_multi`: split on the first path component, `git apply -p2` inside the matching clone, a
# touched member the root lacks cloned from the estate first.


def _multirepo_origin(
    estate: Estate, start: str, members_of: Callable[[Path, list[str], str], list[dict[str, Any]]]
) -> dict[str, Any]:
    """The origin a multirepo session materialises from: `source` the start mirror, `pin` its HEAD
    (the start member's), no patches, `members` per `multirepo.members_of` (handed in so the module
    import stays function-local, as every `autonomous_agent.harness.multirepo` use in the trial is).
    """
    members = members_of(estate.bare, list(estate.services), start)
    pin = next((str(m.get("pin", "")) for m in members if m.get("repo") == start), "")
    return {
        "source": str(estate.bare / f"{start}.git"),
        "pin": pin,
        "patches": [],
        "members": members,
    }


def _rebuild_multirepo_root(
    estate: Estate,
    start: str,
    origin: Mapping[str, Any] | None,
    dest: Path,
    diff: str,
) -> str:
    """The start repository cloned from the estate at `dest/<start>` (detached at the origin's pin),
    `dest/scratch` made, and `diff` landed with `land_multi` (which clones a touched peer from its
    member's mirror into `scratch/<repo>`); the verdict (`applied`, `empty diff`, `apply failed: …`,
    `clone failed: …`) for the row. Never raises - see `_rebuild_agent_arm_tree`."""
    from extensions.agentcore.local_tree import Member, land_multi

    members = tuple(
        Member.from_json(m) for m in (origin or {}).get("members", []) if isinstance(m, Mapping)
    )
    try:
        if dest.exists():
            shutil.rmtree(dest)
        (dest / "scratch").mkdir(parents=True)
        subprocess.run(
            ["git", "clone", "-q", str(estate.bare / f"{start}.git"), str(dest / start)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        pin = str((origin or {}).get("pin") or "")
        if pin:
            subprocess.run(
                ["git", "checkout", "-q", "--detach", pin],
                cwd=dest / start,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        return f"clone failed: {type(exc).__name__}: {str(detail)[-400:].strip()}"
    if not diff:
        return "empty diff"
    try:
        results = land_multi(dest, members, diff)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        return f"apply failed: {type(exc).__name__}: {exc}"
    failed = [r for r in results if not r.get("applied")]
    if failed:
        return "apply failed: " + "; ".join(
            f"{r.get('repo')}: {str(r.get('error') or '')[-200:]}" for r in failed
        )
    return "applied"


def run_trial(
    task: Task,
    arm: str,
    trial: int,
    run_dir: Path,
    corpus: Corpus,
    root: Path,
    gate: Gate,
    model: str | None,
    timeout_s: int,
    *,
    artifacts_dir: Path,
    estate: Estate | None = None,
    require_sandbox: bool = True,
    keep_worktree: bool = True,
    runtime: str | None = None,
    inner_sandbox: bool = True,
    launcher: Any | None = None,
    backend: str | None = None,
    invocation_id: str | None = None,
    observability_detail: str | None = None,
    storage: Storage | None = None,
    env: Mapping[str, str] | None = None,
    work_root_chooser: Callable[[Mapping[str, str]], WorkRoot | None] | None = None,
    explicit_cap: bool = True,
) -> Trial:
    """One trial of one arm, in its own worktree of the pinned corpus.

    The ordering matters and is the same for both arms: create the worktree, run the
    arm, capture the diff and what it touched, export arm X's developer tree, *then* tear
    the worktree down. Nothing that needs the tree may happen after the `finally`: a diff
    or a file not taken before teardown cannot be recovered, and re-running the trial to
    get it costs real money.

    The worktree is an independent, history-free **clone** of the pin
    (`corpus.make_clone`) for every arm, never
    `git worktree add` on the shared corpus checkout - no `.git/worktrees` list of sibling and
    prior trials, no shared reflog or object store for a contained arm to read; torn down with
    `remove_clone`. `runtime` is the container runtime the agent arms run in (`gate.runtime` when
    unset, else probed by `run_agent_arm`), threaded from the preflight so a run with no runtime is
    refused before spend and never launches an arm on the host shell.
    """
    if estate is not None:
        return run_multirepo_trial(
            task,
            arm,
            trial,
            run_dir,
            corpus,
            root,
            estate,
            gate,
            model,
            timeout_s,
            artifacts_dir=artifacts_dir,
            require_sandbox=require_sandbox,
            keep_worktree=keep_worktree,
            launcher=launcher,
            backend=backend,
            invocation_id=invocation_id,
            runtime=runtime,
            inner_sandbox=inner_sandbox,
            storage=storage,
            **explicit_cap_forward(explicit_cap),
        )
    return finish_trial(
        _mono_trial_phases(
            task,
            arm,
            trial,
            run_dir,
            corpus,
            root,
            gate,
            model,
            timeout_s,
            artifacts_dir=artifacts_dir,
            estate=estate,
            require_sandbox=require_sandbox,
            keep_worktree=keep_worktree,
            runtime=runtime,
            inner_sandbox=inner_sandbox,
            launcher=launcher,
            backend=backend,
            invocation_id=invocation_id,
            observability_detail=observability_detail,
            storage=storage,
            env=env,
            work_root_chooser=work_root_chooser,
            explicit_cap=explicit_cap,
        )
    )


def _mono_trial_phases(
    task: Task,
    arm: str,
    trial: int,
    run_dir: Path,
    corpus: Corpus,
    root: Path,
    gate: Gate,
    model: str | None,
    timeout_s: int,
    *,
    artifacts_dir: Path,
    estate: Estate | None = None,
    require_sandbox: bool = True,
    keep_worktree: bool = True,
    runtime: str | None = None,
    inner_sandbox: bool = True,
    launcher: Any | None = None,
    backend: str | None = None,
    invocation_id: str | None = None,
    observability_detail: str | None = None,
    storage: Storage | None = None,
    env: Mapping[str, str] | None = None,
    work_root_chooser: Callable[[Mapping[str, str]], WorkRoot | None] | None = None,
    explicit_cap: bool = True,
) -> TrialPhases:
    """`run_trial`'s mono body in two phases: everything up to the captured
    diff, one `yield` of the trial as it stands, then scoring, the gate and the
    teardown. `finish_trial` drives it to its end; `estate` is
    never set here (`run_trial` and `trial_phases` send a split estate to the multirepo twin)."""
    t = Trial(task_id=task.id, arm=arm, trial=trial, status="ok", layout="mono")
    run_stopped.LIVE.start(t)  #: live until its row is journalled
    # An agent arm under the agentcore backend runs on the arm session's
    # local disk - no clone is made here; see `_agent_arm_origin` and the branch below.
    local_first_arm = backend == BACKEND_AGENTCORE and arm in AGENT_ARMS
    # Arm X's tree goes to the orchestrator's local disk on AgentCore; the
    # policy is the caller's when it chose pre-spend (`abx_benchmark`), else chosen here for arm X
    # and for an agentcore agent arm, whose tree is rebuilt for the gate under the same root.
    if storage is None and (arm == PIPELINE_ARM or local_first_arm):
        # `mounted` without a probe under docker; the chooser runs on AgentCore only.
        storage = choose_storage(
            backend, "mono", env if env is not None else os.environ, chooser=work_root_chooser
        )
    worktree = worktree_for(run_dir, arm, trial, storage)
    # The mono layout's working-environment block - the corpus's services by
    # name, the same text for every arm, written where the artifacts section reads the appended
    # text (`abx_sections.collect`). A corpus with no such directory appends nothing.
    from autonomous_agent.harness import multirepo as multirepo_mod

    preamble = multirepo_mod.mono_preamble(
        mono_services(root, corpus.pinned_sha, corpus.service_glob)
    )
    if preamble:
        (run_dir / "environment-preamble.txt").write_text(preamble, encoding="utf-8")
    # The agent arms' text is the block plus the cost brief, the same sentences
    # the multi-repository layout sends them, recorded under the same name; arm X keeps `preamble`.
    arms_preamble = multirepo_mod.arms_text(preamble)
    (run_dir / "environment-preamble-arms.txt").write_text(arms_preamble, encoding="utf-8")
    agent_origin: dict[str, Any] | None = None
    if local_first_arm:
        # The placeholder keeps the run-directory name - `claude-config-<arm>-<trial>`
        # and `cache-<arm>-<trial>` land beside it on EFS - and the arm server materialises
        # the tree from this origin on its own disk.
        agent_origin = _agent_arm_origin(run_dir, root, corpus.pinned_sha, arm, trial)
    else:
        # A clone, not a worktree: every arm's tree is its own repository holding one
        # commit, so nothing about the corpus checkout, its other trials or its history is reachable
        # from inside. `capture_diff` still measures it against the pin.
        make_clone(root, worktree, corpus.pinned_sha, overlay=JAVA21_OVERLAY)
    # What a session rebuilds this tree from - the corpus root, the pin and the build
    # overlay as one patch (cut now, before the arm touches the tree; written only when non-empty).
    # Handed to `run_arm_x` on AgentCore only: under docker no session materialises anything.
    # Under docker the same patch is cut for arm X and named to the pipeline as
    # `diff_origin` alone, so its own `diff.patch` and counts leave the overlay out on both backends.
    workspace_origin: dict[str, Any] | None = None
    diff_origin: dict[str, Any] | None = None
    if arm == PIPELINE_ARM:
        origin_patch = capture_diff(worktree, corpus.pinned_sha)
        patches: list[str] = []
        if origin_patch:
            origin_path = run_dir / f"origin-{arm}-{trial}.patch"
            origin_path.write_text(origin_patch, encoding="utf-8")
            patches.append(str(origin_path))
        if backend == BACKEND_AGENTCORE:
            workspace_origin = {"source": str(root), "pin": corpus.pinned_sha, "patches": patches}
        elif patches:
            diff_origin = {"patches": patches}
    # Handed on only when there is one, so a docker call without an overlay carries no keyword.
    origin_keywords: dict[str, Any] = {"diff_origin": diff_origin} if diff_origin else {}
    evidence: list[str] = []
    # See the multirepo twin: the arm's own record, for the overreach notes.
    stream_path: Path | None = None
    aa_run: Path | None = None
    # Declared before the branch so the export below can be conditioned on the arm rather
    # than on whether a name happens to be bound.
    ledger: dict[str, Any] = {}
    api_error_exit = False  # set by an agent arm's exit handling
    other_names = sorted(servers_of_arm(other_mcp_servers(), arm))
    print(granted_line(task.id, arm, trial, other_names), file=sys.stderr)
    # The trial under its span, when observed; `detail` decides the stream replay below.
    detail, attributes = trial_observation(
        run_dir, arm, trial, task.id, invocation_id, observability_detail
    )
    with contextlib.ExitStack() as observed:
        if attributes is not None:
            observed.enter_context(
                observability.with_launch_span(
                    TRIAL_SPAN_NAME, attributes, session_id=invocation_id or run_dir.name
                )
            )
        try:
            if arm in AGENT_ARMS:
                # See the twin branch in `run_multirepo_trial` for why arm A is `None` rather than a
                # config it is told to ignore.
                mcp_config = (
                    write_mcp_config(run_dir / "mcp.json") if arm == SINGLE_AGENT_ARM else None
                )
                # Both agent arms: every other server in `.mcp.json`, or no file.
                other_config = write_arm_other_mcp_config(run_dir, arm)
                stream = run_dir / f"stream-{arm}-{trial}.jsonl"
                stream_path = stream
                # The server's exit record comes back through `exit_record`; the diff
                # it published is read after the launch instead of `capture_diff` on a tree.
                exit_record: dict[str, Any] = {}
                diff_path = run_dir / f"diff-{arm}-{trial}.patch"
                t.metrics, t.status, t.reason = run_agent_arm(
                    task,
                    worktree,
                    stream,
                    mcp_config,
                    model,
                    timeout_s,
                    prompt_suffix=arms_preamble,
                    other_mcp_config=other_config,
                    runtime=runtime or gate.runtime,
                    inner_sandbox=inner_sandbox,
                    launcher=launcher,
                    invocation_id=invocation_id,
                    toolchain=gate.toolchain,
                    **_local_first_keywords(agent_origin, diff_path, exit_record),
                )
                # An API error before the first turn stops the run and skips this arm's gate.
                api_error_exit = _api_error_arm_exit(t)
                # The docker arm writes its stream whole at exit (`run_agent_arm`), so the
                # records come now, one per line, the same records the AgentCore arm runtime writes live.
                if attributes is not None and detail == observability.DETAIL_DETAILED:
                    observability.emit_stream_records(stream, attributes)
                t.artifacts = {"stream": stream.name, "worktree": worktree.name}
                # The read boundary the arm launched under, off the document it got.
                t.read_boundary = trial_read_boundary(inner_sandbox=inner_sandbox)
                t.context_bound = trial_context_bound()
                _record_tool_usage(t, run_dir, task.id, _usage_of_stream(stream, arm, other_names))
                # `contained`: `run_agent_arm` returned, and it launches the per-trial arm
                # container or raises `ContainerRuntimeUnavailable` - there is no host-shell path - so
                # every path the arm named is the container's.
                _record_outside_reach(t, stream, worktree, contained=True)
                record_bedrock_cost(t, model=model)
                record_cache_baseline(t, run_dir)
            elif arm != PIPELINE_ARM:
                raise ValueError(_unknown_arm(arm))
            else:
                run_id = f"{task.id}-{PIPELINE_ARM}-{trial}"
                # Resolved once: the same runtime is the run container's and the fact the
                # audit is told - `None` is the waived, host-shell shape.
                # Under the agentcore backend there is no run container to need a
                # runtime for; the trial's shell is the roles' own sessions.
                arm_x_rt = (
                    None
                    if backend == BACKEND_AGENTCORE
                    else arm_x_runtime(runtime, gate.runtime, require_sandbox=require_sandbox)
                )
                t.metrics, ledger, t.status, t.reason, t.sandbox, t.usage_audit = run_arm_x(
                    task,
                    run_id,
                    run_dir / "aa-runs",
                    worktree,
                    timeout_s,
                    artifacts_dir=artifacts_dir,
                    **explicit_cap_forward(explicit_cap),
                    manifest_extra={
                        "arm": arm,
                        # See the multirepo twin: the letter travels with the vocabulary it is
                        # stated in.
                        "arm_naming": ARM_NAMING,
                        "trial": trial,
                        "layout": "mono",
                        "model": model or "",
                        "harness_run_id": run_dir.name,
                    },
                    prompt_suffix=preamble,
                    require_sandbox=require_sandbox,
                    runtime=arm_x_rt,
                    backend=backend,
                    invocation_id=invocation_id,
                    # See the multirepo twin.
                    toolchain=gate.toolchain,
                    # `None` under docker.
                    workspace_origin=workspace_origin,
                    **origin_keywords,
                )
                aa_run = Path(ledger.get("run_dir") or (run_dir / "aa-runs" / run_id))
                evidence = _evidence_from_run(aa_run)
                # Arm X only - arm B's counters come from its `stream-json` transcript, which is
                # already an independent record and is recounted by `parse_stream` every time it is
                # read. See `_counter_audit`.
                t.counter_audit = _counter_audit(ledger)
                # And the fan-out's own completeness record out of the same ledger - the only per-story
                # account of which stories produced a plan, and `{}` when the run did not fan out. See
                # `_fan_out_record`.
                t.developer_fan_out = _fan_out_record(ledger)
                # And what the pass delivered against its design: the product's account when
                # the run wrote one, else the plan's own ticks. `None` throughout when neither is readable
                # - never `False`, which would say "measured incomplete". See `delivery_completion`.
                completion = delivery_completion(ledger, aa_run)
                t.complete = completion.complete
                t.metrics.stories_built = completion.stories_built
                t.metrics.stories_partial = completion.stories_partial
                t.metrics.stories_not_built = completion.stories_not_built
                t.metrics.tasks_done = completion.tasks_done
                t.artifacts = {
                    "aa_run_dir": str(aa_run),
                    "worktree": worktree.name,
                    # Read out of the ledger rather than recomputed, exactly as `aa_run_dir` is:
                    # `new_run` may have taken a `-2`/`-3` suffix to avoid reusing a directory, so
                    # the name cannot be derived from the task id and the clock after the fact.
                    "artifacts_dir": str(ledger.get("artifacts_dir") or ""),
                }
                _record_tool_usage(t, run_dir, task.id, _usage_of_trace(aa_run, other_names))
                # Arm X audited from its own record, at the site its tool usage is read.
                # The run container makes every `bash` attempt's path the container's own:
                # the audit is told so, and reports those paths as benign.
                _record_outside_reach(
                    t,
                    aa_run / "trace.jsonl",
                    worktree,
                    scan=outside_reach_trace,
                    contained_shell=arm_x_rt is not None,
                )
                record_bedrock_cost(t, model=model)
                record_cache_baseline(t, run_dir)

            # The pin is passed rather than left to be derived: both functions can recover it from the
            # worktree's HEAD reflog, but a reflog can be expired or disabled, and the caller holding
            # the authoritative SHA should not rely on a fallback. Scoring against the pin rather than
            # `HEAD` is what makes work an arm *committed* visible at all.
            #
            # `worktree` keeps its name in `artifacts` (every reader resolves it against the run
            # directory); the absolute path says where the tree really is, and arm X says which policy
            # placed it there. `worktree_path` on every mono row, the policy on arm X's alone.
            if (arm == PIPELINE_ARM or local_first_arm) and storage is not None:
                t.artifacts["storage_policy"] = storage.policy
                t.artifacts["storage_reason"] = storage.reason
            if agent_origin is not None:
                # The diff the arm server published, else nothing - and the row says
                # which; then the tree the gate and the kept worktree need, rebuilt from it on the
                # orchestrator's local disk (the run directory only when no root had room).
                diff, t.artifacts["diff_source"] = _published_diff(diff_path, exit_record)
                worktree = _rebuilt_tree_for(run_dir, arm, trial, storage)
                t.artifacts["tree_rebuilt"] = _rebuild_agent_arm_tree(
                    root, corpus.pinned_sha, worktree, diff
                )
                touched = touched_services_from_patch(diff)
            else:
                # Measured against the pin with the build overlay applied, so the
                # overlay's own pom edit is in no arm's diff - as in an AgentCore session's.
                diff = capture_diff(worktree, corpus.pinned_sha, overlay=JAVA21_OVERLAY)
                touched = touched_services(worktree, baseline=corpus.pinned_sha)
            t.artifacts["worktree_path"] = str(worktree)
            (run_dir / f"diff-{arm}-{trial}.patch").write_text(diff, encoding="utf-8")
            if arm == PIPELINE_ARM:
                # In mono every file sits under one repository, so the corpus supplies the bucket
                # name the multirepo path takes from the service list.
                _export_developer_artifacts(ledger, worktree, default_repo=corpus.name)
            run_stopped.LIVE.session_ended(t)  #: priced, the diff on disk
            yield t  # the session has ended and its diff is on disk (`trial_phases`)
            t.score = score_diff(
                diff,
                touched,
                task.expect_touched,
                task.invariant,
                root,
                corpus.pinned_sha,
            )
            t.score.detail["evidence_cited"] = evidence[:20]
            # Run the gate before teardown: it needs the tree the arm actually edited.
            if not _skip_gate_without_change(t, diff, api_error_exit=api_error_exit):
                _apply_gate(t, worktree, task, gate, diff=diff)
            outside_gate.record(t, diff)  #: the tests the arm added that no gate ran
            _record_partial_work(t, stream_path)
            # What the arm did with the pre-existing failures: after the gate, because the
            # classification reads its `newly_passing`; arm X's ledger keys win over it.
            record_test_repairs(
                t,
                stream=stream_path,
                ledger=ledger if arm == PIPELINE_ARM else None,
                diff=diff,
                tree=worktree,  # places a test id in its module
            )
            # The gate's container (and arm X's before it) ran as root inside the tree; hand it
            # back to the operator so the kept worktree is theirs to read and delete.
            t.artifacts["ownership"] = restore_ownership(worktree, gate.runtime)
            # After the gate (a note quotes the service's verdict), before teardown (see the twin).
            _record_overreach_notes(t, diff, stream=stream_path, roots=(worktree,), aa_run=aa_run)
        finally:
            # Kept by default - the arm's clone of the corpus at the pin, the
            # arm's deliverable (a patch is not browsable); `--remove-worktrees` removes it.
            # Recorded either way, so the report can say which.
            if keep_worktree:
                t.artifacts["worktree_kept"] = "yes"
            else:
                t.artifacts["worktree_kept"] = "removed"
                remove_clone(worktree)
    return t


# --- arm X's dollar ceiling, enforced between trials -------------------------
#
# Arm X has no in-flight cost bound: its only bound in flight is `--agent-timeout`, and a trial
# that spends fast stays inside the clock. This ceiling is
# checked **between** trials: a trial already running is never interrupted, and the next one is refused
# before it starts. Two consequences: the ceiling can be overshot
# by the trial that crosses it (and, with no per-trial estimate to project with, by one further trial),
# and the figure it compares against is a **modelled Bedrock list price over a harvested floor**, which
# is not a provider-billed figure and is not comparable with one. It is the run's only dollar bound.
#
# **The trial is priced from `usage`, never from `Metrics.cost_usd`.** That field is `None` for every
# arm-X trial, structurally: its only writer is `parse_stream`, which reads an agent arm's
# transcript -
# every arm-X row carries `cost_usd: null` beside a populated
# `usage.billed_tokens`. A guard reading it would be permanently inert.

#: How the spend below was priced, in the same three-way `token_log_line` already reports per trial.
#: `per_model` needs `usage.models`, which `attribute_to_configured_model` fills in for arm X;
#: `aggregate_opus_5` prices every token at Opus 5 rates and is the honest label for the fallback.
PRICING_PER_MODEL = "per_model"
PRICING_AGGREGATE = "aggregate_opus_5"
#: **Not a zero.** No trial in the journal could be priced at all, which is a different claim from "this
#: arm spent nothing" - the reason an unpriceable trial is named rather than
#: counted as $0.00.
PRICING_UNPRICED = "unpriced"


@dataclass
class CostCeiling:
    """Arm X's dollar bounds for one generation, resolved once from the flags.

    Held as an object for the reason `Gate` is: the two numbers are only meaningful together, and the
    decision they drive is a **pure function of them** rather than a branch inside `main`:
    like `sandbox_preflight_refusal`, a free, container-free decision.

    `None` means unset for both, and unset is a distinct meaning from zero - see `cost_ceiling_refusal`.
    """

    #: Per **generation**, across every arm-X trial in the run directory, including a resumed attempt's.
    ceiling_usd: float | None = None
    #: Per **trial**, and the term the projection uses. Absent, the projection falls back to the largest
    #: priced arm-X trial already recorded.
    trial_usd: float | None = None


def cost_ceiling_refusal(ceiling_usd: float | None, trial_usd: float | None) -> str:
    """`""` when the ceiling flags are usable, else what to print before spending anything.

    A ceiling of zero or less is operator error, not a very tight budget: it refuses the first trial
    before the run has done anything, so whoever typed it meant something else. Refused pre-spend, which
    is what exit code 2 means everywhere else in this module.

    The same sentence covers the *pair*: two individually positive flags with
    `trial_usd >= ceiling_usd` pass both checks above and still buy nothing, because the projection in
    `cost_ceiling_stop` is `spent + estimate >= ceiling` and with $0.00 spent the first trial already
    reaches it - a journalled `budget_stopped` row instead of a measurement, discovered only at
    runtime, after everything sequenced before arm X was paid for. A pure function of the two
    numbers.
    """
    for flag, value in (
        ("--arm-x-budget-usd", ceiling_usd),
        ("--arm-x-trial-budget-usd", trial_usd),
    ):
        if value is not None and value <= 0:
            return (
                f"{flag}={value} is not a ceiling: it would refuse arm X's first trial before the run "
                f"spent anything. Pass a positive number of dollars, or omit the flag - omitted means "
                f"no ceiling, which is what every generation before 2026-08-22 ran with."
            )
    if ceiling_usd is not None and trial_usd is not None and trial_usd >= ceiling_usd:
        return (
            f"--arm-x-trial-budget-usd={trial_usd} against --arm-x-budget-usd={ceiling_usd} is not a "
            f"budget arm X can start under: the ceiling refuses a trial when spent + estimate >= "
            f"ceiling, and with $0.00 spent a per-trial estimate at or above the ceiling refuses arm "
            f"X's first trial at runtime - a journalled budget_stopped row and no measurement. Pass "
            f"the ceiling alone, or a per-trial figure well below it."
        )
    return ""


def trial_budget_inert_warning(ceiling_usd: float | None, trial_usd: float | None) -> str:
    """One stderr line when the per-trial flag was typed with no ceiling to project against, or `""`.

    The sibling of the pair refusal above: `--arm-x-trial-budget-usd` is only the projection
    term in `spent + estimate >= ceiling`, and `cost_ceiling_stop` returns `""` on a `None` ceiling
    before reading it (`cost_ceiling_inert_warning` is silent then too), so the flag alone bounds
    nothing. Warned, not
    refused, like `cost_ceiling_inert_warning`: an unenforced bound is stated rather than
    fatal, because the run is otherwise exactly what was asked for. A pure function of the two
    numbers, printed from `main` beside the refusal, pre-spend.
    """
    if trial_usd is None or ceiling_usd is not None:
        return ""
    return (
        f"> WARNING: --arm-x-trial-budget-usd ${trial_usd:.4f} is set but --arm-x-budget-usd is "
        f"not, so it bounds nothing: the per-trial figure is only the projection term in "
        f"'spent + estimate >= ceiling', and with no ceiling that check never runs. Arm X has no "
        f"dollar bound on this generation, only the clock (--agent-timeout) and --trials. Pass "
        f"--arm-x-budget-usd to make the pair a bound."
    )


@dataclass
class ArmXSpend:
    """What one set of trials has spent, priced from its recorded token counts.

    A record rather than a float, because every one of these fields changes how the number may
    be read.

    **The name is arm X's; the record is not.** `modelled_spend` prices whatever
    rows it is handed, which is what lets `summarise` report *both* arms on the same list.
    See `arm_x_spend` for the arm-X-shaped filter.
    """

    usd: float = 0.0
    #: One of the `PRICING_*` labels above, for the whole sum: the weaker label wins, so a single trial
    #: priced at the Opus-5 aggregate labels the total that way rather than letting a per-model majority
    #: speak for it.
    pricing: str = PRICING_UNPRICED
    #: Any trial in the sum whose usage is a harvested floor. The sum is then a floor too.
    is_floor: bool = False
    trials_priced: int = 0
    #: Trials whose usage could not be priced at all. **Their spend is missing from `usd`**, so this
    #: count is the gap - the same sentence `_unscored_spend` makes about `n` against `with_tokens`.
    trials_unpriced: int = 0


def _trial_cost_usd(t: Trial) -> float | None:
    """What this trial's recorded usage prices at, or `None` when it cannot be priced. Never raises.

    Precedence is `token_log_line`'s: per-model when
    `usage.models` is populated - which is the sound figure on a mixed-tier config - and the Opus-5
    aggregate otherwise. `Metrics.cost_usd` is **not** consulted; see this section's header for why.

    Both pricers raise: `ValueError` on empty `models` (which the branch above avoids) and
    `UnknownModelRate` on a model with no pinned rate card (a new model in the config).
    Either is `None` - a named non-figure - and never 0.0, because a zero is
    indistinguishable from a trial that spent nothing. Caught broadly for the reason `token_log_line`'s
    own call site is: this runs mid-run between paid trials, and no accounting may cost the run.

    Priced over `pricing_usage(t)` - the ledger harvest on a row `record_bedrock_cost`
    priced over it, the row's own usage otherwise - so the ceiling and the summary count the figure the
    journal recorded.
    """
    try:
        usage, _ = pricing_usage(t)
        if usage.models:
            return per_model_cost_usd(usage)
        return modelled_cost_usd(usage)
    except Exception:  # noqa: BLE001 - ValueError and UnknownModelRate are the two expected ones
        return None


def modelled_spend(rows: Sequence[Trial]) -> ArmXSpend:
    """Price every trial in `rows` on the **same** Bedrock list and sum them. Never raises.

    **Arm-agnostic.** `Metrics.cost_usd` is an agent arm's figure, first-party-priced by the agent
    CLI even under `CLAUDE_CODE_USE_BEDROCK=1` (see `accounting.first_party_cost_usd`); this one is
    the Bedrock list. Dividing one by the other mixes two price lists, so `summarise` puts every
    arm on this one.

    **It prices exactly the rows it is given and applies no filter of its own.** The caller decides
    what belongs in the sum - `arm_x_spend` excludes prevented trials for the ceiling, `summarise`
    hands it the scored rows only - because "which trials count" is a different question from "what did
    these cost".
    """
    spend = ArmXSpend()
    aggregate_seen = per_model_seen = False
    for t in rows:
        usd = _trial_cost_usd(t)
        if usd is None:
            spend.trials_unpriced += 1
            continue
        # The usage the figure was counted over - it keeps the graph's models and `partial`.
        priced, _ = pricing_usage(t)
        if priced.models:
            per_model_seen = True
        else:
            aggregate_seen = True
        spend.usd += usd
        spend.trials_priced += 1
        if priced.partial:
            spend.is_floor = True
    if aggregate_seen:
        spend.pricing = PRICING_AGGREGATE
    elif per_model_seen:
        spend.pricing = PRICING_PER_MODEL
    spend.usd = round(spend.usd, 4)
    return spend


def arm_x_spend(trials: Sequence[Trial]) -> ArmXSpend:
    """Price every arm-X trial in `trials` and sum them. The ceiling's view of the run directory.

    **Read from the journal rather than from an accumulator**, which is what makes a resumed generation
    inherit the earlier attempt's spend for free: `main` loads `trials.jsonl` before the loop and appends
    each finished trial to the same list, so this sees both. A counter variable would start at zero on
    every resume and the ceiling would be silently doubled.

    Trials the ceiling *prevented* are excluded: they never ran, and a row that spent nothing may not
    look like a priced zero.

    This is the **filter** and `modelled_spend` is the pricer, which `summarise` uses for
    the agent arms too - see `modelled_spend`.
    """
    return modelled_spend(
        [t for t in trials if t.arm == PIPELINE_ARM and t.status != BUDGET_STOPPED_STATUS]
    )


def cost_ceiling_stop(ceiling: CostCeiling, trials: Sequence[Trial], arm: str) -> str:
    """`""` to start the next trial of `arm`, else why the ceiling refuses it.

    **Arm-X only, and the arm test is here rather than at the call site**: an agent arm is never
    stopped by arm X's ceiling.

    The projection is `spent + estimate >= ceiling`, with `estimate` the per-trial flag if given, else
    the largest priced arm-X trial recorded so far, else 0.0. That last case degenerates to "stop once
    the ceiling is already spent", i.e. it can overshoot by one trial; it is named in the flag's help
    rather than hidden.

    **A ceiling cannot bound spend it cannot price**: a
    trial whose model has no pinned rate card contributes nothing to `spent`, so a generation of
    unpriceable trials is never stopped. The refusal below counts the
    trials missing from the figure it fired on.
    """
    if arm != PIPELINE_ARM or ceiling.ceiling_usd is None:
        return ""
    spend = arm_x_spend(trials)
    if ceiling.trial_usd is not None:
        estimate, basis = ceiling.trial_usd, "--arm-x-trial-budget-usd"
    else:
        priced = [
            usd
            for usd in (
                _trial_cost_usd(t)
                for t in trials
                if t.arm == PIPELINE_ARM and t.status != BUDGET_STOPPED_STATUS
            )
            if usd is not None
        ]
        estimate = max(priced) if priced else 0.0
        basis = (
            "the largest priced arm-X trial so far" if priced else "no priced trial to project from"
        )
    if spend.usd + estimate < ceiling.ceiling_usd:
        return ""
    unpriced = (
        f" {spend.trials_unpriced} trial(s) could not be priced at all and are **missing** from that "
        f"figure (unpriced, not $0.00)."
        if spend.trials_unpriced
        else ""
    )
    floor = (
        " The spend is a floor: at least one trial's tokens came from the per-role harvest, which is "
        "every completed model call and not whatever was in flight, so the ceiling may already have "
        "been overshot."
        if spend.is_floor
        else ""
    )
    return (
        f"arm-X cost ceiling reached: ${spend.usd:.4f} spent across {spend.trials_priced} priced "
        f"trial(s) (priced {spend.pricing}), plus ${estimate:.4f} projected for the next trial "
        f"({basis}), reaches the ${ceiling.ceiling_usd:.4f} ceiling.{unpriced}{floor} A trial already "
        f"running is never interrupted, so this refuses the next one; raise --arm-x-budget-usd and "
        f"resume this run directory to buy the rest."
    )


def cost_ceiling_inert_warning(ceiling: CostCeiling, trials: Sequence[Trial]) -> str:
    """One stderr line when the arm-X ceiling could not bound this generation at all, or `""`.

    `cost_ceiling_stop` cannot bound spend it cannot price, and the sentence counting
    `trials_unpriced` is built inside the branch that fires, so a generation where **nothing** is
    priceable says nothing about the ceiling there: on a model with no pinned rate card the spend
    stays `usd=0.0` and `cost_ceiling_stop` is `""` on every trial. This line states it.

    Fires only when the ceiling was set, nothing could be priced, and there is at least one trial that
    could not be - so it is silent on every run with no ceiling, every run with no arm X, and every
    run where the ceiling was enforceable and simply not reached. A free function returning `""`,
    like `graph_not_completed_warning`.

    **Printed once, after the loop.** "No trial in this
    generation was priceable" is not knowable before the trials run, and printing it between trials
    would emit N identical lines. The exit code is untouched: nothing failed, the ceiling was
    simply inert, and every trial it did not stop is journalled.
    """
    if ceiling.ceiling_usd is None:
        return ""
    spend = arm_x_spend(trials)
    if spend.trials_priced or not spend.trials_unpriced:
        return ""
    return (
        f"> WARNING: --arm-x-budget-usd ${ceiling.ceiling_usd:.4f} could not bound this generation: "
        f"none of its {spend.trials_unpriced} arm-X trial(s) could be priced at all (pricing "
        f"{spend.pricing}), so the spend the ceiling compares against stayed $0.0000 and it never "
        f"refused a trial. That $0.0000 is a non-figure, not a free run - the usual cause is a model "
        f"id with no pinned rate card in accounting.BEDROCK_US_EAST_1_RATES, which is what a new "
        f"model looks like on the day it lands. This is a stated bound and not a failure: refusing a "
        f"paid generation because a model id is new would be worse than an unenforced ceiling. To get "
        f"the bound back, pin the model's rates; to bound this generation anyway, use the wall clock "
        f"(--agent-timeout) or --trials. Every trial that ran is journalled and its token counts are "
        f"in trials.jsonl, so the spend can be priced by hand once the rates exist."
    )


def already_recorded(trials: Sequence[Trial]) -> set[tuple[str, int]]:
    """The `(arm, trial)` pairs a resume must not run again.

    **A trial the ceiling prevented is excluded.** It
    is journalled - it has to be, or the stop is invisible in `trials.json` - but it never ran and cost
    nothing, so leaving it here would make `--arm-x-budget-usd 20` on a resume skip exactly the trials
    the operator raised the ceiling to buy. Nor is a trial a signal cut (`STOPPED_STATUS`) - it did
    not finish, so a resume runs it again. Every other status did run, and is not re-charged.
    """
    return {
        (t.arm, t.trial) for t in trials if t.status not in (BUDGET_STOPPED_STATUS, STOPPED_STATUS)
    }


def _scoreable_diff(t: Trial) -> bool:
    """Did this trial leave work the harness could score?

    `Score.touched` is services changed according to git, computed by the harness from
    the tree rather than taken from the arm's account - so it is true of a trial that
    produced a deliverable and false of one that produced nothing, whatever its status
    says. This is the field that makes a timeout distinguishable from an empty run.
    """
    return bool(t.score.touched)


def _outcomes(attempted: Sequence[Trial]) -> dict[str, Any]:
    """Every trial of one arm by status, and what its timeouts had produced.

    Reported for every arm including one with no scored trial: `summarise` scores
    `status == "ok"` only, so trials killed by the harness's cap - each with a
    gate-clean diff on disk - aggregate to `{"trials": 0}`, which is exactly what a
    run that never started reports. Nothing here changes what counts as `ok`: a
    timeout is not a success and is not averaged into cost, tokens or the gate ratio.
    It is only made visible, so a reader can tell "arm X produced nothing" from "arm X
    was cut off holding validated work".
    """
    by_status: dict[str, int] = {}
    for t in attempted:
        by_status[t.status] = by_status.get(t.status, 0) + 1
    timed_out = [t for t in attempted if t.status == "timeout"]
    return {
        "trials_attempted": len(attempted),
        "by_status": by_status,
        "timeouts": {
            "n": len(timed_out),
            # Not scored, and deliberately reported next to the count rather than folded
            # into it: work on disk at the moment the clock fired is evidence about the
            # cap, not evidence the trial succeeded.
            "with_scoreable_diff": sum(1 for t in timed_out if _scoreable_diff(t)),
            "gate_clean": sum(1 for t in timed_out if t.score.no_regressions),
            "wall_clock_s": [round(t.metrics.wall_clock_s, 1) for t in timed_out],
            "reasons": sorted({t.reason for t in timed_out if t.reason}),
            # Captured for reading, never for the statistics: what each killed trial
            # had on disk when the clock fired, per trial, so a reader can see how far it got
            # without any of it reaching `trials`, `gate_passed`, a mean or a ratio. An empty list
            # when nothing timed out, so the block's shape does not move with its contents.
            "partial_work": [
                {
                    "trial": t.trial,
                    "touched": list(t.score.touched),
                    "recall": t.score.recall,
                    "correct_recall": t.score.correct_recall,
                    "overreach_count": t.score.overreach_count,
                    "gate_clean": t.score.no_regressions,
                }
                for t in timed_out
            ],
            "not_scored": (
                "a timed-out trial's diff-derived figures - recall, correct recall, overreach, the "
                "gate verdict - are captured for reading and are not scored: none of them enters "
                "trials, gate_passed, any mean or any ratio above"
            ),
        },
    }


def _plan_only(attempted: Sequence[Trial]) -> dict[str, Any]:
    """The `plan_only` block for one arm, or `{}` when the case does not arise.

    **A plan-only arm X is not comparable with arm B on anything this harness scores.** The
    pipeline's default is `implement_code=False`: the Developer produces `requirements.md`,
    `design.md` and `tasks.md` and writes no code. Every score here is diff-derived - recall
    against `expect_touched`, the task invariant, the Maven gate - so a plan-only trial scores 0
    on all of them, for a reason that has nothing to do with orchestration. Aggregated silently
    it would read as the pipeline failing at the task.

    `run_arm_x` forces `AA_IMPLEMENT_CODE` on, so this cannot happen to a run started
    by this harness; but a recorded run or a hand-built `Settings` can put one in front of
    `summarise`. The block is reported *beside* the scores rather than
    folded into them, and the trials in it are excluded from every ratio above.

    Returned empty when nothing is plan-only: a `plan_only: {"n": 0}` on arm B -
    which has no such switch and whose `implement_code` is always `None` - would be a column
    that always reads zero, which a reader takes for a measurement.
    """
    plan_only = [t for t in attempted if t.metrics.implement_code is False]
    if not plan_only:
        return {}
    return {
        "plan_only": {
            "n": len(plan_only),
            # How many would have been averaged in had they not been excluded. The rest were
            # already out on status, so naming this separately keeps "the instrument invalidated
            # them" distinct from "they failed".
            "excluded_from_scoring": sum(1 for t in plan_only if t.status == "ok"),
            # Expected to be 0. Anything else means a run configured not to write code wrote
            # some, which is a finding about the pipeline and not about this harness.
            "with_scoreable_diff": sum(1 for t in plan_only if _scoreable_diff(t)),
            "tasks_planned": [t.metrics.tasks_planned for t in plan_only],
            "not_comparable": (
                "arm X ran with implement_code=false: it planned the work (requirements.md, "
                "design.md, tasks.md) and wrote no code, so every diff-derived score is 0 for a "
                "reason that is not orchestration. These trials are excluded from the figures "
                "above rather than averaged into them. Set AA_IMPLEMENT_CODE=1 - which "
                "run_arm_x does for every trial it starts - and re-run."
            ),
        }
    }


def _cost_ceiling(attempted: Sequence[Trial], ceiling: CostCeiling | None = None) -> dict[str, Any]:
    """The `cost_ceiling` block for one arm, or `{}` when the case does not arise.

    **A generation the ceiling stopped early reports fewer trials than `--trials` asked for, and that is
    otherwise indistinguishable from a run configured for fewer**, so the stop is reported beside the
    scores, with the arithmetic that produced it.

    Keyed on a *prevented row being present*, so it is absent from every arm and every generation that
    ran to completion. Same rule `_plan_only` and `_unscored_spend` state: a block that always reads
    "not stopped" is a column a reader takes for a measurement.

    `ceiling` is the only thing here that cannot be recomputed from the journal - `trials.jsonl` records
    what a trial cost, not what the operator's flag was - so it is passed through from `main` and is
    `None` when a recorded run is re-summarised without it. The spend is recomputed rather than parsed
    out of the prevented row's prose.
    """
    # **A prevented row a later attempt went on to run is not a stop.** The journal is append-only, so
    # raising the ceiling and resuming leaves *both* rows for the same `(arm, trial)`: the earlier
    # attempt's refusal, which is a true fact about this run directory and is kept, and the trial that
    # then ran. The later fact wins where the two describe the same trial, so a resumed generation with
    # nothing missing does not report `stopped: true`.
    ran = {(t.arm, t.trial) for t in attempted if t.status != BUDGET_STOPPED_STATUS}
    prevented = [
        t for t in attempted if t.status == BUDGET_STOPPED_STATUS and (t.arm, t.trial) not in ran
    ]
    if not prevented:
        return {}
    spend = arm_x_spend(attempted)
    return {
        "cost_ceiling": {
            "stopped": True,
            # The first trial the ceiling refused, which is where the generation stops being a paired
            # design: every trial from here on is absent by the harness's decision.
            "at_trial": min(t.trial for t in prevented),
            "trials_prevented": len(prevented),
            "ceiling_usd": ceiling.ceiling_usd if ceiling is not None else None,
            "spend_usd": spend.usd,
            "pricing": spend.pricing,
            # Named beside the figure rather than in prose alone: the spend is a *floor* whenever any
            # trial's tokens came from the per-role harvest, so the ceiling may already be overshot.
            "spend_is_floor": spend.is_floor,
            "not_a_short_run": (
                "this arm's trials count is below --trials because the arm-X cost ceiling refused to "
                "start the rest, not because fewer were asked for: the paired design this run was "
                "started to make does not exist for the missing trials. The spend above is a modelled "
                "Bedrock list price over recorded token counts - a floor wherever spend_is_floor is "
                "true - and is not the provider-billed figure arm B's --max-budget-usd bounded on "
                "runs before 2026-08-27 (the sibling alignment removed that ceiling), so the two "
                "ceilings are not comparable. Raise --arm-x-budget-usd and resume this run "
                "directory to buy the remaining trials."
            ),
        }
    }


def _snapshots(rows: Sequence[Trial]) -> list[str]:
    """The distinct snapshot digests of `rows`, sorted (`""` is "the row does not say" and counts as
    one value, so rows without the field pool with each other and with nothing else)."""
    return sorted({t.cache_baseline_digest for t in rows})


def _pricing_basis_label(rows: Sequence[Trial]) -> str:
    """The distinct `pricing_usage` bases of `rows`, sorted and joined with `; ` (`""` is `unrecorded`)."""
    return "; ".join(sorted({pricing_usage(t)[1] or "unrecorded" for t in rows}))


def _modelled_cost(rows: Sequence[Trial]) -> dict[str, Any]:
    """The `modelled_cost` block for one arm's scored trials. Always present, never `{}`.

    **The cost pair on one price list.** `cost_usd_total` beside it is the agent CLI's
    `total_cost_usd`, which is the agent arms' only *and* computed on Anthropic's first-party list
    even when `CLAUDE_CODE_USE_BEDROCK=1` sends the traffic to Bedrock, and it carries no arm-X
    dollar figure at all - a cost multiple quoted from it would mix two lists.

    Both arms are priced by `modelled_spend`, i.e. by the same `_trial_cost_usd` the arm-X ceiling
    uses, so **a ratio between two arms' `usd_total` is on one list by construction** rather than by
    a reader's discipline. `cost_usd_total` is deliberately untouched: a modelled figure must not
    land in the field that holds a billed one, which is why this is a separate block and not a
    second writer of that key.

    Unlike `plan_only` and `cost_ceiling` this is emitted unconditionally, following `timeouts`:
    it is a measurement rather than an account of an anomaly.
    """
    spend = modelled_spend(rows)
    # Rows seeded from different snapshots are two generations, and a total over them would pool
    # them. The figure reads `None` and `not_pooled` names the snapshots; each row keeps its own
    # `bedrock_cost_usd` in the journal.
    snapshots = _snapshots(rows)
    not_pooled = (
        {
            "not_pooled": (
                f"{len(rows)} rows on {len(snapshots)} snapshots "
                f"({', '.join(s[:12] or 'unset' for s in snapshots)}): "
                "not priced across them - two snapshots are two generations"
            )
        }
        if len(snapshots) > 1
        else {}
    )
    return {
        "modelled_cost": {
            # `None`, never 0.0, when nothing in this arm could be priced. A zero here
            # would read as an arm that spent nothing, which is a different claim from an arm whose
            # model ids have no pinned rate card.
            "usd_total": spend.usd if spend.trials_priced and not not_pooled else None,
            **not_pooled,
            # Which pricer produced it, in the same three-way `token_log_line` reports per trial.
            "pricing": spend.pricing,
            # Which token record it was counted over - `pricing_usage`'s basis,
            # one value, or the distinct values joined when the rows differ (`""` reads `unrecorded`).
            "basis": _pricing_basis_label(rows),
            # A harvested token count is every *completed* model call and misses whatever was in
            # flight, so the sum over it is a lower bound. Carried as a field beside the figure, not
            # only in the prose below, because a floor that travels without this flag reads as a total.
            "is_floor": spend.is_floor,
            "priced_for": spend.trials_priced,
            # Trials **missing** from `usd_total`. The gap, stated the way `_unscored_spend` states
            # `n` against `with_tokens`: without it a partially-priceable arm looks fully priced.
            "unpriced": spend.trials_unpriced,
            "same_list_as": (
                "the other arms' modelled_cost blocks in this same summary, and nothing else. Both "
                "arms are priced by modelled_spend over recorded token counts at Bedrock us-east-1 "
                "list, so a cost multiple between two arms' usd_total is on one price list by "
                "construction. cost_usd_total above is NOT on this list and is NOT comparable across "
                "arms: it is the agent CLI's own total_cost_usd, computed on Anthropic's first-party "
                "list even under CLAUDE_CODE_USE_BEDROCK=1, and it is null for every arm-X trial by "
                "design. Dividing one by the other measures the price lists, not the arms."
            ),
            "not_a_billed_figure": (
                "a model, not an invoice: list price over token counts this harness recorded, with "
                "no negotiated rate, no free tier and nothing for whatever was in flight when a "
                "trial died. It is a floor wherever is_floor is true, and it is not the instrument "
                "arm B's --max-budget-usd enforced (provider-billed, in flight, removed 2026-08-27 "
                "by the sibling alignment) - the two numbers are not comparable with each other "
                "either."
            ),
        }
    }


def _graph_not_completed(attempted: Sequence[Trial]) -> dict[str, Any]:
    """The `graph_not_completed` block for one arm, or `{}` when the case does not arise.

    **Excluding these trials from the scores is only half the job.** Without this block the fact would be
    visible only as a count in `_outcomes.by_status` and as money in `_unscored_spend`: a generation where
    3 of 5 arm-X trials hit the *product's* own execution budget reports `trials: 2` and every ratio over
    it, which on stdout reads exactly like a deliberate `--trials 2` run that scored fine.

    Keyed on a stopped row being present, so it is absent from every arm and every generation that ran to
    completion, and from arm B always: arm B has no graph and can never take this path. Same rule
    `_plan_only`, `_unscored_spend` and `_cost_ceiling` all state - a block that always reads zero is a
    column a reader takes for a measurement.

    **The graph's own figures reach this block only inside the journalled reason, and verbatim.** `Trial`
    carries no field for `execution_time_ms` or for the `stop` shape, and they are not re-derived with a
    regex over the prose `_incomplete_graph_reason` wrote from the facts directly. So `reasons` is the
    account, and it carries only what `graph_outcome` established - the stop *reason string* is on no
    attribute of the result, because Strands drops it, so no figure here can claim more than the object
    said.
    """
    stopped = [t for t in attempted if t.status == GRAPH_NOT_COMPLETED_STATUS]
    if not stopped:
        return {}
    return {
        "graph_not_completed": {
            "n": len(stopped),
            # Which trials, so a reader can tell which ordinals of the paired design are missing. A list
            # rather than `_cost_ceiling`'s single `at_trial`, because this is not an early stop: the
            # generation kept going, so the gaps can be anywhere in it.
            "at_trials": sorted(t.trial for t in stopped),
            "wall_clock_s": [round(t.metrics.wall_clock_s, 1) for t in stopped],
            # Not scored, and reported beside the count rather than folded into it - the same rule
            # `_outcomes.timeouts` states: work on disk when the graph gave up is evidence about the
            # budget, not evidence the trial succeeded.
            "with_scoreable_diff": sum(1 for t in stopped if _scoreable_diff(t)),
            # The journalled reason, verbatim, which is where the graph's own status, stop shape, elapsed
            # time and declared budget live. See the docstring for why they are not re-derived here.
            "reasons": [t.reason for t in sorted(stopped, key=lambda t: t.trial) if t.reason],
            "not_a_configured_trial_count": (
                "this arm's trials count is below --trials because the *pipeline's own* graph execution "
                "budget fired, not because fewer trials were asked for: the graph returned a "
                "non-completed status without raising, so these trials have no status.md and no tasks.md "
                "and there is nothing in them to score. The paired design this run was started to make "
                "does not exist for these ordinals. This is the path a slow trial is designed to take "
                "rather than an anomaly - arm X's *default* cap is the declared budget plus "
                "ARM_X_OVERHEAD_ALLOWANCE_S, deliberately, so the product's clock fires first and its "
                "halt is the one an operator gets. To buy the missing ordinals: raise "
                "AA_EXECUTION_TIMEOUT (arm X's default cap is derived from it, so both move together) "
                "and run again in a NEW run directory - resuming this one will not re-run them, because "
                "these trials did run and did spend, so already_recorded keeps them. That is the "
                "opposite of a budget_stopped row and deliberately so. Not the same finding as a "
                "timeout either: that status is this harness's own asyncio.wait_for cap, reported "
                "separately in the timeouts block."
            ),
        }
    }


def graph_not_completed_warning(arm: str, block: Mapping[str, Any]) -> str:
    """One stderr line about an arm that lost trials to the product's own budget, or `""`.

    `main` prints the summary to **stdout**, which is the machine channel; this is the human one - a
    generation losing trials this way invalidates the paired comparison as thoroughly as a plan-only arm X
    does.

    `""` for an empty or absent block, so it can never fire on a healthy arm, on arm B, or on a journal
    without the status. The exit code is untouched: every one of these trials was journalled, and the
    product's own `HALT.md` explains each of them.
    """
    if not block:
        return ""
    at = ", ".join(str(n) for n in block.get("at_trials") or ())
    return (
        f"> WARNING: arm {arm}: {block.get('n')} trial(s) stopped because the pipeline's own execution "
        f"budget fired, not because the harness asked for fewer (trial(s) {at or 'not recorded'}). "
        f"{block.get('not_a_configured_trial_count') or ''}"
    )


def _unscored_spend(attempted: Sequence[Trial]) -> dict[str, Any]:
    """What this arm's unscored trials had already spent, or `{}` when the case does not arise.

    A trial that raised produces no `GraphResult`; `run_arm_x` recovers a floor of its token counts
    from the per-role harvest, and this block is where that spend is reported.

    **Not inside `billed_tokens_total`.** That figure sits beside `trials`, `gate_passed` and
    `invariant_held`, all of which are over completed, scoreable trials, so it reads as the cost of
    the results this arm delivered. Folding a crashed trial's tokens into it would overstate that
    cost while understating cost-per-delivered-result, and it would do so *invisibly*, because a
    floor and a total look identical once summed. So the spend is reported here, outside every
    ratio, with the statuses it came from and the instruments that produced it, and
    `billed_tokens_sources` on the scored block states that the scored figure is graph-measured.

    "Unscored" is the complement of what `summarise` scores, computed from the same two predicates
    so the two cannot drift: a trial that did not finish, or one that finished having written no
    code. A plan-only trial therefore appears in both this block and `plan_only`, which is correct -
    they answer different questions, one about comparability and one about money.

    Returned empty when no unscored trial recovered a single token: a block of zeros would be a
    column that always reads zero - which a reader takes for a measurement. The trials themselves
    stay visible in `_outcomes` regardless.
    """
    # `BUDGET_STOPPED_STATUS` is excluded, and not because it has no tokens - `with_tokens` would
    # already drop it from every figure below. It is excluded from **`n`**, which is one half of the
    # sentence the next comment makes: `n` minus `with_tokens` is how much of this arm's cost remains
    # inferable only from wall clock, and a trial the ceiling refused to *start* has no unmeasured spend
    # to account for. Counted here it would make that sentence false by exactly one trial.
    unscored = [t for t in attempted if t.status != BUDGET_STOPPED_STATUS and not t.scored]
    with_tokens = [t for t in unscored if t.metrics.usage.billed_tokens > 0]
    if not with_tokens:
        return {}
    by_status: dict[str, int] = {}
    for t in with_tokens:
        by_status[t.status] = by_status.get(t.status, 0) + t.metrics.usage.billed_tokens
    return {
        "unscored_spend": {
            "n": len(unscored),
            # How many of them recovered any tokens at all. The rest are not free trials - they
            # are trials whose spend is still unmeasured, and the gap between the two counts is
            # what says how much of this arm's cost remains inferable only from wall clock.
            "with_tokens": len(with_tokens),
            "billed_tokens_total": sum(t.metrics.usage.billed_tokens for t in with_tokens),
            "billed_tokens_by_status": by_status,
            # Which instrument produced them, in `accounting`'s vocabulary: `role_harvest` is a
            # floor, `graph_result` a total, `""` a row that does not say.
            "token_sources": sorted({t.metrics.usage.token_source for t in with_tokens}),
            "partial": any(t.metrics.usage.partial for t in with_tokens),
            "wall_clock_s_total": round(sum(t.metrics.wall_clock_s for t in with_tokens), 1),
            "not_a_completed_cost": (
                "tokens spent by trials this arm could not score - they crashed, timed out, or "
                "wrote no code - so this is real spend that bought no scoreable result. Mostly a "
                "floor recovered from the per-role harvest rather than a total (see token_sources; "
                "defect H10 - it used to read as 0 and had to be inferred from wall clock). "
                "Excluded from trials, billed_tokens_total and every ratio above, because a "
                "crashed trial's tokens inside a completed trial's total would overstate the cost "
                "of a delivered result and understate cost-per-result."
            ),
        }
    }


def summarise(trials: Sequence[Trial], *, ceiling: CostCeiling | None = None) -> dict[str, Any]:
    """Per-arm aggregate. Reports what was measured and flags what was not.

    **The arm list is `(SINGLE_AGENT_ARM, PIPELINE_ARM)` - `("b", "x")` - plus any other arm
    actually present, and the order of those two matters.** Every arm with a journalled trial is in
    the aggregate that gets printed and written to `trials.json`.

    The list is *additive* rather than "the arms present" so that **no run's output shape moves
    with its contents**: the grounded-agent and pipeline keys are always emitted, empty or not, and
    a third key appears only in a run that has a third arm's trials. A journal that names the arms
    by their legacy ids is translated on load (`Trial.from_dict`), so its objects appear under the
    current letters.

    `ceiling` is keyword-only and defaulted; it carries the one fact `trials.jsonl` cannot record,
    which is what the operator's ceiling *was*. See `_cost_ceiling`.
    """
    out: dict[str, Any] = {}
    extra = tuple(sorted({t.arm for t in trials} - {SINGLE_AGENT_ARM, PIPELINE_ARM}))
    for arm in (SINGLE_AGENT_ARM, PIPELINE_ARM, *extra):
        attempted = [t for t in trials if t.arm == arm]
        outcomes = _outcomes(attempted)
        plan_only = _plan_only(attempted)
        # What the trials excluded below had already spent. Reported beside the scores and never
        # inside them - see `_unscored_spend`.
        unscored_spend = _unscored_spend(attempted)
        # And whether this arm's generation was cut short by its own cost ceiling rather than by the
        # trial count asked for - see `_cost_ceiling`.
        cost_ceiling = _cost_ceiling(attempted, ceiling)
        # And the trials the *pipeline's* own execution budget stopped. Reported beside the ceiling
        # block rather than inside any ratio, because a missing ordinal is a hole in the paired design
        # and not a cheaper arm X - see `_graph_not_completed`.
        graph_stopped = _graph_not_completed(attempted)
        # Two exclusions, not one: `status == "ok"` drops the trials that did not finish, and
        # `implement_code is not False` drops the ones that finished having written no code. See
        # `_plan_only` - scoring those against arm B compares a plan with an implementation.
        # `Trial.scored` is that predicate.
        rows = [t for t in attempted if t.scored]
        if not rows:
            # A run that lost every trial still reports what it spent: `_outcomes` makes
            # `{"trials": 0}` distinguishable from "nothing ran", and the spend blocks carry the money.
            out[arm] = {
                "trials": 0,
                **outcomes,
                **plan_only,
                **unscored_spend,
                **cost_ceiling,
                **graph_stopped,
            }
            continue
        costs = [t.metrics.cost_usd for t in rows if t.metrics.cost_usd is not None]
        held = [t.score.invariant_held for t in rows if t.score.invariant_held is not None]
        snapshots = _snapshots(rows)
        out[arm] = {
            "trials": len(rows),
            "cost_usd_total": round(sum(costs), 4) if costs else None,
            "cost_usd_measured_for": len(costs),
            # Which snapshot(s) seeded these rows. More than one is two
            # generations in one arm, and `modelled_cost` below refuses to price across them.
            "cache_baseline_digests": snapshots,
            "same_snapshot": len(snapshots) <= 1,
            # The comparable half of the pair, and the reason it is a separate block rather than a
            # second value for the key above: `cost_usd_total` is the agent CLI's *billed* figure on
            # Anthropic's first-party list, arm B only, and a modelled Bedrock figure must not land in
            # it. Emitted for every arm on the same list as every other arm - see `_modelled_cost`.
            **_modelled_cost(rows),
            # Counted over the record each row was priced over (`pricing_usage`),
            # so the tokens and `modelled_cost` above are one instrument - the harvest on an arm-X row
            # whose harvest outranks its graph, the row's own usage otherwise.
            "billed_tokens_total": sum(pricing_usage(t)[0].billed_tokens for t in rows),
            "billed_tokens_partial": any(t.metrics.usage.partial for t in rows),
            # Which instrument produced the figure above, in `accounting`'s vocabulary. Stated
            # rather than assumed because arm X has two sources and only one
            # of them is a total: this is what says the scored cost is graph-measured, and what
            # makes it visible if a floor reaches this line. `""` is a row without the field,
            # i.e. one that does not say.
            "billed_tokens_sources": sorted({pricing_usage(t)[1] for t in rows}),
            # The rows' own `pricing_basis`, sorted and distinct: `""` is a row without it.
            "pricing_bases": sorted({t.pricing_basis for t in rows}),
            "unaccounted_invocations": sum(t.metrics.usage.unaccounted_invocations for t in rows),
            # Surfaced here and not only in the per-trial journal, because *this* dict is what
            # gets printed, written to `trials.json` and quoted in the report. The flag stops a
            # zero cache count being read as a finding.
            "cache_unmeasured": any(t.metrics.usage.cache_unmeasured for t in rows),
            "cache_read_tokens_total": sum(t.metrics.usage.cache_read_tokens for t in rows),
            "wall_clock_s_total": round(sum(t.metrics.wall_clock_s for t in rows), 1),
            "invariant_held": f"{sum(1 for h in held if h)}/{len(held)}" if held else None,
            # `Score.no_regressions`: the ran-and-clean property rather than "no regressions
            # found": a gate that could not run reports False, so a skipped gate can never be
            # summarised as a passing one.
            "gate_passed": f"{sum(1 for t in rows if t.score.no_regressions)}/{len(rows)}",
            # Last, so every ratio above stays a ratio over scoreable `ok` trials only.
            **outcomes,
            **plan_only,
            **unscored_spend,
            **cost_ceiling,
            **graph_stopped,
        }
    return out


def write_results(
    run_dir: Path, task: Task, trials: Sequence[Trial], ceiling: CostCeiling | None = None
) -> None:
    payload = {
        "task": task.id,
        "hypothesis": task.hypothesis,
        "is_negative_control": task.is_negative_control,
        "trials": [t.as_dict() for t in trials],
        "summary": summarise(trials, ceiling=ceiling),
    }
    (run_dir / "trials.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


#: The roles arm X resolves a model for. Arm X reads its model **per role from the
#: environment**, which overrides its config file, so a benchmark run cannot silently inherit a
#: tier split from a developer's `autonomous_agent.toml`.
#:
#: Hard-coded rather than derived from `config.ROLE_TIERS` because `autonomous_agent` is imported
#: lazily throughout this module - a machine set up to run arm B only need not be able to import it.
#: The integration pass and the test preflight run under the Developer's model
#: (`AA_MODEL_DEVELOPER`).
_ARM_X_MODEL_ROLES = ("BUSINESS", "ARCHITECT_DESIGN", "DEVELOPER")


def resolve_model(
    explicit: str | None, *, allow_cli_alias: bool = False, env: Mapping[str, str] | None = None
) -> tuple[str | None, str | None]:
    """`(model_id, refusal_message)` for every arm. A refusal means do not spend.

    One definition for every entry point, alias check included.

    `explicit` wins; otherwise `DEFAULT_MODEL_ID`. `env` is accepted as a parameter and nothing
    in it chooses the model.

    Arm B takes a **CLI model alias**, arm X takes a **Bedrock model id**, and they are not the
    same namespace. `us.anthropic.claude-fable-5-1[1m]` is a CLI-side alias for the 1M-context
    tier; Bedrock has no such id and fails every arm-X call with `ValidationException`. A run
    launched on it completes arm B, produces nothing for arm X, and bills the difference.
    `allow_cli_alias` exists only for a dry run, which invokes no model.
    """
    del env  # recorded elsewhere (provider provenance); never a source for the model id
    # `[harness] model` under the operator's overlay; empty means the one default model id.
    model = explicit or str(harness_config.value("model") or "") or DEFAULT_MODEL_ID
    if model and "[" in model and not allow_cli_alias:
        return model, (
            f"model {model!r} is a CLI alias, not a Bedrock model id: arm X calls Bedrock "
            f"directly and every role would fail with ValidationException. Pass the "
            f"underlying id, e.g. --model {model.split('[')[0]}. Note the alias also selects "
            f"a different context tier, so arm B's window changes with it."
        )
    return model, None


def export_role_models(model: str | None, *, explicit: bool) -> None:
    """Put `model` in the environment for every arm-X role, or say why the run is confounded.

    Mutates `os.environ`, which is the only channel arm X reads a model through: `run_arm_x`
    builds `Settings.from_env({**os.environ, ...})`, and a per-role `AA_MODEL_<ROLE>` beats the
    config file. Miss this and arm X silently runs on whatever `autonomous_agent.toml` says.

    Only when `explicit` - the operator typed `--model`. Otherwise nothing is exported and arm X
    runs the product's `ROLE_MODEL_DEFAULTS`; arms A/B keep `model`.
    """
    if not explicit:
        defaults = ", ".join(f"{role} {mid}" for role, mid in ROLE_MODEL_DEFAULTS.items())
        print(f"arm X: product role defaults ({defaults})", file=sys.stderr)
        return
    if not model:
        print(
            "> warning: no model resolved for either arm; arm B will use the CLI default and "
            "arm X its own configuration, so a cost delta will partly measure model choice.",
            file=sys.stderr,
        )
        return
    for role in _ARM_X_MODEL_ROLES:
        os.environ[f"AA_MODEL_{role}"] = model
    # Not "both arms": either entry point can be asked for one arm.
    print(f"model for every role: {model}", file=sys.stderr)


#: `_sandbox_configured_in_file`'s "resolved fine, just not configured" verdict - a named constant
#: so `sandbox_preflight_refusal`'s branch cannot drift from the sentence it matches on.
_NO_SANDBOX_IN_FILE = "the config file configures no sandbox"


def _sandbox_configured_in_file(env: Mapping[str, str]) -> tuple[bool, str]:
    """`(configured, why_not)`: does `autonomous_agent.toml` configure either sandbox setting?

    **Both settings are two-source** - `AA_SANDBOX_CONTAINER`/`AA_SANDBOX_IMAGE` *or*
    `sandbox_container`/`sandbox_image` in `autonomous_agent.toml` - so a check that read only the
    environment would refuse a configuration the product would have honoured.

    Resolved through `Settings.from_env`, which is the one place the two sources are merged, so this
    cannot drift from the precedence the product applies. Wrapped, never raises, and not-configured
    on any failure: `from_env` raises without `LOREKEEPER_PYTHON`, and a configuration that cannot
    be resolved is not evidence of a sandbox. The env-var check happens first and independently, so
    a machine that cannot import the pipeline still gets the cheap half of the answer.

    `why_not` is `""` when configured, and otherwise says which of the two very different absences
    this was: "the file configures no sandbox" or "the file could not be consulted because Settings
    cannot resolve", so the refusal built on it names the right missing variable.
    """
    try:
        from autonomous_agent.config import Settings

        settings = Settings.from_env(dict(env))
    except Exception as exc:  # noqa: BLE001 - absence of proof, not proof of absence
        return False, f"{type(exc).__name__}: {exc}"
    if settings.sandbox_container or settings.sandbox_image:
        return True, ""
    return False, _NO_SANDBOX_IN_FILE


def operator_install_note(env: Mapping[str, str], home: Path) -> str:
    """One line naming what the operator's install would carry into every agent trial.

    `--setting-sources` is absent from the agent argv, so both arms inherit whatever the box's
    Claude config carries - plugins, hooks, skills. This does not close that exposure; it records
    it per run, so the journal can say whether a trial ran beside the operator's plugins and hooks.

    Pure over an injected env and home; never raises; `""` when the config directory is clean or
    absent. An unreadable settings file is *named* rather than read as hook-free - in provenance,
    "could not check" and "checked clean" are different claims.
    """
    config_dir = (
        Path(env["CLAUDE_CONFIG_DIR"]) if env.get("CLAUDE_CONFIG_DIR") else home / ".claude"
    )
    findings: list[str] = []
    try:
        plugins = config_dir / "plugins"
        if plugins.is_dir() and any(plugins.iterdir()):
            findings.append("plugins/")
        for name in ("settings.json", "settings.local.json"):
            settings_file = config_dir / name
            if not settings_file.is_file():
                continue
            try:
                data = json.loads(settings_file.read_text(encoding="utf-8"))
            except OSError, ValueError:
                findings.append(f"an unreadable {name}")
                continue
            if isinstance(data, dict) and data.get("hooks"):
                findings.append(f"hooks in {name}")
    except OSError:
        return ""
    if not findings:
        return ""
    return (
        f"operator install: {config_dir} carries {' and '.join(findings)}, and both agent arms "
        "inherit them - `--setting-sources` is deliberately absent from the argv (the "
        "2026-08-27 second decision, still standing), so a clean install remains the honest "
        "posture for a paid run"
    )


def sandbox_preflight_refusal(
    env: Mapping[str, str] | None = None, *, no_sandbox: bool = False
) -> str:
    """`""` when arm X's sandbox configuration can be read, else what to print and stop.

    **Refuse before spending.** `sandbox_session` raises `SandboxRequired` at role-construction
    time, which is after the run directory, the Maven baseline and possibly earlier trials have been
    paid for; this check costs nothing and fires before any of it.

    Both sandbox shapes are accepted, from either source: `AA_SANDBOX_CONTAINER` (attach to a
    container someone else started) and `AA_SANDBOX_IMAGE` (the product creates its own container
    from an image and bind-mounts the run workspace into it).

    A bare launch is runnable too: `arm_x_settings` writes the gate's image (`MAVEN_IMAGE`) into the
    trial's `Settings` when neither sandbox setting is present, and `sandbox_default_note` tells
    the operator which image applies. What is refused is a configuration that cannot be *read*:
    neither variable in the environment and `Settings` failing to resolve, so the toml half of the
    answer is unknowable. The message names both variables, the default that would apply, and the
    resolver's own failure.

    The variable names are **imported from `autonomous_agent.config`**, never restated here, so the
    harness checks the strings the product reads.
    """
    # The waiver is checked first, and before any import: `--no-sandbox` is a caller asking for no
    # container at all, so there is nothing to configure and nothing to refuse.
    if no_sandbox:
        return ""
    e = os.environ if env is None else env
    try:
        from autonomous_agent.config import SANDBOX_CONTAINER_ENV, SANDBOX_IMAGE_ENV
    # An unimportable pipeline is a real state on a machine set up only to run arm B - see
    # `declared_execution_budget_s`. It is a refusal rather than a warning here, because arm X was
    # asked for and could not run at all, and saying so costs nothing.
    except Exception as exc:  # noqa: BLE001
        return (
            f"arm X was requested but autonomous_agent.config could not be imported "
            f"({type(exc).__name__}: {exc}), so its sandbox configuration cannot be checked and no "
            f"arm-X trial could run. Install the pipeline, or run --arm b."
        )
    if e.get(SANDBOX_CONTAINER_ENV) or e.get(SANDBOX_IMAGE_ENV):
        return ""
    configured, why_not = _sandbox_configured_in_file(e)
    if configured:
        return ""
    if why_not != _NO_SANDBOX_IN_FILE:
        # The file half of the two-source answer could not be consulted at all, and saying
        # "neither env var is set" would send the operator to set variables that are not the
        # problem. `why_not` is most often Settings' own LOREKEEPER_PYTHON
        # sentence, which names the actual missing variable and both ways to set it.
        return (
            f"arm X's sandbox configuration cannot be checked: {SANDBOX_IMAGE_ENV} and "
            f"{SANDBOX_CONTAINER_ENV} are unset in the environment - which alone would be fine, the "
            f"harness then gives arm X the gate's image, {MAVEN_IMAGE} - but the pipeline's Settings, "
            f"the only reader of their autonomous_agent.toml half, could not resolve ({why_not}). "
            f"Fix that first: the sandbox verdict is unknowable until Settings loads, and the first "
            f"arm-X trial would fail the same way after the agent arms were paid."
        )
    # Neither configured, and the file readable: the harness default applies (`arm_x_settings`
    # writes `MAVEN_IMAGE`), so this is a runnable run; `sandbox_default_note` says which image
    # applies.
    return ""


def pipeline_settings_refusal(env: Mapping[str, str] | None = None) -> str:
    """`""` when the pipeline's `Settings` resolve, else why arm X could not run, pre-spend.

    Without this, `Settings.from_env` raises inside `arm_x_settings` at the first arm-X trial -
    after the agent arms' spend and the minutes-long Maven baseline. The message is the resolver's
    own rather than a paraphrase, so it names the actual missing variable (LOREKEEPER_PYTHON, and
    both ways to set it) and cannot drift from what the product would have raised.
    """
    try:
        from autonomous_agent.config import Settings

        Settings.from_env(dict(os.environ if env is None else env))
    except Exception as exc:  # noqa: BLE001 - any unresolvable Settings is the same pre-spend fact
        return (
            f"arm X was requested but the pipeline's Settings cannot resolve, so its first trial "
            f"would fail only after everything sequenced before it was paid for. "
            f"{type(exc).__name__}: {exc}"
        )
    return ""


def provider_region_refusal(env: Mapping[str, str] | None = None) -> str:
    """`""` when the launch has a region, else the must-have's refusal, pre-spend. The region
    comes from `AWS_REGION` or the operator's `aws_region`, and an arm, a probe or a role handed
    an empty one would fail only after the preflights were paid for. The sentence is the
    resolver's own. Never raises."""
    try:
        provider_region(os.environ if env is None else env)
    except ValueError as exc:
        return f"no AWS region for this launch: {exc}"
    return ""


def lorekeeper_advertisement_refusal(client: Any) -> str:
    """`""` when this open client advertises every authority tool, else one sentence naming the gap.

    One definition, two callers - the per-trial check in `run_arm_x` (a server can die
    mid-generation, so the preflight does not replace it) and the pre-spend
    `mcp_preflight_refusal` - so the two cannot drift. The wording is the `blocked` reason a
    journal row carries.
    """
    from autonomous_agent.grounding.lorekeeper import AUTHORITY_TOOLS, tool_name_of

    advertised = {tool_name_of(t) for t in client.list_tools_sync()}
    missing = sorted(AUTHORITY_TOOLS - advertised)
    if missing:
        return f"Lorekeeper did not advertise: {', '.join(missing)}"
    return ""


def _preflight_mcp_client(wants_arm_x: bool) -> Any:
    """The client `mcp_preflight_refusal` opens on a real run. Raises when none can be built.

    The pipeline's own client when Settings resolve - the exact object `run_arm_x` uses. When
    they do not and only agent arms were selected, the server the arm will use instead
    (`preflight_fallback_server`: the declared hosted server, else the `.mcp.json` declaration
    `write_mcp_config` hands the agent CLI) - because an arm-B-only machine without
    LOREKEEPER_PYTHON is runnable and must not be refused over a variable only arm X needs. With
    arm X selected the Settings failure propagates: that run cannot proceed, and
    `pipeline_settings_refusal` has already said so in its own words.
    """
    from autonomous_agent.config import Settings

    try:
        settings = Settings.from_env(dict(os.environ))
    except Exception:  # the agent arms' fallback below; arm X re-raises
        if wants_arm_x:
            raise
        from mcp import stdio_client
        from strands.tools.mcp import MCPClient

        params = preflight_fallback_server(Path(__file__).resolve().parents[2], os.environ)
        return MCPClient(lambda: stdio_client(params))
    from autonomous_agent.grounding.lorekeeper import lorekeeper_client

    return lorekeeper_client(settings)


def preflight_fallback_server(project: Path, env: Mapping[str, str]) -> StdioServerParameters:
    """The Lorekeeper server the agent arms' pre-run check opens without the pipeline's settings.

    With a hosted Lorekeeper declared for the run's backend: the signing bridge to it, as the
    pipeline's client starts it - the server arm B reads. Otherwise the `lorekeeper` entry of
    `project`'s `.mcp.json` (`preflight_fallback_parameters`).
    """
    from autonomous_agent.grounding.lorekeeper import PROFILE_VARIABLE, server_environment

    hosted = declared_servers(env).get(LOREKEEPER_SERVER_NAME)
    if hosted is not None and hosted.hosted:
        command, *module = mcp_servers.bridge_command()
        return StdioServerParameters(
            command=command,
            args=[*module, *mcp_servers.bridge_args(hosted), "--profile-env", PROFILE_VARIABLE],
            env=server_environment(env),
        )
    declared_file = declared_mcp_file(project) or project / ".mcp.json"
    declared = json.loads(declared_file.read_text(encoding="utf-8"))["mcpServers"]["lorekeeper"]
    return preflight_fallback_parameters(declared, env)


def preflight_fallback_parameters(
    declared: Mapping[str, Any], env: Mapping[str, str]
) -> StdioServerParameters:
    """The Lorekeeper server as `.mcp.json` declares it, spawnable.

    The CLI expands `${VAR}` / `${VAR:-default}` in `.mcp.json` itself; this fallback expands them
    the same way, with the declared `env` on top of the same `LOREKEEPER_*`/`AWS_*` pass-through the
    product's client uses.
    """
    from autonomous_agent.grounding.lorekeeper import server_environment

    cfg = expanded_server(declared, env)
    return StdioServerParameters(
        command=str(cfg["command"]),
        args=[str(a) for a in (cfg.get("args") or [])],
        env=server_environment(env, declared=cfg.get("env") or None),
    )


@dataclass(frozen=True)
class LorekeeperHealth:
    """What one pre-spend look at the Lorekeeper MCP server found.

    `ok` means the server started, advertised every authority tool **and answered a real
    call** - `list_repositories` returned a non-empty list. `detail` is `""` when ok, else
    `<step>: <what>` where the step is one of `handshake`, `advertisement`, `list_repositories`,
    `empty corpus`; `mcp_preflight_refusal` turns the step into the operator's sentence.
    `repositories` and `tools_advertised` are `None` where the check did not get that far.

    A record and not a boolean: the outcome is said at the start of the run, said again at the
    end when it was bad, and kept in run-meta - three consumers of one fact, so the fact is stored
    once (`as_dict`) and worded once (`line`).
    """

    ok: bool
    detail: str
    repositories: int | None
    tools_advertised: int | None
    checked_at: float
    #: `{space_id: last_commit_sha}` of the listing, for the drift line of a
    #: registered corpus. Not part of the record (`as_dict`) and not compared.
    space_pins: dict[str, str] = field(default_factory=dict, compare=False, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "detail": self.detail,
            "repositories": self.repositories,
            "tools_advertised": self.tools_advertised,
            "checked_at": self.checked_at,
        }

    def line(self) -> str:
        """The stderr line: `lorekeeper: ok — N repositories, M tools` or `lorekeeper: DOWN — …`."""
        if self.ok:
            return (
                f"lorekeeper: ok — {self.repositories} repositories, "
                f"{self.tools_advertised} tools"
            )
        return f"lorekeeper: DOWN — {self.detail}"


def lorekeeper_health_check(
    arms: Sequence[str], *, client: Any | None = None, now: Callable[[], float] = time.time
) -> LorekeeperHealth:
    """Open the server once, list its tools, call `list_repositories`. **Never raises.**

    Runs for every selection, arm A included - an arm-A-only run *mentions* a dead server at
    its start and its end rather than being refused by it, and a mention needs the look. The
    advertisement step is `lorekeeper_advertisement_refusal`, the one definition `run_arm_x` also
    uses per trial, so the three cannot drift. The functional step is the product's own
    `list_repositories_via` (it knows the SDK's `{"text": …}` block shape and the server's
    bare-array payload).

    `client` is the tests' seam; a real run builds `_preflight_mcp_client`, whose fallback to the
    `.mcp.json` declaration for an agent-arms-only selection is what lets an arm-A/B box without
    `LOREKEEPER_PYTHON` still be checked.
    """
    from autonomous_agent.grounding.lorekeeper import list_repositories_via

    try:
        if client is None:
            client = _preflight_mcp_client(PIPELINE_ARM in arms)
        with client:
            tools_advertised = len(client.list_tools_sync())
            missing = lorekeeper_advertisement_refusal(client)
            if missing:
                return LorekeeperHealth(
                    False, f"advertisement: {missing}", None, tools_advertised, now()
                )
            try:
                payload = list_repositories_via(client)
            except Exception as exc:  # noqa: BLE001 - the step, not the exception type, matters
                return LorekeeperHealth(
                    False,
                    f"list_repositories: {failure_text(exc)}",
                    None,
                    tools_advertised,
                    now(),
                )
    # Building the client, the handshake and the tool listing each have their own ways to die;
    # every one of them is the same pre-spend fact.
    except Exception as exc:  # noqa: BLE001
        return LorekeeperHealth(False, f"handshake: {failure_text(exc)}", None, None, now())
    # The server sends a bare JSON array of spaces; a dict with `repositories` is accepted too, the
    # same tolerance the product's `preflight` extends.
    spaces = payload.get("repositories") if isinstance(payload, dict) else payload
    count = len(spaces) if isinstance(spaces, list) else 0
    if not count:
        return LorekeeperHealth(
            False,
            "empty corpus: list_repositories returned no repositories",
            0,
            tools_advertised,
            now(),
        )
    pins = {
        str(space.get("space_id")): str(space.get("last_commit_sha") or "")
        for space in (spaces if isinstance(spaces, list) else [])
        if isinstance(space, dict)
    }
    return LorekeeperHealth(True, "", count, tools_advertised, now(), space_pins=pins)


def mcp_preflight_refusal(
    arms: Sequence[str], *, client: Any | None = None, health: LorekeeperHealth | None = None
) -> str:
    """`""` unless a grounded arm was selected and Lorekeeper could not answer for it, pre-spend.

    The per-trial check inside `run_arm_x` comes, with the default cheapest-first arm order,
    *after* every agent-arm trial has been paid; this one comes before. The look is
    `lorekeeper_health_check` (advertisement **and** a real `list_repositories`), taken once in
    `main` and passed in as `health` so the record printed at the start, written to run-meta and
    turned into this refusal is one and the same; without a record the check runs here, on
    `client`. The handshake spends no model money. The per-trial check in `run_arm_x` stays - a
    server can die mid-generation.

    Silent when no grounded arm is selected: arm A needs no Lorekeeper, and a pure-arm-A run
    is never refused here - `main` prints the record's line instead.
    """
    if not any(a in (SINGLE_AGENT_ARM, PIPELINE_ARM) for a in arms):
        return ""
    if health is None:
        health = lorekeeper_health_check(arms, client=client)
    if health.ok:
        return ""
    step, _, what = health.detail.partition(": ")
    if step == "handshake":
        return (
            f"the Lorekeeper MCP server could not answer the pre-spend handshake ({what}). Every "
            f"grounded trial (arms b/x) depends on it, and with the default cheapest-first arm "
            f"order every agent-arm trial would have been paid before an arm-X trial discovered "
            f"this. Fix the server or run --arm a."
        )
    if step == "advertisement":
        return (
            f"{what} - refused before any trial was paid for. The same comparison would "
            f"otherwise first fail inside an arm-X trial, after the agent arms' spend."
        )
    if step == "list_repositories":
        return (
            f"the Lorekeeper MCP server advertised its tools but could not answer "
            f"list_repositories ({what}). Every grounded trial (arms b/x) depends on a server that "
            f"answers, not one that only lists tools - refused before any trial was paid for. "
            f"Fix the server (the 17/09/2026 cause was an expired credential) or run --arm a."
        )
    return (
        f"Lorekeeper's corpus is empty ({health.detail}), so every grounded role would design "
        f"against nothing - refused before any trial was paid for. Ingest a corpus or run --arm a."
    )


def mcp_config_refusal(env: Mapping[str, str] | None = None) -> str:
    """`""` when the project file under the operator's file declares its MCP servers correctly,
    else every finding of `mcp_servers.findings` in one refusal. The first MCP check: a wrong
    declaration is named before any server is started."""
    found = mcp_servers.findings(project_config.merged(env))
    if not found:
        return ""
    return (
        f"the MCP server declarations are wrong ({len(found)}): {' '.join(found)} The run is "
        f"refused before any trial was paid for: fix autonomous_agent.toml."
    )


#: How many missing space ids `hosted_store_refusal` names.
MISSING_SPACES_SHOWN = 5


def hosted_store_refusal(hosted_spaces: Collection[str], direct_spaces: Collection[str]) -> str:
    """`""` when the hosted Lorekeeper server lists every space of the store the environment
    names (it may list more), else one sentence with the count and the first missing ids."""
    served = set(hosted_spaces)
    missing = sorted(space for space in set(direct_spaces) if space not in served)
    if not missing:
        return ""
    shown = ", ".join(missing[:MISSING_SPACES_SHOWN])
    if len(missing) > MISSING_SPACES_SHOWN:
        shown += ", ..."
    return (
        f"the hosted Lorekeeper server does not serve the store named in the environment: "
        f"{len(missing)} of the {len(set(direct_spaces))} spaces ({shown}) of that store are not "
        f"in its listing, so the arms would read another corpus than the one registered - "
        f"refused before any trial was paid for. Point the hosted server at that store, or set "
        f'`transport = "stdio"` in [mcp_servers.{mcp_servers.LOREKEEPER}].'
    )


def _listed_spaces(client: Any) -> list[str]:
    """The space ids `list_repositories` answers through `client`, opened here."""
    from autonomous_agent.grounding.lorekeeper import list_repositories_via

    with client:
        payload = list_repositories_via(client)
    rows = payload.get("repositories") if isinstance(payload, dict) else payload
    return [
        str(row["space_id"])
        for row in (rows if isinstance(rows, list) else [])
        if isinstance(row, dict) and row.get("space_id")
    ]


def hosted_store_check(
    arms: Sequence[str],
    hosted_spaces: Collection[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    backend: str | None = None,
    hosted_client: Any | None = None,
    direct_client: Any | None = None,
) -> tuple[str, str]:
    """`(refusal, verdict)`: whether a hosted Lorekeeper serves the store the environment names.

    Compared only for a hosted declaration with a grounded arm selected (`not applicable: ...`
    otherwise, nothing opened). The hosted listing is `hosted_spaces` - the health check's - or
    is read through `hosted_client`, else the declared client; the store's own listing is read
    through `direct_client`, else the direct server started from the same environment. A direct
    store that cannot be read is `not compared: <why>`, never a refusal: the hosted server already
    answered. The verdict is `ok: <n> spaces` when every space of the store is served and
    `would-refuse` with the refusal.
    """
    e = os.environ if env is None else env
    if not declared_servers(env, backend)[mcp_servers.LOREKEEPER].hosted:
        return "", "not applicable: stdio"
    if not any(arm in (SINGLE_AGENT_ARM, PIPELINE_ARM) for arm in arms):
        return "", "not applicable: no grounded arm"
    store = lorekeeper_store_env(e)
    if not (store.get("LOREKEEPER_S3_KB_BUCKET") or store.get(LOREKEEPER_LOCAL_STORE_KEY)):
        return "", "not compared: no store is named in the environment"
    from autonomous_agent.grounding.lorekeeper import lorekeeper_client

    if direct_client is None or (hosted_spaces is None and hosted_client is None):
        from autonomous_agent.config import Settings

        try:
            settings = Settings.from_env(dict(e))
        except Exception as exc:  # noqa: BLE001 - no settings, no direct server to compare with
            return "", f"not compared: the direct server cannot be started ({failure_text(exc)})"
        if direct_client is None:
            direct_client = lorekeeper_client(settings, env, transport=mcp_servers.STDIO)
        if hosted_spaces is None and hosted_client is None:
            hosted_client = lorekeeper_client(settings, env)
    try:
        direct = _listed_spaces(direct_client)
    except Exception as exc:  # noqa: BLE001 - any failure of the direct server is the same fact
        return "", f"not compared: the direct server failed ({failure_text(exc)})"
    if not direct:
        return "", "not compared: the direct server lists no space"
    if hosted_spaces is None:
        try:
            hosted_spaces = _listed_spaces(hosted_client)
        except Exception as exc:  # noqa: BLE001 - the health check words a dead hosted server
            return "", f"not compared: the hosted server failed ({failure_text(exc)})"
    refusal = hosted_store_refusal(hosted_spaces, direct)
    return refusal, "would-refuse" if refusal else f"ok: {len(set(direct))} spaces"


def container_runtime_refusal(
    runtime: str | None,
    *,
    gate_enabled: bool,
    arm_x_needs_sandbox: bool,
    agent_arms: bool = False,
) -> str:
    """`""` when a runtime was found or nothing selected needs one, else what to print and stop.

    The need is computed from the gate *and* arm X's build sandbox, so `--skip-maven` does not
    remove the check (a permission-denied socket reads as no runtime), and the message names whose
    need went unmet.

    `agent_arms`: arms A and B run inside a per-trial container and have no waiver, so a selection
    that includes one needs a runtime whatever the gate and the sandbox say.
    """
    if runtime or not (gate_enabled or arm_x_needs_sandbox or agent_arms):
        return ""
    if agent_arms:
        return (
            f"no working container runtime found; arms A and B run in a container since "
            f"25/09/2026 and are never launched on the host shell, so an agent-arm selection "
            f"cannot start. Pass --container-runtime /abs/path or set {RUNTIME_ENV}."
        )
    if gate_enabled and arm_x_needs_sandbox:
        return (
            f"no working container runtime found; the validation gate and arm X's Developers' build "
            f"sandbox both need one. Pass --container-runtime /abs/path or set {RUNTIME_ENV}. "
            f"Each waiver waives only its half - --skip-maven accepts an unvalidated result, "
            f"--no-sandbox the documented build-sandbox deviation - so one alone still refuses here."
        )
    if arm_x_needs_sandbox:
        return (
            f"no working container runtime found; arm X's Developers' build sandbox cannot be created or "
            f"attached, which would otherwise surface at the first arm-X trial after the agent "
            f"arms were paid. Pass --container-runtime /abs/path or set {RUNTIME_ENV}, or pass "
            f"--no-sandbox to accept the documented deviation."
        )
    return (
        f"no working container runtime found; the validation gate cannot run. "
        f"Pass --container-runtime /abs/path or set {RUNTIME_ENV}, or re-run with "
        f"--skip-maven to accept an unvalidated result."
    )


def _run_probe(argv: list[str]) -> subprocess.CompletedProcess[str]:
    """`find_container_runtime`'s probe shape: capture, bounded, no stdin, never `check`."""
    return processes.run(
        argv, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, check=False
    )


def sandbox_image_refusal(
    runtime: str | None,
    env: Mapping[str, str] | None = None,
    *,
    no_sandbox: bool = False,
    probe: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None,
    toolchain: str = "maven",
) -> str:
    """`""` unless the configured sandbox names an image or container the runtime cannot see.

    With nothing configured the image probed is the `toolchain`'s gate image
    (`default_sandbox_image`) - what `arm_x_settings` writes for that corpus - so a Node corpus's bare
    launch probes `node:24-bookworm`, never the Maven image it will not build in.

    `sandbox_preflight_refusal` checks that a configuration is *present*; this checks that what it
    names exists. Probed read-only with `image inspect` / `inspect`: **a missing image is refused
    with the pull command named, never pulled**, because a preflight must not change machine state.

    Deliberately silent when another check owns the answer: no runtime
    (`container_runtime_refusal`), a `--no-sandbox` waiver, an unresolvable or unimportable
    pipeline (`pipeline_settings_refusal` / the sandbox refusal's import branch). Precedence matches
    `sandbox_session`: a container wins over an image, so what is probed is exactly what the
    product would use - the bare launch included: with neither setting present the trial's sandbox
    is the gate's image (`arm_x_settings`), so that image is probed and a box without it is refused
    with the pull command named, as any configured image is.
    """
    fallback = default_sandbox_image(toolchain)
    if no_sandbox or not runtime:
        return ""
    e = os.environ if env is None else env
    try:
        from autonomous_agent.config import SANDBOX_CONTAINER_ENV, SANDBOX_IMAGE_ENV, Settings
    except Exception:  # noqa: BLE001 - an unimportable pipeline is the sandbox refusal's verdict
        return ""
    defaulted = False
    try:
        settings = Settings.from_env(dict(e))
        container = settings.sandbox_container or ""
        image = settings.sandbox_image or ""
        if not container and not image:
            image, defaulted = fallback, True
    except Exception:  # noqa: BLE001 - pipeline_settings_refusal owns that verdict
        container = e.get(SANDBOX_CONTAINER_ENV, "")
        image = e.get(SANDBOX_IMAGE_ENV, "")
    ask = _run_probe if probe is None else probe
    tool = Path(runtime).name
    if container:
        result = _probe_or_none(
            ask, [runtime, "inspect", "--format", "{{.State.Running}}", container]
        )
        if result is None or result.returncode != 0 or result.stdout.strip() != "true":
            return (
                f"{SANDBOX_CONTAINER_ENV}={container} names a container `{tool}` cannot see "
                f"running, so arm X's Executer would fail to attach at its first trial, after "
                f"the agent arms were paid. Start the container yourself - a preflight must not "
                f"change machine state - or unset {SANDBOX_CONTAINER_ENV} to let "
                f"{SANDBOX_IMAGE_ENV} (create-per-trial, the better shape) take over."
            )
        return ""
    if image:
        result = _probe_or_none(ask, [runtime, "image", "inspect", image])
        if result is None or result.returncode != 0:
            named = (
                f"{image}, the harness default for arm X's sandbox (the gate's image; neither "
                f"{SANDBOX_IMAGE_ENV} nor {SANDBOX_CONTAINER_ENV} is set),"
                if defaulted
                else f"{SANDBOX_IMAGE_ENV}={image}"
            )
            return (
                f"{named} is not present locally, so creating arm X's "
                f"sandbox would fail at its first trial, after the agent arms were paid. Run "
                f"`{tool} pull {image}` yourself and re-run - the command is named, never run: "
                f"a preflight must not change machine state."
            )
        return ""
    return ""


def _probe_or_none(
    probe: Callable[[list[str]], subprocess.CompletedProcess[str]], argv: list[str]
) -> subprocess.CompletedProcess[str] | None:
    """One probe, `None` on the runtime's own failure modes; anything else propagates."""
    try:
        return probe(argv)
    except OSError, subprocess.SubprocessError:
        return None


#: One file per run directory, merge-written: the per-run provenance record. Beside
#: `trials.jsonl`, read by `--rerender-from`, possibly absent. It is the one run record
#: (`run_record.RUN_RECORD_NAME`, the benchmark's name); a run directory that holds only a
#: `run_meta.json` keeps it, and the reader falls back to it.
RUN_META_NAME = run_record.RUN_RECORD_NAME


def read_run_meta(run_dir: Path) -> dict[str, Any]:
    """The run's record (`run_record.read_run_record`), `{}` when absent or unreadable.

    A missing file and a corrupt one both read as "not recorded": a record under-claims, never
    invents.
    """
    return run_record.read_run_record(run_dir)


def write_run_meta(run_dir: Path, updates: Mapping[str, Any]) -> None:
    """Merge `updates` into the run record, keeping every key another writer already put there."""
    run_record.merge_run_record(run_dir, updates)


def preflight_echo(checks: Mapping[str, str]) -> str:
    """The consolidated checked-list, one line.

    Printed before the first trial and recorded in run-meta, so an operator reading a paid run's
    stderr - and a later re-render - can see what was verified.
    """
    return "preflight: " + "; ".join(f"{name} {verdict}" for name, verdict in checks.items())


def provider_provenance(env: Mapping[str, str], model: str | None) -> dict[str, Any]:
    """Where the traffic would go, as found at run start. Recorded, never pinned.

    Nothing pins the provider - `CLAUDE_CODE_USE_BEDROCK` comes from the operator's settings or
    shell - so the routing facts are copied into the run's own record before the first trial, and
    a journal can say which provider a paid figure came from. Recording changes no trial behaviour
    and no figure.

    Pure over an injected env. `None` means the variable was absent, not set-to-empty - absence
    is a fact about the box and renders as "unset", never as a guess. `bedrock_priced_region`
    rides along because `modelled_spend` prices every arm on that one region's list from recorded
    tokens: a routing region that differs moves no modelled figure, but a reader comparing the
    report to a bill needs both regions on the record. `model` is what the harness resolved and
    asked every arm to run on (`resolve_model`), `None` when each arm fell back to its own
    default. Written once per run - it is provenance about the box, not a per-arm fact.
    """
    return {
        "claude_code_use_bedrock": env.get("CLAUDE_CODE_USE_BEDROCK"),
        "aws_region": env.get("AWS_REGION"),
        "bedrock_priced_region": BEDROCK_PRICED_REGION,
        "model": model,
    }


def default_layout(corpus: Corpus) -> str:
    """The layout a run of `corpus` gets when `--layout` is not given:
    `multirepo` for a polyrepo corpus - there is no monorepo to serve - and `mono` otherwise.
    `abx_benchmark` consults it only for a task without a `start_repo`; a task with one is
    multirepo by default in both entry points."""
    return "multirepo" if corpus.kind == "polyrepo" else "mono"


def polyrepo_layout_refusal(layout: str, corpus: Corpus) -> str | None:
    """The one stderr line for `--layout mono` against a polyrepo corpus, else `None`.

    Pure. Both entry points
    call it right after the layout is resolved and before the corpus is fetched (`ensure_corpus`
    for a polyrepo corpus is a hundred clones) and before every probe, print it and exit 2.
    """
    if layout == "mono" and corpus.kind == "polyrepo":
        return (
            f"--layout mono is not available for the polyrepo corpus '{corpus.name}': there is "
            "no monorepo to serve; omit --layout or pass --layout multirepo"
        )
    return None


# --- a registered corpus at launch ---------------------------------------------------------------
#
# A corpus the operator registered (`autonomous-agent add-corpus`) carries `dir_name`; a built-in
# does not and takes none of these branches.

TOOLCHAIN_SOURCE_START = "start_repo"
TOOLCHAIN_SOURCE_CORPUS = "corpus"
TOOLCHAIN_SOURCE_DEFAULT = "default"
#: The toolchains a gate exists for.
GATED_TOOLCHAINS = ("node", "maven")


def registered_document(
    corpus: Corpus, env: Mapping[str, str] | None = None
) -> dict[str, Any] | None:
    """The registration document `corpus` was built from, or `None` for a built-in corpus."""
    if not corpus.dir_name:
        return None
    from autonomous_agent.corpus_registry import registry

    try:
        return registry.load(corpus.name, env)
    except KeyError, ValueError:
        return None


def registered_layout_refusal(layout: str, corpus: Corpus) -> str | None:
    """The one stderr line for a layout that contradicts a registration, else `None`: a
    many-repository registration has no monorepo, and a `--layout mono` registration (one Maven
    repository of a space) is one tree with no repository to start in."""
    if not corpus.dir_name:
        return None
    if layout == "mono" and corpus.kind == "polyrepo":
        return (
            f"--layout mono: the corpus '{corpus.name}' is registered as a many-repository estate; "
            "omit --layout (one Maven space as one tree is registered with: autonomous-agent "
            "add-corpus --space <space id> --layout mono)"
        )
    if layout == "multirepo" and corpus.kind == "mono":
        return (
            f"--layout multirepo / --start-repo: the corpus '{corpus.name}' is registered with "
            "--layout mono (one tree); omit them, or register the space again without --layout mono"
        )
    return None


def member_toolchains(corpus: Corpus) -> dict[str, str]:
    """`{repository: toolchain}` of a registered many-repository corpus (`node`, `maven`, `none`);
    `{}` for a corpus whose members carry none - a built-in."""
    return {m.name: m.toolchain for m in corpus.members if m.toolchain}


def run_toolchain(corpus: Corpus, start_repo: str | None) -> tuple[str, str]:
    """`(toolchain, source)` arm X's settings, the sandbox image and the arms' rule text run under:
    the start repository's own, else the corpus's, else `maven` - one per run, whatever the estate
    mixes. A built-in corpus: its toolchain, source `corpus`."""
    own = member_toolchains(corpus).get(start_repo or "", "")
    if own in GATED_TOOLCHAINS:
        return own, TOOLCHAIN_SOURCE_START
    if corpus.toolchain in GATED_TOOLCHAINS:
        return corpus.toolchain, TOOLCHAIN_SOURCE_CORPUS
    return "maven", TOOLCHAIN_SOURCE_DEFAULT


def toolchain_counts(corpus: Corpus) -> dict[str, int]:
    values = list(member_toolchains(corpus).values())
    return {name: values.count(name) for name in ("node", "maven", "none")}


def mixed_estate_line(corpus: Corpus, toolchain: str) -> str:
    """The launch line of a registered many-repository corpus: how many repositories of each
    toolchain it holds and the one arm X builds with."""
    counts = toolchain_counts(corpus)
    return (
        f"mixed estate: {counts['node']} node, {counts['maven']} maven, {counts['none']} without a "
        f"toolchain; arm X builds with {toolchain}"
    )


def ungateable_refusal(corpus: Corpus, *, gate_enabled: bool) -> str | None:
    """A registered corpus none of whose repositories has a Node or Maven toolchain cannot be
    gated: refused while the gate is on, naming the switch."""
    if not corpus.dir_name or not gate_enabled or corpus.kind != "polyrepo":
        return None
    if any(t in GATED_TOOLCHAINS for t in member_toolchains(corpus).values()):
        return None
    return (
        f"corpus '{corpus.name}': no repository has a Node or Maven toolchain, so nothing can be "
        "gated; switch the gate off (--no-gate on local_arm_run.py, --skip-maven on the benchmark)"
    )


def drifted_members(registration: Mapping[str, Any], store_pins: Mapping[str, str]) -> list[str]:
    """The repositories of `registration` whose space the store now holds at another commit,
    sorted. A space the listing does not carry is not drift here (`check-corpus` names it)."""
    return sorted(
        str(row["name"])
        for row in registration.get("members", ())
        if store_pins.get(str(row.get("space_id"))) not in (None, "", row.get("pinned_sha"))
    )


def drift_line(registration: Mapping[str, Any], store_pins: Mapping[str, str]) -> str | None:
    """The one warning line when the store has moved past pins of a registered corpus (arms B and X
    would read knowledge newer than the code they edit), else `None`. Never a refusal."""
    moved = drifted_members(registration, store_pins)
    if not moved:
        return None
    name = str(registration["name"])
    shown = ", ".join(moved[:3]) + ("…" if len(moved) > 3 else "")
    return (
        f"> warning: corpus {name}: the store has moved past {len(moved)} of "
        f"{len(registration['members'])} pins ({shown}) - refresh-corpus {name}"
    )


def registration_record(registration: Mapping[str, Any], drift: Sequence[str]) -> dict[str, Any]:
    """What `run-meta.json` keeps of a registered corpus: `corpus_registration`."""
    from autonomous_agent.corpus_registry import registry

    return {
        "digest": registry.digest(registration),
        "source_kind": registration["source_kind"],
        "source_ids": list(registration["source_ids"]),
        "generated_at": registration["generated_at"],
        "drift": list(drift),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A/B the autonomous-agent pipeline")
    ap.add_argument("--task", required=True)
    ap.add_argument("--corpus", default=harness_config.default("corpus"))
    ap.add_argument(
        "--layout",
        choices=("mono", "multirepo"),
        default=None,
        help="default: mono for a mono corpus, multirepo for a polyrepo one (mono is then "
        "refused). mono: one worktree of the whole corpus, so one grep reaches the estate. "
        "multirepo: each service served as its own repo over git://, so reading another "
        "costs a clone.",
    )
    ap.add_argument("--arm", choices=("b", "x", "both", "both-x-first"), default="both")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument(
        "--model",
        help=f"The model the agent arms run on. Default: {DEFAULT_MODEL_ID} (since 10/11/2026; "
        "us.anthropic.claude-fable-5-1 from 18/09/2026 until then). "
        "Typed, it is also exported to every arm-X role as AA_MODEL_<ROLE> (one model "
        "everywhere); omitted, arm X runs the product's per-role defaults (07/11/2026, AA-524). "
        "Until 18/09/2026 the default was the shell's "
        "ANTHROPIC_DEFAULT_OPUS_MODEL - us.anthropic.claude-opus-5 on every recorded run. "
        "Measured: the first pilot ran arm B on opus-5 and arm X on opus-4-5 + sonnet-4-6, "
        "which makes any cost delta a measurement of model choice at least as much as of "
        "orchestration.",
    )
    ap.add_argument("--run-id", help="Reuse/name a run directory (the resume key)")
    ap.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Root for arm X's per-execution artifacts directories "
        "(<ddmmyyyy>T<hhmm>_<task-id>/, holding the handoff record and the exported developer "
        "tree). Defaults to <run-dir>/artifacts, i.e. inside this run's own directory, so the "
        "artifacts of a trial sit beside the journal entry that scored it. The pipeline's own "
        "default is a single absolute machine-wide directory outside the checkout, which would "
        "pool every trial of every run into one place where location no longer identifies a "
        "trial - the harness has to say where its output goes rather than inherit the product's. "
        "Arm B gets none: a single agent has no roles, so it has no handoffs to record.",
    )
    ap.add_argument(
        "--agent-timeout",
        type=int,
        default=None,
        help="Wall-clock seconds per trial, applied to BOTH arms. Omitted, each arm gets "
        f"its own default: arm B {default_timeout_s(SINGLE_AGENT_ARM)} s (empirical - 1,800 s until "
        f"16/09/2026, when arm A hit that cap on the twelve-service task; since 2026-08-27 this "
        f"clock is the agent arms' ONLY per-trial guard, the sibling alignment having removed "
        f"--max-budget-usd), arm X "
        f"{default_timeout_s(PIPELINE_ARM)} s (since 07/11/2026 the execution ceiling of "
        f"{ARM_X_EXECUTION_CEILING_S} s the fan-out may extend the graph budget to - or "
        f"{EXECUTION_TIMEOUT_ENV} when larger; the initial budget is {EXECUTION_TIMEOUT_ENV} when "
        f"set, else the harness's arm-X budget of {ARM_X_EXECUTION_BUDGET_S} s since 17/09/2026; the "
        f"product's own default stays 3600 s - plus {ARM_X_OVERHEAD_ALLOWANCE_S} s of harness "
        "overhead outside the graph's timeout). "
        "Since 24/09/2026 an explicit value sets arm X's graph budget too - the cap minus the "
        f"{ARM_X_OVERHEAD_ALLOWANCE_S} s allowance, and its execution ceiling to the same figure - "
        f"unless {EXECUTION_TIMEOUT_ENV} is set, so the "
        "graph's clock keeps firing first under any cap (arm X of the 23/09/2026 T2137 smoke test "
        "finished all 18 stories and halted graph_not_completed against 8,700 s inside a 28,800 s cap). "
        "One shared value used to be 1800, half of what arm X declares, and it killed seven "
        "arm-X trials that had already produced gate-clean work. This is a clock and not a "
        "budget: arm X's dollar bound is --arm-x-budget-usd, enforced between trials, and "
        "the agent arms have none. A trial that spends fast stays inside any clock.",
    )
    ap.add_argument(
        "--arm-x-budget-usd",
        type=float,
        default=None,
        help="Dollar ceiling for arm X across the whole GENERATION, including any trial a resume "
        "of this run directory inherits. Omitted, there is no ceiling - which is what every "
        "generation before 2026-08-22 ran with, arm X's only bound being the clock above. "
        "ENFORCED BETWEEN TRIALS, never in flight: after each arm-X trial the harness refuses to "
        "start the next one when spend + the projected cost of that trial would reach this, so "
        "the trial that crosses the line finishes and is scored normally. In-flight enforcement "
        "would have to live in the pipeline. The spend is a MODELLED Bedrock list price over the "
        "trial's recorded token counts, and those counts are a harvested floor on any trial that "
        "crashed or timed out, so the ceiling can be overshot; it is not the provider-billed "
        "figure arm B's --max-budget-usd bounded before the 2026-08-27 sibling alignment "
        "removed it, and the two are not comparable. Set at or below --arm-x-trial-budget-usd "
        "the pair is refused before anything is spent: with $0.00 spent the projection below "
        "already reaches the ceiling, so arm X's first trial could never start.",
    )
    ap.add_argument(
        "--arm-x-trial-budget-usd",
        type=float,
        default=None,
        help="Expected cost of one arm-X trial, used as the projection term above: the ceiling "
        "stops the run when spend + this >= --arm-x-budget-usd. Omitted, the projection uses the "
        "largest priced arm-X trial already in the journal; with neither - i.e. on the first "
        "trial - it is 0.0 and the check degenerates to 'stop once the ceiling is already spent', "
        "which can overshoot by one whole trial. Stated rather than hidden, because a ceiling is "
        "only as tight as what it can project. Set at or above --arm-x-budget-usd the pair is "
        "refused before anything is spent (the projection would refuse arm X's first trial); set "
        "without --arm-x-budget-usd it bounds nothing at all, and a stderr warning says so.",
    )
    ap.add_argument(
        "--skip-maven",
        action="store_true",
        help="Run without the validation gate (Maven or Node); the result is unvalidated. A "
        "skipped gate reports no regressions, which reads as clean - so it leaves gate_ran false "
        "and no_regressions false rather than passing by default.",
    )
    ap.add_argument(
        "--container-runtime",
        help=f"Absolute path to a container runtime for the Maven gate. Alternatively set "
        f"{RUNTIME_ENV}. Autodetected when omitted.",
    )
    ap.add_argument(
        "--maven-timeout",
        "--gate-timeout",
        dest="maven_timeout",
        type=int,
        default=DEFAULT_MAVEN_TIMEOUT_S,
        help="Seconds per gate run of either toolchain: one mvn run, or one repository's install "
        "and test under the Node gate (--gate-timeout is an alias, 02/11/2026)",
    )
    ap.add_argument(
        "--no-sandbox",
        action="store_true",
        help="Run arm X with no build sandbox for the Developers and the integration pass. A DEVIATION, and one that must be "
        "disclosed in any report drawn from the run: the integration pass can no longer build "
        "or test - and since 2026-08-18 that is a larger deviation than it was, because "
        "with a sandbox it would now build this run's own workspace rather than whatever "
        "the container already held. Scoring is unaffected because the harness runs the "
        "tests itself, but arm X is doing less work than it would in production.",
    )
    ap.add_argument(
        "--remove-worktrees",
        action="store_true",
        help="Tear each trial's worktree down after the trial, as every run did until "
        "18/09/2026. Default: keep it (a registered worktree of the corpus at the pin, the "
        "arm's actual code, handed back to the host user after the gate); the report links it.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the harness without invoking a model: set up, score an empty "
        "workspace, journal the result. Proves the plumbing before spending. Since "
        "2026-08-28 it also runs the free pre-spend preflights a paid run would apply "
        "(Lorekeeper advertisement, LOREKEEPER_PYTHON, sandbox config, container "
        "runtime, image/container existence, strict model resolution) and prints a "
        "> WOULD-REFUSE: line for each blocker instead of exiting 2, so the rehearsal "
        "rehearses the wall too.",
    )
    args = ap.parse_args(argv)

    task = get_task(args.task)
    corpus = get_corpus(args.corpus)
    # Refused before the corpus-root check and every probe: a task written against another corpus
    # costs nothing here.
    refusal = foreign_corpus_refusal([task], corpus.name)
    if refusal:
        print(refusal, file=sys.stderr)
        return 2
    # The layout, resolved here so `--layout mono` against a polyrepo corpus -
    # there is no monorepo to serve - is refused before the corpus is fetched and before every probe.
    layout = args.layout or default_layout(corpus)
    layout_refusal = polyrepo_layout_refusal(layout, corpus)
    if layout_refusal:
        print(layout_refusal, file=sys.stderr)
        return 2
    root = corpus_root(corpus)
    if not corpus_present(corpus, root):
        if corpus.kind == "polyrepo":
            # An absent or stale polyrepo corpus is fetched here, before every
            # probe - the harness's own derived state; the mono corpus gets the
            # refusal below (the operator's pinned artefact shared with Lorekeeper).
            print(
                f"corpus {corpus.name}: fetching {len(corpus.members)} repositories into {root}",
                file=sys.stderr,
            )
            try:
                ensure_corpus(corpus)
            except RuntimeError as exc:
                print(exc, file=sys.stderr)
                return 2
        else:
            print(
                f"corpus not found at {root}. Set {CORPUS_DIR_ENV} and fetch it - the sibling "
                "Lorekeeper benchmark and `pytest -m corpus` both populate the same cache.",
                file=sys.stderr,
            )
            return 2

    # Refuse before spending, not after: a trial costs money and an unscoreable one
    # buys nothing.
    blocker = missing_scorer(task.invariant)
    if blocker and not args.dry_run:
        print(f"cannot run {task.id}: {blocker}", file=sys.stderr)
        return 2
    # ...and that the tree it would be scored *against* can actually answer. Free, and it
    # runs before the first paid trial for the same reason the check above does: a wrong
    # --corpus or an unfetched pin makes every check in the scorer unscoreable. A dry run
    # does not exit on it; it discovers it per trial.
    ground_truth = invariant_ground_truth_refusal(task.invariant, root, corpus.pinned_sha)
    if ground_truth and not args.dry_run:
        print(ground_truth, file=sys.stderr)
        return 2
    if layout == "multirepo" and not task.start_repo:
        print(
            f"task {task.id} declares no start_repo, so it cannot run against the "
            "multi-repo layout",
            file=sys.stderr,
        )
        return 2
    confound: str | None = None
    if layout == "mono" and task.start_repo:
        # Not refused - the layout is recorded per trial and in the summary. But it is
        # said out loud, because in mono one grep reaches every service and the discovery
        # cost this task exists to measure is not being charged - and held for the
        # run-meta write below, because stderr does not survive to a re-render.
        confound = (
            f"{task.id} declares start_repo={task.start_repo!r} and is built for --layout "
            "multirepo. In mono, one search reaches the whole estate, so any discovery result "
            "from this run is confounded."
        )
        print(f"> warning: {confound}", file=sys.stderr)

    # Also refused before spending, and it costs nothing to check: a ceiling of zero or less - or a
    # per-trial estimate at or above the ceiling, whose projection refuses the first trial with $0.00
    # spent - would stop arm X before the run did anything, so it is operator error rather than a very
    # tight budget. Exit 2 is what this module means by that everywhere else.
    refusal = cost_ceiling_refusal(args.arm_x_budget_usd, args.arm_x_trial_budget_usd)
    if refusal:
        print(refusal, file=sys.stderr)
        return 2
    # Not refused, said out loud: a per-trial figure with no ceiling is inert, not wrong.
    trial_alone = trial_budget_inert_warning(args.arm_x_budget_usd, args.arm_x_trial_budget_usd)
    if trial_alone:
        print(trial_alone, file=sys.stderr)
    ceiling = CostCeiling(ceiling_usd=args.arm_x_budget_usd, trial_usd=args.arm_x_trial_budget_usd)

    model, model_refusal = resolve_model(args.model, allow_cli_alias=args.dry_run)
    if model_refusal:
        print(model_refusal, file=sys.stderr)
        return 2
    export_role_models(model, explicit=args.model is not None)

    # The rest of the pre-spend preflight wall. Each check is a pure function above;
    # everything below runs on a dry run too, but report-only - a `> WOULD-REFUSE:` line and the
    # exit code untouched - so the free rehearsal rehearses the blockers a paid run would
    # hit. The echoed verdicts land in `preflight_checks`, printed and recorded once the
    # wall is passed.
    preflight_checks: dict[str, str] = {"corpus": "ok"}
    preflight_checks["scorer"] = f"would-refuse ({blocker})" if blocker else "ok"
    preflight_checks["ground-truth"] = "would-refuse" if ground_truth else "ok"

    def _refused(name: str, text: str) -> bool:
        """Record one verdict; True means main must exit 2 (never on a dry run)."""
        if not text:
            preflight_checks[name] = "ok"
            return False
        if args.dry_run:
            preflight_checks[name] = "would-refuse"
            print(f"> WOULD-REFUSE: {text}", file=sys.stderr)
            return False
        print(text, file=sys.stderr)
        return True

    wants_arm_x = args.arm in (PIPELINE_ARM, "both", "both-x-first")
    arm_x_needs_sandbox = wants_arm_x and not args.no_sandbox
    # A contained arm X is disclosed as a deviation and recorded in run-meta.
    arm_x_contained = arm_x_needs_sandbox and contained_roles_requested(os.environ)
    arms = {
        # The token `both` selects the grounded agent and the pipeline.
        "both": (SINGLE_AGENT_ARM, PIPELINE_ARM),
        "both-x-first": (PIPELINE_ARM, SINGLE_AGENT_ARM),
    }.get(args.arm, (args.arm,))
    # A dry run resolves the model leniently above so it can proceed; the strict verdict a paid
    # run would apply is still rehearsed.
    if args.dry_run:
        _, strict_refusal = resolve_model(args.model, allow_cli_alias=False)
        if strict_refusal:
            print(f"> WOULD-REFUSE: {strict_refusal}", file=sys.stderr)
    if wants_arm_x:
        # Named pre-spend, in the resolver's own words, instead of raising inside the
        # first arm-X trial after arm-B spend and the minutes-long Maven baseline.
        if _refused("LOREKEEPER_PYTHON", pipeline_settings_refusal(os.environ)):
            return 2
        # Arm X's build sandbox needs a container, and the pipeline raises `SandboxRequired` at
        # role-construction time. `sandbox_preflight_refusal` accepts *either* of the two shapes
        # the product supports and refuses only the case that could not start.
        if _refused(
            "sandbox-config", sandbox_preflight_refusal(os.environ, no_sandbox=args.no_sandbox)
        ):
            return 2
        # A bare launch passes - `arm_x_settings` gives arm X the gate's
        # image - so the operator is told which image applies, once.
        # The default image is the corpus's toolchain's - the Node gate's for
        # a Node corpus - so the line and the verdict name the image the trials will build in.
        if default_note := sandbox_default_note(
            os.environ, no_sandbox=args.no_sandbox, toolchain=corpus.toolchain
        ):
            print(default_note, file=sys.stderr)
            preflight_checks["sandbox-config"] = (
                f"ok (default {default_sandbox_image(corpus.toolchain)})"
            )
    else:
        preflight_checks["LOREKEEPER_PYTHON"] = "skipped (arm X not selected)"
        preflight_checks["sandbox-config"] = "skipped (arm X not selected)"
    # Lorekeeper answers before the trial loop, not per arm-X trial after arm-B spend.
    # The look is `lorekeeper_health_check` - advertisement and a real
    # `list_repositories` - taken once, said first, recorded in run-meta, and turned into the
    # refusal for a grounded selection. (This entry point cannot select arm A alone, so the
    # arm-A-only "mention, do not stop" branch is the benchmark's.)
    # A wrong declaration is named first, before any server is started.
    if _refused("mcp-config", mcp_config_refusal()):
        return 2
    health = lorekeeper_health_check(arms)
    print(health.line(), file=sys.stderr)
    if _refused("mcp", mcp_preflight_refusal(arms, health=health)):
        return 2
    # A hosted Lorekeeper must serve the store the environment names: the contained arm B and
    # the registered corpus are that store's. Compared only when the hosted server answered.
    if health.ok:
        store_refusal, store_verdict = hosted_store_check(arms, list(health.space_pins))
        if _refused("mcp-store", store_refusal):
            return 2
        if not store_refusal:
            preflight_checks["mcp-store"] = store_verdict
    else:
        preflight_checks["mcp-store"] = "not compared: the Lorekeeper server did not answer"
    # The contained arm B's server reads its store from the container's environment alone,
    # so the harness shell must name one; refused here, not at the first paid trial.
    if _refused("lorekeeper-store", lorekeeper_store_refusal(os.environ, arms)):
        return 2
    # The other MCP servers - every non-lorekeeper server in `.mcp.json`, granted to
    # every arm - must answer too: the operator configured them, so a dead one is a refusal.
    others = other_mcp_servers()
    excluded_servers = excluded_lorekeeper_like()
    print(other_servers_line(others, excluded_servers), file=sys.stderr)
    if not others:
        preflight_checks["mcp-other"] = "none configured"
    elif _refused("mcp-other", other_mcp_refusal(others, env=os.environ, arms=arms)):
        return 2

    run_id = (
        args.run_id or f"{task.id}-{int(os.environ.get('ABX_RUN_STAMP', '0')) or int(time.time())}"
    )
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    # Not created here, deliberately: `new_run` makes it with `parents=True` on the first arm-X
    # trial that gets that far, so a `--dry-run` - which invokes no model and calls neither -
    # leaves no empty artifacts tree behind claiming executions that never happened.
    artifacts_dir = args.artifacts_dir or (run_dir / "artifacts")

    if args.trials < 5 and args.arm != PIPELINE_ARM and not args.dry_run:
        print(
            f"> warning: {args.trials} trial(s) per arm. Agent runs vary enough that fewer "
            "than 5 does not support a comparison.",
            file=sys.stderr,
        )

    trials = load_journal(run_dir)
    # A trial the cost ceiling *prevented* is journalled without having run - see `already_recorded`.
    already = already_recorded(trials)
    if trials:
        print(
            f"resuming {run_id}: {len(trials)} trial(s) already recorded",
            file=sys.stderr,
        )

    # Resolve the runtime before anything is spent, and not only for the gate:
    # arm X's build sandbox needs one regardless, so `--skip-maven` does not remove the docker
    # probe. A missing runtime is loud rather than silent: a skipped gate reports
    # `regressions: []`, and that is indistinguishable from clean.
    gate = Gate(enabled=not args.skip_maven, timeout_s=args.maven_timeout)
    # The agent arms need a runtime too - they run inside a per-trial container
    # (`run_agent_arm`) - and have no waiver; the probe is the same one, once.
    agent_arms_selected = any(a in AGENT_ARMS for a in arms)
    needs_runtime = gate.enabled or arm_x_needs_sandbox or agent_arms_selected
    runtime = find_container_runtime(args.container_runtime) if needs_runtime else None
    if _refused(
        "runtime",
        container_runtime_refusal(
            runtime,
            gate_enabled=gate.enabled,
            arm_x_needs_sandbox=arm_x_needs_sandbox,
            agent_arms=agent_arms_selected,
        ),
    ):
        return 2
    if runtime:
        preflight_checks["runtime"] = f"ok ({runtime})"
    elif not needs_runtime:
        preflight_checks["runtime"] = "skipped (gate off, no arm-X sandbox, no agent arm)"
    # The image or container the sandbox names must exist before it is needed. Read-only:
    # a missing image names its pull command and never pulls.
    if arm_x_needs_sandbox:
        if _refused(
            "image",
            sandbox_image_refusal(
                runtime, os.environ, no_sandbox=args.no_sandbox, toolchain=corpus.toolchain
            ),
        ):
            return 2
        if preflight_checks.get("sandbox-config") == "would-refuse":
            # Only reachable on a dry run: nothing is configured, so nothing was probed.
            preflight_checks["image"] = "skipped (no sandbox configured)"
    else:
        preflight_checks["image"] = "skipped (no arm-X sandbox)"
    # One consolidated line saying what was verified, echoed for the operator and
    # recorded in run-meta so a later re-render shows it.
    print(preflight_echo(preflight_checks), file=sys.stderr)
    # What the box's own install would carry into every agent trial: printed once and
    # recorded below beside the confound, so a journal can say a trial ran beside it.
    install_note = operator_install_note(os.environ, Path.home())
    if install_note:
        print(f"> warning: {install_note}", file=sys.stderr)

    # A Node corpus's gate knows its toolchain and pins whatever the gate's
    # state - `run_multirepo_trial` dispatches on `gate.toolchain` once it is enabled.
    if corpus.toolchain == "node":
        gate.toolchain = corpus.toolchain
        gate.pins = {m.name: m for m in corpus.members}
    if gate.enabled and runtime:
        gate.runtime = runtime
        gate.m2 = root.parent / ".m2"
        if gate.toolchain == "node":
            # No upfront baseline for a Node corpus: `_apply_node_gate` asks
            # for each touched repository's baseline at gate time and caches it under
            # `runs/_baselines`; the shared install cache is the Node counterpart of `.m2`. Said on a
            # dry run too, so the rehearsal shows which gate the run would have.
            gate.npm = root.parent / ".npm"
            gate.npm.mkdir(parents=True, exist_ok=True)
            print(
                f"gate: {gate.runtime} node — baselines per touched repository at gate time "
                "(runs/_baselines/node-baseline-*.json)",
                file=sys.stderr,
            )
        elif not args.dry_run:
            # Cached on (sha, modules, overlay id): minutes to compute, and it only changes when
            # the pin or the build overlay does. Computed here so the cost is paid once per run,
            # not per trial; the overlay so the reference tree matches the trials'.
            print(
                f"gate: {gate.runtime}; computing the baseline for "
                f"{', '.join(task.modules) or '(no modules)'}",
                file=sys.stderr,
            )
            gate.baseline = baseline_outcomes(
                root,
                corpus.pinned_sha,
                task.modules,
                gate.m2,
                RUNS_DIR / "_baselines",
                gate.runtime,
                gate.timeout_s,
                overlay=JAVA21_OVERLAY,
            )
            # The record a computed baseline leaves beside it.
            gate.baseline_modules = baseline_modules(
                RUNS_DIR / "_baselines", corpus.pinned_sha, task.modules, overlay=JAVA21_OVERLAY
            )
            failing = sum(1 for o in gate.baseline.values() if o == "fail")
            print(
                f"gate: baseline has {len(gate.baseline)} tests, {failing} already failing "
                "on untouched code",
                file=sys.stderr,
            )
    # One run-meta write per run, from `main`, and only one. Below the baseline
    # block so the gate's counts can ride the same write; still before the first trial,
    # so still pre-spend. The provider record rides it too: once per run, provenance about the
    # box. A gate that computed no baseline - `--skip-maven`, a dry run - records no count
    # rather than a zero, and a run with neither the mono-layout confound nor an operator
    # install worth naming records no `deviations` key rather than an empty list.
    # The dependency snapshot the arms will be seeded from, described once before any trial copies
    # it: the record rides the run-meta write below, its digest every journal
    # row (`record_cache_baseline`), and its Maven clause the contained-arms deviation - a reading,
    # not a rule. An absent named directory is the same refusal `seed_trial_cache` would raise per
    # trial, made before the first trial is paid for.
    try:
        cache_record = describe_baseline(baseline_dir(os.environ))
    except ValueError as exc:
        print(f"cache baseline: REFUSED - {exc}", file=sys.stderr)
        return 2
    # The line and the clause read the toolchain's cache - npm for a Node corpus.
    print(cache_baseline_line(cache_record, toolchain=corpus.toolchain), file=sys.stderr)
    recorded_deviations = [
        d
        for d in (
            confound,
            install_note,
            LOREKEEPER_FIRST_DEVIATION,
            BLAST_RADIUS_DEVIATION,
            PATHWAY_DEVIATION,
            SEARCH_SCOPE_DEVIATION,
            MONO_LISTING_DEVIATION,
            ARM_COST_BRIEF_DEVIATION,
            contained_arms_deviation(cache_record, toolchain=gate.toolchain),
            CONTAINED_ROLES_DEVIATION if arm_x_contained else "",
            # A Node corpus's run is its own figure generation and says so.
            NODE_GATE_DEVIATION if corpus.toolchain == "node" else "",
        )
        if d
    ]
    write_run_meta(
        run_dir,
        {
            "preflight": preflight_checks,
            # Which snapshot seeded the arms, or `unset`.
            ARM_CACHE_BASELINE_KEY: (
                cache_record.as_dict() if cache_record is not None else ARM_CACHE_BASELINE_UNSET
            ),
            "lorekeeper_health": health.as_dict(),
            "mcp_surface": mcp_surface(
                arms,
                sorted(others),
                excluded_servers,
                other_by_arm={arm: sorted(servers_of_arm(others, arm)) for arm in arms},
            ),
            "mcp_server_types": mcp_server_types(others),
            # Where the kept worktrees come from and whether they were kept, so a
            # kept tree - or a `restore_worktree` of a removed one - is self-describing.
            "corpus_root": str(root),
            "pinned_sha": corpus.pinned_sha,
            # Which corpus and which toolchain the figures belong to; a meta
            # without `toolchain` reads as `maven`.
            "corpus": corpus.name,
            "toolchain": corpus.toolchain,
            "worktrees_kept": not args.remove_worktrees,
            "provider": provider_provenance(os.environ, model),
            **(
                {
                    "gate_baseline_tests": len(gate.baseline),
                    "gate_baseline_failures": sum(1 for o in gate.baseline.values() if o == "fail"),
                }
                if gate.baseline
                else {}
            ),
            **({"deviations": recorded_deviations} if recorded_deviations else {}),
            # Which document names arm X's diffs were captured without - recorded only
            # when arm X runs, so an agent-arm run does not claim semantics it never applied.
            **({"invariant_exclusions": list(PIPELINE_DOCUMENT_NAMES)} if wants_arm_x else {}),
            # Arm X ran contained - every role in its own container, no harness
            # run container - so a reader of the run-meta knows which generation the figures belong to.
            **({"contained_roles": True} if arm_x_contained else {}),
        },
    )

    stack = contextlib.ExitStack()
    estate: Estate | None = None
    with stack:
        if layout == "multirepo":
            from autonomous_agent.harness import multirepo as multirepo_mod

            if corpus.kind == "polyrepo":
                # One bare mirror per member, on its own branch name at its sha.
                bare, services = multirepo_mod.build_polyrepo_layout(
                    root, corpus.members, multirepo_mod.estate_dir(root, corpus.name)
                )
            else:
                bare, services = multirepo_mod.build_layout(
                    root,
                    corpus.pinned_sha,
                    multirepo_mod.estate_dir(root, corpus.name),
                    prefix=corpus.service_glob.rstrip("*"),
                    branch=corpus.branch,
                )
            # The estate is exactly the services - a stray is named, never served.
            stray = multirepo_mod.stray_refusal(bare, services)
            if stray:
                print(stray, file=sys.stderr)
                return 2
            daemon = stack.enter_context(multirepo_mod.RepoDaemon(bare))
            estate = Estate(bare=bare, services=services, daemon=daemon)

            # The experiment rests on one search from the trial cwd being unable to
            # reach the estate. Prove it before spending, and keep the proof.
            probe = run_dir / "_isolation-probe"
            pcwd, _ = multirepo_mod.prepare_workspace(daemon, task.start_repo, probe)
            report = multirepo_mod.isolation_report(
                pcwd, bare, services, needle=corpus.needle, polyrepo=corpus.kind == "polyrepo"
            )
            (run_dir / "isolation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            shutil.rmtree(probe, ignore_errors=True)
            if not (report["reaches_only_starting_repo"] and report["all_services_served"]):
                print(f"layout isolation check failed: {report}", file=sys.stderr)
                return 2
            print(
                f"layout: {len(services)} repos served on port {daemon.port}; a search from "
                f"{task.start_repo} reaches only {report['services_reached']}",
                file=sys.stderr,
            )

        for arm in arms:
            # Per arm, not per run: an explicit --agent-timeout is a deliberate common
            # bound and applies to both, but the default follows the arm's own budget.
            timeout_s = (
                args.agent_timeout if args.agent_timeout is not None else default_timeout_s(arm)
            )
            print(f"arm {arm}: {timeout_s} s per trial", file=sys.stderr)
            for i in range(1, args.trials + 1):
                if (arm, i) in already:
                    print(
                        f"[{task.id}] arm {arm} trial {i} - already recorded, skipping",
                        file=sys.stderr,
                    )
                    continue
                # **The cost ceiling, and its position in this loop is load-bearing three ways.**
                # *After* the resume skip, so a trial already in the journal is not charged twice
                # against the ceiling; *before* the announcement, so a trial the ceiling prevents is
                # never announced as starting; and it `break`s the **inner** loop only - `arms` is an
                # ordering of the outer loop and the arms do not interleave, so breaking the outer one
                # would cancel the *other* arm's remaining trials for arm X's overspend.
                #
                # `break` rather than `continue`: cumulative spend only grows, so every later trial
                # trips the same check, and N identical prevented rows would inflate
                # `trials_attempted` while saying nothing the first one did not.
                stop = cost_ceiling_stop(ceiling, trials, arm)
                if stop:
                    print(f"[{task.id}] arm {arm} trial {i} - {stop}", file=sys.stderr)
                    prevented = Trial(
                        task_id=task.id,
                        arm=arm,
                        trial=i,
                        status=BUDGET_STOPPED_STATUS,
                        # The arithmetic, in the row itself: `trials.jsonl` outlives this process and
                        # a reader of it has to be able to see why the generation is short.
                        reason=stop,
                        layout=layout,
                    )
                    trials.append(prevented)
                    append_journal(run_dir, prevented)
                    write_results(run_dir, task, trials, ceiling)
                    break
                print(f"[{task.id}] arm {arm} trial {i}/{args.trials}", file=sys.stderr)
                if args.dry_run:
                    # Exercises the real tree, diff and scoring path for whichever
                    # layout is selected, with no model call. An untouched tree produces
                    # an empty diff, so every invariant must come back False - that is
                    # the assertion worth having: it proves the scorers run, and that
                    # they do not pass on an absence of work.
                    t = Trial(
                        task_id=task.id,
                        arm=arm,
                        trial=i,
                        status="blocked",
                        reason="dry run: no model invoked",
                        layout=layout,
                    )
                    t.score.gate_summary = "dry run: no arm ran, so there is nothing to validate"
                    if estate is not None:
                        from autonomous_agent.harness import multirepo as multirepo_mod

                        droot = run_dir / f"wt-{arm}-{i}"
                        cwd, scratch = multirepo_mod.prepare_workspace(
                            estate.daemon, task.start_repo, droot
                        )
                        try:
                            diff, touched = multirepo_mod.collect(cwd, scratch, estate.services)
                            t.score = score_diff(
                                diff,
                                touched,
                                task.expect_touched,
                                task.invariant,
                                root,
                                corpus.pinned_sha,
                            )
                        finally:
                            shutil.rmtree(droot, ignore_errors=True)
                        t.score.gate_summary = "dry run: no arm ran, nothing to validate"
                    else:
                        wt = run_dir / f"wt-{arm}-{i}"
                        make_worktree(root, wt, corpus.pinned_sha, overlay=JAVA21_OVERLAY)
                        try:
                            t.score = score_diff(
                                capture_diff(wt, corpus.pinned_sha),
                                touched_services(wt, baseline=corpus.pinned_sha),
                                task.expect_touched,
                                task.invariant,
                                root,
                                corpus.pinned_sha,
                            )
                        finally:
                            remove_worktree(root, wt)
                        t.score.gate_summary = "dry run: no arm ran, nothing to validate"
                else:
                    t = run_trial(
                        task,
                        arm,
                        i,
                        run_dir,
                        corpus,
                        root,
                        gate,
                        model,
                        timeout_s,
                        artifacts_dir=artifacts_dir,
                        estate=estate,
                        require_sandbox=not args.no_sandbox,
                        keep_worktree=not args.remove_worktrees,
                        runtime=runtime,
                        **explicit_cap_keyword(args.agent_timeout),
                    )
                trials.append(t)
                # Persist before anything else can fail.
                append_journal(run_dir, t)
                write_results(run_dir, task, trials, ceiling)
                # ...and only then account for it out loud. After the journal, deliberately:
                # the trial is already paid for, so nothing about reporting it may be able to
                # lose it. `token_log_line` does not raise, and this is belt-and-braces on top
                # of that promise: an exception escaping here would abort the loop and lose
                # every *remaining* trial of a paid run, which is far worse than a missing log
                # line.
                try:
                    print(token_log_line(task.id, arm, i, t.metrics), file=sys.stderr)
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"[{task.id}] arm {arm} trial {i}: accounting failed ({exc!r})",
                        file=sys.stderr,
                    )
                # Beside the accounting line, and in its own guard rather than inside the one
                # above: a fault in either report must not cost the other, and neither may cost
                # the remaining trials. `counter_audit_warning` returns "" when there is nothing
                # to say - every arm-B trial, every dry run - and never changes `t.status`.
                try:
                    audit_warning = counter_audit_warning(task.id, arm, i, t.counter_audit)
                    if audit_warning:
                        print(audit_warning, file=sys.stderr)
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"[{task.id}] arm {arm} trial {i}: counter audit failed ({exc!r})",
                        file=sys.stderr,
                    )
                # And the token accounting, in a third guard for the same reason there is a
                # second: a paid trial must be journalled and scored even if every report about
                # it fails. `usage_audit_warning` returns "" when there is nothing to say - every
                # arm-B trial, every dry run, every trial whose two records agree.
                try:
                    usage_warning = usage_audit_warning(task.id, arm, i, t.usage_audit)
                    if usage_warning:
                        print(usage_warning, file=sys.stderr)
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"[{task.id}] arm {arm} trial {i}: usage audit failed ({exc!r})",
                        file=sys.stderr,
                    )

    summary = summarise(trials, ceiling=ceiling)
    print(json.dumps(summary, indent=2))
    # Repeated on stderr, where the operator is looking, because a `plan_only` block means the
    # comparison this run was started to make does not exist - and stdout is the machine channel.
    for arm, block in summary.items():
        block_plan_only = block.get("plan_only") if isinstance(block, dict) else None
        if block_plan_only:
            print(
                f"> WARNING: arm {arm}: {block_plan_only['n']} trial(s) wrote no code. "
                f"{block_plan_only['not_comparable']}",
                file=sys.stderr,
            )
        # And on the same channel for the same stated reason: an early stop invalidates the paired
        # design as thoroughly as a plan-only arm X does, and `trials: 2` of an asked-for 5 reads on
        # stdout exactly like a run configured for 2. The exit code stays 0 - the guard did what it
        # was asked to do.
        block_ceiling = block.get("cost_ceiling") if isinstance(block, dict) else None
        if block_ceiling:
            print(
                f"> WARNING: arm {arm}: the cost ceiling stopped this generation at trial "
                f"{block_ceiling['at_trial']} ({block_ceiling['trials_prevented']} prevented). "
                f"{block_ceiling['not_a_short_run']}",
                file=sys.stderr,
            )
        # And on the same channel for the same stated reason, from the other clock: trials the
        # *pipeline's* own execution budget stopped are trials the paired comparison does not have, and
        # `trials: 2` of an asked-for 5 reads on stdout exactly like a run configured for 2. The line is
        # built by `graph_not_completed_warning`, which returns "" for every arm that has no such block.
        block_graph = block.get("graph_not_completed") if isinstance(block, dict) else None
        graph_warning = graph_not_completed_warning(arm, block_graph or {})
        if graph_warning:
            print(graph_warning, file=sys.stderr)
    # Outside the per-arm loop, because the arm-X ceiling is one bound over the whole run directory
    # rather than a per-arm block, and because it is the *absence* of a stop that is being reported: a
    # ceiling nothing could be priced against never fired, so there is no block in the summary to hang
    # this off. See `cost_ceiling_inert_warning`, which returns "" unless that is what happened.
    inert_warning = cost_ceiling_inert_warning(ceiling, trials)
    if inert_warning:
        print(inert_warning, file=sys.stderr)
    print(f"artifacts: {run_dir}", file=sys.stderr)
    # Only if something actually created it: printing a path that does not exist reads as a
    # missing export rather than as an arm X that never ran.
    if wants_arm_x and artifacts_dir.exists():
        print(f"arm X per-execution artifacts: {artifacts_dir}", file=sys.stderr)
    if not health.ok:
        print(f"at run start: {health.line()}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
