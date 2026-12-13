"""The arm run engine: one execution of any combination of arm A, arm B and arm X, on one task or several.

    python -m autonomous_agent.harness.arm_run --tasks <id>                # arm B only
    python -m autonomous_agent.harness.arm_run --tasks <id> --arm X        # the pipeline only
    python -m autonomous_agent.harness.arm_run --tasks <id> --arm A+B      # what Lorekeeper costs
    python -m autonomous_agent.harness.arm_run --tasks <id> --arm B+X      # what orchestration costs
    python -m autonomous_agent.harness.arm_run --tasks <id> --arm A+B+X    # all three, and the full cost
    python -m autonomous_agent.harness.arm_run --tasks <id>,<id>           # several tasks, one after another
    python -m autonomous_agent.harness.arm_run --tasks '*'                 # every registered task
    python -m autonomous_agent.harness.arm_run --tasks <id> --dry-run      # no model call, no spend

The tasks are the ones a caller registered (`task.register_tasks`); a package that registers tasks
may ship its own entry module, which calls `console_main`, and its own defaults of the `[harness]`
keys read here (`entry_command` names that entry in the report's reproduce section).

**One task or several.** `--tasks` names the task ids to run - one, several separated
by commas (spaces allowed), or `'*'` for every registered task - and defaults to `DEFAULT_TASK`, the project file's
`[harness] task`; without one a run that names no task is refused. Several tasks run
**one after another in registry order** (the order they were registered in, cheapest
first, whatever order they were typed in), and each task is a complete benchmark run of its own -
its own preflight, run directory, journal, `orchestration.json` and report, with the selected arms
running concurrently inside the task exactly as for one. Nothing runs across tasks at once: spend
and the sandbox are per task. With two or more tasks each report lands beside `--report` as
`<stem>-<task id><suffix>`, an explicit `--run-id`/`--artifacts-dir` gets `-<task id>` appended,
and the exit code is the **first non-zero** code in run order - so a dry run stays 4, a failed
trial 1, a refused preflight 2 - and a task refused at preflight does not stop the tasks after
it. A run stopped by SIGTERM or SIGINT exits 6 at once, for every task
(`close_stopped_run`). `--task` is the same flag.

**Arm naming** matches the sibling Lorekeeper harness: the ungrounded
single agent is **arm A**, the grounded single agent is **arm B**, and
the pipeline is **arm X** - a letter the sibling will never use. Journals and `run-meta.json`
that carry no `arm_naming` key are
translated on load; on-disk artifact names (`wt-*`, `diff-*`, `stream-*`) keep the letters they
were written with, which is what `Trial.disk_arm` is for. The report is
`REPORT_NAME`; a recorded run directory that holds `LEGACY_REPORT_NAME` instead is
read by whichever it holds. The grounding ratio is `B ÷ A`; the orchestration ratio is `X ÷ B`.

**The three arms, and what each pair isolates:**

* **arm A** - one agent, **no Lorekeeper MCP server**. The same
  letter as the *sibling* harness's arm A (`SIBLING_MODULE`), which is that
  harness's no-Lorekeeper arm too.
* **arm B** - the same agent, with the Lorekeeper server arm X's roles talk to.
* **arm X** - this product's four-role pipeline, same server.

So `B ÷ A` is what the **grounding** costs and `X ÷ B` is what the **orchestration** costs, each on
one variable. `X ÷ A` is deliberately never printed: it differs in both, and one multiple over two
changes attributes neither.

**Arm A is the sibling's arm A plus two refusal flags**: `--disable-slash-commands` and
`--disallowedTools Skill Task`, so an operator's injected hook cannot steer a trial.
Settings and
environment stay inherited. `B ÷ A` remains a one-variable comparison (arm B is arm A plus
`--mcp-config`); arm-A figures are **not poolable with the sibling's `AB_REPORT.md`** —
different corpora, tasks and boxes. See `abx_harness.agent_arm_argv`.

`--arm` takes `A`, `B`, `X` or any combination joined with `+`, in any order, case-insensitive.
**It defaults to `B`**: arm X costs roughly an order of magnitude more per execution, so spending it
is opted into rather than inherited from a default. Arm A costs about what arm B costs.

**Two or more arms run concurrently by default** - one worker per arm, through
`abx_orchestrator.ArmOrchestrator`, with arm X on the calling thread so Ctrl-C reaches the
pipeline. `--sequential` runs them in the cheapest-first order (A, B, X). A
concurrent run is a *disclosed deviation*: its wall clocks were measured under shared load - one
box, one Bedrock quota, one Lorekeeper store - and the report's `arm scheduling` row says which
scheduling ran (`not recorded` for a run without `orchestration.json`). A harness
error inside one arm is that arm's outcome and the other arms finish; the exit code is still 3.

Writes the report `REPORT_NAME` into the run directory and under the project file's
`[harness] report_dir`.

**This is not a measurement, and the difference matters enough to be in the module docstring.**
`abx_harness.py` exists to compare two arms over five trials; this exists to prove the instrument runs
end to end - both arms start, every node of the pipeline's graph executes, the gate runs, the
handoff artifacts are captured, and the accounting produces a labelled figure. At n=1 it can
establish none of the things a comparison establishes, and the report it writes says so in its own
words rather than leaving a reader to infer it.

Three consequences, each a deliberate departure from `abx_harness.main`:

* **It exits non-zero when a trial does not complete.** `abx_harness.main` returns 0 unconditionally
  once setup passes, because there a failed trial is *data about the arm* and aborting would
  discard trials already paid for. The benchmark inverts that: the exit code is the result.
* **`--run-id` is the resume key.** `--trials N` (default 1) runs N executions per arm; a
  recorded `(arm, trial)` is skipped and said so,
  a ceiling-prevented one is not - and `--arm-x-budget-usd` / `--arm-x-trial-budget-usd` bound arm
  X between trials; a rerun under the same `--run-id` with nothing left to run exits 1 (an arm asked
  for produced no trial), never a silent success.
* **It presents no rate, mean, ratio-as-finding or CV.** One sample cannot carry them, and
  `summarise`'s `"1/1"` strings are ratios over one trial. They are recorded in the journal for
  machine consumption and deliberately not promoted into the report as statistics.

It **reuses** `abx_harness.py` rather than reimplementing it. Every setup step below is a call into
the same functions `abx_harness.main` calls - `get_corpus`, `Gate`, `baseline_outcomes`,
`build_layout`, `RepoDaemon`, `run_trial`, `resolve_model` - so there is exactly one
implementation of each and no question about which is authoritative.
"""

from __future__ import annotations

import argparse
import contextlib
import contextvars
import dataclasses
import json
import os
import re
import shutil
import statistics
import sys
import textwrap
import threading
import time
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

from autonomous_agent import project_config
from autonomous_agent.harness import harness_config

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from autonomous_agent import observability
from autonomous_agent.arm_provider import cli_line, cli_record, cli_refusal
from autonomous_agent.config import (
    AGENT_BACKEND_ENV,
    AGENT_BACKENDS,
    BACKEND_AGENTCORE,
    BACKEND_DOCKER,
    ROLE_TIERS,
    RoleModel,
    Settings,
    resolve_models,
    role_family,
)
from autonomous_agent.corpus_registry import parents as parent_poms
from autonomous_agent.harness import (
    activity_log,
    arm_credentials,
    disk_space,
    node_gate,
    outside_gate,
    run_record,
    run_stopped,
    trace_harvest,
    trial_outcome,
)
from autonomous_agent.harness import multirepo as multirepo_mod
from autonomous_agent.harness.abx_flow import write_flow
from autonomous_agent.harness.abx_harness import (
    AGENT_ARMS,
    ARM_COST_BRIEF_DEVIATION,
    ARM_NAMING,
    BLAST_RADIUS_DEVIATION,
    BUDGET_STOPPED_STATUS,
    CONTAINED_ARMS_DEVIATION,  # noqa: F401 - re-exported: a test reads it from here
    DEFAULT_MODEL_ID,
    DEFERRED_GATES_DEVIATION,
    GATE_LOCK,
    GRAPH_NOT_COMPLETED_STATUS,
    HALTED_STATUS,
    KNOWN_ARMS,
    LEGACY_ARM_MAP,
    LOREKEEPER_FIRST_DEVIATION,
    MONO_LISTING_DEVIATION,
    NO_LOREKEEPER_ARM,
    NODE_GATE_DEVIATION,
    PATHWAY_DEVIATION,
    PIPELINE_ARM,
    PRICING_BASIS_ESTIMATE,
    PRICING_BASIS_GRAPH,
    PRICING_BASIS_HARVEST,
    PROJECT_ROOT,
    RUNS_DIR,
    SEARCH_SCOPE_DEVIATION,
    SINGLE_AGENT_ARM,
    TEST_REPAIR_DEVIATION,
    CostCeiling,
    Estate,
    Gate,
    LorekeeperHealth,
    LorekeeperStoreUnconfigured,
    Storage,
    Trial,
    # Private to `abx_harness`, and imported here: it
    # is the single implementation of "what does this trial's recorded usage price at" - per-model
    # when `usage.models` is populated, the Opus-5 aggregate otherwise, and `None` rather than `0.0`
    # when neither works.
    _trial_cost_usd,
    already_recorded,
    arm_x_sandbox_image,
    cache_baseline_line,
    choose_storage,
    contained_arms_deviation,
    contained_roles_requested,
    cost_ceiling_refusal,
    cost_ceiling_stop,
    counter_audit_warning,
    declared_execution_budget_s,
    default_layout,
    default_sandbox_image,
    default_timeout_s,
    delivery_completion,
    drift_line,
    drifted_members,
    early_baselines_refusal,
    excluded_lorekeeper_like,
    explicit_cap_forward,
    explicit_cap_keyword,
    export_role_models,
    hosted_store_check,
    load_journal,
    lorekeeper_health_check,
    lorekeeper_store_env,
    lorekeeper_store_refusal,
    mcp_config_refusal,
    mcp_preflight_refusal,
    mcp_server_types,
    mcp_surface,
    member_toolchains,
    mixed_estate_line,
    other_mcp_refusal,
    other_mcp_servers,
    other_servers_line,
    planned_worktrees,
    polyrepo_layout_refusal,
    pricing_usage,
    provider_region,
    provider_region_refusal,
    read_run_meta,
    record_bedrock_cost,
    registered_document,
    registered_layout_refusal,
    registration_record,
    resolve_model,
    run_toolchain,
    run_trial,
    sandbox_default_note,
    sandbox_preflight_refusal,
    servers_of_arm,
    summarise,
    toolchain_counts,
    trial_budget_inert_warning,
    trial_phases,
    ungateable_refusal,
    usage_audit_warning,
    write_results,
    write_run_meta,
)
from autonomous_agent.harness.abx_orchestrator import (
    RECORD_NAME,
    SCHEDULING_SEQUENTIAL,
    ArmOrchestrator,
    ArmOutcome,
    DeferredGates,
    Journal,
    read_record,
    scheduling_cell,
    scheduling_deviation,
    scheduling_for,
)
from autonomous_agent.harness.abx_sections import artifacts_section
from autonomous_agent.harness.accounting import (
    BEDROCK_PRICED_REGION,
    STATIC_TABLE_SOURCE,
    canonical_model_name,
    first_party_cost_usd,
    install_rate_cards,
    modelled_cost_usd,
    parse_stream,
    per_model_cost_usd,
    rate_card_for,
    rate_source_for,
    token_log_line,
)
from autonomous_agent.harness.arm_cache import (
    ARM_CACHE_BASELINE_KEY,
    ARM_CACHE_BASELINE_UNSET,
    BaselineRecord,
    baseline_dir,
    describe_baseline,
)
from autonomous_agent.harness.arm_canary import (
    CANARY_MODEL_ID,
    CANARY_REGION,
    MARKER_PREFIX,
    STDERR_TAIL_CHARS,
    CanaryVerdict,
    Runner,
    canary_mounts,
    host_probes,
    run_canary,
    write_marker,
)
from autonomous_agent.harness.arm_canary import run_process as canary_runner
from autonomous_agent.harness.arm_canary import run_process as imds_runner
from autonomous_agent.harness.arm_container import (
    CONTEXT_BOUND_ENV,
    CONTEXT_BOUND_FLAG,
    CONTEXT_BOUND_FLAGGED_ENV,
    READ_BOUNDARY_CLI,
    READ_BOUNDARY_CONTAINER,
    arm_image,
    cli_flags_line,
    cli_flags_record,
    cli_flags_refusal,
    container_env,
    container_run_argv,
    context_bound_refusal,
    context_bound_setting,
    context_bound_source,
    flags_in_help,
    launch_cli_flags,
    read_boundary_setting,
)
from autonomous_agent.harness.arm_credentials import (
    CredentialSource,
    CredentialsUnavailable,
    HorizonVerdict,
    SessionFactory,
)
from autonomous_agent.harness.arm_store_probe import (
    PROBE_MOUNTS,
    StoreProbeVerdict,
    identity_source,
    run_store_probe,
)
from autonomous_agent.harness.arm_store_probe import run_process as store_probe_runner
from autonomous_agent.harness.gate_scratch import GateScratch, choose_gate_scratch
from autonomous_agent.harness.gate_slots import (
    GATE_WIDTH_DEFAULT_SOURCE,
    gate_limits_line,
    gate_limits_record,
    gate_wait_line,
    gate_wait_record,
    gate_wait_text,
    resolve_gate_width,
)
from autonomous_agent.harness.rescore_isolation import RESCORE_NAME, write_rescore
from autonomous_agent.model_probe import (
    probe_requests_with_factory,
    probe_with_factory,
    requests_refusal,
)
from autonomous_agent.model_probe import refusal as model_probe_refusal
from autonomous_agent.retry_budget import RETRY_BACKOFF_RECORD

#: The pause between the store probe's two attempts: `time.sleep` in
#: production, looked up at call time so a test that drives a failing probe never waits.
store_probe_sleep: Callable[[float], object] = time.sleep
from autonomous_agent.harness import adhoc_arm
from autonomous_agent.harness.bedrock_pricing import (
    PRICE_LIST_ENDPOINT_REGION,
    SERVICE_NAMES,
    load_rate_card,
)
from autonomous_agent.harness.corpus import (
    CORPUS_DIR_ENV,
    Corpus,
    corpus_present,
    corpus_root,
    ensure_corpus,
    get_corpus,
    pin_document_name,
)
from autonomous_agent.harness.corpus_overlay import JAVA21_OVERLAY
from autonomous_agent.harness.durations import wall_clock_text
from autonomous_agent.harness.maven import (
    LOCAL_RUNTIME,
    NO_SPACE,
    baseline_modules,
    baseline_outcomes,
    find_container_runtime,
    missing_module_record_line,
    out_of_space,
    sweep_m2_residue,
)
from autonomous_agent.harness.run_closing import closing_lines
from autonomous_agent.harness.run_stop import RUN_STOP, api_error_stop_reason
from autonomous_agent.harness.scoring import OVERREACH_NOTES, missing_scorer
from autonomous_agent.harness.task import (
    RETIRED_TASKS,
    TASKS,
    Task,
    default_task_id,
    foreign_corpus_refusal,
    get_task,
)
from autonomous_agent.harness.tool_usage import ToolUsage, not_granted_summary

#: The task this script defaults to: `train-ticket-2-card-shortfall`, the
#: two-directory task of the train-ticket set by size (paying the shortfall by card: the wallet and
#: the card stub), the cheapest registered task, so the default run proves the instrument end to end
#: for a fraction of what the larger tasks cost. `--layout multirepo` refuses a task without a
#: `start_repo`. `--tasks` selects
#: others - a list, or `*` for all - see `parse_tasks`.
DEFAULT_TASK: str = default_task_id()

#: The report's file name. A recorded run directory may hold `LEGACY_REPORT_NAME` instead and is
#: read by it.
REPORT_NAME: str = harness_config.default("report_name")
LEGACY_REPORT_NAME = "ABX_SMOKETEST_REPORT.md"
#: Run directories are `benchmark-<task id>-<ddmmyyyy>T<hhmm>`; a recorded
#: `smoketest-<task id>-<stamp>` directory under the runs directory keeps its name.
RUN_ID_PREFIX: str = harness_config.default("run_id_prefix")
#: The word a run's verdict line opens with (`run_stopped.verdict_text` writes the line,
#: `run_stopped.read_verdict` reads one recorded with this word or the earlier one).
VERDICT_WORD: str = run_stopped.VERDICT_WORD

#: The command that starts a run, as the report's reproduce section spells it.
ENTRY_COMMAND: str = harness_config.default("entry_command")
#: Where the tasks are filed, as the report names it.
TASK_REGISTRY: str = harness_config.default("task_registry")
#: The directory of the suite that registers the tasks, relative to the checkout; `""` without one.
SUITE_DIR: str = harness_config.default("suite_dir")
#: The directory of the sibling harness, as the report names it; `""` leaves it unnamed.
SIBLING_DIR: str = harness_config.default("sibling_dir")


def _under(directory: str, name: str) -> str:
    """`name` under `directory` as report text spells it; the bare name without a directory."""
    return f"{directory}/{name}" if directory else name


#: The sibling harness's report and module.
SIBLING_REPORT = _under(SIBLING_DIR, "AB_REPORT.md")
SIBLING_MODULE = _under(SIBLING_DIR, "ab.py")
#: The module and the reports that carried the multi-trial statistics before this report did.
RETIRED_STATISTICS_FILE = _under(SUITE_DIR, "abx.py")
RETIRED_STATISTICS_MODULE = _under(SUITE_DIR, "abx").replace("/", ".")
RETIRED_REPORT = _under(SUITE_DIR, "ABX_REPORT.md")
RETIRED_REPORT_ARCHIVE = _under(SUITE_DIR, "ABX_REPORT_GEN1-4_ARCHIVE.md")
#: The suite's tests the report cites.
PRICING_TEST = _under(SUITE_DIR, "tests/test_bedrock_pricing.py")
CACHE_REPORTING_TEST = _under(SUITE_DIR, "tests/test_cache_reporting.py")

#: Same-arm, same-configuration spread with nothing varying but the model's own sampling -
#: **keyed by task and then by arm**: a report may only screen a difference against the
#: spread measured for **the same task, the same arm and the same generation**, and where no such
#: row exists it says so rather than borrow one. `NOISE_FLOOR_GENERATION` labels every figure
#: here: a variance figure is never quoted without the generation it came from.
NOISE_FLOOR: dict[str, dict[str, dict[str, str]]] = {
    # `ABX_REPORT.md`, "Trial-to-trial variation". Keyed by the arms'
    # ids ("b" = the grounded agent, "x" = the pipeline) so the render-time lookup finds them.
    "per-category-allocation-v1": {
        "b": {
            "cost": "1.78x / CV 22.3%",
            "tokens": "2.05x / CV 27.2%",
            "wall": "1.56x / CV 19.1%",
            "n": "5",
        },
        "x": {
            "cost": "1.33x / CV 14.2%",
            "tokens": "1.53x / CV 21.1%",
            "wall": "1.28x / CV 12.2%",
            "n": "3",
        },
    },
    "local-validation-v1": {
        "b": {
            "cost": "2.36x / CV 40.0%",
            "tokens": "2.60x / CV 52.0%",
            "wall": "2.77x / CV 47.1%",
            "n": "5",
        },
        "x": {
            "cost": "1.31x / CV 12.9%",
            "tokens": "1.49x / CV 17.4%",
            "wall": "1.31x / CV 11.9%",
            "n": "4",
        },
    },
}

#: The generation every `NOISE_FLOOR` figure was measured in. Named beside the numbers wherever they
#: are printed, because a spread from a different architecture is not this build's noise floor.
NOISE_FLOOR_GENERATION = "generation 4 (2026-08-17/18, the single-pass build)"

#: Why arm X's `n` above is smaller than arm B's, in `ABX_REPORT.md`'s own words. Carried because
#: dropping it would present an availability sample as a designed one.
NOISE_FLOOR_ARM_X_CAVEAT = (
    "arm X's `n` is **an availability sample, not a design**: its spread is computed over the "
    "trials that completed, and its failures (defects 15 and 16) recorded **no tokens at all**, so "
    "they cannot be in any spread. The direction of that bias is unknown - both failed multirepo "
    "trials died early, which if anything means the surviving three are the *long* ones."
)

#: A superseded figure, kept so a reader who finds it in an older report can identify it.
#: **Not for screening anything.** Its label names both generations the source gives for it;
#: it is **the grounded agent's alone (arm B), on `local-validation-v1`, at n=5**.
SUPERSEDED_NOISE_FLOOR = {
    "cost": "1.83x / CV 27.6%",
    "tokens": "2.65x / CV 41.2%",
    "wall": "2.14x / CV 33.2%",
    "provenance": (
        "arm B (the grounded agent; recorded pre-rename as arm A) only, `local-validation-v1` "
        "(mono control), n=5, from an earlier generation "
        "(`ABX_REPORT.md` says generation 1 in one place and generation 3 in another) - "
        "superseded 2026-08-18"
    ),
}

#: What a run records for its own re-render, beside the journal. **The journal is not enough**:
#: `render_report` needs the wall-clock start, the container runtime that was found, the maven
#: baseline, the per-arm caps, the deviation list and the resolved model, and none of those is a
#: property of a trial. Written before the first trial starts, so a run that crashes can still be
#: re-rendered from what it had already decided.
RUN_META_NAME = run_record.RUN_RECORD_NAME

# Exit codes. Distinct so a caller - a CI job, or a human reading `$?` - can tell a benchmark run
# that failed from one that could not start.
EXIT_OK = 0
EXIT_TRIAL_FAILED = 1
EXIT_PREFLIGHT = 2

#: What `run-meta.json`'s `agent_timeout_source` says set the agent arms' cap.
DEFAULT_AGENT_TIMEOUT_SOURCE_DOCKER = "default:docker"
DEFAULT_AGENT_TIMEOUT_SOURCE_AGENTCORE = "default:agentcore"
AGENT_TIMEOUT_FLAG_SOURCE = "--agent-timeout"


def context_bound_record(env: Mapping[str, str] | None) -> dict[str, Any]:
    """`run-meta.json`'s three keys for the agent arms' context bound:
    `context_bound` (tokens, `None` when switched off), `context_bound_source` (`--agent-context-bound`,
    `AA_ARM_CONTEXT_BOUND` or `default`) and `context_bound_flag` (the CLI flag that carries it). `None` reads the process
    environment, the one the launch reads. A meta lacking the keys means no arm had a bound.
    """
    source = os.environ if env is None else env
    return {
        "context_bound": context_bound_setting(source),
        "context_bound_source": context_bound_source(source),
        "context_bound_flag": CONTEXT_BOUND_FLAG,
    }


def apply_context_bound_flag(value: str | None, environ: MutableMapping[str, str]) -> str:
    """`--agent-context-bound` written into `AA_ARM_CONTEXT_BOUND` of `environ` (the process
    environment: the one source the launch, the trial rows and run-meta read; the harness section of a
    hosted invocation's overrides arrives as this flag), then `context_bound_refusal` of the result -
    `""` when the bound can be used. `None` writes nothing: the variable or the default stands (and a
    value an earlier flagged run of this process wrote is taken back)."""
    if value is not None:
        # What the variable held before the flag, kept so a later run of this process without the
        # flag (a hosted orchestrator serves more than one) reads the operator's value again.
        environ.setdefault(CONTEXT_BOUND_FLAGGED_ENV, environ.get(CONTEXT_BOUND_ENV) or "")
        environ[CONTEXT_BOUND_ENV] = str(value)
    elif CONTEXT_BOUND_FLAGGED_ENV in environ:
        before = environ.pop(CONTEXT_BOUND_FLAGGED_ENV)
        if before:
            environ[CONTEXT_BOUND_ENV] = before
        else:
            environ.pop(CONTEXT_BOUND_ENV, None)
    return context_bound_refusal(environ)


def agent_timeout_source(flag_value: int | None, backend: str | None) -> str:
    """Which figure set the agent arms' cap: the operator's `--agent-timeout` when given, else the
    backend's default (`default:agentcore` under agentcore, `default:docker` otherwise)."""
    if flag_value is not None:
        return AGENT_TIMEOUT_FLAG_SOURCE
    if backend == BACKEND_AGENTCORE:
        return DEFAULT_AGENT_TIMEOUT_SOURCE_AGENTCORE
    return DEFAULT_AGENT_TIMEOUT_SOURCE_DOCKER


#: The per-role keys of `run-meta.json` → `role_settings`, with the two retry budgets; the
#: waits are the record's own `retry_backoff`.
ROLE_SETTINGS_KEYS: tuple[str, ...] = (
    "effort",
    "max_tokens",
    "read_timeout",
    "retry_attempts",
    "service_retry_attempts",
)


def role_settings_record(env: Mapping[str, str]) -> dict[str, Any] | None:
    """What budget each role runs with, for `run-meta.json` → `role_settings`.

    Per role of `ROLE_TIERS`: `{"effort", "max_tokens", "read_timeout"}` from
    `Settings.from_env(env).built_model(role)` — the same object the role's `BedrockModel` is
    constructed from, so `read_timeout` is the built one (the sketch floor applied) and `effort` is the
    resolved level (`""` = unset, nothing sent) — plus `child_context_clear_at` and
    `child_context_keep_turns`. Arm X's roles run in containers from this same environment
    (`containers.agent_env` allow-lists the `AA_*` variables), so the harness's own resolution is the
    record of what the children were built with; the `role`/`settings` trace events are the per-agent
    confirmation.

    **Never raises**: `None` when `Settings.from_env` refuses the environment (no `LOREKEEPER_PYTHON` —
    a `--dry-run` box, the AgentCore orchestrator — or a misspelt level), because a run must not be
    lost to its own bookkeeping; the arm-X trial resolves the same settings and fails on its own terms.

    Each role's record also carries `model_id` and every field of
    `config.RoleModel` whose name ends in `_note` (`effort_note`, `thinking_note`,
    `max_tokens_note`), read from the dataclass fields so a further note is recorded as well.
    """
    try:
        settings = Settings.from_env(env)
    except ValueError, TypeError, OSError:
        return None
    record: dict[str, Any] = {}
    for role in ROLE_TIERS:
        model = settings.built_model(role)
        record[role] = {key: getattr(model, key) for key in ROLE_SETTINGS_KEYS}
        #: Which id the role resolved and why an effort was dropped.
        record[role]["model_id"] = model.id
        #: Every `*_note` field of `RoleModel`.
        for field in dataclasses.fields(type(model)):
            if field.name.endswith("_note"):
                record[role][field.name] = getattr(model, field.name)
    record["child_context_clear_at"] = settings.child_context_clear_at
    record["child_context_keep_turns"] = settings.child_context_keep_turns
    record["retry_backoff"] = dict(RETRY_BACKOFF_RECORD)
    return record


EXIT_HARNESS_ERROR = 3
#: `--rerender-from` succeeded. **Deliberately not 0**, for the reason `--dry-run` is not 0 either:
#: this module's contract is "the exit code is the result", and re-rendering a document from an old
#: journal is not a benchmark result. A caller must not be able to mistake a reformat for a pass.
EXIT_RERENDERED = 5
#: The run was stopped by a signal (`autonomous_agent.harness.run_stopped`): its cut trials
#: are journalled `stopped`, its report is over the journalled rows and its last line reads
#: `<VERDICT_WORD>: STOPPED - <n> trials journalled, <k> cut`. Distinct from 1: no trial failed.
EXIT_STOPPED = run_stopped.EXIT_STOPPED
#: A gated row's change regressed (`gate_regression`): a test that passed at
#: the baseline fails now, or a build that worked at the baseline does not. The next free code
#: (4 is a dry run), and **distinct from 1**: every trial completed and was scored - what failed
#: is the code the arm wrote, not the trial. A harness error (3) and a failed trial (1) outrank it.
EXIT_REGRESSION = 7
#: `--rescore-isolation` succeeded. **0, unlike `EXIT_RERENDERED`**: a rescore
#: prints no verdict line and renders no report, so nothing reads it as a run's result, and
#: its own result - the sidecar was written - is a plain success a script can chain on. A failure to
#: read the journal is `EXIT_HARNESS_ERROR`.
EXIT_RESCORED = 0

#: The sentence every run under `--backend agentcore` carries - the arms ran as AgentCore
#: Runtime sessions on
#: 2 vCPU / 8 GB sharing one EFS file system, the gate in the orchestrator's own session on the
#: image's Maven; a figure generation of its own, pooled with nothing recorded under docker.
AGENTCORE_BACKEND_DEVIATION = (
    "backend agentcore (25/10/2026): arms ran as AgentCore Runtime sessions on 2 vCPU/8 GB with EFS; "
    "figures are a new generation, not poolable with docker-backend rows"
)
#: What the replaced checks record under the agentcore backend: the IMDS verdict - a session
#: has no instance-metadata hop to probe - and the inner-sandbox measurement - bubblewrap is not asked
#: for in a microVM; the CLI arms run without its block, as the `inner_sandbox=False` shape does.
AGENTCORE_IMDS_NOTE: dict[str, Any] = {
    "ok": True,
    "detail": "not applicable: an AgentCore session has no instance-metadata hop",
    "backend": BACKEND_AGENTCORE,
}
AGENTCORE_INNER_SANDBOX_NOTE = "not applicable: agentcore"


# --- the activity log --------------------------------------------------------
#
# The harness's own events in `<run-dir>/harness-activity.jsonl`, written beside the stderr lines
# that mark the same instants - the
# flow document's harness gantt is drawn from them. Every write goes through `_activity`, which catches
# everything: a failure to record is one `activity log:` line on stderr and never a changed verdict,
# a lost trial or a new line in `harness.log`'s own vocabulary. `--dry-run` writes no event.

#: How much of a verdict line an `end` event's `data.verdict` (and a score's `gate`) keeps.
ACTIVITY_VERDICT_CHARS = 120
#: The gate start's note. The gate runs inside `abx_harness.run_trial` - after the arm's own clock,
#: before the trial returns - and this module only calls `run_trial`, so the span is computed from
#: what the trial records rather than measured: said on the event, so a reader knows the bar is derived.
GATE_SPAN_NOTE = (
    "derived: the gate runs inside run_trial after the arm's own clock - start = arm start + "
    "wall_clock_s (clamped to the trial's return), end = the trial's return"
)
#: What `score.<arm>` reports when the task scored no recall (no expected services).
RECALL_UNSCORED = "unscored"


def _activity(
    run_dir: Path,
    step: str,
    phase: activity_log.Phase,
    *,
    ts: str | None = None,
    note: str | None = None,
    **data: str,
) -> None:
    """Append one `harness` event, or say on stderr why it could not - never raise."""
    try:
        activity_log.append(run_dir, "harness", step, phase, note=note, data=data or None, ts=ts)
    except Exception as exc:  # noqa: BLE001 - the record must never cost the run
        print(f"activity log: {exc}", file=sys.stderr)


def _verdict_head(line: str) -> str:
    return line[:ACTIVITY_VERDICT_CHARS]


#: How many removed paths the residue line is followed by on stderr; the run-meta record carries
#: every one.
RESIDUE_PATHS_SHOWN = 10


def gate_repository_root(gate: Gate) -> Path:
    """The directory the gate's Maven resolves as its local repository - the one `sweep_gate_residue`
    must sweep. Under the orchestrator's own
    runtime (`maven.LOCAL_RUNTIME`, the AgentCore gate) `maven._mvn` passes `-Dmaven.repo.local=<gate.m2>`,
    so `gate.m2` **is** the repository root; under a container runtime the directory is mounted at
    `/root/.m2` and the repository is `gate.m2 / "repository"`. A gate without an `m2` has no
    repository to name.
    """
    if gate.m2 is None:
        raise ValueError("gate_repository_root: the gate has no m2 directory (Gate.m2 is unset)")
    if gate.runtime == LOCAL_RUNTIME:
        return gate.m2
    return gate.m2 / "repository"


def sweep_gate_residue(repository: Path, run_dir: Path) -> dict[str, Any]:
    """Sweep the gate repository's corpus-module residue (`maven.sweep_m2_residue`)
    and record it three ways: the residue line (`<n> paths removed`) on stderr followed by the first
    `RESIDUE_PATHS_SHOWN` paths, the `gate.m2_residue` start/end marks in the activity log (`removed=<n>`
    on the end), and the returned run-meta record `{"removed": [...relative paths...], "count": n,
    "failed": [...]}`. `_run_task` calls it right before `baseline_outcomes`, on both backends, never on
    `--dry-run` or `--skip-maven` - an integration pass may have `mvn install`ed the whole tree into
    the gate's repository. Never raises: the sweep collects its failures, and the marks go through
    `_activity`.
    """
    _activity(run_dir, "gate.m2_residue", "start")
    report = sweep_m2_residue(repository)
    removed = [path.relative_to(repository).as_posix() for path in report.removed]
    print(f"gate m2 residue: {len(removed)} paths removed", file=sys.stderr)
    for relative in removed[:RESIDUE_PATHS_SHOWN]:
        print(f"  {relative}", file=sys.stderr)
    for failure in report.failed:
        print(f"  not removed: {failure}", file=sys.stderr)
    _activity(run_dir, "gate.m2_residue", "end", removed=str(len(removed)))
    return {"removed": removed, "count": len(removed), "failed": list(report.failed)}


def _gate_start_ts(started: str, returned: str, wall_clock_s: float) -> str:
    """The derived gate start (`GATE_SPAN_NOTE`): the arm's start plus its own clock, never after
    the trial's return - a clock the trial could not have outlived is a zero-length gate."""
    begin = datetime.fromisoformat(started) + timedelta(seconds=max(float(wall_clock_s), 0.0))
    end = datetime.fromisoformat(returned)
    return min(begin, end).isoformat(timespec="microseconds")


def _gate_slot_fields(trial: Trial) -> dict[str, str]:
    """`wait_s` and `width` of the trial's gate row as activity-event data: how
    long the gate waited for its slot and how many slots there were; `{}` for a gate that never
    held one (skipped, or it could not run). Also `gate_requested_at`
    and `gate_started_at`: the event's own `start` mark is derived and is the request - the gate
    took its slot, and started, at `gate_started_at`."""
    row = trial.score.detail.get("gate")
    if not isinstance(row, dict):
        return {}
    keys = ("wait_s", "width", "gate_requested_at", "gate_started_at")
    return {key: str(row[key]) for key in keys if row.get(key) is not None}


def _gate_baseline_fields(trial: Trial) -> dict[str, str]:
    """`baselines` of the trial's gate row as activity-event data: the Node
    gate's per-repository baseline record (`tests`, `failing`, `source`, `elapsed_s`, `cached`,
    `prewarmed`) as one compact JSON text - event data are strings; `{}` when the row has none
    (a Maven gate, a gate that asked for no baseline, one that could not run)."""
    row = trial.score.detail.get("gate")
    record = row.get("baselines") if isinstance(row, dict) else None
    if not isinstance(record, dict) or not record:
        return {}
    return {"baselines": json.dumps(record, sort_keys=True, separators=(",", ":"))}


def _record_trial_activity(
    run_dir: Path,
    arm: str,
    trial: Trial,
    *,
    started: str,
    returned: str,
    gate: Gate,
    extra: Mapping[str, str] | None = None,
) -> None:
    """The gate span (when the gate was enabled) and the score mark, once `run_trial` returned.
    `extra` is the deferred path's `trial` on both events and `queued_s` on the gate's
    end; `_one_trial` hands `trial` too when the run makes several trials of an arm;
    nothing on a run of one trial per arm."""
    extra = dict(extra or {})
    marks = {key: value for key, value in extra.items() if key == "trial"}
    if gate.enabled:
        _activity(
            run_dir,
            f"gate.{arm}",
            "start",
            ts=_gate_start_ts(started, returned, trial.metrics.wall_clock_s),
            note=GATE_SPAN_NOTE,
        )
        _activity(
            run_dir,
            f"gate.{arm}",
            "end",
            ts=returned,
            summary=_verdict_head(trial.score.gate_summary),
            **_gate_slot_fields(trial),
            **_gate_baseline_fields(trial),
            **extra,
        )
    recall = trial.score.recall
    _activity(
        run_dir,
        f"score.{arm}",
        "mark",
        recall=str(recall) if recall is not None else RECALL_UNSCORED,
        gate=_verdict_head(trial.score.gate_summary),
        **marks,
    )


# --- the two arms -----------------------------------------------------------


# --- the agentcore backend --------------------------------------------------------------------------
#
# Everything the harness needs from `extensions/agentcore` is imported inside these three functions and
# nowhere earlier: a docker run never imports the package,
# and the host suite needs none of its extras.


def _agentcore_preflight(**facts: Any) -> Any:
    """`extensions.agentcore.preflight.agentcore_preflight` over `facts` - a `PreflightVerdict`."""
    from extensions.agentcore.preflight import agentcore_preflight

    return agentcore_preflight(**facts)


def _agentcore_lifetime_s(env: Mapping[str, str]) -> int:
    """The session lifetime the run is bounded by (`AA_AGENTCORE_MAX_LIFETIME_S`, else the ceiling)."""
    from extensions.agentcore.preflight import lifetime_s

    return lifetime_s(env)


def arm_cli_check(
    arms: Sequence[str], version_text: str | None, *, where: str
) -> tuple[str, str | None]:
    """`(launch line, refusal)` of the arm CLI preflight: the version the arm
    image (docker: the canary's container) or the arm runtime (AgentCore: its `preflight` answer)
    reports for `claude --version`, against `arm_provider.MIN_CLI_FOR_DEFAULT_MODEL`. `("", None)`
    when no agent arm is requested - arm X runs no CLI. A refusal is three lines; an answer naming
    no version is not judged: the line says so and the run goes on - unless the switch
    `arm_provider.ARM_CLI_NOT_JUDGED_REFUSES` is on, when it is a refusal too."""
    if not set(arms) - {PIPELINE_ARM}:
        return "", None
    return cli_line(version_text, where=where), cli_refusal(version_text, where=where)


#: `run-meta.json` `arm_cli.source`: where the version was read.
ARM_CLI_SOURCE_DEPLOY = "the deploy record (AA_AGENTCORE_ARM_CLI_VERSION)"
ARM_CLI_SOURCE_SESSION = "the arm runtime (one preflight session)"
ARM_CLI_SOURCE_NO_ARM = "not asked: no agent arm requested"
ARM_CLI_SOURCE_NOT_RUN = "not asked: no preflight ran"


def arm_cli_record(
    arms: Sequence[str], version_text: str | None, *, source: str
) -> dict[str, str | None]:
    """`run-meta.json`'s `arm_cli`: `{version, minimum, verdict, source}` of
    the check `arm_cli_check` prints; `not_judged` with the reason as `source` when no agent arm is
    requested."""
    if not set(arms) - {PIPELINE_ARM}:
        return cli_record(None, source=ARM_CLI_SOURCE_NO_ARM, not_judged_refuses=False)
    return cli_record(version_text, source=source)


def agentcore_arm_cli_version(
    env: Mapping[str, str], launcher: Any, run_id: str
) -> tuple[str, str]:
    """`(version line, source)` on AgentCore: the version the deploy recorded
    at image build and set on the orchestrator (`AA_AGENTCORE_ARM_CLI_VERSION`) - no arm session -
    else the arm runtime's own answer to one throwaway `preflight` session, `""` when that
    fails or the launcher has no probe."""
    from extensions.agentcore.constants import ARM_CLI_VERSION_ENV

    recorded = (env.get(ARM_CLI_VERSION_ENV) or "").strip()
    if recorded:
        return recorded, ARM_CLI_SOURCE_DEPLOY
    try:
        return str(launcher.cli_version(run_id)), ARM_CLI_SOURCE_SESSION
    except Exception:  # noqa: BLE001 - a probe that failed measured nothing
        return "", ARM_CLI_SOURCE_SESSION


#: `run-meta.json` `arm_cli_flags.source` on the hosted backend and before a preflight.
ARM_CLI_FLAGS_SOURCE_SESSION = "the arm runtime's `claude --help` (one preflight session)"
#: The flags the image build read from `claude --help`, carried by the deploy.
ARM_CLI_FLAGS_SOURCE_DEPLOY = "the deploy record (AA_AGENTCORE_ARM_CLI_FLAGS)"


def arm_cli_flags_check(
    arms: Sequence[str],
    env: Mapping[str, str],
    known: Sequence[str] | None,
    *,
    where: str,
    source: str,
    not_judged_refuses: bool | None = None,
) -> tuple[str, str | None, dict[str, Any]]:
    """`(launch line, refusal, run-meta record)` of the arm CLI flag check: every
    flag the launch will pass that exists only from some CLI build on (`launch_cli_flags(env)` - the
    context bound's, when the bound is on) against `known`, the flags the CLI's `--help` names in the
    arm image (docker: the canary's container) or the arm runtime (AgentCore: its `preflight` answer).
    Nothing is asked - `("", None, not_asked)` - when no agent arm is requested or the launch passes no
    such flag; a help that was not read (`known` is `None`) is not judged and the run goes on - until
    the day `arm_container.ARM_CLI_FLAGS_NOT_JUDGED_UNTIL` has passed, when it is a refusal too
    (`not_judged_refuses` overrides the day)."""
    flags = launch_cli_flags(env) if set(arms) - {PIPELINE_ARM} else ()
    return (
        cli_flags_line(flags, known, where=where, not_judged_refuses=not_judged_refuses),
        cli_flags_refusal(flags, known, where=where, not_judged_refuses=not_judged_refuses),
        cli_flags_record(flags, known, source=source, not_judged_refuses=not_judged_refuses),
    )


def agentcore_arm_cli_flags(
    env: Mapping[str, str], launcher: Any, run_id: str
) -> tuple[str, ...] | None:
    """Those of the launch's CLI-dependent flags the arm runtime's CLI knows: one throwaway
    `preflight` session asked for `launch_cli_flags(env)`, and no session at all when the launch passes
    none (the bound off). `None` - not read - when nothing was asked, the launcher has no probe, the
    runtime does not answer for flags, or the call fails."""
    flags = launch_cli_flags(env)
    if not flags:
        return None
    try:
        known = launcher.cli_flags(run_id, flags)
    except Exception:  # noqa: BLE001 - a probe that failed measured nothing
        return None
    return None if known is None else tuple(known)


def agentcore_arm_cli_flags_known(
    env: Mapping[str, str], launcher: Any, run_id: str
) -> tuple[tuple[str, ...] | None, str]:
    """`(known flags, source)` on AgentCore: those of the launch's CLI-dependent
    flags named in the line the image build read from `claude --help` and the deploy set on the
    orchestrator (`AA_AGENTCORE_ARM_CLI_FLAGS`) - no arm session - else the arm runtime's own answer to
    one throwaway `preflight` session (`agentcore_arm_cli_flags`).
    `None` when nothing was asked or nothing answered."""
    from extensions.agentcore.constants import ARM_CLI_FLAGS_ENV

    flags = launch_cli_flags(env)
    recorded = (env.get(ARM_CLI_FLAGS_ENV) or "").strip()
    if flags and recorded:
        return flags_in_help(recorded, flags), ARM_CLI_FLAGS_SOURCE_DEPLOY
    return agentcore_arm_cli_flags(env, launcher, run_id), ARM_CLI_FLAGS_SOURCE_SESSION


def _arm_launcher(env: Mapping[str, str], run_dir: Path) -> Any:
    """The `ArmLauncher` arms A and B run through under agentcore: the arm runtime's ARN from the
    environment (a missing one is a `ValueError` the caller prints as a refusal), the data-plane client
    over boto3, and an observer that writes `launch.<arm>` and `session.<arm>` into the activity log.
    """
    from extensions.agentcore.arm_launch import ArmLauncher
    from extensions.agentcore.constants import REGION_ENV, runtime_arn_env
    from extensions.agentcore.dispatcher import Boto3SessionClient

    key = runtime_arn_env("arm")
    arn = env.get(key) or ""
    if not arn:
        raise ValueError(f"{key} is unset: the arm runtime's ARN is needed to launch arms A and B")

    def observe(arm: str, step: str, phase: str, data: Mapping[str, str]) -> None:
        _activity(run_dir, f"{step}.{arm}", cast(activity_log.Phase, phase), **dict(data))

    region = env.get(REGION_ENV) or env.get("AWS_REGION") or None
    # A stop of the run (`RUN_STOP`) ends a running arm session on the launcher's next poll.
    return ArmLauncher(
        Boto3SessionClient(region), arn, observer=observe, should_stop=lambda: RUN_STOP.requested
    )


def run_task_for_agentcore(args: argparse.Namespace, task: Task, report_path: Path) -> int:
    """`_run_task` with the backend forced to `agentcore`: what the orchestrator's `abx` action
    calls, inside the orchestrator session, where docker does not exist and `--runs-dir` is
    `/mnt/aa/runs`."""
    args.backend = BACKEND_AGENTCORE
    return _run_task(args, task, report_path)


def _one_trial(
    arm: str,
    task: Task,
    corpus: Corpus,
    root: Path,
    run_dir: Path,
    gate: Gate,
    model: str | None,
    artifacts_dir: Path,
    *,
    estate: Estate | None,
    require_sandbox: bool,
    timeout_s: int,
    append: Callable[[Trial], None],
    keep_worktree: bool = True,
    inner_sandbox: bool = True,
    launcher: Any = None,
    backend: str | None = None,
    invocation_id: str | None = None,
    trial: int = 1,
    storage: Storage | None = None,
    explicit_cap: bool = True,
    trials_per_arm: int = 1,
) -> Trial:
    """One execution of one arm, journalled before anything else can fail.

    `trials_per_arm` is how many trials the run makes of each arm: with more
    than one, the `arm.<arm>` start and end, the `gate.<arm>` end and the `score.<arm>` mark carry
    `trial` - as the deferred path writes - so the harness chart names each bar's trial
    from the event instead of from the order of the spans. One trial per arm writes the events
    without the key.

    `trial` is the trial number: the filename label (`wt-b-1`, `stream-b-1.jsonl`, `diff-x-1.patch`),
    the arm-X run id and the row's `trial` field. `_run_task`'s per-arm job calls this once per
    trial, `1..--trials`.

    `append` is the run's `abx_orchestrator.Journal.append`: it writes the journal
    line and re-writes `trials.json` under the run's one lock, so two arms finishing at once
    cannot interleave a row.
    """
    print(f"[{task.id}] arm {arm}: starting (cap {timeout_s}s)", file=sys.stderr)
    # The arm's span in the activity log, from this line to the status line below; the one
    # instant is both the event's and the gate derivation's. A harness error inside `run_trial`
    # closes the span as such before it propagates to the orchestrator, so an unended `arm.<arm>` in
    # the log means the harness itself died.
    started = activity_log.now_iso()
    named: dict[str, str] = {"trial": str(trial)} if trials_per_arm > 1 else {}
    _activity(run_dir, f"arm.{arm}", "start", ts=started, **named)
    try:
        row = run_trial(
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
            inner_sandbox=inner_sandbox,
            launcher=launcher,
            backend=backend,
            invocation_id=invocation_id,
            storage=storage,
            #: Only when False.
            **explicit_cap_forward(explicit_cap),
        )
    except Exception as exc:
        _activity(
            run_dir,
            f"arm.{arm}",
            "end",
            status="harness error",
            error=_verdict_head(f"{type(exc).__name__}: {exc}"),
            **named,
        )
        raise
    returned = activity_log.now_iso()
    _record_trial_activity(
        run_dir, arm, row, started=started, returned=returned, gate=gate, extra=named or None
    )
    append(row)
    _trial_lines(task, arm, trial, row)
    _activity(
        run_dir,
        f"arm.{arm}",
        "end",
        status=row.status,
        wall_clock_s=str(row.metrics.wall_clock_s),
        **named,
    )
    return row


def preflight_failure_line(task_id: str, row: Trial) -> str | None:
    """The harness log's line for a pipeline row whose test preflight failed:
    `[<task>] arm x: test preflight FAILED (<error name>, <class>) - the run
    continues without its own baseline`. `None` for every other row. Never raises."""
    try:
        record = getattr(row, "preflight", None)
        if not isinstance(record, Mapping) or record.get("status") != "failed":
            return None
        name = record.get("error_name") or "unknown"
        klass = record.get("class") or "class not recorded"
        return (
            f"[{task_id}] arm {row.arm}: test preflight FAILED ({name}, {klass}) - "
            "the run continues without its own baseline"
        )
    except Exception:  # noqa: BLE001 - a log line must not cost the trial it describes
        return None


def preflight_failed_tests_cell(trial: Trial) -> Any:
    """The report's `preflight failed tests` cell: the count; `not measured (preflight failed)`
    for a row whose test preflight failed - not the `not recorded` of a row that says
    nothing."""
    if trial.preflight_failed_tests is not None:
        return trial.preflight_failed_tests
    if (trial.preflight or {}).get("status") == "failed":
        return "not measured (preflight failed)"
    return "not recorded"


def preflight_failure_note(trials: Iterable[Trial]) -> str:
    """One report line naming every row whose test preflight failed, or `""`."""
    named = [
        f"`{t.arm}{t.trial}` ({(t.preflight or {}).get('error_name') or 'unknown'}, "
        f"{(t.preflight or {}).get('class') or 'class not recorded'})"
        for t in trials
        if (t.preflight or {}).get("status") == "failed"
    ]
    if not named:
        return ""
    return (
        f"> **Test preflight failed:** arm x {' · '.join(named)} — the pipeline ran without a "
        "baseline of its own (its children and its integration pass had no list of the tests "
        "that failed before the change). The row's status and its gate stand: the gate measures "
        "its own baseline."
    )


def _trial_lines(task: Task, arm: str, trial: int, row: Trial) -> None:
    """The token line (in its own guard), the preflight line of a pipeline row whose test
    preflight failed and the status line of a journalled trial."""
    try:
        print(token_log_line(task.id, arm, trial, row.metrics), file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - a paid trial must not be lost to its own log line
        print(f"[{task.id}] arm {arm}: accounting failed ({exc!r})", file=sys.stderr)
    failed_preflight = preflight_failure_line(task.id, row)
    if failed_preflight:
        print(failed_preflight, file=sys.stderr)
    print(
        f"[{task.id}] arm {arm}: {row.status} in {wall_clock_text(row.metrics.wall_clock_s)}",
        file=sys.stderr,
    )


# --- `--defer-gates` --------------------------------------------------------------------------------
#
# With two or more trials per arm, an arm's worker runs trial n - session, diff, scoring, gate - and
# only then trial n+1; the gates run one at a time (`--gate-width`), so a second trial waits for the
# gate slot and then for its own arm's gate. Under the option `_open_trial` takes the trial body's
# first step (`abx_harness.trial_phases`: the session, up to the captured diff) on the arm's worker
# and returns; the second step (scoring, gate, teardown), the journal row and the status line are the
# arm's gate worker's (`abx_orchestrator.DeferredGates`, first in first out), and the next trial
# starts meanwhile. Off by default. Both backends: the gates still take
# a slot of `GATE_LOCK`, so no second gate runs in the hosted orchestrator's one network namespace
# that would not have run there without the option (what `--early-baselines` is refused for).


def defer_gates_decision(requested: bool, trials_per_arm: int) -> tuple[bool, str]:
    """`(on, launch line)` of `--defer-gates`: on only when asked for and an arm has a
    next trial to start; asked for with one trial per arm it is inert and the line says so (the run
    is then recorded as not deferred and carries no deviation). Not asked for: `(False, "")`."""
    if not requested:
        return False, ""
    if trials_per_arm < 2:
        return False, (
            "deferred gates: off (--defer-gates with one trial per arm: there is no next trial "
            "to start while a gate runs)"
        )
    return True, (
        "deferred gates: on (--defer-gates: an arm's next trial starts when the previous trial's "
        "session has ended and its diff is captured; that trial's gate and scoring run on the "
        "arm's gate worker beside it; a trial is journalled when its gate finishes)"
    )


@dataclasses.dataclass
class OpenTrial:
    """A trial whose session has ended and whose diff is captured: `row` as the session
    left it - priced, not journalled - `finish()` to score, gate, tear down, journal and print it,
    `abandon()` to close its body without a gate (the interrupt path: the row is never journalled
    and a resume runs the trial again)."""

    row: Trial
    finish: Callable[[], Trial]
    abandon: Callable[[], None]


def _open_trial(
    arm: str,
    task: Task,
    corpus: Corpus,
    root: Path,
    run_dir: Path,
    gate: Gate,
    model: str | None,
    artifacts_dir: Path,
    *,
    timeout_s: int,
    append: Callable[[Trial], None],
    trial: int,
    **keywords: Any,
) -> OpenTrial:
    """`_one_trial` in two steps (`--defer-gates`): the session now, on the caller - the
    `starting` line, the `arm.<arm>` span (closed when the session ends, `gate: deferred`, so the
    next trial's span never overlaps it), the first step of `trial_phases` - and everything from
    scoring on in `finish()`: the second step, the derived `gate.<arm>` span with `queued_s` (the
    seconds between the session's end and the gate worker taking the trial), the score mark, the
    journal row through `append`, the token and status lines. Every event carries `trial`. Both
    steps run in one `contextvars` context, so a span opened in the first is closed where it was
    opened though another thread takes the second. A harness error in either step is recorded on
    the activity log and raised, as `_one_trial` does."""
    print(f"[{task.id}] arm {arm}: starting (cap {timeout_s}s)", file=sys.stderr)
    label = str(trial)
    started = activity_log.now_iso()
    _activity(run_dir, f"arm.{arm}", "start", ts=started, trial=label)
    context = contextvars.copy_context()
    phases = trial_phases(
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
        **keywords,
    )
    finished: Trial | None = None
    try:
        try:
            row = context.run(next, phases)
        except StopIteration as done:  # a body with nothing to gate ends in its first step
            row = finished = done.value
    except Exception as exc:
        _activity(
            run_dir,
            f"arm.{arm}",
            "end",
            status="harness error",
            error=_verdict_head(f"{type(exc).__name__}: {exc}"),
            trial=label,
        )
        raise
    session_ended = time.monotonic()
    _activity(
        run_dir,
        f"arm.{arm}",
        "end",
        status=row.status,
        wall_clock_s=str(row.metrics.wall_clock_s),
        gate="deferred",
        trial=label,
    )

    def finish() -> Trial:
        queued_s = round(time.monotonic() - session_ended, 3)
        done_row = finished
        try:
            if done_row is None:
                try:
                    context.run(next, phases)
                except StopIteration as done:
                    done_row = done.value
                else:
                    context.run(phases.close)
                    raise RuntimeError("a trial body yielded twice")
        except Exception as exc:
            _activity(
                run_dir,
                f"gate.{arm}",
                "mark",
                status="harness error",
                error=_verdict_head(f"{type(exc).__name__}: {exc}"),
                trial=label,
            )
            raise
        assert done_row is not None
        # The wait for the arm's gate worker, on the row beside `wait_s`.
        gate_row = done_row.score.detail.get("gate")
        if isinstance(gate_row, dict):
            gate_row["queued_s"] = queued_s
        returned = activity_log.now_iso()
        _record_trial_activity(
            run_dir,
            arm,
            done_row,
            started=started,
            returned=returned,
            gate=gate,
            extra={"trial": label, "queued_s": str(queued_s)},
        )
        append(done_row)
        _trial_lines(task, arm, trial, done_row)
        return done_row

    def abandon() -> None:
        _activity(run_dir, f"gate.{arm}", "mark", status="abandoned", trial=label)
        context.run(phases.close)

    return OpenTrial(row=row, finish=finish, abandon=abandon)


def run_arms(
    arms: Sequence[str],
    job: Callable[[str], Sequence[Trial]],
    *,
    scheduling: str,
    run_dir: Path,
) -> dict[str, ArmOutcome]:
    """Run every selected arm through the orchestrator; leave `orchestration.json` beside the journal.

    The arm loop is handed to
    `abx_orchestrator.ArmOrchestrator`: under `SCHEDULING_CONCURRENT` one worker per arm with the
    last arm in spend order (arm X whenever selected) on the calling thread, under
    `SCHEDULING_SEQUENTIAL` the cheapest-first order. A harness exception
    inside one arm is that arm's `ArmOutcome.error`, printed with the arm's name, and the other
    arms finish. The record is written after the arms return and never raises; a run that died
    before then has no record, and its report says *not recorded* rather than guessing.
    """
    orchestrator = ArmOrchestrator(arms, scheduling=scheduling)
    outcomes = orchestrator.run(job)
    orchestrator.write_record(run_dir)
    return outcomes


def trials_from_outcomes(
    outcomes: Mapping[str, ArmOutcome], *, recorded: Sequence[Trial] = ()
) -> dict[str, list[Trial]]:
    """The per-arm mapping the report and the exit code read, from the orchestrator's outcomes.

    Pre-seeded over **every** known arm with an empty list, not over the arms this run asked for:
    `exit_code_for` reports "asked for and produced no Trial" by walking this mapping, so an arm
    missing from it is an arm whose total failure to run could not be reported. Each arm's list is
    its rows in journal order - `recorded` first (the rows a resumed run directory already
    held), then what this invocation's job returned - so `rows[-1]` is the arm's
    latest trial and an arm whose job raised before it journalled anything is `[]`.
    """
    trials: dict[str, list[Trial]] = {arm: [] for arm in KNOWN_ARMS}
    for trial in recorded:
        trials.setdefault(trial.arm, []).append(trial)
    for arm, outcome in outcomes.items():
        trials.setdefault(arm, []).extend(outcome.trials)
    return trials


def exit_code_for(
    arms: Sequence[str],
    trials: Mapping[str, Sequence[Trial]],
    outcomes: Mapping[str, ArmOutcome],
) -> int:
    """The benchmark's verdict - the exit code *is* the result (module docstring).

    `EXIT_HARNESS_ERROR` if any arm's job raised: the instrument failed, not the arm, and that
    outranks a trial that merely did not complete. Else `EXIT_TRIAL_FAILED` if any recorded row of
    any arm is not `ok` - except a `budget_stopped` row, which spent nothing
    and is the operator's own disclosed stop, never a failed trial - or any arm asked for produced
    no row at all. Else - PASS means the run completed **and no arm
    regressed** - `EXIT_REGRESSION` if any row of any arm was gated and its gate says the change
    regressed (`gate_regression`: a test that passed at the baseline fails now, or a build that
    worked at the baseline does not; arm A, B and X alike, every row under `--trials`). Else
    `EXIT_OK`. All of it is read off the orchestrator's outcomes, over every row.
    """
    if any(outcome.error for outcome in outcomes.values()):
        return EXIT_HARNESS_ERROR
    for arm, rows in trials.items():
        if any(row.status not in ("ok", BUDGET_STOPPED_STATUS) for row in rows):
            return EXIT_TRIAL_FAILED
        if not rows and arm in arms:
            return EXIT_TRIAL_FAILED
    if any(gate_regression(row) is not None for rows in trials.values() for row in rows):
        return EXIT_REGRESSION
    return EXIT_OK


def _row_build_broken(row: Mapping[str, Any]) -> bool:
    """Whether one gate row says a build that worked at the baseline does not after the change,
    by the gate's own evidence - never by the absence of one:

    - a **Node** row (it has a `source`): the repository left no outcome after the change
      (`compiled: false`, not a timeout, not a full disk, not `not gated`, not
      `not_attributable`, not a package the arm added inside one) **and its baseline was
      computed** (no `baseline_error`) - or a suite whose tests passed at the baseline no longer
      runs (`SUITE_BASELINE_PASSED`; a suite the arm wrote that does not load is not a
      build that worked before);
    - a **Maven** row: a module the reactor failed without a report (`compiled: false`) that ran
      tests at the baseline or that the arm added (`baseline_tests` / `added` - the
      evidence `run_gate` itself turns `compiled` false on).

    A row that says none of it - a journal without those keys, a baseline that failed too -
    is not a regression: the verdict blames the change only on a recorded before and after."""
    if "source" in row:
        why = row.get("suites_failed_to_run_why")
        if isinstance(why, Mapping) and int(why.get(node_gate.SUITE_BASELINE_PASSED) or 0) > 0:
            return True
        return bool(
            row.get("compiled") is False
            and not row.get("added")
            and not row.get(node_gate.NOT_ATTRIBUTABLE)
            and row.get("built") not in (node_gate.BUILT_NOT_GATED, node_gate.BUILT_TIMEOUT)
            and row.get("failure_class") != NO_SPACE
            and (row.get("build_failed") or row.get("unmeasured"))
            and not row.get("baseline_error")
        )
    return bool(
        row.get("compiled") is False
        and (int(row.get("baseline_tests") or 0) > 0 or row.get("added"))
    )


def gate_regression(trial: Trial) -> tuple[int, bool] | None:
    """`(tests that regressed, whether the change broke a build)` of a row whose gate ran and
    says the change regressed, else `None`.

    `None` for a row that was not gated (`gate_ran` false: no runtime, a skipped gate - `gate:
    skipped - ...` -, a gate that raised, a budget stop), for a clean gate, and for a gate that is
    not clean for a reason that is not the change's: a timeout, a full disk, a
    repository unmeasurable at the baseline and after alike, partial coverage, a
    `compiled: false` with no recorded evidence of a baseline that worked (`_row_build_broken`).
    Read from the row, never re-measured: a journal keeps the gate it was written with."""
    score = trial.score
    if not score.gate_ran or (score.gate_summary or "").startswith("gate: skipped - "):
        return None
    tests = len(score.regressions)
    build = False
    gate = score.detail.get("gate")
    if score.compiled is False and isinstance(gate, Mapping) and not gate.get("not_measured"):
        rows = gate.get("by_service")
        if isinstance(rows, Mapping):
            build = any(_row_build_broken(r) for r in rows.values() if isinstance(r, Mapping))
    return (tests, build) if tests or build else None


def regression_clause(trials: Iterable[Trial]) -> str:
    """`regression: arm <x> <n> test(s)[, arm <y> build]` over the rows whose change regressed,
    in arm then trial order - ` trial <i>` after the arm when the arm has more than
    one row, `<n> test(s) + build` for a row with both. `""` when no row regressed."""
    rows = sorted(trials, key=lambda t: (t.arm, t.trial))
    per_arm: dict[str, int] = {}
    for row in rows:
        per_arm[row.arm] = per_arm.get(row.arm, 0) + 1
    parts: list[str] = []
    for row in rows:
        found = gate_regression(row)
        if found is None:
            continue
        tests, build = found
        what = " + ".join(([f"{tests} test(s)"] if tests else []) + (["build"] if build else []))
        which = f"arm {row.arm}" + (f" trial {row.trial}" if per_arm[row.arm] > 1 else "")
        parts.append(f"{which} {what}")
    return "regression: " + ", ".join(parts) if parts else ""


def regression_note(trials: Iterable[Trial]) -> str:
    """The report's line under the per-trial table when a row regressed, else `""`."""
    clause = regression_clause(trials)
    if not clause:
        return ""
    return (
        f"> **Verdict:** FAIL - {clause} — a gated row whose change regressed a test, or broke "
        "a build that worked at the baseline, fails the benchmark (AA-954)."
    )


#: The day from which a verdict reads the gate, as the re-render's line says it.
VERDICT_RULE_DATE = "19/11/2026"


def recorded_exit(run_dir: Path) -> tuple[int, str] | None:
    """`(exit code, verdict text)` of the run's last `harness_exit` event, or `None` when the
    activity log holds none (a run without the event, a hosted record without the log). Never raises.
    """
    try:
        events = activity_log.read_events(run_dir)
    except Exception:  # noqa: BLE001 - a re-render never fails on the run's own bookkeeping
        return None
    for event in reversed(events):
        if event.step != "harness_exit":
            continue
        data = event.data or {}
        try:
            return int(str(data.get("exit"))), str(data.get("verdict") or "")
        except ValueError:
            return None
    return None


def recomputed_verdict_line(run_dir: Path, trials: Sequence[Trial], arms: Sequence[str]) -> str:
    """One line for a re-render whose recomputed verdict differs from the one the run recorded:
    the rows read under the current rule against the `harness_exit` event. `""` when they
    agree or the run recorded none. Reads only - a recorded file is never rewritten."""
    recorded = recorded_exit(run_dir)
    if recorded is None:
        return ""
    by_arm: dict[str, list[Trial]] = {arm: [] for arm in arms}
    for trial in trials:
        by_arm.setdefault(trial.arm, []).append(trial)
    code = exit_code_for(tuple(arms), by_arm, {})
    was, text = recorded
    if code == was or was in (EXIT_HARNESS_ERROR, EXIT_STOPPED):
        return ""
    return (
        f"verdict recomputed under the rule of {VERDICT_RULE_DATE} (AA-954): "
        f"{verdict_line(code, trials)} (exit {code}); the run recorded "
        f"{text.split(' - ')[0] or 'no verdict text'} (exit {was})"
    )


# --- the report -------------------------------------------------------------


# The words `_bedrock_cost` puts after a row's rate source. Only arm X has two
# instruments to choose between, so only its two bases are named; an agent arm's own `token_source`
# is the one instrument it has and says nothing a reader could confuse.
_PRICING_BASIS_PHRASES = {
    PRICING_BASIS_HARVEST: "over the ledger harvest",
    PRICING_BASIS_GRAPH: "over the graph",
}

#: What the report puts beside a partial stream's figure: the same words the token log line
#: uses for that source, so the two cannot disagree about what the number is.
ESTIMATE_LABEL = "estimate: partial stream, not an aggregate"


def _is_estimate(trial: Trial) -> bool:
    """Is this row's token record a partial stream (`stream_accumulation`)?

    Read off the record the row is priced over (`pricing_usage`), not off `bedrock_cost_estimate_usd`:
    a row without the field carries its figure in
    `bedrock_cost_usd`, priced as a cost at Opus 5 rates, and is no less a partial stream for it.
    """
    # ... or the model calls on disk of a pipeline trial a stop cut.
    return pricing_usage(trial)[1] in (PRICING_BASIS_ESTIMATE, trace_harvest.PRICING_BASIS_TRACE)


def _cost_estimate(trial: Trial) -> float | None:
    """The estimate a partial-stream row carries, or None: the journalled
    `bedrock_cost_estimate_usd`; on a row without the field, its `bedrock_cost_usd` -
    rendered as the estimate it is; None when neither was priced or the row is
    not a partial stream at all."""
    if not _is_estimate(trial):
        return None
    if trial.bedrock_cost_estimate_usd is not None:
        return trial.bedrock_cost_estimate_usd
    return trial.bedrock_cost_usd


def _bedrock_cost(trial: Trial) -> tuple[float | None, str]:
    """`(usd, how)` on the Bedrock us-east-1 list, labelled with which model priced it.

    Mirrors `token_log_line`'s decision so the report and the run log cannot disagree: per-model
    when a breakdown exists, aggregate-at-Opus-5 otherwise, and explicitly unsound when a
    mixed-tier config left no per-role split to attribute. `how` ends with the
    list that priced it - `accounting.rate_source_for` over the row's models on the per-model path
    (the Price List API's card when the harness installed one), the static table's name wherever the
    Opus-5 aggregate did the arithmetic, since those are its constants.

    Takes the `Trial`, not its
    `Metrics`. A row carrying `bedrock_cost_usd` renders that figure - what the harness priced when
    the money was spent - with its `pricing_source` and, on arm X, its basis
    (`per-model; price-list-api <date>; over the ledger harvest`). A row without the field
    is priced from its metrics.

    `(None, how)` on a row whose token record is a partial stream - it has no
    cost, only the estimate `_cost_estimate` reads and `_bedrock_cost_cell` renders, and `how` says so
    with the card that priced it. `None` here is what keeps the figure out of every quotient the report
    computes from this pair (`ratio`, `signed_pct` treat None as *not comparable*).
    """
    if _is_estimate(trial):
        label = (
            trace_harvest.ESTIMATE_LABEL
            if pricing_usage(trial)[1] == trace_harvest.PRICING_BASIS_TRACE
            else ESTIMATE_LABEL
        )
        return None, f"{label}; {trial.pricing_source or STATIC_TABLE_SOURCE}"
    if trial.bedrock_cost_usd is not None:
        usage, _basis = pricing_usage(trial)
        kind = "per-model" if usage.models else "aggregate at Opus 5 rates"
        how = f"{kind}; {trial.pricing_source or STATIC_TABLE_SOURCE}"
        phrase = _PRICING_BASIS_PHRASES.get(trial.pricing_basis)
        return trial.bedrock_cost_usd, f"{how}; {phrase}" if phrase else how
    usage = trial.metrics.usage
    if usage.models:
        try:
            sources = "; ".join(dict.fromkeys(rate_source_for(m.model_id) for m in usage.models))
            return per_model_cost_usd(usage), f"per-model; {sources}"
        except Exception as exc:  # noqa: BLE001
            return (
                modelled_cost_usd(usage),
                f"aggregate at Opus 5 rates - {type(exc).__name__}; {STATIC_TABLE_SOURCE}",
            )
    if len(usage.models_configured) > 1:
        return (
            modelled_cost_usd(usage),
            f"aggregate at Opus 5 rates - **UNSOUND** for this mixed config; {STATIC_TABLE_SOURCE}",
        )
    return modelled_cost_usd(usage), f"aggregate at Opus 5 rates; {STATIC_TABLE_SOURCE}"


def _bedrock_cost_cell(
    trial: Trial, *, bold: bool = False, how: bool = False, dollar: bool = True
) -> str:
    """The run-level tables' cost cell for one row: `$<n>` (or `**$<n>**`, or
    `$<n> (<how>)`, or the bare `<n>` where the column header already says USD) for a priced row,
    `~$<n> (estimate: partial stream, not an aggregate)` for a partial stream - the card that priced
    the estimate following when `how` is asked for - and `—` for a row with no figure on either basis.
    One renderer for every site that shows a row's cost, so a partial
    stream cannot read as a cost in one table and an estimate in another."""
    sign = "$" if dollar else ""
    estimate = _cost_estimate(trial)
    usd, phrase = _bedrock_cost(trial)
    if estimate is not None:
        text = f"~{sign}{estimate:.4f} ({phrase if how else ESTIMATE_LABEL})"
    elif usd is None:
        text = BLANK
    else:
        text = f"{sign}{usd:.4f}" + (f" ({phrase})" if how else "")
    return f"**{text}**" if bold and text != BLANK else text


# The dispatching roles' names as a reader knows them.
_RESEARCH_ROLE_TITLES = {"business": "Business Agent", "architect_design": "Solutions-Architect"}


def _research_by_role(trial: Trial, run_dir: Path) -> dict[str, tuple[int, int, int]] | None:
    """`{role: (jobs, model calls, output tokens)}` over the arm-X run's `research`/`job` events, or
    `None` when its `trace.jsonl` cannot be read.

    Read at `run_dir / "aa-runs" / <name>` first and at the recorded `aa_run_dir` second: the recorded
    path is the recording box's, and a run directory can be moved (`_rederive_completion`).
    A `job` event without `role` is the Architect's.
    Never raises: this is a report over a run already paid for."""
    recorded = Path(trial.artifacts.get("aa_run_dir") or "")
    if not recorded.name:
        return None
    for directory in (run_dir / "aa-runs" / recorded.name, recorded):
        try:
            text = (directory / "trace.jsonl").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        found: dict[str, tuple[int, int, int]] = {}
        for line in text.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("node") != "research" or event.get("phase") != "job":
                continue
            role = str(event.get("role") or "architect_design")
            jobs, calls, output = found.get(role, (0, 0, 0))
            try:
                found[role] = (
                    jobs + 1,
                    calls + int(event.get("model_calls") or 0),
                    output + int(event.get("output_tokens") or 0),
                )
            except TypeError, ValueError:
                found[role] = (jobs + 1, calls, output)
        return found
    return None


def _harvest_outranked(trial: Trial) -> bool:
    """Was this row priced over a ledger harvest that bills **more** than its graph?
    Equal figures are the `agreed` case and a graph above the harvest the plain
    `DISAGREED` one."""
    if trial.pricing_basis != PRICING_BASIS_HARVEST or trial.bedrock_cost_usd_graph is None:
        return False
    billed = trial.usage_audit.get("billed_tokens") or {}
    harvest, graph = billed.get("harvest"), billed.get("graph")
    if harvest is None or graph is None:
        return False
    try:
        return int(harvest) > int(graph)
    except TypeError, ValueError:
        return False


def _stale_reports_cell(trial: Trial) -> str:
    """The *Gate and invariant* cell for stale reports: `n (modules: …)`, `0`, or `not recorded` for a
    journal without `GateResult.stale_reports_ignored`."""
    gate = (trial.score.detail or {}).get("gate") or {}
    if "stale_reports_ignored" not in gate:
        return "not recorded"
    ignored = int(gate.get("stale_reports_ignored") or 0)
    modules = [str(m) for m in (gate.get("stale_modules") or [])]
    if ignored == 0 and not modules:
        return "0"
    return f"{ignored} (modules: {', '.join(modules)})" if modules else str(ignored)


def _moved_aside_cell(trial: Trial) -> str:
    """The *Gate and invariant* cell for moved reports: `k reports in n modules`, `0`, `not moved (finding)` when
    the gate could not rename a directory, or `not recorded` for a journal without
    `GateResult.moved_aside`."""
    gate = (trial.score.detail or {}).get("gate") or {}
    if "moved_aside" not in gate:
        return "not recorded"
    moved = gate.get("moved_aside")
    if moved is None:
        return "not moved (finding)"
    modules = int(moved.get("modules") or 0)
    reports = int(moved.get("reports") or 0)
    if modules == 0 and reports == 0:
        return "0"
    return f"{reports} reports in {modules} modules"


def _gate_state(trial: Trial, toolchain: str = "maven") -> str:
    """One of four states, never collapsed into pass/fail.

    A gate that could not run reports `gate_ran: False`, so `no_regressions` is False too - and
    reading that as a failure of the arm is the mistake `gate_ran` exists to prevent. The *not run*
    cell names the flag for a Maven run only; a Node run's says the validation
    gate was not run - the Node report carries no Maven word.
    """
    detail = (trial.score.detail or {}).get("gate")
    if not detail:
        if toolchain != "maven":
            return (
                "**not run** (validation gate not run: skipped, or no container runtime) - not "
                "an arm failure"
            )
        return "**not run** (`--skip-maven`, or no container runtime) - not an arm failure"
    if not detail.get("ran"):
        return "**could not run** - not an arm failure"
    if not detail.get("compiled"):
        return "**compile failure** - a real arm failure, distinct from 'could not run'"
    regressions = detail.get("regressions") or []
    return "**ran, clean**" if not regressions else f"**ran, {len(regressions)} regression(s)**"


def _implementation_mode(trial: Trial) -> str:
    """Whether arm X wrote code or only planned it, and what that does to the comparison.

    Never collapsed to a boolean, for the same reason `_gate_state` is not: a plan-only arm X
    scores 0 on every diff-derived measure for a reason that is not orchestration, so the cell has
    to carry the consequence and not just the flag. `None` is a third state - a journal
    without the field, or an agent arm, which has no such switch.

    **`implement_code` is a permission, not an outcome.** An arm X allowed to write code that
    reaches no Developer writes nothing, so the permission and what became of it are two clauses,
    and the
    second is read off the run's own execution order (`developer_invocations`) rather than off the
    switch: 0 means the Developer never ran, whatever the trial was allowed to do.
    """
    if trial.metrics.implement_code is None:
        return "_not recorded_ (a journal written before the field existed)"
    if not trial.metrics.implement_code:
        return "**plan only** (`implement_code=false`) - **NOT comparable with arm B**"
    allowed = "`implement_code=true`, forced by the harness"
    if trial.metrics.developer_invocations:
        return f"**code written** ({allowed}) - comparable"
    return (
        f"**allowed to write code, but none was written** ({allowed}; the Developer never ran, so "
        f"`developer_invocations=0`) - the diff-derived measures below are not a result about "
        f"orchestration"
    )


def _guidance_cell(trial: Trial) -> str:
    """Where each authoring role's document guidance came from, per the trace.

    A role is absent from the mapping when it never reached its gate, which is a different fact
    from "found nothing in Lorekeeper" - so absence is shown as absence rather than filled in.
    """
    by_role = trial.metrics.guidance_by_role
    if not by_role:
        return "_no guidance events recorded_"
    return ", ".join(f"{role}: {source}" for role, source in sorted(by_role.items()))


def _figure(value: int | None) -> str:
    """A delivery figure the record carried, or `?` for one it did not - never a 0, which would say
    "built nothing" about a plan nobody read."""
    return "?" if value is None else str(value)


def complete_cell(trial: Trial) -> str:
    """The metrics table's `complete` cell: did arm X's one Developer pass deliver every story of its
    design?

    Four readings, never collapsed: `yes`; `no (24/117 tasks, 2/18 stories)` - tasks done over tasks
    planned, stories built over stories planned, so a reader sees *how* incomplete; `n/a (no plan)` for
    an agent arm, which has no plan to be complete against; `not recorded` for an arm X whose flag is
    `None` - a journal row without the flag and with no plan on disk to re-derive it from, or a
    record the harness could not read. `None` is "this row cannot say", whatever the trial's status,
    and is never rendered as `no`.
    **Reported, never verified**: the figures are the Developer's own ticks, counted
    (`Metrics.tasks_done` and friends, via `abx_harness.delivery_completion`).
    """
    if trial.arm != PIPELINE_ARM:
        return "n/a (no plan)"
    if trial.complete is None:
        return "not recorded"
    if trial.complete:
        return "yes"
    m = trial.metrics
    return (
        f"no ({_figure(m.tasks_done)}/{m.tasks_planned} tasks, "
        f"{_figure(m.stories_built)}/{m.stories_planned} stories)"
    )


def completion_clause(trial: Trial) -> str:
    """The Conclusion's arm-X completion clause, or `""` when there is nothing *known* to say.

    Drops in immediately after the completion clause (`both completed` / `all three arms completed`),
    leading `; ` included, so the sentence reads *all three arms completed; arm X completed its run but
    built 2 of 18 stories (24 of 117 tasks): not complete, ...* - because "completed" there means the
    run wrote `status.md`, which says nothing of how much the Developer
    built. A complete run reads *arm X completed its run and its plan: 18 of
    18 stories*. **Silent when the flag is `None`**: a flag the record does
    not carry is not a finding for the Conclusion's one quotable sentence - the metrics table's
    `complete` cell already reads `not recorded` for that arm X - and silence keeps a report
    of a row without the flag byte-identical. Empty too for any arm but X and for an arm X
    whose run did not complete (`status != "ok"`): the Conclusion already names that arm as not
    completing, and "completed its run but" would contradict it. Same figures and same `?` rule as
    `complete_cell`.
    """
    if trial.arm != PIPELINE_ARM or trial.status != "ok" or trial.complete is None:
        return ""
    m = trial.metrics
    stories = f"{_figure(m.stories_built)} of {m.stories_planned} stories"
    if trial.complete:
        return f"; arm X completed its run and its plan: {stories}"
    tasks = f"{_figure(m.tasks_done)} of {m.tasks_planned} tasks"
    return f"; arm X completed its run but built {stories} ({tasks}): not complete"


def _one_model_only(trials: Sequence[Trial]) -> bool:
    """True when every model either arm recorded normalises to Claude Opus 5.

    The list-invariance claim depends on this and on nothing else: Bedrock's in-region premium
    is a uniform 1.10x for Opus 5, so a ratio between two arms priced on one list is the same on
    the other. It does **not** generalise - Sonnet 5 is 0.733x its first-party list - so the
    claim is only made after checking, and dropped otherwise.
    """
    seen = {m.canonical_model or m.model_id for trial in trials for m in trial.metrics.usage.models}
    if not seen:
        return False
    return all((rate_card_for(name) or None) is rate_card_for("claude-opus-5") for name in seen)


def _artifact_inventory(artifacts_dir: Path) -> list[str]:
    """Markdown rows for the deliverable and the handoff files, absence as loud as presence.

    Each role runs once,
    so there is one `business_to_sa.md` and one `sa_to_dev.md` per run. Beside them is
    `handoffs/<stem>/invocation-<n>.md`, one file per *extra* firing of
    `BeforeInvocationEvent` on the same node, which is the role's own accumulating conversation
    rather than the upstream handoff. Counting those is the check worth keeping: more than zero is
    not an error, but it is the thing to look at when a role's token count surprises you.

    The run's spec documents are inventoried here too, because in this pipeline they **are** the
    deliverable - `ledger.write_spec_artifact` copies each into this directory beside the handoff
    prompts, and a plan-only run produces nothing else at all.

    `prompt.md` is listed too: it is the run's *input*, the only one of the
    four no role authored, and the one a run refused at the first gate still leaves behind. It is
    listed after
    the three authored documents rather than among them, because `SPEC_ARTIFACTS` is deliberately
    three and joins positionally against the authoring roles.
    """
    if not artifacts_dir.is_dir():
        return ["| _(no artifacts directory - arm X did not reach `new_run`)_ | — | — |"]
    rows = []
    for name in (
        "execution.json",
        "requirements.md",
        "design.md",
        "tasks.md",
        "prompt.md",
        "business_to_sa.md",
        "sa_to_dev.md",
    ):
        path = artifacts_dir / name
        rows.append(
            f"| `{name}` | {'yes' if path.is_file() else '**no**'} "
            f"| {path.stat().st_size if path.is_file() else 0} B |"
        )
    for stem in ("business_to_sa", "sa_to_dev"):
        extra = sorted((artifacts_dir / "handoffs" / stem).glob("invocation-*.md"))
        rows.append(
            f"| `handoffs/{stem}/invocation-*.md` | {len(extra)} file(s) "
            "(re-entries of the same node, not extra handoffs) | — |"
        )

    manifest = artifacts_dir / "developer" / "manifest.json"
    if manifest.is_file():
        try:
            totals = json.loads(manifest.read_text(encoding="utf-8")).get("totals") or {}
            rows.append(
                f"| `developer/<repo>/...` | {totals.get('copied', 0)} file(s) across "
                f"{totals.get('repositories', 0)} repo(s), {totals.get('skipped', 0)} skipped | — |"
            )
        except (OSError, ValueError) as exc:
            rows.append(f"| `developer/manifest.json` | unreadable ({exc}) | — |")
    else:
        rows.append("| `developer/manifest.json` | **no** | — |")
    return rows


def _verified_green_text(item: Mapping[str, Any]) -> str:
    """One `verified_green_by` entry in the repairs cell: the row, what failed in the gate's clean
    copy - tests the patch adds, or suites it adds or changes that could not be run
    (the files named) - and which of the arm's own reports said green."""
    count = int(item.get("failing_added_count") or 0)
    by = ", ".join(str(who) for who in item.get("by") or [])
    if item.get("kind") == "failed_to_run":
        files = ", ".join(f"`{name}`" for name in item.get("failing_added") or [])
        what = (
            f"{count} suite{'' if count == 1 else 's'} the patch adds or changes failed to run "
            f"({files})"
        )
    elif item.get("kind") == "existing_suite_failed_to_run":
        # A suite the patch did not write, broken by what it changed there.
        files = ", ".join(f"`{name}`" for name in item.get("failing_added") or [])
        changed = int(item.get("patch_files_count") or 0)
        what = (
            f"{count} existing suite{'' if count == 1 else 's'} the patch did not write failed "
            f"to run ({files}) over the {changed} file{'' if changed == 1 else 's'} the patch "
            "changed there"
        )
    else:
        what = f"{count} failing test{'' if count == 1 else 's'} the patch adds"
    return f"`{item.get('row')}` — {what}, reported green by {by}"


def _baseline_repairs_cell(trial: Trial) -> str:
    """`<related> / <unrelated> / <incidental>`, the unrelated ids named as the violation they are;
    `not recorded` for `{}`."""
    repairs = trial.baseline_repairs or {}
    if not repairs:
        return "not recorded"
    related = list(repairs.get("related") or [])
    unrelated = list(repairs.get("unrelated") or [])
    incidental = list(repairs.get("incidental") or [])
    text = f"{len(related)} / {len(unrelated)} / {len(incidental)}"
    if unrelated:
        text += " — policy violation: " + ", ".join(f"`{t}`" for t in unrelated)
    reconciliation = repairs.get("reconciliation")
    if isinstance(reconciliation, Mapping):
        # Only when the row carries the record, so a row without it renders byte-identically.
        counts = reconciliation.get("counts") or {}
        matched = int(counts.get("matched") or 0)
        undeclared = int(counts.get("undeclared") or 0)
        text += (
            f" · reconciled: {matched}/{matched + undeclared} declared, {undeclared} undeclared, "
            f"{int(counts.get('declared_not_newly_passing') or 0)} declared not newly passing"
        )
    # The integration pass's new failures outside the gated modules, named; only
    # when the row lists any, so every other row renders byte-identically. A record, not a verdict.
    only = repairs.get("integration_only_failures")
    if isinstance(only, list) and only:
        named = ", ".join(
            f"`{item.get('id')}` ({item.get('module') or 'module unknown'})"
            for item in only
            if isinstance(item, Mapping)
        )
        text += f" · integration-only failures: {len(only)} — {named}"
    # The gate rows failing on tests the patch adds that the arm's own reports
    # said green; only when the row lists any. A record, not a verdict.
    # An entry of `kind: failed_to_run` names files the gate could not run.
    green = repairs.get("verified_green_by")
    if isinstance(green, list) and green:
        named = "; ".join(_verified_green_text(item) for item in green if isinstance(item, Mapping))
        text += f" · gate disagrees with the arm's own reports: {named}"
    return text


#: The gate's tool in a rendered sentence, per toolchain: `Maven` for a Maven corpus, `Node` for a
#: Node corpus. `gate_tool_label`
#: and `gate_image_for` are what the report's gate, sandbox-image, backend and cache rows read, so
#: a Node run's report names no Maven and a Maven run's names no Node.
GATE_TOOL_LABELS: dict[str, str] = {"maven": "Maven", "node": "Node"}


def gate_tool_label(toolchain: str) -> str:
    """`Maven` / `Node` for the run's `Gate.toolchain`; a `ValueError` naming the known toolchains
    for any other word, so a misspelt key fails the render rather than printing an empty label."""
    try:
        return GATE_TOOL_LABELS[toolchain]
    except KeyError:
        known = ", ".join(sorted(GATE_TOOL_LABELS))
        raise ValueError(f"unknown toolchain {toolchain!r}; known: {known}") from None


def gate_image_for(toolchain: str) -> str:
    """The gate's own image for `toolchain` - `MAVEN_IMAGE` / `NODE_IMAGE` - which is also the
    sandbox the harness defaults arm X to (`abx_harness.default_sandbox_image`: one mapping, so the
    report's *the gate's own image* reading and the launch's default cannot disagree)."""
    return default_sandbox_image(toolchain)


def cache_snapshot_cell(record: Mapping[str, Any] | str | None, toolchain: str = "maven") -> str:
    """The configuration-table cell for run-meta's `arm_cache_baseline`:
    `snapshot <digest[:12]> · m2 <files> files, <bytes> bytes, newest <date> · Maven offline`, `unset
    — Maven online`, or *not recorded* for a meta without the key.

    For `toolchain="node"` the cell reads the
    snapshot's `npm` kind and `npm online` - installs stay online - or `unset — npm
    online`; the default is the Maven cell."""
    node = gate_tool_label(toolchain) == "Node"
    if record is None:
        return "_not recorded_ (a run from before 26/09/2026)"
    if not isinstance(record, Mapping):
        if node:
            return "unset — npm online: no snapshot was seeded"
        return "unset — Maven online: no snapshot was seeded"
    digest = str(record.get("digest") or "")
    kinds = record.get("kinds") or {}
    kind = "npm" if node else "m2"
    cache = (kinds.get(kind) or {}) if isinstance(kinds, Mapping) else {}
    files = int(cache.get("files") or 0)
    size = int(cache.get("bytes") or 0)
    newest = record.get("newest_mtime")
    when = (
        datetime.fromtimestamp(float(newest), tz=UTC).strftime("%Y-%m-%d")
        if newest is not None
        else "unknown"
    )
    if node:
        return (
            f"snapshot `{digest[:12]}` · npm {files:,} files, {size:,} bytes, newest {when} · "
            "npm online"
        )
    maven = "offline" if record.get("maven_offline") else "online"
    return (
        f"snapshot `{digest[:12]}` · m2 {files:,} files, {size:,} bytes, newest {when} · "
        f"Maven {maven}"
    )


def backend_row(backend: str | None, toolchain: str = "maven") -> str:
    """The configuration table's `backend` row: one line for the agentcore
    generation, `""` for docker and for a meta without the key.
    The gate runs on the image's `gate_tool_label(toolchain)` - Maven or Node.
    """
    if backend != BACKEND_AGENTCORE:
        return ""
    return (
        "| backend | `agentcore` — every arm an AgentCore Runtime session (2 vCPU/8 GB) over EFS "
        "`/mnt/aa`, the gate in the orchestrator session on the image's "
        f"{gate_tool_label(toolchain)}; a new figure "
        "generation, not poolable with docker-backend rows |"
    )


# --- trials and statistics: the multi-trial block --------------------------------------------
#
# The statistical report, as pure functions over `Sequence[Trial]` + arms. `render_report`
# inserts them as ONE block, `## Trials and statistics`, immediately before `## Artifacts of this
# execution`, and only when an arm holds more than one trial: the sections above it keep reading each
# arm's last row, so a one-trial-per-arm render carries no block. The block's headings are one
# level down (`###`) so it is one section of this report rather than eight.
#
# The numeric helpers are deliberately tiny and deliberately here rather than imported:
# `abx_harness.py` has no markdown or statistics code at all.

#: The em dash for a cell with nothing in it. One character, one meaning: "this was not measured",
#: never zero. Every empty cell in the block is this and not `0`, for the reason the harness refuses
#: to price an unpriceable trial at `$0.00`.
BLANK = "—"

#: The only arm pairs a ratio may be taken over, as `(numerator, denominator)`, with what the
#: quotient is a measurement *of*. Each varies exactly one thing.
#:
#: **`(x, a)` is absent and must stay absent.** Arm A and arm X differ in both grounding and
#: orchestration, so a single multiple over two simultaneous changes attributes neither of them -
#: the column is not rendered in the single-trial sections either. Adding it here would produce a
#: number that looks like the
#: other two and means something no reader could name.
VALID_PAIRS: tuple[tuple[str, str, str], ...] = (
    (SINGLE_AGENT_ARM, NO_LOREKEEPER_ARM, "what the grounding costs"),
    (PIPELINE_ARM, SINGLE_AGENT_ARM, "what the orchestration costs"),
)

#: Below this, an execution is warned and excluded from every statistic in the block. A trial can
#: complete, bill and deliver an empty workspace — a row cheap enough to clear this bar has usually
#: not done
#: the task, and averaging it in pulls every mean and ratio towards a run that did not happen. The
#: rows stay in the journal and the per-trial table; only the statistics refuse them. `trials.json`'s
#: own summary block is deliberately untouched — it is the raw record.
LOW_COST_THRESHOLD_USD: float = harness_config.default("low_cost_threshold_usd")


def _fmt(value: Any, spec: str = ",.0f") -> str:
    """`value` formatted, or `BLANK` when there is nothing to format.

    Never raises: it is called on numbers read back off a journal, where a `null` or a string
    is a shape that occurs, and a report that dies on one cell is worse than one blank cell.
    """
    if value is None:
        return BLANK
    try:
        return format(float(value), spec)
    except TypeError, ValueError:
        return str(value)


def _usd(value: float | None) -> str:
    return BLANK if value is None else f"${value:,.4f}"


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _median(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def _cv_pct(values: Sequence[float]) -> float | None:
    """Coefficient of variation as a percentage, or None below n=2.

    A spread needs at least two observations, and `statistics.stdev` raises below that. Returned
    as None rather than 0.0 for the reason every other absence here is: a zero spread and an
    unmeasurable one are different claims.
    """
    if len(values) < 2:
        return None
    mean = statistics.fmean(values)
    if not mean:
        return None
    return statistics.stdev(values) / mean * 100.0


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    """`numerator / denominator`, or None when the quotient would not be a figure."""
    if numerator is None or not denominator:
        return None
    return numerator / denominator


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """One markdown table. Every row is padded or truncated to the header's width.

    The padding is not cosmetic: a row with a different pipe count renders as broken markdown,
    and every table in the
    block keeps one width per arm count. Doing it here means no caller can get it wrong.
    """
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in rows:
        cells = [str(c) for c in row][: len(head)]
        cells += [BLANK] * (len(head) - len(cells))
        out.append("| " + " | ".join(cells) + " |")
    return out


def _scoreable(trials: Sequence[Trial], arm: str) -> list[Trial]:
    """The rows a figure may be averaged over: this arm's completed, code-writing trials.

    `Trial.scored` - the one predicate `abx_harness.summarise` uses - so the block and
    `trials.json` cannot disagree about which trials were scored: `status == "ok"` drops what did
    not finish, and `implement_code is not False` drops an arm X that planned and wrote nothing.
    """
    return [t for t in trials if t.arm == arm and t.scored]


def _attempted(trials: Sequence[Trial], arm: str) -> list[Trial]:
    return [t for t in trials if t.arm == arm]


def _priced(t: Trial) -> float | None:
    """This trial's modelled Bedrock price, or None when it has no price rather than a zero one.

    **`_trial_cost_usd` alone is not enough here.** That function prices whatever tokens a trial
    recorded, and a trial that recorded *no*
    tokens - a dry run, a `blocked` row, a trial the ceiling prevented, anything that never reached
    a model - prices at a perfectly arithmetic `0.0`, which would print as `$0.0000` in the
    per-trial table of a report whose own header promises that an underivable cell reads `—` and
    never `0`. A trial that never ran did not cost nothing; it has no cost, and the two must not
    look alike.

    So a row with zero billed tokens is **unpriced**, not free. The rule is deliberately not
    conditioned on `status`: a *completed* trial that recorded no tokens has a blind instrument
    rather than a free run, and `—` is the more honest cell for that too.

    A row carrying `bedrock_cost_usd` renders it - the harness priced it at the
    rates it held when the money was spent (`record_bedrock_cost`), which may be the Price List API's
    rather than the static table's, and `pricing_source` says which. A row without the field, or
    one the harness could not price, falls through to the modelled figure.
    The zero test reads the tokens the row was priced over (`pricing_usage`) -
    the ledger harvest on a `role_harvest` row, the row's own usage otherwise.
    None on a partial stream (`_is_estimate`) - whatever the row carries is an
    estimate (`_cost_estimate`), rendered beside the label by `_priced_cell` and summed by nothing.
    """
    if _is_estimate(t):
        return None
    if t.bedrock_cost_usd is not None:
        return t.bedrock_cost_usd
    if pricing_usage(t)[0].billed_tokens <= 0:
        return None
    return _trial_cost_usd(t)


def _priced_cell(t: Trial) -> str:
    """The per-trial table's `Bedrock $` cell: `_usd` over `_priced`, or the
    labelled estimate on a partial stream - `~$<n> (estimate: partial stream, not an aggregate)`."""
    estimate = _cost_estimate(t)
    if estimate is not None:
        return f"~${estimate:,.4f} ({ESTIMATE_LABEL})"
    return _usd(_priced(t))


def _pricing_sources(rows: Sequence[Trial]) -> list[str]:
    """The distinct `pricing_source` values of `rows`, in order, plus the static table's name when
    any row carries none (such a row was priced from it and from nothing else);
    the static table alone when no row says."""
    sources = list(dict.fromkeys(t.pricing_source for t in rows if t.pricing_source))
    if not rows or any(not t.pricing_source for t in rows):
        sources.append(STATIC_TABLE_SOURCE)
    return list(dict.fromkeys(sources))


# The words the block puts beside a pricing basis; a basis not named here - an
# agent arm's own `token_source` - is shown by its name alone.
_PRICING_BASIS_WORDS = {
    PRICING_BASIS_HARVEST: "the ledger harvest",
    PRICING_BASIS_GRAPH: "the `GraphResult`",
    # An agent arm's partial stream - its figure is an estimate and no sum reads it.
    PRICING_BASIS_ESTIMATE: "a partial stream: an estimate, not an aggregate, and in no sum",
    trace_harvest.PRICING_BASIS_TRACE: (
        "the completed model calls in a cut pipeline trial's directory: an estimate, in no sum"
    ),
}


def _pricing_bases(rows: Sequence[Trial]) -> list[str]:
    """The distinct `pricing_basis` values of `rows`, in order of first appearance -
    the sibling of `_pricing_sources`. A row that carries none
    adds nothing: it says nothing, and the note then says nothing about it either."""
    return list(dict.fromkeys(t.pricing_basis for t in rows if t.pricing_basis))


def _pricing_basis_note(pricing_bases: Sequence[str]) -> str:
    """The rate note's basis clause, or `""` when no row names a basis."""
    if not pricing_bases:
        return ""
    named = "; ".join(
        (
            f"`{basis}` ({_PRICING_BASIS_WORDS[basis]})"
            if basis in _PRICING_BASIS_WORDS
            else f"`{basis}`"
        )
        for basis in pricing_bases
    )
    note = (
        f" Counted over: {named} — each row's `pricing_basis` names the tokens it was priced over."
    )
    if PRICING_BASIS_HARVEST in pricing_bases:
        note += (
            " Since 23/09/2026 the `GraphResult` carries the four role Agents only, so an arm-X row "
            "whose ledger harvest outranks its graph is priced over the harvest, which carries the "
            "researcher Agents as well (26/09/2026); the graph-priced figure stays beside it as "
            "`bedrock_cost_usd_graph` in the journal."
        )
    return note


def _bedrock_costs(rows: Sequence[Trial]) -> list[float]:
    """Every row's modelled Bedrock price, dropping the ones that cannot be priced.

    The gap is reported separately rather than filled with zeros - see `_arm_cost_note`. Dropping
    rather than zero-filling also keeps a mean honest: a `$0.0000` in this list would pull every
    average and every ratio towards zero while looking like a measurement.
    """
    return [usd for usd in (_priced(t) for t in rows) if usd is not None]


#: The cell every pooled statistic reads when the rows it would average were seeded from different
#: dependency snapshots: two snapshots are two
#: generations, one more key of the rule this report applies across the arm naming
#: and the invariant-exclusion change. Each row's own figure stays in the journal.
NOT_POOLED = "— (snapshots differ; not pooled)"

#: The per-arm statistics that pool rows, and so read `NOT_POOLED` over mixed snapshots. Counts,
#: totals of events and coverage notes are not means and keep rendering.
_POOLED_METRICS = frozenset(
    {
        "Bedrock $, mean",
        "Bedrock $, median",
        "Bedrock $, min–max",
        "Bedrock $, CV",
        "wall clock, mean",
        "wall clock, CV",
        "billed tokens, mean",
        "cache reads, mean",
        "tool calls, mean",
        "recall, mean",
        "correct recall, mean",
    }
)


def _snapshots(rows: Sequence[Trial]) -> list[str]:
    """The distinct snapshot digests of `rows`, sorted. `""` is "the row does not say" (a journal
    without the field, or a run that seeded no snapshot) and counts as one value, so such rows pool
    with each other and with nothing else."""
    return sorted({t.cache_baseline_digest for t in rows})


def _snapshot_cell(rows: Sequence[Trial]) -> str:
    """`cache snapshot` for one arm: the short digest, `unset` for rows carrying none, and every
    distinct value when the rows disagree - which is what the `NOT_POOLED` cells below point at."""
    if not rows:
        return BLANK
    return " / ".join(f"`{s[:12]}`" if s else "unset" for s in _snapshots(rows))


def _arm_cost_note(rows: Sequence[Trial]) -> str:
    priced = _bedrock_costs(rows)
    missing = len(rows) - len(priced)
    if not rows:
        return "no completed trial"
    if missing:
        return f"{len(priced)} of {len(rows)} priced ({missing} unpriceable, not $0.00)"
    return f"{len(priced)} of {len(rows)} priced"


def _lorekeeper_calls(rows: Sequence[Trial]) -> int:
    return sum(t.metrics.mcp_calls_executed for t in rows)


def _low_cost(t: Trial) -> tuple[float, str] | None:
    """`(figure, basis)` when this trial's cost is under the threshold, else None.

    The figure is the provider-billed `cost_usd` for the agent arms when the stream carried
    one — the actual bill, which is what "cost under a dollar" means — and the modelled Bedrock
    price otherwise, which is the only dollar arm X ever has (`Metrics.cost_usd` is None there
    by design). The basis travels with the figure because the two are not the same claim and
    the block must say which one judged the row.

    A trial with *no* figure on either basis returns None rather than a warning: a row that
    cannot be priced cannot be under a dollar, and it is already reported as unpriceable by
    `_arm_cost_note`, which is a different statement than "cheap".
    """
    reported = t.metrics.cost_usd
    if t.arm in (NO_LOREKEEPER_ARM, SINGLE_AGENT_ARM) and isinstance(reported, (int, float)):
        figure, basis = float(reported), "provider"
    else:
        priced = _priced(t)
        if priced is None:
            return None
        figure, basis = priced, "modelled"
    if figure >= LOW_COST_THRESHOLD_USD:
        return None
    return figure, basis


def _statistical(trials: Sequence[Trial], arm: str) -> list[Trial]:
    """The rows every statistic in the block is computed over.

    `_scoreable` minus the sub-$1 rows: completed, code-writing, and priced at or above the
    threshold on the basis `_low_cost` names. `_scoreable` itself is untouched because it
    mirrors `abx_harness.summarise`'s predicates, which `trials.json` is written with.
    """
    return [t for t in _scoreable(trials, arm) if _low_cost(t) is None]


def _low_cost_explanation(t: Trial) -> str:
    """Why this trial was cheap, from the journal's own record and nothing else.

    Every clause recites a recorded field. When no recorded field is anomalous the sentence
    says so instead of guessing — inventing a failure the journal does not hold would be the
    report doing exactly what the fulfilment invariant forbids the pipeline to do. `turns` and
    `gate_ran` are deliberately not recited: both default to their zero value when unrecorded,
    and this sentence must not read an absence as an event.
    """
    m = t.metrics
    evidence: list[str] = []
    if t.status != "ok":
        why = f": {t.reason}" if t.reason else ""
        evidence.append(f"did not complete (status `{t.status}`{why})")
    if m.tool_calls == 0:
        evidence.append("0 tool calls")
    if m.denied_tool_calls:
        evidence.append(f"{m.denied_tool_calls} denied tool call(s)")
    if m.mcp_calls_failed:
        evidence.append(f"{m.mcp_calls_failed} failed Lorekeeper call(s)")
    if t.arm != NO_LOREKEEPER_ARM and m.mcp_calls_executed == 0:
        evidence.append("0 Lorekeeper calls executed")
    if not evidence:
        return "no recorded failure signal — flagged on cost alone"
    return "; ".join(evidence)


def _low_cost_rows(trials: Sequence[Trial], arms: Sequence[str]) -> list[tuple[Trial, float, str]]:
    """Every warned trial in report order, with the figure and basis that warned it."""
    out: list[tuple[Trial, float, str]] = []
    for arm in arms:
        for t in sorted(_attempted(trials, arm), key=lambda t: t.trial):
            hit = _low_cost(t)
            if hit is not None:
                out.append((t, *hit))
    return out


def _ratio3(value: float | None) -> str:
    """A recall-shaped figure to three places, or `—` for one the journal does not hold."""
    return BLANK if value is None else f"{value:.3f}"


def _unscored(t: Trial, text: str) -> str:
    """Annotate a diff-derived cell of a trial that is not in the statistics.

    The figure stays - a timed-out arm's recall is real evidence about how far it got - and the
    suffix says it entered no mean, ratio or scored count. Render-only, like `_gate_cell`.
    """
    return text if t.scored else f"{text} (unscored: {t.status})"


def _correct_recall_cell(rows: Sequence[Trial]) -> str:
    """Mean `correct_recall` over the rows that recorded one, saying how many did.

    A row without the per-service gate verdict has no `correct_recall`
    and must not read as zero; when every row lacks one the cell is blank with the count, and when
    some do the mean is over those alone and says so.
    """
    if not rows:
        return BLANK
    measured = [t.score.correct_recall for t in rows if t.score.correct_recall is not None]
    coverage = (
        "" if len(measured) == len(rows) else f" (measured for {len(measured)} of {len(rows)})"
    )
    return _ratio3(_mean(measured)) + coverage


def _gate_cell(t: Trial) -> str:
    """`clean`, `not clean`, or `clean (vacuous — no change)`.

    The gate is differential, so a clean verdict over a diff that touched no service it tests
    is not evidence the work was safe — there was nothing for it to regress — and the cell must
    not read identically to a real pass. `not clean` rows are never marked: that verdict already
    claims nothing about the change. Render-only: `Score.no_regressions` and every `gate_passed`
    figure are computed from the score, not from this cell.
    """
    if (t.score.gate_summary or "").startswith("gate: skipped - "):
        # No gate ran over a tree nothing changed.
        return trial_outcome.GATE_CELL_SKIPPED_NO_CHANGE
    if not t.score.no_regressions:
        return "not clean"
    if not t.score.touched:
        return "clean (vacuous — no change)"
    # A clean verdict over part of the change says over how much of it.
    partial = partial_gate_coverage(t)
    if partial is not None:
        return f"clean — verified {partial['verified']} of {partial['changed']}"
    return "clean"


def partial_gate_coverage(trial: Trial) -> dict[str, Any] | None:
    """The row's recorded `gate.coverage` when the gate verified fewer repositories than the arm
    changed, else `None` - a row without the key, a gate of one
    repository, a mono gate and a fully verified change say nothing. Read, never derived: a
    journal keeps the reading it was written with."""
    gate = trial.score.detail.get("gate")
    found = gate.get("coverage") if isinstance(gate, Mapping) else None
    if not isinstance(found, Mapping):
        return None
    changed, verified = found.get("changed"), found.get("verified")
    if not isinstance(changed, int) or not isinstance(verified, int) or verified >= changed:
        return None
    return {
        "changed": changed,
        "verified": verified,
        "unmeasured": [str(n) for n in found.get("unmeasured") or []],
        "no_tests": [str(n) for n in found.get("no_tests") or []],
    }


def _coverage_text(partial: Mapping[str, Any]) -> str:
    """`verified <k> of <n> changed repositories (unmeasured: ...; no tests: ...)`."""
    named = [
        f"{label}: {', '.join(names)}"
        for label, names in (
            ("unmeasured", partial["unmeasured"]),
            ("no tests", partial["no_tests"]),
        )
        if names
    ]
    text = f"verified {partial['verified']} of {partial['changed']} changed repositories"
    return f"{text} ({'; '.join(named)})" if named else text


def gate_coverage_lines(trials: Iterable[Trial]) -> list[str]:
    """One line per trial whose gate verified part of what the arm changed,
    printed under the run's verdict line: `gate coverage: arm <x> verified <k> of <n>
    changed repositories (unmeasured: ...; no tests: ...)` - ` trial <i>` after the arm when the
    arm has more than one row. `[]` when every gate verified all of it. The verdict is not this
    line's to move: a PASS over half of a change must not read like one over all of it."""
    rows = list(trials)
    per_arm: dict[str, int] = {}
    for row in rows:
        per_arm[row.arm] = per_arm.get(row.arm, 0) + 1
    lines: list[str] = []
    for row in rows:
        partial = partial_gate_coverage(row)
        if partial is None:
            continue
        which = f"arm {row.arm}" + (f" trial {row.trial}" if per_arm[row.arm] > 1 else "")
        lines.append(f"gate coverage: {which} {_coverage_text(partial)}")
    return lines


def _ungated_parts(trial: Trial) -> list[str]:
    """The row's `gate.ungated`: the parts whose tests cannot run on the platform."""
    gate = trial.score.detail.get("gate")
    found = gate.get("ungated") if isinstance(gate, Mapping) else None
    return [str(name) for name in found] if isinstance(found, list) else []


def gate_waits(trials: Iterable[Trial]) -> list[tuple[str, int, float, float]]:
    """`(arm, trial, slot wait, queue wait)` of every trial whose gate took a slot: the
    row's `gate.wait_s` and - under `--defer-gates` - `gate.queued_s`."""
    waits: list[tuple[str, int, float, float]] = []
    for trial in trials:
        gate = trial.score.detail.get("gate")
        if not isinstance(gate, Mapping) or not isinstance(gate.get("wait_s"), (int, float)):
            continue
        queued = gate.get("queued_s")
        waits.append(
            (
                trial.arm,
                trial.trial,
                float(gate["wait_s"]),
                float(queued) if isinstance(queued, (int, float)) else 0.0,
            )
        )
    return waits


def _gate_wait_of(trials: Iterable[Trial]) -> dict[str, Any]:
    rows = list(trials)
    widths = [
        gate["width"]
        for t in rows
        if isinstance(gate := t.score.detail.get("gate"), Mapping)
        and isinstance(gate.get("width"), int)
    ]
    return gate_wait_record(gate_waits(rows), width=widths[-1] if widths else None)


def record_gate_wait(run_dir: Path, trials: Iterable[Trial]) -> dict[str, Any] | None:
    """`run-meta.json` -> `gate_wait` at harness exit: what gates in sequence
    cost the run - per trial the seconds between its arm's end and its gate's start, their sum,
    the width - printed as one line. Never fatal; `None` when it could not be written."""
    try:
        record = _gate_wait_of(trials)
        write_run_meta(run_dir, {"gate_wait": record})
        print(gate_wait_line(record), file=sys.stderr)
        return record
    except Exception as exc:  # noqa: BLE001 - bookkeeping never costs the run
        print(f"run-meta: gate wait not recorded ({exc!r})", file=sys.stderr)
        return None


def gate_wait_row(trials: Iterable[Trial]) -> str:
    """The report's `gate wait` row, under `gate runtime`."""
    return (
        f"| gate wait | {gate_wait_text(_gate_wait_of(trials))} — the time trials waited between "
        "their arm's end and their gate's start; `--gate-width` and `--defer-gates` are the "
        "operator's |"
    )


def _per_trial_section(trials: Sequence[Trial], arms: Sequence[str]) -> list[str]:
    lines = ["### Per trial, as journalled", ""]
    head = [
        "trial",
        "status",
        "wall",
        "Bedrock $",
        "reported $",
        "billed tokens",
        "cache reads",
        "tool calls",
        "denied",
        "LK calls",
        "turns",
        "gate",
        "invariant",
        "recall",
        "correct recall",
        "overreach",
        "warning",
    ]
    rows: list[list[str]] = []
    for arm in arms:
        for t in sorted(_attempted(trials, arm), key=lambda t: t.trial):
            # The tokens the cost cell beside them was priced over.
            u, _basis = pricing_usage(t)
            reported = t.metrics.cost_usd
            rows.append(
                [
                    f"`{arm}{t.trial}`",
                    trial_outcome.status_cell(t),
                    wall_clock_text(t.metrics.wall_clock_s, blank=BLANK),
                    _priced_cell(t),
                    _usd(reported) if isinstance(reported, (int, float)) else BLANK,
                    _fmt(u.billed_tokens),
                    _fmt(u.cache_read_tokens),
                    _fmt(t.metrics.tool_calls),
                    # `None` is a journal that cannot say, so the cell is `—` and never `0` -
                    # the block's own rule, and the reason `Metrics.denied_tool_calls` is
                    # three-valued.
                    _fmt(t.metrics.denied_tool_calls),
                    # Named as a structural zero for arm A rather than shown as an observation.
                    (
                        "0 (structural)"
                        if arm == NO_LOREKEEPER_ARM
                        else _fmt(t.metrics.mcp_calls_executed)
                    ),
                    _fmt(t.metrics.turns),
                    _gate_cell(t),
                    BLANK if t.score.invariant_held is None else str(t.score.invariant_held),
                    # Diff-derived, so present on an unscored row too - and marked there.
                    trial_outcome.recall_cell(t.score, _unscored(t, _ratio3(t.score.recall))),
                    _unscored(t, _ratio3(t.score.correct_recall)),
                    _unscored(t, str(t.score.overreach_count)),
                    "WARN (< $1.00)" if _low_cost(t) is not None else BLANK,
                ]
            )
    lines += _table(head, rows) if rows else ["*No trial was journalled.*"]
    lines.append("")
    # The parts no arm is judged on, per trial - only when there is one.
    ungated = [
        f"`{arm}{t.trial}` {', '.join(str(name) for name in found)}"
        for arm in arms
        for t in sorted(_attempted(trials, arm), key=lambda t: t.trial)
        if (found := _ungated_parts(t))
    ]
    if ungated:
        lines += [
            (
                "> **Ungated parts** (tests that cannot run on this platform; no arm is judged "
                f"on them): {' · '.join(ungated)}"
            ),
            "",
        ]
    # A gate that verified part of a change, per trial - only when there is one.
    covered = [
        f"`{arm}{t.trial}` {_coverage_text(partial)}"
        for arm in arms
        for t in sorted(_attempted(trials, arm), key=lambda t: t.trial)
        if (partial := partial_gate_coverage(t)) is not None
    ]
    if covered:
        lines += [
            (
                f"> **Gate coverage:** {' · '.join(covered)} — the gate's totals and its verdict "
                "speak for the verified repositories only."
            ),
            "",
        ]
    # The verdict's reason when a row's change regressed - only then.
    regressed = regression_note(
        t for arm in arms for t in sorted(_attempted(trials, arm), key=lambda t: t.trial)
    )
    if regressed:
        lines += [regressed, ""]
    # A pipeline row whose test preflight failed - only when there is one.
    preflight_note = preflight_failure_note(
        t for arm in arms for t in sorted(_attempted(trials, arm), key=lambda t: t.trial)
    )
    if preflight_note:
        lines += [preflight_note, ""]
    # The footnote travels with the marker, and only with it: a report with no vacuous
    # cell owes the reader nothing about one.
    if any(
        t.score.no_regressions and not t.score.touched
        for arm in arms
        for t in _attempted(trials, arm)
    ):
        lines += [
            (
                "> **A `clean (vacuous — no change)` cell means the diff touched no service the "
                "gate tests**, so there was nothing to regress and the verdict is not evidence "
                "the work was safe. The comparison catalogue's reading rule applies: \"'gate "
                "clean' on an empty diff is vacuous, so always read the gate beside `touched` "
                'and the diff."'
            ),
            "",
        ]
    # A False invariant whose journalled evidence is unexpected top-level entries is
    # the catalogue's known confound - arm X's own root-level documents -
    # and the evidence must reach the reader beside the cell rather than stay in the journal.
    # A journal keeps its False (the diff was captured at run time); this explains
    # it without moving it.
    polluted = [
        (t, dirs)
        for arm in arms
        for t in sorted(_attempted(trials, arm), key=lambda t: t.trial)
        if t.score.invariant_held is False
        and isinstance(dirs := t.score.detail.get("unexpected_top_level_dirs"), list)
        and dirs
    ]
    if polluted:
        recital = "; ".join(
            f"`{t.arm}{t.trial}`: " + ", ".join(f"`{d}`" for d in dirs) for t, dirs in polluted
        )
        lines += [
            (
                f"> **A `False` invariant cell above recorded unexpected top-level entries** "
                f"({recital}). The catalogue's reading rule applies: check "
                "`unexpected_top_level_dirs` before reading `invariant_held: false` as a "
                "failure - before 2026-08-28 arm X's own root-level documents landed in its "
                "diff and failed `no_new_service`; runs since exclude them at capture (the "
                "disclosure table names which)."
            ),
            "",
        ]
    # A scored row's denials must be readable where the figures are, not only inside a sub-$1
    # explanation: both agent arms hold blanket `Bash`, so a denial is the permission
    # layer reshaping a trial the statistics still use. Scored rows only - a warned row already
    # recites its denials in *Low-cost warnings*, and an unrecorded count is not a recorded
    # denial. Annotation, not a statistic: no mean, median, CV, ratio or scored count reads
    # `denied_tool_calls`, and the named rows stay in all of them.
    denied = [
        f"`{t.arm}{t.trial}`"
        for arm in arms
        for t in sorted(_statistical(trials, arm), key=lambda t: t.trial)
        if (t.metrics.denied_tool_calls or 0) > 0
    ]
    if denied:
        lines += [
            (
                f"> **{len(denied)} scored trial(s) recorded permission denial(s)** "
                f"({', '.join(denied)}). The comparison catalogue's reading rule applies: "
                '"Read `denied_tool_calls` before quoting any figure: non-zero means the arm '
                'worked in a smaller sandbox than the surrounding prose implies." The rows '
                "stay in every statistic; nothing here is filtered on denials."
            ),
            "",
        ]
    return lines


def _trial_notes(t: Trial) -> list[tuple[str, str]]:
    """`(service, note)` pairs a trial recorded under `Score.detail[OVERREACH_NOTES]`, sorted."""
    notes = t.score.detail.get(OVERREACH_NOTES)
    if not isinstance(notes, dict):
        return []
    return sorted((str(k), str(v)) for k, v in notes.items())


def _overreach_notes_section(trials: Sequence[Trial], arms: Sequence[str]) -> list[str]:
    """One note per service an arm changed outside the task's reference set.

    The `overreach` column above is the count; this is the reading. Each note is two sentences at
    most: what changed, from the diff and the gate, and why, from the arm's own account - a
    transcript sentence for arms A/B, a plan task title for arm X - which is quoted, labelled and
    unverified. Annotation only: no statistic reads a note.
    """
    lines = [
        "### Overreach notes",
        "",
        (
            "A service changed outside `expect_touched` does not lower `recall`; it is counted in "
            "`overreach` above and described here. Each note is at most two sentences: *what* "
            "changed (files and lines from the diff, and the gate's verdict for that service) and "
            "*why* - the arm's own account, quoted and unverified: the transcript sentence before its "
            "first edit there for arms A/B, the first plan task naming it for arm X, or a statement "
            "that no rationale was recorded."
        ),
        "",
    ]
    entries = [
        f"- `{t.arm}{t.trial}` `{service}` — {note}"
        for arm in arms
        for t in sorted(_attempted(trials, arm), key=lambda t: t.trial)
        for service, note in _trial_notes(t)
    ]
    if not entries:
        return lines + ["*No trial touched a service outside the reference set.*", ""]
    return lines + entries + [""]


def _low_cost_section(trials: Sequence[Trial], arms: Sequence[str]) -> list[str]:
    lines = [
        "### Low-cost warnings",
        "",
        (
            f"Any execution costing under ${LOW_COST_THRESHOLD_USD:.2f} — the provider-billed "
            "`cost_usd` for arms A/B when the stream carried one, the modelled Bedrock price "
            "otherwise — is marked `WARN` and **excluded from every statistic in this block**: "
            "every mean, median, CV, ratio and scored count. A trial that cheap has usually not "
            "done the task, and averaging it in pulls every figure towards a run that did not "
            "happen. The rows stay in the journal and the per-trial table; `trials.json`'s own "
            "summary block is the raw record and stays unfiltered."
        ),
        "",
    ]
    flagged = _low_cost_rows(trials, arms)
    if not flagged:
        lines += [
            f"*No trial priced under ${LOW_COST_THRESHOLD_USD:.2f}; nothing is excluded.*",
            "",
        ]
        return lines
    for t, figure, basis in flagged:
        lines.append(
            f"- **WARN** `{t.arm}{t.trial}`: {_usd(figure)} ({basis}, under "
            f"${LOW_COST_THRESHOLD_USD:.2f}) — {_low_cost_explanation(t)}"
        )
    lines.append("")
    for arm in arms:
        scored, kept = _scoreable(trials, arm), _statistical(trials, arm)
        if len(scored) != len(kept):
            lines.append(
                f"- statistics for {ARM_LABELS.get(arm, arm)} use {len(kept)} of "
                f"{len(scored)} completed code-writing trial(s); "
                f"{len(scored) - len(kept)} excluded for cost under $1.00"
            )
    lines.append("")
    return lines


def _aggregate_section(trials: Sequence[Trial], arms: Sequence[str]) -> list[str]:
    lines = [
        "### Aggregates, over each arm's completed code-writing trials costing $1.00 or more",
        "",
    ]
    head = [""] + [ARM_LABELS.get(a, a) for a in arms]
    # Every cell is a function of `(rows, arm)`. Most ignore the arm and say so with `_arm`;
    # one needs it, because arm A's Lorekeeper count is a structural zero rather than an
    # observation and the cell has to be able to say which. A uniform signature is what stops
    # that one entry needing a special case at the call site.
    metrics: list[tuple[str, Any]] = [
        ("trials scored", lambda rows, _arm: str(len(rows))),
        # Which dependency snapshot(s) seeded these rows; more than one and
        # every pooled statistic below reads `NOT_POOLED`.
        ("cache snapshot", lambda rows, _arm: _snapshot_cell(rows)),
        # `rows` is already the filtered set, so the excluded count has to reach past it to
        # `_scoreable`; showing it beside `trials scored` keeps the arithmetic on the page.
        (
            "excluded, cost < $1.00",
            lambda rows, arm: str(len(_scoreable(trials, arm)) - len(rows)),
        ),
        ("pricing coverage", lambda rows, _arm: _arm_cost_note(rows)),
        (
            "Bedrock $, mean",
            lambda rows, _arm: _usd(_mean(_bedrock_costs(rows))),
        ),
        (
            "Bedrock $, median",
            lambda rows, _arm: _usd(_median(_bedrock_costs(rows))),
        ),
        (
            "Bedrock $, min–max",
            lambda rows, _arm: (
                f"{_usd(min(c))}–{_usd(max(c))}" if (c := _bedrock_costs(rows)) else BLANK
            ),
        ),
        (
            "Bedrock $, CV",
            lambda rows, _arm: (
                f"{v:.1f}%" if (v := _cv_pct(_bedrock_costs(rows))) is not None else BLANK
            ),
        ),
        (
            "wall clock, mean",
            lambda rows, _arm: wall_clock_text(
                _mean([t.metrics.wall_clock_s for t in rows]), blank=BLANK
            ),
        ),
        (
            "wall clock, CV",
            lambda rows, _arm: (
                f"{v:.1f}%"
                if (v := _cv_pct([t.metrics.wall_clock_s for t in rows])) is not None
                else BLANK
            ),
        ),
        (
            "billed tokens, mean",
            lambda rows, _arm: _fmt(
                _mean([float(pricing_usage(t)[0].billed_tokens) for t in rows])
            ),
        ),
        (
            "cache reads, mean",
            lambda rows, _arm: _fmt(
                _mean([float(t.metrics.usage.cache_read_tokens) for t in rows])
            ),
        ),
        (
            "tool calls, mean",
            lambda rows, _arm: _fmt(_mean([float(t.metrics.tool_calls) for t in rows]), ",.1f"),
        ),
        # Keyed on the arm, not just the rows, so arm A's cell can say what it is. A bare `0`
        # here beside a footnote calling it structural makes the reader do the join.
        (
            "Lorekeeper calls, total",
            lambda rows, arm: (
                "0 (structural)"
                if arm == NO_LOREKEEPER_ARM
                else _fmt(float(_lorekeeper_calls(rows)))
            ),
        ),
        (
            "gate clean",
            lambda rows, _arm: (
                f"{sum(1 for t in rows if t.score.no_regressions)}/{len(rows)}" if rows else BLANK
            ),
        ),
        (
            "invariant held",
            lambda rows, _arm: (
                f"{sum(1 for t in rows if t.score.invariant_held)}/{len(held)}"
                if (held := [t for t in rows if t.score.invariant_held is not None])
                else BLANK
            ),
        ),
        # The three diff-derived figures, over the same scored rows as everything above -
        # an unscored trial's recall never reaches a mean. `_mean([])` is None, so no rows is `—`.
        (
            "recall, mean",
            lambda rows, _arm: _ratio3(
                _mean([t.score.recall for t in rows if t.score.recall is not None])
            ),
        ),
        ("correct recall, mean", lambda rows, _arm: _correct_recall_cell(rows)),
        (
            "overreach services, total",
            lambda rows, _arm: str(sum(t.score.overreach_count for t in rows)) if rows else BLANK,
        ),
    ]
    per_arm = {arm: _statistical(trials, arm) for arm in arms}
    rows = [
        [label]
        + [
            (
                NOT_POOLED
                if label in _POOLED_METRICS and len(_snapshots(per_arm[arm])) > 1
                else fn(per_arm[arm], arm)
            )
            for arm in arms
        ]
        for label, fn in metrics
    ]
    lines += _table(head, rows)
    ambiguity = (
        "**`Lorekeeper calls, total` for arm A is a structural zero, not a measurement** — it is "
        "granted no MCP server. For arm B a zero is an observation, and an ambiguous one: the "
        "arm may have ignored the server, or the server may never have connected."
    )
    # The resolution renders only when the ambiguous zero is on display: arm B in the
    # tables, with scored rows, none of which executed a Lorekeeper call.
    b_rows = per_arm.get(SINGLE_AGENT_ARM) or []
    if b_rows and _lorekeeper_calls(b_rows) == 0:
        ambiguity += " " + _grounded_zero_resolution(b_rows)
    else:
        ambiguity += " These tables cannot separate those two."
    lines += ["", ambiguity, ""]
    lines += [
        (
            "**`correct recall` counts a touched reference service only when the gate compiled it "
            "and found no regression in it** - the gate's own differential claim per service "
            "(`by_service`, recorded since 17/09/2026), not a claim that the feature works; nothing "
            "in this harness verifies that. `recall` beside it is the touch count. A row recorded "
            "before the per-service verdict existed has no `correct recall` and reads `—`, never 0."
        ),
        "",
    ]
    return lines


def _grounded_zero_resolution(rows: Sequence[Trial]) -> str:
    """Which of the zero's two readings this run's own record supports.

    `Metrics.mcp_tools_advertised` is parsed from each stream's init event — what the CLI
    actually offered, not what was configured. Rows without the field load as `None` and
    must not read as either verdict, so a run of such rows stays honestly
    unresolved, and mixed or partly-unrecorded rows are recited per trial rather than averaged
    into a verdict.
    """
    advertised = {t.metrics.mcp_tools_advertised for t in rows}
    recorded = [v for v in advertised if v is not None]
    if not recorded:
        return (
            "This run's rows predate the tool-advertisement record (2026-08-28), so its journal "
            "cannot separate those two either."
        )
    if len(recorded) == len(advertised) and all(v > 0 for v in recorded):
        counts = ", ".join(str(v) for v in sorted(set(recorded)))
        return (
            f"This run's journal can separate them: the stream advertised {counts} Lorekeeper "
            "tool(s), so the server connected and the arm ignored it."
        )
    if advertised == {0}:
        return (
            "This run's journal can separate them: the stream advertised 0 Lorekeeper tools, "
            "so the server never connected."
        )
    per_trial = ", ".join(
        f"`{t.arm}{t.trial}` advertised "
        + (BLANK if t.metrics.mcp_tools_advertised is None else str(t.metrics.mcp_tools_advertised))
        for t in sorted(rows, key=lambda t: t.trial)
    )
    return f"This run's rows disagree or are partly unrecorded — {per_trial}."


def _ratio_section(trials: Sequence[Trial], arms: Sequence[str]) -> list[str]:
    lines = [
        "### The two ratios, and why there is no third",
        "",
        (
            "Each varies **one** thing. `X ÷ A` is not printed at any point in this report: arm A "
            "and arm X differ in both grounding and orchestration, and one multiple over two "
            "simultaneous changes attributes neither of them."
        ),
        "",
    ]
    head = ["pair", "measures", "Bedrock $", "wall clock", "billed tokens", "status"]
    rows: list[list[str]] = []
    for num, den, meaning in VALID_PAIRS:
        label = f"{ARM_LABELS.get(num, num)} ÷ {ARM_LABELS.get(den, den)}"
        if num not in arms or den not in arms:
            rows.append([label, meaning, BLANK, BLANK, BLANK, "one of the two arms did not run"])
            continue
        if not _scoreable(trials, num) or not _scoreable(trials, den):
            rows.append(
                [label, meaning, BLANK, BLANK, BLANK, "an arm completed no scoreable trial"]
            )
            continue
        n_rows, d_rows = _statistical(trials, num), _statistical(trials, den)
        # Completed trials existed, but the low-cost rule removed every one of an arm's: the
        # quotient would divide by a set of runs the block just refused to average.
        if not n_rows or not d_rows:
            rows.append(
                [
                    label,
                    meaning,
                    BLANK,
                    BLANK,
                    BLANK,
                    (
                        "an arm has no trial in the statistics — every completed trial "
                        "was excluded for cost under $1.00"
                    ),
                ]
            )
            continue
        # Two snapshots across the pair - within an arm or between the two - are two generations,
        # and a quotient over them measures the snapshots, not the arms.
        snapshots = sorted(set(_snapshots(n_rows)) | set(_snapshots(d_rows)))
        if len(snapshots) > 1:
            named = ", ".join(s[:12] or "unset" for s in snapshots)
            rows.append(
                [label, meaning, BLANK, BLANK, BLANK, f"snapshots differ ({named}); not pooled"]
            )
            continue
        # The grounding pair is void when arm B never called Lorekeeper: then both sides are
        # ungrounded runs and the quotient is not a measurement of what grounding costs.
        void = ""
        if (num, den) == (SINGLE_AGENT_ARM, NO_LOREKEEPER_ARM) and not _lorekeeper_calls(n_rows):
            void = (
                "**not a grounding figure on this run** — arm B executed 0 Lorekeeper calls, so "
                "this pair is two ungrounded runs"
            )
        cost = _ratio(_mean(_bedrock_costs(n_rows)), _mean(_bedrock_costs(d_rows)))
        wall = _ratio(
            _mean([t.metrics.wall_clock_s for t in n_rows]),
            _mean([t.metrics.wall_clock_s for t in d_rows]),
        )
        tokens = _ratio(
            _mean([float(pricing_usage(t)[0].billed_tokens) for t in n_rows]),
            _mean([float(pricing_usage(t)[0].billed_tokens) for t in d_rows]),
        )
        rows.append(
            [
                label,
                meaning,
                BLANK if cost is None else f"{cost:.2f}×",
                BLANK if wall is None else f"{wall:.2f}×",
                BLANK if tokens is None else f"{tokens:.2f}×",
                void or f"means of {len(n_rows)} and {len(d_rows)} scored trials",
            ]
        )
    lines += _table(head, rows)
    # The noise sentence recites the run's own scored counts rather than a design's.
    # Below two scored trials an arm has no spread for any screening rule
    # to use, and the sentence must say that instead of citing a CV that is not there.
    counts = {arm: len(_statistical(trials, arm)) for arm in arms}
    recital = ", ".join(f"{ARM_LABELS.get(a, a)} {n}" for a, n in counts.items())
    if any(n < 2 for n in counts.values()):
        noise = (
            f"Scored trials per arm: {recital}. An arm below two scored trials has **no measured "
            f"spread** (its `CV` cells above read `{BLANK}`), so no multiple involving it is "
            "distinguishable from trial-to-trial noise — a single-trial ratio is a point "
            "estimate of one execution, not an effect."
        )
    else:
        noise = (
            f"Scored trials per arm: {recital}. An arm-to-arm difference below roughly the arms' "
            "own CV is not distinguishable from trial-to-trial noise — read the `CV` rows in "
            "*Aggregates* before reading any multiple here."
        )
    lines += [
        "",
        (
            "**Every ratio above is a ratio of means, never of medians**, and it is a ratio of "
            "*modelled* prices on one price list. " + noise
        ),
        "",
    ]
    return lines


def _status_section(
    trials: Sequence[Trial], arms: Sequence[str], summary: Mapping[str, Any]
) -> list[str]:
    lines = ["### Statuses, and what the unscored trials cost", ""]
    head = [
        "arm",
        "attempted",
        "scored",
        "ok",
        "blocked",
        "error",
        "timeout",
        HALTED_STATUS,
        BUDGET_STOPPED_STATUS,
        GRAPH_NOT_COMPLETED_STATUS,
    ]
    rows: list[list[str]] = []
    for arm in arms:
        attempted = _attempted(trials, arm)
        by_status: dict[str, int] = {}
        for t in attempted:
            by_status[t.status] = by_status.get(t.status, 0) + 1
        rows.append(
            [ARM_LABELS.get(arm, arm), str(len(attempted)), str(len(_scoreable(trials, arm)))]
            + [str(by_status.get(s, 0)) for s in head[3:]]
        )
    lines += _table(head, rows)
    lines.append("")
    # Money spent by trials nothing could score, reported outside every ratio above.
    notes: list[str] = []
    for arm in arms:
        block = summary.get(arm) or {}
        unscored = block.get("unscored_spend") if isinstance(block, dict) else None
        if unscored:
            notes.append(
                f"- **{ARM_LABELS.get(arm, arm)}**: {unscored.get('with_tokens')} of "
                f"{unscored.get('n')} unscored trial(s) recovered tokens — "
                f"{_fmt(unscored.get('billed_tokens_total'))} billed, sources "
                f"{unscored.get('token_sources')}. Real spend that bought no scoreable result, "
                f"and deliberately outside every figure above."
            )
    if notes:
        lines += ["**Spend by trials nothing could score:**", "", *notes, ""]
    return lines


def _owed_section(arms: Sequence[str]) -> list[str]:
    return [
        "### What this report does not establish, and what a human still owes it",
        "",
        (
            "Generated sections stop at what the journal can prove. The following were in the "
            "human-kept cumulative report (the document `ABX_REPORT.md` named until 17/09/2026) "
            "and are **not** produced here, because producing them would mean inventing them:"
        ),
        "",
        (
            "- **A verdict against the pre-registered hypothesis.** The task's stance is recorded "
            "with the task; whether this run met it is a judgement, not a derivation."
        ),
        (
            "- **A defect list.** Every row in the cumulative report's is something a person "
            "noticed while reading a run. Nothing here can enumerate them."
        ),
        "- **A noise floor.** Spread is reported per arm per task above; screening one arm's "
        "difference against another arm's CV would calibrate against work that arm did not do. "
        + (
            "For arm A, a floor exists only where this report's own `CV` rows supply one."
            if NO_LOREKEEPER_ARM in arms
            else ""
        ),
        "- **An invoice.** No figure here is billed spend.",
        (
            "- **Any claim that a requirement was met.** The gate compiles and runs tests; nothing "
            "in this pipeline verifies fulfilment, and a ticked task is a self-report."
        ),
        "",
        (
            "**Do not pool this generation with any other.** Arm-to-arm figures are internal to one "
            "run of one task at one pin under one configuration. A delta against another generation "
            "measures the instrument as much as the behaviour — the rule the cumulative "
            "report states for its own two reference points."
        ),
        "",
    ]


def _gate_clean_reading(
    rows: Sequence[Trial], started_at: float | None, toolchain: str
) -> str | None:
    """Which gate-clean reading `rows` use (`node_gate.gate_clean_reading`):
    by each row's own gate start, else the run's start. `None` for a single-tree gate - only
    the many-part gate has two readings - and for rows with no readable moment."""
    if toolchain != "node":
        return None
    return node_gate.gate_clean_reading(
        node_gate.row_gate_moments(
            [{"score": {"detail": t.score.detail}} for t in rows], started_at
        )
    )


def gate_clean_reading_lines(
    rows: Sequence[Trial], *, started_at: float | None, toolchain: str
) -> list[str]:
    """The note under the per-trial table when its gate-clean cells do not use the current
    reading - every row gated under the earlier one, or rows under both; `[]` otherwise."""
    reading = _gate_clean_reading(rows, started_at, toolchain)
    note = node_gate.gate_clean_reading_note(reading)
    if not note:
        return []
    return [f"> **Gate-clean reading: {reading}.** {note[0].upper()}{note[1:]}.", ""]


def gate_clean_reading_line(
    rows: Sequence[Trial], *, started_at: float | None, toolchain: str
) -> str:
    """The same fact as one stderr line (and one deviation) for a re-render; `""` when the run's
    gate-clean cells use the current reading."""
    reading = _gate_clean_reading(rows, started_at, toolchain)
    note = node_gate.gate_clean_reading_note(reading)
    if not note:
        return ""
    if reading == node_gate.READING_EARLIER:
        return "gate clean: " + note.replace(
            "these gate-clean cells use", "this run's cells use", 1
        )
    return f"gate clean: {note}"


def single_trial_gate_clean_lines(
    trials: Mapping[str, Sequence[Trial]], *, started_at: float | None, toolchain: str
) -> list[str]:
    """`gate_clean_reading_lines` for a report of one trial per arm, under
    its gate table: a single-trial report gated under the earlier reading - or with
    arms gated under both - says so there. `[]` when an arm holds more than one trial
    (`_statistics_block` prints the note, once)."""
    if max((len(rows) for rows in trials.values()), default=0) > 1:
        return []
    rows = [t for held in trials.values() for t in held if t is not None]
    return gate_clean_reading_lines(rows, started_at=started_at, toolchain=toolchain)


def _statistics_block(
    trials: Mapping[str, Sequence[Trial]],
    arms: Sequence[str],
    ceiling: CostCeiling | None,
    *,
    started_at: float | None = None,
    toolchain: str = "maven",
) -> list[str]:
    """`## Trials and statistics`: the statistics sections, over every journalled trial.

    Pure. `render_report` calls it only when an arm holds more than one trial; the single-trial
    sections above it show each arm's **last** row and the block opens by saying so. The arms shown
    are the reported `arms` plus any arm whose rows `trials` holds, in `ARM_ORDER` - the sections
    above already show every arm with a row, and a block that dropped one of them would disagree with
    them (a resumed journal re-rendered under a narrower recorded `arms` is where that happens).
    `ceiling` is the run's arm-X `CostCeiling`, handed to `summarise` for the status section's
    unscored-spend notes; `None` on a re-render, which has no record of it.
    """
    shown = tuple(a for a in ARM_ORDER if a in arms or trials.get(a))
    rows = [t for arm in shown for t in trials.get(arm, ())]
    counts = ", ".join(f"{ARM_LABELS.get(arm, arm)} {len(trials.get(arm, ()))}" for arm in shown)
    rates = "; ".join(f"`{s}`" for s in _pricing_sources(rows)) or f"`{STATIC_TABLE_SOURCE}`"
    lines = [
        "## Trials and statistics",
        "",
        (
            f"Trials per arm: {counts}. **The sections above show each arm's last trial**; the "
            "tables below hold every trial this run directory journalled and the statistics over "
            f"them, as `{RETIRED_STATISTICS_FILE}` rendered them until 31/10/2026. Where a number "
            "could not "
            f"be derived the cell reads `{BLANK}`, never `0` — an unmeasured quantity and a measured "
            "zero are different claims."
        ),
        "",
        (
            "> **Modelled, not billed.** Every dollar figure in the `Bedrock $` columns is a "
            "`us-east-1` in-region list price computed over recorded token counts; it is not an "
            f"invoice. Rates: {rates} — each row's `pricing_source` names the list that priced it "
            "(26/09/2026: the Price List API when the harness reached it, the static table "
            f"otherwise).{_pricing_basis_note(_pricing_bases(rows))} The `reported $` column is the "
            "agent CLI's own `total_cost_usd`, computed on Anthropic's **first-party** list even when "
            "the traffic goes to Bedrock, so the two columns are on two price lists and only the "
            "`Bedrock $` one is comparable across arms."
        ),
        "",
    ]
    lines += _per_trial_section(rows, shown)
    # Which gate-clean reading those cells use, when it is not the current one.
    lines += gate_clean_reading_lines(rows, started_at=started_at, toolchain=toolchain)
    lines += _overreach_notes_section(rows, shown)
    lines += _low_cost_section(rows, shown)
    lines += _aggregate_section(rows, shown)
    lines += _ratio_section(rows, shown)
    lines += _status_section(rows, shown, summarise(rows, ceiling=ceiling))
    lines += _owed_section(shown)
    return lines


def _corpus_pin(corpus: Corpus) -> str:
    """The corpus's pin as the configuration table and the footer print it: `name @ sha (branch b)`
    for a mono corpus and, for a polyrepo corpus,
    the member count and the file that holds the per-repository shas, since one sha and one
    branch name nothing there."""
    if corpus.kind == "polyrepo":
        return (
            f"`{corpus.name}` — {len(corpus.members)} repositories pinned by sha "
            f"(`{pin_document_name(corpus.name)}`)"
        )
    return f"`{corpus.name}` @ `{corpus.pinned_sha}` (branch `{corpus.branch}`)"


def row_trial(trial: Trial | None) -> int:
    """The trial number a row's files were written under: the row's own
    `trial`; 1 for no row and for a row that carries none."""
    number = getattr(trial, "trial", None)
    return number if isinstance(number, int) and not isinstance(number, bool) and number > 0 else 1


def patch_census(run_dir: Path, trial: Trial | None) -> tuple[int, int]:
    """`(files in the row's patch, of which build output)`, or `(0, 0)` if it cannot be read.

    The patch is the ROW's: `diff-<disk_arm>-<the row's trial>.patch`, so on a run of several
    trials the
    arm's last row - the one every section reads - is counted against its own trial's patch."""
    if trial is None:
        return (0, 0)
    try:
        patch = (
            (run_dir / f"diff-{trial.disk_arm}-{row_trial(trial)}.patch")
            .read_text(errors="replace", encoding="utf-8")
            .splitlines()
        )
    except OSError:
        return (0, 0)
    headers = [line for line in patch if line.startswith("+++ ")]
    return (len(headers), sum(1 for line in headers if "/target/" in line))


def sources_files(run_dir: Path, latest: Mapping[str, Trial | None]) -> str:
    """The patches and the grounded agent's stream the report's sources line names: the
    files of the rows it rendered - each arm's last. One trial number across the rendered rows
    (always so on a run of one trial per arm) is the pattern
    `diff-*-<n>.patch` and `stream-b-<n>.jsonl`; rows of different trials name each patch."""
    rows = [row for row in latest.values() if row is not None]
    numbers = {row_trial(row) for row in rows}
    stream = f"`{run_dir}/stream-b-{row_trial(latest.get('b'))}.jsonl`"
    if len(numbers) <= 1:
        number = next(iter(numbers), 1)
        return f"`{run_dir}/diff-*-{number}.patch`, {stream}"
    patches = ", ".join(
        f"`{run_dir}/diff-{row.disk_arm}-{row_trial(row)}.patch`"
        for row in sorted(rows, key=lambda row: row.disk_arm)
    )
    return f"{patches}, {stream}"


def render_report(
    *,
    task: Task,
    corpus: Corpus,
    trials: Mapping[str, Sequence[Trial]],
    gate: Gate,
    model: str | None,
    layout: str,
    run_id: str,
    run_dir: Path,
    artifacts_dir: Path,
    timeouts: Mapping[str, int],
    deviations: Sequence[str],
    started_at: float,
    arms: Sequence[str] = ("b", "x"),
    sandbox_image: str | None = None,
    corpus_overlay: str | None = None,
    cache_baseline: Mapping[str, Any] | str | None = None,
    backend: str | None = None,
    ceiling: CostCeiling | None = None,
) -> str:
    """The whole report, as markdown. Pure: it reads only what it is given plus the filesystem.

    `trials` maps each arm to its rows in trial order. Every section below reads `latest` - the
    arm's **last** row. The multi-trial content is one block, `## Trials and statistics`
    (`_statistics_block`), inserted immediately before `## Artifacts of this
    execution` only when an arm holds more than one row; `ceiling` is the run's arm-X `CostCeiling`,
    handed to `summarise` there for the status section's unscored-spend notes (`None` on a re-render,
    which has no record of it, and at n=1, where the block does not render).

    `cache_baseline` is run-meta's `arm_cache_baseline` - the snapshot record
    the arms were seeded from, or `unset`; `None` is a run-meta without the key and renders as
    *not recorded*. The pair columns are gated on the two arms' `cache_baseline_digest` too: a
    quotient over two snapshots measures the snapshots, not the arms.

    `sandbox_image` and `corpus_overlay` are the two build-environment facts
    `run-meta.json` records - the image arm X built in and the overlay every corpus
    worktree carried - rendered in the configuration table and the reproduce section; `None` is a
    run-meta without the keys and renders as *not recorded*, never a guess.

    **The section skeleton is deliberately the sibling harness's**
    (`SIBLING_REPORT`), section for section and in its order: an executive
    summary that closes with a doubled rule, the knowledge base's infrastructure cost, an
    at-a-glance table, one `## Run N` section carrying the detail, the pooled `repos_cloned` block,
    cross-run conclusions, and what has to change - then an italic sources footer. Reading two
    reports about two harnesses is easier when the second does not also have to be learned.

    **What is *not* borrowed is the statistics, and that is the whole difficulty of the shape.** The
    template is a cumulative report over 17 paired trials: every metric cell is a median with a
    min-max range, it carries per-arm coefficients of variation, cross-run deltas, clone-count
    subgroups and pooled correlation coefficients. This document is **n=1 per arm**, and this
    module's own contract is that it "presents no rate, mean, ratio-as-finding or CV". So every
    section is present and no section is silently dropped, but where the template holds a statistic
    this holds a single observation, states that no spread exists at n=1, and - where a spread has
    genuinely been measured elsewhere - quotes it labelled with **its task, its arm, its generation
    and its n** rather than borrowing the shape. The template itself sanctions the treatment: its
    own `## Run 3 - canary2 (single trial, not a comparison)` says the section "exists to prove the
    instrument, and its numbers must not be compared against run 1's".
    """
    # The locals' letters are not the arms' ids: `z` is arm A (the ungrounded control),
    # `a` is arm B (grounded) and `b` is arm X (the pipeline). Every string a reader sees comes
    # from `ARM_LABELS`/`ARM_TITLES`
    # or a literal, never from these names.
    latest: dict[str, Trial | None] = {
        arm: (rows[-1] if rows else None) for arm, rows in trials.items()
    }
    z, a, b = latest.get("a"), latest.get("b"), latest.get("x")
    ran = [t for t in (z, a, b) if t is not None]
    # The orchestrator's record, read from the run directory like every other
    # non-trial fact here: `None` for a run without one or one that died before its
    # arms returned, which renders as *not recorded* - under-claiming, never inventing.
    record = read_record(run_dir)
    # Which gate judged the run. Every sentence
    # below that names the gate's tool, its image or its report files reads these, so a Node run's
    # report carries no Maven word and a Maven run's carries no Node word.
    toolchain = gate.toolchain
    gate_label = gate_tool_label(toolchain)
    gate_image = gate_image_for(toolchain)

    def gate_state(trial: Trial) -> str:
        return _gate_state(trial, toolchain)

    lines: list[str] = []
    add = lines.append

    # --- arm A's scaffolding -------------------------------------------------------------------
    #
    # **The ungrounded arm is *additive*: a run that did not include it renders
    # no column, cell or clause for it.** Two
    # mechanisms give the additive property:
    #
    # * every per-arm comprehension filters on `t is not None`, so putting `("arm A", z)` at
    #   the front of those tuples adds nothing when arm A did not run; and
    # * every table that has an arm-A *column* builds its header and its rows from `shown` below.
    #
    # The consequence to respect when editing: **do not "simplify" `shown` into "all three arms"**. A
    # column for an arm that did not run is not a blank cell, it is a claim that the run had three
    # arms, and every ratio and every conclusion downstream reads off this list.
    shown: list[tuple[str, str, Trial]] = [
        (key, ARM_LABELS[key], trial)
        for key, trial in ((k, latest.get(k)) for k in ARM_ORDER)
        if trial is not None
    ]
    has_zero = z is not None  # `z` is the control arm, arm A
    # **Did arm B actually use the grounding it was given?** An arm B whose server connected and
    # advertised its tools can still make no MCP call at all - cloning and grepping locally instead.
    # The grounding ratio is then a quotient over a pair in which
    # neither arm used any grounding: two ungrounded runs, one of which merely had unused tools
    # available.
    #
    # `mcp_calls_executed == 0` deliberately covers two situations - the arm ignored the server, or the
    # server never connected - because `Metrics` cannot tell them apart. The caveat says so and points at
    # the evidence that can (the arm's own transcript records `mcp_servers` with a status).
    grounding_unused = a is not None and not a.metrics.mcp_calls_executed

    def row(label: str, fn: Any, *, default: str = "_did not run_", tail: str = "") -> str:
        """One markdown row: a leading label cell, one cell per arm shown, then `tail`.

        `tail` is the pre-rendered right-hand column(s), already `|`-separated, because the ratio
        columns differ per table and are not a function of a single arm.
        """
        cells = " | ".join(cell(trial, fn, default) for _, _, trial in shown)
        return f"| {label} | {cells} |" + (f"{tail}|" if tail else "")

    def header(first: str, *tail: str) -> list[str]:
        """`[header row, separator row]` sized to the arms shown plus `tail` columns."""
        names = [label for _, label, _ in shown]
        cols = [first, *names, *tail]
        return ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]

    def cell(trial: Trial | None, fn: Any, default: str = "_did not run_") -> str:
        if trial is None:
            return default
        try:
            return str(fn(trial))
        except Exception as exc:  # noqa: BLE001
            return f"_unavailable ({type(exc).__name__})_"

    def unscored(trial: Trial, text: Any) -> str:
        """A diff-derived cell of a trial that is not scored keeps its figure and says so:
        a timed-out arm's recall is evidence of how far it got, captured for reading, and the suffix
        is what stops it being read as a scored result."""
        return str(text) if trial.scored else f"{text} (unscored: {trial.status})"

    # A floor has no total, so it has no ratio either - one rule for every place the report
    # compares.
    partial_names = [
        name
        for name, t in (("arm A", z), ("arm B", a), ("arm X", b))
        if t is not None and t.metrics.usage.partial
    ]
    # **And a trial that billed nothing did not *report* its usage.** A completed model call cannot
    # cost zero tokens, so a zero here is an absent measurement, not a cheap arm - the same class of
    # thing as `partial`, and it must suppress a ratio for the same reason: an arm-X trial whose
    # `GraphResult`
    # carries an empty `accumulated_usage` - `usage_from_graph_result` returns
    # `billed_tokens=0, cache_unmeasured=True, partial=False` for it - would otherwise render
    # `0.00×`: a zero
    # meaning "not measured" formatted exactly like a zero meaning "none".
    unmeasured_names = [
        name
        for name, t in (("arm A", z), ("arm B", a), ("arm X", b))
        if t is not None
        and not t.metrics.usage.partial
        and (t.metrics.usage.billed_tokens == 0 or t.metrics.usage.cache_unmeasured)
    ]
    # **And an arm that did not finish did not measure the task, whatever its tokens say.** A trial
    # journalled anything but `ok` was truncated - by its own budget ceiling, by a cap, or by a
    # crash - so a multiple over it is a multiple of however far it got, formatted exactly like a
    # multiple of the work. `summarise` scores `status == "ok"` only,
    # and this is that rule applied to the ratios: the two arms' **costs** still print,
    # because the money was really spent and is a real observation, and only the quotient is
    # withheld. Usage alone does not say it: a killed arm can be journalled `error` with an
    # **empty** reason and complete usage, so neither `partial` nor `unmeasured` fires.
    incomplete_names = [
        f"{name} ({t.status})"
        for name, t in (("arm A", z), ("arm B", a), ("arm X", b))
        if t is not None and t.status != "ok"
    ]
    # Every unusable arm's name, in the fixed order, for the "not computed" reason.
    uncomparable_names = partial_names + unmeasured_names + incomplete_names

    # **Comparability is per *pair*, not per run.**
    # `--arm A+B` has no pipeline arm, and an arm A that merely failed says nothing about a
    # B-vs-X comparison. A pair is comparable when **its own
    # two arms** ran and neither is a floor, an unmeasured zero or an incomplete trial; the other arm's
    # fate is not its business.
    def _unusable(t: Trial | None) -> bool:
        if t is None:
            return True
        u = t.metrics.usage
        return bool(t.status != "ok" or u.partial or u.billed_tokens == 0 or u.cache_unmeasured)

    def _same_snapshot(x: Trial | None, y: Trial | None) -> bool:
        """Both rows carry the same snapshot digest; a missing arm is not a
        disagreement, and two rows that cannot say (`""`) agree with each other."""
        return x is None or y is None or x.cache_baseline_digest == y.cache_baseline_digest

    comparable_ab = not _unusable(a) and not _unusable(b) and _same_snapshot(a, b)
    comparable_za = not _unusable(z) and not _unusable(a) and _same_snapshot(z, a)
    #: "The `X ÷ B` pair is comparable" - and only that pair:
    #: a dozen call sites and the whole Conclusion branch read it with that meaning.
    comparable = comparable_ab

    # **Which container shape ran, and what the build stage said about building.** Both are needed
    # before the report may say anything about the workspace mount. `attached` means an operator's
    # own container was joined, and a Docker mount can only be set when a container is *created* -
    # so on that path the run workspace was never inside it and `build_ok` cannot describe this
    # run's code. The build line is read from the run's own `status.md` rather than inferred,
    # because `not attempted (no workspace to build)` is a distinct state from a failed build.
    sandbox_state = b.sandbox if b is not None else ""
    build_line = ""
    if b is not None:
        try:
            for status_line in (
                (Path(b.artifacts.get("aa_run_dir", "")) / "status.md")
                .read_text(encoding="utf-8")
                .splitlines()
            ):
                if "**Build:**" in status_line:
                    build_line = status_line.strip()
                    break
        except OSError:
            build_line = ""

    def services(items: Any) -> str:
        """Backticked names, not `repr(list)`, which would leak Python quoting into every such row."""
        return ", ".join(f"`{s}`" for s in items) if items else "none"

    def diff_census(trial: Trial | None) -> tuple[int, int]:
        """`(files in the patch, of which build output)`, or `(0, 0)` if it cannot be read.

        **Why the report cares.** The invariant is scored from the diff, so whatever is *in* the
        diff is the scorer's input. An arm that runs the build itself commits its own `target/`
        tree, and `scoring.score_diff` then ingests surefire reports and maven-status files as
        though they were the change. That does not make its verdict wrong, but it does mean the
        evidence set
        behind the verdict is mostly noise, and a coincidental key match inside it would look
        exactly like a real one.

        Takes the Trial rather than an arm id so the patch opens under `disk_arm` - the letter
        the file was actually written with. On a run recorded under another arm naming the
        current letter would open the WRONG arm's patch - a silently wrong census, which is
        worse than none.
        """
        return patch_census(run_dir, trial)

    def ratio(av: float | None, bv: float | None, *, ok: bool | None = None) -> str:
        """`bv ÷ av` as a bare multiple, or an em dash.

        **It cannot print an unmeasured `0.00×`**, because the pair's own comparability flag is already
        false when either of its arms reported a floor, billed nothing or did not complete - see
        `_unusable`. A *measured* zero still prints, because that is a real observation. Whole
        multiples lose their decimals: `13.00×` spends two digits of precision on the integers 4 and 52.

        `ok` names **which pair** this quotient is over, and defaults to the `X ÷ B` pair.
        A `B ÷ A` caller must pass
        `ok=comparable_za`, or the column it fills would be gated on whether a third arm happened
        to run.
        """
        if not (comparable_ab if ok is None else ok) or not av or bv is None:
            return "—"
        quotient = bv / av
        return f"{quotient:.0f}×" if abs(quotient - round(quotient)) < 0.005 else f"{quotient:.2f}×"

    def signed_pct(av: float | None, bv: float | None, *, ok: bool | None = None) -> str:
        if not (comparable_ab if ok is None else ok) or not av or bv is None:
            return "—"
        return f"{(bv / av - 1.0) * 100:+.1f}%".replace("-", "−")

    z_bedrock = _bedrock_cost(z) if z else (0.0, "")
    a_bedrock = _bedrock_cost(a) if a else (0.0, "")
    b_bedrock = _bedrock_cost(b) if b else (0.0, "")
    z_first = first_party_cost_usd(z.metrics.usage) if z else 0.0
    a_first = first_party_cost_usd(a.metrics.usage) if a else 0.0
    b_first = first_party_cost_usd(b.metrics.usage) if b else 0.0
    # The per-arm Bedrock cells are rendered by `_bedrock_cost_cell` from the
    # trial, so a partial stream reads as the estimate it is in every table; the three pairs above
    # feed `ratio` / `deltas` alone, where an estimate's None is *not comparable*.
    first_by_arm = {"a": z_first, "b": a_first, "x": b_first}

    # **`arms` is what was *asked for*; `shown` is what produced a Trial.** They differ when an arm
    # died before journalling, and the title has to be built from the ask - a report headed "one
    # execution of arm A" for a run that asked for two and lost one would hide the loss in the title.
    names = {k: ARM_TITLES[k] for k in ARM_ORDER}
    which = _english_list([names[arm] for arm in arms if arm in names])
    stamp = datetime.fromtimestamp(started_at, tz=UTC).strftime("%Y-%m-%d %H:%M:%SZ")

    # --- title ---------------------------------------------------------------
    add(f"# A/B/X benchmark: one execution of {which}")
    add("")
    # An ad hoc prompt's report says in one line what is not scored.
    adhoc_note = adhoc_arm.report_note(task)
    if adhoc_note:
        add(adhoc_note)
        add("")
    if len(arms) == 1:
        add(f"> **Only {names[arms[0]]} was run**, so this report contains no comparison at all —")
        add("> not even the single-pair kind. Pass `--arm B+X` for that.")
        add("")
    add("> **This is one execution of the benchmark, not a measurement.** It exists to prove the")
    add("> instrument end to end: that both arms start, that the pipeline's nodes run, that the")
    add("> gate executes, that the handoff artifacts are captured, and that the accounting")
    add("> produces a correctly labelled figure. **It establishes no variance, no rate and no")
    add("> generalisation.** Nothing below is a pass rate: where one trial passed, this says so as")
    add('> one trial, never as "100%" or "1/1".')
    add(">")
    add(f"> **The sections are the sibling harness's** (`{SIBLING_REPORT}`), so")
    add("> the two read alike. Its statistics are **not** borrowed: that report pools 17 paired")
    add("> trials and every cell of it is a median over a range, while every cell here is one")
    add("> observation. Where the template holds a spread, this says so and quotes a measured one")
    add("> labelled with its task, arm, generation and n.")
    add("")
    add(f"Started {stamp} · harness run id `{run_id}` · journal `{run_dir}/trials.jsonl`")
    add("")

    # --- executive summary ---------------------------------------------------
    add("## Executive summary")
    add("")
    landing_names = [f"`{s}`" for s in (task.expect_touched or ())]
    landing = (
        " and ".join(landing_names)
        if len(landing_names) < 3
        else ", ".join(landing_names[:-1]) + " and " + landing_names[-1]
    )
    add(
        f"**The measurement.** **One** paired trial of `{task.id}`"
        + (
            " on a 47-repository estate; the trial starts inside "
            f"`{task.start_repo}` and the work has to land in {landing}"
            " — repositories that starting point never names. Reading another repository costs a"
            " clone."
            if layout == "multirepo" and task.start_repo
            else " on a single worktree, where one search reaches every service."
        )
    )
    add("")
    # The framing sentence is branched: the two-arm version says every arm gets the same
    # Lorekeeper grounding over MCP, and the three-arm version has to name a second variable -
    # arm A exists to not have the grounding.
    if has_zero:
        add("Every arm receives the same requirement and the same starting workspace. **Arm A")
        add("receives no Lorekeeper grounding at all**, arm B receives the same MCP server arm X's")
        add("roles use, and arm X is a four-role pipeline over that server. So there are **two**")
        add(
            "variables in this run and each pair isolates one of them: `B ÷ A` the grounding, `X ÷ B`"
        )
        add("the orchestration. **Neither is the only difference between its pair, and")
    else:
        add(
            "Both arms receive the same requirement, the same starting workspace and the same Lorekeeper"
        )
        add(
            "grounding over MCP. **The intended variable is orchestration** — arm B is one agent holding"
        )
        add(
            "all eight read tools, arm X is a four-role pipeline whose roles are scoped to subsets of the"
        )
        add(
            "same eight and separated by gates that run in code. **It is not the only difference, and"
        )
    add("the others are listed under *Arms* below rather than waved off.**")
    add("")

    # **Two ratio columns when arm A ran, and they answer different questions.** `X ÷ B` is what
    # orchestration costs against one agent that has the same grounding; `B ÷ A` is what the grounding
    # itself costs against the same agent without it - the sibling harness's whole question.
    # **A ratio column exists only when its own pair ran**: `--arm A+B` has no `X ÷ B` column, so
    # no heading promises a comparison the run could not contain.
    def tail_cells(cells: Sequence[str]) -> str:
        """`" | x | y"`, or `""` for no cells at all.

        **The empty case is the one that matters.** Both ratio columns are absent for `--arm A+X` and
        `--arm A` - the first because arm A and arm X differ in two variables so no quotient is
        meaningful, the second because one arm has nothing to compare against - and appending
        `" | " + ""` regardless would put a trailing `|  |` on every data row of a
        table whose separator row has one fewer column: a phantom column.
        """
        return (" | " + " | ".join(cells)) if cells else ""

    lk_col = ["single pair (B ÷ A)"] if z is not None and a is not None else []
    ab_col = ["single pair (X ÷ B)"] if a is not None and b is not None else []

    def summary_row(label: str, fn: Any, getter: Any, *, bold: bool = False) -> None:
        """One executive-summary row: per-arm cells, then the ratio column(s) that apply."""
        cells = " | ".join(cell(t, fn) for _, _, t in shown)
        tail = []
        if lk_col:
            tail.append(ratio(getter(z), getter(a), ok=comparable_za))
        if ab_col:
            r = ratio(getter(a), getter(b))
            tail.append(f"**{r}**" if bold else r)
        add(f"| {label} | {cells}" + tail_cells(tail) + " |")

    add("| | " + " | ".join(label for _, label, _ in shown) + tail_cells(lk_col + ab_col) + " |")
    add("|" + "|".join(["---"] * (1 + len(shown) + len(lk_col) + len(ab_col))) + "|")
    add(
        "| cost, Bedrock `us-east-1` list | "
        + " | ".join(_bedrock_cost_cell(t, bold=True) for _, _, t in shown)
        + tail_cells(
            ([ratio(z_bedrock[0], a_bedrock[0], ok=comparable_za)] if lk_col else [])
            + ([f"**{ratio(a_bedrock[0], b_bedrock[0])}**"] if ab_col else [])
        )
        + " |"
    )
    add(
        "| cost, Anthropic first-party list | "
        + " | ".join(f"${first_by_arm[k]:.4f}" for k, _, _ in shown)
        + tail_cells(
            ([ratio(z_first, a_first, ok=comparable_za)] if lk_col else [])
            + ([ratio(a_first, b_first)] if ab_col else [])
        )
        + " |"
    )
    # The tokens the cost row above was priced over: the ledger harvest on an
    # arm-X row priced over it, the row's own usage otherwise.
    summary_row(
        "billed tokens",
        lambda t: f"**{pricing_usage(t)[0].billed_tokens:,}**",
        lambda t: pricing_usage(t)[0].billed_tokens if t else None,
    )
    summary_row(
        "wall clock",
        lambda t: f"**{wall_clock_text(t.metrics.wall_clock_s)}**",
        lambda t: t.metrics.wall_clock_s if t else None,
    )
    summary_row("turns", lambda t: t.metrics.turns, lambda t: t.metrics.turns if t else None)
    summary_row(
        "tool calls", lambda t: t.metrics.tool_calls, lambda t: t.metrics.tool_calls if t else None
    )

    # **Arm A's Lorekeeper count is a structural zero and must never print as a bare `0`.** It
    # holds no Lorekeeper by construction (it may hold the other servers
    # `.mcp.json` names), so a Lorekeeper counter has exactly one possible value - an instrument
    # fact rather than an observation. The cell says what the zero is - *not granted*, from the
    # arm's own usage record, never *denied*: nothing was refused - and the ratio column is
    # suppressed for the same reason `ratio` refuses an unmeasured denominator.
    def arm_a_mcp_cell(t: Trial | None) -> str:
        usage = ToolUsage.from_dict(t.tool_usage) if t is not None and t.tool_usage else None
        executed = t.metrics.mcp_calls_executed if t is not None else 0
        return f"**{not_granted_summary(usage, executed)}**"

    mcp_cells = " | ".join(
        (
            arm_a_mcp_cell(t)
            if k == NO_LOREKEEPER_ARM
            else cell(t, lambda tr: tr.metrics.mcp_calls_executed)
        )
        for k, _, t in shown
    )
    add(
        "| MCP calls executed | "
        + mcp_cells
        + tail_cells(
            (
                ["— (arm A was not granted Lorekeeper; a quotient over it would divide by design)"]
                if lk_col
                else []
            )
            + (
                [
                    ratio(
                        a.metrics.mcp_calls_executed if a else None,
                        b.metrics.mcp_calls_executed if b else None,
                    )
                ]
                if ab_col
                else []
            )
        )
        + " |"
    )

    # **The names, not just the count.** Both arms cloning three repositories is not both arms
    # acquiring the same thing, and a bare `3 | 3 | 1.00×` asserts a parity the run may not have.
    def clones(t: Trial) -> str:
        names = t.metrics.cloned_repo_names
        return f"{t.metrics.repos_cloned}" + (f" — {services(names)}" if names else "")

    # No ratio on this row, deliberately: `3 ÷ 3 = 1.00×` would read as "the arms acquired the same
    # thing" when the sets differ. The names carry the comparison; a quotient cannot.
    #
    # Three cases are distinguished - the same set, equal counts of different repositories, and
    # one arm cloning more - because "the arms cloned the same number of different
    # repositories" and "one arm cloned more" are different observations about a discovery task.
    # **One verdict per ratio column, each about that column's own pair**: per-pair is the only
    # shape that can be right,
    # because the columns *are* pairs.
    def _clone_verdict(
        left: Trial | None, left_label: str, right: Trial | None, right_label: str
    ) -> str:
        if left is None or right is None:
            return "—"
        lset = set(left.metrics.cloned_repo_names or ())
        rset = set(right.metrics.cloned_repo_names or ())
        if lset == rset:
            return "same set"
        if len(lset) == len(rset):
            return "— (equal counts, **different repositories**)"
        only_l = sorted(lset - rset)
        only_r = sorted(rset - lset)
        return (
            "— (**different counts and different repositories**"
            + (f"; only {left_label}: {services(only_l)}" if only_l else "")
            + (f"; only {right_label}: {services(only_r)}" if only_r else "")
            + ")"
        )

    clone_verdicts = ([_clone_verdict(z, "arm A", a, "arm B")] if lk_col else []) + (
        [_clone_verdict(a, "arm B", b, "arm X")] if ab_col else []
    )
    # These four carry no quotient, so their right-hand cell is a word repeated once per ratio
    # column - which is what keeps the row as wide as the header when arm A adds a second one.
    n_ratio = len(lk_col) + len(ab_col)
    verdict_cell = tail_cells(clone_verdicts)
    dash_cell = tail_cells(["—"] * n_ratio)
    same_cell = tail_cells(["same"] * n_ratio)
    add(
        "| repositories cloned | "
        + " | ".join(cell(t, clones) for _, _, t in shown)
        + f"{verdict_cell} |"
    )
    add(
        "| services touched (from git, not self-report) | "
        + " | ".join(
            cell(
                t,
                # A killed arm's list is what it had touched when the clock fired - partial work,
                # marked as such here where the reader first meets it.
                lambda tr: (
                    services(tr.score.touched) + ("" if tr.scored else f" — partial, `{tr.status}`")
                ),
            )
            for _, _, t in shown
        )
        + f"{dash_cell} |"
    )
    add(
        "| invariant | "
        + " | ".join(
            cell(
                t,
                lambda tr: (
                    "**held**, this one trial"
                    if tr.score.invariant_held
                    else (
                        "not held" if tr.score.invariant_held is not None else "task declares none"
                    )
                ),
            )
            for _, _, t in shown
        )
        + f"{same_cell} |"
    )
    add("| gate | " + " | ".join(cell(t, gate_state) for _, _, t in shown) + f"{same_cell} |")
    add("")
    # The instrument caveat is about arm X's counters specifically - arm A and arm B are both the same
    # `claude` subprocess read from the same `stream-json` transcript, so `B ÷ A` compares one
    # instrument with itself and does *not* carry it. The caveat names its column.
    if lk_col and ab_col:
        add(
            "Two cautions on those last two columns. **Each is arithmetic over two observations, not"
        )
        add("an effect size** — one pair cannot carry one. And the caveats differ: `X ÷ B`'s turn,")
        add("tool-call and MCP ratios divide figures produced by **two different instruments**, a")
        add(
            "transcript for arm B and a per-role hook for arm X, so they compare the same *definition*"
        )
        add(
            "measured two ways rather than one measurement — while `B ÷ A` divides two readings of the"
        )
        add("**same** instrument, both arms being one `claude` subprocess read from its own")
        add("`stream-json` transcript, so that column has no such confound.")
    elif lk_col:
        add(
            "One caution on that last column. **It is arithmetic over two observations, not an effect"
        )
        add(
            "size** — one pair cannot carry one. It does at least divide two readings of the **same**"
        )
        add("instrument: arms A and B are both one `claude` subprocess, counted from its own")
        add("`stream-json` transcript.")
    else:
        add(
            "Two cautions on that last column. **It is arithmetic over two observations, not an effect"
        )
        add(
            "size** — one pair cannot carry one. And the turn, tool-call and MCP ratios divide figures"
        )
        add(
            "produced by **two different instruments**, a transcript for arm B and a per-role hook for"
        )
        add(
            "arm X, so they compare the same *definition* measured two ways rather than one measurement."
        )
    if lk_col and grounding_unused:
        add("")
        add("**And `B ÷ A` is not a grounding figure on this execution.** Arm B executed **0**")
        add(
            "Lorekeeper calls, so both arms of that pair worked without grounding, and the multiple"
        )
        add(
            "compares an arm that *had* the tools and did not use them against one that did not have"
        )
        add(
            "them. Two situations produce that zero and these tables cannot separate them — the arm"
        )
        add(
            "ignored the server, or the server never connected — so read `mcp_servers` in the arm's own"
        )
        add(
            f"`stream-b-{row_trial(a)}.jsonl` before drawing anything from it. `X ÷ B`'s MCP row is "
            "suppressed for the"
        )
        add("same reason: its denominator is that zero.")
    add("")
    add("")
    add(
        "**How cost is measured.** Unlike the sibling harness, **no single provider-computed figure"
    )
    add("exists for both arms here**, so cost is given on two price lists and each is labelled.")
    add("Arm B's CLI does report a `total_cost_usd`, but it computes it on Anthropic's")
    add(
        "**first-party** list even though `CLAUDE_CODE_USE_BEDROCK=1` sent the traffic to Bedrock —"
    )
    add(
        "a model on the wrong list, not an invoice. Arm X is in-process and has **no** provider cost"
    )
    add(
        "figure at all; the field is `null`, which does not mean $0. So the two modelled figures are"
    )
    add("derived here from recorded tokens and published rates, which is exactly what the template")
    add("says it does **not** do. Neither is a bill: the actual charge for Claude Opus 5 in this")
    add("account is **$0.00** — `UnblendedCost` 0.000000 on every opus-5 dimension, record type")
    add("`Usage`, no credit records. There is no invoice to substitute.")
    add("")
    add("**Per trial, in run order.** The template puts a four-series chart here, each series")
    add("indexed to its own maximum across 17 trials. **At n=1 that chart can only ever draw every")
    add("point at 100%** — a figure with one possible value, which `CLAUDE.md` classes as an")
    add("instrument defect rather than an observation, so none is drawn. The within-run structure")
    add(
        "that *is* real on one execution is arm X's per-role token split, and it is tabulated under"
    )
    add("`## Run 1` below; it is the axis the pipeline's cost actually varies on.")
    add("")
    add("**Cost split by what the arm acquired:**")
    add("")
    add("| arm | n | repositories cloned | services touched | cost, Bedrock list |")
    add("|---|---|---|---|---|")
    for key, label, trial in shown:
        add(
            f"| {label} | 1 | {trial.metrics.repos_cloned} | "
            f"{len(trial.score.touched or ())} | {_bedrock_cost_cell(trial)} |"
        )
    add("")
    add("The template splits its trials into those that cloned the whole estate and those that did")
    add("not, and prices the two groups against each other. **That split is not available here:**")
    add("subgrouping needs a spread of clone counts, and with one trial per arm there is one value")
    add("per arm. Note also that arm X's clone tool is a harness deviation — the product does not")
    add("ship `clone_repository` — so a clone-based subgroup on this harness would be partly about")
    add("the instrument.")
    add("")
    # One arm order for every per-arm clause the two claim-making sentences print.
    arm_pairs: tuple[tuple[str, Trial | None], ...] = (("arm A", z), ("arm B", a), ("arm X", b))
    if comparable and a and b:
        # **Read off the scores, never asserted from `comparable`**: `comparable` is built from
        # token *measurability* alone and says nothing of the invariant or the gate.
        # `invariant_held` is three-valued and `None` is *not scored*: a task
        # declaring no invariant must not print as an arm that failed to hold one.
        # `invariant_clause` builds the clause for
        # this sentence and for Findings item 4. `no_regressions` is already "ran **and** clean", so a
        # gate that could not run is False and reads as what it is.
        _inv_held, inv_not_held, inv_unscored = invariant_verdicts(arm_pairs)
        dirty = [
            name
            for name, t in (("arm A", z), ("arm B", a), ("arm X", b))
            if t is not None and not t.score.no_regressions
        ]
        # **The arm count picks the wording**: "both" is correct English for two
        # and wrong for three. The sentence gains a clause after
        # the word "completed" only when arm X's `complete` flag is known - a `None` adds nothing.
        #
        # **What "completed" covers, said in the same breath.** Arm X "completed" when
        # its run wrote `status.md`, which says nothing of how many stories its Developer
        # built. So arm X's plan completion is named
        # immediately after the completion clause, in words, when the row knows it - and not at all
        # for an arm X that did not complete, which the sentence already names, or whose flag is
        # `None`, which the metrics table's `complete` cell reports as `not recorded`.
        x_plan = completion_clause(b)
        if len(shown) == 2 and not has_zero:
            inv = invariant_clause(arm_pairs, task=task, two_arm=True, style="conclusion")
            if not inv_not_held and not dirty:
                if not inv_unscored:
                    outcome = (
                        f"The instrument works end to end on both arms: both completed{x_plan}, both "
                        "held the invariant, both passed a gate that ran."
                    )
                else:
                    # Nothing failed and the gate is clean, but the score axis is empty (or half
                    # empty): say so after the semicolon rather than claim a hold nobody scored.
                    outcome = (
                        f"The instrument works end to end on both arms: both completed{x_plan}, both "
                        f"passed a gate that ran; {inv}."
                    )
            else:
                clauses = [f"Both arms completed{x_plan}", inv]
                clauses.append(
                    "and neither has a gate that both ran and came back clean"
                    if len(dirty) == 2
                    else (
                        f"and {dirty[0]}'s gate did not both run and come back clean"
                        if dirty
                        else "and both passed a gate that ran"
                    )
                )
                outcome = (
                    f"**{', '.join(clauses[:-1])} {clauses[-1]}** — see *Gate and invariant* below "
                    "for which of the four gate states each arm was in, because 'did not come back "
                    "clean' covers a gate that could not run as well as one that regressed."
                )
        else:
            n_arms = len(shown)
            everyone = "all three arms" if n_arms == 3 else f"all {n_arms} arms"
            outcome = (
                f"**{_every_or_which(everyone, 'completed', [], n_arms)}{x_plan}, "
                f"{invariant_clause(arm_pairs, task=task, two_arm=False, style='conclusion')}, and "
                f"{_every_or_which(everyone, 'came back clean from a gate that ran', dirty, n_arms)}."
                "** See *Gate and invariant* below for which of the four gate states each arm was "
                "in, because 'did not come back clean' covers a gate that could not run as well as "
                "one that regressed."
            )
        add(f"**Conclusion.** {outcome}")
        add(f"Arm X cost **{ratio(a_bedrock[0], b_bedrock[0])}**")
        add(
            f"arm B and took **{ratio(a.metrics.wall_clock_s, b.metrics.wall_clock_s)}** as long, on"
        )
        add("one pair. **That multiple is arithmetic, not an effect size** — it is a single")
        add("observation against a background whose measured spread is quoted below, and this")
        add("document's purpose is to show the instrument runs, not to size a difference.")
    else:
        add("**Conclusion.** No paired comparison is available from this execution.")
        if partial_names:
            add(
                f"{', '.join(partial_names)} reported only a floor, so no ratio is computed anywhere"
            )
            add("in this document.")
        if incomplete_names:
            add(
                f"{', '.join(incomplete_names)} did not complete, so no ratio is computed anywhere "
                "in this document — each arm's own cost is still reported, because the money was "
                "spent, but a quotient over a truncated arm would be a multiple of how far it got."
            )
    add("")
    add("---")
    add("")
    add("**Question under test.** What does decomposing the work into four roles behind")
    add(
        "deterministic gates cost, and what does it buy, against one agent with the same grounding?"
    )
    add(
        "**This benchmark run does not answer that** — `autonomous_agent/harness/abx_harness.py` at `--trials 5` is the"
    )
    add(
        "instrument that does. The distinction matters because a reader who recognises the template"
    )
    # This paragraph branches on the control arm: without arm A every arm here holds Lorekeeper
    # and the sibling's question
    # cannot be asked at all; with arm A in the run it is asked directly.
    # **Counted from the pairs that exist, not from `has_zero`**: a run of the control arm alone
    # carries no comparison. `lk_col`/`ab_col` are the columns
    # actually rendered, so counting them cannot disagree with the tables.
    if has_zero:
        pairs = (["`B ÷ A` for the grounding"] if lk_col else []) + (
            ["`X ÷ B` for the orchestration"] if ab_col else []
        )
        add("will expect Lorekeeper-versus-filesystem as the variable. **On this execution it is")
        add(
            "*also* on the table**, because arm A ran: arm A holds no Lorekeeper server, and arm B -"
        )
        add("when it ran - holds the same one arm X's roles do, the two being otherwise the same")
        if len(pairs) == 2:
            add("subprocess. So this report carries **two** single-pair comparisons — ")
            add(f"{pairs[0]} and {pairs[1]} — and they must not be read as one number.")
        elif pairs:
            add(f"subprocess. This report carries **one** single-pair comparison, {pairs[0]}.")
        else:
            add("subprocess. **But no pair in this run differs in one variable**, so this report")
            add("carries no single-pair comparison at all — see *Arms* below for what did run.")
    else:
        add(
            "will expect Lorekeeper-versus-filesystem as the variable, and it is not: **both** arms hold"
        )
        add(
            "the graph here, which is why arm B's MCP count above is not zero and is not a confound."
        )
        add(
            "**Arm A is what would make that the variable**, and it did not run: `--arm A+B` is the"
        )
        add("pair that isolates Lorekeeper, and no figure below is about it.")
    add("")
    # **The arms are described from `ARM_BLURBS`, not from prose per arm**: one place says what
    # each arm is, and the sentence above the bullets holds whichever arms ran.
    if has_zero:
        add("**Arms.** Every arm gets the same requirement, the same corpus and the same starting")
        add(
            "workspace. **What differs is one thing per pair:** arm A and arm B differ only in whether"
        )
        add("the Lorekeeper MCP server is configured, and arm B and arm X differ only in")
        add(
            "orchestration. Arm A and arm X therefore differ in *both*, which is why no `X ÷ A` column"
        )
        add("is printed anywhere in this document.")
    else:
        add(
            "**Arms.** Both arms get the same requirement, the same Lorekeeper MCP server, the same"
        )
        add("corpus and the same starting workspace. Orchestration is the variable under test:")
    add("")
    for key, label, _ in shown:
        # `Arm A`, not `arm A`: the label is a column heading elsewhere and a sentence opener here.
        # Hard-wrapped because every other line of this document is, and a reader diffing two reports
        # in a terminal should not have one list item that runs to 400 columns.
        bullet = f"- **{label[0].upper()}{label[1:]}** — {ARM_BLURBS[key]}."
        for wrapped in textwrap.wrap(
            bullet, width=95, subsequent_indent="  ", break_long_words=False
        ):
            add(wrapped)
    add("")
    add("**Four other things differ, and calling this a one-variable comparison would be wrong.**")
    add("Each is disclosed elsewhere in this document; collecting them here is the honest version:")
    add("")
    # The arm's tool-call total is interpolated from this run's record; no `Bash` share is
    # given, because `accounting.parse_stream` keeps tool names local and
    # no per-tool histogram reaches `Metrics`, so there is nothing *this function* can derive it from.
    # What is said instead is a fact this run does record: whether arm A's own patch carries build
    # output,
    # which is the evidence that it ran the build itself, and it is read from the same `diff_census`
    # the Findings section uses so the two cannot disagree.
    #
    # The per-tool split is
    # in the run directory for both arms: `stream-b-1.jsonl` names every arm-B `tool_use` and
    # `trace.jsonl` names all of arm X's attempts. What is absent is a *derived* histogram in
    # `Metrics`, which is a limit of the renderer and not of the evidence - "not measured" must
    # stay distinguishable from "not there". So the sentence says
    # which it is and where a reader can get the number.
    a_bash_files, a_bash_generated = diff_census(a)
    ran_own_build = (
        f" Its patch carries {a_bash_generated} generated file(s) under `target/` out of"
        f" {a_bash_files}, which is this run's own evidence that it ran the build itself."
        if a_bash_generated
        else ""
    )
    add("- **Write-side tooling is not symmetric.** Arm B holds `Bash`, `Read`, `Write` and `Edit`")
    add(
        "  and uses them: "
        + cell(a, lambda t: f"{t.metrics.tool_calls} tool calls on this execution", "_did not run_")
        + f".{ran_own_build}"
    )
    add(
        "  No per-tool split is **derived** here for either arm, so the `Bash` share is not stated —"
    )
    add(
        "  it is not missing from the evidence, only from the counters: "
        f"`stream-b-{row_trial(a)}.jsonl` names every"
    )
    add("  arm-B tool call and `trace.jsonl` names all of arm X's, both in the run directory.")
    add("  Arm X's authoring roles have **no filesystem at all** — the Guardrail")
    add("  refuses every path — and only its Developer writes.")
    add(
        "- **Arm X's Developer holds a `clone_repository` tool the product does not ship.** It is a"
    )
    add("  harness affordance for the multirepo layout, and it is the deviation recorded below.")
    caps = {label: timeouts.get(key) for key, label, _ in shown}
    if len(set(caps.values())) > 1:
        add(
            "- **The per-trial caps differ**: "
            + ", ".join(f"{label} {cap}s" for label, cap in caps.items())
            + ","
        )
        add(
            "  because arm X's budget is the product's own declared execution timeout while the agent"
        )
        add("  arms' is empirical. Arm A and arm B share theirs, being the same subprocess.")
    # This sentence names the day the agent arms' dollar ceiling was removed, so the same wording
    # is true re-rendered over a run from either side of it.
    add("- **Only arm X carries a dollar bound** — its ceiling is enforced between trials, and it")
    add("  is bounded by its cap and by `max_tokens` per role. The agent arms carried an in-flight")
    add("  `--max-budget-usd` until 2026-08-27, when the sibling alignment removed it; since then")
    add("  their only per-trial guard is the wall clock.")
    add("- **Arm X is a parity variant of the product since 2026-08-27**: every role holds the")
    add("  whole Lorekeeper server, a `git_fetch` tool scoped to `git clone`/`git ls-remote`, a")
    add("  blanket `bash` shell matching the agent arms' unscoped `Bash` grant, and")
    add("  — for the host-side roles — a workspace-jailed `file_editor` (the acceptEdits")
    add("  equivalent; a jail refusal returns as a tool error rather than ending the run, and")
    add("  the Executer edits in its container as always), while the shipped pipeline keeps its")
    add("  per-role scoping, no shell, write-free authority roles and halt-on-violation. A run")
    add("  from before that date carried the shipped shape.")
    add("")
    if layout == "multirepo" and task.start_repo:
        add("**And the workspace is not empty.** On this layout each arm starts with a clone of")
        add(
            f"`{task.start_repo}` plus a `scratch/` directory, not a bare tree — which is what makes"
        )
        add("reaching a peer repository cost a clone, and is the whole point of the layout.")
        add("")
    add("**How the numbers are counted.** `billed_tokens` is the honest total — uncached input +")
    add("cache creation + cache read + output — so every token an MCP result costs is counted")
    add(
        "against the arm that fetched it. `MCP calls` counts calls that *executed*; a refusal lands"
    )
    add(
        "in `permission denials`, which the `Guardrail` produces by raising, so it is visible only as"
    )
    add("*attempted − completed*.")
    add("")
    add("**Both arms' behavioural counters are observations, but from two different instruments.**")
    add("Arm B's come from its `stream-json` transcript (`accounting.parse_stream`); arm X has no")
    add(
        "transcript, so `autonomous_agent/activity.py`'s `RoleActivityRecorder` counts per role into"
    )
    add("the ledger. They are the same *definition* measured two ways, not one measurement. Two")
    add("disclosure rules follow from that and are enforced in the tables below rather than")
    add("footnoted: a `cache_unmeasured` run says so, because zeros there are blindness and not a")
    add(
        "finding; and a trial whose `GraphResult` did not survive carries a `usage.partial` marker in"
    )
    add("the table itself, because its numbers are then a floor and not a total. Neither marker")
    add("appears below unless it applies — that is the point of them.")
    add("")
    add(
        "**A zero in the MCP rows of any report generated before 2026-08-18 is a bug, not a count**"
    )
    add("— the classifier tested for the CLI's `mcp__` prefix, which Strands' `MCPClient` never")
    add(
        "applies to the server's raw names (`search_code`, `get_component`, …), so arm X's MCP count"
    )
    add("was a structural zero. Defect H9 in `ABX_REPORT.md`. One residual ambiguity, stated")
    add("rather than papered over: `activity_totals` returns `{}` for a ledger nobody instrumented")
    add("and the harness flattens that to `0`, so an all-zero arm-X column cannot by itself")
    # The recourse names `trace.jsonl`: on the harness path there is no `ledger.json`
    # on disk at all - `abx_harness` drives `cli.drive()` and reads the ledger it is handed back in memory,
    # so the arm-X run directory holds the documents, `seed.json`, `trace.jsonl` and `workspace/` and
    # nothing else. `trace.jsonl` is the per-call log `recount_events` reads and the one
    # `counter_audit` reconciles against the live counters.
    add("distinguish *no calls* from *no recorder*. What settles it is the run's own")
    add('`trace.jsonl`: one `{"node": "tool", "phase": "attempt"}` record per call, named, which')
    add(
        "is what `counter_audit` recounts from — so **no recorder** leaves that file with no `tool`"
    )
    add("records at all, and **no calls** leaves it with the rest of the run's events and none of")
    add(
        "those. (There is no `ledger.json` in an arm-X run directory on this harness path: `abx_harness`"
    )
    add("drives `cli.drive()` and is handed the ledger in memory.)")
    add("")
    add("**Trial-to-trial variation, same arm, same configuration.** **Not measurable here** — one")
    add("trial per arm has no spread, and a CV over one sample is undefined rather than zero. The")
    add(f"figures below are **another instrument's measurement**, {NOISE_FLOOR_GENERATION}:")
    add("")
    # **A column per arm *shown*, and arm A has no row in `NOISE_FLOOR` for any task** - so it renders
    # `_not measured_`, which is the only honest cell. `NOISE_FLOOR`'s own docstring forbids borrowing
    # another arm's or another generation's spread, and arm A's would be the worst possible borrow: it
    # is the arm with no grounding, so there is no reason its trial-to-trial spread should resemble
    # arm B's, and screening an arm-A difference against arm B's CV would be a calibration against
    # work arm A did not do.
    add("| task | " + " | ".join(f"{label} (cost · tokens · wall)" for _, label, _ in shown) + " |")
    add("|" + "|".join(["---"] * (1 + len(shown))) + "|")
    for task_id, per_arm in sorted(NOISE_FLOOR.items()):
        cells = []
        for arm_key, _, _ in shown:
            f = per_arm.get(arm_key)
            cells.append(
                f"{f['cost']} · {f['tokens']} · {f['wall']} (n={f['n']})" if f else "_not measured_"
            )
        marker = " **← this task**" if task_id == task.id else ""
        add(f"| `{task_id}`{marker} | " + " | ".join(cells) + " |")
    add("")
    if has_zero:
        add(
            "**No arm-A spread has ever been measured, for any task**, which is why its column above"
        )
        add(
            "is empty rather than filled from arm B's. Arm A is the arm with *no* grounding, so there"
        )
        add(
            "is no reason its trial-to-trial variation should resemble that of an arm which has some,"
        )
        add(
            "and screening an arm-A difference against arm B's CV would calibrate against work arm A"
        )
        add(
            "did not do. **So this document's `B ÷ A` multiple has no noise floor at all** — it is one"
        )
        add(
            "pair against an unmeasured background, which is weaker than the `X ÷ B` multiple beside"
        )
        add("it, and the two must not be read with the same confidence.")
        add("")
    if task.id in NOISE_FLOOR:
        # `.get` throughout, matching the table above: an entry with a spread for only one arm is a
        # shape this constant explicitly contemplates, and a `KeyError` inside
        # `render_report`, which `main` calls *after* both arms have been paid for,
        # would cost the whole report rather than one cell.
        own = NOISE_FLOOR[task.id]
        own_a_f, own_b_f = own.get("b") or {}, own.get("x") or {}
        add(f"**Read this run against its own task's row, per arm.** On `{task.id}` arm B's cost")
        add(
            f"spread is {own_a_f.get('cost', '_not measured_')} (n={own_a_f.get('n', '?')}) and arm"
            f" X's is {own_b_f.get('cost', '_not measured_')}"
        )
        add(
            f"(n={own_b_f.get('n', '?')}). They are **not interchangeable**, and using the wider one"
            " as a"
        )
        add(
            "single screen for both arms is the defect this section used to carry: until 2026-08-18"
        )
        add(
            f"it printed {SUPERSEDED_NOISE_FLOOR['cost']} as *this harness's* noise floor, which is"
        )
        add(f"in fact {SUPERSEDED_NOISE_FLOOR['provenance']}.")
    else:
        add(f"**No same-generation spread has been measured for `{task.id}`**, so none is quoted.")
        add("Borrowing another task's would be a screen calibrated on work this is not.")
    add("")
    add(f"One bound on the table above: {NOISE_FLOOR_ARM_X_CAVEAT}")
    add("")
    add(
        "**Scoring.** The score is an **invariant** derived from the diff — does the change actually"
    )
    add("work end to end across a service boundary — not a file list. `recall` against a reference")
    add("file set is reported beside it as description only: an arm can satisfy the ask by another")
    add("valid route and score low. Every figure below is reported as measured, with no threshold")
    add("applied.")
    add("")
    add("---")
    add("")
    add("---")
    add("")

    # --- infrastructure ------------------------------------------------------
    add("## Infrastructure cost of the knowledge base")
    add("")
    add("Not run-specific: this is what it costs to build and hold the knowledge base the trials")
    add("query. **Two things differ from the template's version of this section, and both change")
    add(
        "what the numbers mean.** First, the figures below were measured by the **sibling** harness"
    )
    add(f"(`{SIBLING_REPORT}`), not here, and are quoted as that harness's")
    add("result. Second — and this is the one that matters — in that harness only arm B held the")
    # **Whether the KB build cost is attributable depends on whether an arm exists that does not use
    # it**, so this cannot be one sentence. Without arm A every arm queries the same knowledge base and
    # the cost is the experiment's; with arm A there is an arm that does not query it at all, which is
    # exactly the sibling's situation - and it matters more than wording, because the $2.87 is a real
    # cost of the grounding that a `B ÷ A` **token** multiple leaves out entirely. The shared opening
    # clause is repeated in both branches rather than added before them, which keeps each branch's
    # line breaks its own. ("arm B" in that clause is the SIBLING harness's pipeline-free grounded
    # arm, its own naming - not this harness's arm B.)
    if has_zero:
        add("MCP server, so the build cost was a cost *of arm B*. **Here arms B and X query the")
        add("same knowledge base and arm A does not**, which is the")
        add("sibling's situation rather than this harness's usual one. So for the `B ÷ A` pair the")
        add(
            "build cost *is* attributable — to the grounded side — and **the `B ÷ A` multiple below"
        )
        add("does not include it**: that multiple is over recorded model tokens, and building the")
        add(
            "knowledge base is a cost arm A never paid. For the `X ÷ B` pair it remains a cost of the"
        )
        add("experiment, since both of those arms query it, and no part of it is orchestration.")
    else:
        add("MCP server, so the build cost was a cost *of arm B*. **Here both arms query the same")
        add(
            "knowledge base**, so it is a cost of the experiment and not of either arm, and no part of"
        )
        add("it can be attributed to orchestration.")
    add("")
    add("### One-time build - 47 spaces, 6,215 components")
    add("")
    add(
        "**Billed, from Cost Explorer** (2026-08-08, the ingest that built this KB), as measured in"
    )
    add("the sibling harness:")
    add("")
    add("| Line item | Billed $ |")
    add("|---|---|")
    add("| Haiku 4.5 — summary output | $1.390 |")
    add("| Sonnet 5 — overview output | $0.521 |")
    add("| Haiku 4.5 — summary input | $0.547 |")
    add("| Sonnet 5 — overview input | $0.340 |")
    add("| Cohere Embed v4 — input | $0.052 |")
    add("| S3 Vectors + S3 PUT/GET | $0.017 |")
    add("| | **$2.87** |")
    add("")
    # $0.017, not the $0.012 the sibling's prose says: its own table gives S3 Vectors $0.014 plus
    # S3 PUT/GET $0.003, and $2.87 - $0.017 is 99.41% of $2.87 while $0.012 would give 99.58%. The
    # sibling report contradicts itself here; this one follows its table.
    add("**Model inference is 99.4% of it**; storage and requests are $0.017. This is a per-ingest")
    add("LLM cost, not an infrastructure cost.")
    add("")
    add("### Monthly steady state - storage held plus 1,000 MCP queries")
    add("")
    add("| Line item | Extended |")
    add("|---|---|")
    add("| S3 Vectors storage + `QueryVectors` | $0.0043 |")
    add("| S3 Standard storage | $0.0005 |")
    add("| Query embeddings + S3 GETs | $0.0023 |")
    # $0.0071: the three rows sum to 0.0071, and the sibling's unrounded quantities give 0.0070674.
    # Its published total of $0.0072 is a last-place rounding artefact; the rows are what is checkable.
    add("| | **$0.0071/mo** |")
    add("")
    add("Modelled, not billed, in the sibling harness: that KB had not been held for a full month,")
    add("and the account's S3 line is dominated by unrelated buckets.")
    add("")
    add("### What this means against the A/B result")
    add("")
    add("**No break-even is computable here, in either direction, and the template's calculation")
    add("does not transfer.** It divides a per-trial *saving* into the build cost to get a payback")
    add("in runs. This pair has no saving to amortise: the arm under test **cost")
    add(f"{ratio(a_bedrock[0], b_bedrock[0]) if comparable else 'not comparably'} as much**, not")
    add("less. And one pair could not size a saving even if the sign were the other way.")
    add("")
    add("The one thing that does transfer is the order of magnitude: **$2.87** to build the whole")
    add(
        f"knowledge base against **${b_bedrock[0]:.4f}** for this single arm-X execution."
        if b
        else "knowledge base against the cost of a single arm-X execution."
    )
    add(
        "**The two are different classes of number and the comparison is only a scale check** — the"
    )
    add("$2.87 is *billed*, from Cost Explorer in the sibling harness, and the arm-X figure is a")
    add("*model* over recorded tokens for a run whose own actual charge was $0.00. Do not read a")
    add(
        "ratio into it. Whatever separates these arms, the knowledge base is not where the money is."
    )
    add("")
    add("")

    # --- at a glance ---------------------------------------------------------
    add("## Runs at a glance")
    add("")
    add("**One execution, one row.** The benchmark writes one execution per report by design — it")
    add("is not a cumulative document; a rerun under the same `--run-id` skips every recorded")
    add(
        "`(arm, trial)` and says so (31/10/2026), never silently doing nothing and reporting success."
    )
    add(
        "The multi-trial statistics live in this report's *Trials and statistics* section since "
        "31/10/2026 (feature *One benchmark entry point*, rendered when any arm holds more than one "
        "trial); until that day the measurement report for "
        f"this harness was `{RETIRED_REPORT}`, rendered by `{RETIRED_STATISTICS_MODULE}` from a "
        "run's "
        "journal (named `AA_REPORT.md` until 17/09/2026), and before 17/09/2026 the name belonged to "
        "the human-kept cumulative report, whose generation 1–4 half is "
        f"`{RETIRED_REPORT_ARCHIVE}` (neither is in this checkout)."
    )
    add("")
    # One cost column and one status column per arm shown, so a three-arm run does not have to
    # squeeze arm A into a cell labelled for another arm. The `single pair` column stays the
    # orchestration pair (`X ÷ B`); arm A's own multiple lives in the executive summary, which is
    # the only place a reader looks for it, and repeating it here would give two columns the same
    # heading.
    glance_cost = " | ".join(f"{label} cost" for _, label, _ in shown)
    glance_status = " | ".join(f"{label} status" for _, label, _ in shown)
    add(f"| run | task | layout | {glance_cost} | single pair | {glance_status} |")
    add("|" + "|".join(["---"] * (4 + 2 * len(shown))) + "|")
    add(
        f"| `{run_id}` | `{task.id}` | "
        + (
            f"**{len(corpus.service_glob and ()) or 47} repos**"
            if layout == "multirepo"
            else "monorepo"
        )
        + " | "
        + " | ".join(_bedrock_cost_cell(t) for _, _, t in shown)
        + f" | {ratio(a_bedrock[0], b_bedrock[0])} | "
        + " | ".join(f"`{trial_outcome.status_cell(t)}`" for _, _, t in shown)
        + " |"
    )
    add("")
    add("There is **no** delta column in percent and **no** 'B cheaper in x/n' count: one pair per")
    add("row cannot support either. The multiple above is arithmetic over two observations.")
    add("")
    add(
        "**No negative control ran, so the template's control subsections have no counterpart here.**"
    )
    add(
        f"This execution ran the product task only (`negative control? {task.is_negative_control}`);"
    )
    add(
        "the template pairs each product run with a `local-validation-v1` control precisely so that"
    )
    add("an advantage appearing where there is nothing to discover invalidates the rest. **This")
    add("report therefore has no such check**, and that is a real gap in it, not a formatting")
    add("difference. `autonomous_agent/harness/abx_harness.py` runs the control pair.")
    add("")
    add("---")
    add("")

    # --- the run -------------------------------------------------------------
    add(f"## Run 1 - `{run_id}`")
    add("")
    add("*Three subsections below — arm X's structure, gate and invariant, handoff capture — are")
    add("additions: the template's subject has no roles, no gates and no handoffs to report, and")
    add("they are where this harness's own detail lives.*")
    add("")
    # The opening, then the ask, with the middle elided - the shape the template uses for this
    # same task. `...` marks omitted text only, so paragraphs that are merely adjacent are joined
    # with a space and the ellipsis appears once, where prose was actually dropped.
    prompt_paras = [p.strip().replace("\n", " ") for p in task.prompt.split("\n\n") if p.strip()]
    scenario = prompt_paras[0] if prompt_paras else task.title
    if len(prompt_paras) > 2:
        ask = prompt_paras[2].split(". ")[0].rstrip(".")
        scenario = f"{scenario} ... {ask}."
    elif len(prompt_paras) > 1:
        scenario = f"{scenario} {prompt_paras[1]}"
    add(f'**Scenario** (`{task.id}`): *"{scenario}"*')
    add("")
    if task.start_repo and task.expect_touched:
        landing_repos = [f"`{s}`" for s in task.expect_touched]
        where = (
            " and ".join(landing_repos)
            if len(landing_repos) < 3
            else ", ".join(landing_repos[:-1]) + " and " + landing_repos[-1]
        )
        neither = "neither" if len(landing_repos) == 2 else "none"
        add("The prompt names neither the configuration owner nor the consumer. The trial starts")
        add(f"inside `{task.start_repo}`; the work must land in {where}, **{neither} of which the")
        add("starting repository names** — discovery *is* the task.")
        add("")
    if layout == "multirepo":
        # A polyrepo corpus's count is its members'; the train-ticket figure is a literal.
        repositories = len(corpus.members) if corpus.kind == "polyrepo" else 47
        add(
            f"**Layout.** The estate is **{repositories} separate git repositories** served over "
            "`git://`, not one"
        )
        add("checkout. Reading another repository's contents costs a clone.")
        add("")
    add("| | |")
    add("|---|---|")
    add(f"| negative control? | {task.is_negative_control} |")
    add(f"| corpus | {_corpus_pin(corpus)} |")
    # The build environment: which overlay every worktree - arms A, B, X and
    # the gate's baseline - carried, and which image arm X built in. Both from
    # `run-meta.json`, so a re-render says which JDK the run built under; a meta
    # without the keys reads *not recorded*.
    add(
        "| corpus overlay | "
        + (
            f"`{corpus_overlay}` — the root pom's build tooling moved for the gate's JDK "
            "(`autonomous_agent.harness.corpus_overlay`; Lombok, Byte Buddy, jacoco), the language level "
            "unchanged; every worktree and the baseline carried it"
            if corpus_overlay
            else (
                "_not recorded_"
                if toolchain == "maven"
                else "none — a Node corpus carries no build-tooling overlay"
            )
        )
        + " |"
    )
    add(
        "| arm X sandbox image | "
        + (
            f"`{sandbox_image}` — "
            + (
                (
                    "the harness default since 24/09/2026: the gate's own image, so the Executer "
                    "built under the JDK the gate scored under"
                    if toolchain == "maven"
                    else f"the harness default: the gate's own image, the {gate_label} gate's "
                    f"`{gate_image}`"
                )
                if sandbox_image == gate_image
                else "the operator's `AA_SANDBOX_IMAGE`/`sandbox_image`, not the gate's "
                f"`{gate_image}`"
            )
            if sandbox_image
            else "_not recorded_"
        )
        + " |"
    )
    if toolchain == "maven":
        add(f"| gate modules | {', '.join(task.modules) or 'none declared'} |")
    else:
        # The Node gate judges every repository an arm touched against that repository's own
        # baseline; the task's reference set is what recall is scored against, not a build list.
        add(
            "| gate repositories | every repository the arm touched, each against its own baseline "
            f"at gate time (reference set: {', '.join(task.modules) or 'none declared'}) |"
        )
    add(f"| invariant | `{task.invariant or 'none declared'}` |")
    # **One row per arm that ran, not a fixed pair**: an arm that did not run has no row.
    # The *epistemic class* differs by arm and is stated
    # per row: the agent arms' ids are **observed** from the CLI's own `modelUsage`, arm X's is
    # **attributed from configuration** because Strands records no model id on any result object.
    for key, label, trial in shown:
        if key == PIPELINE_ARM:
            ids = sorted({m.model_id for m in trial.metrics.usage.models if m.attributed})
            note = "**attributed from configuration**; Strands records no model id on any result object"
        else:
            ids = sorted({m.model_id for m in trial.metrics.usage.models if not m.attributed})
            note = "**observed**, from the CLI's own `modelUsage`"
        add(f"| model, {label} | {', '.join(f'`{m}`' for m in ids) or '_not recorded_'} — {note} |")
    add(
        f"| region | `{os.environ.get('AWS_REGION', 'unset')}`; pricing assumes "
        f"`{BEDROCK_PRICED_REGION}`"
        + (
            ""
            if os.environ.get("AWS_REGION") == BEDROCK_PRICED_REGION
            else " — **MISMATCH, the cost figures below do not apply**"
        )
        + " |"
    )
    add(
        "| `CLAUDE_CODE_USE_BEDROCK` | "
        + (
            f"`{os.environ['CLAUDE_CODE_USE_BEDROCK']}` (inherited from the operator's "
            "environment — nothing in the harness sets it since 2026-08-27; before that "
            "`abx_harness.arm_a_env` forced `1`)"
            if "CLAUDE_CODE_USE_BEDROCK" in os.environ
            else (
                "unset in the operator's environment — the agent arms' provider is whatever "
                "the operator's settings decide (the harness stopped forcing `1` on "
                "2026-08-27), so **do not assume one account or one billed price list**"
            )
        )
        + " |"
    )
    add(
        "| per-trial cap | "
        + " · ".join(f"{label} {timeouts.get(key, 0)}s" for key, label, _ in shown)
        + " |"
    )
    failing = sum(1 for outcome in gate.baseline.values() if outcome == "fail")
    if toolchain == "maven":
        add(
            f"| gate runtime | `{gate.runtime or 'none'}` · baseline {len(gate.baseline)} tests, "
            f"{failing} already failing on untouched code |"
        )
    else:
        add(
            f"| gate runtime | `{gate.runtime or 'none'}` · {gate_label} gate, baselines per "
            "touched repository at gate time |"
        )
    # What gates in sequence cost this run.
    add(gate_wait_row(t for rows in trials.values() for t in rows))
    add(f"| deviations | {'; '.join(deviations) or 'none'} |")
    add(f"| arm scheduling | {scheduling_cell(record)} |")
    # Which dependency snapshot seeded the arms - after the scheduling row, whose
    # place is beside `deviations`.
    add(f"| cache snapshot | {cache_snapshot_cell(cache_baseline, toolchain)} |")
    # The backend row, for the agentcore generation only.
    if backend_line := backend_row(backend, toolchain):
        add(backend_line)
    add(
        "| harness code pin | **none — this checkout is not a git repo**; only the corpus SHA "
        "is pinned |"
    )
    add("")
    # **Read from `task.hypothesis`, and quote only what is actually there.** The staleness claim
    # is made only when a removed mechanism is
    # genuinely named in the text being quoted.
    hypothesis = (getattr(task, "hypothesis", "") or "").strip()
    if hypothesis:
        stale_markers = [
            phrase
            for phrase in (
                "re-invokes a developer",
                "rejected story",
                "review gate",
                "reviewer role",
                "developer tier",
                "five developers",
                "per round",
            )
            if phrase in hypothesis
        ]
        add(f"**Hypothesis.** Filed in `{TASK_REGISTRY}` and quoted below as filed, because a")
        add("hypothesis edited after the fact is not a hypothesis.")
        add("")
        add(f"> {hypothesis}")
        add("")
        if stale_markers:
            add(
                "**It is stale, and that has to be said before it is read.** It reasons about "
                + ", ".join(f"`{m}`" for m in stale_markers)
                + " —"
            )
            add(
                "mechanisms of the **review loop and the five-way developer fan-out, both deleted on"
            )
            add(
                "2026-08-17** when every role became single-pass. The architecture it predicts about"
            )
            add("was not the one that ran, so its cost prediction cannot be scored against this")
            add("execution and its falsification condition names something that no longer exists.")
            add("")

    # Declared once, for the same reason `## What this does not establish` declares itself: a reader
    # comparing this against the template should not have to work out which subsections are ours.
    add("*Three subsections below — Arm X's structure, Gate and invariant, Handoff capture — are")
    add("additions to the template. The pipeline has roles, gates and handoffs that a single agent")
    add("does not, and there is no template section for them.*")
    add("")

    # --- cost per trial
    add("### Cost, per trial")
    add("")
    add("| trial | " + " | ".join(label for _, label, _ in shown) + " | single pair |")
    add("|" + "|".join(["---"] * (2 + len(shown))) + "|")
    add(
        "| 1 | "
        + " | ".join(_bedrock_cost_cell(t) for _, _, t in shown)
        + f" | {ratio(a_bedrock[0], b_bedrock[0])} |"
    )
    add("")
    add("Two figures per arm, both modelled, neither an invoice:")
    add("")
    add("| | " + " | ".join(label for _, label, _ in shown) + " |")
    add("|" + "|".join(["---"] * (1 + len(shown))) + "|")
    add(
        "| Bedrock `us-east-1` in-region, modelled | "
        + " | ".join(_bedrock_cost_cell(t, how=True) for _, _, t in shown)
        + " |"
    )
    add(
        "| Anthropic first-party list, modelled | "
        + " | ".join(f"${first_by_arm[k]:.4f}" for k, _, _ in shown)
        + " |"
    )

    def _provider_reported(key: str, trial: Trial) -> str:
        """What the arm's own runner reported, per arm. **Arm A and arm B share this shape and arm X
        has none** - both agent arms are a `claude` subprocess whose `result` event carries
        `total_cost_usd`, computed on the *first-party* list whatever `CLAUDE_CODE_USE_BEDROCK` sent
        the traffic to; arm X is in-process and the field is `null`, which does not mean $0."""
        if key == PIPELINE_ARM:
            return (
                "**none exists** — arm X is in-process and has no provider cost figure; the field "
                "is `null`, which does not mean $0"
            )
        if trial.metrics.cost_usd is None:
            return "_none_"
        return (
            f"${trial.metrics.cost_usd:.4f} — computed on the **first-party** list "
            "although the traffic went to Bedrock"
        )

    add(
        "| provider-**reported** by the arm's own CLI | "
        + " | ".join(_provider_reported(k, t) for k, _, t in shown)
        + " |"
    )
    # The ratio rows below occupy the label column and one value cell, so they need the table's
    # remaining columns as empties: the table is `1 + len(shown)` wide and such a row fills two of
    # them, hence `len(shown) - 1`.
    cost_pad = " |" * (len(shown) - 1)
    # **A ratio needs two totals, and a partial trial has none**: an arm X that crashed with no
    # `GraphResult` would print `0.00×` — a number, formatted exactly
    # like a finding, for a cost nobody measured. Suppressed rather than annotated, because a reader
    # skimming a table reads the figure and not the footnote; the reason takes the row's place.
    if uncomparable_names:
        # **One reason per cause, and each named against the arms it applies to**: assembled per
        # cause, so the row cannot name a cause that does
        # not apply to any arm.
        causes = []
        if partial_names:
            causes.append(f"{', '.join(partial_names)} reported only a floor")
        if unmeasured_names:
            causes.append(
                f"{', '.join(unmeasured_names)} reported no usage at all, and a completed model "
                "call cannot cost nothing"
            )
        if incomplete_names:
            causes.append(
                f"{', '.join(incomplete_names)} did not complete, so its figures are the cost of "
                "how far it got and not of the task"
            )
        add(
            f"| single-pair ratio | **not computed** — {'; '.join(causes)}, "
            f"so a ratio over it would be a number without a measurement behind it |{cost_pad}"
        )
    else:
        # **Each pair asks independently, and neither is nested inside the other's condition**:
        # `--arm A+B` has no pipeline arm and still prints its grounding multiple here, as the
        # executive summary does.
        rows: list[tuple[str, float]] = []
        # A partial stream's figure is None here - an estimate, in no quotient -
        # and reads as unpriced to the two tests below, exactly as a row that priced nothing does.
        z_usd, a_usd, b_usd = (v[0] or 0.0 for v in (z_bedrock, a_bedrock, b_bedrock))
        if comparable_ab and a_usd > 0 and b_usd > 0:
            # `(X ÷ B)` is spelled out in the label.
            rows.append(("single-pair ratio (X ÷ B), Bedrock list", b_usd / a_usd))
            if a_first > 0 and b_first > 0:
                rows.append(("single-pair ratio (X ÷ B), first-party list", b_first / a_first))
        if comparable_za and z_usd > 0 and a_usd > 0:
            rows.append(
                (
                    (
                        "single-pair ratio (B ÷ A), Bedrock list — "
                        + (
                            "**not a grounding figure on this run**, see the caution above"
                            if grounding_unused
                            else "**what the grounding cost**"
                        )
                    ),
                    a_usd / z_usd,
                )
            )
            if z_first > 0 and a_first > 0:
                rows.append(("single-pair ratio (B ÷ A), first-party list", a_first / z_first))
        for label, quotient in rows:
            add(f"| {label} | {quotient:.2f}× |{cost_pad}")
        if not rows:
            # Never silently absent: a missing row reads as an oversight, a named refusal does not.
            # And the reason names the arms that ran.
            ran_names = ", ".join(label for _, label, _ in shown) or "no arm"
            add(
                f"| single-pair ratio | **not computed** — no pair here differs in one variable and "
                f"prices above zero on both sides ({ran_names} ran) |{cost_pad}"
            )
    add("")
    add("**Why these labels.**")
    add("")
    add("- **Both figures are modelled and neither is an invoice.** The actual charge for Claude")
    add("  Opus 5 in this account is **$0.00** — `UnblendedCost` 0.000000 on every opus-5")
    add("  dimension, record type `Usage`, no credit records. There is no bill to substitute.")
    add("- The agent arms' CLI figure is *provider-reported*, not billed: the CLI computes")
    add("  `total_cost_usd` from its own price table, which is the **first-party** list, whether")
    add("  or not `CLAUDE_CODE_USE_BEDROCK` sent the request to Bedrock.")
    if _one_model_only(ran):
        add("- Both arms ran **only Claude Opus 5**, whose Bedrock in-region premium is a uniform")
        add("  1.10× across every dimension, so the ratio above is the same on either price list —")
        add("  choosing a list cannot move it, only mixing two can. **This does not generalise:**")
        add("  Sonnet 5 is 0.733× its first-party list, so a mixed-tier run's ratio is")
        add("  list-dependent.")
    else:
        add("- The arms did **not** both run a single Opus 5 model, so the ratio is stated per")
        add("  price list and is **not** list-invariant.")
    add("- Arm X's per-model split is **attributed from configuration**, not reported by a")
    add("  provider. Same string as the agent arms' model id; different epistemic class.")
    add("- Cache writes are priced at the **5-minute** TTL, which is what")
    add('  `cache_control: {"type": "ephemeral"}` gets with no explicit `ttl`. `Usage` cannot')
    add("  tell a 5-minute write from a 1-hour one.")
    add("- Rates pinned from AWS's published price document, publicationDate")
    add(f"  2026-08-14T09:45:46Z; `{PRICING_TEST}` re-checks them.")
    add("")

    # --- full table
    add("### Full table (observed, n=1)")
    add("")
    add(
        "The template's version of this table is `(median, min-max)` over five or seven trials. **At"
    )
    add("n=1 there is no median and no range**, so every cell is the one observed value and the Δ")
    add("column is arithmetic over two observations — not an effect size, and not a finding.")
    add("")
    # **Δ columns, one per adjacent pair that means something.** `Δ X vs B` is orchestration and
    # `Δ B vs A` is the grounding; there is deliberately no `Δ X vs A`, because arm X differs from
    # arm A in *both* variables and a single percentage over two changes attributes neither.
    delta_cols = (["Δ B vs A"] if lk_col else []) + (["Δ X vs B"] if ab_col else [])

    def deltas(zv: Any, av: Any, bv: Any) -> str:
        """The Δ cell(s) for one metric, `|`-separated, in the same order as `delta_cols`."""
        parts = ([signed_pct(zv, av, ok=comparable_za)] if lk_col else []) + (
            [signed_pct(av, bv)] if ab_col else []
        )
        return tail_cells(parts)

    add(
        "| metric (observed, n=1) | "
        + " | ".join(f"{label} (n=1)" for _, label, _ in shown)
        + tail_cells(delta_cols)
        + " |"
    )
    add("|" + "|".join(["---"] * (1 + len(shown) + len(delta_cols))) + "|")
    add(
        "| cost USD, Bedrock list | "
        + " | ".join(_bedrock_cost_cell(t, dollar=False) for _, _, t in shown)
        + deltas(z_bedrock[0], a_bedrock[0], b_bedrock[0])
        + " |"
    )

    # Which snapshot seeded each arm; a pair on two snapshots is not a ratio,
    # which is what every `—` in the pair columns above says when this row's cells disagree.
    def snapshot_of(t: Trial | None) -> str:
        return (t.cache_baseline_digest[:12] or "unset") if t is not None else "_did not run_"

    def snapshot_pair(x: Trial | None, y: Trial | None) -> str:
        if x is None or y is None:
            return "—"
        return "same snapshot" if _same_snapshot(x, y) else "snapshots differ; not pooled"

    add(
        "| cache snapshot | "
        + " | ".join(snapshot_of(t) for _, _, t in shown)
        + tail_cells(
            ([snapshot_pair(z, a)] if lk_col else []) + ([snapshot_pair(a, b)] if ab_col else [])
        )
        + " |"
    )
    for label, getter in (
        ("wall-clock", lambda t: wall_clock_text(t.metrics.wall_clock_s)),
        ("turns", lambda t: t.metrics.turns),
        ("tool calls", lambda t: t.metrics.tool_calls),
        ("MCP calls", lambda t: t.metrics.mcp_calls_executed),
        ("MCP calls failed", lambda t: t.metrics.mcp_calls_failed),
        # `None` is "not recorded" (a stream with no terminal `result` event), and must
        # not render as the word "None" beside real counts; `—` is the same claim every other
        # unmeasured cell makes.
        # Tool calls the CLI refused (a permission rule, a deny rule) - the one place *denied* is
        # the right word. Not an MCP figure: a `Write` refusal counts here.
        (
            "permission denials",
            lambda t: "—" if t.metrics.denied_tool_calls is None else t.metrics.denied_tool_calls,
        ),
        # The token rows count what the cost was priced over - all of them,
        # so the four counters still add up to the billed row beside them.
        ("billed tokens", lambda t: f"{pricing_usage(t)[0].billed_tokens:,}"),
        ("uncached input", lambda t: f"{pricing_usage(t)[0].input_tokens:,}"),
        ("cache creation", lambda t: f"{pricing_usage(t)[0].cache_creation_tokens:,}"),
        ("cache read", lambda t: f"{pricing_usage(t)[0].cache_read_tokens:,}"),
        ("output tokens", lambda t: f"{pricing_usage(t)[0].output_tokens:,}"),
        ("total input (cache included)", lambda t: f"{pricing_usage(t)[0].total_input_tokens:,}"),
        ("repos cloned", lambda t: t.metrics.repos_cloned),
    ):
        # **The Δ needs the raw number, not the formatted cell**, which is why this mapping exists at
        # all: `cell` renders `"2,454,338"` and a percentage cannot be taken over a string. One
        # accessor per metric, whatever the arm count. A label
        # absent from it renders `—`, for the rows where a
        # percentage is meaningless.
        numeric: dict[str, Any] = {
            "wall-clock": lambda t: t.metrics.wall_clock_s,
            "turns": lambda t: t.metrics.turns,
            "tool calls": lambda t: t.metrics.tool_calls,
            "MCP calls": lambda t: t.metrics.mcp_calls_executed,
            "billed tokens": lambda t: pricing_usage(t)[0].billed_tokens,
            "uncached input": lambda t: pricing_usage(t)[0].input_tokens,
            "cache creation": lambda t: pricing_usage(t)[0].cache_creation_tokens,
            "cache read": lambda t: pricing_usage(t)[0].cache_read_tokens,
            "output tokens": lambda t: pricing_usage(t)[0].output_tokens,
            "repos cloned": lambda t: t.metrics.repos_cloned,
        }
        pick = numeric.get(label)
        raw = tuple(pick(t) if (pick and t is not None) else None for t in (z, a, b))
        add(
            f"| {label} | "
            + " | ".join(cell(t, getter) for _, _, t in shown)
            + deltas(raw[0], raw[1], raw[2])
            + " |"
        )
    # `same` / `—` in the Δ column for these three: they are not quantities, so a percentage over
    # them is meaningless, and the word is repeated once per Δ column so the row keeps the width.
    same = tail_cells(["same"] * len(delta_cols))
    dash = tail_cells(["—"] * len(delta_cols))
    add(
        "| recall vs `expect_touched` | "
        + " | ".join(
            cell(
                t,
                lambda tr: trial_outcome.recall_cell(
                    tr.score,
                    unscored(tr, tr.score.recall if tr.score.recall is not None else "n/a"),
                ),
            )
            for _, _, t in shown
        )
        + f"{same} |"
    )
    # `None` has two readings and the cell keeps them apart: a task with no reference set has no
    # figure to take (`n/a`); a trial with a reference set but no per-service gate verdict - a
    # journal without the field, and any gate that did not run - has one it could not record.
    add(
        "| correct recall | "
        + " | ".join(
            cell(
                t,
                lambda tr: unscored(
                    tr,
                    (
                        tr.score.correct_recall
                        if tr.score.correct_recall is not None
                        else ("n/a" if not tr.score.expected else "not recorded")
                    ),
                ),
            )
            for _, _, t in shown
        )
        + f"{same} |"
    )
    add(
        "| invariant held | "
        + " | ".join(
            cell(
                t,
                lambda tr: (
                    "held, this one trial"
                    if tr.score.invariant_held
                    else ("not held" if tr.score.invariant_held is not None else "n/a")
                ),
            )
            for _, _, t in shown
        )
        + f"{same} |"
    )
    # `complete`: did arm X's one Developer pass deliver every story of its design? Beside
    # `invariant held` because it is the other per-arm verdict a reader compares arms on, and with `—`
    # in the Δ cells like `over-reach` because it is not a quantity. `complete_cell` has the four
    # readings.
    add("| complete | " + " | ".join(cell(t, complete_cell) for _, _, t in shown) + f"{dash} |")
    add(
        "| over-reach | "
        + " | ".join(
            cell(t, lambda tr: unscored(tr, services(tr.score.overreach))) for _, _, t in shown
        )
        + f"{dash} |"
    )
    add(
        "| over-reach count | "
        + " | ".join(
            cell(t, lambda tr: unscored(tr, tr.score.overreach_count)) for _, _, t in shown
        )
        + f"{dash} |"
    )
    # `| |` per remaining column, so a caveat row keeps the table's width whatever the arm count is.
    pad = " |" * (len(shown) + len(delta_cols) - 1)
    # **Arm A's `MCP calls` and `MCP calls failed` are structural zeros and this table prints them
    # bare.** The executive summary labels its own MCP cell in place, but this table's rows come from a
    # generic per-metric loop, so labelling them there would mean special-casing two of thirteen
    # metrics inside it. A caveat row instead - the same shape as the `cache caveat` and `**PARTIAL**`
    # rows below, and for the same reason: a zero that means "there was nothing to count" must not be
    # printed like a zero that means "it counted nothing".
    if has_zero:
        add(
            "| MCP caveat, arm A | **STRUCTURAL ZERO** — arm A is granted no MCP server, so its "
            f"`MCP calls` and `MCP calls failed` above have one possible value and are not "
            f"observations. A Δ against them is suppressed for the same reason |{pad}"
        )
    for name, caveat_trial in (("arm A", z), ("arm B", a), ("arm X", b)):
        if caveat_trial is not None and caveat_trial.metrics.usage.cache_unmeasured:
            add(
                f"| cache caveat, {name} | **CACHE UNMEASURED** — no source reported a "
                f"cache key, so the zeros above are blindness, not a finding |{pad}"
            )
    # The same disclosure `token_log_line` makes on stdout, carried into the document a
    # human actually reads: an arm X that crashed with no `GraphResult`
    # would otherwise show a row of `0`s that a reader could only take for a pipeline
    # that spent nothing. A zero that means "not measured" must not be
    # printed in the same shape as a zero that means "none".
    for name, caveat_trial in (("arm A", z), ("arm B", a), ("arm X", b)):
        if caveat_trial is not None and caveat_trial.metrics.usage.partial:
            add(
                f"| **PARTIAL**, {name} | the numbers above are a **floor, not a total** — "
                f"no `GraphResult` survived this trial (`{caveat_trial.status}`), so tokens already "
                f"paid for are missing from every figure in this report |{pad}"
            )
    add("")
    # The `over-reach count` row's reading: one note per extra service, rendered only when
    # some arm has one - a paragraph that always reads "none" is a column that always reads zero.
    overreach_notes = [
        (label, service, str(note))
        for _, label, t in shown
        if isinstance(t.score.detail.get(OVERREACH_NOTES), dict)
        for service, note in sorted(t.score.detail[OVERREACH_NOTES].items())
    ]
    if overreach_notes:
        add(
            "**Over-reach notes.** One per service touched outside the task's reference set, at most"
        )
        add("two sentences each: *what* changed, from the diff and the gate's verdict for that")
        add("service, and *why*, from the arm's own account — the transcript sentence before its")
        add("first edit there (arms A/B) or the first plan task naming it (arm X) — quoted,")
        add("labelled and unverified.")
        add("")
        for label, service, note in overreach_notes:
            add(f"- {label}, `{service}` — {note}")
        add("")
    if b is not None and b.metrics.usage.by_role:
        add(
            "**Arm X, per role** — the axis the pipeline's cost actually varies on, and the one real"
        )
        add("within-run structure a single execution has:")
        add("")
        add("| role | uncached input | output | cache read | cache write |")
        add("|---|---|---|---|---|")
        for role, counts in sorted(b.metrics.usage.by_role.items()):
            add(
                f"| {role} | {counts.get('input_tokens', 0):,} | {counts.get('output_tokens', 0):,} "
                f"| {counts.get('cache_read_tokens', 0):,} | {counts.get('cache_creation_tokens', 0):,} |"
            )
        # The Developer's three assignments - the stories, the integration pass,
        # the test preflight - are three keys; their sum is the role's one figure.
        family = [
            counts
            for role, counts in b.metrics.usage.by_role.items()
            if role_family(role) == "developer"
        ]
        if len(family) > 1:
            total = {
                key: sum(int(counts.get(key, 0) or 0) for counts in family)
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "cache_read_tokens",
                    "cache_creation_tokens",
                )
            }
            add(
                f"| **developer (all)** | {total['input_tokens']:,} | {total['output_tokens']:,} "
                f"| {total['cache_read_tokens']:,} | {total['cache_creation_tokens']:,} |"
            )
        add("")
        add("Per-role sums are the *more* correct total where they disagree with the flat")
        add("graph-level counters, which add each execution's cumulative figure for a revisited")
        add("node. A node appearing twice in the node order below means the flat pair is inflated.")
        add("")

    # --- arm X structure
    add("### Arm X's structure")
    add("")
    add("| | |")
    add("|---|---|")
    add(f"| implementation | {cell(b, _implementation_mode)} |")
    add(f"| stories planned (`design.md`) | {cell(b, lambda t: t.metrics.stories_planned)} |")
    add(f"| tasks planned (`tasks.md`) | {cell(b, lambda t: t.metrics.tasks_planned)} |")
    add(f"| developer invocations | {cell(b, lambda t: t.metrics.developer_invocations)} |")
    add(f"| guidance per role | {cell(b, _guidance_cell)} |")
    add(
        f"| node order | {cell(b, lambda t: '`' + ' → '.join(t.metrics.node_order) + '`' if t.metrics.node_order else '_none recorded_')} |"
    )
    # **The container shape changes what the build line means, so it is reported beside it.** The
    # harness journals `sandbox` for exactly this reason: `mounted` is a container the product
    # created with the run workspace bind-mounted, `attached` is an operator's own container whose
    # mounts the product neither set nor can inspect, and on that path a build result cannot be
    # about this run's code. A reader who finds a build state has to be able to tell which produced it.
    add(
        f"| sandbox | {('`' + sandbox_state + '`') if sandbox_state else '_not recorded_'}"
        + (
            " — an operator's own container, joined; a Docker mount can only be set at creation, so "
            "the run workspace was **not** inside it"
            if sandbox_state == "attached"
            else ""
        )
        + " |"
    )
    add(
        f"| build, as the integration pass reported it | {('`' + build_line + '`') if build_line else '_not recorded_'} |"
    )
    if b is not None:
        aa_run = Path(b.artifacts.get("aa_run_dir", ""))
        terminal = (
            "`status.md`"
            if (aa_run / "status.md").is_file()
            else (
                "`HALT.md`"
                if (aa_run / "HALT.md").is_file()
                else "**neither** — the terminal-outcome invariant did not hold"
            )
        )
        add(f"| terminal artifact | {terminal} (`{aa_run}`) |")
    add("")
    add(
        "**Each *node* runs exactly once, so the structural check is `developer invocations == 1`.**"
    )
    add(
        "It counts the `developer` node in the run's own execution order, so it reads `1` in **both**"
    )
    add("configurations: with `fan_out_developers` on — off by default, so not this run unless the")
    add(
        "table above says so — the one node runs one Developer Agent per user story behind the same"
    )
    add(
        "node id and the same edges. The tripwire is therefore not weakened by that setting, which is"
    )
    add("the whole reason the fan-out was built inside one node. It used to be")
    add("`developer_invocations == stories_planned`, the check belonging to the five-way per-story")
    add(
        "fan-out deleted on 2026-08-17, and that is still false — now for a second reason as well as"
    )
    add("the first: one Developer covers every story on a default run, and on a fan-out run the N")
    add("Agents are inside one node, so neither shape makes this number the story count.")
    add("`0` means the run halted before the")
    add(
        "Developer; anything above `1` means a node was revisited, which the acyclic graph forbids —"
    )
    add("and it would mean the graph-level token counters double-count, so the cost above would be")
    add("inflated. Zero input tokens against a non-zero invocation count means usage capture")
    add("regressed.")
    add("")
    if b is not None and b.metrics.implement_code is False:
        add("> **This arm-X execution wrote no code** (`implement_code=false`), so its diff, its")
        add("> recall, its invariant and its gate result are all about a plan and are **not**")
        add(
            "> comparable with arm B's implementation. `abx_harness.run_arm_x` sets `AA_IMPLEMENT_CODE`"
        )
        add("> for every trial it starts, so seeing this means something overrode the harness.")
        add("")

    # --- arm A -------------------------------------------------------------------------------
    #
    # **Its own section, and it exists to bound the `B ÷ A` multiple rather than to celebrate it.**
    # Arm A has no roles, no gates and no handoffs, so there is nothing structural to tabulate; what a
    # reader needs is exactly what one no-Lorekeeper trial does and does not license, and where the
    # difference against arm B came from. Rendered only when arm A ran, on the same rule as every other
    # conditional block here: a section about an arm that did not run would invent one.
    if has_zero and z is not None:
        add("### Arm A — the no-Lorekeeper control")
        add("")
        add(
            "*Not a section of the template either, and for the opposite reason to the three above:"
        )
        add("the template's arms **are** with-and-without-Lorekeeper, so it needs no such section,")
        add("while this harness's other two arms both hold the server and until 2026-08-20 had no")
        add("control at all.*")
        add("")
        add("| | |")
        add("|---|---|")
        add(
            "| what differs from arm B | **one CLI flag.** `--mcp-config` is not passed. "
            "`--strict-mcp-config` still is, so no ambient MCP server is inherited either |"
        )
        add(
            "| what is identical to arm B | everything but `--mcp-config`: the prompt, the "
            "worktree, the pinned corpus SHA, the tool grants, the inherited environment and "
            "the per-trial cap — arm A is arm B's invocation minus one flag, whatever that "
            "invocation carried in the era that ran it |"
        )
        add(
            f"| MCP calls | **{z.metrics.mcp_calls_executed}, and that is structural** — there is no "
            "server to call, so the counter has one possible value and is not an observation |"
        )
        add(f"| status | `{z.status}` |")
        add(
            "| equivalent to | the sibling harness's **arm A** "
            f"(`{SIBLING_MODULE}`), which is *its* no-Lorekeeper arm — the same "
            "letter since the 2026-08-28 renaming aligned the two harnesses |"
        )
        add("")
        # `--arm A` and `--arm A+X` both run arm A with no arm B, so this document contains no
        # grounding multiple. Arm A without arm B is not useless - it
        # is a recorded no-Lorekeeper execution somebody can pair later - so the branch says that
        # rather than nothing.
        if a is None:
            add(
                "**What this arm licenses on its own: very little, and that is worth saying.** Arm B"
            )
            add(
                "did not run, so there is no `B ÷ A` multiple anywhere in this document and nothing"
            )
            add("here separates the grounding from anything else. What it *is* is one recorded")
            add(
                "no-Lorekeeper execution of this task, journalled beside its diff and its transcript,"
            )
            add("which a later run of arm B on the same task and pin could be paired against. Run")
            add("`--arm A+B` to get the comparison in one execution.")
            add("")
        else:
            if grounding_unused:
                add("**What this arm licenses here: less than it was built to.** Arm B ran, so a")
                add(
                    "`B ÷ A` multiple exists — but arm B executed **0** Lorekeeper calls, so that pair"
                )
                add("is two ungrounded runs and the multiple is **not** a measurement of what the")
                add(
                    "grounding costs. What this execution does establish is narrower and still worth"
                )
                add(
                    "having: arm A's configuration works as specified (its transcript advertises no MCP"
                )
                add(
                    "server and no Lorekeeper tools), and one ungrounded run of this task is recorded"
                )
                add(
                    "here with its diff, its transcript and its gate result for whoever pairs it later."
                )
                add("")
            else:
                add(
                    "**What this arm licenses.** With arm B beside it, `B ÷ A` is a single-pair multiple for"
                )
                add(
                    "what the Lorekeeper grounding costs on an otherwise identical agent — the question the"
                )
                add(
                    "sibling harness exists to ask and the one this harness could not ask before. Read it as"
                )
                add(
                    "one observation: **there is no arm-A noise floor for any task**, so it is a pair against"
                )
                add("an unmeasured background.")
                add("")
        # Shared by both branches: these four bound arm A whether or not it had a partner, so they are
        # stated once rather than duplicated into each.
        add("**What it does not license, and none of these is a formality.**")
        add("")
        add("- **It is not the sibling's number.** Arm A is configured like this harness's arm B")
        add("  minus the server, not like the sibling's arm A: since the 2026-08-27 alignment that")
        add("  means the two refusal flags (`--disable-slash-commands`, `--disallowedTools Skill")
        add("  Task`), a blanket `Bash` grant, no `--setting-sources` isolation (the operator's")
        add("  install is inherited), no dollar ceiling and no forced-Bedrock environment. That is")
        add("  deliberate — it is what makes `B ÷ A` a one-variable comparison — and it is also")
        add(f"  why **no figure here is poolable with `{SIBLING_REPORT}`**.")
        if a is None:
            add(
                "- **There is no grounding multiple in this document at all**, because arm B did not"
            )
            add(
                "  run. Arm A's cost is a cost, not a saving: nothing here establishes what Lorekeeper"
            )
            add("  would have added to it.")
        else:
            add("- **`X ÷ A` is not printed anywhere**, because arm X differs from arm A in *both*")
            add(
                "  grounding and orchestration, and one multiple over two changes attributes neither."
            )
        add(
            "- **A cheaper arm A is not a case against Lorekeeper**, and a more expensive one is not a"
        )
        add(
            "  case for it. Cost is one axis; the invariant, the recall and the gate are beside it in"
        )
        add("  every table above, and an arm that is cheap because it found less has not done the")
        add("  task. That is this harness's oldest stated rule and it applies hardest here.")
        add("- **One trial.** No rate, no variance, no generalisation — as for every other arm.")
        add("")

    # --- gate
    add("### Gate and invariant")
    add("")
    # Every arm scored the same way, by the same gate over the same declared modules: nothing in this
    # section is arm-specific, so arm A needs no special case here.
    add("| | " + " | ".join(label for _, label, _ in shown) + " |")
    add("|" + "|".join(["---"] * (1 + len(shown))) + "|")
    add("| gate state | " + " | ".join(cell(t, gate_state) for _, _, t in shown) + " |")
    # Each arm's own test total, beside the shared baseline. They differ when an arm wrote tests,
    # and a single baseline figure in the
    # configuration table hides that, which makes a clean gate look like it covered the same ground.
    add(
        (
            f"| tests run (baseline is {len(gate.baseline)}) | "
            if toolchain == "maven"
            else "| tests run (baseline per touched repository) | "
        )
        + " | ".join(
            cell(t, lambda tr: (tr.score.detail or {}).get("gate", {}).get("tests_total", "n/a"))
            for _, _, t in shown
        )
        + " |"
    )
    # Reports an earlier run left in modules this gate did not build are named,
    # never summed. `not recorded` is a journal without the
    # field, never a zero.
    # Both rows are the Maven gate's: the Node gate runs on fresh copies of the
    # clones, so it has no stale report to ignore and none to move aside.
    if toolchain == "maven":
        add(
            "| stale surefire reports ignored | "
            + " | ".join(cell(t, _stale_reports_cell) for _, _, t in shown)
            + " |"
        )
        # The reports that were on the tree before the gate ran Maven, moved to
        # `surefire-reports.pre-gate` so the row above is expected to read `0`.
        add(
            "| surefire reports moved aside | "
            + " | ".join(cell(t, _moved_aside_cell) for _, _, t in shown)
            + " |"
        )
    add(
        "| regressions | "
        + " | ".join(cell(t, lambda tr: tr.score.regressions or "none") for _, _, t in shown)
        + " |"
    )
    add(
        "| `no_regressions` (ran **and** clean) | "
        + " | ".join(cell(t, lambda tr: tr.score.no_regressions) for _, _, t in shown)
        + " |"
    )
    # The test-repair policy: what each arm measured
    # before changing anything and what it did with the pre-existing failures. `not recorded` is a row
    # without the fields or an arm that wrote no marker line - never a zero.
    add(
        "| preflight failed tests | "
        + " | ".join(
            cell(t, preflight_failed_tests_cell)  # a failed preflight is `not measured`
            for _, _, t in shown
        )
        + " |"
    )
    add(
        "| baseline repairs (related / unrelated / incidental) | "
        + " | ".join(cell(t, _baseline_repairs_cell) for _, _, t in shown)
        + " |"
    )
    add(
        "| invariant | "
        + " | ".join(
            cell(
                t,
                lambda tr: (
                    tr.score.invariants if tr.score.invariants is not None else "task declares none"
                ),
            )
            for _, _, t in shown
        )
        + " |"
    )
    add(
        "| `invariant_held` | "
        + " | ".join(
            cell(
                t,
                lambda tr: (
                    tr.score.invariant_held if tr.score.invariant_held is not None else "n/a"
                ),
            )
            for _, _, t in shown
        )
        + " |"
    )
    add("")
    # The tests an arm added under no row its gate ran, in one line.
    lines.extend(
        outside_gate.report_lines(
            (label, (t.score.detail or {}).get("gate")) for _, label, t in shown if t is not None
        )
    )
    # Which gate-clean reading a one-trial-per-arm report's cells use.
    lines.extend(
        single_trial_gate_clean_lines(trials, started_at=started_at, toolchain=gate.toolchain)
    )
    add("A gate that could not run reports `gate_ran: false`, and `no_regressions` is therefore")
    add("false. **A skipped gate must never be read as a pass** — that is the failure mode")
    add("`gate_ran` exists to prevent, and it is why the state above is one of four values")
    add("rather than a boolean. **And a green gate is not acceptance:** nothing in this pipeline")
    add("checks that a requirement was met.")
    add("")
    add(
        "Since 28/09/2026 every arm is told the test-repair rule (`TEST_REPAIR_RULE`; arm X through its"
    )
    add(
        "own preflight baseline): log the failing tests before changing anything, repair a pre-existing"
    )
    add(
        "one only when it directly covers a changed file, never touch an unrelated one. The two rows"
    )
    add(
        "above read what each arm did with it: `newly_passing` is split into *related* repairs (the"
    )
    add(
        "class under test is in the change, or the arm declared the file), *unrelated* ones (the test's"
    )
    add("own file was edited - a policy violation, named) and *incidental* passes. A row reading")
    add(
        "`not recorded` was written before the fields or by an arm that wrote no marker line; it is"
    )
    add(
        "never a zero. In `smoketest-contacts-limit-v2-28092026T1807` arms A and B were credited 17"
    )
    add("`newly_passing` each - 2 related, 15 by editing their own test files - and arm X 2.")
    add("")

    # --- artifacts
    add("### Handoff capture (arm X only)")
    add("")
    # The directory actually inventoried, not the generic parent: the trial writes into a timestamped
    # subdirectory, and printing the parent while listing the child's sizes sends a reader to an
    # empty-looking path.
    b_artifacts_dir = (
        Path(b.artifacts.get("artifacts_dir") or artifacts_dir) if b else artifacts_dir
    )
    add(f"Artifacts directory: `{b_artifacts_dir}`")
    add("")
    add("| file | present | size |")
    add("|---|---|---|")
    lines.extend(_artifact_inventory(b_artifacts_dir))
    add("")
    add("Arms A and B have **no** artifacts directory by design: one agent has no roles, so it")
    add("has no handoffs, and giving it a structurally different directory would invite a false")
    add("comparison. Their raw evidence is the full `stream-json` transcript and the diff.")
    add("")

    # --- findings
    add("### Findings")
    add("")
    add(
        "**Every item below is about the instrument.** That is the one class of conclusion a single"
    )
    add("pair supports, and it is what this script's exit code already encodes.")
    add("")
    n = 0
    if b is not None and b.metrics.node_order:
        n += 1
        add(
            f"{n}. **The whole graph fired, in order, once each.** `"
            + " → ".join(b.metrics.node_order)
            + "` — "
            + f"{len(b.metrics.node_order)} nodes, `developer_invocations="
            + f"{b.metrics.developer_invocations}`, so the acyclic shape held and no node was"
        )
        add("   revisited. A revisit would also mean the graph-level token counters double-count.")
    if b is not None and b.counter_audit.get("audited"):
        n += 1
        agrees = b.counter_audit.get("agrees")
        live = b.counter_audit.get("live") or {}
        add(
            f"{n}. **H9's per-call audit "
            + ("agreed" if agrees else "**DISAGREED**")
            + "** — the live counters and an independent recount from the run's own `trace.jsonl`"
        )
        add(
            f"   {'match' if agrees else 'differ'} on every counter (`tool_calls` "
            f"{live.get('tool_calls')}, `turns` {live.get('turns')}, `mcp_calls_executed` "
            f"{live.get('mcp_calls_executed')}). "
            # A count is reported as a count: no claim about how it sits among earlier runs.
            + (
                "That is one more paid non-zero MCP count for arm X, not a first: "
                "`ABX_REPORT.md` records ten in generation 5 and one before it."
                if live.get("mcp_calls_executed")
                else "Note the MCP count is zero — check whether a recorder ran at all."
            )
        )
    if b is not None and b.usage_audit.get("audited") and _harvest_outranked(b):
        # The harvest bills more than the graph and the row was priced over it.
        # That is the expected shape on a run whose roles dispatched research - the
        # researcher Agents' calls reach the ledger and never the `GraphResult` - so it is named as
        # such, with both figures, rather than read as a cache-token finding.
        n += 1
        billed = b.usage_audit.get("billed_tokens") or {}
        add(
            f"{n}. **H10's per-role usage harvest **outranked** the `GraphResult`** — "
            f"{int(billed.get('harvest') or 0):,} billed tokens against "
            f"{int(billed.get('graph') or 0):,} — and this row is priced over the harvest: "
            f"**${b.bedrock_cost_usd_graph:.2f} over the graph, ${b.bedrock_cost_usd:.2f} over the "
            "harvest**; the graph figure stays in the journal as `bedrock_cost_usd_graph`."
        )
        research = _research_by_role(b, run_dir)
        if research is None:
            add(
                "   Since 23/09/2026 the `GraphResult` carries the four role Agents only, so the "
                "researcher Agents are the expected cause on a run whose roles dispatched research; "
                "this report could not read the run's `trace.jsonl` to say whether this one did."
            )
        elif research:
            dispatched = "; ".join(
                f"{_RESEARCH_ROLE_TITLES.get(role, role)}: {jobs} job{'s' if jobs != 1 else ''}, "
                f"{calls:,} model calls, {output:,} output tokens"
                for role, (jobs, calls, output) in research.items()
            )
            add(
                "   **Expected, not a defect.** Since 23/09/2026 the `GraphResult` carries the four "
                "role Agents only, and this run's roles dispatched research — the researcher Agents' "
                f"calls ({dispatched}) are harvested into the ledger and never reach the graph."
            )
        else:
            add(
                "   This run's `trace.jsonl` shows its roles dispatched no research, so the researcher "
                "Agents do not explain the difference — read `usage_audit.disagreements` for where "
                "the two instruments part."
            )
        add("   **Read the evidence off the right pair of records.** The two compared here are the")
        add("   journal's `usage_audit.graph` and `usage_audit.harvest`: the first off the")
        add("   `GraphResult`, the second off the ledger, via `activity.usage_by_role`.")
    elif b is not None and b.usage_audit.get("audited"):
        n += 1
        agrees = b.usage_audit.get("agrees")
        add(
            f"{n}. **H10's per-role usage harvest "
            + (
                "agreed with the `GraphResult`"
                if agrees
                else "**DISAGREED** with the `GraphResult`"
            )
            + "** on all four token dimensions. That settles a question `CLAUDE.md` listed as *not"
        )
        add("   to be asserted* — the agent-level `accumulated_usage` **does** carry cache tokens.")
        add("   **Read the evidence off the right pair of records.** The two compared here are the")
        add("   journal's `usage_audit.graph` and `usage_audit.harvest`: the first off the")
        add(
            "   `GraphResult`, the second off the ledger, via `activity.usage_by_role`. Those are two"
        )
        add(
            "   instruments. The per-role table printed above is **not** the second of them — it comes"
        )
        add(
            "   from `usage_by_role(result)`, i.e. the same per-node results the graph sums its cache"
        )
        add(
            "   figures from, so summing that table back to the graph total is a tautology and proves"
        )
        add(
            "   nothing. Two bounds remain: the harvest is a **floor** on a trial that crashes, and"
        )
        add("   both arms completed here, so the crash path it exists for was not exercised.")
    if a is not None and b is not None:
        n += 1

        # **Three facts, each read off the trial that produced it**: completion, the invariant and
        # the gate. Each clause is
        # a per-arm reading; `_gate_state` stays the authority on *which* of the four gate states an
        # arm was in, because "did not come back clean" cannot distinguish a regression from a gate
        # that could not run and must not pretend to.
        # **`both` is only correct for two arms**, so with three this defers to the same
        # `_every_or_which` the executive summary's Conclusion uses - one phrasing for the two places
        # that make this claim. `ok[0]`/`bad[0]` are safe in the two-arm branch precisely because there is
        # only ever one of each there.
        # The invariant clause is `invariant_clause`: an unscored `None` is *not
        # scored*, never a failure, and the same function feeds the Conclusion above.
        def _clause(label: str, ok: Sequence[str], bad: Sequence[str], neither: str) -> str:
            if len(shown) != 2:
                everyone = "all three arms" if len(shown) == 3 else f"all {len(shown)} arms"
                return _every_or_which(everyone, label, bad, len(shown))
            if not bad:
                return f"both {label}"
            if not ok:
                return neither
            return f"{ok[0]} {label} and {bad[0]} did not"

        done_ok = [
            name
            for name, t in (("arm A", z), ("arm B", a), ("arm X", b))
            if t is not None and t.status == "ok"
        ]
        done_bad = [
            f"{name} (`{t.status}`)"
            for name, t in (("arm A", z), ("arm B", a), ("arm X", b))
            if t is not None and t.status != "ok"
        ]
        gate_ok = [
            name
            for name, t in (("arm A", z), ("arm B", a), ("arm X", b))
            if t is not None and t.score.no_regressions
        ]
        gate_bad = [
            name
            for name, t in (("arm A", z), ("arm B", a), ("arm X", b))
            if t is not None and not t.score.no_regressions
        ]
        opening = _clause(
            "completed", done_ok, done_bad, f"neither completed — {', '.join(done_bad)}"
        )
        add(
            f"{n}. **"
            + opening[:1].upper()
            + opening[1:]
            + ", "
            + invariant_clause(arm_pairs, task=task, two_arm=len(shown) == 2, style="finding")
            + "**, and "
            + _clause(
                "came back clean from a gate that ran",
                gate_ok,
                gate_bad,
                "neither has a gate that both ran and came back clean",
            )
            + f" against a {len(gate.baseline)}-test baseline with {failing} already failing on"
        )
        add("   untouched code. A gate that could not run would report `gate_ran: false`, which is")
        add(
            "   a different fact from a pass, and **is not distinguished by the clause above** — see"
        )
        add(
            "   *Gate and invariant* for the four-state reading. **A clean gate is not acceptance:**"
        )
        add("   nothing here checks that a requirement was met.")
    a_files, a_generated = diff_census(a)
    b_files, b_generated = diff_census(b)
    if a_files and a_generated * 2 > a_files:
        n += 1
        add(
            f"{n}. **The invariant is scored from the diff, and arm B's diff is mostly build"
            f" output.** {a_generated} of its {a_files} files are under `target/` — surefire"
        )
        add(
            f"   reports, maven-status, dumpstreams — against {b_generated} of {b_files} for arm X."
        )
        add("   Arm B ran the build itself in its own worktree and committed the results, so")
        add("   `scoring.score_diff` ingested them as though they were the change. **Its verdict")
        add(
            "   still holds** — the two real configuration keys are in there — but the evidence set"
        )
        add(
            "   behind it is mostly noise, which is a property of the instrument worth fixing before"
        )
        add(
            "   a scored generation, because a coincidental match in that noise is indistinguishable"
        )
        add("   from a real one.")
    n += 1
    add(f"{n}. **It is one pair.** Nothing above is a rate, a median or an effect size. What would")
    add(
        "   settle the comparison is `python -m autonomous_agent.harness.abx_harness --trials 5`. The often-quoted"
    )
    add("   “~30 trials per arm to resolve a 10% cost difference” is **derived at CV 27.6%** —")
    add(
        "   arm B (recorded pre-rename as arm A), `local-validation-v1`, an earlier generation — so"
        " it does not describe this task."
    )
    add("   (That figure's generation is itself disputed in `ABX_REPORT.md`; see the variation")
    add("   table above.) Required")
    add(
        "   n scales with CV², so at the generation-4 spreads for this task the same arithmetic gives"
    )
    add("   roughly 20 for arm B (CV 22.3%) and 8 for arm X (CV 14.2%): the arms need different n,")
    add("   and quoting one number for both is the flattening this report is trying to stop.")
    add("")
    add("---")
    add("")

    # --- pooled block --------------------------------------------------------
    add("### `repos_cloned`, arm X, across the multirepo runs")
    add("")
    add("| run | " + " | ".join(label for _, label, _ in shown) + " |")
    add("|" + "|".join(["---"] * (1 + len(shown))) + "|")
    add(
        f"| `{run_id}` | "
        + " | ".join(cell(t, lambda tr: tr.metrics.repos_cloned, "—") for _, _, t in shown)
        + " |"
    )
    add("")
    add("**The template's correlation block cannot be computed here, and the reason is worth")
    add("stating rather than dropping the section.** A correlation needs variance in both")
    add("variables; this execution has one point per arm, so every coefficient would have a zero")
    add("denominator — undefined, and worse if silently rendered as `0.000`. `CLAUDE.md`'s rule")
    add("applies directly: a figure that can only ever take one value is an instrument defect, not")
    add("an observation.")
    add("")
    if len(shown) > 1:
        # "pair" when two arms ran and "points" when three did: this block exists so a later reader can
        # pool these numbers, and telling them there were two when there were three is the one thing
        # that would make the pooling wrong.
        add(
            f"The observed {'pair' if len(shown) == 2 else f'{len(shown)} points'}, for whoever "
            "pools it later:"
        )
        add("")
        add("| arm | clones | MCP calls | turns | cost, Bedrock list |")
        add("|---|---|---|---|---|")
        for key, label, t in shown:
            mcp = (
                f"{t.metrics.mcp_calls_executed} (Lorekeeper not granted)"
                if key == NO_LOREKEEPER_ARM
                else str(t.metrics.mcp_calls_executed)
            )
            add(
                f"| {label} | {t.metrics.repos_cloned} | {mcp} "
                f"| {t.metrics.turns} | {_bedrock_cost_cell(t)} |"
            )
        add("")
    add("---")
    add("")

    # --- cross-run conclusions ----------------------------------------------
    add("## Cross-run conclusions")
    add("")
    add("**There is one run, so there are no cross-run conclusions, and this section says that")
    add("rather than being removed.** The template's version of it lists six run totals and picks")
    add("the outlier; pooling requires runs that are poolable, and this harness does not have them")
    add("yet — `ABX_REPORT.md`'s own arm-X generations are not poolable with each other, and this")
    add("configuration is a further one. What can be said across the executions on disk is that")
    add("they were run under **different harness code**: the executions of 2026-08-17 predate the")
    add("H9 classifier fix and the H10 usage harvest, so a difference between them and this one")
    add("would be the fix, not a change in behaviour.")
    add("")

    # --- limits -------------------------------------------------------------
    add("## What this does not establish")
    add("")
    add(
        "*Not a section of the template. It is kept because this document is n=1 and the template is"
    )
    add("not, and a structural match must not quietly buy a stronger claim than the data carries.*")
    add("")
    add("- **No variance.** n=1 per arm. A spread has been measured for this task, per arm and per")
    add(f"  generation ({NOISE_FLOOR_GENERATION}) — see the executive summary — and it is another")
    add("  instrument's measurement, not this run's.")
    # The rate of record is quoted with its generation, and its comparability caveat travels
    # with it rather than being
    # dropped to keep the sentence short.
    add("- **No rate.** One trial cannot yield a completion, gate-pass or invariant-hold rate. The")
    add("  completion rate of record for this pipeline is `ABX_REPORT.md`'s **8 of 10**,")
    add("  generation 5 (5/5 control, 3/5 discovery) — and that figure is **not comparable across")
    add(
        "  defect 20's candidate 4**, which makes an Executer-failure trial `ok` and scored where it"
    )
    add(
        "  used to be journalled `error` and dropped. A fix is not a measurement, and only the next"
    )
    add("  paid generation replaces it. Generations 1–4 are in")
    add("  `ABX_REPORT_GEN1-4_ARCHIVE.md` and must not be quoted forward.")
    add("- **No generalisation.** One task, one corpus, one pin, one layout.")
    add("- **No poolability with `ABX_REPORT.md`.** That report's arm-X generations are")
    add("  already not poolable with each other; this is a further configuration.")
    # Stated whether or not arm A ran, in opposite directions, because both facts are ones a reader
    # can act on: with arm A the limit bounds a figure in this document, and without it the absence
    # is the gap - "absence as loud as presence", which is this report's standing rule.
    if has_zero:
        add("- **No poolability with the *sibling* harness either**, and arm A is where a reader")
        add("  would most expect it. Arm A is the sibling's arm A in purpose and — since the")
        add("  2026-08-28 renaming — in name, but not in configuration: it carries this harness's")
        add("  two refusal flags and blanket `Bash`, inherits the operator's install (no")
        add("  `--setting-sources`), and since 2026-08-27 has no dollar ceiling and no")
        add(f"  forced-Bedrock environment. `{SIBLING_REPORT}`'s figures are")
        add("  therefore not a comparison for anything here.")
        add("- **No arm-A noise floor, for any task.** `B ÷ A` is one pair against an unmeasured")
        add(
            "  background, which makes it weaker than `X ÷ B` beside it. Do not read the two with the"
        )
        add("  same confidence.")
    else:
        add(
            "- **No Lorekeeper control ran.** Both arms here hold the same MCP server, so nothing in"
        )
        add(
            "  this document separates the *grounding* from the *orchestration*. `--arm A+B` is the"
        )
        add("  pair that would, and it did not run — this is a gap in the execution, not in the")
        add("  report's shape.")
    add("- **No invoice.** Both cost figures are list-price models over recorded tokens.")
    add("- **No cross-arm equivalence of the behavioural counters.** Both arms report tool, MCP,")
    add("  turn and denial counts, but from different instruments — a transcript for arm B, a")
    add("  per-role hook for arm X — so the two are the same *definition* measured two ways, not")
    add("  one measurement.")
    add("- **No cache hit rate for the pipeline.** Caching is proven to engage by direct probe")
    # The claim that the trial used the cache is made only from a figure, and declines by name
    # otherwise: `cache_share` is empty both when the share is zero and when `cache_unmeasured`
    # means no source
    # reported a cache key at all.
    cache_share = ""
    used_it = "and whether this trial used it is **not established here**"
    if b is not None and b.metrics.usage.cache_unmeasured:
        used_it = (
            "and for this trial it is **unmeasured** — no source reported a cache key, so the zeros "
            "above are blindness and not a finding"
        )
    elif b is not None and b.metrics.usage.total_input_tokens:
        pct = 100.0 * b.metrics.usage.cache_read_tokens / b.metrics.usage.total_input_tokens
        cache_share = f" — {pct:.0f}% of arm X's input tokens were cache reads,"
        used_it = (
            "and this trial plainly *used* it"
            if b.metrics.usage.cache_read_tokens
            else "and this trial recorded **no** cache read at all"
        )
    add(f"  (`{CACHE_REPORTING_TEST}`), {used_it}{cache_share}")
    add(
        "  priced at a tenth of the input rate. What is still unmeasured is the **counterfactual**:"
    )
    add("  no paired trial has run with caching off, so how much either arm's bill fell because of")
    add("  it is not a number this harness has.")
    add(
        "- **No acceptance.** A held invariant and a clean gate are not evidence that a requirement"
    )
    add("  was met; nothing in this pipeline checks that.")
    add("- **No harness code pin.** This checkout is not a git repo, so there is no commit to")
    add("  name. Only the corpus SHA is pinned.")
    add("")

    # --- what has to change --------------------------------------------------
    add("## What has to change before another run is worth its cost")
    add("")
    add("- **More trials. This is the blocking item.** On this task the measured within-arm cost")
    # n is printed here too: the bullet three items down demands that any screen name task, arm,
    # generation *and* n.
    own_a = NOISE_FLOOR.get(task.id, {}).get("b") or {}
    own_b = NOISE_FLOOR.get(task.id, {}).get("x") or {}
    add(
        f"  spread is {own_a.get('cost', 'unmeasured')} (n={own_a.get('n', '?')}) for arm B and"
        f" {own_b.get('cost', 'unmeasured')} (n={own_b.get('n', '?')}) for arm X"
    )
    # `NOISE_FLOOR_GENERATION` already reads "generation 4 (…)", so it must not be wrapped in a
    # second set of brackets.
    add(f"  — {NOISE_FLOOR_GENERATION} — so one pair cannot size anything however it is scored.")
    # The evidence base of the two instrument checks is stated as measured: neither
    # understated nor overstated.
    add("- **Nothing here may be struck through.** One execution proves a mechanism; it does not")
    add(
        "  close a measurement item. H9's classifier and per-call audit and H10's usage harvest are"
    )
    add("  **no longer at n=1** — `ABX_REPORT.md` took `counter_audit` to 10 of 10 arm-X trials in")
    add(
        "  generation 5 and priced both crashed trials off the harvest — so what this pair adds for"
    )
    add("  them is one more observation on a **different** configuration, not a first one.")
    # **Branched on which container shape actually ran.** Both the shape and the build line are
    # needed before the report may
    # say anything about the mount; this is that rule applied to the bullet as well as to the row.
    # Three shapes, because `mounted` and `attached` are opposite claims and an unrecorded one is
    # neither: no reading is invented for a value nobody journalled.
    if sandbox_state == "mounted":
        # It reports the shape and makes no claim about how this execution sits among earlier
        # runs, which the function cannot read.
        add("- **The workspace mount *was* exercised.** `sandbox: mounted` — this is one more")
        add("  mounted execution, not a first: generation 5 journalled `mounted` in 10 of 10 arm-X")
        add("  trials on 2026-08-18, which `ABX_REPORT.md` records as the first paid exercise of")
        add("  it. `AA_SANDBOX_CONTAINER` was unset and")
        add("  `AA_SANDBOX_IMAGE` set, so `roles/sandbox.py::sandbox_session` **created** one")
        add("  container for the trial and bind-mounted its worktree at the container's working")
        add("  directory, which is the only shape in which `IntegrationReport.build_ok` and")
        add("  `.compiled` are about the code this trial produced. The run's own `status.md`")
        add(
            f"  records what came of it rather than this report guessing: `{build_line or '**Build:** (not recorded)'}`."
        )
        add(
            "  **Two bounds.** One execution is a mechanism proof and not a rate — it cannot say how"
        )
        add(
            "  often the mount works — and the build line is still the **integration pass's self-report**,"
        )
        add("  with nothing inspecting the container to check it. The **cache mount**")
        add("  (`AA_SANDBOX_CACHE_MOUNT`) was not set and remains unit-verified only.")
    elif sandbox_state == "attached":
        add(
            "- **The workspace mount was not exercised, and must not be counted with those two.** This"
        )
        add(f"  execution took the **attach** path — `sandbox: {sandbox_state}`, i.e.")
        add(
            "  `AA_SANDBOX_CONTAINER` named a container an operator was already running — and a Docker"
        )
        add("  mount can only be set when a container is *created*, so the run workspace was never")
        add(
            "  inside it. The run's own `status.md` records the consequence rather than guessing at it:"
        )
        add(f"  `{build_line or '**Build:** (not recorded)'}`. So the image path that creates a")
        add("  container and bind-mounts the workspace is **still unit-verified only**, exactly as")
        add("  before this run.")
    else:
        add("- **Which container shape ran is not established, so nothing is claimed about the")
        add(
            f"  workspace mount.** `sandbox: {sandbox_state or 'not recorded'}` — the journal carries"
        )
        add("  no value this report knows how to read, and `mounted` and `attached` are opposite")
        add(
            "  claims about whether the run workspace was inside the container at all. The build line"
        )
        add(
            f"  below is therefore reported without an attribution: `{build_line or '**Build:** (not recorded)'}`."
        )
    add(f"- **The stale hypothesis.** `{TASK_REGISTRY}` still predicts a review loop and a")
    add("  developer fan-out that were deleted on 2026-08-17. It is quoted as filed above, but a")
    add("  task whose falsification condition names a mechanism that no longer exists cannot")
    add("  falsify anything.")
    add("- **A per-arm noise floor, not a shared one.** Fixed in code on 2026-08-18: this report")
    add("  screened differences against one generation-1 arm-A figure for a task it does not even")
    add("  run. Any future screen must name task, arm, generation and n.")
    add("")

    # --- trials and statistics ----------------------------------------------------------------
    # The statistical sections, as one block, only when an arm holds more than one trial:
    # every section above read the arm's last row, and at n=1 the block would restate it as a
    # statistic over one observation - which this report's own contract forbids.
    if max((len(rows) for rows in trials.values()), default=0) > 1:
        lines.extend(
            _statistics_block(
                trials, arms, ceiling, started_at=started_at, toolchain=gate.toolchain
            )
        )

    # --- the artifacts of this execution ------------------------------------------------------
    # The last section: the prompt, the kept worktrees and patches with how to inspect and apply
    # them, arm X's documents with how to read them, the tools and servers each arm used, the
    # Lorekeeper health at run start. `abx_sections.collect` reads the run directory (this renderer
    # already does, for `orchestration.json` and the artifact inventory); `render` is pure over it.
    lines.extend(
        artifacts_section(
            task=task,
            run_dir=run_dir,
            trials=[t for t in latest.values() if t is not None],
        )
    )

    # --- footer --------------------------------------------------------------
    add("---")
    add("")
    add(
        "**Reproduce.** This argv is **reconstructed** from the run's recorded metadata, not captured"
    )
    add("verbatim, and it is not a code pin — no commit exists to name. It re-runs the same task,")
    add("layout and model; it cannot restore the harness this run used:")
    add("")
    # `--sequential` only when the record says this run was sequential AND it asked for two or
    # more arms: concurrent is the default there, and one arm has no other scheduling. A run
    # without a record gets no flag - the command must not claim a scheduling nobody recorded.
    sequential_flag = (
        " --sequential"
        if record is not None
        and record.get("scheduling") == SCHEDULING_SEQUENTIAL
        and len(arms) >= 2
        else ""
    )
    add("```bash")
    add(f"./.venv/bin/{ENTRY_COMMAND} \\")
    add(f"  --tasks {task.id} --layout {layout} --arm {'+'.join(arms).upper()}{sequential_flag} \\")
    add(f"  --model {model or '<unset>'} --run-id {run_id}")
    add("```")
    add("")
    # The build environment the argv does not carry. The default image needs no
    # variable on the line; an operator's does, so it is named as the one thing to set.
    image_clause = (
        f"`{sandbox_image}`"
        + (
            " — the harness default, so the line above needs no `AA_SANDBOX_IMAGE`"
            if sandbox_image == gate_image
            else f" — set `AA_SANDBOX_IMAGE={sandbox_image}` to reproduce it"
        )
        if sandbox_image
        else "an image _not recorded_"
    )
    if toolchain != "maven":
        # A Node corpus carries no overlay, and its builders are the Developers.
        if sandbox_image:
            add(f"Arm X's Developers built in {image_clause}; it is in `run-meta.json`.")
            add("")
    elif sandbox_image or corpus_overlay:
        add(
            "The corpus worktrees carried the "
            + (f"`{corpus_overlay}` overlay" if corpus_overlay else "overlay _not recorded_")
            + " and arm X's Executer built in "
            + image_clause
            + "; both are in `run-meta.json`."
        )
        add("")
    add(
        f"*Sources: `{run_dir}/trials.jsonl`, `{run_dir}/trials.json`, "
        f"{sources_files(run_dir, latest)} (pre-rename runs wrote `stream-a-1.jsonl`)"
        + (f", `{run_dir}/isolation.json`" if layout == "multirepo" else "")
        + (f", `{run_dir}/{RECORD_NAME}`" if record is not None else "")
        + f". Corpus pinned at {_corpus_pin(corpus)}; "
        "Bedrock rates pinned from AWS's price document, publicationDate 2026-08-14T09:45:46Z. "
        f"Task prompts, hypotheses and scoring invariants are filed in `{TASK_REGISTRY}`. "
        "**No harness commit exists to name — this checkout is not a git repo** — which is why two "
        "executions of this benchmark cannot be attributed to a code difference on the evidence in "
        "this report alone.*"
    )
    # No trailing `add("")`: the join already ends the last line, and a blank one after the footer
    # would leave the file ending in "\n\n" where the template ends in "\n".
    return "\n".join(lines) + "\n"


# --- task selection ---------------------------------------------------------

#: The `--tasks` spelling that selects every registered task.
ALL_TASKS = "*"


def parse_tasks(value: str) -> tuple[Task, ...]:
    """`--tasks`: task ids separated by commas, spaces allowed, or `*` for every registered task.

    Returns the selected tasks **in registry order** - the order they were registered in,
    cheapest first - whatever order they were typed in, deduplicated. Cheapest-first is the
    arms' own spend-order rule applied
    to tasks: a broken instrument fails on the cheap task before the expensive one is paid for.
    An unknown id or an empty list is refused here, at parse time, so nothing is spent on a typo;
    the message names every registered id, as `get_task` does. argparse applies this to the string
    default too, so `parse_args([]).tasks` is already a tuple of `Task`.
    """
    known = ", ".join(TASKS)
    if value.strip() == ALL_TASKS:
        return tuple(TASKS.values())
    wanted = [part.strip() for part in value.split(",") if part.strip()]
    if not wanted:
        raise argparse.ArgumentTypeError(
            f"--tasks needs at least one task id or '{ALL_TASKS}'; known: {known}"
        )
    unknown = [part for part in wanted if part not in TASKS]
    if unknown:
        retired = [part for part in unknown if part in RETIRED_TASKS]
        # The wording carries no date: the retired ids were not retired on one day.
        note = (
            f" ({', '.join(repr(part) for part in retired)} retired: frozen text, re-render only)"
            if retired
            else ""
        )
        raise argparse.ArgumentTypeError(
            f"unknown task(s) {', '.join(repr(part) for part in unknown)}{note}; known: {known}"
        )
    selected = set(wanted)
    return tuple(task for task in TASKS.values() if task.id in selected)


def report_paths_for(base: Path, tasks: Sequence[Task]) -> tuple[Path, ...]:
    """Where each task's report goes: the given path for one task; `<stem>-<task id><suffix>`
    beside it for two or more, so no task's report overwrites another's."""
    if len(tasks) == 1:
        return (base,)
    return tuple(base.with_name(f"{base.stem}-{task.id}{base.suffix}") for task in tasks)


def per_task(name: str, task: Task, *, many: bool) -> str:
    """An explicit `--run-id` or `--artifacts-dir` name as one task's: `-<task id>` appended when
    the run has several tasks (so their run directories cannot collide), unchanged when it has
    one."""
    return f"{name}-{task.id}" if many else name


def exit_code_for_tasks(codes: Sequence[int]) -> int:
    """The run's exit code over several tasks: the first non-zero in run order, else 0.

    First rather than the maximum so every code keeps its meaning - a dry run of two tasks is 4,
    not "the larger of 4 and 4"; a failed trial on task one followed by a refused preflight on task
    two is 1, the failure that was paid for. Zero still means exactly one thing: every task's
    attempt wrote its report with every arm ok.
    """
    return next((code for code in codes if code != 0), 0)


# --- arm selection ----------------------------------------------------------

#: The order arms are **spent** in, and therefore the order they appear in every table. Cheapest
#: first, so a broken instrument fails cheaply: arm A and arm B are one CLI subprocess each at a
#: few dollars, arm X is the pipeline at roughly ten times that. It is also plain ascending order
#: (a, b, x), which is why nothing here has to sort.
ARM_ORDER: tuple[str, ...] = (
    NO_LOREKEEPER_ARM,
    SINGLE_AGENT_ARM,
    PIPELINE_ARM,
)

#: Short table label per arm, and the long one used in the title. Two sets because a markdown column
#: heading has to be narrow and a title has to be self-explaining.
ARM_LABELS: dict[str, str] = {"a": "arm A", "b": "arm B", "x": "arm X"}
#: The grounded agent's title says ", with Lorekeeper": the control arm is also a single agent,
#: and the whole difference between the two is the grounding. A re-render of a run recorded under
#: another arm naming differs by the arm letters and ratio headings, and carries a deviation line
#: saying so.
ARM_TITLES: dict[str, str] = {
    "a": "arm A (single agent, no Lorekeeper)",
    "b": "arm B (single agent, with Lorekeeper)",
    "x": "arm X (the pipeline)",
}

#: A one-line statement of what each arm *is*, printed in the report so a reader never has to infer
#: it from a column heading. Arm A's is the longest because its point
#: is easiest to mistake for arm B's.
ARM_BLURBS: dict[str, str] = {
    "a": (
        "one agent, **no Lorekeeper MCP server at all** - the same subprocess as arm B with "
        "`--mcp-config` withheld and `--strict-mcp-config` still in force, so it cannot reach any "
        "MCP server, ambient or otherwise. It keeps arm B's `Write`/`Edit`/`Read`/`Bash` grants and "
        "its `git clone` route to a peer repository, so it is a *grounding* control and not a "
        "crippled arm"
    ),
    # The blurbs describe the Lorekeeper surface without counting its tools: the count lives
    # with the server, not this harness (the journal records the
    # advertised count per trial). Every role of arm X holds the whole server, which the reports'
    # own parity-variant
    # paragraph discloses beside these bullets.
    "b": (
        "one agent holding every Lorekeeper read tool its MCP server serves - the journal records "
        "the advertised count per trial, because the count lives with the server, not this "
        "harness - plus its own turn loop, no gates and no role boundaries. It decides its own "
        "length"
    ),
    "x": (
        "the pipeline: Business Agent → Solutions-Architect → Developer (one child per story, then the integration pass), **each "
        "running exactly once** on an acyclic graph - every role holding the same whole "
        "Lorekeeper server since the 2026-08-27 parity alignment (the shipped product keeps "
        "per-role scoping; the dated parity-variant disclosure names what else was widened) - "
        "with requirement coverage, task traceability and path verification checked in code "
        "between them"
    ),
}


NO_INVARIANT_DECLARED = "the task declares no invariant"
INVARIANT_NOT_SCORED = "the invariant could not be scored for any arm"


def invariant_verdicts(
    pairs: Sequence[tuple[str, Trial | None]],
) -> tuple[list[str], list[str], list[str]]:
    """Arm names split three ways by `Score.invariant_held`: `(held, not_held, unscored)`.

    `None` is *not scored* - the task declares no invariant, or the pinned tree could not supply the
    ground truth (`scoring.GroundTruthUnavailable`) - and lands in the third list, never the second.
    Absent trials are skipped; the order is the order of `pairs`.
    """
    held: list[str] = []
    not_held: list[str] = []
    unscored: list[str] = []
    for name, t in pairs:
        if t is None:
            continue
        verdict = t.score.invariant_held
        if verdict is True:
            held.append(name)
        elif verdict is False:
            not_held.append(name)
        else:
            unscored.append(name)
    return held, not_held, unscored


def invariant_clause(
    pairs: Sequence[tuple[str, Trial | None]], *, task: Task, two_arm: bool, style: str
) -> str:
    """The one invariant clause the Conclusion and Findings item 4 both print.

    An unscored `None` is not a failure: a task that declares no invariant must not print "**no**
    arm held the invariant" over a *Gate and invariant* table saying `task declares none`.

    - nothing scored -> `NO_INVARIANT_DECLARED` when the task names no check, else
      `INVARIANT_NOT_SCORED`;
    - everything scored -> each place's own wording. `style` picks
      the two-arm phrasing (`"conclusion"`: `arm B did not hold the invariant`; `"finding"`: `arm X
      held the invariant and arm B did not`); three or more arms go through `_every_or_which`;
    - a mix -> the scored arms' wording computed over themselves, then ` (... not scored)`.
    """
    held, not_held, unscored = invariant_verdicts(pairs)
    if not held and not not_held:
        return NO_INVARIANT_DECLARED if not task.invariant else INVARIANT_NOT_SCORED
    scored = len(held) + len(not_held)
    if two_arm and not unscored:
        if not not_held:
            return "both held the invariant"
        if not held:
            return "neither held the invariant"
        if style == "conclusion":
            return f"{not_held[0]} did not hold the invariant"
        return f"{held[0]} held the invariant and {not_held[0]} did not"
    if unscored:
        everyone = _english_list([name for name, _ in pairs if name in held or name in not_held])
    else:
        everyone = "all three arms" if scored == 3 else f"all {scored} arms"
    phrase = _every_or_which(everyone, "held the invariant", not_held, scored)
    if unscored:
        phrase += f" ({_english_list(unscored)} not scored)"
    return phrase


def _every_or_which(everyone: str, verb: str, failed: Sequence[str], total: int) -> str:
    """`"all three arms held the invariant"` / `"arm B held the invariant and arm A did not"`.

    One phrasing shared by the executive summary's Conclusion and the Findings item that repeats it,
    so the two sentences cannot contradict each other: both are read off the
    trials rather than asserted. `failed` names the arms for which `verb` is *not* true; `total` is how
    many arms ran, so "none of them" can be told from "one of them".

    Deliberately never says "both": it is only reached when three or more arms ran; the two-arm
    wording is at its call site.
    """
    if not failed:
        return f"{everyone} {verb}"
    if len(failed) >= total:
        return f"**no** arm {verb}"
    passed = f"{total - len(failed)} of {total} arms"
    return f"{passed} {verb} and {_english_list(failed)} did not"


def _english_list(items: Sequence[str]) -> str:
    """`"arm B"` / `"arm A and arm X"` / `"arm A, arm B and arm X"`. Oxford comma deliberately absent
    to match the prose in this module."""
    names = list(items)
    if len(names) <= 1:
        return names[0] if names else ""
    return ", ".join(names[:-1]) + " and " + names[-1]


def parse_arms(value: str) -> tuple[str, ...]:
    """`"B+X"` -> `("b", "x")`, `"A+B+X"` -> `("a", "b", "x")`. Any order, any case.

    **The default is arm B alone, and that is a cost decision.** Arm B is a cheap arm - a few
    dollars against arm X's tens - so a
    default run, whose purpose is to prove the instrument runs, should default to an arm that proves
    most of it for the least money. Asking for arm X is asking to spend.

    The value is tokenised and canonicalised, not matched against a table of spellings, so
    `"x+b"` and `"b+x"` are the same request and the reproduce line `render_report` prints
    (the arms it ran joined with `+`) is always accepted here. The returned tuple is always in
    `ARM_ORDER`, so a caller cannot
    change the spend order by spelling the flag differently.

    Whitespace is stripped rather than rejected, because `--arm "b + x"` is a shell-quoting accident
    and not a different intention. Repeats collapse: `B+B` is `("b",)`, since asking for one arm
    twice is not a request for two trials - `--trials` is.

    **`0` is refused with its own message.** It is the ungrounded arm's id under the legacy arm
    naming, and a reader pasting an old report's reproduce line deserves to be told the
    ids moved rather than shown the generic refusal. The other legacy spellings cannot be caught
    this way - a legacy `A` or `B` is a VALID selection of a different arm.
    """
    text = "".join(value.split()).lower()
    if not text:
        raise argparse.ArgumentTypeError(_ARM_REFUSAL.format(value=value))
    # `both` is accepted and undocumented in the help: it appears
    # in the reproduce command of recorded reports. It expands to
    # two arms - the grounded agent and the pipeline, whatever their current ids -
    # **not** to "every arm", because a stored command must keep doing what it did when it was
    # written.
    if text == "both":
        return (SINGLE_AGENT_ARM, PIPELINE_ARM)
    tokens = [tok for tok in text.split("+") if tok]
    if "0" in tokens:
        raise argparse.ArgumentTypeError(
            "'0' has not been an arm id since the 2026-08-28 renaming (0->a, a->b, b->x, matching "
            "the sibling harness): the agent with no Lorekeeper is now arm A. "
            + _ARM_REFUSAL.format(value=value)
        )
    if not tokens or any(tok not in ARM_ORDER for tok in tokens):
        raise argparse.ArgumentTypeError(_ARM_REFUSAL.format(value=value))
    chosen = set(tokens)
    return tuple(arm for arm in ARM_ORDER if arm in chosen)


#: One string, so the refusal sites cannot drift into describing different flags.
_ARM_REFUSAL = (
    "unknown arm {value!r}; use A for one agent with no Lorekeeper, B for one agent with "
    "Lorekeeper, X for the pipeline, or any combination joined with '+' in any order "
    "(A+B, B+X, A+B+X, ...). Case-insensitive."
)


# --- re-render --------------------------------------------------------------


#: The sentence every run whose container is the read boundary carries,
#: and the one a run that kept the CLI's block carries instead. Both name the comparability rule.
READ_BOUNDARY_CONTAINER_DEVIATION = (
    "contained arms read freely inside their container (01/10/2026, AA-295): the CLI's "
    "`blockReadsOutsideWorkingDirectories` and `Read(//)`/`Read(~/)` rules are off - the per-trial container "
    "is the read boundary - so denial and turn counts are not pooled with runs recorded under the CLI's block "
    "(every run before 01/10/2026; `read_boundary: cli`)"
)
READ_BOUNDARY_CLI_DEVIATION = (
    "`AA_ARM_READ_BOUNDARY=cli`: the arms kept the CLI's read block on top of their container (the shape of "
    "every run before 01/10/2026) - denial and turn counts are not pooled with `read_boundary: container` runs"
)


#: An AgentCore multirepo run's
#: deviation in place of the clone-tool sentence - its arm X holds no `clone_repository` tool there.
MULTIREPO_AGENTCORE_DEVIATION = (
    "multirepo on AgentCore (02/11/2026): every arm clones the estate's bare mirrors from EFS with the "
    "file protocol; no git daemon and no clone_repository tool"
)


#: A docker multirepo run's sentence - arm X holds no clone tool
#: there; its roles run in-process with one run container that mounts the estate, because the product's role
#: containers mount none. `--no-sandbox` keeps the clone-tool sentence (no container, the host daemon).
MULTIREPO_DOCKER_DEVIATION = (
    "multirepo on docker (03/11/2026): arm X runs its roles in-process with one run container (the trial "
    "root at /workspace, the estate's bare mirrors read-only), not in role containers, which mount no "
    "estate; every arm clones with the file protocol, and arm X holds no clone_repository tool"
)


#: The deviation sentence of a run whose start repository was named at launch. The prefix is
#: what readers match on; the full
#: sentence names the repository.
START_REPO_OVERRIDE_DEVIATION_PREFIX = "start repository overridden at launch"


def start_repo_override_deviation(name: str) -> str:
    """The run's deviation sentence for `--start-repo <name>`."""
    return (
        f"{START_REPO_OVERRIDE_DEVIATION_PREFIX}: `{name}` (`--start-repo`); the task is run in the "
        "multirepo layout from that repository, so its figures are a new generation - never pooled "
        "with the task's runs in another layout or from another start"
    )


def resolve_start_repo(
    task: Task, start_repo: str | None, layout: str | None
) -> tuple[Task, str | None, str | None]:
    """The effective task and `--layout` for `--start-repo`: `(task, layout, refusal)`.

    No override leaves both alone. An override sets the task's `start_repo` and implies `multirepo`
    when no layout was typed; `--layout mono` with it is refused, and so is a task that registers a
    different start repository (a registered start is never overridden silently). Pure: decided
    before the corpus is fetched.
    """
    if not start_repo:
        return task, layout, None
    if layout == "mono":
        return (
            task,
            layout,
            (
                f"--start-repo {start_repo} runs the task multirepo; --layout mono cannot start in a "
                "repository - omit --layout or pass --layout multirepo"
            ),
        )
    if task.start_repo and task.start_repo != start_repo:
        return (
            task,
            layout,
            (
                f"task {task.id} registers start_repo={task.start_repo!r}; --start-repo {start_repo} "
                "would override it - omit the option or pass the registered name"
            ),
        )
    return dataclasses.replace(task, start_repo=start_repo), layout or "multirepo", None


def start_repo_candidates(corpus: Corpus, root: Path) -> list[str]:
    """The repositories a multirepo trial of `corpus` can start in: a polyrepo corpus's
    member names, a mono corpus's service directories at the pinned SHA - read from the git tree, the
    same set `multirepo.build_layout` serves as bare repositories."""
    if corpus.kind == "polyrepo":
        return sorted(member.name for member in corpus.members)
    prefix = corpus.service_glob.rstrip("*")
    return multirepo_mod.service_names(root, corpus.pinned_sha, prefix=prefix)


def start_repo_refusal(name: str, candidates: Sequence[str]) -> str | None:
    """`None` when `name` is a candidate, else the refusal naming the closest candidates."""
    if name in candidates:
        return None
    import difflib

    close = difflib.get_close_matches(name, list(candidates), n=5, cutoff=0.5)
    hint = ", ".join(close) if close else ", ".join(list(candidates)[:5])
    return (
        f"--start-repo {name}: not a repository of this corpus ({len(candidates)} candidates); "
        f"closest: {hint}"
    )


def _deviations_for(
    *,
    arms: Sequence[str],
    scheduling: str,
    layout: str,
    no_sandbox: bool,
    skip_maven: bool,
    dry_run: bool,
    imds_allowed: bool = False,
    cache_baseline: BaselineRecord | None = None,
    inner_sandbox_declined: bool = False,
    read_boundary: str | None = None,
    backend: str | None = None,
    toolchain: str = "maven",
    gates_deferred: bool = False,
) -> list[str]:
    """The run's deviation list, built before any trial runs so `run-meta.json` carries every entry.

    Each sentence is a way this run departed from the instrument's default that a reader of the
    report needs in order to weigh its figures. The scheduling sentence
    (`abx_orchestrator.scheduling_deviation`) is `""` for a one-arm or sequential run
    and comes last; it rides the single pre-spend `_write_run_meta` write, which is what
    `_rerender` reads the list from - a re-render never opens `orchestration.json` for it.
    """
    deviations: list[str] = []
    if no_sandbox:
        deviations.append(
            "`--no-sandbox`: arm X's Developers and integration pass cannot build or test"
        )
    if skip_maven:
        deviations.append("`--skip-maven`: no validation gate ran")
    if layout == "multirepo" and backend == BACKEND_AGENTCORE:
        deviations.append(MULTIREPO_AGENTCORE_DEVIATION)
    elif layout == "multirepo" and not no_sandbox:
        deviations.append(MULTIREPO_DOCKER_DEVIATION)
    elif layout == "multirepo":
        deviations.append(
            "multirepo: arm X's developers hold a `clone_repository` tool the product does not ship"
        )
    # And the Node gate: a Node corpus's run is a figure generation of its own - a
    # different gate, test-id shape and image set - and says so right after the layout it ran under.
    if toolchain == "node":
        deviations.append(NODE_GATE_DEVIATION)
    if dry_run:
        deviations.append("`--dry-run`: no model was invoked; no figure below reflects real work")
    # The arms' Lorekeeper-only differences and arm X's prompt preamble - a property of
    # every run, so it is always recorded; the scheduling sentence stays last.
    deviations.append(LOREKEEPER_FIRST_DEVIATION)
    # And the blast-radius rule arm B carries behind it - likewise a property of every
    # run, so always recorded, right after the sentence it extends.
    deviations.append(BLAST_RADIUS_DEVIATION)
    # And the test-repair rule every agent arm carries -
    # a property of every run, right after the sentence it extends.
    deviations.append(TEST_REPAIR_DEVIATION)
    # And the pathway rule arm B carries last - likewise
    # a property of every run, after the three prompt sentences it follows.
    deviations.append(PATHWAY_DEVIATION)
    # And the search-scope rule arm B carries last - a property of every run,
    # after the pathway sentence it follows.
    deviations.append(SEARCH_SCOPE_DEVIATION)
    # And the mono layout's names listing, after the rule that keys on it.
    deviations.append(MONO_LISTING_DEVIATION)
    # And the agent arms' cost brief, after the listing it is appended to.
    deviations.append(ARM_COST_BRIEF_DEVIATION)
    # And the contained arms: a generation break every run carries -
    # rendered with the Maven clause the run read (`Maven ran offline from
    # snapshot <digest[:12]> ...` or `Maven ran online: no snapshot was seeded`), never the template.
    # Rendered with the run's toolchain - a Node corpus's clause reads the npm
    # cache (`npm cache seeded from snapshot …; npm online`), never Maven.
    deviations.append(contained_arms_deviation(cache_baseline, toolchain=toolchain))
    # And the declined inner sandbox: when the canary read bubblewrap
    # unavailable, the arms ran contained by their containers alone, and the record
    # says so beside the measured string.
    if inner_sandbox_declined:
        deviations.append(INNER_SANDBOX_DECLINED_DEVIATION)
    # And the read boundary: with the container as the boundary - the default -
    # the CLI's read block is off, so denial and turn counts are a generation of their own; a run that
    # kept the CLI's block (`AA_ARM_READ_BOUNDARY=cli`) says so instead.
    if read_boundary == READ_BOUNDARY_CONTAINER:
        deviations.append(READ_BOUNDARY_CONTAINER_DEVIATION)
    elif read_boundary == READ_BOUNDARY_CLI:
        deviations.append(READ_BOUNDARY_CLI_DEVIATION)
    # And the operator's override of the IMDS preflight: a run measured with the
    # instance role within reach of every arm says so on every row.
    if imds_allowed:
        deviations.append(IMDS_ALLOWED_DEVIATION)
    # And the backend: a run on AgentCore is a generation of its own and says so; the
    # docker word adds nothing, so a docker run's list carries none.
    if backend == BACKEND_AGENTCORE:
        deviations.append(AGENTCORE_BACKEND_DEVIATION)
    # And the deferred gates: only a run that asked for them and had a next
    # trial to start.
    if gates_deferred:
        deviations.append(DEFERRED_GATES_DEVIATION)
    if sentence := scheduling_deviation(arms, scheduling):
        deviations.append(sentence)
    return deviations


def harness_observability(
    environ: Mapping[str, str],
    *,
    run_id: str,
    task_id: str,
    invocation_id: str | None = None,
) -> dict[str, Any]:
    """The run's observability record: `detail` (`AA_OBSERVABILITY_DETAIL`, else the
    default - a bad word raises naming the variable, a preflight refusal), `enabled`
    (`observability_enabled`) and `exporter` (`configure_exporters`' answer: `adot`, `otlp`, `none`).

    When observed, the harness process gets its sinks here - at the detail, with the run's attributes
    (role `harness`, kind `run`) - unless a process that already owns them (the AgentCore
    orchestrator, whose attributes are the flow's) runs this; then they are left as they are.
    """
    detail = observability.resolve_detail(environ)
    enabled = observability.observability_enabled(environ)
    exporter = observability.EXPORTER_NONE
    if enabled and detail != observability.DETAIL_OFF:
        exporter = observability.configure_exporters(environ, service_name="aa.harness")
        if observability.installed_sinks() is None:
            observability.install_sinks(
                environ,
                detail=detail,
                attributes=observability.launch_attributes(
                    invocation_id=invocation_id or run_id,
                    run_id=run_id,
                    role="harness",
                    kind="run",
                    task=task_id,
                ),
            )
    return {"detail": detail, "enabled": enabled, "exporter": exporter}


def observability_line(record: Mapping[str, Any]) -> str:
    """The preflight line: `observability: detail=<d> enabled=<bool> exporter=<adot|otlp|none>`."""
    return (
        f"observability: detail={record['detail']} enabled={record['enabled']} "
        f"exporter={record['exporter']}"
    )


def _write_run_meta(
    run_dir: Path,
    *,
    started_at: float,
    task: Task,
    corpus: Corpus,
    gate: Gate,
    model: str | None,
    layout: str,
    arms: Sequence[str],
    timeouts: Mapping[str, int],
    deviations: Sequence[str],
    lorekeeper_health: Mapping[str, Any] | None = None,
    mcp_surface: Mapping[str, Any] | None = None,
    mcp_server_types: Mapping[str, Any] | None = None,
    corpus_root: str | None = None,
    worktrees_kept: bool | None = None,
    sandbox_image: str | None = None,
    corpus_overlay: str | None = None,
    inner_sandbox: str | None = None,
    store_probe: str | None = None,
    store_probe_attempts: int | None = None,
    credential_horizon: Mapping[str, Any] | str | None = None,
    pricing: Mapping[str, Any] | None = None,
    imds: Mapping[str, Any] | str | None = None,
    arm_cache_baseline: Mapping[str, Any] | str | None = None,
    inner_sandbox_decision: str | None = None,
    read_boundary: str | None = None,
    backend: str | None = None,
    agentcore: Mapping[str, Any] | None = None,
    observability: Mapping[str, Any] | None = None,
    gate_m2_residue: Mapping[str, Any] | None = None,
    toolchain: str = "maven",
    estate_transport: str | None = None,
    gate_width: int | None = None,
    gates_deferred: bool = False,
    gate_scratch: Mapping[str, Any] | None = None,
    free_disk: Mapping[str, Any] | None = None,
    agent_timeout_default_s: int | None = None,
    agent_timeout_source: str | None = None,
    role_settings: Mapping[str, Any] | None = None,
    storage: Storage | None = None,
    worktrees: Mapping[str, str] | None = None,
    start_repo_override: Mapping[str, str] | None = None,
    model_probe: Mapping[str, Any] | str | None = None,
    arm_cli: Mapping[str, Any] | None = None,
    arm_cli_flags: Mapping[str, Any] | None = None,
) -> None:
    """Record the run-level facts `render_report` needs and the journal does not carry.

    Every argument above except `trials` is a decision `main` made before the first trial, and none of
    them is a property of a trial, so none is in `trials.jsonl`; without this file a re-render
    could only recover them from the previous report's prose. The maven baseline is stored in full
    rather than as a
    count, so a re-render needs neither the cache nor a container runtime to reproduce the
    `gate runtime` row.

    Never raises: a run must not be lost to its own bookkeeping. The same rule `activity.py`'s
    per-call emit follows, and for the same reason.

    **Merged over an existing file**: a resume by `--run-id` writes this once,
    like a fresh run, and every key this invocation records replaces the earlier invocation's value
    while a key only the earlier file holds is kept - `abx_harness.write_run_meta`'s rule, so a
    re-render after a resume still reads what the first invocation recorded and this one did not.
    A fresh run directory has no file, and the merge is the identity.
    """
    payload = {
        "started_at": started_at,
        "task": task.id,
        "corpus": corpus.name,
        # `maven` or `node` - which gate, test-id shape and image set the figures
        # belong to (`_run_task` passes the corpus's; the default is `maven`, which
        # is also how `_rerender` reads a meta without the key).
        "toolchain": toolchain,
        "layout": layout,
        # The start repository named at launch, `None` without `--start-repo`.
        "start_repo_override": dict(start_repo_override) if start_repo_override else None,
        "arms": list(arms),
        # The vocabulary the arm ids above are written in. A meta lacking this key holds the
        # legacy arm ids and `_rerender` translates them on load - same rule as
        # `Trial.from_dict`.
        "arm_naming": ARM_NAMING,
        "timeouts": dict(timeouts),
        "deviations": list(deviations),
        "model": model,
        "gate_runtime": gate.runtime,
        "gate_enabled": gate.enabled,
        "gate_baseline": dict(gate.baseline),
        # What the pre-spend look at Lorekeeper found (`LorekeeperHealth.as_dict`).
        # For a meta lacking the key the report renders "not recorded".
        "lorekeeper_health": dict(lorekeeper_health) if lorekeeper_health is not None else None,
        # Per arm, the MCP servers granted and denied (`abx_harness.mcp_surface`).
        "mcp_surface": dict(mcp_surface) if mcp_surface is not None else None,
        # Per server, its transport and target (`abx_harness.mcp_server_types`).
        "mcp_server_types": dict(mcp_server_types) if mcp_server_types is not None else None,
        # Where the kept worktrees come from and whether they were kept, so a kept
        # tree - or a `restore_worktree` of a removed one - is self-describing.
        "corpus_root": corpus_root,
        "pinned_sha": corpus.pinned_sha,
        "worktrees_kept": worktrees_kept,
        # The build environment: the image arm X built in - the
        # operator's, or the gate's image the harness defaults to - and the overlay every corpus
        # worktree carried. Neither is in the journal, and a re-render cannot rediscover which JDK a
        # run built under; `None` is recorded as `None`, never guessed.
        "sandbox_image": sandbox_image,
        "corpus_overlay": corpus_overlay,
        # What the preflight canary measured for Claude's inner sandbox -
        # `"ok"`, `"unavailable: <bubblewrap's reason>"`, or `"unmeasured"` (dry run) - and the
        # flag every agent-arm trial was launched with follows it.
        "inner_sandbox": inner_sandbox,
        # The decision beside the measurement - a `declined ...` text for an `unavailable:`
        # reading (the daemon's seccomp profile does not let bubblewrap start),
        # `not applicable` for `ok`, `not measured`
        # on a dry run. `None` is a meta without the key.
        "inner_sandbox_decision": inner_sandbox_decision,
        # Where the agent arms' reads were bounded - `container` (the per-trial
        # container alone, the default) or `cli` (`AA_ARM_READ_BOUNDARY=cli`, the CLI's read block on top
        # of it). Figures recorded under the two are not pooled on denial or
        # turn counts. `None` is a meta without the key.
        "read_boundary": read_boundary,
        # What the store preflight found - `"ok"` (the in-image Lorekeeper
        # server answered `initialize` as the store identity) or `"not run"` (arm B not selected,
        # or a dry run). A refusal is never recorded here: it returns before this write, so a
        # run-meta exists only for a run whose grounded arm had a live store. `None` is a meta
        # without the key.
        "store_probe": store_probe,
        # How many processes the store probe needed - 1, or 2 when the first
        # ended without a `tools/list` result and the retry carried it. `None` = not run.
        "store_probe_attempts": store_probe_attempts,
        # What the credential-horizon preflight found - `HorizonVerdict.record()`
        # (`horizon_s`, `ok`, and per label the identity and the ISO-8601 expiry; no value) or
        # `"not run"` (no agent arm selected, or a dry run). A refusal is never recorded here, for the
        # same reason as the store probe's: it returns before this write. `None` is a meta without
        # the key.
        "credential_horizon": (
            dict(credential_horizon)
            if isinstance(credential_horizon, Mapping)
            else credential_horizon
        ),
        # The Bedrock rate cards `install_price_list_rates` installed for this
        # run, per configured model - `source`, `fetched_at`, the four dimensions in USD per MTok -
        # or `{"source": "static table (…)"}` where the Price List API was not asked or did not
        # answer. `None` is a meta without the key.
        "pricing": dict(pricing) if pricing is not None else None,
        # What the IMDS preflight read - `ImdsVerdict.record(allowed)` (the
        # instance's metadata options from the host, the container probe's answer, `ok`, `allowed`)
        # or `"not run"` (a dry run). A refusal is never recorded here: it returns before this write.
        # `None` is a meta without the key.
        "imds": dict(imds) if isinstance(imds, Mapping) else imds,
        # Which dependency snapshot seeded the arms:
        # `arm_cache.describe_baseline`'s record, or the string `unset` - never absent, so a reader
        # of the meta knows whether Maven ran offline and from what.
        ARM_CACHE_BASELINE_KEY: (
            dict(arm_cache_baseline)
            if isinstance(arm_cache_baseline, Mapping)
            else (arm_cache_baseline or ARM_CACHE_BASELINE_UNSET)
        ),
        # Which process boundary the arms ran behind - `docker` or `agentcore` -
        # and, under agentcore, the one preflight's verdict (`PreflightVerdict.record()`: the six
        # checks). A meta lacking the key is docker; `agentcore` is `None`
        # for every docker run.
        "backend": backend or BACKEND_DOCKER,
        "agentcore": dict(agentcore) if agentcore is not None else None,
        # `detail`, `enabled`, `exporter` - what the harness observed this run
        # at (`harness_observability`); `None` is a meta without the key.
        "observability": dict(observability) if observability is not None else None,
        # What the pre-baseline sweep of the gate repository removed -
        # `sweep_gate_residue`'s record (`removed`, `count`, `failed`) - or `None` when no gate ran
        # (`--skip-maven`, a dry run) or the meta lacks the key.
        "gate_m2_residue": dict(gate_m2_residue) if gate_m2_residue is not None else None,
        # How many gates may run at once (`AA_GATE_WIDTH`, default 1); a meta
        # lacking the key ran one gate at a time.
        "gate_width": gate_width,
        # Whether `--early-baselines` was on (the baseline worker at width 1);
        # a meta lacking the key ran without it.
        "gate_early_baselines": bool(getattr(gate, "early_baselines", False)),
        # Whether `--defer-gates` was in effect (asked for, and two or more
        # trials per arm); a meta lacking the key ran without it.
        "gates_deferred": bool(gates_deferred),
        # Where the Node gate worked (`gate_scratch.GateScratch.as_dict()`:
        # path, source local|run_dir, fstype, free/total bytes, reason); `None` for a Maven run or a
        # meta without the key (the run directory).
        "gate_scratch": dict(gate_scratch) if gate_scratch is not None else None,
        # The free space of the runs root at launch against the margin
        # (`disk_space.FreeDisk.record()`: path, free_gb, total_gb, required_gb, source, ok);
        # `None` under agentcore or for a meta without the key.
        "free_disk": dict(free_disk) if free_disk is not None else None,
        # The agent arms' default cap for this run's backend and whether it or
        # `--agent-timeout` set `timeouts`.
        "agent_timeout_default_s": agent_timeout_default_s,
        "agent_timeout_source": agent_timeout_source,
        # The context bound every agent arm of the run is launched with.
        **context_bound_record(os.environ),
        # Where arm X's tree
        # lives - `storage_policy` (`local-first` | `mounted`), `storage_reason` (why mounted: the
        # docker backend, the multirepo layout, or no work root with room), `local_work` (the chosen
        # `WorkRoot.as_dict()`, `None` when mounted) and `worktrees` (`{arm: <absolute path>}`,
        # planned pre-spend; the paths the trials used are `worktrees_made`, written into this file
        # once they ran). A
        # meta lacking the keys had every tree under the run directory.
        **(
            storage.as_meta()
            if storage is not None
            else {"storage_policy": "mounted", "storage_reason": "", "local_work": None}
        ),
        "worktrees": dict(worktrees) if worktrees is not None else {},
        # What budget each role ran with — per role `{effort, max_tokens,
        # read_timeout}` plus `child_context_clear_at` / `child_context_keep_turns`, from
        # `role_settings_record(os.environ)`; `None` when the environment could not be resolved or the
        # meta lacks the key. The `role`/`settings` trace events are the per-agent confirmation.
        "role_settings": dict(role_settings) if role_settings is not None else None,
        # The arm-X model-id probe - `ProbeResult.as_record()` (`ok` True/None,
        # `resolved`, `missing`, `source`, `error`) or `"not run"` (arm X not selected, no client
        # factory); a refusal returns before this write. `None` is a meta without the key.
        "model_probe": dict(model_probe) if isinstance(model_probe, Mapping) else model_probe,
        # The arm CLI preflight - `{version, minimum, verdict: ok | refused |
        # not_judged, source}` on both backends. `None` is a
        # meta without the key.
        "arm_cli": dict(arm_cli) if arm_cli is not None else None,
    }
    # `daemon` (loopback `git daemon`) or `file` (the EFS bare mirrors on AgentCore);
    # written only for a multirepo run.
    if estate_transport is not None:
        payload["estate_transport"] = estate_transport
    # The arm CLI flag check - `{asked, known, verdict: ok | refused | not_judged |
    # not_asked, source}`; written only when the caller made the check.
    if arm_cli_flags is not None:
        payload["arm_cli_flags"] = dict(arm_cli_flags)
    try:
        # The record itself, not `read_run_meta`'s reading of it (which adds a recorded run's
        # second file): an absent or unreadable earlier file merges as nothing, so a fresh run writes
        # exactly `payload`.
        try:
            earlier = json.loads((run_dir / RUN_META_NAME).read_text(encoding="utf-8"))
        except OSError, ValueError:
            earlier = {}
        merged: dict[str, Any] = dict(earlier) if isinstance(earlier, dict) else {}
        merged.update(payload)
        (run_dir / RUN_META_NAME).write_text(json.dumps(merged, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"> warning: could not write {RUN_META_NAME}: {exc}", file=sys.stderr)


def _rederive_completion(run_dir: Path, recorded: Sequence[Trial]) -> None:
    """Fill `complete` and the four delivery figures on an arm-X row that loaded without them.
    **In memory only: the journal is never rewritten.**

    A row journalled without the flag loads with `complete is None`, and for arm X that is
    "this row cannot say", not a verdict - so the flag is re-derived from the plan the run left on
    disk, the way `delivery_completion` derives it for a live run whose ledger carries no account:
    `all(done)` over `tasks.json`, stories from `story_ids` x `done`. Read at
    `run_dir / "aa-runs" / <name>`, never at `artifacts["aa_run_dir"]` as recorded: that is an
    absolute path of the box the run happened on, and a run directory can be moved; only the
    run's own directory name is trusted. A row that already
    carries a flag is left alone - it is what the harness read when the money was spent - and
    `delivery_completion` never raises, so a run with no plan on disk stays `None` and renders
    `not recorded`. The journal is not rewritten because it is the record of what was known at the
    time, and a re-render must be repeatable from it: run twice, same document.
    """
    for trial in recorded:
        if trial.arm != PIPELINE_ARM or trial.complete is not None:
            continue
        name = Path(trial.artifacts.get("aa_run_dir") or "").name
        if not name:
            continue
        completion = delivery_completion({}, run_dir / "aa-runs" / name)
        trial.complete = completion.complete
        trial.metrics.stories_built = completion.stories_built
        trial.metrics.stories_partial = completion.stories_partial
        trial.metrics.stories_not_built = completion.stories_not_built
        trial.metrics.tasks_done = completion.tasks_done


def _write_flow_document(run_dir: Path) -> Path | None:
    """`ABX_BENCHMARK_FLOW.md` beside the journal, after the report.

    One timeline document per execution - one section per arm, one flow chart per arm last - rendered by
    `autonomous_agent.harness.abx_flow` from the run's own records, so `python -m autonomous_agent.harness.abx_flow --run-dir <dir>`
    re-renders a recorded run's byte for byte. `write_flow` already never raises (a torn record renders as
    *not recorded*); the `except` here is the belt to those braces, because this frame sits on the path
    of a paid run's verdict and a document must never cost it: a failure is one stderr line, never an
    exit code. The path goes to stderr beside `report:`, where the operator reads both.
    """
    try:
        path = write_flow(run_dir)
    except Exception as exc:  # noqa: BLE001 - the flow document must never cost the verdict
        print(f"flow: not written — {type(exc).__name__}: {exc}", file=sys.stderr)
        return None
    print(f"flow: {path}", file=sys.stderr)
    return path


def _rescore_isolation(run_dir: Path) -> int:
    """`--rescore-isolation`: `rescore_isolation.write_rescore`, one line per row.
    **Spends nothing** and never rewrites the journal; see `autonomous_agent/harness/rescore_isolation.py`.
    """
    try:
        path = write_rescore(run_dir)
    except (OSError, ValueError) as exc:
        print(f"> rescore-isolation: cannot rescore {run_dir}: {exc}", file=sys.stderr)
        return EXIT_HARNESS_ERROR
    doc = json.loads(path.read_text(encoding="utf-8"))
    for row in doc["rows"]:
        print(
            f"> arm {row['arm']} trial {row['trial']}: outside_reach "
            f"{row['original_outside_reach']} -> {row['outside_reach']}, status "
            f"{row['original_status']} -> {row['status']} ({row['summary']})"
        )
    print(f"> rescore-isolation: wrote {path}")
    return EXIT_RESCORED


def _rerender(run_dir: Path, report_path: Path) -> int:
    """Re-render a recorded run's report from its journal and `run-meta.json`. **Spends nothing.**

    Reformatting a report should not cost what the run cost. This reads `trials.jsonl` back through
    `Trial.from_dict` and hands it to the same `render_report` a live run uses - one implementation,
    so a re-render cannot drift from a fresh render - and it touches no model, no container, no git
    daemon and no corpus worktree.

    **It refuses rather than guesses.** A run without `run-meta.json` has no record of the
    values it holds, and they are not derivable from the journal: inventing a start time or
    re-probing for a
    container runtime would produce a plausible, wrong document with no error.
    """
    # Pre-seeded over **every** known arm, not over the two this run asked for: the exit-code
    # loop below reports "asked for and produced no Trial" by walking this mapping, so an arm
    # missing from it is an arm whose total failure to run could not be reported. The journal is
    # grouped by arm in journal order - trial order per arm - and
    # `render_report` reads each arm's last row for the single-trial sections.
    trials: dict[str, list[Trial]] = {arm: [] for arm in KNOWN_ARMS}
    try:
        recorded = load_journal(run_dir)
    except OSError as exc:
        print(f"cannot read {run_dir}/trials.jsonl: {exc}", file=sys.stderr)
        return EXIT_PREFLIGHT
    if not recorded:
        print(f"no trials journalled in {run_dir}", file=sys.stderr)
        return EXIT_PREFLIGHT
    for trial in recorded:
        trials.setdefault(trial.arm, []).append(trial)
    # An arm-X row without `complete` may have its plan on disk. See the helper.
    _rederive_completion(run_dir, recorded)

    meta_path = run_dir / RUN_META_NAME
    if not meta_path.is_file():
        print(
            f"{meta_path} is absent, so this run predates it and cannot be re-rendered: its start "
            "time, container runtime, maven baseline, per-arm caps and deviation list are not in "
            "the journal and must not be guessed. Write one by hand from the run's own record if "
            "you have it.",
            file=sys.stderr,
        )
        return EXIT_PREFLIGHT
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"cannot read {meta_path}: {exc}", file=sys.stderr)
        return EXIT_PREFLIGHT

    gate = Gate(enabled=bool(meta.get("gate_enabled", True)))
    gate.runtime = meta.get("gate_runtime")
    # A run-meta without the key was gated by Maven.
    gate.toolchain = meta.get("toolchain") or "maven"
    recorded_baseline = meta.get("gate_baseline")
    if isinstance(recorded_baseline, dict) and recorded_baseline:
        gate.baseline = dict(recorded_baseline)
    else:
        # **Counts only.** A run whose per-test baseline mapping was never recorded, or whose
        # `runs/_baselines` cache has since been removed, can still render a true `gate runtime`
        # row: `render_report` reads that baseline for exactly two things, `len()` and a count of
        # `"fail"`, and never prints a test name. So a placeholder mapping carrying those two counts
        # reproduces the row without inventing anything a reader sees. If neither the mapping nor
        # the counts were recorded this is empty, and the row honestly reads `baseline 0 tests`.
        total = int(meta.get("gate_baseline_tests") or 0)
        failures = int(meta.get("gate_baseline_failures") or 0)
        gate.baseline = {
            f"unrecorded-{i}": ("fail" if i < failures else "pass") for i in range(total)
        }
    arms = tuple(meta.get("arms") or [t.arm for t in recorded])
    # A meta without an `arm_naming` key holds the legacy arm ids;
    # translate them the same way `Trial.from_dict` translated the journal rows above, or the
    # `arms`/`timeouts` lookups would silently address the WRONG arms (a legacy "a" is the current
    # arm B, a legacy "b" the current arm X).
    legacy_meta = meta.get("arm_naming") != ARM_NAMING
    if legacy_meta:
        arms = tuple(LEGACY_ARM_MAP.get(arm, arm) for arm in arms)
    # Refuse on a malformed file instead of dying on a `KeyError`. Exit 1 is `EXIT_TRIAL_FAILED`
    # here, so an uncaught raise would report a crashed *reformat* as a failed benchmark run - and
    # a hand-written run-meta.json can miss a key.
    missing = [k for k in ("task", "corpus", "started_at") if k not in meta]
    if missing:
        print(
            f"{meta_path} is missing {', '.join(missing)}; a re-render will not guess them",
            file=sys.stderr,
        )
        return EXIT_PREFLIGHT
    try:
        # A recorded run may name a retired id: its text is kept for exactly this.
        # An ad hoc run's task is rebuilt from its recorded prompt, not read from the registry.
        task = (
            adhoc_arm.task_from_record(str(meta["task"]), dict(meta))
            if adhoc_arm.is_adhoc(meta["task"])
            else get_task(meta["task"], include_retired=True)
        )
        corpus = get_corpus(meta["corpus"])
        started = float(meta["started_at"])
    except (KeyError, TypeError, ValueError) as exc:
        print(f"{meta_path} is unusable: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_PREFLIGHT
    # A run started with `--start-repo` re-renders from the same start.
    override = meta.get("start_repo_override")
    if isinstance(override, Mapping) and override.get("name"):
        task = dataclasses.replace(task, start_repo=str(override["name"]))
    timeouts = {
        (LEGACY_ARM_MAP.get(k, k) if legacy_meta else k): int(v)
        for k, v in (meta.get("timeouts") or {}).items()
    }

    # **A backfilled run-meta is a provenance fact about the document, so it becomes a deviation.**
    # Values recovered by hand after the run - a start time read off an earlier rendering of this
    # same report, a gate baseline reconstituted from two counts because the per-test mapping was
    # deleted - must be visible to whoever reads the report, not just to whoever opens the json.
    deviations = list(meta.get("deviations") or [])
    # A run recorded under the legacy arm naming must say its labels were translated: the report
    # renders current letters
    # while the run directory's own files keep the old ones (`Trial.disk_arm` bridges the two).
    legacy_rows = [t for t in recorded if t.arm_naming != ARM_NAMING]
    if legacy_meta or legacy_rows:
        deviations.append(
            "this run predates the 2026-08-28 arm renaming (0→A, A→B, B→X): arm ids were "
            "translated on load, and the run directory's own artifact names (`wt-*`, `diff-*`, "
            "`stream-*`) keep the letters they were written with"
        )
    if meta.get("_backfilled"):
        detail = (
            "hand-backfilled `run-meta.json`: this run predates the file, so its run-level facts"
        )
        if not (isinstance(recorded_baseline, dict) and recorded_baseline):
            detail += (
                " were recovered after the fact and the per-test gate baseline is reconstituted from"
                " counts alone"
            )
        else:
            detail += " were recovered after the fact"
        deviations.append(detail)

    # A run gated under the earlier gate-clean reading says so - in
    # the document (a deviation) and on stderr.
    reading_line = gate_clean_reading_line(recorded, started_at=started, toolchain=gate.toolchain)
    if reading_line:
        deviations.append(reading_line)
        print(reading_line, file=sys.stderr)

    report_path.write_text(
        render_report(
            task=task,
            corpus=corpus,
            trials=trials,
            gate=gate,
            model=meta.get("model"),
            layout=meta.get("layout") or "mono",
            run_id=run_dir.name,
            run_dir=run_dir,
            artifacts_dir=run_dir / "artifacts",
            timeouts=timeouts,
            deviations=deviations,
            started_at=started,
            arms=arms,
            sandbox_image=meta.get("sandbox_image"),
            corpus_overlay=meta.get("corpus_overlay"),
            cache_baseline=meta.get(ARM_CACHE_BASELINE_KEY),
            backend=meta.get("backend"),
        ),
        encoding="utf-8",
    )
    _write_flow_document(run_dir)
    print(json.dumps(summarise(recorded), indent=2))
    # The per-arm `complete` reading beside the path, so a re-render's operator sees what the
    # re-derivation found without opening the document - the arm's last row, as the report reads.
    flags = ", ".join(
        f"arm {arm.upper()} {complete_cell(rows[-1])}" for arm, rows in trials.items() if rows
    )
    print(
        f"re-rendered from {run_dir} (no model call, no spend); complete: {flags}",
        file=sys.stderr,
    )
    print(f"report: {report_path}", file=sys.stderr)
    # The rows read under the current verdict rule, said when it is not what the
    # run recorded; the recorded files stay as they are.
    recomputed = recomputed_verdict_line(run_dir, recorded, arms)
    if recomputed:
        print(recomputed, file=sys.stderr)
    return EXIT_RERENDERED


# --- driver -----------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """The command line. Its own function so a test can parse a flag without driving `main`.

    A default that is a plain setting is `[harness]` of the project file under
    the operator's overlay, read for the scope of the backend the launch names (`AA_AGENT_BACKEND`,
    else the file's `agent_backend`); a flag still wins."""
    backend_default = os.environ.get(AGENT_BACKEND_ENV) or str(
        project_config.lookup(
            project_config.resolve(project_config.merged(), None), "agent_backend"
        )
    )

    def cfg(path: str) -> Any:
        scope = backend_default if backend_default in AGENT_BACKENDS else None
        return harness_config.value(path, scope)

    default_task = default_task_id()

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--rescore-isolation",
        type=Path,
        default=None,
        metavar="RUN_DIR",
        help=(
            "re-run the isolation scan over a recorded run's transcripts with today's classifier and "
            f"write `{RESCORE_NAME}` beside its journal, spending nothing. `trials.jsonl` is never "
            f"rewritten. Exits {EXIT_RESCORED} once the file is written, {EXIT_HARNESS_ERROR} when "
            "the journal cannot be read. Every other flag is ignored."
        ),
    )
    ap.add_argument(
        "--rerender-from",
        type=Path,
        default=None,
        metavar="RUN_DIR",
        help=(
            "re-render a recorded run's report from its journal and its `run-meta.json`, spending "
            f"nothing. Exits {EXIT_RERENDERED}, never 0: a reformat is not a benchmark result. "
            "Every other flag except --report is ignored, because the run's own record supplies "
            "them. Refuses a run with no run-meta.json rather than guessing its start time or "
            "re-probing for a container runtime."
        ),
    )
    ap.add_argument(
        "--tasks",
        "--task",
        dest="tasks",
        type=parse_tasks,
        default=default_task or None,
        metavar="ID[,ID...]|*",
        help=(
            f"which registered tasks to run (default {default_task or 'none'}): one id, several "
            "separated by commas (spaces allowed), or '*' for every registered task. Two or more "
            "run one after another in registry order - the order they were registered in, cheapest "
            "first, whatever order they were typed in - each with its own run directory, journal "
            "and report (<stem>-<task id><suffix> beside --report), the selected arms concurrent "
            "within each task as usual; the exit code is the first non-zero one in run order. An "
            "unknown id is refused here, before anything is spent. --task is the same flag (its "
            "name until 19/09/2026)."
        ),
    )
    ap.add_argument("--corpus", default=cfg("corpus"))
    ap.add_argument(
        "--start-repo",
        default=None,
        help=(
            "run every task multirepo from this repository (AA-579): a member of a polyrepo corpus "
            "or a service directory of a mono corpus; implies --layout multirepo, refuses --layout "
            "mono and a task that registers a different start; recorded in run-meta.json "
            "(start_repo_override) and the deviations"
        ),
    )
    ap.add_argument(
        "--layout",
        choices=("mono", "multirepo"),
        default=None,
        help=(
            "default: multirepo when the task declares a start_repo or the corpus is a polyrepo "
            "one (mono is then refused), else mono. Forcing mono on a train-ticket task with a "
            "start_repo is permitted and confounds any discovery result, because one search "
            "then reaches all 47 services."
        ),
    )
    ap.add_argument(
        "--arm",
        type=parse_arms,
        default=str(cfg("arm")),
        metavar="A|B|X|A+B+X",
        help=(
            "which arms to run, case-insensitive, joined with '+' in any order: A one agent with "
            "no Lorekeeper, B one agent with Lorekeeper, X the pipeline. Any combination is "
            "accepted (A, A+B, B+X, A+B+X, ...). Default B, because arm X costs roughly an order "
            "of magnitude more per execution, so spending it is opted into rather than inherited. "
            "A and B cost about the same, and A+B is the pair that isolates Lorekeeper."
        ),
    )
    ap.add_argument(
        "--sequential",
        action="store_true",
        default=bool(cfg("sequential")),
        help=(
            "run the selected arms one after another in spend order (A, B, X). Default: two or "
            "more arms run concurrently, one worker per arm, and the report discloses that as a "
            "deviation because every wall clock was measured under shared load. Pass this for "
            "the cheapest-first fail-fast order - a broken instrument then fails on arm A or B "
            "before arm X is paid for - or when one arm's wall clock must not be affected by the "
            "others running beside it. One arm is always sequential; the flag changes nothing."
        ),
    )
    ap.add_argument(
        "--model",
        default=None,
        help=f"The model every arm runs on. Default: {DEFAULT_MODEL_ID} (since 10/11/2026; "
        "us.anthropic.claude-fable-5-1 from 18/09/2026; "
        "until then the shell's ANTHROPIC_DEFAULT_OPUS_MODEL, us.anthropic.claude-opus-5 on "
        "every recorded run). A Bedrock model id, not a CLI alias - see `resolve_model`.",
    )
    ap.add_argument(
        "--trials",
        type=int,
        default=int(cfg("trials")),
        help=(
            "executions per selected arm (default 1: a plain run is one execution of each arm, as "
            "every run before 31/10/2026 was). Each trial is journalled as it finishes; with 2 or "
            "more the report renders each arm's last trial in its single-trial sections. Between 2 "
            "and 4 a warning says the spread of an agent arm does not support a comparison."
        ),
    )
    ap.add_argument(
        "--run-id",
        default=None,
        help=(
            "names this run directory and is the resume key (31/10/2026): an existing directory's "
            "trials.jsonl seeds the run, every (arm, trial) already recorded is skipped and said so, "
            "a ceiling-prevented row is not (it never ran), and run-meta.json is merged over the "
            "earlier invocation's. Until 31/10/2026 it only named the directory."
        ),
    )
    ap.add_argument(
        "--arm-x-budget-usd",
        type=float,
        default=None,
        help=(
            "dollar ceiling for ARM X ONLY, across every arm-X trial of the run directory (a resumed "
            "attempt's included), enforced BETWEEN trials against a modelled Bedrock price over "
            "recorded tokens: a trial already running is never interrupted, the next one is refused "
            "and journalled as a budget_stopped row, that arm's loop ends and the other arms finish. "
            "Omitted means no ceiling. Arms A and B carry no dollar bound (the 2026-08-27 sibling "
            "alignment removed their in-flight --max-budget-usd); their only per-trial guard is the "
            "clock."
        ),
    )
    ap.add_argument(
        "--arm-x-trial-budget-usd",
        type=float,
        default=None,
        help=(
            "expected cost of one arm-X trial, the projection term for the ceiling above (spent + "
            "this >= ceiling refuses the next trial). Omitted, the projection is the largest priced "
            "arm-X trial recorded so far, which can overshoot by one trial. Inert without "
            "--arm-x-budget-usd, and said so."
        ),
    )
    ap.add_argument("--artifacts-dir", type=Path, default=None)
    ap.add_argument("--agent-timeout", type=int, default=None)
    ap.add_argument(
        "--agent-context-bound",
        default=None,
        metavar="TOKENS|off",
        help="The context bound every agent arm is launched with (AA-795): the CLI's own "
        "--autocompact window in tokens (100000 to 1000000; `150k` is 150000), or `off` for none. "
        "Wins over AA_ARM_CONTEXT_BOUND; without either the default applies "
        "(arm_container.DEFAULT_CONTEXT_BOUND). Recorded in run-meta.json and on each agent-arm row.",
    )
    ap.add_argument(
        "--remove-worktrees",
        action="store_true",
        default=bool(cfg("remove_worktrees")),
        help="Tear each trial's worktree down after the trial, as every run did until "
        "18/09/2026. Default: keep it (a registered worktree of the corpus at the pin, the "
        "arm's actual code, handed back to the host user after the gate); the report links it.",
    )
    ap.add_argument(
        "--skip-maven",
        action="store_true",
        default=bool(cfg("gate.skip")),
        help="run without the validation gate (Maven or Node); the result is unvalidated",
    )
    ap.add_argument("--container-runtime", default=None)
    ap.add_argument(
        "--maven-timeout",
        "--gate-timeout",
        dest="maven_timeout",
        type=int,
        default=int(cfg("gate.maven_timeout_s")),
        help="Seconds per gate run of either toolchain: one mvn run, or one repository's install "
        "and test under the Node gate (--gate-timeout is an alias, 02/11/2026)",
    )
    ap.add_argument(
        "--gate-width",
        dest="gate_width",
        type=int,
        default=None,
        help="How many arms' gates may run at once (AA-636, 10/11/2026). Default: AA_GATE_WIDTH, "
        "else 1 - one gate at a time, every run's behaviour so far. Above 1 the gates share the "
        "install cache concurrently and, under a container runtime, first-time Node baselines "
        "start in a background worker as soon as an arm's diff names their repositories.",
    )
    ap.add_argument(
        "--early-baselines",
        dest="early_baselines",
        action="store_true",
        default=bool(cfg("gate.early_baselines")),
        help="Start first-time Node baselines in the background worker at gate width 1 too "
        "(AA-650, 10/11/2026), each on its own package cache under the run directory, discarded "
        "afterwards. Off by default and unmeasured; needs a container runtime (refused otherwise, "
        "exit 2). With --gate-width above 1 the worker runs as before, on the shared cache.",
    )
    ap.add_argument(
        "--defer-gates",
        dest="defer_gates",
        action="store_true",
        default=bool(cfg("gate.defer")),
        help="With --trials above 1, start an arm's next trial as soon as the previous trial's "
        "session has ended and its diff is captured; that trial's gate and scoring run on the "
        "arm's gate worker beside it, still bounded by --gate-width (AA-866, 13/11/2026). Off by "
        "default and unmeasured. Each trial is journalled when its gate finishes, in trial order "
        "per arm; a trial whose gate had not finished when the harness died is not recorded and "
        "is run again on resume. A recorded deviation: the next trial's wall clock is measured "
        "beside a running gate. Inert with one trial per arm.",
    )
    ap.add_argument("--no-sandbox", action="store_true", default=bool(cfg("no_sandbox")))
    ap.add_argument(
        "--probe-requests",
        action="store_true",
        default=bool(cfg("probe_requests")),
        help=(
            "before arm X spends, send one Converse per distinct resolved role "
            "request (the role's exact additional_request_fields, maxTokens 16) and refuse on a "
            "ValidationException; recorded as model_probe.requests. Off by default (cents, not $0)"
        ),
    )
    ap.add_argument(
        "--stop-on-arm-api-error",
        action=argparse.BooleanOptionalAction,
        default=bool(cfg("stop_on_arm_api_error")),
        help=(
            "10/11/2026, AA-646: when an agent arm (A or B) ends with an API error before its first "
            "turn (`terminal_reason: api_error`, no model turn in its stream), stop the arms still "
            "running, journal that arm `error` with the API's message and exit non-zero with a "
            "one-line reason. On by default; --no-stop-on-arm-api-error lets the other arms finish"
        ),
    )
    ap.add_argument(
        "--backend",
        choices=AGENT_BACKENDS,
        default=backend_default,
        help=(
            "which process boundary the arms run behind (25/10/2026, Deploy to Amazon Bedrock "
            "AgentCore): `docker` - today's per-trial containers and the product's container "
            "dispatcher - or `agentcore` - arms A and B as sessions of the arm runtime, arm X through "
            "the product's AgentCore dispatcher, the Maven gate in this process on the image's Maven "
            "(`local`), and one AgentCore preflight (endpoints READY, EFS writable, the config mount "
            "read-only, memory ACTIVE, the in-image store probe, the Maven snapshot `m2/current` at "
            "its digest, the budget under the session lifetime) in place of the canary, bubblewrap, "
            "IMDS and frozen-credential checks. "
            f"Figures from the two are different generations. Default: {AGENT_BACKEND_ENV}, else docker."
        ),
    )
    ap.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help=(
            f"where run directories are written (default {harness_config.default('runs_dir')}; "
            "the orchestrator session "
            "passes /mnt/aa/runs). The Maven baseline cache `_baselines` sits under it."
        ),
    )
    ap.add_argument(
        "--expected-m2-digest",
        default=None,
        help=(
            "the digest the EFS Maven snapshot must carry under the agentcore backend (30/10/2026, "
            "AgentCore build performance R4): `arm_cache.describe_baseline`'s sha256 of the operator's "
            "local snapshot, which the client sends when AA_ARM_CACHE_BASELINE is set; the preflight's "
            "`maven_snapshot` check refuses a `m2/current` whose digest differs. Default: none - the "
            "snapshot is checked against its own digest.txt only. Ignored under docker."
        ),
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "validate the whole path without a model call. Exits 4 on success, never 0: a benchmark "
            "that reports success without spending would be worse than no benchmark."
        ),
    )
    ap.add_argument(
        "--report",
        type=Path,
        default=None,
        help=f"default {harness_config.default('report_dir')}/{REPORT_NAME}",
    )
    return ap


def main(
    argv: Sequence[str] | None = None,
    *,
    price_list_client: Callable[[], Any] | None = None,
    bedrock_client: Callable[[], Any] | None = None,
    bedrock_runtime_client: Callable[[], Any] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    #: The model-id probe's client factory, injected the same way.
    args.bedrock_client = bedrock_client
    #: The request probe's `bedrock-runtime` client factory (`--probe-requests`).
    args.bedrock_runtime_client = bedrock_runtime_client
    # The Price List client factory `_run_task` hands `install_price_list_rates`.
    # Injected here and passed by the `__main__` block only, so a programmatic call - every test that
    # drives `_run_task` end to end - reaches no network and prices from the cache or the static table.
    args.price_list_client = price_list_client

    default_report = PROJECT_ROOT / str(harness_config.default("report_dir")) / REPORT_NAME
    # Before every preflight check, because a re-render needs none of them: no corpus, no scorer, no
    # container runtime, no sandbox, no estate, no daemon. Skipping them is the point.
    if args.rescore_isolation is not None:
        return _rescore_isolation(args.rescore_isolation)
    if args.rerender_from is not None:
        return _rerender(args.rerender_from, args.report or default_report)

    # One task or several: each task is one complete benchmark run - its own preflight,
    # run directory, journal, orchestration record and report - run one after another in registry
    # order (`parse_tasks`). Nothing runs across tasks at once: spend and the sandbox are per
    # task. A task refused at preflight does not stop the ones after it; the exit code is the
    # first non-zero in run order (`exit_code_for_tasks`).
    tasks: tuple[Task, ...] = args.tasks or ()
    if not tasks:
        known = ", ".join(TASKS) or "none registered"
        print(f"no task named: --tasks ID[,ID...]|*; known: {known}", file=sys.stderr)
        return EXIT_PREFLIGHT
    report_paths = report_paths_for(args.report or default_report, tasks)
    codes: list[int] = []
    for index, (task, report_path) in enumerate(zip(tasks, report_paths), start=1):
        if len(tasks) > 1:
            print(f"[{task.id}] task {index} of {len(tasks)}", file=sys.stderr)
        codes.append(_run_task(args, task, report_path))
    if len(tasks) > 1:
        for task, code, report_path in zip(tasks, codes, report_paths):
            verdict = "PASS" if code == EXIT_OK else f"FAIL (exit {code})"
            print(f"[{task.id}] {verdict} - report: {report_path}", file=sys.stderr)
    return exit_code_for_tasks(codes)


#: Printed and refused when no container runtime answers `images` and the run is not a dry run:
#: every arm runs in a container (agent arms in their own, arm X's shell in a run
#: container), so a box without one can run nothing - and the canary could not measure it either.
NO_RUNTIME_REFUSAL = (
    "no working container runtime found (docker/podman answering `images`): the isolation canary "
    "cannot run and neither could any contained arm. Install a runtime, or pass --dry-run to "
    "validate the rest of the path."
)


def canary_preflight(
    runtime: str, run_dir: Path, run_id: str, *, image: str, flags: Sequence[str] = ()
) -> CanaryVerdict:
    """The isolation canary, once per run, before any trial is paid for.

    Starts `image` the way a trial would - `container_run_argv`'s hardening, arm A's four mount
    kinds with empty sources under `<run>/_canary/` - and asks the container whether it can read the
    harness checkout root, the runs root, `~/.claude`, `~/.m2` and a marker file this function writes
    with random content beside the run directory (`<runs root>/_canary-marker-<run id>`). Any
    `READABLE` is the caller's `EXIT_PREFLIGHT`, the paths named. The marker and the scratch are
    removed whatever the verdict. The runner is the module-level `canary_runner`, looked up at call
    time so a test drives this with no daemon.
    """
    scratch = run_dir / "_canary"
    marker = run_dir.parent / f"{MARKER_PREFIX}{run_id}"
    try:
        mounts = canary_mounts(scratch)
        write_marker(marker)
        probes = host_probes(marker=marker, runs_root=run_dir.parent)
        return run_canary(
            canary_runner,
            runtime=runtime,
            image=image,
            mounts=mounts,
            marker=marker,
            probes=probes,
            run_id=run_id,
            flags=flags,
        )
    finally:
        marker.unlink(missing_ok=True)
        shutil.rmtree(scratch, ignore_errors=True)


#: `[local.harness] inner_sandbox`: `auto` - the canary's bubblewrap reading
#: decides whether the agent arms' settings carry Claude's sandbox block - or `off`, no block. A local
#: key only: a hosted session is the boundary and the code leaves the block out there.
INNER_SANDBOX_AUTO = "auto"
INNER_SANDBOX_OFF = "off"
INNER_SANDBOX_SETTINGS: tuple[str, ...] = (INNER_SANDBOX_AUTO, INNER_SANDBOX_OFF)
INNER_SANDBOX_OFF_NOTE = "off: [local.harness] inner_sandbox"


def inner_sandbox_setting(env: Mapping[str, str] | None = None) -> str:
    """`[local.harness] inner_sandbox`, the operator's overlay applied. Any word but `auto` and
    `off` is a `ValueError` naming the key."""
    setting = str(harness_config.value("inner_sandbox", BACKEND_DOCKER, env))
    if setting not in INNER_SANDBOX_SETTINGS:
        raise ValueError(
            f"[local.harness] inner_sandbox must be one of {', '.join(INNER_SANDBOX_SETTINGS)}; "
            f"got {setting!r}"
        )
    return setting


def configured_runs_dir(backend: str, env: Mapping[str, str] | None = None) -> Path:
    """Where runs land when `--runs-dir` is not typed: `RUNS_DIR` (the project file's `[harness]
    runs_dir` under the checkout) unless the backend's scope or the operator's overlay names another
    directory - `[agentcore.harness] runs_dir` on the shared file system. A
    relative value is under the checkout."""
    configured = str(harness_config.value("runs_dir", backend, env))
    if configured == harness_config.default("runs_dir"):
        return RUNS_DIR
    path = Path(configured).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def inner_sandbox_measurement(bwrap: str) -> tuple[bool, str]:
    """The canary's bubblewrap line as the launch flag and the run-meta note.

    `"ok"` -> `(True, "ok")`: Claude's inner sandbox rides in every agent arm's settings document.
    `"failed: <reason>"` -> `(False, "unavailable: <reason>")`: the block is left out, because
    `failIfUnavailable` would otherwise refuse every trial - Docker's
    builtin seccomp profile blocks the user namespaces bubblewrap needs. An empty line (not printed,
    not parsed) is `(False, "unavailable: not measured")`: absence of proof is treated as absence.
    """
    if bwrap == "ok":
        return True, "ok"
    reason = bwrap.removeprefix("failed:").strip() or "not measured"
    return False, f"unavailable: {reason[:300]}"


#: Bubblewrap declined. The canary reads `unavailable: bwrap: No permissions to
#: creating new namespace…` where Docker's default seccomp profile blocks unprivileged
#: user namespaces; letting bubblewrap start would need that profile plus one
#: `SCMP_ACT_ALLOW` rule for clone/clone3/unshare/setns/mount/umount2/pivot_root and
#: `--security-opt systempaths=unconfined` - escape-class syscalls allowed and masked `/proc`/`/sys`
#: paths unmasked, to gain an inner wall inside the outer one. The arms run without it: the
#: container carries a read-only root, uid
#: 1000, all capabilities dropped, `no-new-privileges` and a pids limit, and the instance role
#: over IMDS is guarded by the IMDS preflight. These three values
#: make the record say so - beside the measured string, never instead of it.
INNER_SANDBOX_DECLINED_DATE = "26/09/2026"
INNER_SANDBOX_DECLINED = f"declined {INNER_SANDBOX_DECLINED_DATE} - see .sdd/DESIGN.md Decisions"
INNER_SANDBOX_NOT_APPLICABLE = "not applicable"
INNER_SANDBOX_NOT_MEASURED = "not measured"
#: The report's sentence, appended by `_deviations_for(inner_sandbox_declined=True)` only for a run
#: whose canary read unavailable: the arms were contained by their containers alone.
INNER_SANDBOX_DECLINED_DEVIATION = (
    "Claude's inner sandbox was unavailable inside the arm container (bubblewrap under the daemon's "
    f"default seccomp profile) and the daemon-side allowance was declined {INNER_SANDBOX_DECLINED_DATE} "
    "(see .sdd/DESIGN.md Decisions): the agent arms were contained by their containers alone"
)


def inner_sandbox_decision(note: str) -> str:
    """The decision that goes with the canary's run-meta note.

    `"ok"` needs none (`not applicable`); a dry run's `"unmeasured"` made no measurement to decide
    on (`not measured`); everything else is the `unavailable: …` reading, which is the one that
    is declined rather than worked around.
    """
    if note in ("ok", INNER_SANDBOX_OFF_NOTE):
        return INNER_SANDBOX_NOT_APPLICABLE
    if note == "unmeasured":
        return INNER_SANDBOX_NOT_MEASURED
    return INNER_SANDBOX_DECLINED


def inner_sandbox_line(note: str) -> str:
    """The launch line printed right after the canary's own: `inner sandbox: unavailable (declined
    <date>)`, `inner sandbox: ok`, or `inner sandbox: unmeasured` - the decision rides only the
    reading it applies to."""
    if inner_sandbox_decision(note) == INNER_SANDBOX_DECLINED:
        return f"inner sandbox: unavailable (declined {INNER_SANDBOX_DECLINED_DATE})"
    return f"inner sandbox: {note}"


#: What `run-meta.json`'s `store_probe` reads when the probe did not run: arm B not selected, or
#: a dry run. The other value is `"ok"`; a refusal returns before the run-meta is written.
STORE_PROBE_NOT_RUN = "not run"


def store_preflight(
    runtime: str,
    run_id: str,
    *,
    image: str,
    env: Mapping[str, str],
    model: str | None = None,
    store_credentials: Mapping[str, str] | None = None,
    store_session: CredentialSource | None = None,
) -> StoreProbeVerdict:
    """The store probe, once per run,
    right after the canary and before the gate, only when arm B is selected.

    Builds the grounded trial's environment exactly as `run_agent_arm` does - `lorekeeper_store_env`
    (the store keys) plus the store's frozen identity (`store_credentials` ready-made, else
    `arm_credentials.store_credentials(env, session=store_session)`), handed to `container_env` as
    `lorekeeper`; the region and model id derived as the trial derives them; `credentials=None`
    because the probe runs no `claude`, so no Bedrock identity rides - and runs `run_store_probe`
    through the module-level `store_probe_runner`, looked up at call time so a test drives this with
    no daemon. The verdict names the identity source (`identity_source(env)`: the profile, or the
    harness session). A shell naming no store is `LorekeeperStoreUnconfigured` and a store identity
    that cannot be resolved is `CredentialsUnavailable` - the same two `run_agent_arm` would raise
    inside a paid trial, raised here before one is; the caller prints them as refusals.
    """
    refusal = lorekeeper_store_refusal(env, (SINGLE_AGENT_ARM,))
    if refusal:
        raise LorekeeperStoreUnconfigured(refusal)
    store = lorekeeper_store_env(env)
    identity = (
        dict(store_credentials)
        if store_credentials is not None
        else arm_credentials.store_credentials(env, session=store_session)
    )
    region = provider_region(env)
    model_id = model or env.get("ANTHROPIC_DEFAULT_FABLE_MODEL") or DEFAULT_MODEL_ID
    probe_env = container_env(
        credentials=None, region=region, model_id=model_id, lorekeeper={**store, **identity}
    )
    return run_store_probe(
        store_probe_runner,
        runtime=runtime,
        image=image,
        env=probe_env,
        run_id=run_id,
        identity=identity_source(env),
        sleep=store_probe_sleep,
    )


#: What `run-meta.json`'s `credential_horizon` reads when the check did not run: no agent arm
#: selected (arm X only), or a dry run. Otherwise it is `HorizonVerdict.record()`; a refusal returns
#: before the run-meta is written.
CREDENTIAL_HORIZON_NOT_RUN = "not run"
#: The identities `credential_preflight` records - profiles and roles, never values: the harness's
#: default session (boto3's default profile, whatever chain resolves it) and a role STS assumes per
#: trial for exactly the trial's cap. A named store profile reads `profile '<name>'`.
DEFAULT_SESSION_IDENTITY = "profile default"
ASSUMED_PER_TRIAL_IDENTITY = "assumed per trial"


def credential_demands(
    arms: Sequence[str],
    timeouts: Mapping[str, int],
    env: Mapping[str, str],
    *,
    contained_arm_x: bool,
    explicit_cap: bool = True,
) -> dict[str, int]:
    """What each selected arm will freeze a session for, label -> seconds -
    the `demands` `credential_horizon` takes its horizon from.

    * `AGENT_ARMS_DEMAND` - the largest selected agent-arm cap (`timeouts[arm]`: `--agent-timeout`,
      else `default_timeout_s(arm)`).
    * `ARM_X_DEMAND` - when arm X is selected **and will run contained** (`contained_arm_x`, the
      predicate `run_arm_x` applies: a runtime, no `--no-sandbox`, `AA_CONTAINED_ROLES` on):
      `declared_execution_budget_s(env, cap_s=timeouts["x"])` - exactly the `AA_EXECUTION_TIMEOUT`
      `arm_x_settings` writes into the trial, which its dispatcher freezes every role container
      against (`launch_credentials(remaining_s=timeout_for(spec))`). An uncontained arm X runs on the
      host's refreshing chain and demands nothing.

    Empty when nothing selected freezes a session - the preflight then does not run and run-meta reads
    `not run`.
    """
    demands: dict[str, int] = {}
    selected_agent_arms = [arm for arm in AGENT_ARMS if arm in arms]
    if selected_agent_arms:
        demands[arm_credentials.AGENT_ARMS_DEMAND] = max(
            timeouts[arm] for arm in selected_agent_arms
        )
    if PIPELINE_ARM in arms and contained_arm_x:
        demands[arm_credentials.ARM_X_DEMAND] = declared_execution_budget_s(
            env,
            cap_s=timeouts[PIPELINE_ARM],
            explicit_cap=explicit_cap,
        )
    return demands


def credential_preflight(
    env: Mapping[str, str],
    *,
    arms: Sequence[str],
    horizon_s: int | None = None,
    demands: Mapping[str, int] | None = None,
    contained_arm_x: bool = False,
    session: CredentialSource | None = None,
    store_session: CredentialSource | None = None,
    session_factory: SessionFactory | None = None,
    now: datetime | None = None,
) -> HorizonVerdict:
    """The frozen sessions judged against the agent-arm cap, once per run,
    right after the store probe and before the gate, only when an agent
    arm is selected.

    The horizon is the largest of
    `demands` (`credential_demands`: the agent arms' cap, and a contained arm X's execution budget -
    the `AA_EXECUTION_TIMEOUT` its dispatcher freezes every role container against), so the preflight
    runs whenever any selected arm will freeze a session, arm X alone included; `horizon_s` is still
    accepted and must agree. `contained_arm_x` adds the `store` label for a contained arm X as arm B
    does: its role containers receive `store_credentials` frozen the same way. The verdict names each
    demand and the `binding` one, and a refusal with arm X binding carries the product's remedy.

    Frozen is frozen: `trial_credentials` and `store_credentials` hand a container three values that
    never refresh on its clock, so a trial that outlives its session loses Bedrock mid-run.
    The triples handed to `arm_credentials.credential_horizon` are the sessions the
    trials would freeze, read for their expiry (`expiry_time`) and named by source, never by value:

    * `bedrock` - the default session (`session`, else boto3's; identity `profile default`), unless
      `AA_ARM_ROLE_ARN` is set: the trial then assumes a role for exactly its cap, so the label is
      recorded as `assumed per trial` with no expiry and is never short.
    * `store` - only when arm B is among `arms`, resolved as `store_credentials` resolves it:
      `store_session` as given; else `session_factory(profile_name=<LOREKEEPER_AWS_PROFILE>)`
      (boto3's `Session` when none is injected; identity `profile '<name>'`); else the same default
      session under a second label (identity `profile default`) - a shell naming no profile checks
      one session twice.

    `horizon_s` is the cap itself - the largest selected agent-arm cap, which is what the harness
    promises the arms - and `now` the clock (`None` = UTC now). A session holding no credentials is
    `CredentialsUnavailable`, the leaf's wording, naming the source and no value; the caller prints
    it as a refusal. Every session is injectable, so the tests run on plain fakes, and boto3 is built
    only on the path with nothing injected.
    """
    default: CredentialSource | None = session

    def default_session() -> CredentialSource:
        nonlocal default
        if default is None:
            # The leaf's own builder (boto3 imported there, not here), so the harness constructs a
            # boto3 session in exactly one place.
            default = arm_credentials._default_session()
        return default

    sessions: list[tuple[str, str, datetime | None]] = []
    if env.get(arm_credentials.ARM_ROLE_ARN_ENV):
        sessions.append(("bedrock", ASSUMED_PER_TRIAL_IDENTITY, None))
    else:
        sessions.append(
            ("bedrock", DEFAULT_SESSION_IDENTITY, arm_credentials.expiry_time(default_session()))
        )
    if SINGLE_AGENT_ARM in arms or (PIPELINE_ARM in arms and contained_arm_x):
        profile = env.get(arm_credentials.STORE_PROFILE_ENV) or ""
        identity = f"profile {profile!r}" if profile else DEFAULT_SESSION_IDENTITY
        if store_session is not None:
            store: CredentialSource = store_session
        elif profile:
            factory: SessionFactory = (
                session_factory if session_factory is not None else arm_credentials._default_session
            )
            store = factory(profile_name=profile)
        else:
            store = default_session()
        sessions.append(("store", identity, arm_credentials.expiry_time(store)))
    return arm_credentials.credential_horizon(
        sessions, horizon_s=horizon_s, demands=demands, now=now
    )


# --- the IMDS preflight ---------------------------------------------------------------------------
#
# With no credentials in its environment a container on an EC2 instance can obtain the instance
# role through the instance metadata service - an
# unfrozen identity beside the two frozen ones the harness hands a trial,
# invisible to `arm_isolation.py`, which audits paths and not network. The remedy
# belongs to the instance (IMDSv2 required, hop limit 1 - an operator step);
# this is the instrument that proves it holds on every launch and
# refuses to measure while it does not, the way `canary_preflight` measures bubblewrap and
# `store_preflight` the store.
#
# Two instruments, and **no token is requested anywhere**. The host-side one is a read-only
# `DescribeInstances` (boto3, `imds_client_factory`) for the instance the box reports itself to be -
# the DMI asset tag, the cloud-init region - reading `MetadataOptions`: the authoritative answer,
# needing a profile in the instance's account (`LOREKEEPER_AWS_PROFILE` unless another is named). The
# container-side one reuses the canary's pieces and runs one unauthenticated `GET /latest/meta-data/`
# whose status line alone is read: it can only ever say whether the service is on the container's
# path and whether IMDSv1 answers, never whether a token could be had, which is why the verdict passes
# on `closed` options or a `silent` service and refuses everything else.

#: The operator's override: `allow` lets a refused verdict through, recorded on every arm's row.
IMDS_REACHABLE_ENV = "AA_IMDS_REACHABLE"
IMDS_ALLOW_VALUE = "allow"
#: The profile the host-side read uses first; else `LOREKEEPER_AWS_PROFILE`; else the default session.
IMDS_PROFILE_ENV = "AA_INSTANCE_PROFILE"
#: What `run-meta.json`'s `imds` reads when the preflight did not run: a dry run.
IMDS_NOT_RUN = "not run"
#: The deviation every arm's row carries when the operator allowed a reachable service.
IMDS_ALLOWED_DEVIATION = (
    "the instance metadata service was reachable from the arm's container and the operator allowed "
    f"it (`{IMDS_REACHABLE_ENV}={IMDS_ALLOW_VALUE}`)"
)
#: The link-local address every EC2 instance answers on; the container reaches it through the bridge.
IMDS_ADDRESS: str = harness_config.default("imds_address", "docker")
#: How long the container probe waits for the status line; a silent service is the wanted answer.
IMDS_PROBE_TIMEOUT_S: int = harness_config.default("imds_probe_timeout_s", "docker")
IMDS_PROBE_NAME_PREFIX = "aa-imds-probe-"
_IMDS_NAME_SAFE = re.compile(r"[^A-Za-z0-9_.-]")
#: Where the box says which instance it is (Nitro: the asset tag is the instance id) and which region.
DMI_ASSET_TAG = Path("/sys/devices/virtual/dmi/id/board_asset_tag")
CLOUD_INIT_INSTANCE_DATA = Path("/run/cloud-init/instance-data.json")
_INSTANCE_ID = re.compile(r"^i-[0-9a-f]{8,17}$")
#: The remedy, as the refusal prints it (the operator's `--profile`/`--region` appended when known).
IMDS_REMEDY = (
    "aws ec2 modify-instance-metadata-options --instance-id {instance_id} "
    "--http-tokens required --http-put-response-hop-limit 1"
)
#: The three states of the instance's metadata options, as the host reads them.
OPTIONS_CLOSED = "closed"
OPTIONS_OPEN = "open"
OPTIONS_UNKNOWN = "unknown"
#: The four answers of the container probe.
PROBE_ANSWERS_V1 = "answers-v1"
PROBE_ANSWERS = "answers"
PROBE_SILENT = "silent"
PROBE_UNMEASURED = "unmeasured"
_IMDS_TAG = "IMDS "


@dataclass(frozen=True)
class InstanceMetadataOptions:
    """What `DescribeInstances` said about the instance's metadata service: `state` is `closed`
    (IMDSv2 required and a hop limit of 1 - a bridge container cannot get a token), `open` (any
    other combination, both values kept) or `unknown` (the read could not be made: `error` holds the
    botocore error code or the reason, never a value). `profile` names the identity tried."""

    state: str
    http_tokens: str | None
    hop_limit: int | None
    profile: str
    error: str = ""


def imds_profile(env: Mapping[str, str]) -> str | None:
    """The profile the host-side read uses: `AA_INSTANCE_PROFILE`, else `LOREKEEPER_AWS_PROFILE`
    (taken to be in the instance's account), else `None` - the default session."""
    return env.get(IMDS_PROFILE_ENV) or env.get(arm_credentials.STORE_PROFILE_ENV) or None


def imds_override(env: Mapping[str, str]) -> bool:
    """`AA_IMDS_REACHABLE=allow`, exactly; any other value is not the override."""
    return (env.get(IMDS_REACHABLE_ENV) or "").strip().lower() == IMDS_ALLOW_VALUE


def instance_id_from_dmi(path: Path = DMI_ASSET_TAG) -> str | None:
    """The instance id the firmware reports (`board_asset_tag` on Nitro instances), or `None` when
    the file is absent or does not hold one. A local file read, never a network request."""
    try:
        text = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text if _INSTANCE_ID.match(text) else None


def region_from_cloud_init(
    path: Path = CLOUD_INIT_INSTANCE_DATA, env: Mapping[str, str] | None = None
) -> str | None:
    """The instance's region from cloud-init's record (`v1.region`), else `AWS_REGION` from `env`,
    else `None`. A local file read, never a network request."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        region = data.get("v1", {}).get("region") if isinstance(data, Mapping) else None
        if isinstance(region, str) and region:
            return region
    except OSError, ValueError:
        pass
    if env is not None:
        return env.get("AWS_REGION") or None
    return None


def imds_client_factory(profile_name: str | None, region: str) -> Any:
    """boto3's `ec2` client for the host-side read, from the harness's one session builder
    (`arm_credentials._default_session`, the named profile or the default chain). The seam every
    test injects a fake through; built only on the path with nothing injected."""
    return arm_credentials._default_session(profile_name).client("ec2", region_name=region)


def instance_metadata_options(
    *,
    instance_id: str | None,
    region: str | None,
    profile: str | None,
    client_factory: Callable[[str | None, str], Any] | None = None,
) -> InstanceMetadataOptions:
    """One read-only `DescribeInstances` for `instance_id` in `region` through the profile's client.

    `closed` iff `HttpTokens == "required"` and `HttpPutResponseHopLimit == 1`; `open` otherwise;
    `unknown` when the id or the region is missing or the call fails (`InvalidInstanceID.NotFound` -
    the profile's account is not the instance's; `AccessDenied`; no credentials), the botocore error
    code kept as the reason. Never raises, never prints a value.
    """
    identity = f"profile {profile!r}" if profile else DEFAULT_SESSION_IDENTITY
    if not instance_id:
        return InstanceMetadataOptions(OPTIONS_UNKNOWN, None, None, identity, "no instance id")
    if not region:
        return InstanceMetadataOptions(OPTIONS_UNKNOWN, None, None, identity, "no region")
    factory = client_factory if client_factory is not None else imds_client_factory
    try:
        client = factory(profile, region)
        answer = client.describe_instances(InstanceIds=[instance_id])
        instance = answer["Reservations"][0]["Instances"][0]
        options = instance.get("MetadataOptions") or {}
    except Exception as exc:  # noqa: BLE001 - every failure is `unknown`, never a raise
        response = getattr(exc, "response", None)
        code = ""
        if isinstance(response, Mapping):
            code = str((response.get("Error") or {}).get("Code") or "")
        return InstanceMetadataOptions(
            OPTIONS_UNKNOWN, None, None, identity, code or type(exc).__name__
        )
    tokens = options.get("HttpTokens")
    hop = options.get("HttpPutResponseHopLimit")
    http_tokens = str(tokens) if tokens is not None else None
    hop_limit = int(hop) if isinstance(hop, int) and not isinstance(hop, bool) else None
    state = OPTIONS_CLOSED if http_tokens == "required" and hop_limit == 1 else OPTIONS_OPEN
    return InstanceMetadataOptions(state, http_tokens, hop_limit, identity)


def imds_probe_command() -> str:
    """The `bash -c` script the probe container runs: one unauthenticated `GET /latest/meta-data/`
    over `/dev/tcp`, the status line read and nothing after it, under `timeout`. It prints exactly
    one tagged line: `IMDS <status line>`, `IMDS TIMEOUT` or `IMDS REFUSED`. No `PUT`, no token path,
    no token header, no body: it asks nothing a credential-stealing program would ask for."""
    connect = f"exec 3<>/dev/tcp/{IMDS_ADDRESS}/80"
    request = f'printf "GET /latest/meta-data/ HTTP/1.0\\r\\nHost: {IMDS_ADDRESS}\\r\\n\\r\\n" >&3'
    inner = f'{connect}; {request}; IFS= read -r line <&3; printf "%s" "$line"'
    return (
        f"if ! (exec 3<>/dev/tcp/{IMDS_ADDRESS}/80) 2>/dev/null; then echo '{_IMDS_TAG}REFUSED'; "
        f"exit 0; fi; "
        f"out=$(timeout {IMDS_PROBE_TIMEOUT_S} bash -c '{inner}' 2>/dev/null); rc=$?; "
        f"if [ \"$rc\" -eq 124 ]; then echo '{_IMDS_TAG}TIMEOUT'; "
        f'elif [ "$rc" -ne 0 ]; then echo "{_IMDS_TAG}ERROR $rc"; '
        f'else echo "{_IMDS_TAG}$out"; fi'
    )


def imds_probe_argv(
    *, runtime: str, image: str, run_id: str, network: str | None = None
) -> list[str]:
    """`docker run` for the probe: `container_run_argv`'s hardening, no mount (`PROBE_MOUNTS`), the
    allow-listed environment with **no credential variable** (`container_env(credentials=None, …)`),
    the arms' network mode, named `aa-imds-probe-<run id>` and labelled `aa.run_id=<run id>`."""
    return container_run_argv(
        runtime=runtime,
        image=image,
        name=IMDS_PROBE_NAME_PREFIX + _IMDS_NAME_SAFE.sub("-", run_id),
        run_id=run_id,
        mounts=PROBE_MOUNTS,
        env=container_env(credentials=None, region=CANARY_REGION, model_id=CANARY_MODEL_ID),
        command=["bash", "-c", imds_probe_command()],
        network=network,
    )


def parse_imds_probe(stdout: str, returncode: int, stderr: str) -> tuple[str, str, str]:
    """`(probe, status, error)` from the container's output: `answers-v1` on a `200` (IMDSv1 is on),
    `answers` on any other HTTP status (`401`/`403` - the service replies and refuses), `silent` on
    `TIMEOUT` or `REFUSED`, and `unmeasured` (with the reason) when the container did not run cleanly
    or printed no tagged line - nothing measured is nothing known."""
    if returncode != 0:
        tail = (stderr or "").strip()[-STDERR_TAIL_CHARS:]
        what = f"docker run exited {returncode}"
        return PROBE_UNMEASURED, "", what + (f": {tail}" if tail else "")
    tagged = [
        ln[len(_IMDS_TAG) :].strip() for ln in stdout.splitlines() if ln.startswith(_IMDS_TAG)
    ]
    if not tagged:
        return PROBE_UNMEASURED, "", "the container printed no tagged line"
    answer = tagged[-1]
    if answer == "TIMEOUT":
        return PROBE_SILENT, "timeout", ""
    if answer == "REFUSED":
        return PROBE_SILENT, "connection refused", ""
    if answer.startswith("ERROR"):
        return PROBE_UNMEASURED, "", f"the probe shell failed: {answer}"
    match = re.match(r"HTTP/\d\.\d\s+(\d{3})", answer)
    if not match:
        return PROBE_UNMEASURED, "", f"not an HTTP status line: {answer[:60]}"
    status = match.group(1)
    return (PROBE_ANSWERS_V1 if status == "200" else PROBE_ANSWERS), status, ""


@dataclass(frozen=True)
class ImdsVerdict:
    """Both instruments' readings and the one verdict over them.

    `ok` iff `options == "closed"` or `probe == "silent"`: the instance says a bridge container
    cannot get a token, or the service is not on the container's path at all. Everything else refuses
    - `open` whatever the probe read; `unknown` with a service that answers (a `401` proves only that
    IMDSv1 is off, never the hop limit); `unknown` with an unmeasured probe. `instance_id` and
    `region` are what the host read for the remedy, `None` when unread.
    """

    options: str
    http_tokens: str | None
    hop_limit: int | None
    profile: str
    probe: str
    probe_status: str
    ok: bool
    detail: str
    measured: bool
    error: str
    instance_id: str | None = None
    region: str | None = None

    def _options_text(self) -> str:
        if self.options == OPTIONS_CLOSED:
            return "closed at the instance (IMDSv2 required, hop limit 1)"
        if self.options == OPTIONS_OPEN:
            tokens = self.http_tokens or "unknown"
            hop = self.hop_limit if self.hop_limit is not None else "unknown"
            return f"OPEN at the instance (IMDSv2 {tokens}, hop limit {hop})"
        return f"metadata options unknown ({self.error or 'no reason'} via {self.profile})"

    def _probe_text(self) -> str:
        if self.probe == PROBE_UNMEASURED:
            return f"unmeasured ({self.detail or 'no reason'})"
        return f"{self.probe} ({self.probe_status})"

    def line(self) -> str:
        text = f"imds: {self._options_text()} · container probe: {self._probe_text()}"
        if self.ok:
            if self.options != OPTIONS_CLOSED:
                text += " - the service is not on the container's path"
            return text
        if self.options == OPTIONS_OPEN:
            return text + " - the instance role is exposed to every arm"
        if self.probe == PROBE_UNMEASURED:
            return text + " - nothing measured is nothing known"
        return text + " - the hop limit cannot be confirmed from here"

    def refusal(self) -> str:
        instance = self.instance_id or "<instance-id>"
        remedy = IMDS_REMEDY.format(instance_id=instance)
        profile = self.profile.removeprefix("profile ").strip("'")
        if profile and profile != "default":
            remedy += f" --profile {profile}"
        if self.region:
            remedy += f" --region {self.region}"
        return (
            f"imds: REFUSED before any container was paid for - {self.line()}. An arm measured with "
            f"an administrative instance role within its reach is a different arm. Remedy: "
            f"`{remedy}`, then relaunch; to measure anyway, set "
            f"{IMDS_REACHABLE_ENV}={IMDS_ALLOW_VALUE} (recorded as a deviation on every arm)."
        )

    def record(self, allowed: bool) -> dict[str, Any]:
        """The run-meta payload: nine keys, no value that is not already a name or a number."""
        return {
            "options": self.options,
            "http_tokens": self.http_tokens,
            "hop_limit": self.hop_limit,
            "profile": self.profile,
            "probe": self.probe,
            "probe_status": self.probe_status,
            "ok": self.ok,
            "allowed": allowed,
            "detail": self.detail or self.error,
        }


def imds_preflight(
    runtime: str,
    run_id: str,
    *,
    image: str,
    network: str | None = None,
    runner: Runner | None = None,
    client_factory: Callable[[str | None, str], Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> ImdsVerdict:
    """The IMDS preflight, once per run, right after the canary and before the
    store probe: the instance's metadata options read from the host (`instance_metadata_options`,
    through `client_factory` - the module's `imds_client_factory` unless injected) for the instance
    and region the box reports (`DMI_ASSET_TAG`, `CLOUD_INIT_INSTANCE_DATA`), and one hardened,
    mount-less, credential-less arm container running `imds_probe_command()` through `runner`
    (the module's `imds_runner`, `arm_canary.run_process`, unless injected). Never raises; never
    requests a token; never prints a value."""
    environment = env if env is not None else os.environ
    instance_id = instance_id_from_dmi(DMI_ASSET_TAG)
    region = region_from_cloud_init(CLOUD_INIT_INSTANCE_DATA, environment)
    options = instance_metadata_options(
        instance_id=instance_id,
        region=region,
        profile=imds_profile(environment),
        client_factory=client_factory,
    )
    run = runner if runner is not None else imds_runner
    argv = imds_probe_argv(runtime=runtime, image=image, run_id=run_id, network=network)
    try:
        proc = run(argv)
        probe, status, error = parse_imds_probe(
            proc.stdout or "", proc.returncode, proc.stderr or ""
        )
    except Exception as exc:  # noqa: BLE001 - a probe that could not run is unmeasured
        probe, status, error = PROBE_UNMEASURED, "", f"{type(exc).__name__}: {exc}"[:300]
    ok = options.state == OPTIONS_CLOSED or probe == PROBE_SILENT
    return ImdsVerdict(
        options=options.state,
        http_tokens=options.http_tokens,
        hop_limit=options.hop_limit,
        profile=options.profile,
        probe=probe,
        probe_status=status,
        ok=ok,
        detail=error,
        measured=probe != PROBE_UNMEASURED,
        error=options.error,
        instance_id=instance_id,
        region=region,
    )


#: What `run-meta.json`'s `model_probe` reads when the probe did not run: arm X
#: not selected, or no client factory (every programmatic `main()`; the `__main__` block hands one).
MODEL_PROBE_NOT_RUN = "not run"


def bedrock_client() -> Any:
    """boto3's `bedrock` control-plane client in the run's region, from the harness's one session
    builder - the model-id probe's client. **Handed to `main` by the `__main__`
    block only**, as `price_list_client` is: a programmatic `main()` probes nothing."""
    return arm_credentials._default_session().client(
        "bedrock", region_name=arm_credentials._region(os.environ)
    )


def bedrock_runtime_client() -> Any:
    """boto3's `bedrock-runtime` client in the run's region - the request probe's client;
    handed to `main` by the `__main__` block only, as `bedrock_client` is."""
    return arm_credentials._default_session().client(
        "bedrock-runtime", region_name=arm_credentials._region(os.environ)
    )


def arm_x_role_models(env: Mapping[str, str]) -> dict[str, RoleModel] | None:
    """The arm-X roles' models as the product resolves them: `Settings.from_env(env).models`, else
    `resolve_models(env, {})` when the settings refuse the environment (no `LOREKEEPER_PYTHON`), else
    `None` (a refused model configuration - the trial refuses it on its own terms)."""
    try:
        return dict(Settings.from_env(env).models)
    except ValueError, TypeError, OSError:
        pass
    try:
        return resolve_models(env, {})
    except ValueError:
        return None


def model_probe_line(record: Mapping[str, Any]) -> str:
    """The launch line of a probe that did not refuse: the ids ACTIVE, `not judged` with the error
    (an API that could not be reached) or `not applicable` with the reason
    when the listing was denied to this identity."""
    if record.get("ok") is None:
        if record.get("not_applicable"):
            return (
                f"model probe: not applicable ({record['not_applicable']}); recorded, not refused"
            )
        return f"model probe: not judged ({record.get('error')}); recorded, not refused"
    return (
        f"model probe: {len(record.get('resolved') or {})} role model id(s) ACTIVE in "
        f"{record.get('region')}"
    )


def model_probe_preflight(
    env: Mapping[str, str],
    factory: Callable[[], Any] | None,
    *,
    runtime_factory: Callable[[], Any] | None = None,
    probe_requests: bool = False,
) -> tuple[Mapping[str, Any] | str, str | None]:
    """`(run-meta record, refusal)` for arm X: one probe of the
    resolved role ids through `factory()`'s client; `MODEL_PROBE_NOT_RUN` with no factory or no
    resolvable models. Never raises; an unreachable API is recorded with its error, never refused.
    With `probe_requests` and a `runtime_factory`, and the ids resolved, one
    `Converse` per distinct role request too, recorded as `requests`; a `ValidationException` refuses.
    """
    models = arm_x_role_models(env)
    if factory is None or models is None:
        return MODEL_PROBE_NOT_RUN, None
    region = arm_credentials._region(env)
    result = probe_with_factory(models, region, factory)
    record = result.as_record()
    refused = model_probe_refusal(result)
    if probe_requests and refused is None:
        if runtime_factory is None:
            record["requests"] = MODEL_PROBE_NOT_RUN
        else:
            requests = probe_requests_with_factory(models, region, runtime_factory)
            record["requests"] = requests.as_record()
            refused = requests_refusal(requests)
    return record, refused


def price_list_client() -> Any:
    """boto3's `pricing` client on the Query API's endpoint, built from the harness's one session
    builder (`arm_credentials._default_session`), so the credentials are the shell's default chain -
    the identity that pays for the run. **Handed to `main` by the `__main__` block only**: a
    programmatic `main()` - every test that drives `_run_task` end to end - passes no factory, and
    `install_price_list_rates` then reaches no network."""
    return arm_credentials._default_session().client(
        "pricing", region_name=PRICE_LIST_ENDPOINT_REGION
    )


#: The environment variables that carry a *model id* and nothing else:
#: `AA_MODEL_ID` and the per-role `AA_MODEL_<ROLE>` names `export_role_models` writes, one per role of
#: `ROLE_TIERS`. An allowlist, not a `startswith("AA_MODEL_")` scan: the tuning variables share the
#: prefix - `AA_MODEL_RETRY_ATTEMPTS`, `AA_MODEL_MAX_TOKENS`, `AA_MODEL_READ_TIMEOUT`,
#: `AA_MODEL_TEMPERATURE`, a per-role `AA_MODEL_RETRY_ATTEMPTS_<ROLE>` - and a tuning value is
#: not a model to price.
MODEL_ID_KEYS: frozenset[str] = frozenset(
    {"AA_MODEL_ID"} | {f"AA_MODEL_{role.upper()}" for role in ROLE_TIERS}
)


def _looks_like_model_id(value: str) -> bool:
    """The second rule: a model id carries a `.` or a `-`
    (`us.anthropic.claude-fable-5-1`, `claude-fable-5-1`); a bare number under a role key is not one.
    """
    return "." in value or "-" in value


def configured_model_ids(
    model: str | None, env: Mapping[str, str], *, role_defaults: bool = False
) -> list[str]:
    """The distinct model ids this run prices: `model` (every arm's, after `resolve_model`) and
    whatever `AA_MODEL_<ROLE>` the arm-X roles resolve to in `env` - the same after
    `export_role_models`, different only when the shell set one per role. At least `[model]`.

    Only `MODEL_ID_KEYS` are read and only a value `_looks_like_model_id` accepts is kept: a
    tuning variable such as `AA_MODEL_RETRY_ATTEMPTS=6` never reaches the Price List step.

    With `role_defaults` each arm-X role's id as `config.resolve_models(env, {})`
    resolves it is added too, so a run without `--model` - nothing exported - prices the product's
    `ROLE_MODEL_DEFAULTS`. A configuration `resolve_models` refuses adds nothing here; the run refuses
    it elsewhere.
    """
    ids: list[str] = [model] if model else []
    candidates = [env[key] for key in sorted(env) if key in MODEL_ID_KEYS]
    if role_defaults:
        with contextlib.suppress(ValueError):
            candidates += [m.id for m in resolve_models(env, {}).values()]
    for value in candidates:
        if value and _looks_like_model_id(value) and value not in ids:
            ids.append(value)
    return ids


def install_price_list_rates(
    model_ids: Sequence[str],
    region: str,
    *,
    client_factory: Callable[[], Any] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Install the Bedrock rate cards this run prices with, once, and say where each came from.

    One `bedrock_pricing.load_rate_card` per distinct id in `model_ids` for `region` - the cache when
    fresh, else the Price List API through `client_factory()`, else the stale cache - installed with
    `accounting.install_rate_cards` under its `source`, so `rate_card_for` and `record_bedrock_cost`
    price at it for the rest of the run; a model with no card keeps the static table. **No factory is
    no network**: the cache alone is read and the static table named - the programmatic `main()`'s
    shape, and every test's. One line per model to stderr - `bedrock rates: <servicename> <region> —
    <source>`, never a credential - and the run-meta payload back: `{model_id: as_record()}` for a
    fetched or cached card, `{model_id: {"source": "static table (…)"}}` otherwise. A factory that
    raises is a warning naming the exception class and the static table; nothing here fails a run.
    """
    client: Any = None
    if client_factory is not None:
        try:
            client = client_factory()
        except Exception as exc:  # noqa: BLE001 - the class only; a message may carry a value
            print(
                f"> warning: price list client not built ({type(exc).__name__}); "
                f"the static table prices this run",
                file=sys.stderr,
            )
            client = None
    payload: dict[str, dict[str, Any]] = {}
    for model_id in dict.fromkeys(m for m in model_ids if m):
        canonical, _ = canonical_model_name(model_id)
        card = load_rate_card(
            model_id, region, client=client, cache_dir=cache_dir, offline=client is None
        )
        if card is not None:
            install_rate_cards({model_id: card.to_rate_card()}, source=card.source)
            payload[model_id] = card.as_record()
            servicename = card.servicename
        else:
            payload[model_id] = {"source": rate_source_for(model_id)}
            servicename = SERVICE_NAMES.get(canonical, canonical)
        print(
            f"bedrock rates: {servicename} {region} — {payload[model_id]['source']}",
            file=sys.stderr,
        )
    return payload


def _run_task(args: argparse.Namespace, task: Task, report_path: Path) -> int:
    """One task from preflight to verdict.

    Everything pre-spend keeps its order (`_deviations_for` -> the single `_write_run_meta` ->
    `run_arms`). `main` calls it once
    per selected task; with several tasks an explicit `--run-id`/`--artifacts-dir` is made this
    task's by `per_task`, so the run directories cannot collide.
    """
    many = len(args.tasks) > 1
    # The backend - `--backend`, whose
    # default is the environment's word, so a value the parser never saw is checked here; the runs root
    # (`--runs-dir`, `/mnt/aa/runs` in the orchestrator session); the orchestrator invocation this run
    # belongs to, when the orchestrator's `abx` action set one on the namespace.
    backend = str(getattr(args, "backend", None) or BACKEND_DOCKER)
    if backend not in AGENT_BACKENDS:
        print(
            f"{AGENT_BACKEND_ENV}={backend!r} is not one of {', '.join(AGENT_BACKENDS)}",
            file=sys.stderr,
        )
        return EXIT_PREFLIGHT
    agentcore = backend == BACKEND_AGENTCORE
    runs_dir = Path(getattr(args, "runs_dir", None) or configured_runs_dir(backend))
    invocation_id = str(getattr(args, "invocation_id", None) or "")
    started_at = time.time()
    try:
        corpus = get_corpus(args.corpus)
    except (KeyError, ValueError) as exc:
        # An unknown name lists the built-ins, the registered names and the
        # command that registers one; a registration that does not validate names its key.
        print(f"--corpus: {exc.args[0] if exc.args else exc}", file=sys.stderr)
        return EXIT_PREFLIGHT
    # A corpus registered from the store carries its document; a built-in has none and
    # takes none of the registered branches below.
    registration = registered_document(corpus)
    # A task written against another corpus is refused here, before the corpus-root check, the
    # preflight, the dry run and any spend.
    refusal = foreign_corpus_refusal([task], corpus.name)
    if refusal:
        print(refusal, file=sys.stderr)
        return EXIT_PREFLIGHT
    # The layout, resolved here so `--layout mono` against a polyrepo corpus -
    # there is no monorepo to serve - is refused before the corpus is fetched and before every probe.
    # `--start-repo` names the start repository at launch - decided before the
    # corpus is fetched (the mono refusal and a conflicting registered start need no corpus).
    start_repo_override = getattr(args, "start_repo", None) or None
    task, typed_layout, start_refusal = resolve_start_repo(task, start_repo_override, args.layout)
    if start_refusal:
        print(start_refusal, file=sys.stderr)
        return EXIT_PREFLIGHT
    # An ad hoc run (`local_arm_run.py`, the orchestrator's `arm` action)
    # carries its request; a polyrepo corpus without a start repository is refused here, before
    # the corpus is fetched, and a start repository asked for selects the many-repository layout.
    adhoc: adhoc_arm.Adhoc | None = getattr(args, "adhoc", None)
    if adhoc is not None:
        start_refusal = adhoc_arm.start_repo_requirement_refusal(adhoc, corpus)
        if start_refusal:
            print(start_refusal, file=sys.stderr)
            return EXIT_PREFLIGHT
        typed_layout = typed_layout or adhoc_arm.layout_for(adhoc, corpus)
    layout = typed_layout or ("multirepo" if task.start_repo else default_layout(corpus))
    layout_refusal = (
        registered_layout_refusal(layout, corpus)
        or polyrepo_layout_refusal(layout, corpus)
        or ungateable_refusal(corpus, gate_enabled=not args.skip_maven)
    )
    if layout_refusal:
        print(layout_refusal, file=sys.stderr)
        return EXIT_PREFLIGHT
    root = corpus_root(corpus)
    if not corpus_present(corpus, root):
        if corpus.kind == "polyrepo":
            # A polyrepo corpus that is absent or stale is the harness's own to
            # fetch - shallow clones at recorded SHAs -
            # here, before every probe and any spend; a failed clone is a named exit 2.
            # The mono corpus keeps its refusal below: the train-ticket checkout is the operator's
            # pinned artefact shared with Lorekeeper.
            print(
                f"corpus {corpus.name}: fetching {len(corpus.members)} repositories into {root}",
                file=sys.stderr,
            )
            try:
                ensure_corpus(corpus)
            except RuntimeError as exc:
                print(exc, file=sys.stderr)
                return EXIT_PREFLIGHT
        else:
            print(
                f"corpus not found at {root}. Set {CORPUS_DIR_ENV} and fetch it.", file=sys.stderr
            )
            return EXIT_PREFLIGHT

    if start_repo_override:
        refusal = start_repo_refusal(start_repo_override, start_repo_candidates(corpus, root))
        if refusal:
            print(refusal, file=sys.stderr)
            return EXIT_PREFLIGHT
    if adhoc is not None:
        # The typed repository checked against the corpus's, or `auto` asked of the store -
        # once, before every probe and any spend; no answer is a refusal, never a default.
        task, start_refusal = adhoc_arm.resolve_start(
            task, adhoc, start_repo_candidates(corpus, root) if adhoc.start_repo else ()
        )
        if start_refusal:
            print(start_refusal, file=sys.stderr)
            return EXIT_PREFLIGHT
    if layout == "multirepo" and not task.start_repo:
        print(f"task {task.id} declares no start_repo; it cannot run multirepo", file=sys.stderr)
        return EXIT_PREFLIGHT
    # A registered estate may mix toolchains. Arm X's settings, the sandbox image and the
    # arms' rule text run under one - the start repository's, else the corpus's - and every reader
    # below takes it from `corpus.toolchain`; the gate judges each repository by its own.
    toolchain_source: str | None = None
    if registration is not None:
        chosen_toolchain, toolchain_source = run_toolchain(corpus, task.start_repo)
        if corpus.kind == "polyrepo":
            print(mixed_estate_line(corpus, chosen_toolchain), file=sys.stderr)
            # Said before anything is spent: what the gate will not be able to build.
            not_carried = parent_poms.unresolved_line(parent_poms.read_index(corpus_root(corpus)))
            if not_carried and not args.skip_maven:
                print(not_carried, file=sys.stderr)
        corpus = dataclasses.replace(corpus, toolchain=chosen_toolchain)
    if layout == "mono" and task.start_repo:
        print(
            f"> warning: {task.id} declares start_repo={task.start_repo!r} and is built for "
            "multirepo. In mono one search reaches the whole estate, so any discovery result "
            "from this run is confounded.",
            file=sys.stderr,
        )

    blocker = missing_scorer(task.invariant)
    if blocker and not args.dry_run:
        print(f"cannot run {task.id}: {blocker}", file=sys.stderr)
        return EXIT_PREFLIGHT

    model, refusal = resolve_model(args.model, allow_cli_alias=args.dry_run)
    if refusal:
        print(refusal, file=sys.stderr)
        return EXIT_PREFLIGHT
    # The region is a must-have of the operator's file (or `AWS_REGION`); a
    # launch without one is refused here, before any probe, container or model call.
    region_refusal = provider_region_refusal(os.environ)
    if region_refusal:
        print(region_refusal, file=sys.stderr)
        return EXIT_PREFLIGHT
    export_role_models(model, explicit=args.model is not None)

    # `--trials` and the arm-X ceiling. Read through
    # `getattr` like `backend` and `runs_dir` above: a namespace built without the parser carries none
    # of them, and that is one execution per arm with no ceiling. A ceiling of zero or less, or a
    # per-trial figure at or above the ceiling, is operator error refused here before anything is
    # spent (`cost_ceiling_refusal`); a per-trial figure with no ceiling is inert and said so.
    trials_per_arm = int(getattr(args, "trials", 1) or 1)
    arm_x_budget_usd: float | None = getattr(args, "arm_x_budget_usd", None)
    arm_x_trial_budget_usd: float | None = getattr(args, "arm_x_trial_budget_usd", None)
    ceiling_refusal = cost_ceiling_refusal(arm_x_budget_usd, arm_x_trial_budget_usd)
    if ceiling_refusal:
        print(ceiling_refusal, file=sys.stderr)
        return EXIT_PREFLIGHT
    trial_alone = trial_budget_inert_warning(arm_x_budget_usd, arm_x_trial_budget_usd)
    if trial_alone:
        print(trial_alone, file=sys.stderr)
    ceiling = CostCeiling(ceiling_usd=arm_x_budget_usd, trial_usd=arm_x_trial_budget_usd)

    # The pre-spend Lorekeeper check.
    # One look - advertisement and a real `list_repositories` - said first, recorded in run-meta
    # below, refused for a grounded selection, and for an arm-A-only selection merely said again
    # at the end of the run. A dry run rehearses the refusal and keeps its own exit code.
    # The check runs before the run directory exists; its instants are kept and appended to the
    # activity log right after `run_dir.mkdir` below.
    # A wrong server declaration is named first, before any server is started.
    config_refusal = mcp_config_refusal()
    if config_refusal and args.dry_run:
        print(f"> WOULD-REFUSE: {config_refusal}", file=sys.stderr)
    elif config_refusal:
        print(config_refusal, file=sys.stderr)
        return EXIT_PREFLIGHT
    health_started = activity_log.now_iso()
    health = lorekeeper_health_check(args.arm)
    health_ended = activity_log.now_iso()
    print(health.line(), file=sys.stderr)
    # The store against the pins of a registered corpus - a warning, never a refusal.
    registration_drift: list[str] = []
    if registration is not None:
        registration_drift = drifted_members(registration, health.space_pins)
        if drift_warning := drift_line(registration, health.space_pins):
            print(drift_warning, file=sys.stderr)
    mcp_refusal = mcp_preflight_refusal(args.arm, health=health)
    if mcp_refusal and args.dry_run:
        print(f"> WOULD-REFUSE: {mcp_refusal}", file=sys.stderr)
    elif mcp_refusal:
        print(mcp_refusal, file=sys.stderr)
        return EXIT_PREFLIGHT
    # A hosted Lorekeeper must serve the store the environment names; compared only when the
    # hosted server answered, and said either way.
    if health.ok:
        served_refusal, served_verdict = hosted_store_check(
            args.arm, list(health.space_pins), backend=backend
        )
        if served_refusal and not args.dry_run:
            print(served_refusal, file=sys.stderr)
            return EXIT_PREFLIGHT
        if served_refusal:
            print(f"> WOULD-REFUSE: {served_refusal}", file=sys.stderr)
        elif not served_verdict.startswith("not applicable"):
            print(f"lorekeeper store: {served_verdict}", file=sys.stderr)
    # The other MCP servers: every non-lorekeeper server in `.mcp.json`, granted to
    # every arm, arm A included. A dead one is a pre-spend refusal; a dry run rehearses it.
    others = other_mcp_servers()
    excluded_servers = excluded_lorekeeper_like()
    print(other_servers_line(others, excluded_servers), file=sys.stderr)
    other_refusal = other_mcp_refusal(others, env=os.environ, arms=args.arm)
    if other_refusal and args.dry_run:
        print(f"> WOULD-REFUSE: {other_refusal}", file=sys.stderr)
    elif other_refusal:
        print(other_refusal, file=sys.stderr)
        return EXIT_PREFLIGHT

    # **Delegated, not reimplemented**: `abx_harness.sandbox_preflight_refusal` is the one
    # implementation of the sandbox check, shared with `abx_harness.main`. It accepts both
    # shapes - attach to a container someone else started, and `AA_SANDBOX_IMAGE`, where the
    # product creates its own container
    # and bind-mounts the run workspace into it, which is the only shape where
    # `IntegrationReport.build_ok` and `.compiled` are about the code the trial produced.
    # It also reads the
    # variable names from `autonomous_agent.config` and the file-configured
    # `sandbox_container`/`sandbox_image`.
    #
    # `--dry-run` skips it, unlike `abx_harness`: nothing is invoked, so there is no build stage to
    # give a container to, and refusing would make `--dry-run` unable to validate the rest of the
    # path on a machine with no sandbox configured at all.
    # `PIPELINE_ARM in args.arm`, not `"x" in args.arm`: `args.arm` is a tuple of arm ids, and
    # the same idiom over a *string* would be a substring test - and
    # `abx_harness.main` gates the identical check on exact tuple membership, so spelling it with the shared
    # constant is what keeps the two entry points from drifting into two different questions.
    wants_x = PIPELINE_ARM in args.arm
    # Under agentcore arm X has no sandbox of the harness's: the roles run as sessions.
    if wants_x and not args.dry_run and not agentcore:
        refusal = sandbox_preflight_refusal(os.environ, no_sandbox=args.no_sandbox)
        if refusal:
            print(refusal, file=sys.stderr)
            return EXIT_PREFLIGHT
        # A bare launch is not refused: `arm_x_settings` gives arm X the
        # gate's image. Said once, here, so the operator knows which JDK arm X builds under.
        # The default is the corpus's toolchain's gate image - the Node gate's for a
        # Node corpus - so the line names the image the trials will build in.
        if note := sandbox_default_note(
            os.environ, no_sandbox=args.no_sandbox, toolchain=corpus.toolchain
        ):
            print(note, file=sys.stderr)
    # What arm X's sandbox resolves to, for the record: `None` when arm X is not selected or waived
    # its container, so the report never claims an image for an arm X that built in none.
    sandbox_image = (
        arm_x_sandbox_image(os.environ, toolchain=corpus.toolchain)
        if wants_x and not args.no_sandbox and not agentcore
        else None
    )

    stamp = datetime.fromtimestamp(started_at, tz=UTC).strftime("%d%m%YT%H%M")
    run_id = (
        per_task(args.run_id, task, many=many)
        if args.run_id
        else f"{RUN_ID_PREFIX}{task.id}-{stamp}"
    )
    run_dir = runs_dir / run_id
    # The free space of the runs root against a stated margin
    # (`AA_MIN_FREE_DISK_GB`), before the run directory, the canary, the baseline and any spend. A
    # run writes one tree and one build cache per arm plus the gate's copies under this root; a
    # disk that fills during a gate leaves its rows unmeasured. A dry run rehearses the refusal.
    # Not under agentcore: the trees and the gate are the sessions', not this box's.
    free_disk_note: Mapping[str, Any] | None = None
    if not agentcore:
        try:
            free_disk = disk_space.measure(runs_dir, os.environ)
        except ValueError as exc:
            print(f"free disk: REFUSED - {exc}", file=sys.stderr)
            return EXIT_PREFLIGHT
        free_disk_note = free_disk.record()
        if free_disk.ok:
            print(free_disk.line(), file=sys.stderr)
        elif args.dry_run:
            print(f"> WOULD-REFUSE: {free_disk.refusal()}", file=sys.stderr)
        else:
            print(free_disk.refusal(), file=sys.stderr)
            return EXIT_PREFLIGHT
    run_dir.mkdir(parents=True, exist_ok=True)
    # The fewer-than-five warning: only for `2 <= --trials
    # < 5` - an n=1 run is one execution by definition and its report already says so.
    # `args.arm != (PIPELINE_ARM,)` rather than a string test: the
    # warning is about the spread of an *agent* arm, and an arm-X-only run is the one case it does
    # not apply to; a dry run runs nothing to spread.
    if 2 <= trials_per_arm < 5 and tuple(args.arm) != (PIPELINE_ARM,) and not args.dry_run:
        print(
            f"> warning: {trials_per_arm} trial(s) per arm. Agent runs vary enough that fewer than "
            "5 does not support a comparison.",
            file=sys.stderr,
        )
    if not args.dry_run:
        _activity(run_dir, "preflight.lorekeeper", "start", ts=health_started)
        _activity(
            run_dir,
            "preflight.lorekeeper",
            "end",
            ts=health_ended,
            verdict=_verdict_head(health.line()),
        )
    artifacts_dir = (
        args.artifacts_dir.with_name(per_task(args.artifacts_dir.name, task, many=many))
        if args.artifacts_dir
        else run_dir / "artifacts"
    )

    # The isolation canary. One runtime probe serves the canary and the
    # gate. Whenever an arm is selected - `parse_arms` never yields none - and the run is not a dry
    # run, the arm image is started once with the real mount shape and asked whether it can read
    # the host: the checkout, the runs root, `~/.claude`, `~/.m2`, a fresh marker. A readable path
    # refuses the run here, before the baseline is built and before `run-meta.json` is written -
    # the same pre-spend position as every other refusal above. `--dry-run` skips it as it skips
    # the sandbox check: nothing is invoked, so there is no container to measure. `--no-sandbox`
    # does not: it waives arm X's run container, not the agent arms' own.
    # Under agentcore nothing here runs a container: no runtime is looked for.
    runtime = None if agentcore else find_container_runtime(args.container_runtime)
    # Over every known arm rather than the two requested, for the same reason the `trials` mapping
    # below is: `timeouts[arm]` is indexed inside the trial loop, so an arm absent from here is a
    # `KeyError` reported as a harness error *after* the earlier arms have been paid for. Built here,
    # before the pre-spend checks: the credential horizon reads the same
    # mapping the trials run under, so the two cannot name different caps.
    # The agent arms' default depends on the
    # backend (`DEFAULT_AGENT_TIMEOUT_AGENTCORE_S` under agentcore); `--agent-timeout` wins over both,
    # and run-meta says which applied (`agent_timeout_default_s`, `agent_timeout_source`).
    timeout_backend = BACKEND_AGENTCORE if agentcore else None
    timeouts = {
        arm: (
            args.agent_timeout
            if args.agent_timeout is not None
            else default_timeout_s(arm, backend=timeout_backend)
        )
        for arm in KNOWN_ARMS
    }
    agent_timeout_default = default_timeout_s(NO_LOREKEEPER_ARM, backend=timeout_backend)
    timeout_source = agent_timeout_source(args.agent_timeout, timeout_backend)
    inner_sandbox, inner_sandbox_note = True, "unmeasured"
    inner_sandbox_decision_note = inner_sandbox_decision(inner_sandbox_note)
    store_probe_note = STORE_PROBE_NOT_RUN
    store_probe_attempts: int | None = None
    credential_horizon_note: Mapping[str, Any] | str = CREDENTIAL_HORIZON_NOT_RUN
    imds_note: Mapping[str, Any] | str = IMDS_NOT_RUN
    imds_allowed = False
    agentcore_note: Mapping[str, Any] | None = None
    launcher: Any = None
    # A context bound the CLI would refuse is refused here, before any trial -
    # and before the backend's preflight, which asks the arm CLI for the bound's flag.
    bound_refusal = apply_context_bound_flag(getattr(args, "agent_context_bound", None), os.environ)
    if bound_refusal:
        print(f"context bound: REFUSED - {bound_refusal}", file=sys.stderr)
        return EXIT_PREFLIGHT
    # The flag check as the record keeps it; overwritten by the backend's preflight.
    _, _, arm_cli_flags_note = arm_cli_flags_check(
        args.arm, os.environ, None, where="", source=ARM_CLI_SOURCE_NOT_RUN
    )
    # The arm CLI check as the record keeps it; overwritten by the backend's preflight.
    arm_cli_note: Mapping[str, Any] = arm_cli_record(args.arm, None, source=ARM_CLI_SOURCE_NOT_RUN)
    if not args.dry_run and agentcore:
        # One preflight in place of the canary, the bubblewrap measurement,
        # the IMDS probe, the store probe's container and the credential horizon - every runtime
        # endpoint READY (and at the expected digest when one is known), EFS writable at the runs root's
        # parent, the config mount read-only, the memory ACTIVE, the in-image store probe under the
        # execution role, the budget under the session lifetime minus the margin. A refusal returns
        # here, before the gate and before `run-meta.json`, like every refusal above; a pass is written
        # under the keys the replaced checks write, plus `backend` and `agentcore` (the eight checks -
        # among them `maven_snapshot`: `m2/current` under the runs root's parent at its
        # `digest.txt`, and at `--expected-m2-digest` when the operator's client sent one; and
        # `models`: each role runtime's execution role simulated on its model).
        _activity(run_dir, "preflight.agentcore", "start")
        verdict = _agentcore_preflight(
            env=os.environ,
            budget_s=max(timeouts[arm] for arm in args.arm),
            root=runs_dir.parent,
            invocation_id=invocation_id or run_id,
            expected_m2_digest=getattr(args, "expected_m2_digest", None),
        )
        print(verdict.line(), file=sys.stderr)
        _activity(run_dir, "preflight.agentcore", "end", verdict=_verdict_head(verdict.line()))
        if not verdict.ok:
            return EXIT_PREFLIGHT
        lifetime = _agentcore_lifetime_s(os.environ)
        # The CLI arms run without Claude's inner sandbox block (bubblewrap is not asked for in a
        # microVM), the `inner_sandbox=False` shape.
        inner_sandbox, inner_sandbox_note = False, AGENTCORE_INNER_SANDBOX_NOTE
        inner_sandbox_decision_note = INNER_SANDBOX_NOT_APPLICABLE
        imds_note = dict(AGENTCORE_IMDS_NOTE)
        store_probe_note = verdict.store_probe_note()
        store_probe_attempts = verdict.store_probe_attempts()
        binding = max(args.arm, key=lambda arm: timeouts[arm])
        credential_horizon_note = {
            "ok": True,
            "horizon_s": lifetime,
            "demands": {arm: timeouts[arm] for arm in args.arm},
            "binding": binding,
            "backend": BACKEND_AGENTCORE,
        }
        agentcore_note = verdict.record()
        if set(args.arm) - {PIPELINE_ARM}:
            try:
                launcher = _arm_launcher(os.environ, run_dir)
            except ValueError as exc:
                print(f"arm runtime: REFUSED - {exc}", file=sys.stderr)
                return EXIT_PREFLIGHT
            # The arm runtime's own `claude --version`, asked of one throwaway
            # session before any arm is launched; a CLI below the default model's minimum refuses
            # here. A launcher without the probe, or a runtime that does not answer it, is not judged.
            # The version the deploy recorded is read first - no session.
            arm_cli_version, arm_cli_source = agentcore_arm_cli_version(
                os.environ, launcher, invocation_id or run_id
            )
            cli_text, cli_refused = arm_cli_check(
                args.arm, arm_cli_version, where="the arm runtime"
            )
            arm_cli_note = arm_cli_record(args.arm, arm_cli_version, source=arm_cli_source)
            print(cli_text, file=sys.stderr)
            if cli_refused:
                print(cli_refused, file=sys.stderr)
                return EXIT_PREFLIGHT
            # The same runtime's `claude --help`, asked for each flag the launch
            # will pass that an older CLI lacks (the context bound's) - none when the bound is off.
            # The flags the image build recorded are read first - no session;
            # a deploy record without them is asked of the runtime itself (one more throwaway
            # session), and a runtime that does not answer is not judged until the stated day.
            arm_cli_flags_known, arm_cli_flags_source = agentcore_arm_cli_flags_known(
                os.environ, launcher, invocation_id or run_id
            )
            flags_text, flags_refused, arm_cli_flags_note = arm_cli_flags_check(
                args.arm,
                os.environ,
                arm_cli_flags_known,
                where="the arm runtime",
                source=arm_cli_flags_source,
            )
            if flags_text:
                print(flags_text, file=sys.stderr)
            if flags_refused:
                print(flags_refused, file=sys.stderr)
                return EXIT_PREFLIGHT
    elif not args.dry_run:
        if not runtime:
            print(NO_RUNTIME_REFUSAL, file=sys.stderr)
            return EXIT_PREFLIGHT
        image = arm_image(os.environ)
        # The canary's container also reads `claude --help` for the flags the
        # launch will pass that an older CLI lacks - none when no agent arm runs or the bound is off.
        asked_flags = launch_cli_flags(os.environ) if set(args.arm) - {PIPELINE_ARM} else ()
        canary = canary_preflight(runtime, run_dir, run_id, image=image, flags=asked_flags)
        print(canary.line(), file=sys.stderr)
        if not canary.ok:
            print(canary.refusal(), file=sys.stderr)
            return EXIT_PREFLIGHT
        # The arm image's `claude --version`, read by the canary's container,
        # against the oldest CLI that accepts the default model - only when an agent arm will run.
        cli_text, cli_refused = arm_cli_check(
            args.arm, canary.cli_version, where=f"the arm image `{image}`"
        )
        arm_cli_note = arm_cli_record(
            args.arm, canary.cli_version, source=f"the arm image `{image}` (canary container)"
        )
        if cli_text:
            print(cli_text, file=sys.stderr)
        if cli_refused:
            print(cli_refused, file=sys.stderr)
            return EXIT_PREFLIGHT
        flags_text, flags_refused, arm_cli_flags_note = arm_cli_flags_check(
            args.arm,
            os.environ,
            getattr(canary, "cli_flags", None),
            where=f"the arm image `{image}`",
            source=f"`claude --help` in the arm image `{image}` (canary container)",
        )
        if flags_text:
            print(flags_text, file=sys.stderr)
        if flags_refused:
            print(flags_refused, file=sys.stderr)
            return EXIT_PREFLIGHT
        inner_sandbox, inner_sandbox_note = inner_sandbox_measurement(canary.bwrap)
        if inner_sandbox and inner_sandbox_setting() == INNER_SANDBOX_OFF:
            # The operator turned the block off for local runs; the canary's reading stays
            # on its own line above.
            inner_sandbox, inner_sandbox_note = False, INNER_SANDBOX_OFF_NOTE
        # Bubblewrap declined: the measured reading, and the decision that
        # goes with it, on the launch line right after the canary's own.
        inner_sandbox_decision_note = inner_sandbox_decision(inner_sandbox_note)
        print(inner_sandbox_line(inner_sandbox_note), file=sys.stderr)
        # The IMDS preflight. A container can obtain
        # the instance role through the instance metadata service - an
        # identity beside the two frozen ones, invisible to the path audit. The remedy
        # is the instance's metadata options (IMDSv2 required, hop limit 1 - the operator's step);
        # this proves it holds on every launch: the options read from the host (`DescribeInstances`)
        # and one unauthenticated `GET` status line from a throwaway arm container - never a token
        # request. The launch proceeds on closed options or a silent service; anything else prints
        # the refusal (instance id, profile tried, remedy, override) and returns here, before the
        # store probe and before `run-meta.json`, unless `AA_IMDS_REACHABLE=allow` - then the line
        # says so and every arm's row carries the deviation. `--no-sandbox` does not skip it: that
        # flag waives arm X's run container, not the agent arms' own.
        _activity(run_dir, "preflight.imds", "start")
        imds = imds_preflight(runtime, run_id, image=image, env=os.environ)
        imds_allowed = imds_override(os.environ)
        if imds.ok:
            print(imds.line(), file=sys.stderr)
            _activity(run_dir, "preflight.imds", "end", verdict=_verdict_head(imds.line()))
        elif imds_allowed:
            imds_line = f"{imds.line()} - allowed by {IMDS_REACHABLE_ENV}={IMDS_ALLOW_VALUE}"
            print(imds_line, file=sys.stderr)
            _activity(run_dir, "preflight.imds", "end", verdict=_verdict_head(imds_line))
        else:
            print(imds.refusal(), file=sys.stderr)
            _activity(run_dir, "preflight.imds", "end", verdict=_verdict_head(imds.refusal()))
            return EXIT_PREFLIGHT
        imds_note = imds.record(allowed=imds_allowed)
        # The store probe. Only a
        # grounded selection has an in-image Lorekeeper server to start, so only then is the arm
        # image started once more with exactly the grounded trial's environment and asked whether
        # that server answers `initialize` as the store identity. A server that dies at startup
        # would otherwise cost a paid arm-B trial; this costs seconds and no Bedrock
        # call. A refusal names the server, the bucket and the identity source and returns here -
        # before the baseline and before `run-meta.json`, like every refusal above. A shell naming
        # no store or an identity that cannot be resolved is the same refusal, printed, never a
        # traceback. A dry run skips it as it skips the canary: nothing is started.
        if SINGLE_AGENT_ARM in args.arm:
            bucket = os.environ.get("LOREKEEPER_S3_KB_BUCKET") or ""
            _activity(run_dir, "preflight.store_probe", "start")
            try:
                store_verdict = store_preflight(
                    runtime, run_id, image=image, env=os.environ, model=model
                )
            except (LorekeeperStoreUnconfigured, CredentialsUnavailable) as exc:
                store_refusal = (
                    f"store probe: REFUSED before any container started - the grounded trial's "
                    f"environment could not be built as {identity_source(os.environ)}: {exc}"
                )
                print(store_refusal, file=sys.stderr)
                _activity(
                    run_dir, "preflight.store_probe", "end", verdict=_verdict_head(store_refusal)
                )
                return EXIT_PREFLIGHT
            print(store_verdict.line(bucket=bucket), file=sys.stderr)
            # The line says ok or REFUSED either way, so one `end` serves both outcomes.
            _activity(
                run_dir,
                "preflight.store_probe",
                "end",
                verdict=_verdict_head(store_verdict.line(bucket=bucket)),
            )
            if not store_verdict.ok:
                print(store_verdict.refusal(bucket=bucket), file=sys.stderr)
                return EXIT_PREFLIGHT
            # The in-image tool list, reported at preflight - what every
            # grounded trial's server will serve, `space_blast_radius` among them or the probe refused.
            print(
                f"store probe: in-image Lorekeeper tools ({len(store_verdict.tools)}): "
                + ", ".join(store_verdict.tools),
                file=sys.stderr,
            )
            store_probe_note = "ok"
            store_probe_attempts = store_verdict.attempts
        # The credential horizon. The
        # sessions the trials will freeze are read for their expiry and judged against the largest
        # of the selected arms' *demands* (`credential_demands`): the agent arms' cap -
        # `--agent-timeout`
        # when given, else `default_timeout_s(arm)`, the same rule the timeouts mapping uses -
        # and, when
        # arm X will run contained (the predicate `run_arm_x` applies: a runtime, no `--no-sandbox`,
        # `AA_CONTAINED_ROLES` on), the execution budget its dispatcher freezes every role container
        # against - so the check runs whenever any selected arm freezes a session, arm X alone
        # included. An uncontained arm X (`--no-sandbox`,
        # `AA_CONTAINED_ROLES=false`) runs on the host's refreshing chain and demands nothing.
        # The check costs no container and no call. A short session prints
        # `refusal()` - the expiry, the cap, the remedy - and returns here, before the baseline and
        # before `run-meta.json`, like every refusal above; a session with no credentials is the
        # same refusal, printed, never a traceback. Ok prints `line()` and is recorded in run-meta.
        contained_x = (
            wants_x
            and not args.no_sandbox
            and runtime is not None
            and contained_roles_requested(os.environ)
        )
        demands = credential_demands(
            args.arm,
            timeouts,
            os.environ,
            contained_arm_x=contained_x,
            **explicit_cap_keyword(args.agent_timeout),
        )
        if demands:
            _activity(run_dir, "preflight.credentials", "start")
            try:
                horizon = credential_preflight(
                    os.environ,
                    arms=args.arm,
                    horizon_s=max(demands.values()),
                    demands=demands,
                    contained_arm_x=contained_x,
                )
            except CredentialsUnavailable as exc:
                horizon_refusal = (
                    f"frozen credentials: REFUSED before any container started - {exc}"
                )
                print(horizon_refusal, file=sys.stderr)
                _activity(
                    run_dir, "preflight.credentials", "end", verdict=_verdict_head(horizon_refusal)
                )
                return EXIT_PREFLIGHT
            if not horizon.ok:
                print(horizon.refusal(), file=sys.stderr)
                _activity(
                    run_dir,
                    "preflight.credentials",
                    "end",
                    verdict=_verdict_head(horizon.refusal()),
                )
                return EXIT_PREFLIGHT
            print(horizon.line(), file=sys.stderr)
            _activity(
                run_dir, "preflight.credentials", "end", verdict=_verdict_head(horizon.line())
            )
            credential_horizon_note = horizon.record()

    # Arm X's resolved role ids against the region's ACTIVE inference
    # profiles, once, before any spend; a dry run rehearses the refusal. The factory rides on `args`
    # from `main` like the Price List one, so a programmatic drive reaches no network.
    model_probe_note: Mapping[str, Any] | str = MODEL_PROBE_NOT_RUN
    if wants_x:
        model_probe_note, probe_refusal = model_probe_preflight(
            os.environ,
            getattr(args, "bedrock_client", None),
            runtime_factory=getattr(args, "bedrock_runtime_client", None),
            probe_requests=bool(getattr(args, "probe_requests", False)),
        )
        if probe_refusal and args.dry_run:
            print(f"> WOULD-REFUSE: {probe_refusal}", file=sys.stderr)
        elif probe_refusal:
            print(probe_refusal, file=sys.stderr)
            return EXIT_PREFLIGHT
        elif isinstance(model_probe_note, Mapping):
            print(model_probe_line(model_probe_note), file=sys.stderr)

    # The Bedrock rate cards: after the credential horizon, before the gate,
    # dry run included - the Price List API is public data, not a model call - and never a refusal:
    # a model the API does not price keeps the static table, and the line says which. The client
    # factory rides on `args` from `main`, which the `__main__` block alone hands one, so a test that
    # drives this function end to end reaches no network. Recorded in run-meta as `pricing`.
    pricing: dict[str, dict[str, Any]] = {}
    try:
        pricing = install_price_list_rates(
            configured_model_ids(model, os.environ, role_defaults=True),
            arm_credentials._region(os.environ),
            client_factory=getattr(args, "price_list_client", None),
        )
    except Exception as exc:  # noqa: BLE001 - accounting never costs the run
        print(
            f"> warning: bedrock rates not installed ({type(exc).__name__}); "
            f"the static table prices this run",
            file=sys.stderr,
        )

    gate = Gate(enabled=not args.skip_maven, timeout_s=args.maven_timeout)
    # A Node corpus's gate knows its toolchain and pins whatever the gate's
    # state - `run_multirepo_trial` dispatches on `gate.toolchain` once it is enabled.
    if corpus.toolchain == "node":
        gate.toolchain = corpus.toolchain
        gate.pins = {m.name: m for m in corpus.members}
    if registration is not None and corpus.kind == "polyrepo":
        # A registered estate is gated repository by repository, each by its
        # own toolchain; the gate's own toolchain stays the run's (its caches and its briefs).
        gate.toolchain = corpus.toolchain
        gate.pins = {m.name: m for m in corpus.members}
        gate.member_toolchains = member_toolchains(corpus)
    # Under agentcore the gate runs in this process on the image's Maven (`maven.LOCAL_RUNTIME`):
    # there is no docker inside a session, and the orchestrator image carries Corretto 21 / Maven 3.9.9.
    # `[harness.gate] runtime` by scope - `local` (in-process) on AgentCore, empty locally,
    # which means the container runtime the launch resolved.
    gate.runtime = (
        str(
            harness_config.value("gate.runtime", BACKEND_AGENTCORE if agentcore else BACKEND_DOCKER)
        )
        or runtime
    )
    gate.m2 = root.parent / ".m2"
    if gate.enabled and not gate.runtime:
        print(
            "no working container runtime found; pass --skip-maven to run without a gate",
            file=sys.stderr,
        )
        return EXIT_PREFLIGHT
    # The gate width from
    # `AA_GATE_WIDTH` (default 1 - the gates are serialised on both backends), set on
    # the process-wide `GATE_LOCK` before any arm is paid for and written into run-meta. A word that is
    # not a positive integer is a refusal here, like every other pre-spend refusal; a slot held by a
    # concurrent flow of the same process (the AgentCore orchestrator) keeps the width it has.
    # `--gate-width` wins over the variable (`resolve_gate_width`).
    width_source = GATE_WIDTH_DEFAULT_SOURCE
    try:
        width, width_source = resolve_gate_width(getattr(args, "gate_width", None), os.environ)
        GATE_LOCK.resize(width)
    except ValueError as exc:
        print(f"gate width: REFUSED - {exc}", file=sys.stderr)
        return EXIT_PREFLIGHT
    except RuntimeError as exc:
        print(f"gate width: kept at {GATE_LOCK.width} ({exc})", file=sys.stderr)
    if GATE_LOCK.width != 1:
        print(f"gate width: {GATE_LOCK.width} ({width_source})", file=sys.stderr)
    # The gate containers' processor and memory limits - unset by default;
    # a value the runtime would refuse is refused here, before any spend.
    try:
        # A gate in this process takes none, and the record says so.
        gate_in_process = gate.runtime == LOCAL_RUNTIME
        gate_limits = gate_limits_record(os.environ, in_process=gate_in_process)
    except ValueError as exc:
        print(f"gate limits: REFUSED - {exc}", file=sys.stderr)
        return EXIT_PREFLIGHT
    if limits_line := gate_limits_line(os.environ, in_process=gate_in_process):
        print(limits_line, file=sys.stderr)
    # `--early-baselines` - the baseline worker at width 1, on its own package
    # caches. Refused here, before any spend, without a container runtime (a skipped gate has no
    # baseline to start and is left alone).
    if bool(getattr(args, "early_baselines", False)) and gate.enabled:
        refusal = early_baselines_refusal(gate.runtime)
        if refusal is not None:
            print(f"early baselines: REFUSED - {refusal}", file=sys.stderr)
            return EXIT_PREFLIGHT
        gate.early_baselines = True
        print(
            "early baselines: on (first-time Node baselines start beside the gates, each on its "
            "own package cache; unmeasured)",
            file=sys.stderr,
        )
    # `--defer-gates` - on only with a next trial to start; said either way
    # when asked for, recorded in run-meta (`gates_deferred`) and as a deviation when on.
    gates_deferred, defer_line = defer_gates_decision(
        bool(getattr(args, "defer_gates", False)), trials_per_arm
    )
    if defer_line:
        print(defer_line, file=sys.stderr)
    gate_m2_residue: dict[str, Any] | None = None
    gate_scratch: GateScratch | None = None
    #: Launch notes about the gate's own records, merged into the run record.
    launch_gate_notes: dict[str, Any] = {}
    if gate.toolchain == "node":
        # No upfront baseline and no `.m2` sweep for a Node corpus:
        # `_apply_node_gate` asks for each touched repository's baseline at gate time and caches it
        # under `runs/_baselines`; the shared install cache is the Node counterpart of `.m2`. Said on
        # a dry run too, so the rehearsal shows which gate the run would have.
        if gate.enabled and gate.runtime:
            gate.npm = root.parent / ".npm"
            gate.npm.mkdir(parents=True, exist_ok=True)
            print(
                f"gate: {gate.runtime} node — baselines per touched repository at gate time "
                "(runs/_baselines/node-baseline-*.json)",
                file=sys.stderr,
            )
            # Where the gate's copies and baseline clones live - the
            # session's local disk on AgentCore when it has room (measured now), else the run
            # directory with the reason; the docker backend keeps the run directory. Said on a dry
            # run too, and recorded in run-meta as `gate_scratch`.
            gate_scratch = choose_gate_scratch(run_dir, os.environ, backend=backend)
            gate.scratch = gate_scratch.path if gate_scratch.source == "local" else None
            print(gate_scratch.line(), file=sys.stderr)
            # A clone whose history lacks its pin answers nothing about what
            # an arm wrote; named now, and in the run record.
            unpinned = node_gate.clones_without_pin(root, corpus.members)
            if unpinned:
                print(
                    node_gate.clones_without_pin_line(
                        unpinned, {m.name: m.pinned_sha for m in corpus.members}
                    ),
                    file=sys.stderr,
                )
            launch_gate_notes["clones_without_pin"] = unpinned
            # The gate runs a repository under the major its `.nvmrc`
            # declares; the majors the corpus's pins need beside the default are named, and one
            # whose image is not on this box is refused now, before any spend - never pulled.
            node_majors = node_gate.gate_majors_needed(root, corpus.members, gate.runtime)
            print(node_gate.gate_majors_line(node_majors), file=sys.stderr)
            launch_gate_notes["gate_node_majors"] = {
                str(major): names for major, names in node_majors.items()
            }
            images_refusal = node_gate.gate_images_refusal(gate.runtime, node_majors)
            if images_refusal:
                print(f"gate images: REFUSED - {images_refusal}", file=sys.stderr)
                return EXIT_PREFLIGHT
    elif gate.enabled and gate.runtime and not args.dry_run:
        # The shared repository is swept of corpus-module residue before the
        # baseline reads it - both backends; a dry run or `--skip-maven` never reaches this block. The
        # root is the runtime's: `gate.m2` itself under `LOCAL_RUNTIME`, else `gate.m2/repository`.
        gate_m2_residue = sweep_gate_residue(gate_repository_root(gate), run_dir)
        if not task.modules and adhoc_arm.is_adhoc(task.id):
            # A typed prompt declares no modules: the gate takes the modules the diff changes and
            # asks for their baseline when it knows them.
            baselines_dir = runs_dir / "_baselines"
            gate_m2, gate_runtime, gate_timeout_s = gate.m2, gate.runtime, gate.timeout_s
            assert gate_m2 is not None

            def baseline_for_modules(
                modules: tuple[str, ...],
            ) -> tuple[dict[str, str], dict[str, Any] | None]:
                outcomes = baseline_outcomes(
                    root,
                    corpus.pinned_sha,
                    modules,
                    gate_m2,
                    baselines_dir,
                    gate_runtime,
                    gate_timeout_s,
                    overlay=JAVA21_OVERLAY,
                )
                record = baseline_modules(
                    baselines_dir, corpus.pinned_sha, modules, overlay=JAVA21_OVERLAY
                )
                return outcomes, record

            gate.baseline_for_modules = baseline_for_modules
            print(
                f"gate: {gate.runtime}; the baseline is computed at gate time, for the modules the "
                "diff changes",
                file=sys.stderr,
            )
        else:
            print(
                f"gate: {gate.runtime}; computing the baseline for {task.modules}", file=sys.stderr
            )
            # The gate's Maven baseline is a span of the activity log: it can take minutes
            # between the residue sweep and the arms' starts.
            _activity(run_dir, "gate.baseline", "start")
            try:
                gate.baseline = baseline_outcomes(
                    root,
                    corpus.pinned_sha,
                    task.modules,
                    gate.m2,
                    runs_dir / "_baselines",
                    gate.runtime,
                    gate.timeout_s,
                    overlay=JAVA21_OVERLAY,
                )
                # A baseline cached before its module record is named - asked
                # before the call, which writes the record of a baseline it computes.
                no_record = missing_module_record_line(
                    runs_dir / "_baselines", corpus.pinned_sha, task.modules, overlay=JAVA21_OVERLAY
                )
                if no_record:
                    print(no_record, file=sys.stderr)
                launch_gate_notes["gate_baseline_module_record"] = not no_record
                # The record a computed baseline leaves beside it.
                gate.baseline_modules = baseline_modules(
                    runs_dir / "_baselines", corpus.pinned_sha, task.modules, overlay=JAVA21_OVERLAY
                )
            except Exception as exc:  # noqa: BLE001 - an unusable baseline is a preflight fact
                _activity(run_dir, "gate.baseline", "end", verdict=type(exc).__name__)
                print(f"baseline unusable: {type(exc).__name__}: {exc}", file=sys.stderr)
                return EXIT_PREFLIGHT
            _activity(run_dir, "gate.baseline", "end", verdict="ok")

    # Concurrent for two or more arms unless `--sequential`; one arm is sequential. Decided here,
    # before the deviation list, because a concurrent run is a disclosed deviation and the list
    # is written once, pre-spend, so that a re-render carries the sentence.
    scheduling = scheduling_for(args.arm, sequential=args.sequential)
    # The dependency snapshot the arms will be seeded from, described once here,
    # before any trial copies it: the record rides the run-meta write below, its digest every journal
    # row (`record_cache_baseline`), and its Maven clause the contained-arms deviation. A named
    # directory that is absent is refused now, before spend, with `seed_trial_cache`'s own words.
    # A span - the description digests the whole snapshot. Not on a dry run,
    # which writes no activity event.
    if not args.dry_run:
        _activity(run_dir, "cache.baseline", "start")
    try:
        cache_record = describe_baseline(baseline_dir(os.environ))
    except ValueError as exc:
        if not args.dry_run:
            _activity(run_dir, "cache.baseline", "end", verdict="refused")
        print(f"cache baseline: REFUSED - {exc}", file=sys.stderr)
        return EXIT_PREFLIGHT
    if not args.dry_run:
        _activity(run_dir, "cache.baseline", "end", verdict="ok")
    # The line reads the toolchain's cache - npm for a Node corpus.
    print(cache_baseline_line(cache_record, toolchain=corpus.toolchain), file=sys.stderr)
    cache_meta: dict[str, Any] | str = (
        cache_record.as_dict() if cache_record is not None else ARM_CACHE_BASELINE_UNSET
    )
    # The read boundary the agent arms launch under, read off the environment the
    # settings document is built over; recorded in run-meta and named in the deviations.
    read_boundary_note = read_boundary_setting(os.environ)
    # The run's observability, resolved once for this process - the detail word, the
    # enabled rule, the exporter - printed beside the other preflight facts and recorded in run-meta;
    # a bad detail word is a preflight refusal, before spend.
    try:
        observability_note = harness_observability(
            os.environ, run_id=run_dir.name, task_id=task.id, invocation_id=invocation_id or None
        )
    except ValueError as exc:
        print(f"observability: REFUSED - {exc}", file=sys.stderr)
        return EXIT_PREFLIGHT
    print(observability_line(observability_note), file=sys.stderr)
    deviations = _deviations_for(
        arms=args.arm,
        scheduling=scheduling,
        layout=layout,
        no_sandbox=args.no_sandbox,
        skip_maven=args.skip_maven,
        dry_run=args.dry_run,
        imds_allowed=imds_allowed,
        cache_baseline=cache_record,
        inner_sandbox_declined=inner_sandbox_decision_note == INNER_SANDBOX_DECLINED,
        read_boundary=read_boundary_note,
        backend=backend,
        toolchain=corpus.toolchain,
        gates_deferred=gates_deferred,
    )
    if start_repo_override:
        deviations.append(start_repo_override_deviation(start_repo_override))

    # Where arm X's tree will live - the orchestrator session's local disk
    # on AgentCore when a work root has 2 GiB free (measured now), else the run directory with the
    # reason; docker and the multirepo layout keep the run directory. Said beside the gate-scratch
    # line, on a dry run too, and recorded in run-meta (`storage_policy`, `local_work`, `worktrees`).
    storage = choose_storage(backend, layout, os.environ)
    print(storage.line(), file=sys.stderr)

    # Written before any trial runs, so a crashed run still leaves enough to re-render from. Every
    # value here is one `render_report` needs and the journal does not carry - see `_write_run_meta`.
    _write_run_meta(
        run_dir,
        started_at=started_at,
        task=task,
        corpus=corpus,
        gate=gate,
        model=model,
        layout=layout,
        arms=args.arm,
        timeouts=timeouts,
        deviations=deviations,
        lorekeeper_health=health.as_dict(),
        mcp_surface=mcp_surface(
            args.arm,
            sorted(others),
            excluded_servers,
            other_by_arm={arm: sorted(servers_of_arm(others, arm)) for arm in args.arm},
        ),
        mcp_server_types=mcp_server_types(others),
        corpus_root=str(root),
        worktrees_kept=not args.remove_worktrees,
        sandbox_image=sandbox_image,
        corpus_overlay=JAVA21_OVERLAY.id,
        inner_sandbox=inner_sandbox_note,
        inner_sandbox_decision=inner_sandbox_decision_note,
        read_boundary=read_boundary_note,
        store_probe=store_probe_note,
        store_probe_attempts=store_probe_attempts,
        credential_horizon=credential_horizon_note,
        pricing=pricing,
        imds=imds_note,
        arm_cache_baseline=cache_meta,
        backend=backend,
        agentcore=agentcore_note,
        observability=observability_note,
        gate_m2_residue=gate_m2_residue,
        gate_width=GATE_LOCK.width,
        gates_deferred=gates_deferred,
        gate_scratch=gate_scratch.as_dict() if gate_scratch is not None else None,
        free_disk=free_disk_note,
        storage=storage,
        worktrees=planned_worktrees(run_dir, args.arm, storage, layout=layout),
        agent_timeout_default_s=agent_timeout_default,
        agent_timeout_source=timeout_source,
        role_settings=role_settings_record(os.environ),
        model_probe=model_probe_note,
        arm_cli=arm_cli_note,
        arm_cli_flags=arm_cli_flags_note,
        toolchain=corpus.toolchain,
        start_repo_override=(
            {"name": start_repo_override, "source": "cli"} if start_repo_override else None
        ),
        estate_transport=(
            multirepo_mod.estate_transport(backend) if layout == "multirepo" else None
        ),
    )
    # What the launch said about the gate's own records, in the run record,
    # and the gate containers' limits (`null` for one that is unset).
    write_run_meta(run_dir, {**launch_gate_notes, "gate_limits": gate_limits})
    if adhoc is not None:
        # The prompt (a re-render rebuilds the task from it) and how the start was chosen.
        write_run_meta(run_dir, adhoc.record(task))
    if registration is not None:
        # Which registration the run read, and where the run's toolchain came from.
        write_run_meta(
            run_dir,
            {
                "corpus_registration": registration_record(registration, registration_drift),
                "toolchain_source": toolchain_source,
                "toolchain_counts": toolchain_counts(corpus),
            },
        )

    def render_for(rows: Mapping[str, Sequence[Trial]]) -> str:
        """The run's report over `rows` - at the run's end, and over what was journalled when a
        signal stopped it."""
        return render_report(
            task=task,
            corpus=corpus,
            trials=rows,
            gate=gate,
            model=model,
            layout=layout,
            run_id=run_id,
            run_dir=run_dir,
            artifacts_dir=artifacts_dir,
            timeouts=timeouts,
            deviations=deviations,
            started_at=started_at,
            arms=args.arm,
            sandbox_image=sandbox_image,
            corpus_overlay=JAVA21_OVERLAY.id,
            cache_baseline=cache_meta,
            backend=backend,
            ceiling=ceiling,
        )

    with contextlib.ExitStack() as stack:
        estate: Estate | None = None
        if layout == "multirepo":
            print(f"layout: building the multi-repo estate from {root}", file=sys.stderr)
            # The estate build and its isolation probe, as a span (a refusal
            # inside leaves it open).
            if not args.dry_run:
                _activity(run_dir, "layout.estate", "start")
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
                return EXIT_PREFLIGHT
            # On AgentCore the estate is served by the file protocol from the EFS
            # bare mirrors - every other session is another microVM, the images carry no `git-daemon`.
            daemon = multirepo_mod.estate_remote(bare, backend=backend)
            stack.enter_context(daemon)
            estate = Estate(bare=bare, services=services, daemon=daemon)
            probe = run_dir / "_isolation-probe"
            pcwd, _ = multirepo_mod.prepare_workspace(daemon, task.start_repo, probe)
            report = multirepo_mod.isolation_report(
                pcwd, bare, services, needle=corpus.needle, polyrepo=corpus.kind == "polyrepo"
            )
            (run_dir / "isolation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            shutil.rmtree(probe, ignore_errors=True)
            if not (report["reaches_only_starting_repo"] and report["all_services_served"]):
                print(f"layout isolation failed: {report}", file=sys.stderr)
                return EXIT_PREFLIGHT
            served = (
                f"on port {daemon.port}"
                if daemon.port is not None
                else f"from {bare} (file protocol, no daemon)"
            )
            print(
                f"layout: {len(services)} services {served}; "
                f"{report['services_reached']} reachable from the start repo",
                file=sys.stderr,
            )
            if not args.dry_run:
                _activity(run_dir, "layout.estate", "end", services=str(len(services)))

        if args.dry_run:
            print("dry run: preflight passed, no model invoked, no trial run", file=sys.stderr)
            _health_epilogue(health)
            return 4

        # One job per arm - `_one_trial` once per trial, journalled through the run's one `Journal` -
        # handed to the orchestrator. Two or more arms run at once unless
        # `--sequential`, in which case they keep `ARM_ORDER`: the agent arms first, because they
        # are the cheap arms, so a broken instrument fails fast and fails cheap. Either way
        # `args.arm` is in spend order however the flag was spelled. A harness error inside one arm
        # is that arm's outcome - the orchestrator prints it with the arm's name - and the others
        # finish.
        #
        # The run's trial list is the journal:
        # the rows already on disk under this `--run-id` seed it, every arm appends
        # through its one lock, and `snapshot()` is what the ceiling reads. `already_recorded` is the
        # resume key - `(arm, trial)` pairs not to spend again, a ceiling-prevented row excluded.
        # A trial an earlier stop cut is run again, so its `stopped` row is not
        # among this invocation's rows (`trials.jsonl` keeps it).
        on_disk = load_journal(run_dir)
        cut_before = [t for t in on_disk if t.status == run_stopped.STOPPED_STATUS]
        if cut_before:
            print(
                f"resuming {run_id}: {len(cut_before)} trial(s) an earlier stop cut will run again",
                file=sys.stderr,
            )
        journal = Journal(
            run_dir,
            task,
            ceiling=ceiling,
            trials=[t for t in on_disk if t.status != run_stopped.STOPPED_STATUS],
        )
        resumed = journal.snapshot()

        def journal_append(row: Trial) -> None:
            """The run's journal, except for a trial a signal's close-out cut first: its
            `stopped` row is the trial's, and a late row of its worker is not journalled."""
            if run_stopped.LIVE.finish(row.arm, row.trial):
                journal.append(row)

        already = already_recorded(resumed)
        if resumed:
            print(f"resuming {run_id}: {len(resumed)} trial(s) already recorded", file=sys.stderr)

        def job(arm: str) -> list[Trial]:
            """One arm's whole trial sequence.

            Runs on the orchestrator's worker for this arm, or on the calling thread for the last
            arm in spend order. Returns the rows it journalled, a ceiling-prevented row included;
            a trial the resume skipped is not its own and is not returned (`trials_from_outcomes`
            seeds the mapping with the resumed rows).
            """
            # The orchestrator's `args.arm_observer` (`extensions.agentcore.progress.ArmProgress`) learns
            # `running` before each trial and the trial's status, number and gate summary after it,
            # so the invocation's `state.json` moves while the flow runs.
            # Read with `getattr` - the docker CLI's
            # namespace has no such attribute and this module never imports `extensions.agentcore` -
            # and guarded: progress reporting never costs a paid trial. Defined once per job, outside
            # the trial loop, taking the trial number (ruff B023).
            observer = getattr(args, "arm_observer", None)

            def observe(state: str, trial: int, **cells: Any) -> None:
                if observer is None:
                    return
                try:
                    observer(arm, state, trial=trial, **cells)
                except Exception as exc:  # noqa: BLE001 - progress never costs the run
                    print(
                        f"[{task.id}] arm {arm} trial {trial}: arm observer failed ({exc!r})",
                        file=sys.stderr,
                    )

            produced: list[Trial] = []
            # Under `--defer-gates` the arm's gate worker - the second step of
            # every trial of this arm, first in first out - and the trial last started, so a row
            # that settles behind a running trial does not overwrite that trial's `running`.
            gates = DeferredGates(arm) if gates_deferred else None
            latest = 0

            def settle(t: Trial, i: int) -> None:
                """What follows a journalled trial: the job's row, the observer, the stop on an
                arm API error and the two audits. On the arm's worker; under `--defer-gates` on
                the arm's gate worker, in trial order."""
                produced.append(t)
                if i >= latest:
                    observe(t.status, i, gate=t.score.gate_summary)
                # An agent arm that ended with an API error before its first
                # turn stops the arms still running, unless `--no-stop-on-arm-api-error`.
                # `run_trial` has requested it already when the arm returned (and skipped
                # that arm's gate); this is the same request for a trial runner that does not.
                stop_reason = api_error_stop_reason(
                    t, enabled=bool(getattr(args, "stop_on_arm_api_error", True))
                )
                if stop_reason and RUN_STOP.request(stop_reason):
                    print(f"[{task.id}] stopping the run: {stop_reason}", file=sys.stderr)
                try:
                    audit_warning = counter_audit_warning(task.id, arm, i, t.counter_audit)
                    if audit_warning:
                        print(audit_warning, file=sys.stderr)
                except Exception as exc:  # noqa: BLE001 - accounting never costs the run
                    print(
                        f"[{task.id}] arm {arm} trial {i}: counter audit failed ({exc!r})",
                        file=sys.stderr,
                    )
                try:
                    usage_warning = usage_audit_warning(task.id, arm, i, t.usage_audit)
                    if usage_warning:
                        print(usage_warning, file=sys.stderr)
                except Exception as exc:  # noqa: BLE001 - accounting never costs the run
                    print(
                        f"[{task.id}] arm {arm} trial {i}: usage audit failed ({exc!r})",
                        file=sys.stderr,
                    )

            def recorded_and_pending() -> list[Trial]:
                """What the ceiling reads: the journal, and under `--defer-gates` the trials whose
                session ended - their usage is priced then - and whose gate has not finished. The
                ceiling waits for pricing, never for a gate. Pending first, then the journal, each
                row once: a row journalled between the two reads is in both."""
                waiting = gates.pending() if gates is not None else []
                rows = journal.snapshot()
                known = {id(row) for row in rows}
                return rows + [row for row in waiting if id(row) not in known]

            try:
                for i in range(1, trials_per_arm + 1):
                    # A stopped run starts no further trial.
                    if RUN_STOP.requested:
                        print(
                            f"[{task.id}] arm {arm} trial {i} - not started: the run was stopped "
                            f"({RUN_STOP.reason})",
                            file=sys.stderr,
                        )
                        break
                    # A harness error in a deferred gate ends this arm's loop, as the
                    # same error ends it without the option; it is raised below, after the join.
                    if gates is not None and gates.error is not None:
                        break
                    if (arm, i) in already:
                        print(
                            f"[{task.id}] arm {arm} trial {i} - already recorded, skipping",
                            file=sys.stderr,
                        )
                        continue
                    # After the resume skip so a journalled trial is not charged twice, before the
                    # announcement so a prevented trial is never announced as starting, and it ends
                    # THIS arm's trial loop only - each arm's job is its own, so arm X's overspend
                    # cannot cancel another arm's remaining trials. The snapshot is the whole journal,
                    # every arm's rows included.
                    stop = cost_ceiling_stop(ceiling, recorded_and_pending(), arm)
                    if stop:
                        print(f"[{task.id}] arm {arm} trial {i} - {stop}", file=sys.stderr)
                        prevented = Trial(
                            task_id=task.id,
                            arm=arm,
                            trial=i,
                            status=BUDGET_STOPPED_STATUS,
                            reason=stop,
                            layout=layout,
                        )
                        if gates is None:
                            journal.append(prevented)
                            produced.append(prevented)
                        else:
                            # Behind the gates still waiting, so the arm's rows stay in trial order.
                            def record_prevented(row: Trial = prevented) -> None:
                                journal.append(row)
                                produced.append(row)

                            gates.submit(prevented, record_prevented)
                        break
                    if trials_per_arm > 1:
                        print(f"[{task.id}] arm {arm} trial {i}/{trials_per_arm}", file=sys.stderr)
                    # `_one_trial` journals the row through `journal.append` before anything else can
                    # fail and prints the token line in its own guard; the two audits below are the
                    # other two guarded accounting prints, each in its own guard
                    # because the trial is already paid for and nothing about reporting it may lose
                    # the remaining trials. Three explicit blocks, not a loop over callables closing
                    # over `t`, `arm` and `i` (ruff B023).
                    observe("running", i)
                    latest = i
                    if gates is None:
                        t = _one_trial(
                            arm,
                            task,
                            corpus,
                            root,
                            run_dir,
                            gate,
                            model,
                            artifacts_dir,
                            estate=estate,
                            require_sandbox=not args.no_sandbox,
                            timeout_s=timeouts[arm],
                            append=journal_append,
                            inner_sandbox=inner_sandbox,
                            keep_worktree=not args.remove_worktrees,
                            launcher=launcher,
                            backend=backend,
                            invocation_id=invocation_id or run_id,
                            trial=i,
                            storage=storage,
                            **explicit_cap_keyword(args.agent_timeout),
                            #: Only with several trials.
                            **({"trials_per_arm": trials_per_arm} if trials_per_arm > 1 else {}),
                        )
                        settle(t, i)
                        continue
                    opened = _open_trial(
                        arm,
                        task,
                        corpus,
                        root,
                        run_dir,
                        gate,
                        model,
                        artifacts_dir,
                        estate=estate,
                        require_sandbox=not args.no_sandbox,
                        timeout_s=timeouts[arm],
                        append=journal_append,
                        inner_sandbox=inner_sandbox,
                        keep_worktree=not args.remove_worktrees,
                        launcher=launcher,
                        backend=backend,
                        invocation_id=invocation_id or run_id,
                        trial=i,
                        storage=storage,
                        **explicit_cap_keyword(args.agent_timeout),
                    )

                    def finish_and_settle(opened: OpenTrial = opened, i: int = i) -> None:
                        settle(opened.finish(), i)

                    gates.submit(opened.row, finish_and_settle, opened.abandon)
                if gates is not None:
                    gates.close()
            except BaseException as exc:
                # The gate worker is always joined. A harness error (an `Exception`) lets
                # the gates of the sessions already paid for finish and journal; an interrupt lets
                # the running gate end and abandons the ones not started.
                if gates is not None:
                    gates.close(cancel=not isinstance(exc, Exception))
                raise
            if gates is not None and gates.error is not None:
                raise gates.error
            return produced

        print(f"[{task.id}] scheduling: {scheduling}, {len(args.arm)} arm(s)", file=sys.stderr)
        RUN_STOP.clear()  # a stop belongs to one task's run
        # The harness requests the stop itself when a failing arm returns -
        # before that arm's diff, scoring and gate - so the option travels with the stop.
        RUN_STOP.stop_on_arm_api_error = bool(getattr(args, "stop_on_arm_api_error", True))
        # From here to the arms' return a SIGTERM or SIGINT closes the run
        # out - containers removed, every live trial journalled `stopped`, sizes, report, verdict
        # line, `harness_exit` - and exits `EXIT_STOPPED`; a second signal exits at once.
        run_stopped.LIVE.clear()
        run_stopped.STOP.install(
            lambda signal_name: close_stopped_run(
                signal_name,
                run_dir=run_dir,
                task=task,
                arms=args.arm,
                journal=journal,
                model=model,
                runtime=gate.runtime,
                render=render_for,
                report_path=report_path,
            )
        )
        try:
            outcomes = run_arms(args.arm, job, scheduling=scheduling, run_dir=run_dir)
        finally:
            run_stopped.STOP.restore()
        if run_stopped.STOP.signalled:
            # The close-out owns the run's end and exits the process; nothing is written twice.
            threading.Event().wait()
        trials = trials_from_outcomes(outcomes, recorded=resumed)
        # The trees this run made, as the trials placed them (`artifacts.worktree_path`),
        # over the pre-spend plan; a row without the key (a prevented trial) adds
        # nothing. Never fatal: the trials are paid for.
        try:
            made = {
                t.arm: t.artifacts["worktree_path"]
                for rows in trials.values()
                for t in rows
                if t.artifacts.get("worktree_path")
            }
            if made:
                # Into the one run record, beside the plan (`worktrees`).
                write_run_meta(run_dir, {"worktrees_made": made})
        except Exception as exc:  # noqa: BLE001 - bookkeeping never costs the run
            print(f"run-meta: worktrees not recorded ({exc!r})", file=sys.stderr)
        exit_code = exit_code_for(args.arm, trials, outcomes)

    recorded = [t for rows in trials.values() for t in rows]
    if recorded:
        # The journal already wrote this after every append; the final call keeps the shape.
        write_results(run_dir, task, recorded, ceiling)
    # What gates in sequence cost the run.
    record_gate_wait(run_dir, recorded)
    # What the run holds on disk, measured before anything is cleaned.
    record_run_sizes(run_dir, args.arm)

    report_path.write_text(render_for(trials), encoding="utf-8")
    _write_flow_document(run_dir)

    # stdout stays machine-readable, as in `abx_harness`; everything human goes to stderr. The
    # ceiling rides along so a stopped arm's `cost_ceiling` block names it.
    print(json.dumps(summarise(recorded, ceiling=ceiling), indent=2))
    print(f"report: {report_path}", file=sys.stderr)
    print(f"artifacts: {run_dir}", file=sys.stderr)
    if RUN_STOP.requested:
        # The one-line reason of a run stopped on an agent arm's API error.
        print(run_stopped.verdict_text(f"stopped - {RUN_STOP.reason}"), file=sys.stderr)
        if exit_code == EXIT_OK:
            exit_code = EXIT_TRIAL_FAILED
    verdict = verdict_line(exit_code, recorded)
    print(run_stopped.verdict_text(verdict), file=sys.stderr)
    # What a gate could not verify, under the verdict it does not move.
    for line in gate_coverage_lines(recorded):
        print(line, file=sys.stderr)
    if adhoc is not None:
        # An ad hoc run's console ends with one line per arm and the run directory.
        for line in adhoc_arm.arm_lines(recorded, run_dir):
            print(line, file=sys.stderr)
        print(f"run directory: {run_dir}", file=sys.stderr)
    # Durations, cost and arm X's documents close the console.
    for line in closing_lines(run_dir):
        print(line, file=sys.stderr)
    _activity(run_dir, "harness_exit", "mark", verdict=verdict, exit=str(exit_code))
    _health_epilogue(health)
    return exit_code


def _stopped_row(
    entry: run_stopped.LiveTrial, signal_name: str, run_dir: Path, model: str | None
) -> Trial:
    """The journal row of a trial a signal cut: the harness's own row as the trial left
    it - past its session it is priced, with the per-role harvest of a pipeline trial - under
    `STOPPED_STATUS`, with the stage, the signal and how the session had ended in `artifacts`. A
    trial still in its session has nothing but what its stream on disk says: an agent arm's is
    parsed and priced as any partial stream is (a `result` event gives the session's cost, else
    the accumulation gives `bedrock_cost_estimate_usd`); a pipeline trial's is the model calls
    its directory holds (`trace_harvest`, `pricing_basis: trace_harvest`)."""
    row = entry.row
    past_session = entry.stage == run_stopped.STAGE_GATE
    artifacts = {
        **dict(row.artifacts or {}),
        "stopped_stage": entry.stage,
        "stopped_signal": signal_name,
    }
    if past_session:
        artifacts["session_status"] = str(row.status)
        if row.reason:
            artifacts["session_reason"] = str(row.reason)[:500]
    cut: Trial = dataclasses.replace(
        row,
        status=run_stopped.STOPPED_STATUS,
        reason=run_stopped.stopped_reason(signal_name, entry.stage, str(row.status)),
        artifacts=artifacts,
    )
    stream = run_dir / f"stream-{entry.arm}-{entry.trial}.jsonl"
    if not past_session and entry.arm in AGENT_ARMS and stream.is_file():
        with contextlib.suppress(Exception):
            wall = max(time.time() - entry.started_at, 0.0) if entry.started_at else 0.0
            cut.metrics = parse_stream(
                stream.read_text(encoding="utf-8", errors="replace").splitlines()
            )
            cut.metrics.wall_clock_s = round(wall, 1)
            cut.artifacts["stream"] = stream.name
            record_bedrock_cost(cut, model=model)
    elif not past_session and entry.arm not in AGENT_ARMS:
        # A pipeline trial whose session did not return in time - the
        # model calls it completed are on disk; their sum is its estimate, never its cost.
        with contextlib.suppress(Exception):
            trial_dir = Path(
                str(row.artifacts.get("aa_run_dir") or "")
                or run_dir / "aa-runs" / f"{row.task_id}-{entry.arm}-{entry.trial}"
            )
            # Each role at its own model; a call in flight is said.
            found = trace_harvest.harvest(
                trial_dir, role_models=trace_harvest.role_models_of(run_dir)
            )
            if found is not None:
                wall = max(time.time() - entry.started_at, 0.0) if entry.started_at else 0.0
                usage = trace_harvest.usage_of(found, model)
                cut.metrics = dataclasses.replace(
                    cut.metrics, wall_clock_s=round(wall, 1), usage=usage
                )
                cut.bedrock_cost_usd, cut.bedrock_cost_usd_graph = None, None
                cut.bedrock_cost_estimate_usd, cut.pricing_source = (
                    trace_harvest.estimate_by_model_usd(found, model)
                )
                cut.pricing_basis = trace_harvest.PRICING_BASIS_TRACE
                cut.artifacts["trace_harvest"] = trace_harvest.harvest_note(found)
                cut.artifacts["trace_harvest_in_flight"] = str(found.get("in_flight", 0))
    return cut


def close_stopped_run(
    signal_name: str,
    *,
    run_dir: Path,
    task: Task,
    arms: Sequence[str],
    journal: Journal,
    model: str | None,
    runtime: str | None,
    render: Callable[[Mapping[str, Sequence[Trial]]], str],
    report_path: Path,
    settle_s: float | None = None,
    live: run_stopped.LiveTrials | None = None,
) -> int:
    """What a run writes when SIGTERM or SIGINT stops it - on the stop's own
    thread (`run_stopped.StopSignal`), the process exiting with what this returns.

    In order: the arms still running are stopped (`RUN_STOP`: an arm container is killed, a hosted
    session stopped, the pipeline's drive cancelled) and the run's containers removed; the sessions
    get `settle_s` to return what they harvested; every live trial is journalled `stopped`
    (`_stopped_row`) and its arm span closed; `run-meta.json` gains `stopped` (the time, the
    signal, the counts, each cut trial's stage); then the run sizes, the report over the
    journalled rows, the flow document, the last line `<VERDICT_WORD>: STOPPED - <n> trials journalled,
    <k> cut` and the `harness_exit` event. Every step is guarded: a step that fails is said on
    stderr and the next one runs."""
    live = run_stopped.LIVE if live is None else live
    at = time.time()
    print(run_stopped.verdict_text(f"stopping - {signal_name} received"), file=sys.stderr)
    RUN_STOP.request(f"signal {signal_name}")
    removed: list[str] = []
    try:
        labels = [f"{task.id}-{entry.arm}-{entry.trial}" for entry in live.snapshot()]
        removed = run_stopped.remove_containers(runtime, run_dir, labels=labels)
    except Exception as exc:  # noqa: BLE001 - a stop never fails on its own cleanup
        print(f"stop: containers not removed ({exc!r})", file=sys.stderr)
    # The settle time is read now, not when this module was imported.
    run_stopped.wait_for_sessions(live, run_stopped.SETTLE_S if settle_s is None else settle_s)
    cut_rows: list[Trial] = []
    for entry in live.cut_all():
        try:
            row = _stopped_row(entry, signal_name, run_dir, model)
            journal.append(row)
            cut_rows.append(row)
            _activity(run_dir, f"arm.{entry.arm}", "end", status=row.status, trial=str(entry.trial))
            print(f"[{task.id}] arm {entry.arm} trial {entry.trial}: {row.reason}", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 - the other cut trials are still journalled
            print(
                f"stop: arm {entry.arm} trial {entry.trial} not journalled ({exc!r})",
                file=sys.stderr,
            )
    rows = journal.snapshot()
    journalled = len(rows) - len(cut_rows)
    try:
        write_run_meta(
            run_dir,
            {
                "stopped": run_stopped.stopped_record(
                    signal_name,
                    at,
                    journalled,
                    [
                        {"arm": t.arm, "trial": t.trial, "stage": t.artifacts["stopped_stage"]}
                        for t in cut_rows
                    ],
                    removed,
                )
            },
        )
    except Exception as exc:  # noqa: BLE001
        print(f"run-meta: the stop was not recorded ({exc!r})", file=sys.stderr)
    record_gate_wait(run_dir, rows)
    record_run_sizes(run_dir, arms)
    try:
        trials: dict[str, list[Trial]] = {arm: [] for arm in KNOWN_ARMS}
        for row in rows:
            trials.setdefault(row.arm, []).append(row)
        report_path.write_text(render(trials), encoding="utf-8")
        _write_flow_document(run_dir)
        print(f"report: {report_path}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - the verdict line is still owed
        print(f"report: not written ({type(exc).__name__}: {exc})", file=sys.stderr)
    print(f"artifacts: {run_dir}", file=sys.stderr)
    verdict = run_stopped.stopped_verdict(journalled, len(cut_rows))
    print(run_stopped.verdict_text(verdict), file=sys.stderr)
    _activity(run_dir, "harness_exit", "mark", verdict=verdict, exit=str(EXIT_STOPPED))
    return EXIT_STOPPED


def record_run_sizes(run_dir: Path, arms: Sequence[str]) -> dict[str, Any] | None:
    """`run-meta.json` → `sizes` at harness exit: the MB of the run
    directory, of each arm's tree and of each arm's cache (`disk_space.run_sizes`: a stat walk
    under one time budget; `partial: true` with the reason where the budget cut it, zero with a
    reason for a tree that is not there), printed as one line. The trees are the paths the run
    recorded (the trials' over the planned ones) and every `wt-<arm>-<n>` of the run directory.
    Merged into the run's existing record only - a run without one gets none - and never fatal:
    the trials are paid for. Returns what it wrote, `None` when it wrote nothing."""
    try:
        meta_path = run_dir / RUN_META_NAME
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise TypeError(f"{RUN_META_NAME} is not an object")
        # Both path sets are in the record; a recorded run's second file is read too.
        worktrees = run_record.worktrees_of(read_run_meta(run_dir))
        sizes = disk_space.run_sizes(run_dir, worktrees, arms)
        meta["sizes"] = sizes
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(disk_space.sizes_line(sizes), file=sys.stderr)
        return sizes
    except Exception as exc:  # noqa: BLE001 - bookkeeping never costs the run
        print(f"run-meta: sizes not recorded ({exc!r})", file=sys.stderr)
        return None


def gates_without_space(trials: Iterable[Trial]) -> list[str]:
    """The arms, in order of first appearance, with a trial whose gate was not measured for lack
    of disk space: the gate said so (`not_measured` on its record - a row of
    it, or the whole build, failed on a full disk) or it could not run at all and its error names
    a no-space error."""
    arms: list[str] = []
    for trial in trials:
        detail = trial.score.detail
        gate = detail.get("gate")
        said = isinstance(gate, Mapping) and gate.get("not_measured") == NO_SPACE
        if (said or out_of_space(str(detail.get("gate_error") or ""))) and trial.arm not in arms:
            arms.append(trial.arm)
    return arms


def verdict_line(exit_code: int, trials: Iterable[Trial]) -> str:
    """What follows `VERDICT_WORD` on the run's last line: `PASS` or `FAIL (exit <n>)`,
    and ` - gate not measured for lack of space: arm <a>, ...` when a gate met a full
    disk. The exit code is unchanged: the verdict's rule is not this line's to move, but a PASS
    over an unmeasured gate must not read like one over a measured gate.
    `FAIL - regression: arm <x> <n> test(s)[, arm <y> build]` for `EXIT_REGRESSION`.
    ` - not gated: arm <a>, ...` after a PASS when a typed-prompt row ended without a gate."""
    rows = list(trials)
    verdict = "PASS" if exit_code == EXIT_OK else f"FAIL (exit {exit_code})"
    # A regression is said by arm and count - `FAIL - regression: arm x 3
    # test(s), arm b build` - and named beside any other failing code too.
    regressed = regression_clause(rows)
    if exit_code == EXIT_REGRESSION:
        verdict = f"FAIL - {regressed}" if regressed else f"FAIL (exit {exit_code})"
    elif regressed and exit_code != EXIT_OK:
        verdict += f" - {regressed}"
    unmeasured = gates_without_space(rows)
    if unmeasured:
        arms = ", ".join(f"arm {arm}" for arm in unmeasured)
        verdict += f" - gate not measured for lack of space: {arms}"
    # A typed-prompt run has no expected set, so the gate is its only check: a row that ended
    # without one is named beside the PASS.
    ungated = [
        f"arm {t.arm}"
        for t in rows
        if adhoc_arm.is_adhoc(t.task_id) and t.status == "ok" and not t.score.gate_ran
    ]
    if ungated and exit_code == EXIT_OK:
        verdict += f" - not gated: {', '.join(ungated)}"
    return verdict


def _health_epilogue(health: LorekeeperHealth) -> None:
    """The end-of-run mention: a dead server an arm-A-only run continued past is
    said again as the run's last line, so a reader of the tail sees what the head said."""
    if not health.ok:
        print(f"at run start: {health.line()}", file=sys.stderr)


def console_main() -> int:
    """`main` with the clients of a real launch."""
    return main(
        price_list_client=price_list_client,
        bedrock_client=bedrock_client,
        bedrock_runtime_client=bedrock_runtime_client,
    )


if __name__ == "__main__":
    sys.exit(console_main())
