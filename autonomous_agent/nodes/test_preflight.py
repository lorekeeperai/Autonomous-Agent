"""The test preflight and the repair policy.

The rule: every agent logs the number of failing tests **before** it changes anything, repairs one of
them only when it directly relates to the files its job changes, and says so in the log. Without it
one figure conflates a required repair, an unrelated one and an incidental pass.

This module is the product's half, in three layers that share one vocabulary:

* **the measurement** — `TestPreflight` runs one Developer-instance agent
  (`developer[test_preflight]`, the Developer's image, model and sandbox with a narrower task) beside
  the authoring roles, reads the workspace's surefire reports (`parse_surefire`), writes
  `shared/baseline_tests.md` (`baseline_page`) and hands the Developer one input block
  (`baseline_block`) carrying the
  `PREFLIGHT_FAILED_TESTS: <n> — <ids>` line;
* **the classification** — `classify_repairs` is the one pure function every reader applies: a repaired
  test is `related` when a changed file under `src/main/**` is its class under test (`classes_under_test`)
  or the Developer declared it against a file that is in the change, `unrelated` when its own test file
  (`own_file_of`) is in the change and nothing relates it — a policy violation — and `incidental`
  otherwise. The benchmark harness imports it and applies it to its gate's `newly_passing`, so a row for
  arm B and a row for arm X mean the same thing;
* **the record** — the `test_preflight` and `test_repairs` trace events, the `baseline_tests` and
  `test_repairs` ledger keys, and the lines `status.md` renders from them.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import posixpath
import re
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from strands.multiagent.base import MultiAgentBase, MultiAgentResult

from autonomous_agent import estate_libraries, project_config
from autonomous_agent.activity import log_audit_event
from autonomous_agent.build_commands import (
    SELECTION_NARROWED,
    TEST_RUNNER_WORDS,
    script_runs_tests,
    selection_parts,
    selection_workspace,
)
from autonomous_agent.config import DEFAULT_BUILD_RECIPE, Settings, role_label
from autonomous_agent.contracts import (
    IntegrationReport,
    absent_list_is_empty,
    root_tool_schema,
    split_test_ids,
    tool_schema,
)
from autonomous_agent.ledger import RunLedger, read_trace
from autonomous_agent.nodes.base import as_multiagent_result
from autonomous_agent.nodes.diff import changed_paths, origin_patches
from autonomous_agent.nodes.scope import multirepo_start_repository
from autonomous_agent.nodes.shared_pages import SHARED_PATHS
from autonomous_agent.package_scripts import ScriptsOf, scripts_reader
from autonomous_agent.run_durations import RUN_DURATIONS_KEY, measured_selections, stash_value
from autonomous_agent.shared_workspace import write_text_atomic
from autonomous_agent.toolchain import MAVEN, NODE, Toolchain

#: The trace node of the measurement and its phases.
TEST_PREFLIGHT_NODE = "test_preflight"
PHASE_STARTED = "started"
PHASE_DONE = "done"
PHASE_FAILED = "failed"
PHASE_SKIPPED = "skipped"
#: The trace node of the classification after the build.
TEST_REPAIRS_NODE = "test_repairs"
#: The shared page every agent may read, and the ledger keys the renderers read.
BASELINE_PAGE = "baseline_tests.md"
BASELINE_KEY = "baseline_tests"
#: How the measurement ended: `{"status": "ok" | "failed" | "skipped", "at"}`
#: and, on a failure, `"class"` and `"error_name"` (`roles.retry.failure_record`'s words). The
#: run status, the harness's row and its log line read it; a ledger without the key says
#: nothing and the trace's last `test_preflight` event stands in (`preflight_outcome_of_events`).
PREFLIGHT_OUTCOME_KEY = "test_preflight"
OUTCOME_OK = "ok"
OUTCOME_FAILED = "failed"
OUTCOME_SKIPPED = "skipped"
#: The `class` / `error_name` of a failure no exception stands behind.
_NO_EXCEPTION_CLASS = "clear"
TEST_REPAIRS_KEY = "test_repairs"
#: The classification record's list of tests failing now that did not fail at the baseline.
FAILING_NEW_KEY = "failing_new"
#: The classification record's "did a report stand behind this" key; a record may carry it under
#: the `executer_report` spelling instead - `report_presence` reads both.
INTEGRATION_REPORT_RECORD_KEY = "integration_report"
LEGACY_REPORT_RECORD_KEY = "executer_report"


def report_presence(record: Mapping[str, Any]) -> str | None:
    """`present` / `missing` from a classification record, whichever spelling it carries, else `None`."""
    value = record.get(INTEGRATION_REPORT_RECORD_KEY, record.get(LEGACY_REPORT_RECORD_KEY))
    return str(value) if isinstance(value, str) else None


#: The label the preflight agent records under: an *instance* of the Developer, folded by
#: `config.role_family` into the Developer's image, model and figures - a child's and a
#: researcher's shape - and kept apart from them in `usage_by_role`.
TEST_PREFLIGHT_LABEL = role_label("developer", "test_preflight")
#: The preflight's own wall-clock cap, seconds: a hung `mvn` must not spend the run's budget.
TEST_PREFLIGHT_TIMEOUT_S: int = project_config.default("sandbox.test_preflight_timeout_s")
#: The two marker lines of the rule - the same words arms A and B are asked to write in their replies
#: (`autonomous_agent.harness.abx_harness.TEST_REPAIR_RULE`) and `status.md` renders for arm X.
PREFLIGHT_MARK = "PREFLIGHT_FAILED_TESTS:"
REPAIRED_MARK = "REPAIRED_TEST:"
#: Surefire's report files, at any depth: the benchmark gate globs `*/target/...`, one level, and a
#: reactor two levels deep (`svc/ts-b/`) would be invisible to it.
SUREFIRE_GLOB = "**/target/surefire-reports/TEST-*.xml"
#: A report larger than this is skipped unread: the reports are files on disk a model-authored test
#: could have written.
SUREFIRE_MAX_BYTES = 5_000_000
#: How many failing tests the input block lists before it points at the page for the rest.
BLOCK_MAX_TESTS = 60
#: The two shell tools the preflight agent needs; an in-process agent without them is skipped unrun.
SHELL_TOOLS = frozenset({"sandbox_shell", "sandbox_file_editor"})
#: The working directory the prompt names - `roles.sandbox.SANDBOX_WORKING_DIR`, spelled here so this
#: module does not import the sandbox (the factory imports this one).
WORKING_DIR = "/workspace"

#: What the agent reports and what it leaves to the report files. The list of failing tests is most
#: of a session's output tokens, and a list written by the agent can differ between runs of one
#: source (ids without their package, an entry for a module that did not compile, real ids
#: missing). The files are parsed (`parse_reports`, in the session too: `publish_cases`), so the
#: agent returns the command, the counts and what the files cannot say.
REPORT_FILES_RULE = (
    "The test report files your run wrote (surefire or JUnit XML) are parsed after you: leave "
    "`failures` empty for a module or repository that wrote them. List only the failing tests of one "
    "that wrote none, and name every module that did not compile in `modules_not_compiling`."
)

#: The preflight agent's system prompt - terse (its size is load-bearing for caching, and every
#: sentence is an instruction). It measures; it changes nothing. The text lives in the prompt
#: file `[agents.developer_test_preflight]` names (`system_prompt_file`,
#: `system_prompt_file_node` for Node), with named slots this module fills.
PREFLIGHT_AGENT = "developer_test_preflight"


def preflight_template(toolchain_name: str) -> str:
    """The shipped prompt file of the preflight agent for a toolchain, slots unfilled, without its
    final newline. Node reads `system_prompt_file_node`, every other toolchain `system_prompt_file`.
    """
    table = project_config.default(("agents", PREFLIGHT_AGENT))
    relative = table.get(f"system_prompt_file_{toolchain_name}") or table["system_prompt_file"]
    text: str = (project_config.PACKAGE_DIR / relative).read_text(encoding="utf-8")
    return text.removesuffix("\n")


def fill_preflight_slots(text: str, toolchain: Toolchain) -> str:
    """`text` with the preflight prompt's slots filled: `{{working_dir}}`, `{{report_files_rule}}`
    and the toolchain's `{{timeout_sentence}}`. Plain token replacement, never `str.format`."""
    for name, value in (
        ("working_dir", WORKING_DIR),
        ("report_files_rule", REPORT_FILES_RULE),
        ("timeout_sentence", toolchain.timeout_sentence),
    ):
        text = text.replace("{{" + name + "}}", value)
    return text


TEST_PREFLIGHT_PROMPT = fill_preflight_slots(preflight_template(MAVEN.name), MAVEN)
#: The one task the runner sends it.
PREFLIGHT_TASK = (
    f"Measure the test baseline of the workspace at {WORKING_DIR} now, before any change is made. "
    "Run the existing tests once and report the command, the counts and what the test report files "
    "cannot say. Do not modify any file."
)

#: The Node preflight installs each repository's own dependencies before it measures - a Node
#: repository runs no test before `npm ci` writes its `node_modules`, and no npm snapshot exists
#: (the Maven preflight resolves offline from the run's snapshot and installs nothing). It builds
#: before it measures: a yarn workspace's suites fail with `Cannot find module` while a private
#: shared library has no `dist/`. The prompt names test commands, so it carries the toolchain's
#: bounded-command sentence (`NODE.timeout_sentence`). It uses the image's own `yarn`: `corepack
#: enable` cannot write the read-only image - the words of `toolchain.NODE_YARN_SENTENCE`,
#: shortened to fit the prompt's word cap.
NODE_TEST_PREFLIGHT_PROMPT = fill_preflight_slots(preflight_template(NODE.name), NODE)
#: Where a plain `jest` test script is asked to write its JSON result, relative
#: to the repository - inside `node_modules`, which the install wrote, so the file is in no patch
#: and changes no tracked file. Read by `parse_jest_json_reports`.
JEST_JSON_REPORT = "node_modules/.aa-preflight-jest.json"
#: How a Node test run leaves a report file whatever the repository's test script reports
#: to: a repository with a reporter script runs that one; a plain `jest` takes its own `--json`
#: (no dependency of the repository); `node --test` takes its own JUnit reporter (the flags are
#: read from `NODE_OPTIONS`, not after the test files); any other script (a workspace fan-out, a
#: TAP-only runner) has no general command-line way and is left as it is. In the task, not the
#: system prompt: that one is cached and at its word cap.
NODE_REPORT_SENTENCE = (
    "Make each test run leave a report file: when `package.json` has a `test:junit` or "
    "`test:xunit` script, run that one instead (`mkdir -p test/results` first); else, when the "
    "test script is one plain `jest` command, add jest's own "
    f"`--json --outputFile={JEST_JSON_REPORT}` (after `--` with npm); else, when it is "
    "`node --test`, prefix it with `NODE_OPTIONS='--test-reporter=junit "
    "--test-reporter-destination=test/results/junit.xml'`. Run any other script as it is."
)
#: The Node preflight's one task: it installs, builds first, and asks for a report file.
NODE_PREFLIGHT_TASK = (
    f"Measure the test baseline of the workspace at {WORKING_DIR} now, before any change is made. "
    "Install each repository's own dependencies inside its directory, run its `build` script when it "
    "has one, run its tests once and report the commands, the counts and what the test report files "
    f"cannot say. {NODE_REPORT_SENTENCE} Do not modify any tracked file; `node_modules`, the "
    "build output and the test report are the only things you may write."
)


def preflight_prompt(toolchain: Toolchain) -> str:
    """The preflight agent's system prompt for `toolchain`: `TEST_PREFLIGHT_PROMPT` for Maven, byte for
    byte; `NODE_TEST_PREFLIGHT_PROMPT` for Node."""
    return TEST_PREFLIGHT_PROMPT if toolchain.name == MAVEN.name else NODE_TEST_PREFLIGHT_PROMPT


def preflight_task(toolchain: Toolchain) -> str:
    """The one task the runner sends for `toolchain`: `PREFLIGHT_TASK` for Maven, byte for byte."""
    return PREFLIGHT_TASK if toolchain.name == MAVEN.name else NODE_PREFLIGHT_TASK


Outcome = Literal["pass", "fail"]
#: Where a baseline or a classification read its outcomes: the workspace's surefire reports, its
#: JUnit XML reports (a Node toolchain), the agent's own report, or nothing.
Source = Literal["surefire", "junit", "report", "none"]

# --- the agent's report ---------------------------------------------------------------------------


class FailingTest(BaseModel):
    """One failing test as the preflight agent saw it: `Class#method` and the first line of its error."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    test: str
    error: str = ""


def _scalar_text(value: Any) -> str:
    """A property value as a build reads it: a boolean in lower case, anything else as text."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return "" if value is None else str(value)


class BuildRecipe(BaseModel):
    """The build and test command of one repository."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    repository: str
    command: str = ""
    properties: dict[str, str] = Field(default_factory=dict)
    observed: str = ""

    @field_validator("properties", mode="before")
    @classmethod
    def _as_text(cls, v: Any) -> Any:
        if v is None:
            return {}
        if isinstance(v, Mapping):
            return {str(name): _scalar_text(value) for name, value in v.items()}
        return v

    @field_validator("command", "observed", mode="before")
    @classmethod
    def _absent_is_blank(cls, v: Any) -> Any:
        return "" if v is None else v


#: Kept out of the class docstring, which is the description every output tool that holds the
#: model carries; what follows is for a reader of this file.
#: What the preflight agent reports after running the workspace's tests once, changing nothing.
#:
#: The surefire reports on disk are the authority when they exist (`parse_surefire`); this is what the
#: agent *said*, kept for the command it ran and as the fallback for a build that writes no XML.
#: `did_not_finish` is set only when the agent could not run the tests at all, in which case the
#: counts say nothing.
class PreflightReport(BaseModel):
    """What the preflight agent reports after running the workspace's tests once, changing nothing."""

    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    command: str = ""
    tests_passed: int = 0
    tests_failed: int = 0
    # The report files are parsed; the list is for what they cannot say.
    failures: list[FailingTest] = Field(
        default_factory=list,
        description=(
            "Leave this empty for every module or repository whose run wrote a test report file "
            "(surefire or JUnit XML): those are parsed, not read from here. List only the failing "
            "tests of one that wrote no report file, each by its full id."
        ),
    )
    # A module whose tests never ran because it did not compile; named here so the baseline holds
    # it even when the agent also names it inside `command`.
    modules_not_compiling: list[str] = Field(
        default_factory=list,
        description=(
            "Every module (its directory, relative to the workspace) whose sources or tests did not "
            "compile, so its tests never ran. Name each one here, not only in `command`; empty when "
            "every module compiled."
        ),
    )
    did_not_finish: str | None = Field(
        default=None,
        description=(
            "Leave this null. Set it only if you could not run the tests at all - then give the "
            "reason in one line, and expect every other field to be read as saying nothing."
        ),
    )
    # Published for the run's other sessions and the gate (`recipe_document`).
    recipes: list[BuildRecipe] = Field(
        default_factory=list,
        description=(
            "Per repository (`.` or `scratch/<repo>`): the command that ran its tests, the "
            "`-D` properties it needed, and in `observed` what failed without them."
        ),
    )

    @field_validator("failures", "modules_not_compiling", "recipes", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        return absent_list_is_empty(v)


def module_names(names: Iterable[Any]) -> list[str]:
    """Module directories as the baseline keeps them: quotes, backticks and a trailing `/`
    dropped, blanks and repeats removed, sorted."""
    cleaned = {str(name).strip().strip("`'\"").strip().strip("/") for name in names or ()}
    return sorted(name for name in cleaned if name)


# --- surefire -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SurefireCase:
    """One `<testcase>`: its id, whether it passed, and the first line of its failure or error."""

    test: str
    outcome: Outcome
    error: str = ""


def _parse_xml(path: Path) -> Any:
    """The report's root element, through `defusedxml` (entity declarations are refused) and
    behind the size cap."""
    if path.stat().st_size > SUREFIRE_MAX_BYTES:
        raise ValueError(f"{path.name} is larger than {SUREFIRE_MAX_BYTES} bytes")
    from defusedxml import ElementTree as ET

    return ET.parse(path).getroot()


def _parsed_or_none(report: Path, newer_than: float | None) -> Any:
    """The report's root, or `None` for one older than `newer_than`, too large or unreadable - one bad
    file is skipped, never fatal to the baseline."""
    try:
        if newer_than is not None and report.stat().st_mtime <= newer_than:
            return None
        return _parse_xml(report)
    except Exception:  # noqa: BLE001 - see the docstring
        return None


def _first_line(text: str | None) -> str:
    for line in (text or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


def parse_surefire(workspace: Path, *, newer_than: float | None = None) -> dict[str, SurefireCase]:
    """Read every surefire report under `workspace` into `{"Class#method": SurefireCase}`.

    `newer_than` (a POSIX timestamp) keeps only reports written after that instant, so the
    classification reads the final build's reports and not the preflight's leftovers for a module the
    final build did not touch. A report that does not parse, or is too large, is skipped: one bad file
    must not lose the baseline. Later files win on a duplicate id (two modules rarely share a class).
    """
    cases: dict[str, SurefireCase] = {}
    if not workspace.is_dir():
        return cases
    for report in sorted(workspace.glob(SUREFIRE_GLOB)):
        root = _parsed_or_none(report, newer_than)
        if root is None:
            continue
        for case in root.iter("testcase"):
            name = f"{case.get('classname')}#{case.get('name')}"
            failure = next(
                (child for tag in ("failure", "error") for child in case.iter(tag)), None
            )
            if failure is None:
                cases[name] = SurefireCase(name, "pass")
            else:
                message = _first_line(failure.get("message")) or _first_line(failure.text)
                cases[name] = SurefireCase(name, "fail", message)
    return cases


# --- the toolchain's reports ----------------------------------------------------------------------

#: `#`, `|`, `,` and line breaks become a space in a Node id component: the journal splits
#: `REPAIRED_TEST` lines on commas and the Maven ids on `#`. The twin of `autonomous_agent.harness.node_gate`'s
#: `_SEPARATORS` / `test_id`, re-spelled here because the product never imports the harness.
_NODE_SEPARATORS = re.compile(r"[#|,\r\n]")
_SPACES = re.compile(r"\s+")
#: The directory a report under it is never read from: a vendored package carries its own fixtures.
_PRUNED_DIR = "node_modules"
#: The directory a story's own clones sit under; a report below `scratch/<repo>/` belongs to `<repo>`.
SCRATCH_DIR: str = project_config.default("guardrails.scratch_dir")


def _clean(text: str) -> str:
    return _SPACES.sub(" ", _NODE_SEPARATORS.sub(" ", text)).strip()


def _node_id(repo: str, suite: str, name: str) -> str:
    """`<repo>::<suite>::<name>`, suite and name sanitised."""
    return f"{repo}::{_clean(suite)}::{_clean(name)}"


def _repo_of(workspace: Path, report: Path) -> str:
    """The repository a report belongs to: its top-level directory under the workspace. Arm X's workspace
    is the trial root - the start repository is the directory named after
    it and every peer's clone is `scratch/<repo>/`, side by side - so `scratch/<repo>/...` -> `<repo>`,
    `<start_repo>/...` -> `<start_repo>`, and a report directly under `scratch/` names that directory
    (it sits in no repository). Only a report at the workspace root itself, with no directory above it,
    falls back to the workspace's own name."""
    parts = report.relative_to(workspace).parts
    if len(parts) > 2 and parts[0] == SCRATCH_DIR:
        return parts[1]
    if len(parts) > 1:
        return parts[0]
    return workspace.name


def _local(tag: Any) -> str:
    """An element's local name, with the `{namespace}` prefix ElementTree attaches removed."""
    return str(tag).rsplit("}", 1)[-1]


def _suite_of(case: Any, parents: Mapping[Any, Any], report: Path) -> str:
    """`testcase@classname`, else the nearest enclosing `testsuite@name`, else the report's stem."""
    classname = (case.get("classname") or "").strip()
    if classname:
        return str(classname)
    node = parents.get(case)
    while node is not None:
        if _local(node.tag) == "testsuite" and (node.get("name") or "").strip():
            return str(node.get("name")).strip()
        node = parents.get(node)
    return report.stem


def _junit_reports(workspace: Path, globs: Iterable[str]) -> list[Path]:
    """Every report file one of `globs` names under `workspace`, once each, sorted, never under
    `node_modules/`."""
    found = {
        report
        for pattern in globs
        for report in workspace.glob(pattern)
        if report.is_file() and _PRUNED_DIR not in report.relative_to(workspace).parts
    }
    return sorted(found)


def parse_junit_reports(
    workspace: Path, globs: Iterable[str], *, newer_than: float | None = None
) -> dict[str, SurefireCase]:
    """Read every JUnit XML report `globs` name under `workspace` into `{"<repo>::<suite>::<name>":
    SurefireCase}` - the same shape as `parse_surefire`, in the Node id shape.

    The one rule `autonomous_agent.harness.node_gate.parse_junit` applies (its twin on the product side): a
    `<testcase>` with a `<failure>`/`<error>` child is `fail` with the first message line, one with a
    `<skipped>` child is omitted, anything else is `pass`; a repeated id stays `fail` once any
    occurrence failed. `newer_than`, the size cap and the skip of a malformed file are
    `_parsed_or_none`'s, as for surefire.
    """
    cases: dict[str, SurefireCase] = {}
    if not workspace.is_dir():
        return cases
    for report in _junit_reports(workspace, globs):
        root = _parsed_or_none(report, newer_than)
        if root is None:
            continue
        repo = _repo_of(workspace, report)
        parents = {child: parent for parent in root.iter() for child in parent}
        for case in root.iter():
            if _local(case.tag) != "testcase":
                continue
            name = (case.get("name") or "").strip()
            if not name:
                continue
            test = _node_id(repo, _suite_of(case, parents, report), name)
            children = {_local(child.tag): child for child in case}
            failure = children.get("failure", children.get("error"))
            if failure is not None:
                message = _first_line(failure.get("message")) or _first_line(failure.text)
                cases[test] = SurefireCase(test, "fail", message)
            elif "skipped" not in children:
                cases.setdefault(test, SurefireCase(test, "pass"))  # an earlier `fail` stays
    return cases


#: A jest JSON result larger than this is skipped unread (it can carry a coverage map).
JEST_JSON_MAX_BYTES = 50_000_000
#: The name of a test file jest could not run (no assertion ran): one failing case per file.
JEST_SUITE_FAILED = "Test suite failed to run"
#: What joins a jest test's ancestor titles and its own.
_JEST_PATH_SEPARATOR = " › "


def jest_json_reports(workspace: Path, *, newer_than: float | None = None) -> list[Path]:
    """The jest JSON results (`JEST_JSON_REPORT`) of the repositories under `workspace` - the
    workspace itself, each directory under it and each under `scratch/` - sorted, only those
    written after `newer_than`. Named paths, never a walk through `node_modules`."""
    found: set[Path] = set()
    if not workspace.is_dir():
        return []
    for pattern in (
        JEST_JSON_REPORT,
        f"*/{JEST_JSON_REPORT}",
        f"{SCRATCH_DIR}/*/{JEST_JSON_REPORT}",
    ):
        for report in workspace.glob(pattern):
            try:
                if newer_than is None or report.stat().st_mtime > newer_than:
                    found.add(report)
            except OSError:
                continue
    return sorted(found)


def _jest_file(name: str, repo_dir: Path, repo: str) -> str:
    """A test file's name from a jest result, relative to its repository: the absolute path without
    the repository's own prefix, else what follows the repository's directory name in it (a result
    written where the tree was mounted elsewhere), else unchanged."""
    for root in (str(repo_dir.resolve()), str(repo_dir)):
        prefix = root.rstrip("/") + "/"
        if name.startswith(prefix):
            return name[len(prefix) :]
    _, mark, rest = name.partition(f"/{repo}/")
    return rest if mark and rest else name


def parse_jest_json_reports(
    workspace: Path, *, newer_than: float | None = None
) -> dict[str, SurefireCase]:
    """Read every repository's jest JSON result (`jest_json_reports`) into `{"<repo>::<test file>::
    <ancestors › title>": SurefireCase}` - `parse_junit_reports`' shape for a run whose
    repository configures no JUnit reporter, written by jest's own `--json --outputFile`.

    The rule `autonomous_agent.harness.node_gate.parse_jest_json` applies (its twin on the product side): an
    assertion that `passed` is `pass`, one that `failed` is `fail` with the first line of its first
    failure message, every other status is omitted; a file that `failed` without one assertion
    could not be run and is one `fail` named `JEST_SUITE_FAILED`. A result that is too large, does
    not parse or is not in that shape is skipped, never an exception.
    """
    cases: dict[str, SurefireCase] = {}
    for report in jest_json_reports(workspace, newer_than=newer_than):
        try:
            if report.stat().st_size > JEST_JSON_MAX_BYTES:
                continue
            loaded = json.loads(report.read_text(encoding="utf-8"))
        except OSError, ValueError:
            continue
        files = loaded.get("testResults") if isinstance(loaded, dict) else None
        if not isinstance(files, list):
            continue
        repo_dir = report.parent.parent  # <repo>/node_modules/<file>
        repo = repo_dir.name if repo_dir.resolve() != workspace.resolve() else workspace.name
        for entry in files:
            if not isinstance(entry, dict):
                continue
            suite = _jest_file(str(entry.get("name") or "jest"), repo_dir, repo)
            assertions = entry.get("assertionResults")
            assertions = assertions if isinstance(assertions, list) else []
            for assertion in assertions:
                if not isinstance(assertion, dict):
                    continue
                status = assertion.get("status")
                if status not in ("passed", "failed"):
                    continue
                ancestors = assertion.get("ancestorTitles")
                parts = [str(a) for a in ancestors] if isinstance(ancestors, list) else []
                parts.append(str(assertion.get("title") or ""))
                name = _JEST_PATH_SEPARATOR.join(part for part in parts if part.strip())
                if not name:
                    continue
                test = _node_id(repo, suite, name)
                if status == "failed":
                    messages = assertion.get("failureMessages")
                    first = messages[0] if isinstance(messages, list) and messages else ""
                    cases[test] = SurefireCase(test, "fail", _first_line(str(first)))
                else:
                    cases.setdefault(test, SurefireCase(test, "pass"))  # an earlier `fail` stays
            if not assertions and entry.get("status") == "failed":
                test = _node_id(repo, suite, JEST_SUITE_FAILED)
                cases[test] = SurefireCase(
                    test, "fail", _first_line(str(entry.get("message") or ""))
                )
    return cases


def parse_reports(
    workspace: Path, toolchain: Toolchain, *, newer_than: float | None = None
) -> dict[str, SurefireCase]:
    """The toolchain's test reports under `workspace`, in `parse_surefire`'s shape.

    `MAVEN` is `parse_surefire` exactly (`Class#method` ids from the surefire reports); any other
    toolchain is `parse_junit_reports` under its `report_globs` (`<repo>::<suite>::<name>` ids). The
    preflight and the integration pass take this partially applied as their `parse`.

    A repository no JUnit file speaks for is read from its jest JSON result when its run
    wrote one (`parse_jest_json_reports`) - one id shape per repository, the JUnit file's first.
    """
    if toolchain.name == MAVEN.name:
        return parse_surefire(workspace, newer_than=newer_than)
    cases = parse_junit_reports(workspace, toolchain.report_globs, newer_than=newer_than)
    spoken_for = {test.split("::", 1)[0] for test in cases}
    for test, case in parse_jest_json_reports(workspace, newer_than=newer_than).items():
        if test.split("::", 1)[0] not in spoken_for:
            cases[test] = case
    return cases


def report_source(cases: Mapping[str, SurefireCase]) -> Source:
    """The `Source` word for a non-empty set of parsed cases: `junit` when every id is in the Node
    shape (`::`, which no Maven id carries), else `surefire`."""
    return "junit" if cases and all("::" in test for test in cases) else "surefire"


def _surefire_reports(workspace: Path, newer_than: float | None) -> list[Path]:
    """The surefire report files under `workspace` written after `newer_than`, sorted - the
    files `parse_surefire` reads, unparsed. Never raises."""
    found: list[Path] = []
    try:
        if not workspace.is_dir():
            return found
        for report in sorted(workspace.glob(SUREFIRE_GLOB)):
            try:
                if newer_than is None or report.stat().st_mtime > newer_than:
                    found.append(report)
            except OSError:
                continue
    except OSError:
        return found
    return found


def measured_repositories(
    workspace: Path, cases: Mapping[str, Any], *, newer_than: float | None = None
) -> list[str] | None:
    """The repositories `cases` hold a test report for, sorted: the repository a
    `<repo>::<suite>::<name>` id names, and for ids that name none the repository (`_repo_of`) of
    each surefire report file under `workspace` written after `newer_than`. `None` - not known,
    which is not an empty list - without cases, or when an id names no repository and no report
    file stands behind it (cases a session parsed on a tree of its own). Never raises."""
    if not cases:
        return None
    named = {str(test).split("::", 1)[0] for test in cases if "::" in str(test)}
    if all("::" in str(test) for test in cases):
        return sorted(named)
    try:
        from_files = {
            _repo_of(workspace, report) for report in _surefire_reports(workspace, newer_than)
        }
    except Exception:  # noqa: BLE001 - see the docstring
        return None
    return sorted(named | from_files) if from_files else None


def named_repository(path: Any, start: str | None = None) -> str | None:
    """The repository a path of the workspace names, in `_repo_of`'s reading: `scratch/<repo>/…`
    is `<repo>`, `<dir>/…` is `<dir>`, and the workspace itself (`.`, the working directory) is
    `start`. `None` for a path outside the workspace or one that names nothing."""
    text = str(path or "").strip(_KEY_STRIP)
    if text == WORKING_DIR or text.startswith(f"{WORKING_DIR}/"):
        text = "." + text[len(WORKING_DIR) :]
    if not text or text.startswith(("/", "..", "~")):
        return None
    parts = [part for part in text.split("/") if part and part != "."]
    if not parts:
        return start
    if parts[0] == SCRATCH_DIR:
        return parts[1] if len(parts) > 1 else None
    return parts[0]


def reported_repositories(
    report: Any, start: str | None, suites: Mapping[str, Any] | None = None
) -> list[str]:
    """The repositories the preflight agent's own report speaks for, sorted: the ones its
    failing ids name (`<repo>::…`), its modules that did not compile sit in, its recipes are
    for, and the directories of `suites` - the suite runs the harness timed. `start` stands for
    the workspace itself. Never raises."""
    try:
        named: list[Any] = [*(suites or {})]
        if isinstance(report, PreflightReport):
            named += [f.test.split("::", 1)[0] for f in report.failures if "::" in f.test]
            named += list(report.modules_not_compiling)
            named += [recipe.repository for recipe in report.recipes]
        found = {named_repository(name, start) for name in named}
        return sorted(repo for repo in found if repo)
    except Exception:  # noqa: BLE001 - see the docstring
        return []


def surefire_repositories(
    workspace: Path, wanted: Collection[str], *, newer_than: float | None = None
) -> dict[str, str]:
    """The repository (`_repo_of`) of each `Class#method` id of `wanted` a surefire report file
    under `workspace` holds - the later file's on a duplicate id, as `parse_surefire` reads them.
    An id no file holds is absent."""
    found: dict[str, str] = {}
    if not wanted:
        return found
    for report in _surefire_reports(workspace, newer_than):
        root = _parsed_or_none(report, None)
        if root is None:
            continue
        repo = _repo_of(workspace, report)
        for case in root.iter("testcase"):
            name = f"{case.get('classname')}#{case.get('name')}"
            if name in wanted:
                found[name] = repo
    return found


# --- the parsed cases a session publishes, and the ids an agent reports ---------------------------

#: The file a preflight session leaves in its agent directory, beside `output.json`: the cases its
#: own report files hold, parsed in the session (`publish_cases`) before its tree is gone. The
#: orchestrating side reads it (`read_cases`) when its own workspace holds no report file - the
#: backend whose sessions build on a tree of their own.
BASELINE_CASES_FILE = "baseline_cases.json"
#: The session's event for it, and the runner's finding for reported ids it refused.
PHASE_CASES_PUBLISHED = "cases_published"
PHASE_IDS_DROPPED = "ids_dropped"
#: How many refused ids the finding and the note spell out; the count is always whole.
DROPPED_SHOWN = 50
#: Where the runner's cases came from, on the `done` event.
CasesFrom = Literal["workspace", "session", "none"]


def write_cases(
    path: Path, cases: Mapping[str, SurefireCase], repositories: Sequence[str] | None = None
) -> None:
    """`cases` as the session's file: the failing cases with their first error lines, the passing
    ids, and the two counts - written beside and renamed (`write_text_atomic`). `repositories`
    (`measured_repositories`, known only where the report files are) is written when given."""
    failed = sorted((c for c in cases.values() if c.outcome == "fail"), key=lambda c: c.test)
    document: dict[str, Any] = {
        "version": 1,
        "source": report_source(cases) if cases else "none",
        "total": len(cases),
        "failed_count": len(failed),
        "failed": [{"test": c.test, "error": c.error} for c in failed],
        "passed": sorted(t for t, c in cases.items() if c.outcome == "pass"),
    }
    if repositories is not None:
        document["repositories"] = sorted({str(name) for name in repositories})
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps(document, indent=1) + "\n")


def read_cases(path: Path) -> dict[str, SurefireCase]:
    """The cases of a session's file in `parse_reports`' shape; `{}` for a file that is absent,
    unreadable or not in `write_cases`' shape. Never raises."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        failed = document["failed"]
        passed = document["passed"]
        if not isinstance(failed, list) or not isinstance(passed, list):
            return {}
        cases = {str(t): SurefireCase(str(t), "pass") for t in passed}
        for entry in failed:
            test = str(entry["test"])
            cases[test] = SurefireCase(test, "fail", str(entry.get("error") or ""))
        return cases
    except Exception:  # noqa: BLE001 - see the docstring
        return {}


def read_repositories(path: Path) -> list[str] | None:
    """The repositories a session's file says it holds a report for; `None` for a file that is
    absent, unreadable or carries no such list. Never raises."""
    try:
        listed = json.loads(Path(path).read_text(encoding="utf-8")).get("repositories")
        if not isinstance(listed, list):
            return None
        return sorted({str(name) for name in listed if str(name).strip()})
    except Exception:  # noqa: BLE001 - see the docstring
        return None


def publish_cases(
    agent_dir: Path, workspace: Path, toolchain: Toolchain, *, newer_than: float | None = None
) -> dict[str, Any]:
    """The session's half: parse the report files under `workspace` with the product's parser and,
    when there are any, write them to `agent_dir/baseline_cases.json`. The record for the
    `test_preflight`/`cases_published` event: `total`, `failed`, `published`, `jest_json_files`
    under a Node toolchain, and `error` when the parse or the write failed. Never raises: the launch's output is not this function's to lose.
    """
    try:
        cases = parse_reports(Path(workspace), toolchain, newer_than=newer_than)
        # How many runner JSON results the run wrote, so a reader can tell whether
        # the command-line report was asked for (a Node toolchain only).
        kinds: dict[str, Any] = (
            {}
            if toolchain.name == MAVEN.name
            else {"jest_json_files": len(jest_json_reports(Path(workspace), newer_than=newer_than))}
        )
        if not cases:
            return {"total": 0, "failed": 0, "published": False, **kinds}
        write_cases(
            Path(agent_dir) / BASELINE_CASES_FILE,
            cases,
            measured_repositories(Path(workspace), cases, newer_than=newer_than),
        )
        failed = sum(1 for c in cases.values() if c.outcome == "fail")
        return {"total": len(cases), "failed": failed, "published": True, **kinds}
    except Exception as exc:  # noqa: BLE001 - see the docstring
        return {
            "total": 0,
            "failed": 0,
            "published": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


# --- the build recipe -----------------------------------------------------------------------------

#: The ledger's key for the published recipe: `recipe_document`'s document.
BUILD_RECIPE_KEY = "build_recipe"
#: The run directory's file, read by the gate.
BUILD_RECIPE_FILE = "build_recipe.json"
#: The event that says a recipe was published, or could not be.
PHASE_RECIPE = "recipe"
#: What a published property's name and value are made of; anything else is dropped.
PROPERTY_NAME = re.compile(r"[A-Za-z0-9_.:-]+")
PROPERTY_VALUE = re.compile(r"[A-Za-z0-9_.:/+=,-]*")
#: Properties the gate decides itself - where its repository cache is, and that the tests run:
#: never published, whatever a session reported.
RESERVED_PROPERTIES = frozenset({"maven.repo.local", "skipTests", "maven.test.skip"})
#: The heading of the block a Developer child and the integration pass are handed.
RECIPE_BLOCK_HEADING = "## Build recipe"
#: How much of a dropped property's name the page and the event spell out.
_DROPPED_NAME_MAX = 80
_KEY_STRIP = "`'\" \t\r\n"
#: Why a property was dropped, when it is not its characters: `{"why": WHY_RESERVED}`.
WHY_RESERVED = "reserved"
#: A reserved property as a command line spells it, with the space before it.
_RESERVED_ARGUMENT = re.compile(
    r"(?:^|\s+)-D(?:"
    + "|".join(re.escape(name) for name in sorted(RESERVED_PROPERTIES))
    + r")(?:=(?:\"[^\"]*\"|'[^']*'|\S*))?(?=\s|$)"
)


def build_recipe_on(switch: bool | None = None) -> bool:
    """Whether the preflight publishes a build recipe: `switch` when the caller states it, else
    `Settings.build_recipe` of this process's environment, else the project file's default when
    the settings cannot be read. Never raises."""
    if switch is not None:
        return switch
    try:
        return bool(Settings.from_env().build_recipe)
    except Exception:  # noqa: BLE001 - an unreadable configuration must not cost the measurement
        return bool(DEFAULT_BUILD_RECIPE)


def _one_line(text: Any) -> str:
    return " ".join(str(text or "").split())


def _shown(text: str) -> str:
    """`text` as it stands inside a code span: no backtick."""
    return text.replace("`", "'")


def _arguments(properties: Mapping[str, Any]) -> list[str]:
    return [f"`-D{name}={value}`" for name, value in sorted(properties.items())]


def recipe_document(
    recipes: Iterable[Any] | None,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """The reported recipes as the run publishes them, and the properties left out.

    The document is `{"repositories": {<key>: {"command", "properties", "observed"}}}`: one
    entry per reported repository that has a key and a command (`.` for the repository the run
    started in, else its path without a trailing `/`), command and observation on one line, the
    properties by name. A property whose name or value is outside `PROPERTY_NAME` /
    `PROPERTY_VALUE` is not in the document; it is one `{"repository", "name"}` of the second
    value. A property of `RESERVED_PROPERTIES` is in neither the properties nor the command; it
    is one `{"repository", "name", "why": "reserved"}`. Never raises."""
    repositories: dict[str, Any] = {}
    dropped: list[dict[str, str]] = []
    for recipe in recipes or []:
        named = str(getattr(recipe, "repository", "") or "").strip(_KEY_STRIP)
        key = "." if named in (".", "./") else named.rstrip("/")
        command = _one_line(getattr(recipe, "command", ""))
        if not key or not command:
            continue
        reported = getattr(recipe, "properties", None)
        pairs = (
            {str(n): str(v) for n, v in reported.items()} if isinstance(reported, Mapping) else {}
        )
        kept: dict[str, str] = {}
        reserved = {name for name in pairs if name in RESERVED_PROPERTIES}
        reserved |= {
            name
            for found in _RESERVED_ARGUMENT.findall(command)
            for name in RESERVED_PROPERTIES
            if found.split("=", 1)[0].strip() == f"-D{name}"
        }
        command = _one_line(_RESERVED_ARGUMENT.sub("", command))
        if not command:
            continue
        for name, value in sorted(pairs.items()):
            if name in reserved:
                continue
            if PROPERTY_NAME.fullmatch(name) and PROPERTY_VALUE.fullmatch(value) is not None:
                kept[name] = value
            else:
                dropped.append({"repository": key, "name": _one_line(name)[:_DROPPED_NAME_MAX]})
        dropped += [
            {"repository": key, "name": name, "why": WHY_RESERVED} for name in sorted(reserved)
        ]
        repositories[key] = {
            "command": command,
            "properties": kept,
            "observed": _one_line(getattr(recipe, "observed", "")),
        }
    return {"repositories": {key: repositories[key] for key in sorted(repositories)}}, dropped


def _recipe_entries(record: Any) -> dict[str, Mapping[str, Any]]:
    """The repositories of a published record that have a command; `{}` for anything else."""
    repositories = record.get("repositories") if isinstance(record, Mapping) else None
    if not isinstance(repositories, Mapping):
        return {}
    return {
        str(key): entry
        for key, entry in repositories.items()
        if isinstance(entry, Mapping) and entry.get("command")
    }


def recipe_page(
    document: Mapping[str, Any],
    dropped: Sequence[Mapping[str, str]] = (),
    libraries: Sequence[Mapping[str, Any]] = (),
) -> str:
    """The page under `shared/`: per repository the command, its properties, what was observed
    without them, and the name of each property that was dropped - the reserved ones apart.
    Each of `libraries` - a `build`/`estate_libraries` record of the session - is one line at
    the end."""
    parts = [
        "# Build recipe (preflight)",
        "",
        (
            "The command the test preflight built and tested each repository with, and the `-D` "
            "properties that command needed."
        ),
    ]
    for key, entry in _recipe_entries(document).items():
        properties = entry.get("properties") or {}
        parts += [
            "",
            f"## `{_shown(key)}`",
            "",
            f"- Command: `{_shown(str(entry.get('command') or ''))}`",
            f"- Properties: {', '.join(_arguments(properties)) or 'none'}",
        ]
        if entry.get("observed"):
            parts.append(f"- Observed without them: {entry['observed']}")
        mine = [d for d in dropped if d.get("repository") == key]
        names = [f"`{_shown(d['name'])}`" for d in mine if d.get("why") != WHY_RESERVED]
        if names:
            parts.append(
                "- Dropped, not passed on (a name or a value outside the allowed characters): "
                + ", ".join(names)
            )
        own = [f"`{_shown(d['name'])}`" for d in mine if d.get("why") == WHY_RESERVED]
        if own:
            parts.append(
                "- Dropped, not passed on (the gate sets these itself; each session keeps its "
                "own): " + ", ".join(own)
            )
    if libraries:
        parts += ["", *(estate_libraries.page_line(record) for record in libraries)]
    return "\n".join(parts).rstrip() + "\n"


def recipe_block(record: Any) -> dict[str, Any] | None:
    """The one content block a Developer child and the integration pass are handed: per
    repository the command and its properties. `None` without a published recipe. Never raises.
    """
    try:
        entries = _recipe_entries(record)
        if not entries:
            return None
        lines = [
            RECIPE_BLOCK_HEADING,
            "",
            (
                "The test preflight built and tested these repositories with the commands below. "
                "Start from them, with their properties, narrowed to what you run. More on "
                f"`{SHARED_PATHS.build_recipe}` (`shared_read`)."
            ),
            "",
        ]
        for key, entry in entries.items():
            line = f"- `{_shown(key)}`: `{_shown(str(entry['command']))}`"
            arguments = _arguments(entry.get("properties") or {})
            if arguments:
                line += f" - properties: {' '.join(arguments)}"
            lines.append(line)
        return {"text": "\n".join(lines)}
    except Exception:  # noqa: BLE001 - see the docstring
        return None


#: Why a reported id was refused.
WHY_NOT_AN_ID = "not a test id"
WHY_NO_PACKAGE = "no package"
WHY_NO_REPO = "no repository or suite"
WHY_NOT_IN_FILES = "in no report file"
WHY_PASSED = "the report files say it passed"
#: The entry names a module, not a test; it is kept in `modules_not_compiling`.
WHY_MODULE = "a module, moved to modules_not_compiling"
#: The runner's event for entries moved to the module list.
PHASE_MODULES_MOVED = "modules_moved"
#: The refusals of an id's shape - the only ones a module's name can be behind.
_SHAPE_REFUSALS = frozenset({WHY_NOT_AN_ID, WHY_NO_PACKAGE, WHY_NO_REPO})


def _shape_refusal(test: str, toolchain: Toolchain) -> str | None:
    """Why `test` is not an id of `toolchain`'s shape, or `None`. Maven: `package.Class#method` -
    a class, a `#`, a method, and the package the report files' ids always carry. Any other
    toolchain: `<repo>::<suite>::<name>`, all three parts."""
    if toolchain.name == MAVEN.name:
        cls, mark, method = test.partition("#")
        if not mark or not cls.strip() or not method.strip() or any(c.isspace() for c in cls):
            return WHY_NOT_AN_ID
        return None if "." in cls.strip(".") else WHY_NO_PACKAGE
    parts = [part.strip() for part in test.split("::")]
    return None if len(parts) >= 3 and all(parts[:2]) and any(parts[2:]) else WHY_NO_REPO


def validate_reported(
    failures: Iterable[FailingTest], cases: Mapping[str, SurefireCase], toolchain: Toolchain
) -> tuple[list[FailingTest], list[dict[str, str]]]:
    """Which reported failing tests enter the baseline, and which are refused and why.

    An id not in the toolchain's shape - no package or repository where the report files' ids carry
    one, or no test id at all (a module's name with a remark) - is refused. With report files
    (`cases`) the files are the authority: an id they hold as failing is theirs already (neither
    added nor refused), one they hold as passing or do not hold is refused - except, under a
    toolchain whose ids name their repository, an id of a repository no report file speaks for,
    which is what the files cannot say and is accepted. Without report files a well-shaped id is
    accepted. Blank ids are skipped; repeats count once; order is the report's."""
    accepted: list[FailingTest] = []
    dropped: list[dict[str, str]] = []
    seen: set[str] = set()
    by_repo = toolchain.name != MAVEN.name
    repos = {test.split("::", 1)[0] for test in cases} if by_repo else set()
    for failure in failures:
        test = failure.test.strip()
        if not test or test in seen:
            continue
        seen.add(test)
        why = _shape_refusal(test, toolchain)
        if why is None and cases:
            held = cases.get(test)
            if held is not None and held.outcome == "fail":
                continue
            if held is not None:
                why = WHY_PASSED
            elif not by_repo or test.split("::", 1)[0] in repos:
                why = WHY_NOT_IN_FILES
        if why is None:
            accepted.append(FailingTest(test=test, error=failure.error))
        else:
            dropped.append({"test": test, "why": why})
    return accepted, dropped


def module_entries(
    dropped: Iterable[Mapping[str, str]], workspace: Path
) -> tuple[list[dict[str, str]], list[str]]:
    """Which refused entries name a module instead of a test: `dropped` with those marked
    `WHY_MODULE`, and the modules they name, sorted, once each.

    A report-only baseline can carry such an entry (`<module> (module did not compile; tests not
    run)`) among the failures while the module list is empty; refused, the module would be in no
    list and its failure would read as the change's. An entry
    is a module's when its shape was refused and its first word is a directory of `workspace`
    (`_module_of`); anything else stays refused as it was. The input is not rewritten."""
    rest: list[dict[str, str]] = []
    modules: set[str] = set()
    for entry in dropped:
        module = (
            _module_of(str(entry.get("test") or ""), workspace)
            if entry.get("why") in _SHAPE_REFUSALS
            else None
        )
        if module is None:
            rest.append(dict(entry))
        else:
            modules.add(module)
            rest.append({**entry, "why": WHY_MODULE})
    return rest, module_names(modules)


# --- the suite run's own seconds ------------------------------------------------------------------

#: The `done` event's and the baseline's key for the seconds of the suite run itself.
SUITE_SECONDS_KEY = "suite_s"
#: The Maven phases that run a module's tests.
_SUITE_PHASES = frozenset({"test", "verify", "integration-test"})
#: The Maven properties that skip them.
_SUITE_SKIPPED = re.compile(r"^-D(?:skipTests|maven\.test\.skip)(?:=true)?$")
#: The test runners a Node line names as a binary (`npx jest`, `yarn mocha`).
_SUITE_RUNNERS = TEST_RUNNER_WORDS
_SHELL_TOOL = "sandbox_shell"


def _suite_dict(value: Any) -> dict[str, float]:
    if not isinstance(value, Mapping):
        return {}
    return {str(k): float(v) for k, v in value.items() if isinstance(v, int | float)}


def _named_script(words: Sequence[str]) -> str | None:
    """The package script a Node selection runs (`npm test`, `npm run <script>`), else `None`."""
    if list(words[:2]) == ["npm", "test"]:
        return "test"
    if list(words[:2]) == ["npm", "run"] and len(words) > 2:
        return str(words[2])
    return None


def _suite_key(command: str, working_dir: str, scripts: ScriptsOf | None = None) -> str | None:
    """Where a shell line ran a whole test suite, or `None` when it ran none: the directory of
    each build of the line that runs tests and is not narrowed to named ones - a Maven build
    that names a test phase (`_SUITE_PHASES`) and does not skip the tests, with its module list
    when it has one; a Node build whose script or binary names a test (`test`, `test:unit`,
    `jest`) - several joined with ` + `. A line with no selection (an install, a line no reader
    can follow) is none.

    Where the directory's package file can be read (`scripts`), a
    script is a suite run by what it runs (`build_commands.script_runs_tests`), not by its name:
    `pretest` that lints and `test:lint` are none. A directory whose file cannot be read keeps
    the name's reading."""
    parts = selection_parts(command, working_dir, scripts=scripts)
    keys: list[str] = []
    for directory, words in parts or []:
        key = _suite_key_of_part(directory, words, scripts)
        if key is not None and key not in keys:
            keys.append(key)
    return " + ".join(keys) or None


def _suite_key_of_part(
    directory: str, words: Sequence[str], scripts: ScriptsOf | None = None
) -> str | None:
    """`_suite_key` for one build of a line: its key, or `None` when it ran no whole suite.
    A Node build that names a workspace carries the workspace's word
    after the directory (`build_commands.selection_workspace`) - so two workspaces of one
    directory do not share one key - and the directory's package
    file does not judge a workspace's script."""
    tool, rest = words[0], words[1:]
    if SELECTION_NARROWED in rest:
        return None
    if tool == "mvn":
        if not _SUITE_PHASES & set(rest) or any(_SUITE_SKIPPED.match(w) for w in rest):
            return None
        modules = next((w for w in rest if w.startswith("-pl ")), None)
        return directory if modules is None else f"{directory} {modules}"
    workspace = selection_workspace(words)
    known = scripts(directory) if scripts is not None and workspace is None else None
    name = _named_script(words)
    judged = script_runs_tests(known, name) if known is not None and name else None
    if judged is None:
        judged = any("test" in w.lower() or w in _SUITE_RUNNERS for w in rest)
    if not judged:
        return None
    return directory if workspace is None else f"{directory} {workspace}"


def _suite_directories(
    command: str, working_dir: str, scripts: ScriptsOf | None
) -> list[list[str]]:
    """Per suite a line ran (`_suite_key`'s own parts), the directories its results land in:
    the build's directory, or under a Maven module list each module's (a module named by its
    coordinates is the build's directory)."""
    found: list[list[str]] = []
    for directory, words in selection_parts(command, working_dir, scripts=scripts) or []:
        if _suite_key_of_part(directory, words, scripts) is None:
            continue
        modules = next((w[4:] for w in words[1:] if w.startswith("-pl ")), "")
        names = [m.strip() for m in modules.split(",") if m.strip() and ":" not in m]
        found.append(
            [posixpath.normpath(posixpath.join(directory, name)) for name in names] or [directory]
        )
    return found


def _results_under(directory: str, results: Collection[str]) -> bool:
    where = posixpath.normpath(directory)
    if where == ".":
        return bool(results)
    return any(read == where or read.startswith(f"{where}/") for read in results)


def counts_with_failures(
    command: str,
    working_dir: str,
    scripts: ScriptsOf | None,
    results_read: bool | Collection[str],
) -> bool:
    """Whether a shell line's run that completed with failures is a measured duration for the
    run's other sessions (`run_durations.measured_selections`): the line
    ran a whole test suite (`_suite_key`) and the preflight read test results (`results_read` -
    the cases its baseline is built from). A failed compile, a failed narrowed run or a session
    that left no results measured no suite.

    `results_read` is the directories results were read in
    (`result_directories`, relative to `working_dir`) and the run counts when **each suite of
    the line** left results at or under its own directory - for a Maven module list, under one
    of its modules - so results read elsewhere in the session do not make a failed run of another
    directory count. A `bool` is the caller that cannot tell where: `True` counts the run.
    Never raises."""
    try:
        if isinstance(results_read, bool):
            return results_read and _suite_key(command, working_dir, scripts) is not None
        suites = _suite_directories(command, working_dir, scripts)
        return bool(suites) and all(
            any(_results_under(directory, results_read) for directory in suite) for suite in suites
        )
    except Exception:  # noqa: BLE001 - an unreadable line measured nothing
        return False


def result_directories(
    workspace: Path, toolchain: Toolchain, *, newer_than: float | None
) -> frozenset[str]:
    """The directories, relative to `workspace`, of the toolchain's test report files written
    after `newer_than` - where this session's results came from. Never raises."""
    try:
        if toolchain.name == MAVEN.name:
            reports = list(workspace.glob(SUREFIRE_GLOB))
        else:
            reports = [
                *_junit_reports(workspace, toolchain.report_globs),
                *jest_json_reports(workspace, newer_than=newer_than),
            ]
        found: set[str] = set()
        for report in reports:
            if newer_than is not None and report.stat().st_mtime <= newer_than:
                continue
            found.add(report.parent.relative_to(workspace).as_posix())
        return frozenset(found)
    except Exception:  # noqa: BLE001 - a record beside the baseline never costs the baseline
        return frozenset()


def _case_directories(cases: Mapping[str, Any]) -> bool | frozenset[str]:
    """Where the cases a session published came from, when their ids say: a
    many-repository id names its repository, which is a directory of the workspace or of its
    scratch directory; any other id names none - `True`, the session-wide reading."""
    if not cases or not all("::" in test for test in cases):
        return bool(cases)
    repos = {test.split("::", 1)[0] for test in cases}
    return frozenset({*repos, *(f"{SCRATCH_DIR}/{repo}" for repo in repos)})


def suite_seconds(
    events: Iterable[Mapping[str, Any]],
    *,
    role: str = TEST_PREFLIGHT_LABEL,
    working_dir: str = WORKING_DIR,
    since: float | None = None,
    scripts: ScriptsOf | None = None,
) -> dict[str, float]:
    """The seconds of the suite run itself, per directory it ran in, read
    from what the harness measured of `role`'s shell calls - never from the agent's words: each
    `tool`/`attempt` of the shell with its `tool`/`result`'s `elapsed_s`, else the build
    lock's `held_s` of the same call (`seq`). A call counts when its line ran a whole test suite
    (`_suite_key`); of several runs of one suite the longest is kept - a run that stopped at
    once is not the suite's time. `since` leaves out events stamped before it (an earlier
    attempt's). The session's `elapsed_s` holds the installs and the model's time too, so it
    is not the suite's. Never raises."""
    calls: list[dict[str, Any]] = []
    try:
        for event in events:
            if event.get("role") != role:
                continue
            at = event.get("at")
            if since is not None and isinstance(at, int | float) and at < since:
                continue
            node, phase, seq = event.get("node"), event.get("phase"), event.get("seq")
            if node == "tool" and event.get("tool") == _SHELL_TOOL:
                if phase == "attempt":
                    command = (event.get("args") or {}).get("command")
                    calls.append({"seq": seq, "command": command})
                elif phase == "result":
                    call = next((c for c in reversed(calls) if c["seq"] == seq), None)
                    if call is not None:
                        call["elapsed"] = event.get("elapsed_s")
            elif node == "build_lock" and phase == "released":
                call = next((c for c in reversed(calls) if c["seq"] == seq), None)
                if call is not None:
                    call["held"] = event.get("held_s")
        measured: dict[str, float] = {}
        for call in calls:
            seconds = call.get("elapsed")
            if not isinstance(seconds, int | float):
                seconds = call.get("held")
            if not isinstance(seconds, int | float) or not isinstance(call["command"], str):
                continue
            key = _suite_key(call["command"], working_dir, scripts)
            if key is not None:
                measured[key] = max(measured.get(key, 0.0), round(float(seconds), 3))
        return measured
    except Exception:  # noqa: BLE001 - a record beside the baseline never costs the baseline
        return {}


# --- the baseline ---------------------------------------------------------------------------------


@dataclass
class Baseline:
    """What the preflight measured: the failing tests, their first error lines, the totals and the
    provenance. The ledger's `baseline_tests` value is `as_dict()`; `from_dict` reads it back."""

    failed: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    tests_total: int | None = None
    command: str = ""
    source: Source = "none"
    elapsed_s: float | None = None
    #: The seconds of the suite run itself, per directory it ran in (`suite_seconds`) -
    #: `elapsed_s` is the whole session's, installs and model time included. Empty when the
    #: session's trace holds no timed test run.
    suite_s: dict[str, float] = field(default_factory=dict)
    note: str = ""
    #: The modules that did not compile at preflight (their tests never ran), by directory.
    modules_not_compiling: list[str] = field(default_factory=list)
    #: The repositories the preflight holds a test report for (`measured_repositories`); `None`
    #: when that is not known - a baseline read from the agent's report alone, an older record.
    repositories: list[str] | None = None

    def preflight_line(self) -> str:
        return preflight_line(self.failed)

    def as_dict(self) -> dict[str, Any]:
        """The record; `repositories` is a key only when known."""
        record = dataclasses.asdict(self)
        if record.get("repositories") is None:
            record.pop("repositories", None)
        return record

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> Baseline:
        data = data or {}
        failed = [str(t) for t in (data.get("failed") or [])]
        errors = {str(k): str(v) for k, v in (data.get("errors") or {}).items()}
        total = data.get("tests_total")
        elapsed = data.get("elapsed_s")
        source = (
            data.get("source") if data.get("source") in ("surefire", "junit", "report") else "none"
        )
        return cls(
            failed=failed,
            errors=errors,
            tests_total=int(total) if isinstance(total, int | float) else None,
            command=str(data.get("command") or ""),
            source=source,  # type: ignore[arg-type]
            elapsed_s=float(elapsed) if isinstance(elapsed, int | float) else None,
            suite_s=_suite_dict(data.get(SUITE_SECONDS_KEY)),
            note=str(data.get("note") or ""),
            modules_not_compiling=module_names(data.get("modules_not_compiling") or []),
            repositories=(
                [str(name) for name in data["repositories"]]
                if isinstance(data.get("repositories"), list)
                else None
            ),
        )


def preflight_outcome(ledger: Mapping[str, Any] | None) -> dict[str, Any]:
    """The ledger's record of how the test preflight ended (`PREFLIGHT_OUTCOME_KEY`), or `{}`
    when it holds none - a run without a preflight, one still measuring, a ledger without the
    key. Never raises."""
    raw = ledger.get(PREFLIGHT_OUTCOME_KEY) if isinstance(ledger, Mapping) else None
    return dict(raw) if isinstance(raw, Mapping) and raw.get("status") else {}


def preflight_outcome_of_events(events: Iterable[Mapping[str, Any]] | None) -> dict[str, Any]:
    """The same record read from a run's trace: its last `test_preflight` event that ended the
    measurement (`done`, `failed`, `skipped`). `{}` when none did. A `failed` event that
    carries no `class` / `error_name` gets the name from the first word of its `error`
    (`<ExceptionName>: ...`) and the class is not said. Never raises."""
    ended = {PHASE_DONE: OUTCOME_OK, PHASE_FAILED: OUTCOME_FAILED, PHASE_SKIPPED: OUTCOME_SKIPPED}
    found: dict[str, Any] = {}
    try:
        for event in events or ():
            if not isinstance(event, Mapping) or event.get("node") != TEST_PREFLIGHT_NODE:
                continue
            status = ended.get(str(event.get("phase")))
            if status is None:
                continue
            found = {"status": status, "at": event.get("at")}
            if status == OUTCOME_FAILED:
                name = event.get("error_name")
                if not name:
                    head = str(event.get("error") or "").split(":", 1)[0].strip()
                    name = head if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", head) else "unknown"
                found["class"] = event.get("class")
                found["error_name"] = str(name)
    except Exception:  # noqa: BLE001 - an unreadable trace says nothing
        return {}
    return found


def not_measured_line(outcome: Mapping[str, Any]) -> str:
    """The run status's preflight line when the measurement failed: the mark every arm
    greps, and `not measured` where a count would be a claim."""
    return (
        f"{PREFLIGHT_MARK} not measured — the test preflight failed "
        f"({outcome.get('error_name') or 'unknown'})"
    )


def preflight_line(failed: Iterable[str]) -> str:
    """`PREFLIGHT_FAILED_TESTS: <n> — <ids>`: the count and the sorted ids, `none` for zero. The same
    line arms A and B are asked to write, so a reader greps one string across every arm."""
    ids = sorted(set(failed))
    return f"{PREFLIGHT_MARK} {len(ids)} — {', '.join(ids) if ids else 'none'}"


def _failure_bullets(baseline: Baseline, limit: int | None = None) -> list[str]:
    ids = sorted(set(baseline.failed))
    shown = ids if limit is None else ids[:limit]
    lines = []
    for test in shown:
        error = baseline.errors.get(test, "")
        lines.append(f"- `{test}`" + (f" — {error}" if error else ""))
    if limit is not None and len(ids) > limit:
        lines.append(f"- … and {len(ids) - limit} more on `shared/{BASELINE_PAGE}`")
    return lines


def _module_lines(baseline: Baseline) -> list[str]:
    """The page's and the block's section naming the modules that did not compile at preflight;
    `[]` when every module compiled."""
    if not baseline.modules_not_compiling:
        return []
    return [
        "",
        "## Modules that did not compile (preflight)",
        "",
        (
            "Their tests never ran, so none of them is counted above; each did not compile **before "
            "this run changed anything**."
        ),
        "",
        *[f"- `{module}`" for module in baseline.modules_not_compiling],
    ]


def baseline_page(baseline: Baseline) -> str:
    """The page under `shared/`: the marker line, one bullet per failing test with its first error
    line, and the provenance (command, source, total, elapsed)."""
    parts = ["# Pre-existing failing tests (preflight)", "", baseline.preflight_line(), ""]
    if baseline.failed:
        parts += _failure_bullets(baseline)
    else:
        parts.append(
            "No test failed at preflight."
            if baseline.source != "none"
            else "No baseline was measured (see the note below)."
        )
    parts += _module_lines(baseline)
    parts += [
        "",
        "## Provenance",
        "",
        f"- Command: `{baseline.command or 'unknown'}`",
        f"- Source: {baseline.source} "
        + (
            "(the workspace's surefire reports)"
            if baseline.source == "surefire"
            else (
                "(the workspace's JUnit reports)"
                if baseline.source == "junit"
                else "(the preflight agent's report)" if baseline.source == "report" else ""
            )
        ),
        f"- Tests run: {baseline.tests_total if baseline.tests_total is not None else 'unknown'}",
        (
            f"- Elapsed: {baseline.elapsed_s:.0f} s"
            if baseline.elapsed_s is not None
            else "- Elapsed: unknown"
        ),
    ]
    if baseline.suite_s:
        # The suite run's own seconds, beside the session's.
        runs = ", ".join(f"{where} {seconds:.0f} s" for where, seconds in baseline.suite_s.items())
        parts.append(f"- Suite run: {runs}")
    if baseline.note:
        parts += ["", f"Note: {baseline.note}"]
    return "\n".join(parts).rstrip() + "\n"


#: The block's heading - what `dev_pool.child_first_message` recognises the block by.
BLOCK_HEADING = "## Pre-existing failing tests (preflight)"
# How the page is read: the path alone would read as a file of the tree and send the reader
# searching the filesystem for it.
BLOCK_WHERE = (
    f"The full list with each error is on `shared/{BASELINE_PAGE}` - a page of the run's shared "
    f"workspace: read it with `shared_read` (path `{BASELINE_PAGE}`); it is not a file in your "
    "workspace, so do not search the filesystem for it."
)
DEVELOPER_RULE = (
    "These tests failed **before this run changed anything**; they are pre-existing, not yours. Repair "
    "one only if it directly covers a file you change - its class under test is in your change, or it "
    "exercises the behaviour this job asks for - and record every such repair in "
    "`implementation.repaired_tests` (`test`, `related_file`, `reason`). Never repair, delete, disable "
    "or skip an unrelated one: leave it failing and say so."
)
_INTEGRATION_RULE = (
    "These tests failed **before this run changed anything**; they are pre-existing. Repair one only "
    "when it is related to this run's change - its class under test is in the change set, or it "
    "exercises the behaviour this job asks for - and never repair, delete, disable or skip an "
    "unrelated one. After your build, report in `baseline_failing` the ones from this list that still "
    "fail and in `repaired_tests` the ones from this list that now pass; count neither as a failure of "
    "this run's code. "
    # One counting rule for a module that does not compile, and the roll-up.
    "An entry of this list that names a module rather than a test (a module that did not compile) "
    "counts as one failure while that module does not compile. "
    # The same rule for a module that is not on the list.
    "Any module that does not compile, on this list or not, counts as one failure in `tests_failed`, "
    "and as one entry of `failures` when it is not on this list. Over several repositories, "
    "`compiled` is true only when every one compiled and the counts are the sums."
)


def baseline_block(
    baseline: Baseline, *, audience: Literal["developer", "integration"] = "developer"
) -> dict[str, Any]:
    """The one content block appended to the Developer's and the Executer's task: the heading, the
    marker line, the failing tests (capped at `BLOCK_MAX_TESTS`, the page holds the rest) and the rule
    for that reader. A `{"text": ...}` block, the shape the Graph's own blocks have."""
    rule = DEVELOPER_RULE if audience == "developer" else _INTEGRATION_RULE
    lines = [BLOCK_HEADING, "", baseline.preflight_line(), ""]
    if baseline.failed:
        lines += _failure_bullets(baseline, BLOCK_MAX_TESTS)
        lines.append("")
    if baseline.modules_not_compiling:
        lines += [*_module_lines(baseline)[1:], ""]
    lines += [rule, "", BLOCK_WHERE]
    return {"text": "\n".join(lines)}


# --- the mapping and the classification -----------------------------------------------------------

_TEST_SUFFIXES = ("TestCase", "Tests", "Test", "IT")
_TEST_PREFIX = "Test"
_BUILD_FILES = frozenset(
    {"pom.xml", "build.gradle", "build.gradle.kts", "settings.gradle", "package.json", "go.mod"}
)
_MAIN_MARK = re.compile(r"(^|/)src/main/")
_TEST_MARK = re.compile(r"(^|/)src/test/")


def _class_path(test_id: str) -> str:
    """`com.x.Outer$Inner#m[1]` -> `com/x/Outer`: the class's file, without extension."""
    cls = test_id.split("#", 1)[0].split("$", 1)[0]
    return cls.replace(".", "/")


def own_file_of(test_id: str) -> str:
    """The test's own source file, as a path suffix without extension (`com/x/FooServiceTest`)."""
    return _class_path(test_id)


def classes_under_test(test_id: str) -> list[str]:
    """The main-source file(s) a test's name says it covers, as path suffixes without extension:
    `FooServiceTest`, `FooServiceTests`, `FooServiceIT`, `FooServiceTestCase` and `TestFooService` all
    map to `com/x/FooService`; a name with no test marker maps to nothing."""
    path = _class_path(test_id)
    package, _, name = path.rpartition("/")
    candidates: list[str] = []
    for suffix in _TEST_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            candidates.append(name[: -len(suffix)])
            break
    if not candidates and name.startswith(_TEST_PREFIX) and len(name) > len(_TEST_PREFIX):
        candidates.append(name[len(_TEST_PREFIX) :])
    prefix = f"{package}/" if package else ""
    return [f"{prefix}{c}" for c in candidates]


def _stem(path: str) -> str:
    """A changed path without its extension, POSIX, no leading `./`."""
    p = path.replace("\\", "/").lstrip("./")
    return p.rsplit(".", 1)[0] if "/" in p or "." in p else p


def _matches(changed: str, suffix: str, mark: re.Pattern[str]) -> bool:
    if not mark.search(changed):
        return False
    stem = _stem(changed)
    return stem == suffix or stem.endswith("/" + suffix)


def _declared_pairs(declared: Iterable[Any]) -> list[dict[str, str]]:
    """The declarations as `{test, related_file, reason}` pairs, one per test id: `split_test_ids`
    over each `test`, so a declaration with comma-joined
    ids is read one id per entry; dicts spelled `related_file` or `file`, `BaseModel`s and plain strings
    (an id with no file) are all accepted; anything else is skipped."""
    out: list[dict[str, str]] = []
    for item in declared:
        if isinstance(item, BaseModel):
            data: Mapping[str, Any] = item.model_dump()
        elif isinstance(item, Mapping):
            data = item
        elif isinstance(item, str):
            data = {"test": item}
        else:
            continue
        related = str(data.get("related_file") or data.get("file") or "").strip()
        reason = str(data.get("reason") or "").strip()
        for test in split_test_ids(str(data.get("test") or "")):
            out.append({"test": test, "related_file": related, "reason": reason})
    return out


def _in_change(declared_file: str, changed: Sequence[str]) -> bool:
    if not declared_file:
        return False
    wanted = declared_file.replace("\\", "/").lstrip("./")
    return any(c == wanted or c.endswith("/" + wanted) for c in changed)


@dataclass(frozen=True)
class Classification:
    """Every repaired test in exactly one of three lists, plus what the classification read."""

    related: list[str] = field(default_factory=list)
    unrelated: list[str] = field(default_factory=list)
    incidental: list[str] = field(default_factory=list)
    declared: list[dict[str, str]] = field(default_factory=list)
    build_files: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def classify_repairs(
    repaired: Iterable[str], changed_paths: Iterable[str], *, declared: Iterable[Any] = ()
) -> Classification:
    """Sort every repaired pre-existing test into `related`, `unrelated` or `incidental`.

    * **related** - a changed file under `src/main/**` is the test's class under test
      (`classes_under_test`), or the Developer declared the test against a file that is in the change
      (`declared`: `RepairedTest`s or the ledger's dicts; a declaration naming an untouched file does not
      count - it cannot launder an unrelated repair);
    * **unrelated** - otherwise, when the test's own file under `src/test/**` is in the change: the test
      was edited to pass without its subject changing - the policy violation;
    * **incidental** - neither: it started passing without either file being touched. `build_files`
      names the changed build files (`pom.xml`, ...) so a reader can see the likely cause.

    Pure and deterministic: sorted, deduplicated, the same answer for the Executer node and the
    benchmark harness.
    """
    changed = [c.replace("\\", "/").lstrip("./") for c in changed_paths]
    pairs = _declared_pairs(declared)
    by_test = {p["test"]: p for p in pairs if _in_change(p["related_file"], changed)}
    related: list[str] = []
    unrelated: list[str] = []
    incidental: list[str] = []
    for test in sorted(set(repaired)):
        subjects = classes_under_test(test)
        if test in by_test or any(
            _matches(c, subject, _MAIN_MARK) for c in changed for subject in subjects
        ):
            related.append(test)
        elif any(_matches(c, own_file_of(test), _TEST_MARK) for c in changed):
            unrelated.append(test)
        else:
            incidental.append(test)
    build_files = sorted(c for c in changed if c.rsplit("/", 1)[-1] in _BUILD_FILES)
    return Classification(related, unrelated, incidental, pairs, build_files)


# --- the runner -----------------------------------------------------------------------------------


class TestPreflight:
    """One preflight per run: start the agent beside the authoring roles, await it before the Developer.

    `start()` creates the task on the running loop (once; `False` when it already runs) - the drivers
    call it through `start_test_preflight(roles)` right before `drive`, so the measurement overlaps the
    Business Agent and the Architect; `result()` awaits it, starting it first when nobody did, and
    returns the `Baseline` or `None`. **Never raises**: a failed or timed-out agent, an agent that
    answered nothing, a shell-less in-process agent or an empty workspace is one `test_preflight` event
    (`failed` / `skipped`) and no baseline - the run goes on, the Developer and the Executer are told
    nothing, and `status.md` says no baseline was measured.

    The surefire reports the agent's build wrote (`parse_surefire`, newer than the start) are the
    authority; the agent's `PreflightReport` is the fallback for a build that writes no XML, and the
    source of the command line either way. They stay the authority when the agent itself fails after
    the start (a container that exits non-zero after a complete build) - the reports on
    disk become the surefire baseline, the `done` event and `Baseline.note` carry `agent_failure`, and
    only an empty disk is `failed`. The result lands in three places at once: the page
    `shared/baseline_tests.md`, `ledger["baseline_tests"]` (what the container stash and `ledger.json`
    carry) and the `done` event.
    """

    def __init__(
        self,
        agent: Any,
        ledger: RunLedger,
        *,
        workspace: Path | None = None,
        timeout_s: float = TEST_PREFLIGHT_TIMEOUT_S,
        clock: Callable[[], float] = time.time,
        parse: Callable[..., Mapping[str, SurefireCase]] = parse_surefire,
        task: str = PREFLIGHT_TASK,
        toolchain: Toolchain = MAVEN,
        build_recipe: bool | None = None,
    ) -> None:
        # `parse` reads the reports the agent's build wrote: `parse_surefire` (the default, Maven) or
        # `parse_reports` partially applied to the run's toolchain; the `Source` word follows
        # from the ids it returns (`report_source`).
        self.agent = agent
        self.ledger = ledger
        self.workspace = Path(workspace if workspace is not None else ledger["workspace"])
        self.timeout_s = timeout_s
        self._clock = clock
        self._parse = parse
        #: The task sent to the agent: `preflight_task(toolchain)`, `PREFLIGHT_TASK` by default.
        self.task = task
        #: The run's toolchain: the shape a reported id is validated against.
        self.toolchain = toolchain
        #: Whether a reported recipe is published; `None` reads the setting (`build_recipe_on`).
        self.build_recipe = build_recipe
        self._task: asyncio.Task[Baseline | None] | None = None
        #: The Agent `build_roles` built, when `contain` replaced it with a stand-in; else `None`.
        self.built: Any | None = None
        self.baseline: Baseline | None = None
        self.started_at: float | None = None
        self.finished_at: float | None = None

    #: The label every event carries - the instance's, whichever object runs it.
    label = TEST_PREFLIGHT_LABEL

    def contain(self, dispatcher: Any) -> None:
        """Run the measurement in a container: the dispatcher's `preflight_agent()` stand-in takes the
        built Agent's place (kept as `built`). `graph.build_graph` calls this on a contained run, at the
        same moment it substitutes every other role node; a runner already started is left alone."""
        if self._task is not None:
            return
        self.built = self.agent
        self.agent = dispatcher.preflight_agent()

    def start(self) -> bool:
        """Begin the measurement on the running loop; `True` when this call started it."""
        if self._task is not None:
            return False
        self._task = asyncio.get_running_loop().create_task(self._run())
        return True

    async def result(self) -> Baseline | None:
        """The baseline, awaited; starts the measurement when nothing did."""
        if self._task is None:
            self.start()
        assert self._task is not None
        return await self._task

    def _event(self, phase: str, **fields: Any) -> None:
        log_audit_event(
            self.ledger,
            {"node": TEST_PREFLIGHT_NODE, "phase": phase, "role": self.label, **fields},
        )

    def _outcome(self, status: str, **fields: Any) -> None:
        """Record how the measurement ended (`PREFLIGHT_OUTCOME_KEY`). Never raises."""
        try:
            self.ledger[PREFLIGHT_OUTCOME_KEY] = {  # type: ignore[literal-required]
                "status": status,
                **fields,
                "at": self._clock(),
            }
        except Exception:  # noqa: BLE001 - a lost note, never a lost run
            self._event("outcome_unrecorded", status=status)

    def _failed(
        self, error: str, exception: BaseException | None = None, *, name: str = ""
    ) -> None:
        """One `failed` event and the outcome record: the failure's `class` and
        `error_name` - the provider's error code when an exception stands behind it
        (`roles.retry.failure_record`), else `name` under `clear`."""
        record: Mapping[str, Any] = {
            "class": _NO_EXCEPTION_CLASS,
            "error_name": name or "PreflightFailed",
        }
        if exception is not None:
            # Imported here: `roles` imports the graph, which imports this module.
            from autonomous_agent.roles.retry import failure_record

            record = failure_record(exception)
        fields = {"class": record.get("class"), "error_name": record.get("error_name")}
        self._event(PHASE_FAILED, error=error, **fields)
        self._outcome(OUTCOME_FAILED, **fields)

    def _skip_reason(self) -> str | None:
        if not self.workspace.is_dir() or not any(
            p.is_file() for p in self.workspace.rglob("*") if ".git" not in p.parts
        ):
            return f"the workspace {self.workspace} is empty: nothing to measure"
        names = getattr(self.agent, "tool_names", None)
        if names is not None and not SHELL_TOOLS <= set(names):
            missing = sorted(SHELL_TOOLS - set(names))
            return f"the preflight agent holds no shell (missing {missing}); it cannot run a test"
        return None

    async def _run(self) -> Baseline | None:
        try:
            return await self._measure()
        except Exception as exc:  # noqa: BLE001 - see the class docstring: recorded, never raised
            self._failed(f"{type(exc).__name__}: {exc}", exc)
            return None
        finally:
            self.finished_at = self._clock()

    async def _measure(self) -> Baseline | None:
        skip = self._skip_reason()
        if skip is not None:
            self._event(PHASE_SKIPPED, why=skip)
            self._outcome(OUTCOME_SKIPPED)
            return None
        self.started_at = started = self._clock()
        self._event(PHASE_STARTED, timeout_s=self.timeout_s, workspace=str(self.workspace))
        report: Any = None
        agent_failure = ""
        agent_exception: BaseException | None = None
        try:
            result = await asyncio.wait_for(
                self.agent.invoke_async(self.task, invocation_state={}), self.timeout_s
            )
        except TimeoutError:
            # A timed-out build may still be writing its XML: half a report set is not a baseline.
            self._failed(
                f"the preflight agent timed out after {self.timeout_s:g} s",
                TimeoutError(f"{self.timeout_s:g} s"),
            )
            return None
        except Exception as exc:  # noqa: BLE001 - the disk may still hold the measurement
            # A contained agent can run the whole estate, write its surefire reports, then end on
            # an empty turn so the container exits 1 (`ContainerFailed`). The reports are
            # the authority whether or not the agent lived to report them.
            agent_failure = f"{type(exc).__name__}: {exc}"
            agent_exception = exc
        else:
            report = getattr(result, "structured_output", None)
        elapsed = self._clock() - started
        # Only the reports the agent's build wrote: a file older than the start is a leftover.
        cases = self._parse(self.workspace, newer_than=started - 1.0)
        cases_from: CasesFrom = "workspace" if cases else "none"
        if not cases:
            # A session that built on a tree of its own parsed its report files itself.
            cases = self._published_cases()
            cases_from = "session" if cases else "none"
        reported = list(report.failures) if isinstance(report, PreflightReport) else []
        accepted, refused = validate_reported(reported, cases, self.toolchain)
        # An entry that names a module is the module list's, with a finding of its own.
        refused, moved = module_entries(refused, self.workspace)
        dropped = [d for d in refused if d["why"] != WHY_MODULE]
        if moved:
            self._event(
                PHASE_MODULES_MOVED,
                count=len(refused) - len(dropped),
                modules=moved,
                entries=[d["test"] for d in refused if d["why"] == WHY_MODULE][:DROPPED_SHOWN],
            )
        if dropped:
            self._event(
                PHASE_IDS_DROPPED,
                count=len(dropped),
                dropped=dropped[:DROPPED_SHOWN],
                cases_from=cases_from,
            )
        baseline = self._baseline(
            report,
            cases,
            elapsed,
            agent_failure=agent_failure,
            accepted=accepted,
            dropped=refused,
            agent_exception=agent_exception,
        )
        if baseline is None:
            return None
        # The suite run's own seconds, from the shell calls the harness timed.
        session_events = self._session_events()
        # The workspace's package files say which script is a test run.
        scripts = scripts_reader(self.workspace, WORKING_DIR)
        baseline.suite_s = suite_seconds(session_events, since=started - 1.0, scripts=scripts)
        baseline.repositories = self._repositories(
            cases, cases_from, accepted, started - 1.0, report=report, suites=baseline.suite_s
        )
        # Where the results were read - a failed suite run counts for its own directory.
        results_read: bool | Collection[str] = _case_directories(cases)
        if cases_from == "workspace":
            results_read = (
                result_directories(self.workspace, self.toolchain, newer_than=started - 1.0)
                or results_read
            )
        # Its clean runs per selection, for the shells of the run's other sessions,
        # and a suite run that completed with failures, when its results were read.
        selection_s, selection_clean = measured_selections(
            session_events,
            since=started - 1.0,
            scripts=scripts,
            with_failures=lambda line: counts_with_failures(
                line, WORKING_DIR, scripts, results_read
            ),
        )
        self.ledger[RUN_DURATIONS_KEY] = stash_value(  # type: ignore[literal-required]
            selection_s, selection_clean
        )
        write_text_atomic(Path(self.ledger["shared"]) / BASELINE_PAGE, baseline_page(baseline))
        self.ledger[BASELINE_KEY] = baseline.as_dict()
        self.baseline = baseline
        self._publish_recipe(report)
        degraded: dict[str, Any] = {"agent_failure": agent_failure} if agent_failure else {}
        self._event(
            PHASE_DONE,
            failed=len(baseline.failed),
            tests=list(baseline.failed),
            tests_total=baseline.tests_total,
            source=baseline.source,
            command=baseline.command,
            elapsed_s=elapsed,
            suite_s=dict(baseline.suite_s),
            selection_s=dict(selection_s),
            selection_clean=dict(selection_clean),
            modules_not_compiling=list(baseline.modules_not_compiling),
            # Where the cases came from and what they hold, beside what the agent said.
            cases_from=cases_from,
            cases_total=len(cases),
            cases_failed=sum(1 for c in cases.values() if c.outcome == "fail"),
            reported_failures=len(reported),
            reported_accepted=len(accepted),
            reported_dropped=len(dropped),
            # Entries that named a module, and the runner JSON results the workspace holds.
            reported_moved=len(refused) - len(dropped),
            jest_json_files=len(jest_json_reports(self.workspace, newer_than=started - 1.0)),
            **self._reported_counts(report, baseline),
            **degraded,
        )
        self._outcome(OUTCOME_OK)
        return baseline

    def _publish_recipe(self, report: Any) -> None:
        """Publish the report's recipes when the setting is on and it carries any: the page
        under `shared/`, `build_recipe.json` in the run directory, the ledger's record and one
        `recipe` event. A write that fails is that event with `published` false. Never raises."""
        try:
            if not isinstance(report, PreflightReport) or not report.recipes:
                return
            if not build_recipe_on(self.build_recipe):
                return
            document, dropped = recipe_document(report.recipes)
            repositories = document["repositories"]
            if not repositories:
                return
            write_text_atomic(
                Path(self.ledger["run_dir"]) / BUILD_RECIPE_FILE,
                json.dumps(document, indent=1) + "\n",
            )
            write_text_atomic(
                Path(self.ledger["shared"]) / SHARED_PATHS.build_recipe,
                recipe_page(document, dropped, self._estate_libraries()),
            )
            self.ledger[BUILD_RECIPE_KEY] = document  # type: ignore[literal-required]
            self._event(
                PHASE_RECIPE,
                published=True,
                repositories=list(repositories),
                properties=sum(len(entry["properties"]) for entry in repositories.values()),
                dropped=dropped[:DROPPED_SHOWN],
                page=SHARED_PATHS.build_recipe,
                file=BUILD_RECIPE_FILE,
            )
        except Exception as exc:  # noqa: BLE001 - a lost recipe, never a lost baseline
            with contextlib.suppress(Exception):
                self._event(PHASE_RECIPE, published=False, error=f"{type(exc).__name__}: {exc}")

    def _estate_libraries(self) -> list[dict[str, Any]]:
        """The session's `build`/`estate_libraries` events. Never raises."""
        return [
            event
            for event in self._session_events()
            if event.get("node") == estate_libraries.EVENT_NODE
            and event.get("phase") == estate_libraries.EVENT_PHASE
        ]

    def _session_events(self) -> list[dict[str, Any]]:
        """The trace events of the agent's session: its own `trace.jsonl` in the agent
        directory of its last launch when it ran in a session, else the run's trace - where an
        in-process agent's calls are recorded. Never raises."""
        try:
            agent_dir = getattr(getattr(self.agent, "last_outcome", None), "agent_dir", None)
            own = None if agent_dir is None else Path(agent_dir) / "trace.jsonl"
            if own is None or not own.is_file():
                return read_trace(self.ledger)
            events: list[dict[str, Any]] = []
            for line in own.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    events.append(event)
            return events
        except Exception:  # noqa: BLE001 - see `suite_seconds`
            return []

    def _repositories(
        self,
        cases: Mapping[str, SurefireCase],
        cases_from: str,
        accepted: Sequence[FailingTest],
        newer_than: float,
        *,
        report: Any = None,
        suites: Mapping[str, Any] | None = None,
    ) -> list[str] | None:
        """The repositories the measurement holds a report for: the session's own list when the
        cases are its file's, else the report files' under the workspace; with the repositories
        whose failures were taken from the agent's validated report. Where neither says, on a
        workspace that holds a start repository beside its clones: the repositories the agent's
        report names (`reported_repositories`), else the start repository. `None` when not
        known."""
        try:
            known: list[str] | None = None
            if cases_from == "session":
                agent_dir = getattr(getattr(self.agent, "last_outcome", None), "agent_dir", None)
                if agent_dir is not None:
                    known = read_repositories(Path(agent_dir) / BASELINE_CASES_FILE)
            if known is None:
                known = measured_repositories(self.workspace, cases, newer_than=newer_than)
            reported = {f.test.split("::", 1)[0] for f in accepted if "::" in f.test}
            if known is None:
                start = self._start_repository()
                if start is None:
                    return None
                known = reported_repositories(report, start, suites) or [start]
            return sorted(set(known) | reported)
        except Exception:  # noqa: BLE001 - not known, never a lost baseline
            return None

    def _start_repository(self) -> str | None:
        """The start repository of a workspace that holds one beside its clones: the
        workspace's own reading, else the layout the host handed. `None` for a workspace that is
        one repository. Never raises."""
        try:
            start = multirepo_start_repository(str(self.workspace))
            if start is not None or (self.workspace / ".git").exists():
                return start
            from autonomous_agent.grounding.handed_layout import start_repository

            return start_repository(self.ledger)
        except Exception:  # noqa: BLE001 - see the docstring
            return None

    def _published_cases(self) -> Mapping[str, SurefireCase]:
        """The cases the agent's own session published (`publish_cases`): `baseline_cases.json` in
        the agent directory of its last launch, `{}` for an in-process agent or a launch that left
        none. Never raises."""
        agent_dir = getattr(getattr(self.agent, "last_outcome", None), "agent_dir", None)
        if agent_dir is None:
            return {}
        return read_cases(Path(agent_dir) / BASELINE_CASES_FILE)

    @staticmethod
    def _reported_counts(report: Any, baseline: Baseline) -> dict[str, Any]:
        """The agent's own counts for the `done` event, and `unlisted_failures` when the baseline
        is the report's and it counted more failures than it could name."""
        if not isinstance(report, PreflightReport):
            return {}
        counts: dict[str, Any] = {
            "reported_passed": report.tests_passed,
            "reported_failed": report.tests_failed,
        }
        unlisted = report.tests_failed - len(baseline.failed)
        if baseline.source == "report" and unlisted > 0:
            counts["unlisted_failures"] = unlisted
        return counts

    def _baseline(
        self,
        report: Any,
        cases: Mapping[str, SurefireCase],
        elapsed: float,
        *,
        agent_failure: str = "",
        accepted: Sequence[FailingTest] | None = None,
        dropped: Sequence[Mapping[str, str]] = (),
        agent_exception: BaseException | None = None,
    ) -> Baseline | None:
        if accepted is None:
            # Called without `_measure`'s validation: the same rule, applied here.
            reported = list(report.failures) if isinstance(report, PreflightReport) else []
            accepted, dropped = validate_reported(reported, cases, self.toolchain)
            dropped, _ = module_entries(dropped, self.workspace)
        command = str(getattr(report, "command", "") or "") if report is not None else ""
        # `dropped` arrives with the entries that name a module marked (`module_entries`).
        moved = [d for d in dropped if d.get("why") == WHY_MODULE]
        dropped = [d for d in dropped if d.get("why") != WHY_MODULE]
        # The report's word either way - a module that did not compile wrote no XML.
        modules = module_names(
            [
                *(getattr(report, "modules_not_compiling", None) or []),
                *(m for d in moved if (m := _module_of(str(d.get("test") or ""), self.workspace))),
            ]
        )
        # A refused id is said on the page too, never entered and never lost in silence.
        notes = [agent_failure] if agent_failure else []
        if moved:
            notes.append(
                f"{len(moved)} reported {'entry names' if len(moved) == 1 else 'entries name'} a "
                "module, not a test: kept in the modules that did not compile; see the trace's "
                f"`{TEST_PREFLIGHT_NODE}`/`{PHASE_MODULES_MOVED}` event"
            )
        if dropped:
            notes.append(
                f"{len(dropped)} reported ids dropped (not in the toolchain's id shape, or in no "
                f"report file); see the trace's `{TEST_PREFLIGHT_NODE}`/`{PHASE_IDS_DROPPED}` event"
            )
        if cases:
            # The files' failures, plus what the files cannot say: the validated failures of a
            # repository no report file speaks for (`validate_reported`).
            errors = {t: c.error for t, c in cases.items() if c.outcome == "fail" and c.error}
            errors.update({f.test: f.error for f in accepted if f.error})
            failed = sorted(
                {t for t, c in cases.items() if c.outcome == "fail"} | {f.test for f in accepted}
            )
            if accepted:
                notes.append(
                    f"{len(accepted)} failures of repositories that wrote no report file are the "
                    "preflight agent's report"
                )
            return Baseline(
                failed=failed,
                errors=errors,
                tests_total=len(cases) + len(accepted),
                command=command,
                source=report_source(cases),
                elapsed_s=elapsed,
                note="; ".join(notes),
                modules_not_compiling=modules,
            )
        if agent_failure:
            # The agent died and its build wrote nothing: `failed`.
            self._failed(agent_failure, agent_exception)
            return None
        if not isinstance(report, PreflightReport):
            self._failed(
                "the preflight agent returned no PreflightReport and its build wrote no "
                "surefire report: nothing was measured",
                name="NoPreflightReport",
            )
            return None
        if report.did_not_finish:
            self._failed(
                f"the preflight agent did not finish: {report.did_not_finish}",
                name="PreflightDidNotFinish",
            )
            return None
        failed = sorted({f.test for f in accepted})
        if report.tests_failed > len(failed):
            notes.append(
                f"the preflight agent counted {report.tests_failed} failed tests and "
                f"{len(failed)} are listed: no report file was read for the others"
            )
        return Baseline(
            failed=failed,
            errors={f.test: f.error for f in accepted if f.error},
            tests_total=report.tests_passed + report.tests_failed,
            command=command,
            source="report",
            elapsed_s=elapsed,
            note="; ".join(notes),
            modules_not_compiling=modules,
        )


def start_test_preflight(roles: Any) -> bool:
    """Start the roles' preflight runner, when there is one: `roles.test_preflight.start()`.

    The call every driver makes right before `drive` (`cli.run_pipeline`, `cli.resume_pipeline`,
    `abx_harness.run_arm_x`), on the running loop. A `roles` without a runner - a plan-only run, the
    switch off, a stand-in in a test - is a no-op returning `False`; so is a second call.
    """
    runner = getattr(roles, "test_preflight", None)
    start = getattr(runner, "start", None)
    if runner is None or not callable(start):
        return False
    return bool(start())


# --- the gate around the developer node, and the classification after the build -------------------


def with_block(task: Any, block: Mapping[str, Any]) -> list[Any]:
    """The node's task with one content block appended, never mutated: a `str` becomes one text block
    plus the new one; a list of blocks gains it at the end; anything else is stringified first. The
    blocks the Graph hands a node are shared with every other reader, which is why a copy is made.
    """
    if isinstance(task, str):
        return [{"text": task}, dict(block)]
    if isinstance(task, list):
        return [*task, dict(block)]
    return [{"text": str(task)}, dict(block)]


class PreflightGate(MultiAgentBase):
    """The `developer` node's front door on a run with a test preflight: await the baseline, append
    `baseline_block` to the task once, delegate to whatever the node is - `DevPool`, `SegmentedAuthor`,
    `ContainedRole` or a bare Agent - and hand its result on under the node's own id.

    A wrapper at `add_node`, like `SegmentedAuthor`, `DevPool` and `ContainedRole`: `graph.build_graph`
    puts it in only when `RoleNodes.test_preflight` is set, so the graph without a preflight holds
    no gate. The baseline is awaited here rather than at the preflight's
    start because that is the one moment it is needed: the Developer must know the pre-existing
    failures before it changes anything, and nothing before it does. `TestPreflight.result` never
    raises and starts the measurement when no driver did, so the gate cannot stall the run and cannot
    lose the baseline to a forgotten `start()`.
    """

    def __init__(self, inner: Any, preflight: Any, name: str) -> None:
        super().__init__()
        self.inner = inner
        self.preflight = preflight
        self.name = name

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> MultiAgentResult:
        baseline = await self.preflight.result()
        if baseline is not None:
            task = with_block(task, baseline_block(baseline))
        result = await self.inner.invoke_async(task, invocation_state=invocation_state, **kwargs)
        return as_multiagent_result(result, self.name)


def _task_gate_exit(ledger: RunLedger) -> Mapping[str, Any] | None:
    """The last `task_gate`/`exit` event of the run's trace - the record the gate writes on accept - or
    `None` when no gate ran or the trace cannot be read."""
    try:
        events = read_trace(ledger)
    except Exception:  # noqa: BLE001 - an unreadable trace is no declaration, never a failed build
        return None
    for event in reversed(events):
        if event.get("node") == "task_gate" and event.get("phase") == "exit":
            return event
    return None


def declared_repairs(ledger: RunLedger) -> list[dict[str, str]]:
    """The Developers' declared repairs: `implementation.repaired_tests` and
    the `verification.repaired` entries of their own build-and-test records, from the last
    `task_gate`/`exit` event - one entry per test, the implementation's first. `[]` when no gate ran, the
    plan declared nothing, or the trace cannot be read."""
    event = _task_gate_exit(ledger)
    if event is None:
        return []
    implementation = event.get("implementation")
    declared = (
        _declared_pairs(implementation.get("repaired_tests") or [])
        if isinstance(implementation, Mapping)
        else []
    )
    seen = {pair["test"] for pair in declared}
    for pair in _declared_pairs(verification_repairs(event)):
        if pair["test"] not in seen:
            declared.append(pair)
            seen.add(pair["test"])
    return declared


def verification_repairs(event: Mapping[str, Any] | None) -> list[dict[str, str]]:
    """The `repaired` entries of a task-gate exit event's `verification`, as `test` /
    `related_file` / `reason` mappings; `[]` without one."""
    if event is None:
        return []
    verification = event.get("verification")
    if not isinstance(verification, Mapping):
        return []
    out: list[dict[str, str]] = []
    for entry in verification.get("repaired") or []:
        if not isinstance(entry, Mapping) or not entry.get("test"):
            continue
        out.append(
            {
                "test": str(entry.get("test")),
                "related_file": str(entry.get("related_file") or ""),
                "reason": str(entry.get("reason") or ""),
            }
        )
    return out


#: The classification record's split of the modules that do not compile.
#: `touched` is decided by the patch's paths alone; a module the patch holds no
#: path under is `untouched_baseline` when the baseline says it did not compile (an entry of the list
#: naming it, or `Baseline.modules_not_compiling`) and `untouched_off_baseline` otherwise.
#: `status.md`'s build verdict is cleared only when the first and the third list are empty.
NON_COMPILING_KEY = "non_compiling_modules"

#: Present on the classification record, with the value `baseline`, only when
#: the integration report said `compiled: false` and named no module, so the split above was read
#: from the baseline's `modules_not_compiling` against the patch's paths. Absent otherwise.
NON_COMPILING_FROM_KEY = "non_compiling_modules_from"
NON_COMPILING_FROM_BASELINE = "baseline"


#: A failure line filed under a directory with a remark before the colon:
#: `<directory> (<remark>): <failure>`.
_REMARKED_LEAD = re.compile(r"^(\S+)\s*\([^()]*\)\s*:(?=\s+\S)")
#: A test as a build tool prints it after such a lead: `Class.method:line`.
_TEST_AT_LINE = re.compile(r"^\S+:\s+[A-Za-z_]\w*\.[A-Za-z_]\w*:\d+\b")


def _module_of(entry: str, workspace: Path) -> str | None:
    """The module directory an entry names instead of a test:
    its first word, when the entry holds no `#` and that word is a directory of `workspace`.
    An entry that files a test under a directory - `<directory> (<remark>): <failure>`, or
    `<directory>: Class.method:line` - names the test, not a module."""
    if "#" in entry or not entry.strip():
        return None
    text = entry.strip().lstrip(_LEAD_STRIP)
    if _REMARKED_LEAD.match(text) or _TEST_AT_LINE.match(text):
        return None
    word = entry.split()[0].strip("`'\":,;()").rstrip("/")
    if not word or word.startswith((".", "/")):
        return None
    return word if (workspace / word).is_dir() else None


def non_compiling_modules(
    workspace: Path,
    still_failing: Iterable[str],
    reported_failures: Iterable[str],
    changed: Sequence[str],
    baseline_modules: Iterable[str] = (),
    *,
    unnamed: bool = False,
) -> dict[str, list[str]]:
    """Which non-compiling modules count against the run.

    The modules are the ones a still-failing baseline entry or the report's `failures` name -
    also a module entry of the report's `baseline_failing`, passed in with them. A
    module the patch changed a path under is `touched`, whatever the baseline says. One it did not
    is `untouched_baseline` when the baseline holds it - an entry naming it, or `baseline_modules`
    (the preflight's `modules_not_compiling`) - and `untouched_off_baseline` when it does not: the
    run did not edit it, yet nothing says it failed before (a changed dependency can do that), so
    the report's verdict stands.

    `unnamed`: the report said the tree did not compile and named no module. When no
    entry names one either, the modules are the baseline's own: one the patch changed a path under
    is `touched`, the others `untouched_baseline`; with no baseline module the split stays empty."""
    known = set(baseline_modules)
    from_entries = {m for m in (_module_of(e, workspace) for e in still_failing) if m}
    from_report = {m for m in (_module_of(e, workspace) for e in reported_failures) if m}
    now = from_entries | from_report
    at_baseline = from_entries | (from_report & known)
    if unnamed and not now:
        now = at_baseline = known
    touched = {m for m in now if any(c == m or c.startswith(f"{m}/") for c in changed)}
    return {
        "touched": sorted(touched),
        "untouched_baseline": sorted(at_baseline - touched),
        "untouched_off_baseline": sorted(now - at_baseline - touched),
    }


def counted_modules(record: Any) -> list[str]:
    """The non-compiling modules the classification counts as one failed test each:
    the names of the record's split (`non_compiling_modules`, all three lists) that an
    entry of `baseline_failing_now` or `failing_new` starts with. Read from the record alone - no
    tree - so `status.md` and the benchmark dump name the same modules. `[]` for a record without
    the lists or the split. Never raises."""
    if not isinstance(record, Mapping):
        return []
    split = record.get(NON_COMPILING_KEY)
    if not isinstance(split, Mapping):
        return []
    names: set[str] = set()
    for key in ("touched", "untouched_baseline", "untouched_off_baseline"):
        listed = split.get(key)
        names.update(str(module) for module in (listed if isinstance(listed, list) else []))
    found: set[str] = set()
    for key in ("baseline_failing_now", FAILING_NEW_KEY):
        entries = record.get(key)
        for entry in entries if isinstance(entries, list) else []:
            words = str(entry).split()
            if not words or "#" in words[0]:
                continue
            word = words[0].strip("`'\":,;()").rstrip("/")
            if word in names:
                found.add(word)
    return sorted(found)


#: The record's keys for the failures of repositories the preflight holds no report for: the
#: entries of `failing_new` that are neither at baseline nor known to be new, and the
#: repositories they sit in. Both absent when there is no such failure.
NO_BASELINE_KEY = "failing_no_baseline"
NO_BASELINE_REPOSITORIES_KEY = "no_baseline_repositories"


def lead_repository(entry: str, workspace: Path) -> str | None:
    """The repository a failure line is filed under by its lead - a first word that ends in a
    colon with the failure after it: `scratch/<repo>: …` is `<repo>`; `<repo>: …` is `<repo>`
    when `workspace` holds it as a clone (`scratch/<repo>`) or as a repository of its own. A
    remark in brackets between the name and the colon (`<repo> (<remark>): …`) is passed over.
    `None` for any other line. Never raises."""
    try:
        text = _REMARKED_LEAD.sub(r"\1:", entry.strip().lstrip(_LEAD_STRIP), count=1)
        words = text.split(None, 1)
        if len(words) < 2 or not words[1].strip():
            return None
        word = words[0].rstrip(_KEY_STRIP)
        if not word.endswith(":") or word.endswith("::"):
            return None
        name = word[:-1].strip(_KEY_STRIP).rstrip("/")
        if not name or "#" in name or "::" in name or name.startswith((".", "/")):
            return None
        parts = name.split("/")
        if parts[0] == SCRATCH_DIR:
            return parts[1] if len(parts) > 1 and parts[1] else None
        if len(parts) > 1:
            return None
        if (workspace / SCRATCH_DIR / name).is_dir() or (workspace / name / ".git").exists():
            return name
        return None
    except Exception:  # noqa: BLE001 - see the docstring
        return None


def without_baseline(
    failing: Iterable[str],
    measured: Collection[str] | None,
    workspace: Path,
    *,
    newer_than: float | None = None,
) -> tuple[list[str], list[str]]:
    """The entries of `failing` whose repository is not one of `measured`, and those
    repositories, both sorted. An entry's repository is the one its lead names
    (`lead_repository`: `scratch/<repo>: …`, `<repo>: …`), else the one its leading `<repo>::`
    id names, else the one of the surefire report file under `workspace` that holds its
    `Class#method`. An entry that names a module, or whose repository cannot be told, is left
    out, and so is every entry when `measured` is `None`. Never raises."""
    if measured is None:
        return [], []
    try:
        leads = {entry: leading_test_id(entry) for entry in failing}
        by_file = surefire_repositories(
            workspace,
            {lead for lead in leads.values() if "#" in lead and "::" not in lead},
            newer_than=newer_than,
        )
        entries: list[str] = []
        repositories: set[str] = set()
        for entry, lead in leads.items():
            repo = lead_repository(entry, workspace)
            if repo is None:
                if _module_of(entry, workspace):
                    continue
                repo = lead.split("::", 1)[0].strip() if "::" in lead else by_file.get(lead)
            if repo and repo not in measured:
                entries.append(entry)
                repositories.add(repo)
        return sorted(entries), sorted(repositories)
    except Exception:  # noqa: BLE001 - see the docstring
        return [], []


#: The record's key for what the integration report's own `baseline_failing` holds, by unit.
REPORTED_UNITS_KEY = "reported_baseline_failing"


def reported_units(
    entries: Iterable[Any], failed: Iterable[str], modules: Iterable[str]
) -> dict[str, int]:
    """What a report's `baseline_failing` list holds, by unit: `entries`, and of
    them `tests` (the line starts with a test id of the baseline, or with any `Class#method`),
    `classes` (it starts with the class of a baseline test id and names no method - a pass that
    summarised `<class> (<n>)`), `modules` (it starts with one of `modules`) and `other` (a
    sentence). A list summarised by class is shorter than its tests, so its length is not a
    count of tests. Never raises."""
    known = {str(test) for test in failed}
    classes = {test.split("#", 1)[0] for test in known if "#" in test}
    names = {str(module).strip("/") for module in modules}
    counts = {"entries": 0, "tests": 0, "classes": 0, "modules": 0, "other": 0}
    for entry in entries:
        counts["entries"] += 1
        lead = leading_test_id(str(entry))
        word = lead.split()[0].rstrip("/") if lead.split() else ""
        if lead in known or "#" in word:
            counts["tests"] += 1
        elif word in classes:
            counts["classes"] += 1
        elif word in names:
            counts["modules"] += 1
        else:
            counts["other"] += 1
    return counts


_LEAD_STRIP = "`'\"*-•:,;() \t"
_LEAD_SEPARATORS = (" — ", " – ", " - ")


def leading_test_id(line: str) -> str:
    """The test id a failure line starts with: its first word, less bullets, quotes and
    trailing punctuation - `T#m (module) - error` -> `T#m`; for the Node shape
    (`<repo>::<suite>::<name>`, whose parts hold spaces) the text up to the first dash separator.
    `""` for a blank line."""
    text = line.strip().lstrip(_LEAD_STRIP)
    if not text:
        return ""
    first = text.split()[0]
    if "::" in first or ("::" in text and "#" not in first):
        cut = min((text.index(sep) for sep in _LEAD_SEPARATORS if sep in text), default=len(text))
        return text[:cut].strip().rstrip(_LEAD_STRIP)
    return first.rstrip(_LEAD_STRIP)


def at_baseline(line: str, failed: Iterable[str]) -> bool:
    """Whether a reported failure line is one of the baseline's failures: its leading test
    id is a baseline id, the two differ only by a package qualification (`pkg.T#m` and `T#m`), or the
    line starts with the baseline entry itself. An id cited further into the line never matches."""
    lead = leading_test_id(line)
    if not lead:
        return False
    text = line.strip().lstrip(_LEAD_STRIP)
    for known in failed:
        if not known:
            continue
        if lead == known or lead == leading_test_id(known):
            return True
        if "#" in lead and (known.endswith(f".{lead}") or lead.endswith(f".{known}")):
            return True
        if text.startswith(known) and not text[len(known) : len(known) + 1].isalnum():
            return True
    return False


def classify_after_build(
    ledger: RunLedger,
    baseline: Baseline,
    result: Any,
    *,
    newer_than: float | None,
    fallback_newer_than: float | None = None,
    parse: Callable[..., Mapping[str, SurefireCase]] = parse_surefire,
) -> Classification | None:
    """After the Executer's build: which pre-existing failing tests now pass, and in which class.

    `now_passing` comes from the workspace's surefire reports newer than `newer_than` (the Executer's
    start), else newer than `fallback_newer_than` (the preflight's end, for a build that re-ran no
    module), else from the Executer's own `repaired_tests`; the Executer's `repaired_tests` are unioned
    in either way. The result goes to `ledger["test_repairs"]` and one `test_repairs` event, with the
    tests from the baseline that still fail (`baseline_failing_now`), what fails now and did not
    then (`failing_new`) and, of those, the failures of a repository the preflight holds no report
    for (`failing_no_baseline`, with `no_baseline_repositories`) beside the three classes and
    `integration_report: present | missing` - whether an `IntegrationReport` stood behind it (a
    reader accepts the `executer_report` spelling of the key too). **Never
    raises**: a classification that fails is a `test_repairs`/`failed` event.
    """
    try:
        return _classify(ledger, baseline, result, newer_than, fallback_newer_than, parse)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        log_audit_event(
            ledger,
            {
                "node": TEST_REPAIRS_NODE,
                "phase": PHASE_FAILED,
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        return None


def _classify(
    ledger: RunLedger,
    baseline: Baseline,
    result: Any,
    newer_than: float | None,
    fallback_newer_than: float | None,
    parse: Callable[..., Mapping[str, SurefireCase]],
) -> Classification:
    report = getattr(result, "structured_output", None)
    has_report = isinstance(report, IntegrationReport)
    reported_repairs = list(report.repaired_tests) if isinstance(report, IntegrationReport) else []
    reported_failing = (
        list(report.baseline_failing) if isinstance(report, IntegrationReport) else []
    )
    workspace = Path(ledger["workspace"])
    cases: Mapping[str, SurefireCase] = parse(workspace, newer_than=newer_than)
    read_newer_than = newer_than
    if not cases and fallback_newer_than is not None:
        cases = parse(workspace, newer_than=fallback_newer_than)
        read_newer_than = fallback_newer_than
    failed = set(baseline.failed)
    # The children's own repairs: what their `verification.repaired` declared, unioned with the
    # integration pass's `repaired_tests`.
    reported_repairs += [pair["test"] for pair in verification_repairs(_task_gate_exit(ledger))]
    if cases:
        now_passing = {t for t, c in cases.items() if c.outcome == "pass"}
        repaired = (failed & now_passing) | (set(reported_repairs) & failed)
        # A baseline entry no report holds - a module that did not compile - stays one failure.
        still_failing = sorted(
            t for t in failed if cases.get(t, SurefireCase(t, "fail")).outcome == "fail"
        )
        failing_new = sorted(t for t, c in cases.items() if c.outcome == "fail" and t not in failed)
        source = report_source(cases)
    else:
        repaired = set(reported_repairs) & failed
        still_failing = sorted(set(reported_failing) & failed) or sorted(failed - repaired)
        reported = list(report.failures) if isinstance(report, IntegrationReport) else []
        # By the failure's leading test id: a substring test (`known in f`) would file a new
        # failure whose text cites a baseline-failing id as a baseline one.
        failing_new = sorted({f for f in reported if not at_baseline(f, failed)})
        source = "report"
    # A module the preflight recorded as not compiling is a baseline failure when the report
    # names it again - one entry of `baseline_failing_now`, never a new failure.
    baseline_modules = set(baseline.modules_not_compiling)
    reported_now = list(report.failures) if isinstance(report, IntegrationReport) else []
    listed = {m for m in (_module_of(e, workspace) for e in still_failing) if m}
    # The report may name the module only inside `baseline_failing`; intersecting that list
    # with the baseline's test ids above drops a module entry, so it is read here.
    reported_now += [e for e in reported_failing if _module_of(e, workspace)]
    named_now = listed | {m for m in (_module_of(e, workspace) for e in reported_now) if m}
    still_failing += sorted((named_now & baseline_modules) - listed)
    # `compiled: false` and no module named anywhere - the baseline's modules are the ones
    # read (against the patch's paths, below); each is one entry of `baseline_failing_now`.
    unnamed = (
        isinstance(report, IntegrationReport)
        and report.compiled is False
        and not named_now
        and bool(baseline_modules)
    )
    if unnamed:
        still_failing += sorted(baseline_modules - set(still_failing))
    failing_new = [f for f in failing_new if _module_of(f, workspace) not in baseline_modules]
    # A failure of a repository the preflight holds no report for is neither.
    no_baseline, unmeasured = without_baseline(
        failing_new, baseline.repositories, workspace, newer_than=read_newer_than
    )
    # Less the origin overlay the ledger names, as the run's `diff.patch` is.
    changed = changed_paths(workspace, origin_patches(ledger))
    declared = declared_repairs(ledger)
    verdict = classify_repairs(repaired, changed, declared=declared)
    record: dict[str, Any] = {
        **verdict.as_dict(),
        "baseline_failing_now": still_failing,
        # What fails now and did not at the baseline - the reports on disk, else
        # the integration report's own `failures` naming no baseline entry. `status.md`'s headline
        # reads the two lists (`terminal.failed_tests_cell`).
        FAILING_NEW_KEY: failing_new,
        **(
            {NO_BASELINE_KEY: no_baseline, NO_BASELINE_REPOSITORIES_KEY: unmeasured}
            if no_baseline
            else {}
        ),
        "baseline_failed": len(failed),
        "repaired": len(repaired),
        "changed_files": len(changed),
        # The non-compiling modules, split by whether the run touched them.
        NON_COMPILING_KEY: non_compiling_modules(
            workspace,
            still_failing,
            reported_now,
            changed,
            baseline_modules,
            unnamed=unnamed,
        ),
        **({NON_COMPILING_FROM_KEY: NON_COMPILING_FROM_BASELINE} if unnamed else {}),
        "source": source,
        # Whether an `IntegrationReport` stood behind this classification: against a text-only
        # result `status.md` must not read its `none` as a verdict.
        INTEGRATION_REPORT_RECORD_KEY: "present" if has_report else "missing",
    }
    if has_report and reported_failing:
        # The report's own list by unit - its length is not a count of tests
        # when the pass summarised by class.
        record[REPORTED_UNITS_KEY] = reported_units(
            reported_failing,
            failed,
            baseline_modules
            | {m for m in (_module_of(e, workspace) for e in reported_failing) if m},
        )
    ledger[TEST_REPAIRS_KEY] = record
    log_audit_event(ledger, {"node": TEST_REPAIRS_NODE, "phase": PHASE_DONE, **record})
    return verdict
