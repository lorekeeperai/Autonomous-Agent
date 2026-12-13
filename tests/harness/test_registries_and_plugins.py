"""The harness's registries are filled by callers, its defaults can be overlaid, and its plugins
are entry points. Each check runs in a fresh interpreter in which the benchmark package cannot be
imported, so what is asserted is the product alone."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

from autonomous_agent import processes

#: The test module that holds the rule: the source that blocks the package and the package's name.
_RULE = importlib.import_module("tests.unit.test_exit_criteria_" + "bench" + "marks" + "_decoupled")
BLOCKER: str = _RULE.BLOCKER
NAME: str = _RULE.NAME

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def run(program: str) -> dict[str, object]:
    """The JSON object `program` prints last, run with the benchmark package unimportable."""
    done = processes.run(
        [sys.executable, "-c", BLOCKER + program],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return dict(json.loads(done.stdout.strip().splitlines()[-1]))


def test_the_registries_are_empty_until_a_caller_fills_them() -> None:
    found = run("""
import json
from autonomous_agent.harness import corpus, scoring, task
print(json.dumps({"tasks": len(task.TASKS), "retired": len(task.RETIRED_TASKS),
                  "invariants": len(scoring.INVARIANTS), "corpora": len(corpus.REGISTRY),
                  "pins": corpus.CORPORA_DIR}))
""")
    assert found == {"tasks": 0, "retired": 0, "invariants": 0, "corpora": 0, "pins": None}


def test_a_registered_task_is_found_and_a_retired_one_only_on_request() -> None:
    found = run("""
import json
from autonomous_agent.harness.task import Task, get_task, register_tasks
live = Task(id="one", title="t", prompt="p", hypothesis="h", corpus="c")
old = Task(id="old", title="t", prompt="p", hypothesis="h", corpus="c")
register_tasks(registered=[live], retired=[old])
out = {"live": get_task("one").id, "old": get_task("old", include_retired=True).id}
try:
    get_task("old")
except KeyError as error:
    out["refused"] = "retired" in str(error)
try:
    get_task("none")
except KeyError as error:
    out["unknown"] = "known: one" in str(error)
print(json.dumps(out))
""")
    assert found == {"live": "one", "old": "old", "refused": True, "unknown": True}


def test_a_registered_invariant_scores_and_an_unregistered_one_is_named() -> None:
    found = run("""
import json
from autonomous_agent.harness import scoring
before = scoring.missing_scorer("holds")
scoring.register_invariant("holds", lambda diff, root, sha: ({"held": True}, {"seen": diff}))
print(json.dumps({"before": bool(before), "after": scoring.missing_scorer("holds"),
                  "names": sorted(scoring.INVARIANTS)}))
""")
    assert found == {"before": True, "after": None, "names": ["holds"]}


def test_a_registered_corpus_is_a_built_in_and_an_unknown_name_says_how_to_register() -> None:
    found = run("""
import json, os, tempfile
from autonomous_agent.harness import corpus
env = {"AA_CORPUS_REGISTRY_DIR": tempfile.mkdtemp()}
mine = corpus.register_corpus(corpus.Corpus(name="mine", clone_url="u", branch="b", pinned_sha="s"))
out = {"same": corpus.get_corpus("mine", env) is mine, "known": corpus.known_corpora(env)[0]}
try:
    corpus.get_corpus("other", env)
except KeyError as error:
    out["hint"] = "add-corpus" in str(error) and "known: mine" in str(error)
try:
    corpus.load_polyrepo_corpus("other")
except FileNotFoundError as error:
    out["no_pins"] = "no directory" in str(error)
print(json.dumps(out))
""")
    assert found == {"same": True, "known": ["mine"], "hint": True, "no_pins": True}


def test_a_defaults_overlay_sits_between_the_project_file_and_the_operator() -> None:
    found = run("""
import json, os, tempfile
from autonomous_agent import project_config
before = project_config.default("harness.runs_dir")
project_config.register_defaults_overlay({"harness": {"runs_dir": "elsewhere/runs"}})
project_config.register_defaults_overlay({"harness": {"runs_dir": "elsewhere/runs"}})
overlaid = project_config.default("harness.runs_dir")
path = os.path.join(tempfile.mkdtemp(), "operator.toml")
open(path, "w", encoding="utf-8").write('[harness]\\nruns_dir = "mine"\\n')
merged = project_config.merged({"AA_CONFIG": path})["harness"]["runs_dir"]
untouched = project_config.default("harness.trials")
print(json.dumps({"before": before, "overlaid": overlaid, "operator": merged, "trials": untouched}))
""")
    assert found == {
        "before": "runs",
        "overlaid": "elsewhere/runs",
        "operator": "mine",
        "trials": 1,
    }


def test_the_product_defaults_name_no_benchmark_location() -> None:
    found = run("""
import json
from autonomous_agent.harness import arm_run, bedrock_pricing, cleanup
root = arm_run.PROJECT_ROOT
print(json.dumps({"runs": str(arm_run.RUNS_DIR.relative_to(root)), "task": arm_run.DEFAULT_TASK,
                  "prefix": arm_run.RUN_ID_PREFIX, "report": arm_run.REPORT_NAME,
                  "cache": str(bedrock_pricing.CACHE_DIR.relative_to(root)),
                  "cleanup": str(cleanup.DEFAULT_RUNS_DIR.relative_to(root))}))
""")
    assert found == {
        "runs": "runs",
        "task": "",
        "prefix": "run-",
        "report": "RUN_REPORT.md",
        "cache": ".pricing-cache",
        "cleanup": "runs",
    }


def test_plugins_are_the_entry_points_of_the_group_loaded_before_the_harness_modules() -> None:
    found = run("""
import json, sys, types
from importlib import metadata
order = []
plugin = types.ModuleType("a_plugin")
sys.modules["a_plugin"] = plugin
class Entry:
    name = "a"
    value = "a_plugin"
    def load(self):
        order.append("plugin:" + str("autonomous_agent.harness.harness_config" in sys.modules))
        return plugin
real = metadata.entry_points
metadata.entry_points = lambda **kw: [Entry()] if kw.get("group") == "autonomous_agent.plugins" else real(**kw)
import autonomous_agent.harness as harness
print(json.dumps({"plugins": list(harness.PLUGINS), "order": order, "group": harness.PLUGIN_GROUP}))
""")
    assert found == {
        "plugins": ["a"],
        "order": ["plugin:False"],
        "group": "autonomous_agent.plugins",
    }


def test_the_engine_without_a_named_task_refuses_and_names_the_registered_ones() -> None:
    found = run("""
import contextlib, io, json
from autonomous_agent.harness import arm_run
err = io.StringIO()
with contextlib.redirect_stderr(err):
    code = arm_run.main([])
print(json.dumps({"code": code, "said": "no task named" in err.getvalue()}))
""")
    assert found == {"code": 2, "said": True}


def test_the_report_text_keys_are_generic_in_the_product() -> None:
    found = run("""
import json
from autonomous_agent.harness import arm_run, harness_config
keys = ("entry_command", "task_registry", "suite_dir", "sibling_dir", "answer_key_needles")
out = {key: harness_config.default(key) for key in keys}
out["names"] = [arm_run.ENTRY_COMMAND, arm_run.TASK_REGISTRY, arm_run.SIBLING_REPORT,
                arm_run.SIBLING_MODULE, arm_run.RETIRED_STATISTICS_FILE,
                arm_run.RETIRED_STATISTICS_MODULE, arm_run.RETIRED_REPORT,
                arm_run.RETIRED_REPORT_ARCHIVE, arm_run.PRICING_TEST, arm_run.CACHE_REPORTING_TEST]
print(json.dumps(out))
""")
    assert found == {
        "entry_command": "python -m autonomous_agent.harness.arm_run",
        "task_registry": "the task registry",
        "suite_dir": "",
        "sibling_dir": "",
        "answer_key_needles": [],
        "names": [
            "python -m autonomous_agent.harness.arm_run",
            "the task registry",
            "AB_REPORT.md",
            "ab.py",
            "abx.py",
            "abx",
            "ABX_REPORT.md",
            "ABX_REPORT_GEN1-4_ARCHIVE.md",
            "tests/test_bedrock_pricing.py",
            "tests/test_cache_reporting.py",
        ],
    }


def test_no_answer_key_needle_is_known_until_a_package_supplies_them() -> None:
    found = run("""
import json, os, tempfile
from autonomous_agent.harness import arm_isolation
path = os.path.join(tempfile.mkdtemp(), "stream-b-1.jsonl")
open(path, "w", encoding="utf-8").write("cat tasks.py | grep 'hypothesis='\\n")
print(json.dumps({"needles": list(arm_isolation.REGISTRY_NEEDLES),
                  "mentions": arm_isolation.registry_mentions(path)}))
""")
    assert found == {"needles": [], "mentions": 0}


def test_the_engine_usage_and_report_text_name_no_suite_path() -> None:
    found = run("""
import contextlib, io, json
from autonomous_agent.harness import adhoc_arm, arm_run, corpus
out = io.StringIO()
with contextlib.redirect_stdout(out), contextlib.suppress(SystemExit):
    arm_run.build_parser().parse_args(["--help"])
poly = corpus.Corpus(name="estate", clone_url="", branch="", pinned_sha="", kind="polyrepo")
print(json.dumps({"doc": arm_run.__doc__, "help": out.getvalue(),
                  "pin": arm_run._corpus_pin(poly), "list": adhoc_arm.how_to_list(poly),
                  "document": corpus.pin_document_name("estate")}))
""")
    assert "python -m autonomous_agent.harness.arm_run" in str(found["doc"])
    assert "--tasks" in str(found["help"])
    for text in found.values():
        assert NAME not in str(text), text
    assert found["pin"] == "`estate` — 0 repositories pinned by sha (`estate.json`)"
    assert found["list"] == "the member names of estate.json"
    assert found["document"] == "estate.json"


def test_a_plugin_whose_package_is_gone_is_left_out_and_any_other_failure_raises() -> None:
    found = run("""
import json, sys
from importlib import metadata
class Entry:
    def __init__(self, name, value, error):
        self.name, self.value, self.error = name, value, error
    def load(self):
        raise self.error
entries = [Entry("gone", "gone_package", ModuleNotFoundError("no gone_package", name="gone_package"))]
real = metadata.entry_points
metadata.entry_points = lambda **kw: entries if kw.get("group") == "autonomous_agent.plugins" else real(**kw)
import autonomous_agent.harness as harness
out = {"loaded": list(harness.PLUGINS)}
entries[:] = [Entry("broken", "there", ModuleNotFoundError("no other", name="other_module"))]
try:
    harness.load_plugins()
except ModuleNotFoundError as error:
    out["raised"] = error.name
print(json.dumps(out))
""")
    assert found == {"loaded": [], "raised": "other_module"}
