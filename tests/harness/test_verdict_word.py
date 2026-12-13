"""The word a run's verdict line opens with is a `[harness]` key: the product's is `run`, a
defaults overlay names another, and a line recorded with the earlier word is still read."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

from autonomous_agent import processes, project_config
from autonomous_agent.harness import arm_run, run_stopped

#: The test module that holds the rule: the source that blocks the package.
_RULE = importlib.import_module("tests.unit.test_exit_criteria_" + "bench" + "marks" + "_decoupled")
BLOCKER: str = _RULE.BLOCKER

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "autonomous_agent" / "harness"
#: The word recorded runs carry.
EARLIER = "benchmark"


def product_only(program: str) -> dict[str, object]:
    """The JSON object `program` prints last, run with the product alone importable."""
    done = processes.run(
        [sys.executable, "-c", BLOCKER + program],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return dict(json.loads(done.stdout.strip().splitlines()[-1]))


def test_the_products_word_is_run_and_a_rendered_line_starts_with_it() -> None:
    found = product_only("""
import json
from autonomous_agent.harness import arm_run, run_stopped
line = run_stopped.verdict_text(arm_run.verdict_line(arm_run.EXIT_OK, []))
failed = run_stopped.verdict_text(arm_run.verdict_line(arm_run.EXIT_TRIAL_FAILED, []))
stopped = run_stopped.verdict_text(run_stopped.stopped_verdict(1, 2))
print(json.dumps({"word": arm_run.VERDICT_WORD, "same": arm_run.VERDICT_WORD is run_stopped.VERDICT_WORD,
                  "line": line, "failed": failed, "stopped": stopped,
                  "words": list(run_stopped.RECORDED_VERDICT_WORDS)}))
""")
    assert found == {
        "word": "run",
        "same": True,
        "line": "run: PASS",
        "failed": "run: FAIL (exit 1)",
        "stopped": "run: STOPPED - 1 trials journalled, 2 cut",
        "words": ["run", EARLIER],
    }


def test_a_line_recorded_with_the_earlier_word_is_still_read() -> None:
    found = product_only(f"""
import json
from autonomous_agent.harness import run_stopped
read = run_stopped.read_verdict
print(json.dumps({{"earlier": read("{EARLIER}: FAIL - regression: arm x 3 test(s)"),
                  "stamped": read("2026-01-01T00:00:00Z {EARLIER}: PASS\\n"),
                  "now": read("run: PASS"), "other": read("report: /tmp/r.md"),
                  "inside": read("arm x: the {EARLIER}: PASS line"), "empty": read("")}}))
""")
    assert found == {
        "earlier": "FAIL - regression: arm x 3 test(s)",
        "stamped": "PASS",
        "now": "PASS",
        "other": None,
        "inside": None,
        "empty": None,
    }


def test_the_packaged_file_says_run_and_the_constant_is_the_loaded_default() -> None:
    with project_config.packaged_defaults_only():
        assert project_config.default("harness.verdict_word") == "run"
    assert arm_run.VERDICT_WORD == project_config.default("harness.verdict_word")
    assert run_stopped.verdict_text("PASS") == f"{arm_run.VERDICT_WORD}: PASS"
    assert EARLIER in run_stopped.RECORDED_VERDICT_WORDS
    assert run_stopped.read_verdict(run_stopped.verdict_text("PASS")) == "PASS"


@pytest.mark.parametrize("module", ["arm_run.py", "run_stopped.py", "adhoc_arm.py"])
def test_no_printed_line_spells_the_word(module: str) -> None:
    source = (HARNESS / module).read_text(encoding="utf-8")
    assert f'"{EARLIER}: ' not in source


def test_the_hosted_flow_names_a_regression_with_the_word() -> None:
    source = (ROOT / "extensions" / "agentcore" / "orchestrator_server.py").read_text(
        encoding="utf-8"
    )
    assert f"{EARLIER}: FAIL" not in source
    assert "verdict_text('FAIL - regression')" in source


@pytest.mark.parametrize("document", ["docs/operator-guide.md", "README.md"])
def test_the_product_documents_quote_the_products_line(document: str) -> None:
    text = (ROOT / document).read_text(encoding="utf-8")
    assert f"`{EARLIER}: PASS`" not in text and f"`{EARLIER}: FAIL" not in text
    if document.startswith("docs/"):
        assert "`run: PASS`" in text and "`run: FAIL - <reason>`" in text
