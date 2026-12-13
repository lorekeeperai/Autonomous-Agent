"""Exit-criteria test for the ABX names: harness module, report, heading.

The trial runner is `abx_harness.py` (test file `test_abx_harness.py`); `ag_ab.py`, the `ag`/`AG`
prefixes (`AG_RUN_STAMP`, the title `# AG A/B smoke test`) and the report name `AA_REPORT.md` are
retired names:

- the current module imports; the retired files are absent;
- no scanned source holds an *executable* reference to a retired name;
- every *prose* mention of a retired name sits within one line of a `dd/mm/2026` date - a dated
  rename sentence, not a live name. The archived full `CLAUDE` document under `docs/` is outside
  the rule;
- the renderer says the current heading and never the retired names.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Gate, Trial
from autonomous_agent.harness.accounting import Metrics, Usage
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK

ROOT = Path(__file__).resolve().parents[2]
SELF = Path(__file__).resolve()

#: Substrings whose every mention must sit beside a date. `ag_ab` also catches the retired
#: module name `ag_ab_smoketest.py`.
RETIRED_NAMES = ("ag_ab", "AG A/B", "AG_RUN_STAMP", "AA_REPORT")

#: Shapes that are a live reference whatever the surrounding prose says.
LIVE_REFERENCE = re.compile(
    r"\.ag_ab\b|/ag_ab\.py|import ag_ab\b"
    r"|environ\S*AG_RUN_STAMP|REPORT_NAME\s*=\s*\"AA_REPORT\.md\""
)

DATE = re.compile(r"\b\d{2}/\d{2}/2026\b")

HEADING = (
    "# A/B/X benchmark: one execution of arm A (single agent, no Lorekeeper), "
    "arm B (single agent, with Lorekeeper) and arm X (the pipeline)"
)


def _scanned_files() -> list[Path]:
    files = [
        *(ROOT / "autonomous_agent").rglob("*.py"),
        *(ROOT / "tests" / "harness").glob("*.py"),
        ROOT / "pyproject.toml",
        ROOT / "autonomous_agent.example.toml",
        *(ROOT / "docs").glob("*.md"),
    ]
    return sorted(f for f in files if f.resolve() != SELF and f.name != "CLAUDE.full-2026-08-22.md")


def _one_trial(arm: str) -> Trial:
    t = Trial(task_id=SAMPLE_TASK.id, arm=arm, trial=1, status="ok")
    t.metrics = Metrics(
        wall_clock_s=100.0,
        usage=Usage(input_tokens=1_000_000, output_tokens=10_000),
        tool_calls=5,
        implement_code=True if arm == "x" else None,
    )
    t.score.gate_ran = True
    t.score.compiled = True
    return t


def test_exit_criteria_abx_naming(tmp_path: Path) -> None:
    # --- the module and its test file ------------------------------------------------------------
    harness = importlib.import_module("autonomous_agent.harness.abx_harness")
    assert hasattr(harness, "run_trial") and hasattr(harness, "summarise")
    for present, absent in (
        ("autonomous_agent/harness/abx_harness.py", "autonomous_agent/harness/ag_ab.py"),
        ("tests/harness/test_abx_harness.py", "tests/harness/test_ag_ab.py"),
    ):
        assert (ROOT / present).is_file(), f"{present} missing"
        assert not (ROOT / absent).exists(), f"{absent} still present"

    # --- references: no live one, every mention dated --------------------------------------------
    for path in _scanned_files():
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            where = f"{path.relative_to(ROOT)}:{i + 1}"
            assert not LIVE_REFERENCE.search(line), f"{where}: live reference: {line.strip()[:120]}"
            if any(name in line for name in RETIRED_NAMES):
                window = " ".join(lines[max(0, i - 1) : i + 2])
                assert DATE.search(window), f"{where}: undated mention: {line.strip()[:120]}"

    # --- the renderer: the requested heading, never the retired prefix --------------------------
    task = SAMPLE_TASK
    smoke = abx_benchmark.render_report(
        task=task,
        corpus=SAMPLE_CORPUS,
        trials={"a": [_one_trial("a")], "b": [_one_trial("b")], "x": [_one_trial("x")]},
        gate=Gate(enabled=False),
        model="us.anthropic.claude-opus-5",
        layout="mono",
        run_id="naming",
        run_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        timeouts={"a": 5400, "b": 5400, "x": 3900},
        deviations=[],
        started_at=0.0,
        arms=("a", "b", "x"),
    )
    assert smoke.splitlines()[0] == HEADING
    assert "AG " + "A/B" not in smoke and "ag_" + "ab" not in smoke
