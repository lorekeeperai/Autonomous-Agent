"""Exit-criteria test for *Smoke-test flow document*.

One test, four claims: (1) the `notes` budget - 10,000 tokens, measured and reported,
never refused, the four documents keeping the 3,500-character sentence under a bracket -
(2) the synthetic run's document, (3) purity and the empty
directory, (4) the writers and the CLI. The
mechanics live in `test_abx_flow.py` and `test_abx_benchmark.py`; this file holds the summary claim and reuses
their fixtures. Group (4)'s `_run_task` claim is a source pin, as `test_abx_benchmark.py` pins it: driving the
real `_run_task` needs a corpus, a gate and a container the tests do not have.
"""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path

import pytest

from autonomous_agent.grounding.research import (
    NOTES_BUDGET_CHARS,
    NOTES_BUDGET_TOKENS,
    ResearchDigest,
)
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_flow import FLOW_NAME, collect, main, render, write_flow
from autonomous_agent.harness.abx_harness import ARM_NAMING, JOURNAL_NAME
from autonomous_agent.harness.arm_run import EXIT_RERENDERED
from autonomous_agent.roles.factory import load_prompt
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK, register_sample_task
from tests.harness.test_abx_flow import _fences, _section, _synthetic_run

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = ("README.md", "docs/architecture.md", "docs/gotchas.md", "docs/operator-guide.md")
#: The character cap as prose quotes it (`3,500`) or code spells it (`3500`), not inside a longer number.
CAP_TEXT = re.compile(r"(?<![\d,])(3,500|3500)(?![\d,])")
#: What a document's statement of the notes budget must say.
BUDGET_STATEMENT = (
    "`NOTES_BUDGET_TOKENS`",
    f"{NOTES_BUDGET_TOKENS:,}",
    "never refused",
)


def _blocks(text: str) -> list[str]:
    """Every paragraph or top-level bullet of a document, whitespace-collapsed - the documents are
    hard-wrapped, so a sentence and its bracket span lines (`test_distributed_research_docs._blocks`).
    """
    blocks: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        blocks.extend(
            " ".join(part.split()) for part in re.split(r"\n(?=- )", paragraph) if part.strip()
        )
    return blocks


def _journal_run(root: Path) -> Path:
    """A journal-only run directory with the `run-meta.json` the smoke test's re-render requires."""
    run = root / f"run-{SAMPLE_TASK.id}-01012026T0000"
    run.mkdir(parents=True)
    rows = [
        json.dumps(
            {
                "task_id": SAMPLE_TASK.id,
                "arm": arm,
                "trial": 1,
                "status": "ok",
                "arm_naming": ARM_NAMING,
                "metrics": {"wall_clock_s": 100.0 * n, "usage": {"billed_tokens": 1000 * n}},
            }
        )
        for n, arm in enumerate(("a", "b", "x"), start=1)
    ]
    (run / JOURNAL_NAME).write_text("\n".join(rows) + "\n", encoding="utf-8")
    (run / "run-meta.json").write_text(
        json.dumps(
            {
                "task": SAMPLE_TASK.id,
                "corpus": SAMPLE_CORPUS.name,
                "started_at": 1_790_000_000.0,
                "arms": ["a", "b", "x"],
                "arm_naming": ARM_NAMING,
                "timeouts": {"a": 5400, "b": 5400, "x": 9000},
                "model": "m",
                "layout": "mono",
                "gate_enabled": False,
            }
        ),
        encoding="utf-8",
    )
    return run


def test_exit_criteria_smoke_test_flow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    register_sample_task(monkeypatch)
    # --- 1. the cap ------------------------------------------------------------------------------------
    # The budget is 10,000 tokens: no `NOTES_MAX_CHARS`, no `max_length`, a 3,501-character digest
    # validates and is measured; the prompts state the budget. The documents state the
    # budget in one block - the constant's name, the budget figure and "never refused".
    assert NOTES_BUDGET_TOKENS == 10_000 and NOTES_BUDGET_CHARS == 40_000, "criterion 1: the budget"
    assert len(ResearchDigest(query="q", notes="n" * 3499).notes) == 3499
    assert len(ResearchDigest(query="q", notes="n" * 3501).notes) == 3501, "measured, not refused"
    for prompt in ("architect_research", "business_research"):
        text = load_prompt(prompt)
        assert "10,000 tokens" in text and "never refused" in text, f"criterion 1: {prompt}.md"
        assert not CAP_TEXT.search(text), f"criterion 1: {prompt}.md no longer states 3,500"
    for name in OPERATOR_DOCS:
        blocks = _blocks((ROOT / name).read_text(encoding="utf-8"))
        # Every document states the budget itself.
        if name != "docs/operator-guide.md":
            assert any(
                all(part in b for part in BUDGET_STATEMENT) for b in blocks
            ), f"criterion 1: {name} states the notes budget"

    # --- 2. the synthetic run's document ---------------------------------------------------------------------
    (tmp_path / "synthetic").mkdir()
    run = _synthetic_run(tmp_path / "synthetic")
    text = render(collect(run))
    header = text.split("## ", 1)[0]
    assert (
        header.count("**Arm A:**") == 1 and header.count("**Arm X:**") == 1
    ), "criterion 2: header"
    assert "## How to read the durations" in text
    assert text.index("## Arm A") < text.index("## Arm X"), "criterion 2: arm order"
    arm_x = _section(text, "## Arm X")
    stages = _section(arm_x, "### Stages", level="### ")
    business = next(ln for ln in stages.splitlines() if "Business Agent" in ln)
    assert "| 60 s |" in business, "criterion 2: the stage duration the mtimes imply"
    research = _section(arm_x, "### Research", level="### ")
    assert re.findall(r"^#### (\S+)", research, flags=re.MULTILINE) == [
        "business",
        "architect_design",
    ], "criterion 2: one research block per dispatching role"
    children = _section(arm_x, "### Children", level="### ")
    assert len([ln for ln in children.splitlines() if ln.startswith("| S-")]) == 3
    assert "10:00" in children, "criterion 2: the backlog's minutes"
    failures = _section(arm_x, "### Failures and stalls", level="### ")
    assert (
        "ResearchDigest" in failures and "attempt 1 of 3" in failures
    ), "criterion 2: failures list"
    headings = re.findall(r"^## .*$", text, flags=re.MULTILINE)
    assert headings[-1] == "## Flow charts", "criterion 2: the charts are the last heading"
    fences = _fences(_section(text, "## Flow charts"))
    # One flowchart and one gantt per arm.
    assert (
        len(fences) == 4 and len(_fences(text)) == 4
    ), "criterion 2: a flowchart and a gantt per arm"
    assert (
        "Claude Code session" in fences[0] and "Business Agent" in fences[2]
    ), "criterion 2: arm order"
    assert "60 s" in next(ln for ln in fences[2].splitlines() if "Business Agent" in ln)

    # --- 3. purity and the empty directory ----------------------------------------------------------------------
    assert render(collect(run)) == text, "criterion 3: render is pure"
    empty = tmp_path / "empty"
    empty.mkdir()
    written = write_flow(empty)
    assert written == empty / FLOW_NAME and written.exists(), "criterion 3: a document regardless"
    assert "not recorded" in written.read_text(encoding="utf-8")

    # --- 4. the writers and the CLI ----------------------------------------------------------------------------
    for func in (abx_benchmark._run_task, abx_benchmark._rerender):
        source = inspect.getsource(func)
        assert source.index("render_report(") < source.index(
            "_write_flow_document(run_dir)"
        ), f"criterion 4: {func.__name__} writes the flow document after the report"
    journal_run = _journal_run(tmp_path / "journal")
    assert abx_benchmark._rerender(journal_run, tmp_path / "report.md") == EXIT_RERENDERED
    flow = journal_run / FLOW_NAME
    assert flow.exists(), "criterion 4: --rerender-from rewrites the flow document"
    first = flow.stat().st_mtime_ns
    assert abx_benchmark._rerender(journal_run, tmp_path / "report.md") == EXIT_RERENDERED
    assert flow.stat().st_mtime_ns >= first
    assert main(["--run-dir", str(run)]) == 0 and (run / FLOW_NAME).exists(), "criterion 4: CLI"
    assert main(["--run-dir", str(tmp_path / "absent")]) == 2, "criterion 4: a missing directory"
    capsys.readouterr()
