"""The per-arm charts cover each trial of a run with several.

A run with several trials gets one chart per arm and trial under the same three headings (the
trial is in each chart's title). A run of one trial per arm gets one chart per arm.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import flow_facts, flow_gantt
from autonomous_agent.harness.activity_log import read_events
from tests.harness.recorded_runs import run_dirs
from tests.harness.test_aa863_facts_dump_per_trial import TASK, _multi_trial, run_of

#: A fixed epoch (10:00:00 UTC of one day); the synthetic containers are laid out from it.
T0 = 1794477600.0


def _containers(run_dir: Path, trial: int) -> None:
    """A Business session of `trial` in its arm-X directory: launched and exited, timestamped."""
    x_dir = run_dir / "aa-runs" / f"{TASK}-x-{trial}"
    base: dict[str, Any] = {
        "name": f"aa-{x_dir.name}-role-business-1",
        "kind": "role",
        "role": "business",
        "label": "business",
        "story": None,
        "job": None,
        "attempt": 1,
        "image": "aa-business:synthetic",
    }
    start = T0 + 600 * trial
    rows = [
        {**base, "status": "launched", "exit_code": None, "elapsed_s": 0.0, "at": start},
        {**base, "status": "exited", "exit_code": 0, "elapsed_s": 40.0 * trial, "at": start + 40},
    ]
    (x_dir / "containers.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def _run(root: Path, trials: int) -> Path:
    run_dir = run_of(root, trials)
    for trial in range(1, trials + 1):
        _containers(run_dir, trial)
    return run_dir


def _blocks(section: str) -> list[str]:
    """The rendered fragments of one section: each a mermaid block with its legend and Times."""
    return ["```mermaid\n" + part for part in section.split("```mermaid\n")[1:]]


def _title(block: str) -> str:
    return next(line for line in block.splitlines() if line.startswith("    title "))


# --- the charts ---------------------------------------------------------------------------------


def test_a_two_trial_run_renders_one_chart_per_arm_and_trial(tmp_path: Path) -> None:
    run_dir = _run(tmp_path, 2)
    facts = flow_facts.collect(run_dir)
    events = read_events(run_dir)
    for key in ("x", "a", "b"):
        blocks = _blocks(flow_gantt.render_key(key, facts, events))
        assert len(blocks) == 2, key
        for number, block in enumerate(blocks, start=1):
            # Every gantt rule holds on each chart: label length, no colon, line length.
            assert flow_gantt.lint_block(block) == [], (key, number)
            assert f"trial {number} of 2" in _title(block), _title(block)
    # Each chart is its own trial's record: the stream, the session bar, the tree it names.
    a1, a2 = _blocks(flow_gantt.render_key("a", facts, events))
    assert "`stream-a-1.jsonl`" in a1 and "`stream-a-2.jsonl`" not in a1
    assert "`stream-a-2.jsonl`" in a2 and "`stream-a-1.jsonl`" not in a2
    assert "2026-11-12 10:01:00" in a1 and "2026-11-12 10:02:00" in a2
    x1, x2 = _blocks(flow_gantt.render_key("x", facts, events))
    assert f"`aa-runs/{TASK}-x-1/containers.jsonl`" in x1 and f"{TASK}-x-2" not in x1
    assert f"`aa-runs/{TASK}-x-2/containers.jsonl`" in x2 and f"{TASK}-x-1" not in x2
    assert "2026-11-12 10:10:00" in x1 and "2026-11-12 10:20:00" in x2
    # The harness chart is one chart: it is the run's, not a trial's.
    assert len(_blocks(flow_gantt.render_key("harness", facts, events))) == 1


def test_the_cli_keeps_the_three_headings_and_splices_every_trial_under_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = _run(tmp_path, 2)
    assert flow_gantt.main([str(run_dir)]) == 0
    out = capsys.readouterr().out
    for heading in flow_gantt.HEADINGS.values():
        assert out.count(heading + "\n") == 1
    assert out.count("```mermaid") == 1 + 3 * 2
    flow = tmp_path / "FLOW.md"
    flow.write_text(
        "# Flow\n\n## Gantt - Harness\n\n(rendered by flow_gantt)\n\n## Gantt — arm X\n\n"
        "(rendered by flow_gantt)\n\n## Gantt — arm A\n\n(rendered by flow_gantt)\n\n"
        "## Gantt — arm B\n\n(rendered by flow_gantt)\n\n## Research dispatches\n\nkept\n",
        encoding="utf-8",
    )
    assert flow_gantt.main([str(run_dir), "--into", str(flow)]) == 0
    text = flow.read_text(encoding="utf-8")
    assert text.endswith("## Research dispatches\n\nkept\n")
    for key in ("x", "a", "b"):
        section = text.split(flow_gantt.HEADINGS[key] + "\n\n", 1)[1].split("\n## ", 1)[0]
        blocks = _blocks(section)
        assert [f"trial {n} of 2" in _title(b) for n, b in enumerate(blocks, 1)] == [True, True]
        assert all(flow_gantt.lint_block(block.rstrip("\n") + "\n") == [] for block in blocks)
    # Idempotent: a second splice writes the same bytes.
    assert flow_gantt.main([str(run_dir), "--into", str(flow)]) == 0
    assert flow.read_text(encoding="utf-8") == text


def test_a_one_trial_run_renders_each_chart_as_it_did(tmp_path: Path) -> None:
    run_dir = _run(tmp_path, 1)
    facts = flow_facts.collect(run_dir)
    events = read_events(run_dir)
    for key in flow_gantt.KEYS:
        rendered = flow_gantt.render_key(key, facts, events)
        assert rendered == flow_gantt.render(flow_gantt.build(key, facts, events))
        assert len(_blocks(rendered)) == 1 and "trial" not in _title(rendered)
    assert "`stream-a-1.jsonl`" in flow_gantt.render_key("a", facts, events)


def test_a_recorded_multi_trial_run_renders_a_lint_clean_chart_per_trial() -> None:
    multi = [r for r in run_dirs() if _multi_trial(r.path)]
    multi = [r for r in multi if (r.path / "trials.jsonl").is_file()]
    if not multi:
        pytest.skip("no recorded multi-trial run in this checkout")
    for recorded in multi:
        facts = flow_facts.collect(recorded.path)
        events = read_events(recorded.path)
        for key in ("x", "a", "b"):
            numbers = sorted(facts["trials"].get(key, {}), key=int)
            blocks = _blocks(flow_gantt.render_key(key, facts, events))
            assert len(blocks) == len(numbers), (recorded.id, key)
            for number, block in zip(numbers, blocks, strict=True):
                assert flow_gantt.lint_block(block) == [], (recorded.id, key, number)
                assert f"trial {number} of {len(numbers)}" in _title(block)


# --- the exit-criteria skeleton -----------------------------------------------------------------
