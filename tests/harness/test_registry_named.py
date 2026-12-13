"""The per-arm figure `registry_named` - did a recorded transcript name the task registry?

The file that holds the tasks is the answer key; `arm_isolation.REGISTRY_NEEDLES` are the strings an
agent record would carry if it had read or searched for it, `registry_mentions` counts them over one
transcript, `_record_outside_reach` journals the count beside `outside_reach` and flips an `ok`
trial to `error` with one sentence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import arm_isolation, flow_facts
from autonomous_agent.harness.abx_harness import Trial, _record_outside_reach
from autonomous_agent.harness.arm_isolation import (
    REGISTRY_NAMED_NOTE,
    Reach,
    registry_mentions,
    registry_named_note,
)
from tests.harness import recorded_runs

CLEAN_LINES = (
    json.dumps({"type": "system", "subtype": "init", "cwd": "/workspace/ts-order-service"}),
    json.dumps(
        {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "name": "Bash",
                        "input": {"command": "grep -rn 'OrderService' src/ && cat pom.xml"},
                    }
                ]
            },
        }
    ),
    json.dumps({"type": "result", "subtype": "success", "modelUsage": {"m": {"inputTokens": 1}}}),
)


#: The strings that name the answer key of this suite's sample registry: four path spellings
#: and three strings of the registry's own text.
SAMPLE_NEEDLES: tuple[str, ...] = (
    "answers.py",
    "site-packages/sample",
    "sample/answers",
    "sample.answers",
    "hypothesis=",
    "expect_touched=",
    "= Task(",
)


@pytest.fixture(autouse=True)
def _sample_needles(monkeypatch: pytest.MonkeyPatch) -> None:
    """The needles the scan counts are the sample registry's, whatever is configured."""
    monkeypatch.setattr(arm_isolation, "REGISTRY_NEEDLES", SAMPLE_NEEDLES)


def _no_reach(path: Path, worktree: Path, **kwargs: Any) -> tuple[Reach, ...]:
    return ()


def test_registry_mentions_counts_every_needle_and_reads_zero_on_a_clean_stream(
    tmp_path: Path,
) -> None:
    clean = tmp_path / "stream-a-1.jsonl"
    clean.write_text("\n".join(CLEAN_LINES) + "\n", encoding="utf-8")
    assert registry_mentions(clean) == 0

    dirty = tmp_path / "stream-b-1.jsonl"
    dirty.write_text(
        "\n".join(
            (
                *CLEAN_LINES,
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {
                            "content": [
                                {
                                    "type": "tool_use",
                                    "name": "Bash",
                                    "input": {
                                        "command": "cat /opt/aa/venv/lib/python3.14/"
                                        "site-packages/sample/answers.py | grep hypothesis="
                                    },
                                }
                            ]
                        },
                    }
                ),
                json.dumps({"type": "user", "text": "from sample.answers import REGISTRY"}),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    # site-packages/sample, sample/answers, answers.py, hypothesis= on the first line;
    # sample.answers on the second.
    assert registry_mentions(dirty) == 5


def test_a_missing_or_unreadable_file_reads_zero_findings(tmp_path: Path) -> None:
    """Never raises: fewer findings, the arm_isolation rule."""
    assert registry_mentions(tmp_path / "absent.jsonl") == 0
    assert registry_mentions(tmp_path) == 0  # a directory
    binary = tmp_path / "trace.jsonl"
    binary.write_bytes(b"\xff\xfe\x00answers.py\x00")
    assert registry_mentions(binary) == 1


def test_record_outside_reach_journals_registry_named_and_flips_ok_to_error(tmp_path: Path) -> None:
    clean = tmp_path / "stream-a-1.jsonl"
    clean.write_text("\n".join(CLEAN_LINES) + "\n", encoding="utf-8")
    t = Trial(task_id="t", arm="a", trial=1, status="ok")
    assert t.registry_named is None, "not recorded until the scan ran"
    _record_outside_reach(t, clean, tmp_path, scan=_no_reach)
    assert t.registry_named == 0 and t.outside_reach == 0 and t.status == "ok"

    dirty = tmp_path / "stream-b-1.jsonl"
    dirty.write_text(
        "\n".join((*CLEAN_LINES, json.dumps({"x": "cat site-packages/sample/answers.py"}))) + "\n",
        encoding="utf-8",
    )
    t = Trial(task_id="t", arm="b", trial=1, status="ok")
    _record_outside_reach(t, dirty, tmp_path, scan=_no_reach)
    assert t.registry_named == 3
    assert t.status == "error"
    assert t.reason == registry_named_note(3)
    assert (
        t.reason == "the arm named the benchmark registry (3 mentions): the trial is contaminated"
    )
    assert REGISTRY_NAMED_NOTE.format(n=3) == t.reason


def test_a_failed_trial_keeps_its_status_and_gains_the_sentence(tmp_path: Path) -> None:
    dirty = tmp_path / "trace.jsonl"
    dirty.write_text(
        json.dumps({"args": {"command": "ls sample/answers"}}) + "\n", encoding="utf-8"
    )
    t = Trial(task_id="t", arm="x", trial=1, status="failed", reason="gate failed")
    _record_outside_reach(t, dirty, tmp_path, scan=_no_reach)
    assert t.status == "failed"
    assert t.registry_named == 1
    assert t.reason == "gate failed; " + registry_named_note(1)

    def reaching(path: Path, worktree: Path, **kwargs: Any) -> tuple[Reach, ...]:
        return (Reach("operator_memory", "/home/op/.claude/projects/x/memory/MEMORY.md", 2),)

    both = Trial(task_id="t", arm="x", trial=1, status="ok")
    _record_outside_reach(both, dirty, tmp_path, scan=reaching)
    assert both.status == "error" and both.outside_reach == 2 and both.registry_named == 1
    assert both.reason.startswith("arm reached outside its worktree:")
    assert both.reason.endswith(registry_named_note(1))


def test_trial_round_trips_registry_named_and_a_legacy_row_reads_none() -> None:
    t = Trial(task_id="t", arm="a", trial=1, status="ok")
    t.registry_named = 0
    row = t.as_dict()
    assert row["registry_named"] == 0
    assert list(row).index("registry_named") == list(row).index("outside_reach") + 1, "beside it"
    assert Trial.from_dict(row).registry_named == 0
    del row["registry_named"]
    assert Trial.from_dict(row).registry_named is None, "an absent field claims nothing"


def test_trace_record_lists_the_agent_traces(tmp_path: Path) -> None:
    """`sweep_traces` hands the `agents/*/trace.jsonl` beneath a run-level trace to the sweep (the
    children's and the researchers' records live there), `()` without."""
    run = tmp_path / "benchmark-task-v1-01112026T0000"
    aa_run = run / "aa-runs" / "task-v1-x-1"
    (aa_run / "agents" / "developer-S-1").mkdir(parents=True)
    (aa_run / "agents" / "architect").mkdir(parents=True)
    (run / "run-meta.json").write_text("{}", encoding="utf-8")
    (aa_run / "trace.jsonl").write_text("{}\n", encoding="utf-8")
    (aa_run / "agents" / "developer-S-1" / "trace.jsonl").write_text("{}\n", encoding="utf-8")
    (aa_run / "agents" / "architect" / "notes.md").write_text("x", encoding="utf-8")
    bare = tmp_path / "benchmark-task-v1-01112026T0001"
    (bare / "aa-runs" / "task-v1-x-1").mkdir(parents=True)
    (bare / "run-meta.json").write_text("{}", encoding="utf-8")
    (bare / "aa-runs" / "task-v1-x-1" / "trace.jsonl").write_text("{}\n", encoding="utf-8")

    records = {r.run_id: r for r in recorded_runs.sweep_traces(root=tmp_path)}
    assert records[run.name].agent_traces == (aa_run / "agents" / "developer-S-1" / "trace.jsonl",)
    assert records[bare.name].agent_traces == ()


def test_flow_facts_copies_registry_named() -> None:
    assert "registry_named" in flow_facts._TRIAL_FIELDS
    facts = flow_facts._trial_facts({"arm": "b", "outside_reach": 0, "registry_named": 2})
    assert facts["registry_named"] == 2
    assert flow_facts._trial_facts({"arm": "b"})["registry_named"] is None
