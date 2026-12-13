"""`flow_facts` reads a pair split across two
runs. `collect(run_dir, pair_with=other)` takes each arm from the run that has it: the secondary's arm
replaces the primary's when the primary has no row for it or a refusal at $0 (`status` not ok and
`bedrock_cost_usd` 0/None); otherwise the primary's stays. `facts["pair"]` names both directories and
the arms taken from the secondary; the CLI takes `--pair-with OTHER_RUN_DIR`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import flow_facts
from tests.harness.test_flow_facts import _jsonl, _trial, synthetic_run

ROOT = Path(__file__).resolve().parents[2]


def _rows(run: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run / "trials.jsonl").read_text().splitlines() if line]


def _primary(tmp_path: Path) -> Path:
    """The synthetic run with arm X refused at $0."""
    run = synthetic_run(tmp_path.joinpath("primary"))
    rows = [r for r in _rows(run) if r.get("arm") != "x"]
    rows.append(_trial("x", status="error", reason="refused", bedrock_cost_usd=0.0, metrics={}))
    _jsonl(run / "trials.jsonl", rows)
    (run / "diff-x-1.patch").unlink()
    return run


def _secondary(tmp_path: Path) -> Path:
    """The synthetic run holding only arm X, ok and priced."""
    run = synthetic_run(tmp_path.joinpath("secondary"))
    _jsonl(run / "trials.jsonl", [r for r in _rows(run) if r.get("arm") == "x"])
    for path in (*run.glob("stream-*-1.jsonl"), *run.glob("diff-a-1.patch")):
        path.unlink()
    return run


def test_secondary_fills_a_refused_arm(tmp_path: Path) -> None:
    primary, secondary = _primary(tmp_path), _secondary(tmp_path)
    alone = flow_facts.collect(primary)
    assert "pair" not in alone
    assert alone["arms"]["x"]["status"] == "error"
    assert alone["x"]["role_usage"] is None

    facts = flow_facts.collect(primary, pair_with=secondary)
    assert facts["pair"]["primary"] == str(primary)
    assert facts["pair"]["secondary"] == str(secondary)
    assert facts["pair"]["arms_from_secondary"] == ["x"]
    assert facts["pair"]["sources"] == {"a": "primary", "b": "primary", "x": "secondary"}
    x = facts["arms"]["x"]
    assert x["status"] == "ok" and x["bedrock_cost_usd"] == pytest.approx(16.8503)
    # The arm's own files come from the run its row came from.
    assert x["diff_files"] == ["pom.xml"]
    # The arm-X block (aa-runs/, the priced role usage) follows arm X to the secondary.
    assert facts["x"]["role_usage"] is not None
    # The agent arms stay the primary's, stream included.
    assert facts["arms"]["a"]["stream"] is not None
    assert facts["arms"]["b"]["bedrock_cost_usd"] == pytest.approx(3.2644)
    assert facts["run"]["id"] == primary.name


def test_primary_ok_arm_is_kept(tmp_path: Path) -> None:
    primary = synthetic_run(tmp_path.joinpath("primary"))
    secondary = synthetic_run(tmp_path.joinpath("secondary"))
    rows = [r for r in _rows(secondary) if r.get("arm") != "a"]
    rows.append(_trial("a", bedrock_cost_usd=99.0))
    _jsonl(secondary / "trials.jsonl", rows)
    facts = flow_facts.collect(primary, pair_with=secondary)
    assert facts["pair"]["arms_from_secondary"] == []
    assert facts["arms"]["a"]["bedrock_cost_usd"] != 99.0
    assert facts["arms"]["x"]["bedrock_cost_usd"] == pytest.approx(16.8503)

    # A refusal that spent money is a real attempt: the primary keeps it.
    rows = [r for r in _rows(primary) if r.get("arm") != "b"]
    rows.append(_trial("b", status="error", bedrock_cost_usd=1.5))
    _jsonl(primary / "trials.jsonl", rows)
    facts = flow_facts.collect(primary, pair_with=secondary)
    assert facts["arms"]["b"]["status"] == "error"
    assert "b" not in facts["pair"]["arms_from_secondary"]

    # An arm only the secondary has is taken from it.
    _jsonl(secondary / "trials.jsonl", [*_rows(secondary), _trial("c", bedrock_cost_usd=2.0)])
    facts = flow_facts.collect(primary, pair_with=secondary)
    assert facts["pair"]["arms_from_secondary"] == ["c"]
    assert facts["arms"]["c"]["bedrock_cost_usd"] == pytest.approx(2.0)


def test_cli_takes_pair_with(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    primary, secondary = _primary(tmp_path), _secondary(tmp_path)
    assert flow_facts.main([str(primary), "--pair-with", str(secondary)]) == 0
    dump = json.loads(capsys.readouterr().out)
    assert dump["pair"]["arms_from_secondary"] == ["x"]
    assert dump["arms"]["x"]["status"] == "ok"

    assert flow_facts.main([str(primary), "--pair-with", str(tmp_path / "missing")]) == 2
    assert "not a directory" in capsys.readouterr().err


def test_exit_criteria_flow_facts_pair_with(tmp_path: Path) -> None:
    """End to end as the operator runs it: the module as a subprocess over a split pair."""
    primary, secondary = _primary(tmp_path), _secondary(tmp_path)
    done = processes.run(
        [
            sys.executable,
            "-m",
            "autonomous_agent.harness.flow_facts",
            str(primary),
            "--pair-with",
            str(secondary),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    dump = json.loads(done.stdout)
    assert {arm: facts["status"] for arm, facts in dump["arms"].items()} == {
        "a": "ok",
        "b": "ok",
        "x": "ok",
    }
    assert dump["pair"] == {
        "primary": str(primary),
        "secondary": str(secondary),
        "arms_from_secondary": ["x"],
        "sources": {"a": "primary", "b": "primary", "x": "secondary"},
    }
    # The module docstring names the flag and the key.
    doc = flow_facts.__doc__ or ""
    assert "--pair-with" in doc and "pair" in doc
