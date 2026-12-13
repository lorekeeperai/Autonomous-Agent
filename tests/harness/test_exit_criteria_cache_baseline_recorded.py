"""The cache baseline of a run is recorded.

A run says which dependency snapshot its arms were seeded from - path, per-kind size and a manifest
digest - in run-meta, on every journal row and in the report's deviation line, so two runs on
different snapshots are never pooled as one generation. Every snapshot here is built under
`tmp_path`; the operator's real one is never read.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

from autonomous_agent.harness import abx_flow
from autonomous_agent.harness.abx_harness import (
    ARM_NAMING,
    Gate,
    Trial,
    cache_baseline_digest_of,
    contained_arms_deviation,
    record_cache_baseline,
    summarise,
)
from autonomous_agent.harness.accounting import Metrics, Usage
from autonomous_agent.harness.arm_cache import (
    MAVEN_CLAUSE_TEMPLATE,
    BaselineRecord,
    cache_baseline_deviation,
    describe_baseline,
    digest_of_meta,
    seed_trial_cache,
)
from autonomous_agent.harness.arm_run import RUN_META_NAME, _deviations_for, _write_run_meta
from autonomous_agent.harness.scoring import Score
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK

PROJECT = Path(__file__).resolve().parent.parent.parent
FEATURE = "Cache baseline recorded"
DOCUMENTS = ("docs/gotchas.md", "docs/operator-guide.md")
TASK = SAMPLE_TASK
CORPUS = SAMPLE_CORPUS


def _snapshot(root: Path) -> Path:
    base = root / "snapshot"
    (base / "m2" / "repository" / "org" / "x").mkdir(parents=True)
    (base / "m2" / "repository" / "org" / "x" / "x-1.0.jar").write_bytes(b"jar")
    (base / "npm").mkdir()
    (base / "go").mkdir()
    return base


def test_exit_criteria_cache_baseline_recorded(tmp_path: Path) -> None:
    # --- (1) a snapshot is described once: counts, bytes, a 64-hex digest, the offline clause ---
    record = describe_baseline(_snapshot(tmp_path))
    assert record is not None, "criterion 1"
    assert record.kinds["m2"].files == 1 and record.kinds["m2"].bytes == 3
    assert record.digest == hashlib.sha256(b"org/x/x-1.0.jar\t3").hexdigest()
    assert record.short == record.digest[:12] and record.maven_offline is True
    assert cache_baseline_deviation(record).startswith(
        f"Maven ran offline from snapshot {record.short} ("
    )
    assert describe_baseline(None) is None
    assert cache_baseline_deviation(None) == "Maven ran online: no snapshot was seeded"
    assert BaselineRecord.from_dict(json.loads(json.dumps(record.as_dict()))) == record

    # --- (2) run-meta carries the record, or `unset`; the deviation carries the rendered clause ---
    run = tmp_path / "run"
    run.mkdir()

    def write(seeded_from: BaselineRecord | None = None) -> dict[str, object]:
        _write_run_meta(
            run,
            started_at=0.0,
            task=TASK,
            corpus=CORPUS,
            gate=Gate(enabled=False),
            model=None,
            layout="mono",
            arms=("a", "b", "x"),
            timeouts={},
            deviations=_deviations_for(
                arms=["a", "b", "x"],
                scheduling="concurrent",
                layout="mono",
                no_sandbox=False,
                skip_maven=False,
                dry_run=False,
                cache_baseline=seeded_from,
            ),
            arm_cache_baseline=seeded_from.as_dict() if seeded_from is not None else None,
        )
        loaded: dict[str, object] = json.loads((run / RUN_META_NAME).read_text(encoding="utf-8"))
        return loaded

    seeded = write(record)
    assert digest_of_meta(seeded) == record.digest, "criterion 2"
    seeded_deviations = [str(d) for d in list(seeded["deviations"])]  # type: ignore[call-overload]
    assert contained_arms_deviation(record) in seeded_deviations
    assert MAVEN_CLAUSE_TEMPLATE not in " ".join(seeded_deviations)
    unset = write()
    assert unset["arm_cache_baseline"] == "unset" and digest_of_meta(unset) == ""
    assert contained_arms_deviation(None) in [str(d) for d in list(unset["deviations"])]  # type: ignore[call-overload]

    # --- (3) every journal row carries the digest, read from the run's meta; a row without it reads "" ---
    t = Trial(task_id=TASK.id, arm="a", trial=1, status="ok")
    record_cache_baseline(t, run)
    assert t.cache_baseline_digest == "", "criterion 3: the meta on disk now says unset"
    write(record)
    record_cache_baseline(t, run)
    assert t.cache_baseline_digest == record.digest
    assert cache_baseline_digest_of(run) == record.digest
    assert (
        Trial.from_dict(json.loads(json.dumps(t.as_dict()))).cache_baseline_digest == record.digest
    )
    old = {"task_id": "t", "arm": "x", "trial": 1, "status": "ok", "arm_naming": ARM_NAMING}
    assert Trial.from_dict(old).cache_baseline_digest == ""

    # --- (4) two snapshots are never pooled -------------------------------------------------------
    one = Trial(task_id="t", arm="x", trial=1, status="ok")
    two = Trial(task_id="t", arm="x", trial=2, status="ok")
    for row, digest in ((one, "a" * 64), (two, "b" * 64)):
        row.metrics = Metrics(
            wall_clock_s=1.0, usage=Usage(input_tokens=1_000, output_tokens=10), implement_code=True
        )
        row.score = Score(gate_ran=True, compiled=True)
        row.cache_baseline_digest = digest
    mixed = summarise([one, two])["x"]
    assert mixed["same_snapshot"] is False and mixed["modelled_cost"]["usd_total"] is None
    assert "not_pooled" in mixed["modelled_cost"], "criterion 4"

    # --- (5) the flow document's header line names the snapshot ----------------------------------
    line = abx_flow._result_line(
        abx_flow.ArmRecord(
            arm="x",
            trial=1,
            started_at=None,
            finished_at=None,
            status="ok",
            reason="",
            wall_clock_s=1.0,
            turns=1,
            tool_calls=1,
            denied_tool_calls=0,
            cost_usd=None,
            billed_tokens=10,
            recall=None,
            no_regressions=None,
            gate_summary="",
            regressions=(),
            complete=None,
            implement_code=True,
            fan_out_developers=None,
            developer_fan_out={},
            cache_baseline_digest=record.digest,
        )
    )
    assert f" · cache {record.short}" in line, "criterion 5"

    # --- (6) the documents under docs/ name the record; the design names the feature --------------
    for name in DOCUMENTS:
        text = (PROJECT / name).read_text(encoding="utf-8")
        if name != "docs/operator-guide.md":
            assert "arm_cache_baseline" in text, f"criterion 6: {name} does not name the record"
    design = (PROJECT / ".sdd" / "DESIGN.md").read_text(encoding="utf-8")
    assert f"## Feature: {FEATURE}" in design

    # --- (7) a read-only snapshot seeds an owner-writable copy and stays read-only ---------------
    frozen = _snapshot(tmp_path / "frozen")
    for dirpath, _dirnames, filenames in os.walk(frozen, topdown=False):
        for name in filenames:
            (Path(dirpath) / name).chmod(0o444)
        Path(dirpath).chmod(0o555)
    modes = {p: stat.S_IMODE(p.stat().st_mode) for p in frozen.rglob("*")}
    try:
        frozen_cache = seed_trial_cache(frozen, tmp_path / "cache-x-1")
        assert "<offline>true</offline>" in (frozen_cache.m2 / "settings.xml").read_text(
            encoding="utf-8"
        )
        copied = [frozen_cache.m2, frozen_cache.npm, frozen_cache.go, *frozen_cache.m2.rglob("*")]
        assert all(
            p.stat().st_mode & stat.S_IWUSR for p in copied
        ), "criterion 7: copy not writable"
        assert {
            p: stat.S_IMODE(p.stat().st_mode) for p in frozen.rglob("*")
        } == modes, "criterion 7"
    finally:
        for dirpath, _dirnames, filenames in os.walk(frozen):
            Path(dirpath).chmod(0o755)
            for name in filenames:
                (Path(dirpath) / name).chmod(0o644)
