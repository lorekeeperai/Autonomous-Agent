"""`autonomous_agent/harness/gate_scratch.py`: where the Node gate's copies and baseline clones live.
On AgentCore the working trees sit on EFS, where a gate command is many times slower than on local
disk, so the gate works on the session's local disk
when it has room - measured at run time - and falls back to the run directory with a recorded reason;
under the docker backend the answer is always the run directory."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Gate
from autonomous_agent.harness.arm_run import _write_run_meta
from autonomous_agent.harness.gate_scratch import (
    GATE_SCRATCH_ENV,
    GATE_SCRATCH_MIN_FREE_BYTES,
    SOURCE_LOCAL,
    SOURCE_RUN_DIR,
    GateScratch,
    choose_gate_scratch,
    default_candidates,
    fstype_of,
)
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK

GIB = 1024**3
MOUNTS = (
    "/dev/root / ext4 rw 0 0\n"
    "tmpfs /tmp tmpfs rw 0 0\n"
    "127.0.0.1:/ /mnt/aa nfs4 rw 0 0\n"
    "/dev/nvme1 /home/agent/.cache xfs rw 0 0\n"
)


def _usage(free_by_path: dict[str, int]) -> Any:
    """A `shutil.disk_usage` stand-in answering `(total, used, free)` per path prefix."""

    def disk_usage(path: str | os.PathLike[str]) -> os.statvfs_result | Any:
        text = str(path)
        for prefix, free in sorted(free_by_path.items(), key=lambda kv: -len(kv[0])):
            if text == prefix or text.startswith(prefix.rstrip("/") + "/"):
                return _Usage(total=20 * GIB, used=20 * GIB - free, free=free)
        raise FileNotFoundError(text)

    return disk_usage


class _Usage:
    def __init__(self, total: int, used: int, free: int) -> None:
        self.total, self.used, self.free = total, used, free


def test_default_candidates_and_fstype() -> None:
    assert GATE_SCRATCH_ENV == "AA_GATE_SCRATCH"
    assert GATE_SCRATCH_MIN_FREE_BYTES == 4 * GIB
    home = Path.home()
    assert default_candidates({}) == [
        home / ".cache" / "aa-gate-scratch",
        Path("/tmp/aa-gate-scratch"),
    ]
    assert default_candidates({GATE_SCRATCH_ENV: "/scratch/gate"}) == [Path("/scratch/gate")]
    assert fstype_of("/mnt/aa/runs/x", mounts_text=MOUNTS) == "nfs4"
    assert fstype_of("/home/agent/.cache/aa-gate-scratch", mounts_text=MOUNTS) == "xfs"
    assert fstype_of("/tmp/aa-gate-scratch", mounts_text=MOUNTS) == "tmpfs"
    assert fstype_of("/var/lib", mounts_text=MOUNTS) == "ext4"
    assert fstype_of("/nowhere", mounts_text="") == "unknown"


def test_choose_gate_scratch_picks_the_first_candidate_with_room(tmp_path: Path) -> None:
    run_dir = tmp_path / "mnt" / "aa" / "runs" / "inv"
    run_dir.mkdir(parents=True)
    first, second = (
        tmp_path / "home" / ".cache" / "aa-gate-scratch",
        tmp_path / "tmp" / "aa-gate-scratch",
    )
    usage = _usage(
        {str(first.parent.parent): 9 * GIB, str(second.parent): 2 * GIB, str(run_dir): 1000 * GIB}
    )

    chosen = choose_gate_scratch(
        run_dir,
        {},
        backend="agentcore",
        candidates=[first, second],
        disk_usage=usage,
        mounts_text=MOUNTS,
    )

    assert isinstance(chosen, GateScratch)
    assert chosen.path == first and chosen.source == SOURCE_LOCAL
    assert chosen.free_bytes == 9 * GIB and chosen.total_bytes == 20 * GIB
    assert first.is_dir(), "the chosen directory is created"
    assert chosen.reason == ""
    doc = chosen.as_dict()
    assert json.loads(json.dumps(doc)) == doc
    assert doc["path"] == str(first) and doc["source"] == SOURCE_LOCAL and "fstype" in doc

    # The first candidate short of room is skipped for the second with its reason kept.
    short = _usage(
        {str(first.parent.parent): 1 * GIB, str(second.parent): 5 * GIB, str(run_dir): 1000 * GIB}
    )
    chosen = choose_gate_scratch(
        run_dir,
        {},
        backend="agentcore",
        candidates=[first, second],
        disk_usage=short,
        mounts_text=MOUNTS,
    )
    assert chosen.path == second and chosen.source == SOURCE_LOCAL
    assert str(first) in chosen.reason and "1.0 GiB free" in chosen.reason


def test_choose_gate_scratch_falls_back_to_the_run_directory_with_a_reason(tmp_path: Path) -> None:
    run_dir = tmp_path / "mnt" / "aa" / "runs" / "inv"
    run_dir.mkdir(parents=True)
    first, second = (
        tmp_path / "home" / ".cache" / "aa-gate-scratch",
        tmp_path / "tmp" / "aa-gate-scratch",
    )
    short = _usage(
        {str(first.parent.parent): 1 * GIB, str(second.parent): 2 * GIB, str(run_dir): 1000 * GIB}
    )

    # Every candidate short: the run directory, every candidate named in the reason.
    chosen = choose_gate_scratch(
        run_dir,
        {},
        backend="agentcore",
        candidates=[first, second],
        disk_usage=short,
        mounts_text=MOUNTS,
    )
    assert chosen.path == run_dir and chosen.source == SOURCE_RUN_DIR
    assert str(first) in chosen.reason and str(second) in chosen.reason
    assert chosen.free_bytes == 1000 * GIB

    # An unwritable candidate is skipped with its error.
    blocked = tmp_path / "blocked"
    blocked.write_text("a file, not a directory", encoding="utf-8")
    chosen = choose_gate_scratch(
        run_dir,
        {},
        backend="agentcore",
        candidates=[blocked / "aa-gate-scratch"],
        disk_usage=_usage({str(run_dir): 1000 * GIB}),
        mounts_text=MOUNTS,
    )
    assert chosen.source == SOURCE_RUN_DIR and "blocked" in chosen.reason

    # `AA_GATE_SCRATCH=efs` asks for the run directory in so many words.
    chosen = choose_gate_scratch(
        run_dir,
        {GATE_SCRATCH_ENV: "efs"},
        backend="agentcore",
        disk_usage=_usage({str(run_dir): 1000 * GIB}),
        mounts_text=MOUNTS,
    )
    assert chosen.source == SOURCE_RUN_DIR and "AA_GATE_SCRATCH=efs" in chosen.reason

    # `AA_GATE_SCRATCH=<path>` is the one candidate.
    named = tmp_path / "named"
    chosen = choose_gate_scratch(
        run_dir,
        {GATE_SCRATCH_ENV: str(named)},
        backend="agentcore",
        disk_usage=_usage({str(tmp_path): 50 * GIB}),
        mounts_text=MOUNTS,
    )
    assert chosen.path == named and chosen.source == SOURCE_LOCAL and named.is_dir()

    # The docker backend (and no backend) is the run directory, whatever the disks say - and no
    # candidate is probed, so none is created.
    untouched = tmp_path / "never" / "aa-gate-scratch"
    for backend in ("docker", None):
        chosen = choose_gate_scratch(
            run_dir,
            {},
            backend=backend,
            candidates=[untouched],
            disk_usage=_usage({str(tmp_path): 50 * GIB}),
            mounts_text=MOUNTS,
        )
        assert chosen.path == run_dir and chosen.source == SOURCE_RUN_DIR
        assert "docker" in chosen.reason
        assert not untouched.exists(), "nothing is created for the docker backend"


def test_gate_scratch_field_and_run_meta(tmp_path: Path) -> None:
    """`Gate.scratch` defaults to `None` (the run directory) and `run-meta.json` carries
    the `gate_scratch` record; a writer that names none leaves `None`."""
    assert Gate(enabled=True).scratch is None
    record = GateScratch(
        path=tmp_path / "s",
        source=SOURCE_LOCAL,
        fstype="xfs",
        free_bytes=5 * GIB,
        total_bytes=20 * GIB,
        reason="",
    )
    for value, expected in ((record.as_dict(), record.as_dict()), (None, None)):
        run_dir = tmp_path / f"runs-{value is None}" / "t"
        run_dir.mkdir(parents=True)
        _write_run_meta(
            run_dir,
            started_at=1.0,
            task=SAMPLE_TASK,
            corpus=SAMPLE_CORPUS,
            gate=Gate(enabled=False),
            model=None,
            layout="mono",
            arms=("a",),
            timeouts={"a": 1},
            deviations=[],
            gate_scratch=value,
        )
        meta = json.loads((run_dir / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8"))
        assert meta["gate_scratch"] == expected


def test_gate_scratch_line_text() -> None:
    """The pre-spend stderr line: `gate scratch: <path> (<fstype>, <n> GiB free, local)` for a local
    choice, `gate scratch: run directory — <reason>` for the fallback."""
    local = GateScratch(
        path=Path("/home/agent/.cache/aa-gate-scratch"),
        source=SOURCE_LOCAL,
        fstype="xfs",
        free_bytes=int(9.5 * GIB),
        total_bytes=20 * GIB,
        reason="",
    )
    assert (
        local.line()
        == "gate scratch: /home/agent/.cache/aa-gate-scratch (xfs, 9.5 GiB free, local)"
    )
    fallback = GateScratch(
        path=Path("/mnt/aa/runs/inv"),
        source=SOURCE_RUN_DIR,
        fstype="nfs4",
        free_bytes=1000 * GIB,
        total_bytes=1000 * GIB,
        reason="docker backend: the run directory is local disk",
    )
    assert (
        fallback.line()
        == "gate scratch: run directory — docker backend: the run directory is local disk"
    )


@pytest.mark.parametrize("backend", ["agentcore", "docker"])
def test_choose_gate_scratch_reads_the_real_mounts_when_none_given(
    tmp_path: Path, backend: str
) -> None:
    """Without `mounts_text` the real `/proc/mounts` is read (a string fstype, never an exception)."""
    run_dir = tmp_path / "runs" / "inv"
    run_dir.mkdir(parents=True)
    chosen = choose_gate_scratch(run_dir, {GATE_SCRATCH_ENV: str(tmp_path / "s")}, backend=backend)
    assert isinstance(chosen.fstype, str) and chosen.fstype
