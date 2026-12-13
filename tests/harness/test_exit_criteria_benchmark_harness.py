"""Exit-criteria test for the benchmark harness (arms A, B, X).

Asserts that:
- ``abx_harness.KNOWN_ARMS`` is exactly ``{a, b, x}``
- every registered task that names an invariant names a key of ``scoring.INVARIANTS``
- ``arm_x_tools.PIPELINE_DOCUMENT_NAMES`` is exactly the five pipeline documents
- ``cleanup.main([...], runner=<fake>)`` returns 0 and the fake runner received no
  removing command
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from autonomous_agent import processes
from autonomous_agent.harness.abx_harness import KNOWN_ARMS
from autonomous_agent.harness.arm_x_tools import PIPELINE_DOCUMENT_NAMES
from autonomous_agent.harness.cleanup import main as cleanup_main
from autonomous_agent.harness.scoring import INVARIANTS
from autonomous_agent.harness.task import TASKS
from tests.harness.launch_support import register_samples


class _NoOpRunner:
    """Records every call; always succeeds with empty output."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        return processes.completed(list(cmd), 0, stdout="", stderr="")


def test_exit_criteria_benchmark_harness_registries_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- arms ----------------------------------------------------------------
    assert set(KNOWN_ARMS) == {
        "a",
        "b",
        "x",
    }, f"KNOWN_ARMS must be exactly {{a, b, x}}; got {set(KNOWN_ARMS)!r}"

    # --- tasks ---------------------------------------------------------------
    # every registered task that names an invariant must name a key of INVARIANTS
    register_samples(monkeypatch)
    assert TASKS, "the registry holds the suite's sample tasks"
    for task_id, task in TASKS.items():
        if task.invariant:
            assert task.invariant in INVARIANTS, (
                f"task {task_id!r} names invariant {task.invariant!r} "
                f"which is not in INVARIANTS (known: {sorted(INVARIANTS)})"
            )

    # --- pipeline document names ---------------------------------------------
    _EXPECTED_PIPELINE_DOCUMENTS = frozenset(
        {"tasks.md", "requirements.md", "design.md", "status.md", "HALT.md"}
    )
    assert frozenset(PIPELINE_DOCUMENT_NAMES) == _EXPECTED_PIPELINE_DOCUMENTS, (
        f"PIPELINE_DOCUMENT_NAMES must be exactly the five pipeline documents; "
        f"got {set(PIPELINE_DOCUMENT_NAMES)!r}"
    )
    assert (
        len(PIPELINE_DOCUMENT_NAMES) == 5
    ), f"expected 5 pipeline document names, got {len(PIPELINE_DOCUMENT_NAMES)}"

    # --- cleanup is inert (no removing command) ------------------------------
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()

    runner = _NoOpRunner()
    exit_code = cleanup_main(
        ["--runs-dir", str(runs_dir), "--runtime", "docker"],
        runner=runner,
    )

    assert exit_code == 0, f"cleanup.main returned {exit_code}, expected 0"

    # The only verb the runner may have been called with is "ps" (to list
    # containers). Any removing verb ("rm", "rmi", etc.) is forbidden.
    removing_verbs = {"rm", "rmi", "kill", "stop", "prune"}
    for call in runner.calls:
        verb = call[1] if len(call) > 1 else ""
        assert verb not in removing_verbs, f"cleanup.main issued a removing command: {call!r}"
