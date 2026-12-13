"""End-to-end test of the Node gate, the gate scratch and the open-files limit.

One function, grouped asserts: the images carry `which` and `_local_env` keeps the OTel
environment out of npm, a failed baseline is remembered for the run instead of retried per arm,
the gate slots, the progress surfaces, the gate scratch on local disk, the repository finder never
walks `node_modules`, the open-files limit is raised and recorded, the three docs.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from autonomous_agent.harness import abx_harness, node_gate
from autonomous_agent.harness.abx_harness import GATE_LOCK, Gate
from autonomous_agent.harness.gate_scratch import SOURCE_LOCAL, SOURCE_RUN_DIR, choose_gate_scratch
from autonomous_agent.harness.gate_slots import GATE_WIDTH_ENV, GateSlots, gate_width
from autonomous_agent.harness.maven import LOCAL_RUNTIME, BaselineUnusable
from autonomous_agent.harness.multirepo import PRUNED_DIRS, cloned_repos
from autonomous_agent.harness.node_gate import BaselineMemory, baseline_outcomes_node
from extensions.agentcore import nofile
from extensions.agentcore.invocation_state import InvocationState
from extensions.agentcore.progress import ArmProgress, partial_report_text
from tests.harness.test_arm_image import _dnf_install_packages, _instructions
from tests.harness.test_node_gate_gate import Canned, _corpus_repo, _install
from tests.unit.test_agentcore_images import REMOVE_PACKAGES_DEFAULT

ROOT = Path(__file__).resolve().parents[2]
DOCS = (
    ROOT / "docs/gotchas.md",
    ROOT / "docs/operator-guide.md",
    ROOT / "README.md",
)
GIB = 1024**3


def _packages(dockerfile: Path) -> list[str]:
    runs = [
        args
        for head, args in _instructions(dockerfile.read_text(encoding="utf-8"))
        if head == "RUN"
    ]
    return _dnf_install_packages(runs)


def test_exit_criteria_mojaloop_pair_defects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- `which` in both base images, no AgentCore layer removes it, `_local_env` hardened ----
    for dockerfile in (
        ROOT / "autonomous_agent/images/base.Dockerfile",
        ROOT / "autonomous_agent/harness/arm_image/Dockerfile",
    ):
        assert _packages(dockerfile).count("which") == 1, dockerfile
    assert all("which" not in value.split() for value in REMOVE_PACKAGES_DEFAULT.values())
    for key in [
        k
        for k in os.environ
        if k.startswith("OTEL_") or k in ("PYTHONPATH", "AGENT_OBSERVABILITY_ENABLED", "INSTALL")
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OTEL_PROPAGATORS", "baggage,xray")
    monkeypatch.setenv("PYTHONPATH", "/opt/adot")
    monkeypatch.setenv("AGENT_OBSERVABILITY_ENABLED", "true")
    env = node_gate._local_env(tmp_path / ".npm")
    assert not any(k.startswith("OTEL_") for k in env)
    assert "PYTHONPATH" not in env and "AGENT_OBSERVABILITY_ENABLED" not in env
    assert env["INSTALL"] == node_gate.DEFAULT_INSTALL == "/usr/bin/install"

    # --- an unusable baseline is remembered for the run ----------------------------------------------
    corpus_root = tmp_path / "corpus"
    pin = _corpus_repo(corpus_root, "alpha")
    fake = _install(
        monkeypatch, {"alpha": Canned(exit_code=1, installed=False, make_node_modules=False)}
    )
    memory = BaselineMemory()
    for _ in range(2):
        with pytest.raises(BaselineUnusable):
            baseline_outcomes_node(
                corpus_root,
                pin,
                tmp_path / "_baselines",
                LOCAL_RUNTIME,
                tmp_path / ".npm",
                30,
                memory=memory,
            )
    assert fake.names == ["alpha"], "the second request ran no install"
    assert len(memory) == 1 and not list((tmp_path / "_baselines").glob("node-baseline-*.json"))

    # --- the gate lock is a width-1 slot set, the knob refuses zero ---------------------------------
    assert isinstance(GATE_LOCK, GateSlots) and GATE_LOCK.width == 1
    assert gate_width({}) == 1 and gate_width({GATE_WIDTH_ENV: "2"}) == 2
    with pytest.raises(ValueError):
        gate_width({GATE_WIDTH_ENV: "0"})
    with GATE_LOCK.slot() as slot:
        assert slot.width == 1 and slot.waited_s == 0.0
    slot_doc = abx_harness._record_slot.__doc__ or ""
    assert "wait_s" in slot_doc and "width" in slot_doc

    # --- the progress line text -------------------------------------------------------------------
    text = abx_harness._gate_progress_text
    assert text("alpha", "start", {}) == "alpha start"
    assert text(
        "alpha", "end", {"built": "success", "tests": 3, "elapsed_s": 75.0, "source": "jest"}
    ) == ("alpha end built=success tests=3 elapsed=01:15")
    assert text("alpha", "baseline_start", {}) == "baseline alpha start"

    # --- state.json arm states advance; the partial report renders the rows -------------------------
    state = InvocationState("aa-inv-" + "0" * 32, root=tmp_path / "efs")
    state.start("abx", {"arm": "A+B+X"})
    progress = ArmProgress(state)
    progress("a", "running", trial=1)
    document = state.read()
    assert document is not None and document["arms"]["a"]["state"] == "running"
    progress("a", "ok", trial=1, gate="2 repositories; 9 tests; 0 failing; 0 regressions")
    document = state.read()
    assert document is not None and document["arms"]["a"]["state"] == "ok"
    rendered = partial_report_text(document, tmp_path / "efs" / "runs")
    assert "| a |" in rendered and "ok" in rendered

    # --- the gate scratch - local with room, the run directory under docker --------------------------
    run_dir = tmp_path / "mnt" / "aa" / "runs" / "inv"
    run_dir.mkdir(parents=True)
    candidate = tmp_path / "local" / "aa-gate-scratch"

    class _Usage:
        total, used, free = 20 * GIB, 10 * GIB, 10 * GIB

    chosen = choose_gate_scratch(
        run_dir,
        {},
        backend="agentcore",
        candidates=[candidate],
        disk_usage=lambda p: _Usage(),
        mounts_text="",
    )
    assert chosen.source == SOURCE_LOCAL and chosen.path == candidate and candidate.is_dir()
    docker = choose_gate_scratch(
        run_dir,
        {},
        backend="docker",
        candidates=[tmp_path / "never"],
        disk_usage=lambda p: _Usage(),
    )
    assert (
        docker.source == SOURCE_RUN_DIR
        and docker.path == run_dir
        and not (tmp_path / "never").exists()
    )
    assert Gate(enabled=True).scratch is None

    # --- the repository finder never enters node_modules ----------------------------------------------
    scratch = tmp_path / "trial" / "scratch"
    (scratch / "svc-beta" / ".git").mkdir(parents=True)
    (scratch / "svc-beta" / "node_modules" / "decoy" / "svc-gamma" / ".git").mkdir(parents=True)
    (scratch / "node_modules" / "svc-gamma" / ".git").mkdir(parents=True)
    found = cloned_repos(
        tmp_path / "trial" / "svc-alpha", scratch, ["svc-alpha", "svc-beta", "svc-gamma"]
    )
    assert found == {"svc-beta": scratch / "svc-beta"}
    assert PRUNED_DIRS == frozenset({"node_modules", ".git"})

    # --- one open-files raise, shared by both servers, with the three keys ---------------------------
    record = nofile.raise_nofile_limit()
    assert {"before", "after", "hard"} <= set(record) and all(
        isinstance(record[k], int) for k in ("before", "after", "hard")
    )
    from extensions.agentcore import agent_server, arm_server

    assert agent_server.raise_nofile_limit is nofile.raise_nofile_limit
    assert arm_server.raise_nofile_limit is nofile.raise_nofile_limit

    # --- the three docs carry the paragraph with the two knobs ------------------------------------------
    for doc in DOCS:
        body = doc.read_text(encoding="utf-8")
        naming = [p for p in body.split("\n\n") if "AA_GATE_WIDTH" in p and "AA_GATE_SCRATCH" in p]
        assert naming, f"{doc.name}: no paragraph naming AA_GATE_WIDTH and AA_GATE_SCRATCH"
        assert any("which" in p for p in naming), f"{doc.name}: the paragraph does not name `which`"
