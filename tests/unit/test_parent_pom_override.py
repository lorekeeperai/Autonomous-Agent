"""The overlaid parent pom in every multirepo trial's Maven cache. Synthetic poms only."""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness.arm_cache import seed_trial_cache
from autonomous_agent.harness.corpus_overlay import BuildOverlay, parent_pom_override

OVERLAY = BuildOverlay("jdkX", {"tool.version": "9.9.9"}, "0.8.12")
ROOT_POM = """<?xml version="1.0" encoding="UTF-8"?>
<project>
    <modelVersion>4.0.0</modelVersion>
    <groupId>org.example.svc</groupId>
    <artifactId>svc-parent</artifactId>
    <version>1.2.3</version>
    <packaging>pom</packaging>
    <parent>
        <groupId>org.other</groupId>
        <artifactId>upstream-parent</artifactId>
        <version>7.0</version>
    </parent>
    <properties>
        <tool.version>1.0.0</tool.version>
    </properties>
    <modules>
        <module>svc-a</module>
    </modules>
</project>
"""


def test_the_override_sits_at_the_poms_own_coordinates() -> None:
    override = parent_pom_override(ROOT_POM, OVERLAY)
    assert override is not None
    path, text = override
    assert path == "repository/org/example/svc/svc-parent/1.2.3/svc-parent-1.2.3.pom"
    assert "<tool.version>9.9.9</tool.version>" in text
    assert "upstream-parent" in text  # the pom's own parent is kept as it was


def test_a_pom_without_coordinates_gives_no_override() -> None:
    assert (
        parent_pom_override("<project><modelVersion>4.0.0</modelVersion></project>", OVERLAY)
        is None
    )


def test_seed_writes_the_override_after_the_copy_and_leaves_the_baseline(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline"
    original = baseline / "m2" / "repository/org/example/svc/svc-parent/1.2.3/svc-parent-1.2.3.pom"
    original.parent.mkdir(parents=True)
    original.write_text(ROOT_POM, encoding="utf-8")
    override = parent_pom_override(ROOT_POM, OVERLAY)
    assert override is not None

    cache = seed_trial_cache(baseline, tmp_path / "cache-a-1", m2_overrides=dict([override]))

    seeded = cache.m2 / override[0]
    assert "<tool.version>9.9.9</tool.version>" in seeded.read_text(encoding="utf-8")
    assert original.read_text(encoding="utf-8") == ROOT_POM
    # Seeding again (idempotent) keeps the override, not the snapshot's copy.
    seed_trial_cache(baseline, tmp_path / "cache-a-1", m2_overrides=dict([override]))
    assert "<tool.version>9.9.9</tool.version>" in seeded.read_text(encoding="utf-8")


def test_without_overrides_the_seed_is_unchanged(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline"
    (baseline / "m2" / "repository").mkdir(parents=True)
    cache = seed_trial_cache(baseline, tmp_path / "cache-b-1")
    assert cache.seeded and (cache.m2 / "repository").is_dir()


def test_run_multirepo_trial_hands_the_override_to_both_arm_kinds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typing import Any

    from autonomous_agent.harness import abx_harness
    from autonomous_agent.harness.abx_harness import Gate, Metrics
    from tests.harness import test_multirepo_local_first as lf

    estate, _pins = lf._estate(tmp_path)
    run_dir = lf._run_dir(tmp_path)
    (tmp_path / "root").mkdir(exist_ok=True)
    (tmp_path / "root" / "pom.xml").write_text(ROOT_POM, encoding="utf-8")
    seen: dict[str, Any] = {}

    def fake_agent(*args: Any, **kwargs: Any) -> tuple[Metrics, str, str]:
        seen["a"] = kwargs.get("m2_overrides")
        Path(args[2]).write_text("", encoding="utf-8")
        return Metrics(), "ok", ""

    def fake_arm_x(
        task: Any, run_id: str, runs_root: Path, worktree: Path, t: int, **kw: Any
    ) -> Any:
        seen["x"] = kw.get("m2_overrides")
        (runs_root / run_id).mkdir(parents=True)
        (runs_root / run_id / "trace.jsonl").write_text("", encoding="utf-8")
        return Metrics(), {"workspace": str(worktree)}, "ok", "", "none", {}

    lf._stub_common(monkeypatch)
    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    monkeypatch.setattr(abx_harness, "run_arm_x", fake_arm_x)
    maven = Gate(enabled=False, toolchain="maven")
    lf._trial("a", run_dir, estate, tmp_path, gate=maven)
    lf._trial("x", run_dir, estate, tmp_path, gate=maven)

    path = "repository/org/example/svc/svc-parent/1.2.3/svc-parent-1.2.3.pom"
    for arm in ("a", "x"):
        assert set(seen[arm]) == {path}, arm
        assert "<lombok.version>" in seen[arm][path], arm  # the corpus overlay, not the test's
    assert abx_harness.multirepo_m2_overrides(tmp_path / "root", "node") == {}
