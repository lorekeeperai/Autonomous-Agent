"""Multirepo Maven builds like mono, end to end."""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.harness import multirepo
from autonomous_agent.harness.arm_cache import seed_trial_cache
from autonomous_agent.harness.corpus_overlay import parent_pom_override
from tests.unit.test_parent_pom_override import OVERLAY, ROOT_POM
from tests.unit.test_repo_diff_build_output import make_repo


def test_exit_criteria_multirepo_maven_like_mono(tmp_path: Path) -> None:
    override = parent_pom_override(ROOT_POM, OVERLAY)
    assert override is not None
    baseline = tmp_path / "baseline"
    original = baseline / "m2" / override[0]
    original.parent.mkdir(parents=True)
    original.write_text(ROOT_POM, encoding="utf-8")
    cache = seed_trial_cache(baseline, tmp_path / "cache-x-1", m2_overrides=dict([override]))
    assert "9.9.9" in (cache.m2 / override[0]).read_text(encoding="utf-8")
    assert original.read_text(encoding="utf-8") == ROOT_POM

    repo = make_repo(tmp_path)
    (repo / "src" / "A.java").write_text("class A { int y; }\n", encoding="utf-8")
    (repo / "target" / "classes").mkdir(parents=True)
    (repo / "target" / "classes" / "A.class").write_bytes(b"\x00")
    (repo / ".aa").mkdir()
    (repo / ".aa" / "s.md").write_text("s\n", encoding="utf-8")
    diff = multirepo.repo_diff(repo)
    assert "src/A.java" in diff and "A.class" not in diff and ".aa/" not in diff
