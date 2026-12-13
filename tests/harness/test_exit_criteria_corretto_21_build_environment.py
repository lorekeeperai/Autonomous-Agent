"""Exit-criteria test for the Corretto 21 build environment.

One test, seven claims: (1) the gate image, (2) the overlay on the corpus root pom, (3) `make_worktree`
with and without it, (4) the baseline key, (5) `arm_x_settings`' default and the operator's overrides,
(6) every harness call site and the run-meta record, (7) the two documents. The mechanics live in
the suites of the gate, the overlay, the trial bodies and the entry point; this file holds the
summary claim and reuses their fixtures.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import maven
from autonomous_agent.harness.abx_harness import Gate, arm_x_settings
from autonomous_agent.harness.arm_run import RUN_META_NAME, _write_run_meta
from autonomous_agent.harness.corpus import make_worktree
from autonomous_agent.harness.corpus_overlay import JAVA21_OVERLAY, apply_build_overlay
from autonomous_agent.harness.maven import MAVEN_IMAGE
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK
from tests.harness.test_corpus_overlay import (
    COMMON_POM,
    HARNESS_CALL_SITE_MODULES,
    ORDER_SERVICE_POM,
    ROOT_POM,
    _git,
    _make_worktree_calls,
    _write_corpus_shape,
)

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "autonomous_agent" / "harness"
DOCS = ("README.md", "docs/gotchas.md")
HOST_STEP = "java-21-amazon-corretto-devel"
MIN_ENV = {"LOREKEEPER_PYTHON": "/nonexistent/python"}


def test_exit_criteria_corretto_21_build_environment(tmp_path: Path) -> None:
    # --- 1. the gate image names Corretto 21 -----------------------------------------------------------------
    assert MAVEN_IMAGE == "maven:3.9.9-amazoncorretto-21", "criterion 1"
    assert "amazoncorretto-21" in MAVEN_IMAGE and "openjdk-8" not in MAVEN_IMAGE

    # --- 2. the overlay on a copy of the corpus root pom shape ------------------------------------------------
    tree = tmp_path / "tree"
    _write_corpus_shape(tree)
    first = apply_build_overlay(tree)
    assert first.changed, "criterion 2: the first application changes the pom"
    assert first.properties == {"lombok.version": "1.18.34", "byte-buddy.version": "1.15.10"}
    assert first.jacoco_version == "0.8.12"
    pom = (tree / "pom.xml").read_text(encoding="utf-8")
    for line in (
        "<lombok.version>1.18.34</lombok.version>",
        "<byte-buddy.version>1.15.10</byte-buddy.version>",
        "<version>0.8.12</version>",
    ):
        assert line in pom, f"criterion 2: {line}"
    assert "<version>0.8.2</version>" not in pom
    second = apply_build_overlay(tree)
    assert not second.changed and second.properties == {} and second.jacoco_version is None
    assert (tree / "pom.xml").read_text(encoding="utf-8") == pom, "criterion 2: idempotent"
    assert (tree / "ts-order-service" / "pom.xml").read_text(encoding="utf-8") == ORDER_SERVICE_POM
    assert (tree / "ts-common" / "pom.xml").read_text(encoding="utf-8") == COMMON_POM
    # The language level is the parent's 1.8 and the overlay introduces none of its own; the module
    # pom that does declare it is byte-identical (asserted above), so the code under test is unchanged.
    assert "java.version" not in pom and "maven.compiler" not in pom, "criterion 2: no level moved"
    assert "<java.version>1.8</java.version>" in ORDER_SERVICE_POM, "the fixture carries the level"

    # --- 3. make_worktree with the overlay applies it; without it the tree is byte-identical ---------------
    corpus_dir = tmp_path / "corpus"
    _write_corpus_shape(corpus_dir)
    _git("init", "-q", "-b", "master", ".", cwd=corpus_dir)
    _git("add", "-A", ".", cwd=corpus_dir)
    _git("commit", "-q", "-m", "init", cwd=corpus_dir)
    sha = _git("rev-parse", "HEAD", cwd=corpus_dir).strip()
    with_overlay = make_worktree(corpus_dir, tmp_path / "wt-x-1", sha, overlay=JAVA21_OVERLAY)
    assert "<lombok.version>1.18.34</lombok.version>" in (with_overlay / "pom.xml").read_text(
        encoding="utf-8"
    ), "criterion 3: applied"
    assert _git("status", "--porcelain", cwd=with_overlay).splitlines() == [" M pom.xml"]
    without = make_worktree(corpus_dir, tmp_path / "wt-b-1", sha)
    assert (without / "pom.xml").read_text(encoding="utf-8") == ROOT_POM, "criterion 3: identical"
    assert _git("diff", sha, cwd=without) == ""
    assert (corpus_dir / "pom.xml").read_text(encoding="utf-8") == ROOT_POM, "the pin is untouched"

    # --- 4. the baseline key differs with and without the overlay (the key function, no Maven run) ---------
    modules = ("ts-order-service", "ts-common")
    assert maven.baseline_key("313886e", modules, JAVA21_OVERLAY) != maven.baseline_key(
        "313886e", modules
    ), "criterion 4"
    assert maven.baseline_key("313886e", modules) == maven.baseline_key(
        "313886e", modules, None
    ), "criterion 4: no overlay is the recorded key"

    # --- 5. arm_x_settings: the default, and the operator's settings win -------------------------------------
    from autonomous_agent.config import SANDBOX_CONTAINER_ENV, SANDBOX_IMAGE_ENV, Settings

    runs, artifacts = tmp_path / "runs", tmp_path / "artifacts"
    bare = arm_x_settings(runs, artifacts, dict(MIN_ENV))
    assert bare.sandbox_image == MAVEN_IMAGE and bare.sandbox_container is None, "criterion 5"
    assert (
        Settings.from_env(dict(MIN_ENV)).sandbox_image is None
    ), "criterion 5: the product's default"
    own_image = arm_x_settings(runs, artifacts, {**MIN_ENV, SANDBOX_IMAGE_ENV: "img"})
    assert own_image.sandbox_image == "img"
    own_container = arm_x_settings(runs, artifacts, {**MIN_ENV, SANDBOX_CONTAINER_ENV: "box"})
    assert own_container.sandbox_container == "box" and own_container.sandbox_image is None

    # --- 6. every harness make_worktree( call passes the overlay; run-meta carries both facts ---------------
    for module in HARNESS_CALL_SITE_MODULES:
        calls = _make_worktree_calls(HARNESS / module)
        assert calls, f"criterion 6: {module} makes no worktree"
        assert all(
            overlay == "JAVA21_OVERLAY" for _, overlay in calls
        ), f"criterion 6: {module} {calls}"
    baseline_calls = _make_worktree_calls(HARNESS / "maven.py")
    assert baseline_calls and all(
        overlay == "overlay" for _, overlay in baseline_calls
    ), f"criterion 6: maven.py hands its own overlay through {baseline_calls}"
    for module in ("abx_harness.py", "arm_run.py"):
        source = (HARNESS / module).read_text(encoding="utf-8")
        call = source[source.index("baseline_outcomes(") :]
        call = call[: call.index(")")]
        assert "overlay=JAVA21_OVERLAY" in call, f"criterion 6: {module}'s baseline call"
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_run_meta(
        run_dir,
        started_at=0.0,
        task=SAMPLE_TASK,
        corpus=SAMPLE_CORPUS,
        gate=Gate(enabled=False),
        model=None,
        layout="mono",
        arms=("x",),
        timeouts={},
        deviations=[],
        sandbox_image=MAVEN_IMAGE,
        corpus_overlay=JAVA21_OVERLAY.id,
    )
    meta = json.loads((run_dir / RUN_META_NAME).read_text(encoding="utf-8"))
    assert (
        meta["corpus_overlay"] == "java21" and meta["sandbox_image"] == MAVEN_IMAGE
    ), "criterion 6"
    run_task = inspect.getsource(abx_benchmark._run_task)
    assert "corpus_overlay=JAVA21_OVERLAY.id" in run_task, "criterion 6: the smoke test records it"
    assert "sandbox_image=" in run_task

    # --- 7. the documents state the image, the overlay and the host step ------------------------------------
    for name in DOCS:
        doc = (ROOT / name).read_text(encoding="utf-8")
        assert MAVEN_IMAGE in doc, f"criterion 7: {name} names the image"
        assert JAVA21_OVERLAY.id in doc, f"criterion 7: {name} names the overlay"
        assert HOST_STEP in doc, f"criterion 7: {name} names the host step"
