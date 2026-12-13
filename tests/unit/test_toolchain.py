"""`autonomous_agent.toolchain`.

Every Maven literal the product emits or checks sits behind `toolchain.MAVEN`, while `toolchain.NODE`
carries the Node equivalents. These tests pin the two value sets, the resolver's names and
refusal, the by-value equality with the benchmark constants (the product never imports the harness,
so the image names and cache directories are literals here and compared from the test side), and the
level-line patterns the compaction will read.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import re
from pathlib import Path

import pytest

from autonomous_agent import config, containers, toolchain
from autonomous_agent.toolchain import MAVEN, NODE, TOOLCHAINS, Toolchain, toolchain_for

ROOT = Path(__file__).resolve().parents[2]


def test_maven_and_node_carry_the_designed_literals() -> None:
    assert isinstance(MAVEN, Toolchain) and isinstance(NODE, Toolchain)
    assert dataclasses.is_dataclass(Toolchain)
    assert [f.name for f in dataclasses.fields(Toolchain)] == [
        "name",
        "test_literal",
        "whole_literal",
        "scope_sentence",
        "install_sentence",
        "report_globs",
        "level_line_re",
        "cache_env",
        "cache_container_dir",
        "default_sandbox_image",
        "path_prefix",
        "timeout_sentence",  # Node only, "" for Maven
        "build_output_dirs",  # the scope guard's build-output names
    ]

    # Maven: the literal text, byte for byte.
    assert MAVEN.name == "maven"
    assert MAVEN.test_literal == "mvn -o -q -pl <module> -am test"
    assert MAVEN.whole_literal == "mvn -o -fae test"
    assert MAVEN.report_globs == ("**/target/surefire-reports/TEST-*.xml",)
    assert MAVEN.cache_env == "AA_MAVEN_CACHE_DIR"
    assert MAVEN.cache_container_dir == "/home/agent/.m2"
    assert MAVEN.default_sandbox_image == "maven:3.9.9-amazoncorretto-21"
    assert MAVEN.path_prefix == ""
    # The scope rule names the whole tree, `-pl` and the write set; the install rule names
    # `install`/`deploy` and the snapshot - the facts `guardrails.hooks` refuses on.
    assert "whole tree" in MAVEN.scope_sentence and "-pl" in MAVEN.scope_sentence
    assert "another story" in MAVEN.scope_sentence
    assert "`mvn install`" in MAVEN.install_sentence and "`deploy`" in MAVEN.install_sentence
    assert "-Dmaven.repo.local" in MAVEN.install_sentence
    assert "snapshot" in MAVEN.install_sentence

    # Node: its values.
    assert NODE.name == "node"
    assert NODE.test_literal == "npm run test:unit"
    assert NODE.whole_literal == "npm run test:unit"
    assert NODE.report_globs == ("**/test/results/*.xml", "**/junit*.xml", "**/xunit*.xml")
    assert NODE.cache_env == "AA_NPM_CACHE_DIR"
    assert NODE.cache_container_dir == "/home/agent/.npm"
    assert NODE.default_sandbox_image == "node:24-bookworm"
    assert NODE.path_prefix == "/opt/node24/bin"
    # The Node scope rule: the start repository or `scratch/<repo>` of the story's write set, never
    # `scratch/` itself (the whole estate), never another story's repository.
    assert "scratch/<repo>" in NODE.scope_sentence and "scratch/" in NODE.scope_sentence
    assert "start repository" in NODE.scope_sentence
    assert "another story" in NODE.scope_sentence
    # The Node install rule names the six forms `node_install_violation` refuses.
    for form in (
        "`npm publish`",
        "`npm install -g`",
        "`npm link`",
        "`yarn global add`",
        "`yarn link`",
        "`yarn npm publish`",
    ):
        assert form in NODE.install_sentence, form
    assert "node_modules" in NODE.install_sentence

    # One sentence each: ends with a full stop and holds no second sentence.
    for sentence in (
        MAVEN.scope_sentence,
        MAVEN.install_sentence,
        NODE.scope_sentence,
        NODE.install_sentence,
    ):
        assert sentence.endswith("."), sentence
        assert not re.search(r"[.!?]\s+[A-Z`]", sentence), f"more than one sentence: {sentence}"

    # Frozen: assignment raises, on either value, on any field.
    with pytest.raises(dataclasses.FrozenInstanceError):
        MAVEN.name = "gradle"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        NODE.path_prefix = "/usr/local/bin"  # type: ignore[misc]
    assert MAVEN.name == "maven" and NODE.path_prefix == "/opt/node24/bin"
    # The two differ on every field that is meant to differ.
    assert MAVEN != NODE
    for name in (
        "test_literal",
        "whole_literal",
        "report_globs",
        "cache_env",
        "cache_container_dir",
    ):
        assert getattr(MAVEN, name) != getattr(NODE, name), name


def test_toolchain_for_resolves_names_and_refuses_unknown() -> None:
    assert toolchain_for("maven") is MAVEN
    assert toolchain_for("node") is NODE
    assert set(TOOLCHAINS) == {"maven", "node"}
    assert TOOLCHAINS["maven"] is MAVEN and TOOLCHAINS["node"] is NODE
    # The registry's keys are each value's own name, and `config.TOOLCHAIN_NAMES` is the same tuple:
    # `Settings.toolchain` is parsed against the names this module resolves.
    assert all(TOOLCHAINS[name].name == name for name in TOOLCHAINS)
    assert tuple(TOOLCHAINS) == config.TOOLCHAIN_NAMES == ("maven", "node")
    assert config.DEFAULT_TOOLCHAIN in TOOLCHAINS
    with pytest.raises(ValueError, match=r"unknown toolchain 'gradle'; one of maven, node"):
        toolchain_for("gradle")
    with pytest.raises(ValueError, match="maven, node"):
        toolchain_for("")
    # Exact names only: the folding is `Settings.from_env`'s, not the resolver's.
    with pytest.raises(ValueError, match="unknown toolchain"):
        toolchain_for("Maven")


def test_default_images_and_cache_dirs_equal_the_benchmark_constants_by_value() -> None:
    from autonomous_agent.harness import arm_cache, maven

    assert MAVEN.default_sandbox_image == maven.MAVEN_IMAGE
    assert NODE.default_sandbox_image == "node:24-bookworm"
    assert MAVEN.cache_container_dir == containers.CONTAINER_M2 == arm_cache.CONTAINER_M2
    assert NODE.cache_container_dir == containers.CONTAINER_NPM == arm_cache.CONTAINER_NPM
    assert MAVEN.cache_env == config.MAVEN_CACHE_DIR_ENV
    assert NODE.cache_env == config.NPM_CACHE_DIR_ENV
    # The module never imports the benchmark package, at any level.
    package = "bench" + "marks"
    source_path = Path(inspect.getsourcefile(toolchain) or "")
    assert source_path.resolve().is_relative_to(ROOT / "autonomous_agent")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    offenders = [m for m in imported if m == package or m.startswith(package + ".")]
    assert offenders == [], offenders
    assert package not in source_path.read_text(
        encoding="utf-8"
    ), "a mention of the benchmark package"


def test_level_line_patterns_match_their_summaries() -> None:
    assert isinstance(MAVEN.level_line_re, re.Pattern)
    assert isinstance(NODE.level_line_re, re.Pattern)
    for line in (
        "[INFO] Tests run: 246, Failures: 1, Errors: 0, Skipped: 0",
        "Tests run: 6, Failures: 0, Errors: 0, Skipped: 0, Time elapsed: 0.031 s -- in a.b.CTest",
        "[INFO] BUILD FAILURE",
        "[INFO] BUILD SUCCESS",
    ):
        assert MAVEN.level_line_re.search(line), line
    for line in ("[INFO] Compiling 12 source files", "Downloading from central: https://x"):
        assert not MAVEN.level_line_re.search(line), line

    for line in (
        "Tests:       3 failed, 40 passed, 43 total",
        "Test Suites: 1 failed, 8 passed, 9 total",
        "not ok 3 - x",
        "    not ok 7 - nested case",
        "# fail 1",
        "# tests 12",
        "# pass 11",
        "  ✕ returns the quote (12 ms)",
        "● QuotesHandler › returns the quote",
    ):
        assert NODE.level_line_re.search(line), line
    for line in (
        "ok 2 - y",
        "    ok 5 - nested passing case",
        "TAP version 13",
        "  ✓ returns the quote (12 ms)",
        "> central-ledger@17.0.0 test:unit",
        "added 1234 packages in 40s",
    ):
        assert not NODE.level_line_re.search(line), line
