"""The Node gate runs a repository under the major its `.nvmrc` declares.

A repository whose `.nvmrc` names another major than the gate's default Node can fail `npm ci` in
a native module under the default. The docker-backed gate picks `node:<major>-bookworm` from the
declaration (baseline and change each from its own tree), within a configured list, keeps the two
measurements apart in the baseline cache, records declared against used on the row, and the launch
refuses a major whose image is not on the box. The hosted gate has one Node: it records and does
not switch.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes, project_config
from autonomous_agent.harness import node_gate
from autonomous_agent.harness.corpus import Member
from autonomous_agent.harness.maven import LOCAL_RUNTIME

DOCKER = "docker"


def _git(*args: str, cwd: Path) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    done = subprocess.run(
        ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def _repository(root: Path, name: str, nvmrc: str | None) -> Member:
    """A one-commit repository `root/<name>` with a package manifest and, when given, an `.nvmrc`."""
    repo = root / name
    repo.mkdir(parents=True)
    _git("init", "-q", "-b", "main", cwd=repo)
    (repo / "package.json").write_text(
        json.dumps({"name": name, "version": "1.0.0", "scripts": {"test": "node -e 0"}}),
        encoding="utf-8",
    )
    if nvmrc is not None:
        (repo / ".nvmrc").write_text(nvmrc, encoding="utf-8")
    _git("add", "-A", cwd=repo)
    _git("commit", "-q", "-m", "pin", cwd=repo)
    return Member(
        name, f"https://example.invalid/{name}", "main", _git("rev-parse", "HEAD", cwd=repo), "code"
    )


@pytest.fixture(autouse=True)
def _forget_pins() -> Any:
    node_gate.forget_pin_nodes()
    yield
    node_gate.forget_pin_nodes()


# --- the declaration ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "major"),
    [
        ("18", 18),
        ("v18.20.4", 18),
        ("18.20.4\n", 18),
        ("  20.10  \n", 20),
        ("18.x", 18),
        ("22.*", 22),
        ("lts/hydrogen", 18),
        ("lts/iron\n", 20),
        ("LTS/Jod", 22),
        ("# the project's Node\n24.21.0\n", 24),
    ],
)
def test_nvmrc_forms_parse_to_a_major(text: str, major: int) -> None:
    assert node_gate.parse_nvmrc(text) == major


@pytest.mark.parametrize(
    "text", ["", "\n", "lts/*", "node", "stable", "lts/unheard-of", ">=18", "abc"]
)
def test_an_unknown_alias_or_a_range_is_no_declaration(text: str) -> None:
    assert node_gate.parse_nvmrc(text) is None


def test_engines_is_never_read_for_a_version(tmp_path: Path) -> None:
    """`engines.node` names a range, not a version: a tree with only that declares nothing."""
    (tmp_path / "package.json").write_text('{"engines": {"node": ">=18.x"}}', encoding="utf-8")
    choice = node_gate.choose_node(node_gate.read_nvmrc(tmp_path), DOCKER)
    assert (choice.declared, choice.used, choice.fallback) == (
        None,
        node_gate.default_major(),
        None,
    )


# --- the image ---------------------------------------------------------------------------------


def test_the_gate_image_follows_the_declared_major(tmp_path: Path) -> None:
    assert node_gate.default_major() == 24
    assert node_gate.image_for(18) == "node:18-bookworm"
    assert node_gate.image_for(24) == node_gate.NODE_IMAGE

    declared = tmp_path / "declares"
    declared.mkdir()
    (declared / ".nvmrc").write_text("18.20.4\n", encoding="utf-8")
    silent = tmp_path / "silent"
    silent.mkdir()

    choice = node_gate.choose_node(node_gate.read_nvmrc(declared), DOCKER)
    assert (choice.declared, choice.used, choice.fallback) == ("18.20.4", 18, None)
    argv = node_gate._container_argv(
        DOCKER, declared, tmp_path / "npm", "true", name="n", image=node_gate.image_for(choice.used)
    )
    assert "node:18-bookworm" in argv
    assert node_gate.NODE_IMAGE not in argv

    # no declaration: the default argv, byte for byte
    default = node_gate._container_argv(DOCKER, silent, tmp_path / "npm", "true", name="n")
    assert default[default.index("sh") - 1] == node_gate.NODE_IMAGE
    assert node_gate.choose_node(node_gate.read_nvmrc(silent), DOCKER).used == 24


def test_run_repo_runs_each_tree_under_what_it_declares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The baseline's clone and the change's copy each decide from their own `.nvmrc`."""
    seen: list[list[str]] = []

    def fake_execute(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        seen.append(argv)
        return processes.completed(argv, 0, "ok\n", None)

    monkeypatch.setattr(node_gate, "_execute", fake_execute)
    plan = node_gate.RunPlan(install=None, test="true", manager="npm", how=node_gate.HOW_NONE)
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / ".nvmrc").write_text("18.20.4", encoding="utf-8")
    change = tmp_path / "change"
    change.mkdir()
    (change / ".nvmrc").write_text("20.11.0", encoding="utf-8")

    first = node_gate.run_repo(baseline, plan, DOCKER, tmp_path / "npm")
    second = node_gate.run_repo(change, plan, DOCKER, tmp_path / "npm")

    assert "node:18-bookworm" in seen[0]
    assert "node:20-bookworm" in seen[1]
    assert (first.node_declared, first.node_used, first.node_fallback) == ("18.20.4", 18, None)
    assert (second.node_declared, second.node_used, second.node_fallback) == ("20.11.0", 20, None)


# --- the baseline cache ------------------------------------------------------------------------


def test_baseline_cache_key_includes_the_major(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    old = _repository(corpus, "old", "18.20.4\n")
    new = _repository(corpus, "new", "24.21.0\n")
    silent = _repository(corpus, "silent", None)
    cache = tmp_path / "_baselines"

    before = node_gate.baseline_cache_path(cache, old)
    assert (
        before.name
        == f"node-baseline-old-{old.pinned_sha[:12]}-v{node_gate.NODE_BASELINE_VERSION}.json"
    )

    assert node_gate.pin_node(corpus, old, DOCKER).used == 18
    assert node_gate.pin_node(corpus, new, DOCKER).used == 24
    assert node_gate.pin_node(corpus, silent, DOCKER).used == 24

    after = node_gate.baseline_cache_path(cache, old)
    assert after.name == (
        f"node-baseline-old-{old.pinned_sha[:12]}-node18-v{node_gate.NODE_BASELINE_VERSION}.json"
    )
    assert after != before
    # the sidecar follows the outcomes file
    assert (
        node_gate.baseline_install_path(cache, old).name == after.name[: -len(".json")] + ".install"
    )
    # the default major keeps the name every cached record has
    for member in (new, silent):
        assert "-node" not in node_gate.baseline_cache_path(cache, member).name


def test_a_baseline_measured_under_the_default_is_not_read_for_a_declared_major(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "corpus"
    old = _repository(corpus, "old", "18.20.4\n")
    cache = tmp_path / "_baselines"
    cache.mkdir()
    # an older record, computed under the gate's one Node
    node_gate.baseline_cache_path(cache, old).write_text(
        '{"old::s::stale": "pass"}', encoding="utf-8"
    )
    runs: list[Path] = []

    def fake_run(repo_dir: Path, *_: Any, **__: Any) -> node_gate.RepoRun:
        runs.append(repo_dir)
        return node_gate.RepoRun(
            exit_code=0,
            stdout="ok 1 - fresh\n# tests 1\n# pass 1\n",
            elapsed_s=0.1,
            installed=True,
            timed_out=False,
            node_declared="18.20.4",
            node_used=18,
        )

    monkeypatch.setattr(node_gate, "run_repo", fake_run)
    result = node_gate.baseline_outcomes_node(corpus, old, cache, DOCKER, tmp_path / "npm")

    assert len(runs) == 1, "the record under the default major must not answer"
    assert "old::s::stale" not in result
    written = node_gate.baseline_cache_path(cache, old)
    assert "-node18-" in written.name and written.exists()
    assert node_gate._sidecar(cache, old)["node"] == 18


# --- the list ----------------------------------------------------------------------------------


def test_a_major_outside_the_list_falls_back_and_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    assert tuple(project_config.default("toolchains.node.gate_majors")) == node_gate.GATE_MAJORS
    assert node_gate.default_major() in node_gate.GATE_MAJORS

    choice = node_gate.choose_node("12.16.0\n", DOCKER)
    assert (choice.declared, choice.used) == ("12.16.0", 24)
    assert choice.fallback is not None
    assert "12" in choice.fallback and "gate_majors" in choice.fallback

    monkeypatch.setattr(node_gate, "GATE_MAJORS", (12, 24))
    assert node_gate.choose_node("12.16.0", DOCKER) == node_gate.NodeChoice("12.16.0", 12, None)

    # an alias nobody knows is no declaration: the raw text is kept, nothing falls back
    assert node_gate.choose_node("lts/*", DOCKER) == node_gate.NodeChoice("lts/*", 24, None)


# --- the launch --------------------------------------------------------------------------------


def test_preflight_refuses_a_missing_image_before_spend(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    members = [
        _repository(corpus, "a", "18.20.4"),
        _repository(corpus, "b", "v18.17.1"),
        _repository(corpus, "c", "20.11.0"),
        _repository(corpus, "d", "24.21.0"),
        _repository(corpus, "e", None),
        _repository(corpus, "f", "12.16"),
    ]
    needed = node_gate.gate_majors_needed(corpus, members, DOCKER)
    assert needed == {18: ["a", "b"], 20: ["c"]}

    asked: list[list[str]] = []

    def runner(argv: list[str]) -> int:
        asked.append(argv)
        return 1 if argv[-1] == "node:20-bookworm" else 0

    refusal = node_gate.gate_images_refusal(DOCKER, needed, runner)
    assert asked == [
        [DOCKER, "image", "inspect", "node:18-bookworm"],
        [DOCKER, "image", "inspect", "node:20-bookworm"],
    ], "inspected, never pulled"
    assert "docker pull node:20-bookworm" in refusal
    assert "node:18-bookworm" not in refusal
    assert "c" in refusal

    assert node_gate.gate_images_refusal(DOCKER, needed, lambda argv: 0) == ""
    line = node_gate.gate_majors_line(needed)
    assert "18 (a, b)" in line and "20 (c)" in line

    # the hosted gate needs no image
    assert node_gate.gate_majors_needed(corpus, members, LOCAL_RUNTIME) == {}
    assert node_gate.gate_images_refusal(LOCAL_RUNTIME, {18: ["a"]}, runner) == ""


def test_the_launch_asks_the_gate_for_its_images() -> None:
    """The benchmark's Node launch block prints the majors and returns the preflight exit on a
    refusal - on a dry run as on a launch."""
    source = (Path(node_gate.__file__).parent / "arm_run.py").read_text(encoding="utf-8")
    block = source[source.index('if gate.toolchain == "node":') :]
    block = block[: block.index("elif gate.enabled and gate.runtime and not args.dry_run:")]
    assert "node_gate.gate_majors_needed(" in block
    assert "node_gate.gate_images_refusal(" in block
    refusal_at = block.index("node_gate.gate_images_refusal(")
    assert "return EXIT_PREFLIGHT" in block[refusal_at:]
    assert (
        "args.dry_run" not in block[refusal_at : block.index("return EXIT_PREFLIGHT", refusal_at)]
    )


# --- the hosted gate ---------------------------------------------------------------------------


def test_hosted_gate_records_and_does_not_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    choice = node_gate.choose_node("18.20.4", LOCAL_RUNTIME)
    assert choice == node_gate.NodeChoice("18.20.4", 24, node_gate.FALLBACK_HOSTED)
    assert node_gate.FALLBACK_HOSTED == "hosted gate has one Node"

    corpus = tmp_path / "corpus"
    old = _repository(corpus, "old", "18.20.4")
    assert node_gate.pin_node(corpus, old, LOCAL_RUNTIME).used == 24
    assert "-node" not in node_gate.baseline_cache_path(tmp_path / "_baselines", old).name

    seen: list[tuple[list[str], dict[str, str] | None]] = []

    def fake_execute(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append((argv, kwargs.get("env")))
        return processes.completed(argv, 0, "ok\n", None)

    monkeypatch.setattr(node_gate, "_execute", fake_execute)
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / ".nvmrc").write_text("18.20.4", encoding="utf-8")
    plan = node_gate.RunPlan(install=None, test="true", manager="npm", how=node_gate.HOW_NONE)
    run = node_gate.run_repo(tree, plan, LOCAL_RUNTIME, tmp_path / "npm")

    argv, env = seen[0]
    assert argv == ["sh", "-c", "true"]
    assert env is not None and env["PATH"].startswith(f"{node_gate.NODE_BIN}:")
    assert (run.node_declared, run.node_used, run.node_fallback) == (
        "18.20.4",
        24,
        "hosted gate has one Node",
    )


# --- the row -----------------------------------------------------------------------------------


def test_row_records_declared_and_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_execute(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return processes.completed(argv, 0, "ok 1 - works\n# tests 1\n# pass 1\n", None)

    monkeypatch.setattr(node_gate, "_execute", fake_execute)

    def row(nvmrc: str | None, runtime: str) -> dict[str, Any]:
        copy = tmp_path / f"copy-{len(list(tmp_path.iterdir()))}"
        copy.mkdir()
        (copy / "package.json").write_text('{"scripts": {"test": "tap"}}', encoding="utf-8")
        if nvmrc is not None:
            (copy / ".nvmrc").write_text(nvmrc, encoding="utf-8")
        made = node_gate._run_row("repo", copy, runtime, tmp_path / "npm", 60, lambda *a, **k: None)
        assert made is not None
        return made[0]

    declared = row("18.20.4\n", DOCKER)
    assert (declared["node_declared"], declared["node_used"]) == ("18.20.4", 18)
    assert "node_fallback" not in declared

    silent = row(None, DOCKER)
    assert (silent["node_declared"], silent["node_used"]) == (None, 24)
    assert "node_fallback" not in silent

    outside = row("16.15.0", DOCKER)
    assert (outside["node_declared"], outside["node_used"]) == ("16.15.0", 24)
    assert "gate_majors" in outside["node_fallback"]

    hosted = row("18.20.4", LOCAL_RUNTIME)
    assert (hosted["node_declared"], hosted["node_used"], hosted["node_fallback"]) == (
        "18.20.4",
        24,
        "hosted gate has one Node",
    )


def test_the_summary_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_execute(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return processes.completed(argv, 0, "ok 1 - works\n# tests 1\n# pass 1\n", None)

    monkeypatch.setattr(node_gate, "_execute", fake_execute)
    clone = tmp_path / "clone"
    clone.mkdir()
    (clone / "package.json").write_text('{"scripts": {"test": "tap"}}', encoding="utf-8")
    (clone / ".nvmrc").write_text("18.20.4", encoding="utf-8")
    pin = Member("repo", "https://example.invalid/repo", "main", "a" * 40, "code")
    result = node_gate.run_node_gate(
        {"repo": clone},
        {"repo": pin},
        lambda name: {"repo::tap::works": "pass"},
        tmp_path / "gate",
        DOCKER,
        tmp_path / "npm",
    )
    assert result.summary == "1 repositories; 1 tests; 0 failing; 0 regressions"
    assert result.by_service["repo"]["node_used"] == 18


# --- a real container --------------------------------------------------------------------------


def _image_present(image: str) -> bool:
    runtime = shutil.which(DOCKER)
    if runtime is None:
        return False
    done = processes.run(
        [runtime, "image", "inspect", image], capture_output=True, text=True, check=False
    )
    return done.returncode == 0


def test_a_real_gate_container_runs_the_declared_major(tmp_path: Path) -> None:
    if not _image_present("node:18-bookworm"):
        pytest.skip("no container runtime or no node:18-bookworm image on this box")
    tree = tmp_path / "tiny"
    tree.mkdir()
    (tree / ".nvmrc").write_text("18\n", encoding="utf-8")
    (tree / "package.json").write_text(
        '{"name": "tiny", "version": "1.0.0", "scripts": {"test": "node --version"}}\n',
        encoding="utf-8",
    )
    runtime = shutil.which(DOCKER)
    assert runtime is not None
    run = node_gate.run_repo(tree, node_gate.plan(tree), runtime, tmp_path / "npm", 300)
    assert run.exit_code == 0, run.stdout[-600:]
    assert (run.node_declared, run.node_used, run.node_fallback) == ("18", 18, None)
    assert any(line.strip().startswith("v18.") for line in run.stdout.splitlines()), run.stdout[
        -600:
    ]
