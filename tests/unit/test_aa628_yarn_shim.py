"""`yarn` works as shipped where Node work runs.

The gate runs yarn through `COREPACK_HOME=… corepack yarn`. The images that carry the Node toolchain
write a `yarn` beside it, at `<NODE.path_prefix>/yarn` - on the PATH exactly when the toolchain is
Node - so sessions and arms resolve a yarn repository as the gate does, and the Node briefs name it.

The recipe is pinned as text (no daemon, no build), and the shim's own text is taken out of each
Dockerfile and run here against stand-ins for `corepack` and `node`.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from autonomous_agent.harness.node_gate import COREPACK_DEFAULT_TO_LATEST, YARN_RUN
from autonomous_agent.nodes.test_preflight import NODE_TEST_PREFLIGHT_PROMPT, preflight_prompt
from autonomous_agent.roles.factory import (
    _developer_build_steps,
    _node_build_steps,
    integration_brief,
)
from autonomous_agent.toolchain import MAVEN, NODE, NODE_YARN_SENTENCE
from tests.harness.test_arm_image import _instructions

ROOT = Path(__file__).resolve().parents[2]
DEVELOPER_DOCKERFILE = ROOT / "autonomous_agent" / "images" / "developer.Dockerfile"
ARM_DOCKERFILE = ROOT / "autonomous_agent" / "harness" / "arm_image" / "Dockerfile"
AGENTCORE_IMAGES_DIR = ROOT / "extensions" / "agentcore" / "images"
SHIM_PATH = f"{NODE.path_prefix}/yarn"


def _runs(dockerfile: Path) -> list[str]:
    return [
        args
        for name, args in _instructions(dockerfile.read_text(encoding="utf-8"))
        if name == "RUN"
    ]


def _shim_run(dockerfile: Path) -> str:
    """The one RUN of `dockerfile` that writes the shim."""
    writers = [run for run in _runs(dockerfile) if f"> {SHIM_PATH}" in run]
    assert len(writers) == 1, (dockerfile.name, len(writers))
    return writers[0]


def _shim_text(dockerfile: Path) -> str:
    """The shim as the RUN's `printf '%s\\n' <line>… > <path>` writes it."""
    tokens = shlex.split(_shim_run(dockerfile))
    assert tokens[:2] == ["printf", "%s\\n"], tokens[:2]
    return "\n".join(tokens[2 : tokens.index(">")]) + "\n"


# --- the recipe -----------------------------------------------------------------------------------


def test_the_shim_sits_beside_node_in_the_developer_and_arm_images() -> None:
    assert SHIM_PATH == "/opt/node24/bin/yarn"
    for dockerfile in (DEVELOPER_DOCKERFILE, ARM_DOCKERFILE):
        runs = _runs(dockerfile)
        run = _shim_run(dockerfile)
        node24 = next(i for i, r in enumerate(runs) if "-C /opt/node24 " in r)
        assert runs.index(run) > node24, (dockerfile.name, "written after Node 24 is unpacked")
        assert f"chmod 0755 {SHIM_PATH}" in run, dockerfile.name
        assert f"sh -n {SHIM_PATH}" in run, (dockerfile.name, "the build parses what it wrote")
        assert not any("corepack enable" in r for r in runs), dockerfile.name


def test_both_images_write_the_same_shim() -> None:
    developer, arm = _shim_text(DEVELOPER_DOCKERFILE), _shim_text(ARM_DOCKERFILE)

    assert developer == arm
    assert developer.startswith("#!/bin/sh\n")
    assert f'exec {YARN_RUN} "$@"' in developer, "the gate's own command"
    assert "corepack enable" not in developer
    assert "'" not in developer, "every line is one single-quoted printf argument"


def test_agentcore_layers_inherit_the_shim() -> None:
    """The session and arm images on AgentCore are layers on the two images above and remove nothing
    under the Node directory."""
    for name in ("developer", "arm", "orchestrator"):
        text = (AGENTCORE_IMAGES_DIR / f"{name}.Dockerfile").read_text(encoding="utf-8")
        assert re.search(r"(?m)^FROM \$\{AA_REGISTRY\}/aa-(developer|arm):2026-09\b", text), name
        assert not re.search(r"rm\b[^\n]*/opt/node24", text), name


# --- the shim, run ----------------------------------------------------------------------------------

_STAND_IN = """#!/bin/sh
{
  echo "argv=$(basename "$0") $*"
  echo "HOME=$HOME"
  echo "COREPACK_HOME=$COREPACK_HOME"
  echo "COREPACK_DEFAULT_TO_LATEST=$COREPACK_DEFAULT_TO_LATEST"
} > "$AA_TEST_RECORD"
"""


class _Box:
    """A directory tree standing in for a container: a home, a temporary directory, a repository, and
    a `bin/` holding the shim beside stand-ins for `corepack` and `node` that record their call."""

    def __init__(self, root: Path, shim: str) -> None:
        self.home, self.tmp, self.repo, self.bin = (
            root / "home",
            root / "tmp",
            root / "repo",
            root / "bin",
        )
        for directory in (self.home, self.tmp, self.repo, self.bin):
            directory.mkdir()
        self.record = root / "record.txt"
        for name, text in (("yarn", shim), ("corepack", _STAND_IN), ("node", _STAND_IN)):
            (self.bin / name).write_text(text, encoding="utf-8")
            (self.bin / name).chmod(0o755)

    def yarn(self, *args: str, cwd: Path | None = None, **env: str) -> dict[str, str]:
        """Run `yarn <args>`; the stand-in's record as a mapping."""
        done = subprocess.run(
            ["yarn", *args],
            cwd=cwd or self.repo,
            env={
                "PATH": f"{self.bin}:/usr/bin:/bin",
                "HOME": str(self.home),
                "TMPDIR": str(self.tmp),
                "AA_TEST_RECORD": str(self.record),
                **env,
            },
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        lines = self.record.read_text(encoding="utf-8").splitlines()
        return dict(line.split("=", 1) for line in lines)


@pytest.fixture(params=[DEVELOPER_DOCKERFILE, ARM_DOCKERFILE], ids=["developer", "arm"])
def box(request: pytest.FixtureRequest, tmp_path: Path) -> _Box:
    return _Box(tmp_path, _shim_text(request.param))


def test_yarn_is_the_gates_corepack_yarn_with_a_writable_corepack_home(box: _Box) -> None:
    seen = box.yarn("install", "--immutable")

    assert seen["argv"] == "corepack yarn install --immutable"
    assert seen["COREPACK_HOME"] == f"{box.home}/.npm/_corepack", "under the npm cache, as the gate"
    assert Path(seen["COREPACK_HOME"]).is_dir() and os.access(seen["COREPACK_HOME"], os.W_OK)
    assert seen["COREPACK_DEFAULT_TO_LATEST"] == COREPACK_DEFAULT_TO_LATEST
    assert seen["HOME"] == str(box.home), "a writable home is left alone"


def test_a_home_that_is_not_writable_is_replaced_by_one_that_is(box: _Box) -> None:
    box.home.chmod(0o555)
    try:
        seen = box.yarn("install")
    finally:
        box.home.chmod(0o755)

    assert seen["argv"] == "corepack yarn install"
    assert seen["COREPACK_HOME"] == f"{box.tmp}/aa-yarn/_corepack"
    assert seen["HOME"] == f"{box.tmp}/aa-yarn/_home"
    assert all(os.access(seen[key], os.W_OK) for key in ("HOME", "COREPACK_HOME"))


def test_a_mounted_npm_cache_under_a_read_only_home_holds_both(box: _Box) -> None:
    (box.home / ".npm").mkdir()
    box.home.chmod(0o555)
    try:
        seen = box.yarn("install")
    finally:
        box.home.chmod(0o755)

    assert seen["COREPACK_HOME"] == f"{box.home}/.npm/_corepack"
    assert seen["HOME"] == f"{box.home}/.npm/_home"


def test_the_callers_corepack_home_wins(box: _Box) -> None:
    seen = box.yarn("--version", COREPACK_HOME="/somewhere/else", COREPACK_DEFAULT_TO_LATEST="1")

    assert seen["COREPACK_HOME"] == "/somewhere/else"
    assert seen["COREPACK_DEFAULT_TO_LATEST"] == "1"


@pytest.mark.parametrize(
    "line",
    [
        "yarnPath: .yarn/releases/yarn-9.9.9.cjs",
        'yarnPath: ".yarn/releases/yarn-9.9.9.cjs"  # vendored',
        "  yarnPath:   '.yarn/releases/yarn-9.9.9.cjs'",
    ],
)
def test_a_repository_that_vendors_yarn_runs_its_own_release(box: _Box, line: str) -> None:
    release = box.repo / ".yarn" / "releases" / "yarn-9.9.9.cjs"
    release.parent.mkdir(parents=True)
    release.write_text("// the repository's own yarn\n", encoding="utf-8")
    (box.repo / ".yarnrc.yml").write_text(f"nodeLinker: node-modules\n{line}\n", encoding="utf-8")
    package = box.repo / "packages" / "one"
    package.mkdir(parents=True)

    seen = box.yarn("install", "--immutable", cwd=package)

    assert seen["argv"] == f"node {release} install --immutable"


def test_a_yarnrc_without_a_usable_yarn_path_goes_through_corepack(box: _Box) -> None:
    (box.repo / ".yarnrc.yml").write_text(
        "nodeLinker: node-modules\nyarnPath: .yarn/releases/absent.cjs\n", encoding="utf-8"
    )

    assert box.yarn("install")["argv"] == "corepack yarn install"


# --- the briefs -------------------------------------------------------------------------------------


def test_the_node_briefs_name_yarn_and_never_corepack_enable() -> None:
    assert "`yarn install --immutable`" in NODE_YARN_SENTENCE
    assert "`yarn.lock`" in NODE_YARN_SENTENCE and "never `corepack enable`" in NODE_YARN_SENTENCE
    child = _node_build_steps("`a.js`", "/tmp/x/", NODE)
    assert NODE_YARN_SENTENCE in child
    assert (
        "`yarn install --immutable` for yarn, never `corepack enable`" in NODE_TEST_PREFLIGHT_PROMPT
    )
    assert "corepack enable &&" not in NODE_TEST_PREFLIGHT_PROMPT


def test_the_maven_briefs_say_nothing_of_yarn() -> None:
    assert "yarn" not in integration_brief(None, toolchain=MAVEN)
    assert "yarn" not in _developer_build_steps("S-1", True, toolchain=MAVEN)
    assert "yarn" not in preflight_prompt(MAVEN)
