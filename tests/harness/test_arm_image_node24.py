"""Tests for Node 24 side by side at `/opt/node24` in the
arm image, the native-module build tools in the one dnf layer, build.sh's smoke under both PATHs,
and `container_path(toolchain)` / `container_env(toolchain=)`.

Pinned as **text**, like `test_arm_image.py`: no daemon, no build, no network. Node 20 stays at
`/usr/local` for Claude Code and the image's `ENV PATH` is `CONTAINER_PATH`, so a Maven run
never sees Node 24; `container_path("node")` puts `/opt/node24/bin`
first only for a Node corpus, and Claude Code then runs on Node 24.
"""

from __future__ import annotations

import re
import subprocess

import pytest

from autonomous_agent.harness import arm_container
from autonomous_agent.harness.arm_container import (
    CONTAINER_PATH,
    NODE24_BIN,
    TOOLCHAIN_PATHS,
    container_env,
    container_path,
)
from tests.harness.test_arm_image import (
    BUILD_SH,
    DOCKERFILE,
    _args,
    _dnf_install_packages,
    _env,
    _instructions,
)

NODE24_ROOT = "/opt/node24"
NODE24_TARBALL = "node-v${NODE24_VERSION}-linux-arm64.tar.xz"
NODE20_TARBALL = "node-v${NODE_VERSION}-linux-arm64.tar.xz"
CLI_INSTALL = re.compile(
    r"""npm install -g ["']?@anthropic-ai/claude-code(@[^"'\s]+)?["']?(\s|$)"""
)

CREDS = {
    "AWS_ACCESS_KEY_ID": "AKIA",
    "AWS_SECRET_ACCESS_KEY": "secret",
    "AWS_SESSION_TOKEN": "token",
}


def _runs() -> tuple[str, list[tuple[str, str]], list[str]]:
    text = DOCKERFILE.read_text(encoding="utf-8")
    instructions = _instructions(text)
    return text, instructions, [args for name, args in instructions if name == "RUN"]


def _curl_targets(run: str) -> list[str]:
    """The `-o <path>` of every `curl` in the RUN, in order (the tarball first, the checksum file)."""
    return re.findall(r"curl\s[^&|;]*?-o\s+(\S+)", run)


def _removed(run: str) -> set[str]:
    """Every path an `rm -f` segment of the RUN names."""
    removed: set[str] = set()
    for segment in run.split("&&"):
        match = re.search(r"rm -f\s+(.*)$", segment.strip())
        if match:
            removed.update(match.group(1).split())
    return removed


def test_the_dockerfile_installs_node_24_at_opt_node24_checksum_verified() -> None:
    text, instructions, runs = _runs()
    build_args = _args(instructions)
    assert re.fullmatch(r"24\.\d+\.\d+", build_args.get("NODE24_VERSION", "")), build_args

    node24 = [run for run in runs if NODE24_TARBALL in run]
    assert len(node24) == 1, f"one RUN installs Node 24: {node24}"
    run = node24[0]
    assert "SHASUMS256.txt" in run and "sha256sum -c -" in run, "checksum-verified like Node 20"
    assert f"mkdir -p {NODE24_ROOT}" in run, run
    assert f"-C {NODE24_ROOT}" in run and "--no-same-owner" in run, run
    assert f"{NODE24_ROOT}/bin/node --version | grep -q '^v24\\.'" in run, run
    tarball, shasums = _curl_targets(run)[:2]
    assert tarball.endswith(".tar.xz") and shasums.endswith("SHASUMS256.txt"), (tarball, shasums)
    assert {tarball, shasums} <= _removed(run), "the tarball and the checksum file are removed"
    assert CLI_INSTALL.search(run) is None, "the CLI is Node 20's layer, not this one"
    # The header says where it is and why PATH does not name it.
    assert NODE24_ROOT in text.split("FROM", 1)[0], "the header comment names /opt/node24"
    assert "container_path" in text, "the header says container_path puts it first for Node only"


def test_node_20_stays_at_usr_local_and_the_path_is_unchanged() -> None:
    _, instructions, runs = _runs()
    build_args = _args(instructions)
    assert re.fullmatch(r"20\.\d+\.\d+", build_args.get("NODE_VERSION", "")), build_args

    node20 = [run for run in runs if NODE20_TARBALL in run]
    assert len(node20) == 1, node20
    run = node20[0]
    assert "-C /usr/local " in run and "node --version | grep -q '^v20\\.'" in run, run
    assert CLI_INSTALL.search(run), "the Claude Code CLI is installed in the Node 20 layer"
    assert NODE24_ROOT not in run, "the Node 20 layer knows nothing of /opt/node24"

    env = _env(instructions)
    assert env["PATH"] == CONTAINER_PATH, "the image's PATH is unchanged (the maven default)"
    for name, args in instructions:
        if name == "ENV":
            assert NODE24_ROOT not in args, f"/opt/node24 is never on an ENV line: {args}"


def test_the_one_dnf_layer_names_the_native_module_build_tools() -> None:
    _, _, runs = _runs()
    assert sum("dnf" in run and "install" in run for run in runs) == 1, "one dnf install layer"
    packages = _dnf_install_packages(runs)
    for package in ("python3", "make", "gcc-c++"):
        assert packages.count(package) == 1, f"{package}: named {packages.count(package)}x"
    assert packages.count("python3.12") == 1, "the Lorekeeper Python stays"


def test_build_sh_smokes_node_24_and_claude_under_both_paths() -> None:
    text = BUILD_SH.read_text(encoding="utf-8")
    subprocess.run(["bash", "-n", str(BUILD_SH)], check=True)
    lines = text.splitlines()

    def _index(needle: str) -> int:
        """The one non-comment line carrying `needle` (the usage comment names `docker build` too)."""
        hits = [
            i
            for i, line in enumerate(lines)
            if needle in line and not line.lstrip().startswith("#")
        ]
        assert len(hits) == 1, f"{needle!r}: {len(hits)} lines"
        return hits[0]

    build = _index("docker build ")
    built = _index('echo "build.sh: built $image"')
    node24 = _index("/opt/node24/bin/node --version | grep '^v24\\.'")
    node24_claude = _index("PATH=/opt/node24/bin:$PATH claude --version")
    own_path_claude = [
        i
        for i, line in enumerate(lines)
        if "claude --version" in line and "/opt/node24" not in line and not line.startswith("#")
    ]
    assert own_path_claude, "the CLI is smoked under the image's own PATH too"
    for index in (node24, node24_claude, *own_path_claude):
        assert build < index < built, "the smoke runs after the build and before the built line"
    smoke = "\n".join(lines[build + 1 : built])
    assert "--user 1000:1000" in smoke, "the smoke runs as the arm's uid"
    assert "--rm" in smoke, "the smoke container is removed"
    assert "exit 1" in smoke, "a failing smoke exits 1 before the built line"


def test_container_path_per_toolchain() -> None:
    assert NODE24_BIN == "/opt/node24/bin"
    assert set(TOOLCHAIN_PATHS) == {"maven", "node"}
    assert container_path("maven") == CONTAINER_PATH
    assert container_path("node") == "/opt/node24/bin:" + CONTAINER_PATH
    assert container_path("node").split(":")[1:] == CONTAINER_PATH.split(":")
    with pytest.raises(ValueError, match="maven") as excinfo:
        container_path("go")
    assert "node" in str(excinfo.value) and "go" in str(excinfo.value)
    assert {"container_path", "NODE24_BIN", "TOOLCHAIN_PATHS"} <= set(arm_container.__all__)


def test_container_env_takes_the_toolchain_and_an_explicit_path_still_wins() -> None:
    default = container_env(credentials=CREDS, region="us-east-1", model_id="m")
    maven = container_env(credentials=CREDS, region="us-east-1", model_id="m", toolchain="maven")
    node = container_env(credentials=CREDS, region="us-east-1", model_id="m", toolchain="node")
    assert default["PATH"] == CONTAINER_PATH, "today's default is the maven PATH"
    assert maven == default, "toolchain='maven' is the default spelled out"
    assert node["PATH"] == container_path("node")
    assert {k: v for k, v in node.items() if k != "PATH"} == {
        k: v for k, v in default.items() if k != "PATH"
    }, "the toolchain changes PATH and nothing else"
    assert set(node) == set(default) == set(maven), "the allow-listed key set is unchanged"
    assert set(default) == {
        "HOME",
        "PATH",
        "LANG",
        "JAVA_HOME",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_USE_BEDROCK",
        "AWS_REGION",
        "ANTHROPIC_DEFAULT_FABLE_MODEL",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    }
    explicit = container_env(credentials=CREDS, region="us-east-1", model_id="m", path="/x")
    assert explicit["PATH"] == "/x"
    explicit_node = container_env(
        credentials=CREDS, region="us-east-1", model_id="m", path="/x", toolchain="node"
    )
    assert explicit_node["PATH"] == "/x", "an explicit path wins over either toolchain"
    with pytest.raises(ValueError):
        container_env(credentials=CREDS, region="us-east-1", model_id="m", toolchain="go")
