"""Tests for `autonomous_agent/harness/arm_image/` - the one image the contained arms run in.

The recipe is pinned as **text**: no daemon, no build, no network. The `Dockerfile` must agree with
the container-side constants `autonomous_agent/harness/arm_container.py` spells (`CONTAINER_HOME`,
`CONTAINER_JAVA_HOME`, `CONTAINER_PATH`, `CONTAINER_WORKSPACE`, `CONTAINER_LANG`), because the
harness *builds* the arm's environment from those and never inherits it - an image whose layout
disagreed would give the arm a `PATH` naming directories that do not exist. `build.sh` must tag
what `arm_image()` resolves when `AA_ARM_IMAGE` is unset, or the harness would start a container
from an image nobody built.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from autonomous_agent.harness.arm_container import (
    ARM_IMAGE_ENV,
    CONTAINER_HOME,
    CONTAINER_JAVA_HOME,
    CONTAINER_LANG,
    CONTAINER_PATH,
    CONTAINER_WORKSPACE,
    DEFAULT_ARM_IMAGE,
)

IMAGE_DIR = Path(__file__).resolve().parents[2] / "autonomous_agent" / "harness" / "arm_image"
DOCKERFILE = IMAGE_DIR / "Dockerfile"
BUILD_SH = IMAGE_DIR / "build.sh"

BASE_IMAGE = "public.ecr.aws/amazonlinux/amazonlinux:2023"
MAVEN_HOME = "/opt/maven"
GO_ROOT = "/usr/local/go"

#: What the one `dnf install` must name, each exactly once. Python is 3.12,
#: not the base image's 3.9: the Lorekeeper package depends on `mcp>=2.0`, which needs 3.10+.
#: `which`: node-rdkafka's librdkafka configure calls `which install`.
REQUIRED_PACKAGES: tuple[str, ...] = (
    "git",
    "java-21-amazon-corretto-devel",
    "python3.12",
    "python3.12-pip",
    "golang",
    "bubblewrap",
    "socat",
    "tar",
    "gzip",
    "xz",
    "shadow-utils",
    "which",
)


def _instructions(text: str) -> list[tuple[str, str]]:
    """`(INSTRUCTION, arguments)` per Dockerfile instruction: comment lines dropped first (Docker
    allows them inside a continued `RUN`), then backslash continuations joined."""
    kept = [line for line in text.splitlines() if not line.strip().startswith("#")]
    joined = re.sub(r"\\\n\s*", " ", "\n".join(kept))
    out: list[tuple[str, str]] = []
    for line in joined.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        head, _, rest = stripped.partition(" ")
        out.append((head.upper(), rest.strip()))
    return out


def _env(instructions: list[tuple[str, str]]) -> dict[str, str]:
    """Every `ENV KEY=VALUE ...` pair, later instructions winning, as the image would see them."""
    env: dict[str, str] = {}
    for name, args in instructions:
        if name != "ENV":
            continue
        for pair in args.split():
            key, _, value = pair.partition("=")
            env[key] = value.strip('"')
    return env


def _args(instructions: list[tuple[str, str]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, args in instructions:
        if name == "ARG":
            key, _, value = args.partition("=")
            out[key] = value.strip('"')
    return out


def _dnf_install_packages(runs: list[str]) -> list[str]:
    """The package tokens of every `dnf install` in every RUN, in order."""
    packages: list[str] = []
    for run in runs:
        for match in re.finditer(r"dnf\s+(?:-\S+\s+)*install\s+([^&;|]*)", run):
            packages += [tok for tok in match.group(1).split() if not tok.startswith("-")]
    return packages


def test_the_dockerfile_installs_every_tool_the_arms_need_and_runs_as_uid_1000() -> None:
    assert DOCKERFILE.is_file(), f"{DOCKERFILE} is missing"
    text = DOCKERFILE.read_text(encoding="utf-8")
    instructions = _instructions(text)
    runs = [args for name, args in instructions if name == "RUN"]

    froms = [args for name, args in instructions if name == "FROM"]
    assert len(froms) == 1 and froms[0].split()[-1] == BASE_IMAGE, froms

    packages = _dnf_install_packages(runs)
    assert sum("dnf" in run and "install" in run for run in runs) == 1, "one dnf install layer"
    for package in REQUIRED_PACKAGES:
        assert packages.count(package) == 1, f"{package}: named {packages.count(package)}x"

    # Node 20, pinned, from the official arm64 tarball; the Claude Code CLI on top of it.
    build_args = _args(instructions)
    assert re.fullmatch(r"20\.\d+\.\d+", build_args.get("NODE_VERSION", "")), build_args
    assert any("node-v${NODE_VERSION}-linux-arm64.tar.xz" in run for run in runs), runs
    assert any(
        re.search(r"""npm install -g ["']?@anthropic-ai/claude-code(@[^"'\s]+)?["']?(\s|$)""", run)
        for run in runs
    ), "the Claude Code CLI is installed globally"

    # Maven 3.9 from the Apache tarball at /opt/maven.
    assert re.fullmatch(r"3\.9\.\d+", build_args.get("MAVEN_VERSION", "")), build_args
    assert any(MAVEN_HOME in run for run in runs)

    # The Lorekeeper package, copied into the build context by build.sh and pip-installed.
    copies = [args for name, args in instructions if name == "COPY"]
    assert any(args.split()[0].rstrip("/") == "lorekeeper" for args in copies), copies
    assert any(
        re.search(r"pip install\b.*\blorekeeper\b", run) for run in runs
    ), "pip installs the Lorekeeper package"

    # Every directory the harness puts on PATH exists in the image, or is created here.
    for entry in CONTAINER_PATH.split(":"):
        if entry in ("/usr/bin", "/bin"):
            continue
        parent = entry.removesuffix("/bin")
        assert parent in text, f"{entry} is on CONTAINER_PATH but the Dockerfile never spells it"
    assert GO_ROOT in text, "Go is reachable at /usr/local/go (CONTAINER_PATH)"

    # The unprivileged user, and the environment the image ends with.
    useradd = [run for run in runs if "useradd" in run]
    assert len(useradd) == 1, useradd
    command = useradd[0][useradd[0].index("useradd") :].split("&&")[0]
    assert re.search(r"\s-u\s+1000(\s|$)", command), command
    assert re.search(rf"\s-d\s+{re.escape(CONTAINER_HOME)}(\s|$)", command), command
    assert command.split()[-1] == "agent", command

    env = _env(instructions)
    assert env["HOME"] == CONTAINER_HOME
    assert env["JAVA_HOME"] == CONTAINER_JAVA_HOME
    assert env["MAVEN_HOME"] == MAVEN_HOME
    assert env["LANG"] == CONTAINER_LANG
    assert env["PATH"] == CONTAINER_PATH, "the image's PATH is the one the harness hands in"

    users = [args for name, args in instructions if name == "USER"]
    assert users and users[-1] == "agent", users
    workdirs = [args for name, args in instructions if name == "WORKDIR"]
    assert workdirs and workdirs[-1] == CONTAINER_WORKSPACE, workdirs
    # No root step after the switch: the last USER is the last instruction that could change who runs.
    last_user = max(i for i, (name, _) in enumerate(instructions) if name == "USER")
    assert all(name != "RUN" for name, _ in instructions[last_user:]), "no RUN after USER agent"


def test_build_sh_tags_the_default_image_name() -> None:
    assert BUILD_SH.is_file(), f"{BUILD_SH} is missing"
    assert os.access(BUILD_SH, os.X_OK), "build.sh must carry the executable bit"
    text = BUILD_SH.read_text(encoding="utf-8")
    assert text.startswith("#!"), "build.sh needs a shebang"
    subprocess.run(["bash", "-n", str(BUILD_SH)], check=True)

    # The tag is `AA_ARM_IMAGE` with the resolver's own default - `${AA_ARM_IMAGE:-aa-arm:2026-09}`.
    default = f"${{{ARM_IMAGE_ENV}:-{DEFAULT_ARM_IMAGE}}}"
    assert default in text, f"build.sh must tag {default}"
    assert "docker build" in text and "--platform linux/arm64" in text, text
    assert "command -v docker" in text, "fails fast when docker is absent"
    # The Lorekeeper checkout is copied into the build context, not read from a git URL.
    assert "pyproject.toml" in text and "lorekeeper" in text, "copies the Lorekeeper checkout"
    assert "mktemp" in text, "the context is staged in a temporary directory, not in the tree"


# --- `uv` in the image, for the `aws-mcp` server the harness grants ----------------------------


def test_the_image_installs_uv_for_the_granted_aws_mcp_server() -> None:
    """The harness grants the operator's other MCP servers to the arms, and this box's `aws-mcp`
    is `uvx mcp-proxy-for-aws-cli`, which fails with `ENOENT` in an image without `uvx`. The
    layer sits after the Lorekeeper layer
    (the Python it rides on is already there) and before `useradd` (a root install lands in
    `/usr/local/bin`, which `CONTAINER_PATH` names), and the same `RUN` proves `uvx` is where the
    arm will look. The tag is `aa-arm:2026-09` and `build.sh` does not name `uv`."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    instructions = _instructions(text)
    runs = [(i, args) for i, (name, args) in enumerate(instructions) if name == "RUN"]

    lorekeeper = [i for i, run in runs if re.search(r"pip install\b.*\blorekeeper\b", run)]
    uv = [
        i
        for i, run in runs
        if re.search(r"python3\.12 -m pip install --no-cache-dir uv(\s|$)", run)
    ]
    useradd = [i for i, run in runs if "useradd" in run]
    assert len(lorekeeper) == 1 and len(uv) == 1 and len(useradd) == 1, (lorekeeper, uv, useradd)
    assert lorekeeper[0] < uv[0] < useradd[0], "uv after the Lorekeeper layer, before useradd"

    uv_run = dict(runs)[uv[0]]
    assert "test -x /usr/local/bin/uvx" in uv_run, "the build verifies uvx in the same RUN"
    assert "/usr/local/bin" in CONTAINER_PATH.split(":"), "where the arm's PATH will find it"
    assert "uv" not in _dnf_install_packages([run for _, run in runs]), "from pip, not dnf"
    assert "aws-mcp" in text and "ENOENT" in text, "the comment says why (server, measurement)"

    assert DEFAULT_ARM_IMAGE == "aa-arm:2026-09", "the tag does not move for a rebuild"
    build_sh = BUILD_SH.read_text(encoding="utf-8")
    assert "uv" not in build_sh.split() and "uvx" not in build_sh, "build.sh is unchanged"
