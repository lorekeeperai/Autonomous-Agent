"""The developer image carries Node 24 at `/opt/node24`
beside Node 20 at `/usr/local`, pinned as **text** - no daemon, no build, no network.

`autonomous_agent/images/developer.Dockerfile` installs Node 24 from the official arm64 tarball,
checksum-verified against the release's `SHASUMS256.txt` exactly as its Node 20 block does, into
`/opt/node24`, and adds `python3 make gcc-c++` for native modules on its one `dnf -y install`
line; its `ENV` names no `/opt/node24`, so the three AgentCore images that restate it key for key stay equal
(tests/unit/test_agentcore_images.py) and each of them says in a comment above its final-stage `ENV`
that `/opt/node24` is off `PATH` because the toolchain decides at run time
(`arm_container.container_path`, `agent_main`'s session PATH). `images/build.sh`'s developer smoke
checks both majors: `/opt/node24/bin/node` is 24.x and `node` on the image's own `PATH` is
20.x. When the arm image carries `NODE24_VERSION` both images pin the same
release.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ROLE_IMAGES_DIR = ROOT / "autonomous_agent" / "images"
DEVELOPER_DOCKERFILE = ROLE_IMAGES_DIR / "developer.Dockerfile"
BUILD_SH = ROLE_IMAGES_DIR / "build.sh"
ARM_DOCKERFILE = ROOT / "autonomous_agent" / "harness" / "arm_image" / "Dockerfile"
AGENTCORE_IMAGES_DIR = ROOT / "extensions" / "agentcore" / "images"

#: The `PATH` the developer image's one `ENV` sets, byte for byte - `/opt/node24` is not in it:
#: the toolchain puts Node 24 first at run time, for a Node corpus only.
DEVELOPER_PATH = (
    "/opt/aa/venv/bin:/home/agent/.local/bin:/opt/maven/bin:/usr/local/go/bin"
    ":/usr/local/bin:/usr/bin:/bin"
)
#: The `PATH` each AgentCore image's final-stage `ENV` restates (the parent's, key for key).
AGENTCORE_PATHS: dict[str, str] = {
    "developer": DEVELOPER_PATH,
    "orchestrator": DEVELOPER_PATH,
    "arm": "/home/agent/.local/bin:/opt/maven/bin:/usr/local/go/bin:/usr/local/bin:/usr/bin:/bin",
}
NATIVE_MODULE_BUILD_TOOLS: tuple[str, ...] = ("python3", "make", "gcc-c++")
TOOLCHAIN_COMMENT_WORDS: tuple[str, ...] = ("/opt/node24", "toolchain decides")


def _read(path: Path) -> str:
    assert path.is_file(), path
    return path.read_text(encoding="utf-8")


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


def _stages(instructions: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    stages: list[list[tuple[str, str]]] = []
    for instruction in instructions:
        if instruction[0] == "FROM":
            stages.append([])
        if not stages and instruction[0] == "ARG":
            # An argument declared before the first stage names the parent's registry.
            continue
        assert stages, f"{instruction} before the first FROM"
        stages[-1].append(instruction)
    return stages


def _env(instructions: list[tuple[str, str]]) -> dict[str, str]:
    env: dict[str, str] = {}
    for name, args in instructions:
        if name != "ENV":
            continue
        for pair in args.split():
            key, _, value = pair.partition("=")
            env[key] = value.strip('"')
    return env


def _arg_default(text: str, name: str) -> str | None:
    """The default of `ARG <name>=<value>`, or None when the Dockerfile declares no such ARG."""
    match = re.search(rf"(?m)^ARG {re.escape(name)}=(\S+)\s*$", text)
    return match.group(1) if match else None


def _runs_naming(text: str, needle: str) -> list[str]:
    return [args for head, args in _instructions(text) if head == "RUN" and needle in args]


def test_developer_dockerfile_installs_node_24_at_opt_node24_checksum_verified() -> None:
    """`ARG NODE24_VERSION` is a 24.x release; one `RUN` fetches `node-v${NODE24_VERSION}-linux-arm64.tar.xz`
    and the release's `SHASUMS256.txt`, verifies the tarball with `sha256sum -c -` before extracting it
    into `/opt/node24` with `--no-same-owner`, removes the tarball and the checksum file, and proves
    `/opt/node24/bin/node` answers `v24.` - the Node 20 block's shape, version and destination apart.
    """
    text = _read(DEVELOPER_DOCKERFILE)
    version = _arg_default(text, "NODE24_VERSION")
    assert version is not None, "developer.Dockerfile declares ARG NODE24_VERSION"
    assert re.fullmatch(r"24\.\d+\.\d+", version), version
    runs = _runs_naming(text, "${NODE24_VERSION}")
    assert len(runs) == 1, runs
    (run,) = runs
    for needle in (
        (
            'curl -fsSL "https://nodejs.org/dist/v${NODE24_VERSION}/'
            'node-v${NODE24_VERSION}-linux-arm64.tar.xz"'
        ),
        'curl -fsSL "https://nodejs.org/dist/v${NODE24_VERSION}/SHASUMS256.txt"',
        'grep " node-v${NODE24_VERSION}-linux-arm64.tar.xz\\$"',
        "sha256sum -c -",
        "mkdir -p /opt/node24",
        "-C /opt/node24 --strip-components=1 --no-same-owner",
        "/opt/node24/bin/node --version | grep -q '^v24\\.'",
    ):
        assert needle in run, needle
    assert (
        run.index("sha256sum -c -") < run.index("tar -xJf") < run.index("/opt/node24/bin/node")
    ), "verify, then extract, then prove the major"
    tarball = re.search(r'linux-arm64\.tar\.xz"\s+-o\s+(\S+)', run)
    assert tarball, run
    clauses = [clause.strip() for clause in run.split("&&")]
    removed = set(" ".join(c for c in clauses if c.startswith("rm -f ")).split())
    assert tarball.group(1) in removed, (tarball.group(1), removed)
    assert "/tmp/SHASUMS256.txt" in removed, removed
    assert "/usr/local" not in run, "Node 24 never touches Node 20's prefix"


def test_node_20_the_maven_block_and_the_env_are_unchanged() -> None:
    """Node 20 stays at `/usr/local` (`ARG NODE_VERSION` 20.x, `-C /usr/local`, `grep -q '^v20\\.'`), the
    Maven block stays, and the single `ENV` keeps `MAVEN_CONFIG`, `JAVA_HOME`, `MAVEN_HOME` and the
    pinned `PATH` literal with no `/opt/node24` in it - so the AgentCore images' restated `ENV` stays equal.
    """
    text = _read(DEVELOPER_DOCKERFILE)
    node20 = _arg_default(text, "NODE_VERSION")
    assert node20 is not None and re.fullmatch(r"20\.\d+\.\d+", node20), node20
    runs = _runs_naming(text, "${NODE_VERSION}")
    assert len(runs) == 1, runs
    (run,) = runs
    assert "-C /usr/local --strip-components=1 --no-same-owner" in run
    assert "node --version | grep -q '^v20\\.'" in run
    assert "/opt/node24" not in run, "the Node 20 block is untouched"
    maven = _runs_naming(text, "${MAVEN_VERSION}")
    assert len(maven) == 1, maven
    assert "sha512sum -c -" in maven[0] and "-C /opt/maven" in maven[0]
    instructions = _instructions(text)
    envs = [args for head, args in instructions if head == "ENV"]
    assert len(envs) == 1, envs
    assert "/opt/node24" not in envs[0], envs[0]
    env = _env(instructions)
    assert env["PATH"] == DEVELOPER_PATH, env["PATH"]
    assert env["MAVEN_CONFIG"] == "/home/agent/.m2"
    assert env["JAVA_HOME"] == "/usr/lib/jvm/java-21-amazon-corretto"
    assert env["MAVEN_HOME"] == "/opt/maven"
    users = [args for head, args in instructions if head == "USER"]
    assert users and users[-1] == "agent", users


def test_the_dnf_line_names_the_native_module_build_tools() -> None:
    """`python3 make gcc-c++` (what `node-gyp` needs for `node-rdkafka` and its kind) join the image's
    one `dnf -y install` line - no new layer - beside Corretto and Go."""
    text = _read(DEVELOPER_DOCKERFILE)
    installs = _runs_naming(text, "dnf -y install")
    assert len(installs) == 1, installs
    packages = installs[0].split("dnf -y install", 1)[1].split("&&", 1)[0].split()
    for package in NATIVE_MODULE_BUILD_TOOLS:
        assert package in packages, (package, packages)
    for kept in ("java-21-amazon-corretto-devel", "golang"):
        assert kept in packages, (kept, packages)


def test_the_arm_and_developer_images_pin_the_same_node_24() -> None:
    """When `autonomous_agent/harness/arm_image/Dockerfile` carries `NODE24_VERSION`, the two images pin the
    same 24.x release: one Node for the corpus."""
    developer = _arg_default(_read(DEVELOPER_DOCKERFILE), "NODE24_VERSION")
    assert developer is not None, "developer.Dockerfile declares ARG NODE24_VERSION"
    arm = _arg_default(_read(ARM_DOCKERFILE), "NODE24_VERSION")
    if arm is None:
        pytest.skip(
            "autonomous_agent/harness/arm_image/Dockerfile carries no NODE24_VERSION yet (AA-391)"
        )
    assert arm == developer, (arm, developer)


def test_build_sh_smokes_opt_node24_on_the_developer_image() -> None:
    """`bash -n` passes; inside `smoke()`'s toolchain block the developer image is run with
    `/opt/node24/bin/node --version` (must say `v24.`) and `node --version` (must still say `v20.`),
    each failure naming itself and exiting 1; the script still calls `smoke "$developer_image" java`;
    the header's smoke paragraph says so."""
    build = _read(BUILD_SH)
    syntax = subprocess.run(
        ["bash", "-n", str(BUILD_SH)],
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr
    start = build.index("smoke() {")
    smoke = build[start : build.index("\n}\n", start)]
    toolchain_block = smoke[smoke.index('if [ "$toolchain" = "java" ]; then') :]
    node24 = toolchain_block.index('"$tag" /opt/node24/bin/node --version')
    assert "v24." in toolchain_block[node24:], "a v24. case follows the /opt/node24 call"
    assert "/opt/node24 is not Node 24" in toolchain_block
    node20 = toolchain_block.index('"$tag" node --version')
    assert "v20." in toolchain_block[node20:], "a v20. case follows the PATH node call"
    assert toolchain_block.count("exit 1") >= 4, "each of the four new failures exits 1"
    assert 'smoke "$developer_image" java' in build
    header = "\n".join(
        line
        for line in build[: build.index("set -euo pipefail")].splitlines()
        if line.startswith("#")
    )
    assert "/opt/node24" in header, "the header's smoke paragraph names the Node 24 check"
    assert (
        "arm_image" not in build
    ), "the role images are their own script (test_containers pins it)"


def test_agentcore_dockerfiles_say_the_toolchain_decides_the_path() -> None:
    """Each of developer/arm/orchestrator carries exactly one comment line naming `/opt/node24` and
    `toolchain decides`, placed in the final stage above its `ENV`; the `PATH=` literal is the pinned
    one and `/opt/node24` appears in no `ENV`."""
    for runtime, path in AGENTCORE_PATHS.items():
        text = _read(AGENTCORE_IMAGES_DIR / f"{runtime}.Dockerfile")
        lines = text.splitlines()
        comments = [
            i
            for i, line in enumerate(lines)
            if line.strip().startswith("#") and all(w in line for w in TOOLCHAIN_COMMENT_WORDS)
        ]
        assert len(comments) == 1, (runtime, comments)
        scratch = next(i for i, line in enumerate(lines) if re.fullmatch(r"FROM\s+scratch", line))
        env_line = next(
            i for i, line in enumerate(lines) if i > scratch and line.startswith("ENV ")
        )
        assert scratch < comments[0] < env_line, (runtime, "the comment sits above the final ENV")
        for forbidden in ("/home/ec2-user", ".env", "ENTRYPOINT"):
            assert forbidden not in lines[comments[0]], (runtime, forbidden)
        instructions = _instructions(text)
        envs = [args for head, args in instructions if head == "ENV"]
        assert all("/opt/node24" not in args for args in envs), (runtime, envs)
        final_env = _env(_stages(instructions)[-1])
        assert final_env["PATH"] == path, (runtime, final_env["PATH"])
