"""Contained-role images that start.

The suite builds and runs no container, so these tests read the Dockerfiles and `build.sh` and pin three
properties: the Maven toolchain on the developer image (a base with `dnf`, `python3.12` and `git`), the
interpreter under a world-readable prefix with the import check run as uid 1000 (the run-time user
`agent` must reach the venv's standard library, which a store under `/root` hides), and a post-build
smoke in `build.sh` that starts every image the way the dispatcher does.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from autonomous_agent import cli, containers
from autonomous_agent.config import DEFAULT_ROLE_IMAGES, Settings
from autonomous_agent.containers import ImagesMissing

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "autonomous_agent" / "images"
DOCKERFILES = (
    "base.Dockerfile",
    "business.Dockerfile",
    "architect.Dockerfile",
    "developer.Dockerfile",
)
AL2023 = "public.ecr.aws/amazonlinux/amazonlinux:2023"
DEVELOPER_IMAGE = DEFAULT_ROLE_IMAGES["developer"]

#: Every hardening flag `containers.container_run_argv` passes, as the literal `build.sh` must carry -
#: read from the constants so the script and the dispatcher cannot drift apart silently.
HARDENING = (
    "--rm",
    "--read-only",
    *(f"--tmpfs {target}:{options}" for target, options in containers.TMPFS_OPTIONS.items()),
    f"--user {containers.CONTAINER_USER}",
    "--cap-drop ALL",
    "--security-opt no-new-privileges",
    f"--pids-limit {containers.PIDS_LIMIT}",
)


def _text(name: str) -> str:
    return (IMAGES / name).read_text()


def _froms(text: str) -> list[str]:
    return re.findall(r"(?m)^FROM\s+(\S+)", text)


def _uncommented(text: str) -> str:
    """The Dockerfile or script with comment lines dropped, so a `#` note never counts as a call."""
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def test_the_developer_image_carries_the_build_toolchain_and_the_maven_config() -> None:
    """`MAVEN_CONFIG` lives on the developer image, beside the Corretto 21 / Maven 3.9.9 toolchain
    `build.sh`'s smoke pins; the integration pass and the test preflight run here."""
    text = _text("developer.Dockerfile")
    body = _uncommented(text)
    assert _froms(text) == ["${AA_REGISTRY}/" + containers.BASE_IMAGE], "one FROM: the AL2023 base"
    assert re.search(r"\bdnf\b", body), "the toolchain is installed on the AL2023 base"
    assert re.search(r'(?m)^LABEL\s+aa\.role="developer"', body)
    assert re.search(r"(?m)^ENV\s+.*MAVEN_CONFIG=/home/agent/\.m2", body)
    assert re.search(r"(?m)^USER\s+agent\s*$", body)
    assert not (IMAGES / "executer.Dockerfile").exists(), "retired by AA-299"


def test_the_interpreter_prefix_is_world_readable_and_checked_as_uid_1000() -> None:
    text = _text("base.Dockerfile")
    body = _uncommented(text)
    install_dir = re.search(r"UV_PYTHON_INSTALL_DIR=(\S+)", body)
    assert install_dir, "UV_PYTHON_INSTALL_DIR is set"
    prefix = install_dir.group(1)
    assert prefix.startswith("/opt/") and not prefix.startswith("/root"), prefix
    assert re.search(r"UV_CACHE_DIR=(\S+)", body), "the cache is kept apart from the interpreter"
    assert body.index("UV_PYTHON_INSTALL_DIR=") < body.index(
        "uv python install"
    ), "the prefix is set before the interpreter is installed"
    assert f"chmod -R a+rX {prefix}" in body, "the interpreter tree is readable by every user"
    user_line = re.search(r"(?m)^USER\s+agent\s*$", body)
    assert user_line, "the base switches to the run-time user"
    after_user = body[user_line.end() :]
    checks = re.findall(r"(?m)^RUN\b.*", after_user, flags=re.DOTALL)
    assert checks, "a RUN follows USER agent"
    assert "import autonomous_agent.agent_main" in after_user, "the package imports as uid 1000"
    assert "import lorekeeper.cli" in after_user, "the Lorekeeper server imports as uid 1000"


def test_dnf_appears_only_on_amazon_linux_2023_bases() -> None:
    for name in DOCKERFILES:
        text = _text(name)
        body = _uncommented(text)
        if re.search(r"\bdnf\b", body):
            froms = _froms(text)
            assert froms and (
                froms[0] == AL2023 or froms[0].startswith("${AA_REGISTRY}/aa-")
            ), f"{name} calls dnf on a base that is not Amazon Linux 2023: {froms}"


def test_build_sh_smokes_every_image_with_the_dispatcher_hardening() -> None:
    build = (IMAGES / "build.sh").read_text()
    body = _uncommented(build)
    assert re.search(r"(?m)^smoke\(\)\s*\{", body), "a smoke() function"
    for flag in HARDENING:
        assert flag in body, flag
    assert "--help" in body
    assert "java -version" in body or "--entrypoint java" in body
    assert "mvn -v" in body or "--entrypoint mvn" in body
    assert '"21.' in body or "'21." in body or "21\\." in body, "java major pinned to 21"
    assert "3.9.9" in body, "maven version pinned"
    variables = {
        containers.BASE_IMAGE: "base_image",
        DEFAULT_ROLE_IMAGES["business"]: "business_image",
        DEFAULT_ROLE_IMAGES["architect_design"]: "architect_image",
        DEFAULT_ROLE_IMAGES["developer"]: "developer_image",
    }
    for tag, var in variables.items():
        assert tag in body, tag
        built = re.search(rf'(?m)^build(?:_child)?\s+"\${var}"', body)
        smoked = re.search(rf'(?m)^smoke\s+"\${var}"', body)
        assert built and smoked, f"{var} is built and smoked"
        assert built.start() < smoked.start(), f"{var} is smoked after it is built"
    assert re.search(r"smoke.*failed", body) or "smoke:" in body, "a failure names the image"
    assert "exit 1" in body or "return 1" in body


def test_the_cli_inspect_runner_is_looked_up_at_call_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`images_preflight` looks its runner up as this module's `_inspect` when the preflight runs, not at
    definition time, so a test that patches `cli._inspect` never runs the real `docker image inspect`.
    This test needs no docker to prove it."""
    on = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_CONTAINED_ROLES": "1",
            "AA_IMPLEMENT_CODE": "1",
        }
    )
    asked: list[list[str]] = []

    def absent(argv: list[str]) -> int:
        asked.append(argv)
        return 1

    monkeypatch.setattr(cli, "_inspect", absent)
    with pytest.raises(ImagesMissing) as info:
        cli.images_preflight(on, runtime="docker")
    assert (
        [argv[-1] for argv in asked]
        == list(info.value.missing)
        == [
            DEFAULT_ROLE_IMAGES["business"],
            DEFAULT_ROLE_IMAGES["architect_design"],
            DEFAULT_ROLE_IMAGES["developer"],
        ]
    ), "the patched runner was asked once per image, so no real docker was consulted"
    assert all(argv[:3] == ["docker", "image", "inspect"] for argv in asked)
    # An injected runner still wins over the module's.
    assert cli.images_preflight(on, runtime="docker", runner=lambda argv: 0) == list(
        info.value.missing
    )


def test_exit_criteria_contained_roles_images_that_start() -> None:
    # (1) The developer image carries the toolchain and MAVEN_CONFIG; there is no executer image.
    test_the_developer_image_carries_the_build_toolchain_and_the_maven_config()
    # (2) The interpreter prefix is outside /root and the check runs as uid 1000.
    test_the_interpreter_prefix_is_world_readable_and_checked_as_uid_1000()
    # (3) dnf only on AL2023 bases.
    test_dnf_appears_only_on_amazon_linux_2023_bases()
    # (4) build.sh smokes all four with the dispatcher's flags.
    test_build_sh_smokes_every_image_with_the_dispatcher_hardening()
    # (5) The CLI's inspect runner is a call-time seam (the test above needs fixtures, so it
    #     is its own test and is not re-run here; this line pins the shape it relies on).
    assert cli.images_preflight.__kwdefaults__["runner"] is None, "looked up at call time"
    # (6) The documents name the pieces.
    docs = {
        "docs/gotchas.md": ("UV_PYTHON_INSTALL_DIR",),
        "docs/architecture.md": (f"FROM {DEVELOPER_IMAGE}",),
        "README.md": ("smoke",),
    }
    for path, needles in docs.items():
        text = (ROOT / path).read_text()
        for needle in needles:
            assert needle in text, f"{path} lacks {needle!r}"
