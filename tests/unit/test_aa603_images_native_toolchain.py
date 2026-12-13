"""The gate's image carries the arm image's native build toolchain, and every build proves it.

A gate baseline that cannot make an install the arm can hides the arm's tests in that repository.
Where a Node install runs: the arm image (`autonomous_agent/harness/arm_image/Dockerfile`), and the developer
image (`autonomous_agent/images/base.Dockerfile` + `developer.Dockerfile`) - the role sessions, and
through `FROM aa-developer` the AgentCore orchestrator, which runs the Node gate in-process. Locally
the gate runs in the pulled `node_gate.NODE_IMAGE`, which no Dockerfile here builds. The recipe is
pinned as **text** - no daemon, no build, no network: both package lists name every entry of
`node_gate.NATIVE_BUILD_PACKAGES`, no AgentCore layer removes one, and the three build scripts run
`autonomous_agent/harness/native_module_smoke.sh`, which compiles and loads a minimal native module
inside the image.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from autonomous_agent.harness.node_gate import NATIVE_BUILD_PACKAGES
from tests.harness.test_arm_image import _dnf_install_packages, _instructions
from tests.unit.test_agentcore_images import REMOVE_PACKAGES_DEFAULT

ROOT = Path(__file__).resolve().parents[2]
ARM_DOCKERFILE = ROOT / "autonomous_agent" / "harness" / "arm_image" / "Dockerfile"
BASE_DOCKERFILE = ROOT / "autonomous_agent" / "images" / "base.Dockerfile"
DEVELOPER_DOCKERFILE = ROOT / "autonomous_agent" / "images" / "developer.Dockerfile"
AGENTCORE_IMAGES_DIR = ROOT / "extensions" / "agentcore" / "images"
SMOKE = ROOT / "autonomous_agent" / "harness" / "native_module_smoke.sh"
BUILD_SCRIPTS = (
    ROOT / "autonomous_agent" / "harness" / "arm_image" / "build.sh",
    ROOT / "autonomous_agent" / "images" / "build.sh",
    AGENTCORE_IMAGES_DIR / "build.sh",
)


def _packages(*dockerfiles: Path) -> list[str]:
    """Every package the Dockerfiles' `dnf install` RUNs name, in layering order."""
    packages: list[str] = []
    for dockerfile in dockerfiles:
        instructions = _instructions(dockerfile.read_text(encoding="utf-8"))
        packages += _dnf_install_packages([args for name, args in instructions if name == "RUN"])
    return packages


def test_the_native_build_toolchain_is_one_named_list() -> None:
    assert NATIVE_BUILD_PACKAGES == ("python3", "make", "gcc-c++", "which")


def test_the_arm_image_and_the_gate_image_install_the_same_native_toolchain() -> None:
    arm = _packages(ARM_DOCKERFILE)
    gate = _packages(BASE_DOCKERFILE, DEVELOPER_DOCKERFILE)
    for package in NATIVE_BUILD_PACKAGES:
        assert arm.count(package) == 1, f"arm image: `{package}` named {arm.count(package)}x"
        assert (
            gate.count(package) == 1
        ), f"base + developer image: `{package}` named {gate.count(package)}x"


def test_the_orchestrator_is_a_layer_on_the_developer_image() -> None:
    """The in-process gate's image inherits the developer image's toolchain rather than naming one."""
    text = (AGENTCORE_IMAGES_DIR / "orchestrator.Dockerfile").read_text(encoding="utf-8")
    froms = [args for name, args in _instructions(text) if name == "FROM"]
    assert froms[0].split()[0] == "${AA_REGISTRY}/aa-developer:2026-09", froms


def test_no_agentcore_layer_removes_a_native_build_package() -> None:
    assert REMOVE_PACKAGES_DEFAULT, "the pinned mapping is non-empty"
    for runtime, default in REMOVE_PACKAGES_DEFAULT.items():
        assert not set(NATIVE_BUILD_PACKAGES) & set(default.split()), (runtime, default)
    for dockerfile in sorted(AGENTCORE_IMAGES_DIR.glob("*.Dockerfile")):
        text = dockerfile.read_text(encoding="utf-8")
        for match in re.finditer(r'(?m)^ARG REMOVE_PACKAGES=(?:"([^"]*)"|(\S*))', text):
            removed = (match.group(1) or match.group(2) or "").split()
            assert not set(NATIVE_BUILD_PACKAGES) & set(removed), (dockerfile.name, removed)


def test_the_smoke_builds_and_loads_a_minimal_native_module() -> None:
    assert SMOKE.is_file() and os.access(SMOKE, os.X_OK), SMOKE
    text = SMOKE.read_text(encoding="utf-8")
    assert text.startswith("#!/bin/sh\n")
    assert "binding.gyp" in text and "node_api.h" in text, "a module of its own, N-API"
    assert re.search(r'node "\$node_gyp" rebuild --nodedir="\$prefix"', text), "built offline"
    assert 'require("./build/Release/aa_smoke.node")' in text, "and loaded"
    assert "native-module-smoke: ok" in text and "native-module-smoke: FAILED" in text
    for tool in ("python3", "make", "g++", "which"):
        assert re.search(rf"for tool in [^;]*\b{re.escape(tool)}(?=[ ;])", text), tool
    assert "/opt/node24/bin" in text, "the Node toolchain's Node when the image has it"
    code = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    assert not re.search(r"\b(curl|wget|npm (ci|install))\b", code), "nothing is downloaded"
    checked = subprocess.run(["sh", "-n", str(SMOKE)], capture_output=True, text=True, check=False)
    assert checked.returncode == 0, checked.stderr


def test_every_build_script_runs_the_smoke_after_its_build() -> None:
    for script in BUILD_SCRIPTS:
        text = script.read_text(encoding="utf-8")
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        runs = re.findall(r"docker run [^\n]*sh -s < \"\$\w+/[\w/]*native_module_smoke\.sh\"", code)
        assert len(runs) == 1, (script.relative_to(ROOT), runs)
        assert "-i " in runs[0], "the script arrives on stdin"
        assert "1000:1000" in runs[0] or "${hardening[@]}" in runs[0], "as the session's uid"
        assert code.index("docker build") < code.index("native_module_smoke.sh"), script.name
        assert "a minimal native module does not build" in code, "the failure names the check"
    agentcore = BUILD_SCRIPTS[2].read_text(encoding="utf-8")
    assert re.search(
        r"developer \| arm \| orchestrator\) smoke_native \"\$tag\"", agentcore
    ), "the in-process gate's image and both layers a Node install runs in"
