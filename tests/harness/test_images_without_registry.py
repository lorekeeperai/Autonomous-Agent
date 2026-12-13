"""What the product's image builds stage and install.

Pinned as **text** - no daemon, no build, no network:

* the role context is the product package, the AgentCore context the product package and the
  extensions, the arm context stages nothing of this repository;
* the AgentCore build stages an extra distribution without its runs, pricing cache and suites,
  installs it into the orchestrator image only and smokes that no other image imports it;
* the orchestrator layer imports `autonomous_agent.harness.arm_run`; the arm layer installs no
  wheel.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROLE_IMAGES = ROOT / "autonomous_agent" / "images"
ARM_IMAGE = ROOT / "autonomous_agent" / "harness" / "arm_image"
AGENTCORE_IMAGES = ROOT / "extensions" / "agentcore" / "images"
BUILD_SCRIPTS = (
    ROLE_IMAGES / "build.sh",
    ARM_IMAGE / "build.sh",
    AGENTCORE_IMAGES / "build.sh",
)

INSTALL = "uv pip install --python /opt/aa/venv/bin/python --no-cache /opt/src/aa"


def _build_inputs() -> list[Path]:
    return [
        path
        for directory in (ROLE_IMAGES, ARM_IMAGE, AGENTCORE_IMAGES)
        for path in sorted(directory.iterdir())
        if path.is_file()
    ]


def _staged(script: Path) -> list[list[str]]:
    """The top-level names each `tar -C "$repo" … -cf - <names>` of a build script stages."""
    body = re.sub(r"\\\n\s*", " ", script.read_text(encoding="utf-8"))
    return [
        m.group(1).split() for m in re.finditer(r'tar -C "\$repo" [^|\n]*-cf - ([^|\n]+)', body)
    ]


def test_product_build_inputs_never_name_the_benchmark() -> None:
    """The role context is `autonomous_agent`, the AgentCore context `autonomous_agent` and
    `extensions`, the arm context stages nothing of this repository."""
    inputs = _build_inputs()
    assert len(inputs) >= 14, inputs
    role, arm, agentcore = (_staged(script) for script in BUILD_SCRIPTS)
    assert role == [["autonomous_agent"]], role
    assert arm == [], arm
    assert agentcore == [["autonomous_agent", "extensions"]], agentcore


def test_an_extra_distribution_is_in_the_orchestrator_image_only() -> None:
    """The product's side of the contract: the AgentCore build stages an extra distribution
    without its runs, pricing cache and suites, only the orchestrator Dockerfile installs what was
    staged, and the smoke imports it in the orchestrator image and refuses it in every other."""
    build = BUILD_SCRIPTS[2].read_text(encoding="utf-8")
    for needle in (
        '--exclude="$dist_name/runs"',
        '--exclude="$dist_name/.pricing-cache"',
        '--exclude="$dist_name/tests"',
        '| tar -xf - -C "$context/extras"',
        'smoke_extras "$tag" "$runtime"',
        "it belongs in the orchestrator image only",
    ):
        assert needle in build, needle
    for dockerfile in sorted(AGENTCORE_IMAGES.glob("*.Dockerfile")):
        text = dockerfile.read_text(encoding="utf-8")
        assert ("COPY extras/" in text) == (
            dockerfile.name == "orchestrator.Dockerfile"
        ), dockerfile
    orchestrator = (AGENTCORE_IMAGES / "orchestrator.Dockerfile").read_text(encoding="utf-8")
    assert orchestrator.index(INSTALL) < orchestrator.index("COPY extras/")
    assert "--no-deps" in orchestrator[orchestrator.index("COPY extras/") :]


def test_orchestrator_imports_the_harness_entry() -> None:
    """The orchestrator layer's import check names the harness entry; the arm layer installs no
    wheel of this repository."""
    text = (AGENTCORE_IMAGES / "orchestrator.Dockerfile").read_text(encoding="utf-8")
    assert (
        "import extensions.agentcore.orchestrator_server, autonomous_agent.harness.arm_run" in text
    )
    arm = (AGENTCORE_IMAGES / "arm.Dockerfile").read_text(encoding="utf-8")
    assert INSTALL not in arm
