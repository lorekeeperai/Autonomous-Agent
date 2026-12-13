"""Every image carries `/usr/bin/which`.

The Node gate, running in-process in the
orchestrator image, can install no node-rdkafka repository without it: librdkafka's `mklove`
configure calls `which install`, and without `which` every `npm ci` dies (`which: command not
found` in the npm logs). The recipe is pinned as **text** - no
daemon, no build, no network: `autonomous_agent/images/base.Dockerfile` (every role image) and
`autonomous_agent/harness/arm_image/Dockerfile` (the arm image) name `which` exactly once in their one `dnf -y
install`, and no AgentCore layer image removes it - those are `FROM aa-*:2026-09` and only
`dnf -y remove $REMOVE_PACKAGES`, whose defaults `tests/unit/test_agentcore_images.py` pins.
"""

from __future__ import annotations

import re
from pathlib import Path

from tests.harness.test_arm_image import _dnf_install_packages, _instructions
from tests.unit.test_agentcore_images import REMOVE_PACKAGES_DEFAULT

ROOT = Path(__file__).resolve().parents[2]
BASE_DOCKERFILE = ROOT / "autonomous_agent" / "images" / "base.Dockerfile"
ARM_DOCKERFILE = ROOT / "autonomous_agent" / "harness" / "arm_image" / "Dockerfile"
AGENTCORE_IMAGES_DIR = ROOT / "extensions" / "agentcore" / "images"

PACKAGE = "which"


def _install_packages(dockerfile: Path) -> list[str]:
    """The package tokens of the Dockerfile's `dnf install` RUNs, comments dropped and
    continuations joined the way `test_arm_image.py` reads the arm recipe."""
    assert dockerfile.is_file(), dockerfile
    instructions = _instructions(dockerfile.read_text(encoding="utf-8"))
    runs = [args for name, args in instructions if name == "RUN"]
    assert sum("dnf" in run and "install" in run for run in runs) == 1, (
        dockerfile.name,
        "one dnf install layer",
    )
    return _dnf_install_packages(runs)


def test_base_and_arm_images_install_which_once() -> None:
    """Both package lists name `which` exactly once (the role images through the base, the arm
    image directly), so the in-process gate and every arm can build node-rdkafka."""
    for dockerfile in (BASE_DOCKERFILE, ARM_DOCKERFILE):
        packages = _install_packages(dockerfile)
        assert packages.count(PACKAGE) == 1, (
            f"{dockerfile.relative_to(ROOT)}: `{PACKAGE}` named {packages.count(PACKAGE)}x "
            f"in {packages}"
        )


def test_agentcore_layers_never_remove_which() -> None:
    """No `REMOVE_PACKAGES` default of the AgentCore layer images names `which`: the pinned mapping
    first, then the five Dockerfiles themselves (every `ARG REMOVE_PACKAGES=` line)."""
    assert REMOVE_PACKAGES_DEFAULT, "the pinned mapping is non-empty"
    for runtime, default in REMOVE_PACKAGES_DEFAULT.items():
        assert PACKAGE not in default.split(), (runtime, default)

    dockerfiles = sorted(AGENTCORE_IMAGES_DIR.glob("*.Dockerfile"))
    assert dockerfiles, AGENTCORE_IMAGES_DIR
    for dockerfile in dockerfiles:
        text = dockerfile.read_text(encoding="utf-8")
        for match in re.finditer(r'(?m)^ARG REMOVE_PACKAGES=(?:"([^"]*)"|(\S*))', text):
            removed = (match.group(1) or match.group(2) or "").split()
            assert PACKAGE not in removed, (dockerfile.name, removed)
        assert re.search(r"(?m)^FROM \$\{AA_REGISTRY\}/aa-\w+:2026-09\b", text), (
            dockerfile.name,
            "a layer on a role or arm image, so it inherits `which`",
        )
