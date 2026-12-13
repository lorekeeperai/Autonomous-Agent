"""The arm image carries `ps` (`procps-ng`).

`procps-ng` (`ps`, `pgrep`, `free`) is in `autonomous_agent/images/base.Dockerfile`, so the
developer and AgentCore orchestrator images have it; `autonomous_agent/harness/arm_image/Dockerfile`
installs it beside `which`, and `extensions/agentcore/images/arm.Dockerfile` is
`FROM aa-arm` and inherits it. The recipe
is pinned as **text** - no daemon, no build, no network - the same way `test_images_carry_which.py`
pins `which`.
"""

from __future__ import annotations

import re

from tests.unit.test_agentcore_images import REMOVE_PACKAGES_DEFAULT
from tests.unit.test_images_carry_which import (
    AGENTCORE_IMAGES_DIR,
    ARM_DOCKERFILE,
    BASE_DOCKERFILE,
    ROOT,
    _install_packages,
)

PACKAGE = "procps-ng"
ARM_BUILD_SH = ROOT / "autonomous_agent" / "harness" / "arm_image" / "build.sh"
AGENTCORE_ARM_DOCKERFILE = AGENTCORE_IMAGES_DIR / "arm.Dockerfile"


def test_arm_image_installs_procps() -> None:
    """The arm image's one `dnf -y install` names `procps-ng` exactly once, beside `which`."""
    packages = _install_packages(ARM_DOCKERFILE)
    assert packages.count(PACKAGE) == 1, (
        f"{ARM_DOCKERFILE.relative_to(ROOT)}: `{PACKAGE}` named {packages.count(PACKAGE)}x "
        f"in {packages}"
    )
    assert "which" in packages, packages


def test_exit_criteria_images_carry_ps() -> None:
    """Every image a child or an arm runs in has `ps`: the base (role images) and the arm image
    install `procps-ng` once each; the AgentCore arm layer is `FROM aa-arm` and no AgentCore
    layer's `REMOVE_PACKAGES` default removes it; `build.sh` smokes `ps` in the built arm image."""
    for dockerfile in (BASE_DOCKERFILE, ARM_DOCKERFILE):
        packages = _install_packages(dockerfile)
        assert packages.count(PACKAGE) == 1, (dockerfile.relative_to(ROOT), packages)

    assert re.search(
        r"(?m)^FROM \$\{AA_REGISTRY\}/aa-arm:2026-09\b",
        AGENTCORE_ARM_DOCKERFILE.read_text(encoding="utf-8"),
    ), "the AgentCore arm layer inherits the arm image's packages"

    for runtime, default in REMOVE_PACKAGES_DEFAULT.items():
        assert PACKAGE not in default.split(), (runtime, default)
    for dockerfile in sorted(AGENTCORE_IMAGES_DIR.glob("*.Dockerfile")):
        text = dockerfile.read_text(encoding="utf-8")
        for match in re.finditer(r'(?m)^ARG REMOVE_PACKAGES=(?:"([^"]*)"|(\S*))', text):
            removed = (match.group(1) or match.group(2) or "").split()
            assert PACKAGE not in removed and "procps" not in removed, (dockerfile.name, removed)

    build_sh = ARM_BUILD_SH.read_text(encoding="utf-8")
    assert re.search(
        r"(?m)^smoke '[^']*\bps --version\b[^']*'$", build_sh
    ), "build.sh smokes `ps --version` as uid 1000"
