"""`Settings.contained_roles`, `Settings.role_image` and `Settings.agent_timeout_s`.

The switch defaults **on** and parses from both sources through `_flag`, like every other switch here,
so a misspelling raises instead of silently running the roles in process; the images default to the
`aa-<role>:2026-09` tags `autonomous_agent/images/build.sh` builds; the per-launch timeout is unset by
default (the remaining graph budget bounds a launch then).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.config import (
    AGENT_TIMEOUT_ENV,
    CONTAINED_ROLES_ENV,
    DEFAULT_CONTAINED_ROLES,
    DEFAULT_ROLE_IMAGES,
    ROLE_IMAGE_ENV_PREFIX,
    Settings,
)

BASE = {"LOREKEEPER_PYTHON": "/tmp/py"}


def test_contained_roles_defaults_on_and_parses_both_sources(tmp_path: Path) -> None:
    assert DEFAULT_CONTAINED_ROLES is True
    assert CONTAINED_ROLES_ENV == "AA_CONTAINED_ROLES"
    assert Settings(lorekeeper_python=Path("/tmp/py")).contained_roles is True
    assert Settings.from_env(BASE).contained_roles is True
    assert Settings.from_env({**BASE, CONTAINED_ROLES_ENV: "false"}).contained_roles is False
    config = tmp_path / "autonomous_agent.toml"
    config.write_text("contained_roles = false\n")
    assert Settings.from_env({**BASE, "AA_CONFIG": str(config)}).contained_roles is False
    # The environment wins over the file, as for every two-source setting.
    assert (
        Settings.from_env(
            {**BASE, "AA_CONFIG": str(config), CONTAINED_ROLES_ENV: "true"}
        ).contained_roles
        is True
    )
    with pytest.raises(ValueError, match=CONTAINED_ROLES_ENV):
        Settings.from_env({**BASE, CONTAINED_ROLES_ENV: "flase"})


def test_role_images_default_and_override() -> None:
    assert DEFAULT_ROLE_IMAGES == {
        "business": "aa-business:2026-09",
        "architect_design": "aa-architect:2026-09",
        "developer": "aa-developer:2026-09",
    }
    s = Settings.from_env(BASE)
    for role, image in DEFAULT_ROLE_IMAGES.items():
        assert s.role_image(role) == image
    s = Settings.from_env({**BASE, ROLE_IMAGE_ENV_PREFIX + "DEVELOPER": "mine/dev:1"})
    assert s.role_image("developer") == "mine/dev:1"
    assert s.role_image("business") == "aa-business:2026-09", "the others keep their defaults"
    # A fan-out child and a researcher fold to their family's image.
    assert s.role_image("developer[S-3]") == "mine/dev:1"
    assert s.role_image("architect_design[research-2.1]") == "aa-architect:2026-09"
    with pytest.raises(KeyError, match="no image"):
        s.role_image("auditor")
    # An empty override counts as unset, the repository's convention.
    assert (
        Settings.from_env({**BASE, ROLE_IMAGE_ENV_PREFIX + "BUSINESS": ""}).role_image("business")
        == "aa-business:2026-09"
    )


def test_agent_timeout_parses_or_is_none() -> None:
    assert AGENT_TIMEOUT_ENV == "AA_AGENT_TIMEOUT_S"
    assert Settings.from_env(BASE).agent_timeout_s is None
    assert Settings.from_env({**BASE, AGENT_TIMEOUT_ENV: "1200"}).agent_timeout_s == 1200
    with pytest.raises(ValueError, match=AGENT_TIMEOUT_ENV):
        Settings.from_env({**BASE, AGENT_TIMEOUT_ENV: "0"})
    with pytest.raises(ValueError, match=AGENT_TIMEOUT_ENV):
        Settings.from_env({**BASE, AGENT_TIMEOUT_ENV: "soon"})


def test_container_settings_keep_observability_detail() -> None:
    """The detail is a property of the run: a container is built at the host's word."""
    from autonomous_agent.agent_protocol import container_settings

    host = Settings.from_env({**BASE, "AA_OBSERVABILITY_DETAIL": "off"})
    assert host.observability_detail == "off"
    assert container_settings(host).observability_detail == "off"
    assert container_settings(
        host, agent_dir=Path("/mnt/aa/runs/r/agents/x")
    ).observability_detail == ("off")
