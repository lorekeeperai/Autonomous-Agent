"""Fan-out width 10: both fan-out caps default to **ten** concurrent children.

Two constants hold it: `DEFAULT_MAX_CONCURRENT_DEVELOPERS` (the Developer dispatcher's cap,
`AA_MAX_CONCURRENT_DEVELOPERS`) and `DEFAULT_MAX_CONCURRENT_RESEARCHERS` (the research dispatch that is
the Solutions-Architect's and the Business Agent's fan-out, `AA_MAX_CONCURRENT_RESEARCHERS`), and with
them `nodes/dev_pool.WAVE_LIMIT`, pinned equal to the developers' default. The environment and the
config key override, a `bool` is refused, and the dispatcher schedules by readiness under the cap.

The cap is an upper bound, not a target: the P0 gate and the write-set holds can bind a fan-out first.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from autonomous_agent.config import (
    DEFAULT_MAX_CONCURRENT_DEVELOPERS,
    DEFAULT_MAX_CONCURRENT_RESEARCHERS,
    MAX_CONCURRENT_DEVELOPERS_ENV,
    MAX_CONCURRENT_RESEARCHERS_ENV,
    Settings,
)
from autonomous_agent.nodes.dev_pool import WAVE_LIMIT

ROOT = Path(__file__).resolve().parents[2]


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    """Both configuration sources pinned, so the checkout's own `autonomous_agent.toml` decides nothing."""
    return {
        "LOREKEEPER_PYTHON": "/x",
        "AA_CONFIG": str(tmp_path / "absent.toml"),
        "AA_RUNS_DIR": str(tmp_path / "runs"),
        "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        **extra,
    }


def test_the_fan_out_defaults_are_ten(tmp_path: Path) -> None:
    """Both constants, both `Settings` defaults and `WAVE_LIMIT` read 10."""
    assert DEFAULT_MAX_CONCURRENT_DEVELOPERS == 10
    assert DEFAULT_MAX_CONCURRENT_RESEARCHERS == 10
    assert WAVE_LIMIT == DEFAULT_MAX_CONCURRENT_DEVELOPERS == 10
    bare = Settings(lorekeeper_python=Path("/x"))
    assert (bare.max_concurrent_developers, bare.max_concurrent_researchers) == (10, 10)
    resolved = Settings.from_env(_env(tmp_path))
    assert (resolved.max_concurrent_developers, resolved.max_concurrent_researchers) == (10, 10)


def test_the_environment_still_overrides_both_caps(tmp_path: Path) -> None:
    """`=3` lowers each cap to 3; an empty value restores the default of 10."""
    three = Settings.from_env(
        _env(tmp_path, **{MAX_CONCURRENT_DEVELOPERS_ENV: "3", MAX_CONCURRENT_RESEARCHERS_ENV: "3"})
    )
    assert (three.max_concurrent_developers, three.max_concurrent_researchers) == (3, 3)
    blank = Settings.from_env(
        _env(tmp_path, **{MAX_CONCURRENT_DEVELOPERS_ENV: "", MAX_CONCURRENT_RESEARCHERS_ENV: ""})
    )
    assert (blank.max_concurrent_developers, blank.max_concurrent_researchers) == (10, 10)


@pytest.mark.parametrize("key", ["max_concurrent_developers", "max_concurrent_researchers"])
def test_a_bool_is_still_refused_for_both_caps(tmp_path: Path, key: str) -> None:
    """`true` in the config file would read as a cap of one; it is refused."""
    cfg = tmp_path / "caps.toml"
    cfg.write_text(f'lorekeeper_python = "/x"\n{key} = true\n', encoding="utf-8")
    with pytest.raises(ValueError, match=f"{key} in the config file"):
        Settings.from_env(_env(tmp_path, AA_CONFIG=str(cfg)))
    # 0 Developer children at once is the unbounded width; 0 researchers and a negative number of
    # either are refused.
    for raw in ("-1",) if "developers" in key else ("0", "-1"):
        env = (
            MAX_CONCURRENT_DEVELOPERS_ENV if "developers" in key else MAX_CONCURRENT_RESEARCHERS_ENV
        )
        with pytest.raises(ValueError, match=env):
            Settings.from_env(_env(tmp_path, **{env: raw}))


def test_the_examples_and_the_docs_say_ten() -> None:
    """The example TOML's commented defaults, README's settings table and docs/operator-guide.md carry the number."""
    example = (ROOT / "autonomous_agent.example.toml").read_text(encoding="utf-8")
    assert "#   max_concurrent_developers = 10" in example
    assert "#   max_concurrent_researchers = 10" in example
    assert "#   max_concurrent_developers = 5" not in example
    assert "#   max_concurrent_researchers = 5" not in example
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"^\| `AA_MAX_CONCURRENT_DEVELOPERS` \| `10` \|", readme, re.MULTILINE)
    assert re.search(r"^\| `AA_MAX_CONCURRENT_RESEARCHERS` \| `10` \|", readme, re.MULTILINE)
    claude = (ROOT / "docs/operator-guide.md").read_text(encoding="utf-8")
    assert "AA_MAX_CONCURRENT_DEVELOPERS=10" in claude


def test_exit_criteria_fan_out_width_10(tmp_path: Path) -> None:
    """The width of ten, in one test with numbered groups."""
    # (1) both constants, both Settings defaults, WAVE_LIMIT
    assert (
        WAVE_LIMIT == DEFAULT_MAX_CONCURRENT_DEVELOPERS == DEFAULT_MAX_CONCURRENT_RESEARCHERS == 10
    )
    defaults = Settings.from_env(_env(tmp_path))
    assert (defaults.max_concurrent_developers, defaults.max_concurrent_researchers) == (10, 10)
    # (2) the environment overrides to 3
    three = Settings.from_env(
        _env(tmp_path, **{MAX_CONCURRENT_DEVELOPERS_ENV: "3", MAX_CONCURRENT_RESEARCHERS_ENV: "3"})
    )
    assert (three.max_concurrent_developers, three.max_concurrent_researchers) == (3, 3)
    # (3) a bool in the config file is still refused for both
    for key in ("max_concurrent_developers", "max_concurrent_researchers"):
        cfg = tmp_path / f"{key}.toml"
        cfg.write_text(f'lorekeeper_python = "/x"\n{key} = true\n', encoding="utf-8")
        with pytest.raises(ValueError, match=f"{key} in the config file"):
            Settings.from_env(_env(tmp_path, AA_CONFIG=str(cfg)))
    # (4) the example TOML and README's table say 10
    example = (ROOT / "autonomous_agent.example.toml").read_text(encoding="utf-8")
    assert "#   max_concurrent_developers = 10" in example
    assert "#   max_concurrent_researchers = 10" in example
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"^\| `AA_MAX_CONCURRENT_DEVELOPERS` \| `10` \|", readme, re.MULTILINE)
    assert re.search(r"^\| `AA_MAX_CONCURRENT_RESEARCHERS` \| `10` \|", readme, re.MULTILINE)
    # (5) docs/operator-guide.md carries the number
    guide = (ROOT / "docs/operator-guide.md").read_text(encoding="utf-8")
    assert "AA_MAX_CONCURRENT_DEVELOPERS=10" in guide
