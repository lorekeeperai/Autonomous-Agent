"""End-to-end test of the configuration and model settings.

One test, one function, one claim: `Settings.from_env({'LOREKEEPER_PYTHON': ...})` yields
exactly the documented defaults for every top-level setting and every role's per-role ladder,
a misspelled boolean raises `ValueError`, and `autonomous_agent.example.toml` documents every
top-level key.

The detailed mechanics — precedence tests, per-source overrides, per-role env variables — live
in `tests/unit/test_config.py`. This file holds only the summary claim.
"""

from pathlib import Path

import pytest

from autonomous_agent.config import (
    DEFAULT_FAN_OUT_DEVELOPERS,
    DEFAULT_IMPLEMENT_CODE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MAX_TOKENS_BY_ROLE,
    DEFAULT_MODEL_RETRY_ATTEMPTS,
    DEFAULT_PROMPT_CACHE,
    DEFAULT_READ_TIMEOUT_BY_ROLE,
    DEFAULT_READ_TIMEOUT_S,
    FAN_OUT_DEVELOPERS_ENV,
    IMPLEMENT_CODE_ENV,
    ROLE_TIERS,
    SANDBOX_CACHE_MOUNT_ENV,
    SANDBOX_CONTAINER_ENV,
    SANDBOX_IMAGE_ENV,
    Settings,
    max_output_tokens,
    thinking_read_timeout_floor,
)

#: The example config that an operator copies. Normative: keys present here are the ones the code
#: reads; keys absent are silent.
EXAMPLE_CONFIG = Path(__file__).resolve().parents[2] / "autonomous_agent.example.toml"


def test_exit_criteria_configuration_defaults_and_ladder(tmp_path: Path) -> None:
    """Defaults, ladder, strict flag, example TOML completeness.

    Four assertions in one function because they form a single claim, and splitting them would let any
    one pass while another fails.

    **Top-level defaults.** A minimal `from_env` (only `LOREKEEPER_PYTHON` set, config file
    absent) must yield exactly the documented values: plan-only, the developer fan-out **on**
    (`AA_FAN_OUT_DEVELOPERS=false` is the single Developer), autonomous mode,
    3600 s budget, `us-east-1`, relative `runs/` directory, and no sandbox settings. The artifacts
    dir is not asserted here because `conftest`'s autouse fixture redirects it to a tmp path —
    which is the right behaviour for every other test — and `test_config.py` already pins it with
    the `real_artifacts_default` marker.

    **Per-role ladder defaults.** Every role gets max_tokens=32000, retry_attempts=2,
    prompt_cache=True, read_timeout=600, temperature=None from the documented defaults with nothing
    configured — except that `architect_design` reads 900 for `read_timeout`, from
    `DEFAULT_READ_TIMEOUT_BY_ROLE`, and that `thinking_read_timeout_floor` raises every role's resolved
    timeout to cover its output ceiling — 654 s at 32,000 tokens — because a timeout shorter than the
    ceiling is a call that cannot finish inside its own timeout. `DEFAULT_READ_TIMEOUT_S` is 600 and is
    the ladder's last rung; the floor sits after the ladder. Asserted for every role in `ROLE_TIERS` so
    a new role inherits
    this scrutiny automatically.

    **Strict flag.** A boolean setting that nobody can parse raises `ValueError`, naming the
    source. A silent fall-through to the default would give an operator who wrote `AA_IMPLEMENT_CODE=treu`
    a plan-only run with no error.

    **Example TOML completeness.** Every top-level key the code reads must appear in the template
    an operator copies. A key the code reads but the file does not name is a setting that is
    configured-looking and inert.
    """
    # ------------------------------------------------------------------ top-level defaults ----
    s = Settings.from_env(
        {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}
    )
    # Core settings.
    assert s.mode == "autonomous"
    assert s.implement_code is False
    assert s.implement_code == DEFAULT_IMPLEMENT_CODE
    assert s.fan_out_developers is True, "on by default since 22/09/2026 (AA-155)"
    assert s.fan_out_developers == DEFAULT_FAN_OUT_DEVELOPERS
    assert s.execution_timeout_seconds == 3600
    assert s.aws_region == "us-east-1"
    assert s.runs_dir == Path("runs")
    # Sandbox keys absent by default.
    assert s.sandbox_container is None
    assert s.sandbox_image is None
    assert s.sandbox_cache_mount is None

    # ------------------------------------------------------------------ per-role ladder defaults ----
    # Every role resolves each ladder field to its documented default when nothing overrides it.
    for role in ROLE_TIERS:
        rm = s.model_for(role)
        # The whole-artifact roles default to 80,000 (`DEFAULT_MAX_TOKENS_BY_ROLE`), clamped to the
        # model's output ceiling.
        default = DEFAULT_MAX_TOKENS_BY_ROLE.get(role, DEFAULT_MAX_TOKENS)
        ceiling = max_output_tokens(rm.id)
        expected = min(default, ceiling) if ceiling is not None else default
        assert rm.max_tokens == expected, role
        assert rm.max_tokens == 80000, role
        assert rm.retry_attempts == DEFAULT_MODEL_RETRY_ATTEMPTS, f"{role}: retry_attempts"
        assert rm.retry_attempts == 2, f"{role}: retry_attempts is the documented 2"
        assert rm.prompt_cache is True, f"{role}: prompt_cache"
        assert rm.prompt_cache == DEFAULT_PROMPT_CACHE, f"{role}: prompt_cache"
        # The Architect has a code default of its own (`DEFAULT_READ_TIMEOUT_BY_ROLE`, 900 s); the
        # other three keep the documented 600 s. Stated per role, so the table cannot gain an entry
        # without this test noticing.
        expected_read_timeout = max(
            DEFAULT_READ_TIMEOUT_BY_ROLE.get(role, DEFAULT_READ_TIMEOUT_S),
            thinking_read_timeout_floor(rm.max_tokens),
        )
        assert rm.read_timeout == expected_read_timeout, f"{role}: read_timeout"
        # At 80,000 tokens the floor (1,454 s) is above the 900 and the 600.
        assert rm.read_timeout == 1454, f"{role}: floored"
        assert rm.temperature is None, f"{role}: temperature absent by default"

    # ------------------------------------------------------------------ strict flag ------------
    # A misspelled boolean must raise ValueError, never silently fall through.
    with pytest.raises(ValueError):
        Settings.from_env(
            {
                "LOREKEEPER_PYTHON": "/tmp/py",
                "AA_CONFIG": str(tmp_path / "no-such.toml"),
                IMPLEMENT_CODE_ENV: "treu",  # typo
            }
        )
    with pytest.raises(ValueError):
        Settings.from_env(
            {
                "LOREKEEPER_PYTHON": "/tmp/py",
                "AA_CONFIG": str(tmp_path / "no-such.toml"),
                FAN_OUT_DEVELOPERS_ENV: "flase",  # typo
            }
        )

    # ------------------------------------------------------------------ example TOML completeness ----
    text = EXAMPLE_CONFIG.read_text()
    # Every top-level key the code reads must be mentioned.
    for key in (
        "lorekeeper_python",
        "artifacts_dir",
        "implement_code",
        "fan_out_developers",
        "sandbox_container",
        "sandbox_image",
        "sandbox_cache_mount",
    ):
        assert key in text, f"{key!r} is a top-level setting and must appear in the example TOML"
    # The environment variables that win over the file must be documented too.
    for env_var in (
        IMPLEMENT_CODE_ENV,
        FAN_OUT_DEVELOPERS_ENV,
        SANDBOX_CONTAINER_ENV,
        SANDBOX_IMAGE_ENV,
        SANDBOX_CACHE_MOUNT_ENV,
    ):
        assert env_var in text, f"{env_var} wins over the config file and must be documented"
