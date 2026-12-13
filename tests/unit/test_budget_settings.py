"""The settings of the design and fan-out time budget.

The five shape thresholds
(`AA_SHAPE_*` -> `[design.shape]` -> default), the two research caps and the two phase floors
(env -> top-level key -> default), the execution ceiling (`AA_EXECUTION_CEILING`, never below the
budget) and the AgentCore researcher width of 8. Nothing here *uses* them.
"""

from pathlib import Path

import pytest

from autonomous_agent.config import (
    AGENT_BACKEND_ENV,
    BACKEND_AGENTCORE,
    BACKEND_DOCKER,
    DEFAULT_AGENTCORE_RESEARCHER_CONCURRENCY,
    DEFAULT_INTEGRATION_FLOOR_S,
    DEFAULT_RESEARCH_MAX_DISPATCHES,
    DEFAULT_RESEARCH_MAX_JOBS,
    DEFAULT_SHAPE_MAX_DEPTH,
    DEFAULT_SHAPE_MAX_P0,
    DEFAULT_SHAPE_MAX_TASKS,
    DEFAULT_SHAPE_P0_MAX_FILES,
    DEFAULT_SHAPE_P0_MAX_TASKS,
    DEFAULT_STORY_FLOOR_S,
    EXECUTION_CEILING_ENV,
    INTEGRATION_FLOOR_ENV,
    MAX_CONCURRENT_RESEARCHERS_ENV,
    RESEARCH_MAX_DISPATCHES_ENV,
    RESEARCH_MAX_JOBS_ENV,
    SHAPE_MAX_DEPTH_ENV,
    SHAPE_MAX_P0_ENV,
    SHAPE_MAX_TASKS_ENV,
    SHAPE_P0_MAX_FILES_ENV,
    SHAPE_P0_MAX_TASKS_ENV,
    STORY_FLOOR_ENV,
    Settings,
    ShapeThresholds,
)

#: Settings field -> (env name, `[design.shape]` key, default).
SHAPE = {
    "shape_max_depth": (SHAPE_MAX_DEPTH_ENV, "max_depth", 3),
    "shape_max_p0": (SHAPE_MAX_P0_ENV, "max_p0", 1),
    "shape_p0_max_files": (SHAPE_P0_MAX_FILES_ENV, "p0_max_files", 5),
    "shape_p0_max_tasks": (SHAPE_P0_MAX_TASKS_ENV, "p0_max_tasks", 6),
    "shape_max_tasks": (SHAPE_MAX_TASKS_ENV, "max_tasks", 12),
}


def _base(tmp_path: Path, **env: str) -> dict[str, str]:
    """Both configuration sources pinned: this checkout carries an `autonomous_agent.toml`."""
    return {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml"), **env}


def _toml(tmp_path: Path, body: str, **env: str) -> dict[str, str]:
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'lorekeeper_python = "/x"\n{body}\n', encoding="utf-8")
    return {"AA_CONFIG": str(cfg), **env}


def test_shape_thresholds_ladder_env_file_default(tmp_path: Path) -> None:
    assert SHAPE_MAX_DEPTH_ENV == "AA_SHAPE_MAX_DEPTH"
    assert (SHAPE_MAX_P0_ENV, SHAPE_P0_MAX_FILES_ENV) == (
        "AA_SHAPE_MAX_P0",
        "AA_SHAPE_P0_MAX_FILES",
    )
    assert (SHAPE_P0_MAX_TASKS_ENV, SHAPE_MAX_TASKS_ENV) == (
        "AA_SHAPE_P0_MAX_TASKS",
        "AA_SHAPE_MAX_TASKS",
    )
    assert (
        DEFAULT_SHAPE_MAX_DEPTH,
        DEFAULT_SHAPE_MAX_P0,
        DEFAULT_SHAPE_P0_MAX_FILES,
        DEFAULT_SHAPE_P0_MAX_TASKS,
        DEFAULT_SHAPE_MAX_TASKS,
    ) == (3, 1, 5, 6, 12)
    default = Settings.from_env(_base(tmp_path))
    plain = Settings(lorekeeper_python=Path("/x"))
    for name, (_env, _key, value) in SHAPE.items():
        assert getattr(default, name) == value
        assert getattr(plain, name) == value
    assert default.shape_thresholds == ShapeThresholds(
        max_depth=3, max_p0=1, p0_max_files=5, p0_max_tasks=6, max_tasks=12
    )

    body = "[design.shape]\n" + "\n".join(
        f"{key} = {value + 10}" for _env, key, value in SHAPE.values()
    )
    from_file = Settings.from_env(_toml(tmp_path, body))
    for name, (_env, _key, value) in SHAPE.items():
        assert getattr(from_file, name) == value + 10
    env = {env_name: str(value + 20) for env_name, _key, value in SHAPE.values()}
    both = Settings.from_env(_toml(tmp_path, body, **env))
    for name, (_env, _key, value) in SHAPE.items():
        assert getattr(both, name) == value + 20, "env wins over the file"
    thresholds = both.shape_thresholds
    assert thresholds.max_depth == 23 and thresholds.max_tasks == 32
    with pytest.raises(AttributeError):
        thresholds.max_depth = 1  # type: ignore[misc]


def test_bad_values_are_refused_naming_the_source(tmp_path: Path) -> None:
    for env_name, key, _value in SHAPE.values():
        for bad in ("0", "-1", "three", "2.5"):
            with pytest.raises(ValueError, match=env_name):
                Settings.from_env(_base(tmp_path, **{env_name: bad}))
        for bad_toml in ("0", "true", '"x"'):
            with pytest.raises(ValueError, match=rf"design\.shape\.{key}"):
                Settings.from_env(_toml(tmp_path, f"[design.shape]\n{key} = {bad_toml}"))
    with pytest.raises(ValueError, match="design"):
        Settings.from_env(_toml(tmp_path, "design = 3"))
    with pytest.raises(ValueError, match=r"design\.shape"):
        Settings.from_env(_toml(tmp_path, "[design]\nshape = 3"))
    for env_name, key in (
        (RESEARCH_MAX_JOBS_ENV, "research_max_jobs"),
        (RESEARCH_MAX_DISPATCHES_ENV, "research_max_dispatches"),
    ):
        with pytest.raises(ValueError, match=env_name):
            Settings.from_env(_base(tmp_path, **{env_name: "0"}))
        with pytest.raises(ValueError, match=key):
            Settings.from_env(_toml(tmp_path, f"{key} = 0"))
    for env_name, key in (
        (STORY_FLOOR_ENV, "story_floor_s"),
        (INTEGRATION_FLOOR_ENV, "integration_floor_s"),
    ):
        with pytest.raises(ValueError, match=env_name):
            Settings.from_env(_base(tmp_path, **{env_name: "-1"}))
        with pytest.raises(ValueError, match=key):
            Settings.from_env(_toml(tmp_path, f"{key} = true"))
    for bad in ("0", "soon"):
        with pytest.raises(ValueError, match=EXECUTION_CEILING_ENV):
            Settings.from_env(_base(tmp_path, **{EXECUTION_CEILING_ENV: bad}))


def test_research_caps_and_floors_defaults(tmp_path: Path) -> None:
    assert (RESEARCH_MAX_JOBS_ENV, RESEARCH_MAX_DISPATCHES_ENV) == (
        "AA_RESEARCH_MAX_JOBS",
        "AA_RESEARCH_MAX_DISPATCHES",
    )
    assert (STORY_FLOOR_ENV, INTEGRATION_FLOOR_ENV) == (
        "AA_STORY_FLOOR_S",
        "AA_INTEGRATION_FLOOR_S",
    )
    assert (DEFAULT_RESEARCH_MAX_JOBS, DEFAULT_RESEARCH_MAX_DISPATCHES) == (8, 1)
    assert (DEFAULT_STORY_FLOOR_S, DEFAULT_INTEGRATION_FLOOR_S) == (1200, 900)
    for settings in (Settings.from_env(_base(tmp_path)), Settings(lorekeeper_python=Path("/x"))):
        assert settings.research_max_jobs == 8
        assert settings.research_max_dispatches == 1
        assert settings.story_floor_s == 1200
        assert settings.integration_floor_s == 900

    body = "research_max_jobs = 4\nresearch_max_dispatches = 2\nstory_floor_s = 0\n"
    body += "integration_floor_s = 60"
    from_file = Settings.from_env(_toml(tmp_path, body))
    assert (from_file.research_max_jobs, from_file.research_max_dispatches) == (4, 2)
    assert (from_file.story_floor_s, from_file.integration_floor_s) == (0, 60), "0 is a legal floor"
    env = {
        RESEARCH_MAX_JOBS_ENV: "16",
        RESEARCH_MAX_DISPATCHES_ENV: "3",
        STORY_FLOOR_ENV: "600",
        INTEGRATION_FLOOR_ENV: "0",
    }
    both = Settings.from_env(_toml(tmp_path, body, **env))
    assert (both.research_max_jobs, both.research_max_dispatches) == (16, 3), "env wins"
    assert (both.story_floor_s, both.integration_floor_s) == (600, 0), "env wins"


def test_execution_ceiling_defaults_to_the_budget_and_is_never_below_it(tmp_path: Path) -> None:
    assert EXECUTION_CEILING_ENV == "AA_EXECUTION_CEILING"
    assert Settings(lorekeeper_python=Path("/x")).execution_ceiling_seconds is None
    unset = Settings.from_env(_base(tmp_path, AA_EXECUTION_TIMEOUT="5000"))
    assert unset.execution_ceiling_seconds is None, "None = equals execution_timeout_seconds"
    above = Settings.from_env(
        _base(tmp_path, AA_EXECUTION_TIMEOUT="5000", **{EXECUTION_CEILING_ENV: "9000"})
    )
    assert above.execution_ceiling_seconds == 9000
    below = Settings.from_env(
        _base(tmp_path, AA_EXECUTION_TIMEOUT="5000", **{EXECUTION_CEILING_ENV: "100"})
    )
    assert below.execution_ceiling_seconds == 5000, "raised to the budget"


def test_researcher_concurrency_is_8_under_agentcore(tmp_path: Path) -> None:
    assert DEFAULT_AGENTCORE_RESEARCHER_CONCURRENCY == 8
    agentcore = Settings.from_env(_base(tmp_path, **{AGENT_BACKEND_ENV: BACKEND_AGENTCORE}))
    assert agentcore.researcher_concurrency == 8
    assert agentcore.developer_concurrency is None, "the Developer width is unchanged"
    capped = Settings.from_env(
        _base(
            tmp_path,
            **{AGENT_BACKEND_ENV: BACKEND_AGENTCORE, MAX_CONCURRENT_RESEARCHERS_ENV: "3"},
        )
    )
    # A scoped setting - 8 is the project file's default there, a named cap applies.
    assert capped.researcher_concurrency == 3
    docker = Settings.from_env(
        _base(tmp_path, **{AGENT_BACKEND_ENV: BACKEND_DOCKER, MAX_CONCURRENT_RESEARCHERS_ENV: "3"})
    )
    assert docker.researcher_concurrency == 3
    assert Settings.from_env(_base(tmp_path)).researcher_concurrency == 10
