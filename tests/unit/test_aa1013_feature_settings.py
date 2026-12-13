"""Eight settings of the document and flow behaviours.

Each is a key of the project file with a short comment above it, a `DEFAULT_*` alias reading the
file, an `AA_*` environment name, a `Settings` field and a rung in `Settings.from_env`
(environment variable, operator file, project file); each has a row in the operator guide's settings
table and an entry in the long-form example file.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import config, project_config
from autonomous_agent.config import Settings

ROOT = Path(__file__).resolve().parents[2]

#: (key, default, DEFAULT_* alias, *_ENV constant, variable, a value an operator sets, its text)
ROWS: tuple[tuple[str, Any, str, str, str, Any, str], ...] = (
    (
        "research_business_digests",
        True,
        "DEFAULT_RESEARCH_BUSINESS_DIGESTS",
        "RESEARCH_BUSINESS_DIGESTS_ENV",
        "AA_RESEARCH_BUSINESS_DIGESTS",
        False,
        "false",
    ),
    (
        "research_jobs_per_repository",
        2,
        "DEFAULT_RESEARCH_JOBS_PER_REPOSITORY",
        "RESEARCH_JOBS_PER_REPOSITORY_ENV",
        "AA_RESEARCH_JOBS_PER_REPOSITORY",
        0,
        "0",
    ),
    (
        "design_source_read",
        False,
        "DEFAULT_DESIGN_SOURCE_READ",
        "DESIGN_SOURCE_READ_ENV",
        "AA_DESIGN_SOURCE_READ",
        True,
        "true",
    ),
    (
        "merge_module_chain_max",
        3,
        "DEFAULT_MERGE_MODULE_CHAIN_MAX",
        "MERGE_MODULE_CHAIN_MAX_ENV",
        "AA_MERGE_MODULE_CHAIN_MAX",
        0,
        "0",
    ),
    (
        "criteria_per_clause_max",
        3.0,
        "DEFAULT_CRITERIA_PER_CLAUSE_MAX",
        "CRITERIA_PER_CLAUSE_MAX_ENV",
        "AA_CRITERIA_PER_CLAUSE_MAX",
        3.5,
        "3.5",
    ),
    (
        "description_budget_reask",
        True,
        "DEFAULT_DESCRIPTION_BUDGET_REASK",
        "DESCRIPTION_BUDGET_REASK_ENV",
        "AA_DESCRIPTION_BUDGET_REASK",
        False,
        "false",
    ),
    (
        "tool_failure_limit",
        2,
        "DEFAULT_TOOL_FAILURE_LIMIT",
        "TOOL_FAILURE_LIMIT_ENV",
        "AA_TOOL_FAILURE_LIMIT",
        5,
        "5",
    ),
    (
        "build_recipe",
        True,
        "DEFAULT_BUILD_RECIPE",
        "BUILD_RECIPE_ENV",
        "AA_BUILD_RECIPE",
        False,
        "false",
    ),
)

KEYS = tuple(row[0] for row in ROWS)


def _base(tmp_path: Path, **env: str) -> dict[str, str]:
    return {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml"), **env}


def _toml(tmp_path: Path, body: str, **env: str) -> dict[str, str]:
    cfg = tmp_path / "operator.toml"
    cfg.write_text(body + "\n", encoding="utf-8")
    return {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(cfg), **env}


def _same(left: Any, right: Any) -> bool:
    """Equal in value and in type: `1` is not `True`, `2` is not `2.0`."""
    return type(left) is type(right) and left == right


def test_the_project_file_holds_the_eight_keys_with_a_short_comment_above_each() -> None:
    document = project_config.load_defaults()
    lines = project_config.DEFAULTS_PATH.read_text(encoding="utf-8").splitlines()
    for key, default, *_ in ROWS:
        assert _same(document[key], default), key
        at = next(i for i, line in enumerate(lines) if line.startswith(f"{key} = "))
        comment = lines[at - 1]
        assert comment.startswith("# "), key
        assert 1 <= len(comment[2:].split()) <= 10, key
    assert (
        project_config.check_document(project_config.DEFAULTS_PATH.read_text(encoding="utf-8"))
        == []
    )
    # A global key only: neither environment moves one of them.
    for scope in ("local", "agentcore"):
        assert not set(KEYS) & set(document[scope]), scope


def test_each_default_is_an_alias_reading_the_project_file() -> None:
    source = Path(config.__file__).read_text(encoding="utf-8")
    assigned = {
        node.targets[0].id: node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    for key, default, alias, *_ in ROWS:
        value = assigned[alias]
        assert isinstance(value, ast.Call) and getattr(value.func, "id", "") == "_default", alias
        assert [arg.value for arg in value.args] == [key], alias  # type: ignore[attr-defined]
        assert _same(getattr(config, alias), default), alias


def test_each_setting_has_an_environment_name() -> None:
    for _key, _default, _alias, env_constant, variable, *_ in ROWS:
        assert getattr(config, env_constant) == variable


def test_each_setting_is_a_settings_field_with_the_project_default(tmp_path: Path) -> None:
    fields = Settings.__dataclass_fields__
    for key, default, alias, *_ in ROWS:
        assert fields[key].default is getattr(config, alias), key
    for settings in (Settings.from_env(_base(tmp_path)), Settings(lorekeeper_python=Path("/x"))):
        for key, default, *_ in ROWS:
            assert _same(getattr(settings, key), default), key


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row[0])
def test_from_env_reads_the_variable_then_the_operator_file(
    row: tuple[str, Any, str, str, str, Any, str], tmp_path: Path
) -> None:
    key, default, _alias, _env_constant, variable, other, text = row
    from_file = Settings.from_env(_toml(tmp_path, f"{key} = {text}"))
    assert _same(getattr(from_file, key), other)
    from_env = Settings.from_env(_base(tmp_path, **{variable: text}))
    assert _same(getattr(from_env, key), other)
    back = "true" if default is True else "false" if default is False else str(default)
    both = Settings.from_env(_toml(tmp_path, f"{key} = {text}", **{variable: back}))
    assert _same(getattr(both, key), default), "the variable wins over the file"
    blank = Settings.from_env(_toml(tmp_path, f"{key} = {text}", **{variable: " "}))
    assert _same(getattr(blank, key), other), "a blank variable is unset"


def test_from_env_reads_the_operators_scope_table(tmp_path: Path) -> None:
    body = "tool_failure_limit = 4\n[agentcore]\ntool_failure_limit = 7\nbuild_recipe = false"
    local = Settings.from_env(_toml(tmp_path, body))
    assert (local.tool_failure_limit, local.build_recipe) == (4, True)
    hosted = Settings.from_env(_toml(tmp_path, body, AA_AGENT_BACKEND="agentcore"))
    assert (hosted.tool_failure_limit, hosted.build_recipe) == (7, False)


def test_from_env_reads_the_project_files_scope_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    document = project_config.load_defaults()
    document["agentcore"] = {**document["agentcore"], "merge_module_chain_max": 5}
    monkeypatch.setattr(project_config, "_defaults_cache", document)
    monkeypatch.setattr(project_config, "_resolved_cache", {})
    assert Settings.from_env(_base(tmp_path)).merge_module_chain_max == 3
    hosted = Settings.from_env(_base(tmp_path, AA_AGENT_BACKEND="agentcore"))
    assert hosted.merge_module_chain_max == 5


def test_a_malformed_value_is_refused_naming_its_source(tmp_path: Path) -> None:
    for key, default, _alias, _env_constant, variable, *_ in ROWS:
        if isinstance(default, bool):
            bad_env, bad_file = ("flase", "2"), ("3", '"maybe"')
        elif isinstance(default, int):
            bad_env, bad_file = ("-1", "many", "1.5"), ("-1", "true", "1.5")
        else:
            bad_env, bad_file = ("-0.5", "many", "nan", "inf"), ("-0.5", "true", '"many"')
        for bad in bad_env:
            with pytest.raises(ValueError, match=variable):
                Settings.from_env(_base(tmp_path, **{variable: bad}))
        for bad in bad_file:
            with pytest.raises(ValueError, match=f"{key} in the config file"):
                Settings.from_env(_toml(tmp_path, f"{key} = {bad}"))


def test_zero_turns_a_count_or_the_ratio_off_and_a_whole_number_is_a_ratio(tmp_path: Path) -> None:
    body = (
        "research_jobs_per_repository = 0\nmerge_module_chain_max = 0\n"
        "tool_failure_limit = 0\ncriteria_per_clause_max = 0"
    )
    off = Settings.from_env(_toml(tmp_path, body))
    assert (off.research_jobs_per_repository, off.merge_module_chain_max) == (0, 0)
    assert off.tool_failure_limit == 0
    assert _same(off.criteria_per_clause_max, 0.0)
    whole = Settings.from_env(_toml(tmp_path, "criteria_per_clause_max = 4"))
    assert _same(whole.criteria_per_clause_max, 4.0)


def _guide_rows() -> dict[str, list[str]]:
    rows: dict[str, list[str]] = {}
    for line in (ROOT / "docs" / "operator-guide.md").read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) == 4 and cells[1].startswith("`"):
            rows[cells[1].strip("`")] = cells
    return rows


def test_the_operator_guide_has_a_row_per_setting() -> None:
    rows = _guide_rows()
    assert "research_max_jobs" in rows, "the settings table is the one read"
    for key, default, _alias, _env_constant, variable, *_ in ROWS:
        _label, _key, guide_variable, guide_default = rows[key]
        assert guide_variable == f"`{variable}`", key
        shown = str(default).lower() if isinstance(default, bool) else str(default)
        assert guide_default.strip("`").split()[0] == shown, key


def test_the_example_file_describes_each_setting() -> None:
    lines = (ROOT / "autonomous_agent.example.toml").read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    for key, default, _alias, _env_constant, variable, *_ in ROWS:
        shown = str(default).lower() if isinstance(default, bool) else str(default)
        assert f"#   {key} = {shown}" in lines, key
        assert variable in text, key
    # Every example stays commented out: the file changes nothing when copied as it is.
    assert not [line for line in lines if line.split(" = ")[0] in KEYS]


def test_the_enumerating_tests_of_the_project_file_cover_the_settings() -> None:
    loader = importlib.import_module("tests.unit.test_project_config_loader")
    covered = {(row[0], row[1], row[2], row[3]) for row in loader.EQUAL}
    for key, _default, alias, *_ in ROWS:
        assert (key, None, "autonomous_agent.config", alias) in covered, key
    assert project_config.unread_keys() == []
