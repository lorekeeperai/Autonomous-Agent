"""A recipe that names the start repository only is the estate's default: the many-repository
Maven gate builds a repository the recipe does not name with the start repository's recorded
properties, on every Maven call, and the row says where they came from. Maven is scripted."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from autonomous_agent.harness import build_recipe, maven_repo_gate
from tests.harness.test_aa1019_gate_uses_the_published_recipe import (
    ARGUMENTS,
    PROPERTIES,
    apply,
    argument_vectors,
    entry,
    estate,
    gated,
    publish,
)
from tests.unit.corpus_estate import Estate

__all__ = ["estate"]

START_ONLY = {".": entry(PROPERTIES)}


def recipe_of(tmp_path: Path, repositories: Mapping[str, object]) -> build_recipe.Recipe:
    return build_recipe.read(publish(tmp_path / "recipe", repositories))


def aa_run(tmp_path: Path, repositories: Mapping[str, object]) -> Path:
    return publish(tmp_path / "runs" / "arm-x" / "aa-runs" / "adhoc-1-x-1", repositories)


# --- the recipe -----------------------------------------------------------------------------


def test_a_repository_the_recipe_does_not_name_gets_the_start_repositorys_properties(
    tmp_path: Path,
) -> None:
    recipe = recipe_of(tmp_path, START_ONLY)
    assert build_recipe.properties_of(recipe, "orders", "billing-service") == PROPERTIES
    assert build_recipe.source_of(recipe, "orders", "billing-service") == "start repository"
    assert build_recipe.arguments(build_recipe.properties_of(recipe, "orders", "billing-service"))
    assert (
        build_recipe.arguments(build_recipe.properties_of(recipe, "orders", "billing-service"))
        == ARGUMENTS
    )


@pytest.mark.parametrize("key", ["orders", "scratch/orders"])
def test_a_repository_with_its_own_entry_keeps_its_own(tmp_path: Path, key: str) -> None:
    recipe = recipe_of(tmp_path, {**START_ONLY, key: entry({"skipITs": "true"})})
    assert build_recipe.properties_of(recipe, "orders", "billing-service") == {"skipITs": "true"}
    assert build_recipe.source_of(recipe, "orders", "billing-service") == "own entry"


def test_the_start_repositorys_entry_is_its_own(tmp_path: Path) -> None:
    recipe = recipe_of(tmp_path, START_ONLY)
    assert build_recipe.properties_of(recipe, "billing-service", "billing-service") == PROPERTIES
    assert build_recipe.source_of(recipe, "billing-service", "billing-service") == "own entry"


def test_a_recipe_without_a_start_entry_gives_an_unnamed_repository_nothing(
    tmp_path: Path,
) -> None:
    recipe = recipe_of(tmp_path, {"scratch/web": entry({"a": "1"})})
    assert build_recipe.properties_of(recipe, "orders", "billing-service") == {}
    assert build_recipe.source_of(recipe, "orders", "billing-service") is None
    assert build_recipe.properties_of({}, "orders", "billing-service") == {}
    assert build_recipe.source_of({}, "orders", "billing-service") is None


def test_without_a_start_repository_the_start_entry_is_nobodys(tmp_path: Path) -> None:
    recipe = recipe_of(tmp_path, START_ONLY)
    assert build_recipe.properties_of(recipe, "orders", None) == {}
    assert build_recipe.source_of(recipe, "orders", None) is None


def test_the_reserved_names_stay_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reserved = {name: "true" for name in build_recipe.RESERVED}
    recipe = recipe_of(tmp_path, {".": entry({**reserved, "a": "1"})})
    properties = build_recipe.properties_of(recipe, "orders", "billing-service")
    assert properties == {"a": "1"}
    seen = argument_vectors(monkeypatch)
    m2 = tmp_path / "m2"
    maven_repo_gate.run_maven(tmp_path, m2, 60, "local", {**reserved, **properties})
    assert seen[0] == ["mvn", "-B", f"-Dmaven.repo.local={m2}", "-Da=1", "-fae", "test"]
    only_reserved = recipe_of(tmp_path / "r", {".": entry(reserved)})
    assert build_recipe.properties_of(only_reserved, "orders", "billing-service") == {}
    assert build_recipe.source_of(only_reserved, "orders", "billing-service") is None


# --- the row of one repository --------------------------------------------------------------


@pytest.mark.parametrize("source", ["start repository", "own entry"])
def test_the_row_says_where_the_properties_came_from(tmp_path: Path, source: str) -> None:
    base, changed = tmp_path / "x-baseline", tmp_path / "x"
    base.mkdir()
    changed.mkdir()
    row = maven_repo_gate.gate_repository(
        "x",
        base,
        changed,
        runtime="local",
        cache=tmp_path / "m2",
        timeout_s=60,
        run=lambda *a: (1, "BUILD FAILURE"),
        properties={"a": "1"},
        recipe_source=source,
    )
    assert row["recipe_properties"] == ["a"] and row["recipe_source"] == source


def test_parent_and_sibling_installs_and_both_builds_carry_the_properties(tmp_path: Path) -> None:
    row, maven = gated(tmp_path, PROPERTIES)
    assert [call[0] for call in maven.calls] == ["install", "install", "test", "test"]
    assert [call[2] for call in maven.calls] == [PROPERTIES] * 4
    assert row["recipe_source"] == "own entry"


def test_a_row_without_properties_names_no_source(tmp_path: Path) -> None:
    row, _ = gated(tmp_path, None)
    assert "recipe_source" not in row and "recipe_properties" not in row
    base, changed = tmp_path / "x-baseline", tmp_path / "x"
    base.mkdir()
    changed.mkdir()
    bare = maven_repo_gate.gate_repository(
        "x",
        base,
        changed,
        runtime="local",
        cache=tmp_path / "m2",
        timeout_s=60,
        run=lambda *a: (1, "BUILD FAILURE"),
        properties={},
        recipe_source="start repository",
    )
    assert "recipe_source" not in bare and "recipe_properties" not in bare


# --- the harness ----------------------------------------------------------------------------


def test_a_recipe_holding_only_the_start_entry_builds_a_second_repository_with_it(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial, maven = apply(tmp_path, monkeypatch, "x", aa_run(tmp_path, START_ONLY))
    assert maven.calls == [
        ("test", "billing-baseline", PROPERTIES),
        ("test", "billing", PROPERTIES),
        ("test", "ledger-baseline", PROPERTIES),
        ("test", "ledger", PROPERTIES),
    ]
    rows = trial.score.detail["gate"]["by_service"]
    assert rows["billing"]["recipe_properties"] == ["checkstyle.skip", "java.version"]
    assert rows["billing"]["recipe_source"] == "start repository"
    assert rows["ledger"]["recipe_properties"] == ["checkstyle.skip", "java.version"]
    assert rows["ledger"]["recipe_source"] == "own entry"


def test_a_second_repository_with_its_own_entry_keeps_its_own_in_the_gate(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = {**START_ONLY, "scratch/billing": entry({"skipITs": "true"})}
    trial, maven = apply(tmp_path, monkeypatch, "x", aa_run(tmp_path, recipe))
    assert maven.calls[:2] == [
        ("test", "billing-baseline", {"skipITs": "true"}),
        ("test", "billing", {"skipITs": "true"}),
    ]
    row = trial.score.detail["gate"]["by_service"]["billing"]
    assert row["recipe_properties"] == ["skipITs"] and row["recipe_source"] == "own entry"


def test_no_start_entry_no_recipe_or_an_agent_arm_leaves_the_calls_as_today(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    today = [
        ("test", "billing-baseline", None),
        ("test", "billing", None),
        ("test", "ledger-baseline", None),
        ("test", "ledger", None),
    ]
    absent = tmp_path / "absent"
    absent.mkdir()
    # An agent arm is never handed a run directory, whatever lies on disk.
    aa_run(tmp_path, START_ONLY)
    for arm, directory in (("x", absent), ("b", None)):
        trial, maven = apply(tmp_path, monkeypatch, arm, directory)
        assert maven.calls == today, (arm, directory)
        for row in trial.score.detail["gate"]["by_service"].values():
            assert "recipe_properties" not in row and "recipe_source" not in row
    other = publish(tmp_path / "other", {"scratch/elsewhere": entry({"a": "1"})})
    trial, maven = apply(tmp_path, monkeypatch, "x", other)
    assert maven.calls == today
    for row in trial.score.detail["gate"]["by_service"].values():
        assert "recipe_properties" not in row and "recipe_source" not in row
