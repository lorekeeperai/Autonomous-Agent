"""The many-repository Maven gate builds with the properties the run recorded in
`build_recipe.json`: the same on the baseline and on the change, properties only, named on the
row. Maven is scripted: no `mvn`, no container."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from autonomous_agent.corpus_registry import parents
from autonomous_agent.harness import abx_harness, build_recipe, maven_repo_gate
from autonomous_agent.harness.abx_harness import Gate, member_toolchains
from autonomous_agent.harness.corpus import get_corpus
from autonomous_agent.harness.task import Task
from tests.harness.test_gate_per_repository_toolchain import surefire, trial_of
from tests.harness.test_parent_pom_outside_the_repository import corpus, write
from tests.unit.corpus_estate import Estate, make_estate

PROPERTIES = {"java.version": "17", "checkstyle.skip": "true"}
ARGUMENTS = ["-Dcheckstyle.skip=true", "-Djava.version=17"]


def publish(directory: Path, repositories: Any) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / build_recipe.RECIPE_FILE).write_text(
        json.dumps({"repositories": repositories}), encoding="utf-8"
    )
    return directory


def entry(properties: Any, command: str = "mvn -B test") -> dict[str, Any]:
    return {"command": command, "properties": properties, "observed": "BUILD SUCCESS"}


class Maven:
    """Scripted Maven: every call is recorded with the properties it was given, `None` for a call
    made without the argument."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []

    def test(self, tree: Path, m2: Path, timeout_s: int, runtime: str, *more: Any) -> Any:
        self.calls.append(("test", tree.name, dict(more[0]) if more else None))
        surefire(tree, {"A#one": "pass"})
        return 0, "BUILD SUCCESS"

    def install(
        self, tree: Path, m2: Path, timeout_s: int, runtime: str, pom_only: bool, *more: Any
    ) -> Any:
        self.calls.append(("install", tree.name, dict(more[0]) if more else None))
        return 0, ""


def argument_vectors(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    seen: list[list[str]] = []

    def run(cmd: list[str], **_: Any) -> Any:
        seen.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="BUILD SUCCESS", stderr="")

    monkeypatch.setattr(maven_repo_gate.processes, "run", run)
    return seen


# --- the file -------------------------------------------------------------------------------


def test_the_recorded_properties_of_each_repository_are_read(tmp_path: Path) -> None:
    run = publish(
        tmp_path / "run",
        {".": entry(PROPERTIES), "scratch/orders": entry({"skipITs": "true"}), "web": entry({})},
    )
    recipe = build_recipe.read(run)
    assert recipe == {".": PROPERTIES, "scratch/orders": {"skipITs": "true"}}
    assert build_recipe.properties_of(recipe, "billing-service", "billing-service") == PROPERTIES
    assert build_recipe.properties_of(recipe, "orders", "billing-service") == {"skipITs": "true"}
    # An entry without a usable property is no entry: the start repository's stand in.
    assert build_recipe.properties_of(recipe, "web", "billing-service") == PROPERTIES
    assert build_recipe.properties_of(recipe, "billing-service", None) == {}
    by_name = build_recipe.read(publish(tmp_path / "named", {"orders": entry({"a": "1"})}))
    assert build_recipe.properties_of(by_name, "orders", "billing-service") == {"a": "1"}
    assert build_recipe.arguments(PROPERTIES) == ARGUMENTS


def test_only_well_formed_property_pairs_are_used(tmp_path: Path) -> None:
    run = publish(
        tmp_path / "run",
        {
            ".": entry(
                {
                    "good.name_1:x-y": "a/b+c=d,e:1.0-2_3",
                    "empty": "",
                    "spaced name": "1",
                    "": "1",
                    "semi": "1;rm",
                    "space": "1 -Pother",
                    "quote": '"x"',
                    "dollar": "${env.HOME}",
                    "number": 17,
                    "nothing": None,
                    "maven.repo.local": "/elsewhere",
                    "skipTests": "true",
                    "maven.test.skip": "true",
                }
            )
        },
    )
    assert build_recipe.read(run) == {".": {"good.name_1:x-y": "a/b+c=d,e:1.0-2_3", "empty": ""}}


def test_goals_files_and_other_arguments_are_never_taken_from_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = publish(
        tmp_path / "run",
        {
            ".": {
                "command": "mvn -Pfast -f other/pom.xml -s custom.xml deploy",
                "properties": {"a": "1"},
                "observed": "ok",
                "goals": ["deploy"],
                "arguments": ["-Pfast"],
            }
        },
    )
    properties = build_recipe.properties_of(build_recipe.read(run), "orders", "orders")
    seen = argument_vectors(monkeypatch)
    for runtime in ("local", "docker"):
        maven_repo_gate.run_maven(tmp_path / "t", tmp_path / "m2", 60, runtime, properties)
        maven_repo_gate.run_maven_install(
            tmp_path / "t", tmp_path / "m2", 60, runtime, False, properties
        )
    for cmd in seen:
        tail = cmd[cmd.index("mvn") + 1 :]
        assert "-Da=1" in tail and tail.index("-Da=1") < tail.index(tail[-1])
        assert not {"-Pfast", "-f", "-s", "deploy", "other/pom.xml", "custom.xml"} & set(cmd)
        assert tail[-1] in ("test", "install")
    assert seen[0] == [
        "mvn",
        "-B",
        f"-Dmaven.repo.local={tmp_path / 'm2'}",
        "-Da=1",
        "-fae",
        "test",
    ]
    assert seen[1][-3:] == ["-Da=1", "-DskipTests", "install"]
    assert seen[2][-4:] == ["-B", "-Da=1", "-fae", "test"]


@pytest.mark.parametrize(
    "text",
    ["", "not json", "[]", '{"repositories": []}', '{"repositories": {".": []}}', "�\x00"],
)
def test_an_unreadable_file_gives_nothing_and_never_raises(tmp_path: Path, text: str) -> None:
    (tmp_path / build_recipe.RECIPE_FILE).write_text(text, encoding="utf-8")
    assert build_recipe.read(tmp_path) == {}
    assert build_recipe.read(tmp_path / "absent") == {}
    assert build_recipe.read(None) == {}
    (tmp_path / "d" / build_recipe.RECIPE_FILE).mkdir(parents=True)
    assert build_recipe.read(tmp_path / "d") == {}
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / build_recipe.RECIPE_FILE).write_bytes(b"\xff\xfe{")
    assert build_recipe.read(tmp_path / "b") == {}


# --- the Maven calls of one repository ------------------------------------------------------


def test_without_properties_the_argument_vectors_are_todays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = argument_vectors(monkeypatch)
    m2 = tmp_path / "m2"
    maven_repo_gate.run_maven(tmp_path, m2, 60, "local")
    maven_repo_gate.run_maven_install(tmp_path, m2, 60, "local", True)
    maven_repo_gate.run_maven(tmp_path, m2, 60, "docker", {})
    assert seen[0] == ["mvn", "-B", f"-Dmaven.repo.local={m2}", "-fae", "test"]
    assert seen[1] == ["mvn", "-B", f"-Dmaven.repo.local={m2}", "-N", "-DskipTests", "install"]
    assert seen[2][-4:] == ["mvn", "-B", "-fae", "test"]


def gated(tmp_path: Path, properties: Mapping[str, str] | None) -> tuple[dict[str, Any], Maven]:
    """`orders` (which depends on `common` and a parent POM of the corpus) gated with
    `properties`."""
    root, members, _ = corpus(tmp_path)
    parents.collect(root, members)
    changed = tmp_path / "arm" / "orders"
    write(changed / "pom.xml", (root / "orders" / "pom.xml").read_text(encoding="utf-8"))
    maven = Maven()
    more: dict[str, Any] = {} if properties is None else {"properties": properties}
    prepare = maven_repo_gate.Preparation(
        pinned=root,
        members=["common", "orders", "web"],
        changed={"orders": changed},
        scratch=tmp_path / "scratch",
        cache=tmp_path / "m2",
        runtime="local",
        timeout_s=60,
        install=maven.install,
    )
    baseline, current = tmp_path / "gate" / "orders-baseline", tmp_path / "gate" / "orders"
    for tree in (baseline, current):
        write(tree / "pom.xml", (root / "orders" / "pom.xml").read_text(encoding="utf-8"))
    row = maven_repo_gate.gate_repository(
        "orders",
        baseline,
        current,
        runtime="local",
        cache=tmp_path / "m2",
        timeout_s=60,
        run=maven.test,
        prepare=prepare,
        **more,
    )
    return row, maven


def test_every_maven_call_of_a_repository_carries_its_properties_on_both_sides(
    tmp_path: Path,
) -> None:
    row, maven = gated(tmp_path, PROPERTIES)
    assert maven.calls == [
        ("install", "org.shop__shop-parent__1.0", PROPERTIES),
        ("install", "common-pinned", PROPERTIES),
        ("test", "orders-baseline", PROPERTIES),
        ("test", "orders", PROPERTIES),
    ]
    assert row["built"] == "success" and row["regressions"] == []


def test_the_row_names_the_properties_used(tmp_path: Path) -> None:
    row, _ = gated(tmp_path, PROPERTIES)
    assert row["recipe_properties"] == ["checkstyle.skip", "java.version"]
    # A row that ends early names them as well.
    base, changed = tmp_path / "x-baseline", tmp_path / "x"
    base.mkdir()
    changed.mkdir()
    unbuilt = maven_repo_gate.gate_repository(
        "x",
        base,
        changed,
        runtime="local",
        cache=tmp_path / "m2",
        timeout_s=60,
        run=lambda *a: (1, "BUILD FAILURE"),
        properties={"a": "1"},
    )
    assert unbuilt["unmeasured"] is True and unbuilt["recipe_properties"] == ["a"]


@pytest.mark.parametrize("properties", [None, {}])
def test_without_properties_the_calls_and_the_row_are_todays(
    tmp_path: Path, properties: Mapping[str, str] | None
) -> None:
    row, maven = gated(tmp_path, properties)
    assert [call[2] for call in maven.calls] == [None, None, None, None]
    assert "recipe_properties" not in row


# --- the harness ----------------------------------------------------------------------------


@pytest.fixture
def estate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Estate:
    made = make_estate(tmp_path, monkeypatch)
    for key, value in made.env.items():
        monkeypatch.setenv(key, value)
    made.run("add-corpus", "everything", "--hyperspace", "Payments", "--hyperspace", "Front")
    return made


def apply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: str,
    recipe_dir: Path | None,
    start_repo: str | None = "ledger",
) -> tuple[Any, Maven]:
    registered = get_corpus("everything")
    gate = Gate(enabled=True, runtime="local", m2=tmp_path / "m2")
    gate.pins = {m.name: m for m in registered.members}
    gate.member_toolchains = member_toolchains(registered)
    maven = Maven()
    monkeypatch.setattr(maven_repo_gate, "run_maven", maven.test)
    monkeypatch.setattr(maven_repo_gate, "run_maven_install", maven.install)
    repos = {}
    for name in ("billing", "ledger"):
        clone = tmp_path / f"trial-{arm}" / name
        clone.mkdir(parents=True, exist_ok=True)
        (clone / "CHANGE.md").write_text("x", encoding="utf-8")
        repos[name] = clone
    run_dir = tmp_path / "runs" / f"arm-{arm}"
    run_dir.mkdir(parents=True, exist_ok=True)
    trial = trial_of()
    task = SimpleNamespace(id="adhoc-1", corpus="everything", start_repo=start_repo)
    more: dict[str, Any] = {} if recipe_dir is None else {"recipe_dir": recipe_dir}
    abx_harness._apply_estate_gate(trial, repos, cast(Task, task), gate, run_dir, arm, 1, **more)
    return trial, maven


RECIPE = {
    ".": entry(PROPERTIES),
    "scratch/billing": entry({"skipITs": "true", "bad name": "1"}),
}


def test_the_gate_reads_the_recipe_from_the_arm_x_run_directory(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    aa_run = publish(tmp_path / "runs" / "arm-x" / "aa-runs" / "adhoc-1-x-1", RECIPE)
    trial, maven = apply(tmp_path, monkeypatch, "x", aa_run)
    assert maven.calls == [
        ("test", "billing-baseline", {"skipITs": "true"}),
        ("test", "billing", {"skipITs": "true"}),
        ("test", "ledger-baseline", PROPERTIES),
        ("test", "ledger", PROPERTIES),
    ]
    rows = trial.score.detail["gate"]["by_service"]
    assert rows["billing"]["recipe_properties"] == ["skipITs"]
    assert rows["ledger"]["recipe_properties"] == ["checkstyle.skip", "java.version"]
    assert trial.score.gate_ran and trial.score.regressions == []


def test_the_harness_hands_the_gate_the_arm_x_run_directory_only() -> None:
    harness = Path(abx_harness.__file__).read_text(encoding="utf-8")
    assert "_apply_estate_gate(t, repos, task, gate, run_dir, arm, trial, recipe_dir=aa_run)" in (
        harness
    )
    # `aa_run` is arm X's own record; an agent arm has none.
    assert "    aa_run: Path | None = None\n" in harness


def test_no_file_an_unreadable_file_or_an_agent_arm_leaves_the_calls_as_today(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    today = [
        ("test", "billing-baseline", None),
        ("test", "billing", None),
        ("test", "ledger-baseline", None),
        ("test", "ledger", None),
    ]
    absent = tmp_path / "runs" / "arm-x" / "aa-runs" / "adhoc-1-x-1"
    absent.mkdir(parents=True)
    unreadable = tmp_path / "unreadable"
    unreadable.mkdir()
    (unreadable / build_recipe.RECIPE_FILE).write_text("{not json", encoding="utf-8")
    for arm, directory in (("x", absent), ("x", unreadable), ("b", None)):
        trial, maven = apply(tmp_path, monkeypatch, arm, directory)
        assert maven.calls == today, (arm, directory)
        for row in trial.score.detail["gate"]["by_service"].values():
            assert "recipe_properties" not in row


def test_the_setting_off_leaves_the_calls_as_today(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autonomous_agent.config import BUILD_RECIPE_ENV

    monkeypatch.setenv(BUILD_RECIPE_ENV, "false")
    aa_run = publish(tmp_path / "runs" / "arm-x" / "aa-runs" / "adhoc-1-x-1", RECIPE)
    trial, maven = apply(tmp_path, monkeypatch, "x", aa_run)
    assert [call[2] for call in maven.calls] == [None, None, None, None]
    assert "recipe_properties" not in trial.score.detail["gate"]["by_service"]["ledger"]
