"""The build recipe is published once.

The test preflight reports, per repository, the command that built it and ran its tests, the
`-D` properties that command needed and what failed without them. With the `build_recipe`
setting on and a report that carries recipes, the preflight writes the shared page and the run
directory's file, keeps the record in the ledger and says so on the trace; every Developer
child's first message and the integration pass's input carry a short block from it. A property
outside the fixed character set is dropped and named in the page. Off, or without a recipe,
nothing is written and no block is added.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

from autonomous_agent.config import BUILD_RECIPE_ENV, Settings
from autonomous_agent.harness import build_recipe as gate_recipe
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.dev_pool import child_first_message
from autonomous_agent.nodes.integration import build_integration
from autonomous_agent.nodes.shared_pages import SHARED_PATHS
from autonomous_agent.nodes.test_preflight import (
    BUILD_RECIPE_FILE,
    BUILD_RECIPE_KEY,
    PHASE_RECIPE,
    PROPERTY_NAME,
    PROPERTY_VALUE,
    RECIPE_BLOCK_HEADING,
    TEST_PREFLIGHT_LABEL,
    TEST_PREFLIGHT_NODE,
    Baseline,
    BuildRecipe,
    PreflightReport,
    TestPreflight,
    build_recipe_on,
    recipe_block,
    recipe_document,
    recipe_page,
)
from autonomous_agent.roles.factory import SANDBOX_TOOLS
from tests.unit.test_integration_node import PASSING, Role, agent_result

_XML = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="com.x.FooTest" tests="1">
  <testcase classname="com.x.FooTest" name="ok"/>
</testsuite>
"""

RECIPES = [
    BuildRecipe(
        repository=".",
        command="mvn -B -fae test -Dlicense.skip=true",
        properties={"license.skip": "true", "jdk.target": "17"},
        observed="The license check stopped the build before any test ran.",
    ),
    BuildRecipe(
        repository="scratch/billing-service/",
        command="mvn -B test",
        properties={},
        observed="",
    ),
]


class _Agent:
    """The preflight agent: writes one surefire report into the workspace and answers `report`."""

    def __init__(self, report: Any, workspace: Path) -> None:
        self.report = report
        self.workspace = workspace
        self.name = TEST_PREFLIGHT_LABEL
        self.tool_names = sorted(SANDBOX_TOOLS)

    async def invoke_async(self, task: Any, invocation_state: dict[str, Any] | None = None) -> Any:
        out = self.workspace / "orders" / "target" / "surefire-reports"
        out.mkdir(parents=True, exist_ok=True)
        (out / "TEST-com.x.FooTest.xml").write_text(_XML, encoding="utf-8")
        return SimpleNamespace(structured_output=self.report, message={"content": []})


def _run(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_IMPLEMENT_CODE": "true",
        }
    )
    ledger = new_run(settings, "r1")
    workspace = Path(ledger["workspace"])
    (workspace / "orders").mkdir(parents=True)
    (workspace / "orders" / "pom.xml").write_text("<project/>", encoding="utf-8")
    return ledger, workspace  # type: ignore[return-value]


def _measure(
    tmp_path: Path, recipes: list[BuildRecipe], *, on: bool | None = True
) -> dict[str, Any]:
    ledger, workspace = _run(tmp_path)
    report = PreflightReport(command="mvn -B -fae test", tests_passed=1, recipes=recipes)
    preflight = TestPreflight(_Agent(report, workspace), ledger, build_recipe=on)  # type: ignore[arg-type]
    baseline = asyncio.run(preflight.result())
    assert baseline is not None
    return ledger


def _recipe_events(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)  # type: ignore[arg-type]
        if e.get("node") == TEST_PREFLIGHT_NODE and e.get("phase") == PHASE_RECIPE
    ]


# --- the report ---------------------------------------------------------------------------------


def test_the_report_carries_recipes_and_none_by_default() -> None:
    assert PreflightReport().recipes == []
    assert PreflightReport.model_validate({"recipes": None}).recipes == []
    report = PreflightReport.model_validate(
        {
            "recipes": [
                {
                    "repository": ".",
                    "command": "mvn -B test",
                    "properties": {"a.b": "c", "flag": True, "n": 3},
                    "observed": "The build stopped at the license check.",
                }
            ]
        }
    )
    (recipe,) = report.recipes
    assert recipe.repository == "." and recipe.command == "mvn -B test"
    assert recipe.properties == {"a.b": "c", "flag": "true", "n": "3"}
    assert recipe.observed == "The build stopped at the license check."
    # Only the repository is required of an entry.
    assert BuildRecipe(repository="scratch/orders").properties == {}
    schema = StructuredOutputTool(PreflightReport).tool_spec["inputSchema"]["json"]
    assert "recipes" not in (schema.get("required") or [])
    described = schema["properties"]["recipes"]["description"]
    assert described and len(described) <= 200


# --- the rule shared with the gate --------------------------------------------------------------


def test_the_property_rule_is_the_gate_readers() -> None:
    assert PROPERTY_NAME.pattern == gate_recipe.NAME.pattern
    assert PROPERTY_VALUE.pattern == gate_recipe.VALUE.pattern
    assert BUILD_RECIPE_FILE == gate_recipe.RECIPE_FILE
    assert BUILD_RECIPE_KEY == "build_recipe"
    assert SHARED_PATHS.build_recipe == "build_recipe.md"


def test_a_malformed_property_is_dropped_and_named() -> None:
    document, dropped = recipe_document(
        [
            BuildRecipe(
                repository=".",
                command="mvn -B test",
                properties={
                    "ok.name": "a/b:c,d+e=f",
                    "bad name": "x",
                    "quoted": "it's",
                    "shell": "$(id)",
                    "": "x",
                    "empty": "",
                },
            )
        ]
    )
    assert document == {
        "repositories": {
            ".": {
                "command": "mvn -B test",
                "properties": {"empty": "", "ok.name": "a/b:c,d+e=f"},
                "observed": "",
            }
        }
    }
    assert sorted(d["name"] for d in dropped) == ["", "bad name", "quoted", "shell"]
    assert {d["repository"] for d in dropped} == {"."}
    page = recipe_page(document, dropped)
    for name in ("bad name", "quoted", "shell"):
        assert f"`{name}`" in page
    assert "$(id)" not in page and "it's" not in page, "a dropped value is not repeated"
    assert "`-Dok.name=a/b:c,d+e=f`" in page


def test_an_entry_without_a_repository_or_a_command_is_no_recipe() -> None:
    document, dropped = recipe_document(
        [
            BuildRecipe(repository=" ", command="mvn test"),
            BuildRecipe(repository="scratch/orders", command="  "),
            BuildRecipe(repository="`scratch/orders/`", command="mvn -B\n  test"),
        ]
    )
    assert document == {
        "repositories": {
            "scratch/orders": {"command": "mvn -B test", "properties": {}, "observed": ""}
        }
    }
    assert dropped == []
    assert recipe_document([]) == ({"repositories": {}}, [])
    assert recipe_document(None) == ({"repositories": {}}, [])


# --- the preflight publishes --------------------------------------------------------------------


def test_the_preflight_writes_the_page_the_file_the_ledger_and_the_event(tmp_path: Path) -> None:
    ledger = _measure(tmp_path, RECIPES)
    expected = {
        "repositories": {
            ".": {
                "command": "mvn -B -fae test -Dlicense.skip=true",
                "properties": {"jdk.target": "17", "license.skip": "true"},
                "observed": "The license check stopped the build before any test ran.",
            },
            "scratch/billing-service": {
                "command": "mvn -B test",
                "properties": {},
                "observed": "",
            },
        }
    }
    path = Path(ledger["run_dir"]) / BUILD_RECIPE_FILE
    assert json.loads(path.read_text(encoding="utf-8")) == expected
    assert ledger[BUILD_RECIPE_KEY] == expected
    page = (Path(ledger["shared"]) / SHARED_PATHS.build_recipe).read_text(encoding="utf-8")
    assert page == recipe_page(expected, [])
    assert "## `.`" in page and "## `scratch/billing-service`" in page
    assert "`mvn -B -fae test -Dlicense.skip=true`" in page
    assert "`-Djdk.target=17`" in page and "`-Dlicense.skip=true`" in page
    assert "The license check stopped the build before any test ran." in page
    (event,) = _recipe_events(ledger)
    assert event["role"] == TEST_PREFLIGHT_LABEL
    assert event["repositories"] == [".", "scratch/billing-service"]
    assert event["properties"] == 2 and event["dropped"] == []
    assert event["page"] == SHARED_PATHS.build_recipe and event["file"] == BUILD_RECIPE_FILE
    # The gate's reader takes the file as written.
    assert gate_recipe.read(Path(ledger["run_dir"])) == {
        ".": {"jdk.target": "17", "license.skip": "true"}
    }


def test_a_dropped_property_is_on_the_page_and_the_event(tmp_path: Path) -> None:
    recipes = [BuildRecipe(repository=".", command="mvn test", properties={"a": "1", "b c": "2 3"})]
    ledger = _measure(tmp_path, recipes)
    assert ledger[BUILD_RECIPE_KEY]["repositories"]["."]["properties"] == {"a": "1"}
    page = (Path(ledger["shared"]) / SHARED_PATHS.build_recipe).read_text(encoding="utf-8")
    assert "`b c`" in page
    (event,) = _recipe_events(ledger)
    assert event["dropped"] == [{"repository": ".", "name": "b c"}]


def test_off_or_without_a_recipe_nothing_is_written(tmp_path: Path) -> None:
    for name, recipes, on in (
        ("off", RECIPES, False),
        ("none", [], True),
        ("unusable", [BuildRecipe(repository="", command="mvn test")], True),
    ):
        ledger = _measure(tmp_path / name, recipes, on=on)
        assert BUILD_RECIPE_KEY not in ledger, name
        assert not (Path(ledger["run_dir"]) / BUILD_RECIPE_FILE).exists(), name
        assert not (Path(ledger["shared"]) / SHARED_PATHS.build_recipe).exists(), name
        assert _recipe_events(ledger) == [], name


def test_a_recipe_that_cannot_be_written_does_not_cost_the_baseline(tmp_path: Path) -> None:
    ledger, workspace = _run(tmp_path)
    # A directory where the file belongs: the write fails.
    (Path(ledger["run_dir"]) / BUILD_RECIPE_FILE).mkdir()
    report = PreflightReport(command="mvn test", tests_passed=1, recipes=RECIPES)
    preflight = TestPreflight(_Agent(report, workspace), ledger, build_recipe=True)  # type: ignore[arg-type]
    assert asyncio.run(preflight.result()) is not None
    assert BUILD_RECIPE_KEY not in ledger
    (event,) = _recipe_events(ledger)
    assert event["published"] is False and event["error"]


def test_the_setting_is_read_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    assert build_recipe_on(True) is True and build_recipe_on(False) is False
    monkeypatch.setenv("LOREKEEPER_PYTHON", "/tmp/py")
    monkeypatch.setenv(BUILD_RECIPE_ENV, "false")
    assert build_recipe_on() is False
    monkeypatch.setenv(BUILD_RECIPE_ENV, "true")
    assert build_recipe_on() is True


def test_the_runner_reads_the_setting_when_none_is_stated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOREKEEPER_PYTHON", "/tmp/py")
    monkeypatch.setenv(BUILD_RECIPE_ENV, "false")
    ledger = _measure(tmp_path / "off", RECIPES, on=None)
    assert BUILD_RECIPE_KEY not in ledger
    monkeypatch.setenv(BUILD_RECIPE_ENV, "true")
    ledger = _measure(tmp_path / "on", RECIPES, on=None)
    assert BUILD_RECIPE_KEY in ledger


# --- the sessions receive it --------------------------------------------------------------------


def _record() -> dict[str, Any]:
    return recipe_document(RECIPES)[0]


def test_the_block_is_short_and_names_command_and_properties() -> None:
    block = recipe_block(_record())
    assert block is not None
    text = block["text"]
    assert text.startswith(RECIPE_BLOCK_HEADING) and RECIPE_BLOCK_HEADING == "## Build recipe"
    assert "- `.`: `mvn -B -fae test -Dlicense.skip=true`" in text
    assert "`-Djdk.target=17` `-Dlicense.skip=true`" in text
    assert "- `scratch/billing-service`: `mvn -B test`" in text
    assert SHARED_PATHS.build_recipe in text
    assert "The license check" not in text, "what was observed stays on the page"
    assert len(text) < 700
    for nothing in (None, {}, {"repositories": {}}, {"repositories": "x"}, "x", 3):
        assert recipe_block(nothing) is None


def _first_message(ledger: dict[str, Any]) -> list[Any]:
    return child_first_message(
        [{"text": "Original Task: do it"}, {"text": "hand-off"}],
        None,
        "NOTE",
        story="S-2",
        baseline=None,
        writes_under=["orders/src/main/java/"],
        ledger=ledger,  # type: ignore[arg-type]
    )


def test_a_childs_first_message_carries_the_block(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ledger: dict[str, Any] = {"run_dir": str(run_dir), BUILD_RECIPE_KEY: _record()}
    task = _first_message(ledger)
    assert [b["text"] for b in task[:3]] == ["Original Task: do it", "hand-off", "NOTE"]
    assert task[3] == recipe_block(_record())
    assert len(task) == 4
    (event,) = [e for e in read_trace(ledger) if e.get("phase") == "first_message"]  # type: ignore[arg-type]
    assert event["build_recipe_repositories"] == 2
    assert event["chars"] == sum(len(b["text"]) for b in task)


def test_a_childs_first_message_without_a_recipe_is_unchanged(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ledger: dict[str, Any] = {"run_dir": str(run_dir)}
    task = _first_message(ledger)
    assert [b["text"] for b in task] == ["Original Task: do it", "hand-off", "NOTE"]
    (event,) = [e for e in read_trace(ledger) if e.get("phase") == "first_message"]  # type: ignore[arg-type]
    assert "build_recipe_repositories" not in event
    # Without a ledger there is nowhere a recipe could be.
    assert (
        len(
            child_first_message(
                [], None, "NOTE", story="S-2", baseline=None, writes_under=[], ledger=None
            )
        )
        == 1
    )


class _Measured:
    def __init__(self, baseline: Baseline | None) -> None:
        self.baseline = baseline
        self.finished_at = 0.0

    async def result(self) -> Baseline | None:
        return self.baseline


def _texts(task: Any) -> list[str]:
    if isinstance(task, str):
        return [task]
    return [str(b.get("text") or "") for b in task]


def _integration_ledger(tmp_path: Path) -> dict[str, Any]:
    run_dir = tmp_path / "runs" / "r1"
    (run_dir / "workspace").mkdir(parents=True)
    return {
        "run_id": "r1",
        "run_dir": str(run_dir),
        "workspace": str(run_dir / "workspace"),
        "implement_code": True,
    }


async def test_the_integration_pass_input_carries_the_block(tmp_path: Path) -> None:
    ledger = _integration_ledger(tmp_path)
    ledger[BUILD_RECIPE_KEY] = _record()
    role = Role(result=agent_result(PASSING))
    node = build_integration(role, ledger, _Measured(Baseline(source="surefire")))  # type: ignore[arg-type]
    await node.invoke_async("build it", invocation_state=ledger)
    texts = _texts(role.seen[0]["task"])
    assert texts[0] == "build it"
    recipe = [t for t in texts if t.startswith(RECIPE_BLOCK_HEADING)]
    assert recipe == [recipe_block(_record())["text"]]  # type: ignore[index]
    # After the baseline block.
    assert texts.index(recipe[0]) == 2


async def test_the_integration_pass_input_without_a_recipe_has_no_block(tmp_path: Path) -> None:
    ledger = _integration_ledger(tmp_path)
    role = Role(result=agent_result(PASSING))
    node = build_integration(role, ledger, None)  # type: ignore[arg-type]
    await node.invoke_async("build it", invocation_state=ledger)
    assert not any(RECIPE_BLOCK_HEADING in t for t in _texts(role.seen[0]["task"]))
