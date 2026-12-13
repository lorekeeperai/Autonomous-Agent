"""The dump carries what is otherwise read from the run directory by hand
(`autonomous_agent/harness/run_files_facts.py`) - each story's cost and tokens, the names index, the kept sketch
and stage files, the lookup record, the failure record of every agent's output, the ledger's
selection durations, the lookup's detail per part - and a tool-definition size that is comparable
across agents (`role_tools_chars`: an agent's tools without the output tool of its first call).
Synthetic records; no behaviour of a run changes.
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any

from autonomous_agent import role_settings
from autonomous_agent.harness import flow_facts, run_files_facts

COUNTERS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens")


def _price(counters: Any) -> float:
    return sum(int(counters.get(key) or 0) for key in COUNTERS) / 1000


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _child(x_dir: Path, story: str, attempt: int, output: int, failure: Any = None) -> None:
    agent = x_dir / "agents" / f"child-{story}-{attempt}"
    _write(agent / "input" / "agent.json", {"kind": "child", "story": story, "attempt": attempt})
    usage = {
        "inputTokens": 10,
        "outputTokens": output,
        "cacheReadInputTokens": 1000,
        "cacheWriteInputTokens": 500,
    }
    _write(agent / "usage.json", {"usage_by_role": {f"developer[{story}]": usage}})
    _write(agent / "output.json", {"ok": failure is None, "failure_record": failure})


def _run(tmp_path: Path) -> Path:
    x_dir = tmp_path / "x"
    _child(
        x_dir, "S-1", 1, 200, {"class": "service", "error_name": "Throttled", "status_code": 429}
    )
    _child(x_dir, "S-1", 2, 300)
    _child(x_dir, "S-2", 1, 400)
    design = x_dir / "agents" / "role-architect_design-1"
    _write(design / "output.json", {"ok": True, "failure_record": None})
    (design / "input").mkdir(parents=True)
    (design / "input" / "workspace_names.json.gz").write_bytes(b"0123456789")
    _write(design / "scope_rounds" / "round-1-before.json", {})
    _write(design / "scope_rounds" / "round-1-after.json", {})
    _write(design / "stage_keep" / "architect_design" / "sketch.json", {})
    _write(design / "stage_keep" / "architect_design" / "batch-1-of-2.json", {})
    _write(
        design / "consumers_lookup.json",
        {
            "version": 1,
            "parts": ["mail-service", "audit-service"],
            "answers": {
                "ledger.Settle": ["ledger-service@main::a", "mail-service@main::mail.Sender#1"],
                "POST /returns": ["mail-service@main::route", "audit-service@main::route"],
                "ledger.Window": [],
            },
        },
    )
    _write(design / "input" / "ledger.json", {"selection_durations": {"old: build": 1.0}})
    os.utime(design / "input" / "ledger.json", (1_000_000, 1_000_000))  # an earlier launch
    _write(
        x_dir / "agents" / "child-S-2-1" / "input" / "ledger.json",
        {"selection_durations": {".: build test": {"s": 311.0, "clean": False}, "a: test": 12.5}},
    )
    return x_dir


def _x() -> dict[str, Any]:
    return {
        "stories": [{"id": "S-1"}, {"id": "S-2"}, {"id": "S-3"}],
        "role_usage": {"developer": {"cost_usd": 3.42}},
        "trace": {"test_preflight": {"done": True}},
        "scope": {"reach_reask": {"parts": ["mail-service"], "named": 2}},
        "role_settings": [
            {"role": "design", "tool_definition_chars": 900, "role_tools_chars": 700},
            {"role": "old", "tool_definition_chars": 900},
        ],
        "profile": {"design": {"tool_definition_chars": 900}},
    }


def _events() -> list[dict[str, Any]]:
    return [
        {"node": "role", "phase": "settings", "role": "architect_design", "role_tools_chars": 700},
        {"node": "names_index", "phase": "written", "bytes": 10, "surfaces": 2, "reused": False},
    ]


def test_each_story_carries_its_cost_and_tokens_and_they_add_up(tmp_path: Path) -> None:
    x = _x()
    run_files_facts.add(x, _run(tmp_path), _events(), _price)
    first, second, third = x["stories"]
    assert first["tokens"] == {
        "input_tokens": 20,
        "output_tokens": 500,
        "cache_read_tokens": 2000,
        "cache_creation_tokens": 1000,
    }
    assert first["cost_usd"] == 3.52 and first["sessions"] == 2
    assert first["cost_source"] == "usage.json"
    assert second["cost_usd"] == 1.91 and second["sessions"] == 1
    # A story no child session ran for says so; it is not a zero.
    assert third["cost_usd"] == {"not_applicable": run_files_facts.NO_STORY_SESSION}
    assert third["tokens"] == {"not_applicable": run_files_facts.NO_STORY_SESSION}
    assert x["story_costs"] == {
        "stories_usd": 5.43,
        "role_usd": 3.42,
        "difference_usd": 2.01,
        "adds_up": False,
        "source": "agents/*/usage.json",
    }
    x = {**_x(), "role_usage": {"developer": {"cost_usd": 5.434}}}
    run_files_facts.add(x, tmp_path / "x", _events(), _price)
    assert x["story_costs"]["adds_up"] is True


def test_the_files_of_the_design_side_are_listed(tmp_path: Path) -> None:
    x = _x()
    run_files_facts.add(x, _run(tmp_path), _events(), _price)
    assert x["files"] == {
        "names_index": {
            "present": True,
            "bytes": 10,
            "event": {"phase": "written", "bytes": 10, "surfaces": 2, "reused": False},
        },
        "scope_rounds": ["round-1-after.json", "round-1-before.json"],
        "stage_keep": ["architect_design/batch-1-of-2.json", "architect_design/sketch.json"],
        "consumers_lookup": {"present": True, "parts": 2, "terms": 3},
    }


def test_the_failure_records_the_durations_and_the_lookup_detail(tmp_path: Path) -> None:
    x = _x()
    run_files_facts.add(x, _run(tmp_path), _events(), _price)
    assert x["failures"] == {
        "count": 1,
        "outputs": 4,
        "records": [
            {
                "agent": "child-S-1-1",
                "class": "service",
                "error_name": "Throttled",
                "status_code": 429,
            }
        ],
    }
    # The newest launch input that holds the ledger's record; a bare number is a clean run.
    assert x["trace"]["test_preflight"]["selection_durations"] == {
        "selections": {
            ".: build test": {"s": 311.0, "clean": False},
            "a: test": {"s": 12.5, "clean": True},
        },
        "source": "agents/child-S-2-1/input/ledger.json",
    }
    assert x["scope"]["reach_reask"]["lookup_detail"] == {
        "parts": [
            {
                "part": "audit-service",
                "in_event": False,
                "identifiers": ["POST /returns"],
                "components": ["audit-service@main::route"],
            },
            {
                "part": "mail-service",
                "in_event": True,
                "identifiers": ["POST /returns", "ledger.Settle"],
                "components": ["mail-service@main::mail.Sender#1", "mail-service@main::route"],
            },
        ],
        "cut": 0,
    }


def test_lists_are_bounded_and_say_what_they_cut(tmp_path: Path) -> None:
    x_dir = tmp_path / "x"
    for number in range(run_files_facts.MAX_FAILURES + 3):
        _child(x_dir, f"S-{number}", 1, 1, {"class": "service", "error_name": "E"})
    answers = {
        f"term-{n:03d}": [f"mail-service@main::c{n:03d}"]
        for n in range(run_files_facts.MAX_PART_ENTRIES + 5)
    }
    _write(
        x_dir / "consumers_lookup.json",
        {"version": 1, "parts": ["mail-service"], "answers": answers},
    )
    x: dict[str, Any] = {"scope": {"reach_reask": {"parts": []}}}
    run_files_facts.add(x, x_dir, [], None)
    assert x["failures"]["count"] == run_files_facts.MAX_FAILURES + 3
    assert len(x["failures"]["records"]) == run_files_facts.MAX_FAILURES
    assert x["failures"]["cut"] == 3
    (part,) = x["scope"]["reach_reask"]["lookup_detail"]["parts"]
    assert len(part["identifiers"]) == len(part["components"]) == run_files_facts.MAX_PART_ENTRIES
    assert part["identifiers_cut"] == part["components_cut"] == 5


def test_an_older_run_reads_not_applicable_with_a_reason(tmp_path: Path) -> None:
    x_dir = tmp_path / "x"
    x_dir.mkdir()
    x = _x()
    run_files_facts.add(x, x_dir, [], _price)
    na = "not_applicable"
    assert all(s["cost_usd"] == {na: run_files_facts.NO_AGENTS} for s in x["stories"])
    assert x["story_costs"] == {na: run_files_facts.NO_AGENTS}
    assert x["files"]["names_index"] == {"present": False, na: run_files_facts.NO_NAMES_INDEX}
    assert x["files"]["scope_rounds"] == {na: run_files_facts.NO_SCOPE_ROUNDS}
    assert x["files"]["stage_keep"] == {na: run_files_facts.NO_STAGE_KEEP}
    assert x["files"]["consumers_lookup"] == {"present": False, na: run_files_facts.NO_LOOKUP}
    assert x["failures"] == {na: run_files_facts.NO_AGENTS}
    durations = x["trace"]["test_preflight"]["selection_durations"]
    assert durations == {na: run_files_facts.NO_DURATIONS}
    assert x["scope"]["reach_reask"]["lookup_detail"] == {na: run_files_facts.NO_LOOKUP}
    # The settings rows stay as written; the comparable sizes are their own key.
    assert x["role_tools_chars"] == {"design": 700}
    assert "role_tools_chars" not in x["role_settings"][1]
    old: dict[str, Any] = {
        "role_settings": [{"role": "old", "tool_definition_chars": 900}],
        "profile": {"design": {"tool_definition_chars": 900}},
    }
    run_files_facts.add(old, x_dir, [], None)
    assert old["profile"]["design"]["role_tools_chars"] == {na: run_files_facts.NO_ROLE_TOOLS}
    assert old["role_tools_chars"] == {na: run_files_facts.NO_ROLE_TOOLS}
    # In process the story's cost is the profile's own figure, with its source.
    inproc = _x()
    inproc["profile"]["roles"] = {
        "developer_children": {"stories": {"S-2": {"cost_usd": 1.5, "cost_source": "calls"}}}
    }
    run_files_facts.add(inproc, x_dir, [], _price)
    assert inproc["stories"][1]["cost_usd"] == 1.5
    assert inproc["stories"][1]["cost_source"] == "calls"
    assert inproc["stories"][1]["tokens"] == {na: run_files_facts.NO_AGENTS}
    assert inproc["stories"][0]["cost_usd"] == {na: run_files_facts.NO_AGENTS}
    # Outputs without a failure record are not read as no failure.
    _write(x_dir / "agents" / "child-S-1-1" / "output.json", {"ok": False, "failure": "x"})
    x = _x()
    run_files_facts.add(x, x_dir, [], None)
    assert x["failures"] == {na: run_files_facts.NO_FAILURE_RECORD}
    assert x["stories"][0]["cost_usd"] == {na: run_files_facts.NO_STORY_SESSION}
    # A block the dump does not hold is not invented, and nothing raises on other shapes.
    bare: dict[str, Any] = {"stories": None, "trace": None, "scope": None, "profile": None}
    run_files_facts.add(bare, x_dir, None, None)
    assert bare["trace"] is None and bare["scope"] is None and bare["stories"] is None
    run_files_facts.add({"stories": "x", "role_settings": 3}, tmp_path / "nowhere", None, None)


def test_the_design_profile_reads_the_design_roles_own_tools(tmp_path: Path) -> None:
    x = _x()
    run_files_facts.add(x, _run(tmp_path), _events(), _price)
    assert x["profile"]["design"]["role_tools_chars"] == 700


def test_the_dump_calls_the_reader_once() -> None:
    source = inspect.getsource(flow_facts)
    assert source.count("run_files_facts.add(") == 1
    assert "run_files_facts" in flow_facts.__dict__


class _Tool:
    def __init__(self, name: str, size: int) -> None:
        self.tool_name = name
        self.tool_spec = {"name": name, "description": "d" * size}


class StructuredOutputTool(_Tool):
    """Named as the library's output tool is: the recorder tells it by its class name."""


class _Registry:
    def __init__(self, tools: list[_Tool], dynamic: list[_Tool]) -> None:
        self._tools = tools
        self.dynamic_tools = {t.tool_name: t for t in dynamic}

    def get_all_tool_specs(self) -> list[dict[str, Any]]:
        return [t.tool_spec for t in self._tools]


class _Agent:
    def __init__(self, tools: list[_Tool], dynamic: list[_Tool]) -> None:
        self.tool_registry = _Registry(tools, dynamic)


def test_an_agents_own_tools_are_sized_without_its_output_tool() -> None:
    read, shell = _Tool("search_code", 100), _Tool("sandbox_shell", 50)
    sketch, details = StructuredOutputTool("DesignSketch", 400), StructuredOutputTool("Details", 90)
    vended = _Tool("vended_tool", 30)  # dynamic, and not an output tool: it is the role's own
    own = sum(len(json.dumps(t.tool_spec)) for t in (read, shell, vended))
    first = _Agent([read, shell, vended, sketch], [vended, sketch])
    second = _Agent([read, shell, vended, details], [vended, details])
    assert role_settings.role_tools_chars(first) == own
    assert role_settings.role_tools_chars(second) == own
    # The figure it stands beside is not comparable: each holds its own first output tool.
    assert role_settings.held_tool_fields(first)[1] != role_settings.held_tool_fields(second)[1]
    assert role_settings.role_tools_chars(_Agent([read], [])) == len(json.dumps(read.tool_spec))
    assert role_settings.role_tools_chars(None) is None
    assert role_settings.TOOL_FIELDS[-1] == "role_tools_chars"
    source = inspect.getsource(role_settings.RoleSettingsRecorder)
    assert '"role_tools_chars": role_tools_chars(' in source
