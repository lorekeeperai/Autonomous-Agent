from pathlib import Path
from unittest.mock import Mock

from autonomous_agent.config import Settings
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.roles.gap import build_resolve_gap, format_options, resolve_gap_autonomous


def test_options_carry_all_three_choices() -> None:
    options = format_options("no retention window given", "keep 30 days", "make it configurable")
    assert options["gap"] == "no retention window given"
    assert options["options"][0]["id"] == "simplest_safest"
    assert options["options"][1]["id"] == "enhanced"
    assert options["options"][2]["id"] == "user_choice"
    assert "own" in options["options"][2]["label"]


def test_autonomous_mode_takes_the_simplest_and_safest_option() -> None:
    chosen = resolve_gap_autonomous("gap", "keep 30 days", "make it configurable")
    assert chosen == "keep 30 days"


def test_autonomous_mode_with_ledger_records_trace(tmp_path: Path) -> None:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    ledger = new_run(settings, "test-run")
    tool = build_resolve_gap("autonomous", ledger)

    result = tool("missing retention window", "keep 30 days", "make it configurable")

    assert result == "keep 30 days"
    trace = read_trace(ledger)
    assert len(trace) == 1
    assert trace[0]["node"] == "resolve_gap"
    assert trace[0]["mode"] == "autonomous"
    assert trace[0]["gap"] == "missing retention window"
    assert trace[0]["resolution"] == "keep 30 days"


def test_autonomous_mode_without_ledger_works() -> None:
    tool = build_resolve_gap("autonomous", ledger=None)
    result = tool("missing retention window", "keep 30 days", "make it configurable")
    assert result == "keep 30 days"


def test_interactive_mode_with_ledger_records_option_1(tmp_path: Path) -> None:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    ledger = new_run(settings, "test-run")
    tool = build_resolve_gap("interactive", ledger)

    mock_context = Mock()
    mock_context.interrupt.return_value = "1"

    result = tool(mock_context, "missing retention window", "keep 30 days", "make it configurable")

    assert result == "keep 30 days"
    trace = read_trace(ledger)
    assert len(trace) == 1
    assert trace[0]["node"] == "resolve_gap"
    assert trace[0]["mode"] == "interactive"
    assert trace[0]["gap"] == "missing retention window"
    assert trace[0]["resolution_type"] == "option_1_simplest_safest"
    assert trace[0]["resolution"] == "keep 30 days"


def test_interactive_mode_with_ledger_records_option_2(tmp_path: Path) -> None:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    ledger = new_run(settings, "test-run")
    tool = build_resolve_gap("interactive", ledger)

    mock_context = Mock()
    mock_context.interrupt.return_value = "2"

    result = tool(mock_context, "missing retention window", "keep 30 days", "make it configurable")

    assert result == "make it configurable"
    trace = read_trace(ledger)
    assert len(trace) == 1
    assert trace[0]["node"] == "resolve_gap"
    assert trace[0]["mode"] == "interactive"
    assert trace[0]["gap"] == "missing retention window"
    assert trace[0]["resolution_type"] == "option_2_enhanced"
    assert trace[0]["resolution"] == "make it configurable"


def test_interactive_mode_with_ledger_records_custom_resolution(tmp_path: Path) -> None:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    ledger = new_run(settings, "test-run")
    tool = build_resolve_gap("interactive", ledger)

    mock_context = Mock()
    mock_context.interrupt.return_value = "keep 90 days with auto-cleanup"

    result = tool(mock_context, "missing retention window", "keep 30 days", "make it configurable")

    assert result == "keep 90 days with auto-cleanup"
    trace = read_trace(ledger)
    assert len(trace) == 1
    assert trace[0]["node"] == "resolve_gap"
    assert trace[0]["mode"] == "interactive"
    assert trace[0]["gap"] == "missing retention window"
    assert trace[0]["resolution_type"] == "user_custom"
    assert trace[0]["resolution"] == "keep 90 days with auto-cleanup"


def test_interactive_mode_without_ledger_works() -> None:
    tool = build_resolve_gap("interactive", ledger=None)

    mock_context = Mock()
    mock_context.interrupt.return_value = "1"

    result = tool(mock_context, "missing retention window", "keep 30 days", "make it configurable")
    assert result == "keep 30 days"
