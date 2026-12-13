"""The design role can read the run's working copy through `source_read`, off by default.

`source_read(path, start_line=1, max_lines=400)` returns one file of the working copy, line-numbered
and bounded, and refuses - as `error:` text - a path outside the working copy, a directory, a binary
file and the run's furniture. The Architect (and its segment agents) hold it only when
`design_source_read` is on and the run has a workspace; the Guardrail then admits it and exempts it
from the path check, and the prompt gains one section. Off, nothing changes.
"""

from pathlib import Path
from typing import Any

from strands import tool as strands_tool
from strands.hooks import BeforeToolCallEvent

from autonomous_agent import project_config
from autonomous_agent.config import Settings
from autonomous_agent.grounding.source_read import (
    MAX_CHARS,
    MAX_LINES,
    SOURCE_READ_SECTION,
    SOURCE_READ_TOOL,
    build_source_read_tool,
)
from autonomous_agent.guardrails.hooks import Guardrail
from autonomous_agent.ledger import new_run
from autonomous_agent.roles.factory import build_roles

_STORE = ["list_repositories", "search_code", "get_component", "trace_dependencies"]


def _workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    (root / "billing-service" / "src").mkdir(parents=True)
    (root / "billing-service" / "src" / "Invoice.java").write_text(
        "".join(f"line {n}\n" for n in range(1, 11)), encoding="utf-8"
    )
    (root / "scratch" / "orders" / "src").mkdir(parents=True)
    (root / "scratch" / "orders" / "src" / "Order.java").write_text(
        "class Order {}\n", encoding="utf-8"
    )
    return root


def _read(root: Path, **kwargs: Any) -> Any:
    return build_source_read_tool(root, **kwargs)


# --- the tool --------------------------------------------------------------------------------------


def test_it_returns_one_file_line_numbered(tmp_path: Path) -> None:
    read = _read(_workspace(tmp_path))
    assert read.tool_name == SOURCE_READ_TOOL == "source_read"
    text = read(path="billing-service/src/Invoice.java")
    lines = text.splitlines()
    assert lines[0].split("\t") == ["     1", "line 1"]
    assert lines[9].split("\t") == ["    10", "line 10"]
    assert len(lines) == 10
    # A clone is read by its path under the working copy, and by its repository-first path.
    assert "class Order {}" in read(path="scratch/orders/src/Order.java")
    assert "class Order {}" in read(path="orders/src/Order.java")


def test_it_is_bounded_in_lines(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    read = _read(root)
    text = read(path="billing-service/src/Invoice.java", start_line=4, max_lines=3)
    lines = text.splitlines()
    assert [line.split("\t")[1] for line in lines[:3]] == ["line 4", "line 5", "line 6"]
    assert lines[0].startswith("     4\t")
    # The closing note says where the rest starts.
    assert "start_line=7" in lines[-1] and "10" in lines[-1]
    # The default is the cap, and a larger request is held to it.
    (root / "long.txt").write_text("x\n" * (MAX_LINES + 50), encoding="utf-8")
    assert MAX_LINES == 400
    for asked in ({}, {"max_lines": MAX_LINES * 10}):
        body = [ln for ln in read(path="long.txt", **asked).splitlines() if ln.endswith("\tx")]
        assert len(body) == MAX_LINES
    # A start past the end, or a start below 1, is said and not raised.
    assert read(path="long.txt", start_line=10_000).startswith("error:")
    assert read(path="long.txt", start_line=0).startswith("error:")


def test_it_is_bounded_in_characters(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    (root / "wide.txt").write_text(("y" * 999 + "\n") * 200, encoding="utf-8")
    text = _read(root)(path="wide.txt")
    assert len(text) <= MAX_CHARS + 400
    handed = [ln for ln in text.splitlines() if ln.endswith("y")]
    assert 0 < len(handed) < 200
    assert f"start_line={len(handed) + 1}" in text
    # One line longer than the whole bound is cut, and the read still moves on.
    (root / "one.txt").write_text("z" * (MAX_CHARS * 2) + "\nnext\n", encoding="utf-8")
    one = _read(root)(path="one.txt")
    assert len(one) < MAX_CHARS and "[+" in one.splitlines()[0]
    assert one.splitlines()[1].split("\t") == ["     2", "next"]


def test_it_refuses_a_path_outside_the_working_copy(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    (tmp_path / "secret.txt").write_text("secret\n", encoding="utf-8")
    (root / "link.txt").symlink_to(tmp_path / "secret.txt")
    read = _read(root)
    for path in (
        "../secret.txt",
        "billing-service/../../secret.txt",
        str(tmp_path / "secret.txt"),
        "link.txt",
        "",
    ):
        answer = read(path=path)
        assert answer.startswith("error:"), path
        assert "secret\n" not in answer
    # An absolute path inside the working copy is the file it names.
    assert "line 1" in read(path=str(root / "billing-service" / "src" / "Invoice.java"))
    assert read(path="billing-service/src/Absent.java").startswith("error:")


def test_it_refuses_a_directory_and_a_binary_file(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    (root / "billing-service" / "logo.png").write_bytes(b"\x89PNG\r\n\x00\x00\x01binary")
    read = _read(root)
    directory = read(path="billing-service/src")
    assert directory.startswith("error:") and "directory" in directory
    binary = read(path="billing-service/logo.png")
    assert binary.startswith("error:") and "binary" in binary


def test_it_refuses_run_furniture(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    shared = root / "handover"
    furniture = {
        ".aa/state.json": "{state}",
        "billing-service/.aa/notes.md": "session notes",
        "billing-service/target/classes/Invoice.txt": "compiled text",
        "scratch/orders/.git/config": "[core] bare",
        ".parity-scratch/tree.txt": "a copied tree",
        "handover/requirements.md": "a shared page",
    }
    for relative, text in furniture.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    read = _read(root, build_output_dirs=("target",), excluded=(shared,))
    for relative, text in furniture.items():
        answer = read(path=relative)
        assert answer.startswith("error:"), relative
        assert text not in answer
    # A directory name that is build output for another toolchain is source here.
    (root / "billing-service" / "build").mkdir()
    (root / "billing-service" / "build" / "Step.java").write_text("step\n", encoding="utf-8")
    assert "step" in read(path="billing-service/build/Step.java")


# --- the role --------------------------------------------------------------------------------------


def _tool(name: str) -> Any:
    @strands_tool(name=name, description=f"{name}: what it does.")
    def _impl(query: str) -> str:
        return "ok"

    return _impl


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            **env,
        }
    )


def _roles(tmp_path: Path, *, ledger: bool = True, **env: str) -> tuple[Any, Any]:
    settings = _settings(tmp_path, **env)
    led = new_run(settings, "r1") if ledger else None
    roles = build_roles(
        settings,
        lorekeeper_tools=[_tool(name) for name in _STORE],
        ledger=led,
        require_sandbox=False,
    )
    return roles, led


def _held(agent: Any) -> list[str]:
    return list(agent.tool_registry.registry)


def _guardrail_of(agent: Any) -> Guardrail:
    entries = agent.hooks._registered_callbacks.get(BeforeToolCallEvent, [])
    guards = [
        provider
        for entry in entries
        if isinstance(provider := getattr(entry.callback, "__self__", None), Guardrail)
    ]
    assert len(guards) == 1, guards
    return guards[0]


_ON = {"AA_DESIGN_SOURCE_READ": "1"}


def test_the_architect_holds_it_only_when_the_setting_is_on(tmp_path: Path) -> None:
    off, _ = _roles(tmp_path / "off")
    on, ledger = _roles(tmp_path / "on", **_ON)
    assert Settings.from_env({"LOREKEEPER_PYTHON": "/x"}).design_source_read is False
    assert SOURCE_READ_TOOL not in _held(off.architect_design)
    assert SOURCE_READ_TOOL not in _held(off.architect_segment_factory(1))
    # On: the tool is the last one, so every tool before it keeps its place.
    assert _held(on.architect_design) == [*_held(off.architect_design), SOURCE_READ_TOOL]
    assert _held(on.architect_segment_factory(1)) == _held(on.architect_design)
    # For the Architect only.
    for other in (on.business, on.developer):
        assert SOURCE_READ_TOOL not in _held(other)
        assert SOURCE_READ_TOOL not in _guardrail_of(other).allowed_tools
    # It reads the run's workspace.
    workspace = Path(ledger["workspace"])
    (workspace / "Invoice.java").write_text("class Invoice {}\n", encoding="utf-8")
    held = on.architect_design.tool_registry.registry[SOURCE_READ_TOOL]
    assert "class Invoice {}" in held(path="Invoice.java")
    (Path(ledger["shared"]) / "page.md").write_text("page\n", encoding="utf-8")
    assert held(path=str(Path(ledger["shared"]) / "page.md")).startswith("error:")


def test_no_workspace_no_tool(tmp_path: Path) -> None:
    roles, _ = _roles(tmp_path, ledger=False, **_ON)
    assert SOURCE_READ_TOOL not in _held(roles.architect_design)
    assert SOURCE_READ_TOOL not in _guardrail_of(roles.architect_design).allowed_tools
    assert SOURCE_READ_SECTION.strip() not in roles.architect_design.system_prompt


def test_the_guardrail_lists_it_as_a_read_only_tool(tmp_path: Path) -> None:
    off, _ = _roles(tmp_path / "off")
    on, _ = _roles(tmp_path / "on", **_ON)
    guard_off, guard_on = _guardrail_of(off.architect_design), _guardrail_of(on.architect_design)
    assert guard_on.allowed_tools == guard_off.allowed_tools | {SOURCE_READ_TOOL}
    assert guard_on.read_only_tools == guard_off.read_only_tools | {SOURCE_READ_TOOL}
    # The role keeps no workspace: the tool confines itself, and its path is not refused.
    assert guard_on.workspace is None
    arguments = {"path": "billing-service/src/Invoice.java", "start_line": 1}
    assert guard_on.check_call(SOURCE_READ_TOOL, dict(arguments)) == arguments
    segment = _guardrail_of(on.architect_segment_factory(2))
    assert SOURCE_READ_TOOL in segment.allowed_tools & segment.read_only_tools


def test_the_prompt_gains_one_section_only_when_the_tool_is_held(tmp_path: Path) -> None:
    off, _ = _roles(tmp_path / "off")
    on, _ = _roles(tmp_path / "on", **_ON)
    section = SOURCE_READ_SECTION.strip()
    assert SOURCE_READ_TOOL in section and "\n" not in section
    prompt_off, prompt_on = off.architect_design.system_prompt, on.architect_design.system_prompt
    assert SOURCE_READ_TOOL not in prompt_off
    assert prompt_on.count(section) == 1
    assert prompt_on.replace(f"\n\n{section}", "", 1) == prompt_off
    # The other roles' prompts are the same either way.
    assert on.business.system_prompt == off.business.system_prompt
    assert on.developer.system_prompt == off.developer.system_prompt
    # Beside distributed research, both sections stand.
    both, _ = _roles(tmp_path / "both", AA_DISTRIBUTED_RESEARCH="1", **_ON)
    research, _ = _roles(tmp_path / "research", AA_DISTRIBUTED_RESEARCH="1")
    assert both.architect_design.system_prompt.replace(f"\n\n{section}", "", 1) == (
        research.architect_design.system_prompt
    )


def test_the_name_is_an_approved_tool_of_the_architect_alone() -> None:
    agents = project_config.default("agents")
    assert [name for name, table in agents.items() if SOURCE_READ_TOOL in table["tools"]] == [
        "architect_design"
    ]
