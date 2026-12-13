"""Agents are configuration: `[agents.<name>]` and `[mcp_servers.lorekeeper]` of the project
file feed the factory's prompts, tool lists and withheld lists and the Lorekeeper server's launch.

The golden file `golden/project_config_prompts.json` holds the sha256 and length of every assembled
system prompt over the grid below. Running this module as a script
(`python tests/unit/test_project_config_agents.py`) rewrites it.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import project_config
from autonomous_agent.config import Settings
from autonomous_agent.grounding import lorekeeper
from autonomous_agent.ledger import new_run
from autonomous_agent.nodes import test_preflight as preflight
from autonomous_agent.roles import factory
from autonomous_agent.toolchain import MAVEN, NODE

GOLDEN = Path(__file__).resolve().parent / "golden" / "project_config_prompts.json"
TOOLCHAINS = {"maven": MAVEN, "node": NODE}


def _settings(tmp_path: Path, **extra: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_FAN_OUT_DEVELOPERS": "0",
            **extra,
        }
    )


def piece_prompts() -> dict[str, str]:
    """Every assembled prompt piece over toolchain x implement_code x multirepo x research x assignment."""
    out: dict[str, str] = {}
    sections = {
        "business": {"off": "", "on": factory._business_research_section()},
        "architect_design": {"off": "", "on": factory._architect_research_section()},
        "developer": {"off": ""},
    }
    for role, by_research in sections.items():
        for research, between in by_research.items():
            for name, toolchain in (("none", None), *TOOLCHAINS.items()):
                out[f"authoring/{role}/research-{research}/{name}"] = factory._authoring_prompt(
                    role, between=between, toolchain=toolchain
                )
    for name, toolchain in (("none", None), *TOOLCHAINS.items()):
        out[f"child_authoring/{name}"] = factory._child_authoring_prompt(toolchain)
    grid = itertools.product(
        (False, True),
        (False, True),
        (None, "S-1"),
        TOOLCHAINS.items(),
        (None, "/estate/bare"),
        (None, "/home/agent/.m2"),
    )
    for implement, shell, story, (name, toolchain), estate, dependency in grid:
        key = (
            f"run_section/implement-{implement}/shell-{shell}/story-{story}/{name}/"
            f"estate-{estate is not None}/dependency-{dependency is not None}"
        )
        out[key] = factory._developer_run_section(
            Path("/workspace"),
            implement,
            shell=shell,  # nosec B604 - a flag of the prompt builder, starts no process
            story=story,
            toolchain=toolchain,
            estate_source=estate,
            dependency_path=dependency,
        )
    out["story_section/S-1"] = factory._developer_story_section("S-1")
    for name, toolchain in TOOLCHAINS.items():
        for multirepo in (False, True):
            out[f"integration/{name}/multirepo-{multirepo}"] = factory.integration_brief(
                toolchain=toolchain, multirepo=multirepo
            )
        out[f"integration/{name}/bounds-5-1200"] = factory.integration_brief(5, toolchain, 1200)
        out[f"preflight/{name}"] = preflight.preflight_prompt(toolchain)
        out[f"preflight_task/{name}"] = preflight.preflight_task(toolchain)
    out["research/architect"] = factory.load_prompt(factory.RESEARCH_PROMPT)
    out["research/business"] = factory.load_prompt(factory.BUSINESS_RESEARCH_PROMPT)
    out["research_section/architect"] = factory._architect_research_section()
    out["research_section/business"] = factory._business_research_section()
    return out


def built_prompts(tmp_path: Path) -> dict[str, str]:
    """The system prompts of the agents `build_roles` hands out, plan-only and implementing."""
    out: dict[str, str] = {}
    for implement in (False, True):
        for name in TOOLCHAINS:
            for research in ("0", "1"):
                settings = _settings(
                    tmp_path,
                    AA_IMPLEMENT_CODE="1" if implement else "0",
                    AA_TOOLCHAIN=name,
                    AA_DISTRIBUTED_RESEARCH=research,
                    AA_CONTAINED_ROLES="0",
                )
                ledger = new_run(settings, f"r-{implement}-{name}-{research}")
                roles = factory.build_roles(
                    settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False
                )
                tag = f"built/implement-{implement}/{name}/research-{research}"
                for role in ("business", "architect_design", "developer", "integration"):
                    agent = getattr(roles, role, None)
                    if agent is not None and getattr(agent, "system_prompt", None):
                        # The run's own directory is named in an implementing prompt.
                        out[f"{tag}/{role}"] = agent.system_prompt.replace(str(tmp_path), "<tmp>")
    return out


def all_prompts(tmp_path: Path) -> dict[str, str]:
    return {**piece_prompts(), **built_prompts(tmp_path)}


def digest(prompts: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        key: {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "chars": len(text)}
        for key, text in sorted(prompts.items())
    }


def test_assembled_prompts_are_byte_identical_to_the_golden(tmp_path: Path) -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    now = digest(all_prompts(tmp_path))
    assert sorted(now) == sorted(golden)
    changed = [key for key in golden if now[key] != golden[key]]
    assert changed == []


AGENTS = (
    "business",
    "architect_design",
    "developer",
    "developer_story",
    "developer_integration",
    "developer_test_preflight",
    "business_research",
    "architect_research",
)


def _operator(tmp_path: Path, text: str) -> dict[str, str]:
    path = tmp_path / "operator.toml"
    path.write_text(text, encoding="utf-8")
    return {"AA_CONFIG": str(path)}


def _tool(name: str) -> Any:
    """A registrable stand-in for one store tool, under the store's name."""
    from strands import tool

    def call(query: str = "") -> str:
        """Answer nothing."""
        return ""

    call.__name__ = name
    return tool(name=name)(call)


def _names(agent: Any) -> set[str]:
    return set(agent.tool_names)


def test_every_agent_table_names_an_existing_prompt_file() -> None:
    tables = project_config.default("agents")
    assert sorted(tables) == sorted(AGENTS)
    for name in AGENTS:
        table = tables[name]
        files = [value for key, value in table.items() if key.startswith("system_prompt_file")]
        assert files, name
        for relative in files:
            assert (project_config.PACKAGE_DIR / relative).is_file(), (name, relative)
        assert factory.agent_prompt(name, document={}) != ""
        assert isinstance(table["tools"], list) and table["tools"], name


def test_default_tables_equal_what_the_factory_builds_today() -> None:
    assert factory.CHILD_WITHHELD_TOOLS == frozenset(
        {"get_space_overview", "find_call_chain", "space_blast_radius", "get_document", "git_fetch"}
    )
    assert factory.CHILD_WITHHELD_PREFIXES == ("mcp__",)
    assert factory.ROLE_WITHHELD_TOOLS[factory.INTEGRATION_LABEL] == frozenset({"get_document"})
    assert factory.ROLE_WITHHELD_PREFIXES == {
        "business": ("mcp__",),
        "architect_design": ("mcp__",),
        factory.INTEGRATION_LABEL: ("mcp__",),
    }
    assert lorekeeper.LOREKEEPER_READ_TOOLS == frozenset(
        project_config.default("mcp_servers.lorekeeper.tools")
    )
    assert lorekeeper.IMPLEMENTER_TOOLS == frozenset(
        project_config.default("mcp_servers.lorekeeper.business_tools")
    )
    assert factory.RESEARCH_FAMILIES["business"][1] == lorekeeper.IMPLEMENTER_TOOLS
    assert factory.RESEARCH_FAMILIES["architect_design"][1] == lorekeeper.AUTHORITY_TOOLS


def test_tool_lists_and_withheld_lists_come_from_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = [_tool(name) for name in sorted(lorekeeper.LOREKEEPER_READ_TOOLS)]

    def build(run_id: str) -> Any:
        settings = _settings(tmp_path, AA_IMPLEMENT_CODE="1", AA_CONTAINED_ROLES="0")
        ledger = new_run(settings, run_id)
        return factory.build_roles(
            settings, lorekeeper_tools=store, ledger=ledger, require_sandbox=False
        )

    monkeypatch.setenv("AA_CONFIG", str(tmp_path / "absent.toml"))
    shipped = build("shipped")
    assert "search_code" in _names(shipped.business)
    assert "shared_write" in _names(shipped.architect_design)
    assert "trace_dependencies" in _names(shipped.integration)

    business = [t for t in project_config.default("agents.business.tools") if t != "search_code"]
    architect = [
        t for t in project_config.default("agents.architect_design.tools") if t != "shared_write"
    ]
    operator = _operator(
        tmp_path,
        f"[agents.business]\ntools = {json.dumps(business)}\n"
        f"[agents.architect_design]\ntools = {json.dumps(architect)}\n"
        '[agents.developer_integration]\nwithheld_tools = ["get_document", "trace_dependencies"]\n',
    )
    monkeypatch.setenv("AA_CONFIG", operator["AA_CONFIG"])
    changed = build("changed")

    assert _names(shipped.business) - _names(changed.business) == {"search_code"}
    assert _names(shipped.architect_design) - _names(changed.architect_design) == {"shared_write"}
    assert _names(shipped.integration) - _names(changed.integration) == {"trace_dependencies"}
    assert _names(shipped.developer) == _names(changed.developer)


def test_child_withheld_lists_follow_the_table(tmp_path: Path) -> None:
    tools = [_tool("search_code"), _tool("get_component"), _tool("mcp__x__y")]
    held, withheld = factory.child_tools(tools, document={})
    assert [t.tool_name for t in held] == ["search_code", "get_component"]
    assert withheld == ["mcp__x__y"]
    document = {
        "agents": {"developer_story": {"withheld_tools": ["search_code"], "withheld_prefixes": []}}
    }
    held, withheld = factory.child_tools(tools, document=document)
    assert [t.tool_name for t in held] == ["get_component", "mcp__x__y"]
    assert withheld == ["search_code"]


def test_soft_guardrails_come_from_the_table_unless_the_caller_passes_one() -> None:
    assert factory.agent_soft("business", None, document={}) is False
    assert factory.agent_soft("developer_story", None, document={}) is True
    document = {"agents": {"business": {"soft_guardrails": True}}}
    assert factory.agent_soft("business", None, document=document) is True
    assert factory.agent_soft("business", False, document=document) is False


def test_inline_system_prompt_wins_over_file(tmp_path: Path) -> None:
    other = tmp_path / "other.md"
    other.write_text("FROM A FILE\n", encoding="utf-8")
    by_file = {"agents": {"business": {"system_prompt_file": str(other)}}}
    assert factory.agent_prompt("business", document=by_file) == "FROM A FILE\n"
    inline = {"agents": {"business": {"system_prompt_file": str(other), "system_prompt": "INLINE"}}}
    assert factory.agent_prompt("business", document=inline) == "INLINE"
    assert factory.agent_prompt("business", document={}) == factory.load_prompt("business")
    node = factory.agent_prompt("developer_test_preflight", document={}, toolchain=NODE)
    maven = factory.agent_prompt("developer_test_preflight", document={}, toolchain=MAVEN)
    assert node != maven
    assert preflight.fill_preflight_slots(node, NODE) == preflight.NODE_TEST_PREFLIGHT_PROMPT
    assert preflight.fill_preflight_slots(maven, MAVEN) == preflight.TEST_PREFLIGHT_PROMPT


def test_an_operator_prompt_reaches_the_built_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    operator = _operator(
        tmp_path,
        '[agents.business]\nsystem_prompt = "You are a test double."\n'
        '[agents.developer_integration]\nsystem_prompt = "Brief {{shell_timeout_s}}."\n',
    )
    monkeypatch.setenv("AA_CONFIG", operator["AA_CONFIG"])
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="1", AA_CONTAINED_ROLES="0")
    roles = factory.build_roles(
        settings, lorekeeper_tools=[], ledger=new_run(settings, "inline"), require_sandbox=False
    )
    assert roles.business.system_prompt.startswith("You are a test double.\n\n")
    assert roles.integration is not None
    assert roles.integration.system_prompt == "Brief 3600."


def test_mcp_server_parameters_come_from_the_table(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    absent = {"AA_CONFIG": str(tmp_path / "absent.toml")}
    shipped = lorekeeper.lorekeeper_server_parameters(settings, {**absent, "LOREKEEPER_X": "1"})
    assert shipped.command == "/x"
    assert shipped.args == ["-m", "lorekeeper.cli", "serve"]
    assert shipped.env is not None and shipped.env["LOREKEEPER_X"] == "1"

    operator = _operator(
        tmp_path,
        '[mcp_servers.lorekeeper]\ncommand = "/opt/server"\nargs = ["serve", "--stdio"]\n'
        'env_prefixes = ["STORE_"]\n',
    )
    changed = lorekeeper.lorekeeper_server_parameters(
        settings, {**operator, "LOREKEEPER_X": "1", "STORE_Y": "2"}
    )
    assert changed.command == "/opt/server"
    assert changed.args == ["serve", "--stdio"]
    assert changed.env is not None
    assert "LOREKEEPER_X" not in changed.env and changed.env["STORE_Y"] == "2"
    assert lorekeeper.SERVER_ENV_PREFIXES == ("LOREKEEPER_", "AWS_")


def test_templates_are_package_data() -> None:
    from autonomous_agent import package_data

    listed = {path.name for path in package_data.runtime_data_files()}
    for table in project_config.default("agents").values():
        for key, value in table.items():
            if key.endswith("_file") or "_file_" in key:
                assert Path(value).name in listed, value


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        GOLDEN.write_text(
            json.dumps(digest(all_prompts(Path(directory))), indent=1) + "\n", encoding="utf-8"
        )
    print(f"wrote {GOLDEN}")
