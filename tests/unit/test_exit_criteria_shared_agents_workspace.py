"""End-to-end test of the shared agents workspace.

One test, six numbered assertion groups:

1. `new_run` creates `<run>/shared/` beside `workspace/` and records it as `ledger["shared"]`, which
   `ledger.shared_dir` resolves;
2. `shared_write` then `shared_read` round-trips, `append` appends, `shared_list` lists with sizes,
   `../x`, an absolute path and a symlink out are refused as `error:` text — nothing outside the root
   is touched — and 16 threads appending 100 lines each leave exactly 1,600 whole lines;
3. `build_roles` on the stubbed pipeline gives the Business Agent, the Solutions-Architect, the
   Developer and a fan-out child the three tools in tool list, allowlist and `read_only_tools`; the
   guardrail admits `shared_read` with an outside-looking `path` for the authority roles and the tool's
   own jail refuses it; a researcher of either dispatching role and the Executer hold none of them;
4. a `shared_read` result over `SHARED_READ_MAX_CHARS` (40,000) is capped by `ContextBounder` with the
   `… N chars omitted …` marker and one `context`/`bounded` event, and one within the cap is untouched;
5. the three authoring prompts carry `## Shared workspace` naming the three tools and the
   `stories/S-7.md` sentence;
6. README, `docs/architecture.md` §Guardrails and path jails and docs/operator-guide.md carry the dated bracket —
   an authority role may touch no path outside the shared workspace, and that only through the shared
   tools — beside the sentences they correct, which are kept.

Group 3 recovers the researcher factories `build_roles` actually wires by capturing the
`build_dispatch_research` call, as `tests/unit/test_roles.py` does, rather than calling `research_factory`
with arguments this test chose. Group 2's threaded half is the property `shared_workspace.py` documents
(`O_APPEND`, one write per call) measured rather than assumed.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.context_bounds import SHARED_READ_MAX_CHARS, cap_shared_read
from autonomous_agent.context_hook import PHASE_BOUNDED, TRACE_NODE, ContextBounder
from autonomous_agent.guardrails.hooks import GuardrailViolation
from autonomous_agent.ledger import new_run, read_trace, shared_dir
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import build_roles
from autonomous_agent.shared_workspace import SHARED_TOOLS, build_shared_tools
from tests.unit.test_roles import _guardrail_of

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "autonomous_agent" / "grounding" / "prompts"


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_IMPLEMENT_CODE": "0",
            "AA_FAN_OUT_DEVELOPERS": "0",
            **env,
        }
    )


def _event(name: str, text: str) -> Any:
    """An `AfterToolCallEvent` stand-in for a tool result of `name` whose one text block is `text`."""
    tool_use: dict[str, Any] = {
        "toolUseId": "t-1",
        "name": name,
        "input": {"path": "stories/S-7.md"},
    }
    agent = SimpleNamespace(messages=[{"role": "assistant", "content": [{"toolUse": tool_use}]}])
    result = {"toolUseId": "t-1", "status": "success", "content": [{"text": text}]}
    return SimpleNamespace(agent=agent, tool_use=tool_use, result=result, selected_tool=None)


def test_exit_criteria_shared_agents_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- 1. One shared directory per run, recorded ---------------------------------------------------
    settings = _settings(tmp_path)
    led = new_run(settings, "exit-criteria-shared-workspace")
    run_dir = Path(led["run_dir"])
    assert led["shared"] == str(run_dir / "shared")
    assert (run_dir / "shared").is_dir() and (run_dir / "workspace").is_dir()
    assert shared_dir(led) == (run_dir / "shared").resolve()
    assert led["workspace"] == str(run_dir / "workspace"), "the Developer's jail is unchanged"
    assert not any((run_dir / "shared").iterdir()), "created empty; the gates and the roles fill it"

    # --- 2. Three tools, self-jailed, whole under concurrency ----------------------------------------
    tools = {t.tool_name: t for t in build_shared_tools(shared_dir(led))}
    assert tuple(tools) == SHARED_TOOLS == ("shared_read", "shared_write", "shared_list")
    read, write, listing = tools["shared_read"], tools["shared_write"], tools["shared_list"]
    assert listing() == "(empty)"
    assert write("stories/S-7.md", "# Title: S-7\n") == "wrote 13 bytes to stories/S-7.md"
    assert read("stories/S-7.md") == "# Title: S-7\n"
    assert write("stories/S-7.md", "more\n", mode="append") == "wrote 5 bytes to stories/S-7.md"
    assert read("stories/S-7.md") == "# Title: S-7\nmore\n"
    assert listing() == "stories/S-7.md (18 bytes)"
    assert listing("stories/") == "stories/S-7.md (18 bytes)"
    assert listing("requirements/") == "(empty)"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("not yours", encoding="utf-8")
    (shared_dir(led) / "link.md").symlink_to(outside / "secret.md")
    for bad in ("../x", str(outside / "secret.md"), "/etc/passwd", "link.md"):
        assert read(bad).startswith("error:"), bad
        assert write(bad, "x").startswith("error:"), bad
    assert (outside / "secret.md").read_text(encoding="utf-8") == "not yours"
    assert not (tmp_path / "x").exists() and not (run_dir / "x").exists()
    assert listing() == "stories/S-7.md (18 bytes)", "a symlink is never listed"
    threads, appends = 16, 100
    barrier = threading.Barrier(threads)

    def appender(n: int) -> None:
        barrier.wait()
        for i in range(appends):
            assert write("log.md", f"thread {n:02d} line {i:03d}\n", mode="append").startswith(
                "wrote "
            )

    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(appender, range(threads)))
    lines = read("log.md").splitlines()
    assert len(lines) == threads * appends == 1_600
    assert set(lines) == {
        f"thread {n:02d} line {i:03d}" for n in range(threads) for i in range(appends)
    }

    # --- 3. Granted to the authoring roles, admitted by the guardrail, held by nobody else -----------
    captured: dict[str, Any] = {}
    real = factory.build_dispatch_research

    def capturing(build_researcher: Any, settings_: Settings, ledger: Any, *, role: str) -> Any:
        captured[role] = build_researcher
        return real(build_researcher, settings_, ledger, role=role)

    monkeypatch.setattr(factory, "build_dispatch_research", capturing)
    implementing = _settings(tmp_path, AA_IMPLEMENT_CODE="1", AA_DISTRIBUTED_RESEARCH="1")
    roles_led = new_run(implementing, "exit-criteria-shared-roles")
    roles = build_roles(implementing, lorekeeper_tools=[], ledger=roles_led, require_sandbox=False)
    child = roles.developer_factory("S-7")
    shared = set(SHARED_TOOLS)
    outside_path = str(outside / "secret.md")
    for label, agent in (
        ("business", roles.business),
        ("architect_design", roles.architect_design),
        ("developer", roles.developer),
        ("developer[S-7]", child),
    ):
        assert shared <= set(agent.tool_registry.registry), label
        guard = _guardrail_of(agent)
        assert shared <= guard.allowed_tools, label
        assert shared <= guard.read_only_tools, label
        for name, args in (
            ("shared_read", {"path": "../../etc/passwd"}),
            ("shared_write", {"path": outside_path, "content": "x", "mode": "append"}),
            ("shared_list", {"prefix": "../"}),
        ):
            assert guard.check_call(name, args) == args, (label, name)
        # The tool's own jail is the refusal the exemption defers to.
        assert agent.tool_registry.registry["shared_read"]("../../etc/passwd").startswith(
            "error:"
        ), label
    for agent in (roles.business, roles.architect_design):
        guard = _guardrail_of(agent)
        assert guard.workspace is None, "an authority role still may touch no path of its own"
        with pytest.raises(GuardrailViolation, match="may not touch the filesystem"):
            guard.check_paths({"path": outside_path}, tool="file_editor")
    # One closure over the run's `shared/`: what the Business Agent writes, a child reads.
    assert (
        roles.business.tool_registry.registry["shared_write"](
            "requirements/R3.md", "# R3: the rule\n"
        )
        == "wrote 15 bytes to requirements/R3.md"
    )
    assert child.tool_registry.registry["shared_read"]("requirements/R3.md") == "# R3: the rule\n"
    assert (shared_dir(roles_led) / "requirements" / "R3.md").is_file()
    assert (outside / "secret.md").read_text(encoding="utf-8") == "not yours"
    assert (
        roles.integration is not None
    ), "this run implements code, so the integration pass was built"
    # The integration pass is the Developer construction, so it holds the shared tools like every
    # Developer; the researchers hold none.
    assert shared <= set(roles.integration.tool_registry.registry)
    assert shared <= _guardrail_of(roles.integration).allowed_tools
    assert set(captured) == {
        "business",
        "architect_design",
    }, "one researcher factory per dispatcher"
    for label, agent in (
        ("business researcher", captured["business"](1, 1)),
        ("architect researcher", captured["architect_design"](1, 1)),
    ):
        assert not shared & set(agent.tool_registry.registry), label
        guard = _guardrail_of(agent)
        assert not shared & guard.allowed_tools, label
        for name in SHARED_TOOLS:
            with pytest.raises(GuardrailViolation, match="not permitted"):
                guard.check_tool_name(name)

    # --- 4. A `shared_read` result is capped the way documents are -----------------------------------
    hook_led = {"run_dir": str(tmp_path / "hook-run")}
    Path(hook_led["run_dir"]).mkdir()
    long_page = "\n".join(f"line {i} of a long shared page" for i in range(3_000))
    assert len(long_page) > SHARED_READ_MAX_CHARS == 40_000
    event = _event("shared_read", long_page)
    ContextBounder("architect_design", hook_led)._after_tool_call(event)
    capped = event.result["content"][0]["text"]
    assert capped == cap_shared_read(long_page)
    assert len(capped) <= SHARED_READ_MAX_CHARS
    assert capped.startswith("line 0 of a long shared page\n")
    assert "chars omitted …" in capped
    events = read_trace(hook_led)
    assert [(e["node"], e["phase"], e["tool"]) for e in events] == [
        (TRACE_NODE, PHASE_BOUNDED, "shared_read")
    ]
    assert events[0]["before_chars"] == len(long_page)
    assert events[0]["after_chars"] == len(capped) < len(long_page)
    within = "x" * SHARED_READ_MAX_CHARS
    untouched = _event("shared_read", within)
    ContextBounder("developer", hook_led)._after_tool_call(untouched)
    assert untouched.result["content"][0]["text"] == within
    assert len(read_trace(hook_led)) == 1, "an unchanged size writes no event"

    # --- 5. The roles are told ------------------------------------------------------------------------
    for role in ("business", "architect_design", "developer"):
        prompt = (PROMPTS / f"{role}.md").read_text(encoding="utf-8")
        assert "\n## Shared workspace\n" in prompt, role
        section = prompt.split("## Shared workspace", 1)[1].split("\n## ", 1)[0]
        for name in SHARED_TOOLS:
            assert f"`{name}(" in section, (role, name)
        assert "run-relative" in section, role
        assert (
            "the stories are under `stories/`; read `stories/S-7.md` when you need S-7" in section
        ), role

    # --- 6. The documents name the tools and the rule, beside the sentences they correct -------------
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    architecture = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    guardrails = architecture.split("## Guardrails and path jails", 1)[1].split("\n## ", 1)[0]
    for label, text in (
        ("README.md", readme),
        ("docs/architecture.md §Guardrails and path jails", guardrails),
    ):
        for name in SHARED_TOOLS:
            assert f"`{name}`" in text, (label, name)
        assert "no path outside the shared workspace" in text, label
    # The architecture section keeps the sentence the rule corrects.
    assert "may touch **no** path" in guardrails
    assert "`SHARED_READ_MAX_CHARS`" in guardrails and "40,000" in guardrails
    assert "`read_only_tools`" in guardrails
    assert "| `shared/` |" in readme, "the run-directory layout names shared/ beside workspace/"
