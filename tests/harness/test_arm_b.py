"""Arm B's invocation is the measurement instrument. These pin its argv and its environment.

The argv carries `--bare` plus `ARM_SETTINGS`: nothing of the operator's install reaches an arm.
`--bare` closes auto-memory, ancestor `CLAUDE.md` discovery, plugin sync, LSP and keychain reads
in one flag, and `ARM_SETTINGS` keeps the arm routed after the cut - hooks disabled, the Bedrock
environment and the model, explicitly. The arm runs with a per-trial `CLAUDE_CONFIG_DIR`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from autonomous_agent.containers import launch_env_of
from autonomous_agent.harness.abx_harness import (
    ARM_SETTINGS,
    DEFAULT_MODEL_ID,
    agent_arm_argv,
    arm_settings_document,
)


def _argv(**kw: object) -> list[str]:
    return agent_arm_argv(
        prompt="do the thing",
        worktree=Path("/tmp/wt"),
        mcp_config=Path("/tmp/mcp.json"),
        model="us.anthropic.claude-opus-5",
        **kw,  # type: ignore[arg-type]
    )


def test_the_argv_is_pinned_flag_for_flag(tmp_path: Path) -> None:
    """The whole instrument in one assertion, pinned as the full list.

    The two refusal flags (`--disable-slash-commands`, `--disallowedTools Skill Task`) make a
    skill invocation a recoverable denial; blanket `Bash` lets the agent run its own builds;
    `--bare` sits between `--strict-mcp-config` and `--settings`, so no settings source is
    inherited and `ARM_SETTINGS` carries the hook switch and the provider routing.
    """
    assert _argv() == [
        "-p",
        "do the thing",
        "--output-format",
        "stream-json",
        "--verbose",
        "--strict-mcp-config",
        "--bare",
        "--settings",
        ARM_SETTINGS,
        "--disable-slash-commands",
        "--disallowedTools",
        "Skill",
        "Task",
        "--permission-mode",
        "acceptEdits",
        "--add-dir",
        "/tmp/wt",
        "--allowedTools",
        "mcp__lorekeeper",
        "Bash",
        "--mcp-config",
        "/tmp/mcp.json",
        "--model",
        "us.anthropic.claude-opus-5",
    ]
    # `--bare` is the cut: `--setting-sources` stays absent because `--bare` covers more
    # (auto-memory, CLAUDE.md discovery, plugin sync, LSP, keychain).
    assert "--setting-sources" not in _argv(), "--bare is the cut, not a source list"
    assert _argv()[_argv().index("--settings") + 1] == ARM_SETTINGS


def test_the_argv_carries_bare_and_an_explicit_settings_document() -> None:
    """Nothing of the operator's install reaches an arm, and the document says so.

    `--bare` is one flag for five channels - auto-memory (**not** a hook, so `disableAllHooks`
    does not touch it), ancestor `CLAUDE.md` discovery, plugin sync, LSP and keychain reads. It
    sits before `--settings` because the settings document is what makes it safe: with the
    sources cut, an arm that was not handed its routing explicitly would not resolve a provider
    at all.
    """
    argv = _argv()
    assert "--bare" in argv
    i = argv.index("--settings")
    assert argv[i - 1] == "--bare", "the document must arrive with the cut, not after it"
    settings = json.loads(argv[i + 1])
    assert settings["disableAllHooks"] is True
    assert "CLAUDE_CODE_USE_BEDROCK" in settings["env"]


def test_the_settings_document_keeps_the_provider_routing() -> None:
    """The cut cannot silently unroute an arm.

    `CLAUDE_CODE_USE_BEDROCK`, `AWS_REGION` and the Fable model id live in the operator's own
    settings file, so removing the sources without replacing them would send a paid arm somewhere
    nobody chose - or nowhere. The document carries them explicitly, read from the process
    environment where set so an operator who moves region moves both arms with it.
    """
    settings = json.loads(ARM_SETTINGS)
    env = settings["env"]
    assert env["CLAUDE_CODE_USE_BEDROCK"] == os.environ.get("CLAUDE_CODE_USE_BEDROCK", "1")
    assert env["AWS_REGION"] == os.environ.get("AWS_REGION", "us-east-1")
    assert settings["model"] == DEFAULT_MODEL_ID
    assert settings["permissions"]["defaultMode"] == "acceptEdits", "matches --permission-mode"
    # Both branches of "read from the process environment where set", without a shell: the
    # defaults, and an operator who moved region.
    recorded = json.loads(arm_settings_document({}))["env"]
    assert recorded == {
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "AWS_REGION": "us-east-1",
        "ANTHROPIC_DEFAULT_FABLE_MODEL": DEFAULT_MODEL_ID,
    }
    moved = json.loads(arm_settings_document({"AWS_REGION": "eu-west-1"}))["env"]
    assert moved["AWS_REGION"] == "eu-west-1"
    assert moved["ANTHROPIC_DEFAULT_FABLE_MODEL"] == DEFAULT_MODEL_ID, "the rest still recorded"


def test_the_tool_grants_are_the_whole_server_and_a_whole_shell() -> None:
    """`mcp__lorekeeper` plus blanket `Bash` — and nothing else.

    Blanket `Bash` lets the agent run Maven to check its own change, at the cost of arbitrary
    commands inside the trial. No `Write`/`Edit`/`Read`: edits flow through
    `--permission-mode acceptEdits`.
    """
    allowed = _argv()[_argv().index("--allowedTools") + 1 :]
    assert allowed[: allowed.index("--mcp-config")] == ["mcp__lorekeeper", "Bash"]


def test_there_is_no_dollar_ceiling_since_the_alignment() -> None:
    """The argv carries no `--max-budget-usd`: the agent arms' only per-trial guard is the
    clock."""
    assert "--max-budget-usd" not in _argv()


def test_the_environment_is_built_from_the_allow_list_and_not_inherited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The container gets an environment **built from an allow-list**; the launch inherits nothing.

    The arm runs in a per-trial container, the launch passes **no** inherited environment, and
    the container's environment is the `-e` list `arm_container.container_env` builds: `HOME`,
    `PATH`, `LANG`, `JAVA_HOME`, `CLAUDE_CONFIG_DIR`, the Bedrock routing, the trial's credentials
    - and for arm B the Lorekeeper store keys. `test_contained_arms.py` pins the list key for key;
    this test keeps the posture readable beside the argv it belongs to. The allow-list lives in
    `arm_container`, not in a harness helper.
    """
    from types import SimpleNamespace

    from autonomous_agent.harness import abx_harness
    from autonomous_agent.harness.arm_container import container_env
    from autonomous_agent.harness.task import Task

    seen: dict[str, object] = {}
    creds = {"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret"}

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        seen["argv"] = argv
        seen.update(kwargs)
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    monkeypatch.setattr(abx_harness.processes, "run", fake_run)
    monkeypatch.setenv("AA_A_VARIABLE_OF_THE_OPERATORS", "inherited")
    abx_harness.run_agent_arm(
        Task(id="t", title="t", prompt="p", hypothesis="h"),
        tmp_path,
        tmp_path / "stream.jsonl",
        None,
        None,
        5,
        runtime="docker",
        credentials=creds,
        env={"AWS_REGION": "us-east-1"},
    )
    argv = seen["argv"]
    assert isinstance(argv, list) and argv[:2] == ["docker", "run"]
    env = launch_env_of(argv)
    # The container inherits nothing - the argv names the allow-list's keys
    # and no other; their values reach the runtime through its client's environment (`env=`),
    # never through the argument vector.
    named = [argv[i + 1].partition("=")[0] for i, tok in enumerate(argv) if tok == "-e"]
    assert sorted(named) == sorted(env), "the container gets the named variables and no other"
    assert "secret" not in argv and "AWS_SECRET_ACCESS_KEY=secret" not in argv
    client = seen["env"]
    assert isinstance(client, dict) and client["AWS_SECRET_ACCESS_KEY"] == "secret"
    assert env == container_env(credentials=creds, region="us-east-1", model_id=DEFAULT_MODEL_ID)
    assert "AA_A_VARIABLE_OF_THE_OPERATORS" not in env and "PWD" not in env
    assert not set(env) & (set(os.environ) - set(env)), "nothing of the shell leaks in"
    # The harness exposes no `arm_a_env` scrubbing helper.
    assert not hasattr(abx_harness, "arm_a_env"), "the scrubbing helper is deleted, not just unused"
