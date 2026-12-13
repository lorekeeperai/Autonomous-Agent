"""End-to-end test of arm isolation - no prior knowledge injected.

One function, six numbered groups. The arm, the scan and the hook-free tests of the harness suite
hold the detail; this pins that the whole feature - the flags, the per-trial configuration root,
the scan, the journal field, the notice and the record - is in place at once.

`disableAllHooks` does not touch auto-memory (it is not a hook), and `permissions.deny` does not bind
the `Read` tool, so group (6) pins the record of what the instrument covers.

Hermetic: every stream and every worktree here is synthetic under `tmp_path`, in the harness's own
layout, which the scan's docstring records as classifying exactly the way the recorded corpus does.
The recorded runs themselves are swept through the one helper allowed to read them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.containers import launch_env_of
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import (
    ARM_PROVIDER_ENV,
    ARM_SETTINGS,
    DEFAULT_MODEL_ID,
    Trial,
    agent_arm_argv,
    arm_config_dir,
    arm_settings_document,
    auto_memory_dir,
    operator_memory_notice,
    remove_operator_memory,
)
from autonomous_agent.harness.abx_sections import TrialArtifacts, tools_table
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.arm_container import CONTAINER_CONFIG_DIR, container_env
from autonomous_agent.harness.arm_isolation import (
    CHANNEL_OPERATOR_MEMORY,
    CHANNEL_OWN_SESSION,
    CHANNELS,
    Reach,
    contaminating_calls,
    outside_reach,
    reach_cell,
)
from autonomous_agent.harness.task import Task

PROJECT = Path(__file__).resolve().parents[2]
SESSION = "7606d9df-b27b-4fb6-9b83-0a4ca5a37782"


def _init() -> str:
    return json.dumps({"type": "system", "subtype": "init", "session_id": SESSION})


def _call(name: str, **payload: object) -> str:
    """One `tool_use` block in the `--output-format stream-json` shape the arms record."""
    return json.dumps(
        {
            "type": "assistant",
            "message": {
                "content": [{"type": "tool_use", "id": "t1", "name": name, "input": payload}]
            },
        }
    )


def _run_tree(tmp_path: Path) -> tuple[Path, Path]:
    """`(run_dir, worktree)` in the harness's layout: `<repo>/<parent>/runs/<run id>/wt-a-1`.

    `joinpath` rather than `/ "runs"`: that shape is how a test reaches the real run directory. This
    tree is
    synthetic, and it has to carry the harness's segment names because the scan reads the run-tree
    marker off the stream's location instead of hard-coding it.
    """
    runs = tmp_path.joinpath("repo", "work", "runs")
    run_dir = runs / "smoketest-task-v1-21092026T0959"
    worktree = run_dir / "wt-a-1"
    worktree.mkdir(parents=True)
    return run_dir, worktree


def _slug(path: Path) -> str:
    """Claude Code's project slug: every non-alphanumeric character of the absolute path a dash."""
    return re.sub(r"[^A-Za-z0-9]", "-", str(path))


def _artifacts(arm: str, trial: int, reach: int | None, usage: dict[str, Any] | None) -> Any:
    """One row of the artifacts table, every absent field absent."""
    return TrialArtifacts(
        arm=arm,
        trial=trial,
        status="ok",
        worktree_name=None,
        worktree_path=None,
        worktree_state="not kept",
        patch_path=None,
        patch_bytes=None,
        files_changed=None,
        tools_record_path=None,
        tool_usage=dict(usage or {}),
        outside_reach=reach,
    )


def _stub_claude(monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any]) -> None:
    """A stand-in `claude`: records the keyword arguments and answers like a clean, empty run."""

    def fake_run(argv: list[str], **kwargs: Any) -> SimpleNamespace:
        seen["argv"] = argv
        seen.update(kwargs)
        return SimpleNamespace(stdout=_init(), stderr="", returncode=0)

    monkeypatch.setattr(abx_harness.processes, "run", fake_run)


def test_exit_criteria_arm_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # (1) both argvs carry `--bare` and a settings document naming the Bedrock environment and the
    # model, and arm A still differs from arm B only in the Lorekeeper-only elements.
    arm_a = agent_arm_argv(prompt="p", worktree=tmp_path, mcp_config=None, model="m")
    arm_b = agent_arm_argv(
        prompt="p", worktree=tmp_path, mcp_config=tmp_path / "mcp.json", model="m"
    )
    for argv in (arm_a, arm_b):
        assert "--bare" in argv
        assert argv.index("--bare") < argv.index("--settings"), "the document makes the cut safe"
        assert argv[argv.index("--settings") + 1] == ARM_SETTINGS
        assert "--setting-sources" not in argv
    assert not hasattr(abx_harness, "HOOKS_OFF_SETTINGS"), "removed, not aliased"
    settings = json.loads(ARM_SETTINGS)
    assert settings["disableAllHooks"] is True
    assert settings["model"] == DEFAULT_MODEL_ID
    assert settings["permissions"]["defaultMode"] == "acceptEdits"
    assert (
        set(settings["env"])
        == set(ARM_PROVIDER_ENV)
        >= {
            "CLAUDE_CODE_USE_BEDROCK",
            "AWS_REGION",
            "ANTHROPIC_DEFAULT_FABLE_MODEL",
        }
    )
    assert all(settings["env"].values()), "routing is what makes the cut safe; none may be empty"
    # Pure and readable without a shell: the fallbacks are the recorded ones, an operator who moved
    # moves both arms with her.
    assert json.loads(arm_settings_document({}))["env"] == dict(ARM_PROVIDER_ENV)
    moved = json.loads(arm_settings_document({"AWS_REGION": "eu-west-1"}))["env"]
    assert moved["AWS_REGION"] == "eu-west-1"
    assert moved["ANTHROPIC_DEFAULT_FABLE_MODEL"] == DEFAULT_MODEL_ID
    # "A is B minus the Lorekeeper-only elements" - so both isolation elements are on both arms and
    # `B ÷ A` still measures the grounding.
    index = arm_b.index("--mcp-config")
    deny = arm_a.index("--disallowedTools")
    assert arm_a[deny + 1 : deny + 4] == ["Skill", "Task", "mcp__lorekeeper"]
    assert arm_b[:index] + arm_b[index + 2 :] == arm_a[: deny + 3] + arm_a[deny + 4 :]

    # (2) `run_agent_arm` passes a `CLAUDE_CONFIG_DIR` under the run directory, and nothing else of
    # the environment moves.
    # The arm runs in a per-trial container, the launch passes no `cwd`, and the container's
    # environment is the allow-list `arm_container.container_env` builds. The per-trial directory is
    # the bind mount at the container's `CLAUDE_CONFIG_DIR`; the runtime and the credentials are
    # injected so this stays hermetic. The contained-arms tests pin the rest.
    run_dir, worktree = _run_tree(tmp_path)
    seen: dict[str, Any] = {}
    _stub_claude(monkeypatch, seen)
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    contained: dict[str, Any] = {
        "runtime": "docker",
        "credentials": {"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret"},
        "env": {},
    }
    abx_harness.run_agent_arm(
        task, worktree, run_dir / "stream-a-1.jsonl", None, None, 5, **contained
    )
    config = arm_config_dir(worktree)
    assert config == run_dir / "claude-config-a-1" and config.is_dir()
    # The argv **names** the container's variables and the runtime's client is started with the
    # harness's environment plus exactly their values (`run_launch`); what the *container* receives
    # is the allow-list alone.
    assert "cwd" not in seen, "the launch inherits nothing of the shell"
    launch = seen["argv"]
    named = [launch[i + 1].partition("=")[0] for i, tok in enumerate(launch) if tok == "-e"]
    assert sorted(named) == sorted(launch_env_of(launch)), "the allow-list's names"
    assert "secret" not in launch and seen["env"]["AWS_SECRET_ACCESS_KEY"] == "secret"
    binds = [launch[i + 1] for i, tok in enumerate(launch) if tok == "-v"]
    assert f"{config}:{CONTAINER_CONFIG_DIR}" in binds, "the per-trial root is the mount"
    passed = launch_env_of(launch)
    assert passed == container_env(
        credentials=contained["credentials"],
        region=ARM_PROVIDER_ENV["AWS_REGION"],
        model_id=DEFAULT_MODEL_ID,
    ), "the allow-list, and nothing of the operator's environment"
    assert passed["CLAUDE_CONFIG_DIR"] == CONTAINER_CONFIG_DIR

    # (3) the scan names the operator-memory channel, says nothing about a stream that stayed
    # inside, and never raises on a torn one.
    memory = tmp_path.joinpath("home", ".claude", "projects", "-tmp-corpus", "memory")
    notes = memory / "train-ticket-multi-company-constraints.md"
    contaminated = run_dir / "stream-a-2.jsonl"
    contaminated.write_text(
        "\n".join(
            [
                _init(),
                _call("Read", file_path=str(notes)),
                _call("Read", file_path=str(notes)),
                _call("Read", file_path=str(worktree / "pom.xml")),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    reaches = outside_reach(contaminated, worktree)
    assert reaches == (Reach(CHANNEL_OPERATOR_MEMORY, str(notes), 2),)
    assert CHANNELS[CHANNEL_OPERATOR_MEMORY].contaminating is True
    assert CHANNELS[CHANNEL_OWN_SESSION].contaminating is False, "benign, and excluded"
    assert contaminating_calls(reaches) == 2, "the worktree's own pom.xml is not a reach"
    clean = run_dir / "stream-a-3.jsonl"
    clean.write_text(
        "\n".join([_init(), _call("Bash", command=f"cd {worktree} && mvn -o test")]) + "\n",
        encoding="utf-8",
    )
    assert outside_reach(clean, worktree) == ()
    torn = run_dir / "stream-a-4.jsonl"
    torn.write_text(
        "\n".join(
            [
                _init(),
                json.dumps(
                    {"type": "assistant", "message": {"content": "I will start by recalling"}}
                ),
                "not json at all",
                _call("Read", file_path=str(notes)),
                '{"type":"assistant","message":{"content":[{"type":"tool_use","id":"t2","na',
            ]
        ),
        encoding="utf-8",
    )
    assert outside_reach(torn, worktree) == (Reach(CHANNEL_OPERATOR_MEMORY, str(notes), 1),)
    assert outside_reach(run_dir / "stream-a-9.jsonl", worktree) == (), "absent is not a raise"

    # (4) the count rides on the trial, is rendered per arm, and marks the trial the way a hook
    # injection does - `None` staying *not recorded*, never a claimed zero.
    t = Trial(task_id="t", arm="a", trial=2, status="ok", metrics=Metrics())
    assert (
        Trial(task_id="t", arm="x", trial=1, status="ok", metrics=Metrics()).outside_reach is None
    )
    abx_harness._record_outside_reach(t, contaminated, worktree)
    assert t.outside_reach == 2
    assert t.status == "error" and CHANNEL_OPERATOR_MEMORY in t.reason
    assert Trial.from_dict(t.as_dict()).outside_reach == 2
    assert (
        Trial.from_dict(
            {k: v for k, v in t.as_dict().items() if k != "outside_reach"}
        ).outside_reach
        is None
    )
    timed_out = Trial(
        task_id="t", arm="a", trial=3, status="timeout", reason="exceeded 5s", metrics=Metrics()
    )
    abx_harness._record_outside_reach(timed_out, contaminated, worktree)
    assert timed_out.status == "timeout", "a failed trial keeps its status and gains the fact"
    assert "exceeded 5s" in timed_out.reason and "outside its worktree" in timed_out.reason
    benign = Trial(task_id="t", arm="b", trial=1, status="ok", metrics=Metrics())
    abx_harness._record_outside_reach(benign, clean, worktree)
    assert benign.outside_reach == 0 and benign.status == "ok"
    rows = tools_table(
        [
            _artifacts("a", 2, 2, {"by_tool": {"Read": 191}, "hook_injections": 0}),
            _artifacts("x", 1, None, None),
        ]
    )
    assert rows[0].endswith("| Lorekeeper first? | hooks | outside reach |")
    assert rows[2].endswith("| 2 outside |"), "beside hooks, per arm"
    assert rows[3].endswith("| not recorded |"), "arm X is in-process: no transcript to scan"
    assert reach_cell(2) == "2 outside"
    assert reach_cell(None) == "not recorded" and reach_cell(0) == "none"

    # (5) the operator's own stores are still handled before launch, and the notice names the
    # auto-memory directory that was withheld - present or absent, reported and never deleted.
    main = tmp_path / "corpus" / "train-ticket"
    (main / ".git" / "worktrees" / worktree.name).mkdir(parents=True)
    (main / ".remember").mkdir()
    (worktree / ".git").write_text(
        f"gitdir: {main / '.git' / 'worktrees' / worktree.name}\n", encoding="utf-8"
    )
    (worktree / ".remember").mkdir()
    with monkeypatch.context() as m:
        m.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "operator-claude"))
        auto = auto_memory_dir(main)
        assert auto.parent.name == _slug(main), "the slug is the main checkout's path"
        absent = operator_memory_notice(worktree)
        assert f"auto-memory at {auto}: absent, not handed over" in absent
        auto.mkdir(parents=True)
        present = operator_memory_notice(worktree)
        assert f"auto-memory at {auto}: present, not handed over" in present
        assert str(main / ".remember") in present and "present, unreachable" in present
        abx_harness.run_agent_arm(
            task, worktree, run_dir / "stream-a-5.jsonl", None, None, 5, **contained
        )
    assert remove_operator_memory(worktree) is False, "run_agent_arm removed it before launch"
    assert not (worktree / ".remember").exists()
    assert (main / ".remember").is_dir() and auto.is_dir(), "reported, never deleted"

    # (6) the record: the three gotchas.
    gotchas = (PROJECT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    for token in (
        "auto-memory is not a hook",
        "main checkout",
        "permissions.deny",
    ):
        assert token in gotchas, token
