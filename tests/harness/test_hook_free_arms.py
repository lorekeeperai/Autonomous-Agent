"""Hook-free agent arms: no hook of the operator's install runs inside a trial, and
no `.remember/` is part of an arm's tree.

A plugin's `SessionStart` hook would inject earlier same-task run summaries into arm A and arm B
alike, and its `PostToolUse` hook would journal every arm session into the corpus checkout's
`.remember/`. One settings override, `--settings '{"disableAllHooks": true}'`, removes every hook
while every other setting stays inherited; `--setting-sources` stays absent.

Auto-memory is **not** a hook: `--bare` precedes the settings
document and closes that channel with four others (ancestor `CLAUDE.md`, plugin sync, LSP,
keychain), the constant is `ARM_SETTINGS` and carries the provider routing, and the notice below
names the auto-memory directory as well as `.remember/`. `disableAllHooks` stays in the document,
because `--bare` does not
imply it for the settings this harness passes itself. See `test_arm_b.py`.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import (
    ARM_SETTINGS,
    agent_arm_argv,
    operator_memory_notice,
    remove_operator_memory,
)
from autonomous_agent.harness.abx_sections import TrialArtifacts, tools_table
from autonomous_agent.harness.task import Task


def _argv(mcp_config: Path | None) -> list[str]:
    return agent_arm_argv(
        prompt="do the thing", worktree=Path("/tmp/wt"), mcp_config=mcp_config, model="m"
    )


#: `run_agent_arm` launches the arm in a container and resolves the trial's
#: credentials; both are injected here so no test reaches a daemon or a credential chain.
_CONTAINED: dict[str, object] = {
    "runtime": "docker",
    "credentials": {"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret"},
    "env": {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket"},
}


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def test_both_arms_disable_every_hook_through_settings() -> None:
    """The flag, its value, its place, and that it is the *same* element in both argvs - so
    `test_arm_a.py`'s "A is B minus the Lorekeeper-only elements" still holds.

    The document is `ARM_SETTINGS` and holds more than `disableAllHooks`, so this
    asserts that key alone and leaves the rest to
    `test_arm_b.py::test_the_settings_document_keeps_the_provider_routing`. `--bare` sits between
    `--strict-mcp-config` and the document, and `--setting-sources` stays absent: the sources are
    cut outright, not listed.
    """
    a, b = _argv(None), _argv(Path("/tmp/mcp.json"))
    assert json.loads(ARM_SETTINGS)["disableAllHooks"] is True
    for argv in (a, b):
        i = argv.index("--settings")
        assert argv[i + 1] == ARM_SETTINGS
        assert argv[i - 1] == "--bare", "the document arrives with the cut"
        assert argv[i - 2] == "--strict-mcp-config", "right after strict, before the refusal flags"
        assert "--setting-sources" not in argv, "--bare is the cut, not a source list"
    assert a.index("--settings") == b.index("--settings")


def test_remove_operator_memory_deletes_a_worktree_store_and_reports_it(tmp_path: Path) -> None:
    store = tmp_path / ".remember"
    store.mkdir()
    (store / "now.md").write_text("## 12:03 | \nsummary\n", encoding="utf-8")
    assert remove_operator_memory(tmp_path) is True
    assert not store.exists()
    assert remove_operator_memory(tmp_path) is False, "a clean tree: nothing removed"


def test_operator_memory_notice_names_the_main_checkouts_store(tmp_path: Path) -> None:
    """The plugin keys a linked worktree's memory to its *main checkout* (its
    `_resolve_memory_project_dir`), so every trial worktree of one corpus shares
    `~/.cache/lorekeeper-corpora/train-ticket/.remember/`. The notice names that path and never
    touches it - it is the operator's data, and hooks off makes it unreachable.

    The notice is not empty when there is no `.remember/`: the auto-memory directory keyed off the
    same main checkout is named
    whether or not it exists - "withheld" is worth recording per trial. `.remember/` keeps its own
    clause, first and only when present.
    `test_abx_benchmark.py::test_the_operator_memory_notice_names_the_auto_memory_directory` pins the
    auto-memory half; this test pins the `.remember/` half.
    """
    main = tmp_path / "main"
    main.mkdir()
    _git("init", "-q", cwd=main)
    (main / "f").write_text("1", encoding="utf-8")
    _git("add", "f", cwd=main)
    _git("commit", "-q", "-m", "i", cwd=main)
    wt = tmp_path / "wt"
    _git("worktree", "add", "-q", str(wt), cwd=main)
    assert str(main / ".remember") not in operator_memory_notice(wt), "named only when it exists"
    (main / ".remember").mkdir()
    notice = operator_memory_notice(wt)
    assert str(main / ".remember") in notice
    assert "present, unreachable (hooks disabled)" in notice
    assert (main / ".remember").is_dir(), "reported, never deleted"
    # An ordinary checkout is its own store (remove_operator_memory's case); a non-repo says nothing.
    assert operator_memory_notice(main) == ""
    assert operator_memory_notice(tmp_path / "nowhere") == ""


def test_run_agent_arm_clears_the_worktree_store_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / ".remember").mkdir()
    seen: dict[str, object] = {}

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        # The launch is `docker run ... <image> claude ...`, so `claude` is inside it.
        if "claude" in argv:
            seen["store_present"] = (tmp_path / ".remember").exists()
            seen["argv"] = list(argv)
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    monkeypatch.setattr(abx_harness.subprocess, "run", fake_run)
    abx_harness.run_agent_arm(
        Task(id="t", title="t", prompt="p", hypothesis="h"),
        tmp_path,
        tmp_path / "s.jsonl",
        None,
        None,
        5,
        **_CONTAINED,  # type: ignore[arg-type]
    )
    assert seen["store_present"] is False, "the store was gone before `claude` started"
    argv = seen["argv"]
    assert isinstance(argv, list) and ARM_SETTINGS in argv
    err = capsys.readouterr().err
    assert "removed" in err and ".remember" in err


_HOOK = json.dumps(
    {
        "type": "system",
        "subtype": "hook_response",
        "hook_name": "SessionStart:startup",
        "hook_event": "SessionStart",
        "output": "=== HANDOFF === Write next handoff to: /corpus/.remember/remember.md",
    }
)
_TURN = json.dumps(
    {
        "type": "assistant",
        "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {}}]},
    }
)


def test_an_injected_trial_is_an_error_not_an_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ "Make sure" is a guarantee: a transcript that still holds a hook injection is not an `ok`
    trial - the smoke test exits non-zero and `abx.py` leaves it unscored. A CLI error or a timeout
    keeps its own status and gains the injection in its reason."""
    outputs = iter(
        [
            (_HOOK + "\n" + _TURN, 0),
            (_TURN, 0),
            (_HOOK + "\n" + _TURN, 1),
        ]
    )

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        stdout, code = next(outputs)
        return SimpleNamespace(stdout=stdout, stderr="boom", returncode=code)

    monkeypatch.setattr(abx_harness.subprocess, "run", fake_run)
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    _, status, reason = abx_harness.run_agent_arm(
        task, tmp_path, tmp_path / "a.jsonl", None, None, 5, **_CONTAINED  # type: ignore[arg-type]
    )
    assert status == "error"
    assert reason == "operator hook injected 1 event(s) into the arm's context"
    _, status, reason = abx_harness.run_agent_arm(
        task, tmp_path, tmp_path / "b.jsonl", None, None, 5, **_CONTAINED  # type: ignore[arg-type]
    )
    assert (status, reason) == ("ok", "")
    _, status, reason = abx_harness.run_agent_arm(
        task, tmp_path, tmp_path / "c.jsonl", None, None, 5, **_CONTAINED  # type: ignore[arg-type]
    )
    assert status == "error"
    assert reason.startswith("boom") and reason.endswith(
        "; operator hook injected 1 event(s) into the arm's context"
    )


def _artifacts(arm: str, tool_usage: dict[str, object] | None) -> TrialArtifacts:
    return TrialArtifacts(
        arm=arm,
        trial=1,
        status="ok",
        worktree_name=None,
        worktree_path=None,
        worktree_state="kept",
        patch_path=None,
        patch_bytes=None,
        files_changed=None,
        tools_record_path=None,
        tool_usage=dict(tool_usage or {}),
    )


def test_the_tools_table_has_a_hooks_column() -> None:
    clean = {"by_tool": {"Bash": 1}, "by_server": {"builtin": {"Bash": 1}}, "hook_injections": 0}
    injected = {**clean, "hook_injections": 3}
    before = {k: v for k, v in clean.items() if k != "hook_injections"}
    table = tools_table(
        [
            _artifacts("a", clean),
            _artifacts("b", injected),
            _artifacts("x", None),
            _artifacts("a", before),
        ]
    )
    # `outside reach` sits to the right of `hooks` - the reading of isolation
    # beside the reading of the hook settings - and these rows carry no count, so it says nothing.
    assert table[0].endswith("| Lorekeeper first? | hooks | outside reach |")
    assert table[2].endswith("| none | not recorded |")
    assert table[3].endswith("| 3 injected | not recorded |")
    assert table[4] == (
        "| arm X | 1 | not recorded | not recorded | not recorded | not recorded | not recorded |"
    )
    # A record without the count claims nothing: `none` is rendered only when it was counted.
    assert table[5].endswith("| not recorded |")
