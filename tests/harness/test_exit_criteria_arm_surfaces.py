"""Arm surfaces, tool logging and kept artifacts, end to end.

One function, numbered groups. The detail lives in each unit's own tests; this pins that the
whole behaviour is in place at once - code, defaults, entry points and the documentation.
"""

from __future__ import annotations

import inspect
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Self

import pytest

from autonomous_agent import processes
from autonomous_agent.grounding.lorekeeper import AUTHORITY_TOOLS, LOREKEEPER_READ_TOOLS
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    ARM_B_SYSTEM_PROMPT,
    DEFAULT_MODEL_ID,
    GROUNDED_ARM_SYSTEM_PROMPT,
    LOREKEEPER_FIRST_RULE,
    Gate,
    Trial,
    agent_arm_argv,
    lorekeeper_health_check,
    mcp_preflight_refusal,
    resolve_model,
)
from autonomous_agent.harness.abx_sections import HEADING
from autonomous_agent.harness.accounting import Metrics, rate_card_for
from autonomous_agent.harness.corpus import make_worktree
from autonomous_agent.harness.restore_worktree import normalise_legacy_patch
from autonomous_agent.harness.task import Task
from autonomous_agent.harness.tool_usage import LOREKEEPER, usage_from_stream, usage_from_trace
from autonomous_agent.roles.factory import build_roles
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK

PROJECT = Path(__file__).resolve().parent.parent.parent
_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin",
    "HOME": "/tmp",
}


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


def _repo(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "corpus"
    (root / "ts-alpha").mkdir(parents=True)
    (root / "ts-alpha" / "main.py").write_text("ALPHA = 1\n", encoding="utf-8")
    _git("init", "-q", "-b", "master", ".", cwd=root)
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "init", cwd=root)
    return root, _git("rev-parse", "HEAD", cwd=root).strip()


class _Server:
    def __init__(self, fail: bool) -> None:
        self.fail = fail

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> Literal[False]:
        return False

    def list_tools_sync(self) -> list[Any]:
        return [SimpleNamespace(tool_name=n) for n in sorted(AUTHORITY_TOOLS)]

    def call_tool_sync(
        self, tool_use_id: str, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        if self.fail:
            raise RuntimeError("no answer")
        return {"content": [{"text": json.dumps([{"space_id": "s1"}])}]}


def _help(module: str) -> str:
    out = processes.run(
        [sys.executable, "-m", module, "--help"],
        capture_output=True,
        text=True,
        check=True,
        cwd=PROJECT,
    )
    return re.sub(r"\s+", " ", out.stdout)


def _assistant(*names: str) -> str:
    blocks = [{"type": "tool_use", "id": f"i{i}", "name": n} for i, n in enumerate(names)]
    return json.dumps({"type": "assistant", "message": {"content": blocks}})


def test_exit_criteria_arm_surfaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # (1) The default model, and its rate card.
    # The Fable 5.1 card below stays for recorded runs.
    assert DEFAULT_MODEL_ID == "us.anthropic.claude-fable-5-2"
    shell = {"ANTHROPIC_DEFAULT_OPUS_MODEL": "us.anthropic.claude-opus-5"}
    assert resolve_model(None, env=shell)[0] == DEFAULT_MODEL_ID
    card = rate_card_for("us.anthropic.claude-fable-5-1")
    assert card is not None and card.cache_read_usd_per_mtok == pytest.approx(0.275)

    # (0) The health check and the arm-A-only rule.
    down = lorekeeper_health_check(("b",), client=_Server(fail=True))
    assert down.ok is False and down.detail.startswith("list_repositories")
    assert mcp_preflight_refusal(("a",), health=down) == ""
    assert mcp_preflight_refusal(("b",), health=down) != ""
    assert lorekeeper_health_check(("b",), client=_Server(fail=False)).ok is True

    # (2)(3) The MCP surface and the rule.
    a = agent_arm_argv(prompt="p", worktree=tmp_path, mcp_config=None, model="m")
    deny = a[a.index("--disallowedTools") + 1 : a.index("--permission-mode")]
    assert "mcp__lorekeeper" in deny and "--mcp-config" not in a and "--strict-mcp-config" in a
    seen: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        seen.append(list(argv))
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    # Scoped: `abx_harness.subprocess` is the `subprocess` module itself, so a test-wide patch of
    # `run` would also silence the real `git` the worktree checks below depend on.
    with pytest.MonkeyPatch.context() as scoped:
        scoped.setattr(abx_harness.subprocess, "run", fake_run)
        abx_harness.run_agent_arm(
            task,
            tmp_path,
            tmp_path / "b.jsonl",
            tmp_path / "mcp.json",
            "m",
            5,
            # The arm launches in a container; the runtime, the trial's credentials, the store
            # key and the store identity are injected so nothing reaches a daemon or a chain.
            runtime="docker",
            credentials={"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret"},
            env={"LOREKEEPER_S3_KB_BUCKET": "kb-bucket"},
            store_credentials={
                "LOREKEEPER_AWS_ACCESS_KEY_ID": "ASIASTOREEXAMPLE",
                "LOREKEEPER_AWS_SECRET_ACCESS_KEY": "store-secret",
            },
        )
    (b,) = seen
    # The appended value is `GROUNDED_ARM_SYSTEM_PROMPT`, which begins with the
    # Lorekeeper-first rule and adds the blast-radius rule.
    sent = b[b.index("--append-system-prompt") + 1]
    assert sent.startswith(LOREKEEPER_FIRST_RULE)
    # The composed prompt leads, the test-repair rule ends it.
    assert sent.startswith(GROUNDED_ARM_SYSTEM_PROMPT) and sent == ARM_B_SYSTEM_PROMPT
    assert "--strict-mcp-config" in b
    params = inspect.signature(build_roles).parameters
    assert params["system_prompt_preamble"].default == ""
    assert params["extra_read_only_tools"].default == ()

    # (4) Tool usage from a stream and from a trace.
    stream = usage_from_stream(
        [_assistant("mcp__lorekeeper__search_code", "Bash")], other_servers=("demo",)
    )
    assert stream.server_totals() == {LOREKEEPER: 1, "demo": 0, "builtin": 1}
    assert stream.lorekeeper_first is True
    trace = usage_from_trace(
        [
            {"node": "tool", "phase": "attempt", "role": "business", "seq": 1, "tool": "bash"},
            {
                "node": "tool",
                "phase": "attempt",
                "role": "business",
                "seq": 2,
                "tool": "search_code",
            },
        ],
        lorekeeper_tools=LOREKEEPER_READ_TOOLS,
    )
    assert (
        trace.server_totals() == {LOREKEEPER: 1, "pipeline": 1} and trace.lorekeeper_first is False
    )

    # (5) Kept worktrees, applicable patches, legacy normalisation.
    root, sha = _repo(tmp_path)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "write_mcp_config", lambda path: path)
    monkeypatch.setattr(abx_harness, "capture_diff", lambda *a, **k: "")
    monkeypatch.setattr(abx_harness, "touched_services", lambda *a, **k: [])
    monkeypatch.setattr(abx_harness, "restore_ownership", lambda *a, **k: "skipped: no runtime")

    def fake_agent(task: Any, worktree: Path, stream_path: Path, *args: Any, **kw: Any) -> Any:
        stream_path.write_text("", encoding="utf-8")
        return Metrics(), "ok", ""

    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    corpus = SAMPLE_CORPUS
    pinned = type(corpus)(**{**corpus.__dict__, "pinned_sha": sha})
    for keep, run_name in ((True, "run-keep"), (False, "run-remove")):
        run_dir = tmp_path / run_name
        run_dir.mkdir()
        trial = abx_harness.run_trial(
            task,
            "a",
            1,
            run_dir,
            pinned,
            root,
            Gate(enabled=False),
            None,
            1,
            artifacts_dir=tmp_path / "art",
            keep_worktree=keep,
        )
        assert (run_dir / "wt-a-1" / ".git").exists() is keep
        assert trial.artifacts["worktree_kept"] == ("yes" if keep else "removed")
    wt = make_worktree(root, tmp_path / "wt-diff", sha)
    (wt / "ts-alpha" / "new.py").write_text("NEW = 1\n", encoding="utf-8")
    from autonomous_agent.harness import corpus as corpus_mod

    patch = tmp_path / "new.patch"
    patch.write_text(corpus_mod.capture_diff(wt), encoding="utf-8")
    fresh = make_worktree(root, tmp_path / "wt-fresh", sha)
    _git("apply", "--check", str(patch), cwd=fresh)
    legacy = "diff --git a/ts-alpha/old.py b/ts-alpha/old.py\n--- /dev/null\n+++ b/ts-alpha/old.py\n+OLD = 1\n"
    (tmp_path / "legacy.patch").write_text(normalise_legacy_patch(legacy), encoding="utf-8")
    _git("apply", "--check", str(tmp_path / "legacy.patch"), cwd=fresh)

    # (6) The report ends with the section.
    run_dir = tmp_path / "render"
    run_dir.mkdir()
    (run_dir / "diff-a-1.patch").write_text("diff --git a/x b/x\n", encoding="utf-8")
    rows = [
        Trial(task_id="t", arm=arm, trial=1, status="ok", artifacts={"worktree": f"wt-{arm}-1"})
        for arm in ("a", "b", "x")
    ]
    real_task = SAMPLE_TASK
    smoke = abx_benchmark.render_report(
        task=real_task,
        corpus=corpus,
        trials={t.arm: [t] for t in rows},
        gate=Gate(enabled=False),
        model=DEFAULT_MODEL_ID,
        layout="mono",
        run_id="r",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        timeouts={"a": 1, "b": 1, "x": 1},
        deviations=[],
        started_at=0.0,
        arms=("a", "b", "x"),
    )
    for body in (smoke,):
        headings = [ln for ln in body.splitlines() if ln.startswith("## ")]
        assert headings[-1] == HEADING
        section = body.split(HEADING, 1)[1]
        assert real_task.prompt.splitlines()[0] in section
        assert "diff-a-1.patch" in section and "business_to_sa.md" in section

    # Entry points and documentation.
    for module in ("autonomous_agent.harness.abx_harness", "autonomous_agent.harness.arm_run"):
        text = _help(module)
        assert "--remove-worktrees" in text and DEFAULT_MODEL_ID in text, module
    gotchas = (PROJECT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    assert DEFAULT_MODEL_ID in gotchas, "docs/gotchas.md does not name the default model"
    assert "--remove-worktrees" in gotchas and "restore_worktree" in gotchas
    assert "kept" in gotchas.lower() and "us.anthropic.claude-opus-5" in gotchas
