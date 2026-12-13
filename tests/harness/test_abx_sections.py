"""The final report section, shared by both renderers.

`## Artifacts of this execution`: the prompt every arm received, verbatim; per arm and trial the
kept (or reconstructed, or removed) worktree and the patch as absolute markdown links with the
commands to inspect and apply them; arm X's documents with what each holds and how to read it;
the tools and MCP servers each arm used; the Lorekeeper health line from run start. `collect` does
the filesystem reads and tolerates absence; `render` is pure over the collected inventory, so
`abx.render_report` stays pure and a re-render changes no figure.
"""

from __future__ import annotations

import json
from pathlib import Path

from autonomous_agent.harness import abx_sections
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.abx_sections import HEADING, collect, health_line, render, tools_table
from autonomous_agent.harness.task import Task
from autonomous_agent.harness.tool_usage import usage_from_stream

PROMPT = "Introduce a frequent-traveller rewards programme.\n\nPoints accrue per booking."
TASK = Task(id="t", title="Rewards", prompt=PROMPT, hypothesis="h")


def _trial(arm: str, **artifacts: str) -> Trial:
    return Trial(task_id="t", arm=arm, trial=1, status="ok", artifacts=dict(artifacts))


def _run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    (run / "wt-a-1").mkdir(parents=True)
    (run / "wt-a-1" / ".git").write_text("gitdir: /corpus/.git/worktrees/wt-a-1", encoding="utf-8")
    (run / "diff-a-1.patch").write_text(
        "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
        "diff --git a/y b/y\nnew file mode 100644\n--- /dev/null\n+++ b/y\n@@ -0,0 +1 @@\n+y\n",
        encoding="utf-8",
    )
    (run / "diff-b-1.patch").write_text("diff --git a/z b/z\n", encoding="utf-8")
    (run / "wt-x-1").mkdir()
    (run / "wt-x-1" / ".git").write_text("gitdir: /corpus/.git/worktrees/wt-x-1", encoding="utf-8")
    (run / "wt-x-1" / "RESTORED.md").write_text(
        "# Reconstructed worktree\n\nReconstructed on 18/09/2026 10:00 UTC by `python -m ...`",
        encoding="utf-8",
    )
    (run / "diff-x-1.patch").write_text("diff --git a/q b/q\n", encoding="utf-8")
    (run / "wt-c-1").mkdir()  # residue: a directory, no .git
    (run / "run-meta.json").write_text(
        json.dumps(
            {
                "corpus_root": "/corpus",
                "pinned_sha": "313886e99befb94be6cd45f085c98e0019f59829",
                "lorekeeper_health": {
                    "ok": True,
                    "detail": "",
                    "repositories": 52,
                    "tools_advertised": 10,
                    "checked_at": 1.0,
                },
                "mcp_surface": {
                    "a": {"granted": [], "denied": ["lorekeeper"]},
                    "b": {"granted": ["lorekeeper"], "denied": []},
                },
            }
        ),
        encoding="utf-8",
    )
    return run


def test_the_section_names_the_prompt_the_code_and_the_patches(tmp_path: Path) -> None:
    run = _run(tmp_path)
    trials = [
        _trial("a", stream="stream-a-1.jsonl", worktree="wt-a-1", worktree_kept="yes"),
        _trial("b", stream="stream-b-1.jsonl", worktree="wt-b-1"),
        _trial("x", worktree="wt-x-1", aa_run_dir=str(run / "aa"), artifacts_dir=str(run / "art")),
        _trial("c", worktree="wt-c-1"),
    ]
    body = "\n".join(render(collect(run, TASK, trials)))
    assert body.startswith(HEADING)
    assert f"```text\n{PROMPT}\n```" in body, "verbatim, fenced"
    abs_run = str(run.resolve())
    assert f"[wt-a-1/]({abs_run}/wt-a-1/)" in body
    assert f"[diff-a-1.patch]({abs_run}/diff-a-1.patch)" in body
    assert "| kept |" in body
    assert "removed at teardown" in body, "wt-b-1 is absent"
    assert "reconstructed 18/09/2026 10:00 UTC" in body
    assert "residue only" in body
    # Files changed, counted from the patch; the missing-tools-record cell says so.
    row_a = next(ln for ln in body.splitlines() if "[wt-a-1/]" in ln)
    assert "| 2 |" in row_a and "not recorded" in row_a
    # How to inspect and apply.
    assert "git -C <tree> status --short" in body and "git -C <tree> diff 313886e9" in body
    assert "worktree add --detach" in body and "apply --3way" in body
    assert "python -m autonomous_agent.harness.restore_worktree" in body and "18/09/2026" in body


def test_arm_x_documents_are_linked_and_explained(tmp_path: Path) -> None:
    run = _run(tmp_path)
    art = run / "art"
    art.mkdir()
    for name in (
        "business_to_sa.md",
        "sa_to_dev.md",
        "requirements.md",
        "design.md",
        "tasks.md",
        "prompt.md",
    ):
        (art / name).write_text(name, encoding="utf-8")
    aa = run / "aa"
    aa.mkdir()
    (aa / "status.md").write_text("status", encoding="utf-8")
    trials = [_trial("x", worktree="wt-x-1", aa_run_dir=str(aa), artifacts_dir=str(art))]
    body = "\n".join(render(collect(run, TASK, trials)))
    for name in ("business_to_sa.md", "sa_to_dev.md", "requirements.md", "design.md", "tasks.md"):
        assert f"[{name}]({art.resolve()}/{name})" in body, name
    assert f"[status.md]({aa.resolve()}/status.md)" in body
    assert "handed the Solutions-Architect" in body and "handed the Developer" in body
    assert body.count("self-report") >= 2, "tasks.md ticks and the build line are self-reports"
    assert "trace.jsonl" in body and "**not present**" in body, "trace.jsonl was not written here"
    # No arm X at all: the subsection says so rather than listing nothing.
    none = "\n".join(render(collect(run, TASK, [_trial("a", worktree="wt-a-1")])))
    assert "arm X did not run" in none


def test_tools_table_and_health_line_render_and_tolerate_absence(tmp_path: Path) -> None:
    run = _run(tmp_path)
    used = usage_from_stream(
        [
            '{"type":"assistant","message":{"content":[{"type":"tool_use","id":"1","name":"Bash"},{"type":"tool_use","id":"2","name":"mcp__lorekeeper__search_code"}]}}'
        ],
    )
    with_usage = _trial("b", worktree="wt-b-1")
    with_usage.tool_usage = used.as_dict()
    without = _trial("a", worktree="wt-a-1")
    inv = collect(run, TASK, [without, with_usage])
    table = "\n".join(tools_table(inv.trials))
    assert (
        "| arm B | 1 | Bash×1, mcp__lorekeeper__search_code×1 | lorekeeper×1, builtin×1 | no |"
        in table
    )
    assert "| arm A | 1 | not recorded | not recorded | not recorded |" in table
    assert health_line(
        {"lorekeeper_health": {"ok": True, "repositories": 52, "tools_advertised": 10}}
    ).endswith("lorekeeper: ok — 52 repositories, 10 tools")
    assert health_line(
        {"lorekeeper_health": {"ok": False, "detail": "empty corpus: none"}}
    ).endswith("lorekeeper: DOWN — empty corpus: none")
    assert "not recorded" in health_line({}) and "18/09/2026" in health_line({})
    body = "\n".join(render(inv))
    assert "lorekeeper: ok — 52 repositories, 10 tools" in body
    assert "arm A: granted none; not granted lorekeeper" in body


def test_nothing_raises_on_an_empty_run_dir(tmp_path: Path) -> None:
    run = tmp_path / "empty"
    run.mkdir()
    trials = [_trial("a"), _trial("x", aa_run_dir=str(run / "nowhere"), artifacts_dir="")]
    body = "\n".join(render(collect(run, TASK, trials)))
    assert body.startswith(HEADING) and "not recorded" in body and "removed at teardown" in body
    assert "**not present**" in body
    assert "\n".join(render(collect(run, TASK, []))).startswith(HEADING)


def test_render_is_pure_given_the_inventory(tmp_path: Path) -> None:
    run = _run(tmp_path)
    trials = [_trial("a", worktree="wt-a-1"), _trial("x", worktree="wt-x-1")]
    first = collect(run, TASK, trials, prompt_suffix="\n\nPreamble.")
    second = collect(run, TASK, trials, prompt_suffix="\n\nPreamble.")
    assert first == second and render(first) == render(second)
    assert "Preamble." in "\n".join(render(first))
    # Without an inventory the abx renderer still ends with the section, saying it was not collected.
    assert "not collected" in "\n".join(abx_sections.render(None, prompt=PROMPT))


def test_the_report_states_the_outside_reach_per_arm(tmp_path: Path) -> None:
    """Every report says, per arm and trial, whether the trial stayed inside its worktree.

    One column in `tools_table`, which both reports render (`abx.render_report` imports `collect` and
    `render` from here; `abx_benchmark` renders the same section), so the two cannot disagree. The
    three readings a row can have are all here: a measured zero is `none`, a count is `N outside`, and
    a row without the scan's record - or an arm X, which has no transcript to scan - is `not recorded`
    and never a claimed zero.
    """
    run = _run(tmp_path)
    used = usage_from_stream(
        ['{"type":"assistant","message":{"content":[{"type":"tool_use","id":"1","name":"Read"}]}}'],
    )
    reached = _trial("a", worktree="wt-a-1")
    reached.tool_usage = used.as_dict()
    reached.outside_reach = 17
    inside = _trial("b", worktree="wt-b-1")
    inside.tool_usage = used.as_dict()
    inside.outside_reach = 0
    unscanned = _trial("x", worktree="wt-x-1")
    inv = collect(run, TASK, [reached, inside, unscanned])

    assert [t.outside_reach for t in inv.trials] == [17, 0, None], "collected, per trial"
    table = tools_table(inv.trials)
    assert table[0].endswith("| outside reach |")
    assert table[2].endswith("| 17 outside |")
    assert table[3].endswith("| none |")
    assert table[4].endswith("| not recorded |")
    body = "\n".join(render(inv))
    assert "| outside reach |" in body and "17 outside" in body


def test_the_tools_table_shows_a_failed_server(tmp_path: Path) -> None:
    """The MCP-servers cell carries the status the transcript's `init` reported beside the count
    whenever it is not `connected` - `lorekeeper×0 (failed)` rather than a plain zero - through the
    same `server_cells` the stderr line prints, so the two cannot disagree. A connected server and
    a record without the field keep the plain cell."""
    run = _run(tmp_path)
    init = (
        '{"type":"system","subtype":"init","mcp_servers":'
        '[{"name":"lorekeeper","status":"%s"},{"name":"aws-mcp","status":"failed"}]}'
    )
    turn = '{"type":"assistant","message":{"content":[{"type":"tool_use","id":"1","name":"Bash"}]}}'
    failed = _trial("b", worktree="wt-b-1")
    failed.status = "error"
    failed.tool_usage = usage_from_stream(
        [init % "failed", turn], other_servers=("aws-mcp",)
    ).as_dict()
    connected = _trial("b", worktree="wt-b-1")
    connected.trial = 2
    connected.tool_usage = usage_from_stream(
        [init % "connected", turn], other_servers=("aws-mcp",)
    ).as_dict()
    before = _trial("b", worktree="wt-b-1")
    before.trial = 3
    before.tool_usage = {k: v for k, v in connected.tool_usage.items() if k != "server_status"}
    inv = collect(run, TASK, [failed, connected, before])
    table = tools_table(inv.trials)
    assert table[2].startswith(
        "| arm B | 1 | Bash×1 | lorekeeper×0 (failed), aws-mcp×0 (failed), builtin×1 |"
    )
    assert table[3].startswith(
        "| arm B | 2 | Bash×1 | lorekeeper×0, aws-mcp×0 (failed), builtin×1 |"
    )
    assert table[4].startswith("| arm B | 3 | Bash×1 | lorekeeper×0, aws-mcp×0, builtin×1 |")
    assert "(failed)" in "\n".join(render(inv))
