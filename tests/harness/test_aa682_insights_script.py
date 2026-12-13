"""The insights tool - the collector, the checker and the watermark behind the insights document.

Every tree here is synthetic (a temporary root with its own run, backup and docs directories); no
recorded run, corpus or task of the box is read.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from autonomous_agent import processes
from tests.harness.insights_tool import insights

T0 = 1_800_000_000.0


def write(path: Path, text: str, *, mtime: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def add_run(
    root: Path,
    run: str,
    *,
    task: str = "sample-task",
    backend: str = "docker",
    layout: str = "mono",
    model: str = "model-one",
    started: float = T0,
    mtime: float = T0,
    recall: float = 0.5,
    cli: str | None = "1.2.3",
) -> Path:
    run_dir = root / insights.RUNS_TREE / run
    meta: dict[str, object] = {
        "task": task,
        "backend": backend,
        "layout": layout,
        "model": model,
        "started_at": started,
    }
    if cli is not None:
        meta["arm_cli"] = {"version": cli}
    write(run_dir / "run-meta.json", json.dumps(meta), mtime=mtime)
    rows = [
        {
            "task_id": task,
            "arm": arm,
            "status": "ok",
            "layout": layout,
            "metrics": {"wall_clock_s": wall},
            "bedrock_cost_usd": cost,
            "score": {
                "recall": recall,
                "overreach": ["other-service"] if arm == "x" else [],
                "gate_summary": "10 tests; 0 failing (baseline 0); 0 regressions",
            },
        }
        for arm, wall, cost in (("a", 45.0, 2.5), ("b", 600.0, 3.25), ("x", 3725.0, 20.0))
    ]
    write(run_dir / "trials.jsonl", "".join(json.dumps(row) + "\n" for row in rows), mtime=mtime)
    return run_dir


SOURCE = "\n".join(f"line {n}" for n in range(1, 21)).replace(
    "line 10", "line 10: side total $12.50 in 03:20, recall 0.75"
)

ENTRY = """\
### I-01 — Do the first thing

- **Category:** Layout
- **Tip:** Do the first thing; it buys a shorter run.
- **Example:** run `one` cost $12.50 and took 03:20 with recall **0.75** (10/11/2026).
- **Evidence:** `docs/source.md:10`
- **Strength:** observed once
- **Dates:** first recorded 09/11/2026 · last confirmed 10/11/2026
"""

SECOND = """\
### I-02 — Do the second thing on the sample-task

- **Category:** AgentCore
- **Tip:** Do the second thing.
- **Example:** no figure.
- **Evidence:** `docs/source.md:3`
- **Strength:** measured (n = 2)
- **Dates:** first recorded 09/11/2026 · last confirmed 09/11/2026
"""


def document(entry: str = ENTRY, second: str = SECOND, summary: str | None = None) -> str:
    table = summary or (
        "| id | Tip | Category | Strength | Last confirmed |\n"
        "|---|---|---|---|---|\n"
        "| I-01 | Do the first thing | Layout | observed once | 10/11/2026 |\n"
        "| I-02 | Do the second thing on the sample-task | AgentCore | measured (n = 2) | 09/11/2026 |\n"
    )
    return (
        "# Insights\n\n## How to read\n\ntext\n\n## Summary\n\n"
        + table
        + "\n## Layout\n\n"
        + entry
        + "\n## AgentCore\n\n"
        + second
        + "\n## Retired\n\nNone.\n\n## Refresh log\n\n- 10/11/2026: first version.\n"
    )


def make_doc(root: Path, text: str | None = None) -> Path:
    write(root / "docs" / "source.md", SOURCE)
    return write(root / ".sdd" / "insights.md", text if text is not None else document())


def errors_of(root: Path, text: str) -> list[str]:
    return insights.check(make_doc(root, text), root=root).errors


# --------------------------------------------------------------------------------------- check


def test_check_passes_a_well_formed_document(tmp_path: Path) -> None:
    report = insights.check(make_doc(tmp_path), root=tmp_path)
    assert report.errors == []
    assert report.warnings == []
    assert report.insights == 2


def test_check_names_the_entry_with_a_missing_field(tmp_path: Path) -> None:
    broken = document(
        entry=ENTRY.replace("- **Tip:** Do the first thing; it buys a shorter run.\n", "")
    )
    errors = errors_of(tmp_path, broken)
    assert any(e.startswith("I-01:") and "Tip" in e for e in errors), errors


def test_check_refuses_a_repeated_id(tmp_path: Path) -> None:
    errors = errors_of(tmp_path, document(second=SECOND.replace("I-02", "I-01")))
    assert any("I-01" in e and "repeats" in e for e in errors), errors


@pytest.mark.parametrize(
    "strength", ["strong", "measured", "measured (n = many)", "observed twice"]
)
def test_check_refuses_a_strength_outside_the_three_forms(tmp_path: Path, strength: str) -> None:
    errors = errors_of(tmp_path, document(entry=ENTRY.replace("observed once", strength)))
    assert any(e.startswith("I-01:") and "Strength" in e for e in errors), errors


def test_a_strength_may_carry_a_qualifier_after_its_form(tmp_path: Path) -> None:
    text = document(entry=ENTRY.replace("observed once", "observed once — one trial per backend"))
    assert errors_of(tmp_path, text) == []


def test_check_refuses_a_link_to_a_missing_file_and_a_line_past_the_end(tmp_path: Path) -> None:
    errors = errors_of(
        tmp_path, document(entry=ENTRY.replace("docs/source.md:10", "docs/absent.md:1"))
    )
    assert any(e.startswith("I-01:") and "docs/absent.md" in e for e in errors), errors
    errors = errors_of(
        tmp_path, document(entry=ENTRY.replace("docs/source.md:10", "docs/source.md:99"))
    )
    assert any(e.startswith("I-01:") and "line 99" in e for e in errors), errors


def test_check_refuses_an_entry_without_a_link_and_a_link_outside_the_repository(
    tmp_path: Path,
) -> None:
    errors = errors_of(tmp_path, document(entry=ENTRY.replace("`docs/source.md:10`", "the run")))
    assert any(e.startswith("I-01:") and "no evidence link" in e for e in errors), errors
    errors = errors_of(
        tmp_path, document(entry=ENTRY.replace("docs/source.md:10", "/home/op/memory/NOTE.md:1"))
    )
    assert any(e.startswith("I-01:") and "outside the repository" in e for e in errors), errors


def test_a_figure_must_be_within_five_lines_of_a_link(tmp_path: Path) -> None:
    assert errors_of(tmp_path, document(entry=ENTRY.replace("source.md:10", "source.md:15"))) == []
    assert errors_of(tmp_path, document(entry=ENTRY.replace("source.md:10", "source.md:5"))) == []
    # One line further the figure has left the window but not the cited file: that
    # is a `moved` warning naming the line it stands on, and the check stays green.
    report = insights.check(
        make_doc(tmp_path, document(entry=ENTRY.replace("source.md:10", "source.md:16"))),
        root=tmp_path,
    )
    assert report.errors == []
    assert any(
        w.startswith("I-01: moved") and "$12.50" in w and "line 10" in w for w in report.warnings
    ), report.warnings
    for figure, other in (("$12.50", "$99.99"), ("03:20", "04:40"), ("**0.75**", "**0.99**")):
        errors = errors_of(tmp_path, document(entry=ENTRY.replace(figure, other)))
        assert any(e.startswith("I-01:") and other.strip("*") in e for e in errors), (
            figure,
            errors,
        )


def test_a_time_of_day_is_not_a_figure(tmp_path: Path) -> None:
    text = document(entry=ENTRY.replace("(10/11/2026)", "(10/11/2026, launched 11:49 UTC)"))
    assert errors_of(tmp_path, text) == []


def test_check_refuses_a_summary_that_disagrees_with_the_sections(tmp_path: Path) -> None:
    table = (
        "| id | Tip | Category | Strength | Last confirmed |\n|---|---|---|---|---|\n"
        "| I-01 | Do the first thing | Layout | measured (n = 3) | 10/11/2026 |\n"
        "| I-03 | A third thing | Layout | observed once | 10/11/2026 |\n"
    )
    errors = errors_of(tmp_path, document(summary=table))
    assert any(e.startswith("I-01:") and "summary" in e and "Strength" in e for e in errors), errors
    assert any(e.startswith("I-02:") and "summary" in e for e in errors), errors
    assert any(e.startswith("I-03:") and "summary" in e for e in errors), errors


def test_check_refuses_a_category_off_the_list_a_wrong_section_and_a_long_title(
    tmp_path: Path,
) -> None:
    errors = errors_of(
        tmp_path, document(entry=ENTRY.replace("**Category:** Layout", "**Category:** Speed"))
    )
    assert any(e.startswith("I-01:") and "Category" in e for e in errors), errors
    errors = errors_of(
        tmp_path, document(entry=ENTRY.replace("**Category:** Layout", "**Category:** Prompt"))
    )
    assert any(e.startswith("I-01:") and "section" in e for e in errors), errors
    long_title = "Do " + "very " * 12 + "much"
    errors = errors_of(
        tmp_path, document(entry=ENTRY.replace("Do the first thing\n", long_title + "\n"))
    )
    assert any(e.startswith("I-01:") and "12 words" in e for e in errors), errors


def test_check_refuses_malformed_dates(tmp_path: Path) -> None:
    errors = errors_of(
        tmp_path,
        document(entry=ENTRY.replace("first recorded 09/11/2026", "first seen 2026-11-09")),
    )
    assert any(e.startswith("I-01:") and "Dates" in e for e in errors), errors


def test_a_missing_git_ignored_tree_is_a_warning_never_a_failure(tmp_path: Path) -> None:
    entry = ENTRY.replace("`docs/source.md:10`", f"`{insights.RUNS_TREE}/run-one/trials.jsonl:1`")
    report = insights.check(make_doc(tmp_path, document(entry=entry)), root=tmp_path)
    assert report.errors == []
    assert any("I-01" in w and insights.RUNS_TREE in w for w in report.warnings), report.warnings

    # The tree exists and the file does not: a failure.
    (tmp_path / insights.RUNS_TREE).mkdir(parents=True)
    report = insights.check(tmp_path / ".sdd" / "insights.md", root=tmp_path)
    assert any(e.startswith("I-01:") and "run-one" in e for e in report.errors), report.errors

    # The record is there: the link and its figures are checked like any other.
    write(tmp_path / insights.RUNS_TREE / "run-one" / "trials.jsonl", "$12.50 03:20 0.75\n")
    assert insights.check(tmp_path / ".sdd" / "insights.md", root=tmp_path).errors == []


def test_a_worktree_reads_the_git_ignored_trees_of_its_main_checkout(tmp_path: Path) -> None:
    main = tmp_path / "main"
    write(main / "seed.txt", "seed\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    processes.run([*git, "init", "-q", "-b", "main", str(main)], check=True)
    processes.run([*git, "-C", str(main), "add", "seed.txt"], check=True)
    processes.run([*git, "-C", str(main), "commit", "-q", "-m", "seed"], check=True)
    tree = tmp_path / "tree"
    processes.run(
        [*git, "-C", str(main), "worktree", "add", "-q", "-b", "side", str(tree)], check=True
    )
    write(main / ".sdd" / "backup" / "FLOW-one.md", "$12.50 03:20 0.75\n")
    # The backup directory holds tracked files too: the directory in the worktree is not the FLOW tree.
    write(tree / ".sdd" / "backup" / "tracked" / "DESIGN.md", "tracked\n")
    entry = ENTRY.replace("`docs/source.md:10`", "`.sdd/backup/FLOW-one.md:1`")
    report = insights.check(make_doc(tree, document(entry=entry)), root=tree)
    assert (report.errors, report.warnings) == ([], [])


def test_a_backup_directory_without_flow_documents_counts_as_missing(tmp_path: Path) -> None:
    write(tmp_path / ".sdd" / "backup" / "tracked" / "DESIGN.md", "tracked\n")
    entry = ENTRY.replace("`docs/source.md:10`", "`.sdd/backup/FLOW-one.md:1`")
    report = insights.check(make_doc(tmp_path, document(entry=entry)), root=tmp_path)
    assert report.errors == []
    assert any("I-01" in w and ".sdd/backup" in w for w in report.warnings), report.warnings
    assert insights.collect(tmp_path)["documents"]["flow"] == []


def test_the_cli_check_exits_non_zero_and_names_the_entry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = make_doc(tmp_path)
    assert insights.main(["check", str(doc), "--root", str(tmp_path)]) == 0
    assert "OK" in capsys.readouterr().out
    make_doc(tmp_path, document(entry=ENTRY.replace("source.md:10", "source.md:99")))
    assert insights.main(["check", str(doc), "--root", str(tmp_path)]) == 1
    assert "I-01:" in capsys.readouterr().out


# ----------------------------------------------------------------------------- collect and mark


def test_collect_without_a_state_file_lists_every_run(tmp_path: Path) -> None:
    add_run(tmp_path, "run-one", started=T0, mtime=T0)
    add_run(tmp_path, "run-two", started=T0 + 100, mtime=T0 + 100, model="model-two", recall=0.75)
    (tmp_path / insights.RUNS_TREE / "_baselines").mkdir()
    (tmp_path / insights.RUNS_TREE / "run-live").mkdir()  # no trials.jsonl yet: not a finished run
    found = insights.collect(tmp_path)
    assert found["since"] is None
    assert [run["run"] for run in found["runs"]] == ["run-one", "run-two"]
    assert found["new"] is True


def test_a_run_row_carries_the_arm_facts_and_the_previous_run_of_its_task_and_backend(
    tmp_path: Path,
) -> None:
    add_run(tmp_path, "run-one", started=T0, mtime=T0)
    add_run(tmp_path, "run-other-backend", started=T0 + 50, mtime=T0 + 50, backend="agentcore")
    add_run(
        tmp_path,
        "run-two",
        started=T0 + 100,
        mtime=T0 + 100,
        model="model-two",
        recall=0.75,
        cli="1.2.4",
    )
    runs = {run["run"]: run for run in insights.collect(tmp_path)["runs"]}
    two = runs["run-two"]
    assert (two["task"], two["backend"], two["layout"], two["model"]) == (
        "sample-task",
        "docker",
        "mono",
        "model-two",
    )
    assert two["cli_version"] == "1.2.4"
    assert two["arms"]["x"] == {
        "status": "ok",
        "wall_s": 3725.0,
        "wall": "1:02:05",
        "cost_usd": 20.0,
        "recall": 0.75,
        "overreach": ["other-service"],
        "gate_summary": "10 tests; 0 failing (baseline 0); 0 regressions",
    }
    assert runs["run-one"]["arms"]["a"]["wall"] == "45 s"
    assert runs["run-one"]["arms"]["b"]["wall"] == "10:00"
    assert two["previous"]["run"] == "run-one"
    assert two["previous"]["differs"] == ["model", "cli_version"]
    assert two["previous"]["arms"]["x"]["recall"] == 0.5
    assert runs["run-one"]["previous"] is None
    assert runs["run-other-backend"]["previous"] is None


def test_mark_then_collect_lists_only_what_came_after(tmp_path: Path) -> None:
    add_run(tmp_path, "run-one", started=T0, mtime=T0)
    write(tmp_path / ".sdd" / "backup" / "FLOW-old.md", "old\n", mtime=T0)
    write(tmp_path / ".backup" / "finetune" / "day" / "1-old.md", "old\n", mtime=T0)
    state = insights.mark(tmp_path, at=T0 + 10)
    state_file = tmp_path / ".sdd" / "insights.state.json"
    assert json.loads(state_file.read_text(encoding="utf-8")) == state
    assert state["runs_read"] == ["run-one"]
    assert state["epoch"] == T0 + 10
    assert state["timestamp"].endswith("+00:00")

    nothing = insights.collect(tmp_path)
    assert (nothing["runs"], nothing["documents"]["flow"], nothing["documents"]["finetune"]) == (
        [],
        [],
        [],
    )
    assert nothing["new"] is False
    assert nothing["since"] == state["timestamp"]

    add_run(tmp_path, "run-two", started=T0 + 100, mtime=T0 + 100)
    write(tmp_path / ".sdd" / "backup" / "FLOW-new.md", "new\n", mtime=T0 + 100)
    write(tmp_path / ".backup" / "finetune" / "day" / "2-new.md", "new\n", mtime=T0 + 100)
    found = insights.collect(tmp_path)
    assert [run["run"] for run in found["runs"]] == ["run-two"]
    assert found["runs"][0]["previous"]["run"] == "run-one"
    assert found["documents"]["flow"] == [".sdd/backup/FLOW-new.md"]
    assert found["documents"]["finetune"] == [".backup/finetune/day/2-new.md"]
    assert found["new"] is True


def test_a_run_mark_skipped_or_rewritten_later_stays_new(tmp_path: Path) -> None:
    add_run(tmp_path, "run-one", mtime=T0)
    add_run(tmp_path, "run-live", mtime=T0)
    state = insights.mark(tmp_path, at=T0 + 10, skip=("run-live",))
    assert state["runs_read"] == ["run-one"]
    assert [run["run"] for run in insights.collect(tmp_path)["runs"]] == ["run-live"]

    insights.mark(tmp_path, at=T0 + 10)
    assert insights.collect(tmp_path)["runs"] == []
    add_run(tmp_path, "run-one", mtime=T0 + 500)  # its journal was written again after the mark
    assert [run["run"] for run in insights.collect(tmp_path)["runs"]] == ["run-one"]


def test_since_and_all_override_the_watermark(tmp_path: Path) -> None:
    add_run(tmp_path, "run-one", mtime=T0)
    add_run(tmp_path, "run-two", mtime=T0 + 100)
    insights.mark(tmp_path, at=T0 + 200)
    assert insights.collect(tmp_path)["runs"] == []
    assert [run["run"] for run in insights.collect(tmp_path, everything=True)["runs"]] == [
        "run-one",
        "run-two",
    ]
    assert [run["run"] for run in insights.collect(tmp_path, since=T0 + 50)["runs"]] == ["run-two"]


def test_memory_files_are_listed_only_with_a_memory_directory(tmp_path: Path) -> None:
    memory = tmp_path / "elsewhere" / "memory"
    write(memory / "old-note.md", "old\n", mtime=T0)
    write(memory / "new-note.md", "new\n", mtime=T0 + 100)
    add_run(tmp_path, "run-one", mtime=T0)
    insights.mark(tmp_path, at=T0 + 10)
    assert insights.collect(tmp_path)["documents"]["memory"] == []
    found = insights.collect(tmp_path, memory_dir=memory)
    assert found["documents"]["memory"] == [str(memory / "new-note.md")]
    assert found["new"] is True


def test_collect_names_the_insights_a_new_run_could_confirm_or_contradict(tmp_path: Path) -> None:
    make_doc(tmp_path)
    add_run(tmp_path, "run-one", mtime=T0)
    insights.mark(tmp_path, at=T0 + 10)
    add_run(tmp_path, "run-two", started=T0 + 100, mtime=T0 + 100, backend="agentcore")
    affected = {row["id"]: row for row in insights.collect(tmp_path)["affected_insights"]}
    # I-02 names the task in its title and sits in the category the run's backend names.
    assert set(affected) == {"I-02"}
    assert affected["I-02"]["runs"] == ["run-two"]
    assert affected["I-02"]["why"] == ["same task", "category keyword: agentcore"]


def test_collect_lists_the_commit_subjects_on_main_since_the_recorded_sha(tmp_path: Path) -> None:
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-C", str(tmp_path)]
    processes.run([*git, "init", "-q", "-b", "main"], check=True)
    write(tmp_path / "a.txt", "a\n")
    processes.run([*git, "add", "a.txt"], check=True)
    processes.run([*git, "commit", "-q", "-m", "first subject"], check=True)
    state = insights.mark(tmp_path, at=T0)
    assert len(state["main_sha"]) == 40
    write(tmp_path / "b.txt", "b\n")
    processes.run([*git, "add", "b.txt"], check=True)
    processes.run([*git, "commit", "-q", "-m", "AA-999: second subject"], check=True)
    found = insights.collect(tmp_path)
    assert found["commits"] == ["AA-999: second subject"]
    # Commits alone are context for a refresh, never news: nothing was run or written since.
    assert found["new"] is False


def test_outside_a_repository_the_sha_is_absent_and_no_commit_is_listed(tmp_path: Path) -> None:
    state = insights.mark(tmp_path, at=T0)
    assert state["main_sha"] is None
    assert insights.collect(tmp_path)["commits"] == []


def test_the_cli_writes_only_its_out_file_and_the_state_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    add_run(tmp_path, "run-one", mtime=T0)
    make_doc(tmp_path)
    before = {p for p in tmp_path.rglob("*") if p.is_file()}
    out = tmp_path / "collected.json"
    assert insights.main(["collect", "--root", str(tmp_path), "--all", "--out", str(out)]) == 0
    assert [run["run"] for run in json.loads(out.read_text(encoding="utf-8"))["runs"]] == [
        "run-one"
    ]
    assert insights.main(["collect", "--root", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["runs"][0]["run"] == "run-one"
    assert insights.main(["mark", "--root", str(tmp_path), "--skip", "run-one"]) == 0
    after = {p for p in tmp_path.rglob("*") if p.is_file()}
    assert after - before == {out, tmp_path / ".sdd" / "insights.state.json"}
    assert (
        json.loads((tmp_path / ".sdd" / "insights.state.json").read_text(encoding="utf-8"))[
            "runs_read"
        ]
        == []
    )


def test_the_script_makes_no_network_or_model_call() -> None:
    source = Path(str(insights.__file__)).read_text(encoding="utf-8")
    for name in (
        "boto3",
        "botocore",
        "urllib",
        "requests",
        "socket",
        "http.client",
        "anthropic",
        "strands",
    ):
        assert f"import {name}" not in source and f"from {name}" not in source, name
