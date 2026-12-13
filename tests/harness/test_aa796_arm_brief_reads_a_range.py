"""The agent arms' environment text tells the agent to read the lines it needs.

Shell reads that each return over ten thousand characters carry a large share of the result text
a session re-reads on every later turn. One sentence, the same for every agent arm on every layout
and backend, is appended after the working-environment block; the pipeline's text carries none.
What an arm was told is `environment-preamble-arms.txt`.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness, abx_sections
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import multirepo as multirepo_mod
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.corpus import REGISTRY, Corpus
from autonomous_agent.harness.task import TASKS, Task
from tests.harness.contained_arms_support import _Daemon, _run
from tests.harness.launch_support import SAMPLE_NODE_CORPUS, SAMPLE_NODE_TASK, register_samples
from tests.harness.test_kept_worktrees import _repo

ROW = "AA-796"


def _sentence() -> str:
    return dict(multirepo_mod.ARM_COST_BRIEF)[ROW]


def test_the_sentence_asks_for_a_range_or_a_search_and_says_why() -> None:
    sentence = _sentence()
    lowered = sentence.lower()
    for phrase in ("line range", "search", "whole file", "rest of the session"):
        assert phrase in lowered, phrase
    # One sentence, short: it is re-read on every turn of every agent arm.
    assert sentence.count(". ") == 0 and sentence.endswith(".")
    assert len(sentence) <= 170
    assert sentence in multirepo_mod.arm_cost_brief()
    assert multirepo_mod.arm_cost_brief().startswith(multirepo_mod.ARM_COST_BRIEF_HEADING)


def test_the_brief_names_no_estate_store_or_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    register_samples(monkeypatch)
    lowered = multirepo_mod.arm_cost_brief().lower()
    names = {c.name for c in REGISTRY.values()} | set(TASKS)
    names |= {t.start_repo for t in TASKS.values() if t.start_repo}
    names |= {c.service_glob.rstrip("*") for c in REGISTRY.values() if c.service_glob.rstrip("*")}
    for name in sorted(names) + ["lorekeeper", "space", "mcp"]:
        assert name.lower() not in lowered, name


@pytest.mark.parametrize(
    "preamble",
    [
        multirepo_mod.contained_preamble(
            "svc-alpha", ["svc-alpha", "svc-beta"], estate="/e", scratch="/s"
        ),
        multirepo_mod.mono_preamble(["svc-alpha", "svc-beta"]),
        multirepo_mod.mono_preamble([]),
    ],
    ids=["multirepo", "mono", "mono-without-a-listing"],
)
def test_every_layouts_arm_text_ends_with_the_brief(preamble: str) -> None:
    text = multirepo_mod.arms_text(preamble)
    brief = multirepo_mod.arm_cost_brief()
    assert text.endswith("\n" + brief + "\n")
    # The layout's own block is kept byte for byte in front of it; with none, the brief opens the
    # appended text the way a block does.
    assert text.startswith(preamble if preamble else "\n\n---\n")
    assert text.count(brief) == 1
    assert _sentence() in text


def _mono_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str, service_glob: str
) -> tuple[Path, dict[str, Any]]:
    seen: dict[str, Any] = {}

    def fake_agent(task: Any, worktree: Path, stream: Path, *args: Any, **kw: Any) -> Any:
        seen.update(kw)
        Path(stream).write_text("", encoding="utf-8")
        return Metrics(), "ok", ""

    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "write_mcp_config", lambda path: path)
    monkeypatch.setattr(abx_harness, "write_other_mcp_config", lambda path, project=None: None)
    monkeypatch.setattr(abx_harness, "capture_diff", lambda *a, **k: "")
    monkeypatch.setattr(abx_harness, "touched_services", lambda *a, **k: [])
    monkeypatch.setattr(abx_harness, "restore_ownership", lambda *a, **k: "n/a")
    monkeypatch.setattr(abx_harness, "record_test_repairs", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "_record_overreach_notes", lambda *a, **k: None)
    root, sha = _repo(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(
        name="synthetic", clone_url="", branch="master", pinned_sha=sha, service_glob=service_glob
    )
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    gate = abx_harness.Gate(enabled=False, runtime=None)
    abx_harness.run_trial(
        task, arm, 1, run_dir, corpus, root, gate, None, 1, artifacts_dir=tmp_path / "art"
    )
    return run_dir, seen


@pytest.mark.parametrize("arm", ["a", "b"])
@pytest.mark.parametrize("service_glob", ["*", "no-such-prefix-*"], ids=["listing", "no-listing"])
def test_a_mono_trial_sends_both_agent_arms_the_brief_and_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str, service_glob: str
) -> None:
    run_dir, seen = _mono_trial(tmp_path, monkeypatch, arm, service_glob)
    recorded = (run_dir / "environment-preamble-arms.txt").read_text(encoding="utf-8")
    assert seen["prompt_suffix"] == recorded
    assert recorded.endswith("\n" + multirepo_mod.arm_cost_brief() + "\n")
    # The pipeline's file - the layout's block alone, absent where there is none - has no brief.
    own = run_dir / "environment-preamble.txt"
    listed = own.read_text(encoding="utf-8") if own.is_file() else ""
    assert multirepo_mod.ARM_COST_BRIEF_HEADING not in listed
    assert recorded == multirepo_mod.arms_text(listed)
    assert own.is_file() is (service_glob == "*")


def _multirepo_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[tuple[tuple[Any, ...], dict[str, Any]]]]:
    """Drive `run_multirepo_trial` for arm A with every paid or operator-bound seam stubbed; return
    the run dir and the `run_agent_arm` calls (args, kwargs) it made."""
    run_dir = _run(tmp_path)
    bare = tmp_path / "bare"
    bare.mkdir()
    start_repo = SAMPLE_NODE_TASK.start_repo
    estate = abx_harness.Estate(
        bare=bare, services=["ledger-api", start_repo], daemon=_Daemon(bare)
    )
    task = Task(
        id="t",
        title="t",
        prompt="do the thing",
        hypothesis="h",
        start_repo=start_repo,
        expect_touched=(start_repo,),
        corpus=SAMPLE_NODE_CORPUS.name,
    )
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_arm(*args: Any, **kwargs: Any) -> tuple[Metrics, str, str]:
        calls.append((args, kwargs))
        Path(args[2]).write_text("", encoding="utf-8")
        return Metrics(), "ok", ""

    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_arm)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "write_other_mcp_config", lambda path, project=None: None)
    monkeypatch.setattr(abx_harness, "record_test_repairs", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "_record_overreach_notes", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "restore_ownership", lambda *a, **k: "n/a")
    abx_harness.run_multirepo_trial(
        task,
        "a",
        1,
        run_dir,
        SAMPLE_NODE_CORPUS,
        tmp_path / "root",
        estate,
        abx_harness.Gate(enabled=False, toolchain="node"),
        None,
        5,
        artifacts_dir=tmp_path / "artifacts",
        require_sandbox=False,
        launcher=None,
    )
    return run_dir, calls


def test_a_multirepo_trial_sends_the_agent_arm_the_brief_and_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, calls = _multirepo_trial(tmp_path, monkeypatch)
    ((_, kwargs),) = calls
    recorded = (run_dir / "environment-preamble-arms.txt").read_text(encoding="utf-8")
    assert kwargs["prompt_suffix"] == recorded
    assert recorded.endswith("\n" + multirepo_mod.arm_cost_brief() + "\n")
    own = (run_dir / "environment-preamble.txt").read_text(encoding="utf-8")
    assert multirepo_mod.ARM_COST_BRIEF_HEADING not in own


# The two trial bodies (`run_trial` and `run_multirepo_trial` drive them).
@pytest.mark.parametrize("function", ["_mono_trial_phases", "_multirepo_trial_phases"])
def test_the_pipeline_is_sent_its_own_text_on_both_layouts(function: str) -> None:
    tree = ast.parse(inspect.getsource(getattr(abx_harness, function)))
    sent: dict[str, set[str]] = {}
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and getattr(call.func, "id", "") in (
            "run_agent_arm",
            "run_arm_x",
        ):
            for keyword in call.keywords:
                if keyword.arg == "prompt_suffix":
                    sent.setdefault(call.func.id, set()).add(ast.unparse(keyword.value))  # type: ignore[attr-defined]
    assert sent == {"run_agent_arm": {"arms_preamble"}, "run_arm_x": {"preamble"}}
    # One writer of the arms' text per layout, and it is the shared one.
    assert "arms_text(" in ast.unparse(tree)


def test_the_deviation_is_dated_and_recorded_by_every_entry_point() -> None:
    deviation = abx_harness.ARM_COST_BRIEF_DEVIATION
    for phrase in (
        "12/11/2026",
        ROW,
        "every agent arm",
        "`multirepo.ARM_COST_BRIEF`",
        "`environment-preamble-arms.txt`",
        "arm X",
        "not comparable",
    ):
        assert phrase in deviation, phrase
    tree = ast.parse(inspect.getsource(abx_harness))
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    harness = ast.unparse(main)
    assert harness.index("MONO_LISTING_DEVIATION") < harness.index("ARM_COST_BRIEF_DEVIATION")
    assert harness.index("ARM_COST_BRIEF_DEVIATION") < harness.index("write_run_meta(")
    functions = [
        ast.unparse(n)
        for n in ast.walk(ast.parse(inspect.getsource(abx_benchmark)))
        if isinstance(n, ast.FunctionDef) and "BLAST_RADIUS_DEVIATION" in ast.unparse(n)
    ]
    assert functions
    assert functions[0].index("MONO_LISTING_DEVIATION") < functions[0].index(
        "ARM_COST_BRIEF_DEVIATION"
    )


def test_the_report_shows_what_the_agent_arms_were_told(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    listed = multirepo_mod.mono_preamble(["svc-alpha"])
    (run / "environment-preamble.txt").write_text(listed, encoding="utf-8")
    # A run that recorded one text: the report says nothing more.
    before = "\n".join(abx_sections.render(abx_sections.collect(run, task, [])))
    assert abx_sections.ARMS_TEXT_LEAD not in before
    (run / "environment-preamble-arms.txt").write_text(
        multirepo_mod.arms_text(listed), encoding="utf-8"
    )
    inventory = abx_sections.collect(run, task, [])
    assert inventory.arms_prompt_suffix == multirepo_mod.arms_text(listed)
    body = "\n".join(abx_sections.render(inventory))
    assert abx_sections.ARMS_TEXT_LEAD in body
    assert body.index(abx_sections.ARMS_TEXT_LEAD) < body.index(_sentence())
