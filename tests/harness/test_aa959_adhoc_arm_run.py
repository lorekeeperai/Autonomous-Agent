"""An arm run from a typed prompt - `local_arm_run.py` and the one entry
behind it, `autonomous_agent.harness.adhoc_arm`.

The claims: the task is built from the prompt and nothing of the registry; the launch is the
harness's own (`arm_run._run_task` over the harness parser's namespace); recall is not
scored and the row says why; the gate is on unless `--no-gate`; a polyrepo corpus needs a start
repository, which `auto` asks the store for once; refusals cost nothing; no collector counts such
a run; the root script holds no launch logic and is in no package."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any, Self

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness import scoring, trial_outcome
from autonomous_agent.harness.task import TASKS
from tests.harness.insights_tool import insights
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_NODE_CORPUS, register_samples

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "local_arm_run.py"
PROMPT = "Add a health endpoint\n\n  that answers 200 with the build stamp.\n"
#: The registered estates the launches name: one tree, and many repositories.
MONO = SAMPLE_CORPUS.name
POLY = SAMPLE_NODE_CORPUS.name


@pytest.fixture(autouse=True)
def _samples_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    register_samples(monkeypatch)


def adhoc() -> ModuleType:
    import autonomous_agent.harness.adhoc_arm as module

    return module


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("local_arm_run_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Captured:
    """`abx_benchmark._run_task`, replaced: what the entry handed the harness."""

    def __init__(self, code: int = 0) -> None:
        self.calls: list[tuple[argparse.Namespace, Any, Path]] = []
        self.code = code

    def __call__(self, args: argparse.Namespace, task: Any, report_path: Path) -> int:
        self.calls.append((args, task, report_path))
        return self.code


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> Captured:
    captured = Captured()
    monkeypatch.setattr(abx_benchmark, "_run_task", captured)
    return captured


class ScriptedStore:
    """An MCP client whose `search_spaces` answers a scripted list; counts its calls."""

    def __init__(self, answer: list[dict[str, Any]] | Exception) -> None:
        self.answer = answer
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def list_tools_sync(self) -> list[Any]:
        return []

    def call_tool_sync(self, _tool_use_id: str, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, arguments))
        if isinstance(self.answer, Exception):
            raise self.answer
        return {"status": "success", "content": [{"text": json.dumps(self.answer)}]}


def space(repo: str, branch: str = "master") -> dict[str, Any]:
    return {"space_id": f"{repo}@{branch}", "kind": "space", "score": 0.5}


def test_the_adhoc_task_carries_the_prompt_verbatim_and_no_expected_set() -> None:
    task = adhoc().adhoc_task(PROMPT, corpus=MONO)
    digest = hashlib.sha1(PROMPT.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
    assert task.id == f"adhoc-{digest}"
    assert task.prompt == PROMPT, "verbatim: no strip, no rewrap"
    assert task.corpus == MONO
    assert task.start_repo == ""
    assert isinstance(task.expect_touched, scoring.NoExpectedSet)
    assert tuple(task.expect_touched) == ()
    assert task.modules == () and task.invariant == "" and task.expected_artifacts == ()
    assert task.id not in TASKS
    assert adhoc().is_adhoc(task.id) and not adhoc().is_adhoc(next(iter(TASKS)))
    # The registry is not read: the module names neither the table nor its reader.
    tree = ast.parse(Path(str(adhoc().__file__)).read_text(encoding="utf-8"))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert not names & {"TASKS", "get_task", "parse_tasks", "RETIRED_TASKS"}


def test_the_arm_launch_is_the_harness_launch(harness: Captured) -> None:
    """The entry hands `_run_task` the namespace the harness's own parser builds for the same
    arms - so the argv, the environment, the mounts, the system-prompt rules and the settings of
    arm A and arm B are the harness's by construction - and a task whose prompt is the typed one.
    """
    assert adhoc().main(["--arm", "A+B", "--corpus", MONO, "--prompt", PROMPT]) == 0
    ((args, task, report_path),) = harness.calls
    reference = abx_benchmark.build_parser().parse_args(["--arm", "A+B", "--corpus", MONO])
    own = {"tasks", "run_id", "adhoc", "report"}
    injected = {"bedrock_client", "bedrock_runtime_client", "price_list_client"}
    got = {k: v for k, v in vars(args).items() if k not in own | injected}
    want = {k: v for k, v in vars(reference).items() if k not in own}
    assert got == want
    assert args.arm == ("a", "b")
    assert args.tasks == (task,)
    assert task.prompt == PROMPT
    assert args.run_id.startswith("arm-a+b-")
    assert not args.run_id.startswith(abx_benchmark.RUN_ID_PREFIX)
    assert report_path.parent.name == args.run_id, "the report lives in the run directory"
    # ... and the harness reads the prompt at one place for both agent arms.
    registered = adhoc().adhoc_task(PROMPT, corpus=MONO)
    assert registered.prompt == task.prompt and registered.id == task.id


def test_recall_is_not_scored_and_the_report_says_why(tmp_path: Path) -> None:
    task = adhoc().adhoc_task(PROMPT, corpus=MONO)
    score = scoring.score_diff("", ["ts-a", "ts-b"], task.expect_touched, "", tmp_path, "sha")
    assert score.recall is None
    assert score.recall_reason == "ad hoc prompt - no expected set"
    assert score.recall_reason == trial_outcome.RECALL_REASON_ADHOC
    assert score.overreach == [] and score.overreach_count == 0
    row = score.as_dict()
    assert row["recall"] is None and row["recall_reason"] == "ad hoc prompt - no expected set"
    assert scoring.Score.from_dict(row).overreach == []
    assert trial_outcome.recall_cell(score, "1.0") == trial_outcome.RECALL_CELL_ADHOC
    # A registered task's score is what it was.
    measured = scoring.score_diff("", ["ts-a"], ("ts-a", "ts-b"), "", tmp_path, "sha")
    assert measured.recall == 0.5 and measured.recall_reason == ""
    assert trial_outcome.recall_cell(measured, "0.5") == "0.5"
    # The no-change reason keeps its own cell.
    measured.recall_reason = trial_outcome.recall_reason_no_change("timeout")
    assert trial_outcome.recall_cell(measured, "0.5") == trial_outcome.RECALL_CELL_NO_CHANGE
    # The report: one line under the title, for an ad hoc task only.
    note = adhoc().report_note(task)
    assert note is not None and "not scored" in note and "\n" not in note
    assert adhoc().report_note(next(iter(TASKS.values()))) is None
    source = Path(abx_benchmark.__file__).read_text(encoding="utf-8")
    assert "adhoc_arm.report_note(task)" in source


def test_the_gate_runs_by_default_and_no_gate_skips_it(harness: Captured) -> None:
    assert adhoc().main(["--arm", "B", "--corpus", MONO, "--prompt", PROMPT]) == 0
    assert adhoc().main(["--arm", "B", "--corpus", MONO, "--prompt", PROMPT, "--no-gate"]) == 0
    default, skipped = (call[0] for call in harness.calls)
    assert default.skip_maven is False
    assert skipped.skip_maven is True


def test_a_polyrepo_corpus_requires_a_start_repo_and_a_mono_corpus_does_not(
    harness: Captured,
) -> None:
    """A many-repository corpus needs a start repository and `auto` is the default - the option is
    omitted when the store is to choose; a typed name overrides, `auto` typed out stays accepted;
    a mono corpus needs none."""
    module = adhoc()
    mono, poly = SAMPLE_CORPUS, SAMPLE_NODE_CORPUS
    base = ["--arm", "A+B", "--prompt", PROMPT]
    on_mono = [*base, "--corpus", MONO]
    assert module.main([*base, "--corpus", POLY]) == 0
    assert module.main([*base, "--corpus", POLY, "--start-repo", "auto"]) == 0
    assert module.main([*base, "--corpus", POLY, "--start-repo", "quoting-service"]) == 0
    assert module.main(on_mono) == 0
    assert module.main([*on_mono, "--start-repo", "ts-price-service"]) == 0
    omitted, typed_auto, named, mono_none, mono_named = (call[0].adhoc for call in harness.calls)
    assert omitted.start_repo == "auto" and omitted.typed == "", "the default, not typed"
    assert typed_auto.start_repo == "auto" and typed_auto.typed == "auto"
    assert named.start_repo == "quoting-service"
    assert mono_none.start_repo == "", "a mono corpus runs mono: nothing to choose"
    assert mono_named.start_repo == "ts-price-service"
    # The harness-side guard: a request that reaches it without one is still refused in one line.
    assert module.start_repo_requirement_refusal(module.Adhoc(prompt=PROMPT), mono) is None
    refusal = module.start_repo_requirement_refusal(module.Adhoc(prompt=PROMPT), poly)
    assert refusal is not None and "--start-repo" in refusal and "\n" not in refusal
    assert corpus_module.pin_document_name(POLY) in refusal, "how to list the repositories"
    assert module.start_repo_requirement_refusal(omitted, poly) is None
    # A start repository on a mono corpus selects the many-repository layout.
    assert module.layout_for(mono_named, mono) == "multirepo"
    assert module.layout_for(mono_none, mono) is None


def test_start_repo_defaults_to_auto_and_an_unresolved_auto_is_refused() -> None:
    """The default resolves through the store exactly as `auto` typed out, records
    `start_repo_source: "auto"`, and refuses at $0 naming `--start-repo` when the store has no
    answer."""
    module = adhoc()
    candidates = ["central-ledger", "quoting-service"]
    args = abx_benchmark.build_parser().parse_args(["--arm", "B", "--corpus", POLY])
    args.arm = ("b",)
    task = module.prepare(args, prompt=PROMPT)
    request = args.adhoc
    store = ScriptedStore([space("ts-price-service"), space("central-ledger")])
    resolved, refusal = module.resolve_start(task, request, candidates, open_store=lambda: store)
    assert refusal is None and resolved.start_repo == "central-ledger"
    assert len(store.calls) == 1
    record = request.record(resolved)
    assert record["start_repo_source"] == "auto"
    assert record["adhoc"]["start_repo_typed"] is None, "chosen by default, not typed"
    args = abx_benchmark.build_parser().parse_args(["--arm", "B", "--corpus", POLY])
    args.arm = ("b",)
    task = module.prepare(args, prompt=PROMPT)
    resolved, refusal = module.resolve_start(
        task, args.adhoc, candidates, open_store=lambda: ScriptedStore([])
    )
    assert resolved is task
    assert refusal is not None and "--start-repo" in refusal and "\n" not in refusal


def test_refusals_cost_nothing_and_name_the_option(
    harness: Captured, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    module = adhoc()
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n")
    cases = {
        "--prompt": ["--arm", "B", "--corpus", MONO, "--prompt", "   "],
        "--prompt ": ["--arm", "B", "--corpus", MONO, "--prompt", f"@{empty}"],
        "--prompt  ": ["--arm", "B", "--corpus", MONO, "--prompt", f"@{tmp_path / 'absent.txt'}"],
        "--arm": ["--arm", "Q", "--corpus", MONO, "--prompt", PROMPT],
        "--corpus": ["--arm", "B", "--prompt", PROMPT, "--corpus", "no-such-corpus"],
    }
    for option, argv in cases.items():
        assert module.main(argv) == abx_benchmark.EXIT_PREFLIGHT, argv
        err = capsys.readouterr().err.strip()
        assert option.strip() in err and len(err.splitlines()) == 1, err
    assert harness.calls == [], "no refusal reached the harness"
    # A start repository that is not one of the corpus's.
    task = module.adhoc_task(PROMPT, corpus=POLY)
    request = module.Adhoc(prompt=PROMPT, start_repo="no-such-repo")
    resolved, refusal = module.resolve_start(task, request, ["quoting-service", "ml-api-adapter"])
    assert resolved is task
    assert refusal is not None and "--start-repo no-such-repo" in refusal and "\n" not in refusal
    # A prompt file is read verbatim.
    typed = tmp_path / "prompt.md"
    typed.write_text(PROMPT)
    assert module.main(["--arm", "B", "--corpus", MONO, "--prompt", f"@{typed}"]) == 0
    assert harness.calls[-1][1].prompt == PROMPT


def test_start_repo_auto_asks_the_store_once_and_records_the_choice(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = adhoc()
    candidates = ["central-ledger", "ml-api-adapter", "quoting-service", "sdk-scheme-adapter"]
    task = module.adhoc_task(PROMPT, corpus=POLY)
    store = ScriptedStore(
        [
            space("ts-price-service"),  # another estate's: not a repository of this corpus
            space("quoting-service", "main"),
            space("quoting-service", "main"),  # a second hit of one repository counts once
            space("ml-api-adapter"),
            space("central-ledger"),
            space("sdk-scheme-adapter"),
        ]
    )
    request = module.Adhoc(prompt=PROMPT, start_repo="auto", arms=("a", "b"))
    resolved, refusal = module.resolve_start(task, request, candidates, open_store=lambda: store)
    assert refusal is None
    assert resolved.start_repo == "quoting-service"
    assert resolved.prompt == PROMPT and isinstance(resolved.expect_touched, scoring.NoExpectedSet)
    ((name, arguments),) = store.calls
    assert name == "search_spaces" and arguments["query"] == PROMPT
    err = capsys.readouterr().err
    assert (
        "start repository: quoting-service (chosen by the store from the prompt; "
        "next: ml-api-adapter, central-ledger)"
    ) in err
    assert "arm A" in err, "arm A starts where the store pointed: said once"
    record = request.record(resolved)
    assert record["start_repo"] == "quoting-service"
    assert record["start_repo_source"] == "auto"
    assert record["start_repo_candidates"] == [
        "quoting-service",
        "ml-api-adapter",
        "central-ledger",
        "sdk-scheme-adapter",
    ]
    assert record["adhoc"]["prompt"] == PROMPT
    # A typed repository asks nobody and is recorded as typed.
    typed = module.Adhoc(prompt=PROMPT, start_repo="central-ledger", arms=("b",))
    resolved, refusal = module.resolve_start(
        task, typed, candidates, open_store=lambda: pytest.fail("the store was asked")
    )
    assert refusal is None and resolved.start_repo == "central-ledger"
    assert typed.record(resolved)["start_repo_source"] == "cli"
    assert "arm A" not in capsys.readouterr().err
    # No answer among the corpus's repositories, and an unreachable store: refused, never a default.
    for answer in ([space("ts-price-service")], [], RuntimeError("connection closed")):
        request = module.Adhoc(prompt=PROMPT, start_repo="auto", arms=("b",))
        resolved, refusal = module.resolve_start(
            task, request, candidates, open_store=lambda answer=answer: ScriptedStore(answer)
        )
        assert resolved is task
        assert refusal is not None and "--start-repo" in refusal and "\n" not in refusal
        assert corpus_module.pin_document_name(POLY) in refusal
    # The harness asks at one place, before any probe: the hook is in `_run_task`.
    source = Path(abx_benchmark.__file__).read_text(encoding="utf-8")
    assert source.count("adhoc_arm.resolve_start(") == 1


def test_collectors_skip_adhoc_runs(tmp_path: Path) -> None:
    runs = tmp_path / insights.RUNS_TREE

    def write(name: str, task_id: str) -> None:
        run_dir = runs / name
        run_dir.mkdir(parents=True)
        row = {"task_id": task_id, "arm": "b", "status": "ok", "layout": "mono"}
        (run_dir / "trials.jsonl").write_text(json.dumps(row) + "\n")
        (run_dir / "run-meta.json").write_text(json.dumps({"task": task_id, "backend": "docker"}))

    write("benchmark-contacts-limit-v2-20112026T1200", "contacts-limit-v2")
    write("arm-b-20112026T1300", "adhoc-0123abcd")
    found = insights._all_runs([tmp_path])
    assert [run["run"] for run in found] == ["benchmark-contacts-limit-v2-20112026T1200"]
    # The in-run summary holds no recall for such a row, so no mean counts it.
    task = adhoc().adhoc_task(PROMPT, corpus=MONO)
    score = scoring.score_diff("", ["ts-a"], task.expect_touched, "", tmp_path, "sha")
    assert score.recall is None and score.correct_recall is None


def test_the_root_script_is_thin_and_in_no_package() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = [
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    ]
    assert functions == [], "no logic of its own: argument parsing and the launch are the entry's"
    assert "from autonomous_agent.harness.adhoc_arm import cli" in source
    assert len(source.splitlines()) <= 40
    assert not (ROOT / "__init__.py").exists()
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "local_arm_run.py" in pyproject, "the lint and type-check note names the script"
    for dockerfile in sorted(ROOT.rglob("Dockerfile*")):
        if ".sdd/worktrees" in dockerfile.as_posix().replace(str(ROOT), ""):
            continue
        assert "local_arm_run" not in dockerfile.read_text(encoding="utf-8", errors="replace")
    module = load_script()
    assert module.cli is adhoc().cli
