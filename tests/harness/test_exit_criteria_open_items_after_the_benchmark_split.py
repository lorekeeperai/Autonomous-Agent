"""Exit criteria of the feature that closed the open items left by splitting the plugin from the
arm harness: one fact per requirement. The behaviour of each is in the tests the fact names."""

from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace

from autonomous_agent import project_config
from autonomous_agent.corpus_registry import commands, parents
from autonomous_agent.harness import maven_repo_gate, plugin_hint, run_closing, run_stopped
from extensions.agentcore import corpus_publish, deploy_config
from tests.harness import recorded_runs
from tests.unit import (
    test_aa935_checkout_guard_unit_helper_imports_and_container_test_image as import_rule,
)

ROOT = Path(__file__).resolve().parents[2]
HARNESS_TESTS = ROOT / "tests" / "harness"
UNIT_TESTS = ROOT / "tests" / "unit"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_exit_criteria_open_items_after_the_benchmark_split() -> None:
    guide = " ".join(_text(ROOT / "docs" / "operator-guide.md").split())

    # 1. A parent POM outside the repository is kept with the corpus, the gate prepares the build
    #    from it, and what the corpus does not hold is said in one line.
    assert parents.PARENTS_DIRNAME == ".parent-poms"
    assert "prepare" in maven_repo_gate.gate_repository.__annotations__
    line = parents.unresolved_line({"unresolved": {"g:a:1": ["one", "two"]}})
    assert line.startswith("gate: 2 repositories name a parent POM")
    assert "--parent-pom <file>" in line and "--parent-pom" in guide
    assert (HARNESS_TESTS / "test_parent_pom_outside_the_repository.py").is_file()

    # 2. The closing summary says what the gate verified when that is less than what changed.
    partial = SimpleNamespace(
        detail={"gate": {"coverage": {"changed": 3, "verified": 0, "unmeasured": ["a", "b"]}}}
    )
    note = run_closing.gate_coverage_note(partial)
    assert note == "gate verified 0 of 3 changed repositories (unmeasured: a, b)"
    whole = SimpleNamespace(detail={"gate": {"coverage": {"changed": 2, "verified": 2}}})
    assert run_closing.gate_coverage_note(whole) is None

    # 3. A publish asks before it sends: only the refusal of a corpus with no chunk received
    #    starts an upload.
    assert corpus_publish.chunk_count(1, 1) == 1
    refusal = {"error": "0 of 4 chunks received for sample"}
    assert corpus_publish._not_installed(refusal, "sample", 4)
    assert not corpus_publish._not_installed(
        {"error": "10 of 20 chunks received for sample"}, "sample", 20
    )

    # 4. A deploy reads its extra distributions from the project file; none by default.
    assert "extra_dists" in deploy_config.TOP_LEVEL_KEYS
    assert deploy_config.DeployConfig.__dataclass_fields__["extra_dists"].default == ()
    with project_config.packaged_defaults_only():
        assert project_config.default("deploy.extra_dists", "agentcore") == []

    # 5. A plugin directory that is not installed is named with the command that installs it.
    assert callable(plugin_hint.uninstalled_plugins) and callable(plugin_hint.print_once)
    assert (HARNESS_TESTS / "test_plugin_hint.py").is_file()

    # 6. The tests of the harness are in its own suite, on the suite's sample task and corpus.
    assert (HARNESS_TESTS / "launch_support.py").is_file()
    assert len(list(HARNESS_TESTS.glob("test_*.py"))) > 250

    # 7. The sweeps of recorded runs have a fixture run to read where there is no recorded one.
    fixture = ROOT / "tests" / "fixtures" / "recorded_run"
    assert recorded_runs.run_dirs(fixture), f"{fixture} holds no run directory"

    # 8. The harness tests are type-checked with the product.
    lint = tomllib.loads(_text(ROOT / "pyproject.toml"))["tool"]["mypy"]["packages"]
    assert "tests.harness" in lint

    # 9. The verdict word is the harness's own; a line recorded with the earlier word is read.
    with project_config.packaged_defaults_only():
        assert project_config.default("harness.verdict_word") == "run"
    assert run_stopped.verdict_text("PASS") == f"{run_stopped.VERDICT_WORD}: PASS"
    for word in run_stopped.RECORDED_VERDICT_WORDS:
        assert run_stopped.read_verdict(f"{word}: PASS") == "PASS"
    assert len(run_stopped.RECORDED_VERDICT_WORDS) >= 1

    # 10. The delivery wording of the documents is asserted without a recorded run.
    delivery = _text(UNIT_TESTS / "test_exit_criteria_delivery_contract.py")
    assert "def test_the_documents_carry_the_delivery_wording" in delivery

    # 11. A Maven estate of one is offered the mono layout by a refresh.
    estate_of_one = {
        "layout": "multirepo",
        "source_kind": "space",
        "members": [{"name": "one", "toolchain": "maven"}],
    }
    assert commands._mono_offered(estate_of_one)
    assert not commands._mono_offered({**estate_of_one, "layout": "mono"})
    assert (UNIT_TESTS / "test_refresh_offers_mono.py").is_file()

    # 12. What a test may import from the suites is a rule, not a list.
    assert not hasattr(import_rule, "UNIT_HELPER_IMPORTS")
    assert import_rule.allowed_from_the_suites("tests.harness.launch_support")
    assert not import_rule.allowed_from_the_suites("tests.harness.no_such_module")
