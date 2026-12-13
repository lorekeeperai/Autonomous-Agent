"""The local launchers accept a registered corpus - layout, start repository, the run's
toolchain on a mixed estate, the drift warning and the run record."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.corpus_registry import registry
from autonomous_agent.harness import abx_harness, adhoc_arm
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    default_layout,
    drift_line,
    drifted_members,
    mixed_estate_line,
    polyrepo_layout_refusal,
    registered_document,
    registered_layout_refusal,
    registration_record,
    run_toolchain,
    toolchain_counts,
    ungateable_refusal,
)
from autonomous_agent.harness.corpus import REGISTRY, get_corpus
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_NODE_CORPUS, register_samples
from tests.unit.corpus_estate import Estate, make_estate

REPO = Path(__file__).resolve().parents[2]
PROMPT = "Make the cart refuse an empty basket."


class Reached(Exception):
    """The launch got past its corpus, layout and start-repository checks."""


@pytest.fixture(autouse=True)
def _built_in_corpora(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two built-in corpora stand beside the registered ones: a mono Maven estate and a
    many-repository Node estate."""
    register_samples(monkeypatch)


@pytest.fixture
def estate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Estate:
    made = make_estate(tmp_path, monkeypatch)
    for key, value in made.env.items():
        monkeypatch.setenv(key, value)
    return made


@pytest.fixture
def launch(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Any:
    """Run the local script's `main` up to the store look: everything before it is the corpus,
    layout, start-repository and toolchain checks. Returns `(exit code or "reached", stderr)`."""
    seen: dict[str, Any] = {}

    def stop(arms: Any, **_kw: Any) -> Any:
        raise Reached

    monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", stop)
    monkeypatch.setattr(abx_benchmark, "provider_region_refusal", lambda env: None)
    monkeypatch.setattr(abx_benchmark, "resolve_model", lambda model, **_kw: ("test-model", None))
    monkeypatch.setattr(abx_benchmark, "export_role_models", lambda *a, **k: None)

    def run(*argv: str, store: Any = None) -> tuple[Any, str]:
        if store is not None:
            monkeypatch.setattr(adhoc_arm, "_open_store", lambda: store)
        try:
            code: Any = adhoc_arm.main(["--arm", "B", "--prompt", PROMPT, "--dry-run", *argv])
        except Reached:
            code = "reached"
        seen["err"] = capsys.readouterr().err
        return code, seen["err"]

    return run


def test_a_registered_corpus_is_many_repository_by_default(estate: Estate) -> None:
    estate.run("add-corpus", "--hyperspace", "Payments")
    corpus = get_corpus("Payments")
    assert default_layout(corpus) == "multirepo"
    assert registered_layout_refusal("multirepo", corpus) is None
    assert registered_document(corpus) == registry.load("Payments")
    assert registered_document(REGISTRY[SAMPLE_NODE_CORPUS.name]) is None


def test_layout_mono_holds_for_a_mono_registration_and_is_refused_otherwise(estate: Estate) -> None:
    estate.run("add-corpus", "--hyperspace", "Payments")
    estate.run("add-corpus", "--space", "ledger@main", "--layout", "mono")
    many, mono = get_corpus("Payments"), get_corpus("ledger@main")
    line = registered_layout_refusal("mono", many)
    assert (
        line
        and line.startswith("--layout mono")
        and "add-corpus --space" in line
        and "\n" not in line
    )
    assert registered_layout_refusal("mono", mono) is None and default_layout(mono) == "mono"
    line = registered_layout_refusal("multirepo", mono)
    assert line and "--layout mono" in line and "--start-repo" in line
    # A built-in corpus takes none of it: it keeps its own refusal.
    for built_in in REGISTRY.values():
        assert registered_layout_refusal("mono", built_in) is None
        assert registered_layout_refusal("multirepo", built_in) is None
    assert f"polyrepo corpus '{SAMPLE_NODE_CORPUS.name}'" in (
        polyrepo_layout_refusal("mono", SAMPLE_NODE_CORPUS) or ""
    )


def test_a_start_repository_outside_the_corpus_is_refused_naming_the_option(
    estate: Estate, launch: Any
) -> None:
    estate.run("add-corpus", "--hyperspace", "Payments")
    code, err = launch("--corpus", "Payments", "--start-repo", "cart")
    assert code == abx_benchmark.EXIT_PREFLIGHT
    assert "--start-repo cart: not a repository of this corpus (3 candidates)" in err
    code, err = launch("--corpus", "Payments", "--start-repo", "ledger")
    assert code == "reached"
    code, err = launch("--corpus", "Nowhere")
    assert code == abx_benchmark.EXIT_PREFLIGHT
    assert "--corpus" in err and "registered: Payments" in err and "add-corpus" in err


def test_the_run_toolchain_is_the_start_repositorys_else_the_corpus(estate: Estate) -> None:
    estate.run("add-corpus", "everything", "--hyperspace", "Payments", "--hyperspace", "Front")
    corpus = get_corpus("everything")
    assert corpus.toolchain == "maven"
    assert run_toolchain(corpus, "web") == ("node", "start_repo")
    assert run_toolchain(corpus, "ledger") == ("maven", "start_repo")
    assert run_toolchain(corpus, "docs") == ("maven", "corpus")
    assert run_toolchain(corpus, None) == ("maven", "corpus")
    bare = dataclasses.replace(corpus, toolchain="none")
    assert run_toolchain(bare, "docs") == ("maven", "default")
    assert run_toolchain(REGISTRY[SAMPLE_NODE_CORPUS.name], "quote-api") == ("node", "corpus")
    assert run_toolchain(REGISTRY[SAMPLE_CORPUS.name], None) == ("maven", "corpus")


def test_the_mixed_estate_line_counts_each_toolchain(estate: Estate, launch: Any) -> None:
    estate.run("add-corpus", "everything", "--hyperspace", "Payments", "--hyperspace", "Front")
    corpus = get_corpus("everything")
    assert toolchain_counts(corpus) == {"node": 2, "maven": 2, "none": 1}
    assert mixed_estate_line(corpus, "node") == (
        "mixed estate: 2 node, 2 maven, 1 without a toolchain; arm X builds with node"
    )
    code, err = launch("--corpus", "everything", "--start-repo", "web")
    assert code == "reached"
    assert "mixed estate: 2 node, 2 maven, 1 without a toolchain; arm X builds with node" in err


def test_a_corpus_without_a_gateable_toolchain_is_refused_unless_the_gate_is_off(
    estate: Estate, launch: Any
) -> None:
    code, out, _ = estate.run("add-corpus", "--space", "docs@main")
    assert code == 0 and "warning: no repository has a Node or Maven toolchain" in out
    corpus = get_corpus("docs@main")
    line = ungateable_refusal(corpus, gate_enabled=True)
    assert line and "--no-gate" in line and "docs@main" in line
    assert ungateable_refusal(corpus, gate_enabled=False) is None
    assert ungateable_refusal(REGISTRY[SAMPLE_NODE_CORPUS.name], gate_enabled=True) is None
    code, err = launch("--corpus", "docs@main")
    assert code == abx_benchmark.EXIT_PREFLIGHT and "--no-gate" in err
    code, err = launch("--corpus", "docs@main", "--no-gate")
    assert code == "reached"


def test_the_drift_line_names_moved_pins_and_is_a_warning(estate: Estate) -> None:
    estate.run("add-corpus", "--hyperspace", "Payments")
    document = registry.load("Payments")
    in_step = {row["space_id"]: row["pinned_sha"] for row in document["members"]}
    assert drift_line(document, in_step) is None and drifted_members(document, in_step) == []
    assert drift_line(document, {}) is None, "a space the listing lacks is check-corpus's to name"
    moved = {**in_step, "ledger@main": "f" * 40, "docs@main": "e" * 40}
    assert drifted_members(document, moved) == ["docs", "ledger"]
    assert drift_line(document, moved) == (
        "> warning: corpus Payments: the store has moved past 2 of 3 pins (docs, ledger) - "
        "refresh-corpus Payments"
    )
    source = Path(abx_benchmark.__file__).read_text(encoding="utf-8")
    assert "drift_line(registration, health.space_pins)" in source
    health = abx_harness.LorekeeperHealth(True, "", 3, 9, 1.0, space_pins=moved)
    assert "space_pins" not in health.as_dict()
    assert health == abx_harness.LorekeeperHealth(True, "", 3, 9, 1.0)


def test_run_meta_records_the_registration_digest_and_toolchain_source(estate: Estate) -> None:
    estate.run("add-corpus", "everything", "--hyperspace", "Payments", "--hyperspace", "Front")
    document = registry.load("everything")
    record = registration_record(document, ["ledger"])
    assert record == {
        "digest": registry.digest(document),
        "source_kind": "hyperspace",
        "source_ids": ["Payments", "Front"],
        "generated_at": "2026-11-20T14:00:00Z",
        "drift": ["ledger"],
    }
    source = Path(abx_benchmark.__file__).read_text(encoding="utf-8")
    assert '"corpus_registration": registration_record(registration, registration_drift)' in source
    assert '"toolchain_source": toolchain_source' in source


def test_local_arm_run_dry_run_accepts_a_registered_corpus_without_a_start_repo(
    estate: Estate, launch: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    estate.run("add-corpus", "--hyperspace", "Front")

    class Store:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def list_tools_sync(self) -> list[Any]:
            return []

        def call_tool_sync(self, _id: str, name: str, arguments: dict[str, Any]) -> Any:
            import json

            answer = [{"space_id": "cart@develop", "kind": "space", "score": 0.9}]
            return {"status": "success", "content": [{"text": json.dumps(answer)}]}

    # The root script hands its arguments to the same entry.
    assert "adhoc_arm" in (REPO / "local_arm_run.py").read_text(encoding="utf-8")
    code, err = launch("--corpus", "Front", store=Store())
    assert code == "reached", err
    assert "start repository: cart (chosen by the store from the prompt" in err
    assert "mixed estate: 2 node, 0 maven, 0 without a toolchain; arm X builds with node" in err


def test_a_built_in_corpus_prints_and_records_what_it_did(estate: Estate, launch: Any) -> None:
    # The estate's cache holds no checkout of the built-in: its own refusal, word for word.
    code, err = launch("--corpus", SAMPLE_CORPUS.name)
    assert code == abx_benchmark.EXIT_PREFLIGHT
    assert err.startswith("corpus not found at ") and err.count("\n") == 1
    assert "mixed estate" not in err and "start repository" not in err
    assert registered_document(get_corpus(SAMPLE_CORPUS.name)) is None
    for built_in in REGISTRY.values():
        assert ungateable_refusal(built_in, gate_enabled=True) is None
        assert toolchain_counts(built_in) == {"node": 0, "maven": 0, "none": 0}


def test_a_corpus_named_by_a_space_id_launches_as_an_estate_of_one(
    estate: Estate, launch: Any
) -> None:
    estate.run("add-corpus", "--space", "cart@develop")
    code, err = launch("--corpus", "cart@develop")
    assert code == "reached", err
    assert "start repository: cart (the corpus's only repository)" in err
    assert "mixed estate: 1 node, 0 maven, 0 without a toolchain; arm X builds with node" in err
    estate.run("add-corpus", "--space", "ledger@main", "--layout", "mono")
    code, err = launch("--corpus", "ledger@main")
    assert code == "reached", err
    assert "start repository" not in err and "mixed estate" not in err
