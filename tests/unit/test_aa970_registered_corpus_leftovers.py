"""The hosted ad hoc report name, `remove-corpus` and its cache, `unpublish-corpus`."""

from __future__ import annotations

import io
import shutil
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.corpus_registry import registry
from autonomous_agent.harness import adhoc_arm
from extensions.agentcore import corpus_publish, orchestrator_server
from tests.harness.launch_support import SAMPLE_NODE_CORPUS, register_sample_node_task
from tests.unit.corpus_estate import Estate, make_estate
from tests.unit.test_agentcore_orchestrator import (
    INVOCATION_A,
    _ctx,
    _join,
    _passing_report,
    _server,
)


@pytest.fixture(autouse=True)
def _two_built_in_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two names kept as built-in for every test here, beside what is registered in code."""
    monkeypatch.setattr(registry, "BUILT_IN_NAMES", ("mojaloop", "train-ticket"))


@pytest.fixture
def estate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Estate:
    made = make_estate(tmp_path, monkeypatch)
    for key, value in made.env.items():
        monkeypatch.setenv(key, value)
    return made


def _orchestrator(tmp_path: Path) -> tuple[Any, Any]:
    app, state, _ = _server(
        tmp_path,
        run_task=_passing_report,
        preflight=lambda **facts: SimpleNamespace(ok=True, refusal=""),
    )

    def invoke(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        answer: Mapping[str, Any] = app.invoke(dict(payload), _ctx(INVOCATION_A))
        return answer

    return state, invoke


def test_hosted_adhoc_report_is_named_arm_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    register_sample_node_task(monkeypatch)
    paths: list[Path] = []

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        paths.append(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("# arm\n", encoding="utf-8")
        return 0

    app, state, _ = _server(tmp_path, run_task=run_task)
    answer = app.invoke(
        {
            "action": "arm",
            "arm": "B",
            "prompt": "add a health endpoint",
            "corpus": SAMPLE_NODE_CORPUS.name,
            "start_repo": "auto",
            "no_gate": True,
            "overrides": {},
        },
        _ctx(INVOCATION_A),
    )
    assert answer["status"] == "accepted", answer
    _join(state, INVOCATION_A)
    assert [p.name for p in paths] == [adhoc_arm.REPORT_NAME] == ["ARM_REPORT.md"]
    report = app.invoke({"action": "report", "invocation_id": INVOCATION_A}, _ctx(INVOCATION_A))
    assert Path(report["report_path"]).name == "ARM_REPORT.md" and report["report"] == "# arm\n"
    assert orchestrator_server.ABX_REPORT_NAME != "ARM_REPORT.md", "a registered task keeps its own"


def test_remove_corpus_removes_its_cache_and_layout(estate: Estate) -> None:
    estate.run("add-corpus", "--hyperspace", "Front")
    layout = estate.cache / "Front-abx-multirepo"
    layout.mkdir()
    (layout / "marker").write_text("x", encoding="utf-8")
    other = estate.cache / "Frontier"
    other.mkdir()
    code, out, err = estate.run("remove-corpus", "Front")
    assert (code, err) == (0, "")
    assert not (estate.cache / "Front").exists() and not layout.exists()
    assert other.is_dir(), "a directory that only shares a prefix stays"
    assert f"removed cache: {estate.cache / 'Front'}" in out
    assert f"removed cache: {layout}" in out
    assert estate.files() == []


def test_remove_corpus_keep_cache(estate: Estate) -> None:
    estate.run("add-corpus", "--hyperspace", "Front")
    code, out, _ = estate.run("remove-corpus", "Front", "--keep-cache")
    assert code == 0 and estate.files() == []
    assert (estate.cache / "Front" / "web").is_dir()
    assert f"cache left in place: {estate.cache / 'Front'}" in out


def test_remove_corpus_never_touches_a_builtin_cache(estate: Estate) -> None:
    builtin = estate.cache / "mojaloop"
    builtin.mkdir(parents=True)
    estate.run("add-corpus", "--space", "cart@develop")
    # A registration whose derived layout directory is a built-in corpus's own cache.
    estate.run("add-corpus", "moja", "--space", "web@main")
    (estate.cache / "moja-abx-multirepo").symlink_to(builtin, target_is_directory=True)
    code, _, err = estate.run("remove-corpus", "mojaloop")
    assert code == 2 and "no registered corpus mojaloop" in err and builtin.is_dir()
    code, _, _ = estate.run("remove-corpus", "moja")
    assert code == 0 and builtin.is_dir(), "a link out of the corpus's own directories is unlinked"
    assert not (estate.cache / "moja-abx-multirepo").exists()
    # A cache directory that resolves outside the corpus cache is left and named.
    outside = estate.root / "elsewhere"
    outside.mkdir()
    (outside / "keep").write_text("x", encoding="utf-8")
    cart = estate.cache / registry.dir_name("cart@develop")
    assert cart.is_dir()
    shutil.rmtree(cart)
    cart.parent.joinpath(cart.name).symlink_to(outside, target_is_directory=True)
    code, _, _ = estate.run("remove-corpus", "cart@develop")
    assert code == 0 and (outside / "keep").is_file()
    assert not cart.is_symlink()


def test_unpublish_corpus_removes_the_published_copy(estate: Estate, tmp_path: Path) -> None:
    estate.run("add-corpus", "--hyperspace", "Front")
    document = registry.load("Front", estate.env)
    state, invoke = _orchestrator(tmp_path)
    corpus_publish.publish(document, estate.env, out=io.StringIO(), invoke=invoke, chunk_bytes=4096)
    corpora = Path(state.root) / "corpora"
    mount = {registry.REGISTRY_DIR_ENV: str(orchestrator_server.corpus_registry_dir(state.root))}
    layout = corpora / "Front-abx-multirepo"
    layout.mkdir()
    assert (corpora / "Front").is_dir() and registry.registered_names(mount) == ["Front"]
    out = io.StringIO()
    assert corpus_publish.unpublish("Front", estate.env, out=out, invoke=invoke) == 0
    assert not (corpora / "Front").exists() and not layout.exists()
    assert registry.registered_names(mount) == []
    assert out.getvalue().startswith("unpublish Front: removed ")
    assert registry.load("Front", estate.env) == document, "the operator's own registration stays"


def test_unpublish_refuses_a_builtin_and_an_unknown_name(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, invoke = _orchestrator(tmp_path)
    corpora = Path(state.root) / "corpora"
    (corpora / "mojaloop").mkdir(parents=True)
    sent: list[Mapping[str, Any]] = []

    def counting(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        sent.append(payload)
        return invoke(payload)

    with pytest.raises(corpus_publish.PublishRefusal, match="built-in corpus"):
        corpus_publish.unpublish("mojaloop", estate.env, out=io.StringIO(), invoke=counting)
    assert sent == [], "refused before the orchestrator is asked"
    with pytest.raises(corpus_publish.PublishRefusal, match="Nowhere is not published"):
        corpus_publish.unpublish("Nowhere", estate.env, out=io.StringIO(), invoke=counting)
    # The orchestrator refuses a built-in name on its own as well.
    answer = invoke({"action": "unpublish_corpus", "name": "mojaloop"})
    assert "built-in corpus" in answer["error"] and (corpora / "mojaloop").is_dir()
    answer = invoke({"action": "unpublish_corpus", "name": "../escape"})
    assert answer.get("error") and "not published" in answer["error"]
    # The command of the product CLI: one line on stderr, exit 2.
    monkeypatch.setattr(corpus_publish, "_default_invoke", lambda env: counting)
    code, _, err = estate.run("unpublish-corpus", "train-ticket")
    assert code == 2 and err.startswith("unpublish-corpus: ") and "built-in corpus" in err
    code, _, err = estate.run("unpublish-corpus", "Nowhere")
    assert code == 2 and "Nowhere is not published" in err and len(err.splitlines()) == 1
