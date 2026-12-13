"""Corpus registration from the store, end to end.

Hermetic: a scripted hyperspace reader and store listing, local bare repositories as remotes, no
network, no model call. Eight points, over one temp estate.
"""

from __future__ import annotations

import ast
import io
import json
import tomllib
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from autonomous_agent import cli
from autonomous_agent.corpus_registry import commands, registry
from autonomous_agent.harness import (
    abx_harness,
    adhoc_arm,
    maven_repo_gate,
    node_gate,
)
from autonomous_agent.harness import (
    arm_run as abx_benchmark,
)
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.abx_harness import (
    Gate,
    drift_line,
    member_toolchains,
    registered_layout_refusal,
)
from autonomous_agent.harness.corpus import (
    REGISTRY,
    corpus_present,
    corpus_root,
    ensure_corpus,
    get_corpus,
)
from autonomous_agent.harness.maven import GateResult
from autonomous_agent.harness.task import Task
from extensions.agentcore import client, corpus_publish, orchestrator_server
from extensions.agentcore.constants import CORPUS_REGISTRATION_KEY, STATE_COMPLETED, STATE_FAILED
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_NODE_CORPUS, register_samples
from tests.unit.corpus_estate import BASE, Estate, make_estate
from tests.unit.test_agentcore_orchestrator import (
    INVOCATION_A,
    INVOCATION_B,
    _ctx,
    _join,
    _passing_report,
    _read_state,
    _server,
)
from tests.unit.test_exit_criteria_agentcore_deployment import (
    test_the_guide_says_how_to_register_a_corpus_and_launch_on_it as guide_section_check,
)

REPO = Path(__file__).resolve().parents[2]
PROMPT = "Make the cart refuse an empty basket."


@pytest.fixture(autouse=True)
def _two_built_in_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two names kept as built-in for every test here, beside what is registered in code."""
    monkeypatch.setattr(registry, "BUILT_IN_NAMES", ("mojaloop", "train-ticket"))


class Reached(Exception):
    """The launch passed its corpus, layout and start-repository checks."""


def _document(estate: Estate, file_name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((estate.registry / file_name).read_text(encoding="utf-8"))
    return loaded


def _criterion_1_registration(estate: Estate) -> None:
    # One hyperspace; one of its spaces was ingested from a local path, one URL carried a secret.
    estate.spaces.append(
        {"space_id": "docs2@main", "repo_url": "/src/docs", "last_commit_sha": estate.shas["docs"]}
    )
    estate.spaces[0]["repo_url"] = "https://bob:s3cr3t@git.example/anycompany/web"
    estate.hyperspaces.append(
        {"id": "Mixed", "name": "Mixed", "space_ids": ["web@main", "ledger@main", "docs2@main"]}
    )
    code, out, err = estate.run("add-corpus", "--hyperspace", "Mixed", "--url-base", BASE)
    assert (code, err) == (0, ""), err
    mixed = _document(estate, "Mixed.json")
    assert mixed["name"] == "Mixed" and mixed["source_ids"] == ["Mixed"]
    rows = {m["name"]: m for m in mixed["members"]}
    assert {n: r["toolchain"] for n, r in rows.items()} == {
        "docs": "none",
        "ledger": "maven",
        "web": "node",
    }
    assert (
        rows["docs"]["url_source"] == "url-base" and rows["docs"]["clone_url"] == f"{BASE}docs.git"
    )
    assert all(r["pinned_sha"] == estate.shas[n] and r["branch"] == "main" for n, r in rows.items())
    text = (estate.registry / "Mixed.json").read_text(encoding="utf-8")
    assert "s3cr3t" not in text + out and "bob" not in text
    # One space, named by its id, in a file whose name is the derived one.
    assert estate.run("add-corpus", "--space", "cart@develop")[0] == 0
    one = _document(estate, "cart%40develop.json")
    assert one["name"] == "cart@develop" and [m["name"] for m in one["members"]] == ["cart"]
    # Two hyperspaces under a typed name: the union, a shared space once, both ids recorded.
    argv = ["--hyperspace", "Payments", "--hyperspace", "Logistics"]
    code, _, err = estate.run("add-corpus", *argv)
    assert code == 2 and "add-corpus <name> --hyperspace Payments --hyperspace Logistics" in err
    assert estate.run("add-corpus", "everything", *argv)[0] == 0
    union = _document(estate, "everything.json")
    assert union["source_ids"] == ["Payments", "Logistics"] and union["name_source"] == "typed"
    assert [m["name"] for m in union["members"]] == ["billing", "cart", "docs", "ledger"]


def _criterion_2_refusals(estate: Estate) -> None:
    before = estate.files()
    estate.spaces += [
        {"space_id": "local@main", "repo_url": "/src/local", "last_commit_sha": "a" * 40},
        {"space_id": "nocommit@main", "repo_url": f"{BASE}nocommit", "last_commit_sha": ""},
        {"space_id": "web@develop", "repo_url": f"{BASE}web", "last_commit_sha": "a" * 40},
        {"space_id": "gone@main", "repo_url": f"{BASE}gone", "last_commit_sha": "a" * 40},
    ]
    estate.hyperspaces += [
        {"id": "Ghosts", "name": "g", "space_ids": ["ghost@main"]},
        {"id": "Local", "name": "l", "space_ids": ["local@main"]},
        {"id": "NoCommit", "name": "n", "space_ids": ["nocommit@main"]},
        {"id": "Twins", "name": "t", "space_ids": ["web@main", "web@develop"]},
        {"id": "Unreachable", "name": "u", "space_ids": ["ledger@main", "gone@main"]},
    ]
    refusals: list[tuple[list[str], str]] = [
        ([], "--hyperspace"),
        (["--hyperspace", "Front", "--space", "web@main"], "--space"),
        (["--space", "web@main", "--space", "ledger@main"], "--space"),
        (["x", "--hyperspace", "Front", "--hyperspace", "Front"], "--hyperspace Front"),
        (["bad name", "--hyperspace", "Front"], "A-Z a-z 0-9"),
        (["--hyperspace", "Nowhere"], "--hyperspace"),
        (["--hyperspace", "Empty"], "Empty"),
        (["--space", "ghost@main"], "--space"),
        (["--hyperspace", "Ghosts"], "ghost@main"),
        (["--hyperspace", "Local"], "--url-base"),
        (["--hyperspace", "NoCommit"], "nocommit@main"),
        (["--hyperspace", "Twins"], "web@develop"),
        (["--hyperspace", "Unreachable"], "gone"),
        (["--hyperspace", "Front", "--layout", "mono"], "--layout mono"),
        (["--space", "web@main", "--layout", "mono"], "--layout mono"),
    ]
    for argv, needle in refusals:
        code, _, err = estate.run("add-corpus", *argv)
        assert code == 2 and err.startswith("add-corpus: ") and err.count("\n") == 1, argv
        assert needle in err, (argv, err)
    assert estate.files() == before, "a refusal writes nothing"


def _criterion_3_resolution(estate: Estate, monkeypatch: pytest.MonkeyPatch) -> None:
    """`monkeypatch` is a context of this criterion only: two built-in corpora stand in the
    registry and the second one's name is among the names a registration may not take."""
    register_samples(monkeypatch)
    built_in = SAMPLE_NODE_CORPUS.name
    monkeypatch.setattr(registry, "BUILT_IN_NAMES", (*registry.BUILT_IN_NAMES, built_in))
    mono, many = get_corpus(SAMPLE_CORPUS.name, estate.env), get_corpus(built_in, estate.env)
    assert mono is REGISTRY[SAMPLE_CORPUS.name] and many is REGISTRY[built_in]
    assert mono.pinned_sha == SAMPLE_CORPUS.pinned_sha and mono.dir_name == ""
    assert [m.name for m in many.members] == [m.name for m in SAMPLE_NODE_CORPUS.members]
    mixed = get_corpus("Mixed", estate.env)
    assert mixed.kind == "polyrepo" and mixed.dir_name == "Mixed"
    with pytest.raises(KeyError, match="add-corpus"):
        get_corpus("mixed", estate.env)
    # A built-in id and a registered name are refused with the way out; a typed name is it.
    estate.hyperspaces.append({"id": built_in, "name": "m", "space_ids": ["web@main"]})
    code, _, err = estate.run("add-corpus", "--hyperspace", built_in)
    assert code == 2 and f"add-corpus <name> --hyperspace {built_in}" in err
    code, _, err = estate.run("add-corpus", "--hyperspace", "Mixed", "--url-base", BASE)
    assert (
        code == 2 and "already registered from the hyperspace Mixed" in err and "--replace" in err
    )
    assert estate.run("add-corpus", "ml-estate", "--hyperspace", built_in)[0] == 0
    assert get_corpus("ml-estate", estate.env).members[0].name == "web"
    assert get_corpus(built_in, estate.env) is many


def _criterion_4_launch(estate: Estate, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    """`monkeypatch` is a context of this criterion only."""

    def stop(arms: Any, **_kw: Any) -> Any:
        raise Reached

    monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", stop)
    monkeypatch.setattr(abx_benchmark, "provider_region_refusal", lambda env: None)
    monkeypatch.setattr(abx_benchmark, "resolve_model", lambda model, **_kw: ("m", None))
    monkeypatch.setattr(abx_benchmark, "export_role_models", lambda *a, **k: None)

    class Store:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def list_tools_sync(self) -> list[Any]:
            return []

        def call_tool_sync(self, _id: str, name: str, arguments: dict[str, Any]) -> Any:
            answer = [{"space_id": "ledger@main", "kind": "space", "score": 0.9}]
            return {"status": "success", "content": [{"text": json.dumps(answer)}]}

    monkeypatch.setattr(adhoc_arm, "_open_store", Store)
    capsys.readouterr()
    # `local_arm_run.py` is this entry; no `--start-repo`: `auto`.
    assert "from autonomous_agent.harness.adhoc_arm import cli" in (
        REPO / "local_arm_run.py"
    ).read_text("utf-8")
    with pytest.raises(Reached):
        adhoc_arm.main(["--arm", "B", "--prompt", PROMPT, "--dry-run", "--corpus", "Mixed"])
    err = capsys.readouterr().err
    assert "start repository: ledger (chosen by the store from the prompt" in err
    assert "mixed estate: 1 node, 1 maven, 1 without a toolchain; arm X builds with maven" in err
    # The harness's own entry (`arm_run._run_task`) is what that call ran; its layout checks:
    many = get_corpus("Mixed")
    assert abx_harness.default_layout(many) == "multirepo"
    assert registered_layout_refusal("multirepo", many) is None
    assert (registered_layout_refusal("mono", many) or "").startswith("--layout mono")
    assert estate.run("add-corpus", "--space", "ledger@main", "--layout", "mono")[0] == 0
    mono = get_corpus("ledger@main")
    assert mono.kind == "mono" and registered_layout_refusal("mono", mono) is None
    with pytest.raises(Reached):
        adhoc_arm.main(["--arm", "B", "--prompt", PROMPT, "--dry-run", "--corpus", "ledger@main"])
    assert "start repository" not in capsys.readouterr().err


def _surefire(tree: Path, outcomes: Mapping[str, str]) -> None:
    reports = tree / "target" / "surefire-reports"
    reports.mkdir(parents=True, exist_ok=True)
    cases = "".join(
        f'<testcase classname="{test.split("#")[0]}" name="{test.split("#")[1]}">'
        + ("<failure/>" if outcome == "fail" else "")
        + "</testcase>"
        for test, outcome in outcomes.items()
    )
    (reports / "TEST-all.xml").write_text(f"<testsuite>{cases}</testsuite>", encoding="utf-8")


def _criterion_5_gate(estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = get_corpus("Mixed", estate.env)
    gate = Gate(enabled=True, runtime="local", m2=tmp_path / "m2")
    gate.pins = {m.name: m for m in corpus.members}
    gate.member_toolchains = member_toolchains(corpus)
    node_seen: list[list[str]] = []

    def node_gate_fake(trial: Any, repos: Mapping[str, Path], *rest: Any) -> None:
        node_seen.append(sorted(repos))
        row = {
            "built": "success",
            "compiled": True,
            "tests": 4,
            "failures": 0,
            "regressions": [],
            "newly_passing": [],
            "source": "jest_json",
            "elapsed_s": 1.0,
            "install": "ci",
        }
        result = node_gate.settle(
            GateResult(ran=True, by_service={name: dict(row) for name in repos})
        )
        trial.score.detail["gate"] = result.as_dict()

    def maven_run(tree: Path, m2: Path, timeout_s: int, runtime: str) -> tuple[int, str]:
        _surefire(tree, {"L#one": "pass", "L#two": "pass"})
        return 0, "BUILD SUCCESS"

    monkeypatch.setattr(abx_harness, "_apply_node_gate", node_gate_fake)
    monkeypatch.setattr(maven_repo_gate, "run_maven", maven_run)
    repos: dict[str, Path] = {}
    for name in ("docs", "ledger", "web"):
        clone = tmp_path / "trial" / name
        clone.mkdir(parents=True)
        repos[name] = clone
    trial = SimpleNamespace(
        score=SimpleNamespace(
            gate_ran=False, compiled=False, regressions=[], gate_summary="", detail={}
        )
    )
    run_dir = tmp_path / "runs" / "arm-b"
    run_dir.mkdir(parents=True)
    task = cast(Task, SimpleNamespace(id="adhoc-1", corpus="Mixed"))
    abx_harness._apply_estate_gate(trial, repos, task, gate, run_dir, "b", 1)
    row = trial.score.detail["gate"]
    assert node_seen == [["web"]]
    assert row["toolchains"] == {"docs": "none", "ledger": "maven", "web": "node"}
    assert (
        row["by_service"]["ledger"]["source"] == "surefire"
        and row["by_service"]["ledger"]["tests"] == 2
    )
    assert row["coverage"] == {"changed": 3, "verified": 2, "unmeasured": [], "no_tests": ["docs"]}
    assert trial.score.gate_ran and trial.score.compiled and trial.score.regressions == []


def _criterion_6_drift(estate: Estate) -> None:
    assert estate.run("check-corpus", "everything") == (
        0,
        "everything: in step with the store\n",
        "",
    )
    old = estate.shas["ledger"]
    new = estate.commit("ledger")
    estate.reads.clear()
    code, out, _ = estate.run("check-corpus", "everything")
    assert code == 1 and f"moved: ledger {old[:12]} -> {new[:12]}" in out
    assert estate.reads == ["spaces", "hyperspaces"], "every recorded hyperspace is re-read at once"
    document = registry.load("everything", estate.env)
    store_pins = {row["space_id"]: row["last_commit_sha"] for row in estate.spaces}
    assert drift_line(document, store_pins) == (
        "> warning: corpus everything: the store has moved past 1 of 4 pins (ledger) - "
        "refresh-corpus everything"
    )
    estate.hyperspaces[1]["space_ids"].append("web@main")  # Logistics, the second recorded source
    assert estate.run("refresh-corpus", "everything")[0] == 0
    renewed = registry.load("everything", estate.env)
    rows = {m["name"]: m for m in renewed["members"]}
    assert rows["ledger"]["pinned_sha"] == new and rows["web"]["hyperspace"] == "Logistics"
    assert renewed["source_ids"] == ["Payments", "Logistics"]
    assert estate.run("check-corpus", "everything")[0] == 0
    assert drift_line(renewed, store_pins) is None


def _packaged_pin_documents() -> list[str]:
    """The names of the pin documents a distribution ships, `[]` when none names a directory."""
    directory = corpus_module.CORPORA_DIR
    return sorted(p.name for p in directory.iterdir()) if directory else []


def _criterion_7_agentcore(estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in estate.env.items():
        monkeypatch.setenv(key, value)
    document = registry.load("everything")
    payload = client.build_payload(
        client.build_parser().parse_args(
            ["arm", "--arm", "B", "--prompt", PROMPT, "--corpus", "everything"]
        ),
        {},
    )
    assert payload[CORPUS_REGISTRATION_KEY] == document and "start_repo" not in payload
    packaged = _packaged_pin_documents()
    resolved: list[Any] = []

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        resolved.append(get_corpus(args.corpus))
        return _passing_report(args, task, report_path)

    preflight = lambda **facts: SimpleNamespace(ok=True, refusal="")
    app, state, _ = _server(tmp_path / "mount-a", run_task=run_task, preflight=preflight)
    assert (
        app.invoke({**payload, "start_repo": "ledger"}, _ctx(INVOCATION_A))["status"] == "accepted"
    )
    _join(state, INVOCATION_A)
    assert _read_state(Path(state.root), INVOCATION_A)["state"] == STATE_COMPLETED
    assert [c.name for c in resolved] == ["everything"] and len(resolved[0].members) == 5
    assert _packaged_pin_documents() == packaged, "no packaged file changes to add a corpus"
    assert not list(Path(corpus_module.__file__).parent.rglob("everything.json"))
    # A repository the orchestrator cannot fetch halts the flow with the publish hint ...
    unreachable = {**document, "members": [dict(m) for m in document["members"]]}
    unreachable["members"][0]["clone_url"] = f"{BASE}private-billing"
    app, state, _ = _server(
        tmp_path / "mount-b",
        run_task=run_task,
        preflight=preflight,
        ensure_corpus=corpus_module.ensure_corpus,
    )
    halted = {**payload, CORPUS_REGISTRATION_KEY: unreachable, "start_repo": "ledger"}
    assert app.invoke(halted, _ctx(INVOCATION_A))["status"] == "accepted"
    _join(state, INVOCATION_A)
    record = _read_state(Path(state.root), INVOCATION_A)
    assert record["state"] == STATE_FAILED and len(resolved) == 1
    assert "autonomous-agent publish-corpus everything" in record["detail"]
    # ... and a published archive makes the corpus present with nothing fetched.
    monkeypatch.setenv(registry.REGISTRY_DIR_ENV, estate.env[registry.REGISTRY_DIR_ENV])

    def invoke(sent: Mapping[str, Any]) -> Mapping[str, Any]:
        answer: Mapping[str, Any] = app.invoke(dict(sent), _ctx(INVOCATION_B))
        return answer

    out = io.StringIO()
    assert corpus_publish.publish(document, estate.env, out=out, invoke=invoke) == 0
    assert "installed" in out.getvalue()
    mount = {
        "AA_CORPUS_CACHE": str(Path(state.root) / "corpora"),
        registry.REGISTRY_DIR_ENV: str(orchestrator_server.corpus_registry_dir(state.root)),
    }
    published = get_corpus("everything", mount)
    assert corpus_present(published, corpus_root(published, mount))

    def no_fetch(*args: object, **kwargs: object) -> None:
        raise AssertionError("a published corpus is not fetched")

    monkeypatch.setattr(corpus_module, "_fetch_member", no_fetch)
    assert ensure_corpus(published, mount) == corpus_root(published, mount)


def _criterion_8_entry_point(estate: Estate, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    for key, value in estate.env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(commands, "default_seams", lambda env=None: estate.seams())
    capsys.readouterr()
    assert cli.main(["list-corpus"]) == 0
    listed = capsys.readouterr().out
    assert "store (lorekeeper_python" in listed and "everything" in listed and "built-in" in listed
    assert not (REPO / "autonomous_agent" / "__main__.py").exists()
    scripts = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "scripts"
    ]
    assert scripts == {"autonomous-agent": "autonomous_agent.cli:main"}
    assert not (REPO / "corpora.py").exists() and not (REPO / "corpus.py").exists()
    for path in sorted((REPO / "autonomous_agent").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = (
                [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else [a.name for a in node.names] if isinstance(node, ast.Import) else []
            )
            assert not [n for n in names if n.split(".")[0] == "bench" + "marks"], path
    guide_section_check()


def test_exit_criteria_corpus_registration_from_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    estate = make_estate(tmp_path, monkeypatch)
    _criterion_1_registration(estate)
    _criterion_2_refusals(estate)
    with pytest.MonkeyPatch.context() as patch:
        _criterion_3_resolution(estate, patch)
    for key, value in estate.env.items():
        monkeypatch.setenv(key, value)
    with pytest.MonkeyPatch.context() as patch:
        _criterion_4_launch(estate, patch, capsys)
    with pytest.MonkeyPatch.context() as patch:
        _criterion_5_gate(estate, tmp_path / "gate", patch)
    _criterion_6_drift(estate)
    with pytest.MonkeyPatch.context() as patch:
        _criterion_7_agentcore(estate, tmp_path / "agentcore", patch)
    with pytest.MonkeyPatch.context() as patch:
        _criterion_8_entry_point(estate, patch, capsys)
