"""The registration of a corpus travels with the AgentCore launch; the orchestrator installs
it and resolves the corpus from it - no file of any image changes to add a corpus."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.corpus_registry import registry
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.corpus import get_corpus
from extensions.agentcore import client, orchestrator_server
from extensions.agentcore.constants import CORPUS_REGISTRATION_KEY, STATE_COMPLETED, STATE_FAILED
from tests.harness.launch_support import SAMPLE_NODE_CORPUS, SAMPLE_NODE_TASK, register_samples
from tests.unit.corpus_estate import BASE, Estate, make_estate
from tests.unit.test_agentcore_client import ID, FakeInvoker, _main
from tests.unit.test_agentcore_orchestrator import (
    INVOCATION_A,
    INVOCATION_B,
    _ctx,
    _join,
    _passing_report,
    _read_state,
    _server,
)

PROMPT = "Make the cart refuse an empty basket."
#: A built-in corpus and its task.
BUILT_IN = SAMPLE_NODE_CORPUS.name
BUILT_IN_TASK = SAMPLE_NODE_TASK.id


@pytest.fixture(autouse=True)
def _two_built_in_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two names kept as built-in for every test here, beside what is registered in code."""
    monkeypatch.setattr(registry, "BUILT_IN_NAMES", ("mojaloop", "train-ticket"))


@pytest.fixture(autouse=True)
def _built_in_corpora(monkeypatch: pytest.MonkeyPatch) -> None:
    register_samples(monkeypatch)


@pytest.fixture
def estate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Estate:
    made = make_estate(tmp_path, monkeypatch)
    for key, value in made.env.items():
        monkeypatch.setenv(key, value)
    assert made.run("add-corpus", "--hyperspace", "Front")[0] == 0
    return made


def _parse(argv: list[str]) -> Any:
    return client.build_parser().parse_args(argv)


def _preflight(**facts: Any) -> Any:
    return SimpleNamespace(ok=True, refusal="")


def _arm_payload(document: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {
        "action": "arm",
        "arm": "B",
        "prompt": PROMPT,
        "corpus": document["name"],
        "start_repo": "web",
        CORPUS_REGISTRATION_KEY: document,
        **more,
    }


def test_the_payload_carries_the_registration_of_a_registered_corpus_only(estate: Estate) -> None:
    document = registry.load("Front")
    abx = client.build_payload(
        _parse(["abx", "--arm", "B", "--tasks", "t1", "--corpus", "Front"]), {}
    )
    assert abx["corpus"] == "Front" and abx[CORPUS_REGISTRATION_KEY] == document
    assert abx["overrides"]["harness"]["corpus"] == "Front"
    assert "expected_m2_digest" not in abx, "Front is a Node estate"
    with pytest.raises(client.ClientConfigurationError) as caught:
        client.build_payload(_parse(["abx", "--arm", "B", "--tasks", "t1", "--corpus", "nope"]), {})
    message = str(caught.value)
    built_ins = ", ".join(sorted(corpus_module.REGISTRY))
    assert BUILT_IN in built_ins and built_ins in message
    assert "Front" in message and "add-corpus" in message


def test_the_orchestrator_installs_the_document_and_resolves_the_corpus(
    estate: Estate, tmp_path: Path
) -> None:
    document = registry.load("Front")
    seen: list[Any] = []

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        seen.append((args.corpus, get_corpus(args.corpus), task))
        return _passing_report(args, task, report_path)

    app, state, _ = _server(tmp_path, run_task=run_task, preflight=_preflight)
    answer = app.invoke(_arm_payload(document), _ctx(INVOCATION_A))
    assert answer["status"] == "accepted", answer
    _join(state, INVOCATION_A)
    installed = orchestrator_server.corpus_registry_dir(state.root) / "Front.json"
    assert installed == Path(state.root) / "corpora" / "_registry" / "Front.json"
    assert json.loads(installed.read_text(encoding="utf-8")) == document
    record = _read_state(state.root, INVOCATION_A)
    assert record["state"] == STATE_COMPLETED and record["request"]["corpus"] == "Front"
    ((name, corpus, task),) = seen
    assert name == "Front" and corpus.kind == "polyrepo" and corpus.dir_name == "Front"
    assert [m.name for m in corpus.members] == ["cart", "web"] and task.corpus == "Front"
    # Nothing of the image was written: the document lives under the mount only.
    assert not (Path(corpus_module.__file__).parent / "corpora" / "Front.json").exists()


def test_a_document_that_does_not_validate_fails_the_flow_naming_the_key(
    estate: Estate, tmp_path: Path
) -> None:
    app, state, _ = _server(tmp_path, run_task=_passing_report, preflight=_preflight)
    bad = registry.load("Front")
    bad["members"][0]["pinned_sha"] = "abc"
    answer = app.invoke(_arm_payload(bad), _ctx(INVOCATION_A))
    assert answer.get("status") != "accepted"
    assert "corpus_registration" in answer["error"] and "pinned_sha" in answer["error"]
    assert not orchestrator_server.corpus_registry_dir(state.root).exists()
    other = registry.load("Front")
    answer = app.invoke({**_arm_payload(other), "corpus": "Else"}, _ctx(INVOCATION_B))
    assert answer.get("status") != "accepted" and "'Front'" in answer["error"]
    shadow = {**registry.load("Front"), "name": registry.BUILT_IN_NAMES[0]}
    answer = app.invoke(_arm_payload(shadow), _ctx(INVOCATION_B))
    assert answer.get("status") != "accepted" and "built-in" in answer["error"]


def test_a_replaced_registration_is_logged_with_both_digests(
    estate: Estate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _app, state, _ = _server(tmp_path, run_task=_passing_report, preflight=_preflight)
    first = registry.load("Front")
    assert (
        orchestrator_server.install_corpus_registration(
            {CORPUS_REGISTRATION_KEY: first}, state.root, "Front"
        )
        is None
    )
    assert (
        f"corpus registration Front installed, digest {registry.digest(first)}"
        in capsys.readouterr().err
    )
    assert (
        orchestrator_server.install_corpus_registration(
            {CORPUS_REGISTRATION_KEY: first}, state.root, "Front"
        )
        is None
    )
    assert capsys.readouterr().err == "", "the same document again is silent"
    second = {**first, "generated_at": "2026-11-21T09:00:00Z"}
    orchestrator_server.install_corpus_registration(
        {CORPUS_REGISTRATION_KEY: second}, state.root, "Front"
    )
    err = capsys.readouterr().err
    assert f"replaced: digest {registry.digest(first)} -> {registry.digest(second)}" in err
    env = {registry.REGISTRY_DIR_ENV: str(orchestrator_server.corpus_registry_dir(state.root))}
    assert registry.load("Front", env)["generated_at"] == "2026-11-21T09:00:00Z"


def test_an_unfetchable_repository_halts_with_the_publish_corpus_hint(
    estate: Estate, tmp_path: Path
) -> None:
    document = registry.load("Front")
    document["members"][0]["clone_url"] = f"{BASE}gone"
    ran: list[Any] = []

    def run_task(*call: Any) -> int:
        ran.append(call)
        return 0

    app, state, _ = _server(
        tmp_path,
        run_task=run_task,
        preflight=_preflight,
        ensure_corpus=corpus_module.ensure_corpus,
    )
    assert app.invoke(_arm_payload(document), _ctx(INVOCATION_A))["status"] == "accepted"
    _join(state, INVOCATION_A)
    record = _read_state(state.root, INVOCATION_A)
    assert record["state"] == STATE_FAILED and ran == []
    assert record["halt_reason"] == orchestrator_server.HALT_CORPUS
    assert "cart could not be fetched from git.example" in record["detail"]
    assert "autonomous-agent publish-corpus Front" in record["detail"]


def test_the_arm_action_takes_a_registered_corpus(estate: Estate) -> None:
    fake = FakeInvoker({"run_id": ID, "status": "accepted"})
    code, lines = _main(
        ["arm", "--arm", "B", "--prompt", PROMPT, "--corpus", "Front", "--invocation-id", ID], fake
    )
    assert code == 0 and lines[0] == ID
    ((payload, _session),) = fake.calls
    assert payload["action"] == "arm" and payload["corpus"] == "Front"
    assert payload[CORPUS_REGISTRATION_KEY] == registry.load("Front")
    assert "start_repo" not in payload, "the default: the store chooses inside the worker"


def test_no_credential_and_no_host_path_travel(estate: Estate) -> None:
    estate.spaces[0]["repo_url"] = "https://bob:s3cr3t@git.example/anycompany/web"
    assert estate.run("add-corpus", "front-2", "--hyperspace", "Front")[0] == 0
    payload = client.build_payload(
        _parse(["arm", "--arm", "B", "--prompt", PROMPT, "--corpus", "front-2"]), {}
    )
    text = json.dumps(payload)
    assert "s3cr3t" not in text and "bob" not in text
    assert str(estate.registry) not in text and str(estate.cache) not in text
    assert "corpus_registry_dir" not in text and "corpus_dir" not in text


def test_a_built_in_corpus_payload_is_unchanged(estate: Estate) -> None:
    payload = client.build_payload(
        _parse(["abx", "--corpus", BUILT_IN, "--tasks", BUILT_IN_TASK, "--arm", "B"]),
        {},
    )
    assert payload == {
        "action": "abx",
        "arm": "B",
        "tasks": [BUILT_IN_TASK],
        "corpus": BUILT_IN,
        "overrides": {"harness": {"corpus": BUILT_IN}},
    }
    arm = client.build_payload(
        _parse(["arm", "--arm", "B", "--prompt", PROMPT, "--corpus", BUILT_IN]), {}
    )
    assert CORPUS_REGISTRATION_KEY not in arm
    assert orchestrator_server.install_corpus_registration({}, "/nonexistent", BUILT_IN) is None


def test_a_name_with_at_is_installed_under_its_derived_file_name(
    estate: Estate, tmp_path: Path
) -> None:
    assert estate.run("add-corpus", "--space", "cart@develop")[0] == 0
    document = registry.load("cart@develop")
    app, state, _ = _server(tmp_path, run_task=_passing_report, preflight=_preflight)
    payload = _arm_payload(document)
    del payload["start_repo"]
    assert app.invoke(payload, _ctx(INVOCATION_A))["status"] == "accepted"
    _join(state, INVOCATION_A)
    directory = orchestrator_server.corpus_registry_dir(state.root)
    assert sorted(p.name for p in directory.iterdir()) == ["cart%40develop.json"]
    assert _read_state(state.root, INVOCATION_A)["state"] == STATE_COMPLETED
