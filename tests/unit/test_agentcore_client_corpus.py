"""The AgentCore wiring of a second
corpus.

`python -m extensions.agentcore.client abx --corpus <name>` sends `corpus` in the payload and
`overrides.harness.corpus` (the flag wins over an overrides file) and attaches `expected_m2_digest`
only when the corpus's toolchain is Maven; `orchestrator_server.start_abx` resolves `args.corpus` from
the payload, else `harness.corpus`, else the configured default; the worker resolves the corpus first, writes
the toolchain's process defaults (`AA_TOOLCHAIN=node`, no snapshot variable for Node) and hands
`toolchain` to the preflight, whose `maven_snapshot` check is skipped for Node while the verdict keeps
its seven names. Every test runs on fakes: no AWS, no GitHub, no docker.
"""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.config import TOOLCHAIN_ENV
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.arm_cache import ARM_CACHE_BASELINE_ENV, describe_baseline
from autonomous_agent.harness.corpus import CORPUS_CACHE_ENV, Corpus, get_corpus
from extensions.agentcore import client, efs, orchestrator_server
from extensions.agentcore import preflight as preflight_module
from extensions.agentcore.constants import (
    ACTION_ABX,
    MAX_LIFETIME_S,
    STATE_ACCEPTED,
    STATE_COMPLETED,
    STATE_FAILED,
    STATE_PREFLIGHT,
)
from extensions.agentcore.preflight import agentcore_preflight
from extensions.agentcore.runtime_app import FakeApp
from tests.harness.launch_support import (
    SAMPLE_CORPUS,
    SAMPLE_NODE_CORPUS,
    SAMPLE_NODE_TASK,
    SAMPLE_TASK,
    register_samples,
)
from tests.unit.test_agentcore_benchmark_backend import _env as _preflight_env
from tests.unit.test_agentcore_benchmark_backend import _FakeControl, _roots, _store_probe_ok
from tests.unit.test_agentcore_client import ID, FakeInvoker, _main
from tests.unit.test_agentcore_orchestrator import (
    INVOCATION_A,
    INVOCATION_B,
    _ctx,
    _fake_snapshot,
    _join,
    _passing_report,
    _read_state,
    _server,
    _states,
)

INVOCATION_C = "aa-20261102T120000-" + "c" * 32
INVOCATION_D = "aa-20261102T120100-" + "d" * 32
INVOCATION_E = "aa-20261102T120200-" + "e" * 32
#: A Maven corpus and a Node corpus with a task each, all registered for every test; the worker's
#: `run_task` is a spy here.
MAVEN_CORPUS = SAMPLE_CORPUS.name
POLYREPO_CORPUS = SAMPLE_NODE_CORPUS.name
MAVEN_TASK = SAMPLE_TASK.id
NODE_TASK = SAMPLE_NODE_TASK.id
#: A Node corpus the tests stub into the registry (never cloned: `ensure_corpus` is a fake).
NODE_CORPUS = "fixture-node"


@pytest.fixture(autouse=True)
def _sample_corpora(monkeypatch: pytest.MonkeyPatch) -> None:
    register_samples(monkeypatch)


@pytest.fixture(autouse=True)
def _process_environment_restored() -> Iterator[None]:
    """The abx worker writes the toolchain's defaults into `os.environ` (`apply_process_defaults`,
    `setdefault`); every flow is joined inside its test, so the environment is put back after each.
    """
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)


def _node_corpus(name: str = NODE_CORPUS) -> Corpus:
    return Corpus(
        name=name,
        clone_url="https://example.invalid/" + name,
        branch="main",
        pinned_sha="0" * 40,
        kind="polyrepo",
        toolchain="node",
        needle="@example/",
    )


def _parse(argv: list[str]) -> Any:
    return client.build_parser().parse_args(argv)


def _baseline(tmp_path: Path) -> tuple[Path, str]:
    """A local Maven snapshot the way `AA_ARM_CACHE_BASELINE` names one; its digest."""
    baseline = tmp_path / "aa-arm-cache-baseline"
    for name in ("org/example/a/1.0/a-1.0.jar", "org/example/a/1.0/a-1.0.pom"):
        target = baseline / "m2" / "repository" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(name, encoding="utf-8")
    record = describe_baseline(baseline)
    assert record is not None
    return baseline, record.digest


# --- the client ---------------------------------------------------------------------------------


def test_abx_corpus_defaults_to_the_configured_one_and_rides_in_the_payload() -> None:
    assert _parse(["abx", "--arm", "B", "--tasks", "t1"]).corpus == client.DEFAULT_CORPUS
    args = _parse(["abx", "--arm", "B", "--tasks", "t1", "--corpus", MAVEN_CORPUS])
    payload = client.build_payload(args, {})
    assert payload == {
        "action": ACTION_ABX,
        "arm": "B",
        "tasks": ["t1"],
        "corpus": MAVEN_CORPUS,
        "overrides": {"harness": {"corpus": MAVEN_CORPUS}},
    }
    # Another registered name travels in both places as well.
    named = client.build_payload(
        _parse(["abx", "--arm", "B", "--tasks", "t1", "--corpus", POLYREPO_CORPUS]), {}
    )
    assert named["corpus"] == POLYREPO_CORPUS
    assert named["overrides"] == {"harness": {"corpus": POLYREPO_CORPUS}}
    # On the wire, the same payload; the id first.
    fake = FakeInvoker({"run_id": "run-1", "status": "accepted"})
    code, lines = _main(
        ["abx", "--arm", "B", "--tasks", "t1", "--corpus", MAVEN_CORPUS, "--invocation-id", ID],
        fake,
    )
    assert code == 0 and lines[0] == ID
    assert fake.calls == [(payload, ID)]
    # A `run` flow has no corpus: its payload is unchanged.
    run = client.build_payload(_parse(["run", "--requirements", "x"]), {})
    assert "corpus" not in run and run["overrides"] == {}


def test_the_flag_wins_over_an_overrides_file(tmp_path: Path) -> None:
    overrides = tmp_path / "overrides.json"
    document = {"harness": {"corpus": POLYREPO_CORPUS, "agent_timeout": 1200}}
    overrides.write_text(json.dumps(document), encoding="utf-8")
    args = _parse(
        [
            "abx",
            "--arm",
            "B",
            "--tasks",
            "t1",
            "--overrides",
            str(overrides),
            "--corpus",
            MAVEN_CORPUS,
        ]
    )
    payload = client.build_payload(args, {})
    assert payload["corpus"] == MAVEN_CORPUS
    assert payload["overrides"] == {"harness": {"corpus": MAVEN_CORPUS, "agent_timeout": 1200}}
    # The other way round, and a file without a `harness` section gains one.
    args = _parse(
        [
            "abx",
            "--arm",
            "B",
            "--tasks",
            "t1",
            "--overrides",
            str(overrides),
            "--corpus",
            POLYREPO_CORPUS,
        ]
    )
    assert client.build_payload(args, {})["overrides"]["harness"] == {
        "corpus": POLYREPO_CORPUS,
        "agent_timeout": 1200,
    }
    settings_only = tmp_path / "settings-only.json"
    settings_only.write_text(
        json.dumps({"settings": {"fan_out_developers": True}}), encoding="utf-8"
    )
    args = _parse(
        [
            "abx",
            "--arm",
            "B",
            "--tasks",
            "t1",
            "--overrides",
            str(settings_only),
            "--corpus",
            MAVEN_CORPUS,
        ]
    )
    assert client.build_payload(args, {})["overrides"] == {
        "settings": {"fan_out_developers": True},
        "harness": {"corpus": MAVEN_CORPUS},
    }
    # The file on disk is what the operator wrote.
    assert json.loads(overrides.read_text(encoding="utf-8")) == document


def test_expected_m2_digest_only_for_a_maven_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline, digest = _baseline(tmp_path)
    env = {ARM_CACHE_BASELINE_ENV: str(baseline)}
    # A Maven corpus: the digest rides along.
    assert get_corpus(MAVEN_CORPUS).toolchain == "maven"
    maven_argv = ["abx", "--arm", "X", "--tasks", "t1", "--corpus", MAVEN_CORPUS]
    maven = client.build_payload(_parse(maven_argv), env)
    assert maven["expected_m2_digest"] == digest and maven["corpus"] == MAVEN_CORPUS
    # A Node corpus: no digest - the orchestrator's `maven_snapshot` check is skipped for it.
    node = _node_corpus()
    monkeypatch.setattr(client, "get_corpus", lambda name: node)
    argv = ["abx", "--arm", "X", "--tasks", "t1", "--corpus", NODE_CORPUS]
    payload = client.build_payload(_parse(argv), env)
    assert "expected_m2_digest" not in payload
    assert payload["corpus"] == NODE_CORPUS
    assert payload["overrides"] == {"harness": {"corpus": NODE_CORPUS}}
    # The Maven baseline is not even read for a Node corpus: a variable naming something that is not
    # a directory - exit 2 for a Maven corpus - does not block a Node run.
    broken = {ARM_CACHE_BASELINE_ENV: str(tmp_path / "absent")}
    assert "expected_m2_digest" not in client.build_payload(_parse(argv), broken)
    monkeypatch.undo()
    with pytest.raises(client.ClientConfigurationError):
        client.build_payload(_parse(maven_argv), broken)


def test_build_payload_for_a_task_of_a_node_corpus(tmp_path: Path) -> None:
    """`client.build_payload` for `abx --corpus <a Node corpus> --tasks <its task> --arm B` carries
    the corpus in both places and no `expected_m2_digest` - with the registry's own corpus, and
    with a local Maven snapshot named, which attaches the digest to a run on a Maven corpus.
    """
    baseline, digest = _baseline(tmp_path)
    env = {ARM_CACHE_BASELINE_ENV: str(baseline)}
    assert get_corpus(POLYREPO_CORPUS).toolchain == "node"
    args = _parse(["abx", "--corpus", POLYREPO_CORPUS, "--tasks", NODE_TASK, "--arm", "B"])
    payload = client.build_payload(args, env)
    assert payload == {
        "action": ACTION_ABX,
        "arm": "B",
        "tasks": [NODE_TASK],
        "corpus": POLYREPO_CORPUS,
        "overrides": {"harness": {"corpus": POLYREPO_CORPUS}},
    }
    # The control: the same environment on the Maven corpus does attach it.
    control = client.build_payload(
        _parse(["abx", "--corpus", MAVEN_CORPUS, "--tasks", MAVEN_TASK, "--arm", "B"]), env
    )
    assert control["expected_m2_digest"] == digest


def test_an_unknown_corpus_exits_2_naming_it(capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeInvoker()
    code, lines = _main(
        ["abx", "--arm", "B", "--tasks", "t1", "--invocation-id", ID, "--corpus", "nope"], fake
    )
    assert code == 2 and lines == [ID] and fake.calls == [], "the id first, nothing sent"
    err = capsys.readouterr().err
    assert "nope" in err
    for name in corpus_module.REGISTRY:
        assert name in err, f"the registered names are listed ({name})"
    assert MAVEN_CORPUS in err and POLYREPO_CORPUS in err
    with pytest.raises(client.ClientConfigurationError, match="nope"):
        client.build_payload(_parse(["abx", "--arm", "B", "--tasks", "t1", "--corpus", "nope"]), {})


# --- the orchestrator ---------------------------------------------------------------------------


def test_start_abx_resolves_corpus_from_payload_then_overrides_then_default(tmp_path: Path) -> None:
    calls: list[Any] = []
    preflights: list[dict[str, Any]] = []

    def preflight(**facts: Any) -> Any:
        preflights.append(facts)
        return SimpleNamespace(ok=True, refusal="")

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        calls.append(args)
        return _passing_report(args, task, report_path)

    app, state, _ = _server(tmp_path, run_task=run_task, preflight=preflight)

    def abx(invocation_id: str, task: str, **extra: Any) -> dict[str, Any]:
        answer = app.invoke(
            {"action": "abx", "arm": "B", "tasks": [task], **extra}, _ctx(invocation_id)
        )
        if answer.get("status") == "accepted":
            _join(state, invocation_id)
        return answer

    # The payload's `corpus` wins over `overrides.harness.corpus`.
    answer = abx(
        INVOCATION_A,
        NODE_TASK,
        corpus=POLYREPO_CORPUS,
        overrides={"harness": {"corpus": MAVEN_CORPUS}},
    )
    assert answer["status"] == "accepted"
    assert calls[-1].corpus == POLYREPO_CORPUS
    doc = _read_state(state.root, INVOCATION_A)
    assert doc["state"] == STATE_COMPLETED and doc["request"]["corpus"] == POLYREPO_CORPUS
    assert preflights[-1]["toolchain"] == "node"
    # `overrides.harness.corpus` alone.
    assert (
        abx(INVOCATION_B, NODE_TASK, overrides={"harness": {"corpus": POLYREPO_CORPUS}})["status"]
        == "accepted"
    )
    assert calls[-1].corpus == POLYREPO_CORPUS
    assert _read_state(state.root, INVOCATION_B)["request"]["corpus"] == POLYREPO_CORPUS
    # Neither: the configured default, which the launch's project overlay names here; the Maven
    # toolchain.
    default = {"project": {"harness": {"corpus": MAVEN_CORPUS}}}
    assert abx(INVOCATION_C, MAVEN_TASK, overrides=default)["status"] == "accepted"
    assert calls[-1].corpus == MAVEN_CORPUS
    assert _read_state(state.root, INVOCATION_C)["request"]["corpus"] == MAVEN_CORPUS
    assert preflights[-1]["toolchain"] == "maven"
    # Not a non-empty string: refused before any flow starts.
    for bad in (7, "", "  ", [POLYREPO_CORPUS]):
        refused = abx(INVOCATION_D, MAVEN_TASK, corpus=bad)
        assert refused["status"] != "accepted" and "corpus" in refused["error"], bad
    assert INVOCATION_D not in state.flows and len(calls) == 3
    # An unknown name is accepted (the registry is the worker's) and fails the flow by name, before
    # the preflight and before any arm is launched.
    assert abx(INVOCATION_E, MAVEN_TASK, corpus="nope")["status"] == "accepted"
    doc = _read_state(state.root, INVOCATION_E)
    assert doc["state"] == STATE_FAILED
    assert doc["halt_reason"] == orchestrator_server.HALT_CORPUS
    assert "nope" in doc["detail"] and MAVEN_CORPUS in doc["detail"]
    assert doc["arms"]["b"]["state"] == STATE_FAILED
    assert doc["request"]["corpus"] == "nope"
    assert len(calls) == 3 and len(preflights) == 3


def test_check_maven_snapshot_is_skipped_for_node_and_the_verdict_keeps_seven_names(
    tmp_path: Path,
) -> None:
    root, config, admin = _roots(tmp_path, snapshot=False)
    assert efs.current_snapshot(root) is None
    link = root / efs.M2_DIR / efs.CURRENT_SNAPSHOT
    # The direct check: green, saying why, with the facts the Maven branch records.
    skipped = preflight_module.check_maven_snapshot(root, None, toolchain="node")
    assert skipped["ok"] is True
    assert skipped["skipped"] == "toolchain node"
    assert skipped["snapshot"] is None
    assert skipped["current"] == str(link) and skipped["expected_digest"] is None
    assert skipped["detail"].startswith("skipped: toolchain node")
    # A digest the client should not have sent is recorded, never compared.
    with_digest = preflight_module.check_maven_snapshot(root, "ab" * 32, toolchain="node")
    assert with_digest["ok"] is True and with_digest["expected_digest"] == "ab" * 32
    # Maven over the same root refuses, by default and when spelled.
    assert preflight_module.check_maven_snapshot(root, None)["ok"] is False
    refused = preflight_module.check_maven_snapshot(root, None, toolchain="maven")
    assert refused["ok"] is False and str(link) in refused["detail"] and "skipped" not in refused

    common: dict[str, Any] = {
        "env": _preflight_env(),
        "budget_s": 60,
        "max_lifetime_s": MAX_LIFETIME_S,
        "control": _FakeControl(),
        "root": root,
        "config_root": config,
        "admin_root": admin,
        "store_probe": _store_probe_ok,
    }
    node = agentcore_preflight(toolchain="node", **common)
    assert node.ok and node.refusal == ""
    assert set(node.checks) == set(preflight_module.CHECKS) and len(node.checks) == 8
    assert all(check["ok"] for check in node.checks.values())
    assert node.checks["maven_snapshot"]["skipped"] == "toolchain node"
    assert "maven_snapshot: skipped" in node.line()
    assert node.record()["checks"]["maven_snapshot"]["skipped"] == "toolchain node"
    # The eight names, pinned; Maven over the same root is the one failed check.
    assert preflight_module.CHECKS == (
        "endpoints",
        "efs",
        "config_mount",
        "memory",
        "store",
        "maven_snapshot",
        "budget",
        "models",
    )
    maven = agentcore_preflight(**common)
    assert not maven.ok and "maven_snapshot" in maven.refusal
    assert [name for name, check in maven.checks.items() if not check["ok"]] == ["maven_snapshot"]
    assert agentcore_preflight(toolchain="maven", **common).refusal == maven.refusal
    # The orchestrator's calling shape (`run_preflight(**facts)`), toolchain among the facts.
    assert agentcore_preflight(
        settings=None, invocation_id="aa-x", expected_m2_digest=None, toolchain="node", **common
    ).ok


def test_process_environment_defaults_for_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "aa"
    efs.ensure_layout(root)
    digest = _fake_snapshot(root)
    assert efs.current_snapshot(root) is not None
    corpora = str(root / "corpora")
    current = str(root / "m2" / "current")
    # Maven, the default: the snapshot named, no toolchain variable.
    maven = orchestrator_server.process_environment_defaults(root)
    assert maven == {CORPUS_CACHE_ENV: corpora, ARM_CACHE_BASELINE_ENV: current}
    assert orchestrator_server.process_environment_defaults(root, toolchain="maven") == maven
    # Node: the toolchain named, no snapshot variable - nothing reads a Maven snapshot.
    node = orchestrator_server.process_environment_defaults(root, toolchain="node")
    assert node == {CORPUS_CACHE_ENV: corpora, TOOLCHAIN_ENV: "node"}
    assert TOOLCHAIN_ENV == "AA_TOOLCHAIN"
    record = describe_baseline(Path(maven[ARM_CACHE_BASELINE_ENV]))
    assert record is not None and record.digest == digest
    # `ServerState.environ(toolchain=)`: the same two shapes over the injected environment; an
    # explicit value is never overwritten.
    state = orchestrator_server.ServerState(app=FakeApp(), root=root, env={"X": "1"})
    assert state.environ()[ARM_CACHE_BASELINE_ENV] == current
    assert TOOLCHAIN_ENV not in state.environ()
    environ = state.environ(toolchain="node")
    assert environ[TOOLCHAIN_ENV] == "node" and environ["X"] == "1"
    assert environ[CORPUS_CACHE_ENV] == corpora and ARM_CACHE_BASELINE_ENV not in environ
    explicit = orchestrator_server.ServerState(
        app=FakeApp(), root=root, env={TOOLCHAIN_ENV: "maven", ARM_CACHE_BASELINE_ENV: "/elsewhere"}
    )
    assert explicit.environ(toolchain="node")[TOOLCHAIN_ENV] == "maven"
    assert explicit.environ()[ARM_CACHE_BASELINE_ENV] == "/elsewhere"
    # `apply_process_defaults(root, toolchain="node")` writes into `os.environ` and returns what it
    # set; a second call sets nothing; the Maven default afterwards adds the snapshot key only.
    for key in (TOOLCHAIN_ENV, CORPUS_CACHE_ENV, ARM_CACHE_BASELINE_ENV):
        monkeypatch.delenv(key, raising=False)
    applied = orchestrator_server.apply_process_defaults(root, toolchain="node")
    assert applied == {CORPUS_CACHE_ENV: corpora, TOOLCHAIN_ENV: "node"}
    assert os.environ[TOOLCHAIN_ENV] == "node" and os.environ[CORPUS_CACHE_ENV] == corpora
    assert ARM_CACHE_BASELINE_ENV not in os.environ
    assert orchestrator_server.apply_process_defaults(root, toolchain="node") == {}
    assert orchestrator_server.apply_process_defaults(root) == {ARM_CACHE_BASELINE_ENV: current}
    assert orchestrator_server.apply_process_defaults(root, toolchain="maven") == {}
    assert os.environ[TOOLCHAIN_ENV] == "node", "setdefault: a present value is never removed"


def test_the_abx_worker_applies_the_corpus_toolchain_before_the_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = _node_corpus()
    monkeypatch.setitem(corpus_module.REGISTRY, NODE_CORPUS, node)
    assert get_corpus(NODE_CORPUS) is node
    for key in (TOOLCHAIN_ENV, ARM_CACHE_BASELINE_ENV):
        monkeypatch.delenv(key, raising=False)
    order: list[str] = []
    facts_seen: list[dict[str, Any]] = []
    toolchain_seen: list[str | None] = []

    def preflight(**facts: Any) -> Any:
        order.append("preflight")
        facts_seen.append(facts)
        toolchain_seen.append(os.environ.get(TOOLCHAIN_ENV))
        return SimpleNamespace(ok=True, refusal="")

    def ensure_corpus(corpus: Any, env: Mapping[str, str]) -> Path:
        order.append("corpus")
        toolchain_seen.append(os.environ.get(TOOLCHAIN_ENV))
        assert env.get(TOOLCHAIN_ENV) == os.environ.get(TOOLCHAIN_ENV)
        return Path(env[CORPUS_CACHE_ENV]) / corpus.name

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        order.append("run_task")
        toolchain_seen.append(os.environ.get(TOOLCHAIN_ENV))
        return _passing_report(args, task, report_path)

    app, state, _ = _server(
        tmp_path, run_task=run_task, preflight=preflight, ensure_corpus=ensure_corpus
    )
    answer = app.invoke(
        {
            "action": "abx",
            "arm": "B",
            "tasks": [MAVEN_TASK],
            "overrides": {},
            "corpus": NODE_CORPUS,
        },
        _ctx(INVOCATION_A),
    )
    assert answer["status"] == "accepted"
    _join(state, INVOCATION_A)
    assert order == ["preflight", "corpus", "run_task"]
    assert facts_seen[0]["toolchain"] == "node"
    assert facts_seen[0]["env"][TOOLCHAIN_ENV] == "node"
    assert ARM_CACHE_BASELINE_ENV not in facts_seen[0]["env"]
    assert toolchain_seen == ["node", "node", "node"], "AA_TOOLCHAIN=node for the whole flow"
    doc = _read_state(state.root, INVOCATION_A)
    assert doc["state"] == STATE_COMPLETED and doc["request"]["corpus"] == NODE_CORPUS
    assert _states(doc) == [
        STATE_ACCEPTED,
        STATE_PREFLIGHT,
        orchestrator_server.STATE_RUNNING,
        STATE_COMPLETED,
    ]

    # A Maven flow in the same process: `toolchain == "maven"` and no toolchain variable of its own
    # (`setdefault` leaves a value an earlier Node flow wrote, so it is removed here to observe the
    # Maven shape; the in-process harness sets the corpus's toolchain itself).
    monkeypatch.delenv(TOOLCHAIN_ENV)
    app.invoke(
        {
            "action": "abx",
            "arm": "B",
            "tasks": [MAVEN_TASK],
            "corpus": MAVEN_CORPUS,
            "overrides": {},
        },
        _ctx(INVOCATION_B),
    )
    _join(state, INVOCATION_B)
    assert facts_seen[1]["toolchain"] == "maven"
    assert TOOLCHAIN_ENV not in facts_seen[1]["env"]
    assert toolchain_seen[3:] == [None, None, None]
    assert _read_state(state.root, INVOCATION_B)["request"]["corpus"] == MAVEN_CORPUS

    # Acceptance: through the real preflight over a root with no snapshot on EFS, a Node flow passes
    # (`maven_snapshot` skipped) and the Maven flow is refused on that check, by name.
    (tmp_path / "aa-config-admin").mkdir(exist_ok=True)
    real = functools.partial(
        agentcore_preflight, control=_FakeControl(), store_probe=_store_probe_ok
    )
    app2, state2, _ = _server(
        tmp_path,
        run_task=run_task,
        preflight=real,
        ensure_corpus=ensure_corpus,
        root=tmp_path / "aa2",
    )
    assert efs.current_snapshot(state2.root) is None
    app2.invoke(
        {
            "action": "abx",
            "arm": "B",
            "tasks": [MAVEN_TASK],
            "overrides": {},
            "corpus": NODE_CORPUS,
        },
        _ctx(INVOCATION_C),
    )
    _join(state2, INVOCATION_C)
    doc = _read_state(state2.root, INVOCATION_C)
    assert doc["state"] == STATE_COMPLETED, doc
    monkeypatch.delenv(TOOLCHAIN_ENV)
    app2.invoke(
        {
            "action": "abx",
            "arm": "B",
            "tasks": [MAVEN_TASK],
            "corpus": MAVEN_CORPUS,
            "overrides": {},
        },
        _ctx(INVOCATION_D),
    )
    _join(state2, INVOCATION_D)
    doc = _read_state(state2.root, INVOCATION_D)
    assert doc["state"] == STATE_FAILED
    assert doc["halt_reason"] == orchestrator_server.HALT_PREFLIGHT
    assert "maven_snapshot" in doc["detail"] and "no Maven snapshot" in doc["detail"]
    assert order.count("run_task") == 3, "the refused Maven flow launched nothing"
