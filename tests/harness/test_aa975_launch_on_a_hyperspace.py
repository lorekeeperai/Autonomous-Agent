"""A typed-prompt launch names a hyperspace or a space of the store directly: the corpus is
registered on first use, reused afterwards, and published for a hosted launch."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.corpus_registry import registry
from autonomous_agent.harness import adhoc_arm
from autonomous_agent.harness import arm_run as abx_benchmark
from extensions.agentcore import client
from extensions.agentcore.constants import CORPUS_REGISTRATION_KEY
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_NODE_CORPUS, register_samples
from tests.unit.corpus_estate import Estate, make_estate

PROMPT = "Make the cart refuse an empty basket."
#: The built-in corpora of these tests: a mono Maven estate and a many-repository Node estate.
MONO = SAMPLE_CORPUS.name
POLYREPO = SAMPLE_NODE_CORPUS.name


@pytest.fixture(autouse=True)
def _built_in_corpora(monkeypatch: pytest.MonkeyPatch) -> None:
    register_samples(monkeypatch)


class Captured:
    """`abx_benchmark._run_task`, replaced: what the entry handed the harness."""

    def __init__(self) -> None:
        self.calls: list[tuple[argparse.Namespace, Any, Path]] = []

    def __call__(self, args: argparse.Namespace, task: Any, report_path: Path) -> int:
        self.calls.append((args, task, report_path))
        return 0


@pytest.fixture
def estate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Estate:
    made = make_estate(tmp_path, monkeypatch)
    for key, value in made.env.items():
        monkeypatch.setenv(key, value)
    return made


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> Captured:
    captured = Captured()
    monkeypatch.setattr(abx_benchmark, "_run_task", captured)
    return captured


def local(estate: Estate, *argv: str) -> int:
    return adhoc_arm.main(
        ["--arm", "B", "--prompt", PROMPT, "--dry-run", *argv], corpus_seams=estate.seams()
    )


def test_hyperspace_registers_on_first_use_and_launches(
    estate: Estate, harness: Captured, capsys: pytest.CaptureFixture[str]
) -> None:
    code = local(estate, "--hyperspace", "Payments")

    out = capsys.readouterr().out
    assert code == 0
    assert estate.files() == ["Payments.json"]
    document = registry.load("Payments")
    assert document["source_kind"] == "hyperspace" and document["source_ids"] == ["Payments"]
    assert "registered Payments" in out and "access: 3/3 reachable" in out
    assert "next:" not in out
    args, task, _report = harness.calls[0]
    assert task.corpus == "Payments" and str(args.corpus) == "Payments"


def test_a_second_launch_reuses_the_registration(
    estate: Estate, harness: Captured, capsys: pytest.CaptureFixture[str]
) -> None:
    assert local(estate, "--hyperspace", "Payments") == 0
    first = registry.load("Payments")
    reads = list(estate.reads)
    capsys.readouterr()

    assert local(estate, "--hyperspace", "Payments") == 0

    out = capsys.readouterr().out
    assert estate.reads == reads, "the store is not read for a registration that exists"
    assert registry.load("Payments") == first
    assert "registered Payments" not in out and "fetch:" not in out
    assert len(harness.calls) == 2 and harness.calls[1][1].corpus == "Payments"


def test_space_registers_a_one_repository_corpus(estate: Estate, harness: Captured) -> None:
    assert local(estate, "--space", "cart@develop") == 0

    document = registry.load("cart@develop")
    assert document["source_kind"] == "space"
    assert [row["name"] for row in document["members"]] == ["cart"]
    assert harness.calls[0][1].corpus == "cart@develop"


@pytest.mark.parametrize(
    ("argv", "needles"),
    [
        (("--corpus", POLYREPO, "--hyperspace", "Payments"), ("--corpus", "--hyperspace")),
        (("--hyperspace", "Payments", "--space", "cart@develop"), ("--hyperspace", "--space")),
        (("--corpus", POLYREPO, "--space", "cart@develop"), ("--corpus", "--space")),
        (
            ("--hyperspace", "Payments", "--hyperspace", "Front"),
            ("add-corpus <name> --hyperspace Payments --hyperspace Front", "--corpus <name>"),
        ),
        (("--space", "cart@develop", "--space", "web@main"), ("--space", "once")),
    ],
)
def test_hyperspace_space_and_corpus_exclude_each_other(
    estate: Estate,
    harness: Captured,
    capsys: pytest.CaptureFixture[str],
    argv: tuple[str, ...],
    needles: tuple[str, ...],
) -> None:
    code = local(estate, *argv)

    err = capsys.readouterr().err
    assert code == 2 and len(err.strip().splitlines()) == 1
    for needle in needles:
        assert needle in err
    assert harness.calls == [] and estate.reads == [] and estate.files() == []


def test_an_id_equal_to_a_builtin_corpus_still_launches_on_the_hyperspace(
    estate: Estate,
    harness: Captured,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The names a registration may not take are the registry's own list.
    monkeypatch.setattr(registry, "BUILT_IN_NAMES", (*registry.BUILT_IN_NAMES, POLYREPO))
    estate.hyperspaces.append(
        {"id": POLYREPO, "name": POLYREPO, "space_ids": ["web@main", "cart@develop"]}
    )

    assert local(estate, "--hyperspace", POLYREPO) == 0

    out = capsys.readouterr().out
    assert estate.files() == [f"{POLYREPO}-hyperspace.json"]
    assert f"registered as {POLYREPO}-hyperspace" in out
    document = registry.load(f"{POLYREPO}-hyperspace")
    assert document["source_ids"] == [POLYREPO] and len(document["members"]) == 2
    assert harness.calls[0][1].corpus == f"{POLYREPO}-hyperspace"

    reads = list(estate.reads)
    assert local(estate, "--hyperspace", POLYREPO) == 0
    assert estate.reads == reads and estate.files() == [f"{POLYREPO}-hyperspace.json"]
    assert harness.calls[1][1].corpus == f"{POLYREPO}-hyperspace"


def test_an_unknown_hyperspace_is_refused_before_anything_is_spent(
    estate: Estate, harness: Captured, capsys: pytest.CaptureFixture[str]
) -> None:
    code = local(estate, "--hyperspace", "Nowhere")

    err = capsys.readouterr().err
    assert code == 2 and len(err.strip().splitlines()) == 1
    assert "Nowhere" in err and "Payments" in err
    assert harness.calls == [] and estate.files() == []


def local_path_hyperspace(estate: Estate, services: tuple[str, ...]) -> None:
    """A hyperspace named like a built-in corpus whose spaces were ingested from directories."""
    for service in services:
        estate.spaces.append(
            {
                "space_id": f"{service}@master",
                "space_kind": "service",
                "repo_url": f"/data/{MONO}/{service}",
                "last_commit_sha": "a" * 40,
            }
        )
    estate.hyperspaces.append(
        {
            "id": MONO,
            "name": MONO,
            "space_ids": [f"{service}@master" for service in services],
        }
    )


def test_a_local_path_hyperspace_named_like_a_builtin_uses_the_builtin_estate(
    estate: Estate,
    harness: Captured,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(adhoc_arm, "builtin_repositories", lambda corpus: {"svc-order", "svc-seat"})
    local_path_hyperspace(estate, ("svc-order", "svc-seat"))

    assert local(estate, "--hyperspace", MONO) == 0

    out = capsys.readouterr().out
    assert (
        f"hyperspace {MONO}: its spaces were ingested from local paths; using the built-in "
        f"corpus {MONO} (many-repository layout)"
    ) in out
    args, task, _report = harness.calls[0]
    assert task.corpus == MONO and estate.files() == []
    assert args.adhoc.start_repo == adhoc_arm.AUTO, "the store chooses the start repository"

    # A typed start repository is kept.
    assert local(estate, "--hyperspace", MONO, "--start-repo", "svc-seat") == 0
    assert harness.calls[1][0].adhoc.start_repo == "svc-seat"


def test_a_local_path_hyperspace_with_a_space_outside_the_builtin_is_refused(
    estate: Estate,
    harness: Captured,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(adhoc_arm, "builtin_repositories", lambda corpus: {"svc-order"})
    local_path_hyperspace(estate, ("svc-order", "svc-other"))

    code = local(estate, "--hyperspace", MONO)

    err = capsys.readouterr().err
    assert code == 2 and len(err.strip().splitlines()) == 1
    assert "local path" in err and "--url-base" in err
    assert harness.calls == [] and estate.files() == []


def test_the_hosted_launch_on_a_local_path_builtin_sends_the_builtin_corpus(
    estate: Estate, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adhoc_arm, "builtin_repositories", lambda corpus: {"svc-order", "svc-seat"})
    local_path_hyperspace(estate, ("svc-order", "svc-seat"))
    orchestrator = Orchestrator()
    published: list[str] = []

    code, _ = hosted(estate, orchestrator, published, "--hyperspace", MONO)

    payload = orchestrator.payloads[-1]
    assert code == 0 and published == [] and estate.files() == []
    assert payload["corpus"] == MONO and payload["start_repo"] == "auto"
    assert CORPUS_REGISTRATION_KEY not in payload
    assert f"using the built-in corpus {MONO}" in capsys.readouterr().err


class Orchestrator:
    """The hosted side, scripted: every request is accepted and kept."""

    def __init__(self) -> None:
        self.payloads: list[Mapping[str, Any]] = []

    def __call__(self, payload: Mapping[str, Any], *, session_id: str) -> Mapping[str, Any]:
        self.payloads.append(payload)
        return {"status": "accepted", "invocation_id": session_id}


def hosted(
    estate: Estate, orchestrator: Orchestrator, published: list[str], *argv: str
) -> tuple[int, list[str]]:
    lines: list[str] = []

    def publisher(document: Mapping[str, Any]) -> None:
        published.append(registry.digest(document))

    code = client.main(
        ["arm", "--arm", "X", "--prompt", PROMPT, *argv],
        invoker=orchestrator,
        out=lines.append,
        env=dict(estate.env),
        corpus_seams=estate.seams(),
        publisher=publisher,
    )
    return code, lines


def test_the_hosted_launch_publishes_what_the_runtimes_cannot_clone(
    estate: Estate, capsys: pytest.CaptureFixture[str]
) -> None:
    orchestrator = Orchestrator()
    published: list[str] = []

    code, lines = hosted(estate, orchestrator, published, "--hyperspace", "Payments")

    document = registry.load("Payments", estate.env)
    assert code == 0 and published == [registry.digest(document)]
    payload = orchestrator.payloads[-1]
    assert payload["action"] == "arm" and payload["corpus"] == "Payments"
    assert payload[CORPUS_REGISTRATION_KEY] == document
    assert lines[0].startswith("aa-"), "stdout's first line stays the invocation id"
    assert "registered Payments" in capsys.readouterr().err

    # Published at this registration already: the next launch sends nothing but the launch.
    code, _ = hosted(estate, orchestrator, published, "--hyperspace", "Payments")
    assert code == 0 and len(published) == 1

    # The registration changed: it is published again.
    estate.commit("ledger")
    assert estate.run("refresh-corpus", "Payments")[0] == 0
    code, _ = hosted(estate, orchestrator, published, "--hyperspace", "Payments")
    assert code == 0 and len(published) == 2
    assert published[1] == registry.digest(registry.load("Payments", estate.env))

    # The operator's own choice: nothing is published.
    code, _ = hosted(estate, orchestrator, published, "--space", "cart@develop", "--no-publish")
    assert code == 0 and len(published) == 2
    assert orchestrator.payloads[-1]["corpus"] == "cart@develop"


def test_the_hosted_launch_refuses_two_sources_before_anything_is_sent(
    estate: Estate, capsys: pytest.CaptureFixture[str]
) -> None:
    orchestrator = Orchestrator()
    published: list[str] = []

    code, _ = hosted(
        estate, orchestrator, published, "--corpus", POLYREPO, "--hyperspace", "Payments"
    )

    err = capsys.readouterr().err
    assert code == 2 and "--corpus" in err and "--hyperspace" in err
    assert orchestrator.payloads == [] and published == [] and estate.files() == []


def test_short_arm_flags_select_the_arm(estate: Estate, harness: Captured) -> None:
    code = adhoc_arm.main(["-B", "--prompt", PROMPT, "--dry-run", "--corpus", MONO])

    assert code == 0 and list(harness.calls[0][0].arm) == ["b"]

    orchestrator = Orchestrator()
    code = client.main(
        ["arm", "-X", "--prompt", PROMPT, "--corpus", MONO],
        invoker=orchestrator,
        out=lambda _line: None,
        env={},
    )
    assert code == 0 and orchestrator.payloads[-1]["arm"] == "X"

    # The long form means the same.
    code = client.main(
        ["arm", "--arm", "X", "--prompt", PROMPT, "--corpus", MONO],
        invoker=orchestrator,
        out=lambda _line: None,
        env={},
    )
    assert code == 0 and orchestrator.payloads[-1]["arm"] == "X"


def test_several_short_flags_join_the_arms(estate: Estate, harness: Captured) -> None:
    code = adhoc_arm.main(["-X", "-A", "-B", "--prompt", PROMPT, "--dry-run", "--corpus", MONO])

    assert code == 0 and list(harness.calls[0][0].arm) == ["a", "b", "x"]

    orchestrator = Orchestrator()
    code = client.main(
        ["arm", "-A", "-B", "-X", "--prompt", PROMPT, "--corpus", MONO],
        invoker=orchestrator,
        out=lambda _line: None,
        env={},
    )
    assert code == 0 and orchestrator.payloads[-1]["arm"] == "A+B+X"


def test_arm_and_a_short_flag_together_are_refused(
    estate: Estate, harness: Captured, capsys: pytest.CaptureFixture[str]
) -> None:
    code = adhoc_arm.main(["-B", "--arm", "X", "--prompt", PROMPT, "--dry-run", "--corpus", MONO])

    err = capsys.readouterr().err
    assert code == 2 and len(err.strip().splitlines()) == 1
    assert "--arm" in err and "-B" in err
    assert harness.calls == []

    orchestrator = Orchestrator()
    code = client.main(
        ["arm", "-B", "--arm", "X", "--prompt", PROMPT],
        invoker=orchestrator,
        out=lambda _line: None,
        env={},
    )
    err = capsys.readouterr().err
    assert code == 2 and "--arm" in err and "-B" in err and orchestrator.payloads == []

    # Neither form: one line naming both.
    code = adhoc_arm.main(["--prompt", PROMPT, "--dry-run", "--corpus", MONO])
    err = capsys.readouterr().err
    assert code == 2 and len(err.strip().splitlines()) == 1
    assert "-A, -B or -X" in err and "--arm" in err
    code = client.main(
        ["arm", "--prompt", PROMPT], invoker=orchestrator, out=lambda _line: None, env={}
    )
    err = capsys.readouterr().err
    assert code == 2 and "-A, -B or -X" in err and orchestrator.payloads == []
