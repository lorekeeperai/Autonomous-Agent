"""Tasks and corpora of the suite's own, for tests that launch the engine and need some
registered task or corpus rather than a particular one: a mono Maven estate with its task, and a
many-repository Node estate with its task."""

from __future__ import annotations

import pytest

from autonomous_agent.harness import corpus, task
from autonomous_agent.harness.corpus import Corpus, Member
from autonomous_agent.harness.task import Task

SAMPLE_CORPUS = Corpus(
    name="sample-estate",
    clone_url="https://example.invalid/sample-estate.git",
    branch="main",
    pinned_sha="0123456789abcdef0123456789abcdef01234567",
    service_glob="svc-*",
    needle="SampleAllocationKey",
)

SAMPLE_TASK = Task(
    id="sample-task",
    title="Cap the entries a customer may hold in one list",
    prompt="Customers may hold at most twenty entries in a list; say so when one more is refused.",
    hypothesis="Prediction. Every arm changes the one service that owns the list.",
    modules=("svc-list",),
    expect_touched=("svc-list",),
    corpus=SAMPLE_CORPUS.name,
)

#: The repositories of `SAMPLE_NODE_CORPUS`, by name.
SAMPLE_NODE_REPOSITORIES: tuple[str, ...] = ("ledger-api", "quote-api", "settlement-api")

SAMPLE_NODE_CORPUS = Corpus(
    name="sample-polyrepo",
    clone_url="",
    branch="",
    pinned_sha="",
    kind="polyrepo",
    toolchain="node",
    members=tuple(
        Member(
            name=name,
            clone_url=f"https://example.invalid/sample/{name}",
            branch="main",
            pinned_sha=f"{index:040x}",
            kind="code",
        )
        for index, name in enumerate(SAMPLE_NODE_REPOSITORIES, start=1)
    ),
    needle="@sample/",
)

SAMPLE_NODE_TASK = Task(
    id="sample-node-task",
    title="Hold a quote's price for the time the payer was told",
    prompt="A quoted price holds for the time the payer was told; say so when it has lapsed.",
    hypothesis="Prediction. Every arm changes the repository that prices a quote.",
    modules=("quote-api",),
    expect_touched=("quote-api",),
    start_repo="quote-api",
    corpus=SAMPLE_NODE_CORPUS.name,
)


def register_sample_task(monkeypatch: pytest.MonkeyPatch) -> Task:
    """Register `SAMPLE_CORPUS` and `SAMPLE_TASK` for the length of one test; the task returned is
    the one to name in `--tasks`, on `--corpus sample-estate`."""
    monkeypatch.setitem(corpus.REGISTRY, SAMPLE_CORPUS.name, SAMPLE_CORPUS)
    monkeypatch.setitem(task.TASKS, SAMPLE_TASK.id, SAMPLE_TASK)
    return SAMPLE_TASK


def register_sample_node_task(monkeypatch: pytest.MonkeyPatch) -> Task:
    """Register `SAMPLE_NODE_CORPUS` and `SAMPLE_NODE_TASK` for the length of one test; the task
    returned is the one to name in `--tasks`, on `--corpus sample-polyrepo`."""
    monkeypatch.setitem(corpus.REGISTRY, SAMPLE_NODE_CORPUS.name, SAMPLE_NODE_CORPUS)
    monkeypatch.setitem(task.TASKS, SAMPLE_NODE_TASK.id, SAMPLE_NODE_TASK)
    return SAMPLE_NODE_TASK


def register_samples(monkeypatch: pytest.MonkeyPatch) -> tuple[Task, Task]:
    """Register both sample estates and their tasks for the length of one test: the mono Maven
    task first, the many-repository Node task second."""
    return register_sample_task(monkeypatch), register_sample_node_task(monkeypatch)
