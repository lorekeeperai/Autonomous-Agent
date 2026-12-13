"""The task an arm runs, and the registry a caller fills with named tasks.

A task is a prompt with the corpus it is written against and, optionally, what a reference
solution touches. The registry is empty until a caller registers tasks; a typed prompt needs none.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from autonomous_agent.harness import harness_config


def _default_corpus() -> str:
    """The configured default corpus, read when a task is built."""
    return str(harness_config.default("corpus"))


@dataclass(frozen=True)
class ExpectedArtifacts:
    """The files a reference solution changes in one directory of the corpus.

    Paths or globs relative to ``directory``. Read by a helper that
    compares each arm's changed files against them:
    expected and found, expected and missing, found and unexpected.
    """

    #: A directory of the corpus (``ts-contacts-service``, ``central-ledger``).
    directory: str
    #: Source files the reference solution changes or adds.
    sources: tuple[str, ...]
    #: Test files the reference solution adds.
    tests: tuple[str, ...]
    #: Schema, message or interface files that change (an API, a contract, a migration); empty when
    #: the feature is internal to the directory.
    interfaces: tuple[str, ...] = ()


@dataclass(frozen=True)
class Task:
    """One implementation task, run identically in every arm."""

    id: str
    #: One line saying what the task does and what it measures.
    title: str
    #: Given verbatim to every arm. A product manager's statement of the feature and its flow:
    #: no instrument, service, file, class, endpoint or constraint (see the module docstring).
    prompt: str
    #: Pre-registered, three labelled parts - Prediction, Blast radius (from Lorekeeper),
    #: Falsification - written against the single-pass build named in the module docstring.
    hypothesis: str
    #: Maven modules to run as the validation gate.
    modules: tuple[str, ...] = ()
    #: Ground truth for "did it actually do the work", checked after the run.
    expect_touched: tuple[str, ...] = ()
    is_negative_control: bool = False
    #: Names a diff-derived invariant check in ``scoring.INVARIANTS``. Where a task has
    #: one it is the score, and ``expect_touched`` overlap is descriptive only.
    invariant: str = ""
    #: The single repository a multi-repo trial starts in. Empty means the task runs
    #: against the monorepo layout.
    start_repo: str = ""
    #: The corpus-registry name (``autonomous_agent.harness.corpus.REGISTRY``) the task is written against. The
    #: harness refuses a task whose corpus is not the selected one before any arm starts
    #: (``foreign_corpus_refusal``), so a task may be registered ahead of its corpus at no cost.
    corpus: str = field(default_factory=_default_corpus)
    notes: str = ""
    #: Per directory, the files the reference solution changes (``ExpectedArtifacts``), read by
    #: a helper against each arm's diff. ``()`` means none declared.
    expected_artifacts: tuple[ExpectedArtifacts, ...] = ()


#: The registered tasks by id, in registration order, and the retired ones - kept so a recorded
#: run re-renders against the prompt its arms received.
TASKS: dict[str, Task] = {}
RETIRED_TASKS: dict[str, Task] = {}


_default_task_id = ""


def register_tasks(
    *, registered: Iterable[Task] = (), retired: Iterable[Task] = (), default: str = ""
) -> None:
    """Add tasks to the registry; an id registered again is replaced in place. `default` names
    the registered task a launch runs when it names none."""
    global _default_task_id
    TASKS.update({task.id: task for task in registered})
    RETIRED_TASKS.update({task.id: task for task in retired})
    if default:
        _default_task_id = default


def default_task_id() -> str:
    """The id of the task a launch runs when it names none; `""` when no caller named one."""
    return _default_task_id


def get_task(task_id: str, *, include_retired: bool = False) -> Task:
    """The registered task, or - for a re-render of a recorded run only - a retired one.

    ``--tasks`` never passes ``include_retired``: a retired id is refused by name so nobody runs a
    frozen text again by accident, while ``abx_benchmark._rerender`` does pass it so a recorded
    run's report can be rebuilt against the prompt its arms actually received.
    """
    if task_id in TASKS:
        return TASKS[task_id]
    if include_retired and task_id in RETIRED_TASKS:
        return RETIRED_TASKS[task_id]
    known = ", ".join(sorted(TASKS))
    # The wording names no date.
    retired = " (retired: re-render only)" if task_id in RETIRED_TASKS else ""
    raise KeyError(f"unknown task {task_id!r}{retired}; known: {known}") from None


def foreign_corpus_refusal(tasks: Iterable[Task], corpus_name: str) -> str | None:
    """The refusal line for the first task written against another corpus, else ``None``.

    Pure, so a unit test drives it without a run. Both entry points call it right after
    ``get_corpus(args.corpus)`` and, on a line, print it to stderr and exit 2 - before the
    preflight, the dry run, any container, model call or spend. ``--tasks '*'`` keeps its meaning
    (every registered task); the registry lists the Mojaloop group last so a ``*`` run finishes the
    train-ticket set before it is refused here.
    """
    for task in tasks:
        if task.corpus != corpus_name:
            return (
                f"task {task.id} is written against corpus '{task.corpus}', not the selected "
                f"'{corpus_name}'; run with --corpus {task.corpus} once that corpus is registered, "
                f"or select tasks of '{corpus_name}'"
            )
    return None


#: The clause that closes a prompt with its exit criteria; ``exit_criteria`` reads after its last
#: occurrence.
DONE_WHEN = "Done when:"


def exit_criteria(task: Task) -> tuple[str, ...]:
    """The task's exit criteria, one per ``;`` of the prompt's last ``Done when:`` clause.

    The prompt is the only copy of the criteria (never a second field);
    a reader numbers them ``C1..Cn`` in this order. Each piece
    is stripped of whitespace and of one trailing ``.``; empty pieces are dropped. ``()`` for a
    prompt without the clause.
    """
    _, found, tail = task.prompt.rpartition(DONE_WHEN)
    if not found:
        return ()
    criteria = []
    for piece in tail.split(";"):
        text = piece.strip()
        if text.endswith("."):
            text = text[:-1].rstrip()
        if text:
            criteria.append(text)
    return tuple(criteria)
