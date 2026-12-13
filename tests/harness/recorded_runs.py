"""Recorded harness runs, read for the test suites.

**This is the only test code allowed to touch the runs directory.** Every other test
reaches the corpus through the two kinds of read below, and the
exit-criteria test ``test_exit_criteria_recorded_run_corpus_reads.py`` scans the sources to keep it
that way. The rule the two kinds encode: *a statement about all recorded runs is an invariant over
whatever is on disk today; a figure is measured and reported, never asserted; an exact figure
belongs to a pinned read that names its run ids and the date.*

Why two kinds. Every paid trial adds files under the runs directory, so a test that globs the
directory and asserts an equality, an exact set or "every X is Y" is a test that goes red on
arithmetic rather than on behaviour — a timed-out stream with no ``result`` event, or a design with
an unusual story count, is enough. So:

* **Pinned reads** — ``pinned_run`` / ``pinned_runs`` — take run ids the test freezes and return a
  ``RunDir`` handle per id. Exact assertions are allowed over them: they are the corpus a figure was
  first measured on. A pinned run, or a pinned artifact inside a present run, that this checkout
  does not hold skips with its path in the message — a missing fixture, not a failing assertion.
* **Sweeps** — ``sweep_designs``, ``sweep_plans``, ``sweep_traces``, ``sweep_journal_rows``,
  ``sweep_streams`` — return every record under every run directory, each carrying the *evidence that
  decides its shape* (a ``result`` event present or not; a story count; the arm letter and status
  on disk; whether a journal row carries a field). A sweep test branches on that evidence and asserts
  each shape's own property; what it counts it measures (next bullet), never asserts. A
  sweep skips only when its root holds no run directory at all, and never because of what it
  finds: an unparseable file is a record with ``error`` set, not a silently dropped one. The root
  of a sweep is ``corpus_root()``: the configured runs directory when it holds a run directory,
  else ``FIXTURE_ROOT`` — one small synthetic run tracked with the suite, so a checkout whose
  git-ignored runs directory is empty still exercises every sweep test. A pinned read never
  falls back: its run ids name recorded runs. A sweep test is registered with
  ``@sweep(kind, …)``; the exit-criteria test checks the decorator's kinds against the reads the test
  calls and that the test calls no ``pytest.skip`` of its own.
* **Measurements** — ``measure(label, **figures)``. A sweep test never asserts a figure over the
  corpus, not even as a floor: a floor assumes the corpus cannot shrink, and archiving run
  directories off the box shrinks it. Such figures go through ``measure`` instead: stored in
  ``MEASUREMENTS`` with the run-directory count and the
  date, printed as a ``note:`` line, and listed by the repository-root ``conftest.py`` in the
  terminal summary of every run — re-derived from disk each time. The one count a sweep may assert
  is non-vacuity (at least one record of the shape it checks, as truthiness or against 0 or 1); a
  shape only some runs carry is asserted when found and counted, never required. The exit-criteria
  scan fails a sweep test that compares to a numeric literal of 2 or more.

Every read takes ``root`` so the helper itself is tested on a synthetic tree
(``test_recorded_runs.py``); ``RUNS_ROOT`` is the single literal that names the real one, and
``AA_RECORDED_RUNS_ROOT`` in the environment overrides it (the exit-criteria test runs the sweep
tests in a subprocess against a one-run corpus that way). An overridden root is read as it is,
without the fixture behind it.

**The checkout guard.** The environment's installed package points at the
main checkout, so a script started in a worktree without `PYTHONPATH=.` reads the recorded runs
with the main checkout's code - an old-against-new comparison then compares main with itself
and says "no change". `checkout_guard` raises `CheckoutMismatch` when the working directory
lies in a checkout and the imported `autonomous_agent` is another one's; `run_dirs` and
`pinned_runs` call it, so every read here does. A run from the main checkout, the suite in a
worktree (pytest puts its root first) and a working directory in no checkout pass.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import pytest

#: The environment variable that points the sweeps at another corpus root (test-suite only).
RUNS_ROOT_ENV = "AA_RECORDED_RUNS_ROOT"

#: The names a recorded run directory may hold its report and its flow document under: a run
#: directory keeps the files it was written with.
RECORDED_REPORT_NAMES: tuple[str, ...] = ("ABX_BENCHMARK_REPORT.md", "ABX_SMOKETEST_REPORT.md")
RECORDED_FLOW_NAMES: tuple[str, ...] = ("ABX_BENCHMARK_FLOW.md", "ABX_SMOKETEST_FLOW.md")


def _names(current: str, recorded: tuple[str, ...]) -> tuple[str, ...]:
    """``current`` first, then each of ``recorded`` that is not already there."""
    return tuple(dict.fromkeys((current, *recorded)))


def _report_names() -> tuple[str, ...]:
    """The configured report name (``[harness] report_name``), then the recorded ones."""
    from autonomous_agent import project_config

    return _names(str(project_config.default("harness.report_name")), RECORDED_REPORT_NAMES)


#: The names a run directory's report and flow document go by, the one the harness writes
#: first. The flow document's name is a constant of `abx_flow`, spelled here rather than imported
#: because the root `conftest.py` imports this module into every session; `test_abx_benchmark.py`
#: pins both tuples to the harness's names.
REPORT_NAMES: tuple[str, ...] = _report_names()
FLOW_NAMES: tuple[str, ...] = _names(RECORDED_FLOW_NAMES[0], RECORDED_FLOW_NAMES)


class CheckoutMismatch(RuntimeError):
    """The imported package is not the one of the checkout the process was started in."""


def _checkout_of(directory: Path) -> Path | None:
    """The nearest directory at or above `directory` that is a checkout of this repository (it
    holds the package and the harness), or `None`."""
    for candidate in (directory, *directory.parents):
        if (candidate / "autonomous_agent" / "__init__.py").is_file() and (
            candidate / "tests"
        ).is_dir():
            return candidate
    return None


def checkout_guard(cwd: Path | None = None, package_file: Path | None = None) -> Path | None:
    """The checkout the working directory lies in, after checking that the imported
    `autonomous_agent` is that checkout's own; `None` when the directory lies in none (nothing
    to compare). Raises `CheckoutMismatch`, naming both and the remedy, when the package was
    imported from another checkout - the measurement would be of that one's code."""
    here = _checkout_of((Path.cwd() if cwd is None else Path(cwd)).resolve())
    if here is None:
        return None
    if package_file is None:
        import autonomous_agent

        package_file = Path(str(autonomous_agent.__file__))
    imported = Path(package_file).resolve().parent.parent
    if imported != here:
        raise CheckoutMismatch(
            f"the working directory is in the checkout {here} but `autonomous_agent` was "
            f"imported from {imported}: this would measure that checkout's code. Run the "
            "script from the checkout's root with `PYTHONPATH=.`"
        )
    return here


def _runs_root(env: Mapping[str, str]) -> Path:
    """``env[AA_RECORDED_RUNS_ROOT]`` when set and non-empty, else the configured runs directory
    (``[harness] runs_dir``) of this checkout."""
    override = env.get(RUNS_ROOT_ENV, "")
    if override:
        return Path(override)
    # The one place that names it. Everything below reaches the runs through ``RUNS_ROOT``.
    from autonomous_agent import project_config

    return Path(__file__).resolve().parents[2] / str(project_config.default("harness.runs_dir"))


RUNS_ROOT: Path = _runs_root(os.environ)

#: The root of the fixture run: one synthetic run directory tracked with the suite, read by the
#: sweeps when the configured runs directory holds no run directory.
FIXTURE_ROOT: Path = Path(__file__).resolve().parents[1] / "fixtures" / "recorded_run"

#: The sentence the docs carry; quoted by the exit-criteria test.
RULE = (
    "a statement about all recorded runs is an invariant over whatever is on disk today; a "
    "figure is measured and reported, never asserted; an exact figure belongs to a pinned read "
    "that names its run ids and the date"
)

#: ``stream-<arm>-<trial>.jsonl`` — the letter is the one the file was written under (pre-rename
#: runs keep theirs; see ``abx_harness.Trial.disk_arm``).
_STREAM_NAME = re.compile(r"^stream-(?P<arm>[^-]+)-(?P<trial>\d+)\.jsonl$")


def _read_json(path: Path) -> tuple[Any, str]:
    """``(payload, "")`` or ``(None, error)``. Never raises: a broken file is evidence, not a crash."""
    try:
        return json.loads(path.read_text(encoding="utf-8")), ""
    except (OSError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _parse_line(line: str) -> dict[str, Any] | None:
    """One JSON-lines record as a dict, or ``None`` for a blank, truncated or non-object line."""
    if not line.strip():
        return None
    try:
        payload = json.loads(line)
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


# --- run directories ------------------------------------------------------------------------


@dataclass(frozen=True)
class RunDir:
    """A pinned handle on one run directory. Its readers skip when the artifact is absent."""

    id: str
    path: Path

    def artifact(self, relpath: str) -> Path:
        """A file inside the run, skipping with its path when the checkout does not hold it."""
        target = self.path / relpath
        if not target.exists():
            pytest.skip(f"{target} is not present in this checkout")
        return target

    def tree(self, name: str, *, holding: str = "") -> Path:
        """An arm worktree or cache inside the run (``wt-x-1``, ``cache-a-1``), or a skip.

        Such a tree is not part of the run's record: the cleanup procedure removes it from a
        completed run, and a worktree rebuilt from the record is a source tree without build output.
        ``holding`` is a glob, relative to the tree, of the files the test reads; a tree that is
        absent, or holds none of them, skips with its path - a missing fixture, not a failure.
        """
        target = self.path / name
        if not target.is_dir():
            pytest.skip(f"{target} is not present in this checkout (removed in a cleanup)")
        if holding and next(target.glob(holding), None) is None:
            pytest.skip(f"{target} holds no {holding} in this checkout (removed or rebuilt)")
        return target

    def _first_present(self, names: tuple[str, ...], what: str) -> Path:
        """The first of ``names`` this run holds, else a skip naming every candidate."""
        for name in names:
            target = self.path / name
            if target.exists():
                return target
        pytest.skip(f"{self.path} holds no {what} ({', '.join(names)}) in this checkout")

    def report(self) -> Path:
        """The run's report by whichever name it holds (``REPORT_NAMES``), the current one preferred."""
        return self._first_present(REPORT_NAMES, "report")

    def flow(self) -> Path:
        """The run's flow document by whichever name it holds (``FLOW_NAMES``), the current one preferred."""
        return self._first_present(FLOW_NAMES, "flow document")

    def journal_rows(self) -> list[JournalRow]:
        """Every row of ``trials.jsonl``, with its shape evidence."""
        return _journal_rows(self.id, self.artifact("trials.jsonl"))

    def stream(self, name: str) -> StreamRecord:
        """One named ``stream-*.jsonl``."""
        return _stream(self.id, self.artifact(name))

    def streams(self, glob: str = "stream-*.jsonl") -> list[StreamRecord]:
        """Every stream matching ``glob``, sorted by name. An empty match is an empty list."""
        return [_stream(self.id, p) for p in sorted(self.path.glob(glob))]

    def aa_runs(self) -> list[Path]:
        """Arm X's run directories under ``aa-runs/``, sorted."""
        return sorted(p for p in (self.path / "aa-runs").glob("*") if p.is_dir())


def run_dirs(root: Path = RUNS_ROOT) -> list[RunDir]:
    """Every run directory under ``root``: an immediate child directory whose name does not start
    with ``_`` (``_baselines``, ``_gen5_logs``, ``_mountprobe`` … are harness residue, not runs)."""
    checkout_guard()  # never another checkout's code over the record
    if not root.is_dir():
        return []
    return [
        RunDir(p.name, p)
        for p in sorted(root.iterdir())
        if p.is_dir() and not p.name.startswith("_")
    ]


def pinned_run(run_id: str, *, root: Path = RUNS_ROOT) -> RunDir:
    """The one run a test froze, or a skip naming it."""
    return pinned_runs((run_id,), root=root)[0]


def pinned_runs(run_ids: tuple[str, ...], *, root: Path = RUNS_ROOT) -> tuple[RunDir, ...]:
    """Handles for exactly these run ids, in order; skips on the first one this checkout lacks."""
    checkout_guard()
    out = []
    for run_id in run_ids:
        path = root / run_id
        if not path.is_dir():
            pytest.skip(f"pinned run {run_id!r} is not present in this checkout ({path})")
        out.append(RunDir(run_id, path))
    return tuple(out)


# --- records ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class JournalRow:
    """One line of a ``trials.jsonl``, with the evidence that decides which shape it is."""

    run_id: str
    path: Path
    #: 1-based line number in the file (blank lines count, so the number points at the file).
    line: int
    payload: dict[str, Any]
    #: ``""`` when the line parsed; else why it did not (``payload`` is then ``{}``).
    error: str
    status: str
    #: The arm letter as written in the file — pre-rename rows keep the old vocabulary.
    arm_on_disk: str
    has_arm_naming: bool
    has_token_source: bool
    has_gate_verdict: bool
    has_compiled: bool


@dataclass(frozen=True)
class StreamRecord:
    """One ``stream-<arm>-<n>.jsonl`` transcript."""

    run_id: str
    path: Path
    arm_on_disk: str
    trial: int
    lines: tuple[str, ...]
    #: Whether any line is a ``{"type": "result", …}`` event — a killed ``claude`` writes none.
    has_result_event: bool
    #: Whether that result event carries ``is_error: true`` — the CLI ended on an API error
    #: (``terminal_reason`` ``api_error``). Such a stream is neither completed nor killed, and it
    #: may or may not hold a ``modelUsage``: ``result_billed`` below tells the two apart. ``False``
    #: when there is no result event.
    result_is_error: bool = False
    #: Whether that result event's ``modelUsage`` is a non-empty mapping — evidence read from the raw
    #: event, never from the parser. Beside ``result_is_error`` it splits the API-error results into
    #: billed (the error came after billed turns: a spend that is counted) and unbilled (the error
    #: came before any token: ``{}``, a true zero). A non-mapping value is not billing evidence;
    #: ``False`` when there is no result event.
    result_billed: bool = False


@dataclass(frozen=True)
class DesignRecord:
    """One ``aa-runs/<run>/design.json``."""

    run_id: str
    aa_run_id: str
    path: Path
    payload: dict[str, Any] | None
    error: str
    #: ``len(payload["stories"])``; ``None`` when the file did not parse as such an object.
    story_count: int | None


@dataclass(frozen=True)
class PlanRecord:
    """One ``aa-runs/<run>/tasks.json`` with the two siblings a traceability check needs."""

    run_id: str
    aa_run_id: str
    path: Path
    payload: dict[str, Any] | None
    requirements_present: bool
    requirements: dict[str, Any] | None
    design_present: bool
    design: dict[str, Any] | None
    #: Parse errors of the plan or of a *present* sibling; ``()`` when everything present parsed.
    errors: tuple[str, ...]


@dataclass(frozen=True)
class TraceRecord:
    """One ``aa-runs/<run>/trace.jsonl`` with the run's ledger, when one was written."""

    run_id: str
    aa_run_id: str
    path: Path
    ledger: dict[str, Any] | None
    #: ``ledger["implement_code"]`` as a bool, or ``None`` without a readable ledger.
    ledger_implement_code: bool | None
    #: ``""`` unless a present ``ledger.json`` failed to parse.
    error: str
    #: Every ``agents/*/trace.jsonl`` beneath the run-level trace: the role
    #: containers' and the children's own records, which a sweep over "what the agents wrote" must
    #: read beside the run-level file; ``()`` on a run without the directory.
    agent_traces: tuple[Path, ...] = ()


# --- readers ---------------------------------------------------------------------------------


def _journal_rows(run_id: str, path: Path) -> list[JournalRow]:
    rows: list[JournalRow] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        payload = _parse_line(line)
        if payload is None:
            rows.append(
                JournalRow(
                    run_id, path, number, {}, "line is not a JSON object", "", "", *([False] * 4)
                )
            )
            continue
        usage = (payload.get("metrics") or {}).get("usage") or {}
        score = payload.get("score") or {}
        rows.append(
            JournalRow(
                run_id=run_id,
                path=path,
                line=number,
                payload=payload,
                error="",
                status=str(payload.get("status", "")),
                arm_on_disk=str(payload.get("arm", "")),
                has_arm_naming="arm_naming" in payload,
                has_token_source=isinstance(usage, dict) and "token_source" in usage,
                has_gate_verdict=isinstance(score, dict) and "no_regressions" in score,
                has_compiled=isinstance(score, dict) and "compiled" in score,
            )
        )
    return rows


def _stream(run_id: str, path: Path) -> StreamRecord:
    lines = tuple(path.read_text(encoding="utf-8").splitlines())
    match = _STREAM_NAME.match(path.name)
    arm = match.group("arm") if match else ""
    trial = int(match.group("trial")) if match else -1
    results = [
        p for ln in lines if (p := _parse_line(ln)) is not None and p.get("type") == "result"
    ]
    return StreamRecord(
        run_id,
        path,
        arm,
        trial,
        lines,
        has_result_event=bool(results),
        result_is_error=any(bool(p.get("is_error")) for p in results),
        result_billed=any(
            isinstance(mu := p.get("modelUsage"), dict) and bool(mu) for p in results
        ),
    )


def corpus_root(env: Mapping[str, str] = os.environ) -> Path:
    """The root the sweeps and ``measure`` read: ``env[AA_RECORDED_RUNS_ROOT]`` when set and
    non-empty, whatever it holds; else ``RUNS_ROOT`` when it holds a run directory; else
    ``FIXTURE_ROOT``."""
    override = env.get(RUNS_ROOT_ENV, "")
    if override:
        return Path(override)
    return RUNS_ROOT if run_dirs(RUNS_ROOT) else FIXTURE_ROOT


def _require_corpus(root: Path | None) -> list[RunDir]:
    """The run directories of ``root``, or of ``corpus_root()`` without one. The one skip a sweep
    may take: a root with no run directory at all."""
    root = corpus_root() if root is None else root
    dirs = run_dirs(root)
    if not dirs:
        pytest.skip(f"no run directory under {root} in this checkout")
    return dirs


def _aa_runs(run: RunDir) -> list[Path]:
    return run.aa_runs()


def sweep_designs(*, root: Path | None = None) -> list[DesignRecord]:
    """Every ``aa-runs/*/design.json`` on disk, with its story count."""
    out: list[DesignRecord] = []
    for run in _require_corpus(root):
        for aa_run in _aa_runs(run):
            path = aa_run / "design.json"
            if not path.is_file():
                continue
            payload, error = _read_json(path)
            stories = payload.get("stories") if isinstance(payload, dict) else None
            count = len(stories) if isinstance(stories, list) else None
            if isinstance(payload, dict) and count is None and not error:
                error = "design.json has no `stories` list"
            out.append(
                DesignRecord(
                    run.id,
                    aa_run.name,
                    path,
                    payload if isinstance(payload, dict) else None,
                    error,
                    count,
                )
            )
    return out


def sweep_plans(*, root: Path | None = None) -> list[PlanRecord]:
    """Every ``aa-runs/*/tasks.json`` on disk, with the run's ``requirements.json`` and ``design.json``."""
    out: list[PlanRecord] = []
    for run in _require_corpus(root):
        for aa_run in _aa_runs(run):
            path = aa_run / "tasks.json"
            if not path.is_file():
                continue
            payload, error = _read_json(path)
            errors = [f"tasks.json: {error}"] if error else []
            siblings: dict[str, dict[str, Any] | None] = {}
            presence: dict[str, bool] = {}
            for name in ("requirements", "design"):
                sibling = aa_run / f"{name}.json"
                presence[name] = sibling.is_file()
                if not presence[name]:
                    siblings[name] = None
                    continue
                sibling_payload, sibling_error = _read_json(sibling)
                if sibling_error:
                    errors.append(f"{name}.json: {sibling_error}")
                siblings[name] = sibling_payload if isinstance(sibling_payload, dict) else None
            out.append(
                PlanRecord(
                    run_id=run.id,
                    aa_run_id=aa_run.name,
                    path=path,
                    payload=payload if isinstance(payload, dict) else None,
                    requirements_present=presence["requirements"],
                    requirements=siblings["requirements"],
                    design_present=presence["design"],
                    design=siblings["design"],
                    errors=tuple(errors),
                )
            )
    return out


def sweep_traces(*, root: Path | None = None) -> list[TraceRecord]:
    """Every ``aa-runs/*/trace.jsonl`` on disk, with the run's ledger when one exists."""
    out: list[TraceRecord] = []
    for run in _require_corpus(root):
        for aa_run in _aa_runs(run):
            path = aa_run / "trace.jsonl"
            if not path.is_file():
                continue
            ledger_path = aa_run / "ledger.json"
            ledger: dict[str, Any] | None = None
            error = ""
            implement_code: bool | None = None
            if ledger_path.is_file():
                payload, error = _read_json(ledger_path)
                if isinstance(payload, dict):
                    ledger = payload
                    if "implement_code" in payload:
                        implement_code = bool(payload["implement_code"])
            agent_traces = tuple(sorted((aa_run / "agents").glob("*/trace.jsonl")))
            out.append(
                TraceRecord(run.id, aa_run.name, path, ledger, implement_code, error, agent_traces)
            )
    return out


def sweep_journal_rows(*, root: Path | None = None) -> list[JournalRow]:
    """Every row of every ``trials.jsonl`` on disk, in run order then file order."""
    out: list[JournalRow] = []
    for run in _require_corpus(root):
        path = run.path / "trials.jsonl"
        if path.is_file():
            out.extend(_journal_rows(run.id, path))
    return out


def sweep_streams(*, root: Path | None = None) -> list[StreamRecord]:
    """Every ``stream-*.jsonl`` on disk, whichever letter it was written under."""
    out: list[StreamRecord] = []
    for run in _require_corpus(root):
        out.extend(run.streams())
    return out


# --- measurements -----------------------------------------------------------------------------

Figure = int | float | str

#: ``label -> {**figures, "run_dirs": <count>, "date": dd/mm/yyyy}``; one entry per label, the
#: latest call wins. Read by the repository-root ``conftest.py`` for the terminal summary.
MEASUREMENTS: dict[str, dict[str, Figure]] = {}

_CONTEXT_KEYS = ("run_dirs", "date")


def _render(label: str, entry: Mapping[str, Figure]) -> str:
    figures = " · ".join(f"{k} {v}" for k, v in entry.items() if k not in _CONTEXT_KEYS)
    return f"note: {label}: {figures} (over {entry['run_dirs']} run directories, {entry['date']})"


def measure(label: str, /, **figures: Figure) -> str:
    """Record figures about the corpus instead of asserting them.

    Stores them under ``label`` with the number of run directories under ``corpus_root()`` and today's
    date, prints one ``note:`` line (the suite's "reported rather than failed" channel) and returns
    it, so a test can use the line as the message of its non-vacuity assertion. A later call with
    the same label replaces the earlier entry.
    """
    entry: dict[str, Figure] = {
        **figures,
        "run_dirs": len(run_dirs(corpus_root())),
        "date": datetime.now(tz=UTC).astimezone().strftime("%d/%m/%Y"),
    }
    MEASUREMENTS[label] = entry
    line = _render(label, entry)
    print(line)
    return line


def render_measurements() -> list[str]:
    """One ``note:`` line per recorded label, sorted by label; ``[]`` when nothing was measured."""
    return [_render(label, MEASUREMENTS[label]) for label in sorted(MEASUREMENTS)]


# --- the inventory ---------------------------------------------------------------------------

#: Read name -> kind. The exit-criteria test requires every ``sweep_*`` callable here to have a kind,
#: and every test calling one to declare that kind with ``@sweep``.
SWEEP_KINDS: dict[str, str] = {
    "sweep_designs": "designs",
    "sweep_plans": "plans",
    "sweep_traces": "traces",
    "sweep_journal_rows": "journals",
    "sweep_streams": "streams",
}

#: ``"<module>::<qualname>" -> kinds`` for every test decorated with ``@sweep``. Filled at import
#: time; the exit-criteria test verifies registration statically (AST) so it does not depend on
#: which modules pytest happened to import.
SWEEP_INVENTORY: dict[str, tuple[str, ...]] = {}

F = TypeVar("F", bound=Callable[..., Any])


def sweep(*kinds: str) -> Callable[[F], F]:
    """Register a sweep test with the kinds of read it performs. Returns the function unchanged."""
    known = set(SWEEP_KINDS.values())
    unknown = sorted(set(kinds) - known)
    if not kinds or unknown:
        raise ValueError(
            f"unknown sweep kind(s) {unknown or ['(none given)']}; known: {sorted(known)}"
        )

    def register(fn: F) -> F:
        SWEEP_INVENTORY[f"{fn.__module__}::{fn.__qualname__}"] = tuple(kinds)
        return fn

    return register
