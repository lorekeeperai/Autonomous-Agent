"""Scoring: what separates a working change from a plausible one.

Four properties.

**The gate is differential, not absolute.** The corpus ships red at the pin -
`ts-station-service` alone fails one test and errors on seven, on code no arm touched.
An absolute "tests pass" gate would fail every trial in both arms and measure nothing,
so what counts is whether an arm broke something that was passing before.

**Neither arm's self-report is trusted.** In particular the pipeline's own `status.md`
is ignored: its integration pass reports build and test results from a container the run
workspace is not mounted into, so those fields describe the container rather than the
deliverable. What an arm changed comes from `git status` in its own worktree.

**The invariant is the score; recall is description.** These prompts are product-shaped
and admit more than one correct design, so overlap with a reference file list can be low
without being wrong - and can be high while the change does not work. Where a task
declares an invariant, that is the score, and `recall` is reported beside it.

**Recall is a touch count, not a correctness claim.** A service counts as
touched if any file in it changed, whether the change works or not; `Score.correct_recall` narrows
that to the touched services the gate's own per-module verdict says compiled and regressed nothing,
and reads `None` wherever there is no such verdict rather than pretending to one. A service outside
the task's list never lowers recall - it is `overreach`, counted in `overreach_count` and explained
in a two-sentence note per service (`overreach_note`) whose *what* half is measured from the diff
and whose *why* half is the arm's own account, labelled unverified. *Correct* here means compiled in
the gate's reactor and regressed nothing that passed at the baseline in that module; it does not
mean the feature works, and nothing in this harness claims that.

**Where the scorers live.** The scorers, ``INVARIANTS`` and ``GroundTruthUnavailable`` are defined
in the first section below, and the score follows.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent.harness.trial_outcome import RECALL_REASON_ADHOC

# ================================================================================================
# the invariant scorers
# ================================================================================================
# A scorer takes `(diff, corpus_root, sha)` and returns `(checks, detail)`: a dict of named
# booleans that *is* the score, plus the populations behind it so a result is auditable.


class GroundTruthUnavailable(RuntimeError):
    """The pinned tree could not answer, so no verdict about an arm is possible.

    **What it guards.** Every population below is derived from
    `git` against the pinned SHA at scoring time, so that no service list is
    hardcoded here. But `git grep` exits **1** when there are no matches - a legitimate answer -
    and **128** when the command actually failed: a SHA the repository does not contain, a path
    that is not a repository, a corrupt index. Both arrive as an empty stdout. Read from stdout
    alone, a fault in the *harness* would produce empty populations, every check over them would
    come back False, and the run would report that *the arm* had failed the invariant.

    **One check would not merely lose information, it would invert.** `no_new_service` is
    `not (set(added) - known)`; with `known` empty every service the arm touched looks like one
    it invented, so a git failure would become a specific accusation that the arm created
    top-level directories it had not created.

    **An empty population is refused too, not only a failed command.** That is the half no exit
    code catches, and the likelier fault of the two: a corpus whose services move one directory
    deeper keeps a valid SHA, a valid worktree and a `git grep` that exits 1, and would score
    every trial False for ever. If the ground truth is empty there is nothing to score against,
    whatever git thought of the question.

    Raised rather than returned, because there is no honest verdict to return - and caught in
    exactly one place, `scoring.score_diff`, which turns it into *not scoreable* rather than
    letting it reach a caller that has already paid for the trial.
    """


InvariantScorer = Callable[[str, Path, str], tuple[dict[str, bool], dict[str, Any]]]

#: The registered scorers, by the name a task declares. Empty until a caller registers one.
INVARIANTS: dict[str, InvariantScorer] = {}


def register_invariant(name: str, scorer: InvariantScorer) -> None:
    """Register `scorer` under `name`; a name registered again is replaced."""
    INVARIANTS[name] = scorer


# ================================================================================================
# the score
# ================================================================================================

#: The `built` values under which the gate has a verdict about a module: the reactor built it, or
#: tried and failed. `skipped` and `unknown` are the reactor's own "nothing to say", and so is an
#: absent entry - a touched service carrying one is *unverified*, never failed.
_BUILT_WITH_VERDICT = frozenset({"success", "failure"})
#: `node_gate.BUILT_NOT_GATED` by value (no import - `node_gate` is the gate's
#: module, this one only reads its rows): no verdict, so a touched service carrying it is unverified.
_BUILT_NOT_GATED = "not gated"


def _entry_has_verdict(entry: Any) -> bool:
    """Is this `by_service` entry one the gate can speak for at all? Not an `extra: true` row:
    its tests ran without a baseline, so it says what passes and fails, not
    whether the arm regressed anything - a touched service carrying one stays *unverified*."""
    return (
        isinstance(entry, dict)
        and entry.get("built") in _BUILT_WITH_VERDICT
        and not entry.get("extra")
    )


def _entry_compiled(entry: dict[str, Any]) -> bool:
    """`compiled`, read as `built == "success"` when an entry does not carry the key.

    Under `-fae` a module whose tests fail is `FAILURE` in the reactor yet compiled - the corpus
    ships red at the pin - so a `compiled: true` on a `built: failure` entry is the common case,
    not a contradiction, and `built == "success"` is only the fallback for a thinner entry.
    """
    return bool(entry.get("compiled", entry.get("built") == "success"))


def _entry_is_correct(entry: Any) -> bool:
    """Compiled in the gate's reactor and regressed nothing that passed at the baseline."""
    return _entry_has_verdict(entry) and _entry_compiled(entry) and not entry.get("regressions")


@dataclass
class Score:
    """One trial's outcome. ``invariants`` is the score; the rest is description."""

    #: Named check -> held. **None when the invariant was not scored**, for either of two
    #: reasons: the task declares none, or the pinned tree could not supply the ground truth to
    #: score it against (`GroundTruthUnavailable`, defined above). Both are "no verdict", which is
    #: what `invariant_held` returns for them, and neither is a verdict of False.
    #:
    #: **Never assign `{}` here.** `invariant_held` is `all(self.invariants.values())` and
    #: `all([])` is `True`, so an empty dict would score as *every check held* - the
    #: inversion this field's None case avoids. `score_diff` assigns either a populated
    #: dict or None.
    invariants: dict[str, bool] | None = None
    #: Populations and observations behind the checks, so a score is auditable.
    detail: dict[str, Any] = field(default_factory=dict)

    #: Services the arm changed, from git rather than from its own account.
    touched: list[str] = field(default_factory=list)
    #: The task's reference solution.
    expected: list[str] = field(default_factory=list)

    #: Build/test gate: **did the gate itself run**, and nothing else. Required, so a gate that
    #: could not run reports False rather than defaulting to clean - the failure mode that makes a
    #: skipped gate indistinguishable from a passing one. Whether the code compiled is
    #: `compiled`, so "no container runtime" and "broken code" stay apart. A journal row without
    #: a `compiled` key carries `ran and compiled` in this field.
    gate_ran: bool = False
    #: Did the tree the gate ran against compile? **Three-state.**
    #:
    #: `None` means "no separate compile verdict was recorded", which is true of two populations: a
    #: `Score` no gate ever touched (a skipped gate, a gate that raised, a trial the cost ceiling
    #: prevented) and **a journal row without the key**, where `gate_ran` alone carries
    #: `ran and compiled`. `compiled_verdict` resolves both by falling back to `gate_ran`, so
    #: `no_regressions` re-derives for such a row. A default of `False` would flip `no_regressions`
    #: to False for every such row; a default of `True` would
    #: write "the code compiled" into the journal for trials where no gate ran at all, which is a
    #: claim this harness cannot make. `None` is the only default that is neither.
    compiled: bool | None = None
    regressions: list[str] = field(default_factory=list)
    gate_summary: str = ""
    #: Why `recall` was not measured (`autonomous_agent.harness.trial_outcome`): set for a
    #: trial that did not end `ok` and changed nothing - `recall` then reads `None`, never `0.0`,
    #: which would say "measured, and nothing of the reference was reached". `""` on every other
    #: row and on a journal row without the field.
    recall_reason: str = ""

    @property
    def invariant_held(self) -> bool | None:
        """The score for a task with invariants: every one of them holds."""
        if self.invariants is None:
            return None
        return all(self.invariants.values())

    @property
    def recall(self) -> float | None:
        """Overlap with the reference solution. Descriptive where an invariant exists. `None` for a
        task without a reference and for a score that says why it was not measured."""
        if not self.expected or self.recall_reason:
            return None
        hit = len(set(self.touched) & set(self.expected))
        return round(hit / len(self.expected), 3)

    @property
    def overreach(self) -> list[str]:
        """Services changed that the task did not ask for. None for an ad hoc prompt: with
        no expected set nothing is outside it."""
        if self.recall_reason == RECALL_REASON_ADHOC:
            return []
        return sorted(set(self.touched) - set(self.expected))

    @property
    def overreach_count(self) -> int:
        """How many services the arm changed outside the task's list. Never lowers `recall`."""
        return len(self.overreach)

    def _by_service(self) -> dict[str, Any] | None:
        """The gate's per-service verdicts, or None when there are none to read.

        Read from the dict shape `_apply_gate` journals (`GateResult.as_dict()`), never from a
        `maven.GateResult`, so a row loaded from `trials.jsonl` is scoreable without a gate object.
        None for three populations, none of which is a verdict of anything: no `detail["gate"]` at
        all (the gate was skipped, raised, or was never reached); a gate that records it did not
        run (`ran: false` - `run_gate` leaves `by_service` `{}` on the no-runtime path, and reading
        that `{}` as "every touched service unverified" would describe a build nothing attempted);
        and a `gate` block with no `by_service` key.
        A present `by_service`, even an empty one, on a gate that ran is a verdict set.
        """
        gate = self.detail.get("gate")
        if not isinstance(gate, dict) or gate.get("ran") is False:
            return None
        by_service = gate.get("by_service")
        return by_service if isinstance(by_service, dict) else None

    @property
    def correct_touched(self) -> list[str] | None:
        """Touched services whose gate entry compiled with no regressions; None without a verdict.

        `built == "success"` is deliberately **not** the bar - see `_entry_compiled`. Sorted, like
        `overreach`, so the journal is stable across runs.
        """
        by_service = self._by_service()
        if by_service is None:
            return None
        return sorted(s for s in set(self.touched) if _entry_is_correct(by_service.get(s)))

    @property
    def unverified_touched(self) -> list[str]:
        """Touched services the gate has no verdict for: absent, `skipped` or `unknown`.

        `[]` when `correct_touched` is None - no verdict at all is a different statement from
        "these particular services went unverified", and only the second is a list.
        """
        by_service = self._by_service()
        if by_service is None:
            return []
        return sorted(s for s in set(self.touched) if not _entry_has_verdict(by_service.get(s)))

    @property
    def correct_recall(self) -> float | None:
        """|correct_touched ∩ expected| / |expected|, 3 dp; None without a verdict or a reference.

        Reported beside `recall`, never instead of it. *Correct* means compiled in the gate's
        reactor with no regression in that module - not that the feature works.
        """
        correct = self.correct_touched
        if correct is None or not self.expected:
            return None
        return round(len(set(correct) & set(self.expected)) / len(self.expected), 3)

    @property
    def compiled_verdict(self) -> bool:
        """`compiled`, falling back to `gate_ran` where it is not recorded. Never `None`.

        `compiled is None` means the record does not say, and a row that does not say carries
        "ran **and** compiled" in `gate_ran`. So the fallback is `gate_ran`, and it is applied here
        rather than only in `from_dict` because a `Score` assembled directly never passes through
        deserialisation at all.

        A `Score` no gate touched falls back to `gate_ran = False`, so this can never turn a skipped
        gate into a compiled one.
        """
        return self.gate_ran if self.compiled is None else self.compiled

    @property
    def no_regressions(self) -> bool:
        """The gate's pass condition: it ran, it compiled, and nothing that passed before fails now.

        **Three terms.** It is the ran-and-compiled-and-clean property rather than "no
        regressions found": a gate that could not run reports False, so a skipped gate can never be
        summarised as a passing one. Same condition
        the sibling harness's `Validation.no_regressions` uses, and the same as
        `maven.GateResult.no_regressions`.
        """
        return self.gate_ran and self.compiled_verdict and not self.regressions

    def as_dict(self) -> dict[str, Any]:
        return {
            "invariants": self.invariants,
            "invariant_held": self.invariant_held,
            "detail": self.detail,
            "touched": self.touched,
            "expected": self.expected,
            "recall": self.recall,
            "overreach": self.overreach,
            # Derived, like `recall` and `overreach` above, and dropped by `from_dict` like them.
            "overreach_count": self.overreach_count,
            "correct_recall": self.correct_recall,
            "correct_touched": self.correct_touched,
            "unverified_touched": self.unverified_touched,
            "gate_ran": self.gate_ran,
            # Emitted as the raw three-state field, `null` included, rather than as
            # `compiled_verdict`: a trial whose gate never ran has no compile verdict, and writing
            # the resolved fallback here would put a measured-looking `false` (or, worse, a `true`)
            # into `trials.jsonl` for a tree nothing ever built. The resolved value is
            # `no_regressions` below, which is the only place the fallback should be visible.
            "compiled": self.compiled,
            "regressions": self.regressions,
            "gate_summary": self.gate_summary,
            "no_regressions": self.no_regressions,
            # Only on a row whose recall was not measured.
            **({"recall_reason": self.recall_reason} if self.recall_reason else {}),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Score:
        """Rebuild from the journal, dropping the derived keys `as_dict` injects.

        `recall`, `overreach`, `invariant_held`, `compiled_verdict` and `no_regressions` are
        properties, so feeding the serialised form back to the constructor would raise - which is how
        a resume breaks. So are `overreach_count`, `correct_recall`, `correct_touched` and
        `unverified_touched`: they re-derive from `touched`, `expected` and
        `detail["gate"]["by_service"]`, so a stale value in a row is ignored rather than trusted,
        and a row with no `by_service` reads `None` for the first two.

        **`compiled` defaults to `gate_ran`, not to `False`.** In a row without the key
        `gate_ran` holds `ran and compiled`, so `gate_ran: true` there *is* a compile verdict of true
        and reading it as False would flip `no_regressions` - and therefore the
        `gate_passed` ratio - for that trial. The
        inverse under-claims: such a row's `gate_ran: false` cannot say
        whether the gate failed to run or the code failed to compile, and `False` is the reading that
        keeps `no_regressions` False either way.
        """
        return cls(
            invariants=payload.get("invariants"),
            detail=payload.get("detail") or {},
            touched=payload.get("touched") or [],
            expected=payload.get("expected") or [],
            gate_ran=payload.get("gate_ran", False),
            # `payload.get(key, default)` and not `payload.get(key) or default`: a row that
            # records `compiled: false` means it, and coalescing that to the fallback
            # would read a tree that did not compile as compiled.
            compiled=payload.get("compiled", payload.get("gate_ran", False)),
            regressions=payload.get("regressions") or [],
            gate_summary=payload.get("gate_summary", ""),
            recall_reason=str(payload.get("recall_reason") or ""),
        )


# --- overreach: what changed, and the arm's account of why ----------------------


@dataclass(frozen=True)
class DiffStats:
    """What a diff did inside one service: the files it touched, the lines it added and removed.

    From the diff alone - never from an arm's self-report - and per service, so an overreach note
    can say *what* changed in a service the task did not ask for. `files` are the distinct paths
    under the service in first-seen order, spelled as the `+++ b/<path>` headers spell them (prefix
    dropped).
    """

    files: tuple[str, ...] = ()
    added: int = 0
    removed: int = 0


def _header_path(raw: str) -> str | None:
    """The path a `--- `/`+++ ` header names, or None for `/dev/null`.

    The `a/`/`b/` prefix is dropped, as `_added_by_service` drops it; a header without one (a diff
    git did not write) is kept as written; a tab-separated timestamp after the path is dropped.
    """
    path = raw.split("\t", 1)[0].strip()
    if not path or path == "/dev/null":
        return None
    if path.startswith(("a/", "b/")):
        path = path[2:]
    return path


def diff_stats_by_service(diff: str) -> dict[str, DiffStats]:
    """Per top-level service: distinct files in first-seen order, lines added, lines removed.

    A file's service is the first path component of its `+++ b/<path>` header; a deleted file has
    `+++ /dev/null` and is counted under its `--- a/<path>`. Body lines beginning `+` or `-` are the
    counts; the `+++ ` and `--- ` headers themselves are never counted. Lines before the first
    header belong to no service and are ignored, as are `diff --git`, `index`, `@@` and
    `\\ No newline` lines, none of which begins with `+` or `-`.

    Same header convention as `_added_by_service`, which the invariant scorers read, and the same
    known limit: a removed body line whose own text begins `-- ` looks like a `--- ` header and is
    not counted. Counting through `@@` hunk lengths would close that and is not worth it for a
    note.
    """
    files: dict[str, list[str]] = {}
    added: dict[str, int] = {}
    removed: dict[str, int] = {}
    current: str | None = None
    old_side: str | None = None
    for line in diff.splitlines():
        if line.startswith("--- "):
            old_side = _header_path(line[4:])
            continue
        if line.startswith("+++ "):
            path = _header_path(line[4:]) or old_side
            old_side = None
            if path is None:
                current = None
                continue
            current = path.split("/", 1)[0]
            names = files.setdefault(current, [])
            if path not in names:
                names.append(path)
            continue
        if current is None:
            continue
        if line.startswith("+"):
            added[current] = added.get(current, 0) + 1
        elif line.startswith("-"):
            removed[current] = removed.get(current, 0) + 1
    return {
        svc: DiffStats(files=tuple(names), added=added.get(svc, 0), removed=removed.get(svc, 0))
        for svc, names in files.items()
    }


#: `Score.detail` key holding the per-service overreach notes, `{service: overreach_note(...)}`, one
#: for each service in `Score.overreach`. Present only on a trial that overreached - the same rule
#: `GROUND_TRUTH_UNAVAILABLE` follows, so it is never a key that reads "fine" on a clean trial.
OVERREACH_NOTES = "overreach_notes"

#: Sentence two of an overreach note when the trial's artifacts carry no rationale for the service.
NO_RATIONALE_RECORDED = "No rationale is recorded in the trial's artifacts."

#: Sentence two's label. The account is the arm's own; nothing here checks it against the diff.
_RATIONALE_LABEL = "Rationale (the arm's account, unverified): "
#: The longest quoted first sentence, `…` included.
_RATIONALE_MAX_CHARS = 160
#: File names spelled out before "and N more".
_NOTE_MAX_FILES = 3
#: U+2212 MINUS SIGN for the removed count, the glyph `abx_benchmark.py` already renders with.
_MINUS = "\u2212"
#: Where a sentence ends, for both halves of the note: `. `, `! ` or `? ` (or the end of the text).
_SENTENCE_END = re.compile(r"[.!?] ")


def _first_sentence(text: str) -> str:
    """The first sentence of `text` by the note's own rule, whitespace collapsed, terminator dropped.

    A sentence ends at `. `, `! `, `? ` or the end of the text - after collapsing whitespace, so a
    newline after a full stop counts. The terminal mark is dropped because the note supplies its
    own. Cut at `_RATIONALE_MAX_CHARS` with `…`, so a rationale can neither run to a paragraph nor
    smuggle a third sentence into the note.
    """
    flat = " ".join(text.split())
    match = _SENTENCE_END.search(flat)
    sentence = (flat[: match.start()] if match else flat).rstrip(".!? ")
    if len(sentence) > _RATIONALE_MAX_CHARS:
        sentence = sentence[: _RATIONALE_MAX_CHARS - 1].rstrip() + "…"
    return sentence


def _gate_phrase(entry: dict[str, Any] | None) -> str:
    """The gate's verdict for one service, in the note's fixed vocabulary.

    Four phrases for the four states a `by_service` entry can be in, plus one for no entry at all -
    the service is outside the modules the gate built. A `skipped`/`unknown` entry is "not built"
    too, but says why in its parenthesis rather than blaming the module list.
    """
    if entry is None:
        return "not built by the gate (outside the task's modules)"
    if entry.get("built") == _BUILT_NOT_GATED:
        # The Node gate's row for a baseline that is only the failing exit
        # pseudo-test - said in its own words, not as a reactor status.
        return "not gated (its baseline could not run the tests)"
    if entry.get("extra"):
        # A touched module outside the test command, run without a baseline.
        return "tests run without a baseline (outside the task's modules)"
    if not _entry_has_verdict(entry):
        return f"not built by the gate ({entry.get('built') or 'unknown'} in the reactor)"
    if not _entry_compiled(entry):
        return "did not compile"
    regressions = entry.get("regressions") or []
    if not regressions:
        return "compiled, no regressions"
    return f"compiled, {len(regressions)} regression{'' if len(regressions) == 1 else 's'}"


def overreach_note(
    service: str,
    stats: DiffStats | None,
    gate_entry: dict[str, Any] | None,
    rationale: str | None,
) -> str:
    """At most two sentences about a service the task did not ask for: *what* changed, and *why*.

    Sentence one is measured: files and lines from the diff (`diff_stats_by_service`), up to three
    file names then "and N more", and the gate's verdict from the service's `by_service` entry - or
    "not built by the gate (outside the task's modules)" when it has none. Sentence two is the arm's
    own account, labelled as such and unverified: the first sentence of `rationale`, at most 160
    characters, or `NO_RATIONALE_RECORDED` when it is empty. Never a third: the quote is cut at its
    first sentence boundary with its newlines stripped, and a file path contains no `. `.

    `stats` may be None for a service `git status` saw change but the text diff did not (a
    binary-only change); the note then says "0 files changed" rather than inventing a count. Pure:
    the caller (`abx_harness`) finds the rationale and stores the result under `OVERREACH_NOTES`.
    """
    stats = stats or DiffStats()
    count = len(stats.files)
    plural = "" if count == 1 else "s"
    what = f"{count} file{plural} changed (+{stats.added}/{_MINUS}{stats.removed}) in `{service}`"
    if stats.files:
        what += ": " + ", ".join(stats.files[:_NOTE_MAX_FILES])
        if count > _NOTE_MAX_FILES:
            what += f" and {count - _NOTE_MAX_FILES} more"
    what += f"; gate: {_gate_phrase(gate_entry)}."
    first = _first_sentence(rationale or "")
    why = f"{_RATIONALE_LABEL}{first}." if first else NO_RATIONALE_RECORDED
    return f"{what} {why}"


def missing_scorer(invariant: str) -> str | None:
    """Why this invariant cannot be scored, or None when it can.

    Checked before a trial is paid for, not after: an unscoreable trial buys nothing.
    """
    if not invariant or invariant in INVARIANTS:
        return None
    known = ", ".join(sorted(INVARIANTS)) or "none"
    return f"no scorer registered for invariant {invariant!r}; registered: {known}"


#: `Score.detail` key holding why an invariant could not be scored. Present only when it could
#: not be, so it is never a field that reads "fine" on a healthy trial - the same rule
#: `abx_harness._plan_only` and `_unscored_spend` follow for their blocks.
GROUND_TRUTH_UNAVAILABLE = "ground_truth_unavailable"


def invariant_ground_truth_refusal(invariant: str, corpus_root: Path, sha: str) -> str:
    """`""` when this invariant can be scored against `sha`, else why it cannot. Never raises.

    **A free pre-spend check.** A wrong
    `--corpus`, an unfetched pin or a corpus whose layout has moved makes every check in the
    scorer unscoreable - so a generation run against one buys nothing. Refused here
    for the same reason `missing_scorer` is: an unscoreable trial must not be paid for.

    It runs the real scorer against the real tree with an **empty diff**, which is what
    `--dry-run` does per trial, so it exercises the git calls and the population checks
    and nothing else. An empty diff makes every check False on a healthy corpus, which is not a
    failure of this probe - only `GroundTruthUnavailable` is.

    Never raises, because it is a guard: a fault inside a guard must not be worse than the fault
    it guards against. Anything unexpected is reported as a refusal with its own text rather than
    escaping into a caller that is about to spend money.
    """
    if not invariant or invariant not in INVARIANTS:
        return ""
    try:
        INVARIANTS[invariant]("", corpus_root, sha)
    except GroundTruthUnavailable as exc:
        return (
            f"cannot score invariant {invariant!r} against {sha[:12]} in {corpus_root}: {exc} "
            f"Refused before spending, because every trial of this generation would be scored "
            f"against a ground truth that does not exist."
        )
    except Exception as exc:  # noqa: BLE001 - a guard may not raise; see the docstring
        return (
            f"cannot score invariant {invariant!r} against {sha[:12]} in {corpus_root}: "
            f"the scorer raised {type(exc).__name__}: {exc}. Refused before spending."
        )
    return ""


class NoExpectedSet(tuple[str, ...]):
    """The `expect_touched` of an ad hoc task: empty, and distinct from a
    registered task's empty tuple - `score_diff` reads it as "no expected set: recall, overreach
    and exit criteria are not scored" and says so on the row."""

    __slots__ = ()


def score_diff(
    diff: str,
    touched: list[str],
    expected: tuple[str, ...],
    invariant: str,
    corpus_root: Path,
    sha: str,
) -> Score:
    """Apply the task's invariant to the diff, and record recall beside it.

    **A ground truth that cannot be established leaves the invariant unscored, not failed.**
    `GroundTruthUnavailable` is caught here and nowhere else, and here for two reasons. It is the
    only place that knows the difference between "no verdict" and "the arm did not satisfy the
    invariant", and it is called from `run_trial` *after* the trial has been paid for - and not
    inside any `except`, so an exception escaping this frame propagates through `run_trial`'s
    `finally` (which deletes the worktree, taking the diff with it) into a `main` that has no
    handler, losing the paid trial and every trial after it. `_apply_gate`'s
    broad `except` prevents the same for the Maven gate.

    So the trial is still journalled, still scored on recall, overreach and the gate, and its
    invariant reads `None` with the reason in `detail[GROUND_TRUTH_UNAVAILABLE]`. `summarise`
    excludes a `None` from the `invariant_held` ratio rather than counting it as a
    failure, and reports `None` when no row could be scored at all.
    """
    score = Score(touched=touched, expected=list(expected))
    if isinstance(expected, NoExpectedSet):
        score.recall_reason = RECALL_REASON_ADHOC
    if invariant:
        blocker = missing_scorer(invariant)
        if blocker:
            raise ValueError(blocker)
        try:
            score.invariants, score.detail = INVARIANTS[invariant](diff, corpus_root, sha)
        except GroundTruthUnavailable as exc:
            # `None`, never `{}` - see `Score.invariants`, where an empty dict would score as
            # every check having held.
            score.invariants = None
            score.detail[GROUND_TRUTH_UNAVAILABLE] = str(exc)
    return score
