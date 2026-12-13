"""What one session of a run measured for a build or test selection, for the run's other sessions.

The repeat-call bound (`roles/sandbox.BuildLockedSandbox.repeat_call_bound`) reads the durations of
the session's own earlier runs, so a first run of a selection in a session has none - although the
test preflight ran the same suite minutes before. The preflight's durations per selection
(`build_commands.build_selection`) are put on the run ledger under `RUN_DURATIONS_KEY`; the key is
one of `agent_protocol.LEDGER_STASH_KEYS`, so a container's and a hosted session's own ledger
holds it too (`ledger.json` of the launch input - a hosted session clones the tree to its own
disk, so nothing in the workspace would reach it), and the sandbox reads it at each call.

**Only the preflight's runs are carried, and only those that completed**: a run that completed
cleanly (exit 0, no failed status printed, no timeout), and a preflight **suite** run that
completed with known failures - on a tree whose baseline has failing tests the suite run exits
non-zero. A run that something ended is not carried: it may have stopped early. Whether a carried
run was clean stays on the record: `selection_clean` on the event, the value's shape on the ledger
(`stash_value`). Durations between story children are not carried.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from autonomous_agent.build_commands import build_selection, is_build_command

#: The ledger key: `{selection: seconds}`, the longest clean run of each selection - and
#: `{selection: {"s": seconds, "clean": false}}` for a suite run that completed with
#: failures (`stash_value`); `stashed_durations` reads both.
RUN_DURATIONS_KEY = "selection_durations"
#: The most selections the record holds; of more, the longest runs are kept.
MAX_RUN_DURATIONS = 32
#: The value of a run that was not clean: `{STASH_SECONDS: seconds, STASH_CLEAN: False}`;
#: a clean run's value is the number alone. A reader that knows only the number leaves the
#: other shape out, so there such a selection is unbounded.
STASH_SECONDS = "s"
STASH_CLEAN = "clean"
#: The exit statuses of a run something ended: `timeout`'s own, and a shell's for SIGKILL and SIGTERM.
KILLED_STATUSES = frozenset({124, 137, 143})
_SHELL_TOOL = "sandbox_shell"
#: `nodes/test_preflight.TEST_PREFLIGHT_LABEL` and `WORKING_DIR`, spelled here so this leaf imports
#: no node.
_PREFLIGHT_ROLE = "developer[test_preflight]"
_WORKING_DIR = "/workspace"


def selection_durations(
    events: Iterable[Mapping[str, Any]],
    *,
    role: str = _PREFLIGHT_ROLE,
    working_dir: str = _WORKING_DIR,
    since: float | None = None,
    scripts: Callable[[str], Mapping[str, str] | None] | None = None,
) -> dict[str, float]:
    """The longest clean run of each build or test selection among `role`'s shell calls, in
    seconds, from what the harness timed (`tool`/`result`'s `elapsed_s`): a call counts when its
    line has a selection and its result is `ok` with exit status 0, no failed status printed
    (`masked_exit`) and no timeout. `since` leaves out events stamped before it; `scripts` is
    `build_selection`'s, so the selection reads as a session's shell reads it. At most
    `MAX_RUN_DURATIONS` selections. Never raises. `measured_selections` without its
    `with_failures`."""
    return measured_selections(
        events, role=role, working_dir=working_dir, since=since, scripts=scripts
    )[0]


def measured_selections(
    events: Iterable[Mapping[str, Any]],
    *,
    role: str = _PREFLIGHT_ROLE,
    working_dir: str = _WORKING_DIR,
    since: float | None = None,
    scripts: Callable[[str], Mapping[str, str] | None] | None = None,
    with_failures: Callable[[str], bool] | None = None,
) -> tuple[dict[str, float], dict[str, bool]]:
    """`selection_durations`, and per selection whether that longest run was clean.
    With `with_failures` a run that was not clean counts too when it **completed by
    itself** - its result carries an exit status (a timeout, a clamp and a bound raise and carry
    none) and neither that status nor one the line printed is a kill's (`KILLED_STATUSES`) - and
    the caller says so for its command line (the test preflight: a whole-suite run whose results
    it read, `nodes/test_preflight.counts_with_failures`). Never raises."""
    try:
        commands: dict[Any, str] = {}
        measured: dict[str, tuple[float, bool]] = {}
        for event in events:
            if event.get("role") != role or event.get("node") != "tool":
                continue
            if event.get("tool") != _SHELL_TOOL:
                continue
            at = event.get("at")
            if since is not None and isinstance(at, int | float) and at < since:
                continue
            seq = event.get("seq")
            if event.get("phase") == "attempt":
                command = (event.get("args") or {}).get("command")
                if isinstance(command, str):
                    commands[seq] = command
                continue
            if event.get("phase") != "result" or seq not in commands:
                continue
            command = commands.pop(seq)
            seconds = event.get("elapsed_s")
            if isinstance(seconds, bool) or not isinstance(seconds, int | float):
                continue
            clean = _clean(event)
            if not clean and not (
                with_failures is not None and _completed(event) and with_failures(command)
            ):
                continue
            selection = _selection(command, working_dir, scripts)
            if selection is None:
                continue
            run = (round(float(seconds), 3), clean)
            if selection not in measured or run[0] > measured[selection][0]:
                measured[selection] = run
        longest = sorted(measured.items(), key=lambda item: -item[1][0])[:MAX_RUN_DURATIONS]
        return (
            {selection: run[0] for selection, run in longest},
            {selection: run[1] for selection, run in longest},
        )
    except Exception:  # noqa: BLE001 - a record beside the baseline never costs the baseline
        return {}, {}


#: What joins the builds of one selection (`build_commands.build_selection`).
_SELECTION_JOIN = " ; "


def normalise_selection(selection: str, work_dir: str | None) -> str:
    """`selection` with a session's own absolute work directory read as the workspace:
    `<work_dir>: …` is `.: …` and `<work_dir>/<sub>: …` is `<sub>: …`, per
    build of the selection. A hosted session clones the tree to a directory of its own and its
    lines name it (`cd /…/<session> && mvn …`), so a reader that takes selections off two
    sessions' traces with one working directory gets two texts for one build.
    For the replay and reader side: a session's own shell resolves its
    directory itself. Another directory and a relative selection are returned as they are."""
    root = (work_dir or "").rstrip("/")
    if not root:
        return selection
    parts = []
    for part in selection.split(_SELECTION_JOIN):
        if part.startswith(f"{root}:"):
            part = f".{part[len(root) :]}"
        elif part.startswith(f"{root}/"):
            part = part[len(root) + 1 :]
        parts.append(part)
    return _SELECTION_JOIN.join(parts)


def session_work_dir(events: Iterable[Mapping[str, Any]]) -> str:
    """The absolute work directory a hosted session says it runs in (`container` /
    `workspace_linked` → `workspace`), `""` for a session that wrote none - a local one, whose
    lines name the workspace itself. Never raises."""
    try:
        for event in events:
            if event.get("node") == "container" and event.get("phase") == "workspace_linked":
                return str(event.get("workspace") or "")
    except Exception:  # noqa: BLE001 - a reading aid
        return ""
    return ""


def _clean(event: Mapping[str, Any]) -> bool:
    if not event.get("ok") or event.get("exit_code") not in (0, None):
        return False
    return not (event.get("masked_exit") or "timed out" in str(event.get("error") or ""))


def _completed(event: Mapping[str, Any]) -> bool:
    """Whether a shell result is of a command that returned by itself: an integer exit
    status, and no kill's status among it and the ones its line printed. The text is not read
    for a timeout here - a failing suite's own output may hold the words."""
    status = event.get("exit_code")
    if isinstance(status, bool) or not isinstance(status, int):
        return False
    printed = event.get("printed_exits")
    statuses = [status, event.get("masked_exit"), *(printed if isinstance(printed, list) else [])]
    return not any(s in KILLED_STATUSES for s in statuses)


def _selection(
    command: str,
    working_dir: str,
    scripts: Callable[[str], Mapping[str, str] | None] | None = None,
) -> str | None:
    try:
        if not is_build_command(command):
            return None
        return build_selection(command, working_dir, scripts=scripts)
    except Exception:  # noqa: BLE001 - an unreadable line has no selection
        return None


def stash_value(seconds: Mapping[str, float], clean: Mapping[str, bool]) -> dict[str, Any]:
    """The ledger value of `measured_selections`' two maps: the number for a clean run,
    `{STASH_SECONDS, STASH_CLEAN}` for one that completed with failures."""
    return {
        selection: (
            value if clean.get(selection, True) else {STASH_SECONDS: value, STASH_CLEAN: False}
        )
        for selection, value in seconds.items()
    }


def _entries(ledger: Any) -> dict[str, tuple[float, bool]]:
    """The run's record as a ledger holds it, in either shape of a value."""
    raw = ledger.get(RUN_DURATIONS_KEY) if isinstance(ledger, Mapping) else None
    if not isinstance(raw, Mapping):
        return {}
    entries: dict[str, tuple[float, bool]] = {}
    for selection, value in raw.items():
        clean = True
        if isinstance(value, Mapping):
            clean = value.get(STASH_CLEAN, True) is not False
            value = value.get(STASH_SECONDS)
        if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
            entries[str(selection)] = (float(value), clean)
    return entries


def stashed_durations(ledger: Any) -> dict[str, float]:
    """The run's record as a ledger holds it, `{}` when it holds none; a value is the seconds or
    the map of a run with failures (`stash_value`). Never raises."""
    try:
        return {selection: entry[0] for selection, entry in _entries(ledger).items()}
    except Exception:  # noqa: BLE001 - a lost record bounds nothing
        return {}


def stashed_clean(ledger: Any) -> dict[str, bool]:
    """Per selection of `stashed_durations`, whether its run was clean. Never raises."""
    try:
        return {selection: entry[1] for selection, entry in _entries(ledger).items()}
    except Exception:  # noqa: BLE001 - a lost record bounds nothing
        return {}
