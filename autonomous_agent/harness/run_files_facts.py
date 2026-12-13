"""Facts read from the files of the run directory, added to the dump.

One entry point, `add(x, x_dir, events, price)`, which `flow_facts` calls once on the arm-X
block it has built. It adds:

- `x.stories[].cost_usd`, `.cost_source`, `.tokens`, `.sessions` - a story's own counters,
  summed over the `usage.json` of every child session launched for it
  (`agents/child-<story>-<attempt>/`, the story id from the launch's `input/agent.json`), priced
  at the run's one model; on a run whose roles ran in process the profile's figure of the story
  with its source (`calls` or `estimate`) and no tokens; and `x.story_costs` - `stories_usd` beside `role_usd` (the journal's row of the children's role),
  their `difference_usd` and `adds_up` (within a cent a story).
- `x.files` - `names_index` (`present`, `bytes`, and the host's `names_index` event when the
  trace holds one), `scope_rounds` and `stage_keep` (the file names),
  `consumers_lookup` (`present`, `parts`, `terms`) - found in the run directory or under
  an agent's directory (a role that ran in a container).
- `x.failures` - the non-null `failure_record` of every agent's `output.json`:
  `count`, `outputs` read, `records` (`agent`, `class`, `error_name`, `status_code`; at most
  `MAX_FAILURES`, `cut` beyond).
- `x.trace.test_preflight.selection_durations` - the ledger's record as
  `{selection: {s, clean}}` with the file it was read from: the run's `ledger.json`, else the
  newest launch input that holds it.
- `x.scope.reach_reask.lookup_detail` - per part the lookup record names, the identifiers
  whose answers hold a component of it and those components (at most `MAX_PART_ENTRIES` each,
  the rest counted), and `in_event`: whether the second look's event still holds the part's
  row. A full look that lost issue rows to the event budget is whole here.
- `x.role_tools_chars` (`{agent label: chars}`, read off the `x.role_settings[]` rows, which
  stay as written) and `role_tools_chars` beside `x.profile.design`'s
  `tool_definition_chars`: an agent's tools without the output tool of its first call
  (`autonomous_agent/role_settings.py`), the size that is comparable across agents.

Every key reads `{"not_applicable": <reason>}` on a run that holds no such record. Total: a
block of another shape is left as it is, and nothing here raises.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

Json = dict[str, Any]

AGENTS_DIR = "agents"
NAMES_INDEX_PATH = "input/workspace_names.json.gz"
SCOPE_ROUNDS_DIR = "scope_rounds"
STAGE_KEEP_DIR = "stage_keep"
LOOKUP_FILE = "consumers_lookup.json"
LEDGER_FILE = "ledger.json"
DURATIONS_KEY = "selection_durations"
#: The journal's row of the Developer children, and a cent a story of rounding.
CHILDREN_ROLE = "developer"
TOLERANCE_USD = 0.01
#: The most failure records, and the most identifiers or components of one part, the dump lists.
MAX_FAILURES = 50
MAX_PARTS = 64
MAX_PART_ENTRIES = 24
#: The keys of the host's `names_index` event the dump copies.
NAMES_EVENT_KEYS = ("phase", "bytes", "surfaces", "words", "build_s", "state", "reused", "reason")

NO_AGENTS = "roles ran in-process: the run directory holds no agents/ directory"
NO_STORY_SESSION = "no child session of this story left a usage.json"
NO_PRICE = "the run names no single model with a price card"
NO_ROLE_ROW = "the journal holds no priced row of the children's role"
NO_NAMES_INDEX = (
    "no names index in a design role's input and no names_index event: recorded before "
    "AA-909, or the role read the workspace itself"
)
NO_SCOPE_ROUNDS = "no scope_rounds/ file: recorded before AA-914, or no round and no follow-up ran"
NO_STAGE_KEEP = "no stage_keep/ file: recorded before AA-915"
NO_LOOKUP = "no consumers_lookup.json: recorded before AA-888, or the role's lookup did not run"
NO_FAILURE_RECORD = "recorded before AA-916: no output.json holds a failure_record key"
NO_DURATIONS = "no ledger record of selection durations: recorded before AA-905, or none measured"
NO_ROLE_TOOLS = (
    "recorded before AA-931: the role/settings event sized the tools with an output tool"
)

_COUNTERS: dict[str, str] = {
    "input_tokens": "inputTokens",
    "output_tokens": "outputTokens",
    "cache_read_tokens": "cacheReadInputTokens",
    "cache_creation_tokens": "cacheWriteInputTokens",
}
_CHILD_DIR = re.compile(r"^child-(?P<story>.+)-\d+$")


def _na(reason: str) -> Json:
    return {"not_applicable": reason}


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - a file this cannot read is no record
        return None


def _agent_dirs(x_dir: Path) -> list[Path]:
    try:
        root = x_dir / AGENTS_DIR
        return sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    except OSError:
        return []


def _homes(x_dir: Path) -> list[Path]:
    """Where a role's files lie: the run directory (a role in this process) and each agent's."""
    return [x_dir, *_agent_dirs(x_dir)]


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _newest(paths: Sequence[Path]) -> Path | None:
    found = [p for p in paths if p.is_file()]
    return max(found, key=lambda p: (_mtime(p), p.as_posix())) if found else None


def _relative(path: Path, x_dir: Path) -> str:
    try:
        return path.relative_to(x_dir).as_posix()
    except ValueError:
        return str(path)


# -- stories ---------------------------------------------------------------------------------


def story_usage(x_dir: Path) -> dict[str, Json]:
    """`{story: {the four counters, sessions}}` over the child sessions that left a
    `usage.json`: the story is the launch's own (`input/agent.json`), else the directory's."""
    out: dict[str, Json] = {}
    for agent in _agent_dirs(x_dir):
        named = _CHILD_DIR.match(agent.name)
        if named is None:
            continue
        spec = _read(agent / "input" / "agent.json")
        story = str((spec.get("story") if isinstance(spec, dict) else None) or named["story"])
        usage = _read(agent / "usage.json")
        by_role = usage.get("usage_by_role") if isinstance(usage, dict) else None
        if not isinstance(by_role, dict) or not by_role:
            continue
        row = out.setdefault(story, {**dict.fromkeys(_COUNTERS, 0), "sessions": 0})
        row["sessions"] += 1
        for counters in by_role.values():
            if not isinstance(counters, dict):
                continue
            for key, spelled in _COUNTERS.items():
                value = counters.get(spelled)
                if isinstance(value, int) and not isinstance(value, bool):
                    row[key] += value
    return out


def _profile_stories(x: Mapping[str, Any]) -> Mapping[str, Any]:
    found: Any = x
    for key in ("profile", "roles", "developer_children", "stories"):
        found = found.get(key) if isinstance(found, dict) else None
    return found if isinstance(found, dict) else {}


def _story_costs(
    x: dict[str, Any], x_dir: Path, price: Callable[[Mapping[str, Any]], float | None] | None
) -> None:
    stories = x.get("stories")
    rows = [s for s in stories if isinstance(s, dict)] if isinstance(stories, list) else []
    if not (x_dir / AGENTS_DIR).is_dir():
        # In process no session record prices a story: the profile's figure, with its source
        # (`calls`: the story's calls priced as billed; `estimate`: a share of the group).
        profiled = _profile_stories(x)
        for story in rows:
            found = profiled.get(str(story.get("id")))
            figure: Json = found if isinstance(found, dict) else {}
            cost = figure.get("cost_usd")
            story["tokens"] = _na(NO_AGENTS)
            if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                story["cost_usd"], story["cost_source"] = cost, figure.get("cost_source")
            else:
                story["cost_usd"] = _na(NO_AGENTS)
        x["story_costs"] = _na(NO_AGENTS)
        return
    used = story_usage(x_dir)
    total, priced = 0.0, 0
    for story in rows:
        usage = used.get(str(story.get("id")))
        if usage is None:
            story["cost_usd"] = story["tokens"] = _na(NO_STORY_SESSION)
            continue
        story["tokens"] = {key: usage[key] for key in _COUNTERS}
        story["sessions"] = usage["sessions"]
        cost = price(story["tokens"]) if price is not None else None
        if cost is None:
            story["cost_usd"] = _na(NO_PRICE)
            continue
        story["cost_usd"], story["cost_source"] = round(cost, 4), "usage.json"
        total += cost
        priced += 1
    if not used:
        x["story_costs"] = _na(NO_STORY_SESSION)
        return
    if not priced:
        x["story_costs"] = _na(NO_PRICE)
        return
    role_usage = x.get("role_usage")
    row = role_usage.get(CHILDREN_ROLE) if isinstance(role_usage, dict) else None
    role_usd = row.get("cost_usd") if isinstance(row, dict) else None
    if isinstance(role_usd, bool) or not isinstance(role_usd, (int, float)):
        x["story_costs"] = {"stories_usd": round(total, 4), "role_usd": _na(NO_ROLE_ROW)}
        return
    difference = round(total - float(role_usd), 4)
    x["story_costs"] = {
        "stories_usd": round(total, 4),
        "role_usd": round(float(role_usd), 4),
        "difference_usd": difference,
        "adds_up": abs(difference) <= TOLERANCE_USD * max(1, priced),
        "source": f"{AGENTS_DIR}/*/usage.json",
    }


# -- files -----------------------------------------------------------------------------------


def lookup_record(x_dir: Path) -> Json | None:
    """The newest readable lookup record of the run, or `None`."""
    paths = sorted(
        (p for p in (home / LOOKUP_FILE for home in _homes(x_dir)) if p.is_file()),
        key=lambda p: (_mtime(p), p.as_posix()),
        reverse=True,
    )
    for path in paths:
        data = _read(path)
        if isinstance(data, dict) and isinstance(data.get("answers"), dict):
            return data
    return None


def _names(x_dir: Path, subdir: str, pattern: str, reason: str) -> Any:
    names: set[str] = set()
    for home in _homes(x_dir):
        root = home / subdir
        try:
            if root.is_dir():
                names.update(p.relative_to(root).as_posix() for p in root.glob(pattern))
        except OSError:
            continue
    return sorted(names) if names else _na(reason)


def files(x_dir: Path, events: Sequence[Mapping[str, Any]] | None) -> Json:
    """`x.files` (module docstring)."""
    index = _newest([agent / NAMES_INDEX_PATH for agent in _agent_dirs(x_dir)])
    event = next(
        (
            e
            for e in reversed(events or ())
            if isinstance(e, Mapping) and e.get("node") == "names_index"
        ),
        None,
    )
    names_index: Json = {"present": index is not None}
    if index is not None:
        try:
            names_index["bytes"] = index.stat().st_size
        except OSError:
            names_index["bytes"] = None
    if event is not None:
        names_index["event"] = {key: event[key] for key in NAMES_EVENT_KEYS if key in event}
    elif index is None:
        names_index.update(_na(NO_NAMES_INDEX))
    record = lookup_record(x_dir)
    lookup: Json = {"present": record is not None}
    if record is None:
        lookup.update(_na(NO_LOOKUP))
    else:
        parts = record.get("parts")
        lookup["parts"] = len(parts) if isinstance(parts, list) else 0
        lookup["terms"] = len(record["answers"])
    return {
        "names_index": names_index,
        "scope_rounds": _names(x_dir, SCOPE_ROUNDS_DIR, "*.json", NO_SCOPE_ROUNDS),
        "stage_keep": _names(x_dir, STAGE_KEEP_DIR, "*/*.json", NO_STAGE_KEEP),
        "consumers_lookup": lookup,
    }


# -- failures --------------------------------------------------------------------------------


def failures(x_dir: Path) -> Json:
    """`x.failures` (module docstring)."""
    agents = _agent_dirs(x_dir)
    if not agents:
        return _na(NO_AGENTS)
    outputs = keyed = 0
    records: list[Json] = []
    for agent in agents:
        output = _read(agent / "output.json")
        if not isinstance(output, dict):
            continue
        outputs += 1
        if "failure_record" not in output:
            continue
        keyed += 1
        record = output["failure_record"]
        if isinstance(record, dict):
            records.append(
                {
                    "agent": agent.name,
                    **{key: record.get(key) for key in ("class", "error_name", "status_code")},
                }
            )
    if not keyed:
        return _na(NO_FAILURE_RECORD)
    out: Json = {"count": len(records), "outputs": outputs, "records": records[:MAX_FAILURES]}
    if len(records) > MAX_FAILURES:
        out["cut"] = len(records) - MAX_FAILURES
    return out


# -- the ledger's selection durations ----------------------------------------------------------


def selection_durations(x_dir: Path) -> Json:
    """`x.trace.test_preflight.selection_durations` (module docstring)."""
    candidates = [x_dir / LEDGER_FILE] + sorted(
        (agent / "input" / LEDGER_FILE for agent in _agent_dirs(x_dir)),
        key=lambda p: (_mtime(p), p.as_posix()),
        reverse=True,
    )
    for path in candidates:
        if not path.is_file():
            continue
        ledger = _read(path)
        record = ledger.get(DURATIONS_KEY) if isinstance(ledger, dict) else None
        if not isinstance(record, dict) or not record:
            continue
        selections: Json = {}
        for selection, value in sorted(record.items()):
            if isinstance(value, dict):
                selections[str(selection)] = {
                    "s": value.get("s"),
                    "clean": value.get("clean") is not False,
                }
            else:
                selections[str(selection)] = {"s": value, "clean": True}
        return {"selections": selections, "source": _relative(path, x_dir)}
    return _na(NO_DURATIONS)


# -- the lookup's detail per part ----------------------------------------------------------------


def _part_of(component: str) -> str:
    return component.split("@", 1)[0].split("::", 1)[0]


def _bounded(row: Json, key: str, values: Sequence[str]) -> None:
    row[key] = list(values[:MAX_PART_ENTRIES])
    if len(values) > MAX_PART_ENTRIES:
        row[f"{key}_cut"] = len(values) - MAX_PART_ENTRIES


def lookup_detail(x_dir: Path, in_event: Sequence[Any]) -> Json:
    """`x.scope.reach_reask.lookup_detail` (module docstring); `in_event` is the parts the
    second look's event still names."""
    record = lookup_record(x_dir)
    if record is None:
        return _na(NO_LOOKUP)
    named = record.get("parts")
    parts = sorted({str(p) for p in named}) if isinstance(named, list) else []
    by_part: dict[str, tuple[set[str], set[str]]] = {part: (set(), set()) for part in parts}
    for term, components in record["answers"].items():
        for component in components if isinstance(components, list) else []:
            held = by_part.get(_part_of(str(component)))
            if held is not None:
                held[0].add(str(term))
                held[1].add(str(component))
    event_parts = {str(p) for p in in_event}
    rows: list[Json] = []
    for part in parts[:MAX_PARTS]:
        row: Json = {"part": part, "in_event": part in event_parts}
        _bounded(row, "identifiers", sorted(by_part[part][0]))
        _bounded(row, "components", sorted(by_part[part][1]))
        rows.append(row)
    return {"parts": rows, "cut": max(0, len(parts) - MAX_PARTS)}


# -- comparable tool sizes -----------------------------------------------------------------------


def _role_tools(x: dict[str, Any]) -> None:
    """`x.role_tools_chars` - `{agent label: chars}` over the `role`/`settings` rows that hold
    the figure (the rows themselves stay as written) - and the design role's beside
    `x.profile.design.tool_definition_chars`."""
    settings = x.get("role_settings")
    rows = [r for r in settings if isinstance(r, dict)] if isinstance(settings, list) else []
    sized = {
        str(row.get("role")): row["role_tools_chars"]
        for row in rows
        if isinstance(row.get("role_tools_chars"), int)
    }
    x["role_tools_chars"] = sized or _na(NO_ROLE_TOOLS)
    profile = x.get("profile")
    design = profile.get("design") if isinstance(profile, dict) else None
    if not isinstance(design, dict) or "tool_definition_chars" not in design:
        return
    whole = design["tool_definition_chars"]
    design["role_tools_chars"] = next(
        (
            row["role_tools_chars"]
            for row in rows
            if row.get("tool_definition_chars") == whole
            and isinstance(row.get("role_tools_chars"), int)
        ),
        _na(NO_ROLE_TOOLS),
    )


# -- the one call ----------------------------------------------------------------------------


def add(
    x: dict[str, Any],
    x_dir: Path,
    events: Sequence[Mapping[str, Any]] | None,
    price: Callable[[Mapping[str, Any]], float | None] | None,
) -> None:
    """Add the module's keys to the arm-X block `x` (module docstring). Each part alone: one
    that fails on a shape it does not know leaves the others. Never raises."""
    x_dir = Path(x_dir)

    def scope_detail() -> None:
        scope = x.get("scope")
        reach = scope.get("reach_reask") if isinstance(scope, dict) else None
        if isinstance(reach, dict):
            parts = reach.get("parts")
            reach["lookup_detail"] = lookup_detail(x_dir, parts if isinstance(parts, list) else [])

    def durations() -> None:
        trace = x.get("trace")
        preflight = trace.get("test_preflight") if isinstance(trace, dict) else None
        if isinstance(preflight, dict):
            preflight[DURATIONS_KEY] = selection_durations(x_dir)

    steps: tuple[Callable[[], None], ...] = (
        lambda: _story_costs(x, x_dir, price),
        lambda: x.__setitem__("files", files(x_dir, events)),
        lambda: x.__setitem__("failures", failures(x_dir)),
        durations,
        scope_detail,
        lambda: _role_tools(x),
    )
    for step in steps:
        try:
            step()
        except Exception:  # noqa: BLE001, S112 - a reader: a shape it does not know adds nothing
            continue
