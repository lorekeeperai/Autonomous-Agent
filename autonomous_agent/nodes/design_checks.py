"""Checks on a finished design whose findings are left standing.

Three questions the design's own fields answer, asked by `design_gate` on every accepted design:
who may call an entry point the design opens, whether an entry point open to the end user changes
state, and whether a story that writes in two places tests a failure between the writes. A fourth
is whether a story waits inside a request for longer than the configured number of seconds. A fifth
is answered against the requirements: whether a system that must produce an outcome and cannot
today is written by any story. Each answer is a finding - recorded, listed in the design backlog
and under the standing findings - and never a refusal.

The module also counts the identifiers the stories assumed (`UserStory.assumed`) against the
deviations the Developer recorded, for the task gate and the status page.

Everything here is total over its inputs: a design of another shape yields no finding, a record
of another shape yields no line, nothing raises.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from autonomous_agent.contracts import Design, UserStory, is_emits_route
from autonomous_agent.grounding.consumers import INTRODUCED_LEAF_MIN_CHARS, leaf_of, search_term
from autonomous_agent.nodes.render import repository_of
from autonomous_agent.nodes.scope import Finding

#: The trace phase of the design gate's one event about these checks.
PHASE = "design_checks"
ENTRY_POINT_WITHOUT_CALLER = "entry_point_without_caller"
ENTRY_POINT_OPEN_TO_END_USER = "entry_point_open_to_end_user"
MULTI_WRITE_WITHOUT_FAILURE_CASE = "multi_write_without_failure_case"
KINDS = (
    ENTRY_POINT_WITHOUT_CALLER,
    ENTRY_POINT_OPEN_TO_END_USER,
    MULTI_WRITE_WITHOUT_FAILURE_CASE,
)
#: The kind of a producer that cannot produce its outcome today and that no story writes. Counted
#: on the gate's event only when found, so a run without producers records the three kinds above.
OUTCOME_WITHOUT_PRODUCER = "outcome_without_producer"
#: The kind of a story that waits inside a request for longer than `held_request_seconds`. Counted
#: on the gate's event only when found.
HELD_REQUEST = "held_request"
#: The kind of a story's summary of its entry points open to the end user whose guard the
#: description states. Counted on the gate's event only when found.
ENTRY_POINT_GUARD_STATED = "entry_point_guard_stated"

#: The `caller` value that opens an entry point to anyone, compared case-insensitively.
END_USER = "end user"
#: How a description line that states the callers of the story's entry points opens, compared
#: case-insensitively: `Callers: `POST /orders` - end user; `OrderService.settle` - billing`.
CALLERS_LINE = "Callers:"
#: How a description line that states what stops a caller acting on another's record opens,
#: compared case-insensitively: `Guards: `GET /orders/{id}` - the caller must own the order`.
GUARDS_LINE = "Guards:"
#: The wordings of a `GUARDS_LINE` part that states no check, as alternatives of one pattern
#: matched as whole words, any case (`stated_guard`).
NO_GUARD_WORDINGS = (
    r"undefined|unsettled|unspecified|unknown|none|absent|tbd|open question"
    r"|not (?:yet )?(?:defined|settled|specified|decided|known)"
    r"|to be (?:decided|defined|determined|settled)"
    r"|no (?:\w+ )?check"
)
_NO_GUARD = re.compile(rf"\b(?:{NO_GUARD_WORDINGS})\b", re.IGNORECASE)
#: The openings of the description lines the checks read, each in the form of `CALLERS_LINE`.
STATED_LINES = (CALLERS_LINE, GUARDS_LINE)
#: The words that name a state change worth guarding. Matched as whole words, any case.
STATE_CHANGE_WORDS = (
    "money",
    "status",
    "payment",
    "payments",
    "ownership",
    "approval",
    "approvals",
)
#: The words by which a test-plan item names a failure between two writes. Matched as whole
#: words, any case; a phrase matches across any whitespace.
FAILURE_WORDS = (
    "fail",
    "fails",
    "failed",
    "failing",
    "failure",
    "throw",
    "throws",
    "thrown",
    "error",
    "errors",
    "unavailable",
    "timeout",
    "timeouts",
    "times out",
    "timed out",
    "rollback",
    "rolls back",
    "rolled back",
    "undo",
    "undone",
)

#: The words by which a sentence says something waits. Matched as whole words, any case.
HELD_REQUEST_WAIT_WORDS = (
    "wait",
    "waits",
    "waiting",
    "awaited",
    "held",
    "blocks",
    "blocking",
    "synchronous",
    "timeout",
    "within",
)
#: The words by which a sentence names a request. Matched as whole words, any case.
HELD_REQUEST_REQUEST_WORDS = (
    "request",
    "call",
    "response",
    "route",
    "endpoint",
    "handler",
)
#: The wordings by which a sentence says its wait is not inside the request. Matched as whole
#: words, any case; a phrase matches across any whitespace.
HELD_REQUEST_OFF_WORDS = (
    "off the request thread",
    "asynchronous",
    "asynchronously",
    "polled",
    "polls",
    "poll",
    "polling",
)
#: The seconds one unit of a duration is worth, by the unit as it is written, lower-cased.
HELD_REQUEST_UNITS = {
    "ms": 0.001,
    "millisecond": 0.001,
    "milliseconds": 0.001,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
}
#: A duration: a number, whole or decimal, and one of `HELD_REQUEST_UNITS` as a whole word.
HELD_REQUEST_DURATION = (
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*("
    + "|".join(sorted(HELD_REQUEST_UNITS, key=len, reverse=True))
    + r")(?!\w)"
)
_DURATION = re.compile(HELD_REQUEST_DURATION, re.IGNORECASE)
#: The numbers a duration may be written with in words, lower-cased; tens and units join with a
#: hyphen or a space ("forty-five").
HELD_REQUEST_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_NUMBER_WORD = "|".join(sorted(HELD_REQUEST_NUMBER_WORDS, key=len, reverse=True))
#: A duration in words: one or two number words and a unit of `HELD_REQUEST_UNITS` spelled out.
_WORD_DURATION = re.compile(
    rf"(?<![\w-])({_NUMBER_WORD})(?:[-\s]({_NUMBER_WORD}))?\s+("
    + "|".join(sorted((u for u in HELD_REQUEST_UNITS if len(u) > 4), key=len, reverse=True))
    + r")(?!\w)",
    re.IGNORECASE,
)
#: The words by which a text names the limit of a wait. Matched as whole words, any case.
HELD_REQUEST_LIMIT_WORDS = ("limit", "timeout", "deadline")
#: A sentence refers to a limit stated elsewhere: "the limit", "the timeout", "the deadline".
_LIMIT_REFERENCE = re.compile(
    r"(?<!\w)the\s+(?:" + "|".join(HELD_REQUEST_LIMIT_WORDS) + r")(?!\w)", re.IGNORECASE
)
_LIMIT_WORD = re.compile(
    r"(?<!\w)(?:" + "|".join(HELD_REQUEST_LIMIT_WORDS) + r")(?!\w)", re.IGNORECASE
)
#: The unit a setting's key ends with, lower-cased, and the seconds one of it is worth.
HELD_REQUEST_KEY_UNITS = {
    "ms": 0.001,
    "millis": 0.001,
    "milliseconds": 0.001,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "seconds": 1.0,
    "min": 60.0,
    "mins": 60.0,
    "minutes": 60.0,
}
#: A setting: a key of letters, digits, `.`, `-` and `_`, then `=` or `:`, then a number.
_SETTING = re.compile(r"(?<![\w.-])([A-Za-z][\w.-]*)\s*[=:]\s*(\d+(?:\.\d+)?)(?![\w.])")
#: The words of a setting's key: split at `.`, `-`, `_` and before an inner capital.
_KEY_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")
#: Where one sentence of a story's text ends: a line break, or `.`, `!`, `?` before whitespace.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")

#: The ledger key of the task gate's count: `{"assumed": n, "corrected": m}`.
ASSUMED_DEVIATIONS_KEY = "assumed_deviations"


def _whole_words(words: Iterable[str]) -> re.Pattern[str]:
    alternatives = "|".join(r"\s+".join(map(re.escape, word.split())) for word in words)
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)


_STATE_CHANGE = _whole_words(STATE_CHANGE_WORDS)
_FAILURE = _whole_words(FAILURE_WORDS)
_HELD_WAIT = _whole_words(HELD_REQUEST_WAIT_WORDS)
_HELD_REQUEST = _whole_words(HELD_REQUEST_REQUEST_WORDS)
_HELD_OFF = _whole_words(HELD_REQUEST_OFF_WORDS)


def names_state_change(text: str) -> str:
    """The first state-change word `text` holds, lower-cased, or `""`.

    A heuristic: one of `STATE_CHANGE_WORDS` standing as a whole word, in any case. `statuses`
    and `repayment` do not match.
    """
    found = _STATE_CHANGE.search(str(text))
    return found.group(0).lower() if found else ""


def names_failure(text: str) -> bool:
    """Whether `text` names a failure: one of `FAILURE_WORDS` standing as a whole word, in any
    case. A heuristic - it reads the words of a test-plan item, not what the test does."""
    return _FAILURE.search(str(text)) is not None


_END_USER = _whole_words((END_USER,))


def _opening(line: str) -> str:
    """The opening of `STATED_LINES` that `line` starts with, any case, or `""`."""
    head = line.strip().casefold()
    return next((opening for opening in STATED_LINES if head.startswith(opening.casefold())), "")


def split_callers(description: str) -> tuple[str, str]:
    """`description` as its text without the lines that start one of `STATED_LINES`, and those
    lines joined by a line break (`""` when it has none). Pure."""
    body: list[str] = []
    stated: list[str] = []
    for line in str(description).splitlines():
        (stated if _opening(line) else body).append(line.strip() if _opening(line) else line)
    return "\n".join(body).strip(), "\n".join(stated)


def _plain(text: str) -> str:
    return " ".join(str(text).replace("`", "").split()).casefold()


#: A type as an integration point spells it: a plain or dotted name, no call brackets, no path
#: and no space, whose last segment starts with a capital.
_TYPE_NAME = re.compile(r"(?:[A-Za-z_]\w*\.)*[A-Z]\w*")


def is_type_name(api: Any) -> bool:
    """Whether `api` names a type and not something a caller can call: backticks aside, a plain
    or dotted name whose last segment starts with a capital (`pkg.entity.Record`). A route, a
    name with call brackets, a member (`Service.settle`) and a lower-case name are not."""
    return _TYPE_NAME.fullmatch(str(api or "").strip().strip("`").strip()) is not None


def entry_points(story: UserStory) -> list[str]:
    """The entry points of a story as it spells them: the routes it emits, then the `api` of
    each of its integration points that is not a type (`is_type_name`), each once."""
    names = [
        *(entry.strip() for entry in story.emits if is_emits_route(entry)),
        *(point.api.strip() for point in story.integration_points if not is_type_name(point.api)),
    ]
    return [name for name in dict.fromkeys(names) if name]


def _spelled(key: str) -> re.Pattern[str]:
    """The pattern that finds the plain name `key` whole: not inside a longer name or path."""
    return re.compile(rf"(?<![\w/{{}}.-]){re.escape(key)}(?![\w/{{}}-])")


def _stated(story: UserStory, entry: str, opening: str) -> str:
    """What the story's description states for `entry` in its lines that start `opening`,
    lower-cased, or `""`.

    Such a line holds one part per entry point, parts separated by `;`. A part is about the
    entry point it spells - whole, not inside a longer name or path, backticks and case aside -
    and states the rest of the part. In a story with one entry point (`entry_points`), a part
    that spells no entry point is about that one.
    """
    key = _plain(entry)
    if not key:
        return ""
    parts = [
        _plain(part)
        for line in str(story.description).splitlines()
        if _opening(line) == opening
        for part in line.strip()[len(opening) :].split(";")
    ]
    spelled = _spelled(key)
    for part in parts:
        if spelled.search(part):
            return spelled.sub(" ", part, count=1).strip(" \t-:,.=>")
    known = [_plain(name) for name in entry_points(story)]
    if known == [key]:
        for part in parts:
            if part.strip(" \t-:,.=>"):
                return part.strip(" \t-:,.=>")
    return ""


def stated_caller(story: UserStory, entry: str) -> str:
    """The caller the story's description states for `entry` in a line starting `CALLERS_LINE`
    (`_stated`), lower-cased, or `""`."""
    return _stated(story, entry, CALLERS_LINE)


def _guard_continuations(story: UserStory, entry: str) -> list[str]:
    """The parts of the story's `GUARDS_LINE` lines that continue the part about `entry`, each
    without backticks, lower-cased.

    A part names an entry point when it opens with a backtick or spells one of the story's entry
    points (`entry_points`) whole. A part that names none continues the nearest named part before
    it on its line, and is listed when that part is about `entry`. In a story with one entry
    point every part that names none is about that one. A part before any named part, or on
    another line, continues nothing.
    """
    key = _plain(entry)
    if not key:
        return []
    known = [_plain(name) for name in entry_points(story)]
    names = [_spelled(name) for name in known if name]
    spelled = _spelled(key)
    found: list[str] = []
    for line in str(story.description).splitlines():
        if _opening(line) != GUARDS_LINE:
            continue
        about_entry = known == [key]
        for part in line.strip()[len(GUARDS_LINE) :].split(";"):
            plain = _plain(part)
            if part.strip().startswith("`") or any(name.search(plain) for name in names):
                about_entry = spelled.search(plain) is not None
            elif about_entry and plain:
                found.append(plain)
    return found


def stated_guard(story: UserStory, entry: str) -> str:
    """What the story's description states to stop a caller of `entry` acting on another's
    record, in a line starting `GUARDS_LINE` (`_stated`), lower-cased, or `""`.

    A part states a guard only when it says what the check is. One that holds a wording of
    `NO_GUARD_WORDINGS` as whole words, any case - the guard is undefined, unsettled, unknown,
    to be decided, an open question, or no check is named - states none and yields `""`, so its
    entry point stays open. A part that names no entry point and follows the part about `entry`
    (`_guard_continuations`) is read with it when it holds such a wording, and only then: the
    guard is taken back by it, and any other continuation changes nothing. Another named part of
    the line, and the `CALLERS_LINE` line, never decide it.
    """
    guard = _stated(story, entry, GUARDS_LINE)
    if not guard or _NO_GUARD.search(guard):
        return ""
    hedged = any(_NO_GUARD.search(part) for part in _guard_continuations(story, entry))
    return "" if hedged else guard


def _without_caller(story: UserStory) -> Finding | None:
    """A story that emits a route none of its points names a caller for, or holds a `push` point
    whose `caller` is empty. A point whose `api` is a type (`is_type_name`) is not counted.

    An entry point whose caller the description states in a line starting `CALLERS_LINE`
    (`stated_caller`) is answered: it is not listed, and a story whose every such entry point
    is answered yields no finding.
    """
    points = [point for point in story.integration_points if not is_type_name(point.api)]
    opened = [
        *(
            entry.strip()
            for entry in story.emits
            if is_emits_route(entry) and not any(p.caller.strip() for p in points)
        ),
        *(p.api.strip() for p in points if p.direction == "push" and not p.caller.strip()),
    ]
    opened = [o for o in dict.fromkeys(opened) if not stated_caller(story, o)]
    if not opened:
        return None
    return Finding(
        ENTRY_POINT_WITHOUT_CALLER,
        f"{story.id} opens or writes through {', '.join(f'`{o}`' for o in opened)} and names no "
        "caller: say who may call it (a service, end user, operator, test only) in the "
        "integration point's `caller`",
    )


def _end_user_points(story: UserStory) -> list[tuple[str, str]]:
    """Each point whose caller is the end user and whose `api`, or the story's description,
    names a state change (`names_state_change`), as `(api, word)`.

    A point whose `api` is a type (`is_type_name`) is not an entry point and is left out. A
    point's caller is the one the description states for its `api` (`stated_caller`) when it
    states one - the end user when that names the end user as whole words - and the point's
    `caller` otherwise, so a description that narrows the caller answers the point.
    """
    found: list[tuple[str, str]] = []
    for point in story.integration_points:
        if is_type_name(point.api):
            continue
        stated = stated_caller(story, point.api)
        if stated:
            open_to_all = _END_USER.search(stated) is not None
        else:
            open_to_all = " ".join(point.caller.split()).lower() == END_USER
        if not open_to_all:
            continue
        word = names_state_change(point.api) or names_state_change(
            split_callers(story.description)[0]
        )
        if word:
            found.append((point.api.strip(), word))
    return found


def _open_to_end_user(story: UserStory) -> list[Finding]:
    """One finding per point open to the end user that changes state (`_end_user_points`) and
    whose guard the description does not state (`stated_guard`)."""
    return [
        Finding(
            ENTRY_POINT_OPEN_TO_END_USER,
            f"{story.id}: `{api}` is open to the end user and the story names a change of "
            f"{word}: say what stops a caller acting on another's record, or narrow the caller",
        )
        for api, word in _end_user_points(story)
        if not stated_guard(story, api)
    ]


def guarded_entry_points(story: Any) -> list[str]:
    """The points of a story open to the end user that change state and whose guard the
    description states in a line starting `GUARDS_LINE`: `guarded (stated)`, each once. Never
    raises: a value that is not a story yields none."""
    try:
        guarded = [api for api, _ in _end_user_points(story) if stated_guard(story, api)]
        return list(dict.fromkeys(guarded))
    except Exception:  # noqa: BLE001 - a finding never costs a design
        return []


def _guard_stated(story: UserStory) -> Finding | None:
    """The story's summary of its guarded entry points (`guarded_entry_points`), or `None`."""
    guarded = guarded_entry_points(story)
    if not guarded:
        return None
    count = (
        "1 entry point open to the end user states"
        if len(guarded) == 1
        else f"{len(guarded)} entry points open to the end user state"
    )
    return Finding(
        ENTRY_POINT_GUARD_STATED,
        f"{story.id}: {count} a guard - read each beside the code: "
        f"{', '.join(f'`{api}`' for api in guarded)}",
    )


def entry_point_findings(story: Any) -> list[Finding]:
    """The open findings of the two entry-point checks on one story: the entry point without a
    caller, then one per point open to the end user that changes state and states no guard.
    Never raises: a value that is not a story yields no finding."""
    try:
        missing = _without_caller(story)
        return [*([missing] if missing else []), *_open_to_end_user(story)]
    except Exception:  # noqa: BLE001 - a finding never costs a design
        return []


def _multi_write(story: UserStory) -> Finding | None:
    """A story with `push` points to two or more services (names compared without case), or
    paths under two or more repositories (`render.repository_of`), none of whose test-plan items
    names a failure (`names_failure`)."""
    services = list(
        {
            p.service.strip().casefold(): p.service.strip()
            for p in story.integration_points
            if p.direction == "push" and p.service.strip()
        }.values()
    )
    repositories = [
        repo for repo in dict.fromkeys(repository_of(path) for path in story.writes_under) if repo
    ]
    if len(services) >= 2:
        targets = f"services {', '.join(services)}"
    elif len(repositories) >= 2:
        targets = f"repositories {', '.join(repositories)}"
    else:
        return None
    if any(names_failure(item) for item in story.test_plan):
        return None
    return Finding(
        MULTI_WRITE_WITHOUT_FAILURE_CASE,
        f"{story.id} writes to {targets} and its test plan has no failure between the writes: "
        "add a behaviour for the second write failing after the first succeeded",
    )


def _system_key(name: Any) -> str:
    """A system's name as it is compared: its last path segment, without case - so
    `scratch/billing-stub` and `Billing-Stub` are one system."""
    parts = [part.strip() for part in str(name or "").replace("\\", "/").split("/")]
    parts = [part for part in parts if part not in ("", ".")]
    return parts[-1].casefold() if parts else ""


def _written_systems(stories: Iterable[Any]) -> set[str]:
    """The systems a set of stories writes: the repository of every `writes_under` path
    (`render.repository_of`) and the service of every integration point. Reads a design's stories
    and a sketch's skeletons alike."""
    written: set[str] = set()
    for story in stories:
        for path in getattr(story, "writes_under", None) or ():
            written.add(_system_key(repository_of(str(path))))
        for point in getattr(story, "integration_points", None) or ():
            written.add(_system_key(getattr(point, "service", "")))
    return written - {""}


def open_producers(stories: Iterable[Any], requirements: Iterable[Any]) -> list[dict[str, str]]:
    """The producers that cannot produce their outcome today and whose system no story writes:
    `{requirement, outcome, system}` each, in the requirements' order, each pair of outcome and
    system once.

    `requirements` is the requirement briefs (`req_gate.requirement_brief`): mappings with an
    `id` and, when the requirement names any, `producers` of `outcome`, `system` and `today`. A
    producer is open only when `today` is `False`. Never raises: an entry of another shape is
    passed over.
    """
    try:
        written = _written_systems(stories)
        found: dict[tuple[str, str], dict[str, str]] = {}
        for requirement in requirements:
            if not isinstance(requirement, Mapping):
                continue
            producers = requirement.get("producers")
            for producer in producers if isinstance(producers, (list, tuple)) else ():
                if not isinstance(producer, Mapping) or producer.get("today") is not False:
                    continue
                outcome = " ".join(str(producer.get("outcome") or "").split())
                system = " ".join(str(producer.get("system") or "").split())
                if not outcome or not system or _system_key(system) in written:
                    continue
                found.setdefault(
                    (outcome.casefold(), _system_key(system)),
                    {
                        "requirement": str(requirement.get("id") or ""),
                        "outcome": outcome,
                        "system": system,
                    },
                )
        return list(found.values())
    except Exception:  # noqa: BLE001 - a producer that cannot be read is not an open one
        return []


def producer_sentence(producer: Mapping[str, str]) -> str:
    """One open producer as it is put to the design role and stated in a finding: what must be
    produced by which system, and the three ways to answer it."""
    return (
        f"{producer['outcome']} must be produced by {producer['system']}, which cannot today, "
        "and no story writes it: add a story for it, give an existing story a path in it, or "
        "state why the ask does not need it"
    )


def outcome_without_producer(stories: Iterable[Any], requirements: Iterable[Any]) -> list[Finding]:
    """One finding per open producer (`open_producers`), naming its requirement. Never raises."""
    return [
        Finding(
            OUTCOME_WITHOUT_PRODUCER, f"{producer['requirement']}: {producer_sentence(producer)}"
        )
        for producer in open_producers(stories, requirements)
    ]


def held_request_seconds() -> int:
    """`Settings.held_request_seconds` of this process's environment; the project file's default
    when the settings cannot be read. Never raises."""
    from autonomous_agent.config import DEFAULT_HELD_REQUEST_SECONDS, Settings

    try:
        return int(Settings.from_env().held_request_seconds)
    except Exception:  # noqa: BLE001 - an unreadable configuration never costs a design
        return int(DEFAULT_HELD_REQUEST_SECONDS)


def _durations(sentence: str) -> list[float]:
    """The durations `sentence` states, in seconds: in digits (`HELD_REQUEST_DURATION`) and in
    words (`HELD_REQUEST_NUMBER_WORDS` before a spelled-out unit)."""
    found = [
        float(number) * HELD_REQUEST_UNITS[unit.lower()]
        for number, unit in _DURATION.findall(sentence)
    ]
    for first, second, unit in _WORD_DURATION.findall(sentence):
        number = HELD_REQUEST_NUMBER_WORDS[first.lower()]
        number += HELD_REQUEST_NUMBER_WORDS[second.lower()] if second else 0
        found.append(number * HELD_REQUEST_UNITS[unit.lower()])
    return found


def _setting_seconds(key: str, value: str) -> float:
    """The seconds a setting states for a limit: its key holds one of `HELD_REQUEST_LIMIT_WORDS`
    and ends with a unit of `HELD_REQUEST_KEY_UNITS`; 0.0 for any other setting."""
    words = [word.lower() for word in _KEY_WORD.findall(key)]
    if len(words) < 2 or words[-1] not in HELD_REQUEST_KEY_UNITS:
        return 0.0
    if not any(word in HELD_REQUEST_LIMIT_WORDS for word in words[:-1]):
        return 0.0
    return float(value) * HELD_REQUEST_KEY_UNITS[words[-1]]


def _stated_limit(sentences: list[str]) -> float:
    """The longest duration `sentences` give for a limit, in seconds; 0.0 when they give none: a
    sentence holding one of `HELD_REQUEST_LIMIT_WORDS` and a duration, or a setting
    (`_setting_seconds`)."""
    longest = 0.0
    for sentence in sentences:
        if _LIMIT_WORD.search(sentence):
            longest = max([longest, *_durations(sentence)])
        for key, value in _SETTING.findall(sentence):
            longest = max(longest, _setting_seconds(key, value))
    return longest


def _held_seconds(text: str) -> float:
    """The longest wait inside a request that `text` states, in seconds; 0.0 when it states none.

    `text` is read sentence by sentence: a sentence ends at a line break or at `.`, `!` or `?`
    before whitespace. A sentence states such a wait when it holds one of
    `HELD_REQUEST_WAIT_WORDS` and one of `HELD_REQUEST_REQUEST_WORDS`, and none of
    `HELD_REQUEST_OFF_WORDS`, which say the wait is not inside the request. Words are whole
    words, any case. The sentence's wait is its longest duration (`_durations`); a sentence with
    no duration that refers to the limit ("the limit", "the timeout", "the deadline") waits as
    long as the limit the whole text states (`_stated_limit`).
    """
    sentences = _SENTENCE_END.split(str(text))
    longest = 0.0
    for sentence in sentences:
        if not (_HELD_WAIT.search(sentence) and _HELD_REQUEST.search(sentence)):
            continue
        if _HELD_OFF.search(sentence):
            continue
        durations = _durations(sentence)
        if not durations and _LIMIT_REFERENCE.search(sentence):
            durations = [_stated_limit(sentences)]
        longest = max([longest, *durations])
    return longest


def _held_finding(subject: str, held: float) -> Finding:
    return Finding(
        HELD_REQUEST,
        f"{subject}: a request is held for up to {held:g} s - say how its callers and "
        "the gateway allow a request that long, or answer at once and let the caller poll",
    )


def held_request_in_design(design: Any, limit: float) -> list[Finding]:
    """One finding for a design whose own text (`markdown`) states a wait inside a request
    (`_held_seconds`) longer than `limit` seconds; none otherwise. A `limit` of 0 or less turns
    the check off. Never raises."""
    try:
        if limit <= 0:
            return []
        held = _held_seconds(getattr(design, "markdown", "") or "")
        return [_held_finding("design", held)] if held > limit else []
    except Exception:  # noqa: BLE001 - a finding never costs a design
        return []


def held_request(story: Any, limit: float) -> list[Finding]:
    """One finding for a story whose `description` or `measurable_done` states a wait inside a
    request (`_held_seconds`) longer than `limit` seconds, naming the longest; none otherwise.
    A `limit` of 0 or less turns the check off. Never raises: a value that is not a story yields
    no finding."""
    try:
        if limit <= 0:
            return []
        held = max(
            _held_seconds(getattr(story, "description", "") or ""),
            _held_seconds(getattr(story, "measurable_done", "") or ""),
        )
        if held <= limit:
            return []
        return [_held_finding(story.id, held)]
    except Exception:  # noqa: BLE001 - a finding never costs a design
        return []


def design_check_findings(
    design: Design,
    requirements: Iterable[Any] = (),
    held_request_limit: float | None = None,
) -> list[Finding]:
    """The findings of the checks, story by story in the design's order - a story's entry points
    with a stated guard in one summary (`entry_point_guard_stated`), its wait inside a request
    longer than `held_request_limit` seconds (`held_request`; `None` reads the setting, 0 is
    off) - then the design's own such wait when no story states one (`held_request_in_design`),
    then one per producer of `requirements` that no story writes
    (`outcome_without_producer`). Never raises: a value that is not a design, or a fault in a
    check, yields no finding."""
    try:
        limit = held_request_seconds() if held_request_limit is None else held_request_limit
        found: list[Finding] = []
        for story in design.stories:
            missing = _without_caller(story)
            found.extend([missing] if missing else [])
            found.extend(_open_to_end_user(story))
            stated = _guard_stated(story)
            found.extend([stated] if stated else [])
            unguarded = _multi_write(story)
            found.extend([unguarded] if unguarded else [])
            found.extend(held_request(story, limit))
        if not any(finding.kind == HELD_REQUEST for finding in found):
            found.extend(held_request_in_design(design, limit))
        found.extend(outcome_without_producer(design.stories, requirements))
        return found
    except Exception:  # noqa: BLE001 - a finding never costs a design
        return []


def design_checks_event(findings: Iterable[Finding]) -> dict[str, Any]:
    """The design gate's one event: the count per kind (0 says "checked, none") and the findings.
    A kind outside `KINDS` is counted when a finding carries it."""
    items = list(findings)
    kinds = sorted({*KINDS, *(f.kind for f in items)})
    return {
        "node": "design_gate",
        "phase": PHASE,
        "counts": {kind: sum(1 for f in items if f.kind == kind) for kind in kinds},
        "findings": [f.as_dict() for f in items],
    }


def _names(text: str, identifier: str) -> bool:
    """Whether `text` holds `identifier` as a whole name: not inside a longer word, dotted name
    or hyphenated id."""
    return (
        re.search(rf"(?<![\w.-]){re.escape(identifier)}(?![\w-])(?!\.\w)", text) is not None
        if identifier
        else False
    )


def _names_leaf(text: str, identifier: str) -> bool:
    """Whether `text` holds the leaf name of `identifier` (`consumers.leaf_of`: its last segment
    over `.`, `#`, `:` and `/`) as a whole word. A leaf under `INTRODUCED_LEAF_MIN_CHARS`
    characters names nothing."""
    leaf = leaf_of(search_term(identifier))
    if len(leaf) < INTRODUCED_LEAF_MIN_CHARS:
        return False
    return re.search(rf"(?<!\w){re.escape(leaf)}(?!\w)", text) is not None


def assumed_deviations(design: Design | None, deviations: Iterable[Any]) -> dict[str, int]:
    """`{"assumed": n, "corrected": m}`: the identifiers the design's stories assumed, counted
    once per story, and how many of them a deviation corrects.

    A deviation corrects an identifier when its `design_said` names it as a whole name, or
    names its leaf - the last dotted, `#` or `::` segment, at least three characters - as a
    whole word (`_names_leaf`). A
    `design_said` that names stories of the design corrects those stories' identifiers only; one
    that names no story corrects the identifier wherever it is assumed. Never raises: without a
    design both figures are 0.
    """
    try:
        if design is None:
            return {"assumed": 0, "corrected": 0}
        assumed = [
            (story.id, identifier)
            for story in design.stories
            for identifier in dict.fromkeys(i.strip() for i in story.assumed)
            if identifier
        ]
        said = [str(getattr(d, "design_said", "") or "") for d in deviations]
        story_ids = [story.id for story in design.stories]
        corrected = 0
        for story_id, identifier in assumed:
            for text in said:
                named = [sid for sid in story_ids if _names(text, sid)]
                if (_names(text, identifier) or _names_leaf(text, identifier)) and (
                    not named or story_id in named
                ):
                    corrected += 1
                    break
        return {"assumed": len(assumed), "corrected": corrected}
    except Exception:  # noqa: BLE001 - a count never costs a plan
        return {"assumed": 0, "corrected": 0}


def assumed_identifiers_line(record: Any) -> str:
    """The status page's line for the record under `ASSUMED_DEVIATIONS_KEY`; `""` when no
    identifier was assumed or the record is of another shape."""
    if not isinstance(record, Mapping):
        return ""
    assumed, corrected = record.get("assumed"), record.get("corrected", 0)
    if not isinstance(assumed, int) or not isinstance(corrected, int) or assumed <= 0:
        return ""
    return f"**Assumed identifiers:** {assumed} named, {corrected} corrected by a deviation"
