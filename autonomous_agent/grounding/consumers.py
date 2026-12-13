"""Consumers by name — the emitted identifiers of a design, looked up across the estate.

Lorekeeper's graph records calls. It has no edge for an event a service publishes, a topic another
consumes, a table two of them share, a file one writes and another reads — so such a chain is
invisible to `blast_radius_of`. The *names* do have a
trail: the identifier the change emits is a string in the consumer's code. So the design gate collects
what the stories say they emit (`UserStory.emits`, plus every `push` integration point's `api`) and asks
`search_code` for each, through the Architect's own MCP client (`search_caller_for`, the pattern
`space_blast_radius.caller_for` set), bounded by `AA_EMITS_LOOKUP_MAX` per story, and keeps the hits whose surface
lies **outside** the stories' own. A consumer surface no story and no in-scope term names is the finding
`reach_consumer_unaddressed` — reported beside the blast radius, never a refusal and never an order to
touch it (overreach is the opposite failure and stays scored).

Pure except for the caller: every function here is total over its inputs; a caller that raises is one
identifier's `error`, never the run's.

The lookup searches the identifier's **name** (`search_term`: no `kind:` prefix, no
parenthetical gloss, no trailing prose), asks a term once however many identifiers share it, runs its
calls `LOOKUP_WIDTH` at a time through the one client, is bounded per design (`AA_EMITS_LOOKUP_DESIGN_MAX`)
beside the per-story cap, and skips the names the design itself introduces (`introduced_identifiers`).

The lookup names the run's spaces. An unfiltered `search_code` reads every space
of the store; with `space_ids` the server reads the spaces named. The gate resolves the corpus's ids
once (`corpus_space_ids` over `run_corpus` and the store's `list_repositories`) and binds them to the
caller (`scoped_caller`); an id the listing does not hold is never sent, and a server that does not
advertise the parameter, an unknown corpus or a missing listing keep the unfiltered call.
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Callable, Collection, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent.contracts import (
    EMITS_MAX_CHARS,
    EMITS_MAX_ITEMS,
    IDENTIFIER_GRAMMAR,  # noqa: F401 - the rule's text, read from this module by name
    ROUTE_FORM,
    Design,
    is_emits_route,
)
from autonomous_agent.nodes.scope import multirepo_start_repository, surface_of

#: The `phase` of the gate's event under `node: blast_radius`, and the finding kinds.
CONSUMERS_PHASE = "consumers"
REACH_CONSUMER_UNADDRESSED = "reach_consumer_unaddressed"
#: Every story on one surface while the terms or the consumers name others: a declared choice.
SINGLE_SURFACE_DESIGN = "single_surface_design"
EMITS_OVERSIZE = "emits_oversize"
#: An `emits` entry that is a sentence, not an identifier: counted, never looked up.
EMITS_NOT_IDENTIFIERS = "emits_not_identifiers"
#: The advertised Lorekeeper tool the lookup calls.
SEARCH_TOOL = "search_code"
#: The optional parameter of `search_code` that names the spaces to read.
SPACE_IDS_PARAM = "space_ids"
#: What a server answers to an id it does not hold - the whole call fails (`UnknownSpaceError`).
_UNKNOWN_SPACE = re.compile(r"unknown[ _]space", re.IGNORECASE)
#: Why the lookup was skipped when no client is available.
SKIPPED_NO_CALLER = "no search_code caller"

#: A `search_code` caller: identifier in, the result's text out (`error: …` text on a failure).
SearchCaller = Callable[[str], str]

#: How many `search_code` calls of one gate are in flight at once through the one client.
#: The server reads its knowledge bases per request; the client is shared and thread-safe.
LOOKUP_WIDTH = 4
#: The bounds of the scan behind `introduced_identifiers`: files per surface, bytes per file, and the
#: directories never read. A surface over the file bound is unknown, and nothing of it is skipped.
INTRODUCED_SCAN_MAX_FILES = 3000
INTRODUCED_SCAN_MAX_BYTES = 1_000_000
INTRODUCED_SCAN_PRUNED = frozenset(
    {"node_modules", "target", "build", "dist", "vendor", "__pycache__", "coverage"}
)
#: A leaf shorter than this says nothing about a surface (it occurs everywhere or nowhere by chance).
INTRODUCED_LEAF_MIN_CHARS = 3

#: A leading lowercase `kind:` with the name right after the colon (`word: name`
#: with a space is a two-word fragment, not a kind prefix; a bare `kind:` names nothing).
_KIND_PREFIX = re.compile(r"^[a-z][a-z0-9_-]*:(?!:|//|\s+\S)")
_TRAILING_GLOSS = re.compile(r"\s+\([^()]*\)\s*$")
#: A route: the method, one space, a path that opens with a slash (`METHOD token` without
#: the slash is two words) - or with one `{placeholder}` for its base before the slash, the form
#: a route of another service is written in.
#: The form is `contracts.ROUTE_FORM`, the text the oversize exemption compiles too.
_METHOD_PATH = re.compile(f"^({ROUTE_FORM})")
_TRAILING_CALL = re.compile(r"\([^()]*\)$")
#: Brackets attached to a name that hold whitespace - `send(Mail mail, String t)`: a signature, one
#: name, when what they hold is an argument list (`_is_argument_list`). `f(Type)`
#: has no whitespace and is searched whole.
_ATTACHED_BRACKETS = re.compile(r"(?<=[\w>\]])\(([^()]*\s[^()]*)\)")
#: What an argument list is written with: names, types, generics, pointers, defaults - no sentence
#: punctuation. And how many words one argument has at most (`final Type name`, `const T *p`).
_ARGUMENT_CHARS = re.compile(r"[\w\s.,<>\[\]{}?:*&=|$@'\"/-]*")
ARGUMENT_MAX_WORDS = 3
#: What makes a word of an argument type-like: a capital first letter, a dot,
#: a generic, an array, a pointer or a `name:` before its type - or a primitive type word or a
#: modifier, as the languages spell them. An argument of several words holds one; a remark of two
#: or three plain words does not.
_TYPE_MARK = re.compile(r"^[A-Z]|[.<>\[\]*&:]")
_TYPE_WORD = re.compile(
    r"(?:u?int(?:8|16|32|64)?|[iuf](?:8|16|32|64|128)|[iu]size|float(?:32|64)?|double|long|short"
    r"|byte|bytes|char|bool|boolean|void|string|str|number|bigint|any|object|dict|list|set|tuple"
    r"|const|final|unsigned|signed|struct|mut|var)"
)

#: Every Lorekeeper component id in a result's text — the anchored `contracts.COMPONENT_ID_RE`, unanchored.
_COMPONENT_IDS = re.compile(r"[\w.\-]+@[\w.\-/]+::[\w.\-]+(?:#\d+(?::[0-9a-f]+)?)?")


@dataclass(frozen=True)
class ConsumersReport:
    """What the lookup found: `consumers[surface][identifier] = [component ids]`, outside the design."""

    looked_up: int = 0
    truncated: list[str] = field(default_factory=list)
    consumers: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    inside_hits: int = 0
    errors: dict[str, str] = field(default_factory=dict)
    #: Hits in a space outside the run's corpus: dropped, counted, never listed.
    outside_corpus: int = 0
    #: The identifiers the design ceiling cut, the ones the design introduces
    #: (never looked up), `identifier -> term` where the search used another spelling, the distinct
    #: `search_code` calls made.
    truncated_design: list[str] = field(default_factory=list)
    introduced: list[str] = field(default_factory=list)
    searched: dict[str, str] = field(default_factory=dict)
    calls: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def emits_findings(design: Design) -> list[str]:
    """`emits_oversize: <story> …` for a story over `EMITS_MAX_ITEMS` entries or one over
    `EMITS_MAX_CHARS` characters, `emits_not_identifiers: <story> …` for entries within the bound that
    are not identifiers — findings, the schema loads the story whole."""
    findings: list[str] = []
    for story in design.stories:
        if len(story.emits) > EMITS_MAX_ITEMS:
            findings.append(
                f"{EMITS_OVERSIZE}: {story.id} emits {len(story.emits)} identifiers > {EMITS_MAX_ITEMS}"
            )
        # A `METHOD /path` route is as long as its path, never oversize -
        # in either form the identifier rule reads as a route (`contracts.ROUTE_FORM`).
        # Length is a finding about an identifier - an entry that is not one
        # is counted once, below, and not as an oversize identifier as well.
        long = [
            e
            for e in story.emits
            if len(e) > EMITS_MAX_CHARS and not is_emits_route(e) and is_identifier(e)
        ]
        if long:
            findings.append(
                f"{EMITS_OVERSIZE}: {story.id} has {len(long)} identifier(s) over {EMITS_MAX_CHARS} chars"
            )
        # The extended rule, `push` apis included (`prose_entries`).
        prose = _story_prose(story)
        if prose:
            findings.append(
                f"{EMITS_NOT_IDENTIFIERS}: {story.id} has {len(prose)} "
                f"{'entry that is not an identifier' if len(prose) == 1 else 'entries that are not identifiers'}"
            )
    return findings


def _is_argument_list(inner: str) -> bool:
    """Whether the content of brackets attached to a name is argument-like:
    written with the characters of names and types only, and each argument - split at the commas
    outside generics, a default after `=` set aside - at most `ARGUMENT_MAX_WORDS` words. A
    sentence in brackets is neither, so the name it hangs on is not a signature.
    An argument of several words also holds a type-like word (`_is_type_like`), so
    a remark of two or three plain words (`settle(see note)`) is no argument; an argument of one
    word is a name or a type (`settle(order, reason)`). Pure."""
    if _ARGUMENT_CHARS.fullmatch(inner) is None:
        return False
    arguments: list[str] = [""]
    depth = 0
    for char in inner:
        if char in "<[{":
            depth += 1
        elif char in ">]}":
            depth = max(0, depth - 1)
        if char == "," and depth == 0:
            arguments.append("")
        elif depth == 0 or not char.isspace():
            arguments[-1] += char
    for argument in arguments:
        words = argument.split("=", 1)[0].split()
        if len(words) > ARGUMENT_MAX_WORDS:
            return False
        if len(words) > 1 and not any(_is_type_like(word) for word in words):
            return False
    return True


def _is_type_like(word: str) -> bool:
    """Whether a word of an argument reads as a type: `_TYPE_MARK` or `_TYPE_WORD`."""
    return _TYPE_MARK.search(word) is not None or _TYPE_WORD.fullmatch(word) is not None


def _without_arguments(text: str) -> str:
    """`text` without the spaced argument list of a signature; brackets that hold anything
    else stay, so their words count. Pure."""
    return _ATTACHED_BRACKETS.sub(
        lambda found: "" if _is_argument_list(found.group(1)) else found.group(0), text
    )


def is_prose(entry: str) -> bool:
    """Whether an emitted entry is prose and not an identifier - the rule the
    lookup applies before it searches, over what `search_term` reads: with the `kind:` prefix and
    the trailing gloss set aside, an identifier is **one token** (a name, a dotted name, a route
    path, a signature - `send(Mail mail, String t)` is one name) or `METHOD /path`. Several words
    are a sentence, and so is a name under a parenthesised gloss longer than the name itself: the
    entry is then about the gloss. An empty entry is not prose (it is nothing).
    Three forms of commentary are prose - a name with
    a bracketed sentence attached (only an argument list makes a signature; nor does a
    remark of two or three plain words, which holds no type), `word: name` with a
    space after the colon (no kind prefix), `METHOD token` without a leading slash
    (no route; `METHOD {base}/path` is one). Pure."""
    text = _KIND_PREFIX.sub("", (entry or "").strip(), count=1).strip()
    if not text:
        return False
    name = text
    while (cut := _TRAILING_GLOSS.sub("", name)) != name:
        name = cut
    gloss = text[len(name) :].strip()
    if len(gloss) - 2 > len(name):
        return True
    core = _without_arguments(name)
    route = _METHOD_PATH.match(core)
    if route is not None and route.group(1) == core:
        return False
    return len(core.split()) != 1


#: The identifier rule in words - what `is_identifier` accepts, as the detail call's
#: prompt, its schema, its two refusals and the artifact model state it. The text stands beside the
#: artifact model (`contracts.IDENTIFIER_GRAMMAR`, `UserStory.emits` reads it there) and is
#: this module's by name (imported above): one text, so none describes another rule.


def is_identifier(entry: str) -> bool:
    """Whether an entry a story emits, or the `api` it pushes to, is an identifier - **the one
    rule**, applied by the Architect's detail call (`authoring.AuthoredStory`
    refuses what is not) and by the design gate (`_story_prose` sets it aside before the lookup):
    the entry is not prose (`is_prose`) and `search_term` leaves a name of it to search. So what
    the gate would search is accepted at the detail call, and nothing accepted there is set aside.
    Length is no part of it: an identifier over `EMITS_MAX_CHARS` is searched and reported
    (`emits_oversize`). Pure."""
    return isinstance(entry, str) and not is_prose(entry) and bool(search_term(entry))


def _story_prose(story: Any) -> list[str]:
    """One story's entries the lookup does not search, each once, in order: its `emits`
    and its `push` integration points' `api`s that are not identifiers (`is_identifier`, the rule
    of the detail call). A blank entry is nothing: neither set aside nor searched."""
    entries = [e for e in story.emits if e.strip() and not is_identifier(e)] + [
        p.api
        for p in story.integration_points
        if p.direction == "push" and p.api.strip() and not is_identifier(p.api)
    ]
    return list(dict.fromkeys(entries))


def prose_entries(design: Design) -> list[tuple[str, str]]:
    """`(entry, story id)` for every entry of the design the lookup does not search because it is
    prose - what the gate's event counts as `emits_not_identifiers`."""
    return [(entry, story.id) for story in design.stories for entry in _story_prose(story)]


def emitted_identifiers(design: Design) -> list[tuple[str, str]]:
    """`(identifier, story id)` for every `emits` entry that is an identifier (a sentence finds
    no surface and is not looked up) and every `push` integration point's `api`, in story order, first
    occurrence of an identifier wins. The identifier rule (`is_prose`) is applied
    to both sources and at any length - a prose `api` or an oversize sentence is not an identifier.
    """
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for story in design.stories:
        prose = set(_story_prose(story))
        candidates = [e.strip() for e in story.emits if e not in prose] + [
            p.api.strip()
            for p in story.integration_points
            if p.direction == "push" and p.api not in prose
        ]
        for identifier in candidates:
            if identifier and identifier not in seen:
                seen.add(identifier)
                out.append((identifier, story.id))
    return out


def search_term(identifier: str) -> str:
    """What `search_code` is asked for an emitted identifier: the name as the code
    spells it. A leading lowercase `kind:` goes (`event:x` → `x`, `route:/a/b` → `/a/b`; a `::`, a
    `scheme://` or a colon before a space is not a kind), a trailing parenthetical gloss goes (` (shared DTO …)`; a signature's
    `f(Type)` has no space before it and stays), and of what is left the first token is kept - or
    `METHOD /path` whole - without trailing `,;:`. Route paths and dotted names are untouched. Pure.
    The lookup asks this only for an identifier (`is_prose` is the rule before it).
    """
    text = (identifier or "").strip()
    text = _KIND_PREFIX.sub("", text, count=1).strip()
    while (cut := _TRAILING_GLOSS.sub("", text)) != text:
        text = cut
    # A signature's spaced argument list is not part of the name.
    text = _without_arguments(text)
    route = _METHOD_PATH.match(text)
    if route is not None:
        return route.group(1).rstrip(",;:")
    return (text.split()[0] if text.split() else "").rstrip(",;:")


def leaf_of(term: str) -> str:
    """The last name of a search term - what a declaring file must spell: the last segment over `/`,
    `.`, `:` and `#` that is not a `{placeholder}`, without a method prefix or a call's parentheses.
    `""` when there is none."""
    text = (term or "").strip()
    route = _METHOD_PATH.match(text)
    if route is not None:
        text = text.split(" ", 1)[1]
    text = _TRAILING_CALL.sub("", text)
    segments = [
        s for s in re.split(r"[/.:#]", text) if s and not (s.startswith("{") and s.endswith("}"))
    ]
    return segments[-1] if segments else ""


def introduced_identifiers(design: Design, workspace: str | None, tree: Any = None) -> list[str]:
    """The `emits` entries the design itself introduces, in story order - names no
    surface can consume yet, so the gate does not look them up. **The rule:** an `emits` identifier is
    introduced when (1) its story declares `writes_under`, (2) every surface those paths lie in can be
    read in the workspace - a directory of a single repository, the start repository or a clone of a
    members root; a module a single repository does not hold yet is read as empty - (3) the
    identifier's leaf name (`leaf_of(search_term(...))`, at least `INTRODUCED_LEAF_MIN_CHARS`
    characters) occurs in no existing file of those surfaces, and (4) no integration point of the
    design names the identifier as its `api` (an existing surface is named for it; a `push` point's
    `api` is always looked up). An unreadable workspace, a repository not cloned, an existing surface
    holding no file, or a surface over the scan's bounds is unknown: nothing of that story is skipped.
    Never raises.

    `tree` answers (2) and (3) in place of the workspace for a process that
    cannot read it - `names_index.IndexedTree`, the host's index of the same tree (`dirs(paths)`,
    `found(surface, leaves)`); the rule itself is this one function on both sides."""
    try:
        return _introduced(design, tree if tree is not None else _workspace_tree(workspace))
    except OSError:
        return []


class _WorkspaceTree:
    """The workspace as the rule reads it: the surfaces of a story's paths and the leaves their
    files spell."""

    def __init__(self, root: Path, mono: bool, start: str | None) -> None:
        self._root, self._mono, self._start = root, mono, start

    def dirs(self, paths: Sequence[str]) -> list[Path] | None:
        return _surface_dirs(paths, self._root, self._mono, self._start)

    def found(self, directory: Path, leaves: Collection[str]) -> set[str] | None:
        return _leaves_found(directory, leaves)


def _workspace_tree(workspace: str | None) -> _WorkspaceTree | None:
    """The readable workspace - a repository, or a members root with its start repository."""
    root = Path(workspace) if workspace else None
    if root is None or not root.is_dir():
        return None
    mono = (root / ".git").exists()
    start = None if mono else multirepo_start_repository(workspace)
    if not mono and start is None:
        return None
    return _WorkspaceTree(root, mono, start)


def _introduced(design: Design, tree: Any) -> list[str]:
    if tree is None:
        return []
    named = {p.api.strip() for story in design.stories for p in story.integration_points}
    wanted: list[tuple[str, str, list[Any]]] = []
    leaves_of: dict[Any, set[str]] = {}
    for story in design.stories:
        if not story.writes_under:
            continue
        dirs = tree.dirs(story.writes_under)
        if dirs is None:
            continue
        prose = set(_story_prose(story))
        for entry in story.emits:
            identifier = entry.strip()
            leaf = leaf_of(search_term(identifier))
            if (
                not identifier
                or entry in prose
                or identifier in named
                or len(leaf) < INTRODUCED_LEAF_MIN_CHARS
            ):
                continue
            wanted.append((identifier, leaf, dirs))
            for directory in dirs:
                leaves_of.setdefault(directory, set()).add(leaf)
    found = {directory: tree.found(directory, leaves) for directory, leaves in leaves_of.items()}
    out: list[str] = []
    for identifier, leaf, dirs in wanted:
        results = [found[d] for d in dirs]
        if any(r is None for r in results) or any(leaf in r for r in results if r is not None):
            continue
        if identifier not in out:
            out.append(identifier)
    return out


def _surface_dirs(
    paths: Sequence[str], root: Path, mono: bool, start: str | None
) -> list[Path] | None:
    """The existing directories of the surfaces `paths` lie in, or `None` when one cannot be read."""
    dirs: list[Path] = []
    for path in paths:
        segments = [s for s in (path or "").strip().split("/") if s and s != "."]
        if not segments:
            return None
        if segments[0] == "scratch":
            directory = root / "scratch" / segments[1] if len(segments) > 1 else None
            if directory is None or not directory.is_dir():
                return None
        elif (root / segments[0]).is_dir():
            directory = root / segments[0]
        elif (root / segments[0]).exists():
            return None
        elif mono:
            continue  # a module the repository does not hold yet: no file to read
        elif start is not None and (root / start / segments[0]).exists():
            directory = root / start
        else:
            return None
        if directory not in dirs:
            dirs.append(directory)
    return dirs


def _leaves_found(directory: Path, leaves: Collection[str]) -> set[str] | None:
    """The `leaves` some file under `directory` spells, or `None` past the scan's file bound or when
    the directory holds no file to read (an empty surface is no evidence)."""
    pending = {leaf: leaf.encode("utf-8") for leaf in leaves}
    found: set[str] = set()
    files = 0
    for current, subdirs, names in os.walk(directory):
        subdirs[:] = sorted(
            d for d in subdirs if not d.startswith(".") and d not in INTRODUCED_SCAN_PRUNED
        )
        for name in sorted(names):
            if not pending:
                return found
            files += 1
            if files > INTRODUCED_SCAN_MAX_FILES:
                return None
            target = Path(current) / name
            try:
                if target.stat().st_size > INTRODUCED_SCAN_MAX_BYTES:
                    continue
                data = target.read_bytes()
            except OSError:
                continue
            for leaf in [leaf for leaf, raw in pending.items() if raw in data]:
                found.add(leaf)
                del pending[leaf]
    return found if files else None


def run_corpus(
    workspace: str | None, estate_source: str | None, names_file: str | None = None
) -> set[str] | None:
    """The surfaces a task of this run could touch, from what the pipeline already knows — or `None`
    when it cannot know. With the estate's bare repositories (`estate_source`, a
    readable directory): their names (`<name>.git` → `<name>`) and the workspace's own clones. On a
    workspace that is itself one repository: its directories (the modules a story's `writes_under`
    names). A members root without an estate source, or nothing readable: `None`. Never raises.

    `names_file` - the estate's repository names, one per line, in a file this
    process can read (`Settings.estate_names_file`) - is preferred over `estate_source`, which may be
    a path only a container sees; a missing or empty listing falls back to the reading above."""
    try:
        names: set[str] = set()
        estate = Path(estate_source) if estate_source else None
        root = Path(workspace) if workspace else None
        listed = _listed_names(names_file)
        if listed or (estate is not None and estate.is_dir()):
            names = listed or {
                _repo_name(p) for p in estate.iterdir() if p.is_dir()  # type: ignore[union-attr]
            }
            if names and root is not None and root.is_dir():
                names |= {
                    _repo_name(p)
                    for p in (*root.iterdir(), *_children(root / "scratch"))
                    if p.is_dir() and (p / ".git").exists()
                }
        elif root is not None and (root / ".git").exists():
            names = {p.name for p in root.iterdir() if p.is_dir()}
    except OSError:
        return None
    names = {n for n in names if n and not n.startswith(".")}
    return names or None


def _listed_names(names_file: str | None) -> set[str]:
    """The names a listing holds (`<name>` or `<name>.git` per line); empty when absent or unreadable."""
    if not names_file:
        return set()
    try:
        lines = Path(names_file).read_text(encoding="utf-8").splitlines()
    except OSError, UnicodeDecodeError:
        return set()
    return {line.strip().removesuffix(".git") for line in lines if line.strip()}


def _children(directory: Path) -> list[Path]:
    return list(directory.iterdir()) if directory.is_dir() else []


def _repo_name(path: Path) -> str:
    return path.name.removesuffix(".git")


def corpus_space_ids(
    corpus: Collection[str] | None, repositories: Sequence[str]
) -> tuple[list[str], list[str]]:
    """`(space ids, unmatched names)`: the ids of `repositories` (the store's
    listing, `<name>@<branch>`) whose name - before `@`, compared case-insensitively - is a corpus
    name, in listing order; a name held on several branches keeps all of them. The corpus names no
    listed space carries are returned sorted: they are omitted, never sent (the server refuses a
    call naming an id it does not hold). No corpus: `([], [])`. Pure."""
    names = {surface_of(n).lower(): n for n in sorted(corpus or ()) if surface_of(n)}
    ids: list[str] = []
    matched: set[str] = set()
    for space in repositories:
        key = surface_of(space).lower()
        if "@" in space and key in names:
            matched.add(key)
            if space not in ids:
                ids.append(space)
    return ids, sorted(name for key, name in names.items() if key not in matched)


def spaces_cover(space_ids: Iterable[str], surfaces: Iterable[str]) -> bool:
    """Whether some resolved id is a space of one of `surfaces`. The gate filters only then:
    a corpus read from a workspace's directories can share a name with a foreign space by
    coincidence, and a filter that leaves out the design's own surfaces would hide every consumer.
    """
    held = {surface_of(s).lower() for s in space_ids}
    return bool(held & ({surface_of(s).lower() for s in surfaces} - {""}))


def refuses_spaces(text: str) -> bool:
    """Whether a `search_code` answer says the server does not hold a space the call named
    (the researchers' default reads it too)."""
    return bool(_UNKNOWN_SPACE.search(text or ""))


def scoped_caller(caller: SearchCaller, space_ids: Sequence[str]) -> SearchCaller:
    """`caller` bound to `space_ids`. Returned as it is without ids or when it
    does not take them (`accepts_space_ids`, set by `search_caller_for` from the tool's advertised
    schema). A filtered call the server refuses for an unknown space is asked again unfiltered, and
    so is every later one (`refused` on the returned caller): a listing that went stale costs one
    call, never the lookup."""
    ids = list(space_ids)
    if not ids or not getattr(caller, "accepts_space_ids", False):
        return caller
    return _Scoped(caller, ids)


class _Scoped:
    """`scoped_caller`'s caller: `caller(term, ids)` until the server refuses the ids."""

    def __init__(self, caller: Any, space_ids: list[str]) -> None:
        self._caller = caller
        self._ids = space_ids
        self.refused = False

    def __call__(self, term: str) -> str:
        if self.refused:
            return str(self._caller(term))
        text = str(self._caller(term, self._ids))
        if text.startswith("error:") and refuses_spaces(text):
            self.refused = True
            return str(self._caller(term))
        return text


def consumers_by_name(
    identifiers: Sequence[tuple[str, str]],
    caller: SearchCaller,
    *,
    own_surfaces: Iterable[str],
    cap: int,
    corpus: Collection[str] | None = None,
    design_cap: int | None = None,
    introduced: Collection[str] = (),
    width: int = 1,
) -> ConsumersReport:
    """Look up at most `cap` identifiers **per story**; keep the hits outside `own_surfaces`, grouped
    by surface. `corpus` is the run's own surfaces (`run_corpus`): a hit outside
    it is dropped and counted (`outside_corpus`) - unless no hit at all names a corpus surface, which
    says the corpus and the store spell their surfaces differently, and nothing is dropped.

    `introduced` identifiers are named and not looked up; `design_cap` bounds the
    whole design after the per-story cap, taking one identifier per story in turn so no story is cut
    whole, and names what it cut (`truncated_design`); the search uses `search_term(identifier)`, each
    distinct term once (`calls`), `width` calls at a time; the report stays keyed by the identifier
    as written."""
    own = {surface_of(s) for s in own_surfaces} - {""}
    skip = set(introduced)
    truncated: list[str] = []
    kept: list[tuple[str, str]] = []
    per_story: dict[str, int] = {}
    for identifier, story in identifiers:
        if identifier in skip:
            continue
        if per_story.get(story, 0) >= max(0, cap):
            truncated.append(identifier)
            continue
        per_story[story] = per_story.get(story, 0) + 1
        kept.append((identifier, story))
    chosen = _within_design_cap(kept, design_cap)
    truncated_design = [i for i, _ in kept if i not in chosen]
    terms = {i: search_term(i) or i for i, _ in kept if i in chosen}
    answers = _search_all(list(dict.fromkeys(terms.values())), caller, width)
    consumers: dict[str, dict[str, list[str]]] = {}
    errors: dict[str, str] = {}
    inside = 0
    seen_surfaces: set[str] = set()
    for identifier, term in terms.items():
        text = answers[term]
        if text.startswith("error:"):
            errors[identifier] = text.removeprefix("error: raised: ")
            continue
        for component in dict.fromkeys(_COMPONENT_IDS.findall(text)):
            surface = surface_of(component)
            seen_surfaces.add(surface)
            if not surface or surface in own:
                inside += 1
                continue
            consumers.setdefault(surface, {}).setdefault(identifier, []).append(component)
    outside = 0
    known = {surface_of(s) for s in corpus or ()} - {""}
    if known & seen_surfaces:
        for surface in [s for s in consumers if s not in known]:
            outside += sum(len(components) for components in consumers.pop(surface).values())
    return ConsumersReport(
        looked_up=len(terms),
        truncated=truncated,
        consumers=dict(sorted(consumers.items())),
        inside_hits=inside,
        errors=errors,
        outside_corpus=outside,
        truncated_design=truncated_design,
        introduced=[i for i, _ in identifiers if i in skip],
        searched={i: t for i, t in terms.items() if t != i},
        calls=len(answers),
    )


def _within_design_cap(kept: Sequence[tuple[str, str]], design_cap: int | None) -> set[str]:
    """The identifiers of `kept` the design ceiling lets through: all of them without a ceiling or
    under it, else one per story in turn (story order, then each story's own order) up to it."""
    if design_cap is None or len(kept) <= design_cap:
        return {i for i, _ in kept}
    by_story: dict[str, list[str]] = {}
    for identifier, story in kept:
        by_story.setdefault(story, []).append(identifier)
    chosen: set[str] = set()
    depth = 0
    while len(chosen) < max(0, design_cap):
        row = [ids[depth] for ids in by_story.values() if depth < len(ids)]
        if not row:
            break
        chosen.update(row[: max(0, design_cap) - len(chosen)])
        depth += 1
    return chosen


def _search_all(terms: Sequence[str], caller: SearchCaller, width: int) -> dict[str, str]:
    """`term -> the caller's text` for every term, `width` calls at a time (serial at 1, in order). A
    caller that raises is that term's `error: raised: …` text, never the batch's."""

    def one(term: str) -> str:
        try:
            text = caller(term)
        except Exception as exc:  # noqa: BLE001 - one term's failure, isolated as its error
            return f"error: raised: {type(exc).__name__}: {exc}"
        return text if isinstance(text, str) else str(text)

    if width <= 1 or len(terms) <= 1:
        return {term: one(term) for term in terms}
    with ThreadPoolExecutor(max_workers=width, thread_name_prefix="consumers") as pool:
        return dict(zip(terms, pool.map(one, terms), strict=True))


def unaddressed_consumers(
    report: ConsumersReport, named_surfaces: Iterable[str]
) -> list[tuple[str, list[str]]]:
    """`(surface, identifiers)` for every consumer surface neither the design nor an in-scope term names."""
    named = {surface_of(s) for s in named_surfaces} - {""}
    return [
        (surface, sorted(by_identifier))
        for surface, by_identifier in report.consumers.items()
        if surface not in named
    ]


def render_consumers_page(report: ConsumersReport, identifiers: Sequence[tuple[str, str]]) -> str:
    """`shared/design/consumers.md`: one row per emitted identifier — the story that emits it, the
    consumer surfaces outside the design — then one section per surface with the components found.
    """
    lines = [
        "# Consumers by name",
        "",
        (
            "Every identifier the design says it emits (`emits`, and each `push` integration point's "
            "`api`), looked up with `search_code` across the estate; a surface outside the stories' own "
            "that mentions the identifier is a consumer the call graph cannot show. Found by name, never "
            "verified."
        ),
        "",
        "| Identifier | Story | Consumer surfaces |",
        "| --- | --- | --- |",
    ]
    for identifier, story in identifiers:
        if identifier in report.introduced:
            cell = "not looked up (introduced by this design)"
        elif identifier in report.truncated_design:
            cell = "not looked up (design ceiling reached)"
        elif identifier in report.truncated:
            cell = "not looked up (cap reached)"
        elif identifier in report.errors:
            cell = f"lookup failed: {report.errors[identifier]}"
        else:
            surfaces = sorted(s for s, by_id in report.consumers.items() if identifier in by_id)
            cell = ", ".join(surfaces) or "none outside the design"
            if identifier in report.searched:
                cell += f" - searched as `{report.searched[identifier]}`"
        lines.append(f"| {_cell(identifier)} | {_cell(story)} | {_cell(cell)} |")
    for surface, by_identifier in report.consumers.items():
        lines += ["", f"## {surface}", ""]
        for identifier, components in by_identifier.items():
            lines.append(f"- `{identifier}` → " + ", ".join(f"`{c}`" for c in components))
    lines += [
        "",
        (
            f"Looked up {report.looked_up} identifier(s); {len(report.truncated)} not looked up (cap); "
            f"{report.inside_hits} hit(s) inside the design's own surfaces dropped; "
            f"{report.outside_corpus} hit(s) outside the run's corpus dropped."
        ),
        (
            f"{report.calls} search call(s); {len(report.truncated_design)} not looked up (design "
            f"ceiling); {len(report.introduced)} introduced by this design, not looked up."
        ),
    ]
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "/")


def search_caller_for(tools: Iterable[Any]) -> SearchCaller | None:
    """The caller over the advertised `search_code` MCP tool, or `None` when none is advertised —
    `space_blast_radius.caller_for`'s shape: the tool object carries its `mcp_client`, the caller asks it
    for `search_code(query=<identifier>)` with `call_tool_sync` and joins the text blocks; an error
    status, an `isError` flag or an exception is `error: …` text. The caller
    also takes the space ids to name (`_SearchCode`), sent only when the tool advertises `space_ids`.
    """
    for candidate in tools:
        if getattr(candidate, "tool_name", getattr(candidate, "name", "")) != SEARCH_TOOL:
            continue
        client = getattr(candidate, "mcp_client", None)
        if client is None or not hasattr(client, "call_tool_sync"):
            continue

        return _SearchCode(client, SPACE_IDS_PARAM in advertised_parameters(candidate))
    return None


def advertised_parameters(tool: Any) -> set[str]:
    """The parameter names a tool's advertised input schema declares: the agent-facing
    `tool_spec["inputSchema"]["json"]["properties"]`, else the MCP tool's own `inputSchema`. Empty
    when neither can be read - the caller then sends nothing optional. Never raises."""
    try:
        spec = getattr(tool, "tool_spec", None)
        schema = ((spec or {}).get("inputSchema") or {}).get("json") if spec else None
        if not isinstance(schema, dict):
            schema = getattr(getattr(tool, "mcp_tool", None), "inputSchema", None)
        properties = schema.get("properties") if isinstance(schema, dict) else None
        return set(properties) if isinstance(properties, dict) else set()
    except Exception:  # noqa: BLE001 - an unreadable schema is "nothing advertised"
        return set()


class _SearchCode:
    """`search_caller_for`'s caller: `caller(identifier)` asks `search_code(query=identifier)`;
    `caller(identifier, space_ids)` names the spaces to read when the server advertises the
    parameter (`accepts_space_ids`) and is the plain call otherwise."""

    def __init__(self, client: Any, accepts_space_ids: bool) -> None:
        self._client = client
        self.accepts_space_ids = accepts_space_ids

    def __call__(self, identifier: str, space_ids: Sequence[str] = ()) -> str:
        arguments: dict[str, Any] = {"query": identifier}
        if space_ids and self.accepts_space_ids:
            arguments[SPACE_IDS_PARAM] = list(space_ids)
        try:
            result = self._client.call_tool_sync(
                f"consumers-{uuid.uuid4().hex[:12]}", SEARCH_TOOL, arguments
            )
        # One identifier's failure, isolated as error text (the caller_for pattern).
        except Exception as exc:  # noqa: BLE001
            return f"error: {type(exc).__name__}: {exc}"
        blocks = (
            result.get("content") if isinstance(result, dict) else getattr(result, "content", None)
        )
        text = "".join(
            str(b.get("text")) if isinstance(b, dict) else str(getattr(b, "text", ""))
            for b in (blocks or [])
            if (b.get("text") if isinstance(b, dict) else getattr(b, "text", None)) is not None
        )
        status = (
            result.get("status") if isinstance(result, dict) else getattr(result, "status", None)
        )
        is_error = (
            result.get("isError") if isinstance(result, dict) else getattr(result, "isError", False)
        )
        if status == "error" or is_error:
            return text if text.startswith("error:") else f"error: {text.strip() or 'server error'}"
        return text
