"""The corpus subcommands of the product CLI: `list-corpus`, `add-corpus`,
`show-corpus`, `check-corpus`, `refresh-corpus`, `remove-corpus`, `publish-corpus`,
`unpublish-corpus`.

`register` adds them to the parser of `autonomous-agent`; `dispatch` runs one. Every refusal is one
line on stderr and exit 2, before anything is written. What reads the store and the clock is a seam
(`Seams`), so the commands run in a test without a store.
"""

from __future__ import annotations

import argparse
import datetime
import os
import shlex
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import urlsplit

from autonomous_agent.corpus_registry import parents, probe, registry, sources
from autonomous_agent.corpus_registry.sources import SourceRefusal

COMMANDS: tuple[str, ...] = (
    "list-corpus",
    "add-corpus",
    "show-corpus",
    "check-corpus",
    "refresh-corpus",
    "remove-corpus",
    "publish-corpus",
    "unpublish-corpus",
)
LAYOUT_WORDS = {"multirepo": "many-repository", "mono": "mono"}
#: The layout of a launch on one repository: mono for a Maven repository, an estate of one else.
LAYOUT_OF_THE_REPOSITORY = "repository"


def built_in_lines() -> dict[str, str]:
    """One line per built-in corpus, the corpora registered in code first, in their order."""
    from autonomous_agent.harness import corpus

    lines: dict[str, str] = {}
    for name, built_in in corpus.REGISTRY.items():
        count = len(built_in.members) or 1
        noun = "repository" if count == 1 else "repositories"
        layout = LAYOUT_WORDS["mono" if built_in.kind == "mono" else "multirepo"]
        lines[name] = f"built-in {count:>4} {noun:<12} {built_in.toolchain:<7} {layout}"
    for name in registry.built_in_names():
        lines.setdefault(name, "built-in")
    return lines


EXIT_OK, EXIT_DRIFT, EXIT_REFUSED = 0, 1, 2


class Refusal(Exception):
    """The command cannot go on; the message is the one line the operator reads."""


@dataclass
class Seams:
    """What a command reads from outside the process."""

    read_hyperspaces: Callable[[], list[dict[str, Any]]]
    list_spaces: Callable[[], list[dict[str, Any]]]
    now: Callable[[], str]
    lorekeeper_python: Callable[[], str] = lambda: ""


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_seams(env: Mapping[str, str] | None = None) -> Seams:
    """The real store: the hyperspace snippet under `lorekeeper_python` and the store server's
    `list_repositories`. The settings are read on first use, so a command that needs no store
    (`show-corpus`, `remove-corpus`) needs no configuration either."""
    cache: dict[str, Any] = {}

    def settings() -> Any:
        if "settings" not in cache:
            from autonomous_agent.config import Settings

            try:
                cache["settings"] = Settings.from_env(env)
            except ValueError as error:
                raise Refusal(f"the store is not configured: {str(error)[:300]}") from None
        return cache["settings"]

    def read_hyperspaces() -> list[dict[str, Any]]:
        return sources.read_hyperspaces(str(settings().lorekeeper_python), env)

    def list_spaces() -> list[dict[str, Any]]:
        from autonomous_agent.grounding.lorekeeper import lorekeeper_client

        client = lorekeeper_client(settings(), env)
        with client:
            return sources.list_spaces(client)

    def python() -> str:
        try:
            return str(settings().lorekeeper_python)
        except Refusal:
            return ""

    return Seams(
        read_hyperspaces=read_hyperspaces,
        list_spaces=list_spaces,
        now=_now,
        lorekeeper_python=python,
    )


def register(sub: Any) -> None:
    """Add the corpus subcommands to the `autonomous-agent` parser's subparsers."""
    sub.add_parser("list-corpus", help="what the store offers and what is registered")
    add = sub.add_parser(
        "add-corpus", help="register a corpus from hyperspaces of the store, or from one space"
    )
    add.add_argument("name", nargs="?", default=None, help="needed with two or more --hyperspace")
    add.add_argument("--hyperspace", action="append", default=[], metavar="ID")
    add.add_argument("--space", action="append", default=[], metavar="SPACE_ID")
    add.add_argument("--url-base", default="", metavar="URL")
    add.add_argument("--layout", choices=sorted(LAYOUT_WORDS), default=None)
    add.add_argument("--replace", action="store_true")
    add.add_argument(
        "--parent-pom",
        action="append",
        default=[],
        metavar="FILE",
        help="a parent POM the corpus's Maven repositories name by a path outside themselves",
    )
    for command, text in (
        ("show-corpus", "the repositories of a registered corpus"),
        ("check-corpus", "compare a registration with the store (exit 1 on a difference)"),
        ("refresh-corpus", "rewrite a registration's pins and membership from the store"),
        ("remove-corpus", "delete a registration and its clone cache"),
        ("publish-corpus", "ship a registered corpus's pinned clones to AgentCore"),
        ("unpublish-corpus", "remove a published corpus from AgentCore's shared mount"),
    ):
        parser = sub.add_parser(command, help=text)
        parser.add_argument("name")
        if command == "remove-corpus":
            parser.add_argument(
                "--keep-cache",
                action="store_true",
                help="leave the corpus's clones and layout directories in the corpus cache",
            )
        if command == "refresh-corpus":
            parser.add_argument(
                "--layout",
                choices=["mono"],
                default=None,
                help="re-register an estate of one Maven repository as a mono corpus, at its pins",
            )
            parser.add_argument(
                "--parent-pom",
                action="append",
                default=[],
                metavar="FILE",
                help="a parent POM the corpus's Maven repositories name by a path outside themselves",
            )


def _host(url: str) -> str:
    if "://" in url:
        parts = urlsplit(url)
        org = parts.path.strip("/").split("/")[0] if parts.path.strip("/").count("/") else ""
        return f"{parts.hostname or ''}/{org}".rstrip("/")
    return url.split(":", 1)[0].rsplit("@", 1)[-1]


def _hosts(members: Sequence[Mapping[str, Any]]) -> str:
    hosts = sorted({_host(str(row["clone_url"])) for row in members})
    return ", ".join(hosts[:3]) + (f", +{len(hosts) - 3}" if len(hosts) > 3 else "")


def _elapsed(seconds: float) -> str:
    total = round(seconds)
    if total < 60:
        return f"{total} s"
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def _repositories(count: int) -> str:
    return f"{count} repository" if count == 1 else f"{count} repositories"


def corpus_toolchain(toolchains: Mapping[str, str]) -> str:
    """The majority among repositories that have a toolchain (tie -> maven); `none` without any."""
    counts = Counter(t for t in toolchains.values() if t != "none")
    if not counts:
        return "none"
    return "node" if counts["node"] > counts["maven"] else "maven"


def _toolchains_line(toolchains: Mapping[str, str]) -> str:
    counts = Counter(toolchains.values())
    parts = [f"{counts[t]} {t}" for t in ("maven", "node") if counts[t]]
    without = sorted(name for name, t in toolchains.items() if t == "none")
    if without:
        shown = ", ".join(without[:5]) + ("…" if len(without) > 5 else "")
        parts.append(f"{len(without)} without ({shown})")
    return "toolchains: " + ", ".join(parts)


def _source_rule(hyperspaces: Sequence[str], spaces: Sequence[str], name: str | None) -> None:
    if not hyperspaces and not spaces:
        raise Refusal(
            "name the source: --hyperspace <id> (one or more) or --space <space id> (exactly one)"
        )
    if hyperspaces and spaces:
        raise Refusal(
            "--hyperspace and --space are not combined: a corpus is whole hyperspaces or one space"
        )
    if len(spaces) > 1:
        raise Refusal("--space is given once: a corpus of one space (several spaces: a hyperspace)")
    for index, identifier in enumerate(hyperspaces):
        if identifier in hyperspaces[:index]:
            raise Refusal(f"--hyperspace {identifier} is named twice")
    if len(hyperspaces) > 1 and not name:
        options = " ".join(f"--hyperspace {identifier}" for identifier in hyperspaces)
        raise Refusal(
            f"a corpus of {len(hyperspaces)} hyperspaces needs a name: add-corpus <name> {options}"
        )


def _members(
    kind: str, ids: Sequence[str], url_base: str, seams: Seams, out: TextIO | None
) -> tuple[list[dict[str, str]], list[str]]:
    spaces = seams.list_spaces()
    if kind == "space":
        return sources.member_of_space(ids[0], spaces, url_base)
    hyperspaces = seams.read_hyperspaces()
    members, notes = sources.members_of_hyperspaces(ids, hyperspaces, spaces, url_base)
    if out is not None:
        for identifier in ids:
            count = sum(1 for row in members if row.get("hyperspace") == identifier)
            noun = "space" if count == 1 else "spaces"
            print(f"hyperspace {identifier}: {count} {noun}", file=out)
    return members, notes


def _access(members: Sequence[Mapping[str, Any]], out: TextIO) -> None:
    unreachable = []
    for row in members:
        line = probe.reachable(str(row["clone_url"]))
        if line is not None:
            unreachable.append(f"{row['name']}: {line}")
    if unreachable:
        raise Refusal(
            f"{len(unreachable)} of {len(members)} repositories cannot be reached with this "
            f"machine's git credentials - {'; '.join(unreachable)}"
        )
    print(f"access: {len(members)}/{len(members)} reachable ({_hosts(members)})", file=out)


def _fetch(
    name: str, members: list[dict[str, str]], env: Mapping[str, str] | None, mono: bool, out: TextIO
) -> dict[str, str]:
    root = probe.corpus_root(name, env)
    # The cache directory is this tool's: a layout change starts it afresh.
    if root.exists() and ((root / ".git").exists() != mono):
        shutil.rmtree(root)
    result = probe.fetch_members(name, members, env, mono=mono, progress=out)
    if result.failures:
        raise Refusal(
            f"{len(result.failures)} of {len(members)} repositories could not be fetched at "
            f"their pins - {'; '.join(f'{repo}: {line}' for repo, line in result.failures)}"
        )
    print(
        f"fetch: {_repositories(len(members))} at "
        f"{'its pin' if len(members) == 1 else 'their pins'} in {_elapsed(result.elapsed_s)}",
        file=out,
    )
    if result.fallbacks:
        print(
            f"fetch: {len(result.fallbacks)} fetched through the branch (the server refused a "
            f"commit id): {', '.join(sorted(result.fallbacks)[:5])}",
            file=out,
        )
    for row in members:
        row["toolchain"] = result.toolchains[row["name"]]
    print(_toolchains_line(result.toolchains), file=out)
    return result.toolchains


def _carry_parents(
    name: str,
    members: Sequence[Mapping[str, str]],
    env: Mapping[str, str] | None,
    mono: bool,
    given: Sequence[str] | None,
    out: TextIO,
) -> None:
    """Keep in the corpus the parent POMs its Maven repositories name by a path outside
    themselves (`parents.collect`) and say what was kept and what was found nowhere. A mono corpus
    is one tree and carries none."""
    if mono:
        return
    index = parents.collect(probe.corpus_root(name, env), members, [Path(p) for p in given or ()])
    kept = sorted(index["files"])
    if kept:
        noun = "parent POM" if len(kept) == 1 else "parent POMs"
        print(f"gate: {len(kept)} {noun} kept with the corpus ({', '.join(kept)})", file=out)
    line = parents.unresolved_line(index)
    if line:
        print(line, file=out)


def _sources_word(kind: str, ids: Sequence[str]) -> str:
    return f"{kind if len(ids) == 1 else kind + 's'} {', '.join(ids)}"


def _registered_line(document: Mapping[str, Any]) -> str:
    kind, ids = document["source_kind"], document["source_ids"]
    typed = document["name_source"] == "typed"
    source = _sources_word(kind, ids) if typed or len(ids) > 1 else kind
    return (
        f"registered {document['name']} ({source}): {_repositories(len(document['members']))}, "
        f"{LAYOUT_WORDS[document['layout']]}, toolchain {document['toolchain']}"
    )


def _document(
    name: str,
    name_source: str,
    kind: str,
    ids: Sequence[str],
    url_base: str,
    mono: bool,
    members: list[dict[str, str]],
    toolchains: Mapping[str, str],
    seams: Seams,
) -> dict[str, Any]:
    return {
        "schema": registry.SCHEMA,
        "name": name,
        "source_kind": kind,
        "source_ids": list(ids),
        "name_source": name_source,
        "kind": "mono" if mono else "polyrepo",
        "layout": "mono" if mono else "multirepo",
        "toolchain": corpus_toolchain(toolchains),
        "url_base": url_base,
        "generated_at": seams.now(),
        "source": f"{_sources_word(kind, ids)} of the store (hyperspace record and list_repositories)",
        "members": members,
    }


def _mono_rule(mono: bool, members: Sequence[Mapping[str, str]]) -> None:
    if mono and members[0]["toolchain"] != "maven":
        raise Refusal(
            f"--layout mono holds for a Maven repository; {members[0]['name']} is "
            f"{members[0]['toolchain']} - register it without --layout (an estate of one)"
        )


def add_corpus(
    args: Any, env: Mapping[str, str] | None, seams: Seams, out: TextIO, *, hint: bool = True
) -> int:
    """Register a corpus; `hint` prints the launch command to run next."""
    hyperspaces, spaces = list(args.hyperspace), list(args.space)
    _source_rule(hyperspaces, spaces, args.name)
    kind = "space" if spaces else "hyperspace"
    ids = spaces or hyperspaces
    if args.name is not None:
        refusal = registry.typed_name_refusal(args.name)
        if refusal:
            raise Refusal(refusal)
    name = args.name if args.name is not None else ids[0]
    refusal = registry.name_refusal(name, env, kind, ids, replace=args.replace) or occupied_refusal(
        name, env
    )
    if refusal:
        raise Refusal(refusal)
    mono = args.layout == "mono"
    if mono and kind != "space":
        raise Refusal("--layout mono holds for a --space corpus (one Maven repository) only")
    members, notes = _members(kind, ids, args.url_base, seams, out)
    for note in notes:
        print(note, file=out)
    _access(members, out)
    toolchains = _fetch(name, members, env, mono, out)
    if args.layout == LAYOUT_OF_THE_REPOSITORY and len(members) == 1:
        # One repository is laid out as what it is: a Maven repository as a mono corpus.
        mono = members[0]["toolchain"] == "maven"
        if mono:
            toolchains = _fetch(name, members, env, mono, out)
    _mono_rule(mono, members)
    _carry_parents(name, members, env, mono, getattr(args, "parent_pom", None), out)
    document = _document(
        name,
        "typed" if args.name is not None else "id",
        kind,
        ids,
        args.url_base,
        mono,
        members,
        toolchains,
        seams,
    )
    path = registry.write(document, env)
    if document["toolchain"] == "none":
        print(
            "warning: no repository has a Node or Maven toolchain - a launch on this corpus "
            "needs the gate switched off (--no-gate)",
            file=out,
        )
    print(_registered_line(document), file=out)
    print(f"  {path}", file=out)
    if hint:
        print(
            f"next: ./.venv/bin/python local_arm_run.py -B --corpus {shlex.quote(name)} "
            '--prompt "<your prompt>" --dry-run',
            file=out,
        )
    return EXIT_OK


def launch_source(
    corpus: str | None, hyperspaces: Sequence[str], spaces: Sequence[str]
) -> tuple[str, str] | None:
    """`(kind, id)` of the store source a launch names with `--hyperspace` or `--space`, or `None`
    when it names none. `Refusal` when `--corpus`, `--hyperspace` and `--space` are combined or one
    of the last two is given twice."""
    if len(hyperspaces) > 1:
        options = " ".join(f"--hyperspace {identifier}" for identifier in hyperspaces)
        raise Refusal(
            "--hyperspace is given once on a launch; a corpus of several hyperspaces is "
            f"registered first: add-corpus <name> {options}, then --corpus <name>"
        )
    if len(spaces) > 1:
        raise Refusal("--space is given once: a corpus of one space (several spaces: a hyperspace)")
    given = [
        option
        for option, value in (
            ("--corpus", corpus),
            ("--hyperspace", hyperspaces),
            ("--space", spaces),
        )
        if value
    ]
    if len(given) > 1:
        raise Refusal(f"{' and '.join(given)} are not combined: a launch names one corpus")
    if hyperspaces:
        return "hyperspace", hyperspaces[0]
    if spaces:
        return "space", spaces[0]
    return None


def registered_from(kind: str, identifier: str, env: Mapping[str, str] | None) -> list[str]:
    """The registered names whose source is exactly this hyperspace or space."""
    names = []
    for name in registry.registered_names(env):
        try:
            document = registry.load(name, env)
        except KeyError, ValueError:
            continue
        if document["source_kind"] == kind and list(document["source_ids"]) == [identifier]:
            names.append(name)
    return names


def occupied_refusal(name: str, env: Mapping[str, str] | None) -> str:
    """Why the corpus cache cannot hold a new corpus `name`, or `""`: a directory the corpus would
    own is already there and no registration of that name owns it. A corpus is fetched into, and
    removed with, its directories, so one that is another's must never become its own."""
    if name in registry.registered_names(env):
        return ""
    cache = probe.corpus_dir(env)
    held = [d for d in probe.corpus_directories(name) if (cache / d).exists()]
    if not held:
        return ""
    return (
        f"the corpus cache already holds {', '.join(held)} ({cache}), which no registration "
        f"named {name} owns; give the registration another name"
    )


def _only_space(identifier: str, seams: Seams) -> str:
    """The space id of the one space the hyperspace `identifier` holds, as the store lists it;
    `""` when it holds none, several, or one the store does not list exactly once."""
    record = next((h for h in seams.read_hyperspaces() if str(h.get("id")) == identifier), None)
    listed = [str(s) for s in (record or {}).get("space_ids") or []]
    if len(listed) != 1:
        return ""
    ids = [str(row.get("space_id") or "") for row in seams.list_spaces()]
    matches = [s for s in ids if s == listed[0]] or [
        s for s in ids if s.startswith(f"{listed[0]}@")
    ]
    return matches[0] if len(matches) == 1 else ""


def launch_corpus(
    kind: str,
    identifier: str,
    env: Mapping[str, str] | None,
    seams: Seams,
    out: TextIO,
    *,
    url_base: str = "",
) -> str:
    """The name of the corpus a launch on `--hyperspace <id>` or `--space <id>` runs on: the
    registration of exactly that source when there is one, else one made now as `add-corpus`
    makes it. The name is the id; an id that cannot be a name of its own (a built-in corpus, a
    name registered from another source) is registered as `<id>-<kind>`. A hyperspace of one space
    is launched as that space, and one repository is a mono corpus when it is a Maven repository."""
    derived = f"{identifier}-{kind}"
    existing = registered_from(kind, identifier, env)
    for name in (identifier, derived, *existing):
        if name in existing:
            return name
    if kind == "hyperspace":
        only = _only_space(identifier, seams)
        if only:
            # A hyperspace of one space is that repository.
            return launch_corpus("space", only, env, seams, out, url_base=url_base)
    name = identifier
    if registry.name_refusal(name, env, kind, [identifier]) or occupied_refusal(name, env):
        name = derived
        refusal = (
            registry.typed_name_refusal(name)
            or registry.name_refusal(name, env, kind, [identifier])
            or occupied_refusal(name, env)
        )
        if refusal:
            raise Refusal(
                f"the {kind} {identifier} can be registered neither as {identifier} nor as "
                f"{derived}; register it under a name of yours: add-corpus <name> --{kind} "
                f"{identifier}, then launch with --corpus <name>"
            )
    args = argparse.Namespace(
        name=None if name == identifier else name,
        hyperspace=[identifier] if kind == "hyperspace" else [],
        space=[identifier] if kind == "space" else [],
        url_base=url_base,
        layout=LAYOUT_OF_THE_REPOSITORY if kind == "space" else None,
        replace=False,
    )
    add_corpus(args, env, seams, out, hint=False)
    if name != identifier:
        print(f"registered as {name}: {identifier} is taken by another corpus", file=out)
    return name


def _load(name: str, env: Mapping[str, str] | None) -> dict[str, Any]:
    try:
        return registry.load(name, env)
    except KeyError:
        known = ", ".join(registry.registered_names(env)) or "none"
        raise Refusal(
            f"no registered corpus {name} (registered: {known}); "
            "register one: add-corpus --hyperspace <id> | --space <space id>"
        ) from None
    except ValueError as error:
        raise Refusal(str(error)) from None


def list_corpus(args: Any, env: Mapping[str, str] | None, seams: Seams, out: TextIO) -> int:
    try:
        hyperspaces = seams.read_hyperspaces()
        spaces = {str(row.get("space_id")): row for row in seams.list_spaces()}
    except (SourceRefusal, Refusal) as refusal:
        print(f"store: not read - {refusal}", file=out)
    else:
        print(f"store (lorekeeper_python = {seams.lorekeeper_python() or 'not set'})", file=out)
        width = max([len("hyperspace"), *(len(str(h["id"])) for h in hyperspaces)])
        print(f"  {'hyperspace':<{width}}  spaces  remote  local path", file=out)
        member_ids: set[str] = set()
        for row in sorted(hyperspaces, key=lambda h: str(h["id"])):
            ids = [str(s) for s in row.get("space_ids") or []]
            member_ids.update(ids)
            remote = sum(
                1 for s in ids if sources.is_remote(str(spaces.get(s, {}).get("repo_url") or ""))
            )
            print(
                f"  {row['id']!s:<{width}}  {len(ids):>6}  {remote:>6}  {len(ids) - remote:>10}",
                file=out,
            )
        outside = sorted(s for s in spaces if s not in member_ids)
        if outside:
            shown = ", ".join(outside[:5]) + ("…" if len(outside) > 5 else "")
            print(
                f"  spaces in no hyperspace: {len(outside)} ({shown}) - add-corpus --space",
                file=out,
            )
    print("corpora", file=out)
    names = registry.registered_names(env)
    built_ins = built_in_lines()
    width = max((len(n) for n in (*built_ins, *names)), default=0)
    for built_in, line in built_ins.items():
        print(f"  {built_in:<{width}}  {line}", file=out)
    for name in names:
        try:
            document = registry.load(name, env)
        except (KeyError, ValueError) as error:
            print(f"  {name:<{width}}  registered  unreadable: {error}", file=out)
            continue
        print(
            f"  {name:<{width}}  registered  {_repositories(len(document['members']))} "
            f"{document['toolchain']}  {LAYOUT_WORDS[document['layout']]}  "
            f"({_sources_word(document['source_kind'], document['source_ids'])})",
            file=out,
        )
    if not names:
        print("  (none registered - add-corpus --hyperspace <id> | --space <space id>)", file=out)
    return EXIT_OK


def show_corpus(args: Any, env: Mapping[str, str] | None, seams: Seams, out: TextIO) -> int:
    document = _load(args.name, env)
    print(
        f"{document['name']}: {_sources_word(document['source_kind'], document['source_ids'])}, "
        f"{_repositories(len(document['members']))}, {LAYOUT_WORDS[document['layout']]}, "
        f"toolchain {document['toolchain']}, registered {document['generated_at']}, "
        f"digest {registry.digest(document)}",
        file=out,
    )
    rows = document["members"]
    width = max(len("repository"), *(len(r["name"]) for r in rows))
    branch = max(len("branch"), *(len(r["branch"]) for r in rows))
    print(
        f"  {'repository':<{width}}  {'branch':<{branch}}  pin           toolchain  host", file=out
    )
    for row in rows:
        print(
            f"  {row['name']:<{width}}  {row['branch']:<{branch}}  {row['pinned_sha'][:12]}  "
            f"{row['toolchain']:<9}  {_host(registry.without_userinfo(row['clone_url']))}",
            file=out,
        )
    return EXIT_OK


def _drift(
    document: Mapping[str, Any], fresh: Sequence[Mapping[str, str]]
) -> tuple[list[str], list[str], list[str]]:
    """`(moved, added, removed)` lines of the store's reading against the registration."""
    old = {row["space_id"]: row for row in document["members"]}
    new = {row["space_id"]: row for row in fresh}
    moved = [
        f"moved: {new[s]['name']} {old[s]['pinned_sha'][:12]} -> {new[s]['pinned_sha'][:12]}"
        for s in sorted(old)
        if s in new and new[s]["pinned_sha"] != old[s]["pinned_sha"]
    ]
    added = [f"added: {new[s]['name']} ({s})" for s in sorted(new) if s not in old]
    removed = [f"removed: {old[s]['name']} ({s})" for s in sorted(old) if s not in new]
    return moved, added, removed


def _fresh(document: Mapping[str, Any], seams: Seams) -> list[dict[str, str]]:
    members, _ = _members(
        document["source_kind"], document["source_ids"], document["url_base"], seams, None
    )
    return members


def check_corpus(args: Any, env: Mapping[str, str] | None, seams: Seams, out: TextIO) -> int:
    document = _load(args.name, env)
    moved, added, removed = _drift(document, _fresh(document, seams))
    if not (moved or added or removed):
        print(f"{document['name']}: in step with the store", file=out)
        return EXIT_OK
    for line in (*moved, *added, *removed):
        print(line, file=out)
    print(
        f"{document['name']}: {len(moved)} moved, {len(added)} added, {len(removed)} removed - "
        f"refresh-corpus {shlex.quote(document['name'])}",
        file=out,
    )
    return EXIT_DRIFT


def _mono_offered(document: Mapping[str, Any]) -> bool:
    """Whether the registration is an estate of one Maven repository the mono layout holds for."""
    members = document["members"]
    return (
        document["layout"] != "mono"
        and document["source_kind"] == "space"
        and len(members) == 1
        and members[0]["toolchain"] == "maven"
    )


def _refresh_as_mono(
    document: Mapping[str, Any], env: Mapping[str, str] | None, seams: Seams, out: TextIO
) -> int:
    """Re-register an estate of one Maven repository as a mono corpus: same source, name and
    pins, the cache directory rebuilt in the mono layout."""
    name = document["name"]
    if document["layout"] == "mono":
        print(f"{name}: already a mono corpus", file=out)
        return EXIT_OK
    if not _mono_offered(document):
        raise Refusal(
            f"--layout mono holds for a registration of one Maven repository made from a space; "
            f"{name} is {_repositories(len(document['members']))} from a "
            f"{document['source_kind']}, toolchain {document['toolchain']}"
        )
    members = [dict(row) for row in document["members"]]
    toolchains = _fetch(name, members, env, True, out)
    _mono_rule(True, members)
    renewed = {
        **document,
        "kind": "mono",
        "layout": "mono",
        "toolchain": corpus_toolchain(toolchains),
        "generated_at": seams.now(),
        "members": members,
    }
    path = registry.write(renewed, env)
    print(f"re-registered {name} as mono: 1 repository at its registered pin", file=out)
    print(f"  {path}", file=out)
    return EXIT_OK


def refresh_corpus(args: Any, env: Mapping[str, str] | None, seams: Seams, out: TextIO) -> int:
    document = _load(args.name, env)
    if getattr(args, "layout", None) == "mono":
        return _refresh_as_mono(document, env, seams, out)
    fresh = _fresh(document, seams)
    moved, added, removed = _drift(document, fresh)
    mono = document["layout"] == "mono"
    _access(fresh, out)
    toolchains = _fetch(document["name"], fresh, env, mono, out)
    _mono_rule(mono, fresh)
    _carry_parents(document["name"], fresh, env, mono, getattr(args, "parent_pom", None), out)
    renewed = {
        **document,
        "toolchain": corpus_toolchain(toolchains),
        "generated_at": seams.now(),
        "members": fresh,
    }
    path = registry.write(renewed, env)
    print(
        f"refreshed {document['name']}: {len(moved)} moved, {len(added)} added, "
        f"{len(removed)} removed; {_repositories(len(fresh))}",
        file=out,
    )
    print(f"  {path}", file=out)
    if _mono_offered(renewed):
        print(
            f"{document['name']} is one Maven repository registered as an estate of one: "
            f"refresh-corpus {shlex.quote(document['name'])} --layout mono re-registers it as "
            "a mono corpus; without the option the layout stays",
            file=out,
        )
    return EXIT_OK


def remove_corpus(args: Any, env: Mapping[str, str] | None, seams: Seams, out: TextIO) -> int:
    try:
        path = registry.remove(args.name, env)
    except KeyError:
        known = ", ".join(registry.registered_names(env)) or "none"
        raise Refusal(f"no registered corpus {args.name} (registered: {known})") from None
    registry.clear_published(args.name, env)
    print(f"removed {args.name}: {path}", file=out)
    if getattr(args, "keep_cache", False):
        print(f"  cache left in place: {probe.corpus_root(args.name, env)}", file=out)
        return EXIT_OK
    removed, left = probe.remove_corpus_directories(
        probe.corpus_dir(env), args.name, others=registry.registered_names(env)
    )
    for directory in removed:
        print(f"  removed cache: {directory}", file=out)
    for directory in left:
        print(f"  left in place (not this corpus's own directory): {directory}", file=out)
    if not removed and not left:
        print("  no cache to remove", file=out)
    return EXIT_OK


def publish_corpus(args: Any, env: Mapping[str, str] | None, seams: Seams, out: TextIO) -> int:
    """Ship the corpus's pinned clones to the shared mount through the orchestrator, for
    repositories AgentCore cannot fetch itself."""
    document = _load(args.name, env)
    # Imported here, never at module level: the product reaches `extensions` only inside a function.
    from extensions.agentcore import corpus_publish

    try:
        return int(corpus_publish.publish(document, os.environ if env is None else env, out=out))
    except corpus_publish.PublishRefusal as refusal:
        raise Refusal(str(refusal)) from None


def unpublish_corpus(args: Any, env: Mapping[str, str] | None, seams: Seams, out: TextIO) -> int:
    """Remove a published corpus from the shared mount through the orchestrator. The operator's
    own registration and cache are not touched."""
    from extensions.agentcore import corpus_publish

    try:
        code = int(corpus_publish.unpublish(args.name, os.environ if env is None else env, out=out))
    except corpus_publish.PublishRefusal as refusal:
        raise Refusal(str(refusal)) from None
    registry.clear_published(args.name, env)
    return code


_HANDLERS: dict[str, Callable[[Any, Mapping[str, str] | None, Seams, TextIO], int]] = {
    "list-corpus": list_corpus,
    "add-corpus": add_corpus,
    "show-corpus": show_corpus,
    "check-corpus": check_corpus,
    "refresh-corpus": refresh_corpus,
    "remove-corpus": remove_corpus,
    "publish-corpus": publish_corpus,
    "unpublish-corpus": unpublish_corpus,
}


def dispatch(
    args: argparse.Namespace,
    env: Mapping[str, str] | None = None,
    *,
    seams: Seams | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """Run the corpus subcommand `args.command`; a refusal is one stderr line and exit 2."""
    stdout = sys.stdout if out is None else out
    stderr = sys.stderr if err is None else err
    try:
        return _HANDLERS[args.command](args, env, seams or default_seams(env), stdout)
    except (Refusal, SourceRefusal) as refusal:
        line = " ".join(str(refusal).split())
        print(f"{args.command}: {registry.without_userinfo(line)}", file=stderr)
        return EXIT_REFUSED
