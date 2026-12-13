"""The registration document of a corpus and the directory that holds one per corpus.

The document is JSON, schema 1: the corpus name (exact, as typed or as the store spells the single
hyperspace or space it was read from), where it came from, its layout, and one member per
repository with its clone URL (never with userinfo), branch, pinned commit and toolchain. The file
name is derived from the name (`file_name`), the `name` key inside is what resolves.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from autonomous_agent import project_config

SCHEMA = 1
#: Names kept beside the corpora registered in code; a registration can never take one of these.
BUILT_IN_NAMES: tuple[str, ...] = ()
#: The environment variable that names the registry directory, before the project file.
REGISTRY_DIR_ENV = "AA_CORPUS_REGISTRY_DIR"
SOURCE_KINDS = ("hyperspace", "space")
NAME_SOURCES = ("id", "typed")
KINDS = ("polyrepo", "mono")
LAYOUTS = ("multirepo", "mono")
TOOLCHAINS = ("node", "maven", "none")
URL_SOURCES = ("store", "url-base", "local")
SUFFIX = ".json"
TYPED_NAME_CHARACTERS = "A-Z a-z 0-9 . _ - @"
TYPED_NAME_MAX = 64

_TYPED_NAME = re.compile(r"[A-Za-z0-9_@][A-Za-z0-9._@-]{0,63}")
_SAFE_BYTES = frozenset(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-")
_SHA = re.compile(r"[0-9a-f]{40}")
_USERINFO = re.compile(r"(?<=://)[^/@\s]+@")

_TOP_KEYS: tuple[tuple[str, type], ...] = (
    ("schema", int),
    ("name", str),
    ("source_kind", str),
    ("source_ids", list),
    ("name_source", str),
    ("kind", str),
    ("layout", str),
    ("toolchain", str),
    ("url_base", str),
    ("generated_at", str),
    ("source", str),
    ("members", list),
)
_MEMBER_KEYS = ("name", "space_id", "clone_url", "url_source", "branch", "pinned_sha", "kind")


def built_in_names() -> tuple[str, ...]:
    """The names a registration can never take, sorted: the corpora registered in code with the
    harness, and `BUILT_IN_NAMES`. Read when called, so a corpus registered later counts."""
    from autonomous_agent.harness import corpus

    return tuple(sorted({*BUILT_IN_NAMES, *corpus.REGISTRY}))


def without_userinfo(text: str) -> str:
    """`text` with any `user:secret@` of a URL removed - what a message or a stored URL may hold."""
    return _USERINFO.sub("", text)


def has_userinfo(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return bool(parts.scheme in ("http", "https") and (parts.username or parts.password))


def dir_name(name: str) -> str:
    """The derived, file-system-safe name of a corpus: every byte outside `A-Z a-z 0-9 . _ -`, and
    a leading `.`, written `%XX`. Reversible (`name_of`) and case-preserving."""
    out: list[str] = []
    for index, byte in enumerate(name.encode("utf-8")):
        if byte in _SAFE_BYTES and not (index == 0 and byte == 0x2E):
            out.append(chr(byte))
        else:
            out.append(f"%{byte:02X}")
    return "".join(out)


def file_name(name: str) -> str:
    return dir_name(name) + SUFFIX


def name_of(derived: str) -> str:
    """The corpus name a derived file (or directory) name stands for."""
    stem = derived.removesuffix(SUFFIX)
    raw = bytearray()
    index = 0
    while index < len(stem):
        if stem[index] == "%" and len(stem) >= index + 3:
            raw.append(int(stem[index + 1 : index + 3], 16))
            index += 3
        else:
            raw.extend(stem[index].encode("utf-8"))
            index += 1
    return raw.decode("utf-8")


def registry_dir(env: Mapping[str, str] | None = None) -> Path:
    """Where the registrations live: `AA_CORPUS_REGISTRY_DIR`, else `[harness] corpus_registry_dir`
    of the project file under the operator's overlay, in the scope of the backend the environment
    names (`[agentcore.harness]` on the shared file system)."""
    environ = os.environ if env is None else env
    chosen = environ.get(REGISTRY_DIR_ENV)
    if not chosen:
        backend = environ.get("AA_AGENT_BACKEND")
        scope = (
            project_config.environment_for(backend) if backend in ("docker", "agentcore") else None
        )
        document = project_config.resolve(project_config.merged(env), scope)
        try:
            chosen = str(project_config.lookup(document, "harness.corpus_registry_dir"))
        except KeyError:
            chosen = str(project_config.default("harness.corpus_registry_dir", scope))
    home = environ.get("HOME")
    if chosen.startswith("~/") and home:
        return Path(home) / chosen[2:]
    return Path(chosen).expanduser()


def typed_name_refusal(name: str) -> str:
    """Why a name the operator typed cannot be a corpus name, or `""`."""
    if _TYPED_NAME.fullmatch(name):
        return ""
    return (
        f"a corpus name is 1-{TYPED_NAME_MAX} characters of {TYPED_NAME_CHARACTERS}, "
        f"not starting with '.' or '-': {name!r}"
    )


def _sources_phrase(kind: str, ids: Sequence[str]) -> str:
    noun = kind if len(ids) == 1 else f"{kind}s"
    return f"the {noun} {', '.join(ids)}"


def _source_options(kind: str, ids: Sequence[str]) -> str:
    return " ".join(f"--{kind} {identifier}" for identifier in ids)


def name_refusal(
    name: str,
    env: Mapping[str, str] | None,
    source_kind: str,
    source_ids: Sequence[str],
    *,
    replace: bool = False,
) -> str:
    """Why `name` cannot be registered from these sources, or `""`: empty, a control character, a
    built-in corpus, or already registered (unless `replace`). Each clash names the way out."""
    if not name or any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        return f"a corpus name is not empty and holds no control character: {name!r}"
    options = _source_options(source_kind, source_ids)
    if name in built_in_names():
        return (
            f"{name!r} is a built-in corpus; give the registration another name: "
            f"add-corpus <name> {options}"
        )
    if replace:
        return ""
    try:
        existing = load(name, env)
    except KeyError:
        clash = _case_clash(name, env)
        if clash:
            return (
                f"{name} differs only in case from the registered corpus {clash}; "
                f"give another name (add-corpus <name> {options})"
            )
        return ""
    except ValueError:
        return ""
    registered = _sources_phrase(
        str(existing.get("source_kind", "")), [str(i) for i in existing.get("source_ids", [])]
    )
    return (
        f"{name} is already registered from {registered}; give another name "
        f"(add-corpus <name> {options}), or --replace"
    )


def _case_clash(name: str, env: Mapping[str, str] | None) -> str:
    for other in registered_names(env):
        if other != name and other.casefold() == name.casefold():
            return other
    return ""


def validate(document: Any) -> list[str]:
    """Every reason `document` is not a registration, each naming its key; `[]` when it is one."""
    if not isinstance(document, Mapping):
        return ["the registration is not a JSON object"]
    findings: list[str] = []
    for key, kind in _TOP_KEYS:
        if key not in document:
            findings.append(f"{key}: missing")
        elif not isinstance(document[key], kind) or isinstance(document[key], bool):
            findings.append(f"{key}: not {kind.__name__}")
    if findings:
        return findings
    if document["schema"] != SCHEMA:
        findings.append(f"schema: {document['schema']!r}, expected {SCHEMA}")
    name = document["name"]
    if not name or any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        findings.append("name: empty or holds a control character")
    if name in built_in_names():
        findings.append(f"name: {name!r} is a built-in corpus")
    for key, allowed in (
        ("source_kind", SOURCE_KINDS),
        ("name_source", NAME_SOURCES),
        ("kind", KINDS),
        ("layout", LAYOUTS),
        ("toolchain", TOOLCHAINS),
    ):
        if document[key] not in allowed:
            findings.append(f"{key}: {document[key]!r}, expected one of {', '.join(allowed)}")
    ids = document["source_ids"]
    if not ids or not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        findings.append("source_ids: one or more distinct ids")
    elif document["source_kind"] == "space" and len(ids) != 1:
        findings.append("source_ids: a space registration has exactly one id")
    if has_userinfo(document["url_base"]):
        findings.append("url_base: holds a user or a secret")
    if "needle" in document and not isinstance(document["needle"], str):
        findings.append("needle: not str")
    members = document["members"]
    if not members:
        findings.append("members: empty")
    seen: set[str] = set()
    for index, row in enumerate(members):
        if not isinstance(row, Mapping):
            findings.append(f"members[{index}]: not an object")
            continue
        label = str(row.get("name") or index)
        for key in (*_MEMBER_KEYS, "toolchain"):
            if not isinstance(row.get(key), str) or (
                key not in ("kind", "branch") and not row.get(key)
            ):
                findings.append(f"members[{label}].{key}: missing or not a string")
        if "hyperspace" in row and not isinstance(row["hyperspace"], str):
            findings.append(f"members[{label}].hyperspace: not a string")
        if isinstance(row.get("name"), str):
            if row["name"] in seen:
                findings.append(f"members: the name {row['name']} appears twice")
            seen.add(row["name"])
            if "/" in row["name"] or row["name"] in (".", ".."):
                findings.append(f"members[{label}].name: not a directory name")
        if isinstance(row.get("toolchain"), str) and row["toolchain"] not in TOOLCHAINS:
            findings.append(f"members[{label}].toolchain: expected one of {', '.join(TOOLCHAINS)}")
        if isinstance(row.get("url_source"), str) and row["url_source"] not in URL_SOURCES:
            findings.append(
                f"members[{label}].url_source: expected one of {', '.join(URL_SOURCES)}"
            )
        if isinstance(row.get("pinned_sha"), str) and not _SHA.fullmatch(row["pinned_sha"]):
            findings.append(f"members[{label}].pinned_sha: not a 40-character commit id")
        if isinstance(row.get("clone_url"), str) and has_userinfo(row["clone_url"]):
            findings.append(f"members[{label}].clone_url: holds a user or a secret")
    mono = document["layout"] == "mono" or document["kind"] == "mono"
    if mono:
        rows = [row for row in members if isinstance(row, Mapping)]
        if (
            document["layout"] != "mono"
            or document["kind"] != "mono"
            or document["source_kind"] != "space"
            or len(rows) != 1
            or rows[0].get("toolchain") != "maven"
        ):
            findings.append(
                "layout: mono needs kind mono, a space source and exactly one maven repository"
            )
    return findings


def canonical(document: Mapping[str, Any]) -> str:
    """The document's text as it is written: members sorted by name, two-space indent, one trailing
    newline."""
    body = dict(document)
    body["members"] = sorted((dict(row) for row in document["members"]), key=lambda r: r["name"])
    return json.dumps(body, indent=2, ensure_ascii=False) + "\n"


def digest(document: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical(document).encode("utf-8")).hexdigest()[:8]


def path_of(name: str, env: Mapping[str, str] | None = None) -> Path:
    return registry_dir(env) / file_name(name)


def _read(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"registration {path.name}: unreadable ({type(error).__name__})") from None
    if not isinstance(loaded, dict):
        raise ValueError(f"registration {path.name}: not a JSON object")  # noqa: TRY004
    return loaded


def load(name: str, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The registration named exactly `name`. `KeyError` when there is none (a file whose `name`
    key differs - another case on a case-insensitive disk - does not answer); `ValueError` naming
    the key when the document does not validate."""
    path = path_of(name, env)
    if not path.is_file():
        raise KeyError(f"no registered corpus {name!r}")
    document = _read(path)
    if document.get("name") != name:
        raise KeyError(f"no registered corpus {name!r}")
    findings = validate(document)
    if findings:
        raise ValueError(f"registration {name}: {findings[0]}")
    return document


def registered_names(env: Mapping[str, str] | None = None) -> list[str]:
    """The names registered, sorted: every `*.json` of the registry whose `name` key is the name its
    file name stands for."""
    root = registry_dir(env)
    if not root.is_dir():
        return []
    names: list[str] = []
    for path in sorted(root.glob(f"*{SUFFIX}")):
        try:
            document = _read(path)
        except ValueError:
            continue
        name = document.get("name")
        if isinstance(name, str) and file_name(name) == path.name:
            names.append(name)
    return sorted(names)


def write(document: Mapping[str, Any], env: Mapping[str, str] | None = None) -> Path:
    """Write the registration atomically under its derived file name; `ValueError` naming every
    finding when it does not validate (nothing is written)."""
    findings = validate(document)
    if findings:
        raise ValueError("registration does not validate: " + "; ".join(findings))
    path = path_of(document["name"], env)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".registration-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(canonical(document))
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return path


def remove(name: str, env: Mapping[str, str] | None = None) -> Path:
    """Delete the registration (the document only); `KeyError` when there is none."""
    path = path_of(name, env)
    if not path.is_file() or _read(path).get("name") != name:
        raise KeyError(f"no registered corpus {name!r}")
    path.unlink()
    return path


PUBLISHED_DIRNAME = ".published"


def _published_path(name: str, env: Mapping[str, str] | None = None) -> Path:
    return registry_dir(env) / PUBLISHED_DIRNAME / file_name(name)


def published_digest(name: str, env: Mapping[str, str] | None = None) -> str:
    """The registration digest this machine last published `name` at, or `""`."""
    try:
        record = json.loads(_published_path(name, env).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return ""
    return str(record.get("digest") or "") if isinstance(record, dict) else ""


def mark_published(document: Mapping[str, Any], env: Mapping[str, str] | None = None) -> Path:
    """Record that this machine published the corpus of `document` at its digest."""
    path = _published_path(str(document["name"]), env)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"digest": digest(document)}) + "\n", encoding="utf-8")
    return path


def clear_published(name: str, env: Mapping[str, str] | None = None) -> None:
    """Forget that `name` was published; the record's directory goes with its last record."""
    path = _published_path(name, env)
    path.unlink(missing_ok=True)
    try:
        path.parent.rmdir()
    except OSError:
        pass
