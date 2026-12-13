"""What the store holds, read for a registration: the hyperspaces and their space ids, the
listing of spaces, and the join of the two into the members of a registration document.

Hyperspace membership has no machine-readable reader in the store's CLI, so `read_hyperspaces` runs
a fixed snippet under the configured `lorekeeper_python`: it builds the store the server builds and
prints `[{"id", "name", "space_ids"}]`. A hyperspace's
space ids are the listing's `space_id`s, spelled `<name>@<branch>`; the join still accepts a bare
name and refuses ambiguity.
"""

from __future__ import annotations

import difflib
import json
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from autonomous_agent import processes
from autonomous_agent.corpus_registry.registry import has_userinfo, without_userinfo
from autonomous_agent.grounding.lorekeeper import list_repositories_via, server_environment

#: `run(argv, environment, timeout_s) -> (exit code, stdout, stderr)`.
Runner = Callable[[list[str], dict[str, str], float], tuple[int, str, str]]

READER_TIMEOUT_S = 180.0

#: Runs under `lorekeeper_python`. Prints the hyperspaces as JSON on stdout and nothing else there.
SNIPPET = """\
import json, sys
from pathlib import Path
from lorekeeper.models.config import LorekeeperConfig
config = LorekeeperConfig()
if getattr(config, "local_kb_dir", None):
    from lorekeeper.storage.local_storage import LocalStorage
    storage = LocalStorage(Path(config.local_kb_dir))
elif getattr(config, "s3_kb_bucket", None):
    from lorekeeper.storage.s3_storage import S3Storage
    storage = S3Storage(
        bucket_name=config.s3_kb_bucket, region=config.aws_region, profile=config.aws_profile
    )
else:
    sys.stderr.write("no knowledge store configured for the hyperspace reader\\n")
    sys.exit(3)
out = []
for hyperspace_id in storage.list_hyperspaces():
    hyperspace = storage.read_hyperspace(hyperspace_id)
    if hyperspace:
        out.append(
            {"id": hyperspace.id, "name": hyperspace.name, "space_ids": list(hyperspace.space_ids)}
        )
sys.stdout.write(json.dumps(out))
"""


class SourceRefusal(Exception):
    """The store's reading cannot become a registration; the message is the one-line refusal."""


def _subprocess_run(argv: list[str], env: dict[str, str], timeout: float) -> tuple[int, str, str]:
    try:
        # An argument vector, no shell: the configured store interpreter or `git`, with fixed
        # options and one clone URL taken from the store's listing.
        proc = processes.run(
            argv, env=env, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"no answer within {int(timeout)} s"
    except OSError as error:
        return 127, "", f"{type(error).__name__}: {error.strerror or error}"
    return proc.returncode, proc.stdout, proc.stderr


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return without_userinfo(lines[-1])[:300] if lines else "no output"


def read_hyperspaces(
    python: str,
    env: Mapping[str, str] | None = None,
    *,
    run: Runner | None = None,
    timeout_s: float = READER_TIMEOUT_S,
) -> list[dict[str, Any]]:
    """The store's hyperspaces, `[{"id", "name", "space_ids"}]`, read by the fixed snippet under
    `python`. The store's configuration reaches the child by its environment (the one the store
    server is spawned with), never on the command line."""
    if not python:
        raise SourceRefusal(
            "lorekeeper_python is not set: the hyperspaces of the store cannot be read "
            "(set it at the top of autonomous_agent.toml)"
        )
    code, out, err = (run or _subprocess_run)(
        [str(python), "-c", SNIPPET], server_environment(env), timeout_s
    )
    if code != 0:
        raise SourceRefusal(f"the hyperspace reader failed (lorekeeper_python): {_last_line(err)}")
    try:
        loaded = json.loads(out)
    except ValueError:
        loaded = None
    if not isinstance(loaded, list) or not all(isinstance(row, dict) for row in loaded):
        raise SourceRefusal("the hyperspace reader's answer is not JSON (lorekeeper_python)")
    return [
        {
            "id": str(row.get("id") or ""),
            "name": str(row.get("name") or ""),
            "space_ids": [str(s) for s in row.get("space_ids") or []],
        }
        for row in loaded
    ]


def list_spaces(client: Any) -> list[dict[str, Any]]:
    """The store's spaces: `list_repositories` over the product's own client."""
    return _rows(list_repositories_via(client))


def _rows(spaces: Any) -> list[dict[str, Any]]:
    rows = spaces.get("repositories") if isinstance(spaces, Mapping) else spaces
    return [dict(row) for row in rows or () if isinstance(row, Mapping)]


def is_remote(url: str) -> bool:
    """A URL git can clone from another machine: a scheme other than `file`, or scp-like ssh."""
    if "://" in url:
        return not url.startswith("file://")
    head = url.split("/", 1)[0]
    return ":" in head and "@" in head


def _repository_name(url: str) -> str:
    return url.rstrip("/").removesuffix(".git").rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1]


def _member(
    row: Mapping[str, Any], url_base: str, notes: list[str], local: list[str]
) -> dict[str, str] | None:
    space_id = str(row.get("space_id") or "")
    sha = str(row.get("last_commit_sha") or "")
    if not sha:
        raise SourceRefusal(f"space {space_id} carries no commit in the store: a pin needs one")
    stored = str(row.get("repo_url") or "")
    bare = space_id.rsplit("@", 1)[0] if "@" in space_id else space_id
    if is_remote(stored):
        url = stored.rstrip("/").removesuffix(".git").rstrip("/")
        if has_userinfo(url):
            url = without_userinfo(url)
            notes.append(
                f"{_repository_name(url)}: the store's URL carried a credential; kept without it"
            )
        source = "store"
    elif url_base:
        name = _repository_name(stored) or bare
        url = f"{url_base.rstrip('/')}/{name}.git"
        source = "url-base"
    else:
        directory = stored.removeprefix("file://").rstrip("/")
        unusable = _local_refusal(directory, sha)
        if unusable:
            local.append(f"{_repository_name(stored) or bare}: {unusable}")
            return None
        url = directory
        source = "local"
    return {
        "name": _repository_name(url),
        "space_id": space_id,
        "clone_url": url,
        "url_source": source,
        "branch": space_id.rsplit("@", 1)[-1] if "@" in space_id else "",
        "pinned_sha": sha,
        "kind": str(row.get("space_kind") or "code"),
    }


#: Seconds a look into a local git directory may take.
LOCAL_GIT_TIMEOUT_S = 60.0


def _local_refusal(directory: str, sha: str) -> str:
    """Why the local git directory `directory` cannot be cloned from at `sha`, or `""`: no address,
    not a directory on this machine, or a repository that does not hold the commit."""
    if not directory:
        return "the store records no address"
    if not Path(directory).is_dir():
        return f"{directory} is not a directory on this machine"
    code, _, _ = _subprocess_run(
        ["git", "-C", directory, "cat-file", "-e", f"{sha}^{{commit}}"],
        dict(os.environ),
        LOCAL_GIT_TIMEOUT_S,
    )
    if code != 0:
        return f"{directory} is not a git repository holding the commit {sha}"
    return ""


def _names(local: Sequence[str]) -> str:
    return ", ".join(sorted(entry.split(":", 1)[0] for entry in local))


def _reasons(local: Sequence[str]) -> str:
    return "; ".join(sorted(entry.split(": ", 1)[1] for entry in local))


def _url_base_refusal(url_base: str) -> None:
    if url_base and not is_remote(url_base):
        raise SourceRefusal(f"--url-base is a remote base such as https://host/org/: {url_base!r}")
    if url_base and has_userinfo(url_base):
        raise SourceRefusal("--url-base holds a user or a secret: give the base without it")


def _unique_names(members: Sequence[Mapping[str, str]]) -> None:
    by_name: dict[str, str] = {}
    for row in members:
        other = by_name.setdefault(row["name"], row["space_id"])
        if other != row["space_id"]:
            raise SourceRefusal(
                f"two spaces are one repository name {row['name']}: {other} and {row['space_id']}"
            )


def members_of_hyperspaces(
    hyperspace_ids: Sequence[str],
    hyperspaces: Sequence[Mapping[str, Any]],
    spaces: Any,
    url_base: str,
) -> tuple[list[dict[str, str]], list[str]]:
    """The members of the union of `hyperspace_ids` (a space listed by two of them once, under the
    first) and the notes to print; one `SourceRefusal` otherwise."""
    _url_base_refusal(url_base)
    seen_ids: set[str] = set()
    for identifier in hyperspace_ids:
        if identifier in seen_ids:
            raise SourceRefusal(f"--hyperspace {identifier} is named twice")
        seen_ids.add(identifier)
    known = {str(h.get("id")): h for h in hyperspaces}
    rows = _rows(spaces)
    by_id = {str(row.get("space_id") or ""): row for row in rows}
    members: list[dict[str, str]] = []
    notes: list[str] = []
    taken: set[str] = set()
    for identifier in hyperspace_ids:
        if identifier not in known:
            raise SourceRefusal(
                f"the store holds no hyperspace {identifier} (--hyperspace); "
                f"it holds: {', '.join(sorted(known)) or 'none'}"
            )
        space_ids = [str(s) for s in known[identifier].get("space_ids") or []]
        if not space_ids:
            raise SourceRefusal(f"hyperspace {identifier} holds no space (--hyperspace)")
        local: list[str] = []
        for space_id in space_ids:
            row = by_id.get(space_id)
            if row is None:
                matches = sorted(s for s in by_id if s.startswith(f"{space_id}@"))
                if len(matches) > 1:
                    raise SourceRefusal(
                        f"space {space_id} of hyperspace {identifier} matches several spaces of "
                        f"the store's listing: {', '.join(matches)}"
                    )
                if not matches:
                    raise SourceRefusal(
                        f"space {space_id} of hyperspace {identifier} is not in the store's listing"
                    )
                row = by_id[matches[0]]
            resolved = str(row.get("space_id"))
            if resolved in taken:
                continue
            taken.add(resolved)
            built = _member(row, url_base, notes, local)
            if built is not None:
                members.append({**built, "hyperspace": identifier})
        if local:
            noun = "space" if len(local) == 1 else "spaces"
            verb = "was" if len(local) == 1 else "were"
            raise SourceRefusal(
                f"{len(local)} {noun} of {identifier} {verb} ingested from a local path "
                f"({_names(local)}) that cannot be cloned here - {_reasons(local)}; "
                "pass --url-base <https://host/org/>"
            )
    _unique_names(members)
    return sorted(members, key=lambda m: m["name"]), notes


def member_of_space(
    space_id: str, spaces: Any, url_base: str
) -> tuple[list[dict[str, str]], list[str]]:
    """The one member of the space whose `space_id` is exactly `space_id`, and the notes."""
    _url_base_refusal(url_base)
    rows = _rows(spaces)
    by_id = {str(row.get("space_id") or ""): row for row in rows}
    if space_id not in by_id:
        close = difflib.get_close_matches(space_id, sorted(by_id), n=3, cutoff=0.0)
        hint = f"; closest: {', '.join(close)}" if close else ""
        raise SourceRefusal(f"the store holds no space {space_id} (--space){hint}")
    notes: list[str] = []
    local: list[str] = []
    built = _member(by_id[space_id], url_base, notes, local)
    if built is None:
        raise SourceRefusal(
            f"space {space_id} was ingested from a local path ({_names(local)}) that cannot "
            f"be cloned here - {_reasons(local)}; pass --url-base <https://host/org/>"
        )
    return [built], notes
