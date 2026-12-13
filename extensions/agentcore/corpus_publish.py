"""`publish-corpus`: the pinned clones of a registered corpus onto the shared mount.

The orchestrator clones with no git credential, so a private remote cannot be reached from there.
The operator's machine can: `add-corpus` left every repository of the corpus detached at its pin in
the corpus cache. This module ships that directory - one deterministic tar, in base64 chunks through
two orchestrator actions on one session - and the orchestrator extracts it beside its corpus
directory, checks every repository at its pin and renames it into place together with the
registration. A following launch finds the corpus present and fetches nothing.

Refused before anything is sent: a cache that is absent or not at its pins, and a clone whose git
configuration holds a credential (a URL with userinfo, a credential or an extra-header setting).
What is refused is named; a secret is never printed.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, TextIO

from autonomous_agent.corpus_registry import probe, registry
from extensions.agentcore import efs
from extensions.agentcore.constants import (
    ACTION_PUBLISH_CORPUS_CHUNK,
    ACTION_PUBLISH_CORPUS_FINISH,
    ACTION_UNPUBLISH_CORPUS,
    CORPUS_REGISTRY_DIRNAME,
)
from extensions.agentcore.constants import tunable as constants_tunable

#: One chunk of the tar, before base64: the Maven snapshot's size, under the payload cap.
CHUNK_BYTES: int = constants_tunable("m2_chunk_bytes")
PART_WIDTH = 5
SHORT = 8
EXIT_OK, EXIT_REFUSED = 0, 2
_DIGEST = re.compile(r"[0-9a-f]{64}")
_CREDENTIAL_LINE = re.compile(
    r"^\s*(?:\[credential\b|helper\s*=|.*extraheader\s*=|.*https?://[^/@\s]+@)",
    re.IGNORECASE | re.MULTILINE,
)

Invoke = Callable[[Mapping[str, Any]], Mapping[str, Any]]


class PublishRefusal(Exception):
    """The corpus cannot be published, or the orchestrator refused it; one line, no secret."""


def _head(clone: Path) -> str:
    done = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=clone, capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else ""


def _pins(document: Mapping[str, Any]) -> dict[str, str]:
    return {str(row["name"]): str(row["pinned_sha"]) for row in document["members"]}


def _clones(document: Mapping[str, Any], root: Path) -> dict[str, Path]:
    """`{repository: its clone}` under `root`, in the layout the registration says."""
    if document["layout"] == "mono":
        return {str(document["members"][0]["name"]): root}
    return {name: root / name for name in _pins(document)}


def check_tree(document: Mapping[str, Any], root: Path) -> None:
    """`root` holds the corpus of `document` at its pins and no credential: the pins record equals
    the registration's (a many-repository corpus), every clone's HEAD is its pin, and no clone's
    git configuration names a credential. `PublishRefusal` naming the repository otherwise."""
    name = document["name"]
    if not root.is_dir():
        raise PublishRefusal(
            f"the cache of {name} is absent ({root}); fetch it: autonomous-agent refresh-corpus {name}"
        )
    pins = _pins(document)
    if document["layout"] != "mono":
        try:
            recorded = json.loads((root / probe.PINS_FILENAME).read_text(encoding="utf-8"))
        except OSError, ValueError:
            recorded = None
        if recorded != pins:
            raise PublishRefusal(
                f"the cache of {name} is not at its pins ({root}/{probe.PINS_FILENAME} differs); "
                f"autonomous-agent refresh-corpus {name}"
            )
    for repo, clone in sorted(_clones(document, root).items()):
        if _head(clone) != pins[repo]:
            raise PublishRefusal(
                f"the cache of {name} is not at its pins: {repo} is not at {pins[repo][:12]}; "
                f"autonomous-agent refresh-corpus {name}"
            )
        try:
            config = (clone / ".git" / "config").read_text(encoding="utf-8", errors="replace")
        except OSError:
            config = ""
        if _CREDENTIAL_LINE.search(config):
            raise PublishRefusal(
                f"{repo}: its git configuration ({clone}/.git/config) holds a credential or a "
                "credential setting; remove it and publish again - nothing was sent"
            )


def _tar_info(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    return info


def archive(
    document: Mapping[str, Any], env: Mapping[str, str] | None, target: Path
) -> tuple[str, int]:
    """Write the deterministic tar of the corpus cache to `target` after `check_tree`:
    `(sha256, bytes)`. Members sorted by name, no owner, no time - the same cache digests alike."""
    root = probe.corpus_root(document["name"], env)
    check_tree(document, root)
    with tarfile.open(target, "w", format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
            tar.add(
                path,
                arcname=path.relative_to(root).as_posix(),
                recursive=False,
                filter=_tar_info,
            )
    sha = hashlib.sha256()
    with target.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest(), target.stat().st_size


def chunk_count(size: int, chunk_bytes: int = CHUNK_BYTES) -> int:
    """The number of chunks an archive of `size` bytes is sent in."""
    return max(1, math.ceil(size / chunk_bytes))


def chunks(
    name: str, tar_path: Path, digest: str, chunk_bytes: int = CHUNK_BYTES
) -> Iterator[dict[str, Any]]:
    """The `publish_corpus_chunk` requests of the tar, in order."""
    total = chunk_count(tar_path.stat().st_size, chunk_bytes)
    with tar_path.open("rb") as stream:
        for index in range(total):
            yield {
                "action": ACTION_PUBLISH_CORPUS_CHUNK,
                "name": name,
                "digest": digest,
                "index": index,
                "total": total,
                "data": base64.b64encode(stream.read(chunk_bytes)).decode("ascii"),
            }


def finish_payload(document: Mapping[str, Any], digest: str, total: int) -> dict[str, Any]:
    return {
        "action": ACTION_PUBLISH_CORPUS_FINISH,
        "name": document["name"],
        "digest": digest,
        "total": total,
        "registration": dict(document),
    }


# --- the orchestrator's side ----------------------------------------------------------------------


def _incoming(root: str | Path, name: str, digest: str) -> Path:
    return efs.corpus_cache(root) / f".incoming-{registry.dir_name(name)}-{digest[:16]}"


def _parts(incoming: Path) -> list[Path]:
    if not incoming.is_dir():
        return []
    return sorted(p for p in incoming.iterdir() if re.fullmatch(rf"[0-9]{{{PART_WIDTH}}}", p.name))


def _common(payload: Mapping[str, Any]) -> tuple[str, str, int]:
    name, digest, total = payload.get("name"), payload.get("digest"), payload.get("total")
    if not isinstance(name, str) or not name:
        raise PublishRefusal("name: the corpus name is missing")
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise PublishRefusal("digest: not a sha256")
    if not isinstance(total, int) or isinstance(total, bool) or total < 1:
        raise PublishRefusal("total: not a positive number of chunks")
    return name, digest, total


def receive_chunk(root: str | Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Write one part under `<corpora>/.incoming-<name>-<digest>/`; `{"error": why}` for a
    malformed part or one ahead of the next expected (a retry of an earlier part is admitted)."""
    try:
        name, digest, total = _common(payload)
        index = payload.get("index")
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < total:
            raise PublishRefusal(f"index: not a chunk number below {total}")
        try:
            data = base64.b64decode(str(payload.get("data") or ""), validate=True)
        except binascii.Error, ValueError:
            raise PublishRefusal(f"data: chunk {index} is not base64") from None
        incoming = _incoming(root, name, digest)
        received = len(_parts(incoming))
        if index > received:
            raise PublishRefusal(
                f"chunk {index} of {total} for {name} is out of order: {received} received so far"
            )
        incoming.mkdir(parents=True, exist_ok=True)
        part = incoming / f"{index:0{PART_WIDTH}d}"
        staging = incoming / f".{part.name}.{uuid.uuid4().hex}"
        staging.write_bytes(data)
        os.replace(staging, part)
    except PublishRefusal as refusal:
        return {"error": str(refusal)}
    except OSError as error:
        return {"error": f"cannot write the chunk: {type(error).__name__}"}
    return {"name": name, "index": index, "total": total, "received": len(_parts(incoming))}


def _extract(tar_path: Path, target: Path) -> None:
    with tarfile.open(tar_path, "r") as tar:
        for member in tar.getmembers():
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise PublishRefusal(
                    f"the archive holds a member outside the corpus: {member.name}"
                )
            if member.issym() or member.islnk():
                # A symbolic link is read from the directory that holds it, a hard link from the
                # archive's root; either may point anywhere inside the corpus and nowhere else.
                link = Path(member.linkname)
                base = name.parent if member.issym() else Path()
                reached = Path(os.path.normpath(base / link))
                if link.is_absolute() or ".." in reached.parts:
                    raise PublishRefusal(
                        f"the archive holds a link outside the corpus: {member.name}"
                    )
        tar.extractall(target, filter="tar")


#: Seconds a finish waits for another install of the same corpus, the pause between looks, and the
#: age after which a lock is taken as left behind by a session that ended.
INSTALL_WAIT_S = 600.0
INSTALL_POLL_S = 2.0
INSTALL_LOCK_STALE_S = 1800.0
_sleep = time.sleep


def _lock_path(corpora: Path, name: str) -> Path:
    return corpora / f".installing-{registry.dir_name(name)}"


def _installed_record(corpora: Path, name: str) -> Path:
    return corpora / CORPUS_REGISTRY_DIRNAME / f"{registry.dir_name(name)}.published"


def _take_lock(corpora: Path, name: str) -> Path:
    """The install lock of the corpus, taken: a directory only one session can make. Another
    session's is waited for; one older than `INSTALL_LOCK_STALE_S` was left behind and is taken
    over. `PublishRefusal` when the wait runs out."""
    lock = _lock_path(corpora, name)
    corpora.mkdir(parents=True, exist_ok=True)
    waited = 0.0
    while True:
        try:
            lock.mkdir()
            return lock
        except FileExistsError:
            pass
        try:
            age = time.time() - lock.stat().st_mtime
        except OSError:
            continue
        if age > INSTALL_LOCK_STALE_S:
            shutil.rmtree(lock, ignore_errors=True)
            continue
        if waited >= INSTALL_WAIT_S:
            raise PublishRefusal(
                f"another install of {name} has held the corpus for {int(waited)} s; "
                "publish again when it has ended"
            )
        _sleep(INSTALL_POLL_S)
        waited += INSTALL_POLL_S


def _installed_answer(
    corpora: Path, name: str, digest: str, document: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The answer of the finish that installed `name` from this archive under this registration,
    when the corpus is in place; `None` otherwise."""
    try:
        record = json.loads(_installed_record(corpora, name).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    final = corpora / registry.dir_name(name)
    if (
        not isinstance(record, dict)
        or record.get("digest") != digest
        or record.get("registration") != registry.digest(document)
        or not final.is_dir()
    ):
        return None
    return {
        "name": name,
        "path": str(final),
        "digest": digest,
        "repositories": record["repositories"],
        "bytes": record["bytes"],
    }


def finish(root: str | Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Assemble the parts, check the digest, extract beside the corpus directory, check every
    repository at its pin, rename into place (the earlier corpus replaced atomically) and install
    the registration. `{"error": why}` and nothing installed otherwise; the parts are removed.

    One install of a corpus runs at a time, and a finish for a corpus that is installed at the
    same digest answers as the one that installed it: a request that reaches the orchestrator
    twice installs once."""
    incoming: Path | None = None
    staged: Path | None = None
    lock: Path | None = None
    try:
        name, digest, total = _common(payload)
        # The lock first: what follows reads and removes the parts, and an install in progress
        # is reading them.
        lock = _take_lock(efs.corpus_cache(root), name)
        incoming = _incoming(root, name, digest)
        document = payload.get("registration")
        findings = registry.validate(document)
        if findings:
            raise PublishRefusal(f"registration does not validate - {findings[0]}")
        assert isinstance(document, Mapping)
        if document["name"] != name:
            raise PublishRefusal(f"registration is of {document['name']!r}, not of {name!r}")
        installed = _installed_answer(efs.corpus_cache(root), name, digest, document)
        if installed is not None:
            return installed
        parts = _parts(incoming)
        if len(parts) != total:
            raise PublishRefusal(f"{len(parts)} of {total} chunks received for {name}")
        corpora = efs.corpus_cache(root)
        tar_path = incoming / "corpus.tar"
        sha = hashlib.sha256()
        with tar_path.open("wb") as joined:
            for part in parts:
                data = part.read_bytes()
                sha.update(data)
                joined.write(data)
        if sha.hexdigest() != digest:
            raise PublishRefusal(
                f"the archive of {name} digests {sha.hexdigest()[:SHORT]}, not {digest[:SHORT]}: "
                "it differs after transport; publish again"
            )
        staged = corpora / f".staged-{registry.dir_name(name)}-{uuid.uuid4().hex[:8]}"
        staged.mkdir(parents=True)
        _extract(tar_path, staged)
        check_tree(document, staged)
        final = corpora / registry.dir_name(name)
        aside = corpora / f".replaced-{registry.dir_name(name)}-{uuid.uuid4().hex[:8]}"
        if final.exists():
            os.replace(final, aside)
        os.replace(staged, final)
        staged = None
        shutil.rmtree(aside, ignore_errors=True)
        registry.write(
            document,
            {registry.REGISTRY_DIR_ENV: str(corpora / CORPUS_REGISTRY_DIRNAME)},
        )
        size = tar_path.stat().st_size
        record = _installed_record(corpora, name)
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(
            json.dumps(
                {
                    "digest": digest,
                    "registration": registry.digest(document),
                    "repositories": len(document["members"]),
                    "bytes": size,
                }
            ),
            encoding="utf-8",
        )
    except PublishRefusal as refusal:
        return {"error": str(refusal)}
    except (OSError, tarfile.TarError) as error:
        return {"error": f"the corpus could not be installed: {type(error).__name__}: {error}"}
    finally:
        if incoming is not None:
            shutil.rmtree(incoming, ignore_errors=True)
        if staged is not None:
            shutil.rmtree(staged, ignore_errors=True)
        if lock is not None:
            shutil.rmtree(lock, ignore_errors=True)
    return {
        "name": name,
        "path": str(final),
        "digest": digest,
        "repositories": len(document["members"]),
        "bytes": size,
    }


def remove_published(root: str | Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Remove the published corpus `payload["name"]` from the shared mount: its clones, its
    derived layout directories and its registration. `{"error": why}` and nothing removed for a
    built-in corpus and for a name that is not published."""
    name = payload.get("name")
    if not isinstance(name, str) or not name:
        return {"error": "name: the corpus name is missing"}
    if name in registry.built_in_names():
        return {"error": f"{name} is a built-in corpus; it is not removed"}
    corpora = efs.corpus_cache(root)
    mount = {registry.REGISTRY_DIR_ENV: str(corpora / CORPUS_REGISTRY_DIRNAME)}
    registered = registry.registered_names(mount)
    try:
        removed, left = probe.remove_corpus_directories(corpora, name, others=registered)
        if name in registered:
            removed.append(registry.remove(name, mount))
        _installed_record(corpora, name).unlink(missing_ok=True)
    except OSError as error:
        return {"error": f"{name} could not be removed: {type(error).__name__}: {error}"}
    if not removed:
        return {"error": f"{name} is not published"}
    return {"name": name, "removed": [str(p) for p in removed], "left": [str(p) for p in left]}


# --- the operator's side ----------------------------------------------------------------------------


def _megabytes(size: int) -> str:
    return f"{max(1, round(size / 1_000_000))} MB"


def _default_invoke(env: Mapping[str, str]) -> Invoke:
    from extensions.agentcore import client
    from extensions.agentcore.aws_profile import resolve_aws_profile

    try:
        arn = client.resolve_runtime_arn(None, client.DEFAULT_STATE_PATH, env)
    except client.ClientConfigurationError as error:
        raise PublishRefusal(str(error)) from None
    choice = resolve_aws_profile(env)
    invoker = client.boto3_invoker(
        arn, client.resolve_region(None, arn, env), profile=choice.profile
    )
    session_id = client.new_invocation_id()

    def invoke(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        return invoker(payload, session_id=session_id)

    return invoke


def _not_installed(answer: Mapping[str, Any], name: str, total: int) -> bool:
    """The answer to a finish request sent before any chunk is the refusal that says no chunk
    of the corpus is there: it is not installed from this archive and registration."""
    missing = rf"(?<!\d)0 of {total} chunks received for {re.escape(name)}"
    return re.search(missing + "$", str(answer.get("error") or "")) is not None


def publish(
    document: Mapping[str, Any],
    env: Mapping[str, str],
    *,
    out: TextIO,
    invoke: Invoke | None = None,
    chunk_bytes: int = CHUNK_BYTES,
) -> int:
    """Archive the corpus cache of `document` and ask the orchestrator for it with the finish
    request: a corpus installed from this archive and registration is reported and nothing is
    sent; otherwise the archive is sent in chunks and installed. Prints the installed path and
    digest. `PublishRefusal` for a cache that cannot be published or an orchestrator refusal."""
    name = document["name"]
    with tempfile.TemporaryDirectory(prefix="aa-publish-corpus-") as scratch:
        tar_path = Path(scratch) / "corpus.tar"
        digest, size = archive(document, env, tar_path)
        send = invoke or _default_invoke(env)
        total = chunk_count(size, chunk_bytes)
        request = finish_payload(document, digest, total)
        answer = send(request)
        uploaded = _not_installed(answer, name, total)
        if uploaded:
            print(
                f"publish {name}: {len(document['members'])} repositories, "
                f"{_megabytes(size)}, {total} chunks …",
                file=out,
            )
            for payload in chunks(name, tar_path, digest, chunk_bytes):
                sent = send(payload)
                if sent.get("error"):
                    raise PublishRefusal(
                        f"the orchestrator refused chunk {payload['index']}: {sent['error']}"
                    )
            print(
                f"publish {name}: sent; the orchestrator is installing it - "
                "this may take minutes for a large corpus …",
                file=out,
            )
            answer = send(request)
    if answer.get("error"):
        raise PublishRefusal(f"the orchestrator refused the corpus: {answer['error']}")
    if answer.get("digest") != digest:
        raise PublishRefusal(
            "the orchestrator installed another archive than the one sent; publish again"
            if uploaded
            else "the orchestrator answered for another archive than the one asked; publish again"
        )
    state = "installed" if uploaded else "already installed at"
    print(f"publish {name}: {state} {answer.get('path')} digest {digest[:SHORT]}", file=out)
    return EXIT_OK


def unpublish(
    name: str,
    env: Mapping[str, str],
    *,
    out: TextIO,
    invoke: Invoke | None = None,
) -> int:
    """Ask the orchestrator to remove the published corpus `name` and print what it removed.
    `PublishRefusal` for a built-in corpus (before anything is sent) and an orchestrator refusal."""
    if name in registry.built_in_names():
        raise PublishRefusal(
            f"{name} is a built-in corpus; it is not removed from the shared mount"
        )
    send = invoke or _default_invoke(env)
    answer = send({"action": ACTION_UNPUBLISH_CORPUS, "name": name})
    if answer.get("error"):
        text = str(answer["error"])
        prefix = f"{ACTION_UNPUBLISH_CORPUS} refused: "
        raise PublishRefusal(text.removeprefix(prefix))
    removed = [str(p) for p in answer.get("removed", [])]
    print(f"unpublish {name}: removed {', '.join(removed)}", file=out)
    for path in answer.get("left", []):
        print(
            f"unpublish {name}: left in place (not this corpus's own directory): {path}", file=out
        )
    return EXIT_OK
