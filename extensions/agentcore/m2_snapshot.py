"""The operator's Maven snapshot shipped to the shared file system in chunks and verified.

The sender (`deploy publish-m2-snapshot <dir>`, on the operator's box) streams one uncompressed tar of
the snapshot's `m2/` (and `npm/`, `go/` when present - the jars are already compressed) as base64
`Chunk`s of `CHUNK_BYTES` (64 MiB; base64 of it is ~89 MB, under the data plane's 100 MB payload cap):
`iter_chunks`. Every chunk carries the snapshot's digest - `arm_cache.describe_baseline`'s sha256 over
the `m2/repository` manifest, the number the harness records as `cache_baseline_digest` and the
preflight's `maven_snapshot` check compares - its index and the total, so the receiver can
refuse a part by name before it writes anything.

The receiver (the orchestrator, actions `publish_m2_chunk` and `publish_m2_finish`) writes each part
to `<root>/m2/incoming-<digest>/<index:05d>` (`receive_chunk`), then `finish` reads the parts in order
as one tar stream, extracts them with `tarfile`'s `data` filter (a member escaping the directory is
refused by name; so is one outside `m2/`, `npm/`, `go/`) into `snapshot-<digest>.partial/`, recomputes
`describe_baseline` on the result and refuses - removing the partial directory and the parts - when the
digest is not the one the sender claimed; then writes `digest.txt`, renames the directory to
`snapshot-<digest>`, re-points `current` atomically (a temporary link and `os.replace`) and answers
`{digest, files, bytes, current}`. A failed publish never disturbs the snapshot `current` names. A
refusal is *answered* - `{"error": <why>}`, the orchestrator's own answer shape - never raised:
`SnapshotError` is what the sender's functions raise (`iter_chunks`, `describe_snapshot`) and what the
receiver's turn into that answer.

The tar's size is known before the first chunk is read: each member's header is `TarInfo.tobuf` of
the same object `addfile` later writes, its data is padded to the 512-byte block, the archive ends with
two NUL blocks padded to the record size - so `total` is exact without a second pass over the snapshot, and a
snapshot that changes while streaming is refused at the end (`SnapshotError`).

This module runs on the orchestrator and the operator's box, never in the arm image: it may import
`autonomous_agent.harness.arm_cache`.
"""

from __future__ import annotations

import base64
import binascii
import os
import re
import shutil
import tarfile
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any, Final, cast

from autonomous_agent.harness.arm_cache import (
    CACHE_KINDS,
    SHORT_DIGEST,
    BaselineRecord,
    describe_baseline,
)
from extensions.agentcore import efs
from extensions.agentcore.constants import ACTION_PUBLISH_M2_CHUNK, ACTION_PUBLISH_M2_FINISH
from extensions.agentcore.constants import tunable as constants_tunable

#: One chunk of the tar, before base64: 64 MiB encodes to ~89 MB, under the 100 MB payload cap.
CHUNK_BYTES: int = constants_tunable("m2_chunk_bytes")
#: `<root>/m2/incoming-<digest>/<index:05d>`: five digits hold 99,999 chunks (6.1 TB at 64 MiB).
PART_WIDTH = 5
#: The directory `finish` extracts into before the digest is verified; renamed on success, removed
#: on failure, swept at the start of the next `finish` for the same digest.
PARTIAL_SUFFIX = ".partial"
#: The tar format constants, spelled once: pax headers for the repository's long paths.
TAR_FORMAT: Final = tarfile.PAX_FORMAT
TAR_ENCODING = "utf-8"
TAR_ERRORS = "surrogateescape"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_PART = re.compile(rf"[0-9]{{{PART_WIDTH}}}")


class SnapshotError(ValueError):
    """A snapshot, a payload or a part refused by name: raised by the sender's functions
    (`iter_chunks`, `describe_snapshot`), answered as `{"error": ...}` by the receiver's
    (`receive_chunk`, `finish`)."""


@dataclass(frozen=True)
class Chunk:
    """One base64 part of the snapshot's tar: what `publish_m2_chunk` carries."""

    digest: str
    index: int
    total: int
    data: str

    @property
    def data_b64(self) -> str:
        """An alias of `data`: the part, base64-encoded."""
        return self.data

    def as_payload(self) -> dict[str, Any]:
        """The `publish_m2_chunk` request."""
        return {
            "action": ACTION_PUBLISH_M2_CHUNK,
            "digest": self.digest,
            "index": self.index,
            "total": self.total,
            "data": self.data,
        }


def finish_payload(digest: str, total: int) -> dict[str, Any]:
    """The `publish_m2_finish` request that follows the last chunk."""
    return {"action": ACTION_PUBLISH_M2_FINISH, "digest": digest, "total": total}


def _short(digest: str) -> str:
    return digest[:SHORT_DIGEST]


def _repository_words() -> str:
    return "/".join(efs.SNAPSHOT_REPOSITORY)


# -- the sender -----------------------------------------------------------------------------------------


def describe_snapshot(snapshot_dir: str | Path) -> BaselineRecord:
    """`describe_baseline` of `snapshot_dir`, refused (`SnapshotError`) unless it is a directory
    holding `m2/repository` - the snapshot in `arm_cache`'s shape, the one `AA_ARM_CACHE_BASELINE`
    names locally."""
    snapshot = Path(snapshot_dir)
    if not snapshot.is_dir() or not snapshot.joinpath(*efs.SNAPSHOT_REPOSITORY).is_dir():
        raise SnapshotError(
            f"{snapshot} is not a directory holding {_repository_words()}: not a Maven snapshot in "
            "arm_cache's shape (what AA_ARM_CACHE_BASELINE names - aa-arm-cache-baseline/)"
        )
    record = describe_baseline(snapshot)
    assert record is not None  # an existing directory
    return record


def snapshot_members(snapshot_dir: str | Path) -> list[tuple[Path, str]]:
    """Every regular file under the snapshot's `m2/`, `npm/`, `go/` (the kinds present), sorted, with
    the relative POSIX name it travels under. Files only: `tarfile` recreates the directories."""
    snapshot = Path(snapshot_dir)
    members: list[tuple[Path, str]] = []
    for kind in CACHE_KINDS:
        base = snapshot / kind
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file():
                members.append((path, path.relative_to(snapshot).as_posix()))
    return members


class _ChunkSink:
    """The write end of the tar: buffers what `tarfile` writes and hands it out in chunks."""

    def __init__(self) -> None:
        self.buffer = bytearray()
        self.written = 0

    def write(self, data: bytes) -> int:
        self.buffer.extend(data)
        self.written += len(data)
        return len(data)

    def tell(self) -> int:
        return self.written

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None

    def drain(self, chunk_bytes: int, *, final: bool = False) -> Iterator[bytes]:
        """Every full chunk buffered so far; with `final`, the remainder too."""
        while len(self.buffer) >= chunk_bytes:
            yield bytes(self.buffer[:chunk_bytes])
            del self.buffer[:chunk_bytes]
        if final and self.buffer:
            yield bytes(self.buffer)
            self.buffer.clear()


def _blocks(size: int) -> int:
    """`size` rounded up to whole tar blocks."""
    return -(-size // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE


def tar_size(infos: Sequence[tarfile.TarInfo]) -> int:
    """The exact byte count of the uncompressed tar `addfile` writes for `infos` (headers as
    `tobuf` renders them, data block-padded) once `close` has added the two NUL blocks and padded
    the archive to the record size."""
    size = sum(
        len(info.tobuf(TAR_FORMAT, TAR_ENCODING, TAR_ERRORS)) + _blocks(info.size) for info in infos
    )
    size += 2 * tarfile.BLOCKSIZE
    remainder = size % tarfile.RECORDSIZE
    return size + (tarfile.RECORDSIZE - remainder if remainder else 0)


def iter_chunks(snapshot_dir: str | Path, chunk_bytes: int = CHUNK_BYTES) -> Iterator[Chunk]:
    """Stream the snapshot as base64 chunks of its tar, every one carrying the digest and the total.

    The directory is read once: the `TarInfo`s are taken first (`tar_size` names the total), then each
    file is appended and the buffered bytes handed out as they fill a chunk. A snapshot that changed
    under the stream - a byte count other than the one announced - is a `SnapshotError` after the last
    chunk, so the sender never sends `publish_m2_finish` for it.
    """
    if chunk_bytes < 1:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes}")
    snapshot = Path(snapshot_dir)
    digest = describe_snapshot(snapshot).digest
    members = snapshot_members(snapshot)
    sink = _ChunkSink()
    index = 0
    with tarfile.open(
        fileobj=cast(IO[bytes], sink),
        mode="w",
        format=TAR_FORMAT,
        encoding=TAR_ENCODING,
        errors=TAR_ERRORS,
        dereference=True,
    ) as tar:
        infos = [tar.gettarinfo(str(path), arcname=arcname) for path, arcname in members]
        size = tar_size(infos)
        total = -(-size // chunk_bytes)
        for info, (path, _) in zip(infos, members, strict=True):
            with path.open("rb") as handle:
                tar.addfile(info, handle)
            for data in sink.drain(chunk_bytes):
                yield Chunk(digest, index, total, _encode(data))
                index += 1
        tar.close()  # the end-of-archive blocks, before the final drain (idempotent)
    for data in sink.drain(chunk_bytes, final=True):
        yield Chunk(digest, index, total, _encode(data))
        index += 1
    if sink.written != size or index != total:
        raise SnapshotError(
            f"{snapshot} changed while streaming: {sink.written} bytes in {index} chunks, "
            f"{size} bytes in {total} announced; publish again"
        )


def _encode(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


# -- the receiver ---------------------------------------------------------------------------------------


def _digest_of(payload: Mapping[str, Any]) -> str:
    digest = payload.get("digest")
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise SnapshotError(
            f"digest must be 64 lowercase hex characters (arm_cache.describe_baseline's sha256), got "
            f"{digest!r}"
        )
    return digest


def _int_of(payload: Mapping[str, Any], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise SnapshotError(f"{key} must be an integer, got {value!r}")
    return value


def _total_of(payload: Mapping[str, Any]) -> int:
    total = _int_of(payload, "total")
    if total < 1:
        raise SnapshotError(f"total must be at least 1, got {total}")
    return total


def _index_of(payload: Mapping[str, Any], total: int) -> int:
    index = _int_of(payload, "index")
    if not 0 <= index < total:
        raise SnapshotError(f"index must be in 0..{total - 1} for total {total}, got {index}")
    return index


def _data_of(payload: Mapping[str, Any]) -> bytes:
    data = payload.get("data")
    if not isinstance(data, str) or not data:
        raise SnapshotError(f"data must be a non-empty base64 string, got {type(data).__name__}")
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise SnapshotError(f"data is not valid base64: {exc}") from exc


def _part_name(index: int) -> str:
    return f"{index:0{PART_WIDTH}d}"


def _received(incoming: Path) -> list[int]:
    """The indices of the parts on disk, ascending; `[]` for no directory."""
    if not incoming.is_dir():
        return []
    return sorted(
        int(p.name) for p in incoming.iterdir() if _PART.fullmatch(p.name) and p.is_file()
    )


def _answer(
    receive: Callable[[str | Path, Mapping[str, Any]], dict[str, Any]],
    root: str | Path,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """The receiver's answer: the record, or `{"error": <why>}` for a refusal (a `SnapshotError` by
    name, an `OSError` of the file system with its type) - never an exception."""
    try:
        return receive(root, payload)
    except SnapshotError as exc:
        return {"error": str(exc)}
    except OSError as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def receive_chunk(root: str | Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Write one part under `<root>/m2/incoming-<digest>/` and answer how many have arrived; a
    refusal is the answer `{"error": <why>}`, naming the field or the part.

    The parts arrive in order: chunk `i` is admitted when `i` parts (or more - a retry of an earlier
    one) are already there; a chunk ahead of the next expected one is refused as out of order, so the
    directory never holds a gap `finish` would have to discover. The part is written beside its name
    and moved into place, so a half-written one is never counted.
    """
    return _answer(_receive_chunk, root, payload)


def _receive_chunk(root: str | Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    digest = _digest_of(payload)
    total = _total_of(payload)
    index = _index_of(payload, total)
    data = _data_of(payload)
    incoming = efs.incoming_dir(root, digest)
    received = _received(incoming)
    if index > len(received):
        raise SnapshotError(
            f"chunk {index} of {total} for snapshot {_short(digest)} is out of order: "
            f"{len(received)} received so far, chunk {len(received)} is next"
        )
    incoming.mkdir(parents=True, exist_ok=True)
    part = incoming / _part_name(index)
    staging = incoming / f".{part.name}.{uuid.uuid4().hex}"
    try:
        staging.write_bytes(data)
        os.replace(staging, part)
    except OSError as exc:
        staging.unlink(missing_ok=True)
        raise SnapshotError(f"cannot write {part}: {type(exc).__name__}: {exc}") from exc
    return {
        "digest": digest,
        "index": index,
        "total": total,
        "bytes": len(data),
        "received": len(_received(incoming)),
    }


class _PartsReader:
    """The read end: the parts, in order, as one byte stream for `tarfile`'s `r|` mode."""

    def __init__(self, parts: Sequence[Path]) -> None:
        self._parts = list(parts)
        self._handle: IO[bytes] | None = None

    def read(self, size: int = -1) -> bytes:
        out = bytearray()
        while size < 0 or len(out) < size:
            if self._handle is None:
                if not self._parts:
                    break
                self._handle = self._parts.pop(0).open("rb")
            want = -1 if size < 0 else size - len(out)
            data = self._handle.read(want)
            if not data:
                self._handle.close()
                self._handle = None
                continue
            out.extend(data)
        return bytes(out)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def _parts_of(incoming: Path, total: int, digest: str) -> list[Path]:
    """The `total` parts, in order; a missing index or a surplus part is refused by name."""
    received = _received(incoming)
    expected = list(range(total))
    if received != expected:
        missing = [i for i in expected if i not in received]
        if missing:
            raise SnapshotError(
                f"chunk {missing[0]} of {total} for snapshot {_short(digest)} is missing "
                f"({len(received)} parts received): a gap; the received parts were discarded, "
                "publish again"
            )
        raise SnapshotError(
            f"{len(received)} parts received for snapshot {_short(digest)}, finish says total "
            f"{total}: the sender and the parts disagree; the received parts were discarded, "
            "publish again"
        )
    return [incoming / _part_name(i) for i in expected]


def _snapshot_filter(member: tarfile.TarInfo, destination: str) -> tarfile.TarInfo | None:
    """`tarfile.data_filter` (no absolute names, nothing outside the directory, no devices), then
    the snapshot's shape: every member lives under one of `CACHE_KINDS`."""
    filtered = tarfile.data_filter(member, destination)
    if filtered is None:
        return None
    parts = PurePosixPath(filtered.name).parts
    if not parts or parts[0] not in CACHE_KINDS:
        raise SnapshotError(
            f"tar member {filtered.name!r} (as sent: {member.name!r}) is outside "
            f"{', '.join(k + '/' for k in CACHE_KINDS)}: not a snapshot in arm_cache's shape"
        )
    return filtered


def _extract(parts: Sequence[Path], partial: Path, digest: str) -> BaselineRecord:
    """Extract the parts into `partial` and verify the digest; on any failure `partial` is removed."""
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    reader = _PartsReader(parts)
    try:
        with tarfile.open(
            fileobj=cast(IO[bytes], reader), mode="r|", encoding=TAR_ENCODING, errors=TAR_ERRORS
        ) as tar:
            tar.extractall(path=partial, filter=_snapshot_filter)
    except tarfile.FilterError as exc:
        shutil.rmtree(partial, ignore_errors=True)
        raise SnapshotError(
            f"tar member {exc.tarinfo.name!r} refused: {exc}; the received parts were discarded"
        ) from exc
    except (tarfile.TarError, OSError, EOFError) as exc:
        shutil.rmtree(partial, ignore_errors=True)
        raise SnapshotError(
            f"the parts do not form a readable tar ({type(exc).__name__}: {exc}): a part was "
            "truncated or altered in transit; the received parts were discarded, publish again"
        ) from exc
    except SnapshotError:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    finally:
        reader.close()
    record = describe_baseline(partial)
    assert record is not None  # the directory exists
    if record.digest != digest:
        shutil.rmtree(partial, ignore_errors=True)
        raise SnapshotError(
            f"the extracted snapshot digests to {_short(record.digest)}, the publish said "
            f"{_short(digest)}: the parts are not this snapshot's; the partial directory and the "
            "received parts were discarded, publish again"
        )
    return record


def _install(partial: Path, snapshot: Path) -> None:
    """Rename `partial` to `snapshot`, replacing a previous publish of the same digest whole."""
    replaced = snapshot.with_name(f"{snapshot.name}.replaced-{uuid.uuid4().hex}")
    try:
        if snapshot.exists() or snapshot.is_symlink():
            os.replace(snapshot, replaced)
        os.replace(partial, snapshot)
    except OSError as exc:
        shutil.rmtree(partial, ignore_errors=True)
        if replaced.exists() and not snapshot.exists():
            os.replace(replaced, snapshot)
        raise SnapshotError(f"cannot install {snapshot}: {type(exc).__name__}: {exc}") from exc
    shutil.rmtree(replaced, ignore_errors=True)


def _repoint(root: str | Path, snapshot: Path) -> Path:
    """`<root>/m2/current` -> `snapshot` (a relative link, made beside it and moved over)."""
    current = Path(root) / efs.M2_DIR / efs.CURRENT_SNAPSHOT
    staging = current.with_name(f".{current.name}.{uuid.uuid4().hex}")
    try:
        os.symlink(snapshot.name, staging)
        os.replace(staging, current)
    except OSError as exc:
        staging.unlink(missing_ok=True)
        raise SnapshotError(
            f"cannot point {current} at {snapshot.name}: {type(exc).__name__}: {exc}"
        ) from exc
    return current


def finish(root: str | Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Assemble the parts of `digest`, verify, install the snapshot and re-point `current`.

    Answers `digest`, `snapshot`, `current`, `files` and `bytes` (the `m2/` figures the preflight and
    the harness's `cache baseline:` line print) and `kinds` (every kind's files and bytes). Every
    refusal is the answer `{"error": <why>}` naming the part or the member, and leaves no partial
    directory and no parts behind; the snapshot `current` named before is untouched by a failure.
    """
    return _answer(_finish, root, payload)


def _finish(root: str | Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    digest = _digest_of(payload)
    total = _total_of(payload)
    incoming = efs.incoming_dir(root, digest)
    if not incoming.is_dir():
        raise SnapshotError(
            f"no chunks received for snapshot {_short(digest)}: {incoming} does not exist; send "
            "publish_m2_chunk first"
        )
    snapshot = efs.snapshot_dir(root, digest)
    partial = snapshot.with_name(snapshot.name + PARTIAL_SUFFIX)
    try:
        parts = _parts_of(incoming, total, digest)
        record = _extract(parts, partial, digest)
        try:
            (partial / efs.DIGEST_FILE).write_text(digest + "\n", encoding="utf-8")
        except OSError as exc:
            shutil.rmtree(partial, ignore_errors=True)
            raise SnapshotError(f"cannot write {efs.DIGEST_FILE}: {exc}") from exc
        _install(partial, snapshot)
        current = _repoint(root, snapshot)
    finally:
        shutil.rmtree(incoming, ignore_errors=True)
    m2 = record.kinds["m2"]
    return {
        "digest": digest,
        "snapshot": str(snapshot),
        "current": str(current),
        "files": m2.files,
        "bytes": m2.bytes,
        "kinds": {
            kind: {"files": entry.files, "bytes": entry.bytes}
            for kind, entry in record.kinds.items()
            if entry.files
        },
    }


__all__ = [
    "CHUNK_BYTES",
    "PARTIAL_SUFFIX",
    "PART_WIDTH",
    "Chunk",
    "SnapshotError",
    "describe_snapshot",
    "finish",
    "finish_payload",
    "iter_chunks",
    "receive_chunk",
    "snapshot_members",
    "tar_size",
]
