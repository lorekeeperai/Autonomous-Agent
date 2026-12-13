"""The operator's Maven
snapshot shipped to the shared file system in chunks and verified - `m2_snapshot.iter_chunks` on the
operator's side, `receive_chunk` and `finish` on the orchestrator's, and the two actions
`publish_m2_chunk` / `publish_m2_finish` the orchestrator dispatches to them.

A fixture snapshot in `arm_cache`'s shape (a dozen small files under `m2/repository`, one under `npm/`)
is streamed with `chunk_bytes=4096` so the tar crosses several chunk boundaries; the digest is
`arm_cache.describe_baseline`'s, so what `finish` writes is what the preflight's `maven_snapshot` check
reads. Everything runs on a temporary root; no AWS, no docker.
"""

from __future__ import annotations

import base64
import io
import re
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.harness.arm_cache import ARM_CACHE_BASELINE_ENV, describe_baseline
from extensions.agentcore import efs, m2_snapshot, orchestrator_server
from extensions.agentcore.constants import (
    ACTION_PUBLISH_M2_CHUNK,
    ACTION_PUBLISH_M2_FINISH,
    ACTIONS,
)
from extensions.agentcore.m2_snapshot import (
    CHUNK_BYTES,
    Chunk,
    SnapshotError,
    finish,
    finish_payload,
    iter_chunks,
    receive_chunk,
)
from extensions.agentcore.runtime_app import FakeApp

INVOCATION = "aa-20261030T180000-0123456789abcdef0123456789abcdef"
CHUNK = 4096
#: A group path long enough that `m2/repository/<it>/...` exceeds the 100 characters a ustar name
#: holds, so the tar carries a pax extended header for it (the real repository has many such paths).
LONG_GROUP = "org/" + "/".join(f"segment-{i:02d}-of-a-long-group-id" for i in range(5))


# -- fixtures -----------------------------------------------------------------------------------------


def _write_snapshot(base: Path, *, extra: tuple[str, ...] = ()) -> Path:
    """`<base>/m2/repository/...` with twelve files (one empty, several longer than a chunk, one on a
    long path) and `npm/_cacache/index`; `extra` adds more repository files (a different digest)."""
    repository = base / "m2" / "repository"
    pattern = bytes(range(256))
    files: dict[str, bytes] = {
        f"org/example/dep{i}/1.{i}/dep{i}-1.{i}.jar": pattern * (i * 3) for i in range(10)
    }
    files[f"{LONG_GROUP}/artifact/2.0/artifact-2.0.jar"] = pattern * 25
    files["org/example/dep1/1.1/_remote.repositories"] = b"dep1-1.1.jar>central=\n"
    for name in extra:
        files[name] = b"extra " + name.encode("utf-8")
    for relative, data in files.items():
        target = repository / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    npm = base / "npm" / "_cacache" / "index"
    npm.parent.mkdir(parents=True, exist_ok=True)
    npm.write_text("npm index\n", encoding="utf-8")
    return base


def _files_under(base: Path) -> dict[str, bytes]:
    return {
        p.relative_to(base).as_posix(): p.read_bytes()
        for p in sorted(base.rglob("*"))
        if p.is_file()
    }


def _raw_chunks(raw: bytes, digest: str, chunk_bytes: int = CHUNK) -> list[dict[str, Any]]:
    """What a sender would post for `raw` under `digest`: the chunk payloads, in order."""
    total = -(-len(raw) // chunk_bytes)
    return [
        {
            "action": ACTION_PUBLISH_M2_CHUNK,
            "digest": digest,
            "index": index,
            "total": total,
            "data": base64.b64encode(raw[index * chunk_bytes : (index + 1) * chunk_bytes]).decode(
                "ascii"
            ),
        }
        for index in range(total)
    ]


def _tar_of(members: list[tuple[str, bytes]]) -> bytes:
    """A tar with exactly these member names - `../x` and `/etc/x` included, as an attacker writes."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _root(tmp_path: Path, name: str = "aa") -> Path:
    root = tmp_path / name
    efs.ensure_layout(root)
    return root


def _publish(root: Path, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    for payload in chunks:
        receive_chunk(root, payload)
    return finish(root, finish_payload(chunks[0]["digest"], chunks[0]["total"]))


def _entries(root: Path) -> list[str]:
    return sorted(p.name for p in (root / efs.M2_DIR).iterdir())


def _refused(answer: dict[str, Any], pattern: str) -> str:
    """The receiver answers a refusal as `error` (the orchestrator's shape); it never raises."""
    assert "error" in answer, answer
    assert re.search(pattern, answer["error"]), (pattern, answer["error"])
    return str(answer["error"])


# -- the round trip -----------------------------------------------------------------------------------


def test_a_snapshot_round_trips_in_chunks_and_current_is_repointed(tmp_path: Path) -> None:
    snapshot = _write_snapshot(tmp_path / "aa-arm-cache-baseline")
    record = describe_baseline(snapshot)
    assert record is not None and record.kinds["m2"].files == 12
    assert (
        CHUNK_BYTES == 64 * 2**20
    ), "the design's chunk: base64 of 64 MiB stays under the 100 MB cap"

    chunks = list(iter_chunks(snapshot, chunk_bytes=CHUNK))
    assert len(chunks) > 3, "the fixture must cross several chunk boundaries"
    assert all(isinstance(c, Chunk) for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert {c.total for c in chunks} == {len(chunks)}
    assert {c.digest for c in chunks} == {record.digest}, "the chunk digest is describe_baseline's"
    decoded = [base64.b64decode(c.data, validate=True) for c in chunks]
    assert all(len(part) == CHUNK for part in decoded[:-1]) and 0 < len(decoded[-1]) <= CHUNK
    raw = b"".join(decoded)
    assert len(raw) % tarfile.RECORDSIZE == 0, "an uncompressed tar, record-padded"
    with tarfile.open(fileobj=io.BytesIO(), mode="w", format=tarfile.PAX_FORMAT) as probe:
        members = m2_snapshot.snapshot_members(snapshot)
        infos = [probe.gettarinfo(str(path), arcname=name) for path, name in members]
    assert m2_snapshot.tar_size(infos) == len(raw), "the total is exact before a byte is read"
    assert m2_snapshot.TAR_FORMAT == tarfile.PAX_FORMAT, "pax headers carry the long paths"
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r") as tar:
        names = sorted(m.name for m in tar.getmembers())
    assert names == sorted(_files_under(snapshot)), "files only, under m2/ and npm/, relative"
    payload = chunks[0].as_payload()
    assert payload["action"] == ACTION_PUBLISH_M2_CHUNK
    assert set(payload) == {"action", "digest", "index", "total", "data"}
    assert chunks[0].data_b64 == chunks[0].data
    assert finish_payload(record.digest, len(chunks)) == {
        "action": ACTION_PUBLISH_M2_FINISH,
        "digest": record.digest,
        "total": len(chunks),
    }

    # Received one by one: every answer counts what arrived; the parts are `<index:05d>`.
    root = _root(tmp_path)
    incoming = efs.incoming_dir(root, record.digest)
    for n, chunk in enumerate(chunks, start=1):
        answer = receive_chunk(root, chunk.as_payload())
        assert answer["received"] == n and answer["index"] == chunk.index
        assert answer["digest"] == record.digest and answer["total"] == len(chunks)
        assert (incoming / f"{chunk.index:05d}").is_file()
    assert sorted(p.name for p in incoming.iterdir()) == [f"{i:05d}" for i in range(len(chunks))]
    # A re-sent part (a retry) is admitted and changes nothing.
    assert receive_chunk(root, chunks[1].as_payload())["received"] == len(chunks)

    result = finish(root, finish_payload(record.digest, len(chunks)))
    published = efs.snapshot_dir(root, record.digest)
    assert result["digest"] == record.digest
    assert result["files"] == record.kinds["m2"].files == 12
    assert result["bytes"] == record.kinds["m2"].bytes
    assert result["current"] == str(root / efs.M2_DIR / efs.CURRENT_SNAPSHOT)
    assert result["snapshot"] == str(published)
    assert efs.current_snapshot(root) == published, "current -> the snapshot"
    assert (root / efs.M2_DIR / efs.CURRENT_SNAPSHOT).is_symlink()
    assert (published / efs.DIGEST_FILE).read_text(encoding="utf-8").strip() == record.digest
    assert _files_under(published / "m2") == _files_under(snapshot / "m2"), "byte-identical"
    assert _files_under(published / "npm") == _files_under(snapshot / "npm"), "npm/ shipped too"
    assert not incoming.exists(), "the incoming directory is gone"
    assert _entries(root) == [efs.CURRENT_SNAPSHOT, published.name], "no .partial, no staging"
    verified = describe_baseline(published)
    assert verified is not None and verified.digest == record.digest
    # And the orchestrator names it: the harness prints `cache baseline: snapshot ...`.
    defaults = orchestrator_server.process_environment_defaults(root)
    assert defaults[ARM_CACHE_BASELINE_ENV] == str(root / efs.M2_DIR / efs.CURRENT_SNAPSHOT)

    # A second publish of another snapshot re-points `current`; the first stays on disk.
    second = _write_snapshot(tmp_path / "second", extra=("org/example/more/1.0/more-1.0.jar",))
    second_record = describe_baseline(second)
    assert second_record is not None and second_record.digest != record.digest
    second_result = _publish(root, [c.as_payload() for c in iter_chunks(second, chunk_bytes=CHUNK)])
    assert second_result["files"] == 13
    assert efs.current_snapshot(root) == efs.snapshot_dir(root, second_record.digest)
    assert _entries(root) == sorted(
        [efs.CURRENT_SNAPSHOT, published.name, efs.snapshot_dir(root, second_record.digest).name]
    )
    # Re-publishing the current snapshot replaces its directory in place and keeps `current`.
    again = _publish(root, [c.as_payload() for c in iter_chunks(second, chunk_bytes=CHUNK)])
    assert again["digest"] == second_record.digest
    assert efs.current_snapshot(root) == efs.snapshot_dir(root, second_record.digest)
    assert len(_entries(root)) == 3, "no .replaced leftovers"


def test_the_orchestrator_dispatches_both_actions(tmp_path: Path) -> None:
    assert ACTION_PUBLISH_M2_CHUNK in orchestrator_server.ALL_ACTIONS
    assert ACTION_PUBLISH_M2_FINISH in orchestrator_server.ALL_ACTIONS
    assert (
        ACTION_PUBLISH_M2_CHUNK not in ACTIONS and ACTION_PUBLISH_M2_FINISH not in ACTIONS
    ), "the orchestrator's own actions, like list_runs: no client subcommand"
    snapshot = _write_snapshot(tmp_path / "snapshot")
    root = _root(tmp_path)
    state = orchestrator_server.ServerState(app=FakeApp(), root=root, env={})
    context = SimpleNamespace(session_id=INVOCATION)

    def invoke(payload: dict[str, Any]) -> dict[str, Any]:
        return orchestrator_server.handle_invocation(payload, context, state=state)

    chunks = list(iter_chunks(snapshot, chunk_bytes=CHUNK))
    for chunk in chunks:
        answer = invoke(chunk.as_payload())
        assert answer["invocation_id"] == INVOCATION and not answer.get("error"), answer
        assert answer["received"] == chunk.index + 1
    answer = invoke(finish_payload(chunks[0].digest, chunks[0].total))
    assert answer["invocation_id"] == INVOCATION and not answer.get("error"), answer
    assert answer["digest"] == chunks[0].digest and answer["files"] == 12
    assert efs.current_snapshot(root) == efs.snapshot_dir(root, chunks[0].digest)

    # Refusals come back as the orchestrator's `error`, the id kept, naming what was wrong.
    refused = invoke({"action": ACTION_PUBLISH_M2_CHUNK, "digest": "nope", "index": 0, "total": 1})
    assert refused["invocation_id"] == INVOCATION and "digest" in refused["error"]
    refused = invoke({"action": ACTION_PUBLISH_M2_FINISH, "digest": "f" * 64, "total": 1})
    assert refused["invocation_id"] == INVOCATION and "no chunks" in refused["error"]


# -- refusals -----------------------------------------------------------------------------------------


def test_a_tampered_part_a_gap_and_an_escaping_member_are_refused(tmp_path: Path) -> None:
    snapshot = _write_snapshot(tmp_path / "snapshot")
    record = describe_baseline(snapshot)
    assert record is not None
    digest = record.digest
    root = _root(tmp_path)
    chunks = [c.as_payload() for c in iter_chunks(snapshot, chunk_bytes=CHUNK)]
    total = len(chunks)

    # Malformed payloads, each refused by name before anything is written.
    good = chunks[0]
    for field, value, word in (
        ("digest", "abc", "digest"),
        ("digest", "G" * 64, "digest"),
        ("digest", "A" * 64, "digest"),
        ("digest", "../" + "a" * 61, "digest"),
        ("digest", 7, "digest"),
        ("digest", None, "digest"),
        ("index", -1, "index"),
        ("index", total, "index"),
        ("index", "0", "index"),
        ("index", True, "index"),
        ("total", 0, "total"),
        ("total", "3", "total"),
        ("data", 12, "data"),
        ("data", "%%%not base64%%%", "data"),
        ("data", "", "data"),
    ):
        _refused(receive_chunk(root, {**good, field: value}), word)
    assert _entries(root) == [], "nothing written for a refused chunk"
    for payload, word in (
        ({"digest": "abc", "total": 1}, "digest"),
        ({"digest": digest, "total": 0}, "total"),
        ({"digest": digest, "total": None}, "total"),
        ({"digest": digest, "total": 1}, "no chunks"),
    ):
        _refused(finish(root, payload), word)

    # Out of order: chunk 1 before chunk 0 is refused; the directory stays empty of parts.
    _refused(receive_chunk(root, chunks[1]), "out of order")
    assert not efs.incoming_dir(root, digest).exists()

    # A gap: 0 and 1 of n received, finish names the missing part and discards the rest.
    assert "error" not in receive_chunk(root, chunks[0])
    assert "error" not in receive_chunk(root, chunks[1])
    _refused(finish(root, {"digest": digest, "total": total}), r"chunk 2 of \d+ .*missing")
    assert _entries(root) == [], "the parts of a failed publish are discarded"
    # A total that disagrees with what arrived.
    receive_chunk(root, chunks[0])
    receive_chunk(root, chunks[1])
    _refused(finish(root, {"digest": digest, "total": 1}), "2 parts")
    assert _entries(root) == []

    # A tampered part: the first part's base64 reversed. Its padding lands first, so the
    # part is refused as not base64 and every later chunk as out of order; finish finds no chunks.
    reversed_first = {**chunks[0], "data": chunks[0]["data"][::-1]}
    _refused(receive_chunk(root, reversed_first), "base64")
    for payload in chunks[1:]:
        _refused(receive_chunk(root, payload), "out of order")
    _refused(finish(root, {"digest": digest, "total": total}), "no chunks")
    assert _entries(root) == [] and efs.current_snapshot(root) is None

    # A truncated tar (cut inside a member's data): refused, the partial directory is removed. A cut
    # that drops only the trailing NUL padding is a complete archive and is not a truncation.
    raw = b"".join(base64.b64decode(c["data"]) for c in chunks)
    truncated = _raw_chunks(raw[: len(raw) // 2], digest)
    _refused(_publish(root, truncated), "discarded")
    assert _entries(root) == [] and efs.current_snapshot(root) is None

    # The good publish, so the refusals below are measured against a live `current`.
    assert "error" not in _publish(root, chunks)
    published = efs.snapshot_dir(root, digest)
    assert efs.current_snapshot(root) == published
    before = _files_under(published)

    # Tampered: another snapshot's tar posted under this digest - the extracted tree digests to a
    # different number, the partial directory goes, the published snapshot and `current` stand.
    other = _write_snapshot(tmp_path / "other", extra=("org/example/x/1/x-1.jar",))
    other_record = describe_baseline(other)
    assert other_record is not None and other_record.digest != digest
    forged = [{**c.as_payload(), "digest": digest} for c in iter_chunks(other, chunk_bytes=CHUNK)]
    error = _refused(_publish(root, forged), other_record.digest[:12])
    assert digest[:12] in error, "both digests are named"
    assert _entries(root) == [efs.CURRENT_SNAPSHOT, published.name]
    assert efs.current_snapshot(root) == published and _files_under(published) == before

    # Escaping members: `../x`, an absolute name and a top-level file outside m2/, npm/, go/.
    claimed = "0" * 64
    for members, word in (
        ([("m2/repository/a.jar", b"a"), ("../x", b"evil")], "../x"),
        ([("/etc/passwd", b"root")], "etc/passwd"),
        ([("m2/repository/a.jar", b"a"), ("digest.txt", b"0" * 64)], "digest.txt"),
    ):
        _refused(_publish(root, _raw_chunks(_tar_of(members), claimed)), re.escape(word))
        assert not efs.snapshot_dir(root, claimed).exists()
        assert not efs.incoming_dir(root, claimed).exists()
        assert not (root / efs.M2_DIR / "x").exists() and not (root / "x").exists()
        assert not (tmp_path / "x").exists()
    assert _entries(root) == [efs.CURRENT_SNAPSHOT, published.name]
    assert efs.current_snapshot(root) == published and _files_under(published) == before

    # The sender's side refuses what is not a snapshot.
    with pytest.raises(SnapshotError, match="m2/repository"):
        list(iter_chunks(tmp_path / "empty-dir-that-is-made", chunk_bytes=CHUNK))
    (tmp_path / "not-a-snapshot").mkdir()
    with pytest.raises(SnapshotError, match="m2/repository"):
        list(iter_chunks(tmp_path / "not-a-snapshot", chunk_bytes=CHUNK))
