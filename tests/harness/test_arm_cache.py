"""Tests for `autonomous_agent/harness/arm_cache.py` - the per-trial dependency caches.

Every function under test touches `tmp_path` only: the baseline is a directory the test builds, the
destination is a directory the test names, and nothing under the operator's home is read, written or
spelled: nothing from the operator's `~/.m2` is ever mounted.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest

from autonomous_agent.harness import arm_cache
from autonomous_agent.harness.arm_cache import (
    ARM_CACHE_BASELINE_ENV,
    TrialCache,
    baseline_dir,
    cache_mounts,
    seed_trial_cache,
)
from autonomous_agent.harness.arm_container import CONTAINER_HOME


def _baseline(tmp_path: Path) -> Path:
    """A snapshot in the operator's shape: `m2/` is a whole `~/.m2` (with `repository/` inside),
    `npm/` a whole `~/.npm`, `go/` a whole `$GOPATH/pkg/mod`."""
    base = tmp_path / "baseline"
    (base / "m2" / "repository" / "org" / "x").mkdir(parents=True)
    (base / "m2" / "repository" / "org" / "x" / "x-1.0.jar").write_bytes(b"jar")
    (base / "npm" / "_cacache").mkdir(parents=True)
    (base / "npm" / "_cacache" / "index").write_text("npm", encoding="utf-8")
    (base / "go" / "cache" / "download").mkdir(parents=True)
    (base / "go" / "cache" / "download" / "list").write_text("go", encoding="utf-8")
    return base


def test_a_seeded_cache_is_a_copy_with_maven_offline(tmp_path: Path) -> None:
    base = _baseline(tmp_path)
    dest = tmp_path / "runs" / "smoketest-x-25092026T0516" / "cache-a-1"

    cache = seed_trial_cache(base, dest)

    assert cache == TrialCache(m2=dest / "m2", npm=dest / "npm", go=dest / "go", seeded=True)
    assert (dest / "m2" / "repository" / "org" / "x" / "x-1.0.jar").read_bytes() == b"jar"
    assert (dest / "npm" / "_cacache" / "index").read_text(encoding="utf-8") == "npm"
    assert (dest / "go" / "cache" / "download" / "list").read_text(encoding="utf-8") == "go"
    settings = (dest / "m2" / "settings.xml").read_text(encoding="utf-8")
    assert "<offline>true</offline>" in settings

    # A copy, not a link: the settings file was written to the copy only, and a trial's writes
    # never reach the baseline.
    assert not (base / "m2" / "settings.xml").exists()
    (dest / "m2" / "repository" / "new.jar").write_bytes(b"new")
    assert not (base / "m2" / "repository" / "new.jar").exists()

    # A baseline that carries its own settings.xml keeps it verbatim - "unless one exists".
    (base / "m2" / "settings.xml").write_text("<settings/>", encoding="utf-8")
    again = seed_trial_cache(base, tmp_path / "cache-b-1")
    assert again.seeded
    assert (again.m2 / "settings.xml").read_text(encoding="utf-8") == "<settings/>"

    # A baseline without an m2/ seeds what it holds and leaves Maven online: offline mode is a
    # statement about a seeded repository, not about the baseline having been named.
    partial = tmp_path / "partial-baseline"
    (partial / "npm").mkdir(parents=True)
    (partial / "npm" / "index").write_text("npm", encoding="utf-8")
    part = seed_trial_cache(partial, tmp_path / "cache-c-1")
    assert part.seeded
    assert (part.npm / "index").read_text(encoding="utf-8") == "npm"
    assert part.m2.is_dir() and list(part.m2.iterdir()) == []
    assert not (part.m2 / "settings.xml").exists()


def _make_read_only(root: Path) -> None:
    """Freeze a fixture the way the operator's recipe freezes the snapshot (`chmod -R a-w`):
    directories `0o555`, files `0o444`."""
    for dirpath, _dirnames, filenames in os.walk(root, topdown=False):
        for name in filenames:
            (Path(dirpath) / name).chmod(0o444)
        Path(dirpath).chmod(0o555)


def _make_writable(root: Path) -> None:
    for dirpath, _dirnames, filenames in os.walk(root):
        Path(dirpath).chmod(0o755)
        for name in filenames:
            (Path(dirpath) / name).chmod(0o644)


def _modes(root: Path) -> dict[str, int]:
    return {
        str(path.relative_to(root)): stat.S_IMODE(path.stat().st_mode)
        for path in sorted(root.rglob("*"))
    }


def _walk(root: Path) -> Iterator[Path]:
    yield root
    yield from sorted(root.rglob("*"))


def test_a_read_only_snapshot_seeds_a_writable_copy_and_stays_read_only(tmp_path: Path) -> None:
    """A snapshot with read-only modes seeds a copy the trial can write (`settings.xml` included);
    the snapshot itself keeps its modes.
    """
    base = _baseline(tmp_path)
    _make_read_only(base)
    before = _modes(base)
    dest = tmp_path / "runs" / "smoketest-x-27092026T1015" / "cache-a-1"
    try:
        cache = seed_trial_cache(base, dest)

        assert cache.seeded
        assert "<offline>true</offline>" in (dest / "m2" / "settings.xml").read_text(
            encoding="utf-8"
        )
        for kind in ("m2", "npm", "go"):
            for path in _walk(dest / kind):
                mode = stat.S_IMODE(path.stat().st_mode)
                assert mode & stat.S_IWUSR, f"{path.relative_to(dest)} is not owner-writable"
                if path.is_dir():
                    assert mode & stat.S_IXUSR, f"{path.relative_to(dest)} is not searchable"
        # The trial can write where Maven will: resolver metadata beside the artefacts.
        (dest / "m2" / "repository" / "org" / "x" / "resolver-status.properties").write_text(
            "ok", encoding="utf-8"
        )
        # The other bits are the snapshot's: group and others still cannot write.
        jar = dest / "m2" / "repository" / "org" / "x" / "x-1.0.jar"
        assert stat.S_IMODE(jar.stat().st_mode) == 0o644
        # The snapshot itself was read from only.
        assert _modes(base) == before
        assert not (base / "m2" / "settings.xml").exists()
    finally:
        _make_writable(base)


def test_reseeding_a_writable_copy_is_idempotent(tmp_path: Path) -> None:
    base = _baseline(tmp_path)
    _make_read_only(base)
    dest = tmp_path / "cache-a-1"
    try:
        first = seed_trial_cache(base, dest)
        settings = (dest / "m2" / "settings.xml").read_text(encoding="utf-8")
        (dest / "m2" / "repository" / "new.jar").write_bytes(b"new")
        tree = _modes(dest)

        second = seed_trial_cache(base, dest)

        assert second == first
        assert (dest / "m2" / "settings.xml").read_text(encoding="utf-8") == settings
        assert (dest / "m2" / "repository" / "new.jar").read_bytes() == b"new"
        assert _modes(dest) == tree
    finally:
        _make_writable(base)


def test_an_unset_baseline_yields_empty_caches_and_online_maven(tmp_path: Path) -> None:
    assert ARM_CACHE_BASELINE_ENV == "AA_ARM_CACHE_BASELINE"
    assert baseline_dir({}) is None
    assert baseline_dir({ARM_CACHE_BASELINE_ENV: ""}) is None, "empty counts as unset"

    dest = tmp_path / "cache-x-1"
    cache = seed_trial_cache(None, dest)

    assert cache.seeded is False
    assert (cache.m2, cache.npm, cache.go) == (dest / "m2", dest / "npm", dest / "go")
    for kind in (cache.m2, cache.npm, cache.go):
        assert kind.is_dir()
        assert list(kind.iterdir()) == []
    assert not (cache.m2 / "settings.xml").exists(), "no settings.xml means Maven online"

    # Seeding the same destination twice is idempotent (dirs_exist_ok), not an error.
    assert seed_trial_cache(None, dest) == cache


def test_a_missing_baseline_directory_is_a_named_error(tmp_path: Path) -> None:
    missing = tmp_path / "no-such-baseline"
    with pytest.raises(ValueError, match=ARM_CACHE_BASELINE_ENV) as excinfo:
        baseline_dir({ARM_CACHE_BASELINE_ENV: str(missing)})
    assert str(missing) in str(excinfo.value)

    a_file = tmp_path / "a-file"
    a_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match=ARM_CACHE_BASELINE_ENV):
        baseline_dir({ARM_CACHE_BASELINE_ENV: str(a_file)})

    # A present directory is handed back as a Path.
    present = tmp_path / "present"
    present.mkdir()
    assert baseline_dir({ARM_CACHE_BASELINE_ENV: str(present)}) == present

    # The seeder refuses the same misconfiguration before creating anything, rather than seeding
    # nothing in silence and letting the trial look warm.
    dest = tmp_path / "cache-a-1"
    with pytest.raises(ValueError, match=ARM_CACHE_BASELINE_ENV):
        seed_trial_cache(missing, dest)
    assert not dest.exists()


def test_cache_mounts_land_under_the_agent_home(tmp_path: Path) -> None:
    dest = tmp_path / "cache-a-1"
    cache = seed_trial_cache(None, dest)

    mounts = cache_mounts(cache)

    assert mounts == [
        (dest / "m2", f"{CONTAINER_HOME}/.m2"),
        (dest / "npm", f"{CONTAINER_HOME}/.npm"),
        (dest / "go", f"{CONTAINER_HOME}/go/pkg/mod"),
    ]
    assert [target for _, target in mounts] == [
        "/home/agent/.m2",
        "/home/agent/.npm",
        "/home/agent/go/pkg/mod",
    ]
    # Every host side is the trial's own directory - nothing under the operator's home is mounted -
    # and the module never asks where that home is.
    for host, _ in mounts:
        assert host.is_relative_to(dest)
    source = Path(arm_cache.__file__).read_text(encoding="utf-8")
    for forbidden in ("Path.home", "expanduser", "os.environ"):
        assert forbidden not in source, forbidden


# --- Cache baseline recorded ---------------------------------------------------------------------------
# The snapshot is described once per run - counts, bytes, newest mtime per kind, and a digest over the
# `m2/repository` manifest (paths and sizes, never contents) - so a run says which snapshot seeded its
# arms and two runs on different snapshots are never pooled. Every test builds its snapshot under
# `tmp_path`; the operator's real one is never read.

import hashlib
import json
from datetime import UTC, datetime

from autonomous_agent.harness.arm_cache import (
    MAVEN_CLAUSE_TEMPLATE,
    BaselineRecord,
    KindRecord,
    cache_baseline_deviation,
    describe_baseline,
    digest_of_meta,
)


def test_describe_baseline_counts_sizes_and_digests_the_repository_manifest(tmp_path: Path) -> None:
    base = _baseline(tmp_path)
    (base / "m2" / "repository" / "org" / "y").mkdir(parents=True)
    (base / "m2" / "repository" / "org" / "y" / "y-2.0.jar").write_bytes(b"jarjar")
    (base / "m2" / "settings-docker.xml").write_text("<settings/>", encoding="utf-8")

    record = describe_baseline(base)

    assert record is not None and record.path == str(base)
    assert record.kinds["m2"] == KindRecord(
        files=3, bytes=3 + 6 + len("<settings/>"), newest_mtime=record.kinds["m2"].newest_mtime
    )
    assert record.kinds["m2"].newest_mtime is not None
    assert record.kinds["npm"].files == 1 and record.kinds["npm"].bytes == 3
    assert record.kinds["go"].files == 1 and record.kinds["go"].bytes == 2
    assert (
        record.digest_files == 2
    ), "the manifest is m2/repository only - settings.xml is not in it"
    assert len(record.digest) == 64 and set(record.digest) <= set("0123456789abcdef")
    assert record.short == record.digest[:12]
    assert record.maven_offline is True
    assert record.m2_bytes == record.kinds["m2"].bytes
    assert record.newest_mtime == max(
        k.newest_mtime for k in record.kinds.values() if k.newest_mtime is not None
    )
    manifest = "\n".join(sorted(["org/x/x-1.0.jar\t3", "org/y/y-2.0.jar\t6"]))
    assert record.digest == hashlib.sha256(manifest.encode("utf-8")).hexdigest()
    assert describe_baseline(base) == record, "deterministic: the walk order is not in the digest"

    payload = json.loads(json.dumps(record.as_dict()))
    assert payload["digest"] == record.digest and payload["kinds"]["m2"]["files"] == 3
    assert BaselineRecord.from_dict(payload) == record
    assert digest_of_meta({"arm_cache_baseline": payload}) == record.digest
    assert digest_of_meta({"arm_cache_baseline": "unset"}) == ""
    assert digest_of_meta({}) == "" and digest_of_meta({"arm_cache_baseline": None}) == ""


def test_the_digest_follows_paths_and_sizes_not_contents(tmp_path: Path) -> None:
    base = _baseline(tmp_path)
    before = describe_baseline(base)
    assert before is not None
    jar = base / "m2" / "repository" / "org" / "x" / "x-1.0.jar"

    jar.write_bytes(b"JAR")  # same size, other bytes
    same = describe_baseline(base)
    assert same is not None and same.digest == before.digest

    jar.write_bytes(b"jar!")  # a size change
    grown = describe_baseline(base)
    assert grown is not None and grown.digest != before.digest

    (base / "m2" / "repository" / "org" / "x" / "x-1.1.jar").write_bytes(b"jar")  # a new path
    added = describe_baseline(base)
    assert added is not None and added.digest not in (before.digest, grown.digest)

    # npm and go are counted but are not in the digest: two snapshots with the same repository
    # and different npm caches share a digest.
    twin = tmp_path / "twin"
    (twin / "m2" / "repository" / "org" / "x").mkdir(parents=True)
    (twin / "m2" / "repository" / "org" / "x" / "x-1.0.jar").write_bytes(b"jar!")
    (twin / "m2" / "repository" / "org" / "x" / "x-1.1.jar").write_bytes(b"jar")
    (twin / "npm").mkdir()
    (twin / "npm" / "other").write_text("npm-npm", encoding="utf-8")
    twin_record = describe_baseline(twin)
    assert twin_record is not None
    assert twin_record.digest == added.digest
    assert twin_record.kinds["npm"].bytes != added.kinds["npm"].bytes
    assert twin_record.kinds["go"] == KindRecord(files=0, bytes=0, newest_mtime=None)


def test_describe_baseline_is_none_when_unset_and_refuses_an_absent_directory(
    tmp_path: Path,
) -> None:
    assert describe_baseline(None) is None
    with pytest.raises(ValueError, match=ARM_CACHE_BASELINE_ENV):
        describe_baseline(tmp_path / "no-such-snapshot")

    # A snapshot without an m2/: Maven stays online (seed_trial_cache's rule), the manifest is empty
    # and its digest is the empty manifest's - a value, not an absence, so two such snapshots agree.
    partial = tmp_path / "partial"
    (partial / "npm").mkdir(parents=True)
    (partial / "npm" / "index").write_text("npm", encoding="utf-8")
    record = describe_baseline(partial)
    assert record is not None
    assert record.maven_offline is False and record.digest_files == 0
    assert record.kinds["m2"] == KindRecord(files=0, bytes=0, newest_mtime=None)
    assert record.digest == hashlib.sha256(b"").hexdigest()
    assert record.m2_bytes == 0


def test_the_cache_baseline_deviation_names_the_snapshot_or_says_online(tmp_path: Path) -> None:
    base = _baseline(tmp_path)
    record = describe_baseline(base)
    assert record is not None and record.newest_mtime is not None

    text = cache_baseline_deviation(record)
    assert text.startswith(f"Maven ran offline from snapshot {record.short} (")
    assert f"{record.m2_bytes:,} bytes" in text
    day = datetime.fromtimestamp(record.newest_mtime, tz=UTC).strftime("%Y-%m-%d")
    assert f"newest file {day}" in text
    assert text.endswith(")")

    assert cache_baseline_deviation(None) == "Maven ran online: no snapshot was seeded"

    partial = tmp_path / "partial"
    (partial / "go").mkdir(parents=True)
    no_m2 = describe_baseline(partial)
    assert no_m2 is not None
    assert cache_baseline_deviation(no_m2) == (
        f"Maven ran online: snapshot {no_m2.short} holds no m2/"
    )

    # The clause the rendered contained-arms deviation replaces.
    assert MAVEN_CLAUSE_TEMPLATE == "Maven runs offline when `AA_ARM_CACHE_BASELINE` is seeded"
