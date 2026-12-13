"""Image cleanup prunes the build cache.

Tags that `cleanup.sh` deletes stay on disk as Build Cache unless the builder is pruned, so
`extensions/agentcore/images/cleanup.sh` runs
`docker builder prune -f --filter until=24h` after `docker image prune -f` (and names it in the dry-run
plan), and never `docker system prune`.

The script is copied into a scratch tree and run with fake `docker`, `pgrep` and `python3` on PATH that
record their argv: no real docker command runs.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLEANUP_SH = ROOT / "extensions" / "agentcore" / "images" / "cleanup.sh"
BUILDER_PRUNE = "docker builder prune -f --filter until=24h"

_RECORDER = """#!/usr/bin/env bash
printf '%s %s\\n' "$(basename "$0")" "$*" >> "$AA_FAKE_LOG"
exit 0
"""


def _run_cleanup(tmp_path: Path, *args: str) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run a copy of cleanup.sh (repo = the scratch tree, no .venv → `python3`) with recording fakes."""
    scratch = tmp_path / "repo"
    images = scratch / "extensions" / "agentcore" / "images"
    images.mkdir(parents=True)
    script = images / "cleanup.sh"
    shutil.copy2(CLEANUP_SH, script)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for name in ("docker", "pgrep", "python3"):
        fake = fake_bin / name
        fake.write_text(_RECORDER, encoding="utf-8")
        fake.chmod(0o755)
    log = tmp_path / "calls.log"
    log.touch()
    env = {
        "PATH": f"{fake_bin}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "AA_FAKE_LOG": str(log),
        "HOME": str(tmp_path),
    }
    proc = subprocess.run(
        ["bash", str(script), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    return proc, log.read_text(encoding="utf-8").splitlines()


def test_cleanup_prunes_the_builder_cache(tmp_path: Path) -> None:
    proc, calls = _run_cleanup(tmp_path, "--keep", "2026-11-868b1d8")
    assert proc.returncode == 0, proc.stderr
    docker = [c for c in calls if c.startswith("docker ")]
    assert "docker image prune -f" in docker
    assert BUILDER_PRUNE in docker
    # after the image prune, before the plan's `docker system df (after)`
    assert docker.index(BUILDER_PRUNE) > docker.index("docker image prune -f")
    assert docker[-1] == "docker system df"
    assert docker.index(BUILDER_PRUNE) < len(docker) - 1
    assert not [c for c in docker if c.startswith("docker system prune")]
    assert BUILDER_PRUNE in proc.stdout


def test_dry_run_names_the_builder_prune(tmp_path: Path) -> None:
    proc, calls = _run_cleanup(tmp_path, "--dry-run", "--keep", "2026-11-868b1d8")
    assert proc.returncode == 0, proc.stderr
    docker = [c for c in calls if c.startswith("docker ")]
    assert not [c for c in docker if " prune" in c], docker
    assert f"dry run - {BUILDER_PRUNE} skipped" in proc.stdout
    # the plan still runs with --dry-run
    assert [c for c in calls if c.startswith("python3 ") and "--dry-run" in c]


def test_exit_criteria_cleanup_prunes_build_cache(tmp_path: Path) -> None:
    subprocess.run(["bash", "-n", str(CLEANUP_SH)], check=True)
    text = CLEANUP_SH.read_text(encoding="utf-8")
    commands = [ln.strip() for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    assert [ln for ln in commands if ln == BUILDER_PRUNE]
    assert not [ln for ln in commands if "docker system prune" in ln]
    header = "\n".join(ln for ln in text.splitlines()[:40] if ln.startswith("#"))
    assert BUILDER_PRUNE in header, f"cleanup.sh header lacks {BUILDER_PRUNE!r}"
    proc, calls = _run_cleanup(tmp_path, "--keep", "2026-11-868b1d8")
    assert proc.returncode == 0, proc.stderr
    assert f"docker {BUILDER_PRUNE.removeprefix('docker ')}" in calls
