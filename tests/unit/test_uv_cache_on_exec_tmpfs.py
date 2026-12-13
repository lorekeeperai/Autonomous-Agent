"""*uv cache on the exec tmpfs*: the role containers point `uv` at the
per-container `/tmp` tmpfs, the only one mounted with `exec`, so a `uvx`-launched tool can run the
entry script it has just installed; `/home/agent/.cache` keeps no `exec`. Without the redirect a
`uvx`-launched tool installs and then fails with `Failed to spawn … Permission denied (os error 13)`.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.containers import (
    CACHE_TMPFS_OPTIONS,
    CONTAINER_HOME,
    CONTAINER_UV_CACHE_DIR,
    TMP_TMPFS_OPTIONS,
    TMPFS_OPTIONS,
    TOOL_CACHE_ENV,
    AgentMounts,
    agent_env,
    foreign_host_paths,
)

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = ("docs/architecture.md", "docs/gotchas.md")
CREDS = {
    "AWS_ACCESS_KEY_ID": "AKIA",
    "AWS_SECRET_ACCESS_KEY": "s",
    "AWS_SESSION_TOKEN": "t",
}


def test_the_role_container_env_points_uv_at_the_exec_tmpfs() -> None:
    env = agent_env(region="us-east-1")
    assert env["UV_CACHE_DIR"] == CONTAINER_UV_CACHE_DIR == "/tmp/uv-cache"
    assert CONTAINER_UV_CACHE_DIR.startswith("/tmp/"), "the cache must land on the exec tmpfs"
    # Present whatever else the caller passes, and nothing else new.
    full = agent_env(
        region="us-east-1",
        credentials=CREDS,
        lorekeeper={"LOREKEEPER_S3_KB_BUCKET": "b"},
        extra={"AA_AGENT_KIND": "role"},
    )
    assert full["UV_CACHE_DIR"] == "/tmp/uv-cache"
    assert set(full) - set(env) == {*CREDS, "LOREKEEPER_S3_KB_BUCKET", "AA_AGENT_KIND"}


def test_the_host_path_audit_knows_the_uv_cache_and_still_flags_other_tmp_paths(
    tmp_path: Path,
) -> None:
    mounts = AgentMounts(tmp_path / "agent", shared=tmp_path / "shared", workspace=tmp_path / "ws")
    assert foreign_host_paths(["-e", f"UV_CACHE_DIR={CONTAINER_UV_CACHE_DIR}"], mounts) == []
    assert foreign_host_paths(["-e", f"X={CONTAINER_UV_CACHE_DIR}/archive-v0"], mounts) == []
    assert foreign_host_paths(["-e", "X=/tmp/other"], mounts) == [
        "/tmp/other"
    ], "a leak stays a leak"
    assert foreign_host_paths(["-e", "X=/tmp/uv-cache2"], mounts) == ["/tmp/uv-cache2"]


def test_the_mounts_keep_exec_on_tmp_only() -> None:
    assert "exec" in TMP_TMPFS_OPTIONS.split(",")
    assert "exec" not in CACHE_TMPFS_OPTIONS.split(","), "the 25/09/2026 hardening stays"
    assert TMPFS_OPTIONS["/tmp"] == TMP_TMPFS_OPTIONS
    assert TMPFS_OPTIONS[f"{CONTAINER_HOME}/.cache"] == CACHE_TMPFS_OPTIONS
    assert not CONTAINER_UV_CACHE_DIR.startswith(CONTAINER_HOME)


def test_exit_criteria_uv_cache_on_exec_tmpfs() -> None:
    assert TOOL_CACHE_ENV == {"UV_CACHE_DIR": "/tmp/uv-cache"}
    assert agent_env(region="r")["UV_CACHE_DIR"].startswith("/tmp/")
    assert "exec" in TMP_TMPFS_OPTIONS.split(",")
    assert "exec" not in CACHE_TMPFS_OPTIONS.split(",")
    for name in OPERATOR_DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        for needle in ("UV_CACHE_DIR", "uv-cache"):
            assert needle in text, f"{name} lacks {needle!r}"
