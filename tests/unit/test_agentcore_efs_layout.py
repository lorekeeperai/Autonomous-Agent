"""The AgentCore EFS layout
and the mount arguments.

`extensions.agentcore.efs` spells the shared file system once - the three mount points, the five
top-level directories, a run directory in `ledger.new_run`'s shape, the invocation directory, the
`under` check the agent server runs on every path it is handed, and the digest `publish_config`
answers. `agent_main.main` takes `--workspace`/`--shared` because `container_mounts`' `os.path.ismount`
probe says nothing on one shared mount; `agent_protocol.container_settings` has an EFS variant, used
only when its arguments are given.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import agent_main
from autonomous_agent.agent_main import main
from autonomous_agent.agent_protocol import (
    AGENT_ARTIFACTS_SUBDIR,
    AGENT_RUNS_SUBDIR,
    AgentOutput,
    container_settings,
    settings_from_json,
    settings_to_json,
)
from autonomous_agent.config import Settings
from autonomous_agent.containers import CONTAINER_LOREKEEPER_PYTHON
from extensions.agentcore import constants, efs
from extensions.agentcore.efs import (
    CONFIG_ADMIN_ROOT,
    CONFIG_ROOT,
    EFS_ROOT,
    LAYOUT,
    RunPaths,
    config_digest,
    ensure_layout,
    invocation_dir,
    run_paths,
    under,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a-model",
            "AA_IMPLEMENTER_MODEL": "i-model",
            "AA_SANDBOX_IMAGE": "maven:3.9.9-amazoncorretto-21",
            "AA_SANDBOX_CACHE_MOUNT": str(tmp_path / "m2") + ":/root/.m2",
            "AA_CONTAINED_ROLES": "1",
            "AA_FAN_OUT_DEVELOPERS": "1",
            "AA_MAVEN_CACHE_DIR": str(tmp_path / "host-m2"),
        }
    )


# --- the layout -------------------------------------------------------------------------------------


def test_layout_and_run_paths(tmp_path: Path) -> None:
    # The three mount points and the five directories, spelled once.
    assert EFS_ROOT == "/mnt/aa"
    assert CONFIG_ROOT == "/mnt/aa-config"
    assert CONFIG_ADMIN_ROOT == "/mnt/aa-config-admin"
    assert LAYOUT == ("runs", "invocations", "corpora", "m2", "reports")

    root = tmp_path / "efs"
    assert ensure_layout(root) == root
    for name in LAYOUT:
        assert (root / name).is_dir(), name
    assert sorted(p.name for p in root.iterdir()) == sorted(LAYOUT)
    # Idempotent: a second call on a populated file system changes nothing and raises nothing.
    marker = root / "runs" / "keep"
    marker.write_text("x", encoding="utf-8")
    assert ensure_layout(root) == root
    assert marker.read_text(encoding="utf-8") == "x"
    assert sorted(p.name for p in root.iterdir()) == sorted(LAYOUT)
    # The default root is the production mount; no directory is created for the mere lookup.
    assert run_paths("r1").run_dir == Path(EFS_ROOT) / "runs" / "r1"

    # A run directory in exactly `ledger.new_run`'s shape, plus `launches.jsonl`.
    paths = run_paths("r1", root=root)
    assert isinstance(paths, RunPaths)
    assert paths.run_dir == root / "runs" / "r1"
    assert paths.agents == root / "runs" / "r1" / "agents"
    assert paths.workspace == root / "runs" / "r1" / "workspace"
    assert paths.shared == root / "runs" / "r1" / "shared"
    assert paths.trace == root / "runs" / "r1" / "trace.jsonl"
    assert paths.ledger == root / "runs" / "r1" / "ledger.json"
    assert paths.launches == root / "runs" / "r1" / constants.LAUNCHES_FILE
    assert paths.launches.name == "launches.jsonl"
    # Looking a run up creates nothing: the dispatcher's `new_run` does, in its own time.
    assert not paths.run_dir.exists()
    # A string root is as good as a Path (the mount point is a string constant).
    assert run_paths("r1", root=str(root)) == paths

    assert invocation_dir("inv-1", root) == root / "invocations" / "inv-1"
    assert invocation_dir("inv-1") == Path(EFS_ROOT) / "invocations" / "inv-1"

    # An id that is not one path segment would leave its directory: refused before any path is built.
    for bad in ("", "a/b", "..", ".", "a\\b"):
        with pytest.raises(ValueError, match="one path segment"):
            run_paths(bad, root=root)
        with pytest.raises(ValueError, match="one path segment"):
            invocation_dir(bad, root)


# --- `under` --------------------------------------------------------------------------------------------


def test_under_refuses_escapes(tmp_path: Path) -> None:
    root = ensure_layout(tmp_path / "efs")
    runs = root / "runs"
    inside = runs / "r1" / "agents" / "x"
    inside.mkdir(parents=True)

    # An inside path comes back resolved, as a Path, whether or not it exists yet.
    assert under(root, inside) == inside.resolve()
    assert under(str(root), str(inside)) == inside.resolve()
    assert under(root, runs / "r2" / "workspace") == (runs / "r2" / "workspace").resolve()

    # Outside `runs/`: a sibling directory of the layout, the root itself, and a foreign tree.
    for outside in (root / "invocations" / "i", root / "m2", root, tmp_path / "elsewhere"):
        with pytest.raises(ValueError, match="under"):
            under(root, outside)
    # The `runs` directory itself is not under `runs/`: no launch argument is ever the runs root.
    with pytest.raises(ValueError, match="under"):
        under(root, runs)

    # A `..` segment is refused as spelled, even one that would resolve back inside.
    with pytest.raises(ValueError, match=r"\.\."):
        under(root, runs / "r1" / ".." / "r1" / "agents")
    with pytest.raises(ValueError, match=r"\.\."):
        under(root, runs / "r1" / ".." / ".." / "m2")

    # A symlink inside `runs/` pointing out is followed and refused on its target.
    escape = tmp_path / "escape"
    escape.mkdir()
    link = runs / "r1" / "link"
    os.symlink(escape, link, target_is_directory=True)
    with pytest.raises(ValueError, match="under"):
        under(root, link)
    with pytest.raises(ValueError, match="under"):
        under(root, link / "agents" / "x")
    # ... and a symlink that stays inside is fine, returned as its target.
    good_link = runs / "r1" / "good"
    os.symlink(inside, good_link, target_is_directory=True)
    assert under(root, good_link) == inside.resolve()

    # A relative path has no mount to be under: refused rather than resolved against the cwd.
    with pytest.raises(ValueError, match="absolute"):
        under(root, Path("runs/r1"))


# --- `config_digest` ----------------------------------------------------------------------------------


def _write_tree(directory: Path, files: dict[str, bytes]) -> None:
    for name, data in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def test_config_digest_is_content_and_order_stable(tmp_path: Path) -> None:
    files = {
        "settings.json": b'{"mode": "autonomous"}\n',
        "models.json": b"{}\n",
        "steering/notes.md": b"# \xe2\x80\x94 non-ASCII prose\n",  # an em dash, as UTF-8 bytes
    }
    a = tmp_path / "a"
    b = tmp_path / "b"
    _write_tree(a, files)
    # The same files written in another order: the digest is over *sorted* relative paths.
    _write_tree(b, dict(reversed(list(files.items()))))

    digest = config_digest(a)
    assert isinstance(digest, str)
    assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
    assert config_digest(a) == digest  # stable across calls
    assert config_digest(b) == digest  # same bytes, same digest
    assert config_digest(str(a)) == digest

    # One changed byte changes the digest.
    c = tmp_path / "c"
    _write_tree(c, {**files, "models.json": b"{ }\n"})
    assert config_digest(c) != digest
    # A renamed file (same bytes) changes the digest: the relative path is part of what is hashed.
    d = tmp_path / "d"
    _write_tree(
        d, {**{k: v for k, v in files.items() if k != "models.json"}, "model.json": b"{}\n"}
    )
    assert config_digest(d) != digest
    # Moving a file into a subdirectory is a rename too.
    e = tmp_path / "e"
    _write_tree(
        e, {**{k: v for k, v in files.items() if k != "models.json"}, "sub/models.json": b"{}\n"}
    )
    assert config_digest(e) != digest
    # The digest is a sha256 of path and bytes only - nothing else (no mtime, no mode).
    assert (
        digest
        == hashlib.sha256(
            b"".join(
                name.encode("utf-8") + b"\0" + len(data).to_bytes(8, "big") + data
                for name, data in sorted(files.items())
            )
        ).hexdigest()
    )
    # An empty directory has a digest; a missing one does not quietly equal it.
    empty = tmp_path / "empty"
    empty.mkdir()
    assert config_digest(empty) == hashlib.sha256(b"").hexdigest()
    with pytest.raises(FileNotFoundError):
        config_digest(tmp_path / "absent")


# --- `agent_main.main` ------------------------------------------------------------------------------


def test_agent_main_takes_explicit_mounts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[dict[str, Any]] = []
    probes: list[int] = []

    def fake_run(agent_dir: Path, **kwargs: Any) -> AgentOutput:
        calls.append({"agent_dir": agent_dir, **kwargs})
        return AgentOutput(ok=True)

    def fake_mounts() -> tuple[Path | None, Path | None]:
        probes.append(1)
        return (Path("/workspace"), None)

    monkeypatch.setattr(agent_main, "run_agent", fake_run)
    monkeypatch.setattr(agent_main, "container_mounts", fake_mounts)

    d = str(tmp_path / "runs" / "r1" / "agents" / "x")
    w = str(tmp_path / "runs" / "r1" / "workspace")
    s = str(tmp_path / "runs" / "r1" / "shared")

    # Explicit mounts: both reach `run_agent` as Paths and the mount probe is never consulted.
    assert main(["--agent-dir", d, "--workspace", w, "--shared", s]) == 0
    assert calls[-1] == {"agent_dir": Path(d), "workspace": Path(w), "shared": Path(s)}
    assert probes == []

    # Without them the container's mount points decide.
    assert main(["--agent-dir", d]) == 0
    assert calls[-1] == {"agent_dir": Path(d), "workspace": Path("/workspace"), "shared": None}
    assert probes == [1]

    # One explicit mount is the caller spelling the mounts: the other is "no such mount", not a probe.
    assert main(["--agent-dir", d, "--shared", s]) == 0
    assert calls[-1] == {"agent_dir": Path(d), "workspace": None, "shared": Path(s)}
    assert probes == [1]

    # The arguments are absolute paths under the shared mount; a relative one is a usage error.
    with pytest.raises(SystemExit) as exit_info:
        main(["--agent-dir", d, "--workspace", "relative/workspace"])
    assert exit_info.value.code == 2
    assert len(calls) == 3

    # `python -m autonomous_agent.agent_main --help` lists both.
    with pytest.raises(SystemExit) as help_exit:
        main(["--help"])
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    assert "--workspace" in help_text and "--shared" in help_text and "--agent-dir" in help_text


# --- `container_settings` ---------------------------------------------------------------------------


def test_container_settings_efs_variant_and_byte_identical_default(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert settings.contained_roles and settings.fan_out_developers
    assert settings.maven_cache_dir == tmp_path / "host-m2"

    # The default object, spelled out here rather than taken from the function.
    expected = settings_to_json(settings)
    expected.update(
        {
            "lorekeeper_python": CONTAINER_LOREKEEPER_PYTHON,
            "runs_dir": "/agent/runs",
            "artifacts_dir": "/agent/artifacts",
            "sandbox_container": None,
            "sandbox_image": None,
            "sandbox_cache_mount": None,
            "contained_roles": False,
            "fan_out_developers": False,
        }
    )
    assert settings_to_json(container_settings(settings)) == expected
    # ... including the host's Maven cache, untouched.
    assert container_settings(settings).maven_cache_dir == tmp_path / "host-m2"
    # The keyword-only spelling of the default is the same object.
    assert container_settings(settings, agent_dir=None, maven_cache_dir=None) == container_settings(
        settings
    )

    # The EFS variant: everything under the agent directory on the shared mount, the cache as given.
    agent_dir = Path("/mnt/aa/runs/r/agents/x")
    inside = container_settings(settings, agent_dir=agent_dir, maven_cache_dir=Path("/mnt/aa/m2"))
    assert inside.runs_dir == agent_dir / AGENT_RUNS_SUBDIR == Path("/mnt/aa/runs/r/agents/x/runs")
    assert (
        inside.artifacts_dir
        == agent_dir / AGENT_ARTIFACTS_SUBDIR
        == Path("/mnt/aa/runs/r/agents/x/artifacts")
    )
    assert inside.maven_cache_dir == Path("/mnt/aa/m2")
    assert inside.lorekeeper_python == Path(CONTAINER_LOREKEEPER_PYTHON)
    assert inside.contained_roles is False and inside.fan_out_developers is False
    assert inside.sandbox_container is None
    assert inside.sandbox_image is None
    assert inside.sandbox_cache_mount is None
    # Everything else is the host's: the same keys differ between the two variants and no others.
    default_json = settings_to_json(container_settings(settings))
    efs_json = settings_to_json(inside)
    assert {k for k in default_json if default_json[k] != efs_json[k]} == {
        "runs_dir",
        "artifacts_dir",
        "maven_cache_dir",
    }
    # The EFS variant round-trips through settings.json like the default one.
    assert settings_from_json(settings_to_json(inside)) == inside
    # No cache given: the host's path means nothing in a session, so the variant carries none.
    assert container_settings(settings, agent_dir=agent_dir).maven_cache_dir is None
    # A cache without an agent directory is not a variant: refused rather than silently ignored.
    with pytest.raises(ValueError, match="agent_dir"):
        container_settings(settings, maven_cache_dir=Path("/mnt/aa/m2"))
    # The EFS agent directory is absolute: a relative one would be resolved against a session's cwd.
    with pytest.raises(ValueError, match="absolute"):
        container_settings(settings, agent_dir=Path("runs/r/agents/x"))
    # `efs.run_paths` and the variant agree on where the agent directory sits.
    paths = run_paths("r")
    assert agent_dir.parent == paths.agents
    assert isinstance(efs.EFS_ROOT, str)
