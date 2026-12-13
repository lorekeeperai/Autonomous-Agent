"""Reachability, fetch at the pin and toolchain per repository - local bare repositories as
remotes, no network."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.corpus_registry import probe


def git(*args: str, cwd: Path) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def make_remote(
    root: Path, name: str, files: dict[str, str], commits: int = 1
) -> tuple[str, list[str]]:
    """A bare repository `root/<name>.git` with `commits` commits on `main`; its `file://` URL and
    the commit ids, oldest first."""
    work = root / f"work-{name}"
    work.mkdir(parents=True)
    git("init", "-q", "-b", "main", cwd=work)
    shas: list[str] = []
    for index in range(commits):
        for path, text in files.items():
            (work / path).parent.mkdir(parents=True, exist_ok=True)
            (work / path).write_text(f"{text}\n# {index}\n", encoding="utf-8")
        git("add", "-A", cwd=work)
        git("commit", "-q", "-m", f"c{index}", cwd=work)
        shas.append(git("rev-parse", "HEAD", cwd=work))
    bare = root / f"{name}.git"
    git("clone", "-q", "--bare", str(work), str(bare), cwd=root)
    return f"file://{bare}", shas


def member(name: str, url: str, sha: str) -> dict[str, str]:
    return {
        "name": name,
        "space_id": f"{name}@main",
        "clone_url": url,
        "url_source": "store",
        "branch": "main",
        "pinned_sha": sha,
        "kind": "service",
    }


@pytest.fixture
def estate(tmp_path: Path) -> dict[str, Any]:
    remotes = tmp_path / "remotes"
    remotes.mkdir()
    node_url, node = make_remote(remotes, "web", {"package.json": "{}"})
    maven_url, maven = make_remote(
        remotes, "ledger", {"pom.xml": "<project/>", "package.json": "{}"}
    )
    none_url, none = make_remote(remotes, "docs", {"README.md": "docs"})
    return {
        "env": {"AA_CORPUS_CACHE": str(tmp_path / "cache")},
        "cache": tmp_path / "cache",
        "remotes": remotes,
        "members": [
            member("web", node_url, node[-1]),
            member("ledger", maven_url, maven[-1]),
            member("docs", none_url, none[-1]),
        ],
    }


def test_every_repository_is_left_detached_at_its_pin_with_the_pins_record(
    estate: dict[str, Any],
) -> None:
    result = probe.fetch_members("AnyCompany", estate["members"], estate["env"])
    assert result.failures == []
    assert result.toolchains == {"web": "node", "ledger": "maven", "docs": "none"}
    root = estate["cache"] / "AnyCompany"
    assert result.root == root
    for row in estate["members"]:
        clone = root / row["name"]
        assert git("rev-parse", "HEAD", cwd=clone) == row["pinned_sha"]
        assert git("rev-parse", "--abbrev-ref", "HEAD", cwd=clone) == "HEAD"
    pins = {row["name"]: row["pinned_sha"] for row in estate["members"]}
    text = (root / "pins.json").read_text(encoding="utf-8")
    assert text == json.dumps(pins, indent=2, sort_keys=True) + "\n"


def test_a_server_that_refuses_a_commit_id_is_fetched_through_its_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, shas = make_remote(tmp_path, "deep", {"pom.xml": "<project/>"}, commits=6)
    # Protocol v0 with the server's defaults: a commit that is no ref's tip is refused by id.
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "protocol.version")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "0")
    for key in ("allowReachableSHA1InWant", "allowAnySHA1InWant", "allowTipSHA1InWant"):
        git("config", f"uploadpack.{key}", "false", cwd=tmp_path / "deep.git")
    env = {"AA_CORPUS_CACHE": str(tmp_path / "cache")}
    pinned = shas[1]  # not a tip: a default server refuses it by id
    result = probe.fetch_members("H", [member("deep", url, pinned)], env)
    assert result.failures == []
    clone = tmp_path / "cache" / "H" / "deep"
    assert git("rev-parse", "HEAD", cwd=clone) == pinned
    assert result.fallbacks == ["deep"]


def test_an_unreachable_repository_is_named_with_gits_last_line_and_no_record_is_written(
    estate: dict[str, Any], tmp_path: Path
) -> None:
    gone = member("gone", f"file://{tmp_path}/user:s3cr3t@nowhere/gone.git", "d" * 40)
    result = probe.fetch_members("AnyCompany", [*estate["members"], gone], estate["env"])
    assert [name for name, _ in result.failures] == ["gone"]
    line = result.failures[0][1]
    assert line and "\n" not in line
    assert not (estate["cache"] / "AnyCompany" / "pins.json").exists()
    assert probe.reachable(estate["members"][0]["clone_url"]) is None
    refusal = probe.reachable("https://bob:s3cr3t@127.0.0.1:1/x.git", timeout_s=5)
    assert refusal and "s3cr3t" not in refusal


def test_a_pin_on_no_fetched_history_is_named(tmp_path: Path) -> None:
    url, _ = make_remote(tmp_path, "svc", {"package.json": "{}"}, commits=2)
    env = {"AA_CORPUS_CACHE": str(tmp_path / "cache")}
    result = probe.fetch_members("H", [member("svc", url, "e" * 40)], env)
    assert [name for name, _ in result.failures] == ["svc"]
    assert "eeeeeeeeeeee" in result.failures[0][1] and "main" in result.failures[0][1]
    assert not (tmp_path / "cache" / "H" / "pins.json").exists()


def test_toolchain_is_maven_node_or_none_from_the_root_and_maven_wins_when_both(
    tmp_path: Path,
) -> None:
    assert probe.detect_toolchain(tmp_path) == "none"
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "pom.xml").write_text("<project/>", encoding="utf-8")
    assert probe.detect_toolchain(tmp_path) == "none"
    (tmp_path / "package.json").write_text("{}", encoding="utf-8")
    assert probe.detect_toolchain(tmp_path) == "node"
    (tmp_path / "pom.xml").write_text("<project/>", encoding="utf-8")
    assert probe.detect_toolchain(tmp_path) == "maven"


def test_git_is_never_allowed_to_prompt() -> None:
    env = probe.git_environment(
        {"PATH": "/usr/bin", "GIT_ASKPASS": "/bin/prompt", "SSH_ASKPASS": "x"}
    )
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GIT_ASKPASS"] == "true" and env["SSH_ASKPASS"] == "true"
    assert "BatchMode=yes" in env["GIT_SSH_COMMAND"]
    assert env["PATH"] == "/usr/bin"


def test_a_repository_already_at_its_pin_is_not_fetched_again(estate: dict[str, Any]) -> None:
    probe.fetch_members("AnyCompany", estate["members"], estate["env"])
    for bare in estate["remotes"].glob("*.git"):
        bare.rename(bare.with_suffix(".moved"))
    again = probe.fetch_members("AnyCompany", estate["members"], estate["env"])
    assert again.failures == [] and again.fetched == []
    assert (estate["cache"] / "AnyCompany" / "pins.json").is_file()


def test_a_name_with_at_or_slash_is_cached_under_its_derived_directory(
    estate: dict[str, Any],
) -> None:
    one = estate["members"][:1]
    assert probe.fetch_members("billing-api@main", one, estate["env"]).root == (
        estate["cache"] / "billing-api%40main"
    )
    assert (
        probe.fetch_members("team/pay", one, estate["env"]).root == estate["cache"] / "team%2Fpay"
    )
    assert (estate["cache"] / "team%2Fpay" / "web" / ".git").exists()
    mono = probe.fetch_members("shop@main", one, estate["env"], mono=True)
    assert (mono.root / ".git").exists() and not (mono.root / "pins.json").exists()
    assert mono.toolchains == {"web": "node"}
