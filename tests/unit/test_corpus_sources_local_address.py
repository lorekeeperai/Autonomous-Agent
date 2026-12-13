"""A space the store knows by a local git directory is cloned from that directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.corpus_registry import registry, sources
from autonomous_agent.corpus_registry.sources import SourceRefusal

pytestmark = pytest.mark.unit


def git(repo: Path, *args: str) -> str:
    done = processes.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, timeout=60
    )
    return str(done.stdout).strip()


def repository(root: Path, name: str) -> tuple[Path, str]:
    """A git repository `root/name` with one commit; its path and that commit."""
    repo = root / name
    repo.mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    (repo / "README.md").write_text(f"# {name}\n", encoding="utf-8")
    git(repo, "add", "README.md")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "one")
    return repo, git(repo, "rev-parse", "HEAD")


def row(name: str, address: str, sha: str, branch: str = "main") -> dict[str, Any]:
    return {
        "space_id": f"{name}@{branch}",
        "space_kind": "code",
        "repo_url": address,
        "last_commit_sha": sha,
    }


def test_a_local_git_directory_holding_the_pin_is_the_clone_address(tmp_path: Path) -> None:
    repo, sha = repository(tmp_path, "orders")
    members, notes = sources.member_of_space(
        "orders@main", [row("orders", f"{repo}/", sha)], url_base=""
    )
    assert notes == []
    assert members == [
        {
            "name": "orders",
            "space_id": "orders@main",
            "clone_url": str(repo),
            "url_source": "local",
            "branch": "main",
            "pinned_sha": sha,
            "kind": "code",
        }
    ]
    assert "local" in registry.URL_SOURCES


def test_a_file_url_is_read_as_the_directory_it_names(tmp_path: Path) -> None:
    repo, sha = repository(tmp_path, "orders")
    members, _ = sources.member_of_space(
        "orders@main", [row("orders", f"file://{repo}", sha)], url_base=""
    )
    assert members[0]["clone_url"] == str(repo) and members[0]["url_source"] == "local"


def test_a_url_base_still_replaces_a_local_address(tmp_path: Path) -> None:
    repo, sha = repository(tmp_path, "orders")
    members, _ = sources.member_of_space(
        "orders@main", [row("orders", str(repo), sha)], url_base="https://git.example.com/org/"
    )
    assert members[0]["clone_url"] == "https://git.example.com/org/orders.git"
    assert members[0]["url_source"] == "url-base"


def test_a_directory_that_is_absent_or_lacks_the_pin_is_refused_by_name(tmp_path: Path) -> None:
    repo, sha = repository(tmp_path, "orders")
    absent = tmp_path / "gone" / "billing"
    with pytest.raises(SourceRefusal) as missing:
        sources.member_of_space("billing@main", [row("billing", str(absent), sha)], url_base="")
    assert str(absent) in str(missing.value) and "--url-base" in str(missing.value)
    with pytest.raises(SourceRefusal) as unpinned:
        sources.member_of_space("orders@main", [row("orders", str(repo), "d" * 40)], url_base="")
    assert str(repo) in str(unpinned.value) and "d" * 40 in str(unpinned.value)


def test_a_hyperspace_of_local_directories_joins_and_names_every_unusable_one(
    tmp_path: Path,
) -> None:
    orders, orders_sha = repository(tmp_path, "orders")
    billing, billing_sha = repository(tmp_path, "billing")
    spaces = [row("orders", str(orders), orders_sha), row("billing", str(billing), billing_sha)]
    hyperspaces = [{"id": "Shop", "name": "Shop", "space_ids": ["orders@main", "billing@main"]}]
    members, _ = sources.members_of_hyperspaces(["Shop"], hyperspaces, spaces, url_base="")
    assert [(m["name"], m["clone_url"], m["url_source"]) for m in members] == [
        ("billing", str(billing), "local"),
        ("orders", str(orders), "local"),
    ]
    spaces[1] = row("billing", str(tmp_path / "nowhere" / "billing"), billing_sha)
    with pytest.raises(SourceRefusal) as refusal:
        sources.members_of_hyperspaces(["Shop"], hyperspaces, spaces, url_base="")
    assert "billing" in str(refusal.value) and "--url-base" in str(refusal.value)


def test_a_registration_with_a_local_member_validates(tmp_path: Path) -> None:
    repo, sha = repository(tmp_path, "orders")
    members, _ = sources.member_of_space("orders@main", [row("orders", str(repo), sha)], "")
    assert not [f for f in _validate(members) if "url_source" in f or "clone_url" in f]


def _validate(members: list[dict[str, str]]) -> list[str]:
    document = {
        "schema": registry.SCHEMA,
        "name": "orders",
        "members": [{**members[0], "toolchain": "maven"}],
    }
    return list(registry.validate(document))
