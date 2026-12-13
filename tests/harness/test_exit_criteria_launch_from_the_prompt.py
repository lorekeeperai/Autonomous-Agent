"""A launch that types a prompt and no source runs on the code the store names for it, cloned
from the addresses the store records and laid out as the hyperspace is."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.corpus_registry import commands, registry
from autonomous_agent.harness import adhoc_arm, harness_config
from autonomous_agent.harness import arm_run as engine
from tests.harness.test_store_choice import Store
from tests.unit.test_corpus_sources_local_address import git, repository, row

pytestmark = pytest.mark.unit

PROMPT = "Let a customer pay the shortfall by card."
TREES = {
    "orders": {"package.json": '{"name": "orders", "scripts": {"test": "jest"}}'},
    "billing": {"pom.xml": "<project/>"},
    "cart": {"package.json": "{}"},
    "tickets": {"pom.xml": "<project/>"},
}


class Launched:
    """The engine's `_run_task`, replaced: what the entry handed it."""

    def __init__(self) -> None:
        self.calls: list[tuple[argparse.Namespace, Any, Path]] = []

    def __call__(self, args: argparse.Namespace, task: Any, report_path: Path) -> int:
        self.calls.append((args, task, report_path))
        return 0


def estate(root: Path) -> commands.Seams:
    """A store of two hyperspaces whose spaces are local git directories: `Shop` of three
    repositories, `Rail` of one Maven repository."""
    spaces = []
    for name, files in TREES.items():
        repo, _ = repository(root, name)
        for path, text in files.items():
            (repo / path).write_text(text + "\n", encoding="utf-8")
        git(repo, "add", "-A")
        git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "2")
        spaces.append(row(name, f"{repo}/", git(repo, "rev-parse", "HEAD")))
    hyperspaces = [
        {"id": "Shop", "name": "Shop", "space_ids": ["orders@main", "billing@main", "cart@main"]},
        {"id": "Rail", "name": "Rail", "space_ids": ["tickets@main"]},
    ]
    return commands.Seams(
        read_hyperspaces=lambda: [dict(h) for h in hyperspaces],
        list_spaces=lambda: [dict(s) for s in spaces],
        now=lambda: "2026-11-25T08:00:00Z",
    )


def test_exit_criteria_launch_from_the_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(registry.REGISTRY_DIR_ENV, str(tmp_path / "registry"))
    monkeypatch.setenv("AA_CORPUS_CACHE", str(tmp_path / "cache"))
    configured = harness_config.value
    monkeypatch.setattr(
        harness_config,
        "value",
        lambda path, *rest: "" if path == "corpus" else configured(path, *rest),
    )
    launched = Launched()
    monkeypatch.setattr(engine, "_run_task", launched)
    seams = estate(tmp_path / "store")

    def launch(store: Store, *argv: str) -> int:
        return adhoc_arm.main(
            ["--arm", "B", "--prompt", PROMPT, "--dry-run", *argv],
            corpus_seams=seams,
            open_store=lambda: store,
        )

    # 1. The store names a space of the three-repository hyperspace: a many-repository corpus,
    #    every member cloned from the local address the store records.
    assert launch(Store(["billing@main", "tickets@main"])) == 0
    out = capsys.readouterr().out
    assert "source: hyperspace Shop (chosen by the store from the prompt: billing@main" in out
    shop = registry.load("Shop")
    assert shop["layout"] == "multirepo" and shop["source_ids"] == ["Shop"]
    assert [(m["name"], m["url_source"]) for m in shop["members"]] == [
        ("billing", "local"),
        ("cart", "local"),
        ("orders", "local"),
    ]
    for member in shop["members"]:
        clone = tmp_path / "cache" / registry.dir_name("Shop") / member["name"]
        assert member["clone_url"] == str(tmp_path / "store" / member["name"])
        assert git(clone, "rev-parse", "HEAD") == member["pinned_sha"]
    args, task, _ = launched.calls[0]
    assert task.corpus == "Shop" and task.prompt == PROMPT
    assert args.adhoc.start_repo == adhoc_arm.AUTO

    # 2. The store names the space of the one-repository hyperspace: that Maven repository, mono.
    assert launch(Store(["tickets@main"])) == 0
    out = capsys.readouterr().out
    assert "source: hyperspace Rail (chosen by the store from the prompt: tickets@main)" in out
    rail = registry.load("tickets@main")
    assert rail["layout"] == "mono" and rail["kind"] == "mono" and rail["source_kind"] == "space"
    assert rail["members"][0]["url_source"] == "local"
    assert (tmp_path / "cache" / registry.dir_name("tickets@main") / "pom.xml").is_file()
    assert launched.calls[1][1].corpus == "tickets@main"

    # 3. A typed source is not replaced, and the store is not asked.
    untouched = Store(["tickets@main"])
    assert launch(untouched, "--corpus", "Shop") == 0
    assert untouched.calls == [] and launched.calls[2][1].corpus == "Shop"

    # 4. No answer: one refusal naming both hyperspaces, nothing launched.
    capsys.readouterr()
    assert launch(Store([])) == adhoc_arm.EXIT_PREFLIGHT
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1 and err.startswith("refused: ")
    assert "the store holds: Rail, Shop" in err and len(launched.calls) == 3


def test_a_cache_directory_that_is_not_the_registrations_is_never_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A source named like a directory the cache already holds registers under another name, and
    what was there stays: a corpus is fetched into, and removed with, its own directories only."""
    cache = tmp_path / "cache"
    monkeypatch.setenv(registry.REGISTRY_DIR_ENV, str(tmp_path / "registry"))
    monkeypatch.setenv("AA_CORPUS_CACHE", str(cache))
    theirs = cache / "Shop" / "kept.txt"
    theirs.parent.mkdir(parents=True)
    theirs.write_text("another corpus's clone\n", encoding="utf-8")
    sources_of_the_store = cache / "Rail-work" / "kept.txt"
    sources_of_the_store.parent.mkdir(parents=True)
    sources_of_the_store.write_text("the store's own tree\n", encoding="utf-8")
    seams = estate(tmp_path / "store")
    out = capsys

    name = commands.launch_corpus("hyperspace", "Shop", None, seams, sys.stdout)
    assert name == "Shop-hyperspace" and "registered as Shop-hyperspace" in out.readouterr().out
    assert theirs.read_text(encoding="utf-8") == "another corpus's clone\n"
    assert (cache / "Shop-hyperspace" / "billing" / "pom.xml").is_file()

    refused = commands.occupied_refusal("Rail", None)
    assert "Rail-work" in refused and "another name" in refused
    assert commands.occupied_refusal("Shop-hyperspace", None) == "", "its own directories"
    assert sources_of_the_store.is_file()
