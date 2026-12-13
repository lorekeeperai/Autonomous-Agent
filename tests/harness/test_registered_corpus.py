"""The harness resolves a registered corpus; the two built-ins are unaffected."""

from __future__ import annotations

import dataclasses
import hashlib
import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.corpus_registry import probe, registry
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness import multirepo
from autonomous_agent.harness.corpus import (
    REGISTRY,
    Corpus,
    corpus_from_registration,
    corpus_present,
    corpus_root,
    ensure_corpus,
    get_corpus,
    known_corpora,
)
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_NODE_CORPUS, register_samples
from tests.unit.corpus_estate import Estate, make_estate

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def estate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Estate:
    return make_estate(tmp_path, monkeypatch)


def _snapshot(corpus: Corpus) -> str:
    return hashlib.sha256(repr(dataclasses.astuple(corpus)).encode()).hexdigest()


def test_a_registration_resolves_as_a_polyrepo_corpus_with_a_toolchain_per_member(
    estate: Estate,
) -> None:
    assert estate.run("add-corpus", "--hyperspace", "Payments")[0] == 0
    corpus = get_corpus("Payments", estate.env)
    assert (corpus.name, corpus.kind, corpus.toolchain, corpus.needle) == (
        "Payments",
        "polyrepo",
        "maven",
        "",
    )
    assert corpus.dir_name == "Payments"
    assert [(m.name, m.toolchain) for m in corpus.members] == [
        ("billing", "maven"),
        ("docs", "none"),
        ("ledger", "maven"),
    ]
    assert all(m.pinned_sha == estate.shas[m.name] and m.branch == "main" for m in corpus.members)
    assert known_corpora(estate.env) == (sorted(REGISTRY), ["Payments"])


def test_a_one_repository_mono_registration_resolves_as_a_mono_corpus(estate: Estate) -> None:
    assert estate.run("add-corpus", "--space", "ledger@main", "--layout", "mono")[0] == 0
    corpus = get_corpus("ledger@main", estate.env)
    assert (corpus.kind, corpus.members, corpus.toolchain) == ("mono", (), "maven")
    assert corpus.pinned_sha == estate.shas["ledger"] and corpus.branch == "main"
    assert corpus.clone_url.endswith("/ledger")
    root = corpus_root(corpus, estate.env)
    assert corpus_present(corpus, root)
    assert ensure_corpus(corpus, estate.env) == root


def test_an_unknown_corpus_names_built_ins_registrations_and_the_add_command(
    estate: Estate, monkeypatch: pytest.MonkeyPatch
) -> None:
    register_samples(monkeypatch)
    built_in = SAMPLE_NODE_CORPUS.name
    assert {SAMPLE_CORPUS.name, built_in} <= set(REGISTRY)
    estate.run("add-corpus", "--hyperspace", "Front")
    with pytest.raises(KeyError) as caught:
        get_corpus("nope", estate.env)
    message = str(caught.value)
    assert "unknown corpus 'nope'" in message and f"known: {', '.join(sorted(REGISTRY))}" in message
    assert "registered: Front" in message and "autonomous-agent add-corpus" in message
    with pytest.raises(KeyError, match="registered: none"):
        get_corpus("nope", {registry.REGISTRY_DIR_ENV: str(estate.root / "absent")})
    # A registered name never shadows a built-in: the document is not even read.
    estate.registry.joinpath(f"{built_in}.json").write_text("{}", encoding="utf-8")
    assert get_corpus(built_in, estate.env) is REGISTRY[built_in]


def test_the_built_in_names_literal_of_the_product_equals_the_registry() -> None:
    assert registry.built_in_names() == tuple(sorted(REGISTRY))
    assert probe.PINS_FILENAME == corpus_module.PINS_FILENAME
    assert probe.CORPUS_CACHE_ENV == corpus_module.CORPUS_CACHE_ENV
    assert probe.CORPUS_DIR_ENV == corpus_module.CORPUS_DIR_ENV


def test_a_cache_written_by_the_product_fetch_is_present_and_nothing_is_fetched(
    estate: Estate, monkeypatch: pytest.MonkeyPatch
) -> None:
    estate.run("add-corpus", "--hyperspace", "Payments")
    corpus = get_corpus("Payments", estate.env)
    root = corpus_root(corpus, estate.env)
    assert root == probe.corpus_root("Payments", estate.env) == estate.cache / "Payments"
    assert corpus_present(corpus, root)
    written = (root / "pins.json").read_text(encoding="utf-8")

    def no_fetch(*args: object, **kwargs: object) -> None:
        raise AssertionError("a present corpus is not fetched")

    monkeypatch.setattr(corpus_module, "_fetch_member", no_fetch)
    monkeypatch.setattr(probe, "fetch_at_pin", no_fetch)
    assert ensure_corpus(corpus, estate.env) == root
    # The harness's own record is the text the product wrote, byte for byte.
    assert (root / "pins.json").read_text(encoding="utf-8") == written


def test_a_registered_member_is_fetched_through_its_branch_when_the_commit_id_is_refused(
    estate: Estate, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = estate.shas["ledger"]
    estate.commit("ledger")
    for row in estate.spaces:
        if row["space_id"] == "ledger@main":
            row["last_commit_sha"] = old  # the store's pin is no longer a tip
    monkeypatch.setenv("GIT_CONFIG_COUNT", "2")
    monkeypatch.setenv("GIT_CONFIG_KEY_1", "protocol.version")
    monkeypatch.setenv("GIT_CONFIG_VALUE_1", "0")
    bare = estate.root / "remotes" / "ledger.git"
    for key in ("allowReachableSHA1InWant", "allowAnySHA1InWant", "allowTipSHA1InWant"):
        subprocess.run(["git", "config", f"uploadpack.{key}", "false"], cwd=bare, check=True)
    document: dict[str, Any] = {
        "schema": 1,
        "name": "L",
        "source_kind": "space",
        "source_ids": ["ledger@main"],
        "name_source": "typed",
        "kind": "polyrepo",
        "layout": "multirepo",
        "toolchain": "maven",
        "url_base": "",
        "generated_at": "2026-11-20T14:00:00Z",
        "source": "test",
        "members": [
            {
                "name": "ledger",
                "space_id": "ledger@main",
                "clone_url": "https://git.example/anycompany/ledger",
                "url_source": "store",
                "branch": "main",
                "pinned_sha": old,
                "kind": "service",
                "toolchain": "maven",
            }
        ],
    }
    registry.write(document, estate.env)
    corpus = get_corpus("L", estate.env)
    root = ensure_corpus(corpus, estate.env)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root / "ledger",
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert head == old and corpus_present(corpus, root)
    # A repository that cannot be fetched names the publish command.
    gone = dict(document, name="G")
    gone["members"] = [
        dict(document["members"][0], clone_url="https://git.example/anycompany/gone")
    ]
    registry.write(gone, estate.env)
    with pytest.raises(
        RuntimeError, match=r"ledger could not be fetched from git\.example.*publish-corpus G"
    ):
        ensure_corpus(get_corpus("G", estate.env), estate.env)


def _start_clone(tmp_path: Path) -> tuple[Path, Path]:
    bare = tmp_path / "bare"
    bare.mkdir()
    for name in ("web", "cart"):
        (bare / f"{name}.git").mkdir()
    cwd = tmp_path / "trial" / "web"
    cwd.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=cwd, check=True)
    subprocess.run(
        ["git", "remote", "add", "origin", "git://127.0.0.1/web.git"], cwd=cwd, check=True
    )
    (cwd / "package.json").write_text('{"name": "@tiny/web"}', encoding="utf-8")
    return cwd, bare


def test_the_isolation_probe_without_a_needle_checks_served_repositories_and_the_start_clone(
    tmp_path: Path,
) -> None:
    cwd, bare = _start_clone(tmp_path)
    report = multirepo.isolation_report(cwd, bare, ["cart", "web"], needle="", polyrepo=True)
    assert report["needle"] == "" and report["attribution"] == "start_clone"
    assert report["reaches_only_starting_repo"] is True and report["all_services_served"] is True
    assert report["bare_repos_served"] == 2 and report["estate_wide_grep_from_cwd_hits"] == []
    assert report["start_clone"] == {"nested_repositories": [], "remotes": ["origin"]}
    # A sibling repository inside the start clone, or a second remote, breaks the premise.
    (cwd / "cart" / ".git").mkdir(parents=True)
    nested = multirepo.isolation_report(cwd, bare, ["cart", "web"], needle="", polyrepo=True)
    assert nested["reaches_only_starting_repo"] is False
    assert nested["services_outside_starting_repo"] == ["cart"]
    (cwd / "cart" / ".git").rmdir()
    subprocess.run(
        ["git", "remote", "add", "other", "git://127.0.0.1/cart.git"], cwd=cwd, check=True
    )
    assert (
        multirepo.isolation_report(cwd, bare, ["cart", "web"], needle="")[
            "reaches_only_starting_repo"
        ]
        is False
    )
    (bare / "cart.git").rmdir()
    assert (
        multirepo.isolation_report(cwd, bare, ["cart", "web"], needle="")["all_services_served"]
        is False
    )


def test_the_isolation_probe_with_a_needle_is_unchanged(tmp_path: Path) -> None:
    cwd, bare = _start_clone(tmp_path)
    report = multirepo.isolation_report(cwd, bare, ["cart", "web"], needle="@tiny/", polyrepo=True)
    assert report == {
        "cwd": str(cwd),
        "cwd_repo": "web",
        "needle": "@tiny/",
        "attribution": "cwd",
        "estate_wide_grep_from_cwd_hits": ["./package.json"],
        "services_reached": ["web"],
        "services_outside_starting_repo": [],
        "reaches_only_starting_repo": True,
        "bare_repos_served": 2,
        "all_services_served": True,
    }


def test_a_registered_name_with_at_resolves_exactly_and_its_cache_is_the_derived_directory(
    estate: Estate,
) -> None:
    estate.run("add-corpus", "--space", "cart@develop")
    corpus = get_corpus("cart@develop", estate.env)
    assert corpus.name == "cart@develop" and corpus.dir_name == "cart%40develop"
    root = corpus_root(corpus, estate.env)
    assert root == estate.cache / "cart%40develop" and corpus_present(corpus, root)
    assert multirepo.estate_dir(root, corpus.name) == estate.cache / "cart%40develop-abx-multirepo"
    for wrong in ("cart", "cart%40develop", "CART@develop"):
        with pytest.raises(KeyError):
            get_corpus(wrong, estate.env)
    assert corpus_from_registration(registry.load("cart@develop", estate.env)) == corpus
