"""`refresh-corpus` offers the mono layout to a registration of one Maven repository made as
an estate of one, and `--layout mono` takes the offer."""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.corpus_registry import probe, registry
from tests.unit.corpus_estate import Estate, make_estate

OFFER = "refresh-corpus {name} --layout mono"


@pytest.fixture(autouse=True)
def _no_built_in_names(monkeypatch: pytest.MonkeyPatch) -> None:
    from autonomous_agent.harness import corpus

    for name in list(corpus.REGISTRY):
        monkeypatch.delitem(corpus.REGISTRY, name)
    monkeypatch.setattr(registry, "BUILT_IN_NAMES", ())


@pytest.fixture
def estate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Estate:
    return make_estate(tmp_path, monkeypatch)


def document(estate: Estate, name: str) -> dict:
    return registry.load(name, estate.env)


def cache_of(estate: Estate, name: str) -> Path:
    return probe.corpus_root(name, estate.env)


def offers(out: str) -> list[str]:
    return [line for line in out.splitlines() if "--layout mono" in line]


def test_a_maven_estate_of_one_is_offered_the_mono_layout_and_keeps_its_layout(
    estate: Estate,
) -> None:
    assert estate.run("add-corpus", "--space", "ledger@main")[0] == 0
    assert document(estate, "ledger@main")["layout"] == "multirepo"

    code, out, err = estate.run("refresh-corpus", "ledger@main")

    assert (code, err) == (0, "")
    assert len(offers(out)) == 1, out
    line = offers(out)[0]
    assert OFFER.format(name="ledger@main") in line and "Maven" in line
    assert "the layout stays" in line
    after = document(estate, "ledger@main")
    assert (after["kind"], after["layout"]) == ("polyrepo", "multirepo")
    assert (cache_of(estate, "ledger@main") / "ledger" / "pom.xml").is_file()


def test_a_node_estate_of_one_and_a_many_repository_corpus_are_offered_nothing(
    estate: Estate,
) -> None:
    assert estate.run("add-corpus", "--space", "cart@develop")[0] == 0
    assert estate.run("add-corpus", "--hyperspace", "Payments")[0] == 0

    for name in ("cart@develop", "Payments"):
        code, out, _ = estate.run("refresh-corpus", name)
        assert code == 0 and offers(out) == [], out


def test_a_mono_registration_is_offered_nothing(estate: Estate) -> None:
    assert estate.run("add-corpus", "--space", "ledger@main", "--layout", "mono")[0] == 0

    code, out, _ = estate.run("refresh-corpus", "ledger@main")

    assert code == 0 and offers(out) == [], out


def test_layout_mono_re_registers_the_estate_of_one_as_a_mono_corpus(estate: Estate) -> None:
    assert estate.run("add-corpus", "books", "--space", "ledger@main")[0] == 0
    before = document(estate, "books")
    pinned = before["members"][0]["pinned_sha"]
    # What `add-corpus --space <id> --layout mono` builds at the same pin.
    assert estate.run("add-corpus", "twin", "--space", "ledger@main", "--layout", "mono")[0] == 0
    twin = cache_of(estate, "twin")
    estate.commit("ledger")

    code, out, err = estate.run("refresh-corpus", "books", "--layout", "mono")

    assert (code, err) == (0, "")
    after = document(estate, "books")
    assert (after["kind"], after["layout"]) == ("mono", "mono")
    assert registry.validate(after) == []
    for key in ("name", "name_source", "source_kind", "source_ids", "url_base", "source"):
        assert after[key] == before[key], key
    assert [m["pinned_sha"] for m in after["members"]] == [pinned], "the pin is the registered one"
    assert "re-registered books as mono" in out and offers(out) == []
    root = cache_of(estate, "books")
    assert (root / ".git").exists() and (root / "pom.xml").is_file()
    assert not (root / "ledger").exists(), "the cache directory is rebuilt in the mono layout"

    assert sorted(p.name for p in root.iterdir()) == sorted(p.name for p in twin.iterdir())
    # A later refresh keeps the mono layout and moves the pin.
    code, out, _ = estate.run("refresh-corpus", "books")
    assert code == 0 and offers(out) == []
    moved = document(estate, "books")
    assert moved["layout"] == "mono" and moved["members"][0]["pinned_sha"] == estate.shas["ledger"]


def test_layout_mono_is_refused_where_the_mono_layout_does_not_hold(estate: Estate) -> None:
    assert estate.run("add-corpus", "--space", "cart@develop")[0] == 0
    assert estate.run("add-corpus", "--hyperspace", "Payments")[0] == 0

    for name in ("cart@develop", "Payments"):
        before = document(estate, name)
        code, _, err = estate.run("refresh-corpus", name, "--layout", "mono")
        assert code == 2 and "--layout mono" in err, err
        assert document(estate, name) == before


def test_only_refresh_corpus_takes_the_layout_option_and_only_mono(estate: Estate) -> None:
    for argv in (
        ("check-corpus", "x", "--layout", "mono"),
        ("show-corpus", "x", "--layout", "mono"),
        ("refresh-corpus", "x", "--layout", "multirepo"),
    ):
        with pytest.raises(SystemExit):
            estate.run(*argv)
