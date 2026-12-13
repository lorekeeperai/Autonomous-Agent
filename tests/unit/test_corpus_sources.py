"""The hyperspace reader and the join of a store reading into registration members."""

from __future__ import annotations

import json
from typing import Any

import pytest

from autonomous_agent.corpus_registry import sources
from autonomous_agent.corpus_registry.sources import SourceRefusal

SHA = "c" * 40


def space(name: str, branch: str = "main", **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "space_id": f"{name}@{branch}",
        "space_kind": "service",
        "repo_url": f"https://bitbucket.org/anycompany/{name}",
        "last_commit_sha": SHA,
        "component_count": 3,
    }
    row.update(over)
    return row


def hyperspace(identifier: str, *space_ids: str) -> dict[str, Any]:
    return {"id": identifier, "name": identifier.title(), "space_ids": list(space_ids)}


SPACES = [space("orders"), space("cart", "develop"), space("billing"), space("lonely")]
HYPERSPACES = [
    hyperspace("Payments", "orders@main", "billing@main"),
    hyperspace("Logistics", "cart@develop", "orders@main"),
    hyperspace("Empty"),
]


def test_a_hyperspace_joins_into_one_sorted_member_list() -> None:
    members, notes = sources.members_of_hyperspaces(["Payments"], HYPERSPACES, SPACES, "")
    assert notes == []
    assert [m["name"] for m in members] == ["billing", "orders"]
    assert members[1] == {
        "name": "orders",
        "space_id": "orders@main",
        "hyperspace": "Payments",
        "clone_url": "https://bitbucket.org/anycompany/orders",
        "url_source": "store",
        "branch": "main",
        "pinned_sha": SHA,
        "kind": "service",
    }
    wrapped, _ = sources.members_of_hyperspaces(
        ["Payments"], HYPERSPACES, {"repositories": SPACES}, ""
    )
    assert wrapped == members
    dotgit = [space("orders", repo_url="https://bitbucket.org/anycompany/orders.git/")]
    only, _ = sources.members_of_hyperspaces(["P"], [hyperspace("P", "orders@main")], dotgit, "")
    assert only[0]["clone_url"] == "https://bitbucket.org/anycompany/orders"


def test_a_local_path_space_takes_the_url_base() -> None:
    spaces = [space("orders"), space("ledger", repo_url="/home/someone/src/ledger")]
    hs = [hyperspace("Payments", "orders@main", "ledger@main")]
    members, _ = sources.members_of_hyperspaces(
        ["Payments"], hs, spaces, "https://bitbucket.org/anycompany"
    )
    ledger = members[0]
    assert ledger["clone_url"] == "https://bitbucket.org/anycompany/ledger.git"
    assert ledger["url_source"] == "url-base" and members[1]["url_source"] == "store"


def test_local_path_spaces_without_a_url_base_are_refused_all_named_in_one_line() -> None:
    spaces = [
        space("orders"),
        space("ledger", repo_url="/src/ledger"),
        space("risk", repo_url="file:///src/risk"),
        space("payouts", repo_url=""),
    ]
    hs = [hyperspace("Payments", "orders@main", "ledger@main", "risk@main", "payouts@main")]
    with pytest.raises(SourceRefusal) as caught:
        sources.members_of_hyperspaces(["Payments"], hs, spaces, "")
    line = str(caught.value)
    assert "\n" not in line and "3 spaces of Payments were ingested from a local path" in line
    assert "(ledger, payouts, risk)" in line and "--url-base" in line


def test_an_unknown_and_an_empty_hyperspace_are_refused_by_name() -> None:
    with pytest.raises(SourceRefusal, match="Nowhere.*Empty, Logistics, Payments"):
        sources.members_of_hyperspaces(["Nowhere"], HYPERSPACES, SPACES, "")
    with pytest.raises(SourceRefusal, match="hyperspace Empty holds no space"):
        sources.members_of_hyperspaces(["Empty"], HYPERSPACES, SPACES, "")


def test_a_space_id_matches_exactly_then_by_branch_suffix_and_ambiguity_is_refused() -> None:
    hs = [hyperspace("H", "orders@main", "cart")]
    members, _ = sources.members_of_hyperspaces(["H"], hs, SPACES, "")
    assert [m["space_id"] for m in members] == ["cart@develop", "orders@main"]
    two = [*SPACES, space("cart", "main")]
    with pytest.raises(SourceRefusal, match="cart.*cart@develop, cart@main"):
        sources.members_of_hyperspaces(["H"], hs, two, "")
    with pytest.raises(SourceRefusal, match="ghost@main.*not in the store's listing"):
        sources.members_of_hyperspaces(["G"], [hyperspace("G", "ghost@main")], SPACES, "")


def test_a_space_without_a_commit_and_two_spaces_with_one_repository_name_are_refused() -> None:
    hs = [hyperspace("H", "orders@main")]
    with pytest.raises(SourceRefusal, match="orders@main.*no commit"):
        sources.members_of_hyperspaces(["H"], hs, [space("orders", last_commit_sha="")], "")
    twins = [space("orders"), space("orders", "develop")]
    hs = [hyperspace("H", "orders@main", "orders@develop")]
    with pytest.raises(
        SourceRefusal, match="orders@main.*orders@develop|orders@develop.*orders@main"
    ):
        sources.members_of_hyperspaces(["H"], hs, twins, "")


def test_a_stored_url_with_a_credential_is_kept_without_it_and_never_printed() -> None:
    spaces = [
        space("orders", repo_url="https://bob:tok3n-s3cret@bitbucket.org/anycompany/orders.git")
    ]
    members, notes = sources.members_of_hyperspaces(
        ["H"], [hyperspace("H", "orders@main")], spaces, ""
    )
    assert members[0]["clone_url"] == "https://bitbucket.org/anycompany/orders"
    assert len(notes) == 1 and "orders" in notes[0]
    assert "tok3n" not in json.dumps(members) + notes[0] and "bob" not in notes[0]


def test_the_reader_passes_no_secret_on_its_command_line_and_reports_its_last_line_on_failure() -> (
    None
):
    calls: list[tuple[list[str], dict[str, str]]] = []
    env = {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket", "AWS_SECRET_ACCESS_KEY": "s3cr3t", "OTHER": "x"}

    def run(argv: list[str], child_env: dict[str, str], timeout: float) -> tuple[int, str, str]:
        calls.append((argv, child_env))
        return 0, json.dumps(HYPERSPACES), "a warning\n"

    assert sources.read_hyperspaces("/lk/python", env, run=run) == HYPERSPACES
    argv, child_env = calls[0]
    assert argv == ["/lk/python", "-c", sources.SNIPPET]
    assert "s3cr3t" not in " ".join(argv) and "kb-bucket" not in " ".join(argv)
    assert child_env["AWS_SECRET_ACCESS_KEY"] == "s3cr3t" and "OTHER" not in child_env

    def failing(argv: list[str], child_env: dict[str, str], timeout: float) -> tuple[int, str, str]:
        return 1, "", "Traceback\nboto: could not reach https://u:pw@host/x\n"

    with pytest.raises(SourceRefusal) as caught:
        sources.read_hyperspaces("/lk/python", env, run=failing)
    assert "could not reach https://host/x" in str(caught.value) and "pw" not in str(caught.value)
    with pytest.raises(SourceRefusal, match="lorekeeper_python"):
        sources.read_hyperspaces("", env, run=run)
    with pytest.raises(SourceRefusal, match="not JSON"):
        sources.read_hyperspaces("/lk/python", env, run=lambda a, e, t: (0, "a table", ""))


def test_a_space_id_registers_exactly_one_member() -> None:
    members, notes = sources.member_of_space("cart@develop", SPACES, "")
    assert notes == [] and len(members) == 1
    assert members[0]["name"] == "cart" and members[0]["branch"] == "develop"
    assert "hyperspace" not in members[0]


def test_an_unknown_space_is_refused_naming_the_closest_ids() -> None:
    with pytest.raises(SourceRefusal) as caught:
        sources.member_of_space("cart@main", SPACES, "")
    line = str(caught.value)
    assert "cart@main" in line and "cart@develop" in line and line.count("@") <= 4
    with pytest.raises(SourceRefusal):
        sources.member_of_space("cart", SPACES, "")


def test_two_hyperspaces_join_into_one_union_and_a_shared_space_is_taken_once() -> None:
    members, _ = sources.members_of_hyperspaces(["Payments", "Logistics"], HYPERSPACES, SPACES, "")
    assert [(m["name"], m["hyperspace"]) for m in members] == [
        ("billing", "Payments"),
        ("cart", "Logistics"),
        ("orders", "Payments"),
    ]


def test_a_hyperspace_named_twice_is_refused() -> None:
    with pytest.raises(SourceRefusal, match="Payments is named twice"):
        sources.members_of_hyperspaces(["Payments", "Payments"], HYPERSPACES, SPACES, "")
