"""The corpus subcommands of `autonomous-agent`, over a temp estate."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from autonomous_agent import cli
from autonomous_agent.corpus_registry import commands, registry
from tests.unit.corpus_estate import BASE, Estate, make_estate

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _two_built_in_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two names kept as built-in for every test here, whatever is registered in code."""
    from autonomous_agent.harness import corpus

    for name in list(corpus.REGISTRY):
        monkeypatch.delitem(corpus.REGISTRY, name)
    monkeypatch.setattr(registry, "BUILT_IN_NAMES", ("mojaloop", "train-ticket"))


@pytest.fixture
def estate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Estate:
    return make_estate(tmp_path, monkeypatch)


def document(estate: Estate, file_name: str) -> dict:
    return json.loads((estate.registry / file_name).read_text(encoding="utf-8"))


def test_add_corpus_registers_a_hyperspace_under_its_id_and_prints_the_next_command(
    estate: Estate,
) -> None:
    code, out, err = estate.run("add-corpus", "--hyperspace", "Payments")
    assert (code, err) == (0, "")
    doc = document(estate, "Payments.json")
    assert doc["name"] == "Payments" and doc["name_source"] == "id"
    assert (doc["source_kind"], doc["source_ids"]) == ("hyperspace", ["Payments"])
    assert (doc["kind"], doc["layout"], doc["toolchain"]) == ("polyrepo", "multirepo", "maven")
    assert {m["name"]: m["toolchain"] for m in doc["members"]} == {
        "billing": "maven",
        "docs": "none",
        "ledger": "maven",
    }
    assert all(m["pinned_sha"] == estate.shas[m["name"]] for m in doc["members"])
    lines = out.splitlines()
    assert lines[0] == "hyperspace Payments: 3 spaces"
    assert lines[1] == "access: 3/3 reachable (git.example/anycompany)"
    assert lines[2].startswith("fetch: 3 repositories at their pins in ")
    assert lines[3] == "toolchains: 2 maven, 1 without (docs)"
    assert (
        lines[4]
        == "registered Payments (hyperspace): 3 repositories, many-repository, toolchain maven"
    )
    assert lines[5].strip() == str(estate.registry / "Payments.json")
    assert lines[6] == (
        "next: ./.venv/bin/python local_arm_run.py -B --corpus Payments "
        '--prompt "<your prompt>" --dry-run'
    )
    assert "--start-repo" not in out
    assert (estate.cache / "Payments" / "pins.json").is_file()


REFUSALS: list[tuple[list[str], str]] = [
    ([], "--hyperspace"),
    (["--hyperspace", "Payments", "--space", "web@main"], "--space"),
    (["--space", "web@main", "--space", "cart@develop"], "--space"),
    (
        ["--hyperspace", "Payments", "--hyperspace", "Payments", "both"],
        "--hyperspace Payments is named twice",
    ),
    (["--hyperspace", "Payments", "--hyperspace", "Logistics"], "needs a name"),
    (["bad name", "--hyperspace", "Payments"], "A-Z a-z 0-9"),
    (["mojaloop", "--hyperspace", "Payments"], "built-in corpus"),
    (["--hyperspace", "Nowhere"], "--hyperspace"),
    (["--hyperspace", "Empty"], "Empty"),
    (["--space", "ghost@main"], "--space"),
    (["--hyperspace", "Ghosts"], "not in the store's listing"),
    (["--hyperspace", "Local"], "--url-base"),
    (["--hyperspace", "NoCommit"], "no commit"),
    (["--hyperspace", "Twins"], "one repository name"),
    (["--hyperspace", "Unreachable"], "cannot be reached"),
    (["--hyperspace", "Payments", "--layout", "mono"], "--layout mono"),
    (["--space", "web@main", "--layout", "mono"], "--layout mono"),
]


@pytest.mark.parametrize(
    ("argv", "needle"), REFUSALS, ids=[r[1] + str(i) for i, r in enumerate(REFUSALS)]
)
def test_add_corpus_writes_nothing_on_any_refusal(
    estate: Estate, argv: list[str], needle: str
) -> None:
    estate.spaces += [
        {"space_id": "local@main", "repo_url": "/src/local", "last_commit_sha": "a" * 40},
        {"space_id": "nocommit@main", "repo_url": f"{BASE}nocommit", "last_commit_sha": ""},
        {"space_id": "web@develop", "repo_url": f"{BASE}web", "last_commit_sha": "a" * 40},
        {"space_id": "gone@main", "repo_url": f"{BASE}gone", "last_commit_sha": "a" * 40},
    ]
    estate.hyperspaces += [
        {"id": "Ghosts", "name": "g", "space_ids": ["ghost@main"]},
        {"id": "Local", "name": "l", "space_ids": ["local@main"]},
        {"id": "NoCommit", "name": "n", "space_ids": ["nocommit@main"]},
        {"id": "Twins", "name": "t", "space_ids": ["web@main", "web@develop"]},
        {"id": "Unreachable", "name": "u", "space_ids": ["web@main", "gone@main"]},
    ]
    code, _out, err = estate.run("add-corpus", *argv)
    assert code == 2
    assert err.startswith("add-corpus: ") and err.count("\n") == 1 and needle in err
    assert estate.files() == []


def test_the_reader_failing_is_one_refusal_line(estate: Estate) -> None:
    seams = estate.seams()

    def failing() -> list:
        raise commands.SourceRefusal("the hyperspace reader failed (lorekeeper_python): boom")

    seams.read_hyperspaces = failing
    parser_args = cli.argparse.Namespace(
        command="add-corpus",
        name=None,
        hyperspace=["Payments"],
        space=[],
        url_base="",
        layout=None,
        replace=False,
    )
    import io

    err = io.StringIO()
    assert commands.dispatch(parser_args, estate.env, seams=seams, out=io.StringIO(), err=err) == 2
    assert "lorekeeper_python" in err.getvalue() and estate.files() == []


def test_add_corpus_layout_mono_only_with_space_and_a_maven_repository(estate: Estate) -> None:
    code, out, _ = estate.run("add-corpus", "--space", "ledger@main", "--layout", "mono")
    assert code == 0
    doc = document(estate, "ledger%40main.json")
    assert (doc["kind"], doc["layout"]) == ("mono", "mono")
    assert "registered ledger@main (space): 1 repository, mono, toolchain maven" in out
    assert (estate.cache / "ledger%40main" / "pom.xml").is_file()
    code, _, err = estate.run("add-corpus", "--space", "web@main", "--layout", "mono")
    assert code == 2 and "web is node" in err and "estate of one" in err
    code, _, err = estate.run("add-corpus", "--hyperspace", "Front", "--layout", "mono")
    assert code == 2 and "--space" in err
    assert estate.files() == ["ledger%40main.json"]


def test_add_corpus_refuses_a_built_in_id_and_an_id_registered_from_either_kind_without_replace(
    estate: Estate,
) -> None:
    estate.hyperspaces.append({"id": "mojaloop", "name": "m", "space_ids": ["web@main"]})
    code, _, err = estate.run("add-corpus", "--hyperspace", "mojaloop")
    assert code == 2 and "add-corpus <name> --hyperspace mojaloop" in err
    assert estate.run("add-corpus", "--hyperspace", "Front")[0] == 0
    code, _, err = estate.run("add-corpus", "--hyperspace", "Front")
    assert (
        code == 2 and "already registered from the hyperspace Front" in err and "--replace" in err
    )
    estate.spaces.append(
        {"space_id": "Front", "repo_url": f"{BASE}docs", "last_commit_sha": estate.shas["docs"]}
    )
    code, _, err = estate.run("add-corpus", "--space", "Front")
    assert code == 2 and "add-corpus <name> --space Front" in err
    assert document(estate, "Front.json")["source_kind"] == "hyperspace"
    assert estate.run("add-corpus", "--space", "Front", "--replace")[0] == 0
    assert document(estate, "Front.json")["source_kind"] == "space"


def test_list_corpus_shows_store_hyperspaces_built_ins_and_registrations(estate: Estate) -> None:
    estate.spaces.append(
        {"space_id": "local@main", "repo_url": "/src/local", "last_commit_sha": "a" * 40}
    )
    estate.hyperspaces[0]["space_ids"].append("local@main")
    code, out, _ = estate.run("list-corpus")
    assert code == 0
    assert "store (lorekeeper_python = /lk/.venv/bin/python)" in out
    payments = next(line for line in out.splitlines() if line.strip().startswith("Payments"))
    assert payments.split() == ["Payments", "4", "3", "1"]
    assert "train-ticket" in out and "mojaloop" in out and "built-in" in out
    assert "(none registered - add-corpus --hyperspace <id> | --space <space id>)" in out
    estate.run("add-corpus", "--hyperspace", "Front")
    _, out, _ = estate.run("list-corpus")
    front = next(
        line for line in out.split("corpora\n")[1].splitlines() if line.strip().startswith("Front ")
    )
    assert "registered" in front and "2 repositories" in front and "many-repository" in front
    assert "none registered" not in out


def test_show_corpus_prints_one_row_per_repository_and_no_userinfo(estate: Estate) -> None:
    estate.spaces[0]["repo_url"] = "https://bob:s3cr3t@git.example/anycompany/web"
    code, out, _ = estate.run("add-corpus", "--hyperspace", "Front")
    assert code == 0 and "credential" in out and "s3cr3t" not in out
    assert "s3cr3t" not in (estate.registry / "Front.json").read_text(encoding="utf-8")
    code, out, _ = estate.run("show-corpus", "Front")
    assert code == 0 and "s3cr3t" not in out and "bob" not in out
    rows = [line.split() for line in out.splitlines()[2:]]
    assert rows == [
        ["cart", "develop", estate.shas["cart"][:12], "node", "git.example/anycompany"],
        ["web", "main", estate.shas["web"][:12], "node", "git.example/anycompany"],
    ]
    assert out.splitlines()[0].startswith(
        "Front: hyperspace Front, 2 repositories, many-repository"
    )
    code, _, err = estate.run("show-corpus", "Nope")
    assert code == 2 and "Nope" in err and "Front" in err and "add-corpus" in err


def test_check_corpus_exits_0_in_step_and_1_naming_the_moved_pin_and_membership(
    estate: Estate,
) -> None:
    estate.run("add-corpus", "--hyperspace", "Payments")
    code, out, _ = estate.run("check-corpus", "Payments")
    assert (code, out) == (0, "Payments: in step with the store\n")
    old = estate.shas["ledger"]
    new = estate.commit("ledger")
    estate.hyperspaces[0]["space_ids"] = ["ledger@main", "billing@main", "web@main"]
    code, out, _ = estate.run("check-corpus", "Payments")
    assert code == 1
    assert f"moved: ledger {old[:12]} -> {new[:12]}" in out
    assert "added: web (web@main)" in out and "removed: docs (docs@main)" in out
    assert "refresh-corpus Payments" in out
    assert document(estate, "Payments.json")["members"][2]["pinned_sha"] == old


def test_refresh_corpus_rewrites_pins_and_keeps_url_base_and_layout(estate: Estate) -> None:
    estate.spaces.append(
        {"space_id": "docs2@main", "repo_url": "/src/docs", "last_commit_sha": estate.shas["docs"]}
    )
    estate.hyperspaces.append(
        {"id": "Mixed", "name": "m", "space_ids": ["ledger@main", "docs2@main"]}
    )
    assert estate.run("add-corpus", "--hyperspace", "Mixed", "--url-base", BASE)[0] == 0
    before = document(estate, "Mixed.json")
    assert before["url_base"] == BASE
    assert {m["name"]: m["url_source"] for m in before["members"]} == {
        "docs": "url-base",
        "ledger": "store",
    }
    new = estate.commit("ledger")
    code, out, _ = estate.run("refresh-corpus", "Mixed")
    assert code == 0 and "refreshed Mixed: 1 moved, 0 added, 0 removed; 2 repositories" in out
    after = document(estate, "Mixed.json")
    assert after["url_base"] == BASE and after["layout"] == before["layout"]
    assert {m["name"]: m["pinned_sha"] for m in after["members"]}["ledger"] == new
    pins = json.loads((estate.cache / "Mixed" / "pins.json").read_text(encoding="utf-8"))
    assert pins["ledger"] == new
    assert estate.run("check-corpus", "Mixed")[0] == 0


def test_remove_corpus_deletes_the_registration_and_names_the_cache_it_removes(
    estate: Estate,
) -> None:
    estate.run("add-corpus", "--hyperspace", "Front")
    code, out, _ = estate.run("remove-corpus", "Front")
    assert code == 0 and f"removed cache: {estate.cache / 'Front'}" in out
    assert estate.files() == [] and not (estate.cache / "Front").exists()
    code, _, err = estate.run("remove-corpus", "Front")
    assert code == 2 and "no registered corpus Front" in err


def test_run_and_resume_parse_as_before_and_there_is_one_entry_point(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["run", "--prompt", "  "]) == 2
    assert "--prompt must not be empty" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["resume"])
    capsys.readouterr()
    assert not (REPO / "autonomous_agent" / "__main__.py").exists()
    scripts = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "scripts"
    ]
    assert scripts == {"autonomous-agent": "autonomous_agent.cli:main"}
    with pytest.raises(SystemExit):
        cli.main(["add-corpora", "--hyperspace", "X"])
    capsys.readouterr()


def test_cli_main_dispatches_a_corpus_subcommand(
    estate: Estate, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for key, value in estate.env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(commands, "default_seams", lambda env=None: estate.seams())
    assert cli.main(["add-corpus", "--hyperspace", "Front"]) == 0
    assert (estate.registry / "Front.json").is_file()
    assert "registered Front (hyperspace)" in capsys.readouterr().out
    assert cli.main(["add-corpus"]) == 2
    assert capsys.readouterr().err.startswith("add-corpus: ")


def test_add_corpus_registers_one_space_under_its_space_id(estate: Estate) -> None:
    code, out, _ = estate.run("add-corpus", "--space", "cart@develop")
    assert code == 0 and "hyperspaces" not in estate.reads
    doc = document(estate, "cart%40develop.json")
    assert doc["name"] == "cart@develop" and doc["source_ids"] == ["cart@develop"]
    assert (doc["source_kind"], doc["kind"], doc["layout"]) == ("space", "polyrepo", "multirepo")
    assert [m["name"] for m in doc["members"]] == ["cart"] and "hyperspace" not in doc["members"][0]
    assert "registered cart@develop (space): 1 repository, many-repository, toolchain node" in out
    assert "--corpus cart@develop " in out
    assert (estate.cache / "cart%40develop" / "cart" / "package.json").is_file()


def test_add_corpus_takes_hyperspaces_or_one_space_never_both(estate: Estate) -> None:
    for argv in (
        ["add-corpus"],
        ["add-corpus", "--hyperspace", "Front", "--space", "web@main"],
        ["add-corpus", "--space", "web@main", "--space", "cart@develop"],
    ):
        code, _, err = estate.run(*argv)
        assert code == 2 and "--space" in err
    assert estate.reads == [] and estate.files() == []


def test_the_other_commands_take_the_exact_name_including_at(estate: Estate) -> None:
    estate.run("add-corpus", "--space", "cart@develop")
    assert estate.run("show-corpus", "cart@develop")[0] == 0
    assert estate.run("check-corpus", "cart@develop")[0] == 0
    assert estate.run("refresh-corpus", "cart@develop")[0] == 0
    assert estate.run("show-corpus", "cart")[0] == 2
    assert estate.run("show-corpus", "cart%40develop")[0] == 2
    assert estate.run("remove-corpus", "cart@develop")[0] == 0
    assert registry.registered_names(estate.env) == []


def test_add_corpus_joins_two_hyperspaces_under_a_typed_name(estate: Estate) -> None:
    code, out, _ = estate.run(
        "add-corpus", "everything", "--hyperspace", "Payments", "--hyperspace", "Logistics"
    )
    assert code == 0
    doc = document(estate, "everything.json")
    assert doc["name"] == "everything" and doc["name_source"] == "typed"
    assert doc["source_ids"] == ["Payments", "Logistics"]
    assert {m["name"]: m["hyperspace"] for m in doc["members"]} == {
        "billing": "Payments",
        "cart": "Logistics",
        "docs": "Payments",
        "ledger": "Payments",
    }
    lines = out.splitlines()
    assert lines[:2] == ["hyperspace Payments: 3 spaces", "hyperspace Logistics: 1 space"]
    assert (
        "registered everything (hyperspaces Payments, Logistics): 4 repositories, "
        "many-repository, toolchain maven"
    ) in lines


def test_add_corpus_two_hyperspaces_without_a_name_is_refused_showing_the_form(
    estate: Estate,
) -> None:
    code, _, err = estate.run("add-corpus", "--hyperspace", "Payments", "--hyperspace", "Logistics")
    assert code == 2
    assert err == (
        "add-corpus: a corpus of 2 hyperspaces needs a name: "
        "add-corpus <name> --hyperspace Payments --hyperspace Logistics\n"
    )
    assert estate.reads == []


def test_a_typed_name_is_the_way_out_of_a_built_in_or_registered_clash(estate: Estate) -> None:
    estate.hyperspaces.append({"id": "mojaloop", "name": "m", "space_ids": ["web@main"]})
    assert estate.run("add-corpus", "--hyperspace", "mojaloop")[0] == 2
    assert estate.run("add-corpus", "ml-estate", "--hyperspace", "mojaloop")[0] == 0
    assert document(estate, "ml-estate.json")["source_ids"] == ["mojaloop"]
    assert estate.run("add-corpus", "--hyperspace", "Front")[0] == 0
    assert estate.run("add-corpus", "--hyperspace", "Front")[0] == 2
    assert estate.run("add-corpus", "front-2", "--hyperspace", "Front")[0] == 0
    assert estate.files() == ["Front.json", "front-2.json", "ml-estate.json"]


def test_check_and_refresh_corpus_re_read_every_recorded_hyperspace(estate: Estate) -> None:
    estate.run("add-corpus", "everything", "--hyperspace", "Payments", "--hyperspace", "Logistics")
    estate.hyperspaces[1]["space_ids"].append("web@main")
    code, out, _ = estate.run("check-corpus", "everything")
    assert code == 1 and "added: web (web@main)" in out
    assert estate.run("refresh-corpus", "everything")[0] == 0
    doc = document(estate, "everything.json")
    assert doc["source_ids"] == ["Payments", "Logistics"] and doc["name_source"] == "typed"
    assert {m["name"]: m["hyperspace"] for m in doc["members"]}["web"] == "Logistics"
    assert estate.run("check-corpus", "everything")[0] == 0
