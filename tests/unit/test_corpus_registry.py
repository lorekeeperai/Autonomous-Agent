"""The registration document and the registry of the product package."""

from __future__ import annotations

import copy
import io
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import project_config
from autonomous_agent.corpus_registry import registry

SHA_A = "a" * 40
SHA_B = "b" * 40


@pytest.fixture(autouse=True)
def _two_built_in_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two names kept as built-in for every test here, whatever is registered in code."""
    from autonomous_agent.harness import corpus

    for name in list(corpus.REGISTRY):
        monkeypatch.delitem(corpus.REGISTRY, name)
    monkeypatch.setattr(registry, "BUILT_IN_NAMES", ("mojaloop", "train-ticket"))


def member(name: str, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": name,
        "space_id": f"{name}@main",
        "hyperspace": "AnyCompany",
        "clone_url": f"https://bitbucket.org/anycompany/{name}.git",
        "url_source": "store",
        "branch": "main",
        "pinned_sha": SHA_A,
        "kind": "service",
        "toolchain": "maven",
    }
    row.update(over)
    return row


def document(name: str = "AnyCompany", **over: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema": 1,
        "name": name,
        "source_kind": "hyperspace",
        "source_ids": ["AnyCompany"],
        "name_source": "id",
        "kind": "polyrepo",
        "layout": "multirepo",
        "toolchain": "maven",
        "url_base": "",
        "generated_at": "2026-11-20T14:00:00Z",
        "source": "hyperspace AnyCompany of the store",
        "members": [member("zeta"), member("alpha", toolchain="node", pinned_sha=SHA_B)],
    }
    doc.update(over)
    return doc


def env_of(tmp_path: Path) -> dict[str, str]:
    return {registry.REGISTRY_DIR_ENV: str(tmp_path / "registry")}


def test_a_valid_document_round_trips_sorted_and_stable(tmp_path: Path) -> None:
    env = env_of(tmp_path)
    path = registry.write(document(), env)
    assert path == tmp_path / "registry" / "AnyCompany.json"
    loaded = registry.load("AnyCompany", env)
    assert [m["name"] for m in loaded["members"]] == ["alpha", "zeta"]
    assert loaded == {
        **document(),
        "members": sorted(document()["members"], key=lambda m: m["name"]),
    }
    text = path.read_text(encoding="utf-8")
    assert text.endswith("}\n") and not text.endswith("\n\n") and '\n  "name"' in text
    registry.write(loaded, env)
    assert path.read_text(encoding="utf-8") == text
    assert registry.registered_names(env) == ["AnyCompany"]
    assert len(registry.digest(loaded)) == 8 and registry.digest(loaded) == registry.digest(
        document()
    )


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        (lambda d: d.pop("members"), "members"),
        (lambda d: d.update(schema=2), "schema"),
        (lambda d: d.update(kind="estate"), "kind"),
        (lambda d: d.update(layout="flat"), "layout"),
        (lambda d: d.update(source_kind="bucket"), "source_kind"),
        (lambda d: d.update(source_ids="AnyCompany"), "source_ids"),
        (lambda d: d.update(name_source="guess"), "name_source"),
        (lambda d: d["members"][0].update(toolchain="gradle"), "toolchain"),
        (lambda d: d["members"][0].update(pinned_sha="abc"), "pinned_sha"),
        (lambda d: d["members"][0].pop("clone_url"), "clone_url"),
        (lambda d: d["members"][1].update(name="zeta"), "zeta"),
        (lambda d: d.update(members=[]), "members"),
    ],
)
def test_validate_names_each_missing_or_mistyped_key(change: Any, needle: str) -> None:
    doc = document()
    assert registry.validate(doc) == []
    change(doc)
    findings = registry.validate(doc)
    assert findings and any(needle in finding for finding in findings)
    with pytest.raises(ValueError, match=needle):
        registry.write(doc, {registry.REGISTRY_DIR_ENV: "/nonexistent/never-written"})


def test_a_url_with_userinfo_is_refused_and_the_secret_is_not_in_the_message() -> None:
    doc = document()
    doc["members"][0]["clone_url"] = "https://bob:s3cr3t-token@bitbucket.org/anycompany/zeta.git"
    findings = registry.validate(doc)
    assert any("clone_url" in f and "zeta" in f for f in findings)
    assert "s3cr3t" not in " ".join(findings) and "bob" not in " ".join(findings)


def test_a_built_in_name_and_an_empty_name_are_refused_naming_the_clash(tmp_path: Path) -> None:
    env = env_of(tmp_path)
    assert registry.built_in_names() == ("mojaloop", "train-ticket")
    assert "built-in corpus" in registry.name_refusal("mojaloop", env, "hyperspace", ["mojaloop"])
    assert registry.name_refusal("", env, "hyperspace", [""])
    assert registry.name_refusal("a\x07b", env, "space", ["a\x07b"])
    assert registry.name_refusal("AnyCompany", env, "hyperspace", ["AnyCompany"]) == ""
    assert any("built-in" in f for f in registry.validate(document(name="train-ticket")))


def test_layout_mono_needs_a_space_source_and_one_maven_member() -> None:
    mono = document(
        "shop@main",
        source_kind="space",
        source_ids=["shop@main"],
        kind="mono",
        layout="mono",
        members=[member("shop")],
    )
    del mono["members"][0]["hyperspace"]
    assert registry.validate(mono) == []
    assert any("layout" in f for f in registry.validate({**mono, "source_kind": "hyperspace"}))
    node = copy.deepcopy(mono)
    node["members"][0]["toolchain"] = "node"
    assert any("layout" in f for f in registry.validate(node))
    two = copy.deepcopy(mono)
    two["members"].append(member("other"))
    assert any("layout" in f for f in registry.validate(two))


def test_the_registry_directory_resolves_env_then_project_file_by_scope(tmp_path: Path) -> None:
    assert registry.registry_dir({registry.REGISTRY_DIR_ENV: str(tmp_path)}) == tmp_path
    local = registry.registry_dir({"HOME": str(tmp_path)})
    assert local == tmp_path / ".config" / "autonomous-agent" / "corpora"
    assert registry.registry_dir({"AA_AGENT_BACKEND": "agentcore"}) == Path(
        "/mnt/aa/corpora/_registry"
    )
    operator = tmp_path / "op.toml"
    operator.write_text('[harness]\ncorpus_registry_dir = "/srv/reg"\n', encoding="utf-8")
    assert registry.registry_dir({"AA_CONFIG": str(operator)}) == Path("/srv/reg")


def test_the_registry_key_is_host_only_and_the_project_file_checks() -> None:
    assert "harness.corpus_registry_dir" in project_config.HOST_ONLY_KEYS
    assert project_config.default("harness.corpus_registry_dir").startswith("~/")
    assert (
        project_config.default("harness.corpus_registry_dir", "agentcore")
        == "/mnt/aa/corpora/_registry"
    )
    out = io.StringIO()
    with redirect_stdout(out):
        assert project_config.main(["check"]) == 0
    assert "harness.corpus_registry_dir" not in project_config.unread_keys()


def test_remove_deletes_the_document_only(tmp_path: Path) -> None:
    env = env_of(tmp_path)
    path = registry.write(document(), env)
    other = path.parent / "notes.txt"
    other.write_text("keep", encoding="utf-8")
    assert registry.remove("AnyCompany", env) == path
    assert not path.exists() and other.exists()
    with pytest.raises(KeyError, match="AnyCompany"):
        registry.remove("AnyCompany", env)
    with pytest.raises(KeyError, match="AnyCompany"):
        registry.load("AnyCompany", env)


def test_the_file_name_is_derived_and_reversible_for_at_slash_and_case(tmp_path: Path) -> None:
    assert registry.file_name("AnyCompany") == "AnyCompany.json"
    assert registry.file_name("billing-api@main") == "billing-api%40main.json"
    assert registry.file_name("team/pay") == "team%2Fpay.json"
    assert registry.file_name(".hidden") == "%2Ehidden.json"
    for name in ("AnyCompany", "billing-api@main", "team/pay", ".hidden", "a%b", "Ünï code"):
        assert registry.name_of(registry.file_name(name)) == name
        assert registry.dir_name(name) + ".json" == registry.file_name(name)
    env = env_of(tmp_path)
    doc = document(
        "billing-api@main",
        source_kind="space",
        source_ids=["billing-api@main"],
        members=[{k: v for k, v in member("billing-api").items() if k != "hyperspace"}],
    )
    path = registry.write(doc, env)
    assert path.name == "billing-api%40main.json"
    assert registry.load("billing-api@main", env)["name"] == "billing-api@main"
    assert registry.registered_names(env) == ["billing-api@main"]


def test_a_name_registered_from_the_other_source_kind_is_refused_naming_it(tmp_path: Path) -> None:
    env = env_of(tmp_path)
    registry.write(document(), env)
    line = registry.name_refusal("AnyCompany", env, "space", ["AnyCompany"])
    assert "already registered from the hyperspace AnyCompany" in line
    assert "add-corpus <name> --space AnyCompany" in line and "--replace" in line
    assert registry.name_refusal("AnyCompany", env, "space", ["AnyCompany"], replace=True) == ""


def test_load_compares_the_name_key_exactly_not_the_file_name(tmp_path: Path) -> None:
    env = env_of(tmp_path)
    path = registry.write(document(), env)
    lower = path.with_name("anycompany.json")
    lower.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(KeyError):
        registry.load("anycompany", env)
    assert registry.registered_names(env) == ["AnyCompany"]


def test_a_typed_name_outside_the_allowed_characters_is_refused_naming_them() -> None:
    for good in ("everything", "Pay.ments_2", "a@b", "x" * 64):
        assert registry.typed_name_refusal(good) == ""
    for bad in ("", "has space", "team/pay", ".dot", "-dash", "x" * 65, "ü"):
        line = registry.typed_name_refusal(bad)
        assert "A-Z a-z 0-9 . _ - @" in line, bad


def test_source_ids_hold_every_hyperspace_once_in_order() -> None:
    doc = document("everything", source_ids=["Payments", "Logistics"], name_source="typed")
    assert registry.validate(doc) == []
    assert any("source_ids" in f for f in registry.validate({**doc, "source_ids": ["P", "P"]}))
    assert any("source_ids" in f for f in registry.validate({**doc, "source_ids": []}))
    space = {**doc, "source_kind": "space", "source_ids": ["a@main", "b@main"]}
    assert any("source_ids" in f for f in registry.validate(space))


def test_the_clash_refusals_name_the_way_out(tmp_path: Path) -> None:
    env = env_of(tmp_path)
    line = registry.name_refusal("mojaloop", env, "hyperspace", ["mojaloop"])
    assert line == (
        "'mojaloop' is a built-in corpus; give the registration another name: "
        "add-corpus <name> --hyperspace mojaloop"
    )
    registry.write(
        document("everything", source_ids=["Payments", "Logistics"], name_source="typed"), env
    )
    line = registry.name_refusal("everything", env, "hyperspace", ["Other"])
    assert "already registered from the hyperspaces Payments, Logistics" in line
    assert "add-corpus <name> --hyperspace Other" in line and "--replace" in line
