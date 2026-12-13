"""A Maven repository whose parent POM lives outside it: the corpus carries the parent, the gate
installs it and the corpus's repositories it depends on, and a parent found nowhere is named."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.corpus_registry import parents
from autonomous_agent.harness import maven_repo_gate

pytestmark = pytest.mark.unit

PARENT = ("org.shop", "shop-parent", "1.0")
GRAND = ("org.shop", "shop-root", "1.0")


def pom(
    artifact: str,
    *,
    parent: tuple[str, str, str] | None = None,
    relative: str | None = "../pom.xml",
    group: str = "",
    version: str = "",
    depends: tuple[str, ...] = (),
    packaging: str = "",
) -> str:
    lines = ["<project>", "<modelVersion>4.0.0</modelVersion>"]
    if parent:
        lines += ["<parent>", f"<groupId>{parent[0]}</groupId>"]
        lines += [f"<artifactId>{parent[1]}</artifactId>", f"<version>{parent[2]}</version>"]
        if relative is not None:
            lines.append(f"<relativePath>{relative}</relativePath>")
        lines.append("</parent>")
    if group:
        lines.append(f"<groupId>{group}</groupId>")
    lines.append(f"<artifactId>{artifact}</artifactId>")
    if version:
        lines.append(f"<version>{version}</version>")
    if packaging:
        lines.append(f"<packaging>{packaging}</packaging>")
    if depends:
        lines.append("<dependencies>")
        for name in depends:
            lines.append(
                f"<dependency><groupId>org.shop</groupId><artifactId>{name}</artifactId></dependency>"
            )
        lines.append("</dependencies>")
    lines.append("</project>")
    return "\n".join(lines) + "\n"


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def corpus(tmp_path: Path) -> tuple[Path, list[dict[str, Any]], Path]:
    """A corpus directory of three repositories split out of one tree, and the tree's directory
    (the local addresses): `common`, `orders` (depends on `common`) and `web` (no POM)."""
    tree = tmp_path / "tree"
    write(tree / "pom.xml", pom("shop-parent", group="org.shop", version="1.0", packaging="pom"))
    root = tmp_path / "cache" / "Shop"
    members = []
    for name, text in (
        ("common", pom("common", parent=PARENT)),
        ("orders", pom("orders", parent=PARENT, depends=("common",))),
    ):
        write(root / name / "pom.xml", text)
        write(tree / name / "pom.xml", text)
        members.append({"name": name, "clone_url": str(tree / name), "url_source": "local"})
    write(root / "web" / "package.json", "{}")
    members.append({"name": "web", "clone_url": str(tree / "web"), "url_source": "local"})
    return root, members, tree


def test_a_parent_beside_the_local_address_is_kept_with_its_own_parent(tmp_path: Path) -> None:
    root, members, tree = corpus(tmp_path)
    write(
        tree / "pom.xml",
        pom(
            "shop-parent", parent=GRAND, relative="../root/pom.xml", version="1.0", packaging="pom"
        ),
    )
    write(tmp_path / "root" / "pom.xml", pom("shop-root", group="org.shop", version="1.0"))

    index = parents.collect(root, members)

    assert index["unresolved"] == {} and index["members"] == {}
    assert sorted(index["files"]) == ["org.shop:shop-parent:1.0", "org.shop:shop-root:1.0"]
    for relative in index["files"].values():
        assert relative.startswith(".parent-poms/") and (root / relative).is_file()
    assert parents.read_index(root) == index
    assert parents.unresolved_line(index) == ""


def test_a_parent_that_is_a_repository_of_the_corpus_is_named_not_copied(tmp_path: Path) -> None:
    root, members, tree = corpus(tmp_path)
    (tree / "pom.xml").unlink()
    write(root / "base" / "pom.xml", pom("shop-parent", group="org.shop", version="1.0"))
    members.append({"name": "base", "clone_url": "https://git.example/base", "url_source": "store"})

    index = parents.collect(root, members)

    assert index == {"files": {}, "members": {"org.shop:shop-parent:1.0": "base"}, "unresolved": {}}
    assert parents.siblings_needed(root, [m["name"] for m in members], "orders") == [
        "base",
        "common",
    ]


def test_a_given_parent_is_kept_and_one_found_nowhere_is_named(tmp_path: Path) -> None:
    root, members, tree = corpus(tmp_path)
    (tree / "pom.xml").unlink()

    missing = parents.collect(root, members)
    assert missing["unresolved"] == {"org.shop:shop-parent:1.0": ["common", "orders"]}
    line = parents.unresolved_line(missing)
    assert line.startswith(
        "gate: 2 repositories name a parent POM by a path outside the repository"
    )
    assert "org.shop:shop-parent:1.0 (common, orders)" in line and "--parent-pom <file>" in line

    given = write(tmp_path / "given.xml", pom("shop-parent", group="org.shop", version="1.0"))
    index = parents.collect(root, members, given=[given])
    assert index["unresolved"] == {} and list(index["files"]) == ["org.shop:shop-parent:1.0"]


def test_a_parent_inside_the_repository_or_from_a_maven_repository_needs_nothing(
    tmp_path: Path,
) -> None:
    root = tmp_path / "cache" / "Own"
    write(root / "one" / "pom.xml", pom("one", parent=PARENT, relative="build/pom.xml"))
    write(root / "one" / "build" / "pom.xml", pom("shop-parent", group="org.shop", version="1.0"))
    write(
        root / "two" / "pom.xml", pom("two", parent=("org.spring", "boot-parent", "3"), relative="")
    )
    members = [{"name": name, "clone_url": "u", "url_source": "store"} for name in ("one", "two")]

    assert parents.collect(root, members) == {"files": {}, "members": {}, "unresolved": {}}
    assert not (root / parents.PARENTS_DIRNAME).exists()


class Maven:
    """The gate's Maven, recorded: every install and every test run, in order."""

    def __init__(self, failing: tuple[str, ...] = ()) -> None:
        self.calls: list[tuple[str, str, bool]] = []
        self.failing = failing

    def install(
        self, tree: Path, m2: Path, timeout_s: int, runtime: str, pom_only: bool
    ) -> tuple[int, str]:
        self.calls.append(("install", tree.name, pom_only))
        return (1, "cannot install") if tree.name in self.failing else (0, "")

    def test(self, tree: Path, m2: Path, timeout_s: int, runtime: str) -> tuple[int, str]:
        self.calls.append(("test", tree.name, False))
        report = tree / "target" / "surefire-reports" / "TEST-a.xml"
        write(report, '<testsuite><testcase classname="A" name="t"/></testsuite>')
        return 0, ""


def test_the_gate_installs_the_parents_and_the_siblings_before_each_build(tmp_path: Path) -> None:
    root, members, _ = corpus(tmp_path)
    parents.collect(root, members)
    changed = tmp_path / "arm" / "orders"
    write(changed / "pom.xml", (root / "orders" / "pom.xml").read_text(encoding="utf-8"))
    maven = Maven()
    prepare = maven_repo_gate.Preparation(
        pinned=root,
        members=["common", "orders", "web"],
        changed={"orders": changed},
        scratch=tmp_path / "scratch",
        cache=tmp_path / "m2",
        runtime="local",
        timeout_s=60,
        install=maven.install,
    )
    baseline, current = tmp_path / "gate" / "orders-baseline", tmp_path / "gate" / "orders"
    for tree in (baseline, current):
        write(tree / "pom.xml", (root / "orders" / "pom.xml").read_text(encoding="utf-8"))

    row = maven_repo_gate.gate_repository(
        "orders",
        baseline,
        current,
        runtime="local",
        cache=tmp_path / "m2",
        timeout_s=60,
        run=maven.test,
        prepare=prepare,
    )

    assert row["built"] == "success" and row["tests"] == 1
    assert row["prepared"] == {"parents": 1, "siblings": ["common"]}
    # The parent POM once, the sibling at its pin once (the arm did not change it), then the builds.
    assert maven.calls == [
        ("install", "org.shop__shop-parent__1.0", True),
        ("install", "common-pinned", False),
        ("test", "orders-baseline", False),
        ("test", "orders", False),
    ]


def test_a_sibling_the_arm_changed_is_installed_changed_for_the_changed_build(
    tmp_path: Path,
) -> None:
    root, members, _ = corpus(tmp_path)
    parents.collect(root, members)
    arm = tmp_path / "arm"
    for name in ("common", "orders"):
        write(arm / name / "pom.xml", (root / name / "pom.xml").read_text(encoding="utf-8"))
    maven = Maven()
    prepare = maven_repo_gate.Preparation(
        pinned=root,
        members=["common", "orders", "web"],
        changed={"common": arm / "common", "orders": arm / "orders"},
        scratch=tmp_path / "scratch",
        cache=tmp_path / "m2",
        runtime="local",
        timeout_s=60,
        install=maven.install,
    )
    for name in ("common", "orders"):
        baseline, current = tmp_path / "gate" / f"{name}-baseline", tmp_path / "gate" / name
        for tree in (baseline, current):
            write(tree / "pom.xml", (root / name / "pom.xml").read_text(encoding="utf-8"))
        maven_repo_gate.gate_repository(
            name,
            baseline,
            current,
            runtime="local",
            cache=tmp_path / "m2",
            timeout_s=60,
            run=maven.test,
            prepare=prepare,
        )

    assert maven.calls == [
        ("install", "org.shop__shop-parent__1.0", True),
        ("test", "common-baseline", False),
        ("test", "common", False),
        # `orders`: its baseline against the pinned sibling, its change against the changed one.
        ("install", "common-pinned", False),
        ("test", "orders-baseline", False),
        ("install", "common-changed", False),
        ("test", "orders", False),
    ]


def test_a_preparation_that_fails_leaves_the_repository_unmeasured_with_the_reason(
    tmp_path: Path,
) -> None:
    root, members, _ = corpus(tmp_path)
    parents.collect(root, members)
    maven = Maven(failing=("common-pinned",))
    prepare = maven_repo_gate.Preparation(
        pinned=root,
        members=["common", "orders"],
        changed={},
        scratch=tmp_path / "scratch",
        cache=tmp_path / "m2",
        runtime="local",
        timeout_s=60,
        install=maven.install,
    )
    baseline, current = tmp_path / "gate" / "orders-baseline", tmp_path / "gate" / "orders"
    for tree in (baseline, current):
        write(tree / "pom.xml", (root / "orders" / "pom.xml").read_text(encoding="utf-8"))

    row = maven_repo_gate.gate_repository(
        "orders",
        baseline,
        current,
        runtime="local",
        cache=tmp_path / "m2",
        timeout_s=60,
        run=maven.test,
        prepare=prepare,
    )

    assert row["built"] == "not gated" and row["unmeasured"] is True
    assert "common" in row["failure_tail"] and "cannot install" in row["failure_tail"]
    assert [call for call in maven.calls if call[0] == "test"] == []
    assert json.dumps(row)


def _store(tmp_path: Path, *, with_parent: bool) -> Any:
    """A store of one hyperspace whose two Maven repositories are local git directories split out
    of one tree; the tree's parent POM lies beside them when `with_parent`."""
    from autonomous_agent.corpus_registry import commands
    from tests.unit.test_corpus_sources_local_address import git, repository, row

    tree = tmp_path / "tree"
    if with_parent:
        write(
            tree / "pom.xml", pom("shop-parent", group="org.shop", version="1.0", packaging="pom")
        )
    spaces = []
    for name, text in (
        ("common", pom("common", parent=PARENT)),
        ("orders", pom("orders", parent=PARENT, depends=("common",))),
    ):
        repo, _ = repository(tree, name)
        write(repo / "pom.xml", text)
        git(repo, "add", "-A")
        git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "2")
        spaces.append(row(name, str(repo), git(repo, "rev-parse", "HEAD")))
    return commands.Seams(
        read_hyperspaces=lambda: [
            {"id": "Shop", "name": "Shop", "space_ids": ["common@main", "orders@main"]}
        ],
        list_spaces=lambda: [dict(s) for s in spaces],
        now=lambda: "2026-11-25T13:00:00Z",
    )


def test_registration_keeps_the_parent_and_a_launch_names_what_the_corpus_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import io

    from autonomous_agent.corpus_registry import commands, probe, registry

    monkeypatch.setenv(registry.REGISTRY_DIR_ENV, str(tmp_path / "registry"))
    monkeypatch.setenv("AA_CORPUS_CACHE", str(tmp_path / "cache"))

    out = io.StringIO()
    name = commands.launch_corpus(
        "hyperspace", "Shop", None, _store(tmp_path / "a", with_parent=True), out
    )
    said = out.getvalue()
    assert "gate: 1 parent POM kept with the corpus (org.shop:shop-parent:1.0)" in said
    assert "does not hold" not in said
    root = probe.corpus_root(name, None)
    assert parents.read_index(root)["files"] == {
        "org.shop:shop-parent:1.0": ".parent-poms/org.shop__shop-parent__1.0/pom.xml"
    }

    # Without the parent beside the addresses the registration names the repositories; a parent
    # given on a refresh is kept.
    monkeypatch.setenv(registry.REGISTRY_DIR_ENV, str(tmp_path / "registry-b"))
    monkeypatch.setenv("AA_CORPUS_CACHE", str(tmp_path / "cache-b"))
    seams = _store(tmp_path / "b", with_parent=False)
    out = io.StringIO()
    name = commands.launch_corpus("hyperspace", "Shop", None, seams, out)
    line = [text for text in out.getvalue().splitlines() if text.startswith("gate: ")]
    assert len(line) == 1 and "org.shop:shop-parent:1.0 (common, orders)" in line[0]
    assert parents.unresolved_line(parents.read_index(probe.corpus_root(name, None))) == line[0]

    given = write(tmp_path / "given.xml", pom("shop-parent", group="org.shop", version="1.0"))
    parser = __import__("argparse").ArgumentParser()
    commands.register(parser.add_subparsers(dest="command", required=True))
    out = io.StringIO()
    args = parser.parse_args(["refresh-corpus", name, "--parent-pom", str(given)])
    assert commands.dispatch(args, None, seams=seams, out=out, err=io.StringIO()) == 0
    assert "gate: 1 parent POM kept with the corpus" in out.getvalue()
    assert parents.read_index(probe.corpus_root(name, None))["unresolved"] == {}


def test_a_published_corpus_carries_its_parent_poms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    from autonomous_agent.corpus_registry import registry
    from extensions.agentcore import corpus_publish
    from tests.unit.corpus_estate import make_estate
    from tests.unit.test_corpus_publish import _orchestrator

    estate = make_estate(tmp_path, monkeypatch)
    for key, value in estate.env.items():
        monkeypatch.setenv(key, value)
    assert estate.run("add-corpus", "--hyperspace", "Front")[0] == 0
    kept = (
        estate.cache / "Front" / parents.PARENTS_DIRNAME / "org.shop__shop-parent__1.0" / "pom.xml"
    )
    write(kept, pom("shop-parent", group="org.shop", version="1.0"))
    document = registry.load("Front")
    _, state, invoke = _orchestrator(tmp_path / "mount")

    assert corpus_publish.publish(document, estate.env, out=io.StringIO(), invoke=invoke) == 0

    installed = Path(state.root) / "corpora" / "Front" / kept.relative_to(estate.cache / "Front")
    assert installed.read_text(encoding="utf-8") == kept.read_text(encoding="utf-8")
