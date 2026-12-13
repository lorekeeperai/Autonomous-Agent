"""The integration pass runs the changed modules and their dependents, not the whole reactor by
default.

A whole-reactor `mvn -o -fae test` repeats, over every module of the tree, what each story's child
has already built and tested in its
own module. `changed_modules` reads what the run changed off the workspace's git state and maps every
path to the nearest `pom.xml`; the node appends the list and the scoped command to the pass's input;
the brief names the scoped run and the rule for the full reactor; the report says what ran and why.
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Any

from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.ledger import RunLedger
from autonomous_agent.nodes.integration import (
    IntegrationNode,
    changed_modules,
    changed_modules_block,
)
from autonomous_agent.nodes.test_preflight import Baseline, baseline_block
from autonomous_agent.roles.factory import integration_brief
from autonomous_agent.toolchain import MAVEN, NODE

#: The scoped-run sentence of the Maven brief.
SCOPED_RUN_SENTENCE = (
    "Run `mvn -o -fae -pl <changed modules> -amd test` (the list is in your input; 2 vCPU, 1,024 open "
    "files); the full reactor (`mvn -o -fae test`) only when `-amd` reaches more than half of it or the "
    "root `pom.xml` / a shared module changed, and a second whole-tree run must be justified in "
    "`build_scope`;"
)
RETIRED_SENTENCE = "After the touched modules, run **one** whole-tree"
#: `test_roles.py::test_the_integration_brief_stays_short`'s cap (strict `<`).
BRIEF_CAP_WORDS = 640


def _git(tree: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=tree,
        check=True,
        capture_output=True,
        text=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@x",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@x",
            "HOME": str(tree),
            "PATH": "/usr/bin:/bin",
        },
    ).stdout


def _maven_tree(root: Path) -> Path:
    """A committed reactor: the root pom, `a` (with `a/sub`), `b`, and `docs/` without a pom."""
    for module in (".", "a", "a/sub", "b"):
        (root / module).mkdir(parents=True, exist_ok=True)
        (root / module / "pom.xml").write_text("<project/>", encoding="utf-8")
    (root / "a/sub/src").mkdir(parents=True)
    (root / "a/sub/src/X.java").write_text("class X {}", encoding="utf-8")
    (root / "docs").mkdir()
    (root / "docs/README.md").write_text("docs", encoding="utf-8")
    (root / "target").mkdir()
    (root / ".gitignore").write_text("target/\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "baseline")
    return root


class Role:
    """The pass stand-in: one awaited call, the arguments recorded."""

    def __init__(self) -> None:
        self.seen: list[dict[str, Any]] = []

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        self.seen.append({"task": task, "invocation_state": invocation_state})
        return IntegrationReport(
            build_ok=True, tests_passed=1, tests_failed=0, status_markdown="ok"
        )


def _ledger(workspace: Path) -> RunLedger:
    return {"run_id": "r1", "run_dir": str(workspace.parent), "workspace": str(workspace)}


def test_changed_modules_maps_paths_to_nearest_pom(tmp_path: Path) -> None:
    """A tracked edit under `a/sub/src` → `a/sub`; an untracked file under `b/src` → `b`; an edit under
    `docs/` (no pom of its own) → the root `.`; a new file in a pom-less `c/` → `.` too; ignored build
    output under `target/` is not a change. Sorted, unique. A clean tree, a directory that is not a
    git tree and a missing directory are `[]` - never a raise."""
    tree = _maven_tree(tmp_path / "ws")
    assert changed_modules(tree) == []
    (tree / "a/sub/src/X.java").write_text("class X { int y; }", encoding="utf-8")
    (tree / "b/src").mkdir()
    (tree / "b/src/Y.java").write_text("class Y {}", encoding="utf-8")
    (tree / "docs/README.md").write_text("more docs", encoding="utf-8")
    (tree / "c").mkdir()
    (tree / "c/Z.txt").write_text("z", encoding="utf-8")
    (tree / "target/out.class").write_text("", encoding="utf-8")
    assert changed_modules(tree) == [".", "a/sub", "b"]
    # Staged work counts too (against HEAD, not the index).
    _git(tree, "add", "b/src/Y.java")
    assert changed_modules(tree) == [".", "a/sub", "b"]

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "pom.xml").write_text("<project/>", encoding="utf-8")
    assert changed_modules(plain) == []
    assert changed_modules(tmp_path / "missing") == []


def test_changed_modules_block_lists_the_modules_and_the_scoped_command() -> None:
    block = changed_modules_block(["a/sub", "b"])
    text = block["text"]
    assert text.startswith("## Changed modules")
    assert "- `a/sub`" in text and "- `b`" in text
    assert "`mvn -o -fae -pl a/sub,b -amd test`" in text
    empty = changed_modules_block([])["text"]
    assert empty.startswith("## Changed modules")
    assert "no module changed" in empty.lower()
    assert "`mvn -o -fae test`" in empty and "-pl" not in empty


def test_integration_node_appends_the_changed_modules_block(tmp_path: Path) -> None:
    """A Maven run whose `ledger['workspace']` is a git tree: the task the role sees is the original
    text plus one `## Changed modules` block naming the modules and `mvn -o -fae -pl … -amd test`;
    after the baseline block when a preflight ran. Under Node, on a workspace that is not a git tree
    (the ordinary run's empty directory), or without a ledger, the task reaches the role unchanged.
    """
    tree = _maven_tree(tmp_path / "ws")
    (tree / "b/src").mkdir()
    (tree / "b/src/Y.java").write_text("class Y {}", encoding="utf-8")
    (tree / "a/sub/src/X.java").write_text("class X { int y; }", encoding="utf-8")

    role = Role()
    asyncio.run(IntegrationNode(role, _ledger(tree)).invoke_async("build it"))
    task = role.seen[0]["task"]
    assert isinstance(task, list) and len(task) == 2
    assert task[0] == {"text": "build it"}
    assert task[1]["text"].startswith("## Changed modules")
    assert "`mvn -o -fae -pl a/sub,b -amd test`" in task[1]["text"]

    # After the baseline block, when a preflight ran.
    class Preflight:
        finished_at = None

        async def result(self) -> Baseline:
            return Baseline(tests_total=3, elapsed_s=1.0)

    role = Role()
    node = IntegrationNode(role, _ledger(tree), Preflight())
    asyncio.run(node.invoke_async("build it"))
    task = role.seen[0]["task"]
    assert [b["text"].splitlines()[0] for b in task[1:]] == [
        baseline_block(
            Baseline(tests_total=3, elapsed_s=1.0),
            audience="integration",
        )[
            "text"
        ].splitlines()[0],
        "## Changed modules",
    ]

    # A git tree with nothing changed still gets the block, saying so.
    clean = _maven_tree(tmp_path / "clean")
    role = Role()
    asyncio.run(IntegrationNode(role, _ledger(clean)).invoke_async("build it"))
    assert "no module changed" in role.seen[0]["task"][1]["text"].lower()

    # Unchanged paths.
    role = Role()
    asyncio.run(IntegrationNode(role, _ledger(tree), toolchain=NODE).invoke_async("build it"))
    assert role.seen[0]["task"] == "build it"
    plain = tmp_path / "plain"
    plain.mkdir()
    role = Role()
    asyncio.run(IntegrationNode(role, _ledger(plain)).invoke_async("build it"))
    assert role.seen[0]["task"] == "build it"
    role = Role()
    asyncio.run(IntegrationNode(role, None).invoke_async("build it"))
    assert role.seen[0]["task"] == "build it"


def test_brief_names_the_scoped_run_and_the_full_reactor_rule() -> None:
    """The Maven brief carries the scoped-run sentence once, in the hygiene position (after the install
    rule, before the Surefire read and the durability sentence), the `**one** whole-tree`
    sentence nowhere, and stays under the cap; the Node brief carries none of it (no `-pl`,
    no `-amd`) and keeps its own count."""
    for bound in (2, 3, 10):
        brief = integration_brief(bound)
        assert brief.count(SCOPED_RUN_SENTENCE) == 1, bound
        assert RETIRED_SENTENCE not in brief, bound
        install = brief.index("Never `mvn install`")
        scoped = brief.index(SCOPED_RUN_SENTENCE)
        surefire = brief.index("read Surefire with one bounded command")
        durability = brief.index("Write anything a human")
        assert install < scoped < surefire < durability
        assert len(brief.split()) < BRIEF_CAP_WORDS, len(brief.split())
        node = integration_brief(bound, toolchain=NODE)
        assert "-amd" not in node and "-pl" not in node and "build_scope" not in node
        assert len(node.split()) < BRIEF_CAP_WORDS, len(node.split())
    assert MAVEN.whole_literal in integration_brief(), "the full reactor is still named"


def test_report_accepts_build_scope_and_whole_tree_runs_and_older_reports() -> None:
    report = IntegrationReport(
        build_ok=True,
        tests_passed=1,
        tests_failed=0,
        status_markdown="ok",
        build_scope="-pl a/sub,b -amd: the two modules the stories changed and their dependents",
        whole_tree_runs=0,
    )
    assert report.build_scope is not None and report.build_scope.startswith("-pl a/sub,b -amd")
    assert report.whole_tree_runs == 0
    older = IntegrationReport.model_validate(
        {"build_ok": True, "tests_passed": 1, "tests_failed": 0, "status_markdown": "ok"}
    )
    assert older.build_scope is None and older.whole_tree_runs is None
    properties = IntegrationReport.model_json_schema()["properties"]
    assert "Maven" in properties["build_scope"]["description"]
    assert "whole_tree_runs" in properties
