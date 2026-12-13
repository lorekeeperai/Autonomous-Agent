"""AgentCore's multirepo publish ignores build output. `local_tree.multi_patch` is
`multirepo.collect` re-spelled byte for byte; `collect`
keeps untracked build output (`target/`, `node_modules/`, `.aa/`) out of a clone's diff, and the twin
must say the same.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.harness import multirepo
from extensions.agentcore import local_tree
from tests.unit.test_local_tree_members import _estate, _git, _members


def test_the_ignore_list_is_multirepos() -> None:
    assert local_tree.BUILD_OUTPUT_IGNORES == multirepo.BUILD_OUTPUT_IGNORES


def test_multi_patch_skips_build_output_and_still_equals_collect(tmp_path: Path) -> None:
    bare, pins = _estate(tmp_path)
    members = _members(bare, pins)
    root = tmp_path / "root"
    report = local_tree.materialise(
        local_tree.TreeOrigin(str(bare / "alpha.git"), pins["alpha"], (), members), root
    )
    _git("clone", "-q", str(bare / "beta.git"), str(root / "scratch" / "beta"), cwd=tmp_path)
    alpha, beta = root / "alpha", root / "scratch" / "beta"
    (alpha / "src" / "a.py").write_text("print('changed')\n", encoding="utf-8")
    for repo in (alpha, beta):
        (repo / "target" / "classes").mkdir(parents=True)
        (repo / "target" / "classes" / "A.class").write_bytes(b"\xca\xfe")
        (repo / ".aa").mkdir()
        (repo / ".aa" / "notes.md").write_text("notes\n", encoding="utf-8")
        (repo / "node_modules" / "p").mkdir(parents=True)
        (repo / "node_modules" / "p" / "i.js").write_text("x\n", encoding="utf-8")

    ours = local_tree.multi_patch(root, members, report.bases)
    theirs = multirepo.collect(alpha, root / "scratch", ["alpha", "beta"])[0]

    assert ours == theirs
    assert "a/alpha/src/a.py" in ours
    for noise in ("A.class", ".aa/notes.md", "node_modules"):
        assert noise not in ours, noise
