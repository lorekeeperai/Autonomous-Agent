"""The blast-radius pre-fetch's start-repository seed.

On a multirepo trial root the workspace is `<root>` holding `<start>/` and `scratch/<repo>/`, each a
git clone, the root itself not a repository; its directory name is the harness's (`wt-x-1`), which no
estate listing holds. `start_repository_name` names the one repository outside
`scratch/` instead; a mono workspace (itself a repository) and every ambiguous layout keep the
directory name.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.config import Settings
from autonomous_agent.grounding.prefetch import PREFETCH_KEY, start_repository_name
from autonomous_agent.ledger import RunLedger, new_run
from autonomous_agent.nodes.req_gate import build_req_gate
from tests.unit.test_scope import requirement, requirement_set


def _repo(path: Path) -> Path:
    (path / ".git").mkdir(parents=True)
    return path


def test_a_workspace_that_is_itself_a_repository_keeps_its_name(tmp_path: Path) -> None:
    mono = _repo(tmp_path / "alpha-service")
    _repo(mono / "vendored")
    assert start_repository_name(mono) == "alpha-service"


def test_a_members_root_names_its_one_repository_outside_scratch(tmp_path: Path) -> None:
    root = tmp_path / "wt-x-1"
    _repo(root / "alpha-service")
    _repo(root / "scratch" / "beta-ui")
    (root / ".hidden").mkdir()
    _repo(root / ".cache")
    (root / "notes").mkdir()
    assert start_repository_name(root) == "alpha-service"


def test_two_repositories_outside_scratch_keep_the_workspace_name(tmp_path: Path) -> None:
    root = tmp_path / "wt-x-1"
    _repo(root / "alpha-service")
    _repo(root / "beta-ui")
    assert start_repository_name(root) == "wt-x-1"


def test_an_empty_or_missing_workspace_keeps_its_name(tmp_path: Path) -> None:
    empty = tmp_path / "wt-x-1"
    empty.mkdir()
    assert start_repository_name(empty) == "wt-x-1"
    assert start_repository_name(tmp_path / "gone") == "gone"
    file = tmp_path / "plain.txt"
    file.write_text("x", encoding="utf-8")
    assert start_repository_name(file) == "plain.txt"


def _members_ledger(tmp_path: Path) -> RunLedger:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, "r1")
    root = Path(led["run_dir"]) / "wt-x-1"
    _repo(root / "alpha-service")
    _repo(root / "scratch" / "beta-ui")
    led["workspace"] = str(root)
    return led


async def test_req_gate_seeds_the_start_repository_of_a_members_root(tmp_path: Path) -> None:
    led = _members_ledger(tmp_path)
    rs = requirement_set(requirement("R1", existing_surfaces=[]))
    calls: list[tuple[str, str]] = []

    def caller(space_id: str, direction: str) -> str:
        calls.append((space_id, direction))
        return f"# Blast radius: {space_id} ({direction})\n"

    await build_req_gate(
        led,
        blast_caller=caller,
        repositories=lambda: ["alpha-service@main", "beta-ui@main"],
        prefetch_max=8,
    ).invoke_async(rs.model_dump_json(), led)
    record = led[PREFETCH_KEY]
    assert record["seeds"] == ["alpha-service@main"]
    assert "wt-x-1" not in (record.get("unresolved") or [])
    # Without a listing the unresolved name is the start repository's, not the harness's.
    bare = _members_ledger(tmp_path / "bare")
    await build_req_gate(bare, blast_caller=caller, prefetch_max=8).invoke_async(
        rs.model_dump_json(), bare
    )
    assert bare[PREFETCH_KEY]["unresolved"] == ["alpha-service"]
