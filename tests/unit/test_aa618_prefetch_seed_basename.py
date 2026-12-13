"""The pre-fetch never reports the workspace's own directory name, and names the seeds the cap cut.

On a workspace that is itself one repository the directory's name is the harness's worktree, which
the estate does not hold. The directory's name is a seed only when the estate holds a space of that
name and is never recorded `unresolved`: nobody stated it. The seeds past
`AA_BLAST_RADIUS_PREFETCH_MAX` are named in the finding and in the hand-off block the Architect reads.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.config import Settings
from autonomous_agent.grounding.prefetch import PREFETCH_KEY, PREFETCH_TRUNCATED, prefetch_lines
from autonomous_agent.ledger import RunLedger, new_run, read_trace
from autonomous_agent.nodes.req_gate import build_req_gate
from tests.unit.test_scope import requirement, requirement_set

SPACES = [f"svc-{n:02d}@main" for n in range(12)]


def _mono_ledger(tmp_path: Path, name: str) -> RunLedger:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, "r1")
    root = Path(led["run_dir"]) / name
    (root / ".git").mkdir(parents=True)
    led["workspace"] = str(root)
    return led


def _caller(space_id: str, direction: str) -> str:
    return f"# Blast radius: {space_id} ({direction})\n"


async def test_a_workspace_named_like_a_harness_worktree_is_not_unresolved(tmp_path: Path) -> None:
    rs = requirement_set(requirement("R1", existing_surfaces=["svc-01@main::a#1", "nope@main::b"]))
    led = _mono_ledger(tmp_path, "wt-x-1")
    await build_req_gate(
        led, blast_caller=_caller, repositories=lambda: SPACES, prefetch_max=8
    ).invoke_async(rs.model_dump_json(), led)
    record = led[PREFETCH_KEY]
    assert record["seeds"] == ["svc-01@main"]
    assert record["unresolved"] == ["nope"], "a surface the estate lacks is still named"
    # Without a listing there is nothing to resolve the directory's name against: not recorded.
    bare = _mono_ledger(tmp_path / "bare", "wt-x-1")
    await build_req_gate(bare, blast_caller=_caller, prefetch_max=8).invoke_async(
        rs.model_dump_json(), bare
    )
    assert bare[PREFETCH_KEY]["unresolved"] == []
    # A directory the estate does hold a space for is still the first seed.
    named = _mono_ledger(tmp_path / "named", "svc-07")
    await build_req_gate(
        named, blast_caller=_caller, repositories=lambda: SPACES, prefetch_max=8
    ).invoke_async(rs.model_dump_json(), named)
    assert named[PREFETCH_KEY]["seeds"] == ["svc-07@main", "svc-01@main"]


async def test_twelve_candidates_under_a_cap_of_eight_name_the_other_four(tmp_path: Path) -> None:
    rs = requirement_set(requirement("R1", existing_surfaces=[f"{s}::a#1" for s in SPACES]))
    led = _mono_ledger(tmp_path, "wt-x-1")
    await build_req_gate(
        led, blast_caller=_caller, repositories=lambda: SPACES, prefetch_max=8
    ).invoke_async(rs.model_dump_json(), led)
    record = led[PREFETCH_KEY]
    cut = SPACES[8:]
    assert record["seeds"] == SPACES[:8] and record["truncated_seeds"] == cut
    done = next(
        e
        for e in read_trace(led)
        if e["node"] == "blast_radius_prefetch" and e.get("phase") == "done"
    )
    [finding] = [f for f in done["findings"] if f["kind"] == PREFETCH_TRUNCATED]
    assert all(space in finding["text"] for space in cut)
    # The Architect's hand-off block names them too.
    block = "\n".join(prefetch_lines(record))
    assert all(space in block for space in cut) and "not fetched" in block
    assert not any(
        "not fetched" in line for line in prefetch_lines({**record, "truncated_seeds": []})
    )
