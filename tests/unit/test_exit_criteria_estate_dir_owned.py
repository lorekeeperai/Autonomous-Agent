"""The harness owns its estate directory, end to end.

A cache whose `<name>-multirepo/bare/` holds another tool's repository does not affect the harness's
build: the estate is `<name>-abx-multirepo`, serves exactly the services, and the other tool's files
are untouched; a stray inside the owned directory is refused by name.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.harness import multirepo
from tests.unit.test_estate_dir_owned import _mono


def test_exit_criteria_estate_dir_owned(tmp_path: Path) -> None:
    root, sha = _mono(tmp_path / "cache")
    other = tmp_path / "cache" / "tiny-multirepo"
    (other / "bare" / "infra.git").mkdir(parents=True)
    (other / "members.json").write_text("{}\n", encoding="utf-8")
    before = sorted(str(p.relative_to(other)) for p in other.rglob("*"))

    dest = multirepo.estate_dir(root, "tiny")
    bare, services = multirepo.build_layout(root, sha, dest, prefix="svc-", branch="master")

    assert dest.name == "tiny-abx-multirepo"
    assert multirepo.stray_refusal(bare, services) is None
    assert sorted(p.name for p in bare.glob("*.git")) == [f"{s}.git" for s in services]
    assert sorted(str(p.relative_to(other)) for p in other.rglob("*")) == before

    (bare / "infra.git").mkdir()
    refusal = multirepo.stray_refusal(bare, services)
    assert refusal is not None and "infra" in refusal
