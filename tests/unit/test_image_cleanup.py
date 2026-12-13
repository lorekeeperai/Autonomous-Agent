"""Image cleanup is a rebuild step.

Every `deploy update` leaves the previous `aa-agentcore-<role>:2026-*` tags and their dangling layers
behind, plus the ECR-named
copies `deploy` tags before pushing. `extensions/agentcore/image_cleanup.py` is the listing logic
`images/cleanup.sh` runs: `plan(lines, keep)` over
`docker images --format '{{.Repository}}:{{.Tag}}'` lines lists the superseded AgentCore tags to delete,
the kept ones, and skips everything else - the parents `aa-*:2026-09`, `node:24-bookworm`, `<none>:<none>`,
`:latest` never match. The CLI prints the plan and, unless `--dry-run`, runs `docker rmi <tag>` through an
injectable `run`.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from extensions.agentcore import image_cleanup
from extensions.agentcore.image_cleanup import AGENTCORE_TAG, CleanupPlan, main, plan

ROOT = Path(__file__).resolve().parents[2]
CLEANUP_SH = ROOT / "extensions" / "agentcore" / "images" / "cleanup.sh"

#: What `docker images --format '{{.Repository}}:{{.Tag}}'` prints, abridged.
IMAGES_LINES: tuple[str, ...] = (
    "aa-agentcore-architect:2026-11-1ba1b25",
    "aa-agentcore-architect:2026-11-868b1d8",
    "aa-agentcore-architect:latest",
    "aa-agentcore-arm:2026-10-eac7167",
    "aa-agentcore-arm:2026-11-868b1d8",
    "aa-agentcore-business:2026-11-c378a50",
    "aa-agentcore-developer:2026-11-868b1d8",
    "aa-agentcore-orchestrator:2026-11-1ba1b25",
    "aa-agentcore-orchestrator:2026-11-868b1d8",
    "141145164275.dkr.ecr.us-east-1.amazonaws.com/aa/aa-agentcore-developer:2026-11-1ba1b25",
    "141145164275.dkr.ecr.us-east-1.amazonaws.com/aa/aa-agentcore-developer:2026-11-868b1d8",
    "aa-architect:2026-09",
    "aa-arm:2026-09",
    "aa-base:2026-09",
    "aa-business:2026-09",
    "aa-developer:2026-09",
    "node:24-bookworm",
    "maven:3.8-openjdk-8",
    "<none>:<none>",
    "",
)
PINNED: tuple[str, ...] = (
    "aa-architect:2026-09",
    "aa-arm:2026-09",
    "aa-base:2026-09",
    "aa-business:2026-09",
    "aa-developer:2026-09",
    "node:24-bookworm",
)


def test_plan_lists_only_superseded_agentcore_tags() -> None:
    result = plan(IMAGES_LINES, keep=["2026-11-868b1d8"])

    assert isinstance(result, CleanupPlan)
    assert result.delete == [
        "aa-agentcore-architect:2026-11-1ba1b25",
        "aa-agentcore-arm:2026-10-eac7167",
        "aa-agentcore-business:2026-11-c378a50",
        "aa-agentcore-orchestrator:2026-11-1ba1b25",
        "141145164275.dkr.ecr.us-east-1.amazonaws.com/aa/aa-agentcore-developer:2026-11-1ba1b25",
    ]
    assert result.kept == [
        "aa-agentcore-architect:2026-11-868b1d8",
        "aa-agentcore-arm:2026-11-868b1d8",
        "aa-agentcore-developer:2026-11-868b1d8",
        "aa-agentcore-orchestrator:2026-11-868b1d8",
        "141145164275.dkr.ecr.us-east-1.amazonaws.com/aa/aa-agentcore-developer:2026-11-868b1d8",
    ]
    # Every non-empty line lands in exactly one bucket; the empty line is dropped.
    assert sorted(result.delete + result.kept + result.skipped) == sorted(
        ln for ln in IMAGES_LINES if ln
    )
    # A keep given as a full tag works too, and two keeps keep both stamps.
    two = plan(IMAGES_LINES, keep=["2026-11-868b1d8", "aa-agentcore-business:2026-11-c378a50"])
    assert "aa-agentcore-business:2026-11-c378a50" in two.kept
    assert "aa-agentcore-business:2026-11-c378a50" not in two.delete
    assert AGENTCORE_TAG.match("aa-agentcore-developer:2026-11-868b1d8")


@pytest.mark.parametrize("pinned", PINNED)
def test_plan_never_lists_kept_pinned_or_node_tags(pinned: str) -> None:
    # Even with an empty keep, the pinned parents and the pulled Node image are skipped, never deleted.
    result = plan(IMAGES_LINES, keep=[])
    assert pinned in result.skipped
    assert pinned not in result.delete
    assert not AGENTCORE_TAG.match(pinned)
    # `:latest` and `<none>:<none>` are skipped as well; a kept stamp is never in `delete`.
    assert "aa-agentcore-architect:latest" in result.skipped
    assert "<none>:<none>" in result.skipped
    kept = plan(IMAGES_LINES, keep=["2026-11-868b1d8"])
    assert not [t for t in kept.delete if t.endswith(":2026-11-868b1d8")]
    # The tag pattern refuses a stamp of another year and a non-AgentCore repository.
    assert not AGENTCORE_TAG.match("aa-agentcore-developer:2025-12-abcdef0")
    assert not AGENTCORE_TAG.match("aa-developer:2026-11-868b1d8")
    assert not AGENTCORE_TAG.match("aa-agentcore-executer:2026-11-868b1d8")


def test_cli_dry_run_prints_the_plan_and_deletes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    images_file = tmp_path / "images.txt"
    images_file.write_text("\n".join(IMAGES_LINES) + "\n", encoding="utf-8")
    calls: list[list[str]] = []

    def recorder(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        return processes.completed(argv, 0, stdout="", stderr="")

    # --dry-run: the plan is printed, one line per tag with its verdict, and nothing runs.
    rc = main(
        ["--keep", "2026-11-868b1d8", "--dry-run", "--images-file", str(images_file)],
        run=recorder,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert calls == []
    assert "delete aa-agentcore-architect:2026-11-1ba1b25" in out
    assert "keep   aa-agentcore-architect:2026-11-868b1d8" in out
    assert "skip   aa-developer:2026-09" in out
    assert "skip   node:24-bookworm" in out
    assert "dry run" in out

    # Without --dry-run: one `docker rmi <tag>` per tag to delete, in plan order, nothing else.
    rc = main(["--keep", "2026-11-868b1d8", "--images-file", str(images_file)], run=recorder)
    assert rc == 0
    expected = plan(IMAGES_LINES, keep=["2026-11-868b1d8"]).delete
    assert calls == [["docker", "rmi", tag] for tag in expected]
    assert not [c for c in calls if "2026-11-868b1d8" in c[-1]]
    assert not [c for c in calls if c[-1] in PINNED]

    # --keep is required: no keep means no plan, exit 2 (argparse).
    with pytest.raises(SystemExit) as exc:
        main(["--dry-run", "--images-file", str(images_file)], run=recorder)
    assert exc.value.code == 2

    # Without --images-file the lines come from `docker images` through the same `run`.
    calls.clear()

    def docker_images(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        return processes.completed(argv, 0, stdout="\n".join(IMAGES_LINES) + "\n", stderr="")

    rc = main(["--keep", "2026-11-868b1d8", "--dry-run"], run=docker_images)
    assert rc == 0
    assert calls == [["docker", "images", "--format", image_cleanup.IMAGES_FORMAT]]

    # The shell wrapper exists, is executable, parses, and carries the refusals and the two df lines.
    assert CLEANUP_SH.is_file() and CLEANUP_SH.stat().st_mode & 0o111
    subprocess.run(["bash", "-n", str(CLEANUP_SH)], check=True)
    text = CLEANUP_SH.read_text(encoding="utf-8")
    for entry in (
        "[a]utonomous_agent\\.harness\\.arm_run ",
        "[l]ocal_arm_run\\.py ",
        "[a]bx_benchmark ",
    ):
        assert entry in text, entry
    assert "[e]xtensions.agentcore.deploy" in text
    assert "--live-check" in text
    assert text.count("docker system df") >= 2
    assert "docker image prune -f" in text
    # `docker system prune` is never run (it may only appear in a comment).
    commands = [ln.strip() for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    assert not [ln for ln in commands if "docker system prune" in ln]
    assert "extensions.agentcore.image_cleanup" in text
