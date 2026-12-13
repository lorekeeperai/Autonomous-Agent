"""`status.md`'s `## Containers`: rendered from `containers.jsonl`, `""` without it - so every
in-process report is byte-identical - and the halt reasons and exit codes are the same either way.
"""

from __future__ import annotations

import json
from pathlib import Path

from autonomous_agent import dispatcher as dispatcher_module
from autonomous_agent.config import Settings
from autonomous_agent.ledger import new_run
from autonomous_agent.nodes import terminal as _term
from autonomous_agent.nodes.terminal import (
    CONTAINERS_FILE,
    CONTAINERS_HEADING,
    PARTIAL_FAN_OUT,
    PIPELINE_ERROR,
    _containers_section,
)


def _rows() -> list[dict[str, object]]:
    def row(kind: str, status: str, **extra: object) -> dict[str, object]:
        return {
            "name": f"aa-r-{kind}-x-1",
            "kind": kind,
            "role": "developer",
            "label": "developer[S-1]",
            "story": "S-1",
            "job": None,
            "attempt": 1,
            "image": f"aa-{kind}:2026-09",
            "status": status,
            "exit_code": None,
            "elapsed_s": 0.0,
            "at": 0.0,
            **extra,
        }

    return [
        row("role", "launched"),
        row("role", "exited", exit_code=0, elapsed_s=61.0),
        row("child", "launched"),
        row("child", "exited", exit_code=1, elapsed_s=30.0),
        row("child", "launched"),
        row("child", "timeout", elapsed_s=3600.0),
        row("researcher", "launched"),
        row("researcher", "killed", elapsed_s=5.0),
    ]


def test_status_md_renders_containers_from_the_file_and_is_byte_identical_without_it(
    tmp_path: Path,
) -> None:
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "a"),
        }
    )
    ledger = new_run(settings, "r")
    assert _containers_section(ledger) == "", "no file: nothing, not even whitespace"
    path = Path(ledger["run_dir"]) / CONTAINERS_FILE
    path.write_text("\n".join(json.dumps(r) for r in _rows()) + "\n")
    section = _containers_section(ledger)
    assert section.startswith(
        f"{CONTAINERS_HEADING}\n\n**Agent containers:** 4 launched — 1 exited 0, 1 exited non-zero, 1 killed, 1 timed out."
    )
    assert "Reported, never verified" in section
    assert "| child | 2 | 0 | 1 | 0 | 1 | 1:00:30 | `aa-child:2026-09` |" in section
    assert "| role | 1 | 1 | 0 | 0 | 0 | 0:01:01 | `aa-role:2026-09` |" in section
    assert "| researcher | 1 | 0 | 0 | 1 | 0 | 0:00:05 |" in section
    path.write_text("not json\n")
    assert _containers_section(ledger) == "", "an unreadable file is nothing, never a lost report"
    assert CONTAINERS_FILE == dispatcher_module.CONTAINERS_FILE, "the two spellings agree"


def test_halt_reasons_and_exit_codes_are_unchanged() -> None:
    every_reason = set(_term.KEPT_THROUGH_COMPLETION) | set(_term.SUPERSEDED_BY_COMPLETION)
    assert len(every_reason) == 10, sorted(every_reason)
    assert PIPELINE_ERROR in every_reason and PARTIAL_FAN_OUT in every_reason
    from autonomous_agent import cli

    source = Path(cli.__file__).read_text()
    assert "return 130" in source and "return 2" in source and "return 1" in source
    assert "ImagesMissing" in source, "a missing image travels the existing ValueError row, exit 2"
