"""Arm progress while an `abx` flow runs.

`start_abx` writes the arms `accepted` and the worker writes them `completed`/`failed` at the end;
two pieces move `client status` and `client report` in between.

- `ArmProgress(state)` is the callable the orchestrator hands the harness as `args.arm_observer`.
  The benchmark's per-arm job (`abx_benchmark._run_task`) calls `observer(arm, "running", trial=n)`
  before each trial and `observer(arm, <status>, trial=n, gate=<gate summary>)` after it; every call
  is one `InvocationState.record_arm` write, so `state.json`'s `arms.<arm>` reads `running`, then the
  trial's status (`ok`, `error`, `timeout`, ...) as the trials start and finish. The orchestrator's
  terminal write lands last and keeps the arm's own outcome (`terminal_arm_cells`: the last
  journalled trial row's status and `error`; the flow's state only for an arm with no row). The harness reads the attribute
  with `getattr` and guards every call (the docker CLI has no observer, and a failing observer must
  not cost a paid trial), so this class does not swallow its own errors: a write that fails is the
  caller's warning line.
- `partial_report_text(document, runs_root)` renders the short markdown table `report_of` answers
  with `"partial": true` while the flow is `running`: one row per arm from `state.json`'s `arms`
  (arm, state, trial), joined with the run's `trials.jsonl` rows so far under `runs_root/<run_id>/`
  (status, gate summary). The journal is read as text, one JSON object per line, a torn final line
  skipped the way `abx_harness.load_journal` skips it; nothing here imports the harness.

Standard library plus `invocation_state`; nothing here touches AWS.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from extensions.agentcore.invocation_state import InvocationState

#: The run's journal - `abx_harness.JOURNAL_NAME`, spelled here so this module imports no harness.
TRIALS_FILE = "trials.jsonl"
#: The sentence under the table when the run has journalled no trial yet (file absent or empty).
NO_TRIAL_SENTENCE = "no trial journalled yet"
#: The empty cell: a value the row does not have yet, never a claim.
BLANK = "-"
#: The table's columns, in order: the first three from `state.json`, the last two from the journal.
COLUMNS: tuple[str, ...] = ("arm", "state", "trial", "status", "gate")


class ArmProgress:
    """The harness's `args.arm_observer`: `observer(arm, state, trial=n, gate=summary, **cells)` sets
    those cells of `arms[arm]` in `state.json`, keeping the others (`record_arm`'s contract)."""

    def __init__(self, state: InvocationState) -> None:
        self.state = state

    def __call__(
        self,
        arm: str,
        state: str,
        *,
        trial: int | None = None,
        gate: str | None = None,
        **cells: Any,
    ) -> None:
        record: dict[str, Any] = {"state": str(state)}
        if trial is not None:
            record["trial"] = int(trial)
        if gate is not None:
            record["gate"] = str(gate)
        record.update(cells)
        self.state.record_arm(str(arm), **record)


def journalled_trials(run_dir: Path) -> list[dict[str, Any]]:
    """The rows of `run_dir/trials.jsonl` that parse, in file order; `[]` without the file. A torn
    final line (a kill mid-write) is skipped, not fatal: the report is partial by definition."""
    try:
        text = (run_dir / TRIALS_FILE).read_text(encoding="utf-8")
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def terminal_arm_cells(rows: list[dict[str, Any]], arm: str, final: str) -> dict[str, Any]:
    """An arm's cells when the flow ends: `state` is the status of the arm's
    last journalled trial row and `error` that row's `reason` (`None` when it has none) - the arm's
    own outcome, never the harness's exit code, which one arm's failure sets for all. An arm the
    journal holds no row of reads the flow's `final` state alone."""
    found = None
    for row in rows:
        if row.get("arm") == arm:
            found = row
    if found is None or not found.get("status"):
        return {"state": final}
    return {"state": str(found["status"]), "error": str(found.get("reason") or "") or None}


def _row_for(rows: list[dict[str, Any]], arm: str, trial: Any) -> dict[str, Any] | None:
    """The last journalled row of `arm`'s trial `trial`; `None` without one or without a trial number
    (an arm not started has no row of its own, and another trial's row does not stand in for it)."""
    if trial is None:
        return None
    found = None
    for row in rows:
        if row.get("arm") == arm and row.get("trial") == trial:
            found = row
    return found


def _cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|") if text else BLANK


def partial_report_text(document: Mapping[str, Any], runs_root: str | Path) -> str:
    """The partial report for a `running` flow: a heading, the flow's line, one table row per arm of
    `document["arms"]` joined to the journalled trials under `runs_root/<run_id>/`, and the sentence
    saying how many trials the journal holds - or `NO_TRIAL_SENTENCE`."""
    run_id = document.get("run_id")
    arms = document.get("arms") or {}
    request = document.get("request")
    tasks = request.get("tasks") if isinstance(request, Mapping) else None
    journal = Path(runs_root) / str(run_id) / TRIALS_FILE if run_id else None
    rows = journalled_trials(journal.parent) if journal is not None else []
    lines = [
        "# A/B/X benchmark - partial report (the flow is still running)",
        "",
        f"Invocation `{document.get('invocation_id')}` is `{document.get('state')}` "
        f"(stage `{document.get('stage')}`) · run `{run_id}` · tasks "
        + (", ".join(f"`{t}`" for t in tasks) if isinstance(tasks, list) and tasks else BLANK),
        "",
    ]
    if not arms:
        lines.append("no arm recorded in state.json yet.")
    else:
        lines.append("| " + " | ".join(COLUMNS) + " |")
        lines.append("|" + "---|" * len(COLUMNS))
        for arm, cells in arms.items():
            cells = cells if isinstance(cells, Mapping) else {}
            trial = cells.get("trial")
            row = _row_for(rows, arm, trial)
            score = row.get("score") if row is not None else None
            gate = score.get("gate_summary") if isinstance(score, Mapping) else None
            status = row.get("status") if row is not None else None
            values = (arm, cells.get("state"), trial, status, gate)
            lines.append("| " + " | ".join(_cell(v) for v in values) + " |")
    lines.append("")
    if rows and journal is not None:
        n = len(rows)
        lines.append(f"{n} trial{'s' if n != 1 else ''} journalled in `{journal}`.")
    elif journal is not None:
        lines.append(f"{NO_TRIAL_SENTENCE} (`{journal}` absent or empty).")
    else:
        lines.append(f"{NO_TRIAL_SENTENCE} (no run id yet).")
    lines.append("")
    lines.append(
        "Ask `report` again once the flow is `completed` or `failed` for the full document."
    )
    return "\n".join(lines) + "\n"
