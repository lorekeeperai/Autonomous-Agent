"""What a trial's row says when the trial did not end `ok`.

Two kinds of row would otherwise read as something they are not:

* a pipeline trial that errors before it has a design. Gating its unchanged tree would
  take a gate slot and make the row read `recall 0.0`
  beside a clean gate summary - a measured zero and a clean verdict for work that never started.
  Such a trial - any status but `ok`, an empty diff - is not gated (`GATE_SKIPPED_NO_CHANGE`, like
  `run_stop.GATE_SKIPPED_API_ERROR`, no gate slot taken) and its recall is not
  measured: `Score.recall_reason` says why and `Score.recall` reads `None`, which every reader of
  the journal treats as "no figure" (a task without a reference reads the same).
* an agent arm that ends on a model-service error after doing work (at its 189th turn, say). Its
  row is `error` although its tree is gated and scored. The status stays - the arm did not
  finish - the reason is the API's own message with the status and the turn
  (`service_error_reason`), and the row gains `partial`: `{service_status, turn, work_gated,
  work_scored}`. The report's status cell reads `error (service 503 at turn 189; work gated)`.

No status and no exit code changes here: an errored trial still fails its run.

Standard library only; imports nothing of the harness.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

#: The gate summary of a trial that did not end `ok` and changed nothing: no gate ran, and why.
GATE_SKIPPED_NO_CHANGE = "gate: skipped - no change"
#: The report's gate cell for such a row, and for the `run_stop.GATE_SKIPPED_API_ERROR` one.
GATE_CELL_SKIPPED_NO_CHANGE = "gate skipped (no change)"
#: `Score.recall_reason` of such a trial - `recall_reason_no_change(status)`.
RECALL_REASON_NO_CHANGE = "not measured - the trial ended `{status}` before any change"
#: The report's recall cell for it.
RECALL_CELL_NO_CHANGE = "not measured (no change)"
#: `Score.recall_reason` of a row of an ad hoc task (a typed prompt has no
#: expected set, so recall, overreach and exit criteria are not scored), and its report cell.
RECALL_REASON_ADHOC = "ad hoc prompt - no expected set"
RECALL_CELL_ADHOC = "not scored (ad hoc prompt)"
#: The reason prefix of an agent arm that ended on a model-service error after doing work. Distinct
#: from `run_stop.ARM_API_ERROR_PREFIX`, so `ended_before_first_turn` never reads one as the other.
SERVICE_ERROR_PREFIX = "API error after work"
#: The stream's own words (`run_stop.TERMINAL_API_ERROR`, `run_stop.SYNTHETIC_MODEL`).
_TERMINAL_API_ERROR = "api_error"
_SYNTHETIC_MODEL = "<synthetic>"
#: How much of the API's message a reason carries (`run_stop.MESSAGE_CHARS`).
MESSAGE_CHARS = 500


def ended_without_change(status: str, diff: str) -> bool:
    """Whether a trial did not end `ok` and its diff is empty: nothing to judge against a baseline.
    An `ok` trial with an empty diff did its work and chose to change nothing - it is gated and
    scored."""
    return status != "ok" and not (diff or "").strip()


def recall_reason_no_change(status: str) -> str:
    return RECALL_REASON_NO_CHANGE.format(status=status)


def recall_cell(score: Any, measured: str) -> str:
    """The report's recall cell: `measured` (the caller's own rendering) unless the score carries a
    reason its recall was not measured."""
    reason = getattr(score, "recall_reason", "")
    if reason == RECALL_REASON_ADHOC:
        return RECALL_CELL_ADHOC
    return RECALL_CELL_NO_CHANGE if reason else measured


def service_error_after_work(lines: Iterable[str]) -> dict[str, Any] | None:
    """`{service_status, turn, message}` when an agent arm's stream ended with an API error after
    at least one model turn, else `None`. `service_status` is the stream's `api_error_status`
    (`None` when it carries none), `turn` its `num_turns` (else the model turns counted here). The
    error before any model turn is `run_stop.arm_api_error`'s, not this one's."""
    result: dict[str, Any] | None = None
    model_turns = 0
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        if record.get("type") == "assistant":
            message = record.get("message")
            model = message.get("model") if isinstance(message, dict) else None
            if model != _SYNTHETIC_MODEL:
                model_turns += 1
        elif record.get("type") == "result":
            result = record
    if result is None or not model_turns:
        return None
    if result.get("is_error") is not True or result.get("terminal_reason") != _TERMINAL_API_ERROR:
        return None
    status = result.get("api_error_status")
    turns = result.get("num_turns")
    text = result.get("result")
    message = " ".join(text.split()) if isinstance(text, str) else ""
    return {
        "service_status": (
            status if isinstance(status, int) and not isinstance(status, bool) else None
        ),
        "turn": turns if isinstance(turns, int) and not isinstance(turns, bool) else model_turns,
        "message": message[:MESSAGE_CHARS] or "API error (the stream carries no message)",
    }


def _where(found: Mapping[str, Any]) -> str:
    status = found.get("service_status")
    service = f"service {status}" if status is not None else "service error"
    return f"{service} at turn {found.get('turn')}"


def service_error_reason(found: Mapping[str, Any]) -> str:
    """The journal reason of such an arm: the prefix, the status and the turn, the API's message."""
    return f"{SERVICE_ERROR_PREFIX} ({_where(found)}): {found.get('message')}"


def with_service_error(status: str, reason: str, lines: Iterable[str]) -> tuple[str, str]:
    """`(status, reason)` of an agent arm with the service error named: an `error` row whose stream
    ended on an API error after work gains the reason (the container's own words, when it had any,
    after it). Every other row is returned as given - the status never moves."""
    if status != "error" or (reason or "").startswith(SERVICE_ERROR_PREFIX):
        return status, reason
    found = service_error_after_work(lines)
    if found is None:
        return status, reason
    named = service_error_reason(found)
    return status, f"{named}; {reason.strip()}" if (reason or "").strip() else named


def partial_record(found: Mapping[str, Any], *, gate_ran: bool) -> dict[str, Any]:
    """The row's `partial`: the arm ended on a service error and what it left was still judged."""
    return {
        "service_status": found.get("service_status"),
        "turn": found.get("turn"),
        "work_gated": bool(gate_ran),
        "work_scored": True,
    }


def status_cell(trial: Any) -> str:
    """The report's status cell: the status, and for a row with `partial` what ended the arm and
    whether its work was gated - `error (service 503 at turn 189; work gated)`."""
    status = str(getattr(trial, "status", ""))
    partial = getattr(trial, "partial", None)
    if isinstance(partial, Mapping) and partial:
        gated = "work gated" if partial.get("work_gated") else "work not gated"
        status = f"{status} ({_where(partial)}; {gated})"
    # Arm X's test preflight failed - the status stands, the note says it.
    preflight = getattr(trial, "preflight", None)
    if isinstance(preflight, Mapping) and preflight.get("status") == "failed":
        status = f"{status}; preflight failed ({preflight.get('class') or 'class not recorded'})"
    return status
