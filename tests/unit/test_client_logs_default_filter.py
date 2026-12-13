"""`client logs` filters by the invocation id by default.

The orchestrator runtime's `-live` log group carries every invocation's events. `logs` sets
`filterPattern = "<invocation id>"`
unless `--all-events` is given; `--grep-invocation` is accepted as well (a no-op alias of the default).
The one `FilterLogEvents` pass feeds both `--out` and `--otel`, so the OTel
records are filtered the same way. The `logs` client is a fake that honours the pattern; no AWS call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from extensions.agentcore import client

ARN = "arn:aws:bedrock-agentcore:eu-west-1:123456789012:runtime/aa_orchestrator-abc123"
ID = "aa-20261108T120000-" + "1" * 32
OTHER = "aa-20261108T110000-" + "2" * 32
STARTED = 1_794_139_200.0
FINISHED = STARTED + 600.0
OTEL = "otel-rt-logs"


class PatternLogs:
    """A `logs` client whose `filter_log_events` applies the quoted-term pattern as a substring."""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = events
        self.calls: list[dict[str, Any]] = []

    def filter_log_events(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        pattern = kwargs.get("filterPattern")
        term = pattern.strip('"') if pattern else None
        return {"events": [e for e in self.events if term is None or term in e["message"]]}

    def describe_log_streams(self, **kwargs: Any) -> dict[str, Any]:
        return {"logStreams": [{"logStreamName": OTEL}]}


def _events() -> list[dict[str, Any]]:
    base = int(STARTED * 1000)
    rows = [
        (1, f"invocation {ID} started", "[runtime-logs]a"),
        (2, f"invocation {OTHER} started", "[runtime-logs]a"),
        (3, f"{ID}: story s1 landed", "[runtime-logs]a"),
        (4, '{"attributes": {"aa.session_id": "' + ID + '"}}', OTEL),
        (5, '{"attributes": {"aa.session_id": "' + OTHER + '"}}', OTEL),
    ]
    return [
        {"timestamp": base + n * 1000, "message": m, "logStreamName": s, "eventId": str(n)}
        for n, m, s in rows
    ]


class StateInvoker:
    def __call__(self, payload: Any, *, session_id: str) -> dict[str, Any]:
        return {"invocation_id": session_id, "started_at": STARTED, "finished_at": FINISHED}


def _run(extra: list[str], tmp_path: Path) -> tuple[int, PatternLogs, list[str], list[str]]:
    logs = PatternLogs(_events())
    out_file, otel_file = tmp_path / "o.log", tmp_path / "o.jsonl"
    code = client.main(
        ["logs", "--invocation-id", ID, "--out", str(out_file), "--otel", str(otel_file)]
        + extra
        + ["--runtime-arn", ARN],
        invoker=StateInvoker(),
        logs_client=logs,
        out=lambda _line: None,
        env={},
        now=lambda: FINISHED,
    )
    lines = out_file.read_text(encoding="utf-8").splitlines()
    records = otel_file.read_text(encoding="utf-8").splitlines()
    return code, logs, lines, records


def test_logs_filter_by_invocation_by_default(tmp_path: Path) -> None:
    code, logs, lines, records = _run([], tmp_path)
    assert code == client.EXIT_OK
    # The id pattern first, then the invocation's stream without a pattern -
    # its lines that carry no id are kept, another invocation's are still dropped.
    assert [c.get("filterPattern") for c in logs.calls] == [f'"{ID}"', None]
    assert logs.calls[1]["logStreamNames"] == ["[runtime-logs]a"]
    assert len(lines) == 2 and all(ID in line for line in lines)
    assert not any(OTHER in line for line in lines), "another invocation's events are dropped"
    assert len(records) == 1 and ID in records[0], "--otel is filtered the same way"

    # --grep-invocation is the default spelled out: same request, same lines.
    code2, logs2, lines2, records2 = _run(["--grep-invocation"], tmp_path)
    assert code2 == client.EXIT_OK
    assert logs2.calls == logs.calls and lines2 == lines and records2 == records


def test_all_events_keeps_every_line(tmp_path: Path) -> None:
    code, logs, lines, records = _run(["--all-events"], tmp_path)
    assert code == client.EXIT_OK
    assert "filterPattern" not in logs.calls[0]
    assert len(lines) == 3 and any(OTHER in line for line in lines)
    assert len(records) == 2


def test_exit_criteria_client_logs_default_filter(capsys: pytest.CaptureFixture[str]) -> None:
    parser = client.build_parser()
    args = parser.parse_args(["logs", "--invocation-id", ID, "--out", "x"])
    assert args.all_events is False
    assert parser.parse_args(
        ["logs", "--invocation-id", ID, "--out", "x", "--all-events"]
    ).all_events
    # --all-events and --grep-invocation contradict each other.
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["logs", "--invocation-id", ID, "--out", "x", "--all-events", "--grep-invocation"]
        )
    capsys.readouterr()
    with pytest.raises(SystemExit):
        parser.parse_args(["logs", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--all-events" in help_text
    assert "default: only the invocation's own events" in help_text
    assert "--grep-invocation" in help_text and "the default" in help_text
