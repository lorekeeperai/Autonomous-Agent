"""`client logs` archives the orchestrator runtime's CloudWatch log for one invocation.

`python -m extensions.agentcore.client logs --invocation-id <id> --out <file> [--since] [--until]
[--grep-invocation] [--otel <file>]` resolves the orchestrator's log group from the deployment state
(`log_group_for(<runtime id>)` + `-<endpoint>`, the `live` endpoint `deploy apply` creates - the
`-DEFAULT` group of the default endpoint is empty of this pipeline's runs), takes the window from the
invocation's state document (`started_at`/`finished_at` ± 5 min) unless `--since/--until` say
otherwise, pages `FilterLogEvents` over `nextToken`, and writes `<ISO ts> <message>` lines. The OTel
records live in the group's `otel-rt-logs` stream: `--otel` writes them as JSON lines, or one stderr
line says the stream is absent. The `logs` client is injected; nothing here calls AWS.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from extensions.agentcore import client
from extensions.agentcore.observability import log_group_for

RUNTIME_ID = "aa_orchestrator-abc123"
ARN = f"arn:aws:bedrock-agentcore:eu-west-1:123456789012:runtime/{RUNTIME_ID}"
ID = "aa-20261105T170900-" + "0" * 32
GROUP = f"{log_group_for(RUNTIME_ID)}-live"
STARTED = 1_762_362_000.0  # an epoch second in November 2025, say
FINISHED = STARTED + 3_600.0
FIVE_MIN_MS = 5 * 60 * 1000


class FakeInvoker:
    """Answers `status` with one state document; records every call."""

    def __init__(self, document: Mapping[str, Any]) -> None:
        self.document = dict(document)
        self.calls: list[tuple[dict[str, Any], str]] = []

    def __call__(self, payload: Mapping[str, Any], *, session_id: str) -> Mapping[str, Any]:
        self.calls.append((dict(payload), session_id))
        return {"invocation_id": session_id, **self.document}


class FakeLogs:
    """A stub `logs` client: `filter_log_events` pages through `pages`; `describe_log_streams` answers
    `streams`. Every call's kwargs are kept."""

    def __init__(self, pages: list[list[dict[str, Any]]], streams: list[str] | None = None) -> None:
        self.pages = pages
        self.streams = streams if streams is not None else ["otel-rt-logs"]
        self.filter_calls: list[dict[str, Any]] = []
        self.describe_calls: list[dict[str, Any]] = []

    def filter_log_events(self, **kwargs: Any) -> dict[str, Any]:
        self.filter_calls.append(kwargs)
        index = int(kwargs.get("nextToken", "page-0").split("-")[1])
        answer: dict[str, Any] = {"events": list(self.pages[index]) if self.pages else []}
        if index + 1 < len(self.pages):
            answer["nextToken"] = f"page-{index + 1}"
        return answer

    def describe_log_streams(self, **kwargs: Any) -> dict[str, Any]:
        self.describe_calls.append(kwargs)
        prefix = kwargs.get("logStreamNamePrefix", "")
        return {
            "logStreams": [
                {"logStreamName": name} for name in self.streams if name.startswith(prefix)
            ]
        }


def _event(
    ts_ms: int, message: str, stream: str = "2026/11/05/[runtime-logs]abc"
) -> dict[str, Any]:
    return {
        "timestamp": ts_ms,
        "message": message,
        "logStreamName": stream,
        "eventId": f"{ts_ms}-{stream}",
    }


def _run(
    argv: list[str],
    logs: FakeLogs,
    invoker: FakeInvoker | None = None,
    state: Mapping[str, Any] | None = None,
) -> tuple[int, list[str]]:
    lines: list[str] = []
    document = state if state is not None else {"started_at": STARTED, "finished_at": FINISHED}
    code = client.main(
        ["logs", *argv, "--runtime-arn", ARN],
        invoker=invoker or FakeInvoker(document),
        logs_client=logs,
        out=lines.append,
        env={},
        now=lambda: FINISHED + 10_000.0,
    )
    return code, lines


# --- the window, the pages, the lines ----------------------------------------------------------


def test_logs_fetches_the_window_paginated_and_writes_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    started_ms = int(STARTED * 1000)
    logs = FakeLogs(
        [
            [
                _event(started_ms + 1_000, "harness: lorekeeper ok"),
                _event(started_ms + 2_000, "two"),
            ],
            [_event(started_ms + 3_000, "three\n")],
        ]
    )
    out_file = tmp_path / "agentcore-orchestrator.log"
    code, lines = _run(["--invocation-id", ID, "--out", str(out_file)], logs)

    assert code == client.EXIT_OK
    assert lines[0] == ID, "the first line printed is always the invocation id"
    assert lines[1] == f"logs: 3 events → {out_file}"
    assert capsys.readouterr().err == ""

    # Paginated: two pages, the second asked with the first's nextToken; the group and window fixed.
    # A second pass, paginated the same way, reads the invocation's stream.
    assert len(logs.filter_calls) == 4
    first, second = logs.filter_calls[:2]
    for by_stream in logs.filter_calls[2:]:
        assert by_stream["logStreamNames"] == ["2026/11/05/[runtime-logs]abc"]
        assert "filterPattern" not in by_stream
    assert first["logGroupName"] == GROUP
    assert first["startTime"] == started_ms - FIVE_MIN_MS
    assert first["endTime"] == int(FINISHED * 1000) + FIVE_MIN_MS
    # The invocation id is the default pattern.
    assert first["filterPattern"] == f'"{ID}"', "the pattern is the invocation id by default"
    assert "nextToken" not in first
    assert second["nextToken"] == "page-1"
    assert second["logGroupName"] == GROUP and second["startTime"] == first["startTime"]

    text = out_file.read_text(encoding="utf-8")
    expected_first = datetime.fromtimestamp(STARTED + 1, UTC).isoformat()
    assert text.splitlines() == [
        f"{expected_first} harness: lorekeeper ok",
        f"{datetime.fromtimestamp(STARTED + 2, UTC).isoformat()} two",
        f"{datetime.fromtimestamp(STARTED + 3, UTC).isoformat()} three",
    ]


def test_explicit_window_grep_and_an_unfinished_invocation(tmp_path: Path) -> None:
    logs = FakeLogs([[_event(1_700_000_000_000, "x")]])
    out_file = tmp_path / "o.log"
    # --since/--until given: status is not asked; ISO and epoch both accepted; the pattern is the id.
    invoker = FakeInvoker({})
    code, _ = _run(
        [
            "--invocation-id",
            ID,
            "--out",
            str(out_file),
            "--since",
            "2026-11-05T10:00:00+00:00",
            "--until",
            "1793876400",
            "--grep-invocation",
        ],
        logs,
        invoker=invoker,
    )
    assert code == client.EXIT_OK
    assert invoker.calls == [], "an explicit window needs no state document"
    call = logs.filter_calls[0]
    assert call["startTime"] == int(datetime(2026, 11, 5, 10, tzinfo=UTC).timestamp() * 1000)
    assert call["endTime"] == 1_793_876_400_000
    assert call["filterPattern"] == f'"{ID}"'

    # Not finished: `until` is now (+ 5 min), `since` from started_at.
    logs2 = FakeLogs([[_event(1_700_000_000_000, "x")]])
    code, _ = _run(
        ["--invocation-id", ID, "--out", str(out_file)],
        logs2,
        state={"started_at": STARTED, "finished_at": None, "state": "running"},
    )
    assert code == client.EXIT_OK
    call = logs2.filter_calls[0]
    assert call["startTime"] == int(STARTED * 1000) - FIVE_MIN_MS
    assert call["endTime"] == int((FINISHED + 10_000.0) * 1000) + FIVE_MIN_MS


def test_logs_without_events_warns_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    logs = FakeLogs([])
    out_file = tmp_path / "empty.log"
    code, lines = _run(["--invocation-id", ID, "--out", str(out_file)], logs)
    assert code == client.EXIT_OK
    assert lines[1] == f"logs: 0 events → {out_file}"
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and err.startswith("warning: logs: 0 events"), err
    assert GROUP in err
    assert out_file.exists() and out_file.read_text(encoding="utf-8") == ""


# --- the OTel records --------------------------------------------------------------------------


def test_otel_writes_the_otel_rt_logs_stream_as_json_lines(tmp_path: Path) -> None:
    started_ms = int(STARTED * 1000)
    record = {"body": "developer[s1] node/started", "attributes": {"aa.invocation_id": ID}}
    logs = FakeLogs(
        [
            [
                _event(started_ms + 1_000, "harness line"),
                _event(started_ms + 1_500, json.dumps(record), stream="otel-rt-logs"),
            ]
        ]
    )
    out_file, otel_file = tmp_path / "o.log", tmp_path / f"agentcore-otel-{ID}.jsonl"
    code, lines = _run(
        ["--invocation-id", ID, "--out", str(out_file), "--otel", str(otel_file)], logs
    )
    assert code == client.EXIT_OK
    assert lines[1] == f"logs: 1 events → {out_file}"
    # The harness-only file's line sits between the two.
    assert lines[2] == f"logs: 1 harness lines → {client.harness_log_path(out_file, ID)}"
    assert lines[3] == f"otel: 1 records → {otel_file}"
    assert out_file.read_text(encoding="utf-8").splitlines() == [
        f"{datetime.fromtimestamp(STARTED + 1, UTC).isoformat()} harness line"
    ]
    assert [json.loads(line) for line in otel_file.read_text(encoding="utf-8").splitlines()] == [
        record
    ]
    # The id-filtered pass serves both files; a second reads the invocation's
    # own stream for `--out`'s lines that carry no id.
    assert len(logs.filter_calls) == 2, "one filtered pass serves both files, one by stream"
    assert "logStreamNames" not in logs.filter_calls[0]
    assert logs.filter_calls[1]["logStreamNames"] == ["2026/11/05/[runtime-logs]abc"]


def test_otel_group_absent_is_one_stderr_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    logs = FakeLogs([[_event(int(STARTED * 1000) + 1_000, "harness line")]], streams=[])
    out_file, otel_file = tmp_path / "o.log", tmp_path / "otel.jsonl"
    code, lines = _run(
        ["--invocation-id", ID, "--out", str(out_file), "--otel", str(otel_file)], logs
    )
    assert code == client.EXIT_OK
    # The harness-only file's line follows the archive's.
    assert lines[1:] == [
        f"logs: 1 events → {out_file}",
        f"logs: 1 harness lines → {client.harness_log_path(out_file, ID)}",
    ], "no otel count line when absent"
    err = capsys.readouterr().err
    assert err.count("\n") == 1, err
    assert "otel" in err and "absent" in err and GROUP in err and "otel-rt-logs" in err
    assert not otel_file.exists()
    assert logs.describe_calls[0]["logGroupName"] == GROUP
    assert logs.describe_calls[0]["logStreamNamePrefix"] == "otel-rt-logs"


# --- configuration -----------------------------------------------------------------------------


def test_logs_needs_a_runtime_and_reports_a_logs_failure(tmp_path: Path) -> None:
    out_file = tmp_path / "o.log"

    class Broken(FakeLogs):
        def filter_log_events(self, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("ResourceNotFoundException: the log group does not exist")

    code, lines = _run(["--invocation-id", ID, "--out", str(out_file)], Broken([]))
    assert code == client.EXIT_REFUSED
    assert lines == [ID]

    lines2: list[str] = []
    code = client.main(
        [
            "logs",
            "--invocation-id",
            ID,
            "--out",
            str(out_file),
            "--state",
            str(tmp_path / "no.json"),
        ],
        invoker=FakeInvoker({"started_at": STARTED, "finished_at": FINISHED}),
        logs_client=FakeLogs([]),
        out=lines2.append,
        env={},
    )
    assert code == client.EXIT_CONFIGURATION, "no ARN anywhere is a configuration error"


def test_logs_client_profile_and_region(monkeypatch: pytest.MonkeyPatch) -> None:
    """`AA_AGENTCORE_PROFILE` wins over `AWS_PROFILE`; the region is the client's resolution."""
    import types

    sessions: list[dict[str, Any]] = []

    class Session:
        def __init__(self, **kwargs: Any) -> None:
            sessions.append(kwargs)

        def client(self, name: str) -> str:
            return f"client:{name}"

    monkeypatch.setitem(__import__("sys").modules, "boto3", types.SimpleNamespace(Session=Session))
    made = client.boto3_logs_client(
        {"AA_AGENTCORE_PROFILE": "lorekeeper", "AWS_PROFILE": "other"}, region="us-east-1"
    )
    assert made == "client:logs"
    assert sessions == [{"profile_name": "lorekeeper", "region_name": "us-east-1"}]
    client.boto3_logs_client({"AWS_PROFILE": "other"}, region="eu-west-1")
    assert sessions[-1] == {"profile_name": "other", "region_name": "eu-west-1"}


def test_parse_when_accepts_iso_and_epoch() -> None:
    assert client.parse_when("1762340400") == 1_762_340_400.0
    assert client.parse_when("1762340400.5") == 1_762_340_400.5
    assert (
        client.parse_when("2026-11-05T10:00:00Z")
        == datetime(2026, 11, 5, 10, tzinfo=UTC).timestamp()
    )
    assert (
        client.parse_when("2026-11-05T10:00:00")
        == datetime(2026, 11, 5, 10, tzinfo=UTC).timestamp()
    )
    with pytest.raises(ValueError):
        client.parse_when("yesterday")
