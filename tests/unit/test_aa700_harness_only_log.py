"""`client logs --out X` also writes the harness's own lines to `agentcore-harness-<inv>.log`
beside X.

The archived orchestrator log is mostly the trace echo and the libraries' INFO records around a
few dozen harness lines. The full archive holds every line; the second file holds the lines the
harness printed and every record at WARNING or above. Hermetic: a fake logs client, synthetic
names.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from extensions.agentcore import client

ID = "aa-20261101T000000-" + "a" * 32
ARN = "arn:aws:bedrock-agentcore:us-east-1:000000000000:runtime/aa_orchestrator-abc"
STARTED = 1_794_139_200.0
FINISHED = STARTED + 600.0
MINE = "[runtime-logs]mine"

STAMP = "2026-11-01 00:00:01,000"
ECHO = (
    f"{STAMP} INFO [aa.trace] [observability.py:1] [trace_id=1 span_id=2 "
    "resource.service.name=svc trace_sampled=True] - pipeline run_spaces/resolved"
)
LIBRARY = f"{STAMP} INFO [lib.app] [app.py:1] [trace_id=1 span_id=2] - Async task started"
STORE = "INFO store.storage: Loaded a space"
SESSION = f'{{"message": "Async task started", "sessionId": "{ID}"}}'
POOL = "WARNING http.connectionpool: Connection pool is full, discarding connection: host-a"
HARNESS = [
    "arm cli: ok - a version in the arm runtime",
    "[task-a] arm x: starting (cap 100s)",
    "[task-a] arm x trial 1: > note: usage - the per-role harvest accounts for 10 billed tokens",
    f"artifacts: /mnt/runs/{ID}",
    "benchmark: PASS",
]


class _Logs:
    def __init__(self, messages: list[str]) -> None:
        base = int(STARTED * 1000)
        self.events = [
            {"timestamp": base + n * 1000, "message": m, "logStreamName": MINE, "eventId": str(n)}
            for n, m in enumerate(messages, start=1)
        ]

    def filter_log_events(self, **kwargs: Any) -> dict[str, Any]:
        pattern = kwargs.get("filterPattern")
        term = pattern.strip('"') if pattern else None
        return {"events": [e for e in self.events if term is None or term in e["message"]]}


def _run(messages: list[str], out_file: Path, *extra: str) -> list[str]:
    said: list[str] = []
    code = client.main(
        ["logs", "--invocation-id", ID, "--out", str(out_file), "--runtime-arn", ARN, *extra],
        invoker=lambda payload, *, session_id: {
            "invocation_id": session_id,
            "started_at": STARTED,
            "finished_at": FINISHED,
        },
        logs_client=_Logs(messages),
        out=said.append,
        env={},
        now=lambda: FINISHED,
    )
    assert code == client.EXIT_OK
    return said


def _messages(path: Path) -> list[str]:
    """The lines of a written log without their leading ISO timestamp."""
    return [line.split(" ", 1)[1] for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_harness_lines_are_also_written_to_their_own_file(tmp_path: Path) -> None:
    messages = [SESSION, HARNESS[0], ECHO, STORE, HARNESS[1], LIBRARY, POOL, ECHO, *HARNESS[2:]]
    out_file = tmp_path / "archive" / f"agentcore-orchestrator-{ID}.log"
    said = _run(messages, out_file)

    # The full archive: every line of the invocation's stream, in order.
    assert _messages(out_file) == messages

    harness_file = out_file.parent / f"agentcore-harness-{ID}.log"
    assert harness_file == client.harness_log_path(out_file, ID)
    kept = _messages(harness_file)
    # The id-less lines the harness printed, the one that names the id, and the warning - in order.
    assert kept == [HARNESS[0], HARNESS[1], POOL, *HARNESS[2:]]
    assert not any("[aa.trace]" in line for line in kept), "no trace echo"
    assert STORE not in kept and LIBRARY not in kept and SESSION not in kept
    # Each line keeps the archive's timestamp.
    full = out_file.read_text(encoding="utf-8").splitlines()
    assert set(harness_file.read_text(encoding="utf-8").splitlines()) <= set(full)
    assert f"logs: 6 harness lines → {harness_file}" in said


def test_which_lines_are_the_harnesss() -> None:
    for line in HARNESS:
        assert client.is_harness_line(line), line
    assert client.is_harness_line(POOL), "a warning is kept whoever logged it"
    assert client.is_harness_line(f"{STAMP} ERROR [lib.app] [app.py:1] [trace_id=1] - failed")
    assert client.is_harness_line("ERROR:lib.app:failed")
    for line in (ECHO, LIBRARY, STORE, SESSION, "DEBUG lib.app: detail", "INFO:lib.app:ok", ""):
        assert not client.is_harness_line(line), line
    # A harness line that merely opens with a level word is not a logger's record.
    assert client.is_harness_line("INFORMATION about the run")


def test_no_harness_file_without_a_harness_line_or_for_the_whole_window(tmp_path: Path) -> None:
    quiet = tmp_path / "quiet" / "o.log"
    said = _run([SESSION, ECHO, STORE], quiet)
    assert _messages(quiet) == [SESSION, ECHO, STORE]
    assert not client.harness_log_path(quiet, ID).exists()
    assert not any("harness lines" in line for line in said)

    # `--all-events` is the window of every invocation: no file named after one of them.
    whole = tmp_path / "whole" / "o.log"
    _run([SESSION, *HARNESS], whole, "--all-events")
    assert len(_messages(whole)) == 1 + len(HARNESS)
    assert not client.harness_log_path(whole, ID).exists()
