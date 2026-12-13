"""A failed gate row says what kind of failure its ``failure_tail`` shows.

A repository whose tests fetch a binary at run time can fail in the gate for a reason that is
neither the arm's nor a test's. Every row with a ``failure_tail`` carries ``failure_class``:
``network`` (a failed lookup, connection or download), ``native_build`` (node-gyp, a C library),
``compile`` (TypeScript, a syntax error, a Maven compilation error), else ``other`` - carried into
``gate.failed_rows`` of the facts dump.

Hermetic (``gate_rows_support``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.node_gate import FAILURE_CLASSES, classify_failure
from tests.harness.gate_rows_support import canned, exit_id, run_gate_over, tap

DOWNLOAD = (
    "    at TLSSocket.socketOnData (node:_http_client:814:22)\n"
    'Error: Download failed for url "https://downloads.example.invalid/db-linux-7.0.tgz", Details:\n'
    "Status Code is 403\n"
)


@pytest.mark.parametrize(
    ("tail", "expected"),
    [
        # A bare 403 on a download is `network` (a rate limit answers 403 too); with the
        # platform wording, or as a 404, it is `unavailable`.
        (DOWNLOAD, "network"),
        (DOWNLOAD.replace("403", "404"), "unavailable"),
        ("Error: getaddrinfo ENOTFOUND registry.example.invalid\n", "network"),
        ("connect ECONNREFUSED 127.0.0.1:27017\n", "network"),
        (
            "request to https://x.invalid failed, reason: getaddrinfo EAI_AGAIN x.invalid\n",
            "network",
        ),
        ("TypeError: fetch failed\n", "network"),
        ("Error: Client network socket disconnected before secure TLS connection\n", "network"),
        (
            "gyp ERR! build error\ngyp ERR! stack Error: `make` failed with exit code: 2\n",
            "native_build",
        ),
        (
            "npm error path /ws/node_modules/native-queue\nnpm error command sh -c node-gyp rebuild\n",
            "native_build",
        ),
        ("Error: /lib64/libc.so.6: version `GLIBC_2.38' not found\n", "native_build"),
        ("make: *** [Release/obj.target/binding.o] Error 1\n", "native_build"),
        ("src/ledger.ts(12,5): error TS2322: Type 'string' is not assignable\n", "compile"),
        ("SyntaxError: Unexpected token '}'\n", "compile"),
        (
            "[ERROR] COMPILATION ERROR : \n[ERROR] /ws/svc/Rule.java:[4,8] cannot find symbol\n",
            "compile",
        ),
        # Uncaught exceptions have a class of their own.
        ("  36 tests passed\n  5 uncaught exceptions\n", "uncaught_exception"),
        ("  3 tests failed\n", "other"),
        ("", "other"),
    ],
)
def test_the_tail_is_classified(tail: str, expected: str) -> None:
    assert classify_failure(tail) == expected
    assert expected in FAILURE_CLASSES


def test_the_first_matching_class_wins_in_the_documented_order() -> None:
    # `missing_file` and `uncaught_exception` come before `other`; `unavailable` is first (a
    # missing download reads like a network failure) and `no_space` before it (a full disk breaks
    # whatever was running).
    assert FAILURE_CLASSES[:5] == ("no_space", "unavailable", "network", "native_build", "compile")
    assert FAILURE_CLASSES[-1] == "other"
    both = "gyp ERR! stack Error: getaddrinfo ENOTFOUND nodejs.example.invalid\n"
    assert classify_failure(both) == "network", "a native build that could not fetch its headers"


def test_ordinary_progress_lines_are_not_a_network_failure() -> None:
    assert (
        classify_failure("Downloading from central: https://repo.example.invalid/a.pom\n")
        == "other"
    )


def test_a_failed_row_carries_its_class(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {
            "fetcher": canned(DOWNLOAD, exit_code=1),
            "red": canned(tap("ok one", "not ok two"), exit_code=1),
            "green": canned(tap("ok one")),
        },
        {
            "fetcher": {exit_id("fetcher"): "pass"},
            "red": {"red::tap::one": "pass", "red::tap::two": "fail"},
            "green": {"green::tap::one": "pass"},
        },
    )
    assert g.by_service["fetcher"]["failure_class"] == "network"  # a bare 403
    assert g.by_service["red"]["failure_class"] == "other"
    assert "failure_class" not in g.by_service["green"], "no failure, no class"


def test_a_not_gated_row_keeps_its_class(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"fetcher": canned(DOWNLOAD, exit_code=1)},
        {"fetcher": {exit_id("fetcher"): "fail"}},
    )
    row = g.by_service["fetcher"]
    assert row["built"] == "not gated" and row["failure_class"] == "network"


def test_flow_facts_carries_the_class_into_failed_rows() -> None:
    gate = {
        "ran": True,
        "by_service": {
            "fetcher": {
                "built": "failure",
                "build_failed": True,
                "failure_tail": DOWNLOAD,
                "failure_class": "network",
                "source": "exit_code",
            },
            "older": {"built": "failure", "failure_tail": "boom", "source": "exit_code"},
        },
    }
    facts = flow_facts._gate_facts(gate)
    assert facts is not None
    rows = {row["service"]: row for row in facts["failed_rows"]}
    assert rows["fetcher"]["failure_class"] == "network"
    assert "failure_class" not in rows["older"], "a row recorded before the key is not reclassified"
