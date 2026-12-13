"""A download that does not exist for the platform is permanent, not a network failure.

A repository whose tests fetch a prebuilt binary at run time can meet a not-found for this
architecture, with closing lines that look like a network failure (a failed download, socket frames
in the stack). The class is ``unavailable``: the row is run once, a cached baseline whose kept
lines say the same is never asked for again as a network failure - whatever class its writer
stored - and the summary names the row ``not gated - unavailable``. A lookup or a connection that
failed is still retried once.

Hermetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import node_gate
from autonomous_agent.harness.maven import LOCAL_RUNTIME, GateResult
from autonomous_agent.harness.node_gate import (
    BASELINE_READER,
    BUILT_NOT_GATED,
    FAILURE_CLASSES,
    PERMANENT_FAILURE_CLASSES,
    RECOMPUTE_NETWORK,
    RepoRun,
    baseline_cache_path,
    baseline_failure_class,
    baseline_install_path,
    baseline_recomputable,
    classify_failure,
)
from tests.harness.gate_rows_support import canned, exit_id
from tests.harness.test_node_gate_gate import _corpus_repo

#: The shape of such a failure: a not-found answer for one architecture's archive, reported
#: as a failed download from inside a redirecting HTTP client (socket frames close the stack).
NOT_FOR_PLATFORM = (
    'Error: Download failed for url "https://files.example.invalid/linux/tool-linux-arch9-1.2.3.tgz",'
    " Details:\n"
    "Status Code is 403 (the server's 404)\n"
    "This means that the requested version-platform combination doesn't exist\n"
    "    at RedirectableRequest.<anonymous> (/ws/node_modules/tool-core/lib/download.js:272:32)\n"
    "    at TLSSocket.socketOnData (node:_http_client:814:22)\n"
    "    at TLSWrap.onStreamRead (node:internal/stream_base_commons:194:23)\n"
)
OFFLINE = "fetching the test binary\nError: getaddrinfo ENOTFOUND files.example.invalid\n"
BROKEN = "TypeError: ledger is not a function\n"


def _gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runs: list[RepoRun],
    baseline: dict[str, str],
    baseline_tail: str | None = None,
) -> tuple[GateResult, list[int], list[str]]:
    clone = tmp_path / "arm" / "alpha"
    clone.mkdir(parents=True)
    (clone / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": {"test": "tape test/*.js"}}),
        encoding="utf-8",
    )
    calls: list[int] = []
    asked: list[str] = []

    def fake_run(*args: Any, **kwargs: Any) -> RepoRun:
        calls.append(1)
        return runs[len(calls) - 1]

    def recompute(name: str, why: str) -> dict[str, str] | None:
        asked.append(why)
        return None

    monkeypatch.setattr(node_gate, "run_repo", fake_run)
    pins: dict[str, Any] = {"alpha": object()}
    g = node_gate.run_node_gate(
        {"alpha": clone},
        pins,
        lambda name: dict(baseline),
        tmp_path / "gate",
        LOCAL_RUNTIME,
        tmp_path / "npm",
        baseline_tail_for=lambda name: baseline_tail,
        baseline_recompute=recompute,
    )
    return g, calls, asked


@pytest.mark.parametrize(
    "tail",
    [
        NOT_FOR_PLATFORM,
        "Error: no prebuilt binaries found for linux-arch9 (tried 3 targets)\n",
        "download failed: HTTP 404 Not Found for tool-v1-linux-arch9.tar.gz\n",
        "Error: Unsupported platform: linux arch9; failed to download the engine\n",
    ],
)
def test_a_download_missing_for_the_platform_has_its_own_class(tail: str) -> None:
    assert classify_failure(tail) == "unavailable"
    assert "unavailable" in FAILURE_CLASSES and "unavailable" in PERMANENT_FAILURE_CLASSES
    assert FAILURE_CLASSES.index("unavailable") < FAILURE_CLASSES.index("network")


def test_a_lookup_or_a_connection_is_still_a_network_failure() -> None:
    assert classify_failure(OFFLINE) == "network"
    assert classify_failure("Error: socket hang up\n    at TLSSocket.onHangUp\n") == "network"
    assert classify_failure("download failed: connect ETIMEDOUT 192.0.2.1:443\n") == "network"
    assert "network" not in PERMANENT_FAILURE_CLASSES


def test_the_row_is_run_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g, calls, _ = _gate(
        tmp_path,
        monkeypatch,
        [canned(NOT_FOR_PLATFORM, exit_code=1), canned(NOT_FOR_PLATFORM, exit_code=1)],
        {"alpha::tap::one": "pass"},
    )
    row = g.by_service["alpha"]
    assert calls == [1], "a download that does not exist is not asked for again"
    assert "retried" not in row and row["failure_class"] == "unavailable"
    assert row["elapsed_s"] == 1.0, "one run's time"


def test_a_network_failure_is_still_retried_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g, calls, _ = _gate(
        tmp_path,
        monkeypatch,
        [canned(OFFLINE, exit_code=1), canned(OFFLINE, exit_code=1)],
        {"alpha::tap::one": "pass"},
    )
    assert calls == [1, 1] and g.by_service["alpha"]["retried"] is True
    assert g.by_service["alpha"]["failure_class"] == "network"


def test_unavailable_on_both_sides_is_said_in_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g, calls, asked = _gate(
        tmp_path,
        monkeypatch,
        [canned(NOT_FOR_PLATFORM, exit_code=1)],
        {exit_id("alpha"): "fail"},
        baseline_tail=NOT_FOR_PLATFORM,
    )
    row = g.by_service["alpha"]
    assert calls == [1] and asked == []
    assert row["built"] == BUILT_NOT_GATED
    assert (row["failure_class"], row["baseline_failure_class"]) == ("unavailable", "unavailable")
    assert g.summary.endswith("; 1 not gated - unavailable")
    assert "network" not in g.summary


def test_a_row_of_another_class_does_not_ask_for_an_unavailable_baseline_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, asked = _gate(
        tmp_path,
        monkeypatch,
        [canned(BROKEN, exit_code=1)],
        {exit_id("alpha"): "fail"},
        baseline_tail=NOT_FOR_PLATFORM,
    )
    assert asked == [], "permanent: no network recomputation"
    _, _, asked_offline = _gate(
        tmp_path / "second",
        monkeypatch,
        [canned(BROKEN, exit_code=1)],
        {exit_id("alpha"): "fail"},
        baseline_tail=OFFLINE,
    )
    assert asked_offline == [RECOMPUTE_NETWORK], "a network baseline is still asked for once"


def _cached(tmp_path: Path, tail: str, stored: str | None) -> tuple[Any, Path]:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    cache = tmp_path / "cache"
    cache.mkdir()
    baseline_cache_path(cache, member).write_text(
        json.dumps({exit_id("alpha"): "fail"}), encoding="utf-8"
    )
    sidecar: dict[str, Any] = {
        "install": "ci",
        "source": "exit_code",
        "exit_code": 1,
        "reader": BASELINE_READER,
        "output_tail": tail,
    }
    if stored is not None:
        sidecar["failure_class"] = stored
    baseline_install_path(cache, member).write_text(json.dumps(sidecar), encoding="utf-8")
    return member, cache


@pytest.mark.parametrize("stored", ["network", None, "unavailable"])
def test_a_cached_baseline_is_permanent_whatever_an_older_writer_stored(
    tmp_path: Path, stored: str | None
) -> None:
    """A record written as ``network``: its kept lines decide."""
    member, cache = _cached(tmp_path, NOT_FOR_PLATFORM, stored)
    assert baseline_failure_class(cache, member) == "unavailable"
    assert not baseline_recomputable(cache, member, RECOMPUTE_NETWORK)


def test_a_cached_network_baseline_is_still_asked_for(tmp_path: Path) -> None:
    member, cache = _cached(tmp_path, OFFLINE, "network")
    assert baseline_failure_class(cache, member) == "network"
    assert baseline_recomputable(cache, member, RECOMPUTE_NETWORK)
