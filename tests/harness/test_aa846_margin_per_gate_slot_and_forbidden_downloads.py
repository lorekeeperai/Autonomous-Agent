"""The derived free-space margin counts one arm copy per gate slot, and a 403 on a download is
permanent only when its text says the download does not exist for the platform.

The margin derived from the recorded runs adds one arm copy (tree and cache) per gate slot,
largest first: a run recorded with a wider gate had that many gates' copies on disk at once; a run
that recorded no width counts the default width.

A 403 that is a rate limit must stay retried, and the ``unavailable`` class is never retried. A
not-found - a 404, or wording that the download does not exist for the platform - is permanent; a
403 is ``unavailable`` only with that wording, and ``network`` (retried once) otherwise.

Hermetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.harness import disk_space, gate_slots, node_gate
from autonomous_agent.harness.node_gate import PERMANENT_FAILURE_CLASSES, classify_failure
from tests.harness.recorded_runs import measure, sweep, sweep_journal_rows

ARMS: dict[str, tuple[float, float]] = {"a": (6.0, 3.0), "b": (5.0, 2.0), "x": (8.0, 4.0)}


def _recorded(
    runs: Path, name: str, total_gb: float, arms: dict[str, tuple[float, float]], **meta: Any
) -> None:
    (runs / name).mkdir(parents=True)
    sizes: dict[str, Any] = {
        "total_mb": total_gb * 1024,
        "partial": False,
        "trees": {arm: {"mb": tree * 1024} for arm, (tree, _) in arms.items()},
        "caches": {arm: {"mb": cache * 1024} for arm, (_, cache) in arms.items()},
    }
    (runs / name / "run-meta.json").write_text(json.dumps({"sizes": sizes, **meta}))


# --- (a) one arm copy per gate slot ------------------------------------------------------------


def test_a_gate_width_of_two_adds_one_more_arm_copy(tmp_path: Path) -> None:
    one, two = tmp_path / "one", tmp_path / "two"
    _recorded(one, "run", 30.0, ARMS, gate_width=1)
    _recorded(two, "run", 30.0, ARMS, gate_width=2)

    narrow, wide = disk_space.suggested_margin(one), disk_space.suggested_margin(two)

    assert narrow is not None and wide is not None
    # Width 1: the largest arm's copy (8 + 4). Width 2: that and the next largest (6 + 3).
    assert (narrow["gate_width"], narrow["gate_copies_gb"], narrow["suggested_gb"]) == (
        1,
        12.0,
        42.0,
    )
    assert (wide["gate_width"], wide["gate_copies_gb"], wide["suggested_gb"]) == (2, 21.0, 51.0)
    assert wide["suggested_gb"] - narrow["suggested_gb"] == 9.0, "one more arm copy"
    assert narrow["largest_arm_gb"] == wide["largest_arm_gb"] == 12.0


def test_a_run_that_recorded_no_width_counts_the_default_width(tmp_path: Path) -> None:
    _recorded(tmp_path, "older", 30.0, ARMS)
    _recorded(tmp_path, "odd", 1.0, {"a": (0.5, 0.0)}, gate_width="wide")
    found = disk_space.suggested_margin(tmp_path)
    assert found is not None and found["largest_run"] == "older"
    assert found["gate_width"] == gate_slots.DEFAULT_GATE_WIDTH == 1
    assert found["suggested_gb"] == 42.0


def test_more_slots_than_arms_count_each_arm_once(tmp_path: Path) -> None:
    _recorded(tmp_path, "run", 30.0, ARMS, gate_width=8)
    found = disk_space.suggested_margin(tmp_path)
    # Three arms, eight slots: three gates at most, one copy of each arm.
    assert found is not None and found["gate_copies_gb"] == 28.0 and found["suggested_gb"] == 58.0


def test_the_largest_run_is_the_one_that_needs_most_with_its_own_width(tmp_path: Path) -> None:
    _recorded(tmp_path, "bigger-narrow", 32.0, {"a": (4.0, 1.0), "x": (4.0, 1.0)}, gate_width=1)
    _recorded(tmp_path, "smaller-wide", 30.0, ARMS, gate_width=3)
    found = disk_space.suggested_margin(tmp_path)
    assert found is not None and found["largest_run"] == "smaller-wide"
    assert found["suggested_gb"] == 58.0 and found["gate_width"] == 3 and found["runs"] == 2


def test_the_free_space_line_names_the_gate_copies(tmp_path: Path) -> None:
    usage = lambda path: SimpleNamespace(free=401 * 1024**3, total=500 * 1024**3)
    _recorded(tmp_path / "one", "run", 30.0, ARMS, gate_width=1)
    line = disk_space.measure(tmp_path / "one", {}, disk_usage=usage).line()
    assert "largest run 30 GB + its largest arm 12 GB" in line, "the line of a width of one"
    _recorded(tmp_path / "two", "run", 30.0, ARMS, gate_width=2)
    found = disk_space.measure(tmp_path / "two", {}, disk_usage=usage)
    assert "margin derived from 1 recorded run: 51 GB" in found.line()
    assert "largest run 30 GB + its 2 largest arms 21 GB, one per gate slot" in found.line()
    assert found.ok and found.required_gb == disk_space.DEFAULT_MIN_FREE_DISK_GB, "information"


# --- (b) a 403 is permanent only with the platform wording -------------------------------------

#: A not-found answer for one architecture's archive, reported as a failed download.
NOT_FOR_PLATFORM = (
    'Error: Download failed for url "https://files.example.invalid/linux/tool-linux-arch9-1.2.3.tgz",'
    " Details:\n"
    "Status Code is 403 (the server's 404)\n"
    "This means that the requested version-platform combination doesn't exist\n"
    "    at RedirectableRequest.<anonymous> (/ws/node_modules/tool-core/lib/download.js:272:32)\n"
    "    at TLSSocket.socketOnData (node:_http_client:814:22)\n"
    "    at TLSWrap.onStreamRead (node:internal/stream_base_commons:194:23)\n"
)
RATE_LIMITED = (
    "Error: Download failed for url https://files.example.invalid/tool-1.2.3.tgz\n"
    "Status Code is 403: API rate limit exceeded for 192.0.2.7, try again later\n"
    "    at TLSSocket.socketOnData (node:_http_client:814:22)\n"
)
BARE_FORBIDDEN = "download of tool-1.2.3.tgz: HTTP 403 Forbidden\n"


@pytest.mark.parametrize(
    "tail",
    [
        RATE_LIMITED,
        BARE_FORBIDDEN,
        "fetching the engine\nError: status code 403\n    at download (/ws/lib/fetch.js:9:1)\n",
        "Error: 403 Forbidden while downloading the archive: too many requests\n",
    ],
)
def test_a_forbidden_download_without_the_platform_wording_is_a_network_failure(tail: str) -> None:
    assert classify_failure(tail) == "network"
    assert "network" not in PERMANENT_FAILURE_CLASSES


@pytest.mark.parametrize(
    "tail",
    [
        NOT_FOR_PLATFORM,  # a 403 whose text says the version-platform combination does not exist
        "download failed: HTTP 403 Forbidden\nno prebuilt binaries for linux-arch9\n",
        "download failed: HTTP 404 Not Found for tool-v1-linux-arch9.tar.gz\n",
        "Error: status code 404 while downloading the engine\n",
        "Error: the archive does not exist for this platform\n",
    ],
)
def test_a_not_found_and_the_platform_wording_stay_permanent(tail: str) -> None:
    assert classify_failure(tail) == "unavailable"
    assert "unavailable" in PERMANENT_FAILURE_CLASSES


def test_a_forbidden_answer_that_is_no_download_is_not_reclassed() -> None:
    # A test asserting on a response status prints the number too: no download, no class change.
    assert classify_failure("AssertionError: expected 200, got 403 Forbidden\n") == "other"
    assert classify_failure("expected status code 404\n") == "other"


def _tails(value: Any) -> list[str]:
    """Every kept `failure_tail` under a journal row, wherever its gate record put it."""
    if isinstance(value, dict):
        own = [value["failure_tail"]] if isinstance(value.get("failure_tail"), str) else []
        return own + [t for v in value.values() for t in _tails(v)]
    if isinstance(value, list):
        return [t for v in value for t in _tails(v)]
    return []


@sweep("journals")
def test_the_recorded_rows_that_say_the_platform_wording_stay_unavailable() -> None:
    """Over every recorded gate row's kept closing lines: a row whose text holds the platform
    wording is ``unavailable`` under this rule, whatever status it names; the counts are measured.
    """
    tails = [t for row in sweep_journal_rows() for t in _tails(row.payload)]
    classes = [classify_failure(tail) for tail in tails]
    worded = [c for t, c in zip(tails, classes, strict=True) if node_gate._UNAVAILABLE.search(t)]
    assert all(c in ("unavailable", node_gate.NO_SPACE) for c in worded)
    measure(
        "gate rows by download class",
        kept_tails=len(tails),
        unavailable=classes.count("unavailable"),
        network=classes.count("network"),
        forbidden_without_platform_wording=sum(
            1 for t in tails if node_gate._forbidden_download(t) and not node_gate._unavailable(t)
        ),
    )
