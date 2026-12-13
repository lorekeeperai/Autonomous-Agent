"""End-to-end test of the level-aware shell compaction.

One test, six numbered assertion groups:

1. a Maven failure log in the `sandbox_shell` envelope comes back as JSON with
   exactly the keys `output` and `error`, shorter than the input, with the warning in the middle, the
   assertion failure, `BUILD FAILURE` and the stderr line kept, and no `0 lines` marker;
2. a failure in the middle of 400 `[INFO]` lines survives with its three lines of context on each
   side; 180 consecutive `Downloading from central` lines collapse to one line ending ` [×180]`; a
   60-frame trace keeps 20 frames and says `… 40 frames omitted …`;
3. plain text (the `bash` tool): a 2,000-line log without a level line is exactly `cap_shell_output`'s
   head and tail, a ten-line text is the same object, junk strings come back no longer than themselves
   and non-strings as the same object;
4. the pytest sample keeps its `FAILED …`, `>` and `E   assert` lines and folds its `PASSED` lines to
   `[×N]` lines;
5. `ContextBounder` on a `sandbox_shell` event carrying the envelope writes `compact_shell_result(text)`
   into the block - JSON again, not what `cap_shell_output` would have written - leaves the command the
   same object, and writes one `context`/`bounded` event with `before_chars > after_chars`;
6. `README.md`'s `AA_BOUND_CONTEXT` row, `docs/gotchas.md` and `docs/architecture.md` name
   `compact_shell_result` and say level-aware.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent import context_bounds
from autonomous_agent.context_bounds import (
    SHELL_MAX_TRACE_FRAMES,
    cap_shell_output,
    compact_shell_result,
)
from autonomous_agent.context_hook import PHASE_BOUNDED, TRACE_NODE, ContextBounder
from autonomous_agent.ledger import read_trace
from tests.unit.test_context_bounds import GARBAGE, STDERR, _envelope, _maven_log, _pytest_log

ROOT = Path(__file__).resolve().parents[2]


def _event(name: str, text: str, command: str) -> Any:
    tool_use: dict[str, Any] = {"toolUseId": "t-1", "name": name, "input": {"command": command}}
    agent = SimpleNamespace(messages=[{"role": "assistant", "content": [{"toolUse": tool_use}]}])
    result = {"toolUseId": "t-1", "status": "success", "content": [{"text": text}]}
    return SimpleNamespace(agent=agent, tool_use=tool_use, result=result, selected_tool=None)


def test_exit_criteria_level_aware_shell_compaction(tmp_path: Path) -> None:
    # --- 1. The envelope: decoded, filtered by level, re-encoded ------------------------------------
    text = _envelope(_maven_log())
    assert len(text) == 53_095
    out = compact_shell_result(text)
    assert len(out) < len(text)
    data = json.loads(out)
    assert list(data) == ["output", "error"]
    output = data["output"]
    assert "[WARNING] /src/main/java/order/OrderServiceImpl.java:[88,23] [deprecation]" in output
    assert "org.opentest4j.AssertionFailedError: expected: <ORDER-123> but was: <null>" in output
    assert "[INFO] BUILD FAILURE" in output
    assert data["error"] == STDERR
    assert "0 lines" not in out
    # Measured by these `len()`s: 53,095 -> 2,194 (4%); `cap_shell_output` alone: 6,035,
    # not JSON.
    assert len(out) == 2_194, len(out)
    assert len(cap_shell_output(text)) == 6_035

    # --- 2. Context, template runs, frames ----------------------------------------------------------
    words = ("alpha", "beta", "gamma", "delta", "epsilon")
    lines = [
        f"[INFO] {words[i % 5]} phase {chr(97 + i // 26)}{chr(97 + i % 26)} of the build"
        for i in range(400)
    ]
    lines[200] = "[ERROR] the build step failed: boom"
    kept = compact_shell_result("\n".join(lines)).split("\n")
    assert lines[200] in kept
    for i in (197, 198, 199, 201, 202, 203):
        assert lines[i] in kept, i
    assert lines[196] not in kept and lines[204] not in kept
    downloads = [
        f"[INFO] Downloading from central: https://repo.maven.apache.org/maven2/org/a/d{i}/{i}.pom"
        for i in range(180)
    ]
    tail = [
        "[INFO] --- maven-compiler-plugin:3.11.0:compile (default-compile) @ svc ---",
        "[INFO] Compiling 42 source files",
        "[INFO] --- maven-surefire-plugin:3.1.2:test (default-test) @ svc ---",
        "[ERROR] Failed to execute goal on project svc: There are test failures.",
    ]
    kept = compact_shell_result("\n".join(["[INFO] Scanning for projects..."] + downloads + tail))
    assert kept.count("Downloading from central") == 1
    assert downloads[0] + " [×180]" in kept.split("\n")
    frames = [f"\tat org.example.Frame{i}.run(Frame{i}.java:{i + 10})" for i in range(60)]
    trace = [f"[INFO] line {i}" for i in range(100)] + ["java.lang.IllegalStateException: boom"]
    kept = compact_shell_result(
        "\n".join(trace + frames + [f"[INFO] after {i}" for i in range(100)])
    )
    assert all(frame in kept for frame in frames[:SHELL_MAX_TRACE_FRAMES])
    assert frames[SHELL_MAX_TRACE_FRAMES] not in kept
    assert "… 40 frames omitted …" in kept

    # --- 3. Plain text, the same object, junk ------------------------------------------------------
    long_log = "\n".join(f"[INFO] line {i}" for i in range(2_000))
    assert compact_shell_result(long_log) == cap_shell_output(long_log)
    short = "\n".join(f"line {i}" for i in range(10))
    assert compact_shell_result(short) is short
    for junk in GARBAGE:
        result = compact_shell_result(junk)  # type: ignore[arg-type]
        if isinstance(junk, str):
            assert isinstance(result, str) and len(result) <= len(junk)
        else:
            assert result is junk

    # --- 4. The pytest sample ----------------------------------------------------------------------
    kept = compact_shell_result(_pytest_log()).split("\n")
    assert any(line.startswith("tests/unit/test_mod.py::test_case_broken FAILED") for line in kept)
    assert ">       assert total == 7" in kept and "E       assert 6 == 7" in kept
    assert "FAILED tests/unit/test_mod.py::test_case_broken - assert 6 == 7" in kept
    folded = [line for line in kept if " PASSED" in line and "[×" in line]
    assert len(folded) == 2, folded

    # --- 5. The hook -------------------------------------------------------------------------------
    ledger = {"run_dir": str(tmp_path / "hook-run")}
    Path(ledger["run_dir"]).mkdir()
    heredoc = "cat > A.java <<'EOF'\n" + "\n".join(f"body {i}" for i in range(30)) + "\nEOF\n"
    event = _event("sandbox_shell", text, heredoc)
    ContextBounder("developer", ledger)._after_tool_call(event)
    block = event.result["content"][0]["text"]
    assert block == out
    assert block != cap_shell_output(text)
    assert json.loads(block)["error"] == STDERR
    assert event.tool_use["input"]["command"] is heredoc
    events = read_trace(ledger)
    assert [(e["node"], e["phase"], e["tool"]) for e in events] == [
        (TRACE_NODE, PHASE_BOUNDED, "sandbox_shell")
    ]
    assert events[0]["before_chars"] == 53_095 and events[0]["after_chars"] == len(out)
    assert not hasattr(context_bounds, "elide_heredocs"), "AA-283 holds"

    # --- 6. The documents --------------------------------------------------------------------------
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (row,) = [line for line in readme.splitlines() if line.startswith("| `AA_BOUND_CONTEXT` |")]
    assert "compact_shell_result" in row and "level" in row
    for path in ("docs/gotchas.md", "docs/architecture.md"):
        doc = (ROOT / path).read_text(encoding="utf-8")
        assert "compact_shell_result" in doc, path
        assert "level" in doc, path
