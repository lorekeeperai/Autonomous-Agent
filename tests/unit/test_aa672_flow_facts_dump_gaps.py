"""Four fields of the facts dump.

`search_code_scope` per group (a role with its researchers, segments and children), `rule` on each
refused event, a per-event tool-error list, and `model_probe` / the runtime versions / the arm CLI
verdict of `run-meta.json` in `meta`. A record without a field reads `not_applicable` with its
reason, never a bare null.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness.flow_facts import _meta, _trace, search_code_scope_by_group


def _attempt(role: str, tool: str, **args: Any) -> dict[str, Any]:
    return {"node": "tool", "phase": "attempt", "role": role, "tool": tool, "args": args}


def _write(path: Path, events: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


# --- search_code_scope per group ------------------------------------------------------------------------


def test_search_code_scope_is_summed_per_group(tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl"
    scoped = {"space_ids": ["space-one"]}
    _write(
        trace,
        [
            _attempt("architect_design", "search_code", query="a", **scoped),
            _attempt("architect_design[research-1.1]", "search_code", query="b"),
            _attempt("architect_design[research-2.1]", "search_code", query="c", **scoped),
            _attempt("architect_design[segment-1]", "search_code", query="d"),
            _attempt("developer[S-1]", "search_code", query="e", **scoped),
            _attempt("developer[S-2]", "search_code", query="f", **scoped),
            _attempt("developer[S-2]", "get_component", component_id="x"),
            _attempt("developer[integration]", "search_code", query="g"),
            _attempt("business", "list_repositories"),
        ],
    )
    groups = search_code_scope_by_group(trace)
    architect = groups["architect_design"]
    # No `search_scope`/`defaulted` event here, so `defaulted` is 0.
    assert architect["role"] == {
        "agents": 1,
        "calls": 1,
        "scoped": 1,
        "defaulted": 0,
        "scope": "scoped 1 of 1",
    }
    assert architect["researchers"] == {
        "agents": 2,
        "calls": 2,
        "scoped": 1,
        "defaulted": 0,
        "scope": "scoped 1 of 2",
    }
    assert architect["segments"]["scope"] == "scoped 0 of 1"
    assert architect["total"] == {
        "agents": 4,
        "calls": 4,
        "scoped": 2,
        "defaulted": 0,
        "scope": "scoped 2 of 4",
    }
    developer = groups["developer"]
    assert developer["children"] == {
        "agents": 2,
        "calls": 2,
        "scoped": 2,
        "defaulted": 0,
        "scope": "scoped 2 of 2",
    }
    assert developer["other"]["scope"] == "scoped 0 of 1"
    assert developer["total"]["scope"] == "scoped 2 of 3"
    assert groups["business"]["total"] == {
        "agents": 1,
        "calls": 0,
        "scoped": 0,
        "defaulted": 0,
        "scope": "scoped 0 of 0",
    }


def test_a_trace_without_attempts_says_why(tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl"
    _write(trace, [{"node": "model", "phase": "call", "role": "business"}])
    assert search_code_scope_by_group(trace) == {
        "not_applicable": "the trace holds no tool/attempt event: nothing records a call's arguments"
    }
    assert search_code_scope_by_group(tmp_path / "absent.jsonl") is None


# --- rule on refused events, the tool-error list ----------------------------------------------------------


def _refusal(**extra: Any) -> dict[str, Any]:
    return {
        "node": "guardrail",
        "phase": "refused",
        "role": "developer[S-1]",
        "tool": "sandbox_shell",
        "command": "find / -name x",
        "count": 1,
        "of": 3,
        "hard": False,
        "cause": "GuardrailViolation",
        **extra,
    }


def test_each_refused_event_carries_its_rule(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    _write(x_dir / "trace.jsonl", [_refusal(rule="find", seq=4), _refusal()])
    trace = _trace(x_dir)
    assert trace is not None
    first, second = trace["refused"]["events"]
    assert first["rule"] == "find" and first["seq"] == 4
    assert second["rule"] == {
        "not_applicable": "recorded before the Guardrail's refusal event named its rule"
    }


def test_the_tool_errors_are_listed_per_event(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"

    def result(seq: int, tool: str, **extra: Any) -> dict[str, Any]:
        return {
            "node": "tool",
            "phase": "result",
            "role": "developer[S-1]",
            "seq": seq,
            "tool": tool,
            "ok": False,
            **extra,
        }

    _write(
        x_dir / "trace.jsonl",
        [
            result(1, "sandbox_shell", exit_code=2, error="boom\nsecond line\nthird"),
            result(2, "file_editor", error="  no such   file  "),
            result(3, "sandbox_shell", error="Error: SandboxTimeoutError - Execution timed out"),
            result(4, "StoryDetails"),
            {**result(5, "sandbox_shell", exit_code=0), "ok": True},
        ],
    )
    trace = _trace(x_dir)
    assert trace is not None
    errors = trace["tool_errors"]
    assert errors["count"] == 4 == len(errors["events"])
    assert errors["events"][0] == {
        "role": "developer[S-1]",
        "seq": 1,
        "tool": "sandbox_shell",
        "kind": "non_zero_exit",
        "first_line": "boom",
    }
    assert errors["events"][1]["kind"] == "file_editor"
    assert errors["events"][1]["first_line"] == "no such file"
    assert errors["events"][2]["kind"] == "timeout"
    assert errors["events"][3] == {
        "role": "developer[S-1]",
        "seq": 4,
        "tool": "StoryDetails",
        "kind": "output",
        "first_line": {"not_applicable": "the result event carries no error text"},
        # An output tool's rejection also carries its first error line.
        "first_error": {
            "not_applicable": "the rejection carries no line under the validator's heading"
        },
    }


# --- meta -----------------------------------------------------------------------------------------------


def _run_meta(tmp_path: Path, **fields: Any) -> dict[str, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "run-meta.json").write_text(
        json.dumps({"started_at": 1.0, "task": "t", **fields}), encoding="utf-8"
    )
    meta = _meta(tmp_path)
    assert meta is not None
    return meta


def test_meta_carries_the_model_probe_the_runtime_versions_and_the_arm_cli(tmp_path: Path) -> None:
    probe = {"ok": None, "error": "E", "not_applicable": "denied"}
    arm_cli = {"version": "9.9.9", "minimum": "1.0.0", "verdict": "ok", "source": "s"}
    runtimes = {
        "developer": {"runtime_id": "r-1", "status": "READY", "version": "7"},
        "arm": {"runtime_id": "r-2", "status": "READY", "version": "5"},
    }
    meta = _run_meta(
        tmp_path / "new",
        backend="agentcore",
        model_probe=probe,
        arm_cli=arm_cli,
        agentcore={"checks": {"endpoints": {"runtimes": runtimes}}},
    )
    assert meta["model_probe"] == probe
    assert meta["arm_cli"] == arm_cli
    assert meta["backend"] == "agentcore"
    assert meta["runtime_versions"] == {"arm": "5", "developer": "7"}


def test_a_run_recorded_before_a_meta_field_says_why(tmp_path: Path) -> None:
    old = _run_meta(tmp_path / "old")
    assert old["model_probe"] == {
        "not_applicable": "recorded before run-meta.json carried model_probe"
    }
    assert old["arm_cli"] == {
        "not_applicable": "recorded before run-meta.json carried arm_cli (AA-669)"
    }
    assert old["runtime_versions"] == {
        "not_applicable": "docker backend: the run launched no AgentCore runtime"
    }
    bare = _run_meta(tmp_path / "bare", backend="agentcore", model_probe="not run")
    assert bare["model_probe"] == "not run"
    assert bare["runtime_versions"] == {
        "not_applicable": "the AgentCore preflight record names no runtime versions"
    }
