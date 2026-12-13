"""An agent arm is launched with a context bound.

`AA_ARM_CONTEXT_BOUND` (tokens; default `DEFAULT_CONTEXT_BOUND`, `off` for none) becomes the
CLI's own `--autocompact <tokens>` on every agent arm alike - in a container and in a hosted
session - and is recorded on the trial row and in `run-meta.json`. Switched off, the launch
carries no such option.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import abx_harness, flow_facts
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Trial, agent_arm_argv, run_agent_arm
from autonomous_agent.harness.arm_container import (
    CONTEXT_BOUND_ENV,
    CONTEXT_BOUND_FLAG,
    CONTEXT_BOUND_MAX,
    CONTEXT_BOUND_MIN,
    DEFAULT_CONTEXT_BOUND,
    context_bound_refusal,
    context_bound_setting,
    context_bound_source,
)
from autonomous_agent.harness.task import Task

MODEL = "us.anthropic.claude-fable-5-2"
TASK = Task(id="t", title="t", prompt="do the thing", hypothesis="h")
CREDS = {
    "AWS_ACCESS_KEY_ID": "AKIAEXAMPLE",
    "AWS_SECRET_ACCESS_KEY": "secret",
    "AWS_SESSION_TOKEN": "token",
}
STREAM = (
    '{"type":"system","subtype":"init","mcp_servers":[]}\n'
    '{"type":"result","subtype":"success","is_error":false,"duration_ms":1,'
    '"num_turns":1,"total_cost_usd":0.0,"usage":{"input_tokens":1,"output_tokens":1}}\n'
)


# --- the setting ------------------------------------------------------------------------------


def test_the_flag_is_the_one_the_cli_documents() -> None:
    assert CONTEXT_BOUND_ENV == "AA_ARM_CONTEXT_BOUND"
    # `claude --help` of the arm image: `--autocompact <auto|tokens>  Auto-compact window size
    # (auto, or 100k-1M tokens)`.
    assert CONTEXT_BOUND_FLAG == "--autocompact"
    assert (CONTEXT_BOUND_MIN, CONTEXT_BOUND_MAX) == (100_000, 1_000_000)
    assert CONTEXT_BOUND_MIN <= DEFAULT_CONTEXT_BOUND <= CONTEXT_BOUND_MAX


@pytest.mark.parametrize(
    ("value", "bound"),
    [
        (None, DEFAULT_CONTEXT_BOUND),
        ("", DEFAULT_CONTEXT_BOUND),
        ("150000", 150_000),
        (" 150k ", 150_000),
        ("1000000", 1_000_000),
        ("off", None),
        ("OFF", None),
        ("0", None),
    ],
)
def test_the_setting_reads_tokens_a_default_and_off(value: str | None, bound: int | None) -> None:
    env = {} if value is None else {CONTEXT_BOUND_ENV: value}
    assert context_bound_refusal(env) == ""
    assert context_bound_setting(env) == bound


@pytest.mark.parametrize("value", ["abc", "99999", "50k", "1000001", "-1", "auto"])
def test_a_value_that_is_not_a_bound_is_refused_before_the_launch(value: str) -> None:
    refusal = context_bound_refusal({CONTEXT_BOUND_ENV: value})
    assert CONTEXT_BOUND_ENV in refusal and value in refusal
    assert "100000" in refusal and "1000000" in refusal and "off" in refusal
    with pytest.raises(ValueError, match=CONTEXT_BOUND_ENV):
        context_bound_setting({CONTEXT_BOUND_ENV: value})


def test_the_source_says_whether_the_operator_set_it() -> None:
    assert context_bound_source({}) == "default"
    assert context_bound_source({CONTEXT_BOUND_ENV: "150000"}) == CONTEXT_BOUND_ENV
    assert context_bound_source({CONTEXT_BOUND_ENV: "off"}) == CONTEXT_BOUND_ENV


# --- the argv ---------------------------------------------------------------------------------


def _argv(tmp_path: Path, **kw: Any) -> list[str]:
    return agent_arm_argv(prompt="p", worktree=tmp_path, mcp_config=None, model=MODEL, **kw)


def test_unset_leaves_the_argv_unchanged_and_a_bound_adds_one_flag(tmp_path: Path) -> None:
    plain = _argv(tmp_path)
    assert CONTEXT_BOUND_FLAG not in plain
    assert _argv(tmp_path, context_bound=None) == plain

    bounded = _argv(tmp_path, context_bound=150_000)
    at = bounded.index(CONTEXT_BOUND_FLAG)
    assert bounded[at + 1] == "150000"
    assert bounded[:at] + bounded[at + 2 :] == plain


def test_both_agent_arms_get_the_same_flag(tmp_path: Path) -> None:
    config = tmp_path / "mcp.json"
    for mcp_config in (None, config):
        argv = agent_arm_argv(
            prompt="p", worktree=tmp_path, mcp_config=mcp_config, model=MODEL, context_bound=200_000
        )
        assert argv[argv.index(CONTEXT_BOUND_FLAG) + 1] == "200000"


# --- the launch -------------------------------------------------------------------------------


class _Runner:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        return processes.completed(list(argv), 0, stdout=STREAM, stderr="")


def _contained(tmp_path: Path, env: dict[str, str]) -> list[str]:
    run_dir = tmp_path / "benchmark-t-01012026T0000"
    worktree = run_dir / "wt-a-1"
    worktree.mkdir(parents=True)
    runner = _Runner()
    run_agent_arm(
        TASK,
        worktree,
        run_dir / "stream-a-1.jsonl",
        None,
        MODEL,
        5,
        runtime="/usr/bin/docker",
        image="aa-arm:test",
        runner=runner,
        credentials=CREDS,
        env={"AWS_REGION": "eu-west-1", **env},
    )
    return runner.calls[0]


def test_the_contained_launch_carries_the_default_bound(tmp_path: Path) -> None:
    argv = _contained(tmp_path, {})
    assert argv[argv.index(CONTEXT_BOUND_FLAG) + 1] == str(DEFAULT_CONTEXT_BOUND)


def test_the_contained_launch_carries_the_operators_bound(tmp_path: Path) -> None:
    argv = _contained(tmp_path, {CONTEXT_BOUND_ENV: "150000"})
    assert argv[argv.index(CONTEXT_BOUND_FLAG) + 1] == "150000"


def test_off_is_the_launch_every_earlier_run_had(tmp_path: Path) -> None:
    assert CONTEXT_BOUND_FLAG not in _contained(tmp_path, {CONTEXT_BOUND_ENV: "off"})


class _Launcher:
    """The hosted backend's arm launcher: records the argv the harness hands the arm session."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def launch(self, **kwargs: Any) -> Any:
        from extensions.agentcore.arm_launch import ArmResult

        self.calls.append(kwargs)
        stream = Path(kwargs["stream_path"])
        stream.parent.mkdir(parents=True, exist_ok=True)
        stream.write_text(STREAM, encoding="utf-8")
        return ArmResult(
            returncode=0,
            stdout_path=stream,
            status="exited",
            stderr_tail="",
            session_id="s" * 40,
            launch_file=stream.with_name("launch.json"),
            exit={"status": "exited", "returncode": 0},
        )


def test_the_hosted_launch_carries_the_bound_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "benchmark-t-01012026T0000"
    worktree = run_dir / "wt-a-1"
    worktree.mkdir(parents=True)
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    launcher = _Launcher()
    run_agent_arm(
        TASK,
        worktree,
        run_dir / "stream-a-1.jsonl",
        None,
        MODEL,
        120,
        env={"AWS_REGION": "eu-west-1", CONTEXT_BOUND_ENV: "150000"},
        launcher=launcher,
        invocation_id="aa-inv-0000000000000000000000000000",
    )
    argv = [str(part) for part in launcher.calls[0]["argv"]]
    assert argv[argv.index(CONTEXT_BOUND_FLAG) + 1] == "150000"


def test_an_overrides_document_may_carry_the_setting() -> None:
    """The hosted orchestrator applies an invocation's `env` overrides to its process environment,
    which is the one `run_agent_arm` reads: the key must pass the overrides' own check."""
    from extensions.agentcore import overrides

    assert overrides._ENV_KEY.match(CONTEXT_BOUND_ENV)
    assert CONTEXT_BOUND_ENV not in overrides.REFUSED_ENV_KEYS


def test_the_harness_option_wins_over_the_variable_and_is_checked() -> None:
    """`--agent-context-bound` is the setting as a harness option: the form a hosted invocation's
    `harness` overrides carry (the schema lists every option of the parser by its `dest`)."""
    from extensions.agentcore import overrides

    parser = abx_benchmark.build_parser()
    assert parser.get_default("agent_context_bound") is None
    assert "agent_context_bound" in overrides.harness_shapes(parser)

    environ = {CONTEXT_BOUND_ENV: "300000"}
    assert abx_benchmark.apply_context_bound_flag(None, environ) == ""
    assert context_bound_setting(environ) == 300_000
    assert abx_benchmark.apply_context_bound_flag("150k", environ) == ""
    assert context_bound_setting(environ) == 150_000
    assert abx_benchmark.apply_context_bound_flag("off", environ) == ""
    assert context_bound_setting(environ) is None
    assert context_bound_source(environ) == "--agent-context-bound"
    assert CONTEXT_BOUND_ENV in abx_benchmark.apply_context_bound_flag("12", environ)
    # A later run of the same process without the option reads the operator's own value again.
    assert abx_benchmark.apply_context_bound_flag(None, environ) == ""
    assert environ == {CONTEXT_BOUND_ENV: "300000"}
    bare: dict[str, str] = {}
    abx_benchmark.apply_context_bound_flag("150000", bare)
    abx_benchmark.apply_context_bound_flag(None, bare)
    assert bare == {}
    source = Path(abx_benchmark.__file__).read_text(encoding="utf-8")
    assert "apply_context_bound_flag(" in source.split("def _run_task(", 1)[1]


# --- the record -------------------------------------------------------------------------------


def test_the_trial_row_carries_the_bound() -> None:
    trial = Trial(task_id="t", arm="b", trial=1, status="ok")
    assert trial.context_bound is None
    trial.context_bound = 200_000
    row = trial.as_dict()
    assert row["context_bound"] == 200_000
    assert Trial.from_dict(json.loads(json.dumps(row))).context_bound == 200_000
    # A journal without the field loads as "not recorded".
    row.pop("context_bound")
    assert Trial.from_dict(row).context_bound is None


def test_the_trial_loops_record_what_the_launch_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CONTEXT_BOUND_ENV, "150000")
    assert abx_harness.trial_context_bound() == 150_000
    monkeypatch.setenv(CONTEXT_BOUND_ENV, "off")
    assert abx_harness.trial_context_bound() is None
    monkeypatch.delenv(CONTEXT_BOUND_ENV)
    assert abx_harness.trial_context_bound() == DEFAULT_CONTEXT_BOUND
    source = Path(abx_harness.__file__).read_text(encoding="utf-8")
    # Both trial loops (one tree, many repositories) set the row beside the read boundary.
    assert source.count("t.context_bound = trial_context_bound()") == 2


def test_run_meta_names_the_bound_and_its_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CONTEXT_BOUND_ENV, raising=False)
    assert abx_benchmark.context_bound_record(None) == {
        "context_bound": DEFAULT_CONTEXT_BOUND,
        "context_bound_source": "default",
        "context_bound_flag": CONTEXT_BOUND_FLAG,
    }
    assert abx_benchmark.context_bound_record({CONTEXT_BOUND_ENV: "off"}) == {
        "context_bound": None,
        "context_bound_source": CONTEXT_BOUND_ENV,
        "context_bound_flag": CONTEXT_BOUND_FLAG,
    }
    source = Path(abx_benchmark.__file__).read_text(encoding="utf-8")
    assert "**context_bound_record(os.environ)" in source


def test_the_dump_reads_the_bound_from_the_meta_and_the_row(tmp_path: Path) -> None:
    run = tmp_path / "benchmark-t-01012026T0000"
    run.mkdir()
    (run / "run-meta.json").write_text(
        json.dumps({"task": "t", "context_bound": 150_000, "context_bound_source": "default"}),
        encoding="utf-8",
    )
    (run / "trials.jsonl").write_text(
        json.dumps({"task_id": "t", "arm": "a", "trial": 1, "context_bound": 150_000}) + "\n",
        encoding="utf-8",
    )
    facts = flow_facts.collect(run)
    assert facts["meta"]["context_bound"] == 150_000
    assert facts["meta"]["context_bound_source"] == "default"
    assert facts["arms"]["a"]["context_bound"] == 150_000
