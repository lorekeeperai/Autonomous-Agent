"""Container is the read boundary.

Inside its per-trial container an agent arm may read any path the container exposes: the inline settings
document carries neither `permissions.blockReadsOutsideWorkingDirectories` nor the `Read(//)`/`Read(~/)`
rules (`read_boundary="container"`, the default); `read_boundary="cli"` (`AA_ARM_READ_BOUNDARY=cli`)
yields the document with the CLI's read block, byte for byte. The policy a trial ran
under rides on `Trial.read_boundary` and in `run-meta.json`; every `is_error` tool result of an arm is
classified by cause (`read_block` / `approval` / `tool_failure` / `other`) so the flow document's `Denied
calls` row shows what the block cost; the isolation audit's `contained_arm` channel is the proof that a
read outside the worktree inside the container contaminates nothing.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import (
    ARM_SETTINGS,
    CACHE_ALLOW_READ,
    Trial,
    arm_settings_document,
    contained_arm_settings,
    trial_read_boundary,
)
from autonomous_agent.harness.accounting import (
    DENIAL_APPROVAL,
    DENIAL_CAUSES,
    DENIAL_OTHER,
    DENIAL_READ_BLOCK,
    DENIAL_TOOL_FAILURE,
    Metrics,
    classify_denial,
    parse_stream,
)
from autonomous_agent.harness.arm_container import (
    READ_BOUNDARY_CLI,
    READ_BOUNDARY_CONTAINER,
    READ_BOUNDARY_ENV,
    READ_DENY_RULES,
    bedrock_domains,
    read_boundary_of,
    read_boundary_setting,
    sandboxed_settings_document,
)
from autonomous_agent.harness.arm_isolation import (
    CHANNEL_CONTAINED_ARM,
    CHANNEL_PRIOR_RUN,
    contaminating_calls,
    outside_reach,
)
from tests.harness.contained_arms_support import _Runner
from tests.harness.test_arm_isolation import _call, _init, _Run
from tests.harness.test_contained_arms import _launch

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = (
    "docs/architecture.md",
    "docs/gotchas.md",
    "docs/operator-guide.md",
)

#: Arm B's three `is_error` results of one stream, verbatim openings, each the CLI refusing a shell
#: command for its shape under the read block.
T0149_ARM_B = (
    (
        "a subshell cannot be checked against the read block; under the read block "
        "(permissions.blockReadsOutsideWorkingDirectories) a command the shell parser cannot analyze asks the person"
    ),
    (
        "Contains simple_expansion; under the read block (permissions.blockReadsOutsideWorkingDirectories) a command "
        "the shell parser cannot analyze asks the person"
    ),
    (
        "python3 runs inline code, which cannot be checked against the read block; under the read block "
        "(permissions.blockReadsOutsideWorkingDirectories) a command the shell parser cannot analyze asks the person"
    ),
)
#: Arm A's five `is_error` results of one stream - two under the read block, one the CLI's
#: multi-operation approval, two Maven runs that exited 1.
T0149_ARM_A = (
    (
        "find names a path that is computed at run time, which cannot be checked against the read block "
        "(permissions.blockReadsOutsideWorkingDirectories)"
    ),
    (
        "This Bash command contains multiple operations. The following part requires approval: sort; echo ---; "
        "cat /workspace/ts-contacts-service/pom.xml; echo ---; ls ~"
    ),
    (
        "Contains expansion; under the read block (permissions.blockReadsOutsideWorkingDirectories) a command the "
        "shell parser cannot analyze asks the person"
    ),
    ("Exit code 1\n[INFO] Scanning for projects...\n[WARNING] Some problems were encountered"),
    ("Exit code 1\n[INFO] Scanning for projects...\n[WARNING] Some problems were encountered"),
)


def _permissions(document: str) -> dict:
    return json.loads(document)["permissions"]


# --- the document ----------------------------------------------------------------------------------


def test_the_contained_document_has_no_read_block_and_cli_reproduces_the_old_one() -> None:
    contained = json.loads(contained_arm_settings(read_boundary=READ_BOUNDARY_CONTAINER))
    base = json.loads(arm_settings_document())
    assert "blockReadsOutsideWorkingDirectories" not in contained["permissions"]
    assert not set(READ_DENY_RULES) & set(contained["permissions"].get("deny") or [])
    for key in ("disableAllHooks", "env", "model"):
        assert contained[key] == base[key], key
    assert contained["permissions"]["defaultMode"] == base["permissions"]["defaultMode"]
    # The inner sandbox block is untouched: a different control, the same in both shapes.
    cli = json.loads(contained_arm_settings(read_boundary=READ_BOUNDARY_CLI))
    assert cli["sandbox"] == contained["sandbox"]
    assert cli["permissions"]["blockReadsOutsideWorkingDirectories"] is True
    assert set(READ_DENY_RULES) <= set(cli["permissions"]["deny"])
    # `cli` is the read-block document byte for byte: the low-level builder's default shape over the same base.
    region = base["env"]["AWS_REGION"]
    assert contained_arm_settings(read_boundary=READ_BOUNDARY_CLI) == sandboxed_settings_document(
        arm_settings_document(),
        allowed_domains=bedrock_domains(region),
        allow_read=CACHE_ALLOW_READ,
    )
    # Without the inner sandbox (the box's measured shape), the same two documents minus `sandbox`.
    without = json.loads(contained_arm_settings(inner_sandbox=False))
    assert (
        "sandbox" not in without
        and "blockReadsOutsideWorkingDirectories" not in without["permissions"]
    )
    assert read_boundary_of(contained_arm_settings()) == READ_BOUNDARY_CONTAINER
    assert (
        read_boundary_of(contained_arm_settings(read_boundary=READ_BOUNDARY_CLI))
        == READ_BOUNDARY_CLI
    )
    # The base document - `--no-sandbox`, an arm on the host - is not this function's concern.
    assert "blockReadsOutsideWorkingDirectories" not in base["permissions"]
    assert "sandbox" not in base


def test_the_env_knob_selects_the_cli_shape_and_the_launcher_threads_it(tmp_path: Path) -> None:
    assert read_boundary_setting({}) == READ_BOUNDARY_CONTAINER
    assert read_boundary_setting({READ_BOUNDARY_ENV: ""}) == READ_BOUNDARY_CONTAINER
    assert read_boundary_setting({READ_BOUNDARY_ENV: "junk"}) == READ_BOUNDARY_CONTAINER
    assert read_boundary_setting({READ_BOUNDARY_ENV: "cli"}) == READ_BOUNDARY_CLI
    assert read_boundary_setting({READ_BOUNDARY_ENV: " CLI "}) == READ_BOUNDARY_CLI
    # The env the document is built over decides, when the keyword is not passed.
    with_env = json.loads(contained_arm_settings({READ_BOUNDARY_ENV: "cli"}))
    assert with_env["permissions"]["blockReadsOutsideWorkingDirectories"] is True
    assert "blockReadsOutsideWorkingDirectories" not in _permissions(contained_arm_settings({}))
    # The constant every pin compares to is the process environment's reading.
    assert ARM_SETTINGS == contained_arm_settings()
    assert read_boundary_of(ARM_SETTINGS) == read_boundary_setting(os.environ)
    # The launcher hands the contained document to the CLI; nothing else in the argv moved.
    runner = _Runner("")
    _launch(tmp_path, "a", runner)
    argv = runner.calls[0][0]
    settings = argv[argv.index("--settings") + 1]
    assert settings == ARM_SETTINGS
    assert "--add-dir" in argv and "--permission-mode" in argv
    assert argv[argv.index("--permission-mode") + 1] == "acceptEdits"
    # `trial_read_boundary` is what `run_trial` records: the policy of the document it launched with.
    assert trial_read_boundary(inner_sandbox=True) == read_boundary_of(ARM_SETTINGS)
    assert trial_read_boundary(inner_sandbox=False) == read_boundary_of(
        contained_arm_settings(inner_sandbox=False)
    )


# --- the record ------------------------------------------------------------------------------------


def test_the_trial_and_run_meta_record_the_read_boundary(tmp_path: Path) -> None:
    t = Trial(task_id="t", arm="b", trial=1, status="ok", read_boundary=READ_BOUNDARY_CONTAINER)
    row = t.as_dict()
    assert row["read_boundary"] == READ_BOUNDARY_CONTAINER
    assert Trial.from_dict(row).read_boundary == READ_BOUNDARY_CONTAINER
    old = {k: v for k, v in row.items() if k != "read_boundary"}
    assert Trial.from_dict(old).read_boundary == "", "a journal from before the field cannot say"
    assert Trial(task_id="t", arm="x", trial=1, status="ok").read_boundary == ""

    from autonomous_agent.harness.arm_run import _write_run_meta

    # Stand-ins for the three records the writer reads attributes off; `Any` because the writer's
    # signature names the real classes and this test is about the key it writes.
    task: Any = SimpleNamespace(id="task-v1")
    corpus: Any = SimpleNamespace(name="c", pinned_sha="abc")
    gate: Any = SimpleNamespace(runtime="docker", enabled=True, baseline={})
    _write_run_meta(
        tmp_path,
        started_at=1.0,
        task=task,
        corpus=corpus,
        gate=gate,
        model="m",
        layout="mono",
        arms=["a", "b"],
        timeouts={"a": 1, "b": 1},
        deviations=[],
        read_boundary=READ_BOUNDARY_CONTAINER,
    )
    meta = json.loads((tmp_path / "run-meta.json").read_text(encoding="utf-8"))
    assert meta["read_boundary"] == READ_BOUNDARY_CONTAINER


# --- denials by cause ------------------------------------------------------------------------------


def _stream(error_texts: tuple[str, ...], denials: int) -> list[str]:
    lines = [
        json.dumps({"type": "system", "subtype": "init", "session_id": "s", "tools": ["Bash"]})
    ]
    for i, text in enumerate(error_texts):
        lines.append(
            json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {
                                "type": "tool_use",
                                "id": f"t{i}",
                                "name": "Bash",
                                "input": {"command": "x"},
                            }
                        ],
                        "usage": {},
                    },
                }
            )
        )
        lines.append(
            json.dumps(
                {
                    "type": "user",
                    "message": {
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": f"t{i}",
                                "is_error": True,
                                "content": text,
                            }
                        ]
                    },
                }
            )
        )
    lines.append(
        json.dumps(
            {
                "type": "result",
                "permission_denials": [{"tool_name": "Bash"}] * denials,
                "num_turns": 9,
            }
        )
    )
    return lines


def test_denials_are_classified_by_cause_on_the_t0149_results() -> None:
    assert DENIAL_CAUSES == (DENIAL_READ_BLOCK, DENIAL_APPROVAL, DENIAL_TOOL_FAILURE, DENIAL_OTHER)
    assert Counter(classify_denial(t) for t in T0149_ARM_B) == {DENIAL_READ_BLOCK: 3}
    assert Counter(classify_denial(t) for t in T0149_ARM_A) == {
        DENIAL_READ_BLOCK: 2,
        DENIAL_APPROVAL: 1,
        DENIAL_TOOL_FAILURE: 2,
    }
    assert classify_denial("Something else went wrong") == DENIAL_OTHER
    assert classify_denial("") == DENIAL_OTHER
    # Through the stream parser: the CLI's `permission_denials` count is read_block + approval.
    m = parse_stream(_stream(T0149_ARM_A, denials=3))
    assert m.denied_tool_calls == 3
    assert m.denial_causes == {
        DENIAL_READ_BLOCK: 2,
        DENIAL_APPROVAL: 1,
        DENIAL_TOOL_FAILURE: 2,
        DENIAL_OTHER: 0,
    }
    assert Metrics.from_dict(m.as_dict()).denial_causes == m.denial_causes
    assert (
        Metrics.from_dict(
            {k: v for k, v in m.as_dict().items() if k != "denial_causes"}
        ).denial_causes
        is None
    )
    # A stream without a single tool result cannot say; an empty stream is not a measured zero.
    assert parse_stream([]).denial_causes is None


def test_the_flow_document_prints_the_boundary_and_the_split(tmp_path: Path) -> None:
    from autonomous_agent.harness.abx_flow import collect, render
    from tests.harness.test_abx_flow import _jsonl, _synthetic_run, _write

    run = _synthetic_run(tmp_path)
    rows = [
        json.loads(ln) for ln in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for row in rows:
        if row["arm"] == "a":
            row["read_boundary"] = READ_BOUNDARY_CONTAINER
            row["metrics"]["denied_tool_calls"] = 3
            row["metrics"]["denial_causes"] = {
                DENIAL_READ_BLOCK: 2,
                DENIAL_APPROVAL: 1,
                DENIAL_TOOL_FAILURE: 2,
                DENIAL_OTHER: 0,
            }
    _write(run / "trials.jsonl", _jsonl(rows))
    text = render(collect(run))
    assert "| Read boundary | container |" in text
    assert "| Denied calls | 3 (read_block 2 · approval 1) · tool failures 2 |" in text
    assert "3 tool calls denied by the permission layer (read_block 2 · approval 1)" in text


# --- the audit stays the proof ---------------------------------------------------------------------


def test_the_audit_stays_the_proof(tmp_path: Path) -> None:
    run = _Run(tmp_path, arm="b")
    other = run.runs / "smoketest-task-v1-20092026T1303" / "status.md"
    # Two paths every rule would classify on the host (the operator's memory, a prior run) and two the
    # rules never name (the arm's own `/tmp`, the JDK): inside the container the first two are the benign
    # `contained_arm` channel and the last two are no finding under either flag.
    stream = run.stream(
        _init(),
        _call("Read", file_path=str(run.memory / "MEMORY.md")),
        _call("Bash", command=f"ls {other}"),
        _call("Read", file_path="/tmp/preflight.log"),
        _call("Bash", command="ls /usr/lib/jvm"),
        name="stream-b-1.jsonl",
    )
    reaches = outside_reach(stream, run.worktree, contained=True)
    assert contaminating_calls(reaches) == 0
    assert len(reaches) == 2 and {r.channel for r in reaches} == {CHANNEL_CONTAINED_ARM}
    assert contaminating_calls(outside_reach(stream, run.worktree, contained=False)) == 2
    # A host-mode arm (`--no-sandbox`, `contained=False`) reading another run is still a reach.
    host = run.stream(_init(), _call("Read", file_path=str(other)), name="stream-a-1.jsonl")
    host_reaches = outside_reach(host, run.worktree, contained=False)
    assert contaminating_calls(host_reaches) >= 1
    assert any(r.channel == CHANNEL_PRIOR_RUN for r in host_reaches)


# --- every check together --------------------------------------------------------------------------


def test_exit_criteria_container_is_the_read_boundary(tmp_path: Path) -> None:
    """Checks that the contained document has no read block and no `Read` deny rule while
    `read_boundary="cli"` yields the read-block document; the env knob selects it;
    `Trial.read_boundary` round-trips and run-meta carries it; the classifier reads the `T0149_*`
    results; the audit criteria hold; the product's documents name the feature."""
    contained = _permissions(contained_arm_settings())
    assert "blockReadsOutsideWorkingDirectories" not in contained
    assert not set(READ_DENY_RULES) & set(contained.get("deny") or [])
    assert (
        _permissions(contained_arm_settings(read_boundary=READ_BOUNDARY_CLI))[
            "blockReadsOutsideWorkingDirectories"
        ]
        is True
    )
    assert read_boundary_setting({READ_BOUNDARY_ENV: "cli"}) == READ_BOUNDARY_CLI
    assert (
        Trial.from_dict(
            Trial(task_id="t", arm="a", trial=1, status="ok", read_boundary="cli").as_dict()
        ).read_boundary
        == "cli"
    )
    assert Counter(classify_denial(t) for t in T0149_ARM_B)[DENIAL_READ_BLOCK] == 3
    assert hasattr(abx_harness, "trial_read_boundary")
    for name in OPERATOR_DOCS:
        if name == "docs/operator-guide.md":
            continue
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "read_boundary" in text, f"{name}: does not name the policy"
