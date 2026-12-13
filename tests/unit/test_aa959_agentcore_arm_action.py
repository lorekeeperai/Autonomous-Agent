"""`python -m extensions.agentcore.client arm` and the orchestrator action
behind it - an arm run from a typed prompt, through the entry the local script uses
(`autonomous_agent.harness.adhoc_arm.prepare`, then the harness's `run_task`)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import adhoc_arm, scoring
from autonomous_agent.harness import arm_run as abx_benchmark
from extensions.agentcore import client
from extensions.agentcore.constants import ACTION_ABX, ACTION_ARM, ACTIONS
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_NODE_CORPUS, register_samples
from tests.unit.test_agentcore_client import ID, FakeInvoker, _main
from tests.unit.test_agentcore_orchestrator import (
    INVOCATION_A,
    INVOCATION_B,
    _ctx,
    _join,
    _read_state,
    _server,
)

PROMPT = "Add a health endpoint\n\n  that answers 200 with the build stamp.\n"
#: The corpora these launches name: a mono Maven estate and a many-repository Node estate.
MONO = SAMPLE_CORPUS.name
POLYREPO = SAMPLE_NODE_CORPUS.name


@pytest.fixture(autouse=True)
def _sample_corpora(monkeypatch: pytest.MonkeyPatch) -> None:
    register_samples(monkeypatch)


@pytest.fixture(autouse=True)
def _process_environment_restored() -> Iterator[None]:
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)


def test_client_arm_sends_the_prompt_and_prints_the_invocation_id() -> None:
    assert ACTION_ARM == "arm" and ACTION_ARM in ACTIONS
    assert "arm" in client.FLOW_SUBCOMMANDS
    fake = FakeInvoker({"run_id": ID, "status": "accepted"})
    code, lines = _main(
        ["arm", "--arm", "B", "--prompt", PROMPT, "--corpus", MONO, "--invocation-id", ID], fake
    )
    assert code == 0
    assert lines[0] == ID, "the invocation id is printed first"
    ((payload, session_id),) = fake.calls
    assert session_id == ID
    assert payload == {
        "action": ACTION_ARM,
        "arm": "B",
        "prompt": PROMPT,
        "corpus": MONO,
        "overrides": {"harness": {"corpus": MONO}},
    }
    # The start repository and --no-gate travel; a refused start is exit 1, as for abx.
    fake = FakeInvoker({"error": "arm request refused: --prompt must not be empty"})
    code, lines = _main(
        [
            "arm",
            "--arm",
            "A+B",
            "--prompt",
            PROMPT,
            "--corpus",
            POLYREPO,
            "--start-repo",
            "auto",
            "--no-gate",
            "--invocation-id",
            ID,
        ],
        fake,
    )
    assert code == client.EXIT_REFUSED
    payload = fake.calls[0][0]
    assert payload["corpus"] == POLYREPO
    assert payload["start_repo"] == "auto"
    assert payload["no_gate"] is True
    assert "expected_m2_digest" not in payload
    # An empty prompt never leaves the box.
    fake = FakeInvoker()
    code, _ = _main(["arm", "--arm", "B", "--prompt", "  ", "--invocation-id", ID], fake)
    assert code == client.EXIT_CONFIGURATION and fake.calls == []
    # --wait polls status, as for any flow.
    fake = FakeInvoker({"run_id": ID, "status": "accepted"}, {"state": "completed"})
    code, _ = _main(
        [
            "arm",
            "--arm",
            "B",
            "--prompt",
            PROMPT,
            "--corpus",
            MONO,
            "--invocation-id",
            ID,
            "--wait",
        ],
        fake,
    )
    assert code == 0 and len(fake.payloads("status")) == 1


def test_the_orchestrator_runs_the_same_entry_as_the_local_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        calls.append({"args": args, "task": task, "report_path": report_path})
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("# arm\n", encoding="utf-8")
        return 0

    prepared: list[dict[str, Any]] = []
    real_prepare = adhoc_arm.prepare

    def spy(args: Any, **kwargs: Any) -> Any:
        prepared.append(kwargs)
        return real_prepare(args, **kwargs)

    monkeypatch.setattr(adhoc_arm, "prepare", spy)
    app, state, _ = _server(tmp_path, run_task=run_task)
    answer = app.invoke(
        {
            "action": "arm",
            "arm": "A+B",
            "prompt": PROMPT,
            "corpus": POLYREPO,
            "start_repo": "auto",
            "no_gate": True,
            "overrides": {},
        },
        _ctx(INVOCATION_A),
    )
    assert answer["status"] == "accepted", answer
    assert answer["invocation_id"] == INVOCATION_A
    _join(state, INVOCATION_A)
    assert prepared == [{"prompt": PROMPT, "start_repo": "auto", "no_gate": True}]
    (call,) = calls
    args, task = call["args"], call["task"]
    # What the orchestrator hands the harness is what the local script hands it ...
    local: list[Any] = []
    monkeypatch.setattr(abx_benchmark, "_run_task", lambda a, t, p: local.append((a, t)) or 0)
    adhoc_arm.main(
        [
            "--arm",
            "A+B",
            "--prompt",
            PROMPT,
            "--corpus",
            POLYREPO,
            "--start-repo",
            "auto",
            "--no-gate",
        ]
    )
    local_args, local_task = local[0]
    assert task == local_task and task.prompt == PROMPT
    assert isinstance(task.expect_touched, scoring.NoExpectedSet)
    assert args.adhoc == local_args.adhoc
    assert args.adhoc.start_repo == "auto", "resolved inside the orchestrator, by the harness"
    for name in ("arm", "tasks", "corpus", "skip_maven", "start_repo", "layout", "dry_run"):
        assert getattr(args, name) == getattr(local_args, name), name
    # ... on the hosted backend, under the invocation's own run id.
    assert args.backend == "agentcore"
    assert args.run_id == INVOCATION_A
    assert not str(args.run_id).startswith(abx_benchmark.RUN_ID_PREFIX)
    doc = _read_state(state.root, INVOCATION_A)
    assert doc["state"] == "completed"
    assert doc["kind"] == ACTION_ABX, "status, report, cancel and list read it as any harness flow"
    assert doc["request"]["action"] == "arm"
    assert doc["request"]["prompt"] == PROMPT
    assert doc["request"]["tasks"] == [task.id]
    # Refusals, before a flow is opened.
    for payload, word in (
        ({"action": "arm", "arm": "B", "prompt": "  "}, "prompt"),
        ({"action": "arm", "arm": "B"}, "prompt"),
        ({"action": "arm", "arm": "Q", "prompt": PROMPT}, "arm"),
        ({"action": "arm", "prompt": PROMPT}, "arm"),
        ({"action": "arm", "arm": "B", "prompt": PROMPT, "corpus": "no-such"}, "corpus"),
        ({"action": "arm", "arm": "B", "prompt": PROMPT, "start_repo": 3}, "start_repo"),
        ({"action": "arm", "arm": "B", "prompt": PROMPT, "no_gate": "yes"}, "no_gate"),
    ):
        refused = app.invoke(payload, _ctx(INVOCATION_B))
        assert refused.get("error") and refused.get("status") != "accepted", payload
        assert word in refused["error"], refused["error"]
    assert INVOCATION_B not in state.flows


def test_a_prompt_file_and_overrides_travel(tmp_path: Path) -> None:
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text(PROMPT, encoding="utf-8")
    overrides = tmp_path / "overrides.json"
    overrides.write_text(json.dumps({"harness": {"agent_timeout": 1200}}), encoding="utf-8")
    fake = FakeInvoker({"run_id": ID, "status": "accepted"})
    code, lines = _main(
        [
            "arm",
            "--arm",
            "X",
            "--prompt",
            f"@{prompt_file}",
            "--overrides",
            str(overrides),
            "--corpus",
            MONO,
            "--invocation-id",
            ID,
        ],
        fake,
    )
    assert code == 0 and lines[0] == ID
    payload = fake.calls[0][0]
    assert payload["prompt"] == PROMPT, "the file's content, verbatim"
    assert payload["overrides"]["harness"] == {"agent_timeout": 1200, "corpus": MONO}
    # ... and the orchestrator applies them to the harness namespace.
    seen: list[Any] = []
    app, state, _ = _server(tmp_path, run_task=lambda a, t, p: seen.append(a) or 0)
    answer = app.invoke(payload, _ctx(INVOCATION_A))
    assert answer["status"] == "accepted", answer
    _join(state, INVOCATION_A)
    assert seen[0].agent_timeout == 1200
    assert seen[0].arm == ("x",)
    assert seen[0].skip_maven is False, "the gate runs unless --no-gate"
    # A missing file is refused on this box.
    fake = FakeInvoker()
    code, _ = _main(
        ["arm", "--arm", "X", "--prompt", f"@{tmp_path / 'absent.md'}", "--invocation-id", ID],
        fake,
    )
    assert code == client.EXIT_CONFIGURATION and fake.calls == []
