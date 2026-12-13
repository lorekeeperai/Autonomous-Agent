"""The benchmark on
AgentCore - `--backend agentcore`, the one preflight that replaces the canary, IMDS, bubblewrap and
horizon checks, the arm launcher for arms A and B, arm X through the AgentCore dispatcher, the gate on
the local Maven runner. Every test runs on fakes: no AWS, no docker, no network.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.config import AGENT_BACKEND_ENV, BACKEND_AGENTCORE, BACKEND_DOCKER
from autonomous_agent.grounding.lorekeeper import server_environment
from autonomous_agent.harness import abx_harness, harness_config
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.arm_cache import ARM_CACHE_BASELINE_ENV, describe_baseline
from autonomous_agent.harness.arm_container import DEFAULT_CONTEXT_BOUND
from autonomous_agent.harness.arm_run import RUN_META_NAME
from autonomous_agent.harness.arm_store_probe import StoreProbeVerdict, run_process
from autonomous_agent.harness.maven import LOCAL_RUNTIME
from autonomous_agent.harness.task import Task
from extensions.agentcore import efs, orchestrator_server
from extensions.agentcore import preflight as preflight_module
from extensions.agentcore.arm_launch import ArmLauncher, ArmResult
from extensions.agentcore.constants import (
    ARM_EXIT_FILE,
    ARM_LAUNCH_FILE,
    LIFETIME_MARGIN_S,
    MAX_LIFETIME_S,
    MEMORY_ID_ENV,
    SESSION_ID_MIN,
    runtime_arn_env,
)
from extensions.agentcore.preflight import PreflightVerdict, agentcore_preflight
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK, register_sample_task

ARN = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/aa_{name}-abcdefghij"
TASK = Task(id="t", title="t", prompt="do the thing", hypothesis="h")


class _Spent(Exception):
    """Raised by the stubbed `run_arms`: the pre-spend path ran to its end."""


# --- (1) the parser ---------------------------------------------------------------------------------


def test_the_server_spells_the_report_name_the_harness_writes() -> None:
    """The orchestrator server names the report itself (so the heavy harness module is imported only
    by an `abx` request); it is the harness's configured name, so the `abx` action's
    `reports/<invocation>/` path and the harness's default report cannot drift apart.
    """
    assert (
        orchestrator_server.ABX_REPORT_NAME
        == abx_benchmark.REPORT_NAME
        == harness_config.default("report_name")
    )


def test_parser_has_backend_and_runs_dir_with_docker_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(AGENT_BACKEND_ENV, raising=False)
    args = abx_benchmark.build_parser().parse_args([])
    assert args.backend == BACKEND_DOCKER and args.runs_dir is None
    args = abx_benchmark.build_parser().parse_args(
        ["--backend", "agentcore", "--runs-dir", "/mnt/aa/runs"]
    )
    assert args.backend == BACKEND_AGENTCORE and args.runs_dir == Path("/mnt/aa/runs")
    # The environment is the second source, as it is for the product.
    monkeypatch.setenv(AGENT_BACKEND_ENV, "agentcore")
    assert abx_benchmark.build_parser().parse_args([]).backend == BACKEND_AGENTCORE
    with pytest.raises(SystemExit):
        abx_benchmark.build_parser().parse_args(["--backend", "lambda"])


# --- (2) the preflight ------------------------------------------------------------------------------


class _FakeControl:
    def __init__(
        self,
        *,
        statuses: Mapping[str, str] | None = None,
        digests: Mapping[str, str] | None = None,
        memory_status: str = "ACTIVE",
    ) -> None:
        self.statuses = dict(statuses or {})
        self.digests = dict(digests or {})
        self.memory_status = memory_status
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get_agent_runtime_endpoint(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("get_agent_runtime_endpoint", kwargs))
        rid = kwargs["agentRuntimeId"]
        return {"status": self.statuses.get(rid, "READY"), "agentRuntimeVersion": "3"}

    def get_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("get_agent_runtime", kwargs))
        digest = self.digests.get(kwargs["agentRuntimeId"], "sha256:" + "0" * 64)
        return {
            "agentRuntimeArtifact": {
                "containerConfiguration": {"containerUri": f"123.dkr.ecr/aa@{digest}"}
            }
        }

    def get_memory(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("get_memory", kwargs))
        return {"memory": {"status": self.memory_status}}


def _env(**extra: str) -> dict[str, str]:
    env = {
        runtime_arn_env(r): ARN.format(name=r)
        for r in ("business", "architect", "developer", "arm", "orchestrator")
    }
    env[MEMORY_ID_ENV] = "aa_memory-abcdefghij"
    env["LOREKEEPER_S3_KB_BUCKET"] = "kb-bucket"
    env.update(extra)
    return env


def _store_probe_ok(*args: Any, **kwargs: Any) -> StoreProbeVerdict:
    return StoreProbeVerdict(ok=True, tools=("search_code",), attempts=1)


def _snapshot(root: Path, *, files: tuple[str, ...] = ("org/x/y/1.0/y-1.0.jar",)) -> str:
    """A consistent Maven snapshot under `<root>/m2`:
    `snapshot-<digest>/m2/repository/<files>`, `digest.txt` = `describe_baseline`'s digest, `current`
    -> the snapshot. Returns the digest."""
    staging = root / efs.M2_DIR / "staging"
    for name in files:
        target = staging / "m2" / "repository" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(name.encode("utf-8"))
    record = describe_baseline(staging)
    assert record is not None
    snapshot = efs.snapshot_dir(root, record.digest)
    staging.rename(snapshot)
    (snapshot / efs.DIGEST_FILE).write_text(record.digest + "\n", encoding="utf-8")
    current = root / efs.M2_DIR / efs.CURRENT_SNAPSHOT
    if current.is_symlink():
        current.unlink()
    current.symlink_to(snapshot.name)
    return record.digest


def _roots(
    tmp_path: Path,
    *,
    config_present: bool = False,
    admin_present: bool = True,
    snapshot: bool = True,
) -> tuple[Path, Path, Path]:
    """The orchestrator's view: `/mnt/aa` and the writable admin mount, and no
    `/mnt/aa-config` - a present one means a third mount the platform does not allow. The
    root also holds a consistent Maven snapshot (`snapshot=False` for a root without one)."""
    root = tmp_path / "aa"
    (root / "invocations").mkdir(parents=True)
    if snapshot:
        _snapshot(root)
    config = tmp_path / "aa-config"
    if config_present:
        config.mkdir()
    admin = tmp_path / "aa-config-admin"
    if admin_present:
        admin.mkdir()
    return root, config, admin


def test_agentcore_preflight_verdicts(tmp_path: Path) -> None:
    root, config, admin = _roots(tmp_path)
    green = agentcore_preflight(
        env=_env(),
        budget_s=3600,
        max_lifetime_s=MAX_LIFETIME_S,
        control=_FakeControl(),
        root=root,
        config_root=config,
        admin_root=admin,
        store_probe=_store_probe_ok,
    )
    assert green.ok and green.refusal == ""
    assert set(green.checks) == set(preflight_module.CHECKS)
    assert all(check["ok"] for check in green.checks.values())
    assert green.checks["store"]["attempts"] == 1 and green.store_probe_note() == "ok"
    assert "agentcore preflight: ok" in green.line()
    record = green.record()
    assert record["backend"] == "agentcore" and record["ok"] is True
    # The marker is gone again; nothing was left under the config root.
    assert list((root / "invocations" / preflight_module.PREFLIGHT_MARKER_DIR).iterdir()) == []

    # The orchestrator's calling shape (`run_preflight(**facts)`): the extra facts are accepted.
    assert agentcore_preflight(
        env=_env(),
        budget_s=600,
        max_lifetime_s=MAX_LIFETIME_S,
        control=_FakeControl(),
        root=root,
        config_root=config,
        admin_root=admin,
        store_probe=_store_probe_ok,
        settings=None,
        invocation_id="aa-x",
    ).ok

    rid_dev = preflight_module.runtime_id_of(ARN.format(name="developer"))
    red = agentcore_preflight(
        env=_env(),
        budget_s=MAX_LIFETIME_S,  # over the lifetime minus the margin
        max_lifetime_s=MAX_LIFETIME_S,
        control=_FakeControl(statuses={rid_dev: "UPDATING"}, memory_status="CREATING"),
        root=root,
        config_root=_roots(tmp_path / "w", config_present=True)[1],  # a third mount: refused
        admin_root=_roots(tmp_path / "w2")[2],
        expected_digests={"business": "sha256:" + "f" * 64},
        store_probe=lambda *a, **k: StoreProbeVerdict(ok=False, reason="server died"),
    )
    assert not red.ok
    for check in ("endpoints", "config_mount", "memory", "store", "budget"):
        assert red.checks[check]["ok"] is False, check
        assert check in red.refusal
    assert red.checks["efs"]["ok"] is True
    assert "UPDATING" in red.refusal and "digest" in red.refusal.lower()
    assert str(MAX_LIFETIME_S - LIFETIME_MARGIN_S) in red.refusal
    assert red.store_probe_note() != "ok"

    # No store configured: the probe is not run and says so; no runtime ARNs: refused by name.
    env = _env()
    del env["LOREKEEPER_S3_KB_BUCKET"]
    no_store = agentcore_preflight(
        env=env,
        budget_s=60,
        max_lifetime_s=MAX_LIFETIME_S,
        control=_FakeControl(),
        root=root,
        config_root=config,
        admin_root=admin,
    )
    assert no_store.ok and no_store.store_probe_note() == "not run"
    bare = agentcore_preflight(
        env={},
        budget_s=60,
        max_lifetime_s=MAX_LIFETIME_S,
        control=_FakeControl(),
        root=root,
        config_root=config,
        admin_root=admin,
    )
    assert not bare.ok and "AA_AGENTCORE_RUNTIME_ARN" in bare.refusal
    no_admin = agentcore_preflight(
        env=_env(),
        budget_s=60,
        max_lifetime_s=MAX_LIFETIME_S,
        control=_FakeControl(),
        root=root,
        config_root=config,
        admin_root=_roots(tmp_path / "na", admin_present=False)[2],
        store_probe=_store_probe_ok,
    )
    assert not no_admin.ok and "config_mount" in no_admin.refusal
    assert "admin" in no_admin.checks["config_mount"]["detail"]

    # The seventh check, before
    # `budget` - `current` resolves to a snapshot whose `digest.txt` is its manifest's digest and,
    # when the client sent one, the expected digest; absent or mismatched refuses before any spend.
    assert preflight_module.CHECKS == (
        "endpoints",
        "efs",
        "config_mount",
        "memory",
        "store",
        "maven_snapshot",
        "budget",
        "models",
    )
    current = efs.current_snapshot(root)
    assert current is not None
    digest = (current / efs.DIGEST_FILE).read_text(encoding="utf-8").strip()
    snap = green.checks["maven_snapshot"]
    assert snap["ok"] is True and snap["digest"] == digest and digest[:12] in snap["detail"]
    assert snap["snapshot"] == str(current) and snap["current"] == str(root / "m2" / "current")
    assert "maven_snapshot: snapshot" in green.line()
    common: dict[str, Any] = {
        "env": _env(),
        "budget_s": 60,
        "max_lifetime_s": MAX_LIFETIME_S,
        "control": _FakeControl(),
        "config_root": config,
        "admin_root": admin,
        "store_probe": _store_probe_ok,
    }
    matching = agentcore_preflight(root=root, expected_m2_digest=digest, **common)
    assert matching.ok and matching.checks["maven_snapshot"]["expected_digest"] == digest
    # Absent: no `m2/current` at all - the one failed check, named.
    no_snapshot_root = _roots(tmp_path / "nosnap", snapshot=False)[0]
    absent = agentcore_preflight(root=no_snapshot_root, **common)
    assert not absent.ok and "maven_snapshot" in absent.refusal
    assert absent.checks["maven_snapshot"]["ok"] is False
    assert str(no_snapshot_root / "m2" / "current") in absent.checks["maven_snapshot"]["detail"]
    for name in ("endpoints", "efs", "config_mount", "memory", "store", "budget"):
        assert absent.checks[name]["ok"] is True, name
    # A Node corpus reads no Maven snapshot, so
    # the same root passes with the check skipped - the verdict still has the seven names.
    node = agentcore_preflight(root=no_snapshot_root, toolchain="node", **common)
    assert node.ok and set(node.checks) == set(preflight_module.CHECKS)
    assert node.checks["maven_snapshot"] == {
        "ok": True,
        "detail": "skipped: toolchain node - no Maven snapshot is read",
        "skipped": "toolchain node",
        "current": str(no_snapshot_root / "m2" / "current"),
        "expected_digest": None,
        "snapshot": None,
    }
    assert "maven_snapshot: skipped" in node.line()
    assert agentcore_preflight(root=no_snapshot_root, toolchain="maven", **common).ok is False
    # The client's digest differs: both digests in the refusal.
    other = "f" * 64
    differs = agentcore_preflight(root=root, expected_m2_digest=other, **common)
    assert not differs.ok and digest[:12] in differs.refusal and other[:12] in differs.refusal
    assert differs.checks["maven_snapshot"]["expected_digest"] == other
    # `digest.txt` disagrees with the manifest: both digests, the file named.
    tampered_root = _roots(tmp_path / "tamper")[0]
    tampered = efs.current_snapshot(tampered_root)
    assert tampered is not None
    (tampered / efs.DIGEST_FILE).write_text("0" * 64 + "\n", encoding="utf-8")
    bad = agentcore_preflight(root=tampered_root, **common)
    assert not bad.ok and efs.DIGEST_FILE in bad.checks["maven_snapshot"]["detail"]
    assert ("0" * 12) in bad.refusal and digest[:12] in bad.refusal
    # No `digest.txt`; a `current` naming a directory without `m2/repository` - the direct check.
    (tampered / efs.DIGEST_FILE).unlink()
    missing = preflight_module.check_maven_snapshot(tampered_root, None)
    assert missing["ok"] is False and efs.DIGEST_FILE in missing["detail"]
    hollow_root = tmp_path / "hollow" / "aa"
    (hollow_root / "m2" / "snapshot-x").mkdir(parents=True)
    (hollow_root / "m2" / "current").symlink_to("snapshot-x")
    hollow = preflight_module.check_maven_snapshot(hollow_root, None)
    assert hollow["ok"] is False and "repository" in hollow["detail"]
    assert efs.current_snapshot(hollow_root) is None


# --- (3) _run_task under agentcore ----------------------------------------------------------------


def _drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str, verdict: PreflightVerdict
) -> int:
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)

    def no_runtime(*args: object, **kwargs: object) -> None:
        raise AssertionError("a container runtime was looked for under the agentcore backend")

    monkeypatch.setattr(abx_benchmark, "find_container_runtime", no_runtime)
    ok = abx_harness.LorekeeperHealth(True, "ok", 10, 47, 0.1)
    monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", lambda arms, **kw: ok)
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    seen: list[dict[str, Any]] = []

    def fake_preflight(**facts: Any) -> PreflightVerdict:
        seen.append(facts)
        return verdict

    monkeypatch.setattr(abx_benchmark, "_agentcore_preflight", fake_preflight)
    for name in ("canary_preflight", "imds_preflight", "store_preflight", "credential_preflight"):
        monkeypatch.setattr(
            abx_benchmark,
            name,
            lambda *a, name=name, **k: pytest.fail(f"{name} ran under agentcore"),
        )
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    for key, value in _env().items():
        monkeypatch.setenv(key, value)

    def spent(*args: object, **kwargs: object) -> None:
        raise _Spent

    monkeypatch.setattr(abx_benchmark, "run_arms", spent)
    monkeypatch.setattr(abx_benchmark, "run_trial", lambda *a, **k: pytest.fail("a trial ran"))
    code = abx_benchmark.main(
        [
            "--arm",
            "a+x",
            "--layout",
            "mono",
            "--skip-maven",
            "--run-id",
            "t",
            "--tasks",
            register_sample_task(monkeypatch).id,
            "--corpus",
            SAMPLE_CORPUS.name,
            "--backend",
            "agentcore",
            "--runs-dir",
            str(tmp_path / "runs"),
            *extra,
        ]
    )
    if seen:
        facts = seen[0]
        assert facts["root"] == tmp_path and facts["budget_s"] > 0
    return code


def test_run_task_under_agentcore_writes_the_old_keys_plus_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    verdict = PreflightVerdict(
        ok=True,
        checks={
            name: {"ok": True, "detail": "fine", **({"attempts": 2} if name == "store" else {})}
            for name in preflight_module.CHECKS
        },
    )
    with pytest.raises(_Spent):
        _drive(tmp_path, monkeypatch, verdict=verdict)
    meta = json.loads((tmp_path / "runs" / "t" / RUN_META_NAME).read_text(encoding="utf-8"))
    assert meta["backend"] == BACKEND_AGENTCORE
    assert meta["gate_runtime"] == LOCAL_RUNTIME or meta["gate_runtime"] is None
    assert meta["imds"]["backend"] == BACKEND_AGENTCORE and meta["imds"]["ok"] is True
    assert meta["inner_sandbox"] == "not applicable: agentcore"
    assert meta["inner_sandbox_decision"] == abx_benchmark.INNER_SANDBOX_NOT_APPLICABLE
    assert meta["store_probe"] == "ok" and meta["store_probe_attempts"] == 2
    horizon = meta["credential_horizon"]
    assert horizon["backend"] == BACKEND_AGENTCORE and horizon["ok"] is True
    assert horizon["horizon_s"] == MAX_LIFETIME_S and set(horizon["demands"]) == {"a", "x"}
    assert meta["agentcore"]["ok"] is True and set(meta["agentcore"]["checks"]) == set(
        preflight_module.CHECKS
    )
    assert abx_benchmark.AGENTCORE_BACKEND_DEVIATION in meta["deviations"]
    err = capsys.readouterr().err
    assert "agentcore preflight" in err
    # The activity log carries the preflight span under its own step.
    log = (tmp_path / "runs" / "t" / "harness-activity.jsonl").read_text(encoding="utf-8")
    assert '"preflight.agentcore"' in log

    # A refused preflight returns before the run-meta write, like every refusal before it.
    refused = PreflightVerdict(
        ok=False, checks={"budget": {"ok": False, "detail": "over"}}, refusal="budget: over"
    )
    code = _drive(tmp_path / "r", monkeypatch, verdict=refused)
    assert code == abx_benchmark.EXIT_PREFLIGHT
    assert not (tmp_path / "r" / "runs" / "t" / RUN_META_NAME).exists()

    # `run_task_for_agentcore` is `_run_task` with the backend forced.
    args = abx_benchmark.build_parser().parse_args(
        ["--dry-run", "--tasks", register_sample_task(monkeypatch).id]
    )
    calls: list[str] = []

    def record_backend(a: Any, t: Any, r: Any) -> int:
        calls.append(a.backend)
        return 0

    monkeypatch.setattr(abx_benchmark, "_run_task", record_backend)
    assert abx_benchmark.run_task_for_agentcore(args, TASK, tmp_path / "r.md") == 0
    assert calls == [BACKEND_AGENTCORE]


# --- (4) the arm launcher -----------------------------------------------------------------------


class _FakeSessionClient:
    """Plays the arm runtime: `run` writes the stream and the exit file after `delay` (or never)."""

    def __init__(self, *, delay: float = 0.0, exit: bool = True, returncode: int = 0) -> None:
        self.delay = delay
        self.exit = exit
        self.returncode = returncode
        self.invokes: list[tuple[str, str, dict[str, Any]]] = []
        self.stops: list[tuple[str, str]] = []
        self.launched: dict[str, Any] | None = None

    def invoke(
        self, runtime_arn: str, session_id: str, payload: Mapping[str, Any], qualifier: str = "live"
    ) -> Mapping[str, Any]:
        self.invokes.append((runtime_arn, session_id, dict(payload)))
        if payload.get("action") == "status":
            return {"state": "running" if self.exit else "none"}
        launch_file = Path(payload["launch_file"])
        self.launched = json.loads(launch_file.read_text(encoding="utf-8"))
        if self.exit:

            def finish() -> None:
                time.sleep(self.delay)
                assert self.launched is not None
                Path(self.launched["stream_path"]).write_text(
                    '{"type":"system","subtype":"init","mcp_servers":[]}\n'
                    '{"type":"result","subtype":"success","is_error":false,"duration_ms":1,'
                    '"num_turns":1,"total_cost_usd":0.0,"usage":{"input_tokens":1,"output_tokens":1}}\n',
                    encoding="utf-8",
                )
                launch_file.with_name(ARM_EXIT_FILE).write_text(
                    json.dumps(
                        {
                            "returncode": self.returncode,
                            "status": "exited",
                            "stderr_tail": "",
                            "started_at": 1.0,
                            "finished_at": 2.0,
                        }
                    ),
                    encoding="utf-8",
                )

            threading.Thread(target=finish, daemon=True).start()
        return {"accepted": True, "launch": payload.get("launch_id")}

    def stop(self, runtime_arn: str, session_id: str, qualifier: str = "live") -> None:
        self.stops.append((runtime_arn, session_id))


def test_arm_launcher_writes_the_launch_file_and_reads_the_exit(tmp_path: Path) -> None:
    run_dir = tmp_path / "smoketest-t-25102026T1900"
    worktree = run_dir / "wt-a-1"
    worktree.mkdir(parents=True)
    client = _FakeSessionClient(delay=0.05)
    marks: list[tuple[str, str, str, dict[str, str]]] = []
    launcher = ArmLauncher(
        client,
        ARN.format(name="arm"),
        poll_s=0.01,
        status_probe_s=0.02,
        observer=lambda arm, step, phase, data: marks.append((arm, step, phase, dict(data))),
    )
    result = launcher.launch(
        run_dir=run_dir,
        arm="a",
        trial=1,
        argv=["claude", "-p", "do"],
        cwd=worktree,
        env={
            "HOME": "/home/agent",
            "AWS_ACCESS_KEY_ID": "AKIA",
            "AWS_SECRET_ACCESS_KEY": "s",
            "LANG": "C",
        },
        stream_path=run_dir / "stream-a-1.jsonl",
        timeout_s=30,
        invocation_id="aa-inv-00000000000000000000000000000000",
    )
    assert isinstance(result, ArmResult)
    assert result.status == "exited" and result.returncode == 0
    assert result.stdout_path == run_dir / "stream-a-1.jsonl" and result.stdout_path.exists()
    assert len(result.session_id) >= SESSION_ID_MIN
    launched = client.launched
    assert launched is not None
    assert launched["argv"] == ["claude", "-p", "do"] and launched["cwd"] == str(worktree)
    assert (
        "AWS_ACCESS_KEY_ID" not in launched["env"]
        and "AWS_SECRET_ACCESS_KEY" not in launched["env"]
    )
    assert launched["env"]["HOME"] == "/home/agent"
    assert launched["invocation_id"].startswith("aa-inv-") and launched["arm"] == "a"
    assert Path(launched["stream_path"]) == run_dir / "stream-a-1.jsonl"
    assert client.invokes[0][2]["action"] == "run" and client.invokes[0][2]["launch_file"].endswith(
        ARM_LAUNCH_FILE
    )
    assert client.stops == []
    assert [m[1:3] for m in marks] == [("launch", "mark"), ("session", "start"), ("session", "end")]
    assert marks[0][3]["session_id"] == result.session_id

    # A session that never writes its exit and answers `none` twice is dead; a timeout stops it.
    dead = _FakeSessionClient(exit=False)
    gone = ArmLauncher(dead, ARN.format(name="arm"), poll_s=0.01, status_probe_s=0.01).launch(
        run_dir=run_dir,
        arm="b",
        trial=1,
        argv=["claude"],
        cwd=worktree,
        env={},
        stream_path=run_dir / "stream-b-1.jsonl",
        timeout_s=30,
        invocation_id="aa-inv-1",
    )
    assert gone.status == "exited" and gone.returncode == -1 and "died" in gone.stderr_tail
    assert dead.stops  # the fresh microVM that answered `none` is stopped

    class _Hanging(_FakeSessionClient):
        def invoke(
            self,
            runtime_arn: str,
            session_id: str,
            payload: Mapping[str, Any],
            qualifier: str = "live",
        ) -> Mapping[str, Any]:
            if payload.get("action") == "status":
                return {"state": "running"}
            return super().invoke(runtime_arn, session_id, payload, qualifier)

    hanging = _Hanging(exit=False)
    clock = [0.0]

    def tick() -> float:
        clock[0] += 5.0
        return clock[0]

    late = ArmLauncher(
        hanging,
        ARN.format(name="arm"),
        clock=tick,
        sleep=lambda s: None,
        poll_s=1,
        status_probe_s=1000,
        grace_s=0,
    ).launch(
        run_dir=run_dir,
        arm="b",
        trial=2,
        argv=["claude"],
        cwd=worktree,
        env={},
        stream_path=run_dir / "stream-b-2.jsonl",
        timeout_s=10,
        invocation_id="aa-inv-2",
    )
    assert late.status == "timeout" and hanging.stops


# --- (5) run_agent_arm with a launcher ------------------------------------------------------------


class _FakeLauncher:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def launch(self, **kwargs: Any) -> ArmResult:
        self.calls.append(kwargs)
        stream = Path(kwargs["stream_path"])
        stream.parent.mkdir(parents=True, exist_ok=True)
        stream.write_text(
            '{"type":"system","subtype":"init","mcp_servers":[]}\n'
            '{"type":"result","subtype":"success","is_error":false,"duration_ms":1,'
            '"num_turns":1,"total_cost_usd":0.0,"usage":{"input_tokens":1,"output_tokens":1}}\n',
            encoding="utf-8",
        )
        return ArmResult(
            returncode=0,
            stdout_path=stream,
            status="exited",
            stderr_tail="",
            session_id="s" * 40,
            launch_file=stream.with_name("launch.json"),
            exit={"status": "exited", "returncode": 0},
        )


def test_run_agent_arm_with_a_launcher_skips_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "smoketest-t-25102026T1900"
    worktree = run_dir / "wt-a-1"
    worktree.mkdir(parents=True)
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)

    def never(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise AssertionError("docker was run")

    monkeypatch.setattr(
        abx_harness, "find_container_runtime", lambda *a, **k: pytest.fail("runtime probed")
    )
    monkeypatch.setattr(
        abx_harness, "trial_credentials", lambda *a, **k: pytest.fail("credentials frozen")
    )
    launcher = _FakeLauncher()
    metrics, status, reason = abx_harness.run_agent_arm(
        TASK,
        worktree,
        run_dir / "stream-a-1.jsonl",
        None,
        "us.anthropic.claude-fable-5-1",
        120,
        runner=never,
        env={"AWS_REGION": "eu-west-1"},
        launcher=launcher,
        invocation_id="aa-inv-0000000000000000000000000000",
    )
    assert status == "ok" and reason == ""
    assert metrics.turns == 1
    (call,) = launcher.calls
    expected = abx_harness.agent_arm_argv(
        prompt=TASK.prompt,
        worktree=worktree,
        mcp_config=None,
        model="us.anthropic.claude-fable-5-1",
        other_mcp_config=None,
        system_prompt=abx_harness.ARM_A_SYSTEM_PROMPT,
        settings_document=abx_harness.ARM_SETTINGS,
        # Every agent arm is launched with the default context bound.
        context_bound=DEFAULT_CONTEXT_BOUND,
    )
    assert call["argv"] == ["claude", *expected], "the exact argv, EFS paths as they are"
    assert call["cwd"] == worktree and call["timeout_s"] == 120
    assert call["env"]["CLAUDE_CONFIG_DIR"] == str(run_dir / "claude-config-a-1")
    assert (
        call["env"]["AWS_REGION"] == "eu-west-1" and call["env"]["CLAUDE_CODE_USE_BEDROCK"] == "1"
    )
    assert not {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"} & set(
        call["env"]
    )
    assert call["invocation_id"].startswith("aa-inv-") and call["arm"] == "a" and call["trial"] == 1
    assert (run_dir / "claude-config-a-1").is_dir()

    # The exit's shape decides the status the trial records.
    class _Timeout(_FakeLauncher):
        def launch(self, **kwargs: Any) -> ArmResult:
            result = super().launch(**kwargs)
            return dataclasses.replace(result, status="timeout", returncode=-1)

    _m, status, reason = abx_harness.run_agent_arm(
        TASK,
        worktree,
        run_dir / "stream-a-1.jsonl",
        None,
        None,
        7,
        runner=never,
        env={"AWS_REGION": "eu-west-1"},
        launcher=_Timeout(),
    )
    assert status == "timeout" and reason == "exceeded 7s"


# --- (6) run_arm_x under agentcore --------------------------------------------------------------


def test_run_arm_x_backend_agentcore_settings_and_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.harness.arm_x_pipeline_support import _lifecycle, stub_pipeline

    settings = abx_harness.arm_x_settings(
        tmp_path / "runs",
        tmp_path / "artifacts",
        {"LOREKEEPER_PYTHON": "/x", "AA_AUTHORITY_MODEL": "a", "AA_IMPLEMENTER_MODEL": "i"},
        cap_s=3600,
        contained=True,
        maven_cache_dir=tmp_path / "m2",
        backend=BACKEND_AGENTCORE,
    )
    assert settings.agent_backend == BACKEND_AGENTCORE and settings.contained_roles is True
    assert settings.maven_cache_dir == tmp_path / "m2" and settings.implement_code is True

    rec = stub_pipeline(monkeypatch)
    from autonomous_agent import cli as cli_mod

    monkeypatch.setattr(
        cli_mod, "images_preflight", lambda *a, **k: pytest.fail("images_preflight ran")
    )
    for key, value in _env().items():
        monkeypatch.setenv(key, value)
    created: list[Any] = []

    def record_argv(*a: Any, **k: Any) -> list[str]:
        created.append(k)
        return ["docker"]

    monkeypatch.setattr(abx_harness, "container_run_argv", record_argv)
    real_arm_x_settings = abx_harness.arm_x_settings
    settings_kwargs: list[dict[str, Any]] = []

    def recording_arm_x_settings(*args: Any, **kwargs: Any) -> Any:
        settings_kwargs.append(kwargs)
        return real_arm_x_settings(*args, **kwargs)

    monkeypatch.setattr(abx_harness, "arm_x_settings", recording_arm_x_settings)

    def one_trial(base: Path) -> tuple[Any, ...]:
        worktree = base / "wt-x-1"
        worktree.mkdir(parents=True)
        return abx_harness.run_arm_x(
            TASK,
            "t-x-1",
            base / "aa-runs",
            worktree,
            60,
            artifacts_dir=base / "artifacts",
            require_sandbox=True,
            sandbox_lifecycle=_lifecycle(rec, sandbox=None),
            backend=BACKEND_AGENTCORE,
            invocation_id="aa-inv-00000000000000000000000000000000",
        )

    # With a baseline set, arm X makes
    # no per-trial copy under agentcore - `cache-x-1/` is not seeded and the sessions are handed
    # `<baseline>/m2`, the snapshot in place (the orchestrator names `<root>/m2/current`).
    efs_root = tmp_path / "efs"
    _snapshot(efs_root)
    baseline = efs_root / "m2" / "current"
    monkeypatch.setenv(ARM_CACHE_BASELINE_ENV, str(baseline))
    _metrics, ledger, status, _reason, sandbox, _audit = one_trial(tmp_path / "warm")
    assert sandbox == abx_harness.SANDBOX_AGENTCORE == "agentcore"
    assert status == "ok" and created == [], "no run container under agentcore"
    assert ledger["invocation_id"] == "aa-inv-00000000000000000000000000000000"
    assert settings_kwargs[-1]["maven_cache_dir"] == baseline / "m2"
    assert settings_kwargs[-1]["backend"] == BACKEND_AGENTCORE
    assert not (tmp_path / "warm" / "cache-x-1").exists(), "no per-trial copy under agentcore"
    assert not list((tmp_path / "warm").glob("cache-*"))
    # Unset: the sessions get no cache directory (`None`), and still no copy is made.
    monkeypatch.delenv(ARM_CACHE_BASELINE_ENV, raising=False)
    _metrics, _ledger, status, _reason, sandbox, _audit = one_trial(tmp_path / "cold")
    assert status == "ok" and sandbox == abx_harness.SANDBOX_AGENTCORE
    assert settings_kwargs[-1]["maven_cache_dir"] is None
    assert not list((tmp_path / "cold").glob("cache-*"))
    assert len(rec.build_roles) == 2
    for kwargs in rec.build_roles:
        assert (
            kwargs["settings"].agent_backend == BACKEND_AGENTCORE if "settings" in kwargs else True
        )
    assert abx_harness.sandbox_provenance(settings, None) == abx_harness.SANDBOX_AGENTCORE


# --- (7) docker stays byte-identical --------------------------------------------------------------


def test_docker_backend_is_byte_identical(tmp_path: Path) -> None:
    common: dict[str, Any] = {
        "arms": ("a", "b", "x"),
        "scheduling": "concurrent",
        "layout": "mono",
        "no_sandbox": False,
        "skip_maven": False,
        "dry_run": False,
    }
    assert abx_benchmark._deviations_for(**common) == abx_benchmark._deviations_for(
        **common, backend=BACKEND_DOCKER
    )
    assert abx_benchmark.AGENTCORE_BACKEND_DEVIATION in abx_benchmark._deviations_for(
        **common, backend=BACKEND_AGENTCORE
    )
    task = SAMPLE_TASK
    corpus = SAMPLE_CORPUS
    gate = abx_harness.Gate(enabled=False)
    before, after = tmp_path / "before", tmp_path / "after"
    before.mkdir()
    after.mkdir()
    kwargs: dict[str, Any] = {
        "started_at": 1.0,
        "task": task,
        "corpus": corpus,
        "gate": gate,
        "model": None,
        "layout": "mono",
        "arms": ("a",),
        "timeouts": {"a": 1},
        "deviations": [],
    }
    abx_benchmark._write_run_meta(before, **kwargs)
    abx_benchmark._write_run_meta(after, **kwargs, backend=BACKEND_DOCKER)
    old = json.loads((before / RUN_META_NAME).read_text(encoding="utf-8"))
    new = json.loads((after / RUN_META_NAME).read_text(encoding="utf-8"))
    assert new.pop("backend") == BACKEND_DOCKER and old.pop("backend") == BACKEND_DOCKER
    assert new.pop("agentcore") is None and old.pop("agentcore") is None
    assert old == new
    env = {"LOREKEEPER_PYTHON": "/x", "AA_AUTHORITY_MODEL": "a", "AA_IMPLEMENTER_MODEL": "i"}
    plain = abx_harness.arm_x_settings(tmp_path / "r", tmp_path / "a", env, cap_s=600)
    docker = abx_harness.arm_x_settings(
        tmp_path / "r", tmp_path / "a", env, cap_s=600, backend=BACKEND_DOCKER
    )
    assert plain == docker and plain.agent_backend == BACKEND_DOCKER
    # `contained_roles` is on by default, so no handle reads `contained`; off reads `none`.
    assert abx_harness.sandbox_provenance(plain, None) == abx_harness.SANDBOX_CONTAINED
    assert (
        abx_harness.sandbox_provenance(dataclasses.replace(plain, contained_roles=False), None)
        == abx_harness.SANDBOX_NONE
    )
    # The report carries its backend row only under the AgentCore backend.
    assert "| backend |" not in abx_benchmark.backend_row(BACKEND_DOCKER)
    assert "agentcore" in abx_benchmark.backend_row(BACKEND_AGENTCORE)
    assert isinstance(argparse.Namespace(), argparse.Namespace) and isinstance((), Sequence)


ADOT_DEFAULTS = {
    "OTEL_PROPAGATORS": "baggage,xray,tracecontext",
    "OTEL_PYTHON_ID_GENERATOR": "xray",
    "OTEL_TRACES_EXPORTER": "otlp",
    "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
}


def test_store_spawn_hands_the_server_its_own_environment() -> None:
    """The preflight's bare Lorekeeper server does not inherit the session's whole environment, where
    the ADOT distro's `OTEL_PROPAGATORS` names the xray propagator the image's python3.12 lacks
    (`ValueError: Propagator xray not found`). It
    receives `server_environment(env)`: the MCP SDK default set plus `LOREKEEPER_*`/`AWS_*`."""
    env = _env(AWS_REGION="us-east-1", ANTHROPIC_API_KEY="never", **ADOT_DEFAULTS)
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def popen(argv: list[str], **kwargs: Any) -> Any:
        calls.append((argv, kwargs))
        return SimpleNamespace(pid=1)

    spawn = preflight_module.store_spawn(env, popen=popen)
    argv = ["python3.12", "-m", "lorekeeper.cli", "serve"]
    proc = spawn(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.pid == 1
    ((seen_argv, kwargs),) = calls
    assert seen_argv == argv
    assert kwargs["stdin"] is subprocess.PIPE
    assert kwargs["stdout"] is subprocess.PIPE and kwargs["stderr"] is subprocess.PIPE
    child = kwargs["env"]
    assert child == spawn.env == server_environment(env)
    assert not [k for k in child if k.startswith("OTEL_")]
    assert child["LOREKEEPER_S3_KB_BUCKET"] == "kb-bucket" and child["AWS_REGION"] == "us-east-1"
    assert "PATH" in child  # the SDK default set
    assert "ANTHROPIC_API_KEY" not in child and MEMORY_ID_ENV not in child


def test_agentcore_preflight_default_store_runner_uses_store_spawn(tmp_path: Path) -> None:
    root, config, admin = _roots(tmp_path)
    runners: list[Any] = []

    def probe(runner: Any, **kwargs: Any) -> StoreProbeVerdict:
        runners.append(runner)
        return StoreProbeVerdict(ok=True, tools=("search_code",), attempts=1)

    env = _env(**ADOT_DEFAULTS)
    common: dict[str, Any] = {
        "env": env,
        "budget_s": 600,
        "max_lifetime_s": MAX_LIFETIME_S,
        "control": _FakeControl(),
        "root": root,
        "config_root": config,
        "admin_root": admin,
        "store_probe": probe,
    }
    assert agentcore_preflight(**common).ok
    (runner,) = runners
    assert isinstance(runner, functools.partial) and runner.func is run_process
    spawn = runner.keywords["spawn"]
    assert not [k for k in spawn.env if k.startswith("OTEL_")]
    assert spawn.env["LOREKEEPER_S3_KB_BUCKET"] == "kb-bucket"
    assert preflight_module.store_runner_for(env).keywords["spawn"].env == spawn.env

    def explicit(argv: Any, **kwargs: Any) -> Any:
        raise AssertionError("not called")

    assert agentcore_preflight(**common, store_runner=explicit).ok
    assert runners[-1] is explicit


class _GroundedFakeLauncher(_FakeLauncher):
    """A launcher whose session's init event shows the Lorekeeper server connected - what a grounded
    arm's stream must carry for the harness to journal the trial `ok`."""

    def launch(self, **kwargs: Any) -> ArmResult:
        result = super().launch(**kwargs)
        Path(kwargs["stream_path"]).write_text(
            '{"type":"system","subtype":"init","mcp_servers":[{"name":"lorekeeper",'
            '"status":"connected"}]}\n'
            '{"type":"result","subtype":"success","is_error":false,"duration_ms":1,'
            '"num_turns":1,"total_cost_usd":0.0,"usage":{"input_tokens":1,"output_tokens":1}}\n',
            encoding="utf-8",
        )
        return result


def test_run_agent_arm_run_dir_keyword_places_launch_and_configs_under_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run_dir=` names the directory the launch document and the MCP config
    files go to; the worktree may live elsewhere (a local-first trial root under the work root).
    Without the keyword the run directory is `worktree.parent`."""
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    monkeypatch.setattr(
        abx_harness, "find_container_runtime", lambda *a, **k: pytest.fail("runtime probed")
    )
    monkeypatch.setattr(
        abx_harness, "trial_credentials", lambda *a, **k: pytest.fail("credentials frozen")
    )
    run_dir = tmp_path / "runs" / "aa-20261106T092924-inv"
    work_root = tmp_path / "aa-work" / run_dir.name
    worktree = work_root / "wt-b-1"
    worktree.mkdir(parents=True)
    run_dir.mkdir(parents=True)
    mcp_config = run_dir / "mcp.json"
    mcp_config.write_text("{}", encoding="utf-8")

    launcher = _GroundedFakeLauncher()
    _metrics, status, reason = abx_harness.run_agent_arm(
        TASK,
        worktree,
        run_dir / "stream-b-1.jsonl",
        mcp_config,
        "us.anthropic.claude-fable-5-1",
        120,
        env={
            "AWS_REGION": "eu-west-1",
            "LOREKEEPER_S3_KB_BUCKET": "kb-bucket",
            "LOREKEEPER_AWS_REGION": "us-east-1",
        },
        launcher=launcher,
        invocation_id="aa-inv-0000000000000000000000000000",
        run_dir=run_dir,
    )
    assert status == "ok", reason
    (call,) = launcher.calls
    assert call["run_dir"] == run_dir, "the launch file goes under the run directory"
    assert call["cwd"] == worktree, "the tree stays where the trial root is"
    assert call["env"]["CLAUDE_CONFIG_DIR"] == str(work_root / "claude-config-b-1")
    assert (run_dir / "mcp-b-1.json").is_file(), "the server document is the run directory's"
    assert not [p for p in work_root.iterdir() if p.name.startswith("mcp")]

    # Without the keyword: `worktree.parent`.
    launcher2 = _FakeLauncher()
    abx_harness.run_agent_arm(
        TASK,
        worktree,
        work_root / "stream-b-1.jsonl",
        None,
        "us.anthropic.claude-fable-5-1",
        120,
        env={"AWS_REGION": "eu-west-1"},
        launcher=launcher2,
        invocation_id="aa-inv-0000000000000000000000000000",
    )
    (call2,) = launcher2.calls
    assert call2["run_dir"] == work_root


def test_run_agent_arm_b_under_a_launcher_writes_the_ambient_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a launcher arm B's server document names no static credential - the session's
    execution role is the store identity, reached through the inherited container-credential
    variables - and the launch environment carries none either."""
    run_dir = tmp_path / "smoketest-t-26102026T1746"
    worktree = run_dir / "wt-b-1"
    worktree.mkdir(parents=True)
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    monkeypatch.setattr(
        abx_harness, "find_container_runtime", lambda *a, **k: pytest.fail("runtime probed")
    )
    monkeypatch.setattr(
        abx_harness, "trial_credentials", lambda *a, **k: pytest.fail("credentials frozen")
    )

    def never(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise AssertionError("docker was run")

    record = run_dir / "mcp.json"
    record.write_text("{}", encoding="utf-8")
    launcher = _GroundedFakeLauncher()
    _metrics, status, reason = abx_harness.run_agent_arm(
        TASK,
        worktree,
        run_dir / "stream-b-1.jsonl",
        record,
        "us.anthropic.claude-fable-5-1",
        120,
        runner=never,
        env={
            "AWS_REGION": "eu-west-1",
            "LOREKEEPER_S3_KB_BUCKET": "kb-bucket",
            "LOREKEEPER_AWS_REGION": "us-east-1",
        },
        launcher=launcher,
        invocation_id="aa-inv-0000000000000000000000000000",
    )
    assert status == "ok", reason
    (call,) = launcher.calls
    document = json.loads((run_dir / "mcp-b-1.json").read_text(encoding="utf-8"))
    server = document["mcpServers"]["lorekeeper"]
    assert server["env"] == {
        "LOREKEEPER_AWS_REGION": "us-east-1",
        "LOREKEEPER_S3_KB_BUCKET": "kb-bucket",
        "AWS_REGION": "${LOREKEEPER_AWS_REGION:-us-east-1}",
    }, "the store keys and the region fallback: no static credential expansion"
    static = {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"}
    assert not static & set(server["env"]) and not static & set(call["env"])
    assert str(run_dir / "mcp-b-1.json") in call["argv"]


def test_arm_launcher_writes_observability_detail(tmp_path: Path) -> None:
    """The launch document carries the run's detail - `detailed` unless the
    launcher was built with another word; a word outside the three is refused at construction."""
    run_dir = tmp_path / "smoketest-t-30102026T0950"
    (run_dir / "wt-a-1").mkdir(parents=True)
    kwargs: dict[str, Any] = {
        "run_dir": run_dir,
        "arm": "a",
        "trial": 1,
        "argv": ["claude"],
        "cwd": run_dir / "wt-a-1",
        "env": {},
        "stream_path": run_dir / "stream-a-1.jsonl",
        "timeout_s": 30,
        "invocation_id": "aa-30102026T0950-0123456789abcdef0123456789abcdef",
    }
    ArmLauncher(_FakeSessionClient(delay=0.01), ARN.format(name="arm"), poll_s=0.01).launch(
        **kwargs
    )
    document = (
        json.loads((run_dir / "arm-launches" / "a-1" / "arm-launch.json").read_text())
        if (run_dir / "arm-launches" / "a-1" / "arm-launch.json").exists()
        else json.loads(next(run_dir.rglob("arm-launch.json")).read_text())
    )
    assert document["observability_detail"] == "detailed"
    ArmLauncher(
        _FakeSessionClient(delay=0.01),
        ARN.format(name="arm"),
        poll_s=0.01,
        observability_detail="summary",
    ).launch(**{**kwargs, "trial": 2})
    documents = {p.parent.name: json.loads(p.read_text()) for p in run_dir.rglob("arm-launch.json")}
    assert sorted(d["observability_detail"] for d in documents.values()) == ["detailed", "summary"]
    with pytest.raises(ValueError, match="observability_detail"):
        ArmLauncher(_FakeSessionClient(), ARN.format(name="arm"), observability_detail="verbose")
