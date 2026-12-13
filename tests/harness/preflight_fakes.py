"""Fakes for the benchmark's pre-spend probes, shared by every test that drives
`abx_benchmark.main`.

`_run_task` runs six things before any arm is paid for that reach outside the process when left
real: `find_container_runtime` (docker), `lorekeeper_health_check` (the MCP server), `canary_preflight`
(a container), `imds_preflight` (a container and `DescribeInstances`), `store_preflight` (a container
and the store's credentials) and `credential_preflight` (the box's own boto3 session, frozen and judged
against the agent-arm cap). A driver that stubs five and forgets the sixth reaches the operator's
box, and then passes or fails by how long the box's session has left.

One helper per seam, one for all six. `credential_preflight_with_fakes` hands the **real**
`credential_preflight` fake sessions through its own seams (`session=`, `session_factory=`, `now=`),
so the horizon logic is still
exercised while nothing reads the box. Not collected by pytest (no `test_` prefix). The conftest
guard (`_credentials_isolated`) is what turns a driver that forgets this module into a
deterministic refusal rather than a clock-dependent one.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import arm_credentials
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import LorekeeperHealth
from autonomous_agent.harness.arm_canary import CanaryVerdict
from autonomous_agent.harness.arm_credentials import HorizonVerdict
from tests.harness.test_arm_credentials import (
    FakeCredentials,
    FakeSession,
    FakeSessionFactory,
    Frozen,
)

#: The six pre-spend seams a driver of `abx_benchmark.main` must stub or fake.
PRE_SPEND_SEAMS: frozenset[str] = frozenset(
    {
        "canary_preflight",
        "imds_preflight",
        "store_preflight",
        "credential_preflight",
        "lorekeeper_health_check",
        "find_container_runtime",
    }
)
#: Helper name -> the seams it covers; the meta-test in `test_preflight_fakes.py` reads it.
HELPER_SEAMS: dict[str, frozenset[str]] = {
    "credential_preflight_with_fakes": frozenset({"credential_preflight"}),
    "imds_closed": frozenset({"imds_preflight"}),
    "canary_clean": frozenset({"canary_preflight"}),
    "store_answering": frozenset({"store_preflight"}),
    "health_ok": frozenset({"lorekeeper_health_check"}),
    "runtime_docker": frozenset({"find_container_runtime"}),
    "stub_pre_spend_probes": PRE_SPEND_SEAMS,
}

#: A store server's answer to `initialize` - what `arm_store_probe` reads as a live store.
STORE_INITIALIZE_RESULT_LINE = json.dumps(
    {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2024-11-05", "capabilities": {}}},
    separators=(",", ":"),
)
#: Recognisable dummies: a test asserting "not in stderr" is a real check.
FAKE_BEDROCK = Frozen(
    "ASIAFAKEBEDROCKKEYID", "fake-bedrock-secret-0a1b2c3d4e5f", "fake-bedrock-token"
)
FAKE_STORE = Frozen("ASIAFAKESTOREKEYID", "fake-store-secret-6a7b8c9d0e1f", "fake-store-token")
FAKE_STORE_IDENTITY: dict[str, str] = {
    "LOREKEEPER_AWS_ACCESS_KEY_ID": FAKE_STORE.access_key,
    "LOREKEEPER_AWS_SECRET_ACCESS_KEY": FAKE_STORE.secret_key,
    "LOREKEEPER_AWS_SESSION_TOKEN": FAKE_STORE.token or "",
}
#: Twelve hours: longer than the largest agent-arm cap the harness accepts (8 h), so a horizon
#: judged against these sessions passes whatever the cap.
DEFAULT_REMAINING_S = 12 * 3600

#: The real function, captured at import - a test module imports this helper at collection time,
#: before any monkeypatch, so the wrapper always calls the harness's own `credential_preflight`.
_REAL_CREDENTIAL_PREFLIGHT = abx_benchmark.credential_preflight


def credential_preflight_with_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    remaining_s: int = DEFAULT_REMAINING_S,
    now: datetime | None = None,
    asked: list[dict[str, Any]] | None = None,
) -> FakeSessionFactory:
    """Install a wrapper on `abx_benchmark.credential_preflight` that calls the real function with a
    fake default session and a fake profile factory, both expiring `remaining_s` after `now` (the
    clock the verdict is judged at; `None` = the real UTC clock, which then never matters because the
    fake expiry moves with it). `asked` collects every call's keywords. Returns the factory, whose
    `calls` record the profile names asked for."""
    base = now if now is not None else datetime.now(UTC)
    expiry = base + timedelta(seconds=remaining_s)
    default = FakeSession(FakeCredentials(FAKE_BEDROCK, expiry))
    factory = FakeSessionFactory(FakeSession(FakeCredentials(FAKE_STORE, expiry)))

    def with_fakes(env: Mapping[str, str], **kwargs: Any) -> HorizonVerdict:
        if asked is not None:
            asked.append(dict(kwargs))
        return _REAL_CREDENTIAL_PREFLIGHT(
            env, session=default, session_factory=factory, now=now, **kwargs
        )

    monkeypatch.setattr(abx_benchmark, "credential_preflight", with_fakes)
    return factory


def imds_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """`imds_preflight` answers a closed instance (IMDSv2 required, hop limit 1) and a container
    probe that read `401`."""
    verdict = abx_benchmark.ImdsVerdict(
        options="closed",
        http_tokens="required",
        hop_limit=1,
        profile="profile 'lorekeeper'",
        probe="answers",
        probe_status="401",
        ok=True,
        detail="",
        measured=True,
        error="",
        instance_id="i-0fixture",
        region="us-east-1",
    )
    monkeypatch.setattr(abx_benchmark, "imds_preflight", lambda *a, **k: verdict)


def canary_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    """`canary_preflight` answers a clean canary with bubblewrap unavailable, as this box reads."""
    clean = CanaryVerdict(ok=True, readable=(), unreadable=("/x",), bwrap="failed: no userns")
    monkeypatch.setattr(abx_benchmark, "canary_preflight", lambda *a, **k: clean)


def _answering_store(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return processes.completed(
        list(argv), 0, stdout=STORE_INITIALIZE_RESULT_LINE + "\n", stderr="INFO serving MCP\n"
    )


def store_answering(monkeypatch: pytest.MonkeyPatch) -> None:
    """The store probe's container answers `initialize` and the store's identity is a fixture: the
    real `store_preflight` passes without a container or a boto3 session."""

    def fixture_identity(env: Mapping[str, str], **kwargs: object) -> dict[str, str]:
        return dict(FAKE_STORE_IDENTITY)

    monkeypatch.setattr(abx_benchmark, "store_probe_runner", _answering_store)
    monkeypatch.setattr(arm_credentials, "store_credentials", fixture_identity)


def health_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    """`lorekeeper_health_check` answers a healthy server: 10 repositories, 47 tools."""
    ok = LorekeeperHealth(True, "ok", 10, 47, 0.1)
    monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", lambda arms, **kw: ok)


def runtime_docker(monkeypatch: pytest.MonkeyPatch, runtime: str | None = "docker") -> None:
    """`find_container_runtime` answers `runtime` without asking the box."""
    monkeypatch.setattr(abx_benchmark, "find_container_runtime", lambda explicit=None: runtime)


def stub_pre_spend_probes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    remaining_s: int = DEFAULT_REMAINING_S,
    runtime: str | None = "docker",
) -> None:
    """All six seams at once - the driver then chooses what to override for the step under test."""
    runtime_docker(monkeypatch, runtime)
    health_ok(monkeypatch)
    canary_clean(monkeypatch)
    imds_closed(monkeypatch)
    store_answering(monkeypatch)
    credential_preflight_with_fakes(monkeypatch, remaining_s=remaining_s)


__all__ = [
    "DEFAULT_REMAINING_S",
    "FAKE_BEDROCK",
    "FAKE_STORE",
    "FAKE_STORE_IDENTITY",
    "HELPER_SEAMS",
    "PRE_SPEND_SEAMS",
    "STORE_INITIALIZE_RESULT_LINE",
    "canary_clean",
    "credential_preflight_with_fakes",
    "health_ok",
    "imds_closed",
    "runtime_docker",
    "store_answering",
    "stub_pre_spend_probes",
]
