"""The credential horizon covers arm X, end to end.

The pre-spend horizon judges the frozen sessions against every selected arm's demand: a session that
covers the agent-arm cap but not arm X's run budget is refused before anything is spent, while the
agent arms alone pass on it. Every drive here runs on `test_abx_benchmark._horizon_drive`'s fake
sessions and the `T1759_*` figures; nothing builds a boto3 session or reads the box's clock.
"""

from __future__ import annotations

import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import credentials
from autonomous_agent.credentials import (
    AGENT_ARMS_DEMAND,
    ARM_X_DEMAND,
    HORIZON_ARM_X_MEASURED_RUN,
    REFRESH_COMMAND,
    RUN_BUDGET_ENV,
    CredentialsUnavailable,
    credential_horizon,
    launch_credentials,
    remaining_covers,
)
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import declared_execution_budget_s
from autonomous_agent.harness.arm_run import EXIT_PREFLIGHT, RUN_META_NAME, credential_demands
from tests.harness.launch_support import register_sample_task
from tests.harness.test_abx_benchmark import (
    _assert_no_horizon_secret,
    _bedrock_session,
    _horizon_drive,
    _Spent,
    _store_session,
)
from tests.harness.test_arm_credentials import (
    T1759_BUDGET_S,
    T1759_EXPIRY,
    T1759_LEFT_S,
    T1759_NOW,
    T1759_RUN,
)
from tests.unit.test_credentials import _session

ROOT = Path(__file__).resolve().parents[2]


def test_exit_criteria_credential_horizon_covers_arm_x(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    register_sample_task(monkeypatch)

    # (0) both functions are documented - read before `_horizon_drive` wraps the preflight
    for function in (abx_benchmark.credential_preflight, credentials.credential_horizon):
        assert (function.__doc__ or "").strip(), function.__name__

    # (1) one predicate: `remaining_covers` is what both `launch_credentials` and `credential_horizon`
    # apply, and at the `T1759_*` figures both refuse 2:24:47 and both pass 2:23:29
    assert remaining_covers(T1759_EXPIRY, T1759_BUDGET_S, T1759_NOW) is False
    assert remaining_covers(T1759_EXPIRY, T1759_LEFT_S, T1759_NOW) is True
    calls: list[int] = []
    real = credentials.remaining_covers

    def spy(expiry: Any, seconds: int, now: Any) -> bool:
        calls.append(seconds)
        return real(expiry, seconds, now)

    monkeypatch.setattr(credentials, "remaining_covers", spy)
    with pytest.raises(CredentialsUnavailable):
        launch_credentials(
            {},
            remaining_s=T1759_BUDGET_S,
            label="business",
            session=_session(T1759_EXPIRY),
            now=T1759_NOW,
        )
    short = credential_horizon(
        [("bedrock", "profile default", T1759_EXPIRY)],
        demands={AGENT_ARMS_DEMAND: 5_400, ARM_X_DEMAND: T1759_BUDGET_S},
        now=T1759_NOW,
    )
    assert short.ok is False and short.binding == ARM_X_DEMAND
    assert calls == [T1759_BUDGET_S, T1759_BUDGET_S]
    launch_credentials(
        {},
        remaining_s=T1759_LEFT_S,
        label="business",
        session=_session(T1759_EXPIRY),
        now=T1759_NOW,
    )
    assert credential_horizon(
        [("bedrock", "profile default", T1759_EXPIRY)],
        demands={ARM_X_DEMAND: T1759_LEFT_S},
        now=T1759_NOW,
    ).ok
    monkeypatch.setattr(credentials, "remaining_covers", real)

    # (2) a contained arm-X selection with a session shorter than AA_EXECUTION_TIMEOUT is refused
    # pre-spend, naming both figures, the variable and the refresh command; no run-meta
    runs = tmp_path / "runs"
    monkeypatch.setenv(RUN_BUDGET_ENV, str(T1759_BUDGET_S))
    monkeypatch.delenv("AA_CONTAINED_ROLES", raising=False)
    asked: list[dict[str, Any]] = []
    code = _horizon_drive(
        tmp_path,
        monkeypatch,
        arms="a+b+x",
        bedrock=_bedrock_session(T1759_EXPIRY),
        store=_store_session(T1759_NOW + timedelta(hours=12)),
        now=T1759_NOW,
        asked=asked,
    )
    err = capsys.readouterr().err
    assert code == EXIT_PREFLIGHT
    assert "frozen credentials: REFUSED before any container started" in err
    assert "2:24:47" in err and "2:23:29" in err and "20:23:33Z" in err
    assert f"{RUN_BUDGET_ENV} {T1759_BUDGET_S}" in err and REFRESH_COMMAND in err
    assert f"lower {RUN_BUDGET_ENV}" in err and T1759_RUN in err
    assert HORIZON_ARM_X_MEASURED_RUN == T1759_RUN
    assert list(runs.rglob(RUN_META_NAME)) == []
    _assert_no_horizon_secret(err)
    assert asked[0]["demands"] == {AGENT_ARMS_DEMAND: 5_400, ARM_X_DEMAND: T1759_BUDGET_S}

    # (3) the same session passes for the agent arms alone
    asked.clear()
    with pytest.raises(_Spent):
        _horizon_drive(
            tmp_path,
            monkeypatch,
            arms="a+b",
            bedrock=_bedrock_session(T1759_EXPIRY),
            store=_store_session(T1759_NOW + timedelta(hours=12)),
            now=T1759_NOW,
            asked=asked,
        )
    assert asked[0]["demands"] == {AGENT_ARMS_DEMAND: 5_400}
    assert "frozen credentials: ok" in capsys.readouterr().err

    # (4) the line and run-meta name every demand and the binding one
    asked.clear()
    with pytest.raises(_Spent):
        _horizon_drive(
            tmp_path,
            monkeypatch,
            arms="a+b+x",
            bedrock=_bedrock_session(T1759_NOW + timedelta(hours=12)),
            store=_store_session(T1759_NOW + timedelta(hours=12)),
            now=T1759_NOW,
            asked=asked,
        )
    err = capsys.readouterr().err
    assert re.search(
        r"^frozen credentials: ok - .*; demands: arm X 2:24:47 \(binding\), agent arms 1:30:00$",
        err,
        re.MULTILINE,
    )
    horizon = json.loads((runs / "t" / RUN_META_NAME).read_text(encoding="utf-8"))[
        "credential_horizon"
    ]
    assert horizon["demands"] == {"agent arms": 5_400, "arm X": T1759_BUDGET_S}
    assert horizon["binding"] == "arm X" and horizon["horizon_s"] == T1759_BUDGET_S
    assert set(horizon["sessions"]) == {"bedrock", "store"}

    # (5) --no-sandbox / AA_CONTAINED_ROLES=false demand nothing for arm X
    timeouts = {"a": 5_400, "b": 5_400, "x": 9_000}
    env = {RUN_BUDGET_ENV: str(T1759_BUDGET_S)}
    assert credential_demands(("x",), timeouts, env, contained_arm_x=False) == {}
    assert credential_demands(("x",), timeouts, env, contained_arm_x=True) == {
        ARM_X_DEMAND: declared_execution_budget_s(env, cap_s=9_000)
    }
    asked.clear()
    with pytest.raises(_Spent):
        _horizon_drive(
            tmp_path,
            monkeypatch,
            "--no-sandbox",
            arms="a+x",
            bedrock=_bedrock_session(T1759_EXPIRY),
            store=_store_session(T1759_NOW + timedelta(hours=12)),
            now=T1759_NOW,
            asked=asked,
        )
    assert asked[0]["demands"] == {AGENT_ARMS_DEMAND: 5_400}
    asked.clear()
    monkeypatch.setenv("AA_CONTAINED_ROLES", "false")
    with pytest.raises(_Spent):
        _horizon_drive(
            tmp_path,
            monkeypatch,
            arms="x",
            bedrock=_bedrock_session(T1759_EXPIRY),
            store=_store_session(T1759_NOW + timedelta(hours=12)),
            now=T1759_NOW,
            asked=asked,
        )
    assert asked == []
    capsys.readouterr()

    # (6) the two documents name the remedy; the design names the feature, the run and its date
    for doc in (
        "docs/gotchas.md",
        ".sdd/DESIGN.md",
    ):
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert RUN_BUDGET_ENV in text and REFRESH_COMMAND in text, doc
        if "docs/" in doc:
            continue  # the documents under docs/ carry the remedy only
        assert "Credential horizon covers arm X" in text, doc
        assert T1759_RUN in text, doc
        assert "28/09/2026" in text, doc
