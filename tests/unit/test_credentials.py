"""`autonomous_agent/credentials.py`: the
credential helpers, and `launch_credentials` - a per-launch freeze checked
against the remaining run budget. No boto3 is built here: every session is a fake.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, NamedTuple

import pytest

from autonomous_agent import credentials
from autonomous_agent.credentials import (
    REFRESH_COMMAND,
    RUN_BUDGET_ENV,
    STS_DURATION_MIN_S,
    CredentialsUnavailable,
    launch_credentials,
)
from autonomous_agent.harness import arm_credentials


def _fixture_value(*parts: str) -> str:
    """A fixed stand-in for a credential field, assembled so no literal has a secret's shape."""
    return "-".join(parts)


SECRET = _fixture_value("launch", "secret", "0a1b2c")
TOKEN = _fixture_value("launch", "token", "3d4e5f")
NOW = datetime(2026, 9, 27, 1, 0, tzinfo=UTC)


class Frozen(NamedTuple):
    access_key: str
    secret_key: str
    token: str | None


class FakeCredentials:
    def __init__(self, frozen: Frozen, expiry: datetime | None = None, *, static: bool = False):
        self._frozen = frozen
        if not static:
            self._expiry_time = expiry

    def get_frozen_credentials(self) -> Frozen:
        return self._frozen


class FakeSession:
    def __init__(self, credentials: FakeCredentials | None) -> None:
        self._credentials = credentials

    def get_credentials(self) -> FakeCredentials | None:
        return self._credentials

    def client(self, service_name: str, *, region_name: str | None = None) -> Any:
        raise AssertionError("no launch here assumes a role")


def _session(expiry: datetime | None, *, static: bool = False) -> FakeSession:
    return FakeSession(FakeCredentials(Frozen("AKIALAUNCH", SECRET, TOKEN), expiry, static=static))


def test_launch_credentials_freezes_a_long_enough_session() -> None:
    out = launch_credentials(
        {"AWS_REGION": "us-east-1"},
        remaining_s=3_600,
        label="developer[S-3].1",
        session=_session(NOW + timedelta(hours=12)),
        now=NOW,
    )
    assert out == {
        "AWS_ACCESS_KEY_ID": "AKIALAUNCH",
        "AWS_SECRET_ACCESS_KEY": SECRET,
        "AWS_SESSION_TOKEN": TOKEN,
        "AWS_REGION": "us-east-1",
    }


def test_launch_credentials_refuses_a_session_shorter_than_the_remaining_budget() -> None:
    with pytest.raises(CredentialsUnavailable) as info:
        launch_credentials(
            {"AWS_REGION": "us-east-1"},
            remaining_s=3_600,
            label="developer[S-3].1",
            session=_session(NOW + timedelta(minutes=20)),
            now=NOW,
        )
    message = str(info.value)
    assert "developer[S-3].1" in message
    assert "01:20" in message, "the expiry clock"
    assert "1:00:00" in message and "0:20:00" in message, "the budget and what is left"
    assert REFRESH_COMMAND in message and RUN_BUDGET_ENV in message
    assert SECRET not in message and TOKEN not in message


def test_a_static_session_without_expiry_is_never_short() -> None:
    out = launch_credentials(
        {"AWS_REGION": "eu-west-1"},
        remaining_s=40_000,
        label="business",
        session=_session(None, static=True),
        now=NOW,
    )
    assert out["AWS_REGION"] == "eu-west-1" and "AWS_SESSION_TOKEN" in out
    # A remaining budget below STS's floor is clamped, not refused: the check is the horizon, not STS.
    assert STS_DURATION_MIN_S == 900
    out = launch_credentials(
        {}, remaining_s=30, label="b", session=_session(NOW + timedelta(hours=1)), now=NOW
    )
    assert out["AWS_ACCESS_KEY_ID"] == "AKIALAUNCH"


def test_a_session_without_credentials_is_named_not_valued() -> None:
    with pytest.raises(CredentialsUnavailable):
        launch_credentials({}, remaining_s=60, label="b", session=FakeSession(None), now=NOW)


def test_the_benchmark_path_re_exports_the_moved_module() -> None:
    assert arm_credentials is credentials, "one module object under two names"
    assert arm_credentials.trial_credentials is credentials.trial_credentials
    assert arm_credentials._default_session is credentials._default_session


# --- one predicate for the launch check and the pre-spend horizon ---------------------------------
#
# The launch check (`launch_credentials`, against the run's remaining budget) and the pre-spend
# horizon share `remaining_covers`, and `credential_horizon` takes every arm's demand and names the
# binding one. The figures below: a session with 2:23:29 left against a run budget of 2:24:47.

T1759_NOW = datetime(2026, 9, 28, 18, 0, 4, tzinfo=UTC)
T1759_EXPIRY = datetime(2026, 9, 28, 20, 23, 33, tzinfo=UTC)  # 2:23:29 after T1759_NOW
T1759_BUDGET_S = 8_687  # 2:24:47
T1759_LEFT_S = 8_609  # 2:23:29
T1759_RUN = "smoketest-contacts-limit-v2-28092026T1759"


def test_remaining_covers_is_the_predicate_of_launch_and_horizon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`remaining_covers(expiry, seconds, now)` - a static session covers everything, a session
    covers exactly its remaining whole seconds and not one more - and it is the one function both
    `launch_credentials` and `credential_horizon` call, so at the figures above both refuse a budget
    of 2:24:47 and both pass 2:23:29."""
    covers = credentials.remaining_covers
    assert covers(None, 10**9, T1759_NOW) is True
    assert covers(T1759_EXPIRY, T1759_BUDGET_S, T1759_NOW) is False
    assert covers(T1759_EXPIRY, T1759_LEFT_S, T1759_NOW) is True
    assert covers(T1759_EXPIRY, T1759_LEFT_S + 1, T1759_NOW) is False
    assert covers(T1759_NOW - timedelta(seconds=1), 0, T1759_NOW) is False, "expired covers nothing"

    for budget, expected in ((T1759_BUDGET_S, False), (T1759_LEFT_S, True)):
        verdict = credentials.credential_horizon(
            [("bedrock", "profile default", T1759_EXPIRY)], horizon_s=budget, now=T1759_NOW
        )
        assert verdict.ok is expected
        if expected:
            launch_credentials(
                {},
                remaining_s=budget,
                label="business",
                session=_session(T1759_EXPIRY),
                now=T1759_NOW,
            )
        else:
            with pytest.raises(CredentialsUnavailable) as exc:
                launch_credentials(
                    {},
                    remaining_s=budget,
                    label="business",
                    session=_session(T1759_EXPIRY),
                    now=T1759_NOW,
                )
            message = str(exc.value)
            assert "2:24:47" in message and "20:23:33Z" in message and "2:23:29" in message

    # One code path, not two agreeing ones: both call the module's `remaining_covers`.
    calls: list[tuple[datetime | None, int, datetime]] = []
    real = credentials.remaining_covers

    def spy(expiry: datetime | None, seconds: int, now: datetime) -> bool:
        calls.append((expiry, seconds, now))
        return real(expiry, seconds, now)

    monkeypatch.setattr(credentials, "remaining_covers", spy)
    launch_credentials(
        {},
        remaining_s=T1759_LEFT_S,
        label="business",
        session=_session(T1759_EXPIRY),
        now=T1759_NOW,
    )
    credentials.credential_horizon(
        [("bedrock", "profile default", T1759_EXPIRY)], horizon_s=T1759_LEFT_S, now=T1759_NOW
    )
    assert calls == [(T1759_EXPIRY, T1759_LEFT_S, T1759_NOW)] * 2


def test_credential_horizon_takes_demands_and_names_the_binding_one() -> None:
    """`demands` (label -> seconds) make the horizon their maximum; the verdict carries them
    and `binding` (the first label reaching the maximum); `line()` names every demand, the binding
    one first and marked; `record()` adds `demands` and `binding`. `horizon_s` alone carries no
    demands, no binding and the `agent-arm cap` phrase; neither, an empty
    mapping, or the two disagreeing is a `ValueError`."""
    demands = {credentials.AGENT_ARMS_DEMAND: 5_400, credentials.ARM_X_DEMAND: T1759_BUDGET_S}
    short = credentials.credential_horizon(
        [("bedrock", "profile default", T1759_EXPIRY)], demands=demands, now=T1759_NOW
    )
    assert short.horizon_s == T1759_BUDGET_S
    assert short.demands == (("agent arms", 5_400), ("arm X", T1759_BUDGET_S))
    assert short.binding == "arm X"
    assert short.ok is False and [s[0] for s in short.short] == ["bedrock"]

    long_expiry = T1759_NOW + timedelta(hours=12)
    ok = credentials.credential_horizon(
        [("bedrock", "profile default", long_expiry), ("store", "profile 'lorekeeper'", None)],
        demands=demands,
        now=T1759_NOW,
    )
    assert ok.ok is True and ok.binding == "arm X"
    assert ok.line() == (
        "frozen credentials: ok - bedrock (profile default) expires 06:00:04Z (12:00:00 left), "
        "store (profile 'lorekeeper') never expires; demands: arm X 2:24:47 (binding), "
        "agent arms 1:30:00"
    )
    record = ok.record()
    assert record["horizon_s"] == T1759_BUDGET_S
    assert record["demands"] == {"agent arms": 5_400, "arm X": T1759_BUDGET_S}
    assert record["binding"] == "arm X"
    assert set(record["sessions"]) == {"bedrock", "store"}

    # agent arms binding: the label named first in a tie is the binding one, in the given order
    agents = credentials.credential_horizon(
        [("bedrock", "profile default", long_expiry)],
        demands={credentials.AGENT_ARMS_DEMAND: 28_800, credentials.ARM_X_DEMAND: 8_700},
        now=T1759_NOW,
    )
    assert agents.horizon_s == 28_800 and agents.binding == "agent arms"
    assert agents.line().endswith("; demands: agent arms 8:00:00 (binding), arm X 2:25:00")

    # both given and agreeing is allowed; `horizon_s` alone carries no demands
    both = credentials.credential_horizon(
        [("bedrock", "profile default", long_expiry)],
        horizon_s=T1759_BUDGET_S,
        demands=demands,
        now=T1759_NOW,
    )
    assert both.horizon_s == T1759_BUDGET_S and both.binding == "arm X"
    legacy = credentials.credential_horizon(
        [("bedrock", "profile default", long_expiry)], horizon_s=28_800, now=T1759_NOW
    )
    assert legacy.demands == () and legacy.binding is None
    assert legacy.line().endswith("; agent-arm cap 8:00:00")
    assert legacy.record()["demands"] == {} and legacy.record()["binding"] is None

    with pytest.raises(ValueError, match="demands"):
        credentials.credential_horizon([("bedrock", "profile default", long_expiry)], now=T1759_NOW)
    with pytest.raises(ValueError, match="demands"):
        credentials.credential_horizon(
            [("bedrock", "profile default", long_expiry)], demands={}, now=T1759_NOW
        )
    with pytest.raises(ValueError, match="disagree"):
        credentials.credential_horizon(
            [("bedrock", "profile default", long_expiry)],
            horizon_s=5_400,
            demands=demands,
            now=T1759_NOW,
        )


def test_the_refusal_carries_the_binding_demands_remedy() -> None:
    """Arm X binding -> the product's remedy wording: the short session with its expiry and
    remaining lifetime, the run's budget as `H:MM:SS` with `AA_EXECUTION_TIMEOUT <n>`,
    the other demand named, refresh (`isengardcli credentials --nocache`) or a lower
    `AA_EXECUTION_TIMEOUT`. The agent arms binding -> the `agent-arm cap` wording, byte for byte."""
    short = credentials.credential_horizon(
        [("bedrock", "profile default", T1759_EXPIRY)],
        demands={credentials.AGENT_ARMS_DEMAND: 5_400, credentials.ARM_X_DEMAND: T1759_BUDGET_S},
        now=T1759_NOW,
    )
    text = short.refusal()
    assert text.startswith(
        "frozen credentials: REFUSED before any container started - the bedrock session "
        "(profile default) expires at 20:23:33Z, 2:23:29 from now, and arm X's contained roles "
        f"freeze the session for the run's budget of 2:24:47 ({RUN_BUDGET_ENV} {T1759_BUDGET_S}): "
    )
    assert credentials.HORIZON_ARM_X_MEASURED_RUN == T1759_RUN
    assert T1759_RUN in text and "arm X halted at $0" in text
    assert "the agent arms demand 1:30:00" in text
    assert text.endswith(
        f"Refresh the session before launching - a credential_process re-run with its no-cache "
        f"flag ({REFRESH_COMMAND}) - or lower {RUN_BUDGET_ENV} below the remaining lifetime."
    )
    assert "--agent-timeout" not in text

    alone = credentials.credential_horizon(
        [("bedrock", "profile default", T1759_EXPIRY)],
        demands={credentials.ARM_X_DEMAND: T1759_BUDGET_S},
        now=T1759_NOW,
    )
    assert "the agent arms demand" not in alone.refusal() and T1759_RUN in alone.refusal()

    t2041_expiry = datetime(2026, 9, 25, 21, 11, tzinfo=UTC)
    t2041_launch = datetime(2026, 9, 25, 20, 41, 19, tzinfo=UTC)
    sessions = [("bedrock", "profile default", t2041_expiry)]
    agents = credentials.credential_horizon(
        sessions,
        demands={credentials.AGENT_ARMS_DEMAND: 28_800, credentials.ARM_X_DEMAND: 8_700},
        now=t2041_launch,
    )
    legacy = credentials.credential_horizon(sessions, horizon_s=28_800, now=t2041_launch)
    assert agents.refusal() == legacy.refusal()
    assert "--agent-timeout 28800" in legacy.refusal()
    with pytest.raises(ValueError):
        credentials.credential_horizon(
            [("bedrock", "profile default", None)],
            demands={credentials.ARM_X_DEMAND: 8_700},
            now=T1759_NOW,
        ).refusal()
