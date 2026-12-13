"""Tests for `autonomous_agent/harness/arm_credentials.py` - one trial's AWS credentials, the store's own
frozen identity beside them, and the horizon of both: a frozen session is checked against the
agent-arm cap before a container is paid for.

Hermetic: `sts_client` and `session` are plain fake objects, so no test touches the network and boto3
is never imported by one (the module imports it lazily, only on the path a test never takes without an
injected object). Every secret in the fixtures is spelled distinctly so a leak into a message is
greppable, and the pinned key set is the one `arm_container.container_env` admits plus the region it
takes beside them.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, NamedTuple

import pytest

from autonomous_agent.harness.abx_harness import ARM_PROVIDER_ENV
from autonomous_agent.harness.arm_container import container_env
from autonomous_agent.harness.arm_credentials import (
    ARM_ROLE_ARN_ENV,
    ROLE_SESSION_NAME_MAX,
    STORE_CREDENTIAL_KEYS,
    STORE_PROFILE_ENV,
    STS_DURATION_MAX_S,
    STS_DURATION_MIN_S,
    CredentialsUnavailable,
    HorizonVerdict,
    credential_horizon,
    expiry_time,
    role_session_name,
    store_credentials,
    trial_credentials,
)


def _fixture_value(*parts: str) -> str:
    """A fixed stand-in for a credential field, assembled so no literal has a secret's shape."""
    return "-".join(parts)


ROLE_ARN = "arn:aws:iam::123456789012:role/aa-arm-trial"
STS_SECRET = _fixture_value("sts", "secret", "7f3a9c")
STS_TOKEN = _fixture_value("sts", "token", "1b2c3d")
SESSION_SECRET = _fixture_value("session", "secret", "e4f5a6")
SESSION_TOKEN = _fixture_value("session", "token", "9a8b7c")
HARNESS_SECRET = _fixture_value("harness", "env", "secret", "0d1e2f")
HARNESS_TOKEN = _fixture_value("harness", "env", "token", "3c4d5e")
#: The store's identity: a different role in a different account from the Bedrock session,
#: so its three values are spelled apart from every other fixture secret.
STORE_KEY_ID = "ASIASTOREKEY"
STORE_SECRET = _fixture_value("store", "secret", "5a6b7c")
STORE_TOKEN = _fixture_value("store", "token", "8d9e0f")
#: The store keys `abx_harness.lorekeeper_store_env` selects, as they ride beside the credentials.
STORE_KEYS = {"LOREKEEPER_S3_KB_BUCKET": "lorekeeper-kb", "LOREKEEPER_AWS_REGION": "us-east-1"}
MODEL_ID = "us.anthropic.claude-fable-5-1"
#: STS's `RoleSessionName` contract: 2 to 64 characters of `[\w+=,.@-]` (ASCII word characters).
SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9_+=,.@-]{2,64}$")


class FakeSTS:
    """Records every `assume_role` call and answers with the STS response shape."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def assume_role(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(dict(kwargs))
        return {
            "Credentials": {
                "AccessKeyId": "ASIAFAKEKEY",
                "SecretAccessKey": STS_SECRET,
                "SessionToken": STS_TOKEN,
                "Expiration": "2026-09-25T20:00:00Z",
            },
            "AssumedRoleUser": {"Arn": f"{ROLE_ARN}/session", "AssumedRoleId": "AROAFAKE:session"},
        }


class Frozen(NamedTuple):
    """The shape of botocore's `ReadOnlyCredentials`."""

    access_key: str
    secret_key: str
    token: str | None


class _Absent:
    """Marker: the fake carries no `_expiry_time` at all - botocore's static `Credentials`."""


ABSENT = _Absent()


class FakeCredentials:
    """botocore's `Credentials`: the frozen triple and - for the refreshable shape - an
    `_expiry_time` attribute, set only when `expiry` is given (`None` is botocore's *never expires*;
    `ABSENT` leaves the attribute off, as a static key pair has it)."""

    def __init__(self, frozen: Frozen, expiry: datetime | None | _Absent = ABSENT) -> None:
        self._frozen = frozen
        if not isinstance(expiry, _Absent):
            self._expiry_time = expiry

    def get_frozen_credentials(self) -> Frozen:
        return self._frozen


class FakeSession:
    """The two things the module may ask a boto3 session for: its credentials and an STS client."""

    def __init__(self, credentials: FakeCredentials | None) -> None:
        self._credentials = credentials
        self.asked = 0

    def get_credentials(self) -> FakeCredentials | None:
        self.asked += 1
        return self._credentials

    def client(self, service_name: str, *, region_name: str | None = None) -> FakeSTS:
        raise AssertionError(f"no test builds a {service_name} client from the session")


class FakeSessionFactory:
    """`boto3.session.Session` as `store_credentials` calls it: records every `profile_name`."""

    def __init__(self, session: FakeSession) -> None:
        self.session = session
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> FakeSession:
        self.calls.append(dict(kwargs))
        return self.session


def _store_session(frozen: Frozen | None) -> FakeSession:
    return FakeSession(FakeCredentials(frozen) if frozen is not None else None)


def _split(creds: dict[str, str]) -> tuple[dict[str, str], str]:
    """What the harness does with the result: the region beside the three credential keys."""
    rest = dict(creds)
    return rest, rest.pop("AWS_REGION")


def test_a_role_arn_assumes_the_role_for_the_trial() -> None:
    sts = FakeSTS()
    session = FakeSession(FakeCredentials(Frozen("AKIAHARNESS", SESSION_SECRET, SESSION_TOKEN)))
    trial = "smoketest-multi-company-v1-25092026T0516 arm a / trial 1: a name well past sixty-four"
    assert len(trial) > ROLE_SESSION_NAME_MAX

    creds = trial_credentials(
        {
            ARM_ROLE_ARN_ENV: ROLE_ARN,
            "AWS_REGION": "eu-west-1",
            "AWS_SECRET_ACCESS_KEY": HARNESS_SECRET,
        },
        session_name=trial,
        duration_s=9_000,
        sts_client=sts,
        session=session,
    )

    assert creds == {
        "AWS_ACCESS_KEY_ID": "ASIAFAKEKEY",
        "AWS_SECRET_ACCESS_KEY": STS_SECRET,
        "AWS_SESSION_TOKEN": STS_TOKEN,
        "AWS_REGION": "eu-west-1",
    }
    assert session.asked == 0, "the role wins: the harness session's own credentials are not read"
    (call,) = sts.calls
    assert set(call) == {"RoleArn", "RoleSessionName", "DurationSeconds"}
    assert call["RoleArn"] == ROLE_ARN
    assert call["DurationSeconds"] == 9_000, "the duration is passed through, not clamped"
    name = call["RoleSessionName"]
    assert SESSION_NAME_RE.fullmatch(name), name
    assert len(name) <= ROLE_SESSION_NAME_MAX == 64
    assert name.startswith("smoketest-multi-company-v1-25092026T0516-arm-a")
    assert name == role_session_name(trial), "the sanitiser is the one the call used"

    credentials, region = _split(creds)
    env = container_env(credentials=credentials, region=region, model_id=MODEL_ID)
    assert env["AWS_REGION"] == "eu-west-1" and env["AWS_SESSION_TOKEN"] == STS_TOKEN


def test_without_a_role_the_harness_sessions_frozen_credentials_are_used() -> None:
    sts = FakeSTS()
    session = FakeSession(FakeCredentials(Frozen("AKIAHARNESS", SESSION_SECRET, SESSION_TOKEN)))

    creds = trial_credentials(
        {"AWS_SECRET_ACCESS_KEY": HARNESS_SECRET, "AWS_SESSION_TOKEN": HARNESS_TOKEN},
        session_name="smoketest-a-1",
        duration_s=5_400,
        sts_client=sts,
        session=session,
    )

    assert creds == {
        "AWS_ACCESS_KEY_ID": "AKIAHARNESS",
        "AWS_SECRET_ACCESS_KEY": SESSION_SECRET,
        "AWS_SESSION_TOKEN": SESSION_TOKEN,
        "AWS_REGION": ARM_PROVIDER_ENV["AWS_REGION"],
    }, "the session is the source and the region default is the harness's"
    assert sts.calls == [] and session.asked == 1
    assert HARNESS_SECRET not in creds.values() and HARNESS_TOKEN not in creds.values()

    # Long-lived keys carry no token: the key is absent, not empty - `container_env` treats it as
    # optional. An empty `AA_ARM_ROLE_ARN` counts as unset, as `arm_image` reads its variable.
    long_lived = FakeSession(FakeCredentials(Frozen("AKIAHARNESS", SESSION_SECRET, None)))
    creds = trial_credentials(
        {ARM_ROLE_ARN_ENV: "", "AWS_REGION": "eu-west-1"},
        session_name="smoketest-b-1",
        duration_s=5_400,
        sts_client=sts,
        session=long_lived,
    )
    assert creds == {
        "AWS_ACCESS_KEY_ID": "AKIAHARNESS",
        "AWS_SECRET_ACCESS_KEY": SESSION_SECRET,
        "AWS_REGION": "eu-west-1",
    }
    assert sts.calls == [], "an empty AA_ARM_ROLE_ARN is no role"

    credentials, region = _split(creds)
    env = container_env(credentials=credentials, region=region, model_id=MODEL_ID)
    assert "AWS_SESSION_TOKEN" not in env


def test_no_credentials_is_a_named_error_without_secrets() -> None:
    sts = FakeSTS()
    session = FakeSession(None)
    env = {"AWS_SECRET_ACCESS_KEY": HARNESS_SECRET, "AWS_SESSION_TOKEN": HARNESS_TOKEN}

    with pytest.raises(CredentialsUnavailable) as excinfo:
        trial_credentials(
            env, session_name="smoketest-a-1", duration_s=5_400, sts_client=sts, session=session
        )

    err = excinfo.value
    assert isinstance(err, RuntimeError)
    text = str(err) + " " + repr(err)
    assert ARM_ROLE_ARN_ENV in text, "the message names the role variable"
    assert "session" in text, "the message names the harness session"
    for secret in (HARNESS_SECRET, HARNESS_TOKEN):
        assert secret not in text
    assert sts.calls == [] and session.asked == 1


def test_the_session_name_is_sanitised_and_the_duration_is_bounded_before_any_call() -> None:
    assert role_session_name("smoketest-a-1") == "smoketest-a-1", "a legal name is untouched"
    assert role_session_name("run T0516/a:1 é") == "run-T0516-a-1--"
    assert len(role_session_name("x" * 200)) == ROLE_SESSION_NAME_MAX
    assert SESSION_NAME_RE.fullmatch(
        role_session_name("")
    ), "an empty name still yields a legal one"
    assert SESSION_NAME_RE.fullmatch(role_session_name("/")), "so does one that sanitises away"

    sts = FakeSTS()
    session = FakeSession(None)
    for duration in (STS_DURATION_MIN_S - 1, STS_DURATION_MAX_S + 1):
        with pytest.raises(ValueError, match=r"duration_s") as excinfo:
            trial_credentials(
                {ARM_ROLE_ARN_ENV: ROLE_ARN},
                session_name="smoketest-a-1",
                duration_s=duration,
                sts_client=sts,
                session=session,
            )
        assert str(duration) in str(excinfo.value)
    assert sts.calls == [] and session.asked == 0, "refused before either source is consulted"


# --- the store's identity ----------------------------------------------------------------------


def test_store_credentials_come_from_the_named_profile() -> None:
    factory = FakeSessionFactory(_store_session(Frozen(STORE_KEY_ID, STORE_SECRET, STORE_TOKEN)))
    env = {
        STORE_PROFILE_ENV: "lorekeeper",
        "AWS_SECRET_ACCESS_KEY": HARNESS_SECRET,
        "AWS_SESSION_TOKEN": HARNESS_TOKEN,
        "AWS_REGION": "eu-west-1",
    }

    creds = store_credentials(env, session_factory=factory)

    assert STORE_PROFILE_ENV == "LOREKEEPER_AWS_PROFILE"
    assert factory.calls == [{"profile_name": "lorekeeper"}], "one session, built for the profile"
    assert factory.session.asked == 1
    assert creds == {
        "LOREKEEPER_AWS_ACCESS_KEY_ID": STORE_KEY_ID,
        "LOREKEEPER_AWS_SECRET_ACCESS_KEY": STORE_SECRET,
        "LOREKEEPER_AWS_SESSION_TOKEN": STORE_TOKEN,
    }, "the frozen triple, re-keyed under the LOREKEEPER_ prefix"
    assert set(creds) == STORE_CREDENTIAL_KEYS
    assert STORE_CREDENTIAL_KEYS == frozenset(
        {
            "LOREKEEPER_AWS_ACCESS_KEY_ID",
            "LOREKEEPER_AWS_SECRET_ACCESS_KEY",
            "LOREKEEPER_AWS_SESSION_TOKEN",
        }
    )
    assert not any(k.startswith("AWS_") for k in creds), "nothing under the bare AWS_ prefix"
    assert "LOREKEEPER_AWS_REGION" not in creds, "the region is a store key, not a credential"
    assert HARNESS_SECRET not in creds.values() and HARNESS_TOKEN not in creds.values()

    # An already-built session is used as it is: the factory is not consulted for it.
    built = _store_session(Frozen(STORE_KEY_ID, STORE_SECRET, None))
    creds = store_credentials(env, session=built, session_factory=factory)
    assert creds == {
        "LOREKEEPER_AWS_ACCESS_KEY_ID": STORE_KEY_ID,
        "LOREKEEPER_AWS_SECRET_ACCESS_KEY": STORE_SECRET,
    }
    assert len(factory.calls) == 1 and built.asked == 1


def test_store_credentials_fall_back_to_the_default_session_without_a_profile() -> None:
    factory = FakeSessionFactory(_store_session(None))
    session = _store_session(Frozen("AKIAHARNESS", SESSION_SECRET, SESSION_TOKEN))

    for env in ({}, {STORE_PROFILE_ENV: ""}, {STORE_PROFILE_ENV: "", "AWS_REGION": "eu-west-1"}):
        creds = store_credentials(env, session=session, session_factory=factory)
        assert creds == {
            "LOREKEEPER_AWS_ACCESS_KEY_ID": "AKIAHARNESS",
            "LOREKEEPER_AWS_SECRET_ACCESS_KEY": SESSION_SECRET,
            "LOREKEEPER_AWS_SESSION_TOKEN": SESSION_TOKEN,
        }, f"{env}: the harness session is the source"
    assert factory.calls == [], "an unset or empty profile builds no profile session"
    assert session.asked == 3

    # Long-lived keys carry no token: the key is absent, not empty - `${LOREKEEPER_AWS_SESSION_TOKEN:-}`
    # in the server document expands to nothing for it.
    long_lived = _store_session(Frozen("AKIAHARNESS", SESSION_SECRET, None))
    creds = store_credentials({}, session=long_lived)
    assert creds == {
        "LOREKEEPER_AWS_ACCESS_KEY_ID": "AKIAHARNESS",
        "LOREKEEPER_AWS_SECRET_ACCESS_KEY": SESSION_SECRET,
    }
    assert "LOREKEEPER_AWS_SESSION_TOKEN" not in creds


def test_no_store_credentials_is_a_named_error_without_a_value() -> None:
    factory = FakeSessionFactory(_store_session(None))
    env = {
        STORE_PROFILE_ENV: "lorekeeper",
        "AWS_SECRET_ACCESS_KEY": HARNESS_SECRET,
        "AWS_SESSION_TOKEN": HARNESS_TOKEN,
    }

    with pytest.raises(CredentialsUnavailable) as excinfo:
        store_credentials(env, session_factory=factory)

    err = excinfo.value
    assert isinstance(err, RuntimeError)
    text = str(err) + " " + repr(err)
    assert STORE_PROFILE_ENV in text and "lorekeeper" in text, "the message names the profile"
    for secret in (HARNESS_SECRET, HARNESS_TOKEN, STORE_SECRET, STORE_TOKEN, SESSION_SECRET):
        assert secret not in text
    assert factory.calls == [{"profile_name": "lorekeeper"}]

    # Without a profile the source that came up empty is the harness session, named as such.
    with pytest.raises(CredentialsUnavailable) as excinfo:
        store_credentials({"AWS_SECRET_ACCESS_KEY": HARNESS_SECRET}, session=_store_session(None))
    text = str(excinfo.value)
    assert "harness session" in text
    assert STORE_PROFILE_ENV in text, "and says which variable would name a profile instead"
    assert HARNESS_SECRET not in text


def test_store_credential_keys_pass_the_container_env_allow_list() -> None:
    store = store_credentials(
        {STORE_PROFILE_ENV: "lorekeeper"},
        session_factory=FakeSessionFactory(
            _store_session(Frozen(STORE_KEY_ID, STORE_SECRET, STORE_TOKEN))
        ),
    )
    trial = trial_credentials(
        {},
        session_name="smoketest-b-1",
        duration_s=5_400,
        sts_client=FakeSTS(),
        session=_store_session(Frozen("AKIAHARNESS", SESSION_SECRET, SESSION_TOKEN)),
    )
    credentials, region = _split(trial)

    env = container_env(
        credentials=credentials,
        region=region,
        model_id=MODEL_ID,
        lorekeeper={**STORE_KEYS, **store},
    )

    for key, value in store.items():
        assert env[key] == value, key
    for key, value in STORE_KEYS.items():
        assert env[key] == value, key
    assert env["AWS_SECRET_ACCESS_KEY"] == SESSION_SECRET, "claude keeps the Bedrock identity"
    assert env["LOREKEEPER_AWS_SECRET_ACCESS_KEY"] == STORE_SECRET, "the server gets the store's"
    assert env["AWS_ACCESS_KEY_ID"] != env["LOREKEEPER_AWS_ACCESS_KEY_ID"]
    assert {k for k in env if k in STORE_CREDENTIAL_KEYS} == STORE_CREDENTIAL_KEYS
    # The other way round is refused: a store credential is never a `credentials` key.
    with pytest.raises(ValueError, match="LOREKEEPER_AWS_ACCESS_KEY_ID"):
        container_env(credentials={**credentials, **store}, region=region, model_id=MODEL_ID)


# --- the horizon of a frozen session ------------------------------------------------------------

#: A session that expires 29:41 after the launch instant used here, under an 8 h agent-arm cap.
T2041_RUN = "smoketest-multi-company-v1-25092026T2041"
T2041_LAUNCH = datetime(2026, 9, 25, 20, 41, 19, tzinfo=UTC)
T2041_EXPIRY = datetime(2026, 9, 25, 21, 11, 0, tzinfo=UTC)
AGENT_CAP_S = 28_800
#: A host session with less lifetime left (2:23:29) than the execution budget (2:24:47).
T1759_RUN = "smoketest-contacts-limit-v2-28092026T1759"
T1759_NOW = datetime(2026, 9, 28, 18, 0, 4, tzinfo=UTC)
T1759_EXPIRY = datetime(2026, 9, 28, 20, 23, 33, tzinfo=UTC)
T1759_BUDGET_S = 8_687  # 2:24:47 - the execution budget the dispatcher froze against
T1759_LEFT_S = 8_609  # 2:23:29 - what the host session had left
#: Every fixture secret, so a leak into any horizon message is greppable.
ALL_SECRETS = (
    STS_SECRET,
    STS_TOKEN,
    SESSION_SECRET,
    SESSION_TOKEN,
    HARNESS_SECRET,
    HARNESS_TOKEN,
    STORE_SECRET,
    STORE_TOKEN,
)


def _session(expiry: datetime | None | _Absent = ABSENT) -> FakeSession:
    return FakeSession(
        FakeCredentials(Frozen("ASIAREFRESH", SESSION_SECRET, SESSION_TOKEN), expiry)
    )


def test_expiry_time_reads_the_sessions_credential_expiry() -> None:
    """`expiry_time` reads botocore's private `_expiry_time` - the public
    `get_frozen_credentials()` drops it - guarded by `getattr`: a refreshable-shaped fake yields the
    tz-aware UTC instant (a non-UTC zone is the same instant, rendered UTC; a naive value is taken as
    UTC); a static fake without the attribute reads `None` = never expires, as does a refreshable
    whose expiry is `None` (botocore's own reading in `refresh_needed`); a session holding no
    credentials is `CredentialsUnavailable`, and its message carries no value."""
    refreshable = _session(T2041_EXPIRY)
    got = expiry_time(refreshable)
    assert got == T2041_EXPIRY
    assert got is not None and got.utcoffset() == timedelta(0), "tz-aware, UTC"
    assert refreshable.asked == 1, "the credentials are asked for once"

    plus_two = T2041_EXPIRY.astimezone(timezone(timedelta(hours=2)))
    assert plus_two.hour == 23, "the same instant, spelled in another zone"
    got = expiry_time(_session(plus_two))
    assert got == T2041_EXPIRY and got is not None and got.utcoffset() == timedelta(0)

    # Deliberately naive: the case under test is that a zone-less expiry is taken as UTC.
    naive = datetime(2026, 9, 25, 21, 11, 0)  # noqa: DTZ001
    assert naive.tzinfo is None
    got = expiry_time(_session(naive))
    assert got == T2041_EXPIRY, "a naive datetime is taken as UTC"
    assert got is not None and got.utcoffset() == timedelta(0)

    static = FakeSession(FakeCredentials(Frozen("AKIASTATIC", SESSION_SECRET, None)))
    assert not hasattr(static.get_credentials(), "_expiry_time"), "the static shape lacks it"
    assert expiry_time(static) is None, "no attribute = never expires"
    assert expiry_time(_session(None)) is None, "an attribute reading None = never expires"

    with pytest.raises(CredentialsUnavailable) as excinfo:
        expiry_time(FakeSession(None))
    err = excinfo.value
    assert isinstance(err, RuntimeError)
    text = str(err) + " " + repr(err)
    assert "credentials" in text and "session" in text, "the message names the empty source"
    for secret in ALL_SECRETS:
        assert secret not in text


def test_a_session_shorter_than_the_horizon_is_refused_with_the_expiry_named() -> None:
    """A session whose expiry is nearer than the horizon is short - 29:41 under the 8 h
    cap - and the verdict is not ok; `refusal()` names the
    label, the identity, the expiry (`HH:MM:SSZ`), the remaining lifetime and the cap (`H:MM:SS`),
    the cap's flag in seconds, the cited run and the two remedies - and no value. Every short
    session is named; a session exactly at the horizon is not short; one already expired is."""
    verdict = credential_horizon(
        [("bedrock", "profile default", T2041_EXPIRY)], horizon_s=AGENT_CAP_S, now=T2041_LAUNCH
    )

    assert isinstance(verdict, HorizonVerdict)
    assert verdict.ok is False
    assert verdict.horizon_s == AGENT_CAP_S and verdict.now == T2041_LAUNCH
    assert [label for label, _, _ in verdict.short] == ["bedrock"], "short names the session"
    assert verdict.sessions == (("bedrock", "profile default", T2041_EXPIRY),)
    text = verdict.refusal()
    assert text == (
        "frozen credentials: REFUSED before any container started - the bedrock session "
        "(profile default) expires at 21:11:00Z, 0:29:41 from now, and the agent arms are capped "
        "at 8:00:00 (--agent-timeout 28800): a trial outliving its frozen session loses Bedrock "
        f"mid-run, as {T2041_RUN}'s arms A and B did at 21:12 UTC ($34.97, no result). Refresh the "
        "session before launching - a credential_process re-run with its no-cache flag "
        "(isengardcli credentials --nocache) - or lower --agent-timeout below the remaining "
        "lifetime."
    )
    for needle in (
        "bedrock",
        "profile default",
        "21:11:00Z",
        "0:29:41",
        "8:00:00",
        f"--agent-timeout {AGENT_CAP_S}",
        "--nocache",
        T2041_RUN,
    ):
        assert needle in text, needle
    for secret in ALL_SECRETS:
        assert secret not in text
    assert verdict.record()["ok"] is False

    # Every short session is named, in the order given; a long one beside them is not.
    store_expiry = T2041_LAUNCH + timedelta(minutes=33, seconds=41)
    later = T2041_LAUNCH + timedelta(hours=9)
    verdict = credential_horizon(
        [
            ("bedrock", "profile default", T2041_EXPIRY),
            ("other", "profile 'other'", later),
            ("store", "profile 'lorekeeper'", store_expiry),
        ],
        horizon_s=AGENT_CAP_S,
        now=T2041_LAUNCH,
    )
    assert [label for label, _, _ in verdict.short] == ["bedrock", "store"]
    text = verdict.refusal()
    assert "the bedrock session (profile default) expires at 21:11:00Z, 0:29:41 from now" in text
    assert "the store session (profile 'lorekeeper') expires at 21:15:00Z, 0:33:41 from now" in text
    assert "other" not in text.split("and the agent arms")[0], "a long session is not named short"
    assert text.count("21:12 UTC") == 1, "the measurement is cited once"

    # The boundary is strict: exactly the horizon left is not short; already expired is.
    at_horizon = T2041_LAUNCH + timedelta(seconds=AGENT_CAP_S)
    assert credential_horizon(
        [("bedrock", "profile default", at_horizon)], horizon_s=AGENT_CAP_S, now=T2041_LAUNCH
    ).ok
    assert not credential_horizon(
        [("bedrock", "profile default", at_horizon - timedelta(seconds=1))],
        horizon_s=AGENT_CAP_S,
        now=T2041_LAUNCH,
    ).ok
    expired = credential_horizon(
        [("bedrock", "profile default", T2041_LAUNCH - timedelta(minutes=5))],
        horizon_s=AGENT_CAP_S,
        now=T2041_LAUNCH,
    )
    assert not expired.ok
    assert "expired at 20:36:19Z, 0:05:00 ago" in expired.refusal(), "a past expiry reads as past"


def test_long_sessions_pass_and_the_line_reads_each_expiry() -> None:
    """Two sessions past the horizon are ok and `line()` reads each expiry and the cap;
    a `None` expiry reads `never expires` and is never short, whatever the horizon;
    `record()` is the run-meta payload - ISO-8601 strings, `None` for never - and JSON-clean; `now`
    defaults to the UTC clock; `refusal()` on an ok verdict is a `ValueError`, not a sentence."""
    now = datetime(2026, 9, 25, 21, 14, 11, tzinfo=UTC)
    bedrock = datetime(2026, 9, 26, 9, 6, 15, tzinfo=UTC)
    store = datetime(2026, 9, 26, 9, 12, 34, tzinfo=UTC)
    verdict = credential_horizon(
        [("bedrock", "profile default", bedrock), ("store", "profile 'lorekeeper'", store)],
        horizon_s=AGENT_CAP_S,
        now=now,
    )

    assert verdict.ok is True and verdict.short == ()
    assert verdict.line() == (
        "frozen credentials: ok - bedrock (profile default) expires 09:06:15Z (11:52:04 left), "
        "store (profile 'lorekeeper') expires 09:12:34Z (11:58:23 left); agent-arm cap 8:00:00"
    )
    record = verdict.record()
    # `demands`/`binding`: empty and `None` on the `horizon_s`-only path.
    assert record == {
        "horizon_s": AGENT_CAP_S,
        "ok": True,
        "demands": {},
        "binding": None,
        "sessions": {
            "bedrock": {"identity": "profile default", "expires_at": "2026-09-26T09:06:15+00:00"},
            "store": {
                "identity": "profile 'lorekeeper'",
                "expires_at": "2026-09-26T09:12:34+00:00",
            },
        },
    }
    assert json.loads(json.dumps(record)) == record, "JSON-clean for run-meta"
    for secret in ALL_SECRETS:
        assert secret not in verdict.line() and secret not in json.dumps(record)
    with pytest.raises(ValueError, match="nothing to refuse"):
        verdict.refusal()

    # A role assumed per trial lives exactly as long as the cap and is recorded without an expiry:
    # `None` is never short, even against a horizon no session could cover.
    never = credential_horizon(
        [("bedrock", "assumed per trial", None), ("store", "profile 'lorekeeper'", store)],
        horizon_s=10**9,
        now=now,
    )
    assert never.short == (("store", "profile 'lorekeeper'", store),), "only the dated one"
    assert not never.ok
    assert "bedrock (assumed per trial) never expires" in never.line()
    assert never.line().startswith("frozen credentials: short - ")
    assert "bedrock" not in never.refusal().split("and the agent arms")[0]
    alone = credential_horizon([("bedrock", "assumed per trial", None)], horizon_s=10**9, now=now)
    assert alone.ok and alone.short == ()
    assert alone.line() == (
        "frozen credentials: ok - bedrock (assumed per trial) never expires; "
        "agent-arm cap 277777:46:40"
    ), "a cap past a day is still H:MM:SS"
    assert alone.record()["sessions"] == {
        "bedrock": {"identity": "assumed per trial", "expires_at": None}
    }

    # `now` defaults to the UTC clock, and a naive `now` or expiry is taken as UTC.
    before = datetime.now(UTC)
    defaulted = credential_horizon([("bedrock", "profile default", None)], horizon_s=1)
    assert defaulted.now.utcoffset() == timedelta(0)
    assert before <= defaulted.now <= datetime.now(UTC)
    naive = credential_horizon(
        [("bedrock", "profile default", bedrock.replace(tzinfo=None))],
        horizon_s=AGENT_CAP_S,
        now=now.replace(tzinfo=None),
    )
    assert (
        naive.ok and naive.line() == verdict.line().split(", store")[0] + "; agent-arm cap 8:00:00"
    )
    assert naive.record()["sessions"]["bedrock"]["expires_at"] == "2026-09-26T09:06:15+00:00"
