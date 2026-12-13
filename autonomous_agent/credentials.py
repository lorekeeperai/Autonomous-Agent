"""AWS credentials for one container - a benchmark trial or one of the product's own agent launches.
`autonomous_agent/harness/arm_credentials.py` re-exports every name (it is the same module object under two names);
`launch_credentials` at the bottom is the product's own entry point.

One trial's AWS credentials: STS `AssumeRole` when `AA_ARM_ROLE_ARN` is set,
else the harness session's frozen credentials; a named error when neither yields any; no secret in a
message.

**Why a leaf.** A container's environment is built from an allow-list, and
the three credential variables in it should be short-lived and per trial. When an operator names a
role, `trial_credentials` assumes it with the trial as the session name and the trial's cap as the
duration, so a key that leaks names the trial it came from and expires with it. Without a role the
harness's own session credentials go in, frozen once, so every read of the mapping sees the same
three values. Both sources are injectable (`sts_client`, `session`), so the tests run on plain fakes,
and boto3 is imported only on the path that has nothing injected - importing this module needs nothing.

The result's keys are `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` (absent for a
long-lived key pair) and `AWS_REGION`: the three `arm_container.container_env` admits as
`credentials`, plus the region it takes beside them (the caller splits it off). Nothing here logs, and
`CredentialsUnavailable` carries the names of the two sources, never a value from either.

**The store's own identity.** The model and the knowledge store can be
two identities: the Bedrock session is one role, and the host's Lorekeeper server authenticates with
`LOREKEEPER_AWS_PROFILE` (a `credential_process` profile for a role in another account). A grounded
arm's in-image server therefore gets `store_credentials`: the frozen credentials of
`boto3.session.Session(profile_name=<LOREKEEPER_AWS_PROFILE>)` when that key is set and non-empty,
else of the same default session `trial_credentials` uses, re-keyed `LOREKEEPER_AWS_ACCESS_KEY_ID`,
`LOREKEEPER_AWS_SECRET_ACCESS_KEY` and (when a token exists) `LOREKEEPER_AWS_SESSION_TOKEN` - the
prefix `container_env`'s `lorekeeper` allow-list admits, and the names `arm_mcp`'s server document
expands into the server's `AWS_*`. The region is not among them: `LOREKEEPER_AWS_REGION` is already
a store key. Same discipline: injectable (`session`, `session_factory`), boto3 imported only on the
path with nothing injected, and the error names the profile (or the harness session) and no value.

**A frozen session has a horizon.** Frozen is frozen: the three values never
refresh on the container's clock, so a trial that outlives its session loses Bedrock mid-run.
`expiry_time` reads the expiry botocore keeps (`RefreshableCredentials._expiry_time`,
which the public `get_frozen_credentials()` drops; a static `Credentials` lacks it and reads `None` =
never expires), and the pure `credential_horizon` judges `(label, identity, expiry)` triples against
the cap: `HorizonVerdict.refusal()` names every short session, the expiry, the cap and the remedy
(`isengardcli credentials --nocache`, or a lower `--agent-timeout`); `line()` is the ok sentence and
`record()` the run-meta payload. Identity strings name profiles, never values. The check itself sits
in `abx_benchmark.credential_preflight`, before any container is paid for.

`remaining_covers` is the one predicate of both `launch_credentials` and `credential_horizon`, and
the horizon is the largest of the selected arms' `demands` - the agent arms' cap, and a contained
arm X's execution budget (`AA_EXECUTION_TIMEOUT`), the same figure `launch_credentials` is later
asked to cover. `HorizonVerdict.binding` names the demand that set the horizon; a refusal with arm X
binding carries the product's remedy (`isengardcli credentials --nocache`, or a lower
`AA_EXECUTION_TIMEOUT`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from autonomous_agent import project_config
from autonomous_agent.arm_provider import provider_region
from autonomous_agent.containers import CREDENTIAL_KEYS

#: The role the harness assumes per trial; empty counts as unset, as `arm_container.ARM_IMAGE_ENV` does.
ARM_ROLE_ARN_ENV = "AA_ARM_ROLE_ARN"
#: The result's keys: `container_env`'s three credential keys and the region beside them.
RESULT_KEYS: frozenset[str] = CREDENTIAL_KEYS | {"AWS_REGION"}
#: The store's profile, as the host's Lorekeeper server reads it; empty counts as unset.
STORE_PROFILE_ENV = "LOREKEEPER_AWS_PROFILE"
#: `store_credentials`' keys: the three credential names under the `LOREKEEPER_` prefix. A mapping
#: about to be written to a file that carries one of these carries a secret (`arm_mcp` refuses it).
STORE_CREDENTIAL_KEYS: frozenset[str] = frozenset(
    {
        "LOREKEEPER_AWS_ACCESS_KEY_ID",
        "LOREKEEPER_AWS_SECRET_ACCESS_KEY",
        "LOREKEEPER_AWS_SESSION_TOKEN",
    }
)
#: The store keys an in-image Lorekeeper server reads: the knowledge-base bucket, the store region,
#: the vector bucket - and, when no bucket is named, a local store directory. Everything else a host
#: shell carries under `LOREKEEPER_` is the host's own and never enters a container: the profile
#: (`STORE_PROFILE_ENV`, resolved here into the frozen triple; a container has no `~/.aws`), the
#: interpreter (`LOREKEEPER_PYTHON`, the image has its own), a corpus cache path. Both are
#: `[mcp_servers.lorekeeper]` of the project file, `store_keys` and `store_local_key`.
STORE_KEYS: tuple[str, ...] = tuple(project_config.default("mcp_servers.lorekeeper.store_keys"))
STORE_LOCAL_KEY: str = project_config.default("mcp_servers.lorekeeper.store_local_key")


def store_environment(env: Mapping[str, str]) -> dict[str, str]:
    """The store keys, selected explicitly from `env`; empty values count as unset; the local store
    directory rides only when no bucket is named. What a container's Lorekeeper server receives:
    `dispatcher.default_lorekeeper_environment` adds the frozen identity to it, and
    `abx_harness.lorekeeper_store_env` is this function under the harness's name.
    """
    out = {k: env[k] for k in STORE_KEYS if env.get(k)}
    if not out.get("LOREKEEPER_S3_KB_BUCKET") and env.get(STORE_LOCAL_KEY):
        out[STORE_LOCAL_KEY] = env[STORE_LOCAL_KEY]
    return out


#: STS `RoleSessionName`: 2 to 64 characters of `[\w+=,.@-]` (ASCII word characters); anything else is
#: replaced, never dropped, so the name keeps the trial's shape.
ROLE_SESSION_NAME_MAX = 64
ROLE_SESSION_NAME_MIN = 2
ROLE_SESSION_NAME_FALLBACK = "aa-arm-trial"
_DISALLOWED = re.compile(r"[^A-Za-z0-9_+=,.@-]")
#: STS `DurationSeconds` bounds (15 min to 12 h). The role's own `MaxSessionDuration` may be lower;
#: that refusal is STS's and arrives as a `ClientError`, which names no secret.
#: `[harness] sts_duration_min_s` / `sts_duration_max_s` of the project file.
STS_DURATION_MIN_S: int = project_config.default("harness.sts_duration_min_s")
STS_DURATION_MAX_S: int = project_config.default("harness.sts_duration_max_s")

#: The run `HorizonVerdict.refusal()` cites: both agent arms outlived their frozen session.
HORIZON_MEASURED_RUN = "smoketest-multi-company-v1-25092026T2041"
#: The remedy the refusal names: a `credential_process` re-run that bypasses its cache.
REFRESH_COMMAND = "isengardcli credentials --nocache"
#: The run `HorizonVerdict.refusal()` cites when arm X binds: a session that covers the agent-arm
#: cap but not the run's budget has the contained dispatcher refuse arm X's first container.
HORIZON_ARM_X_MEASURED_RUN = "smoketest-contacts-limit-v2-28092026T1759"
#: The demand labels `credential_horizon(demands=...)` knows the remedy for: the agent arms' cap
#: (`--agent-timeout`) and a contained arm X's execution budget (`AA_EXECUTION_TIMEOUT`). Any other
#: label is judged the same way and refused with the generic wording.
AGENT_ARMS_DEMAND = "agent arms"
ARM_X_DEMAND = "arm X"
#: What `expiry_time` says of a session holding no credentials - the same shape as `_frozen`'s and
#: `store_credentials`' wording, naming the source and no value.
EXPIRY_UNAVAILABLE = (
    "no AWS credentials to read an expiry from: the session's credential chain (environment, "
    "profile, instance role) holds none. Authenticate the session (its credential_process or SSO "
    "login) before launching."
)


class CredentialsUnavailable(RuntimeError):
    """Neither source yielded credentials: no role named and the harness session holds none."""


class _Frozen(Protocol):
    """botocore's `ReadOnlyCredentials`: the three values, the token `None` for a long-lived pair."""

    @property
    def access_key(self) -> str: ...

    @property
    def secret_key(self) -> str: ...

    @property
    def token(self) -> str | None: ...


class _Credentials(Protocol):
    def get_frozen_credentials(self) -> _Frozen: ...


class CredentialSource(Protocol):
    """What the module asks a boto3 `Session` for: its credentials, and an STS client if none is given."""

    def get_credentials(self) -> _Credentials | None: ...

    def client(self, service_name: str, *, region_name: str | None = None) -> Any: ...


class SessionFactory(Protocol):
    """`boto3.session.Session` as `store_credentials` constructs it: by profile name."""

    def __call__(self, *, profile_name: str) -> CredentialSource: ...


class AssumesRoles(Protocol):
    """The one STS operation used. `Mapping[str, Any]` is what botocore returns."""

    def assume_role(
        self, *, RoleArn: str, RoleSessionName: str, DurationSeconds: int
    ) -> Mapping[str, Any]: ...


def role_session_name(session_name: str) -> str:
    """`session_name` made legal for STS: disallowed characters replaced by `-`, cut to 64, never
    shorter than 2 (an empty or fully sanitised name reads `ROLE_SESSION_NAME_FALLBACK`)."""
    name = _DISALLOWED.sub("-", session_name)[:ROLE_SESSION_NAME_MAX]
    if len(name) < ROLE_SESSION_NAME_MIN or not name.strip("-"):
        return ROLE_SESSION_NAME_FALLBACK
    return name


def _region(env: Mapping[str, str]) -> str:
    """`AWS_REGION` from the environment, else the operator's `aws_region` - a must-have (the
    project file holds no region; an unset one is a `ValueError` here, before any session is
    frozen) - read the way `abx_harness.arm_settings_document` reads it, from the product's own
    `arm_provider`."""
    return provider_region(env)


def _default_session(profile_name: str | None = None) -> CredentialSource:
    """boto3's default session - or the named profile's - built only when nothing was injected
    (imports boto3 here, not above)."""
    import boto3  # type: ignore[import-untyped]

    session: CredentialSource = boto3.session.Session(profile_name=profile_name)
    return session


def _assume(
    sts_client: AssumesRoles, *, role_arn: str, session_name: str, duration_s: int, region: str
) -> dict[str, str]:
    response = sts_client.assume_role(
        RoleArn=role_arn,
        RoleSessionName=role_session_name(session_name),
        DurationSeconds=duration_s,
    )
    issued = response.get("Credentials") or {}
    key_id, secret, token = (
        issued.get("AccessKeyId"),
        issued.get("SecretAccessKey"),
        issued.get("SessionToken"),
    )
    if not (key_id and secret and token):
        raise CredentialsUnavailable(
            f"{ARM_ROLE_ARN_ENV}={role_arn}: STS AssumeRole answered without a complete credential "
            "set (AccessKeyId, SecretAccessKey, SessionToken); nothing was handed to the trial"
        )
    return {
        "AWS_ACCESS_KEY_ID": str(key_id),
        "AWS_SECRET_ACCESS_KEY": str(secret),
        "AWS_SESSION_TOKEN": str(token),
        "AWS_REGION": region,
    }


def _credentials_of(session: CredentialSource, *, unavailable: str) -> _Credentials:
    """The session's credentials object; `CredentialsUnavailable(unavailable)` when it holds none."""
    credentials = session.get_credentials()
    if credentials is None:
        raise CredentialsUnavailable(unavailable)
    return credentials


def _freeze(session: CredentialSource, *, unavailable: str) -> _Frozen:
    """The session's frozen credentials; `CredentialsUnavailable(unavailable)` when it holds none."""
    return _credentials_of(session, unavailable=unavailable).get_frozen_credentials()


def _frozen(session: CredentialSource, *, region: str) -> dict[str, str]:
    frozen = _freeze(
        session,
        unavailable=(
            f"no AWS credentials for the trial: {ARM_ROLE_ARN_ENV} is unset (no role to assume) and "
            "the harness session's credential chain (environment, profile, instance role) holds "
            f"none. Export {ARM_ROLE_ARN_ENV} or authenticate the harness session before launching."
        ),
    )
    result = {
        "AWS_ACCESS_KEY_ID": frozen.access_key,
        "AWS_SECRET_ACCESS_KEY": frozen.secret_key,
        "AWS_REGION": region,
    }
    if frozen.token:
        result["AWS_SESSION_TOKEN"] = frozen.token
    return result


def trial_credentials(
    env: Mapping[str, str],
    *,
    session_name: str,
    duration_s: int,
    sts_client: AssumesRoles | None = None,
    session: CredentialSource | None = None,
) -> dict[str, str]:
    """The credential variables one trial's container receives, plus `AWS_REGION`.

    `env` is read for two names only - `AA_ARM_ROLE_ARN` and `AWS_REGION`; its own `AWS_*` values are
    never copied. With a role: `sts_client.assume_role(RoleArn, RoleSessionName=<sanitised
    session_name>, DurationSeconds=duration_s)`, the client built from `session` (or boto3's default)
    when none is injected. Without one: `session.get_credentials().get_frozen_credentials()`, the token
    optional. Neither yielding credentials is `CredentialsUnavailable`, whose message names both sources
    and no value; a `duration_s` outside STS's bounds is a `ValueError` before either is consulted.
    """
    if not STS_DURATION_MIN_S <= duration_s <= STS_DURATION_MAX_S:
        raise ValueError(
            f"duration_s must be within STS's {STS_DURATION_MIN_S}..{STS_DURATION_MAX_S} s; got "
            f"{duration_s} (the trial cap, or more, and no more than the role allows)"
        )
    region = _region(env)
    role_arn = env.get(ARM_ROLE_ARN_ENV) or ""
    if role_arn:
        if sts_client is None:
            source = session if session is not None else _default_session()
            sts_client = source.client("sts", region_name=region)
        return _assume(
            sts_client,
            role_arn=role_arn,
            session_name=session_name,
            duration_s=int(duration_s),
            region=region,
        )
    return _frozen(session if session is not None else _default_session(), region=region)


def store_credentials(
    env: Mapping[str, str],
    *,
    session: CredentialSource | None = None,
    session_factory: SessionFactory | None = None,
) -> dict[str, str]:
    """The Lorekeeper store's frozen credentials, keyed for a grounded arm's container environment.

    `env` is read for one name only - `LOREKEEPER_AWS_PROFILE`; its own `AWS_*` values are never
    copied. `session` is an already-built session and is used as it is. Otherwise, with a non-empty
    profile: `session_factory(profile_name=<profile>)` (boto3's `Session` when none is injected);
    without one: the same default session `trial_credentials` uses. The result holds
    `LOREKEEPER_AWS_ACCESS_KEY_ID`, `LOREKEEPER_AWS_SECRET_ACCESS_KEY` and, when the session carries
    one, `LOREKEEPER_AWS_SESSION_TOKEN` (`STORE_CREDENTIAL_KEYS`) - no region. A session holding no
    credentials is `CredentialsUnavailable`, whose message names the profile (or the harness session)
    and no value.
    """
    profile = env.get(STORE_PROFILE_ENV) or ""
    if session is None:
        if profile:
            factory: SessionFactory = (
                session_factory if session_factory is not None else _default_session
            )
            session = factory(profile_name=profile)
        else:
            session = _default_session()
    if profile:
        unavailable = (
            f"no AWS credentials for the Lorekeeper store: profile {profile!r} "
            f"({STORE_PROFILE_ENV}) resolved none. Authenticate that profile (its credential_process "
            f"or SSO login) before launching, or unset {STORE_PROFILE_ENV} to use the harness session."
        )
    else:
        unavailable = (
            f"no AWS credentials for the Lorekeeper store: {STORE_PROFILE_ENV} is unset (no profile "
            "to read) and the harness session's credential chain (environment, profile, instance "
            f"role) holds none. Export {STORE_PROFILE_ENV} naming the store's profile or "
            "authenticate the harness session before launching."
        )
    frozen = _freeze(session, unavailable=unavailable)
    result = {
        "LOREKEEPER_AWS_ACCESS_KEY_ID": frozen.access_key,
        "LOREKEEPER_AWS_SECRET_ACCESS_KEY": frozen.secret_key,
    }
    if frozen.token:
        result["LOREKEEPER_AWS_SESSION_TOKEN"] = frozen.token
    return result


# --- the horizon of a frozen session -------------------------------------------------------------


def _utc(moment: datetime) -> datetime:
    """`moment` in UTC: a naive value is taken as UTC (botocore's own convention), an aware one is
    the same instant re-spelled."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def _hms(seconds: int) -> str:
    """A duration as `H:MM:SS`, hours unbounded (a cap past a day reads `25:00:00`, not `1 day, ...`);
    a negative duration carries its sign."""
    sign = "-" if seconds < 0 else ""
    hours, rest = divmod(abs(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{sign}{hours}:{minutes:02d}:{secs:02d}"


def _clock(moment: datetime) -> str:
    """A UTC instant as `HH:MM:SSZ` - the time only; `record()` carries the full ISO-8601 string."""
    return _utc(moment).strftime("%H:%M:%SZ")


def _remaining_s(expiry: datetime, now: datetime) -> int:
    return int((expiry - now).total_seconds())


def remaining_covers(expiry: datetime | None, seconds: int, now: datetime) -> bool:
    """Whether a session expiring at `expiry` still covers `seconds` from `now`.

    The one predicate of both frozen-credential checks - `launch_credentials` (the product, per
    container launch, against the remaining execution budget) and `credential_horizon` (the harness,
    once per run before any spend, against every arm's demand) - so the two cannot drift.
    `None` (a static session) covers everything; otherwise the remaining whole
    seconds must reach `seconds` - exactly the horizon left covers, one second less does not, an
    expired session covers nothing.
    """
    return expiry is None or _remaining_s(expiry, now) >= seconds


def expiry_time(session: CredentialSource) -> datetime | None:
    """When the session's credentials expire, in UTC; `None` = never expires.

    Reads botocore's private `_expiry_time` deliberately - `RefreshableCredentials` carries it and the
    public `get_frozen_credentials()` drops it - through `getattr`, so a credentials object without
    the attribute (a static `Credentials`: long-lived keys; a test double) reads `None`, as does a
    refreshable whose expiry is `None` (botocore's `refresh_needed` treats that as no expiration too).
    A naive datetime is taken as UTC. A session holding no credentials is `CredentialsUnavailable`
    (`EXPIRY_UNAVAILABLE`), naming the source and no value.
    """
    credentials = _credentials_of(session, unavailable=EXPIRY_UNAVAILABLE)
    expiry = getattr(credentials, "_expiry_time", None)
    if not isinstance(expiry, datetime):
        return None
    return _utc(expiry)


@dataclass(frozen=True)
class HorizonVerdict:
    """Whether every frozen session covers the agent-arm cap.

    `sessions` are the `(label, identity, expiry)` triples judged, expiries in UTC (`None` = never
    expires); `short` the ones whose expiry is nearer than `horizon_s` from `now`, in the order given;
    `ok` is `not short`. `line()` is the one-line report (`frozen credentials: ok - ...`),
    `refusal()` the pre-spend refusal naming every short session, the cap and the remedy (a
    `ValueError` on an ok verdict - there is nothing to refuse), `record()` the run-meta payload.
    Labels and identities are the caller's words - `bedrock (profile default)`, `store (profile
    'lorekeeper')`, `bedrock (assumed per trial)` - and never a credential value.
    """

    ok: bool
    horizon_s: int
    now: datetime
    sessions: tuple[tuple[str, str, datetime | None], ...]
    short: tuple[tuple[str, str, datetime], ...]
    #: The `(label, seconds)` demands the horizon is the maximum of, in the
    #: caller's order; empty when the caller passed `horizon_s` alone.
    demands: tuple[tuple[str, int], ...] = ()

    @property
    def binding(self) -> str | None:
        """The first demand label whose seconds reach `horizon_s`; `None` without demands."""
        for label, seconds in self.demands:
            if seconds == self.horizon_s:
                return label
        return None

    def _demands_phrase(self) -> str:
        binding = self.binding
        ordered = [(label, seconds) for label, seconds in self.demands if label == binding][:1] + [
            (label, seconds) for label, seconds in self.demands if label != binding
        ]
        return "demands: " + ", ".join(
            f"{label} {_hms(seconds)}" + (" (binding)" if label == binding else "")
            for label, seconds in ordered
        )

    def _phrase(self, label: str, identity: str, expiry: datetime | None) -> str:
        if expiry is None:
            return f"{label} ({identity}) never expires"
        remaining = _remaining_s(expiry, self.now)
        if remaining < 0:
            return f"{label} ({identity}) expired {_clock(expiry)} ({_hms(-remaining)} ago)"
        return f"{label} ({identity}) expires {_clock(expiry)} ({_hms(remaining)} left)"

    def line(self) -> str:
        """`frozen credentials: ok - bedrock (profile default) expires 09:06:15Z (11:52:04 left),
        store (profile 'lorekeeper') expires 09:12:34Z (11:58:23 left); agent-arm cap 8:00:00` -
        `short` in place of `ok` when a session is."""
        verdict = "ok" if self.ok else "short"
        named = (
            ", ".join(self._phrase(*session) for session in self.sessions) or "no frozen session"
        )
        tail = self._demands_phrase() if self.demands else f"agent-arm cap {_hms(self.horizon_s)}"
        return f"frozen credentials: {verdict} - {named}; {tail}"

    def refusal(self) -> str:
        """The refusal, as `abx_benchmark` prints it before any container is paid for: every short
        session named with its expiry (`HH:MM:SSZ`) and remaining lifetime (`H:MM:SS`; a past expiry
        reads `expired at ..., ... ago`), the cap and its flag in seconds, the measured run, and
        the two remedies. A `ValueError` when the verdict is ok."""
        if self.ok:
            raise ValueError(
                "nothing to refuse: every frozen session covers the horizon "
                f"({_hms(self.horizon_s)}); report line() instead"
            )
        named = "; ".join(
            f"the {label} session ({identity}) {self._relative(expiry)}"
            for label, identity, expiry in self.short
        )
        if self.binding == ARM_X_DEMAND:
            # The product's own wording - the budget, its variable, the run
            # that measured it, and the other demands so the operator sees what a lower budget
            # still has to cover.
            others = "; ".join(
                f"the {label} demand {_hms(seconds)}"
                for label, seconds in self.demands
                if label != ARM_X_DEMAND
            )
            others_clause = f"; {others}" if others else ""
            return (
                f"frozen credentials: REFUSED before any container started - {named}, and arm X's "
                f"contained roles freeze the session for the run's budget of {_hms(self.horizon_s)} "
                f"({RUN_BUDGET_ENV} {self.horizon_s}): the dispatcher refuses the first container "
                f"exactly as {HORIZON_ARM_X_MEASURED_RUN} did (arm X halted at $0 while arms A and "
                f"B ran on){others_clause}. Refresh the session before launching - a "
                f"credential_process re-run with its no-cache flag ({REFRESH_COMMAND}) - or lower "
                f"{RUN_BUDGET_ENV} below the remaining lifetime."
            )
        return (
            f"frozen credentials: REFUSED before any container started - {named}, and the agent "
            f"arms are capped at {_hms(self.horizon_s)} (--agent-timeout {self.horizon_s}): a trial "
            "outliving its frozen session loses Bedrock mid-run, as "
            f"{HORIZON_MEASURED_RUN}'s arms A and B did at 21:12 UTC ($34.97, no result). Refresh "
            "the session before launching - a credential_process re-run with its no-cache flag "
            f"({REFRESH_COMMAND}) - or lower --agent-timeout below the remaining lifetime."
        )

    def _relative(self, expiry: datetime) -> str:
        remaining = _remaining_s(expiry, self.now)
        if remaining < 0:
            return f"expired at {_clock(expiry)}, {_hms(-remaining)} ago"
        return f"expires at {_clock(expiry)}, {_hms(remaining)} from now"

    def record(self) -> dict[str, Any]:
        """The run-meta payload: `{"horizon_s", "ok", "demands": {label: seconds}, "binding":
        label | None, "sessions": {label: {"identity", "expires_at": ISO-8601 | None}}}` -
        JSON-clean, no value in it."""
        return {
            "horizon_s": self.horizon_s,
            "ok": self.ok,
            "demands": dict(self.demands),
            "binding": self.binding,
            "sessions": {
                label: {
                    "identity": identity,
                    "expires_at": expiry.isoformat() if expiry is not None else None,
                }
                for label, identity, expiry in self.sessions
            },
        }


def credential_horizon(
    sessions: Sequence[tuple[str, str, datetime | None]],
    *,
    horizon_s: int | None = None,
    demands: Mapping[str, int] | None = None,
    now: datetime | None = None,
) -> HorizonVerdict:
    """Judge `(label, identity, expiry)` triples against the horizon: a session is short when
    `remaining_covers(expiry, horizon_s, now)` is false (a static session never is; exactly the
    horizon left is not short; already expired is). Pure: `now` defaults to `datetime.now(UTC)`; a
    naive `now` or expiry is taken as UTC. The horizon is the cap itself, not a shorter estimate -
    the harness promises the arms up to `--agent-timeout`, so the credentials must cover what is
    promised.

    `demands` - label -> seconds,
    one per selected arm (`AGENT_ARMS_DEMAND`: the largest agent-arm cap; `ARM_X_DEMAND`: a contained
    arm X's execution budget, `AA_EXECUTION_TIMEOUT`, which its dispatcher freezes every container
    against) - make the horizon their maximum; the verdict carries them and names the `binding` one in
    `line()`, `refusal()` and `record()`. `horizon_s` alone is a single demand; both given must
    agree; neither, or an empty mapping, is a `ValueError`. The predicate is `remaining_covers`, the
    one `launch_credentials` applies per launch, so the two checks cannot drift.
    """
    if demands is not None and not demands:
        raise ValueError(
            "credential_horizon: demands is empty - at least one arm must demand a horizon"
        )
    if demands is None and horizon_s is None:
        raise ValueError("credential_horizon: pass horizon_s or demands")
    if demands is not None:
        largest = max(demands.values())
        if horizon_s is not None and horizon_s != largest:
            raise ValueError(
                f"credential_horizon: horizon_s {horizon_s} and demands disagree (largest demand "
                f"{largest}) - pass one, or the same figure"
            )
        horizon_s = largest
    assert horizon_s is not None
    moment = _utc(now) if now is not None else datetime.now(UTC)
    judged: tuple[tuple[str, str, datetime | None], ...] = tuple(
        (label, identity, _utc(expiry) if expiry is not None else None)
        for label, identity, expiry in sessions
    )
    short: tuple[tuple[str, str, datetime], ...] = tuple(
        (label, identity, expiry)
        for label, identity, expiry in judged
        if expiry is not None and not remaining_covers(expiry, horizon_s, moment)
    )
    return HorizonVerdict(
        ok=not short,
        horizon_s=horizon_s,
        now=moment,
        sessions=judged,
        short=short,
        demands=tuple(demands.items()) if demands is not None else (),
    )


#: The budget check's remedy for the product side: the run's own cap.
RUN_BUDGET_ENV = "AA_EXECUTION_TIMEOUT"


def launch_credentials(
    env: Mapping[str, str],
    *,
    remaining_s: int,
    label: str,
    session: CredentialSource | None = None,
    now: datetime | None = None,
) -> dict[str, str]:
    """The credential variables one agent container receives, frozen for *this* launch, plus
    `AWS_REGION`.

    `trial_credentials`' result (`AA_ARM_ROLE_ARN` assumed when set; the host session frozen otherwise)
    after one check the benchmark makes once per run and the product must make per launch: the session
    must outlive the remaining run budget. A frozen session never refreshes on the container's clock,
    and a child launched two hours into a run is a new freeze, so the horizon is judged against
    `remaining_s` at the moment of launch. A session expiring inside it is
    `CredentialsUnavailable` naming the launch,
    the expiry clock, the budget and the two remedies - refresh (`REFRESH_COMMAND`) or a lower
    `AA_EXECUTION_TIMEOUT` - and never a value. A static session (no expiry) is never short. The STS
    duration, when a role is assumed, is the budget clamped to STS's bounds.
    """
    source = session if session is not None else _default_session()
    expiry = expiry_time(source)
    moment = _utc(now) if now is not None else datetime.now(UTC)
    if not remaining_covers(expiry, remaining_s, moment):
        assert expiry is not None  # a static session covers everything
        left = max(0, _remaining_s(expiry, moment))
        raise CredentialsUnavailable(
            f"cannot launch {label}: the run has {_hms(remaining_s)} of budget left but the host "
            f"session expires at {_clock(expiry)}, in {_hms(left)}; refresh it ({REFRESH_COMMAND}) "
            f"or lower {RUN_BUDGET_ENV}"
        )
    duration = min(max(int(remaining_s), STS_DURATION_MIN_S), STS_DURATION_MAX_S)
    return trial_credentials(env, session_name=label, duration_s=duration, session=source)
