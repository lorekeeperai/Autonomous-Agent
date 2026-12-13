"""Test isolation for the harness suite: the pricing cache and the rate registry, and the box's
AWS credentials.

**No test may read or write the operator's pricing cache, and none may leave a
Bedrock rate card installed for the next test.** Both are process-global state reached through
module globals at call time — `bedrock_pricing.CACHE_DIR` by `cache_path` / `load_rate_card`, and
`accounting._INSTALLED` / `_INSTALLED_SOURCE` by `rate_card_for` / `rate_source_for` — so one
autouse fixture at those globals covers every caller, the way `tests/conftest.py` redirects the
artifacts-directory default. Without it a test that drives `arm_run.main` lets
`install_price_list_rates` read a card a paid run cached under the checkout (git-ignored, so
present on one box only) and install it, and the suite reads differently on two boxes holding the
same tree. That fixture lives in the repository-root `conftest.py`, which pytest applies to
every suite.

**No test may reach the box's AWS credentials either.** A driver of `arm_run.main` that stubs
the canary, the IMDS probe, the health check, the runtime and the trial but hands
`credential_preflight` nothing makes `arm_credentials._default_session` build the REAL boto3
session, freeze its expiry and judge it against the default agent cap: the test then passes or
fails by how long the operator's session has left.

The fixture here makes that impossible and, when a driver still forgets a seam, deterministic: for
every test not marked `live` the AWS config and credentials files point at paths that do not exist,
every credential variable is gone from the environment, IMDS is disabled, and
`arm_credentials._default_session` — the one place the harness builds a boto3 session — answers a
session holding no credentials, whatever profile is asked for. `credential_preflight` then raises
`CredentialsUnavailable` with the leaf's wording (`EXPIRY_UNAVAILABLE`), `_run_task` prints
`frozen credentials: REFUSED before any container started - …` and returns `EXIT_PREFLIGHT` — the
same on every box at every hour, and boto3 is never constructed. The fakes every driver should use
instead live in `preflight_fakes.py`; a meta-test over the drivers names one that forgot a seam.

Both guards are fixtures rather than parameters at the call sites because those call sites — every
driver of `arm_run.main`, every caller of `install_price_list_rates` — build their own
arguments and never consult the environment. The product's launch path is untouched:
`arm_run.main` run for real still reads the operator's cache and builds the real session,
because nothing outside the test process patches these globals.

The credential guard stays in this directory: `arm_credentials._default_session` is the product's
own session factory re-exported, and the environment stripping breaks the product's role-building
tests in `tests/`, so it cannot move to the root as it is.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import arm_credentials

#: The credential variables boto3 reads from the environment, removed for every test not marked
#: `live`; any `AWS_CONTAINER_CREDENTIALS_*` variable is removed as well.
CREDENTIAL_VARIABLES: tuple[str, ...] = (
    "AWS_PROFILE",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_SECURITY_TOKEN",
)


class _CredentialLessSession:
    """What `arm_credentials._default_session` answers under the guard: a session that holds no
    credentials for any profile - so `expiry_time`, `trial_credentials` and `store_credentials`
    raise `CredentialsUnavailable` with the leaf's wording - and builds no client."""

    def __init__(self, profile_name: str | None) -> None:
        self.profile_name = profile_name

    def get_credentials(self) -> None:
        return None

    def client(self, service_name: str, **kwargs: Any) -> Any:
        raise RuntimeError(
            f"tests/harness/conftest.py: no test builds a real {service_name} client - inject a "
            "fake through the seam the code under test exposes"
        )


def _credential_less_session(profile_name: str | None = None) -> _CredentialLessSession:
    return _CredentialLessSession(profile_name)


@pytest.fixture(autouse=True)
def _credentials_isolated(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No test not marked `live` can reach the box's AWS credentials.

    Config and credentials files that do not exist, no credential variable, IMDS disabled, and
    `arm_credentials._default_session` answering a credential-less session for any profile name -
    the last is what makes a forgotten seam fail in the harness's own words rather than with
    boto3's `ProfileNotFound` when a driver names a profile against an absent config file.
    `live`-marked tests keep the real environment; `pytest.ini` deselects them.
    """
    if request.node.get_closest_marker("live"):
        return
    absent = tmp_path / "aws-absent"
    monkeypatch.setenv("AWS_CONFIG_FILE", str(absent / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(absent / "credentials"))
    for key in list(os.environ):
        if key in CREDENTIAL_VARIABLES or key.startswith("AWS_CONTAINER_CREDENTIALS_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setattr(arm_credentials, "_default_session", _credential_less_session)
