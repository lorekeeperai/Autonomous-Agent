"""The registry the image builds push to and build on.

Every image this project builds is pushed to the deployment's own ECR registry under
`<host>/<prefix>/<local name>`, and every Dockerfile that builds on one of them names it there, so a
parent can never resolve to another registry. The local names (`aa-base:2026-09`,
`aa-agentcore-developer:<stamp>`) stay: a registry name is the local name with `<host>/<prefix>/`
in front.

The registry host is `<account-id>.dkr.ecr.<region>.amazonaws.com`, resolved in this order:
`AA_IMAGE_REGISTRY` in the environment, `[harness.images] registry` of the project file under the
operator's file, then `[agentcore.deploy] account` and `region`. The prefix is
`[agentcore.deploy] ecr_prefix`. With no host resolvable a build is refused before it starts.

CLI, called by the three build scripts from the checkout root:

    python -m extensions.agentcore.image_registry base           # prints <host>/<prefix>; no AWS call
    python -m extensions.agentcore.image_registry login          # checks the account, logs docker in
    python -m extensions.agentcore.image_registry push TAG...    # creates the repository when missing
    python -m extensions.agentcore.image_registry pull TAG...    # pulls and re-tags the local name

`login`, `push` and `pull` run under the profile the deploy uses and print `aws profile: …` first.
The registry password goes to `docker login` on stdin; only the credentials' expiry is printed.
"""

from __future__ import annotations

import argparse
import base64
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from autonomous_agent import project_config
from autonomous_agent.credentials import CredentialsUnavailable, expiry_time
from autonomous_agent.harness import harness_config
from extensions.agentcore.aws_profile import resolve_aws_profile
from extensions.agentcore.builders_storage import ecr_repository_params_named
from extensions.agentcore.deploy import (
    DOCKER,
    ECR_USERNAME,
    DeployError,
    run_docker_login,
    run_docker_push,
)
from extensions.agentcore.deploy_config import DeployConfig

#: The environment variable that names the registry host.
REGISTRY_ENV = "AA_IMAGE_REGISTRY"
#: The project-file key that names it, under `[harness]`.
REGISTRY_KEY = "images.registry"
#: `<account-id>.dkr.ecr.<region>.amazonaws.com`, with an optional partition suffix.
HOST_PATTERN = re.compile(r"^(\d{12})\.dkr\.ecr\.([a-z0-9-]+)\.amazonaws\.com(?:\.cn)?$")
#: The answer of the registry for a repository it does not hold.
REPOSITORY_NOT_FOUND = "RepositoryNotFoundException"

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_CONFIGURATION = 2

Runner = Callable[..., Any]
Say = Callable[[str], object]


class RegistryError(ValueError):
    """No registry is configured, or the session cannot use the configured one."""


@dataclass(frozen=True)
class RegistryName:
    """The registry host, the namespace under it, and which setting named the host."""

    host: str
    prefix: str
    source: str

    @property
    def base(self) -> str:
        """`<host>/<prefix>`: what a local name is prefixed with, and the `AA_REGISTRY` build argument."""
        return f"{self.host}/{self.prefix}"

    @property
    def account(self) -> str:
        return _host_parts(self.host)[0]

    @property
    def region(self) -> str:
        return _host_parts(self.host)[1]


def _host_parts(host: str) -> tuple[str, str]:
    match = HOST_PATTERN.match(host)
    if match is None:
        raise RegistryError(
            f"{host!r} is not an ECR registry host; it reads <account-id>.dkr.ecr.<region>.amazonaws.com"
        )
    return match.group(1), match.group(2)


def reference(base: str, local: str) -> str:
    """The registry name of the local image `local` (`name:tag`)."""
    return f"{base}/{local}"


def repository(prefix: str, local: str) -> str:
    """The repository the local image `local` is pushed to: `<prefix>/<name>`, without the tag."""
    return f"{prefix}/{local.rsplit(':', 1)[0]}"


def resolve(env: Mapping[str, str] | None = None) -> RegistryName:
    """The registry of this checkout, or a `RegistryError` naming every place it can be set."""
    environ = dict(os.environ if env is None else env)
    document = project_config.resolve(project_config.merged(environ), "agentcore")
    deploy = document.get(project_config.DEPLOY_TABLE, {})
    deploy = deploy if isinstance(deploy, Mapping) else {}
    prefix = str(deploy.get("ecr_prefix") or "").strip("/")

    host = (environ.get(REGISTRY_ENV) or "").strip()
    source = REGISTRY_ENV
    if not host:
        host = str(harness_config.value("images.registry", None, environ) or "").strip()
        source = "[harness.images] registry"
    if not host:
        account = str(deploy.get("account") or "").strip()
        region = str(deploy.get("region") or "").strip()
        if account and region:
            host = f"{account}.dkr.ecr.{region}.amazonaws.com"
            source = "[agentcore.deploy] account and region"
    if not host:
        raise RegistryError(
            "no image registry is configured: set [harness.images] registry (or "
            f"{REGISTRY_ENV}) to <account-id>.dkr.ecr.<region>.amazonaws.com, or [agentcore.deploy] "
            f"account and region, in {project_config.operator_path(environ)}"
        )
    _host_parts(host)
    if not prefix:
        raise RegistryError(
            "[agentcore.deploy] ecr_prefix is empty; it names the images' namespace"
        )
    return RegistryName(host=host, prefix=prefix, source=source)


def _error_code(exc: BaseException) -> str:
    response = getattr(exc, "response", None)
    if isinstance(response, Mapping):
        error = response.get("Error")
        if isinstance(error, Mapping):
            return str(error.get("Code", ""))
    return ""


def _creation_settings(env: Mapping[str, str]) -> tuple[Mapping[str, str], str | None]:
    """The operator's tags and KMS key for a new repository; none when the deploy table is incomplete."""
    try:
        config = DeployConfig.load(env=env)
    except ValueError:
        return {}, None
    return config.tags, config.kms_key_arn


@dataclass
class Registry:
    """The registry seen through one session: account check, login, push and pull."""

    name: RegistryName
    ecr: Any
    sts: Any
    run: Runner = subprocess.run
    out: Say = print
    session: Any = None
    tags: Mapping[str, str] = field(default_factory=dict)
    kms_key_arn: str | None = None
    _checked: bool = False

    def check_account(self) -> None:
        """The session's account must be the registry's; prints the credentials' expiry only."""
        if self._checked:
            return
        account = str(self.sts.get_caller_identity().get("Account", ""))
        if account != self.name.account:
            raise RegistryError(
                f"the session's account is {account or 'unknown'}, the registry {self.name.host} "
                f"belongs to {self.name.account}: authenticate the session for that account"
            )
        self.out(f"session: account {account}; Expiration {self._expiration()}")
        self._checked = True

    def _expiration(self) -> str:
        if self.session is None:
            return "unknown"
        try:
            expiry = expiry_time(self.session)
        except CredentialsUnavailable:
            return "unknown"
        return expiry.isoformat() if expiry is not None else "none (long-lived credentials)"

    def login(self) -> None:
        """`docker login` to the registry, the password on stdin."""
        self.check_account()
        answer = self.ecr.get_authorization_token()
        data = (answer.get("authorizationData") or [{}])[0]
        try:
            decoded = base64.b64decode(data["authorizationToken"]).decode("utf-8")
        except (KeyError, ValueError, UnicodeDecodeError) as exc:
            raise RegistryError("the registry answered no usable authorization token") from exc
        username, _, password = decoded.partition(":")
        run_docker_login(self.name.host, username or ECR_USERNAME, password, run=self.run)
        self.out(f"login: {self.name.host} ok")

    def ensure_repository(self, local: str) -> str:
        """The repository of `local`, created when the registry does not hold it."""
        name = repository(self.name.prefix, local)
        try:
            self.ecr.describe_repositories(repositoryNames=[name])
        except Exception as exc:
            if _error_code(exc) != REPOSITORY_NOT_FOUND:
                raise
            self.ecr.create_repository(
                **ecr_repository_params_named(name, self.tags, self.kms_key_arn)
            )
            self.out(f"repository: {name} created")
        return name

    def push(self, local: str) -> str:
        """Tag `local` with its registry name and push it; the pushed digest."""
        self.check_account()
        self.ensure_repository(local)
        uri = reference(self.name.base, local)
        digest = run_docker_push(local, uri, run=self.run)
        self.out(f"push: {uri} {digest}")
        return digest

    def pull(self, local: str) -> None:
        """Pull the registry's copy of `local` and give it the local name again, so that what a
        child is built on, and what is started under the local name, is what the registry holds."""
        self.check_account()
        uri = reference(self.name.base, local)
        text: dict[str, Any] = {"capture_output": True, "text": True, "encoding": "utf-8"}
        try:
            self.run([DOCKER, "pull", uri], check=True, **text)
            self.run([DOCKER, "tag", uri, local], check=True, **text)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or "").strip() if isinstance(exc.stderr, str) else ""
            raise DeployError(
                f"docker {exc.cmd[1] if len(exc.cmd) > 1 else ''} {uri} exited {exc.returncode}"
                + (f": {detail[-1000:]}" if detail else "")
            ) from exc
        self.out(f"pull: {uri}")


def open_registry(name: RegistryName, env: Mapping[str, str], *, out: Say = print) -> Registry:
    """The registry over one session in its region, under the profile the deploy uses."""
    import boto3

    choice = resolve_aws_profile(env)
    out(choice.line())
    session = boto3.Session(region_name=name.region, profile_name=choice.profile)
    tags, kms_key_arn = _creation_settings(env)
    return Registry(
        name,
        ecr=session.client("ecr"),
        sts=session.client("sts"),
        out=out,
        session=session,
        tags=tags,
        kms_key_arn=kms_key_arn,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m extensions.agentcore.image_registry",
        description="The ECR registry the image builds push to and build on.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser("base", help="print <host>/<prefix>, the prefix of every registry name")
    commands.add_parser("login", help="check the session's account and log docker in")
    for word, text in (
        ("push", "tag each local image with its registry name and push it"),
        ("pull", "pull each image from the registry and give it its local name"),
    ):
        command = commands.add_parser(word, help=text)
        command.add_argument("images", nargs="+", metavar="NAME:TAG")
    return parser


def _stderr(line: str) -> None:
    print(line, file=sys.stderr)


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    out: Say = print,
    err: Say = _stderr,
    registry: Registry | None = None,
) -> int:
    """Run one command. A missing or malformed registry is exit 2 with one line; a failed push or
    pull is exit 1 with one line."""
    args = _parser().parse_args(list(argv) if argv is not None else None)
    environ = dict(os.environ if env is None else env)
    try:
        name = resolve(environ)
        if args.command == "base":
            out(name.base)
            return EXIT_OK
        target = registry if registry is not None else open_registry(name, environ, out=err)
        if args.command == "login":
            target.login()
        elif args.command == "push":
            for image in args.images:
                target.push(image)
        else:
            for image in args.images:
                target.pull(image)
    except RegistryError as exc:
        err(f"image registry: {exc}")
        return EXIT_CONFIGURATION
    except ValueError as exc:
        err(f"image registry: {exc}")
        return EXIT_CONFIGURATION
    except DeployError as exc:
        err(f"image registry: {exc}")
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover - the entry point
    sys.exit(main())
