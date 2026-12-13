"""Every parent image is named by the deployment's registry, and every build pushes what it built.

The Dockerfiles are read as text; the registry helper runs against a scripted registry client
and a recording process runner, so nothing is built, pulled or pushed.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import pytest

from autonomous_agent.harness import harness_config
from extensions.agentcore import image_registry

ROOT = Path(__file__).resolve().parents[2]
ROLE_IMAGES = ROOT / "autonomous_agent" / "images"
ARM_IMAGE = ROOT / "autonomous_agent" / "harness" / "arm_image"
HOSTED_IMAGES = ROOT / "extensions" / "agentcore" / "images"
DOCKERFILES = sorted(
    [
        *ROLE_IMAGES.glob("*.Dockerfile"),
        ARM_IMAGE / "Dockerfile",
        *HOSTED_IMAGES.glob("*.Dockerfile"),
    ]
)
BUILD_SCRIPTS = (ROLE_IMAGES / "build.sh", ARM_IMAGE / "build.sh", HOSTED_IMAGES / "build.sh")

HOST = "111122223333.dkr.ecr.eu-west-1.amazonaws.com"
BASE = f"{HOST}/aa"
FIXTURE_WORD = "registry-fixture-value"


class NotFound(Exception):
    """The registry's answer for a repository it does not hold."""

    response: ClassVar[dict[str, Any]] = {"Error": {"Code": "RepositoryNotFoundException"}}


class ScriptedRegistry:
    """A registry client that knows `existing` repositories and records every call."""

    def __init__(self, existing: Sequence[str] = ()) -> None:
        self.existing = set(existing)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def describe_repositories(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("describe_repositories", params))
        name = params["repositoryNames"][0]
        if name not in self.existing:
            raise NotFound(name)
        return {"repositories": [{"repositoryName": name}]}

    def create_repository(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("create_repository", params))
        self.existing.add(params["repositoryName"])
        return {"repository": {"repositoryName": params["repositoryName"]}}

    def get_authorization_token(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("get_authorization_token", params))
        token = base64.b64encode(f"AWS:{FIXTURE_WORD}".encode()).decode()
        return {
            "authorizationData": [{"authorizationToken": token, "proxyEndpoint": f"https://{HOST}"}]
        }


class Identity:
    def __init__(self, account: str) -> None:
        self.account = account

    def get_caller_identity(self) -> dict[str, Any]:
        return {"Account": self.account, "Arn": "arn:aws:iam::x:role/r"}


class Recorder:
    """A process runner that records every argument vector and what was sent on stdin."""

    def __init__(self) -> None:
        self.argvs: list[list[str]] = []
        self.inputs: list[str | None] = []

    def __call__(self, argv: Sequence[str], **kwargs: Any) -> Any:
        self.argvs.append(list(argv))
        self.inputs.append(kwargs.get("input"))

        class Done:
            returncode = 0
            stdout = "latest: digest: sha256:" + "a" * 64 + " size: 1\n"
            stderr = ""

        return Done()


def registry(
    existing: Sequence[str] = (),
) -> tuple[image_registry.Registry, ScriptedRegistry, Recorder]:
    client = ScriptedRegistry(existing)
    run = Recorder()
    lines: list[str] = []
    return (
        image_registry.Registry(
            image_registry.RegistryName(HOST, "aa", "test"),
            ecr=client,
            sts=Identity("111122223333"),
            run=run,
            out=lines.append,
        ),
        client,
        run,
    )


def from_lines(path: Path) -> list[str]:
    return re.findall(r"(?m)^FROM\s+(\S+)", path.read_text(encoding="utf-8"))


def test_every_from_names_the_registry_or_the_public_ecr_base() -> None:
    assert len(DOCKERFILES) == 10
    for path in DOCKERFILES:
        text = path.read_text(encoding="utf-8")
        stages = set(re.findall(r"(?m)^FROM\s+\S+\s+AS\s+(\S+)", text))
        parents = from_lines(path)
        assert parents, path
        for parent in parents:
            if parent == "scratch" or parent in stages or parent.startswith("public.ecr.aws/"):
                continue
            assert parent.startswith("${AA_REGISTRY}/"), f"{path.name}: FROM {parent}"
        if any(parent.startswith("${AA_REGISTRY}/") for parent in parents):
            before_first = text.split("\nFROM ", 1)[0]
            # Declared before the first stage, and with no default: an unset argument is a
            # build failure, never a bare name.
            assert re.search(r"(?m)^ARG AA_REGISTRY$", before_first), path.name
            assert not re.search(r"(?m)^ARG AA_REGISTRY=", text), path.name


def test_a_build_without_a_registry_is_refused_before_anything_is_built(tmp_path: Path) -> None:
    empty = tmp_path / "operator.toml"
    empty.write_text("", encoding="utf-8")
    env = {"AA_CONFIG": str(empty)}
    with pytest.raises(image_registry.RegistryError) as refusal:
        image_registry.resolve(env)
    message = str(refusal.value)
    assert "[harness.images] registry" in message and image_registry.REGISTRY_ENV in message
    assert "[agentcore.deploy]" in message and "\n" not in message

    lines: list[str] = []
    assert image_registry.main(["base"], env=env, out=lines.append, err=lines.append) == 2
    assert len(lines) == 1 and "registry" in lines[0]

    # Each build script asks for the registry before its first build.
    for script in BUILD_SCRIPTS:
        text = script.read_text(encoding="utf-8")
        code = "\n".join(line for line in text.split("\n") if not line.lstrip().startswith("#"))
        asked = code.index("image_registry base")
        assert asked < code.index("docker build"), script


def test_the_registry_is_the_explicit_setting_then_the_deploy_table(tmp_path: Path) -> None:
    operator = tmp_path / "operator.toml"
    operator.write_text(
        '[agentcore.deploy]\naccount = "111122223333"\nregion = "eu-west-1"\n', encoding="utf-8"
    )
    derived = image_registry.resolve({"AA_CONFIG": str(operator)})
    assert (derived.host, derived.base) == (HOST, BASE)
    assert "agentcore.deploy" in derived.source

    other = "444455556666.dkr.ecr.us-east-2.amazonaws.com"
    operator.write_text(
        f'[harness.images]\nregistry = "{other}"\n'
        '[agentcore.deploy]\naccount = "111122223333"\nregion = "eu-west-1"\n',
        encoding="utf-8",
    )
    assert image_registry.resolve({"AA_CONFIG": str(operator)}).host == other

    named = image_registry.resolve({"AA_CONFIG": str(operator), image_registry.REGISTRY_ENV: HOST})
    assert named.host == HOST and named.source == image_registry.REGISTRY_ENV
    assert (named.account, named.region) == ("111122223333", "eu-west-1")

    with pytest.raises(image_registry.RegistryError):
        image_registry.resolve(
            {"AA_CONFIG": str(operator), image_registry.REGISTRY_ENV: "docker.io"}
        )


def test_each_built_image_is_tagged_and_pushed_to_the_registry() -> None:
    target, _, run = registry(existing=["aa/aa-base"])
    target.push("aa-base:2026-09")
    assert ["docker", "tag", "aa-base:2026-09", f"{BASE}/aa-base:2026-09"] in run.argvs
    assert ["docker", "push", f"{BASE}/aa-base:2026-09"] in run.argvs
    assert run.argvs.index(
        ["docker", "tag", "aa-base:2026-09", f"{BASE}/aa-base:2026-09"]
    ) < run.argvs.index(["docker", "push", f"{BASE}/aa-base:2026-09"])

    # A child is built on what the registry holds: the parent is pulled and keeps its local name.
    target.pull("aa-base:2026-09")
    assert ["docker", "pull", f"{BASE}/aa-base:2026-09"] in run.argvs
    assert run.argvs[-1] == ["docker", "tag", f"{BASE}/aa-base:2026-09", "aa-base:2026-09"]

    # Every image a script builds is pushed by that script.
    roles = (ROLE_IMAGES / "build.sh").read_text(encoding="utf-8")
    for image in ("base_image", "business_image", "architect_image", "developer_image"):
        assert f'publish "${image}"' in roles, image
    assert 'publish "$image"' in (ARM_IMAGE / "build.sh").read_text(encoding="utf-8")
    hosted = (HOSTED_IMAGES / "build.sh").read_text(encoding="utf-8")
    assert 'publish "$tag"' in hosted
    # The children are handed the registry they build on.
    assert roles.count('--build-arg AA_REGISTRY="$registry_base"') == 1
    assert hosted.count('--build-arg AA_REGISTRY="$registry_base"') == 1


def test_a_missing_repository_is_created() -> None:
    target, client, _ = registry(existing=["aa/aa-base"])
    target.push("aa-base:2026-09")
    assert [name for name, _ in client.calls if name == "create_repository"] == []

    target.push("aa-developer:2026-09")
    created = [params for name, params in client.calls if name == "create_repository"]
    assert len(created) == 1
    assert created[0]["repositoryName"] == "aa/aa-developer"
    assert created[0]["imageScanningConfiguration"] == {"scanOnPush": True}
    assert created[0]["imageTagMutability"] == "MUTABLE"


def test_the_registry_password_never_enters_an_argument_vector() -> None:
    target, _, run = registry()
    target.login()
    login = next(argv for argv in run.argvs if argv[:2] == ["docker", "login"])
    assert login == ["docker", "login", "--username", "AWS", "--password-stdin", HOST]
    assert all(FIXTURE_WORD not in word for argv in run.argvs for word in argv)
    assert FIXTURE_WORD in [value for value in run.inputs if value]


def test_a_session_of_another_account_is_refused() -> None:
    target, _, run = registry()
    target.sts = Identity("999900001111")
    with pytest.raises(image_registry.RegistryError) as refusal:
        target.login()
    assert "999900001111" in str(refusal.value) and "111122223333" in str(refusal.value)
    assert run.argvs == []


def test_the_local_names_containers_start_by_are_unchanged() -> None:
    assert harness_config.default("images.arm") == "aa-arm:2026-09"
    assert harness_config.default("images.registry") == ""
    roles = (ROLE_IMAGES / "build.sh").read_text(encoding="utf-8")
    for line in (
        'base_image="aa-base:2026-09"',
        'business_image="${AA_ROLE_IMAGE_BUSINESS:-aa-business:2026-09}"',
        'architect_image="${AA_ROLE_IMAGE_ARCHITECT_DESIGN:-aa-architect:2026-09}"',
        'developer_image="${AA_ROLE_IMAGE_DEVELOPER:-aa-developer:2026-09}"',
    ):
        assert line in roles, line
    assert 'image="${AA_ARM_IMAGE:-aa-arm:2026-09}"' in (ARM_IMAGE / "build.sh").read_text(
        encoding="utf-8"
    )
    hosted = (HOSTED_IMAGES / "build.sh").read_text(encoding="utf-8")
    for parent in ("aa-business", "aa-architect", "aa-developer", "aa-arm"):
        assert f"={parent}:2026-09" in hosted, parent
    # The local name is the registry name without the registry in front.
    assert image_registry.reference(BASE, "aa-arm:2026-09") == f"{BASE}/aa-arm:2026-09"
    assert (
        image_registry.repository("aa", "aa-agentcore-arm:2026-11-abc1234") == "aa/aa-agentcore-arm"
    )


def test_the_cleanup_keeps_the_registry_names_of_parents_and_of_kept_stamps() -> None:
    from extensions.agentcore import image_cleanup

    lines = [
        f"{BASE}/aa-base:2026-09",
        f"{BASE}/aa-arm:2026-09",
        f"{BASE}/aa-agentcore-developer:2026-11-aaaaaaa",
        f"{BASE}/aa-agentcore-developer:2026-10-bbbbbbb",
        "aa-developer:2026-09",
    ]
    result = image_cleanup.plan(lines, keep=["2026-11-aaaaaaa"])
    assert result.kept == [f"{BASE}/aa-agentcore-developer:2026-11-aaaaaaa"]
    assert result.delete == [f"{BASE}/aa-agentcore-developer:2026-10-bbbbbbb"]
    assert set(result.skipped) == {
        f"{BASE}/aa-base:2026-09",
        f"{BASE}/aa-arm:2026-09",
        "aa-developer:2026-09",
    }
