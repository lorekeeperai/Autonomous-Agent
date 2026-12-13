"""Deploy profile from the toml:
`resolve_aws_profile` - `AWS_PROFILE` in the environment, else the top-level `aws_profile` of
`autonomous_agent.toml`, else the default credential chain - and the two operator-box entry points that
build their boto3 session from it. No AWS: the deploy runs over the fake account of
`test_agentcore_deploy_commands`, the client over a recording invoker factory.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from extensions.agentcore import aws_profile as ap
from extensions.agentcore import client, deploy
from tests.unit.test_agentcore_client import ARN, ID
from tests.unit.test_agentcore_deploy_commands import FakeAccount, _write_config

ROOT = Path(__file__).resolve().parents[2]
SENTENCE_WORDS = ("AWS_PROFILE", "environment", "overrides")


def _operator(tmp_path: Path, body: str = "") -> Path:
    """One operator file: `body` (top-level keys) above the deploy table."""
    deploy_only = _write_config(tmp_path / "deploy-table.toml").read_text(encoding="utf-8")
    path = tmp_path / f"operator-{len(list(tmp_path.glob('operator-*')))}.toml"
    path.write_text(body + deploy_only, encoding="utf-8")
    return path


def _toml(tmp_path: Path, body: str) -> dict[str, str]:
    path = tmp_path / "autonomous_agent.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return {"AA_CONFIG": str(path)}


def _has_sentence(text: str) -> bool:
    """The override rule, as one sentence: `AWS_PROFILE`, `environment` and `overrides` on one line."""
    return any(all(word in line for word in SENTENCE_WORDS) for line in text.splitlines())


def test_resolution_order_and_sources(tmp_path: Path) -> None:
    env = _toml(tmp_path, 'aws_profile = "from-toml"\n')
    # The environment wins over the toml.
    chosen = ap.resolve_aws_profile({**env, "AWS_PROFILE": "from-env"})
    assert chosen == ap.ProfileChoice("from-env", ap.SOURCE_ENV)
    assert chosen.line() == "aws profile: from-env (AWS_PROFILE)"
    # The toml alone.
    chosen = ap.resolve_aws_profile(env)
    assert chosen == ap.ProfileChoice("from-toml", ap.SOURCE_TOML)
    assert chosen.line().startswith("aws profile: from-toml (autonomous_agent.toml")
    assert "AWS_PROFILE" in chosen.line(), "the toml line says what would override it"
    # Neither: the default chain, named.
    absent = {"AA_CONFIG": str(tmp_path / "no-such.toml")}
    chosen = ap.resolve_aws_profile(absent)
    assert chosen == ap.ProfileChoice(None, ap.SOURCE_DEFAULT)
    assert chosen.line() == "aws profile: default credential chain"
    # A blank environment value is unset; a blank toml value too.
    assert ap.resolve_aws_profile({**env, "AWS_PROFILE": "  "}).profile == "from-toml"
    assert ap.resolve_aws_profile(_toml(tmp_path / "b", 'aws_profile = ""\n')).profile is None
    # `AA_CONFIG` points the loader (the cwd's file is never read when it is set).
    other = _toml(tmp_path / "c", 'aws_profile = "third"\n')
    assert ap.resolve_aws_profile(other).profile == "third"
    # A non-string value is refused by name.
    with pytest.raises(ValueError, match="aws_profile"):
        ap.resolve_aws_profile(_toml(tmp_path / "d", "aws_profile = 7\n"))
    # The injected loader is the seam: no file read at all.
    assert (
        ap.resolve_aws_profile({}, load=lambda env: {"aws_profile": "loaded"}).profile == "loaded"
    )
    assert ap.PROFILE_ENV == "AWS_PROFILE" and ap.TOML_KEY == "aws_profile"


def test_deploy_main_builds_its_session_from_the_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account = FakeAccount()
    built: list[dict[str, Any]] = []

    def fake_clients(region: str, profile: str | None = None) -> Any:
        built.append({"region": region, "profile": profile})
        return account.clients

    monkeypatch.setattr(deploy, "boto3_clients", fake_clients)
    common = ["--state", str(tmp_path / "deployment.json"), "plan"]
    env = {"AA_CONFIG": str(_operator(tmp_path, 'aws_profile = "lorekeeper"\n'))}

    lines: list[str] = []
    assert deploy.main(common, env=env, out=lines.append) == 0
    assert built == [{"region": "us-east-1", "profile": "lorekeeper"}]
    assert lines[0].startswith("aws profile: lorekeeper (autonomous_agent.toml"), lines[0]
    assert any(line.startswith("session: account") for line in lines[1:])
    assert any("create" in line for line in lines)

    # The environment overrides the toml.
    built.clear()
    lines.clear()
    assert deploy.main(common, env={**env, "AWS_PROFILE": "other"}, out=lines.append) == 0
    assert built == [{"region": "us-east-1", "profile": "other"}]
    assert lines[0] == "aws profile: other (AWS_PROFILE)"

    # Neither: the default chain, said so.
    built.clear()
    lines.clear()
    assert deploy.main(common, env={"AA_CONFIG": str(_operator(tmp_path))}, out=lines.append) == 0
    assert built == [{"region": "us-east-1", "profile": None}]
    assert lines[0] == "aws profile: default credential chain"

    # Injected clients: nothing is resolved and no profile line is printed.
    built.clear()
    lines.clear()
    assert deploy.main(common, clients=account.clients, env=env, out=lines.append) == 0
    assert built == [] and not any(line.startswith("aws profile") for line in lines)


def test_client_main_passes_the_profile_to_the_invoker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built: list[dict[str, Any]] = []

    def fake_factory(
        runtime_arn: str, region: str | None, qualifier: str = "live", profile: str | None = None
    ) -> Any:
        built.append({"arn": runtime_arn, "region": region, "profile": profile})

        def invoke(payload: Any, *, session_id: str) -> dict[str, Any]:
            return {"invocation_id": session_id, "state": "completed"}

        return invoke

    monkeypatch.setattr(client, "boto3_invoker", fake_factory)
    argv = ["status", "--invocation-id", ID, "--runtime-arn", ARN]
    env = _toml(tmp_path, 'aws_profile = "lorekeeper"\n')

    lines: list[str] = []
    assert client.main(argv, env=env, out=lines.append) == 0
    assert built == [{"arn": ARN, "region": "eu-west-1", "profile": "lorekeeper"}]
    assert lines[0] == ID, "stdout's first line is still the invocation id"
    assert "aws profile: lorekeeper (autonomous_agent.toml" in capsys.readouterr().err

    assert client.main(argv, env={**env, "AWS_PROFILE": "other"}, out=lines.append) == 0
    assert built[-1]["profile"] == "other"
    assert "aws profile: other (AWS_PROFILE)" in capsys.readouterr().err

    assert (
        client.main(argv, env={"AA_CONFIG": str(tmp_path / "absent.toml")}, out=lines.append) == 0
    )
    assert built[-1]["profile"] is None
    assert "aws profile: default credential chain" in capsys.readouterr().err


def test_the_toml_files_and_the_readme_carry_the_rule() -> None:
    example = (ROOT / "autonomous_agent.example.toml").read_text(encoding="utf-8")
    assert re.search(r"(?m)^#\s*aws_profile\s*=", example), "documented as a commented example line"
    assert _has_sentence(example), "the override sentence, on one line"
    assert "extensions.agentcore.deploy" in example and "extensions.agentcore.client" in example
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "aws_profile" in readme and "AWS_PROFILE" in readme


def test_exit_criteria_deploy_profile_from_the_toml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The deploy profile from the toml, end to end."""
    env = _toml(tmp_path, 'aws_profile = "from-toml"\n')
    order = [
        ap.resolve_aws_profile({**env, "AWS_PROFILE": "from-env"}),
        ap.resolve_aws_profile(env),
        ap.resolve_aws_profile({"AA_CONFIG": str(tmp_path / "absent.toml")}),
    ]
    assert [(c.profile, c.source) for c in order] == [
        ("from-env", ap.SOURCE_ENV),
        ("from-toml", ap.SOURCE_TOML),
        (None, ap.SOURCE_DEFAULT),
    ]
    # Both entry points thread the resolved name into their boto3 seam.
    seen: list[str | None] = []
    account = FakeAccount()

    def fake_clients(region: str, profile: str | None = None) -> Any:
        seen.append(profile)
        return account.clients

    def fake_invoker(
        arn: str, region: str | None, qualifier: str = "live", profile: str | None = None
    ) -> Any:
        seen.append(profile)
        return lambda payload, *, session_id: {"invocation_id": session_id, "state": "completed"}

    monkeypatch.setattr(deploy, "boto3_clients", fake_clients)
    config_path = _operator(tmp_path, 'aws_profile = "from-toml"\n')
    assert (
        deploy.main(
            ["--config", str(config_path), "--state", str(tmp_path / "s.json"), "plan"],
            env={},
            out=lambda _s: None,
        )
        == 0
    )
    monkeypatch.setattr(client, "boto3_invoker", fake_invoker)
    assert (
        client.main(
            ["status", "--invocation-id", ID, "--runtime-arn", ARN], env=env, out=lambda _s: None
        )
        == 0
    )
    assert seen == ["from-toml", "from-toml"]
    # The rule is written where the operator reads it.
    for document in ("autonomous_agent.example.toml", "README.md"):
        text = (ROOT / document).read_text(encoding="utf-8")
        assert "aws_profile" in text and "AWS_PROFILE" in text, document
    assert _has_sentence((ROOT / "autonomous_agent.example.toml").read_text(encoding="utf-8"))
