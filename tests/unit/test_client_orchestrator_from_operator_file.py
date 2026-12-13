"""The client finds the orchestrator runtime in the operator file when nothing else names it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autonomous_agent import project_config
from extensions.agentcore import client

ROOT = Path(__file__).resolve().parents[2]
ARN = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/aa_orchestrator-abc"
KEY = "orchestrator_runtime_arn"
ENV_KEY = "AA_AGENTCORE_RUNTIME_ARN_ORCHESTRATOR"


def _env(tmp_path: Path, text: str) -> dict[str, str]:
    path = tmp_path / "autonomous_agent.toml"
    path.write_text(text, encoding="utf-8")
    return {"AA_CONFIG": str(path)}


def _record(tmp_path: Path, arn: str) -> Path:
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps({"runtimes": {"orchestrator": {"arn": arn}}}), encoding="utf-8")
    return path


def test_the_operator_file_names_the_orchestrator_when_nothing_else_does(tmp_path: Path) -> None:
    env = _env(tmp_path, f'{KEY} = "{ARN}"\n')
    assert client.resolve_runtime_arn(None, tmp_path / "absent.json", env) == ARN


def test_flag_record_and_environment_each_win_over_the_operator_file(tmp_path: Path) -> None:
    env = _env(tmp_path, f'{KEY} = "{ARN}"\n')
    absent = tmp_path / "absent.json"
    assert client.resolve_runtime_arn("flag", absent, env) == "flag"
    assert client.resolve_runtime_arn(None, _record(tmp_path, "recorded"), env) == "recorded"
    assert client.resolve_runtime_arn(None, absent, {**env, ENV_KEY: "from-env"}) == "from-env"


def test_the_refusal_names_the_four_sources(tmp_path: Path) -> None:
    env = _env(tmp_path, f'{KEY} = "  "\n')
    with pytest.raises(client.ClientConfigurationError) as refusal:
        client.resolve_runtime_arn(None, tmp_path / "absent.json", env)
    message = str(refusal.value)
    for source in ("--runtime-arn", "absent.json", ENV_KEY, KEY, "autonomous_agent.toml"):
        assert source in message, source
    with pytest.raises(client.ClientConfigurationError, match="must be a string"):
        client.resolve_runtime_arn(None, tmp_path / "absent.json", _env(tmp_path, f"{KEY} = 3\n"))


def test_the_key_stays_on_the_operator_machine() -> None:
    assert KEY in project_config.HOST_ONLY_KEYS
    defaults = (ROOT / "autonomous_agent" / "defaults.toml").read_text(encoding="utf-8")
    assert f'\n{KEY} = ""\n' in defaults
    example = (ROOT / "autonomous_agent.example.toml").read_text(encoding="utf-8")
    assert f"#   {KEY} = " in example


def test_the_guide_says_what_a_launch_only_machine_needs() -> None:
    guide = (ROOT / "docs" / "operator-guide.md").read_text(encoding="utf-8")
    start = guide.index("## Deploying to AgentCore")
    section = guide[start : guide.index("\n## ", start + 1)]
    for phrase in (KEY, "deployment.json", "without deploying"):
        assert phrase in section, phrase
    checklist = guide[guide.index("## Running arm X on AgentCore") :]
    assert KEY in checklist
