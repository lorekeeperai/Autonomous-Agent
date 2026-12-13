"""Must-haves: the project file holds no machine- or account-specific default.

`artifacts_dir`, `aws_region` and the deploy's `region` are empty in
`autonomous_agent/defaults.toml` and set in the operator's `autonomous_agent.toml`; an unset one is
refused by name before any spend; `check` names what is missing; the example lists them.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from autonomous_agent import arm_provider, config
from autonomous_agent import project_config as pc

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "autonomous_agent.example.toml"
RUN_MUST_HAVES = {
    "lorekeeper_python": "LOREKEEPER_PYTHON",
    "aws_region": "AWS_REGION",
    "artifacts_dir": "AA_ARTIFACTS_DIR",
}
#: Region literals the project file may keep, each with why it is not an account's choice.
REGION_EXCEPTIONS = {
    ("harness", "price_list_region"): "the price-list service answers in this region only",
    ("harness", "mcp", "default_store_region"): "the store server's own fallback, read at import",
}


@pytest.fixture
def no_session_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """The product as a fresh machine meets it: no session value behind the aliases."""
    monkeypatch.setattr(config, "DEFAULT_AWS_REGION", pc.default("aws_region"))
    monkeypatch.setattr(config, "AA_ARTIFACTS_DIR", pc.default("artifacts_dir"))
    monkeypatch.setitem(
        arm_provider.ARM_PROVIDER_ENV,  # type: ignore[arg-type]
        "AWS_REGION",
        pc.default("aws_region"),
    )


def _operator(tmp_path: Path, text: str = "", name: str = "operator.toml") -> dict[str, str]:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return {pc.CONFIG_PATH_ENV: str(path)}


def test_project_file_holds_no_machine_or_account_specific_value() -> None:
    document = pc.load_defaults()
    assert document["artifacts_dir"] == ""
    assert document["aws_region"] == ""
    assert document["agentcore"]["deploy"]["region"] == ""
    offenders = []
    for path, value in pc.leaf_paths(document).items():
        values = value if isinstance(value, list) else [value]
        for item in values:
            if not isinstance(item, str):
                continue
            home = re.search(r"/home/([^/\s:\"]+)", item)
            if home and home.group(1) != "agent":
                offenders.append((path, item, "a user's home directory"))
            if re.search(r"\b\d{12}\b", item):
                offenders.append((path, item, "an account id"))
            if re.search(r"\b(vpc|subnet|sg|nat|fs)-[0-9a-f]{8,}", item) or "arn:aws" in item:
                offenders.append((path, item, "a resource id"))
            if re.search(r"\b[a-z]{2}(-gov)?-[a-z]+-\d\b", item) and path not in REGION_EXCEPTIONS:
                offenders.append((path, item, "a region"))
    assert offenders == []
    # The exceptions are real keys, so the list cannot outlive what it excuses.
    for path in REGION_EXCEPTIONS:
        assert pc.lookup(document, path)


@pytest.mark.parametrize("key", sorted(RUN_MUST_HAVES))
def test_run_must_haves_are_refused_by_name(
    key: str, tmp_path: Path, no_session_values: None
) -> None:
    present = {
        "lorekeeper_python": 'lorekeeper_python = "/lk/python"\n',
        "aws_region": 'aws_region = "eu-west-1"\n',
        "artifacts_dir": f'artifacts_dir = "{tmp_path}/artifacts"\n',
    }
    env = _operator(tmp_path, "".join(text for name, text in present.items() if name != key))
    with pytest.raises(ValueError) as refused:
        config.Settings.from_env(env)
    message = str(refused.value)
    assert key in message or RUN_MUST_HAVES[key] in message
    assert RUN_MUST_HAVES[key] in message
    assert "operator.toml" in message or pc.CONFIG_FILENAME in message


def test_an_environment_variable_or_the_operator_file_satisfies_a_must_have(
    tmp_path: Path, no_session_values: None
) -> None:
    from_file = _operator(
        tmp_path,
        'lorekeeper_python = "/lk/python"\naws_region = "eu-west-1"\n'
        f'artifacts_dir = "{tmp_path}/from-file"\n',
    )
    settings = config.Settings.from_env(from_file)
    assert settings.aws_region == "eu-west-1"
    assert settings.artifacts_dir == tmp_path / "from-file"
    from_env = {
        **_operator(tmp_path, "", "empty-operator.toml"),
        "LOREKEEPER_PYTHON": "/lk/python",
        "AWS_REGION": "ap-south-1",
        "AA_ARTIFACTS_DIR": str(tmp_path / "from-env"),
    }
    settings = config.Settings.from_env(from_env)
    assert settings.aws_region == "ap-south-1"
    assert settings.artifacts_dir == tmp_path / "from-env"
    # The variable wins over the file.
    both = {**from_file, "AWS_REGION": "ap-south-1"}
    assert config.Settings.from_env(both).aws_region == "ap-south-1"


def test_hosted_settings_build_without_an_operator_file(
    tmp_path: Path, no_session_values: None
) -> None:
    env = {
        pc.CONFIG_PATH_ENV: str(tmp_path / "none.toml"),
        "AA_AGENT_BACKEND": "agentcore",
        "AWS_REGION": "eu-central-1",
    }
    settings = config.Settings.from_env(env)
    assert settings.aws_region == "eu-central-1"
    hosted = pc.default("artifacts_dir", "agentcore")
    assert hosted.startswith(pc.default("efs_root", "agentcore") + "/")
    assert settings.artifacts_dir == Path(hosted)
    # Without the runtime's region the hosted side is refused too: no scope default stands in.
    del env["AWS_REGION"]
    with pytest.raises(ValueError, match="AWS_REGION"):
        config.Settings.from_env(env)


def test_no_reader_sends_an_empty_region(tmp_path: Path, no_session_values: None) -> None:
    env = _operator(tmp_path, "")
    with pytest.raises(ValueError, match="AWS_REGION"):
        arm_provider.provider_region(env)
    assert arm_provider.provider_region({**env, "AWS_REGION": "eu-west-1"}) == "eu-west-1"
    assert (
        arm_provider.provider_region(
            _operator(tmp_path, 'aws_region = "eu-north-1"\n', "north-operator.toml")
        )
        == "eu-north-1"
    )
    from autonomous_agent import credentials

    with pytest.raises(ValueError, match="AWS_REGION"):
        credentials._region(env)
    # No reader falls back to the alias's value directly, nor to a region literal.
    offenders = []
    for package in pc.SOURCE_PACKAGES:
        for source in sorted((REPO / package).rglob("*.py")):
            if "tests" in source.parts or "runs" in source.parts:
                continue
            text = source.read_text(encoding="utf-8")
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.BoolOp)
                    and isinstance(node.op, ast.Or)
                    and any(
                        isinstance(value, ast.Constant)
                        and isinstance(value.value, str)
                        and re.fullmatch(r"[a-z]{2}(-gov)?-[a-z]+-\d", value.value)
                        for value in node.values
                    )
                ):
                    offenders.append(f"{source.relative_to(REPO)}:{node.lineno} region literal")
                if (
                    isinstance(node, ast.Subscript)
                    and isinstance(node.slice, ast.Constant)
                    and node.slice.value == "AWS_REGION"
                    and isinstance(node.value, ast.Name)
                    and node.value.id in {"ARM_PROVIDER_ENV", "_ARM_PROVIDER_ENV"}
                    and source.name != "arm_provider.py"
                ):
                    offenders.append(f"{source.relative_to(REPO)}:{node.lineno} alias read")
    assert offenders == []


def test_check_names_missing_must_haves_and_exits_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_session_values: None,
) -> None:
    missing = tmp_path / "none.toml"
    monkeypatch.setenv(pc.CONFIG_PATH_ENV, str(missing))
    for variable in RUN_MUST_HAVES.values():
        monkeypatch.delenv(variable, raising=False)
    assert pc.main(["check"]) == 1
    out = capsys.readouterr()
    text = out.out + out.err
    for key, variable in RUN_MUST_HAVES.items():
        assert f"must-have not set: {key} (set it in {missing} or {variable})" in text
    assert "must-have for a deploy not set: agentcore.deploy.region" in text
    # The operator's file or the environment satisfies them; the deploy ones never change the exit.
    operator = tmp_path / "operator.toml"
    operator.write_text(
        f'lorekeeper_python = "/lk/python"\nartifacts_dir = "{tmp_path}"\n', encoding="utf-8"
    )
    monkeypatch.setenv(pc.CONFIG_PATH_ENV, str(operator))
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    assert pc.main(["check"]) == 0
    out = capsys.readouterr()
    assert "must-have not set" not in out.out + out.err
    assert "must-have for a deploy not set: agentcore.deploy.account" in out.out + out.err


def test_must_have_keys_are_the_listed_ones() -> None:
    assert dict(pc.MUST_HAVE_KEYS["run"]) == RUN_MUST_HAVES
    deploy = [key for key, _variable in pc.MUST_HAVE_KEYS["deploy"]]
    assert deploy[:5] == [
        "agentcore.deploy.region",
        "agentcore.deploy.account",
        "agentcore.deploy.vpc_id",
        "agentcore.deploy.subnets",
        "agentcore.deploy.image_tag",
    ]


def test_the_example_lists_the_must_haves() -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    assert "Must-haves on a fresh instance or account" in text
    start = text.index("Must-haves on a fresh instance or account")
    block = text[start : start + 3000]
    for key, variable in RUN_MUST_HAVES.items():
        assert key in block and variable in block
    for key in ("region", "account", "vpc_id", "subnets", "image_tag", "LOREKEEPER_S3_KB_BUCKET"):
        assert key in block
    assert "autonomous_agent/defaults.toml" in block
