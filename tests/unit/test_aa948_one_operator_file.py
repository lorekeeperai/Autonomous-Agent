"""One operator file.

The AgentCore deploy reads its input from one place - the `[agentcore.deploy]` table of the merged
document: the project file's defaults (`autonomous_agent/defaults.toml`) under the operator's
`autonomous_agent.toml`. No layer of the loader reads a deploy-only file
`extensions/agentcore/agentcore.toml`, and one found there is refused before any AWS call rather
than ignored. The example of every deploy key lives in `autonomous_agent.example.toml`.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import tomllib
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import project_config
from autonomous_agent.credentials import STORE_KEYS, STORE_LOCAL_KEY
from extensions.agentcore import deploy, deploy_config
from extensions.agentcore.constants import MAX_LIFETIME_S
from extensions.agentcore.deploy_config import DeployConfig, Lifecycle

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "autonomous_agent.example.toml"
PACKAGES = ("autonomous_agent", "extensions")

#: What an operator must write: the keys with no sensible default (`region` among them).
REQUIRED = """\
[agentcore.deploy]
region = "us-east-1"
account = "123456789012"
vpc_id = "vpc-0123456789abcdef0"
subnets = ["subnet-0123456789abcdef0", "subnet-0123456789abcdef1"]
image_tag = "2026-11-abc1234"

[agentcore.deploy.store]
LOREKEEPER_S3_KB_BUCKET = "kb-bucket"
"""


def _operator(tmp_path: Path, text: str) -> tuple[Path, dict[str, str]]:
    path = tmp_path / "autonomous_agent.toml"
    path.write_text(text, encoding="utf-8")
    return path, {project_config.CONFIG_PATH_ENV: str(path)}


@pytest.fixture(autouse=True)
def _no_leftover_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The refused path of this checkout may hold an operator's file: name a missing one."""
    monkeypatch.setattr(deploy_config, "RETIRED_PATH", tmp_path / "no-such" / "agentcore.toml")


def test_deploy_defaults_are_the_project_files(tmp_path: Path) -> None:
    _, env = _operator(tmp_path, REQUIRED)
    config = DeployConfig.load(env=env)
    deploy_table = project_config.default("deploy", "agentcore")

    # The region is a must-have: the operator's, not the project file's.
    assert config.region == "us-east-1"
    assert deploy_table["region"] == ""
    assert config.ecr_prefix == deploy_table["ecr_prefix"] == "aa"
    assert config.name_prefix == deploy_table["name_prefix"] == "aa"
    assert config.memory_expiry_days == deploy_table["memory_expiry_days"] == 30
    assert deploy_table["kms_key_arn"] == "" and config.kms_key_arn is None
    assert config.lifecycle == Lifecycle(
        idle_timeout_s=deploy_table["lifecycle"]["idle_timeout_s"],
        max_lifetime_s=deploy_table["lifecycle"]["max_lifetime_s"],
    )
    assert (config.lifecycle.idle_timeout_s, config.lifecycle.max_lifetime_s) == (900, 28800)
    assert dict(config.tags) == {} == deploy_table["tags"]
    # The default model is written once, under `[models]`: an empty list here means that id.
    assert deploy_table["model_ids"] == []
    assert config.model_ids == (project_config.default("models.default"),)
    # What the operator wrote is what the deploy reads.
    assert config.account == "123456789012"
    assert config.image_tag == "2026-11-abc1234"
    assert dict(config.store) == {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket"}


def test_the_keys_without_a_default_are_empty_in_the_project_file() -> None:
    deploy_table = project_config.default("deploy", "agentcore")
    keys = ("region", "account", "vpc_id", "subnets", "image_tag")
    assert [deploy_table[key] for key in keys] == [
        "",
        "",
        "",
        [],
        "",
    ]
    assert set(deploy_table["store"].values()) == {""}
    assert (
        project_config.check_document(project_config.DEFAULTS_PATH.read_text(encoding="utf-8"))
        == []
    )


def test_operator_table_overrides_a_default_key_by_key(tmp_path: Path) -> None:
    text = REQUIRED.replace(
        'image_tag = "2026-11-abc1234"\n',
        'image_tag = "2026-11-abc1234"\n'
        'model_ids = ["us.anthropic.claude-sonnet-5"]\nmemory_expiry_days = 90\n',
    )
    text += "\n[agentcore.deploy.lifecycle]\nidle_timeout_s = 600\n"
    text += '\n[agentcore.deploy.tags]\nowner = "me"\n'
    text = text.replace('region = "us-east-1"', 'region = "eu-west-1"')
    _, env = _operator(tmp_path, text)
    config = DeployConfig.load(env=env)

    assert config.region == "eu-west-1"
    assert config.model_ids == ("us.anthropic.claude-sonnet-5",)
    assert config.memory_expiry_days == 90
    assert config.lifecycle == Lifecycle(idle_timeout_s=600, max_lifetime_s=28800)
    assert dict(config.tags) == {"owner": "me"}
    # Untouched keys keep the project file's values.
    assert config.ecr_prefix == "aa" and config.name_prefix == "aa"


def test_config_argument_names_the_operator_file(tmp_path: Path) -> None:
    path, _ = _operator(tmp_path, REQUIRED)
    assert DeployConfig.load(path, env={}).account == "123456789012"
    parser = deploy.build_parser()
    default = parser.parse_args(["plan"]).config
    assert default is None, "the default is the operator file AA_CONFIG or the cwd names"
    assert "autonomous_agent.toml" in parser.format_help()


@pytest.mark.parametrize(
    ("line", "key"),
    [
        ('region = "us-east-1"\n', "region"),
        ('account = "123456789012"\n', "account"),
        ('vpc_id = "vpc-0123456789abcdef0"\n', "vpc_id"),
        ('subnets = ["subnet-0123456789abcdef0", "subnet-0123456789abcdef1"]\n', "subnets"),
        ('image_tag = "2026-11-abc1234"\n', "image_tag"),
        ('LOREKEEPER_S3_KB_BUCKET = "kb-bucket"\n', "store"),
    ],
)
def test_an_empty_required_key_is_refused_naming_the_key_and_the_operator_file(
    tmp_path: Path, line: str, key: str
) -> None:
    assert line in REQUIRED
    path, env = _operator(tmp_path, REQUIRED.replace(line, ""))
    with pytest.raises(ValueError, match=key) as excinfo:
        DeployConfig.load(env=env)
    message = str(excinfo.value)
    assert str(path) in message
    assert "[agentcore.deploy" in message
    assert "autonomous_agent.example.toml" in message


def test_no_operator_file_and_no_table_are_refused_the_same_way(tmp_path: Path) -> None:
    absent = tmp_path / "nowhere" / "autonomous_agent.toml"
    with pytest.raises(ValueError, match="region") as excinfo:
        DeployConfig.load(absent, env={})
    assert str(absent) in str(excinfo.value)
    assert "autonomous_agent.example.toml" in str(excinfo.value)

    _, env = _operator(tmp_path, 'aws_profile = "x"\n')
    with pytest.raises(ValueError, match=r"\[agentcore\.deploy\] region is missing"):
        DeployConfig.load(env=env)


def test_strict_validation_names_the_table(tmp_path: Path) -> None:
    _, env = _operator(tmp_path, REQUIRED + 'LOREKEEPER_NOPE = "x"\n')
    with pytest.raises(
        ValueError, match=r"\[agentcore\.deploy\.store\] unknown key 'LOREKEEPER_NOPE'"
    ):
        DeployConfig.load(env=env)
    _, env = _operator(
        tmp_path, REQUIRED.replace("[agentcore.deploy]\n", "[agentcore.deploy]\nvpc = 1\n")
    )
    with pytest.raises(ValueError, match=r"\[agentcore\.deploy\] unknown key 'vpc'"):
        DeployConfig.load(env=env)
    one = REQUIRED.replace(', "subnet-0123456789abcdef1"', "")
    _, env = _operator(tmp_path, one)
    with pytest.raises(ValueError, match="subnets must list at least 2"):
        DeployConfig.load(env=env)


def test_a_leftover_legacy_file_is_refused_before_any_aws_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    leftover = tmp_path / "agentcore.toml"
    leftover.write_text('region = "us-east-1"\n', encoding="utf-8")
    monkeypatch.setattr(deploy_config, "RETIRED_PATH", leftover)
    path, env = _operator(tmp_path, REQUIRED)

    with pytest.raises(ValueError) as excinfo:
        DeployConfig.load(env=env)
    message = str(excinfo.value)
    assert str(leftover) in message and "retired" in message
    for mapped in (
        "[agentcore.deploy]",
        "[agentcore.deploy.store]",
        "[agentcore.deploy.tags]",
        "[agentcore.deploy.lifecycle]",
        "delete",
    ):
        assert mapped in message

    class _NoAws:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"an AWS client was reached: {name}")

    code = deploy.main(
        ["--config", str(path), "--state", str(tmp_path / "deployment.json"), "plan"],
        clients=_NoAws(),  # type: ignore[arg-type]
        env=env,
    )
    assert code == deploy.EXIT_CONFIGURATION
    assert "retired" in capsys.readouterr().err


def _non_docstring_strings(tree: ast.AST) -> list[str]:
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                docstrings.add(id(body[0].value))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


def files_naming_the_retired_file(packages: tuple[str, ...]) -> dict[str, int]:
    """Per code file of the packages, how many non-docstring strings spell the retired file's name."""
    named: dict[str, int] = {}
    for package in packages:
        for path in sorted((ROOT / package).rglob("*.py")):
            if "tests" in path.relative_to(ROOT).parts or "runs" in path.relative_to(ROOT).parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            count = sum("agentcore.toml" in text for text in _non_docstring_strings(tree))
            if count:
                named[str(path.relative_to(ROOT))] = count
    return named


def test_nothing_reads_the_legacy_path() -> None:
    # The loader reads no deploy-only layer.
    for name in ("LEGACY_AGENTCORE_PATH", "load_legacy_agentcore"):
        assert not hasattr(project_config, name), name
    for function in (project_config.merged, project_config.origin):
        assert "legacy_path" not in inspect.signature(function).parameters
    source = Path(project_config.__file__).read_text(encoding="utf-8")
    assert "agentcore.toml" not in source

    # The deploy reads no deploy-only file either.
    for name in ("CONFIG_PATH", "EXAMPLE_PATH", "CONFIG_FILENAME", "EXAMPLE_FILENAME"):
        assert not hasattr(deploy_config, name), name
    assert not hasattr(DeployConfig, "from_toml")
    assert not (ROOT / "extensions" / "agentcore" / "agentcore.example.toml").exists()

    # In the packages' code the refused name is spelled once: the path it is refused at.
    named = files_naming_the_retired_file(PACKAGES)
    assert named == {"extensions/agentcore/deploy_config.py": 1}, named
    retired = Path(deploy_config.__file__).read_text(encoding="utf-8")
    assert 'RETIRED_PATH = Path(__file__).resolve().with_name("agentcore.toml")' in retired


def _example_table() -> dict[str, Any]:
    """The commented `[agentcore.deploy]` section of the example, uncommented and parsed."""
    lines = EXAMPLE.read_text(encoding="utf-8").splitlines()
    begin = next(
        i for i, line in enumerate(lines) if line.startswith("# --- AgentCore deploy input")
    )
    end = next(i for i in range(begin + 1, len(lines)) if lines[i].startswith("# --- end of"))
    body = [line.removeprefix("#     ") for line in lines[begin + 1 : end]]
    return tomllib.loads("\n".join(body))


def test_the_example_documents_every_deploy_key(tmp_path: Path) -> None:
    document = _example_table()
    table = document["agentcore"]["deploy"]
    fields = {field.name for field in dataclasses.fields(DeployConfig)}
    assert set(table) == fields, sorted(fields ^ set(table))
    assert set(table["lifecycle"]) == {field.name for field in dataclasses.fields(Lifecycle)}

    text = EXAMPLE.read_text(encoding="utf-8")
    for key in (*STORE_KEYS, STORE_LOCAL_KEY):
        assert key in text, key
    lowered = text.lower()
    for phrase in ("existing", "private", "endpoint", "nat", "plan", "git-ignored"):
        assert phrase in lowered, phrase

    # The example, written as an operator file, is a deployment the config accepts.
    path = tmp_path / "autonomous_agent.toml"
    lines = EXAMPLE.read_text(encoding="utf-8").splitlines()
    begin = next(
        i for i, line in enumerate(lines) if line.startswith("# --- AgentCore deploy input")
    )
    end = next(i for i in range(begin + 1, len(lines)) if lines[i].startswith("# --- end of"))
    path.write_text(
        "\n".join(line.removeprefix("#     ") for line in lines[begin + 1 : end]),
        encoding="utf-8",
    )
    config = DeployConfig.load(path, env={})
    assert len(config.subnets) >= 2 and config.store_buckets and config.model_ids
    assert (
        60 <= config.lifecycle.idle_timeout_s <= config.lifecycle.max_lifetime_s <= MAX_LIFETIME_S
    )
