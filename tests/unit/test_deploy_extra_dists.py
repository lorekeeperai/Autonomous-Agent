"""`[agentcore.deploy] extra_dists`: read with the deploy input, forwarded to the image script by
`apply` and `update` as one `--extra-dist <dir>` each, printed by `plan`, and set aside when the
script's own environment variable names the distributions."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent import project_config
from extensions.agentcore import deploy, deploy_config
from extensions.agentcore.deploy_config import DeployConfig
from extensions.agentcore.deploy_state import DeploymentState

pytestmark = pytest.mark.unit

ACCOUNT = "123456789012"
BASE: dict[str, Any] = {
    "region": "us-east-1",
    "account": ACCOUNT,
    "vpc_id": "vpc-0123456789abcdef0",
    "subnets": ["subnet-0123456789abcdef0", "subnet-0123456789abcdef1"],
    "ecr_prefix": "aa",
    "image_tag": "2026-10-abc1234",
    "model_ids": ["a.model"],
    "store": {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket"},
}
PLAN = "\n".join(
    f"aa-agentcore-{r}:t aa-agentcore-{r}:latest <- parent ({r}.Dockerfile)"
    for r in ("business", "architect", "developer", "arm", "orchestrator")
)


def _config(**changes: Any) -> DeployConfig:
    return DeployConfig.from_mapping({**BASE, **changes})


def _dist(root: Path, name: str) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "pyproject.toml").write_text('[project]\nname = "x"\n', encoding="utf-8")
    return directory


class _Shell:
    """Records every command the builder runs; `--print-plan` answers the five tags."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, argv: Sequence[str], **kwargs: Any) -> Any:
        self.calls.append((list(argv), kwargs))
        return SimpleNamespace(stdout=PLAN if "--print-plan" in argv else "", stderr="")


def _deployer(
    config: DeployConfig, root: Path, env: dict[str, str] | None = None, **seams: Any
) -> tuple[deploy.Deployer, list[str]]:
    said: list[str] = []
    deployer = deploy.Deployer(
        config,
        DeploymentState.empty(),
        SimpleNamespace(),
        out=said.append,
        env=env or {},
        checkout=root,
        **seams,
    )
    return deployer, said


# --- the key ----------------------------------------------------------------------------------------


def test_the_key_is_one_of_the_table_and_empty_in_the_project_file() -> None:
    assert "extra_dists" in deploy_config.TOP_LEVEL_KEYS
    with project_config.packaged_defaults_only():
        assert project_config.default("deploy.extra_dists", "agentcore") == []
    assert _config().extra_dists == ()
    assert _config(extra_dists=["plugins/one", "two"]).extra_dists == ("plugins/one", "two")


def test_the_operators_file_names_the_distributions(tmp_path: Path) -> None:
    operator = tmp_path / "autonomous_agent.toml"
    lines = [
        f"{key} = {value!r}".replace("'", '"') for key, value in BASE.items() if key != "store"
    ]
    operator.write_text(
        "[agentcore.deploy]\n"
        + "\n".join(lines)
        + '\nextra_dists = ["plugins/one"]\n'
        + '[agentcore.deploy.store]\nLOREKEEPER_S3_KB_BUCKET = "kb-bucket"\n',
        encoding="utf-8",
    )
    assert DeployConfig.load(operator, env={}).extra_dists == ("plugins/one",)
    unknown = project_config.unknown_keys(
        project_config.load_operator({"AA_CONFIG": str(operator)})
    )
    assert unknown == []


@pytest.mark.parametrize("value", ["one", [1], [""], ["one", "one"], ["a:b"]])
def test_a_malformed_list_is_refused_naming_the_key(value: Any) -> None:
    with pytest.raises(ValueError, match="extra_dists"):
        _config(extra_dists=value)


# --- the builder ------------------------------------------------------------------------------------


def test_the_builder_passes_one_option_per_distribution() -> None:
    shell = _Shell()
    tags = deploy.run_build_sh(["orchestrator"], run=shell, extra_dists=["/a/one", "/b/two"])
    assert tags == {"orchestrator": "aa-agentcore-orchestrator:t"}
    script = ["bash", str(deploy.BUILD_SH)]
    options = ["--extra-dist", "/a/one", "--extra-dist", "/b/two"]
    assert [argv for argv, _ in shell.calls] == [
        [*script, "--print-plan", *options],
        [*script, *options],
    ]


def test_the_builder_without_distributions_runs_the_script_bare() -> None:
    shell = _Shell()
    deploy.run_build_sh(["arm"], run=shell)
    script = ["bash", str(deploy.BUILD_SH)]
    assert [argv for argv, _ in shell.calls] == [[*script, "--print-plan"], script]


# --- apply and update -------------------------------------------------------------------------------


def test_a_build_forwards_the_configured_directories(tmp_path: Path) -> None:
    one, two = _dist(tmp_path, "plugins/one"), _dist(tmp_path / "elsewhere", "two")
    seen: list[dict[str, Any]] = []

    def builder(runtimes: Sequence[str], **kwargs: Any) -> dict[str, str]:
        seen.append({"runtimes": list(runtimes), **kwargs})
        return {r: f"{r}:t" for r in runtimes}

    deployer, _ = _deployer(
        _config(extra_dists=["plugins/one", str(two)]), tmp_path, builder=builder
    )
    assert deployer.extra_dist_dirs() == (str(one), str(two))
    assert deployer._build(["orchestrator"]) == {"orchestrator": "orchestrator:t"}
    assert seen == [{"runtimes": ["orchestrator"], "extra_dists": (str(one), str(two))}]


def test_a_build_without_distributions_calls_the_builder_as_before(tmp_path: Path) -> None:
    seen: list[list[str]] = []

    def builder(runtimes: Sequence[str]) -> dict[str, str]:
        seen.append(list(runtimes))
        return {r: f"{r}:t" for r in runtimes}

    deployer, _ = _deployer(_config(), tmp_path, builder=builder)
    deployer._build(["arm"])
    assert seen == [["arm"]]


def test_the_environment_variable_wins_and_nothing_is_passed(tmp_path: Path) -> None:
    seen: list[list[str]] = []

    def builder(runtimes: Sequence[str]) -> dict[str, str]:
        seen.append(list(runtimes))
        return {r: f"{r}:t" for r in runtimes}

    # The configured directory does not exist: the script reads its own variable instead.
    deployer, said = _deployer(
        _config(extra_dists=["absent"]),
        tmp_path,
        {deploy.EXTRA_DISTS_ENV: "plugins/one:two"},
        builder=builder,
    )
    assert deployer.extra_dist_dirs() == ()
    deployer._build(["orchestrator"])
    assert seen == [["orchestrator"]]
    deployer._say_extra_dists()
    assert said == [
        f"plan: {deploy.EXTRA_DISTS_ENV} is set and replaces [agentcore.deploy] extra_dists",
        "plan: extra distribution plugins/one (orchestrator image only)",
        "plan: extra distribution two (orchestrator image only)",
    ]


class _Untouched:
    """Clients no call may reach: every one asked for is recorded and refused."""

    def __init__(self) -> None:
        self.touched: list[str] = []

    def __getattr__(self, client: str) -> Any:
        self.touched.append(client)
        raise AssertionError(f"{client} was reached")


@pytest.mark.parametrize("command", ["apply", "update"])
@pytest.mark.parametrize("name", ["absent", "bare"])
def test_a_missing_directory_is_refused_before_anything_is_built(
    tmp_path: Path, command: str, name: str
) -> None:
    (tmp_path / "bare").mkdir()
    clients = _Untouched()
    deployer = deploy.Deployer(
        _config(extra_dists=[name]),
        DeploymentState.empty(),
        clients,
        builder=lambda runtimes: pytest.fail("the builder ran"),
        out=lambda text: None,
        env={},
        checkout=tmp_path,
    )
    with pytest.raises(deploy.DeployConfigurationError) as refusal:
        deployer.apply() if command == "apply" else deployer.update(["orchestrator"])
    text = str(refusal.value)
    assert "[agentcore.deploy] extra_dists" in text and name in text
    assert str(tmp_path / name) in text and "pyproject.toml" in text
    assert clients.touched == []


def test_the_commands_check_the_directories_first() -> None:
    source = Path(deploy.__file__).read_text(encoding="utf-8")
    for command in ("def apply(self)", "def update(self"):
        body = source[source.index(command) :]
        assert body.index("self.extra_dist_dirs()") < body.index("self._check_account()")
    assert "tags = self._build(runtimes)" in source


# --- plan -------------------------------------------------------------------------------------------


def test_plan_prints_one_line_per_distribution(tmp_path: Path) -> None:
    _dist(tmp_path, "plugins/one")
    _dist(tmp_path, "two")
    deployer, said = _deployer(_config(extra_dists=["plugins/one", "two"]), tmp_path)
    deployer._say_extra_dists()
    assert said == [
        "plan: extra distribution plugins/one (orchestrator image only)",
        "plan: extra distribution two (orchestrator image only)",
    ]
    source = Path(deploy.__file__).read_text(encoding="utf-8")
    plan = source[source.index("def plan(self)") : source.index("def apply(self)")]
    assert "self._say_extra_dists()" in plan


def test_plan_prints_nothing_without_one(tmp_path: Path) -> None:
    deployer, said = _deployer(_config(), tmp_path)
    deployer._say_extra_dists()
    assert said == []


def test_the_real_deployer_reads_the_process_environment_and_this_checkout() -> None:
    deployer = deploy.Deployer(_config(), DeploymentState.empty(), SimpleNamespace())
    assert deployer.checkout == Path(deploy.__file__).resolve().parents[2]
    assert (deployer.checkout / "pyproject.toml").is_file()
