"""No key of the project file is decoration.

* every leaf key of `autonomous_agent/defaults.toml` has a reader in the three packages' sources -
  a path-reading call that spells it, or a table reader that names it (`project_config.unread_keys`);
* a key that is read changes behaviour (an environment variable or a flag
  still wins), and what the code decides by itself has no key in the file;
* the Developer-child and researcher widths are plain scoped settings: the field carries the
  resolved value (0 = unbounded for the children), the `[agentcore]` scope key of the project file is
  the default there, and an operator's own scope key or the environment variable applies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import config, containers, credentials, project_config
from autonomous_agent.config import Settings
from autonomous_agent.grounding import prefetch
from autonomous_agent.guardrails import hooks
from autonomous_agent.harness import arm_cache, corpus, gate_slots, maven
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.nodes import test_preflight as preflight_node
from autonomous_agent.roles import sandbox

BASE = {"LOREKEEPER_PYTHON": "/usr/bin/python3"}


def _operator(tmp_path: Path, text: str) -> dict[str, str]:
    """An environment naming an operator file with `text`."""
    path = tmp_path / "operator.toml"
    path.write_text(text, encoding="utf-8")
    return {**BASE, "AA_CONFIG": str(path)}


# --- every key has a reader ------------------------------------------------------------------------


def test_every_leaf_key_has_a_reader() -> None:
    assert project_config.sources_present()
    assert project_config.unread_keys() == []


def test_the_scan_names_a_key_nothing_reads() -> None:
    document = project_config.load_defaults()
    document["never_read_by_anything"] = 1
    document["harness"]["gate"]["never_read_either"] = True
    document["agentcore"]["never_read_scoped"] = "x"
    assert project_config.unread_keys(document) == [
        "agentcore.never_read_scoped",
        "harness.gate.never_read_either",
        "never_read_by_anything",
    ]


def test_a_mention_outside_a_reader_is_not_a_read(tmp_path: Path) -> None:
    """A key's name in a comment, a docstring or an unrelated call does not make it read."""
    for package in project_config.SOURCE_PACKAGES:
        (tmp_path / package).mkdir()
    (tmp_path / "autonomous_agent" / "mentions.py").write_text(
        '"""talks about some_key and other_key."""\n'
        "from autonomous_agent import project_config\n"
        'NAME = "some_key"  # some_key\n'
        'print("other_key")\n'
        'READ = project_config.default("other_key")\n',
        encoding="utf-8",
    )
    document = {"some_key": 1, "other_key": 2}
    assert project_config.unread_keys(document, tmp_path) == ["some_key"]


def test_every_table_reader_exists() -> None:
    root = project_config.PACKAGE_DIR.parent
    for entry in project_config.TABLE_READERS:
        for reader in entry.readers:
            assert (
                project_config._function_strings(root, reader) is not None
            ), f"{entry.pattern}: no such reader {reader}"


def test_check_fails_on_an_unread_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(project_config, "unread_keys", lambda: ["harness.decoration"])
    assert project_config.main(["check"]) == 1
    assert "`harness.decoration` is read by no code" in capsys.readouterr().err


def test_keys_the_code_decides_are_not_in_the_file() -> None:
    """The dependency snapshot on AgentCore is the orchestrator's finding (a snapshot exists or not),
    so the file does not carry a path for it."""
    scope = project_config.load_defaults()["agentcore"]["harness"]
    assert "arm_cache_baseline" not in scope


# --- the wired keys change behaviour ---------------------------------------------------------------


def test_aliases_of_the_newly_wired_keys() -> None:
    default = project_config.default
    assert default("harness.sts_duration_min_s") == credentials.STS_DURATION_MIN_S
    assert default("harness.sts_duration_max_s") == credentials.STS_DURATION_MAX_S
    assert tuple(default("mcp_servers.lorekeeper.store_keys")) == credentials.STORE_KEYS
    assert default("mcp_servers.lorekeeper.store_local_key") == credentials.STORE_LOCAL_KEY
    assert (
        frozenset(default("mcp_servers.lorekeeper.host_only_env"))
        == containers.HOST_ONLY_LOREKEEPER_KEYS
    )
    scratch = default("guardrails.scratch_dir")
    assert (
        scratch
        == hooks.SCRATCH_DIR
        == sandbox.SCRATCH_DIR
        == prefetch.SCRATCH_DIR
        == preflight_node.SCRATCH_DIR
    )
    assert containers.READ_ONLY_ROOT is default("containers.read_only") is True
    assert containers.CAP_DROP == tuple(default("containers.cap_drop")) == ("ALL",)
    assert containers.SECURITY_OPT == tuple(default("containers.security_opt"))


def test_container_paths_follow_the_home() -> None:
    """The cache, config and PATH entries under the home are written once, as the home's children."""
    home = containers.CONTAINER_HOME
    assert containers.CONTAINER_M2 == f"{home}/.m2"
    assert containers.CONTAINER_NPM == f"{home}/.npm"
    assert containers.CONTAINER_CONFIG_DIR == f"{home}/claude-config"
    assert f"{home}/.local/bin" in containers.CONTAINER_PATH.split(":")


class _NoMounts:
    def bind_args(self) -> list[str]:
        return []

    def host_paths(self) -> tuple[str, ...]:
        return ()


def _argv(**overrides: Any) -> list[str]:
    arguments: dict[str, Any] = {
        "runtime": "docker",
        "image": "img",
        "name": "n",
        "run_id": "r",
        "mounts": _NoMounts(),
        "env": {},
        "command": ["true"],
    }
    arguments.update(overrides)
    return containers.container_run_argv(**arguments)


def test_container_options_come_from_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    argv = _argv()
    assert "--read-only" in argv
    assert argv[argv.index("--cap-drop") + 1] == "ALL"
    assert argv[argv.index("--security-opt") + 1] == "no-new-privileges"
    monkeypatch.setattr(containers, "READ_ONLY_ROOT", False)
    monkeypatch.setattr(containers, "CAP_DROP", ("NET_RAW", "MKNOD"))
    monkeypatch.setattr(containers, "SECURITY_OPT", ())
    argv = _argv()
    assert "--read-only" not in argv and "--security-opt" not in argv
    assert [argv[i + 1] for i, word in enumerate(argv) if word == "--cap-drop"] == [
        "NET_RAW",
        "MKNOD",
    ]


def test_arm_cache_baseline_is_the_operators_key_and_the_variable_wins(tmp_path: Path) -> None:
    named, other = tmp_path / "snapshot", tmp_path / "other"
    named.mkdir()
    other.mkdir()
    assert arm_cache.baseline_dir(dict(BASE, AA_CONFIG=str(tmp_path / "absent.toml"))) is None
    env = _operator(tmp_path, f'[harness]\narm_cache_baseline = "{named}"\n')
    assert arm_cache.baseline_dir(env) == named
    assert arm_cache.baseline_dir({**env, arm_cache.ARM_CACHE_BASELINE_ENV: str(other)}) == other


def test_container_runtime_preference_is_the_operators_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(maven.RUNTIME_ENV, raising=False)
    monkeypatch.setenv("AA_CONFIG", str(tmp_path / "absent.toml"))
    assert maven.preferred_runtime() == ""
    env = _operator(tmp_path, '[local.harness]\ncontainer_runtime = "podman"\n')
    monkeypatch.setenv("AA_CONFIG", env["AA_CONFIG"])
    assert maven.preferred_runtime() == "podman"
    monkeypatch.setenv(maven.RUNTIME_ENV, "nerdctl")
    assert maven.preferred_runtime() == "nerdctl"


def test_gate_limits_are_the_operators_keys_and_the_variables_win(tmp_path: Path) -> None:
    absent = dict(BASE, AA_CONFIG=str(tmp_path / "absent.toml"))
    assert gate_slots.gate_limits_record(absent) == {"cpus": None, "memory": None}
    env = _operator(tmp_path, '[local.harness.gate]\ncpus = "2"\nmemory = "6g"\n')
    assert gate_slots.gate_limits_record(env) == {"cpus": "2", "memory": "6g"}
    won = gate_slots.gate_limits_record({**env, gate_slots.GATE_CPUS_ENV: "1.5"})
    assert won == {"cpus": "1.5", "memory": "6g"}


def test_inner_sandbox_setting(tmp_path: Path) -> None:
    absent = dict(BASE, AA_CONFIG=str(tmp_path / "absent.toml"))
    assert abx_benchmark.inner_sandbox_setting(absent) == "auto"
    env = _operator(tmp_path, '[local.harness]\ninner_sandbox = "off"\n')
    assert abx_benchmark.inner_sandbox_setting(env) == "off"
    assert abx_benchmark.inner_sandbox_decision(abx_benchmark.INNER_SANDBOX_OFF_NOTE) == (
        abx_benchmark.INNER_SANDBOX_NOT_APPLICABLE
    )
    bad = _operator(tmp_path, '[local.harness]\ninner_sandbox = "sometimes"\n')
    with pytest.raises(ValueError, match="inner_sandbox"):
        abx_benchmark.inner_sandbox_setting(bad)
    # A hosted session is the boundary: the code decides, the file names no key for it.
    assert "inner_sandbox" not in project_config.load_defaults()["agentcore"]["harness"]


def test_corpus_directory_follows_the_scope(tmp_path: Path) -> None:
    absent = {"AA_CONFIG": str(tmp_path / "absent.toml")}
    local = corpus.cache_dir(dict(absent))
    assert local == Path(project_config.default("harness.corpus_dir")).expanduser()
    hosted = corpus.cache_dir({**absent, "AA_AGENT_BACKEND": "agentcore"})
    assert hosted == Path(project_config.default("harness.corpus_dir", "agentcore"))
    assert hosted != local


def test_runs_directory_follows_the_operator_and_the_scope(tmp_path: Path) -> None:
    absent = dict(BASE, AA_CONFIG=str(tmp_path / "absent.toml"))
    checkout = project_config.PACKAGE_DIR.parent
    local = abx_benchmark.configured_runs_dir("docker", absent)
    assert local == checkout / project_config.default("harness.runs_dir")
    hosted = abx_benchmark.configured_runs_dir("agentcore", absent)
    assert hosted == Path(project_config.default("harness.runs_dir", "agentcore"))
    env = _operator(tmp_path, f'[harness]\nruns_dir = "{tmp_path}/my-runs"\n')
    assert abx_benchmark.configured_runs_dir("docker", env) == tmp_path / "my-runs"


# --- the two widths are scoped settings ------------------------------------------------------------


def test_agentcore_widths_are_scoped_settings(tmp_path: Path) -> None:
    absent = dict(BASE, AA_CONFIG=str(tmp_path / "absent.toml"))
    docker = Settings.from_env(absent)
    assert (docker.max_concurrent_developers, docker.developer_concurrency) == (10, 10)
    assert (docker.max_concurrent_researchers, docker.researcher_concurrency) == (10, 10)

    hosted = Settings.from_env({**absent, "AA_AGENT_BACKEND": "agentcore"})
    assert hosted.max_concurrent_developers == 0
    assert hosted.developer_concurrency is None
    assert config.width_label(hosted.developer_concurrency) == config.UNBOUNDED
    assert (hosted.max_concurrent_researchers, hosted.researcher_concurrency) == (8, 8)

    # The operator's own scope key applies in its environment only.
    env = _operator(
        tmp_path, "[agentcore]\nmax_concurrent_developers = 5\nmax_concurrent_researchers = 3\n"
    )
    scoped = Settings.from_env({**env, "AA_AGENT_BACKEND": "agentcore"})
    assert (scoped.developer_concurrency, scoped.researcher_concurrency) == (5, 3)
    unscoped = Settings.from_env(env)
    assert (unscoped.developer_concurrency, unscoped.researcher_concurrency) == (10, 10)

    # The operator's global key is masked there by the project file's scope key.
    env = _operator(tmp_path, "max_concurrent_developers = 4\n")
    assert Settings.from_env(env).developer_concurrency == 4
    masked = Settings.from_env({**env, "AA_AGENT_BACKEND": "agentcore"})
    assert masked.developer_concurrency is None

    # The environment variable applies on both backends.
    for backend, expected in (("docker", 2), ("agentcore", 2)):
        won = Settings.from_env(
            {
                **absent,
                "AA_AGENT_BACKEND": backend,
                "AA_MAX_CONCURRENT_DEVELOPERS": "2",
                "AA_MAX_CONCURRENT_RESEARCHERS": "4",
            }
        )
        assert (won.developer_concurrency, won.researcher_concurrency) == (expected, 4)


def test_zero_children_at_once_is_unbounded_and_zero_researchers_is_refused(
    tmp_path: Path,
) -> None:
    absent = dict(BASE, AA_CONFIG=str(tmp_path / "absent.toml"))
    unbounded = Settings.from_env({**absent, "AA_MAX_CONCURRENT_DEVELOPERS": "0"})
    assert unbounded.developer_concurrency is None
    with pytest.raises(ValueError, match="AA_MAX_CONCURRENT_DEVELOPERS"):
        Settings.from_env({**absent, "AA_MAX_CONCURRENT_DEVELOPERS": "-1"})
    with pytest.raises(ValueError, match="AA_MAX_CONCURRENT_RESEARCHERS"):
        Settings.from_env({**absent, "AA_MAX_CONCURRENT_RESEARCHERS": "0"})
    assert not hasattr(config, "applied_width")
