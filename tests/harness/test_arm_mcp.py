"""Tests for `autonomous_agent/harness/arm_mcp.py` - the MCP config files a contained arm receives and the argv
rewrite that hands the `claude` CLI container paths.

Everything under test writes into `tmp_path` or is pure. The files are what the container mounts
read-only under `/etc/arm`; the argv is what runs inside it - so the two claims here are that neither
carries a host path, and that nothing else about the argv moved. A third:
the server document names the store identity by `${LOREKEEPER_AWS_*}` expansion and never holds a
credential value - the file sits under the run directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import agent_arm_argv
from autonomous_agent.harness.arm_container import (
    CONTAINER_ETC,
    CONTAINER_WORKSPACE,
    ArmMounts,
    foreign_host_paths,
)
from autonomous_agent.harness.arm_credentials import STORE_CREDENTIAL_KEYS
from autonomous_agent.harness.arm_mcp import (
    HOST_ONLY_LOREKEEPER_KEYS,
    LOREKEEPER_SERVER_COMMAND,
    LOREKEEPER_SERVER_NAME,
    SERVER_CREDENTIAL_EXPANSIONS,
    container_argv,
    lorekeeper_config_name,
    lorekeeper_server_document,
    map_host_path,
    other_config_name,
    with_tool_cache_env,
    write_container_mcp_configs,
)

OTHER_SERVERS = {
    "aws-mcp": {
        "type": "stdio",
        "command": "uvx",
        "args": [
            "mcp-proxy-for-aws-cli@latest",
            "https://aws-mcp.us-east-1.api.aws/mcp",
            "--skip-auth",
            "--metadata",
            "INSTALL_SOURCE=agent-toolkit-core",
        ],
        "env": {"AWS_REGION": "${AWS_REGION:-us-east-1}"},
    }
}
LOREKEEPER_ENV = {
    "LOREKEEPER_S3_KB_BUCKET": "lorekeeper-kb",
    "LOREKEEPER_AWS_REGION": "us-east-1",
    "LOREKEEPER_LOCAL_KB_DIR": "",
}


def _run_dir(tmp_path: Path) -> Path:
    run = tmp_path / "runs" / "smoketest-multi-company-v1-25092026T0516"
    run.mkdir(parents=True)
    return run


def _mounts(run: Path, arm: str, trial: int, configs: tuple[Path, ...]) -> ArmMounts:
    return ArmMounts(
        worktree=run / f"wt-{arm}-{trial}",
        config_dir=run / f"claude-config-{arm}-{trial}",
        caches=((run / f"cache-{arm}-{trial}" / "m2", "/home/agent/.m2"),),
        mcp_configs=configs,
    )


# --- the config files ---------------------------------------------------------------------------


def test_the_server_name_is_the_harnesss() -> None:
    """One name for the grounding server; the leaf cannot import the harness to share it."""
    assert LOREKEEPER_SERVER_NAME == abx_harness.LOREKEEPER_SERVER_NAME == "lorekeeper"
    assert lorekeeper_config_name("b", 1) == "mcp-b-1.json"
    assert other_config_name("b", 1) == "mcp-other-b-1.json"


def test_arm_bs_config_spawns_the_lorekeeper_server_inside_the_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run_dir(tmp_path)
    # A `LOREKEEPER_*` variable in the process environment that the caller did not pass: it must
    # not reach the file - the values come from the caller's mapping, never from `os.environ`.
    monkeypatch.setenv("LOREKEEPER_CORPUS_DIR", str(tmp_path / "corpora"))
    monkeypatch.setenv("LOREKEEPER_PYTHON", str(tmp_path / ".venv" / "bin" / "python"))

    written = write_container_mcp_configs(
        run,
        "b",
        1,
        lorekeeper=True,
        other=OTHER_SERVERS,
        lorekeeper_env={**LOREKEEPER_ENV, "LOREKEEPER_PYTHON": "/home/ec2-user/.venv/bin/python"},
    )

    assert written == (run / "mcp-b-1.json", run / "mcp-other-b-1.json")
    lorekeeper_doc = json.loads(written[0].read_text(encoding="utf-8"))
    assert list(lorekeeper_doc) == ["mcpServers"]
    assert list(lorekeeper_doc["mcpServers"]) == [LOREKEEPER_SERVER_NAME]
    server = lorekeeper_doc["mcpServers"][LOREKEEPER_SERVER_NAME]
    assert LOREKEEPER_SERVER_COMMAND == ("python3", "-m", "lorekeeper.cli", "serve")
    assert [server["command"], *server["args"]] == list(LOREKEEPER_SERVER_COMMAND)
    assert "${" not in server["command"], "the in-image interpreter, not a host selector"
    assert server["env"] == {
        **LOREKEEPER_ENV,
        **SERVER_CREDENTIAL_EXPANSIONS,
    }, "the caller's LOREKEEPER_* values, then the store identity's expansions - nothing else"
    assert HOST_ONLY_LOREKEEPER_KEYS == frozenset({"LOREKEEPER_PYTHON"})
    assert "LOREKEEPER_PYTHON" not in server["env"], "the interpreter is the image's"
    assert "LOREKEEPER_CORPUS_DIR" not in server["env"], "os.environ was not read"

    other_doc = json.loads(written[1].read_text(encoding="utf-8"))
    assert other_doc == {
        "mcpServers": with_tool_cache_env(OTHER_SERVERS)
    }, "the other servers, each stdio one with the tool-cache env added (AA-287), nothing else changed"

    for path in written:
        text = path.read_text(encoding="utf-8")
        assert str(tmp_path) not in text, f"{path.name} carries a host path"
        assert str(run) not in text


def test_arm_as_configs_carry_no_lorekeeper_server(tmp_path: Path) -> None:
    run = _run_dir(tmp_path)
    written = write_container_mcp_configs(run, "a", 2, lorekeeper=False, other=OTHER_SERVERS)
    assert written == (run / "mcp-other-a-2.json",)
    assert not (run / "mcp-a-2.json").exists()
    doc = json.loads(written[0].read_text(encoding="utf-8"))
    assert LOREKEEPER_SERVER_NAME not in doc["mcpServers"]
    assert doc["mcpServers"] == with_tool_cache_env(OTHER_SERVERS)

    # No other servers and no Lorekeeper: nothing to write, nothing written.
    assert write_container_mcp_configs(run, "a", 3, lorekeeper=False, other={}) == ()
    assert sorted(p.name for p in run.iterdir()) == ["mcp-other-a-2.json"]

    # No other servers, arm B: the Lorekeeper file alone.
    (only,) = write_container_mcp_configs(
        run, "b", 3, lorekeeper=True, other={}, lorekeeper_env=LOREKEEPER_ENV
    )
    assert only == run / "mcp-b-3.json"


def test_a_lorekeeper_value_naming_a_host_path_is_refused(tmp_path: Path) -> None:
    run = _run_dir(tmp_path)
    host_kb = "/home/ec2-user/.cache/lorekeeper/kb"
    with pytest.raises(ValueError, match="LOREKEEPER_LOCAL_KB_DIR"):
        write_container_mcp_configs(
            run,
            "b",
            1,
            lorekeeper=True,
            other={},
            lorekeeper_env={**LOREKEEPER_ENV, "LOREKEEPER_LOCAL_KB_DIR": host_kb},
        )
    with pytest.raises(ValueError, match="AWS_PROFILE"):
        write_container_mcp_configs(
            run,
            "b",
            1,
            lorekeeper=True,
            other={},
            lorekeeper_env={**LOREKEEPER_ENV, "AWS_PROFILE": "operator"},
        )
    assert list(run.iterdir()) == [], "a refusal writes nothing"

    # A container-side path is not a leak: a store mounted under the workspace is legitimate.
    (written,) = write_container_mcp_configs(
        run,
        "b",
        1,
        lorekeeper=True,
        other={},
        lorekeeper_env={
            **LOREKEEPER_ENV,
            "LOREKEEPER_LOCAL_KB_DIR": f"{CONTAINER_WORKSPACE}/.lorekeeper",
        },
    )
    doc = json.loads(written.read_text(encoding="utf-8"))
    assert doc["mcpServers"][LOREKEEPER_SERVER_NAME]["env"]["LOREKEEPER_LOCAL_KB_DIR"] == (
        f"{CONTAINER_WORKSPACE}/.lorekeeper"
    )


def test_the_server_document_expands_the_store_identity_from_the_container_environment(
    tmp_path: Path,
) -> None:
    """The server process must authenticate as the store's identity while `claude` keeps the
    Bedrock one, and the file must hold no secret: the `env` block names the store credentials by
    Claude Code's `${VAR}` expansion, resolved from the container environment when the server is
    spawned - the mechanism `.mcp.json` already relies on."""
    run = _run_dir(tmp_path)
    (written,) = write_container_mcp_configs(
        run, "b", 1, lorekeeper=True, other={}, lorekeeper_env=LOREKEEPER_ENV
    )
    text = written.read_text(encoding="utf-8")
    server = json.loads(text)["mcpServers"][LOREKEEPER_SERVER_NAME]

    assert SERVER_CREDENTIAL_EXPANSIONS == {
        "AWS_ACCESS_KEY_ID": "${LOREKEEPER_AWS_ACCESS_KEY_ID}",
        "AWS_SECRET_ACCESS_KEY": "${LOREKEEPER_AWS_SECRET_ACCESS_KEY}",
        "AWS_SESSION_TOKEN": "${LOREKEEPER_AWS_SESSION_TOKEN:-}",
        "AWS_REGION": "${LOREKEEPER_AWS_REGION:-us-east-1}",
    }
    assert server["env"] == {**LOREKEEPER_ENV, **SERVER_CREDENTIAL_EXPANSIONS}
    assert list(server["env"]) == [
        *sorted(LOREKEEPER_ENV),
        *SERVER_CREDENTIAL_EXPANSIONS,
    ], "the kept store keys first, the four expansions after them"
    for key, value in SERVER_CREDENTIAL_EXPANSIONS.items():
        assert value.startswith("${LOREKEEPER_AWS_") and value.endswith("}"), (key, value)
    assert "${LOREKEEPER_AWS_ACCESS_KEY_ID}" in text
    assert server["env"]["LOREKEEPER_AWS_REGION"] == "us-east-1", "the store key stays literal"
    assert server["env"]["AWS_REGION"] == "${LOREKEEPER_AWS_REGION:-us-east-1}"
    default_region = abx_harness.ARM_PROVIDER_ENV["AWS_REGION"]
    assert SERVER_CREDENTIAL_EXPANSIONS["AWS_REGION"].endswith(
        f":-{default_region}}}"
    ), "the region fallback is the harness's default"
    assert not (set(server["env"]) & STORE_CREDENTIAL_KEYS), "no credential key, so no value"

    # A store without a region key still gets the expansions - the fallback is what serves it.
    doc = lorekeeper_server_document({"LOREKEEPER_S3_KB_BUCKET": "lorekeeper-kb"})
    assert doc["mcpServers"][LOREKEEPER_SERVER_NAME]["env"] == {
        "LOREKEEPER_S3_KB_BUCKET": "lorekeeper-kb",
        **SERVER_CREDENTIAL_EXPANSIONS,
    }


def test_a_literal_store_credential_in_the_document_is_refused(tmp_path: Path) -> None:
    """A credential key in the mapping is a secret about to be written under the run directory.
    Refused by key name; the value is in no message."""
    run = _run_dir(tmp_path)
    secrets = {
        "LOREKEEPER_AWS_ACCESS_KEY_ID": "ASIADOCKEY",
        "LOREKEEPER_AWS_SECRET_ACCESS_KEY": "document-secret-2b3c4d",
        "LOREKEEPER_AWS_SESSION_TOKEN": "document-token-5e6f7a",
    }
    assert set(secrets) == STORE_CREDENTIAL_KEYS

    for key, value in secrets.items():
        with pytest.raises(ValueError) as excinfo:
            write_container_mcp_configs(
                run,
                "b",
                1,
                lorekeeper=True,
                other=OTHER_SERVERS,
                lorekeeper_env={**LOREKEEPER_ENV, key: value},
            )
        message = str(excinfo.value) + " " + repr(excinfo.value)
        assert key in message, key
        assert value not in message, key
        assert "ASIADOCKEY" not in message

    with pytest.raises(ValueError) as excinfo:
        lorekeeper_server_document({**LOREKEEPER_ENV, **secrets})
    message = str(excinfo.value)
    for key, value in secrets.items():
        assert key in message and value not in message, key
    assert (
        list(run.iterdir()) == []
    ), "a refusal writes nothing - not the other servers' file either"


# --- the argv rewrite ---------------------------------------------------------------------------


def test_the_argv_rewrite_maps_only_add_dir_and_mcp_config_paths(tmp_path: Path) -> None:
    run = _run_dir(tmp_path)
    configs = write_container_mcp_configs(
        run, "b", 1, lorekeeper=True, other=OTHER_SERVERS, lorekeeper_env=LOREKEEPER_ENV
    )
    mounts = _mounts(run, "b", 1, configs)
    prompt = "Let a company have several contact people; see /api/v1/companies. Keep it small."
    host_args = agent_arm_argv(
        prompt=prompt,
        worktree=mounts.worktree,
        mcp_config=configs[0],
        model="us.anthropic.claude-fable-5-1",
        other_mcp_config=configs[1],
        system_prompt=abx_harness.GROUNDED_ARM_SYSTEM_PROMPT,
    )
    assert str(run) in " ".join(host_args), "the host argv names the run directory"

    rewritten = container_argv(host_args, mounts)

    assert len(rewritten) == len(host_args), "no token added or dropped"
    assert rewritten[rewritten.index("--add-dir") + 1] == CONTAINER_WORKSPACE
    at = rewritten.index("--mcp-config")
    assert rewritten[at + 1 : at + 3] == [
        f"{CONTAINER_ETC}/mcp-b-1.json",
        f"{CONTAINER_ETC}/mcp-other-b-1.json",
    ], "both files, in order, under /etc/arm by their names"
    moved = {rewritten.index("--add-dir") + 1, at + 1, at + 2}
    for i, (before, after) in enumerate(zip(host_args, rewritten, strict=True)):
        if i in moved:
            assert before != after
        else:
            assert before == after, f"token {i} ({before[:40]!r}) changed"
    assert rewritten[rewritten.index("-p") + 1] == prompt, "the prompt is byte-identical"
    assert rewritten[rewritten.index("--settings") + 1] == abx_harness.ARM_SETTINGS
    assert str(run) not in " ".join(rewritten), "no host path remains"
    assert foreign_host_paths(rewritten, mounts) == []

    # A directory inside the worktree (the multirepo layout's extra dirs) maps under the workspace;
    # the mount targets map to themselves; a cache source maps to its own target.
    assert map_host_path(str(mounts.worktree / "ts-order-service"), mounts) == (
        f"{CONTAINER_WORKSPACE}/ts-order-service"
    )
    assert map_host_path(str(mounts.caches[0][0]), mounts) == "/home/agent/.m2"
    assert map_host_path(str(mounts.config_dir), mounts) == "/home/agent/claude-config"
    assert map_host_path(str(tmp_path / "elsewhere"), mounts) is None
    with_extra = container_argv(
        [*host_args, "--add-dir", str(mounts.worktree / "ts-order-service")], mounts
    )
    assert with_extra[-1] == f"{CONTAINER_WORKSPACE}/ts-order-service"


def test_an_unmapped_host_path_in_the_argv_is_refused(tmp_path: Path) -> None:
    run = _run_dir(tmp_path)
    configs = write_container_mcp_configs(
        run, "b", 1, lorekeeper=True, other=OTHER_SERVERS, lorekeeper_env=LOREKEEPER_ENV
    )
    mounts = _mounts(run, "b", 1, configs)
    base = ["-p", "hello", "--add-dir", str(mounts.worktree), "--mcp-config", *map(str, configs)]
    assert container_argv(base, mounts) == [
        "-p",
        "hello",
        "--add-dir",
        CONTAINER_WORKSPACE,
        "--mcp-config",
        f"{CONTAINER_ETC}/mcp-b-1.json",
        f"{CONTAINER_ETC}/mcp-other-b-1.json",
    ]

    # An `--add-dir` that is not a declared mount: the harness checkout, say.
    checkout = tmp_path / "Autonomous-Agent"
    with pytest.raises(ValueError, match=r"--add-dir.*Autonomous-Agent"):
        container_argv([*base, "--add-dir", str(checkout)], mounts)
    # An MCP config the container does not mount - the run-level `mcp.json` of the arm-X layout.
    with pytest.raises(ValueError, match=r"--mcp-config.*mcp\.json"):
        container_argv([*base, "--mcp-config", str(run / "mcp.json")], mounts)
    # A host path anywhere else - here inside an appended system prompt - is a leak, not a rewrite.
    with pytest.raises(ValueError, match=r"wt-b-1"):
        container_argv(
            [*base, "--append-system-prompt", f"The repository is at {mounts.worktree}."],
            mounts,
        )
    # A flag with no value cannot be rewritten and is refused rather than passed through.
    with pytest.raises(ValueError, match=r"--add-dir"):
        container_argv([*base, "--add-dir"], mounts)
    # A relative value is not a declared mount either.
    with pytest.raises(ValueError, match=r"--add-dir"):
        container_argv([*base, "--add-dir", "wt-b-1"], mounts)


def test_write_mcp_config_without_the_operators_file_records_the_in_image_server(
    tmp_path: Path,
) -> None:
    """An installed package has no `.mcp.json` beside it (an image's site-packages). The record
    then says what arm B is grounded by: the in-image server, the same document
    `write_container_mcp_configs` hands the arm."""
    project = tmp_path / "site-packages"
    project.mkdir(parents=True)
    path = abx_harness.write_mcp_config(tmp_path / "run" / "mcp.json", project=project)
    assert path == tmp_path / "run" / "mcp.json"
    assert json.loads(path.read_text(encoding="utf-8")) == lorekeeper_server_document({})


def test_write_mcp_config_copies_the_operators_declaration_when_present(tmp_path: Path) -> None:
    project = tmp_path / "checkout"
    project.mkdir(parents=True)
    declared = {
        "command": "${LOREKEEPER_PYTHON:-python3}",
        "args": ["-m", "lorekeeper.cli", "serve"],
        "env": {"LOREKEEPER_S3_KB_BUCKET": "${LOREKEEPER_S3_KB_BUCKET}"},
    }
    (project / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"lorekeeper": declared, "aws-mcp": {"command": "uvx"}}}),
        encoding="utf-8",
    )
    path = abx_harness.write_mcp_config(tmp_path / "run" / "mcp.json", project=project)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "mcpServers": {LOREKEEPER_SERVER_NAME: declared}
    }, "the operator's declaration verbatim, the other servers left to mcp-other"


def test_exit_criteria_arm_b_record_without_the_operators_mcp_json(tmp_path: Path) -> None:
    """Arm B's record is written with and without the operator's `.mcp.json`."""
    test_write_mcp_config_without_the_operators_file_records_the_in_image_server(tmp_path / "a")
    test_write_mcp_config_copies_the_operators_declaration_when_present(tmp_path / "b")


def test_the_ambient_identity_document_names_no_static_credential(tmp_path: Path) -> None:
    """Under the AgentCore launcher no `LOREKEEPER_AWS_*` value reaches the session, and Claude
    Code keeps an unset `${VAR}` as text - so the frozen document's credential expansions would
    become literal static keys. The ambient document names no credential: the
    server inherits the session's container-credential variables and is the execution role."""
    doc = lorekeeper_server_document(LOREKEEPER_ENV, ambient_identity=True)
    server = doc["mcpServers"][LOREKEEPER_SERVER_NAME]
    assert [server["command"], *server["args"]] == list(LOREKEEPER_SERVER_COMMAND)
    assert server["env"] == {
        **LOREKEEPER_ENV,
        "AWS_REGION": SERVER_CREDENTIAL_EXPANSIONS["AWS_REGION"],
    }, "the kept store keys and the region fallback, nothing else"
    assert not {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"} & set(
        server["env"]
    )
    assert "${LOREKEEPER_AWS_ACCESS_KEY_ID}" not in json.dumps(doc)
    frozen = lorekeeper_server_document(LOREKEEPER_ENV)["mcpServers"][LOREKEEPER_SERVER_NAME]
    assert frozen["env"] == {**LOREKEEPER_ENV, **SERVER_CREDENTIAL_EXPANSIONS}, "docker: unchanged"
    run = _run_dir(tmp_path)
    written = write_container_mcp_configs(
        run, "b", 1, lorekeeper=True, other={}, lorekeeper_env=LOREKEEPER_ENV, ambient_identity=True
    )
    assert written == (run / "mcp-b-1.json",)
    assert json.loads(written[0].read_text(encoding="utf-8")) == doc


def test_exit_criteria_ambient_store_identity_under_a_launcher(tmp_path: Path) -> None:
    """The ambient store identity under a launcher. The harness side is
    `tests/unit/test_agentcore_benchmark_backend.py::
    test_run_agent_arm_b_under_a_launcher_writes_the_ambient_document`."""
    test_the_ambient_identity_document_names_no_static_credential(tmp_path)
