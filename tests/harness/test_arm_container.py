"""Tests for `autonomous_agent/harness/arm_container.py` - the pure builders behind the contained arms.

Every function under test is pure: no daemon, no filesystem beyond `tmp_path`. The argv, the mount set,
the environment and the settings document are what a test can read - the container is the enforcement,
and these are the only place its shape is decided.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from autonomous_agent.harness.abx_harness import ARM_SETTINGS
from autonomous_agent.harness.arm_container import (
    ARM_IMAGE_ENV,
    CACHE_TMPFS_OPTIONS,
    CONTAINER_CONFIG_DIR,
    CONTAINER_ETC,
    CONTAINER_HOME,
    CONTAINER_TMPFS,
    CONTAINER_USER,
    CONTAINER_WORKSPACE,
    DEFAULT_ARM_IMAGE,
    TMP_TMPFS_OPTIONS,
    ArmMounts,
    arm_image,
    bedrock_domains,
    container_env,
    container_run_argv,
    exec_argv,
    foreign_host_paths,
    kill_argv,
    sandboxed_settings_document,
)

CREDS = {
    "AWS_ACCESS_KEY_ID": "AKIAEXAMPLE",
    "AWS_SECRET_ACCESS_KEY": "secret",
    "AWS_SESSION_TOKEN": "token",
}


def _mounts(tmp_path: Path) -> ArmMounts:
    run = tmp_path / "runs" / "smoketest-x-25092026T0516"
    for d in ("wt-a-1", "claude-config-a-1", "cache-a-1/m2", "cache-a-1/npm"):
        (run / d).mkdir(parents=True)
    (run / "mcp-other-a-1.json").write_text("{}", encoding="utf-8")
    return ArmMounts(
        worktree=run / "wt-a-1",
        config_dir=run / "claude-config-a-1",
        caches=(
            (run / "cache-a-1" / "m2", "/home/agent/.m2"),
            (run / "cache-a-1" / "npm", "/home/agent/.npm"),
        ),
        mcp_configs=(run / "mcp-other-a-1.json",),
    )


def test_the_image_name_comes_from_the_environment_with_a_default() -> None:
    assert ARM_IMAGE_ENV == "AA_ARM_IMAGE"
    assert arm_image({}) == DEFAULT_ARM_IMAGE == "aa-arm:2026-09"
    assert arm_image({ARM_IMAGE_ENV: ""}) == DEFAULT_ARM_IMAGE, "empty counts as unset"
    assert arm_image({ARM_IMAGE_ENV: "registry/aa-arm:x"}) == "registry/aa-arm:x"


def test_the_run_argv_mounts_exactly_the_four_kinds_and_names_no_other_host_path(
    tmp_path: Path,
) -> None:
    mounts = _mounts(tmp_path)
    env = container_env(
        credentials=CREDS, region="us-east-1", model_id="us.anthropic.claude-fable-5-1"
    )
    argv = container_run_argv(
        runtime="docker",
        image="aa-arm:2026-09",
        name="aa-arm-a-1-deadbeef",
        run_id="smoketest-x-25092026T0516",
        mounts=mounts,
        env=env,
        command=["claude", "-p", "hello", "--add-dir", CONTAINER_WORKSPACE],
    )
    assert argv[:3] == ["docker", "run", "--rm"]
    joined = " ".join(argv)
    for flag in (
        "--read-only",
        # Docker's tmpfs is `noexec` by default and Maven's jansi native library loads from
        # `/tmp`. `.cache` is owned by uid 1000, or Claude Code's MCP logs land nowhere (ENOENT).
        "--tmpfs /tmp:rw,exec,nosuid,size=",
        "--tmpfs /home/agent/.cache:rw,nosuid,uid=1000,gid=1000,mode=0755 ",
        "--user 1000:1000",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--pids-limit 512",
        "--label aa.run_id=smoketest-x-25092026T0516",
        "--name aa-arm-a-1-deadbeef",
        f"-w {CONTAINER_WORKSPACE}",
    ):
        assert flag in joined, flag
    binds = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-v"]
    assert binds == [
        f"{mounts.worktree}:{CONTAINER_WORKSPACE}",
        f"{mounts.config_dir}:{CONTAINER_CONFIG_DIR}",
        f"{mounts.caches[0][0]}:/home/agent/.m2",
        f"{mounts.caches[1][0]}:/home/agent/.npm",
        f"{mounts.mcp_configs[0]}:{CONTAINER_ETC}/mcp-other-a-1.json:ro",
    ], "the four mount kinds, in a fixed order, MCP files read-only"
    assert foreign_host_paths(argv, mounts) == [], "no host path outside the declared mounts"
    assert argv[argv.index("aa-arm:2026-09") + 1 :] == [
        "claude",
        "-p",
        "hello",
        "--add-dir",
        CONTAINER_WORKSPACE,
    ]
    assert "--detach" not in argv
    # a foreign path is caught
    leaky = argv[:-1] + [str(tmp_path / "elsewhere")]
    assert foreign_host_paths(leaky, mounts) == [str(tmp_path / "elsewhere")]


def test_a_keep_alive_container_detaches_and_sleeps(tmp_path: Path) -> None:
    mounts = ArmMounts(worktree=tmp_path / "wt-x-1", config_dir=None)
    env = container_env(credentials=CREDS, region="us-east-1", model_id="m")
    argv = container_run_argv(
        runtime="docker", image="img", name="n", run_id="r", mounts=mounts, env=env, keep_alive=True
    )
    assert "--detach" in argv and argv[-2:] == ["sleep", "infinity"]
    assert [argv[i + 1] for i, tok in enumerate(argv) if tok == "-v"] == [
        f"{tmp_path / 'wt-x-1'}:{CONTAINER_WORKSPACE}"
    ]
    with pytest.raises(ValueError):
        container_run_argv(
            runtime="docker",
            image="img",
            name="n",
            run_id="r",
            mounts=mounts,
            env=env,
            keep_alive=True,
            command=["claude"],
        )
    with pytest.raises(ValueError):
        container_run_argv(
            runtime="docker", image="img", name="n", run_id="r", mounts=mounts, env=env
        )


def test_the_environment_is_the_allow_list_and_reads_nothing_from_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PWD", "/home/ec2-user/Workspace/edof/Lorekeeper-All/Autonomous-Agent")
    monkeypatch.setenv("AA_MODEL_RETRY_ATTEMPTS", "6")
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", "bucket")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "abc")
    env = container_env(
        credentials=CREDS, region="us-east-1", model_id="us.anthropic.claude-fable-5-1"
    )
    assert set(env) == {
        "HOME",
        "PATH",
        "LANG",
        "JAVA_HOME",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_USE_BEDROCK",
        "AWS_REGION",
        "ANTHROPIC_DEFAULT_FABLE_MODEL",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    }
    assert env["HOME"] == "/home/agent" and env["CLAUDE_CONFIG_DIR"] == CONTAINER_CONFIG_DIR
    assert env["CLAUDE_CODE_USE_BEDROCK"] == "1" and env["AWS_REGION"] == "us-east-1"
    for absent in (
        "PWD",
        "OLDPWD",
        "AA_MODEL_RETRY_ATTEMPTS",
        "LOREKEEPER_S3_KB_BUCKET",
        "CLAUDE_CODE_SESSION_ID",
    ):
        assert absent not in env
    # arm B: the Lorekeeper variables, and only variables of that prefix
    grounded = container_env(
        credentials=CREDS,
        region="us-east-1",
        model_id="m",
        lorekeeper={"LOREKEEPER_S3_KB_BUCKET": "bucket", "LOREKEEPER_AWS_REGION": "us-east-1"},
    )
    assert grounded["LOREKEEPER_S3_KB_BUCKET"] == "bucket"
    with pytest.raises(ValueError):
        container_env(
            credentials=CREDS, region="us-east-1", model_id="m", lorekeeper={"AWS_PROFILE": "x"}
        )
    with pytest.raises(ValueError):
        container_env(credentials={**CREDS, "AWS_PROFILE": "x"}, region="us-east-1", model_id="m")
    # a session token is optional (long-lived keys), the other two are not
    no_token = container_env(
        credentials={k: v for k, v in CREDS.items() if k != "AWS_SESSION_TOKEN"},
        region="r",
        model_id="m",
    )
    assert "AWS_SESSION_TOKEN" not in no_token
    with pytest.raises(ValueError):
        container_env(credentials={"AWS_ACCESS_KEY_ID": "k"}, region="r", model_id="m")


def test_the_sandboxed_settings_document_keeps_every_existing_key_and_adds_the_sandbox_keys() -> (
    None
):
    base = json.loads(ARM_SETTINGS)
    doc = json.loads(
        sandboxed_settings_document(ARM_SETTINGS, allowed_domains=bedrock_domains("us-east-1"))
    )
    for key in ("disableAllHooks", "env", "model"):
        assert doc[key] == base[key], key
    assert doc["permissions"]["defaultMode"] == base["permissions"]["defaultMode"]
    assert doc["permissions"]["blockReadsOutsideWorkingDirectories"] is True
    assert set(doc["permissions"]["deny"]) >= {"Read(//)", "Read(~/)"}
    sandbox = doc["sandbox"]
    assert sandbox["enabled"] is True
    assert sandbox["failIfUnavailable"] is True
    assert sandbox["allowUnsandboxedCommands"] is False
    assert set(sandbox["filesystem"]["denyRead"]) == {"/home", "/mnt", CONTAINER_ETC}
    assert CONTAINER_WORKSPACE in sandbox["filesystem"]["allowRead"]
    assert sandbox["network"]["allowedDomains"] == [
        "bedrock-runtime.us-east-1.amazonaws.com",
        "sts.us-east-1.amazonaws.com",
    ]
    denied = {e["name"]: e["mode"] for e in sandbox["credentials"]["envVars"]}
    assert denied == {"AWS_SECRET_ACCESS_KEY": "deny", "AWS_SESSION_TOKEN": "deny"}
    # extra allow-read paths (the cache mounts) and extra domains ride along; existing deny rules survive
    base2 = json.dumps({**base, "permissions": {**base["permissions"], "deny": ["WebFetch"]}})
    doc2 = json.loads(
        sandboxed_settings_document(
            base2, allowed_domains=["a.example"], allow_read=["/home/agent/.m2"]
        )
    )
    assert set(doc2["permissions"]["deny"]) == {"WebFetch", "Read(//)", "Read(~/)"}
    assert doc2["sandbox"]["filesystem"]["allowRead"] == [CONTAINER_WORKSPACE, "/home/agent/.m2"]
    assert doc2["sandbox"]["network"]["allowedDomains"] == ["a.example"]


def test_exec_argv_runs_the_command_under_an_in_container_timeout() -> None:
    argv = exec_argv("docker", "aa-x-1", "mvn -o -pl ts-common test | tail -5", 600)
    assert argv[:5] == ["docker", "exec", "-w", CONTAINER_WORKSPACE, "aa-x-1"]
    assert argv[5:7] == ["sh", "-c"]
    inner = argv[7]
    assert inner.startswith("timeout -k 5 600 sh -c ")
    assert re.search(r"'mvn -o -pl ts-common test \| tail -5'$", inner), inner
    assert len(argv) == 8
    assert kill_argv("docker", "aa-x-1") == ["docker", "kill", "aa-x-1"]
    with pytest.raises(ValueError):
        exec_argv("docker", "aa-x-1", "true", 0)


# --- the inner sandbox is emitted only when bubblewrap was measured available ---------------------


def test_the_sandbox_block_is_emitted_only_when_bubblewrap_was_measured_available() -> None:
    """Docker's builtin seccomp profile blocks the user namespaces bubblewrap needs, so
    `sandbox.failIfUnavailable` would refuse every trial where the canary measured it unavailable.
    The permission rules never depend on bubblewrap and stay either way."""
    domains = bedrock_domains("us-east-1")
    with_inner = json.loads(sandboxed_settings_document(ARM_SETTINGS, allowed_domains=domains))
    without = json.loads(
        sandboxed_settings_document(ARM_SETTINGS, allowed_domains=domains, inner_sandbox=False)
    )
    assert "sandbox" in with_inner and "sandbox" not in without
    for doc in (with_inner, without):
        assert doc["permissions"]["blockReadsOutsideWorkingDirectories"] is True
        assert set(doc["permissions"]["deny"]) >= {"Read(//)", "Read(~/)"}
        assert doc["disableAllHooks"] is True and doc["env"]["CLAUDE_CODE_USE_BEDROCK"] == "1"
    assert {k: v for k, v in with_inner.items() if k != "sandbox"} == without


# --- the cache tmpfs belongs to the user the harness runs as --------------------------------------


def test_the_cache_tmpfs_is_owned_by_the_unprivileged_user(tmp_path: Path) -> None:
    """Docker mounts a tmpfs root-owned `755`, so under `--user 1000:1000` Claude Code cannot
    create `~/.cache/claude-cli-nodejs/` and drops every MCP log batch. `uid=1000,gid=1000` hands
    the mount to the unprivileged user at mount time (the root filesystem is read-only, so nothing
    can `chown` it later); `/tmp` keeps its own options."""
    assert CACHE_TMPFS_OPTIONS == "rw,nosuid,uid=1000,gid=1000,mode=0755"
    assert TMP_TMPFS_OPTIONS == "rw,exec,nosuid,size=4g", "/tmp is unchanged"
    uid, gid = CONTAINER_USER.split(":")
    assert (
        f"uid={uid}" in CACHE_TMPFS_OPTIONS and f"gid={gid}" in CACHE_TMPFS_OPTIONS
    ), "the cache is owned by the user `--user` runs as"
    assert "exec" not in CACHE_TMPFS_OPTIONS.split(","), "exec was bought for /tmp only"

    mounts = _mounts(tmp_path)
    env = container_env(credentials=CREDS, region="us-east-1", model_id="m")
    argv = container_run_argv(
        runtime="docker",
        image="aa-arm:2026-09",
        name="aa-arm-b-1-deadbeef",
        run_id="smoketest-x-25092026T1538",
        mounts=mounts,
        env=env,
        command=["claude", "-p", "hello"],
    )
    tmpfs = [argv[i + 1] for i, tok in enumerate(argv) if tok == "--tmpfs"]
    assert tmpfs == [
        f"/tmp:{TMP_TMPFS_OPTIONS}",
        f"{CONTAINER_HOME}/.cache:{CACHE_TMPFS_OPTIONS}",
    ], "every tmpfs target carries its own options - no bare target, no other target"
    assert f"{CONTAINER_HOME}/.cache:rw,nosuid,uid=1000,gid=1000,mode=0755" in tmpfs
    assert tuple(CONTAINER_TMPFS) == ("/tmp", f"{CONTAINER_HOME}/.cache")
    # a `--tmpfs` value is a container path, never a leak - for either target
    assert foreign_host_paths(argv, mounts) == []
    # the arm-X run container (keep-alive) carries the very same two mounts
    keep_alive = container_run_argv(
        runtime="docker",
        image="aa-arm:2026-09",
        name="aa-x-1",
        run_id="r",
        mounts=ArmMounts(worktree=tmp_path / "wt-x-1", config_dir=None),
        env=env,
        keep_alive=True,
    )
    assert [keep_alive[i + 1] for i, tok in enumerate(keep_alive) if tok == "--tmpfs"] == tmpfs


def test_the_imds_probe_argv_is_hardened_mountless_and_credential_free() -> None:
    """The IMDS probe container is the trial's own `docker run` - read-only,
    uid 1000, every capability dropped, no new privileges, the pids limit, the same network mode -
    with no bind mount at all and an environment carrying no credential variable and no store key,
    running `imds_probe_command()` under bash. The name and label follow the canary's rule."""
    from autonomous_agent.harness import arm_run as abx_benchmark

    argv = abx_benchmark.imds_probe_argv(runtime="docker", image="aa-arm:test", run_id="smoke t/1")
    assert argv[:3] == ["docker", "run", "--rm"]
    for flag in ("--read-only", "--cap-drop", "--security-opt", "--pids-limit", "--user"):
        assert flag in argv, flag
    assert argv[argv.index("--cap-drop") + 1] == "ALL"
    assert argv[argv.index("--security-opt") + 1] == "no-new-privileges"
    assert argv[argv.index("--user") + 1] == "1000:1000"
    assert "--detach" not in argv and "--network" not in argv
    assert "-v" not in argv, "no mount: the probe reads nothing of the host"
    assert argv[argv.index("--name") + 1] == f"{abx_benchmark.IMDS_PROBE_NAME_PREFIX}smoke-t-1"
    assert argv[argv.index("--label") + 1] == "aa.run_id=smoke t/1"
    assert "aa-arm:test" in argv
    passed = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-e"]
    assert passed, "the allow-listed environment rides"
    for forbidden in ("AWS_ACCESS_KEY_ID=", "AWS_SECRET_ACCESS_KEY=", "AWS_SESSION_TOKEN="):
        assert not any(p.startswith(forbidden) for p in passed), forbidden
    assert not any(p.startswith("LOREKEEPER_") for p in passed), "no store key either"
    assert argv[-3:] == ["bash", "-c", abx_benchmark.imds_probe_command()]

    bridged = abx_benchmark.imds_probe_argv(
        runtime="docker", image="aa-arm:test", run_id="t", network="bridge"
    )
    assert bridged[bridged.index("--network") + 1] == "bridge"


def test_the_agent_arm_argv_carries_no_seccomp_profile_and_no_systempaths_override(
    tmp_path: Path,
) -> None:
    """The argv's only `--security-opt` is `no-new-privileges`, for the arm's own process and for
    the keep-alive run container alike: no seccomp profile and no `systempaths=unconfined`."""
    mounts = _mounts(tmp_path)
    env = container_env(
        credentials=CREDS, region="us-east-1", model_id="us.anthropic.claude-fable-5-1"
    )
    shapes: list[dict[str, object]] = [
        {"command": ["claude", "-p", "hello", "--add-dir", CONTAINER_WORKSPACE]},
        {"keep_alive": True},
    ]
    for kwargs in shapes:
        argv = container_run_argv(
            runtime="docker",
            image="aa-arm:2026-09",
            name="aa-arm-a-1-deadbeef",
            run_id="smoketest-x-26092026T1045",
            mounts=mounts,
            env=env,
            **kwargs,  # type: ignore[arg-type]
        )
        opts = [argv[i + 1] for i, tok in enumerate(argv) if tok == "--security-opt"]
        assert opts == ["no-new-privileges"], opts
        assert not any("seccomp=" in tok or "systempaths=" in tok for tok in argv), argv


def test_estate_mount_is_the_fifth_kind_read_only(tmp_path: Path) -> None:
    """`ArmMounts.estate` binds the estate's bare mirrors read-only at `CONTAINER_ESTATE`, after the caches
    and before the MCP files; `estate=None` (every mono trial) leaves the four-kind lists byte-identical.
    """
    from autonomous_agent.harness.arm_container import CONTAINER_ESTATE

    assert CONTAINER_ESTATE == "/home/agent/estate"
    four = _mounts(tmp_path)
    bare = tmp_path / "estate" / "bare"
    bare.mkdir(parents=True)
    five = ArmMounts(
        worktree=four.worktree,
        config_dir=four.config_dir,
        caches=four.caches,
        mcp_configs=four.mcp_configs,
        estate=bare,
    )
    assert four.estate is None
    pairs = five.pairs()
    assert pairs[: 2 + len(four.caches)] == four.pairs()[: 2 + len(four.caches)]
    assert pairs[2 + len(four.caches)] == (bare, CONTAINER_ESTATE, True), "fifth, read-only"
    assert pairs[3 + len(four.caches) :] == four.pairs()[2 + len(four.caches) :]
    assert f"{bare}:{CONTAINER_ESTATE}:ro" in five.bind_args()
    assert str(bare) in five.host_paths()
    assert (
        ArmMounts(
            worktree=four.worktree,
            config_dir=four.config_dir,
            caches=four.caches,
            mcp_configs=four.mcp_configs,
            estate=None,
        ).bind_args()
        == four.bind_args()
    ), "None is today's list"
