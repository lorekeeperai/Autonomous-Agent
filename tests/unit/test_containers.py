"""`autonomous_agent/containers.py` - the pure builders behind every agent container.

`autonomous_agent/harness/arm_container.py` re-exports them.
`AgentMounts` declares exactly the directories a kind may see, `agent_env` is an allow-list,
`agent_run_argv` is the hardened `docker run` the dispatcher issues, `missing_images` reads
`image inspect` return codes, and the Dockerfiles under `autonomous_agent/images/` parse. Nothing
here runs docker.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from autonomous_agent import containers
from autonomous_agent.config import DEFAULT_ROLE_IMAGES
from autonomous_agent.containers import (
    AGENT_COMMAND,
    CONTAINER_AGENT_DIR,
    CONTAINER_SHARED,
    CONTAINER_WORKSPACE,
    AgentMounts,
    ImagesMissing,
    agent_container_name,
    agent_env,
    agent_run_argv,
    foreign_host_paths,
    list_labelled_argv,
    missing_images,
    remove_argv,
)
from autonomous_agent.harness import arm_container

CREDS = {"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "s", "AWS_SESSION_TOKEN": "t"}
IMAGES_DIR = Path(__file__).resolve().parents[2] / "autonomous_agent" / "images"


def test_agent_mounts_declare_exactly_the_given_directories(tmp_path: Path) -> None:
    agent = tmp_path / "agents" / "business-1"
    shared = tmp_path / "shared"
    workspace = tmp_path / "workspace"
    assert AgentMounts(agent).pairs() == [(agent, CONTAINER_AGENT_DIR, False)]
    assert AgentMounts(agent, shared=shared).pairs() == [
        (agent, CONTAINER_AGENT_DIR, False),
        (shared, CONTAINER_SHARED, False),
    ]
    three = AgentMounts(agent, shared=shared, workspace=workspace)
    assert three.pairs() == [
        (agent, CONTAINER_AGENT_DIR, False),
        (shared, CONTAINER_SHARED, False),
        (workspace, CONTAINER_WORKSPACE, False),
    ]
    assert three.bind_args() == [
        "-v",
        f"{agent}:/agent",
        "-v",
        f"{shared}:/shared",
        "-v",
        f"{workspace}:/workspace",
    ]
    assert three.host_paths() == (str(agent), str(shared), str(workspace))


def test_agent_env_is_an_allow_list() -> None:
    env = agent_env(
        region="us-east-1",
        credentials=CREDS,
        lorekeeper={"LOREKEEPER_S3_KB_BUCKET": "b", "LOREKEEPER_AWS_REGION": "us-east-1"},
        extra={"AA_AGENT_KIND": "role"},
    )
    assert set(env) == {
        "HOME",
        "PATH",
        "LANG",
        "JAVA_HOME",
        "AWS_REGION",
        "LOREKEEPER_PYTHON",
        "UV_CACHE_DIR",
        "AA_AGENT_KIND",
        "LOREKEEPER_S3_KB_BUCKET",
        "LOREKEEPER_AWS_REGION",
        *CREDS,
    }
    assert env["LOREKEEPER_PYTHON"] == containers.CONTAINER_LOREKEEPER_PYTHON
    assert env["HOME"] == containers.CONTAINER_HOME
    # No credentials at all is legal (a container that calls no AWS API), a foreign key is not.
    assert "AWS_ACCESS_KEY_ID" not in agent_env(region="us-east-1")
    with pytest.raises(ValueError, match="credentials may hold only"):
        agent_env(region="r", credentials={**CREDS, "AWS_PROFILE": "x"})
    with pytest.raises(ValueError, match="LOREKEEPER_"):
        agent_env(region="r", lorekeeper={"HOME": "/root"})
    # The host's own keys are refused too: a profile resolves only against the host's
    # ~/.aws, and the interpreter is the image's own.
    with pytest.raises(ValueError, match="LOREKEEPER_AWS_PROFILE"):
        agent_env(
            region="r", lorekeeper={"LOREKEEPER_S3_KB_BUCKET": "b", "LOREKEEPER_AWS_PROFILE": "p"}
        )
    with pytest.raises(ValueError, match="LOREKEEPER_PYTHON"):
        agent_env(region="r", lorekeeper={"LOREKEEPER_PYTHON": "/usr/bin/python3.12"})
    with pytest.raises(ValueError, match="AA_"):
        agent_env(region="r", extra={"PATH": "/evil"})


def test_agent_run_argv_is_hardened_and_names_no_foreign_host_path(tmp_path: Path) -> None:
    agent = tmp_path / "agents" / "developer-S-3-1"
    mounts = AgentMounts(agent, shared=tmp_path / "shared", workspace=tmp_path / "workspace")
    name = agent_container_name("20260927T001200-abc", "child", "S-3", 1)
    argv = agent_run_argv(
        runtime="docker",
        image="aa-developer:2026-09",
        name=name,
        run_id="20260927T001200-abc",
        mounts=mounts,
        env=agent_env(region="us-east-1", credentials=CREDS),
    )
    assert argv[:3] == ["docker", "run", "--rm"]
    assert "--detach" not in argv
    assert argv[argv.index("--name") + 1] == name
    assert argv[argv.index("--label") + 1] == "aa.run_id=20260927T001200-abc"
    for flag in ("--read-only", "--cap-drop", "--security-opt", "--pids-limit"):
        assert flag in argv
    assert argv[argv.index("--user") + 1] == "1000:1000"
    assert argv[argv.index("--cap-drop") + 1] == "ALL"
    assert argv[argv.index("--security-opt") + 1] == "no-new-privileges"
    assert argv.count("-v") == 3
    assert argv[-len(AGENT_COMMAND) - 1] == "aa-developer:2026-09"
    assert tuple(argv[-len(AGENT_COMMAND) :]) == AGENT_COMMAND
    assert AGENT_COMMAND[1:3] == ("-m", "autonomous_agent.agent_main")
    assert AGENT_COMMAND[-2:] == ("--agent-dir", CONTAINER_AGENT_DIR)
    assert foreign_host_paths(argv, mounts) == []
    # A container name is a docker name: no slash, no colon, the run, the kind, the id, the attempt.
    assert re.fullmatch(r"aa-[A-Za-z0-9_.-]+-child-S-3-1", name)
    assert (
        agent_container_name("run", "researcher", "business/2", 2)
        == "aa-run-researcher-business-2-2"
    )
    assert (
        agent_container_name("run", "role", "architect_design", 1)
        == "aa-run-role-architect_design-1"
    )


def test_missing_images_reads_inspect_return_codes_and_names_build_sh() -> None:
    seen: list[list[str]] = []

    def runner(argv: list[str]) -> int:
        seen.append(argv)
        return 0 if argv[-1] == "aa-business:2026-09" else 1

    missing = missing_images(
        "docker", ["aa-business:2026-09", "aa-architect:2026-09", "aa-business:2026-09"], runner
    )
    assert missing == ["aa-architect:2026-09"]
    assert seen == [
        ["docker", "image", "inspect", "aa-business:2026-09"],
        ["docker", "image", "inspect", "aa-architect:2026-09"],
    ], "each image inspected once, in order"
    err = ImagesMissing(["aa-architect:2026-09", "aa-developer:2026-09"])
    assert isinstance(err, ValueError)
    text = str(err)
    assert "aa-architect:2026-09" in text and "aa-developer:2026-09" in text
    assert "autonomous_agent/images/build.sh" in text and "AA_ROLE_IMAGE_" in text
    assert missing_images("docker", [], runner) == []


def test_sweep_argv_selects_by_this_runs_label_only() -> None:
    assert list_labelled_argv("docker", "r-1") == [
        "docker",
        "ps",
        "-aq",
        "--filter",
        "label=aa.run_id=r-1",
    ]
    assert remove_argv("docker", ["abc", "def"]) == ["docker", "rm", "-f", "abc", "def"]
    with pytest.raises(ValueError):
        remove_argv("docker", [])


def test_the_four_dockerfiles_parse_and_build_sh_names_them() -> None:
    """Four Dockerfiles and no `aa-executer` image: the integration pass and the test preflight run in
    the developer image, which carries the Maven toolchain and `MAVEN_CONFIG`."""
    files = {
        "base": IMAGES_DIR / "base.Dockerfile",
        "business": IMAGES_DIR / "business.Dockerfile",
        "architect_design": IMAGES_DIR / "architect.Dockerfile",
        "developer": IMAGES_DIR / "developer.Dockerfile",
    }
    for path in files.values():
        assert path.is_file(), path
    assert not (IMAGES_DIR / "executer.Dockerfile").exists(), "retired by AA-299"
    texts = {k: p.read_text() for k, p in files.items()}
    froms = {k: re.findall(r"(?m)^FROM\s+(\S+)", t) for k, t in texts.items()}
    assert froms["base"] == ["public.ecr.aws/amazonlinux/amazonlinux:2023"]
    for role in ("business", "architect_design", "developer"):
        assert froms[role] == ["${AA_REGISTRY}/" + containers.BASE_IMAGE], role
    for k, t in texts.items():
        assert not re.search(r"(?m)^ENV\s+.*AWS_(ACCESS|SECRET|SESSION)", t), k
        assert "ENTRYPOINT" not in t or "autonomous_agent.agent_main" in t
    for role in ("business", "architect_design", "developer"):
        assert "autonomous_agent.agent_main" in texts[role], role
    assert re.search(r"(?m)^USER\s+(agent|1000)\s*$", texts["base"])
    assert re.search(r"(?m)^USER\s+(agent|1000)\s*$", texts["developer"])
    assert "useradd -u 1000" in texts["base"] and containers.AGENT_PYTHON in texts["base"]
    assert "useradd" not in texts["developer"], "the user is the base's, inherited"
    assert re.search(r"(?m)^ENV\s+.*MAVEN_CONFIG=/home/agent/\.m2", texts["developer"])
    build = (IMAGES_DIR / "build.sh").read_text()
    assert "set -euo pipefail" in build
    assert "executer" not in "\n".join(
        line for line in build.splitlines() if not line.lstrip().startswith("#")
    ), "build.sh builds no executer image"
    order = [build.index(tag) for tag in (containers.BASE_IMAGE, *DEFAULT_ROLE_IMAGES.values())]
    assert order == sorted(order), "the base is built first, then the three roles"
    assert "arm_image" not in build, "the role images are their own script"


def test_the_benchmark_module_re_exports_the_moved_builders() -> None:
    assert arm_container.container_run_argv is containers.container_run_argv
    assert arm_container.kill_argv is containers.kill_argv
    assert arm_container.exec_argv is containers.exec_argv
    assert arm_container.foreign_host_paths is containers.foreign_host_paths
    assert arm_container.CONTAINER_WORKSPACE == containers.CONTAINER_WORKSPACE == "/workspace"
    assert arm_container.TMPFS_OPTIONS is containers.TMPFS_OPTIONS


def test_agent_mounts_render_caches_after_the_workspace(tmp_path: Path) -> None:
    """A building container may also see a host Maven repository at the image's `MAVEN_CONFIG`,
    rendered after the workspace and read-write."""
    from autonomous_agent.containers import CONTAINER_M2

    agent = tmp_path / "agents" / "role-integration-1"
    shared, workspace, m2 = tmp_path / "shared", tmp_path / "workspace", tmp_path / "cache" / "m2"
    assert CONTAINER_M2 == "/home/agent/.m2"
    mounts = AgentMounts(agent, shared=shared, workspace=workspace, caches=((m2, CONTAINER_M2),))
    assert mounts.pairs() == [
        (agent, CONTAINER_AGENT_DIR, False),
        (shared, CONTAINER_SHARED, False),
        (workspace, CONTAINER_WORKSPACE, False),
        (m2, CONTAINER_M2, False),
    ]
    assert mounts.bind_args()[-2:] == ["-v", f"{m2}:/home/agent/.m2"]
    assert mounts.host_paths()[-1] == str(m2)
    assert AgentMounts(agent).caches == () and AgentMounts(agent).pairs() == [
        (agent, CONTAINER_AGENT_DIR, False)
    ]


def test_agent_env_observability_allow_list() -> None:
    """The observability keys travel into a role container when the operator set them, and only
    those - a header variable (a bearer token's home) is refused by name."""
    env = agent_env(
        region="r",
        observability={
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://c:4318",
            "AGENT_OBSERVABILITY_ENABLED": "true",
        },
    )
    assert env["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://c:4318"
    assert env["AGENT_OBSERVABILITY_ENABLED"] == "true"
    assert set(containers.OBSERVABILITY_ENV_KEYS) == {
        "AGENT_OBSERVABILITY_ENABLED",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
        "OTEL_SERVICE_NAME",
        "OTEL_RESOURCE_ATTRIBUTES",
    }
    with pytest.raises(ValueError, match="OTEL_EXPORTER_OTLP_HEADERS"):
        agent_env(region="r", observability={"OTEL_EXPORTER_OTLP_HEADERS": "x"})
    with pytest.raises(ValueError, match="FOO"):
        agent_env(region="r", observability={"FOO": "x"})
    # Nothing passed, nothing added.
    assert not set(containers.OBSERVABILITY_ENV_KEYS) & set(agent_env(region="r"))
    assert not set(containers.OBSERVABILITY_ENV_KEYS) & set(agent_env(region="r", observability={}))
    # `observability_env` keeps the allow-listed keys that are set and non-empty, nothing else.
    host = {
        "OTEL_EXPORTER_OTLP_ENDPOINT": "http://c:4318",
        "OTEL_EXPORTER_OTLP_HEADERS": "Authorization=Bearer x",
        "OTEL_SERVICE_NAME": "",
        "AGENT_OBSERVABILITY_ENABLED": "true",
        "HOME": "/home/x",
        "AWS_SECRET_ACCESS_KEY": "nope",
    }
    assert containers.observability_env(host) == {
        "AGENT_OBSERVABILITY_ENABLED": "true",
        "OTEL_EXPORTER_OTLP_ENDPOINT": "http://c:4318",
    }
    assert containers.observability_env({}) == {}
    assert (
        agent_env(region="r", observability=containers.observability_env(host))[
            "OTEL_EXPORTER_OTLP_ENDPOINT"
        ]
        == "http://c:4318"
    )
    assert containers.INVOCATION_ID_ENV == "AA_INVOCATION_ID"
    assert containers.INVOCATION_ID_ENV.startswith(containers.EXTRA_PREFIX)
