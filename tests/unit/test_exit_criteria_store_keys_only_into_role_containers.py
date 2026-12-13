"""Store keys only into role containers.

A role container has no `~/.aws`, so a host `LOREKEEPER_AWS_PROFILE` passed into it makes the
in-image Lorekeeper server die with `botocore ProfileNotFound`, which the role reports only in the
wrapper's words - `MCPClientInitializationError: the client initialization failed: unhandled errors
in a TaskGroup (1 sub-exception)`. These tests pin that the store
keys are selected from one definition the harness shares, the frozen triple rides beside them, the
allow-list refuses the host's keys, the server never sees a profile - and a failure is readable from
the run directory (the leaf chain in `output.json`, the stderr tail in `stderr.txt`).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import agent_main, agent_protocol, containers, credentials, dispatcher
from autonomous_agent.agent_protocol import (
    KIND_ROLE,
    AgentOutput,
    AgentSpec,
    read_agent_output,
    write_agent_input,
)
from autonomous_agent.containers import agent_env
from autonomous_agent.dispatcher import AGENTS_DIR, PHASE_EXITED, ContainerFailed
from autonomous_agent.harness import abx_harness
from autonomous_agent.ledger import new_run
from tests.unit.test_agent_main import _settings
from tests.unit.test_dispatcher import (
    FakeProcess,
    FakeRunner,
    _container_events,
    _dispatcher,
    _rows,
)

ROOT = Path(__file__).resolve().parents[2]
DOCS = ("README.md", "docs/gotchas.md", "docs/architecture.md")
#: An operator's shell as this box's `.env` (sourced) leaves it: the store keys, the store profile,
#: the host's interpreter and corpus cache, a local store directory, and the operator's own profile.
HOST_SHELL = {
    "LOREKEEPER_S3_KB_BUCKET": "kb-bucket",
    "LOREKEEPER_AWS_REGION": "us-east-1",
    "LOREKEEPER_S3_VECTOR_BUCKET": "vec-bucket",
    "LOREKEEPER_AWS_PROFILE": "lorekeeper",
    "LOREKEEPER_PYTHON": "/home/op/Lorekeeper/.venv/bin/python",
    "LOREKEEPER_CORPUS_DIR": "/home/op/.cache/corpus",
    "LOREKEEPER_LOCAL_KB_DIR": "/home/op/kb",
    "AWS_PROFILE": "operator",
    "HOME": "/home/op",
}
STORE = {
    "LOREKEEPER_S3_KB_BUCKET": "kb-bucket",
    "LOREKEEPER_AWS_REGION": "us-east-1",
    "LOREKEEPER_S3_VECTOR_BUCKET": "vec-bucket",
}
#: What `credentials.store_credentials` freezes from the profile, on the host.
TRIPLE = {
    "LOREKEEPER_AWS_ACCESS_KEY_ID": "AKIASTOREEXAMPLE",
    "LOREKEEPER_AWS_SECRET_ACCESS_KEY": "store-secret",
    "LOREKEEPER_AWS_SESSION_TOKEN": "store-token",
}
HOST_ONLY = ("LOREKEEPER_AWS_PROFILE", "LOREKEEPER_PYTHON", "LOREKEEPER_CORPUS_DIR", "AWS_PROFILE")


def test_default_lorekeeper_environment_selects_the_store_keys_and_the_frozen_identity_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dispatcher, "store_credentials", lambda env: dict(TRIPLE))
    env = dispatcher.default_lorekeeper_environment(HOST_SHELL)
    assert env == {**STORE, **TRIPLE}, "the three store keys and the frozen triple, nothing else"
    for key in HOST_ONLY:
        assert key not in env, f"{key} is the host's own"
    assert (
        "LOREKEEPER_LOCAL_KB_DIR" not in env
    ), "a bucket is named, so the local directory stays home"
    # No bucket in the shell: the local store directory is the store.
    local_shell = {k: v for k, v in HOST_SHELL.items() if k != "LOREKEEPER_S3_KB_BUCKET"}
    local_env = dispatcher.default_lorekeeper_environment(local_shell)
    assert local_env[credentials.STORE_LOCAL_KEY] == "/home/op/kb"
    assert "LOREKEEPER_AWS_PROFILE" not in local_env
    # The one definition, and the allow-list admits exactly what it yields.
    assert credentials.STORE_KEYS == (
        "LOREKEEPER_S3_KB_BUCKET",
        "LOREKEEPER_AWS_REGION",
        "LOREKEEPER_S3_VECTOR_BUCKET",
    )
    assert credentials.STORE_LOCAL_KEY == "LOREKEEPER_LOCAL_KB_DIR"
    assert credentials.store_environment(HOST_SHELL) == STORE
    assert (
        credentials.store_environment({"LOREKEEPER_S3_KB_BUCKET": "", "LOREKEEPER_AWS_REGION": ""})
        == {}
    )
    assert credentials.store_environment(local_shell) == {
        "LOREKEEPER_AWS_REGION": "us-east-1",
        "LOREKEEPER_S3_VECTOR_BUCKET": "vec-bucket",
        "LOREKEEPER_LOCAL_KB_DIR": "/home/op/kb",
    }
    container = agent_env(region="us-east-1", credentials=None, lorekeeper=env)
    assert set(env) <= set(container) and "LOREKEEPER_AWS_PROFILE" not in container


def test_agent_env_refuses_the_hosts_lorekeeper_keys() -> None:
    assert containers.HOST_ONLY_LOREKEEPER_KEYS == frozenset(
        {"LOREKEEPER_AWS_PROFILE", "LOREKEEPER_PYTHON"}
    )
    assert credentials.STORE_PROFILE_ENV in containers.HOST_ONLY_LOREKEEPER_KEYS
    with pytest.raises(ValueError, match=r"LOREKEEPER_AWS_PROFILE.*~/\.aws"):
        agent_env(
            region="r",
            lorekeeper={"LOREKEEPER_S3_KB_BUCKET": "b", "LOREKEEPER_AWS_PROFILE": "lorekeeper"},
        )
    with pytest.raises(ValueError, match="LOREKEEPER_PYTHON"):
        agent_env(region="r", lorekeeper={"LOREKEEPER_PYTHON": "/usr/bin/python3.12"})
    # The store keys and the frozen triple pass; the interpreter in the result is the image's own.
    env = agent_env(region="r", lorekeeper={**STORE, **TRIPLE})
    assert env["LOREKEEPER_PYTHON"] == containers.CONTAINER_LOREKEEPER_PYTHON
    assert env["LOREKEEPER_AWS_ACCESS_KEY_ID"] == "AKIASTOREEXAMPLE"


def test_the_harness_store_keys_are_the_products() -> None:
    assert abx_harness.LOREKEEPER_S3_STORE_KEYS is credentials.STORE_KEYS
    assert abx_harness.LOREKEEPER_LOCAL_STORE_KEY == credentials.STORE_LOCAL_KEY
    assert abx_harness.lorekeeper_store_env is credentials.store_environment
    assert abx_harness.lorekeeper_store_env(HOST_SHELL) == STORE


def test_server_environment_for_never_emits_a_profile() -> None:
    given = {
        **TRIPLE,
        "LOREKEEPER_AWS_PROFILE": "lorekeeper",
        "LOREKEEPER_AWS_REGION": "eu-west-1",
        "LOREKEEPER_S3_KB_BUCKET": "kb",
        "HOME": "/home/agent",
    }
    out = agent_main.server_environment_for(given)
    assert out["AWS_ACCESS_KEY_ID"] == "AKIASTOREEXAMPLE"
    assert out["AWS_SECRET_ACCESS_KEY"] == "store-secret"
    assert out["AWS_SESSION_TOKEN"] == "store-token"
    assert "AWS_PROFILE" not in out and "LOREKEEPER_AWS_PROFILE" not in out
    assert out["LOREKEEPER_AWS_REGION"] == "eu-west-1" and "AWS_REGION" not in out
    assert out["HOME"] == "/home/agent" and out["LOREKEEPER_S3_KB_BUCKET"] == "kb"


class _MCPClientInitializationError(RuntimeError):
    """strands' wrapper, by shape: the message names a TaskGroup, the cause is the group."""


class _ProfileNotFound(Exception):
    pass


def _wrapped_failure() -> _MCPClientInitializationError:
    leaf = _ProfileNotFound("The config profile (lorekeeper) could not be found")
    group = ExceptionGroup("unhandled errors in a TaskGroup (1 sub-exception)", [leaf])
    wrapper = _MCPClientInitializationError(
        "the client initialization failed: unhandled errors in a TaskGroup (1 sub-exception)"
    )
    wrapper.__cause__ = group
    return wrapper


def test_describe_failure_names_the_leaf_of_a_wrapped_exception_group(tmp_path: Path) -> None:
    text = agent_main.describe_failure(_wrapped_failure())
    assert text.startswith("_MCPClientInitializationError: the client initialization failed")
    assert " <- ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception)" in text
    assert text.endswith(" <- _ProfileNotFound: The config profile (lorekeeper) could not be found")
    assert text.count(" <- ") == 2, "each exception once"
    # A plain exception keeps its own text, byte for byte.
    assert (
        agent_main.describe_failure(RuntimeError("Bedrock said no"))
        == "RuntimeError: Bedrock said no"
    )
    # A self-referencing context does not loop; a long chain is bounded to eight entries.
    loop = RuntimeError("a")
    loop.__context__ = loop
    assert agent_main.describe_failure(loop) == "RuntimeError: a"
    head = link = RuntimeError("0")
    for n in range(1, 20):
        nxt = RuntimeError(str(n))
        link.__cause__ = nxt
        link = nxt
    assert agent_main.describe_failure(head).count(" <- ") == 7
    # run_agent writes the chain into output.json.
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    agent_dir = tmp_path / "agents" / spec.ident
    write_agent_input(
        agent_dir,
        spec=spec,
        task="Do the thing.",
        settings=settings,
        ledger=new_run(settings, "run-9"),
    )

    def failing_factory(s: Any, env: Any) -> Any:
        raise _wrapped_failure()

    output = agent_main.run_agent(agent_dir, env={}, client_factory=failing_factory)
    assert not output.ok
    assert "_ProfileNotFound: The config profile (lorekeeper) could not be found" in output.failure
    written = read_agent_output(agent_dir)
    assert written is not None and written.failure == output.failure


def test_the_dispatcher_persists_the_stderr_tail_and_names_it(tmp_path: Path) -> None:
    outputs = iter(
        [
            None,
            AgentOutput(
                ok=False, model="RequirementSet", failure="the agent returned no RequirementSet"
            ),
        ]
    )
    runner = FakeRunner(lambda r, a: FakeProcess(r, a, output=next(outputs), rc=3))
    d, ledger = _dispatcher(
        tmp_path, runner, lorekeeper_env=lambda: {"LOREKEEPER_S3_KB_BUCKET": "kb"}
    )
    agent = d.role_agent("business")
    with pytest.raises(ContainerFailed) as silent:
        asyncio.run(agent.invoke_async("x"))
    assert agent.last_outcome is not None
    stderr = agent.last_outcome.stderr_path
    assert stderr.name == agent_protocol.STDERR_FILE == "stderr.txt"
    assert stderr.parent == agent.last_outcome.agent_dir
    assert stderr.read_text() == "stderr: last line", "the tail, beside output.json"
    message = str(silent.value)
    assert "exited 3 without an output: stderr: last line" in message
    assert message.endswith(f" - stderr tail: {stderr}")
    rows = _rows(ledger)
    assert rows[1]["status"] == PHASE_EXITED and rows[1]["stderr_tail"] == "stderr: last line"
    assert "stderr_tail" not in rows[0], "a launch has no stderr yet"
    events = _container_events(ledger)
    assert events[1]["stderr_tail"] == "stderr: last line" and "stderr_tail" not in events[0]
    # A failure the agent wrote itself is still followed by the tail's path.
    with pytest.raises(
        ContainerFailed, match=r"returned no RequirementSet - stderr tail: .*stderr\.txt$"
    ):
        asyncio.run(d.role_agent("business").invoke_async("x"))
    run_dir = Path(ledger["run_dir"])
    assert len(list((run_dir / AGENTS_DIR).rglob(agent_protocol.STDERR_FILE))) == 2


def test_exit_criteria_store_keys_only_into_role_containers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (1) the store keys and the frozen identity only
    test_default_lorekeeper_environment_selects_the_store_keys_and_the_frozen_identity_only(
        monkeypatch
    )
    # (2) the allow-list refuses the host's keys
    test_agent_env_refuses_the_hosts_lorekeeper_keys()
    # (3) the harness shares the definition
    test_the_harness_store_keys_are_the_products()
    # (4) the in-image server never sees a profile
    test_server_environment_for_never_emits_a_profile()
    # (5) the leaf of a failure is on the wire
    test_describe_failure_names_the_leaf_of_a_wrapped_exception_group(tmp_path / "leaf")
    # (6) the stderr tail is persisted, recorded and named
    test_the_dispatcher_persists_the_stderr_tail_and_names_it(tmp_path / "stderr")
    # (7) the three documents carry the dated bracket
    for doc in DOCS:
        body = (ROOT / doc).read_text()
        assert "LOREKEEPER_AWS_PROFILE" in body and "stderr.txt" in body, doc
