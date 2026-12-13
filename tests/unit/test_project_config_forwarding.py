"""The operator's overlay
travels - into a role container on the docker backend, and through `overrides.project` into the
orchestrator's flow and every role session on AgentCore. Host-only keys never leave the box, an
overlay with nothing to send writes no file and names nothing, and explicit overrides still win.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import project_config
from autonomous_agent.agent_protocol import INPUT_DIR, OPERATOR_FILE
from autonomous_agent.containers import CONTAINER_AGENT_DIR, launch_env_of
from autonomous_agent.dispatcher import AGENTS_DIR
from extensions.agentcore import agent_server, client, efs
from extensions.agentcore import overrides as overrides_module
from extensions.agentcore import schema as schema_module
from tests.harness.launch_support import SAMPLE_TASK, register_sample_task
from tests.unit import test_agentcore_agent_server as agent_server_tests
from tests.unit import test_agentcore_dispatcher as agentcore_dispatcher_tests
from tests.unit import test_agentcore_orchestrator as orchestrator_tests
from tests.unit import test_dispatcher as docker_dispatcher_tests

CONFIG_ENV = project_config.CONFIG_PATH_ENV

#: An operator file with a key of every kind: host-only, global, both scopes, a model ceiling, an
#: agent's tool list, a guardrail table, the deploy input and a key nothing reads.
OPERATOR_TOML = """
lorekeeper_python = "/opt/lk/bin/python"
aws_profile = "someone"
aws_region = "eu-west-1"
runs_dir = "/home/someone/runs"
developer_retries = 4
research_retries = 3
nobody_reads_this = "x"

[models.architect_design]
max_tokens = 128000

[guardrails]
tree_mutating_git = ["stash", "checkout"]

[harness]
corpus_dir = "/home/someone/corpora"
trials = 2

[local]
developer_retries = 5
sandbox_image = "an-image:1"

[agentcore]
developer_retries = 6
runs_dir = "/mnt/elsewhere"

[agentcore.deploy]
account = "123456789012"

[agentcore.harness]
trials = 3
"""


@pytest.fixture(autouse=True)
def _process_environment_restored() -> Iterator[None]:
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)


def _operator_file(tmp_path: Path, text: str = OPERATOR_TOML) -> Path:
    path = tmp_path / "operator" / "autonomous_agent.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _operator(tmp_path: Path, text: str = OPERATOR_TOML) -> dict[str, Any]:
    return project_config.load_operator({CONFIG_ENV: str(_operator_file(tmp_path, text))})


# -- the document that travels --------------------------------------------------------------------


def test_forwardable_resolves_the_operators_keys_for_the_environment(tmp_path: Path) -> None:
    operator = _operator(tmp_path)
    hosted = project_config.forwardable(operator, "agentcore")
    assert hosted == {
        "aws_region": "eu-west-1",
        "developer_retries": 6,  # the operator's scope key over the operator's global key
        "research_retries": 3,
        "models": {"architect_design": {"max_tokens": 128000}},
        "guardrails": {"tree_mutating_git": ["stash", "checkout"]},
        "harness": {"trials": 3},
        # The scope table rides too, so the operator's scope key still beats the project file's.
        "agentcore": {"developer_retries": 6, "harness": {"trials": 3}},
    }
    local = project_config.forwardable(operator, "local")
    assert local["developer_retries"] == 5 and local["harness"] == {"trials": 2}
    assert local["local"] == {"developer_retries": 5}
    # What a receiver resolves is what the operator's box resolves, host-only keys apart.
    for environment in project_config.ENVIRONMENTS:
        sent = project_config.forwardable(operator, environment)
        there = project_config.resolve(
            project_config.deep_merge(project_config.load_defaults(), sent), environment
        )
        here = project_config.resolve(
            project_config.deep_merge(project_config.load_defaults(), operator), environment
        )
        assert there["developer_retries"] == here["developer_retries"]
        assert there["harness"]["trials"] == here["harness"]["trials"]
        assert there["models"]["architect_design"]["max_tokens"] == 128000
    # Sending what was received again changes nothing: the orchestrator forwards its copy as is.
    assert project_config.forwardable(hosted, "agentcore") == hosted
    assert project_config.forwarded_keys(hosted) == [
        "aws_region",
        "developer_retries",
        "guardrails.tree_mutating_git",
        "harness.trials",
        "models.architect_design.max_tokens",
        "research_retries",
    ]
    with pytest.raises(ValueError, match="unknown environment"):
        project_config.forwardable(operator, "elsewhere")


def test_host_only_and_other_scope_keys_never_travel(tmp_path: Path) -> None:
    operator = _operator(tmp_path)
    for environment, other in (("agentcore", "local"), ("local", "agentcore")):
        sent = project_config.forwardable(operator, environment)
        assert other not in sent, "the other environment's table stays on the box"
        leaves = {".".join(path) for path in project_config.leaf_paths(sent)}
        for key in project_config.HOST_ONLY_KEYS:
            assert key not in leaves, key
            assert f"{environment}.{key}" not in leaves, key
        assert "nobody_reads_this" not in sent, "a key nothing reads is not sent"
        assert "deploy" not in sent and "deploy" not in sent.get(environment, {})
        assert project_config.host_only_paths(sent) == []
    assert project_config.host_only_paths(
        {"runs_dir": "/x", "agentcore": {"harness": {"corpus_dir": "/y"}, "deploy": {"a": 1}}}
    ) == ["agentcore.deploy", "agentcore.harness.corpus_dir", "runs_dir"]
    # An operator file with nothing but host-only and unread keys sends nothing at all.
    quiet = _operator(
        tmp_path / "quiet",
        'lorekeeper_python = "/opt/lk/bin/python"\naws_profile = "p"\ns3_kb_bucket = "b"\n',
    )
    assert project_config.forwardable(quiet, "agentcore") == {}
    assert project_config.forwardable({}, "local") == {}


def test_the_present_shape_of_an_operator_file_sends_the_region_and_the_model_ceiling(
    tmp_path: Path,
) -> None:
    """An operator file with an interpreter, a profile, a region, five keys nothing
    reads and one model ceiling. The region and the ceiling travel; nothing else does."""
    text = (
        'lorekeeper_python = "/opt/lk/bin/python"\n'
        'aws_region = "us-east-1"\naws_profile = "p"\n'
        's3_kb_bucket = "kb"\ns3_vector_bucket = "v"\nvector_index_name = "c"\n'
        'enable_llm_enrichment = false\nclone_cache_dir = "./cache/repos"\n'
        "[models.architect_design]\nmax_tokens = 128000\n"
    )
    expected = {
        "aws_region": "us-east-1",
        "models": {"architect_design": {"max_tokens": 128000}},
    }
    operator = _operator(tmp_path, text)
    assert project_config.forwardable(operator, "local") == expected
    assert project_config.forwardable(operator, "agentcore") == expected


def test_json_operator_file_loads_like_toml(tmp_path: Path) -> None:
    operator = _operator(tmp_path)
    as_json = tmp_path / "operator.json"
    as_json.write_text(json.dumps(operator), encoding="utf-8")
    env = {CONFIG_ENV: str(as_json)}
    assert project_config.load_operator(env) == operator
    assert project_config.merged(env) == project_config.merged(
        {CONFIG_ENV: str(tmp_path / "operator" / "autonomous_agent.toml")}
    )
    as_json.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="must hold a JSON object"):
        project_config.load_operator(env)
    as_json.write_text("{nope", encoding="utf-8")
    with pytest.raises(ValueError, match="is not valid JSON"):
        project_config.load_operator(env)


# -- docker: the dispatcher hands it to the container ---------------------------------------------


def _docker_launch(tmp_path: Path) -> tuple[dict[str, str], Path]:
    runner = docker_dispatcher_tests.FakeRunner()
    d, ledger = docker_dispatcher_tests._dispatcher(tmp_path, runner)
    asyncio.run(d.role_agent("business").invoke_async("Write the requirements."))
    argv = runner.started[0]
    pairs = launch_env_of(argv)
    return pairs, Path(ledger["run_dir"]) / AGENTS_DIR / "role-business-1"


def test_docker_dispatcher_writes_the_overlay_and_names_it_in_the_container_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CONFIG_ENV, str(_operator_file(tmp_path)))
    env, agent_dir = _docker_launch(tmp_path / "with")
    written = agent_dir / INPUT_DIR / OPERATOR_FILE
    assert env[CONFIG_ENV] == f"{CONTAINER_AGENT_DIR}/{INPUT_DIR}/{OPERATOR_FILE}"
    document = json.loads(written.read_text(encoding="utf-8"))
    assert document == project_config.forwardable(_operator(tmp_path), "local")
    assert document["developer_retries"] == 5 and "lorekeeper_python" not in document
    # What the container's loader reads through that name is the operator's local view.
    inside = project_config.resolve(project_config.merged({CONFIG_ENV: str(written)}), "local")
    assert inside["guardrails"]["tree_mutating_git"] == ["stash", "checkout"]
    assert inside["developer_retries"] == 5

    # Nothing to send: no file, no variable.
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "no-such-file.toml"))
    env, agent_dir = _docker_launch(tmp_path / "without")
    assert CONFIG_ENV not in env
    assert not (agent_dir / INPUT_DIR / OPERATOR_FILE).exists()


# -- AgentCore: client -> overrides.project -> orchestrator -> sessions ---------------------------


class _Invoker:
    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []

    def __call__(self, payload: Mapping[str, Any], *, session_id: str) -> Mapping[str, Any]:
        self.payloads.append(json.loads(json.dumps(payload)))
        return {"status": "accepted", "invocation_id": session_id}


def test_client_sends_overrides_project_and_no_operator_file_flag_omits_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    register_sample_task(monkeypatch)
    env = {CONFIG_ENV: str(_operator_file(tmp_path))}
    expected = project_config.forwardable(_operator(tmp_path), "agentcore")
    invoker = _Invoker()
    out: list[str] = []
    assert (
        client.main(["run", "--requirements", "x"], invoker=invoker, out=out.append, env=env) == 0
    )
    sent = invoker.payloads[0]["overrides"]
    assert sent[overrides_module.SECTION_PROJECT] == expected
    assert "operator file: 6 keys forwarded (aws_region, developer_retries, " in (
        capsys.readouterr().err
    )
    overrides_module.parse_overrides({"project": sent["project"]})  # what the server accepts

    # The flag omits it, on either flow; an operator file with nothing to send adds no section.
    for argv in (
        ["run", "--requirements", "x", "--no-operator-file"],
        ["abx", "--tasks", SAMPLE_TASK.id, "--corpus", SAMPLE_TASK.corpus, "--no-operator-file"],
    ):
        invoker = _Invoker()
        assert client.main(argv, invoker=invoker, out=out.append, env=env) == 0
        assert overrides_module.SECTION_PROJECT not in invoker.payloads[0]["overrides"]
    assert "operator file:" not in capsys.readouterr().err
    invoker = _Invoker()
    nothing = {CONFIG_ENV: str(tmp_path / "no-such-file.toml")}
    argv = ["run", "--requirements", "x"]
    assert client.main(argv, invoker=invoker, out=out.append, env=nothing) == 0
    assert invoker.payloads[0]["overrides"] == {}

    # An injected environment that names no file sends none, whatever the working directory holds.
    invoker = _Invoker()
    assert client.main(["run", "--requirements", "x"], invoker=invoker, out=out.append, env={}) == 0
    assert invoker.payloads[0]["overrides"] == {}

    # A `project` section in the overrides file is the explicit word: the operator file adds nothing.
    explicit = tmp_path / "overrides.json"
    explicit.write_text(json.dumps({"project": {"developer_retries": 9}}), encoding="utf-8")
    invoker = _Invoker()
    argv = ["run", "--requirements", "x", "--overrides", str(explicit)]
    assert client.main(argv, invoker=invoker, out=out.append, env=env) == 0
    assert invoker.payloads[0]["overrides"]["project"] == {"developer_retries": 9}

    # build_payload alone never reads the operator's file: the caller hands it the document.
    args = client.build_parser().parse_args(["run", "--requirements", "x"])
    assert client.build_payload(args, env)["overrides"] == {}
    assert client.build_payload(args, env, operator=expected)["overrides"] == {"project": expected}


def test_overrides_refuse_a_host_only_key_in_project() -> None:
    parse = overrides_module.parse_overrides
    assert parse({"project": {"developer_retries": 4}}).project == {"developer_retries": 4}
    assert parse({}).project == {} and parse(None).project == {}
    assert "project" not in parse({}).to_json(), "an empty section keeps the document's old shape"
    assert parse({"project": {"a": {"b": 1}}}).to_json()["project"] == {"a": {"b": 1}}
    with pytest.raises(ValueError, match=r"project\.lorekeeper_python"):
        parse({"project": {"lorekeeper_python": "/x"}})
    with pytest.raises(ValueError, match=r"project\.agentcore\.runs_dir"):
        parse({"project": {"agentcore": {"runs_dir": "/x"}}})
    with pytest.raises(ValueError, match=r"project\.harness\.corpus_dir"):
        parse({"project": {"harness": {"corpus_dir": "/x"}}})
    with pytest.raises(ValueError, match=r"project\.agentcore\.deploy"):
        parse({"project": {"agentcore": {"deploy": {"account": "1"}}}})
    with pytest.raises(ValueError, match=r"project\.local"):
        parse({"project": {"local": {"developer_retries": 1}}})
    with pytest.raises(ValueError, match="project must be a JSON object"):
        parse({"project": ["x"]})
    assert overrides_module.SECTION_PROJECT in overrides_module.SECTIONS
    assert client.PROJECT_SECTION == overrides_module.SECTION_PROJECT
    assert client.PROJECT_ENVIRONMENT == overrides_module.PROJECT_ENVIRONMENT
    assert client.OPERATOR_FILE_ENV == project_config.CONFIG_PATH_ENV


class _RecordingPipeline(orchestrator_tests.FakePipeline):
    """What the flow's process environment named while the pipeline ran."""

    def __init__(self) -> None:
        super().__init__(release_at_once=True)
        self.config_seen: list[str | None] = []

    async def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.config_seen.append(os.environ.get(CONFIG_ENV))
        return await super().__call__(*args, **kwargs)


def test_orchestrator_writes_the_overlay_and_sessions_receive_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = project_config.forwardable(_operator(tmp_path), "agentcore")
    invocation = orchestrator_tests.INVOCATION_A

    # 1. The orchestrator: the file under the invocation, AA_CONFIG on it for the flow only.
    pipeline = _RecordingPipeline()
    app, state, _ = orchestrator_tests._server(tmp_path, pipeline=pipeline)
    before = os.environ.get(CONFIG_ENV)
    answer = app.invoke(
        {"action": "run", "requirements": "x", "overrides": {"project": project}},
        orchestrator_tests._ctx(invocation),
    )
    assert answer["status"] == "accepted"
    orchestrator_tests._join(state, invocation)
    overlay = efs.invocation_dir(invocation, state.root) / OPERATOR_FILE
    assert json.loads(overlay.read_text(encoding="utf-8")) == project
    assert pipeline.config_seen == [str(overlay)]
    assert os.environ.get(CONFIG_ENV) == before, "put back when the flow ends"
    settings = pipeline.calls[0]["settings"]
    assert settings.developer_retries == 6, "the operator's agentcore scope key reached Settings"
    assert settings.models["architect_design"].max_tokens == 128000
    doc = orchestrator_tests._read_state(state.root, invocation)
    assert CONFIG_ENV in doc["env_applied"]

    # 2. The AgentCore dispatcher: what the flow's process reads is copied into each session's input.
    monkeypatch.setenv(CONFIG_ENV, str(overlay))
    session_client = agentcore_dispatcher_tests.FakeSessionClient()
    d, ledger = agentcore_dispatcher_tests._dispatcher(tmp_path / "sessions", session_client)
    asyncio.run(d.role_agent("business").invoke_async("Write the requirements."))
    agent_dir = Path(ledger["run_dir"]) / AGENTS_DIR / "role-business-1"
    assert (
        json.loads((agent_dir / INPUT_DIR / OPERATOR_FILE).read_text(encoding="utf-8")) == project
    )
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "no-such-file.toml"))
    d, ledger = agentcore_dispatcher_tests._dispatcher(tmp_path / "plain", session_client)
    asyncio.run(d.role_agent("business").invoke_async("Write the requirements."))
    plain = Path(ledger["run_dir"]) / AGENTS_DIR / "role-business-1"
    assert not (plain / INPUT_DIR / OPERATOR_FILE).exists()

    # 3. The session: the role runs with AA_CONFIG on its input's copy, and the tables follow.
    from autonomous_agent.guardrails import hooks

    shipped_git = hooks.TREE_MUTATING_GIT
    root, agent_dir, workspace, shared = agent_server_tests._layout(tmp_path / "session")
    (agent_dir / INPUT_DIR / OPERATOR_FILE).write_text(json.dumps(project), encoding="utf-8")
    fake = agent_server_tests.BlockingRunAgent()
    fake.release.set()
    seen: list[Any] = []
    original = fake.__call__

    def run_agent(agent_dir: Path, **kwargs: Any) -> Any:
        seen.append((os.environ.get(CONFIG_ENV), set(hooks.TREE_MUTATING_GIT)))
        return original(agent_dir, **kwargs)

    session_state = agent_server.ServerState(app=agent_server_tests.FakeApp())
    try:
        answer = agent_server.handle_invocation(
            agent_server_tests._run_payload(agent_dir, workspace, shared),
            None,
            state=session_state,
            run_agent=run_agent,
            root=root,
            container_workspace=agent_server_tests._image_shaped_link(tmp_path / "image")[0],
            config_root=tmp_path / "aa-config",
            clock=agent_server_tests._clock(),
        )
        assert answer["accepted"] is True
        agent_server_tests._join(session_state)
        there = str(agent_dir / INPUT_DIR / OPERATOR_FILE)
        assert fake.calls[0]["env"][CONFIG_ENV] == there
        assert seen == [(there, {"stash", "checkout"})]
    finally:
        os.environ.pop(CONFIG_ENV, None)
        hooks.configure()
    assert shipped_git == hooks.TREE_MUTATING_GIT

    # A session without the file runs with no variable.
    root, agent_dir, workspace, shared = agent_server_tests._layout(tmp_path / "session-plain")
    fake = agent_server_tests.BlockingRunAgent()
    fake.release.set()
    session_state = agent_server.ServerState(app=agent_server_tests.FakeApp())
    agent_server.handle_invocation(
        agent_server_tests._run_payload(agent_dir, workspace, shared),
        None,
        state=session_state,
        run_agent=fake,
        root=root,
        container_workspace=agent_server_tests._image_shaped_link(tmp_path / "image2")[0],
        config_root=tmp_path / "aa-config",
        clock=agent_server_tests._clock(),
    )
    agent_server_tests._join(session_state)
    assert CONFIG_ENV not in fake.calls[0]["env"]


def test_explicit_overrides_still_win(tmp_path: Path) -> None:
    project = project_config.forwardable(_operator(tmp_path), "agentcore")
    pipeline = orchestrator_tests.FakePipeline(release_at_once=True)
    env = orchestrator_tests._env(tmp_path, AA_RESEARCH_RETRIES="7")
    app, state, _ = orchestrator_tests._server(tmp_path, pipeline=pipeline, env=env)
    overrides = {
        "project": project,
        "settings": {"developer_retries": 1},
        "models": {"architect_design": {"max_tokens": 64000}},
    }
    app.invoke(
        {"action": "run", "requirements": "x", "overrides": overrides},
        orchestrator_tests._ctx(orchestrator_tests.INVOCATION_A),
    )
    orchestrator_tests._join(state, orchestrator_tests.INVOCATION_A)
    settings = pipeline.calls[0]["settings"]
    assert settings.developer_retries == 1, "overrides.settings beats the operator's 6"
    assert settings.models["architect_design"].max_tokens == 64000, "overrides.models beats 128000"
    assert settings.research_retries == 7, "an environment variable beats the operator's 3"
    assert settings.aws_region == "eu-west-1", "what nothing else names is the operator's"
    doc = orchestrator_tests._read_state(state.root, orchestrator_tests.INVOCATION_A)
    assert doc["settings_sources"]["developer_retries"] == "overrides"


def test_abx_parser_defaults_follow_the_forwarded_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The harness namespace is built under the forwarded overlay; a `harness` override still wins."""
    register_sample_task(monkeypatch)
    project = project_config.forwardable(_operator(tmp_path), "agentcore")
    seen: list[Any] = []
    done = threading.Event()

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        seen.append((args.trials, os.environ.get(CONFIG_ENV)))
        done.set()
        return orchestrator_tests._passing_report(args, task, report_path)

    for index, (harness, trials) in enumerate((({}, 3), ({"trials": 1}, 1))):
        invocation = (orchestrator_tests.INVOCATION_A, orchestrator_tests.INVOCATION_B)[index]
        app, state, _ = orchestrator_tests._server(tmp_path / str(index), run_task=run_task)
        answer = app.invoke(
            {
                "action": "abx",
                "arm": "B",
                "tasks": [SAMPLE_TASK.id],
                "corpus": SAMPLE_TASK.corpus,
                "overrides": {"project": project, "harness": harness},
            },
            orchestrator_tests._ctx(invocation),
        )
        assert answer.get("status") == "accepted", answer
        orchestrator_tests._join(state, invocation)
        overlay = efs.invocation_dir(invocation, state.root) / OPERATOR_FILE
        assert seen[-1] == (trials, str(overlay))


def test_committed_schema_equals_generated_with_no_operator_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    committed = schema_module.SCHEMA_PATH.read_text(encoding="utf-8")
    # An operator file that moves a parser default must not move the schema.
    monkeypatch.setenv(CONFIG_ENV, str(_operator_file(tmp_path)))
    assert schema_module.render(schema_module.generate()) == committed
    assert os.environ[CONFIG_ENV] == str(tmp_path / "operator" / "autonomous_agent.toml")
    schema = json.loads(committed)
    assert list(schema["properties"]) == list(overrides_module.SECTIONS)
    assert schema["properties"]["project"]["type"] == "object"
    assert schema["properties"]["harness"]["properties"]["trials"]["default"] == 1
