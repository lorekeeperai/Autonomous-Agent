"""The agent arms are launched in the per-trial container.

An arm launched on the host with a blanket `Bash` grant and the harness's whole environment can `cd`
out of its worktree and read this checkout, and `arm_isolation` finds it only after the trial has
been paid for. In the container those paths are absent: `run_agent_arm` composes the builders
- `make_clone` (through the dispatcher), the config dir, `seed_trial_cache`, `trial_credentials`,
`write_container_mcp_configs`, `container_argv`, `container_run_argv` - and runs the result through a
runner seam, so every argument and every environment variable is read here without a daemon.

Four things are pinned: the argv mounts exactly the four kinds and no other host path; the
environment is the allow-list and nothing of the harness shell; a timeout `docker kill`s the
container and keeps the partial stream; the mono-layout dispatcher makes an independent clone for
every arm. Beside them: a missing runtime is a refusal and never a host launch, and arm B's
in-image Lorekeeper server receives the store keys only.

The store credentials: the grounded arm's `-e` list carries the **store identity**
(`LOREKEEPER_AWS_*`, frozen from the injected store session) beside the trial's Bedrock identity
(`AWS_*`) and arm A carries neither; the written `mcp-b-1.json` holds the `${LOREKEEPER_AWS_*}`
expansions and no literal secret; and a grounded trial whose transcript reports the Lorekeeper
server anything but `connected` is an `error`, never a scored `ok`.

The credential horizon: a stream carrying the CLI's own expired-token events is an `error` whose
reason names the expired session, never `''`, although the container exits non-zero with an empty
stderr.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from autonomous_agent import processes
from autonomous_agent.containers import launch_env_of
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import (
    ARM_B_SYSTEM_PROMPT,
    ARM_PROVIDER_ENV,
    ARM_SETTINGS,
    ContainerRuntimeUnavailable,
    LorekeeperStoreUnconfigured,
    container_name,
    container_runtime_refusal,
    lorekeeper_store_env,
    run_agent_arm,
)
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.arm_cache import CONTAINER_GO_MOD, CONTAINER_M2, CONTAINER_NPM
from autonomous_agent.harness.arm_container import (
    CONTAINER_CONFIG_DIR,
    CONTAINER_ETC,
    CONTAINER_TMP,
    CONTAINER_WORKSPACE,
    DEFAULT_CONTEXT_BOUND,
    ArmMounts,
    container_env,
    foreign_host_paths,
    kill_argv,
)
from autonomous_agent.harness.arm_credentials import STORE_CREDENTIAL_KEYS
from autonomous_agent.harness.arm_mcp import SERVER_CREDENTIAL_EXPANSIONS, container_argv
from autonomous_agent.harness.corpus_overlay import JAVA21_OVERLAY
from autonomous_agent.harness.task import Task
from tests.harness.contained_arms_support import CREDS, IMAGE, RUNTIME, _Daemon, _run, _Runner
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_NODE_CORPUS

#: What a harness shell carries and the container must not: the session, the product's own switches,
#: the operator's Lorekeeper profile and interpreter, the git prompt.
SHELL_ONLY = {
    "PWD": "/home/ec2-user/Workspace/edof/Lorekeeper-All/Autonomous-Agent",
    "OLDPWD": "/home/ec2-user",
    "AA_IMPLEMENT_CODE": "true",
    "AA_SANDBOX_IMAGE": "maven:3.9.9-amazoncorretto-21",
    "CLAUDE_CODE_SESSION_ID": "sess-1234",
    "LOREKEEPER_PYTHON": "/home/ec2-user/Workspace/edof/Lorekeeper-All/Lorekeeper/.venv/bin/python",
    "LOREKEEPER_AWS_PROFILE": "lorekeeper-dev",
    "GIT_PS1_SHOWDIRTYSTATE": "1",
}
STORE = {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket", "LOREKEEPER_AWS_REGION": "us-east-1"}
TASK = Task(id="t", title="t", prompt="do the thing", hypothesis="h")


class _Frozen(NamedTuple):
    """The shape of botocore's `ReadOnlyCredentials`, as `store_credentials` reads it."""

    access_key: str
    secret_key: str
    token: str | None


def _spelled(*parts: str) -> str:
    """A fixture value put together from its parts: one fixed string per test run."""
    return "".join(parts)


#: The store's identity: a different role in a different account from the Bedrock
#: session `CREDS` stands for, so every value is spelled apart from every trial value.
STORE_TOKEN = _spelled("store-", "token-", "8d9e0f")
STORE_IDENTITY = _Frozen("ASIASTOREKEY", "store-secret-5a6b7c", STORE_TOKEN)
#: The same identity ready-made, as `run_agent_arm(store_credentials=...)` accepts it.
STORE_CREDS: dict[str, str] = {
    "LOREKEEPER_AWS_ACCESS_KEY_ID": STORE_IDENTITY.access_key,
    "LOREKEEPER_AWS_SECRET_ACCESS_KEY": STORE_IDENTITY.secret_key,
    "LOREKEEPER_AWS_SESSION_TOKEN": STORE_TOKEN,
}


class _StoreCredentials:
    def __init__(self, frozen: _Frozen) -> None:
        self._frozen = frozen

    def get_frozen_credentials(self) -> _Frozen:
        return self._frozen


class _StoreSession:
    """The store's boto3 session as `store_credentials` reads it: frozen credentials, no client."""

    def __init__(self, frozen: _Frozen | None) -> None:
        self._credentials = _StoreCredentials(frozen) if frozen is not None else None
        self.asked = 0

    def get_credentials(self) -> _StoreCredentials | None:
        self.asked += 1
        return self._credentials

    def client(self, service_name: str, *, region_name: str | None = None) -> Any:
        raise AssertionError(f"the store session builds no {service_name} client")


class _StoreFactory:
    """`boto3.session.Session` as `store_credentials` constructs it: records every profile name."""

    def __init__(self, session: _StoreSession) -> None:
        self.session = session
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> _StoreSession:
        self.calls.append(dict(kwargs))
        return self.session


#: The three seams a caller may inject the store identity through.
STORE_SEAMS = ("store_credentials", "store_session", "store_session_factory")


def _launch(
    run_dir: Path,
    arm: str,
    runner: _Runner,
    *,
    env: dict[str, str] | None = None,
    other: bool = False,
    credentials: dict[str, str] | None = None,
    timeout_s: int = 5,
    runtime: str | None = RUNTIME,
    **kw: Any,
) -> tuple[Metrics, str, str]:
    worktree = run_dir / f"wt-{arm}-1"
    worktree.mkdir(exist_ok=True)
    other_config = None
    if other:
        other_config = run_dir / "mcp-other.json"
        other_config.write_text(
            json.dumps({"mcpServers": {"demo": {"command": "demo-server"}}}), encoding="utf-8"
        )
    # A grounded arm resolves the store identity, so a hermetic launch injects one - ready-made
    # here unless the test hands a session or a factory of its own.
    if arm == "b" and not any(seam in kw for seam in STORE_SEAMS):
        kw["store_credentials"] = STORE_CREDS
    return run_agent_arm(
        TASK,
        worktree,
        run_dir / f"stream-{arm}-1.jsonl",
        run_dir / "mcp.json" if arm == "b" else None,
        "us.anthropic.claude-fable-5-1",
        timeout_s,
        other_mcp_config=other_config,
        runtime=runtime,
        image=IMAGE,
        runner=runner,
        credentials=CREDS if credentials is None else credentials,
        env={**SHELL_ONLY, **STORE, "AWS_REGION": "eu-west-1"} if env is None else env,
        **kw,
    )


def _expected_mounts(run_dir: Path, arm: str, *, other: bool) -> ArmMounts:
    configs = [run_dir / f"mcp-{arm}-1.json"] if arm == "b" else []
    if other:
        configs.append(run_dir / f"mcp-other-{arm}-1.json")
    cache = run_dir / f"cache-{arm}-1"
    return ArmMounts(
        worktree=run_dir / f"wt-{arm}-1",
        config_dir=run_dir / f"claude-config-{arm}-1",
        caches=(
            (cache / "m2", CONTAINER_M2),
            (cache / "npm", CONTAINER_NPM),
            (cache / "go", CONTAINER_GO_MOD),
        ),
        mcp_configs=tuple(configs),
    )


def _env_of(argv: list[str]) -> dict[str, str]:
    return launch_env_of(argv)


def test_an_agent_arm_is_launched_in_a_container_with_exactly_the_declared_mounts(
    tmp_path: Path,
) -> None:
    """`docker run --rm`, read-only, unprivileged, the four mount kinds and no other host path;
    the `claude` argv inside names container paths only and is the host argv rewritten, nothing more.
    """
    run_dir = _run(tmp_path)
    runner = _Runner("")
    _launch(run_dir, "b", runner, other=True)

    ((argv, kwargs),) = runner.calls
    mounts = _expected_mounts(run_dir, "b", other=True)
    assert argv[:3] == [RUNTIME, "run", "--rm"]
    joined = " ".join(argv)
    for flag in (
        "--read-only",
        "--user 1000:1000",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--pids-limit",
        f"--label aa.run_id={run_dir.name}",
        f"--name {container_name(run_dir.name, 'b-1')}",
        f"-w {CONTAINER_WORKSPACE}",
    ):
        assert flag in joined, flag
    binds = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-v"]
    assert binds == [
        f"{mounts.worktree}:{CONTAINER_WORKSPACE}",
        f"{mounts.config_dir}:{CONTAINER_CONFIG_DIR}",
        f"{run_dir / 'cache-b-1' / 'm2'}:{CONTAINER_M2}",
        f"{run_dir / 'cache-b-1' / 'npm'}:{CONTAINER_NPM}",
        f"{run_dir / 'cache-b-1' / 'go'}:{CONTAINER_GO_MOD}",
        f"{run_dir / 'mcp-b-1.json'}:{CONTAINER_ETC}/mcp-b-1.json:ro",
        f"{run_dir / 'mcp-other-b-1.json'}:{CONTAINER_ETC}/mcp-other-b-1.json:ro",
    ], "the worktree, the config dir, the three caches and the two MCP files - nothing else"
    for host, _target, _ro in mounts.pairs():
        assert host.exists(), f"{host} must exist before the container starts"
    assert foreign_host_paths(argv, mounts) == [], "no host path outside the declared mounts"
    assert str(run_dir) not in " ".join(t for t in argv if not t.startswith(str(run_dir)))

    # The command is `claude` plus the host argv rewritten through the mounts - byte for byte.
    inside = argv[argv.index(IMAGE) + 1 :]
    assert inside[0] == "claude"
    host_args = abx_harness.agent_arm_argv(
        prompt=TASK.prompt,
        worktree=mounts.worktree,
        mcp_config=run_dir / "mcp-b-1.json",
        model="us.anthropic.claude-fable-5-1",
        other_mcp_config=run_dir / "mcp-other-b-1.json",
        # Arm B's value is the composed prompt plus the test-repair rule.
        system_prompt=ARM_B_SYSTEM_PROMPT,
        # Every agent arm is launched with the default context bound.
        context_bound=DEFAULT_CONTEXT_BOUND,
    )
    # The container's `/tmp` is readable beside `/workspace`.
    assert inside[1:] == container_argv(host_args, mounts, readable=(CONTAINER_TMP,))
    assert inside[inside.index("--add-dir") + 1] == CONTAINER_WORKSPACE
    at = inside.index("--mcp-config")
    assert inside[at + 1 : at + 3] == [
        f"{CONTAINER_ETC}/mcp-b-1.json",
        f"{CONTAINER_ETC}/mcp-other-b-1.json",
    ]
    # The settings document is the sandboxed one, the same constant `agent_arm_argv` carries.
    settings = json.loads(inside[inside.index("--settings") + 1])
    assert inside[inside.index("--settings") + 1] == ARM_SETTINGS
    assert settings["sandbox"]["enabled"] is True and settings["sandbox"]["failIfUnavailable"]
    # The container is the read boundary; the CLI's block is off by default.
    assert "blockReadsOutsideWorkingDirectories" not in settings["permissions"]
    assert settings["sandbox"]["filesystem"]["allowRead"] == [
        CONTAINER_WORKSPACE,
        CONTAINER_M2,
        CONTAINER_NPM,
        CONTAINER_GO_MOD,
    ]
    assert settings["sandbox"]["network"]["allowedDomains"] == [
        f"bedrock-runtime.{settings['env']['AWS_REGION']}.amazonaws.com",
        f"sts.{settings['env']['AWS_REGION']}.amazonaws.com",
    ]
    # The runner is asked for the stream and bounded by the cap; no `cwd`, no `env` of its own.
    assert kwargs["timeout"] == 5 and kwargs["capture_output"] is True and kwargs["text"] is True
    assert "env" not in kwargs and "cwd" not in kwargs

    # Arm A: the same container minus the Lorekeeper elements - no Lorekeeper file, no rule.
    runner_a = _Runner("")
    _launch(run_dir, "a", runner_a, other=True)
    ((argv_a, _),) = runner_a.calls
    mounts_a = _expected_mounts(run_dir, "a", other=True)
    binds_a = [argv_a[i + 1] for i, tok in enumerate(argv_a) if tok == "-v"]
    assert binds_a == [
        f"{mounts_a.worktree}:{CONTAINER_WORKSPACE}",
        f"{mounts_a.config_dir}:{CONTAINER_CONFIG_DIR}",
        f"{run_dir / 'cache-a-1' / 'm2'}:{CONTAINER_M2}",
        f"{run_dir / 'cache-a-1' / 'npm'}:{CONTAINER_NPM}",
        f"{run_dir / 'cache-a-1' / 'go'}:{CONTAINER_GO_MOD}",
        f"{run_dir / 'mcp-other-a-1.json'}:{CONTAINER_ETC}/mcp-other-a-1.json:ro",
    ]
    assert foreign_host_paths(argv_a, mounts_a) == []
    inside_a = argv_a[argv_a.index(IMAGE) + 1 :]
    # Arm A carries the test-repair rule alone - the Lorekeeper elements are absent, which is
    # what "minus the Lorekeeper elements" pins.
    from autonomous_agent.harness.abx_harness import ARM_A_SYSTEM_PROMPT, LOREKEEPER_FIRST_RULE

    assert inside_a[inside_a.index("--append-system-prompt") + 1] == ARM_A_SYSTEM_PROMPT
    assert LOREKEEPER_FIRST_RULE not in " ".join(inside_a)
    assert inside_a[inside_a.index("--mcp-config") + 1 :][:1] == [
        f"{CONTAINER_ETC}/mcp-other-a-1.json"
    ]
    assert not (run_dir / "mcp-a-1.json").exists(), "arm A gets no Lorekeeper file at all"


def test_the_arm_receives_the_allow_listed_environment_and_nothing_of_the_harness_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `-e` list is `container_env(...)` exactly - `PWD`, `AA_*`, `CLAUDE_CODE_*`, the git
    prompt and, for arm A, every `LOREKEEPER_*` absent; for arm B the store keys, the store identity
    (`LOREKEEPER_AWS_*` frozen from the injected store session) and no other
    `LOREKEEPER_*`. Read from the process environment here, so the proof covers the default path.
    """
    run_dir = _run(tmp_path)
    for key, value in {**SHELL_ONLY, **STORE, "LOREKEEPER_LOCAL_KB_DIR": "/mnt/s3/kb"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    monkeypatch.delenv("AA_ARM_ROLE_ARN", raising=False)

    runner = _Runner("")
    _launch(run_dir, "a", runner, env=None, credentials={**CREDS, "AWS_REGION": "eu-west-1"})
    ((argv, kwargs),) = runner.calls
    env = _env_of(argv)
    assert env == container_env(
        credentials=CREDS, region="eu-west-1", model_id="us.anthropic.claude-fable-5-1"
    )
    assert env["HOME"] == "/home/agent" and env["CLAUDE_CONFIG_DIR"] == CONTAINER_CONFIG_DIR
    assert env["AWS_REGION"] == "eu-west-1" and env["CLAUDE_CODE_USE_BEDROCK"] == "1"
    for key in SHELL_ONLY:
        assert key not in env, key
    assert not any(k.startswith("LOREKEEPER_") for k in env), "arm A: no Lorekeeper at all"
    assert not any(k.startswith("AA_") for k in env)
    assert "env" not in kwargs, "the harness's own environment is never handed to the launch"
    assert env["AWS_SECRET_ACCESS_KEY"] == "secret", "the trial's credentials, not the shell's"

    runner_b = _Runner("")
    store_session = _StoreSession(STORE_IDENTITY)
    _launch(
        run_dir,
        "b",
        runner_b,
        env=None,
        credentials={**CREDS, "AWS_REGION": "eu-west-1"},
        store_session=store_session,
    )
    ((argv_b, _),) = runner_b.calls
    env_b = _env_of(argv_b)
    assert env_b == container_env(
        credentials=CREDS,
        region="eu-west-1",
        model_id="us.anthropic.claude-fable-5-1",
        lorekeeper={**STORE, **STORE_CREDS},
    )
    assert {k for k in env_b if k.startswith("LOREKEEPER_")} == set(STORE) | STORE_CREDENTIAL_KEYS
    assert store_session.asked == 1, "the store identity is the injected session's, frozen once"
    assert "LOREKEEPER_PYTHON" not in env_b and "LOREKEEPER_AWS_PROFILE" not in env_b
    assert "LOREKEEPER_LOCAL_KB_DIR" not in env_b, "a host store path never rides with an S3 store"
    # The in-image server file carries the store keys and the identity's *expansions* - the values
    # ride in the container environment above, never in a file under the run directory.
    document = json.loads((run_dir / "mcp-b-1.json").read_text(encoding="utf-8"))
    assert document["mcpServers"]["lorekeeper"]["env"] == {**STORE, **SERVER_CREDENTIAL_EXPANSIONS}
    assert document["mcpServers"]["lorekeeper"]["command"] == "python3"


def test_a_timeout_kills_the_container_and_keeps_the_partial_stream(tmp_path: Path) -> None:
    """The cap kills the **container** (`docker kill <name>`), which ends the whole process tree -
    an orphaned `find /` cannot outlive its trial - and the partial stdout is salvaged and
    persisted like any other transcript; status and reason keep their words."""
    run_dir = _run(tmp_path)
    partial = '{"type":"assistant","message":{"content":[]}}\n'
    runner = _Runner(
        processes.timed_out(cmd=["docker"], timeout=5, output=partial.encode()),
        "",
    )
    metrics, status, reason = _launch(run_dir, "a", runner)

    assert (status, reason) == ("timeout", "exceeded 5s")
    assert len(runner.calls) == 2, "the launch, then the kill"
    (launch, _), (kill, kill_kwargs) = runner.calls
    name = launch[launch.index("--name") + 1]
    assert kill == kill_argv(RUNTIME, name) == [RUNTIME, "kill", name]
    assert kill_kwargs.get("check") is False, "a container already gone must not lose the trial"
    assert (run_dir / "stream-a-1.jsonl").read_text(encoding="utf-8") == partial
    assert metrics.wall_clock_s >= 0

    # A kill that itself fails changes nothing about the trial: paid for, journalled, timed out.
    failing = _Runner(
        processes.timed_out(cmd=["docker"], timeout=5, output="x"),
        OSError("no docker"),
    )
    _, status, reason = _launch(run_dir, "a", failing)
    assert (status, reason) == ("timeout", "exceeded 5s")
    assert (run_dir / "stream-a-1.jsonl").read_text(encoding="utf-8") == "x"


def test_every_arms_worktree_is_an_independent_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mono-layout dispatcher calls `make_clone` (never `make_worktree`) for arms A, B and
    X alike, with the pin and the Java 21 overlay, and tears a removed tree down with
    `remove_clone`. Then, against a real repository: the tree is one commit deep, has a `.git`
    directory of its own, and the corpus checkout lists no worktree for it."""
    made: list[tuple[Path, Path, str, Any]] = []
    removed: list[Path] = []

    def fake_clone(root: Path, dest: Path, sha: str, *, overlay: Any = None) -> Path:
        made.append((root, dest, sha, overlay))
        dest.mkdir(parents=True, exist_ok=True)
        return dest

    def never(*a: Any, **k: Any) -> None:
        raise AssertionError("the dispatcher must not touch the corpus checkout's worktree list")

    def fake_agent(task: Task, worktree: Path, stream: Path, *a: Any, **k: Any) -> Any:
        stream.write_text("", encoding="utf-8")
        return Metrics(), "ok", ""

    def fake_arm_x(
        task: Task, run_id: str, runs_root: Path, worktree: Path, timeout_s: int, **kw: Any
    ) -> Any:
        aa_run = runs_root / run_id
        aa_run.mkdir(parents=True)
        (aa_run / "trace.jsonl").write_text("", encoding="utf-8")
        return Metrics(), {}, "ok", "", "none", {}

    monkeypatch.setattr(abx_harness, "make_clone", fake_clone)
    monkeypatch.setattr(abx_harness, "remove_clone", lambda dest: removed.append(dest))
    monkeypatch.setattr(abx_harness, "make_worktree", never)
    monkeypatch.setattr(abx_harness, "remove_worktree", never)
    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    monkeypatch.setattr(abx_harness, "run_arm_x", fake_arm_x)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "write_mcp_config", lambda path: path)
    monkeypatch.setattr(abx_harness, "capture_diff", lambda *a, **k: "")
    monkeypatch.setattr(abx_harness, "touched_services", lambda *a, **k: [])
    monkeypatch.setattr(abx_harness, "restore_ownership", lambda *a, **k: "skipped: no runtime")
    run_dir = _run(tmp_path)
    corpus = SAMPLE_CORPUS
    root = tmp_path / "corpus"
    for arm in ("a", "b", "x"):
        abx_harness.run_trial(
            TASK,
            arm,
            1,
            run_dir,
            corpus,
            root,
            abx_harness.Gate(enabled=False),
            None,
            1,
            artifacts_dir=tmp_path / "art",
            keep_worktree=arm != "x",
            # A containerised arm-X trial needs a runtime at the dispatcher or it is refused before it
            # starts; `run_arm_x` is stubbed here, so any name will do.
            runtime="docker",
        )
    assert made == [
        (root, run_dir / f"wt-{arm}-1", corpus.pinned_sha, JAVA21_OVERLAY) for arm in "abx"
    ]
    assert removed == [run_dir / "wt-x-1"], "`--remove-worktrees` tears a clone down as a clone"

    # And for real: a clone of a temporary corpus, through the dispatcher.
    monkeypatch.undo()
    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "write_mcp_config", lambda path: path)
    monkeypatch.setattr(abx_harness, "restore_ownership", lambda *a, **k: "skipped: no runtime")
    repo = tmp_path / "real-corpus"
    (repo / "ts-alpha").mkdir(parents=True)
    (repo / "ts-alpha" / "A.java").write_text("class A {}\n", encoding="utf-8")
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    for args in (["init", "-q", "-b", "master"], ["add", "-A"], ["commit", "-q", "-m", "pin"]):
        processes.run([*git, *args], cwd=repo, check=True, capture_output=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    pinned = type(corpus)(**{**corpus.__dict__, "pinned_sha": sha})
    real_run = tmp_path / "real-run"
    real_run.mkdir()
    trial = abx_harness.run_trial(
        TASK,
        "a",
        1,
        real_run,
        pinned,
        repo,
        abx_harness.Gate(enabled=False),
        None,
        1,
        artifacts_dir=tmp_path / "art2",
    )
    wt = real_run / "wt-a-1"
    assert trial.artifacts["worktree"] == "wt-a-1" and (wt / ".git").is_dir()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=wt, check=True, capture_output=True, text=True
    ).stdout.strip()
    depth = subprocess.run(
        ["git", "rev-list", "--count", "HEAD"], cwd=wt, check=True, capture_output=True, text=True
    ).stdout.strip()
    listed = subprocess.run(
        ["git", "worktree", "list"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    assert head == sha and depth == "1"
    assert str(wt) not in listed and len(listed.strip().splitlines()) == 1


def test_a_missing_runtime_is_a_refusal_and_never_a_host_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No runtime, no trial: the arm is never started on the host shell, before or after spend.
    The preflight refusal names the contained arms when they are selected."""
    run_dir = _run(tmp_path)
    runner = _Runner("")
    monkeypatch.setattr(abx_harness, "find_container_runtime", lambda explicit=None: None)
    with pytest.raises(ContainerRuntimeUnavailable, match="container"):
        _launch(run_dir, "a", runner, runtime=None)
    assert runner.calls == [], "nothing ran"
    assert container_runtime_refusal(
        None, gate_enabled=False, arm_x_needs_sandbox=False, agent_arms=True
    ).startswith("no working container runtime found; arms A and B run in a container")
    assert (
        container_runtime_refusal(
            RUNTIME, gate_enabled=False, arm_x_needs_sandbox=False, agent_arms=True
        )
        == ""
    )
    assert (
        container_runtime_refusal(None, gate_enabled=False, arm_x_needs_sandbox=False) == ""
    ), "the older callers' verdict is unchanged"
    # The container name is docker-legal and names the run and the trial.
    name = container_name("smoketest-multi-company-v1-25092026T0516", "b-1")
    assert name.startswith("aa-b-1-") and len(name) == len("aa-b-1-") + 8
    assert container_name("a run/with spaces", "a-1") != container_name("other", "a-1")
    assert all(c.isalnum() or c in "_.-" for c in container_name("x y/z", "wt-x-1"))


def test_arm_bs_lorekeeper_server_receives_the_store_keys_only(tmp_path: Path) -> None:
    """The store keys: `LOREKEEPER_S3_KB_BUCKET`, `LOREKEEPER_AWS_REGION`,
    `LOREKEEPER_S3_VECTOR_BUCKET` selected explicitly - never every `LOREKEEPER_*`, never
    `LOREKEEPER_PYTHON`; `LOREKEEPER_LOCAL_KB_DIR` only when no S3 bucket is named. A grounded arm
    with no store named at all is refused before the container starts: an in-image server with no
    knowledge store would be a paid trial with a dead grounding."""
    shell = {
        **SHELL_ONLY,
        **STORE,
        "LOREKEEPER_S3_VECTOR_BUCKET": "vec-bucket",
        "LOREKEEPER_LOCAL_KB_DIR": "/mnt/s3/kb",
        "LOREKEEPER_CORPUS_DIR": "/home/ec2-user/.cache/lorekeeper-corpora",
    }
    assert lorekeeper_store_env(shell) == {**STORE, "LOREKEEPER_S3_VECTOR_BUCKET": "vec-bucket"}
    local_only = {"LOREKEEPER_LOCAL_KB_DIR": "/workspace/.lorekeeper", "LOREKEEPER_PYTHON": "/p"}
    assert lorekeeper_store_env(local_only) == {"LOREKEEPER_LOCAL_KB_DIR": "/workspace/.lorekeeper"}
    assert lorekeeper_store_env({"LOREKEEPER_S3_KB_BUCKET": "", "LOREKEEPER_AWS_REGION": ""}) == {}

    run_dir = _run(tmp_path)
    runner = _Runner("")
    with pytest.raises(LorekeeperStoreUnconfigured, match="LOREKEEPER_S3_KB_BUCKET"):
        _launch(run_dir, "b", runner, env={**SHELL_ONLY, "AWS_REGION": "us-east-1"})
    assert runner.calls == []
    # Arm A never needs a store; the same shell launches it.
    _launch(run_dir, "a", runner, env={**SHELL_ONLY, "AWS_REGION": "us-east-1"})
    assert len(runner.calls) == 1
    assert _env_of(runner.calls[0][0])["AWS_REGION"] == ARM_PROVIDER_ENV["AWS_REGION"]


# --- the store identity beside the trial identity, and the post-hoc guard --------------------------


def test_a_grounded_arm_carries_the_store_identity_beside_the_trial_identity(
    tmp_path: Path,
) -> None:
    """Two `-e` sets under two prefixes - `AWS_*` is the trial's Bedrock identity, `LOREKEEPER_AWS_*`
    the store's, frozen from the store session - and the two differ; the file-side mapping holds
    the store keys only. Arm A carries neither store key and the store is never asked for it. All three
    seams are exercised: a session, a factory (asked for exactly the named profile), a ready-made mapping.
    """
    run_dir = _run(tmp_path)
    session = _StoreSession(STORE_IDENTITY)
    runner = _Runner("")
    _launch(run_dir, "b", runner, store_session=session)
    ((argv, _),) = runner.calls
    env = _env_of(argv)
    assert session.asked == 1
    assert env["LOREKEEPER_AWS_ACCESS_KEY_ID"] == STORE_IDENTITY.access_key
    assert env["LOREKEEPER_AWS_SECRET_ACCESS_KEY"] == STORE_IDENTITY.secret_key
    assert env["LOREKEEPER_AWS_SESSION_TOKEN"] == STORE_TOKEN
    assert env["AWS_ACCESS_KEY_ID"] == CREDS["AWS_ACCESS_KEY_ID"]
    assert env["AWS_SECRET_ACCESS_KEY"] == CREDS["AWS_SECRET_ACCESS_KEY"]
    assert env["AWS_SESSION_TOKEN"] == CREDS["AWS_SESSION_TOKEN"]
    for key in ("ACCESS_KEY_ID", "SECRET_ACCESS_KEY", "SESSION_TOKEN"):
        assert env[f"AWS_{key}"] != env[f"LOREKEEPER_AWS_{key}"], key
    assert env == container_env(
        credentials=CREDS,
        region="eu-west-1",
        model_id="us.anthropic.claude-fable-5-1",
        lorekeeper={**STORE, **STORE_CREDS},
    )

    # The profile path: `LOREKEEPER_AWS_PROFILE` (in `SHELL_ONLY`) names the session the factory builds.
    factory = _StoreFactory(_StoreSession(STORE_IDENTITY))
    runner_p = _Runner("")
    _launch(run_dir, "b", runner_p, store_session_factory=factory)
    assert factory.calls == [{"profile_name": SHELL_ONLY["LOREKEEPER_AWS_PROFILE"]}]
    assert (
        _env_of(runner_p.calls[0][0])["LOREKEEPER_AWS_ACCESS_KEY_ID"] == STORE_IDENTITY.access_key
    )
    # The ready-made path: the mapping is used as handed, nothing is asked.
    ready = {**STORE_CREDS, "LOREKEEPER_AWS_ACCESS_KEY_ID": "ASIAREADYMADE"}
    runner_r = _Runner("")
    _launch(run_dir, "b", runner_r, store_credentials=ready)
    assert _env_of(runner_r.calls[0][0])["LOREKEEPER_AWS_ACCESS_KEY_ID"] == "ASIAREADYMADE"

    # Arm A: neither store key, and neither the session nor a factory is touched.
    def never(**kwargs: Any) -> _StoreSession:
        raise AssertionError("arm A holds no Lorekeeper and must not resolve the store identity")

    untouched = _StoreSession(STORE_IDENTITY)
    runner_a = _Runner("")
    _launch(run_dir, "a", runner_a, store_session=untouched, store_session_factory=never)
    env_a = _env_of(runner_a.calls[0][0])
    assert untouched.asked == 0
    assert not set(env_a) & STORE_CREDENTIAL_KEYS, "arm A: no store identity"
    assert not any(k.startswith("LOREKEEPER_") for k in env_a), "arm A: no Lorekeeper at all"
    assert env_a["AWS_ACCESS_KEY_ID"] == CREDS["AWS_ACCESS_KEY_ID"]


def test_the_written_server_document_holds_expansions_and_no_secret(tmp_path: Path) -> None:
    """`mcp-b-1.json` - mounted read-only under the run directory - names the identity by
    `${LOREKEEPER_AWS_*}` expansion and holds no credential value of either identity."""
    run_dir = _run(tmp_path)
    runner = _Runner("")
    _launch(run_dir, "b", runner, store_session=_StoreSession(STORE_IDENTITY))
    ((argv, _),) = runner.calls
    path = run_dir / "mcp-b-1.json"
    text = path.read_text(encoding="utf-8")
    document = json.loads(text)
    block = document["mcpServers"]["lorekeeper"]["env"]
    assert block == {**STORE, **SERVER_CREDENTIAL_EXPANSIONS}
    assert block["AWS_ACCESS_KEY_ID"] == "${LOREKEEPER_AWS_ACCESS_KEY_ID}"
    assert not set(block) & STORE_CREDENTIAL_KEYS, "no literal store credential key in the file"
    for value in (*STORE_CREDS.values(), CREDS["AWS_ACCESS_KEY_ID"]):
        assert value not in text, f"a credential value reached the run directory: {value}"
    # The values live in the container environment, and the file is mounted read-only.
    env = _env_of(argv)
    assert env["LOREKEEPER_AWS_SECRET_ACCESS_KEY"] == STORE_IDENTITY.secret_key
    assert f"{path}:{CONTAINER_ETC}/mcp-b-1.json:ro" in argv


def _init(servers: dict[str, str]) -> str:
    """The transcript's `system`/`init` event as the CLI writes it: `mcp_servers` is a list of
    `{name, status}`."""
    return json.dumps(
        {
            "type": "system",
            "subtype": "init",
            "tools": ["Bash"],
            "mcp_servers": [{"name": n, "status": s} for n, s in servers.items()],
        }
    )


def _turn() -> str:
    return json.dumps(
        {
            "type": "assistant",
            "message": {"content": [{"type": "tool_use", "id": "1", "name": "Bash", "input": {}}]},
        }
    )


def test_a_grounded_trial_whose_lorekeeper_server_did_not_connect_is_an_error(
    tmp_path: Path,
) -> None:
    """A grounded trial whose `init` reports Lorekeeper anything but `connected` - or reports no
    server at all - is an `error` with the stated reason, never a scored `ok`; `connected` leaves `ok`
    untouched; arm A is not checked for Lorekeeper (another server's status is report-only); a trial
    already timed out keeps `timeout` and gains the fact in its reason, the hook-injection shape."""
    run_dir = _run(tmp_path)
    failed = _init({"lorekeeper": "failed", "aws-mcp": "failed"}) + "\n" + _turn()
    _, status, reason = _launch(run_dir, "b", _Runner(failed))
    assert (status, reason) == ("error", "lorekeeper MCP server failed inside the container")

    connected = _init({"lorekeeper": "connected", "aws-mcp": "failed"}) + "\n" + _turn()
    _, status, reason = _launch(run_dir, "b", _Runner(connected))
    assert (status, reason) == ("ok", ""), "another server's failure is recorded, never a verdict"

    _, status, reason = _launch(run_dir, "b", _Runner(_turn()))
    assert (status, reason) == ("error", "lorekeeper MCP server absent inside the container")
    _, status, reason = _launch(run_dir, "b", _Runner(""))
    assert (status, reason) == ("error", "lorekeeper MCP server absent inside the container")

    _, status, reason = _launch(run_dir, "a", _Runner(_turn()))
    assert (status, reason) == ("ok", ""), "arm A holds no Lorekeeper and is never checked for it"
    _, status, reason = _launch(
        run_dir, "a", _Runner(_init({"aws-mcp": "failed"}) + "\n" + _turn())
    )
    assert (status, reason) == ("ok", "")

    partial = _init({"lorekeeper": "failed"}) + "\n"
    timed_out = _Runner(
        processes.timed_out(cmd=["docker"], timeout=5, output=partial.encode()),
        "",
    )
    _, status, reason = _launch(run_dir, "b", timed_out)
    assert (status, reason) == (
        "timeout",
        "exceeded 5s; lorekeeper MCP server failed inside the container",
    )
    assert (run_dir / "stream-b-1.jsonl").read_text(encoding="utf-8") == partial


# --- an expired frozen session is named in the journal ---------------------------------------------

#: The CLI's final `result` event on an expired session, verbatim in shape: the CLI exits on it
#: after ten refused Bedrock calls (`is_error: true`).
EXPIRED_RESULT = json.dumps(
    {
        "type": "result",
        "subtype": "success",
        "is_error": True,
        "result": (
            "AWS authentication failed · refresh your AWS credentials (SSO sign-in, access keys, "
            "API key or proxy token) and retry"
        ),
        "num_turns": 303,
        "total_cost_usd": 17.97,
        "duration_ms": 2011782,
    }
)
EXPIRED_403 = "403 The security token included in the request is expired"
EXPIRED_SENTENCE = (
    "Bedrock rejected the arm's frozen credentials as expired ({n} expired-token message(s) in the "
    "stream): the trial outlived its session"
)


def _synthetic(text: str = f"API Error: {EXPIRED_403}") -> str:
    """The CLI's own assistant event (`message.model` is `<synthetic>`), one per refused call."""
    return json.dumps(
        {
            "type": "assistant",
            "message": {
                "model": "<synthetic>",
                "role": "assistant",
                "content": [{"type": "text", "text": text}],
            },
        }
    )


def _prose(text: str) -> str:
    return json.dumps(
        {
            "type": "assistant",
            "message": {
                "model": "us.anthropic.claude-fable-5-1",
                "role": "assistant",
                "content": [{"type": "text", "text": text}],
            },
        }
    )


def test_an_expired_token_stream_is_an_error_naming_the_expired_session(tmp_path: Path) -> None:
    """A stream carrying the CLI's own expired-token events makes the trial an `error` whose
    reason names the expired session and the count - a non-zero exit with an empty stderr and
    the `is_error` result) reads the sentence instead of `''`; a clean `ok` stays `ok`; an `ok` with
    the marks becomes `error` (the hook-injection rule); a `timeout` keeps its status and gains the
    sentence; a grounded trial with both the Lorekeeper failure and the marks carries both sentences,
    Lorekeeper's first; the model's prose quoting the phrase is not a mark."""
    run_dir = _run(tmp_path)
    stream = _turn() + "\n" + EXPIRED_RESULT
    _, status, reason = _launch(run_dir, "a", _Runner((1, stream)))
    assert (status, reason) == ("error", EXPIRED_SENTENCE.format(n=1))
    assert (run_dir / "stream-a-1.jsonl").read_text(encoding="utf-8") == stream

    _, status, reason = _launch(run_dir, "a", _Runner((0, _turn())))
    assert (status, reason) == ("ok", ""), "return 0 and no marks: unchanged"
    _, status, reason = _launch(run_dir, "a", _Runner((1, _turn())))
    assert (status, reason) == ("error", ""), "a non-zero exit without marks reads as before"

    ten_retries = "\n".join([_turn(), *([_synthetic()] * 10), EXPIRED_RESULT])
    _, status, reason = _launch(run_dir, "a", _Runner((0, ten_retries)))
    assert (status, reason) == ("error", EXPIRED_SENTENCE.format(n=11)), "an ok with marks: error"

    partial = _turn() + "\n" + _synthetic() + "\n"
    timed_out = _Runner(
        processes.timed_out(cmd=["docker"], timeout=5, output=partial.encode()),
        "",
    )
    _, status, reason = _launch(run_dir, "a", timed_out)
    assert (status, reason) == ("timeout", "exceeded 5s; " + EXPIRED_SENTENCE.format(n=1))

    both = _init({"lorekeeper": "failed"}) + "\n" + _turn() + "\n" + EXPIRED_RESULT
    _, status, reason = _launch(run_dir, "b", _Runner((1, both)))
    assert (status, reason) == (
        "error",
        "lorekeeper MCP server failed inside the container; " + EXPIRED_SENTENCE.format(n=1),
    )
    connected = _init({"lorekeeper": "connected"}) + "\n" + _synthetic() + "\n" + EXPIRED_RESULT
    _, status, reason = _launch(run_dir, "b", _Runner((1, connected)))
    assert (status, reason) == ("error", EXPIRED_SENTENCE.format(n=2))

    quoting = _turn() + "\n" + _prose(f"Bedrock answered {EXPIRED_403}; I will wait and retry.")
    _, status, reason = _launch(run_dir, "a", _Runner((0, quoting)))
    assert (status, reason) == ("ok", ""), "the model's words are never the CLI's"


# --- the canary's bubblewrap measurement reaches the settings document -----------------------------


def test_the_launcher_carries_the_canarys_measurement_into_the_settings_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autonomous_agent.harness.abx_harness import ARM_SETTINGS, contained_arm_settings

    run_dir = _run(tmp_path)
    # default: bubblewrap available -> the document is `ARM_SETTINGS`, sandbox block and all
    runner = _Runner()
    _launch(run_dir, "a", runner)
    argv = runner.calls[0][0]
    assert argv[argv.index("--settings") + 1] == ARM_SETTINGS
    assert "sandbox" in json.loads(ARM_SETTINGS)
    # measured unavailable: the same document minus the `sandbox` block; permission rules stay
    runner2 = _Runner()
    _launch(run_dir, "a", runner2, inner_sandbox=False)
    argv2 = runner2.calls[0][0]
    doc = json.loads(argv2[argv2.index("--settings") + 1])
    assert "sandbox" not in doc
    # No CLI read block in either shape; the document is still the one constant.
    assert "blockReadsOutsideWorkingDirectories" not in doc["permissions"]
    assert argv2[argv2.index("--settings") + 1] == contained_arm_settings(inner_sandbox=False)
    # the dispatcher threads it: `run_trial(..., inner_sandbox=False)` reaches `run_agent_arm`
    from autonomous_agent.harness import abx_harness

    seen: list[dict[str, Any]] = []

    def fake_agent(*args: Any, **kwargs: Any) -> tuple[Any, str, str]:
        seen.append(kwargs)
        return abx_harness.Metrics(), "ok", ""

    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    monkeypatch.setattr(
        abx_harness,
        "make_clone",
        lambda root, dest, sha, overlay=None: dest.mkdir(parents=True) or dest,
    )
    monkeypatch.setattr(abx_harness, "remove_clone", lambda dest: None)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "capture_diff", lambda *a, **k: "")
    monkeypatch.setattr(abx_harness, "touched_services", lambda *a, **k: [])
    abx_harness.run_trial(
        TASK,
        "a",
        1,
        _run(tmp_path / "second"),
        SAMPLE_CORPUS,
        tmp_path / "corpus",
        abx_harness.Gate(enabled=False),
        None,
        1,
        artifacts_dir=tmp_path / "art",
        runtime="docker",
        inner_sandbox=False,
    )
    assert seen and seen[0]["inner_sandbox"] is False


# --- the multirepo agent arm's workspace is the trial root -----------------------------------------


class _Session(NamedTuple):
    status: str
    returncode: int
    stderr_tail: str


class _Launcher:
    """A stand-in for `extensions.agentcore.arm_launch.ArmLauncher`: records the launch."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def launch(self, **kw: Any) -> _Session:
        self.calls.append(kw)
        Path(kw["stream_path"]).write_text("", encoding="utf-8")
        return _Session("exited", 0, "")


def test_run_agent_arm_workdir_sets_the_container_working_directory(tmp_path: Path) -> None:
    """`workdir="central-ledger"` runs the CLI in `/workspace/central-ledger` - the trial root
    stays the one worktree mount, `--add-dir` names `/workspace`, every other flag is unchanged.
    """
    run_dir = _run(tmp_path)
    plain, with_workdir = _Runner(""), _Runner("")
    _launch(run_dir, "a", plain)
    _launch(run_dir, "a", with_workdir, workdir="central-ledger")
    ((argv_plain, _),) = plain.calls
    ((argv, _),) = with_workdir.calls
    assert argv_plain[argv_plain.index("-w") + 1] == CONTAINER_WORKSPACE
    assert argv[argv.index("-w") + 1] == f"{CONTAINER_WORKSPACE}/central-ledger"
    binds = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-v"]
    assert binds == [argv_plain[i + 1] for i, tok in enumerate(argv_plain) if tok == "-v"]
    assert binds[0] == f"{run_dir / 'wt-a-1'}:{CONTAINER_WORKSPACE}"
    inside = argv[argv.index(IMAGE) + 1 :]
    assert inside[inside.index("--add-dir") + 1] == CONTAINER_WORKSPACE
    without_w = lambda a: a[: a.index("-w") + 1] + a[a.index("-w") + 2 :]
    assert without_w(argv) == without_w(argv_plain), "only the -w value differs"


def test_run_agent_arm_workdir_under_the_launcher(tmp_path: Path) -> None:
    """Launcher variant: the session's cwd is the start clone inside the trial root."""
    run_dir = _run(tmp_path)
    launcher = _Launcher()
    (run_dir / "wt-a-1" / "central-ledger").mkdir(parents=True)
    _launch(run_dir, "a", _Runner(""), runtime=None, launcher=launcher, workdir="central-ledger")
    (call,) = launcher.calls
    assert call["cwd"] == run_dir / "wt-a-1" / "central-ledger"
    plain = _Launcher()
    _launch(run_dir, "a", _Runner(""), runtime=None, launcher=plain)
    assert plain.calls[0]["cwd"] == run_dir / "wt-a-1", "no workdir = the worktree, as before"


def _multirepo_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, launcher: Any | None = None
) -> tuple[Path, list[tuple[tuple[Any, ...], dict[str, Any]]]]:
    """Drive `run_multirepo_trial` for arm A with every paid or operator-bound seam stubbed; return
    the run dir and the `run_agent_arm` calls (args, kwargs) it made."""
    run_dir = _run(tmp_path)
    bare = tmp_path / "bare"
    bare.mkdir()
    estate = abx_harness.Estate(
        bare=bare, services=["central-ledger", "quoting-service"], daemon=_Daemon(bare)
    )
    task = Task(
        id="t",
        title="t",
        prompt="do the thing",
        hypothesis="h",
        start_repo="central-ledger",
        expect_touched=("central-ledger",),
        corpus=SAMPLE_NODE_CORPUS.name,
    )
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_arm(*args: Any, **kwargs: Any) -> tuple[Metrics, str, str]:
        calls.append((args, kwargs))
        Path(args[2]).write_text("", encoding="utf-8")
        return Metrics(), "ok", ""

    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_arm)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "write_other_mcp_config", lambda path, project=None: None)
    monkeypatch.setattr(abx_harness, "record_test_repairs", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "_record_overreach_notes", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "restore_ownership", lambda *a, **k: "n/a")
    abx_harness.run_multirepo_trial(
        task,
        "a",
        1,
        run_dir,
        SAMPLE_NODE_CORPUS,
        tmp_path / "root",
        estate,
        abx_harness.Gate(enabled=False, toolchain="node"),
        None,
        5,
        artifacts_dir=tmp_path / "artifacts",
        require_sandbox=False,
        launcher=launcher,
    )
    return run_dir, calls


def test_multirepo_trial_hands_the_trial_root_and_the_start_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The multirepo trial passes the trial root as the worktree, the start repository as the
    working directory and the scratch beside the clone as the extra dir - so the derived names are
    `wt-a-1`'s and `--add-dir …/scratch` maps under `/workspace` (were the clone the worktree,
    no mount would cover the scratch)."""
    run_dir, calls = _multirepo_trial(tmp_path, monkeypatch)
    ((args, kwargs),) = calls
    assert args[1] == run_dir / "wt-a-1", "the worktree is the trial root"
    assert kwargs["workdir"] == "central-ledger"
    assert kwargs["extra_dirs"] == (run_dir / "wt-a-1" / "scratch",)
    assert (run_dir / "wt-a-1" / "central-ledger" / "package.json").exists()
    assert args[2] == run_dir / "stream-a-1.jsonl"


def test_run_agent_arm_estate_bind_and_audit(tmp_path: Path) -> None:
    """`estate=<bare dir>` is the fifth bind, read-only at `/home/agent/estate`; the
    audit passes it and a prompt that names the container-side estate (under `CONTAINER_HOME`)."""
    from autonomous_agent.harness.arm_container import CONTAINER_ESTATE

    run_dir = _run(tmp_path)
    bare = tmp_path / "bare"
    bare.mkdir()
    runner = _Runner("")
    _launch(
        run_dir,
        "a",
        runner,
        estate=bare,
        prompt_suffix=f"\n\nClone from `git clone {CONTAINER_ESTATE}/<name>.git` under `/workspace/scratch`.",
    )
    ((argv, _),) = runner.calls
    binds = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-v"]
    assert f"{bare}:{CONTAINER_ESTATE}:ro" in binds
    assert (
        binds.index(f"{bare}:{CONTAINER_ESTATE}:ro") == len(binds) - 1
    ), "after the caches, before MCP files (arm A has none)"
    mounts = _expected_mounts(run_dir, "a", other=False)
    mounts = ArmMounts(
        worktree=mounts.worktree,
        config_dir=mounts.config_dir,
        caches=mounts.caches,
        mcp_configs=mounts.mcp_configs,
        estate=bare,
    )
    assert foreign_host_paths(argv, mounts) == []
    inside = argv[argv.index(IMAGE) + 1 :]
    assert any(CONTAINER_ESTATE in t for t in inside), "the prompt names the container-side estate"


def test_multirepo_trial_renders_the_contained_preamble_per_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The multirepo trial hands the agent arm `estate=daemon.bare` and a contained preamble
    - container paths under docker, the real paths under a launcher - written as
    `environment-preamble-arms.txt`; `environment-preamble.txt` (arm X's text) is another file."""
    from autonomous_agent.harness.arm_container import CONTAINER_ESTATE

    run_dir, calls = _multirepo_trial(tmp_path, monkeypatch)
    ((_, kwargs),) = calls
    assert kwargs["estate"] == tmp_path / "bare"
    arms_text = (run_dir / "environment-preamble-arms.txt").read_text(encoding="utf-8")
    assert kwargs["prompt_suffix"] == arms_text
    assert f"`git clone {CONTAINER_ESTATE}/<name>.git`" in arms_text
    assert f"`{CONTAINER_WORKSPACE}/scratch`" in arms_text
    x_text = (run_dir / "environment-preamble.txt").read_text(encoding="utf-8")
    assert (
        "git://127.0.0.1:9418/<name>.git" in x_text
        and str(run_dir / "wt-a-1" / "scratch") in x_text
    )
    assert str(run_dir) not in arms_text and "127.0.0.1" not in arms_text

    run_dir2, calls2 = _multirepo_trial(tmp_path / "second", monkeypatch, launcher=_Launcher())
    ((_, kwargs2),) = calls2
    arms_text2 = (run_dir2 / "environment-preamble-arms.txt").read_text(encoding="utf-8")
    assert kwargs2["prompt_suffix"] == arms_text2
    assert f"`git clone {tmp_path / 'second' / 'bare'}/<name>.git`" in arms_text2
    assert f"`{run_dir2 / 'wt-a-1' / 'scratch'}`" in arms_text2
    assert kwargs2["estate"] == tmp_path / "second" / "bare"


# --- arm X on the AgentCore multirepo layout --------------------------------------------------------


class _Captured(Exception):
    """Raised by the `run_arm_x` stand-in once it has the call - the rest of the trial is not this
    test's subject."""


def _arm_x_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, backend: str | None
) -> tuple[Path, dict[str, Any]]:
    run_dir = _run(tmp_path)
    bare = tmp_path / "bare"
    bare.mkdir()
    estate = abx_harness.Estate(
        bare=bare, services=["central-ledger", "quoting-service"], daemon=_Daemon(bare)
    )
    task = Task(
        id="t",
        title="t",
        prompt="do the thing",
        hypothesis="h",
        start_repo="central-ledger",
        expect_touched=("central-ledger",),
        corpus=SAMPLE_NODE_CORPUS.name,
    )
    seen: dict[str, Any] = {}

    def fake_arm_x(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        raise _Captured

    monkeypatch.setattr(abx_harness, "run_arm_x", fake_arm_x)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    with pytest.raises(_Captured):
        abx_harness.run_multirepo_trial(
            task,
            "x",
            1,
            run_dir,
            SAMPLE_NODE_CORPUS,
            tmp_path / "root",
            estate,
            abx_harness.Gate(enabled=False, toolchain="node"),
            None,
            5,
            artifacts_dir=tmp_path / "artifacts",
            require_sandbox=False,
            backend=backend,
        )
    return run_dir, seen


def test_multirepo_trial_arm_x_on_agentcore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On AgentCore arm X's roles are other sessions - the loopback daemon and the
    harness-side clone tool reach none of them - so arm X reads the contained preamble with the real
    EFS paths and holds no `clone_repository` tool; the docker backend keeps both."""
    run_dir, kwargs = _arm_x_kwargs(tmp_path / "agentcore", monkeypatch, backend="agentcore")
    text = (run_dir / "environment-preamble.txt").read_text(encoding="utf-8")
    assert kwargs["prompt_suffix"] == text
    assert f"`git clone {tmp_path / 'agentcore' / 'bare'}/<name>.git`" in text
    # The session's view of its root - every session links `/workspace`.
    assert "`/workspace/scratch`" in text and str(run_dir / "wt-x-1") not in text
    assert "git://" not in text and "127.0.0.1" not in text
    assert list(kwargs["extra_developer_tools"]) == []
    assert kwargs["backend"] == "agentcore"
    # The children's brief names the clone source - the seed's preamble reaches Business only.
    assert kwargs["estate_source"] == str(tmp_path / "agentcore" / "bare")

    run_dir2, kwargs2 = _arm_x_kwargs(tmp_path / "docker", monkeypatch, backend=None)
    text2 = (run_dir2 / "environment-preamble.txt").read_text(encoding="utf-8")
    assert kwargs2["prompt_suffix"] == text2
    assert "git://127.0.0.1:9418/<name>.git" in text2
    assert len(list(kwargs2["extra_developer_tools"])) == 1, "the clone tool on the docker backend"
    assert kwargs2.get("estate_source") is None, "docker briefs are unchanged"
