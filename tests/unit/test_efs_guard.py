"""The `efs` Guardrail rule: no code, build output or local repository under `/mnt/aa`.

`efs_violation` reads a
shell command line and refuses (a) a Maven local repository, an npm cache or prefix under `efs_root`,
(b) a `git clone` whose destination is under it, (c) a redirection, a `tee`, or a copying/creating
command (`cp`, `mv`, `rsync`, `mkdir`, `ln`, `tar`, `unzip`, `install`) whose operand is under it -
unless the operand is under one of `allowed`, the run's `shared/` and the agent's own directory.
`Guardrail.check_call` runs it after `background` and before `scope`; `check_paths` refuses an edit
under `efs_root` outside the surface with the same rule. Soft and bounded for the Developer family,
hard elsewhere; the `refused` event carries `rule: "efs"`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from autonomous_agent import activity
from autonomous_agent.config import INTEGRATION_LABEL
from autonomous_agent.guardrails import hooks
from autonomous_agent.guardrails.hooks import (
    DEFAULT_EFS_ROOT,
    RULE_EFS,
    Guardrail,
    GuardrailViolation,
    efs_violation,
)
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import build_roles
from tests.unit.test_roles import (
    _docker_sandbox,
    _guardrail_of,
    _refuse_to_build_a_container,
    _settings,
)

SANDBOX = {"sandbox_shell", "sandbox_file_editor"}
EFS = "/mnt/aa"
RUN_DIR = "/mnt/aa/runs/aa-1/aa-runs/t-x-1"
SHARED = f"{RUN_DIR}/shared"
AGENT_DIR = f"{RUN_DIR}/agents/developer-S-3"
ALLOWED = (SHARED, AGENT_DIR)

#: The refused and admitted command shapes and their class.
REFUSED = {
    "mvn -o -q -Dmaven.repo.local=/mnt/aa/corpora/.m2 -pl ts-x test": "/mnt/aa/corpora/.m2",
    "npm ci --cache /mnt/aa/runs/x/npm-cache": "/mnt/aa/runs/x/npm-cache",
    "cp -r target/ /mnt/aa/runs/aa-1/wt-x-1/target/": "/mnt/aa/runs/aa-1/wt-x-1/target",
    (
        "git clone /mnt/aa/corpora/mojaloop-multirepo/central-ledger.git "
        "/mnt/aa/runs/aa-1/scratch/central-ledger"
    ): "/mnt/aa/runs/aa-1/scratch/central-ledger",
}
ADMITTED = (
    "echo note > /mnt/aa/runs/aa-1/aa-runs/t-x-1/shared/notes/S-3.md",
    "mvn test 2>&1 | tee /mnt/aa/runs/aa-1/aa-runs/t-x-1/agents/developer-S-3/log.txt",
    "mvn -o -pl ts-x test",
)


def test_efs_violation_refuses_the_recorded_shapes_and_admits_the_shared_surface() -> None:
    """Every recorded shape is refused with a one-line message naming the rule, the operand and the
    policy; the shared-surface writes and a command without an EFS operand are admitted; the rule
    looks inside `sh -c`, through `&&`, and at every spelling of the option."""
    for command, operand in REFUSED.items():
        why = efs_violation(command, efs_root=EFS, allowed=ALLOWED)
        assert why is not None, command
        assert "\n" not in why
        assert "`efs`" in why
        assert f"{operand} under /mnt/aa" in why
        assert "code, build output and caches live on the session's local disk" in why
        assert "publish a patch" in why
    for command in ADMITTED:
        assert efs_violation(command, efs_root=EFS, allowed=ALLOWED) is None, command

    # (a) the local repository and the caches, in each spelling; a cache under the surface is allowed.
    for command in (
        "./mvnw -Dmaven.repo.local=/mnt/aa/m2/repo verify",
        "mvn -o -D maven.repo.local=/mnt/aa/m2/repo test",
        "npm_config_cache=/mnt/aa/runs/x/c npm ci",
        "NPM_CONFIG_CACHE=/mnt/aa/runs/x/c npm ci",
        "npm ci --cache=/mnt/aa/runs/x/npm-cache",
        "npm install --prefix /mnt/aa/runs/aa-1/wt-x-1",
        "npm install --prefix=/mnt/aa/runs/aa-1/wt-x-1",
        "yarn install --cache-folder /mnt/aa/runs/x/yarn",
        "pnpm install --store-dir /mnt/aa/runs/x/pnpm",
    ):
        assert efs_violation(command, efs_root=EFS, allowed=ALLOWED) is not None, command
    assert (
        efs_violation("mvn -Dmaven.repo.local=/home/aa/.m2 test", efs_root=EFS, allowed=ALLOWED)
        is None
    )
    assert efs_violation("npm ci --cache /tmp/npm-cache", efs_root=EFS, allowed=ALLOWED) is None
    assert (
        efs_violation(f"npm ci --cache {AGENT_DIR}/npm-cache", efs_root=EFS, allowed=ALLOWED)
        is None
    )

    # (b) `git clone`: the destination is the last operand, whatever options precede it; a clone *from*
    # EFS into the local tree is the policy itself; a clone into the agent's directory is allowed.
    for command in (
        "git clone --depth 1 -b main /mnt/aa/corpora/x.git /mnt/aa/runs/aa-1/scratch/x",
        "git -C /tmp clone https://example.org/x.git /mnt/aa/runs/aa-1/x",
        "cd /tmp && git clone /mnt/aa/corpora/x.git /mnt/aa/scratch/x",
    ):
        assert efs_violation(command, efs_root=EFS, allowed=ALLOWED) is not None, command
    for command in (
        "git clone /mnt/aa/corpora/x.git /tmp/aa-work/x",
        "git clone --depth 1 /mnt/aa/corpora/x.git",
        f"git clone /mnt/aa/corpora/x.git {AGENT_DIR}/x",
        "git -C /mnt/aa/corpora/x.git log -1",
    ):
        assert efs_violation(command, efs_root=EFS, allowed=ALLOWED) is None, command

    # (c) redirections, `tee` and the copying/creating commands; sources under EFS are reads, the
    # destination is what is judged (`mv` moves its source, so every operand counts); `tar -C`/`-f`,
    # `unzip -d`; a `sh -c` script is read as the line it hides.
    for command in (
        "echo x > /mnt/aa/runs/aa-1/wt-x-1/notes.txt",
        "mvn test >> /mnt/aa/runs/aa-1/build.log 2>&1",
        "mvn test 2>&1 | tee -a /mnt/aa/runs/aa-1/build.log",
        "mv target /mnt/aa/runs/aa-1/wt-x-1/",
        "mv /mnt/aa/corpora/x.git /tmp/x.git",
        "rsync -a target/ /mnt/aa/runs/aa-1/wt-x-1/target/",
        "mkdir -p /mnt/aa/runs/aa-1/scratch/x",
        "ln -s /tmp/x /mnt/aa/runs/aa-1/x",
        "tar -C /mnt/aa/runs/aa-1/wt-x-1 -xzf tree.tgz",
        "tar czf /mnt/aa/runs/aa-1/tree.tgz target/",
        "tar --file=/mnt/aa/runs/aa-1/tree.tgz -c target/",
        "unzip build.zip -d /mnt/aa/runs/aa-1/wt-x-1",
        "install -m 644 a.jar /mnt/aa/runs/aa-1/lib/a.jar",
        "cp -t /mnt/aa/runs/aa-1/lib a.jar b.jar",
        "cd ts-x && mvn -o test && cp -r target /mnt/aa/runs/aa-1/wt-x-1/ts-x/",
        "sh -c 'cd ts-x && cp -r target /mnt/aa/runs/aa-1/wt-x-1/ts-x/'",
        "nohup bash -c 'mvn test > /mnt/aa/runs/aa-1/full.log 2>&1' &",
    ):
        assert efs_violation(command, efs_root=EFS, allowed=ALLOWED) is not None, command
    for command in (
        "cp /mnt/aa/corpora/x/pom.xml /tmp/pom.xml",
        "rsync -a /mnt/aa/corpora/x/ /tmp/x/",
        f"cp -r target/surefire-reports {AGENT_DIR}/",
        f"mkdir -p {SHARED}/notes",
        f"tar czf {AGENT_DIR}/reports.tgz target/surefire-reports",
        "cat /mnt/aa/runs/aa-1/aa-runs/t-x-1/shared/stories/S-3.md",
        "ls /mnt/aa/corpora",
        "echo x > /tmp/x.txt",
        "echo 'cp x /mnt/aa/y'",
        "grep -r /mnt/aa /tmp/log.txt",
        "cd /workspace && mvn -o -fae test > /tmp/fulltree.log 2>&1",
        "",
    ):
        assert efs_violation(command, efs_root=EFS, allowed=ALLOWED) is None, command

    # Normalisation: `..`, a trailing `/` and a doubled `/` are read as the path they name; a sibling
    # prefix (`/mnt/aab`) is not under `/mnt/aa`; the allowed surface is matched by path, not by text.
    assert efs_violation("mkdir /mnt/aa/runs/../x/", efs_root=EFS, allowed=ALLOWED) is not None
    assert efs_violation("mkdir /mnt/aab/x", efs_root=EFS, allowed=ALLOWED) is None
    assert efs_violation(f"mkdir {SHARED}/../wt-x-1", efs_root=EFS, allowed=ALLOWED) is not None
    assert efs_violation(f"mkdir {SHARED}//notes/", efs_root=EFS, allowed=ALLOWED) is None
    assert efs_violation(f"mkdir {SHARED}-other", efs_root=EFS, allowed=ALLOWED) is not None
    # Another root: the rule is about `efs_root`, not about the string `/mnt/aa`.
    assert efs_violation("mkdir /mnt/aa/x", efs_root="/mnt/efs", allowed=()) is None
    assert efs_violation("mkdir /mnt/efs/x", efs_root="/mnt/efs", allowed=()) is not None


def _ledger(tmp_path: Path, *, role: str, attempted: int = 7) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return {
        "run_dir": str(run),
        activity.ACTIVITY_KEY: {role: {activity.TOOL_CALLS_ATTEMPTED: attempted}},
    }


def _integration(ledger: dict[str, Any] | None = None, **kw: Any) -> Guardrail:
    """The integration pass's shape: the sandbox tools as `container_tools`, soft, bounded at 3, no
    scope, the shared surface allowed."""
    return Guardrail(
        role=INTEGRATION_LABEL,
        allowed_tools=set(SANDBOX),
        workspace=Path("/workspace"),
        container_tools=set(SANDBOX),
        soft=True,
        max_soft_refusals=3,
        ledger=ledger,
        efs_allowed=ALLOWED,
        **kw,
    )


def _event(command: str, tool: str = "sandbox_shell") -> MagicMock:
    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {"name": tool, "input": {"command": command}}
    return event


def test_the_developer_guard_is_soft_and_bounded_and_the_event_carries_rule_efs(
    tmp_path: Path,
) -> None:
    """The integration pass's guard cancels the recorded Maven line with the rule's message and a count,
    writes one `refused` event with `rule: efs`, keeps the same facts on its `Refusal`; the shared-surface
    writes are admitted; the check runs after `background` and before `scope`; the default root is
    `/mnt/aa` and the default surface is empty."""
    ledger = _ledger(tmp_path, role=INTEGRATION_LABEL)
    guard = _integration(ledger)
    assert guard.efs_root == DEFAULT_EFS_ROOT == "/mnt/aa"
    assert guard.efs_allowed == ALLOWED
    recorded = next(iter(REFUSED))
    with pytest.raises(GuardrailViolation, match=r"role developer\[integration\] writes") as info:
        guard.check_call("sandbox_shell", {"command": recorded})
    assert info.value.rule == RULE_EFS == "efs"
    assert info.value.tool == "sandbox_shell"

    event = _event(recorded)
    guard._before_tool_call(event)
    assert isinstance(event.cancel_tool, str)
    assert "/mnt/aa/corpora/.m2 under /mnt/aa" in event.cancel_tool
    assert "refusal 1 of 3" in event.cancel_tool
    assert guard.soft_refusals == 1
    (record,) = read_trace(ledger)
    assert record["node"] == hooks.TRACE_NODE_GUARDRAIL and record["phase"] == hooks.PHASE_REFUSED
    assert record["rule"] == "efs"
    assert record["count"] == 1 and record["of"] == 3 and record["hard"] is False
    assert record["command"] == recorded[: hooks.REFUSED_COMMAND_CHARS]
    assert [r.rule for r in guard.refusals] == ["efs"]

    for allowed in ADMITTED:
        assert guard.check_call("sandbox_shell", {"command": allowed}) == {"command": allowed}

    # Order: background before efs, efs before scope - a child's in-scope `mvn -pl own` with an EFS
    # repository is refused as `efs`, a backgrounded one as `background`, an out-of-scope local one as
    # `scope`.
    child = Guardrail(
        role="developer[S-1]",
        allowed_tools=set(SANDBOX),
        workspace=Path("/workspace"),
        container_tools=set(SANDBOX),
        container_root="/workspace",
        build_scope=("own/src/main/java",),
        soft=True,
        max_soft_refusals=3,
        efs_allowed=ALLOWED,
    )
    with pytest.raises(GuardrailViolation) as efs:
        child.check_call(
            "sandbox_shell", {"command": "mvn -o -Dmaven.repo.local=/mnt/aa/m2 -pl own test"}
        )
    assert efs.value.rule == "efs"
    with pytest.raises(GuardrailViolation) as background:
        child.check_call(
            "sandbox_shell", {"command": "mvn -o -Dmaven.repo.local=/mnt/aa/m2 -pl own test &"}
        )
    assert background.value.rule == "background"
    with pytest.raises(GuardrailViolation) as install:
        child.check_call(
            "sandbox_shell", {"command": "mvn -Dmaven.repo.local=/mnt/aa/m2 -pl own install"}
        )
    assert install.value.rule == "install"
    with pytest.raises(GuardrailViolation) as scope:
        child.check_call("sandbox_shell", {"command": "mvn test"})
    assert scope.value.rule == "scope"

    # Without a surface (the default) a write under `shared/` is refused too: the surface is what the
    # factory passes, not a built-in.
    bare = Guardrail(
        role=INTEGRATION_LABEL,
        allowed_tools=set(SANDBOX),
        workspace=Path("/workspace"),
        container_tools=set(SANDBOX),
    )
    assert bare.efs_allowed == ()
    with pytest.raises(GuardrailViolation) as surface:
        bare.check_call("sandbox_shell", {"command": ADMITTED[0]})
    assert surface.value.rule == "efs"


def test_a_hard_guard_raises_on_the_first_efs_write(tmp_path: Path) -> None:
    """Every role: the Architect's hard, host-side guard raises `rule: efs` at once, records nothing
    softly; the `bash` command key is covered like `sandbox_shell`'s."""
    architect = Guardrail(role="architect", allowed_tools={"bash"}, workspace=tmp_path)
    with pytest.raises(GuardrailViolation, match="role architect writes") as hard:
        architect.check_call("bash", {"command": "mkdir -p /mnt/aa/runs/aa-1/scratch/x"})
    assert hard.value.rule == "efs"
    assert hard.value.tool == "bash"
    assert architect.soft_refusals == 0 and architect.refusals == []
    # A command without an EFS operand reaches the ordinary checks and passes.
    assert architect.check_call("bash", {"command": "ls -la"}) == {"command": "ls -la"}


def test_check_paths_refuses_an_edit_under_efs_outside_the_surface(tmp_path: Path) -> None:
    """The file-editor side: a `create` whose `path` is under `efs_root` and outside the surface is
    refused with `rule: efs` and the path on the violation - for the host editor through `check_paths`
    and for the container editor, whose paths the host otherwise never judges; an edit under `shared/`
    or the agent's directory is admitted by this rule; a `view` under EFS is a read and not refused by
    this rule."""
    guard = _integration()
    efs_path = "/mnt/aa/runs/aa-1/wt-x-1/ts-x/src/main/java/A.java"
    with pytest.raises(GuardrailViolation, match="writes") as container:
        guard.check_call(
            "sandbox_file_editor", {"command": "create", "path": efs_path, "file_text": "x"}
        )
    assert container.value.rule == "efs" and container.value.path == efs_path
    assert container.value.tool == "sandbox_file_editor"
    with pytest.raises(GuardrailViolation) as direct:
        guard.check_paths({"command": "create", "path": efs_path}, tool="sandbox_file_editor")
    assert direct.value.rule == "efs" and direct.value.path == efs_path

    shared_note = f"{SHARED}/notes/S-3.md"
    arguments = {"command": "create", "path": shared_note, "file_text": "x"}
    assert guard.check_call("sandbox_file_editor", arguments) == arguments
    own = {"command": "str_replace", "path": f"{AGENT_DIR}/log.txt", "old_str": "a", "new_str": "b"}
    assert guard.check_call("sandbox_file_editor", own) == own
    view = {"command": "view", "path": "/mnt/aa/corpora/x/pom.xml"}
    assert guard.check_call("sandbox_file_editor", view) == view

    # The host editor, under a workspace that is itself on EFS (the AgentCore shape): the jail admits
    # the path and the rule refuses it; the same path under `shared/` passes the rule (and the jail does
    # the rest).
    efs_workspace = tmp_path / "mnt" / "aa" / "runs" / "aa-1" / "wt-x-1"
    efs_workspace.mkdir(parents=True)
    root = str(tmp_path / "mnt" / "aa")
    host = Guardrail(
        role="developer",
        allowed_tools={"file_editor"},
        workspace=efs_workspace,
        efs_root=root,
        efs_allowed=(str(efs_workspace / "shared"),),
    )
    inside = str(efs_workspace / "pom.xml")
    with pytest.raises(GuardrailViolation) as host_refusal:
        host.check_paths({"command": "create", "path": inside}, tool="file_editor")
    assert host_refusal.value.rule == "efs" and host_refusal.value.path == inside
    assert host.check_paths({"command": "view", "path": inside}, tool="file_editor") == {
        "command": "view",
        "path": inside,
    }
    shared = str(efs_workspace / "shared" / "x.md")
    assert host.check_paths({"command": "create", "path": shared}, tool="file_editor") == {
        "command": "create",
        "path": shared,
    }


def test_default_efs_root_equals_the_extension_constant() -> None:
    """`DEFAULT_EFS_ROOT` is spelled in `hooks.py` (the product package does not import `extensions`)
    and pinned equal to `efs.EFS_ROOT` here, where both sides are imported."""
    from extensions.agentcore import efs

    assert DEFAULT_EFS_ROOT == efs.EFS_ROOT == "/mnt/aa"
    source = Path(hooks.__file__).read_text(encoding="utf-8")
    assert "extensions" not in "\n".join(
        line for line in source.splitlines() if line.startswith(("import ", "from "))
    )


def test_the_factory_passes_the_shared_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A built Developer-family guard's `efs_allowed` names the ledger's `shared` and `run_dir`: the
    integration pass, a story child and the test preflight; the authority roles keep the default
    (empty) surface and the default root."""
    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="1")
    ledger = new_run(settings, "w1")
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, sandbox=_docker_sandbox())
    surface = (ledger["shared"], ledger["run_dir"])
    assert roles.integration is not None
    assert _guardrail_of(roles.integration).efs_allowed == surface
    assert _guardrail_of(roles.integration).efs_root == DEFAULT_EFS_ROOT
    story = roles.developer_factory("S-1", writes_under=["ts-x/src/main/java"])
    assert _guardrail_of(story).efs_allowed == surface
    assert roles.test_preflight is not None
    assert _guardrail_of(roles.test_preflight.agent).efs_allowed == surface
    assert _guardrail_of(roles.architect_design).efs_allowed == ()
    assert _guardrail_of(roles.business).efs_root == DEFAULT_EFS_ROOT


def test_cd_into_efs_then_clone_without_destination_is_refused() -> None:
    """A `git clone <src>` with no
    destination operand after a `cd <absolute dir>` earlier in the line clones into
    `<dir>/<basename of src without .git>`; under the root and outside the surface it is refused, the
    message naming the implied destination. `git -C <dir> clone <src>` is the same shape. A `cd` to a
    relative path leaves the cwd unknown, and an unknown cwd is never judged.
    """
    for command, operand in {
        "cd /mnt/aa/runs/x/wt && git clone /mnt/aa/corpora/foo.git": "/mnt/aa/runs/x/wt/foo",
        "cd /mnt/aa/runs/x/wt; git clone --depth 1 -b main /mnt/aa/corpora/bar/": (
            "/mnt/aa/runs/x/wt/bar"
        ),
        "cd /tmp && cd /mnt/aa/runs/x/wt/ && git clone /mnt/aa/corpora/foo": "/mnt/aa/runs/x/wt/foo",
        "git -C /mnt/aa/runs/x/wt clone /mnt/aa/corpora/foo.git": "/mnt/aa/runs/x/wt/foo",
        "sh -c 'cd /mnt/aa/runs/x/wt && git clone /mnt/aa/corpora/foo.git'": "/mnt/aa/runs/x/wt/foo",
    }.items():
        why = efs_violation(command, efs_root=EFS, allowed=ALLOWED)
        assert why is not None, command
        assert "\n" not in why and "`efs`" in why
        assert f"writes {operand} under /mnt/aa" in why, command
    for command in (
        "cd /tmp && git clone /mnt/aa/corpora/foo.git",
        "cd /mnt/aa/runs/x/wt && cd /tmp && git clone /mnt/aa/corpora/foo.git",
        "cd /mnt/aa/runs/x/wt && cd .. && git clone /mnt/aa/corpora/foo.git",
        "cd wt && git clone /mnt/aa/corpora/foo.git",
        "git clone --depth 1 /mnt/aa/corpora/x.git",
        "cd /mnt/aa/runs/x/wt && git -C /tmp clone /mnt/aa/corpora/foo.git",
        "cd /mnt/aa/corpora/foo && git log -1",
    ):
        assert efs_violation(command, efs_root=EFS, allowed=ALLOWED) is None, command


def test_cd_into_efs_shared_then_clone_is_admitted() -> None:
    """The implied destination is judged with `_efs_operand`, so a clone into the shared surface or the
    agent's own directory stays admitted."""
    for command in (
        f"cd {SHARED} && git clone /mnt/aa/corpora/foo.git",
        f"cd {AGENT_DIR}/scratch && git clone --depth 1 /mnt/aa/corpora/foo.git",
        f"git -C {SHARED} clone /mnt/aa/corpora/foo.git",
    ):
        assert efs_violation(command, efs_root=EFS, allowed=ALLOWED) is None, command
    # The same line one directory up (outside the surface) is refused.
    assert (
        efs_violation(
            f"cd {RUN_DIR} && git clone /mnt/aa/corpora/foo.git", efs_root=EFS, allowed=ALLOWED
        )
        is not None
    )


def test_maven_repo_local_inside_maven_opts_assignment_is_refused() -> None:
    """A `NAME=VALUE` word - a command's environment prefix or `export`'s operand - whose NAME is
    `MAVEN_OPTS` or `MAVEN_ARGS` and whose VALUE holds `-Dmaven.repo.local=<p>` under the root is
    refused naming `<p>`; `-Dmaven.repo.local.tail=<efs>` is a read, a repository on local disk or
    under the surface is admitted, and another variable is not read."""
    for command, operand in {
        "MAVEN_OPTS=-Dmaven.repo.local=/mnt/aa/corpora/.m2 mvn test": "/mnt/aa/corpora/.m2",
        'export MAVEN_ARGS="-Dmaven.repo.local=/mnt/aa/x"': "/mnt/aa/x",
        'MAVEN_OPTS="-Xmx1g -Dmaven.repo.local=/mnt/aa/x -q" mvn -o -pl ts-x test': "/mnt/aa/x",
        "export MAVEN_OPTS='-D maven.repo.local=/mnt/aa/x'": "/mnt/aa/x",
        "export MAVEN_OPTS=-Dmaven.repo.local=/mnt/aa/x && mvn test": "/mnt/aa/x",
        "sh -c 'MAVEN_ARGS=-Dmaven.repo.local=/mnt/aa/x ./mvnw verify'": "/mnt/aa/x",
    }.items():
        why = efs_violation(command, efs_root=EFS, allowed=ALLOWED)
        assert why is not None, command
        assert "\n" not in why and "`efs`" in why
        assert f"writes {operand} under /mnt/aa" in why, command
    for command in (
        "MAVEN_OPTS=-Dmaven.repo.local.tail=/mnt/aa/corpora/.m2 mvn test",
        'export MAVEN_ARGS="-Dmaven.repo.local.tail=/mnt/aa/corpora/.m2"',
        "mvn -Dmaven.repo.local.tail=/mnt/aa/corpora/.m2 test",
        "MAVEN_OPTS=-Dmaven.repo.local=/home/aa/.m2 mvn test",
        f"MAVEN_OPTS=-Dmaven.repo.local={AGENT_DIR}/m2 mvn test",
        'export MAVEN_OPTS="-Xmx1g"',
        "OTHER_OPTS=-Dmaven.repo.local=/mnt/aa/x true",
        "export",
    ):
        assert efs_violation(command, efs_root=EFS, allowed=ALLOWED) is None, command
