import asyncio
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from strands import Agent
from strands.hooks import BeforeToolCallEvent
from strands.sandbox.not_a_sandbox_local_environment import NotASandboxLocalEnvironment

# Private, and reached for on purpose: it is the SDK's own gate on a container path, and the test that
# pins it says why. See `test_the_sdk_rejects_the_relative_path_the_exemption_would_have_handed_it`.
from strands.vended_tools.file_editor.file_editor import _validate_path

from autonomous_agent import processes
from autonomous_agent.config import BUILD_LOCK_FILE, Settings
from autonomous_agent.containers import CONTAINER_NPM
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation
from autonomous_agent.ledger import new_run
from autonomous_agent.maven_reactor import WHOLE_TREE
from autonomous_agent.roles.factory import SANDBOX_TOOLS, WRITE_TOOL, build_roles
from autonomous_agent.roles.sandbox import (
    PHASE_RELEASED,
    PHASE_WAITED,
    SANDBOX_WORKING_DIR,
    BuildLockedSandbox,
    SandboxRequired,
    build_sandbox,
    node_lock_keys,
    sandbox_session,
)
from autonomous_agent.toolchain import MAVEN, NODE
from tests.unit.test_build_lock import _events, _Inner, _ledger, _overlap
from tests.unit.test_maven_reactor import write_fixture_reactor


def _settings(
    tmp_path: Path, container: str | None, image: str | None = None, **extra: str
) -> Settings:
    env = {
        "LOREKEEPER_PYTHON": "/x",
        "AA_RUNS_DIR": str(tmp_path),
        "AA_AUTHORITY_MODEL": "a",
        "AA_IMPLEMENTER_MODEL": "i",
        # Both sandbox settings have a config-file source as well as an environment one, so a
        # file in the working directory would otherwise be an input to these tests.
        "AA_CONFIG": str(tmp_path / "absent.toml"),
        **extra,
    }
    if container:
        env["AA_SANDBOX_CONTAINER"] = container
    if image:
        env["AA_SANDBOX_IMAGE"] = image
    return Settings.from_env(env)


def test_a_configured_container_produces_a_docker_sandbox(tmp_path: Path) -> None:
    sandbox = build_sandbox(_settings(tmp_path, "agent-workspace"))
    assert sandbox is not None


def test_no_container_configured_is_refused_by_default(tmp_path: Path) -> None:
    with pytest.raises(SandboxRequired, match="AA_SANDBOX_CONTAINER"):
        build_sandbox(_settings(tmp_path, None))


def test_no_container_configured_may_be_opted_out_of_explicitly(tmp_path: Path) -> None:
    assert build_sandbox(_settings(tmp_path, None), required=False) is None


def test_the_sandbox_tools_the_executer_is_allowed_are_the_ones_it_is_given(
    tmp_path: Path,
) -> None:
    """A sandbox auto-registers two command tools, so the role that holds one needs a Guardrail
    that rejects anything outside its allowlist."""
    sandbox = build_sandbox(_settings(tmp_path, "agent-workspace"))
    assert sandbox is not None
    assert {t.tool_name for t in sandbox.get_tools()} == set(SANDBOX_TOOLS)


def test_the_exempt_tool_names_do_not_exist_without_a_container() -> None:
    """What makes "the blast radius is unchanged" airtight rather than merely argued.

    The exemption is stated as unconditional in `guardrails/hooks.py` — `container_tools` is
    consulted for any role that is passed one — and the reason that is safe is upstream of this repo:
    the two exempt names come into existence only when a `Sandbox` implementation vends them from
    `get_tools()`, which `strands/agent/agent.py` calls once per Agent at construction. An Agent built
    with no sandbox gets `NotASandboxLocalEnvironment`, which does not override the base method — "The
    base implementation vends nothing" (`strands/sandbox/base.py`). So on a plan-only run, where
    nothing creates a container and the Executer is not built at all, the exempt names are
    **unreachable** rather than merely unused.

    Pinned here because it is a claim about `strands-agents 1.52.0` that this repo's comments rest
    on. An SDK that started
    vending a shell from the host default would make those comments false, and this is where that
    would surface.
    """
    assert NotASandboxLocalEnvironment().get_tools() == []


def test_a_created_container_registers_the_same_tools_and_the_mount_target_is_its_working_dir(
    tmp_path: Path,
) -> None:
    """The wiring claim the mount has to satisfy: the bind-mount target, the sandbox's working
    directory and the Executer's `Guardrail` root are one path, `SANDBOX_WORKING_DIR`.

    If they were not, the Executer would have a workspace it could read and not build in — mounting
    the workspace and pointing the role at it are only correct together.

    The sandbox
    tools are exempt from the path check, so the root does not *refuse* their
    paths at all: it is what `-w` runs them in, what the mount lands on, and what a relative container
    path is anchored to. It is **not** a jail for that role, and there is no "unexempted tool" it
    applies to either, because every tool the Executer
    holds is exempt by some clause (`guardrails/hooks.py`'s module docstring enumerates them). The
    `Guardrail` built below is deliberately *not* the one `build_roles` builds — it is passed no
    `container_tools`, so it still checks — because what this test is about is the three paths being
    one, and the fixture-built roles are where the exemption is asserted.
    """
    workspace = tmp_path / "workspace"
    calls: list[list[str]] = []

    def runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        return processes.completed(list(cmd), 0, stdout="true\n", stderr="")

    with sandbox_session(
        _settings(tmp_path, None, image="img"),
        workspace=workspace,
        run_id="r1",
        runner=runner,
        runtime="docker",
    ) as sandbox:
        assert sandbox is not None
        assert {t.tool_name for t in sandbox.get_tools()} == set(SANDBOX_TOOLS)
        mount = f"{workspace.resolve()}:{SANDBOX_WORKING_DIR}"
        # The first call is the leftover-container `ps`; the mount lives on the `run`.
        assert mount in next(c for c in calls if len(c) > 1 and c[1] == "run")
        guard = Guardrail(
            role="executer",
            allowed_tools=SANDBOX_TOOLS,
            workspace=Path(sandbox.working_dir or ""),
        )
        guard.check_paths({"command": "create", "path": f"{SANDBOX_WORKING_DIR}/build.log"})


def test_the_executer_guardrail_admits_the_sandbox_tools_and_leaves_their_paths_to_the_container(
    tmp_path: Path,
) -> None:
    """What the Executer's path check refuses, given that the sandbox tools are exempt.

    `sandbox_file_editor` on `/etc/passwd` does not raise. Two things are still refused:

    - the **tool-name** allowlist: `file_editor` (the Developer's host write tool)
      is refused by name, so the exemption is not a route to the host filesystem;
    - the exemption is **per tool, not per role**: a tool that is allowed and is *not* a container tool
      is still path-checked against `/workspace`.

    That second property is a statement about this **class**, not
    about the Executer **as built**: `an_injected_host_tool` is invented here, and the real
    role holds no such tool — its five Lorekeeper reads are exempt as `read_only_tools`, its two
    sandbox tools as `container_tools`, `IntegrationReport` as its output tool, and no seam injects a host
    tool into it (`extra_developer_tools` reaches the Developer only). So "the Executer's paths are
    not checked" is the accurate reading. What the
    per-tool scoping buys is the *next* tool: add a host-side file tool to this role and the jail root
    is still there to check it against, which `workspace=None` could not have expressed.

    The calls go through `check_call` rather than `check_paths`, because the exemption is keyed on the
    tool name and `check_call` is the seam `_before_tool_call` actually uses.
    """
    guard = Guardrail(
        role="executer",
        allowed_tools={"search_code", "an_injected_host_tool"} | SANDBOX_TOOLS,
        workspace=Path(SANDBOX_WORKING_DIR),
        container_tools=set(SANDBOX_TOOLS),
    )
    for name in SANDBOX_TOOLS:
        guard.check_tool_name(name)
    with pytest.raises(GuardrailViolation, match="not permitted for role executer"):
        guard.check_tool_name(WRITE_TOOL.tool_name)

    guard.check_call("sandbox_file_editor", {"command": "create", "path": "/etc/passwd"})
    with pytest.raises(GuardrailViolation, match="outside the run workspace"):
        guard.check_call("an_injected_host_tool", {"path": "/etc/passwd"})


# --- what bounds the Executer is the container, not one directory ---------------------------------
#
# A build may need a file outside the mount — an aggregator POM under `/tmp` when a
# split-repository layout has no reactor root. A path refusal on `sandbox_file_editor` there would
# end the run and enforce nothing: the same write is one `sandbox_shell` call away.


class _Built(NamedTuple):
    """One `build_roles` result plus the ledger it was built against."""

    ledger: dict[str, Any]
    roles: Any


def _guardrail_of(agent: Agent) -> Guardrail:
    """Recover the `Guardrail` a role was actually built with.

    Duplicated from `tests/unit/test_roles.py` rather than imported, deliberately: the SDK keeps hook
    providers only as bound callbacks in a private registry, and these tests are about the wiring
    `build_roles` produces, so importing a private helper out of another test module would make this
    file's assertions depend on that file's refactors.
    """
    entries = agent.hooks._registered_callbacks.get(BeforeToolCallEvent, [])  # type: ignore[attr-defined]
    guards = [
        provider
        for entry in entries
        if isinstance(provider := getattr(entry.callback, "__self__", None), Guardrail)
    ]
    assert len(guards) == 1, guards
    return guards[0]


@pytest.fixture(scope="module")
def implementing(tmp_path_factory: pytest.TempPathFactory) -> _Built:
    """The four real Guardrails of an implementing run, built by `build_roles` itself.

    Through the real construction site on purpose: "the sandbox tools are exempt for the Executer and
    for nobody else" is a *wiring* claim, and a hand-built `Guardrail` cannot check it.

    Module-scoped and `tmp_path_factory`-based for the reasons `tests/unit/test_roles.py` records:
    `build_roles` constructs one `BedrockModel` per role at ~1s each, every test here only reads the
    result, and a module-scoped fixture cannot take `conftest`'s function-scoped artifacts
    redirection — so `AA_ARTIFACTS_DIR` is passed explicitly instead.
    """
    tmp_path = tmp_path_factory.mktemp("defect20")
    settings = _settings(
        tmp_path,
        None,
        image="img",
        AA_IMPLEMENT_CODE="1",
        AA_ARTIFACTS_DIR=str(tmp_path / "artifacts"),
    )
    ledger = new_run(settings, "r-defect20")
    # A real `DockerSandbox` bound to a container that does not exist: construction talks to nothing
    # (it is a `docker exec` wrapper), and the sandbox tools are admitted to a
    # Developer-family guard only when a sandbox is given,
    # so the guards under test are built the way an implementing run builds them.
    from strands.sandbox.docker import DockerSandbox

    sandbox = DockerSandbox("aa-run-container", working_dir=SANDBOX_WORKING_DIR)
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, sandbox=sandbox)
    return _Built(ledger, roles)


#: Paths outside `/workspace` an Executer may reach. Container-local scratch, a
#: file that exists on both host and container, and a host path that exists in neither the container
#: nor any container-local namespace (the constant names a sibling `artifacts/` path, because only
#: `tests/harness/recorded_runs.py` may name the runs directory in test code).
OUTSIDE_THE_MOUNT = (
    "/tmp/ts-parent/pom.xml",
    "/etc/passwd",
    "/root/.m2/settings.xml",
    "/mnt/s3/fs1/s3files/Lorekeeper-All/Autonomous-Agent/artifacts/x/wt-b-4/pom.xml",
)


def _refusal(guard: Guardrail, tool: str, arguments: dict[str, Any]) -> str | None:
    """The refusal message for one call, or `None` if it was permitted."""
    try:
        guard.check_call(tool, arguments)
    except GuardrailViolation as exc:
        return str(exc)
    return None


@pytest.mark.parametrize("target", OUTSIDE_THE_MOUNT)
def test_the_two_sandbox_tools_reach_the_same_verdict_for_the_same_path(
    implementing: _Built, target: str
) -> None:
    """The checked tool and the unchecked one agree.

    The Executer holds two write-capable tools. `sandbox_file_editor` declares `path`, which is one of
    `_PATH_KEYS`. `sandbox_shell` declares `command: str` and `timeout: int`,
    and `check_paths` scans a non-`_PATH_KEYS` argument for path-looking strings **only when its value
    is not a `str`** — so a shell command is never inspected at all, and no shell call can be
    refused on a path. A path check on the editor alone would be a tool-choice penalty rather than
    a boundary.

    So this is the property that is actually enforceable: for
    the same target path, the checked tool and the unchecked one agree. The Guardrail is not asked to
    parse shell to get there — parsing shell to find writes is unbounded (`>`, `tee`, `cp`, a heredoc,
    `sh -c`, `python -c`) and a partial parser would refuse legitimate builds while missing real
    writes. The boundary belongs at the container; see `roles/sandbox.py`'s contract.
    """
    guard = _guardrail_of(implementing.roles.integration)
    command = f"mkdir -p $(dirname {target}) && cat > {target} <<'EOF'\nx\nEOF"

    shell_refusal = _refusal(guard, "sandbox_shell", {"command": command})
    editor_refusal = _refusal(
        guard, "sandbox_file_editor", {"command": "create", "path": target, "file_text": "x"}
    )

    assert shell_refusal is None, "the shell has never been path-checked; that is the premise"
    assert editor_refusal == shell_refusal, (
        f"the two write tools disagree about {target!r}: sandbox_file_editor says "
        f"{editor_refusal!r} and sandbox_shell permits it, which is the asymmetry defect 20 cost "
        f"$10.4267 to find"
    )


def test_the_call_that_killed_b4_is_permitted_now(implementing: _Built) -> None:
    """A create outside the mount, by absolute container path, is permitted.

    The call is `sandbox_file_editor` creating an aggregator POM under `/tmp`. Asserted
    with the path **unrewritten**, because an absolute container path must not be anchored to
    `/workspace`: silently redirecting the write would be a bug of its own.
    """
    guard = _guardrail_of(implementing.roles.integration)
    arguments = {
        "command": "create",
        "path": "/tmp/ts-parent/pom.xml",
        "file_text": '<?xml version="1.0" encoding="UTF-8"?>\n<project/>\n',
    }

    assert guard.check_call("sandbox_file_editor", arguments) == arguments


def test_the_sdk_rejects_the_relative_path_the_exemption_would_have_handed_it() -> None:
    """The premise of the test below, pinned against the SDK rather than asserted in prose.

    All four commands of the vended file editor call `_validate_path`
    (`strands/vended_tools/file_editor/file_editor.py`, `view`/`create`/`str_replace`/`insert`), which
    raises on a path that is not `posixpath.isabs`. So an exemption that returned arguments untouched
    would make a relative path cost the model a turn.

    The second assertion is the part that makes anchoring in the Guardrail the right layer rather than
    a nicety: the SDK's suggested correction is `posixpath.abspath`, computed against the **host**
    process cwd, so a model that follows the tool error is pointed at a directory that does not exist
    inside the container. Measured here, not inferred.

    Reaching for a private SDK symbol is deliberate: the alternative is driving the real tool, which
    needs a container, and the claim under test is the SDK's, so an SDK upgrade that changed it should
    fail here rather than silently in a paid run.
    """
    with pytest.raises(ValueError, match="not an absolute path") as caught:
        _validate_path("pom.xml")
    assert str(Path.cwd()) in str(caught.value), (
        "the SDK suggests a host-absolute path for a container tool; if that changes, the anchoring "
        "argument in Guardrail._anchor_container_path needs rereading"
    )
    # And an absolute container path outside the mount is fine by the SDK — which is why the
    # Guardrail must pass it through rather than anchor it (the call in the test just above).
    assert _validate_path("/tmp/ts-parent/pom.xml") is None


def test_a_relative_container_path_is_anchored_into_the_mount(implementing: _Built) -> None:
    """The exempt sandbox tools keep relative-path anchoring.

    `{"path": "pom.xml"}` is rewritten to `/workspace/pom.xml`; handed on untouched the call
    would be a guaranteed tool error (see the
    test above). The prompt points the role at
    `SANDBOX_WORKING_DIR`, which is also the container's `-w` directory, so a bare relative path is
    exactly what a model would write — the likeliest path, not an edge.

    Anchoring is **textual** (`posixpath.join`) with no `Path.resolve()` and no refusal, which is what
    makes it safe for a container path: resolution runs on the host, where `/workspace` is at best a
    coincidence, so it could rewrite the model's target through a host symlink.

    Three properties, in two assertions:

    - the relative path arrives at the tool absolute under the mount;
    - `..` is normalised away (the SDK's own traversal check refuses paths whose
      normal form is ordinary, a lost turn each), so the tool receives the normal form;
    - a non-path argument is not touched, so `file_text` that happens to look like a path is safe.
    """
    guard = _guardrail_of(implementing.roles.integration)

    assert guard.check_call(
        "sandbox_file_editor", {"command": "create", "path": "pom.xml", "file_text": "src/A.java"}
    ) == {
        "command": "create",
        "path": f"{SANDBOX_WORKING_DIR}/pom.xml",
        "file_text": "src/A.java",
    }
    assert guard.check_call(
        "sandbox_file_editor", {"command": "view", "path": "../etc/passwd"}
    ) == {
        "command": "view",
        "path": "/etc/passwd",
    }


def test_an_absolute_container_path_outside_the_mount_is_still_untouched(
    implementing: _Built,
) -> None:
    """The property the anchoring must not cost: an absolute container path passes through.

    Breadth: every target outside the mount, and
    both of the role's write tools, so a rewrite that anchored *something* would fail here.

    Its limits: anchoring by an **unconditional** `posixpath.join` is observationally identical to the
    guarded version on every input here — `posixpath.join` discards its first argument when the second
    is absolute, and so does `Path.__truediv__` — so this test does not catch that, and the
    explicit `posixpath.isabs` check in `_anchor_container_path` is there to make the *rule* ("anchored
    exactly when the SDK would have refused it") legible rather than an accident of a library
    special case. What it does catch is anchoring by string concatenation, which would produce
    `/workspace//tmp/ts-parent/pom.xml`, and any `Path.resolve()` on a host where one
    of these targets sits behind a symlink.

    Nothing is refused for these tools, so the assertion is equality with the input mapping: an
    absolute container path is the model's own, and silently redirecting it into `/workspace` would be
    a bug of its own.
    """
    guard = _guardrail_of(implementing.roles.integration)
    for target in OUTSIDE_THE_MOUNT:
        arguments = {"command": "create", "path": target, "file_text": "x"}
        assert guard.check_call("sandbox_file_editor", arguments) == arguments
        assert guard.check_call("sandbox_shell", {"command": f"cat {target}"}) == {
            "command": f"cat {target}"
        }


def test_the_sandbox_tools_are_left_to_the_container_and_the_developers_write_tool_is_not(
    implementing: _Built,
) -> None:
    """One test, both halves, because what is pinned is the *scoping* and not a relaxation.

    The Executer's two tools act inside a container the product created and gave exactly one bind
    mount; a path they name is a container path, and the host cannot meaningfully resolve it. The
    Developer's `file_editor` runs on the **host**, under this run's own workspace directory, where
    `Path.resolve()` means what the check assumes it means — so its jail is in force, and it has no
    unchecked twin to smuggle a write through.

    Blast radius: the exemption adds nothing to the Executer's effective radius,
    because `sandbox_shell` reaches the whole container anyway; the Developer's host jail is in
    force. The wiring assertions on `container_tools` are the
    machine-checkable form of that sentence: exactly one role has any.
    """
    executer = _guardrail_of(implementing.roles.integration)
    developer = _guardrail_of(implementing.roles.developer)
    outside = "/tmp/ts-parent/pom.xml"

    # The Executer: permitted, and handed to the tool exactly as the model wrote it.
    assert executer.check_call("sandbox_file_editor", {"command": "create", "path": outside}) == {
        "command": "create",
        "path": outside,
    }
    # The Developer: still refused, on the same target path.
    with pytest.raises(GuardrailViolation, match="outside the run workspace"):
        developer.check_call(WRITE_TOOL.tool_name, {"command": "create", "path": outside})
    # ...and its relative form anchors to this run's workspace, which is the only reason the
    # Developer can write at all without reproducing an absolute prefix from memory.
    # Jailed to the host workspace, handed to the tool as the container path -
    # `file_editor` writes through the agent's `DockerSandbox`, so a host path is a write into the
    # container's read-only root (`tests/unit/test_host_file_editor_relative_path.py`).
    assert developer.check_call(WRITE_TOOL.tool_name, {"path": "src/A.java"}) == {
        "path": f"{SANDBOX_WORKING_DIR}/src/A.java"
    }

    assert executer.container_tools == set(SANDBOX_TOOLS)
    # The Developer family - the whole-run Developer, every child, the integration
    # pass - holds the two sandbox tools as `container_tools`; the authority roles hold none, which
    # is the boundary that matters: a container exemption on a role without a container would be an
    # unbounded write on the host.
    assert developer.container_tools == set(SANDBOX_TOOLS)
    for agent in (implementing.roles.business, implementing.roles.architect_design):
        assert _guardrail_of(agent).container_tools == set()


def test_the_allowlist_and_the_authority_roles_are_untouched(implementing: _Built) -> None:
    """The two boundaries, asserted against the roles as built.

    The cheapest wrong ways to implement the exemption are visible from this file — admitting the
    sandbox tools by widening
    the *name* allowlist, or reaching container semantics by dropping the Executer's workspace, which
    would not open the jail but close it completely (`check_paths` refuses every path when
    `workspace is None`, so an implementing run would die at the Executer's *first* file edit).
    """
    executer = _guardrail_of(implementing.roles.integration)

    # The integration pass is the Developer construction, so it holds the host write
    # tool - jailed to the run workspace exactly as the Developer's is.
    # The container anchor is the mount target, `SANDBOX_WORKING_DIR`, for the two sandbox
    # tools; the host jail is the workspace, for `file_editor`.
    workspace = Path(implementing.ledger["workspace"]).resolve()
    assert WRITE_TOOL.tool_name in executer.allowed_tools
    # Handed to the tool as the container path the sandbox-routed editor runs on.
    assert executer.check_call(WRITE_TOOL.tool_name, {"path": "src/A.java"}) == {
        "path": f"{SANDBOX_WORKING_DIR}/src/A.java"
    }
    with pytest.raises(GuardrailViolation, match="outside the run workspace"):
        executer.check_call(WRITE_TOOL.tool_name, {"path": "/tmp/ts-parent/pom.xml"})
    assert executer.workspace == workspace
    assert executer.container_anchor == SANDBOX_WORKING_DIR

    # The authority roles may touch no path at all, by any tool.
    for agent in (implementing.roles.business, implementing.roles.architect_design):
        guard = _guardrail_of(agent)
        assert guard.workspace is None
        assert guard.container_tools == set()
        with pytest.raises(GuardrailViolation, match="may not touch the filesystem"):
            guard.check_paths({"path": "/tmp/anything"}, tool="sandbox_file_editor")


# --- the session and the lock for Node -------------------------------------------------------------


def _create_argv_of(settings: Settings, workspace: Path) -> list[str]:
    """The `run` argv `sandbox_session` hands the runtime for `settings`, on a fake runner."""
    calls: list[list[str]] = []

    def runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        return processes.completed(list(cmd), 0, stdout="true\n", stderr="")

    with sandbox_session(
        settings, workspace=workspace, run_id="r1", runner=runner, runtime="docker"
    ) as sandbox:
        assert sandbox is not None
    return next(c for c in calls if len(c) > 1 and c[1] == "run")


def _binds(argv: list[str]) -> list[str]:
    return [argv[i + 1] for i, tok in enumerate(argv) if tok == "-v"]


def _without_name(argv: list[str]) -> list[str]:
    """The argv with the container's name - a random suffix per session - masked."""
    at = argv.index("--name")
    return argv[: at + 1] + argv[at + 2 :]


def test_a_node_session_mounts_the_npm_cache_at_the_container_npm_dir(tmp_path: Path) -> None:
    """Under `AA_TOOLCHAIN=node` the session bind-mounts `settings.npm_cache_dir` at `CONTAINER_NPM`
    (`/home/agent/.npm`) the way the operator's `sandbox_cache_mount` is mounted: a second `-v`
    after the workspace, the host directory created first (an absent path would be created root-owned
    by the runtime). The operator's `sandbox_cache_mount` wins; Maven settings with
    `AA_NPM_CACHE_DIR` set, and Node settings without one, produce the argv without it, byte for byte.
    """
    workspace = tmp_path / "workspace"
    npm = tmp_path / "npm"
    node = _create_argv_of(
        _settings(tmp_path, None, image="img", AA_TOOLCHAIN="node", AA_NPM_CACHE_DIR=str(npm)),
        workspace,
    )
    assert _binds(node) == [
        f"{workspace.resolve()}:{SANDBOX_WORKING_DIR}",
        f"{npm}:{CONTAINER_NPM}",
    ]
    assert CONTAINER_NPM == "/home/agent/.npm"
    assert npm.is_dir(), "created before the runtime could create it as root"
    # The operator's cache mount wins over the toolchain's: it is the one mount.
    operator = tmp_path / "operator-cache"
    with_operator = _create_argv_of(
        _settings(
            tmp_path,
            None,
            image="img",
            AA_TOOLCHAIN="node",
            AA_NPM_CACHE_DIR=str(tmp_path / "npm2"),
            AA_SANDBOX_CACHE_MOUNT=f"{operator}:/home/agent/.cache",
        ),
        workspace,
    )
    assert _binds(with_operator) == [
        f"{workspace.resolve()}:{SANDBOX_WORKING_DIR}",
        f"{operator}:/home/agent/.cache",
    ]
    assert operator.is_dir() and not (tmp_path / "npm2").exists()
    # Maven with an npm cache named, and Node with none: the plain argv, nothing created.
    plain = _create_argv_of(_settings(tmp_path, None, image="img"), workspace)
    assert _binds(plain) == [f"{workspace.resolve()}:{SANDBOX_WORKING_DIR}"]
    maven = _create_argv_of(
        _settings(tmp_path, None, image="img", AA_NPM_CACHE_DIR=str(tmp_path / "npm3")), workspace
    )
    assert _without_name(maven) == _without_name(plain)
    assert not (tmp_path / "npm3").exists()
    bare_node = _create_argv_of(
        _settings(tmp_path, None, image="img", AA_TOOLCHAIN="node"), workspace
    )
    assert _without_name(bare_node) == _without_name(plain)


def test_node_builds_lock_by_repository_and_maven_keys_are_unchanged(tmp_path: Path) -> None:
    """`BuildLockedSandbox(..., toolchain=NODE)` keys a build by the repository `build_scope_dir` names:
    `scratch/<repo>` for a peer (a subdirectory of it folds to the repository), the top-level directory
    for the start repository (`<start_repo>/...` -> `<start_repo>`, `.` at the workspace root), the
    whole tree for `scratch` itself (the whole estate); a line that builds nothing takes no lock. Two
    children on different repositories run concurrently; two on one repository serialise with a
    `waited` event whose key names it. The default toolchain is `MAVEN`, whose keys are
    `maven_reactor.lock_keys`', as `test_build_lock.py` pins them."""
    # The pure key table first.
    for command, expected in (
        ("npm test", {"."}),
        ("npm run test:unit", {"."}),
        ("cd scratch/a && npm run test:unit", {"scratch/a"}),
        ("cd scratch/a/packages/x && npx jest", {"scratch/a"}),
        ("npm --prefix scratch/x test", {"scratch/x"}),
        ("cd central-ledger && npm run test:unit", {"central-ledger"}),
        ("cd central-ledger/src && yarn test", {"central-ledger"}),
        ("cd /workspace/scratch/z && npm test", {"scratch/z"}),
        ("cd scratch && npm test", {WHOLE_TREE}),
        ("cd scratch/ && npm run test:unit", {WHOLE_TREE}),
    ):
        assert node_lock_keys(command, "/workspace") == frozenset(expected), command
    for command in ("grep npm package.json", "cat package.json | grep test", "ls scratch"):
        assert node_lock_keys(command, "/workspace") is None, command

    lock = tmp_path / "ws" / BUILD_LOCK_FILE
    lock.parent.mkdir()
    one, two = _Inner(hold=0.3), _Inner(hold=0.3)
    ledger = _ledger(tmp_path, "developer[S-1]", "developer[S-2]")
    first = BuildLockedSandbox(
        one, lock_path=lock, ledger=ledger, role="developer[S-1]", toolchain=NODE
    )
    second = BuildLockedSandbox(
        two, lock_path=lock, ledger=ledger, role="developer[S-2]", toolchain=NODE
    )
    assert first.toolchain is NODE

    async def different_repositories() -> None:
        await asyncio.gather(
            first.execute("cd scratch/a && npm run test:unit"),
            second.execute("cd scratch/b && npm test"),
        )

    asyncio.run(different_repositories())
    assert _overlap(one.intervals[0], two.intervals[0]), "two repositories were serialised"
    assert first.waits == [] and second.waits == [] and _events(ledger, PHASE_WAITED) == []
    released = _events(ledger, PHASE_RELEASED)
    assert {(e["role"], e["key"]) for e in released} == {
        ("developer[S-1]", "scratch/a"),
        ("developer[S-2]", "scratch/b"),
    }

    async def same_repository() -> None:
        await asyncio.gather(
            first.execute("cd scratch/a && npm run test:unit"),
            second.execute("cd scratch/a/packages/x && npm test"),
        )

    asyncio.run(same_repository())
    assert not _overlap(
        one.intervals[1], two.intervals[1]
    ), "one repository was built twice at once"
    waited = _events(ledger, PHASE_WAITED)
    assert len(waited) == 1 and waited[0]["key"] == "scratch/a" and waited[0]["waited_s"] >= 0.1
    assert len(first.waits) + len(second.waits) == 1
    released = _events(ledger, PHASE_RELEASED)
    assert len(released) == 4 and {e["key"] for e in released[2:]} == {"scratch/a"}

    # The start repository, the whole estate, and a line that builds nothing.
    asyncio.run(first.execute("npm test"))
    asyncio.run(first.execute("cd scratch && npm test"))
    asyncio.run(first.execute("grep npm package.json"))
    released = _events(ledger, PHASE_RELEASED)
    assert [e["key"] for e in released[4:]] == [".", WHOLE_TREE]
    assert one.commands[-1] == "grep npm package.json"
    assert sorted(p.name for p in lock.parent.iterdir()) == [BUILD_LOCK_FILE], "no new furniture"

    # Maven: the default toolchain, and the reactor's keys exactly as `test_build_lock.py` pins them.
    reactor = write_fixture_reactor(tmp_path / "reactor")
    (tmp_path / "maven").mkdir()
    maven_ledger = _ledger(tmp_path / "maven", "developer[S-1]")
    inner = _Inner()
    maven = BuildLockedSandbox(
        inner, lock_path=reactor / BUILD_LOCK_FILE, ledger=maven_ledger, role="developer[S-1]"
    )
    assert maven.toolchain is MAVEN
    explicit = BuildLockedSandbox(
        inner,
        lock_path=reactor / BUILD_LOCK_FILE,
        ledger=maven_ledger,
        role="developer[S-1]",
        toolchain=MAVEN,
    )
    for sandbox in (maven, explicit):
        asyncio.run(sandbox.execute("mvn -o -q -pl a -am test"))
        asyncio.run(sandbox.execute("mvn -o -q test"))
        asyncio.run(sandbox.execute("mvn -o -q -pl c test"))
        asyncio.run(sandbox.execute("mvn -v"))
    assert [e["key"] for e in _events(maven_ledger, PHASE_RELEASED)] == [
        "a,common",
        WHOLE_TREE,
        "c",
    ] * 2
    assert _events(maven_ledger, PHASE_WAITED) == []
