"""A Developer is told where its dependencies are, and to name Maven modules literally.

The run section names the directory the build resolves from - the Maven local repository or the
npm cache, **as the shell sees it** - and only when it is known: a session's snapshot tail, its own
`.m2`, the cache mount of a host-side sandbox; no sentence otherwise. The scope rule cannot read a
shell variable after `-pl`, so the Maven reactor brief says to name modules literally; the Node
brief and the brief of a workspace of separate Maven projects (which runs without `-pl`) carry no
such sentence.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent import agent_main
from autonomous_agent.config import Settings
from autonomous_agent.containers import CONTAINER_NPM
from autonomous_agent.guardrails.hooks import find_violation, scope_violation
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import (
    _developer_build_steps,
    _developer_run_section,
    dependency_repository,
)
from autonomous_agent.roles.sandbox import LocalSandbox
from autonomous_agent.toolchain import MAVEN, NODE


def _settings(**overrides: object) -> Settings:
    return Settings(lorekeeper_python=Path("/usr/bin/python3"), **overrides)  # type: ignore[arg-type]


def _section(**keywords: object) -> str:
    return _developer_run_section(
        Path("/workspace"),
        True,
        shell=True,  # nosec B604 - a flag of the brief builder, no process is started
        story="S-7",
        **keywords,  # type: ignore[arg-type]
    )


# --- the sentence ---------------------------------------------------------------------------------


def test_the_run_section_names_the_dependency_path_when_one_is_known() -> None:
    maven = _section(dependency_path="/cache/m2/repository")
    assert "the Maven local repository is `/cache/m2/repository`" in maven
    assert "never search the whole filesystem" in maven

    node = _section(toolchain=NODE, dependency_path="/home/agent/.npm")
    assert "the npm cache is `/home/agent/.npm`" in node
    assert "Maven local repository" not in node


def test_no_dependency_path_no_sentence() -> None:
    for toolchain in (MAVEN, NODE):
        text = _section(toolchain=toolchain)
        assert "Maven local repository" not in text and "npm cache is" not in text
        assert text == _section(toolchain=toolchain, dependency_path=None)


def test_a_developer_without_a_shell_gets_no_dependency_sentence() -> None:
    text = _developer_run_section(
        Path("/workspace"), True, shell=False, story="S-7", dependency_path="/cache/m2/repository"
    )
    assert "/cache/m2/repository" not in text


def test_the_search_the_sentence_replaces_is_the_one_the_guard_refuses() -> None:
    command = "find / -name 'lib-alpha*.jar' -not -path '*/proc/*' 2>/dev/null | head -3"
    assert find_violation(command, storage_root="/mnt/store", workspace="/workspace") is not None
    named = "find /cache/m2/repository -name 'lib-alpha*.jar' | head -3"
    assert find_violation(named, storage_root="/mnt/store", workspace="/workspace") is None


# --- where the path comes from --------------------------------------------------------------------


def test_a_session_reads_the_snapshot_tail_its_maven_was_given(tmp_path: Path) -> None:
    assert factory.MAVEN_TAIL_PROPERTY == agent_main.MAVEN_TAIL_PROPERTY
    environ = {"MAVEN_ARGS": f"-B -D{factory.MAVEN_TAIL_PROPERTY}=/store/m2/repository"}
    found = dependency_repository(
        _settings(), MAVEN, sandbox=LocalSandbox(str(tmp_path)), environ=environ, home=tmp_path
    )
    assert found == "/store/m2/repository"


def test_a_session_without_a_tail_reads_its_own_repository_when_it_exists(tmp_path: Path) -> None:
    sandbox = LocalSandbox(str(tmp_path))
    # No repository on disk: nothing is known, so nothing is said.
    assert (
        dependency_repository(_settings(), MAVEN, sandbox=sandbox, environ={}, home=tmp_path)
        is None
    )
    (tmp_path / "m2" / "repository").mkdir(parents=True)
    environ = {"MAVEN_CONFIG": str(tmp_path / "m2")}
    found = dependency_repository(
        _settings(), MAVEN, sandbox=sandbox, environ=environ, home=tmp_path
    )
    assert found == str(tmp_path / "m2" / "repository")
    # Without `MAVEN_CONFIG` the session's home holds it.
    (tmp_path / ".m2" / "repository").mkdir(parents=True)
    found = dependency_repository(_settings(), MAVEN, sandbox=sandbox, environ={}, home=tmp_path)
    assert found == str(tmp_path / ".m2" / "repository")


def test_a_session_under_node_reads_its_npm_cache(tmp_path: Path) -> None:
    sandbox = LocalSandbox(str(tmp_path))
    assert (
        dependency_repository(_settings(), NODE, sandbox=sandbox, environ={}, home=tmp_path) is None
    )
    (tmp_path / ".npm").mkdir()
    found = dependency_repository(_settings(), NODE, sandbox=sandbox, environ={}, home=tmp_path)
    assert found == str(tmp_path / ".npm")
    environ = {"npm_config_cache": "/cache/npm"}
    found = dependency_repository(
        _settings(), NODE, sandbox=sandbox, environ=environ, home=tmp_path
    )
    assert found == "/cache/npm"


def test_a_host_side_sandbox_reads_the_container_side_of_its_cache_mount(tmp_path: Path) -> None:
    # The shell runs in a container the agent's process is not in: only a mount names a path there.
    mounted = _settings(sandbox_cache_mount="/host/m2:/home/agent/.m2")
    assert (
        dependency_repository(mounted, MAVEN, sandbox=object(), environ={}, home=tmp_path)
        == "/home/agent/.m2/repository"
    )
    # A mount that is not a Maven directory says nothing about Maven.
    other = _settings(sandbox_cache_mount="/host/wheels:/home/agent/.cache/pip")
    assert dependency_repository(other, MAVEN, sandbox=object(), environ={}, home=tmp_path) is None
    assert (
        dependency_repository(_settings(), MAVEN, sandbox=object(), environ={}, home=tmp_path)
        is None
    )
    # Under Node the product mounts the run's npm cache itself, unless the operator named a mount.
    node = _settings(toolchain="node", npm_cache_dir=tmp_path / "npm")
    assert (
        dependency_repository(node, NODE, sandbox=object(), environ={}, home=tmp_path)
        == CONTAINER_NPM
    )
    assert (
        dependency_repository(_settings(), NODE, sandbox=object(), environ={}, home=tmp_path)
        is None
    )
    # No sandbox at all: no shell, nothing to say.
    assert dependency_repository(mounted, MAVEN, sandbox=None, environ={}, home=tmp_path) is None


# --- `-pl` names modules literally ----------------------------------------------------------------


def test_the_maven_reactor_brief_says_to_name_modules_literally() -> None:
    steps = _developer_build_steps("S-7", True, MAVEN)
    assert "Name every module literally after `-pl`" in steps
    # The sentence names the loop that is read and the variable that is not.
    assert "`-pl $MODULES`" in steps and "-pl $m …; done`" in steps
    # The line the sentence is about is the one the scope rule refuses, and the literal form passes.
    scope = ["svc-alpha/", "svc-beta/"]
    looped = (
        "for m in svc-alpha svc-beta; do c=AlphaTest; mvn -o -q -pl $m test -Dtest=$c "
        "> /tmp/S-7/$m.log 2>&1; done"
    )
    # The loop is read when its values are written on the line; one whose values are not is the
    # line the sentence is about.
    assert scope_violation(looped, scope, MAVEN, cwd="/workspace") is None
    unknown = looped.replace("in svc-alpha svc-beta;", "in $MODULES;")
    assert scope_violation(unknown, scope, MAVEN, cwd="/workspace") is not None
    literal = "mvn -o -q -pl svc-alpha,svc-beta test > /tmp/S-7/test.log 2>&1"
    assert scope_violation(literal, scope, MAVEN, cwd="/workspace") is None


def test_only_a_maven_reactor_carries_the_literal_module_sentence() -> None:
    assert "literally after `-pl`" not in _developer_build_steps("S-7", True, NODE)
    # A workspace of separate Maven projects builds inside each repository, without `-pl`.
    assert "literally after `-pl`" not in _developer_build_steps("S-7", True, MAVEN, multirepo=True)
    assert "literally after `-pl`" not in _developer_build_steps("S-7", False, MAVEN)
