"""A refusal can be replayed, and a module's build output is the module's.

* The `refused` event keeps the whole command with heredoc bodies elided (`elide_heredocs`).
* The command rules judge the line without the body of a heredoc that feeds a file writer (`cat`,
  `tee`): text written into a file runs nothing.
* The root pom named by `-f` under the container root is the reactor, not a module.
* A build-output directory - the toolchains' own names (`Toolchain.build_output_dirs`) - of a module
  whose sources the write set covers is inside that write set.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from autonomous_agent.build_commands import elide_heredocs
from autonomous_agent.guardrails import hooks
from autonomous_agent.guardrails.hooks import (
    RULE_SCOPE,
    Guardrail,
    GuardrailViolation,
    maven_modules,
    maven_scope_violation,
    module_in_scope,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.toolchain import MAVEN, NODE

ROOT = "/workspace"
SCOPE = ("alpha-service/src/main/java/alpha/", "alpha-service/src/test/java/alpha/")
BODY = "\n".join(
    [
        "package alpha;",
        "// build with:",
        "mvn test",
        "git checkout main",
        "public class Thing { void run() { helper(); } }",
        *(f"// filler line {n}" for n in range(120)),
    ]
)
HEREDOC = (
    f"cd {ROOT}/alpha-service && cat > src/main/java/alpha/Thing.java <<'EOF'\n{BODY}\nEOF\n"
    f"mvn -o -q -f {ROOT}/pom.xml -pl alpha-service test -Dtest=ThingTest"
)


def _guard(ledger=None, scope: tuple[str, ...] | None = SCOPE) -> Guardrail:
    return Guardrail(
        role="developer[S-1]",
        allowed_tools={"sandbox_shell"},
        workspace=Path("/tmp/ws"),
        container_tools={"sandbox_shell"},
        container_root=ROOT,
        build_scope=scope,
        soft=True,
        max_soft_refusals=3,
        ledger=ledger,
    )


# -- elision ------------------------------------------------------------------------------------


def test_a_heredoc_body_is_elided_and_the_rest_of_the_line_kept() -> None:
    elided = elide_heredocs(HEREDOC)
    assert "package alpha;" not in elided and "filler line 119" not in elided
    assert elided.splitlines()[0].endswith("<<'EOF'")
    assert "125 lines elided" in elided
    assert elided.splitlines()[-2] == "EOF"
    assert elided.splitlines()[-1].startswith("mvn -o -q -f /workspace/pom.xml")


@pytest.mark.parametrize(
    "command",
    ["mvn -o -q -pl a test", "cat <<< 'here string'", "echo a << b", "x=$((1 << 3)); echo $x", ""],
)
def test_a_line_without_a_heredoc_is_returned_as_is(command: str) -> None:
    assert elide_heredocs(command) == command


def test_tab_stripping_and_unterminated_heredocs() -> None:
    assert elide_heredocs("cat > f <<-END\n\tone\n\ttwo\n\tEND\nls") == (
        "cat > f <<-END\n«heredoc body: 2 lines elided»\n\tEND\nls"
    )
    assert elide_heredocs('cat > f <<"END"\none\ntwo') == (
        'cat > f <<"END"\n«heredoc body: 2 lines elided»'
    )


def test_only_a_file_writers_body_is_dropped_for_the_rules() -> None:
    """`bash <<EOF` runs its body: the rules must keep reading it."""
    script = "bash <<'EOF'\nmvn install\nEOF"
    assert elide_heredocs(script, only_for=hooks.HEREDOC_DATA_COMMANDS) == script
    assert "mvn install" not in elide_heredocs(script)
    with pytest.raises(GuardrailViolation):
        _guard().check_call("sandbox_shell", {"command": script})


# -- the scope rule -----------------------------------------------------------------------------


def test_a_heredoc_to_an_in_scope_file_after_cd_root_module_is_allowed() -> None:
    assert _guard().check_call("sandbox_shell", {"command": HEREDOC}) == {"command": HEREDOC}


def test_the_root_pom_named_by_file_is_the_reactor_not_a_module() -> None:
    assert maven_modules(f"mvn -f {ROOT}/pom.xml -pl alpha-service test", cwd=ROOT) == [
        "alpha-service"
    ]
    assert maven_modules(f"mvn -f {ROOT}/pom.xml test", cwd=ROOT) == []
    assert maven_modules(f"mvn -f {ROOT}/alpha-service/pom.xml test", cwd=ROOT) == ["alpha-service"]
    # Without a container root the path is judged as written.
    assert maven_modules("mvn -f a/pom.xml test") == ["a"]
    why = maven_scope_violation(f"mvn -o -q -f {ROOT}/pom.xml test", SCOPE, cwd=ROOT)
    assert why is not None and "whole tree" in why


@pytest.mark.parametrize(
    "command",
    [
        "rm -f alpha-service/target/classes/alpha/Thing.class && mvn -o -q -pl alpha-service test",
        "cd alpha-service/target && rm -rf classes && mvn -o -q -f ../pom.xml test",
        "cd alpha-service/target/classes && rm -f alpha/Thing.class && cd ../.. && mvn -o -q test",
        "cd /workspace/alpha-service/target && mvn -o -q -f ../pom.xml test",
    ],
)
def test_a_command_under_the_modules_build_output_is_allowed(command: str) -> None:
    assert _guard().check_call("sandbox_shell", {"command": command}) == {"command": command}


def test_another_commands_flags_are_not_mavens() -> None:
    """`rm -f <class file>` ahead of an in-scope `mvn -pl` passes the scope rule."""
    line = (
        "rm -f alpha-service/target/classes/alpha/Thing.class && mvn -o -q -pl alpha-service test"
    )
    assert maven_modules(line) == ["alpha-service"]
    assert maven_modules("tail -f build.log; mvn -o -q -pl a test") == ["a"]
    assert maven_modules("grep -f patterns pom.xml") is None


def test_build_output_directories_come_from_the_toolchains() -> None:
    assert "target" in MAVEN.build_output_dirs
    assert "node_modules" in NODE.build_output_dirs
    assert set(MAVEN.build_output_dirs) | set(NODE.build_output_dirs) == hooks.BUILD_OUTPUT_DIRS
    assert module_in_scope("alpha-service/target", SCOPE)
    assert module_in_scope("alpha-service/target/classes", SCOPE)
    assert module_in_scope("scratch/alpha-service/node_modules/.bin", SCOPE)
    # Another module's build output is still another module's.
    assert not module_in_scope("beta-service/target/classes", SCOPE)
    # A bare build-output directory names no module.
    assert not module_in_scope("target", SCOPE)


def test_an_out_of_scope_path_is_refused_with_the_path_named() -> None:
    command = "rm -f beta-service/target/classes/B.class && mvn -o -q -pl beta-service test"
    with pytest.raises(GuardrailViolation, match="may not build `beta-service`") as raised:
        _guard().check_call("sandbox_shell", {"command": command})
    assert raised.value.rule == RULE_SCOPE
    with pytest.raises(GuardrailViolation, match="may not build `beta-service`"):
        _guard().check_call(
            "sandbox_shell", {"command": "cd beta-service/target && mvn -o -q -f ../pom.xml test"}
        )


# -- the refused event --------------------------------------------------------------------------


def _ledger(tmp_path: Path) -> dict:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return {"run_dir": str(run)}


def _event(command: str) -> SimpleNamespace:
    return SimpleNamespace(
        tool_use={"name": "sandbox_shell", "input": {"command": command}}, cancel_tool=None
    )


def test_the_refused_event_keeps_the_command_with_heredoc_bodies_elided(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    guard = _guard(ledger)
    refused = HEREDOC.replace("-pl alpha-service", "-pl beta-service")
    assert len(refused) > 1500
    event = _event(refused)
    guard._before_tool_call(event)
    assert (
        isinstance(event.cancel_tool, str) and "may not build `beta-service`" in event.cancel_tool
    )
    (record,) = read_trace(ledger)
    assert record["phase"] == hooks.PHASE_REFUSED and record["rule"] == RULE_SCOPE
    assert record["command"] == elide_heredocs(refused)
    assert record["command"].endswith("-pl beta-service test -Dtest=ThingTest")
    assert "filler line" not in record["command"]
    assert guard.refusals[0].command == record["command"]
    # The recorded command replays to the same verdict.
    with pytest.raises(GuardrailViolation, match="may not build `beta-service`"):
        _guard().check_call("sandbox_shell", {"command": record["command"]})


def test_the_recorded_command_stays_within_the_audit_budget(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    guard = _guard(ledger)
    long = "mvn -o -q -pl beta-service test " + " ".join(f"-Dp{n}=v" for n in range(4000))
    guard._before_tool_call(_event(long))
    (record,) = read_trace(ledger)
    assert len(record["command"]) <= hooks.REFUSED_COMMAND_CHARS + 40
    assert record["command"].startswith("mvn -o -q -pl beta-service test")
    assert "more chars)" in record["command"]
    assert "args_omitted" not in record
