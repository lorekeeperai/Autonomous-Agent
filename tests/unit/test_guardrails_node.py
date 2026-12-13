"""The shell guardrails dispatch on the toolchain.

`guardrails/hooks.scope_violation(command, scope, toolchain)` runs `maven_scope_violation`
for `MAVEN` and `node_scope_violation(command, scope)` for `NODE`: a Node test command runs in the start
repository (the workspace root) or in `scratch/<repo>` for a repository the story's `writes_under` names;
`scratch/` itself is the whole estate and is refused; a foreign repository is refused naming the allowed
ones; both carry `RULE_SCOPE`. `install_violation(command, toolchain)` runs `maven_install_violation` or
`node_install_violation` (`npm publish`, `npm link`, a global install, a yarn equivalent), both
`RULE_INSTALL`. The `Guardrail` takes `toolchain: Toolchain = MAVEN`, and under `MAVEN` every
verdict and message is the one `test_maven_scope_guard.py` and
`test_maven_install_guard.py` record.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from autonomous_agent.guardrails.hooks import (
    RULE_INSTALL,
    RULE_SCOPE,
    Guardrail,
    GuardrailViolation,
    install_violation,
    maven_install_violation,
    maven_scope_violation,
    node_install_violation,
    node_scope_violation,
    scope_violation,
)
from autonomous_agent.toolchain import MAVEN, NODE

SANDBOX = {"sandbox_shell", "sandbox_file_editor"}
#: A story that writes into the start repository and into one cloned repository.
SCOPE = ("src/handlers", "scratch/ml-api-adapter/src")


def _child(scope: tuple[str, ...] | None, **extra: Any) -> Guardrail:
    return Guardrail(
        role="developer[S-1]",
        allowed_tools=set(SANDBOX),
        workspace=Path("/tmp/ws"),
        container_tools=set(SANDBOX),
        container_root="/workspace",
        build_scope=scope,
        **extra,
    )


def _event(command: str) -> MagicMock:
    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {"name": "sandbox_shell", "input": {"command": command}}
    return event


def test_a_node_test_in_the_start_repository_or_an_owned_scratch_repo_passes() -> None:
    for command in (
        "npm run test:unit",
        "cd scratch/ml-api-adapter && npm run test:unit",
        "cd scratch/ml-api-adapter && npm ci && npm run test:unit",
        "npm --prefix scratch/ml-api-adapter run test:unit",
        "npx jest test/unit",
        "cd src && npx jest",  # a directory of the start repository
        "cd scratch/ml-api-adapter/src && npx tape 'test/**/*.js'",
        "timeout 600 npm test > /tmp/S-1/test.log 2>&1",
        "ls scratch",  # no build
        "grep -r npm scratch/central-ledger",  # no build
    ):
        assert node_scope_violation(command, SCOPE) is None, command
    # The guard's cwd: a contained child names container paths, and the anchor makes them relative.
    assert node_scope_violation("cd /workspace && npm test", SCOPE, cwd="/workspace") is None
    assert (
        node_scope_violation(
            "cd /workspace/scratch/ml-api-adapter && npm run test:unit", SCOPE, cwd="/workspace"
        )
        is None
    )


def test_a_foreign_scratch_repository_and_scratch_itself_are_refused() -> None:
    foreign = node_scope_violation("cd scratch/central-ledger && npm test", SCOPE)
    assert foreign is not None
    assert "`scratch/central-ledger`" in foreign and "ml-api-adapter" in foreign
    assert "outside your story's write set" in foreign
    assert "`scratch/<repo>`" in foreign
    whole = node_scope_violation("cd scratch && npm test", SCOPE)
    assert whole is not None
    assert "whole estate" in whole and "`scratch/`" in whole and "ml-api-adapter" in whole
    assert "integration pass" in whole and "`npm run test:unit`" in whole
    assert node_scope_violation("npm --prefix scratch test", SCOPE) == whole
    # A path above the workspace is foreign too.
    outside = node_scope_violation("cd .. && npm test", SCOPE)
    assert outside is not None and "`..`" in outside
    # Unrestricted: the integration pass runs the estate.
    assert node_scope_violation("cd scratch/central-ledger && npm test", None) is None
    assert node_scope_violation("cd scratch && npm test", None) is None
    # Undeclared: one repository passes, the estate does not, and the message says none declared.
    assert node_scope_violation("cd scratch/central-ledger && npm test", ()) is None
    undeclared = node_scope_violation("cd scratch && npm test", ())
    assert undeclared is not None and "none declared" in undeclared
    # A `writes_under` naming the repository without the `scratch/` prefix names it too.
    assert (
        node_scope_violation("cd scratch/central-ledger && npm test", ("central-ledger/src",))
        is None
    )
    assert node_scope_violation("cd scratch/other && npm test", ("central-ledger/src",)) is not None


def test_scope_and_install_dispatch_on_the_toolchain() -> None:
    assert scope_violation("mvn test", ("a",), MAVEN) == maven_scope_violation("mvn test", ("a",))
    assert scope_violation("mvn test", ("a",), MAVEN) is not None
    assert scope_violation("npm test", ("a",), MAVEN) is None
    assert scope_violation("cd scratch && npm test", ("a",), MAVEN) is None
    assert scope_violation("cd scratch && npm test", ("a",), NODE) == node_scope_violation(
        "cd scratch && npm test", ("a",)
    )
    assert scope_violation("cd scratch && npm test", ("a",), NODE) is not None
    # Under Node a Maven line is not scoped: there is no reactor to protect.
    assert scope_violation("mvn test", ("a",), NODE) is None
    assert install_violation("npm publish", NODE) is not None
    assert install_violation("npm publish", NODE) == node_install_violation("npm publish")
    assert install_violation("mvn install", MAVEN) == maven_install_violation("mvn install")
    assert install_violation("mvn install", MAVEN) is not None
    assert install_violation("npm publish", MAVEN) is None
    assert install_violation("mvn install", NODE) is None
    assert install_violation("npm ci && npm run test:unit", NODE) is None
    why = node_install_violation("yarn global add x")
    assert why is not None
    assert "`npm publish`" in why and "`npm link`" in why and "global install" in why
    assert "`node_modules`" in why and "`npm run test:unit`" in why
    assert node_install_violation("npm install") is None
    assert maven_install_violation("npm publish") is None, "the Maven rule reads Maven lines only"


def test_a_node_guard_refuses_softly_with_the_named_rules_and_a_maven_guard_is_unchanged() -> None:
    guard = _child(("scratch/x/src",), soft=True, max_soft_refusals=3, toolchain=NODE)
    assert guard.toolchain is NODE
    with pytest.raises(
        GuardrailViolation, match=r"role developer\[S-1\] may not test the whole"
    ) as whole:
        guard.check_call("sandbox_shell", {"command": "cd scratch && npm test"})
    assert whole.value.rule == RULE_SCOPE and whole.value.tool == "sandbox_shell"
    with pytest.raises(GuardrailViolation, match="may not run `npm publish`") as publish:
        guard.check_call("sandbox_shell", {"command": "npm publish"})
    assert publish.value.rule == RULE_INSTALL
    # Install before scope, as for Maven: a publish from the whole estate is an install.
    with pytest.raises(GuardrailViolation) as both:
        guard.check_call("sandbox_shell", {"command": "cd scratch && npm publish"})
    assert both.value.rule == RULE_INSTALL
    with pytest.raises(GuardrailViolation, match="outside") as foreign:
        guard.check_call("sandbox_shell", {"command": "cd scratch/y && npm run test:unit"})
    assert foreign.value.rule == RULE_SCOPE
    for command in (
        "cd scratch/x && npm run test:unit",
        "cd /workspace/scratch/x && npm run test:unit",
        "npm run test:unit",
        "cd /workspace && npm ci",
    ):
        assert guard.check_call("sandbox_shell", {"command": command}) == {"command": command}
    # Soft: cancelled with the message and the count, the role keeps its turn; the rule is recorded.
    event = _event("cd scratch && npm test")
    guard._before_tool_call(event)
    assert "refusal 1 of 3" in str(event.cancel_tool) and "whole estate" in str(event.cancel_tool)
    assert [r.rule for r in guard.refusals] == [RULE_SCOPE]
    # Git is still the first rule, for every toolchain.
    with pytest.raises(GuardrailViolation, match="may not rewind") as git:
        guard.check_call("sandbox_shell", {"command": "git stash && npm test"})
    assert git.value.rule == "git"

    # The same guard with the default toolchain: the Maven verdicts of `test_maven_scope_guard.py`.
    maven = _child(("ts-contacts-service/src/main/java/contacts",), soft=True, max_soft_refusals=3)
    assert maven.toolchain is MAVEN
    with pytest.raises(GuardrailViolation, match=r"role developer\[S-1\].*-pl"):
        maven.check_call("sandbox_shell", {"command": "cd /workspace && mvn -o -q test"})
    with pytest.raises(GuardrailViolation, match="outside") as other:
        maven.check_call("sandbox_shell", {"command": "mvn -o -q -pl ts-other-service -am test"})
    assert other.value.rule == RULE_SCOPE
    with pytest.raises(GuardrailViolation, match="may not run `mvn install`") as install:
        maven.check_call("sandbox_shell", {"command": "mvn -pl ts-contacts-service install"})
    assert install.value.rule == RULE_INSTALL
    scoped = "mvn -o -q -pl ts-contacts-service -am test"
    assert maven.check_call("sandbox_shell", {"command": scoped}) == {"command": scoped}
    # Under Maven a Node line is neither scoped nor an install.
    for command in ("cd scratch && npm test", "npm publish"):
        assert maven.check_call("sandbox_shell", {"command": command}) == {"command": command}
    assert Guardrail(role="x", allowed_tools=set(), workspace=None).toolchain is MAVEN
