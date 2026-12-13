"""The Developer briefs per toolchain.

`_developer_build_steps`, `_developer_run_section` and `integration_brief` in `roles/factory.py` take
`toolchain: Toolchain = MAVEN`. With `MAVEN` the text is byte-identical to the default - other
tests pin its words (`test_roles.py`, `test_build_hygiene_prompts.py`) and this file pins the equality.
With `NODE` a story child hears the layout fact - the start
repository is the directory named after it in the workspace, every other repository it clones lands under
`scratch/<repo>/`, a test command runs inside the repository's own directory (`cd <start_repo> && npm run
test:unit`, `cd scratch/<repo> && npm run test:unit`), never from the workspace root and never over
`scratch/` itself - and the nevers `node_scope_violation` / `node_install_violation` enforce; the
integration pass is told to run `npm run test:unit` per changed repository and to read the
JUnit XML. `build_developer` hands `toolchain_for(settings.toolchain)` to the brief and to the Guardrail,
so prompt and guard describe and enforce one rule.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.config import DEFAULT_MAX_SOFT_REFUSALS
from autonomous_agent.guardrails.hooks import RULE_INSTALL, RULE_SCOPE, GuardrailViolation
from autonomous_agent.ledger import new_run
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import (
    SANDBOX_WORKING_DIR,
    _developer_build_steps,
    _developer_run_section,
    build_roles,
    implementer_tree_rule,
    integration_brief,
)
from autonomous_agent.toolchain import MAVEN, NODE
from tests.unit.test_roles import (
    _docker_sandbox,
    _guardrail_of,
    _refuse_to_build_a_container,
    _settings,
)

#: `tests/unit/test_roles.py::test_the_integration_brief_stays_short`'s cap (strict `<`).
BRIEF_CAP_WORDS = 640
#: The pinned Maven literals (`mvn -o -fae test` is the full reactor
#: the scoped-run sentence names beside `-pl <changed modules> -amd`).
MAVEN_CHILD_COMMAND = "mvn -o -q -pl <module> -am test"
MAVEN_WHOLE_TREE = "`mvn -o -fae test`"
#: Words no Node rendering may carry.
MAVEN_WORDS = (
    "mvn",
    "-pl",
    "-am",
    "ts-common",
    "Maven",
    "Surefire",
    "surefire",
    "-Dmaven.repo.local",
)


def test_the_maven_renderings_are_byte_identical_to_the_defaults() -> None:
    """`toolchain=MAVEN` is the default: every rendering equals the one without the keyword, for both
    shapes of story and shell, for the run section (plan-only and implementing) and for the brief at
    every bound - and the Maven text still carries the pinned literals, which are the dataclass's.
    """
    for story, shell in (("S-1", True), (None, True), ("S-1", False), (None, False)):
        assert _developer_build_steps(story, shell, toolchain=MAVEN) == _developer_build_steps(
            story, shell
        ), (story, shell)
    for kwargs in (
        {"shell": True, "story": "S-1"},
        {"shell": True, "story": None},
        {"shell": False, "story": "S-1"},
        {"shell": True, "story": "S-9", "max_soft_refusals": 2},
    ):
        assert _developer_run_section(
            Path("/w"), True, toolchain=MAVEN, **kwargs
        ) == _developer_run_section(Path("/w"), True, **kwargs), kwargs
    assert _developer_run_section(None, False, toolchain=MAVEN) == _developer_run_section(
        None, False
    )
    for bound in (2, 3, 10):
        assert integration_brief(bound, toolchain=MAVEN) == integration_brief(bound), bound
    assert integration_brief(toolchain=MAVEN) == integration_brief()
    child = _developer_build_steps("S-1", True, toolchain=MAVEN)
    assert MAVEN_CHILD_COMMAND in child and MAVEN.test_literal in child
    brief = integration_brief(3, toolchain=MAVEN)
    assert MAVEN_WHOLE_TREE in brief and MAVEN.whole_literal in brief
    assert "npm" not in child and "npm" not in brief


def test_the_node_child_brief_names_the_repository_literal_and_the_node_nevers() -> None:
    """The Node steps: `npm run test:unit` inside the repository's own directory - the start repository
    by its name, a peer under `scratch/<repo>` - never from the workspace root and never over `scratch/`;
    output under `/tmp/<story>/`; the nevers are the Node scope and install sentences the guard
    enforces; no Maven word, no `-am` rule, no `ts-common`; the no-shell sentence and the plan-only
    section are the toolchain-neutral ones."""
    steps = _developer_build_steps("S-1", True, toolchain=NODE)
    for needle in (
        "**Four steps, in this order.**",
        "(1) **Implement**",
        "build and run the unit tests of the repository you changed",
        NODE.test_literal,
        "the start repository is the directory named after it in your workspace",
        "cd <start_repo> && npm run test:unit",
        "cd scratch/<repo> && npm run test:unit",
        "scratch/<repo>/",
        "never from the workspace root",
        "never over `scratch/` itself",
        "/tmp/S-1/",
        "> /tmp/S-1/test.log 2>&1",
        "(3) **Read the output and fix what you broke.**",
        "only when it is related to your change",
        "(4) **Write the summary**",
        "`module_scope`",
        "npm publish",
        "`npm link`",
        NODE.scope_sentence,
        NODE.install_sentence,
        "integration pass",
    ):
        assert needle in steps, needle
    assert "never run tests under `scratch/`" in steps.lower()
    assert "another story's repository" in steps
    for word in MAVEN_WORDS:
        assert word not in steps, word
    assert steps.count(NODE.scope_sentence) == 1 and steps.count(NODE.install_sentence) == 1
    whole = _developer_build_steps(None, True, toolchain=NODE)
    assert "/tmp/developer/" in whole and "the design assigns to the stories you build" in whole
    assert "mvn" not in whole
    # The no-shell sentence is the same under both toolchains, and promises no build.
    no_shell = _developer_build_steps("S-1", False, toolchain=NODE)
    assert no_shell == _developer_build_steps("S-1", False)
    assert "no shell" in no_shell and "npm" not in no_shell
    # The run section forwards the toolchain and keeps the shared tree rule; plan-only is unchanged.
    section = _developer_run_section(
        Path("/w"),
        True,
        shell=True,  # nosec B604 - a flag of the brief builder, no process is started
        story="S-1",
        toolchain=NODE,
    )
    assert steps in section and implementer_tree_rule(DEFAULT_MAX_SOFT_REFUSALS) in section
    assert "mvn" not in section and "-am" not in section
    bounded = _developer_run_section(
        Path("/w"),
        True,
        max_soft_refusals=2,
        shell=True,  # nosec B604 - a flag of the brief builder, no process is started
        story="S-1",
        toolchain=NODE,
    )
    assert implementer_tree_rule(2) in bounded
    assert _developer_run_section(None, False, toolchain=NODE) == _developer_run_section(
        None, False
    )
    assert "npm" not in _developer_run_section(None, False, toolchain=NODE)


def test_the_node_integration_brief_runs_every_repository_and_reads_junit() -> None:
    """The Node brief swaps the three Maven sentences - install rule, the scoped run / full reactor
    `mvn -o -fae test`, the Surefire read - for the Node install sentence, `npm run test:unit` per changed repository
    (the start repository and each `scratch/<repo>` with a diff, inside its own directory) and one bounded
    JUnit read under `test/results/` or `junit*.xml`, with repaired tests named `<repository>::<suite>::
    <test name>`; everything else is the Maven text, byte for byte, and the whole stays under the cap.
    """
    for bound in (2, 3, 10):
        brief = integration_brief(bound, toolchain=NODE)
        maven = integration_brief(bound)
        for needle in (
            "per changed repository (the start repository",
            NODE.whole_literal,
            "the start repository and each `scratch/<repo>`",
            "inside its own directory",
            "test/results/",
            "junit*.xml",
            "never a per-file loop",
            "<repository>::<suite>::<test name>",
            NODE.install_sentence,
        ):
            assert needle in brief, (bound, needle)
        for word in MAVEN_WORDS:
            assert word not in brief, (bound, word)
        for kept in (
            "You are the Developer's integration pass",
            "build and test the generated MVP inside the sandbox",
            "never claim a test passed that you did not see pass",
            "`workspace_present`",
            "`build_ok` is the build command's exit status",
            "`compiled` separately",
            "exited non-zero only over failing tests still compiled",
            "null if you cannot tell",
            "`repaired_tests`",
            SANDBOX_WORKING_DIR,
            "a file leaves this container only if it lands in this run's mounted workspace",
            implementer_tree_rule(bound),
        ):
            assert kept in brief, (bound, kept)
        assert brief.count(NODE.install_sentence) == 1
        # In the Maven order: after the repair sentence, before the durability sentence.
        repair = brief.index("`repaired_tests`")
        install = brief.index(NODE.install_sentence)
        whole = brief.index("per changed repository (the start repository")
        durability = brief.index("Write anything a human")
        assert repair < install < whole < durability
        # Only the middle moved: the head up to the install rule and the tail from the durability
        # sentence are the Maven bytes.
        assert brief.startswith(maven[: maven.index("Never `mvn install`")])
        assert brief.endswith(maven[maven.index("Write anything a human") :])
        assert len(brief.split()) < BRIEF_CAP_WORDS, (
            f"{len(brief.split())} words at max_soft_refusals={bound}: the brief's size is "
            "load-bearing (test_roles.py::test_the_integration_brief_stays_short)"
        )


def test_build_developer_passes_the_settings_toolchain_to_brief_and_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `AA_TOOLCHAIN=node` a story child's prompt carries the Node steps and its Guardrail's
    `toolchain is NODE` - `cd scratch && npm test` is cancelled under `RULE_SCOPE`, `npm publish` under
    `RULE_INSTALL`, its own `scratch/<repo>` admitted - and the integration pass, the whole-run Developer
    and the test preflight follow the same setting; with the default settings every prompt and guard is
    the Maven one: `toolchain is MAVEN`, `mvn -o -q -pl ts-x -am test` admitted, the Maven brief in place.
    """
    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    node_settings = _settings(tmp_path / "node", AA_IMPLEMENT_CODE="1", AA_TOOLCHAIN="node")
    assert node_settings.toolchain == "node"
    node = build_roles(
        node_settings,
        lorekeeper_tools=[],
        ledger=new_run(node_settings, "n1"),
        sandbox=_docker_sandbox(),
    )
    child = node.developer_factory("S-1", writes_under=["scratch/ml-api-adapter/src"])
    prompt = child.system_prompt or ""
    assert _developer_build_steps("S-1", True, toolchain=NODE) in prompt
    assert _developer_build_steps("S-1", True) not in prompt
    assert MAVEN_CHILD_COMMAND not in prompt
    guard = _guardrail_of(child)
    assert guard.toolchain is NODE
    assert guard.build_scope == ("scratch/ml-api-adapter/src",)
    with pytest.raises(GuardrailViolation, match="whole estate") as whole:
        guard.check_call("sandbox_shell", {"command": "cd scratch && npm test"})
    assert whole.value.rule == RULE_SCOPE and whole.value.tool == "sandbox_shell"
    with pytest.raises(GuardrailViolation, match="outside") as foreign:
        guard.check_call("sandbox_shell", {"command": "cd scratch/central-ledger && npm test"})
    assert foreign.value.rule == RULE_SCOPE
    with pytest.raises(GuardrailViolation) as publish:
        guard.check_call("sandbox_shell", {"command": "npm publish"})
    assert publish.value.rule == RULE_INSTALL
    for allowed in (
        "cd scratch/ml-api-adapter && npm run test:unit > /tmp/S-1/test.log 2>&1",
        "cd /workspace/scratch/ml-api-adapter && npm ci && npm run test:unit",
        "cd ml-api-adapter && npm run test:unit",
    ):
        assert guard.check_call("sandbox_shell", {"command": allowed}) == {"command": allowed}
    # The prompt's rule and the guard's rule are one: what the sentence forbids, the guard refuses.
    assert NODE.scope_sentence in prompt and NODE.install_sentence in prompt
    # The integration pass, the whole-run Developer and the preflight follow the same setting.
    integration = node.integration
    assert integration is not None
    assert _guardrail_of(integration).toolchain is NODE
    assert _guardrail_of(integration).build_scope is None
    assert integration_brief(node_settings.max_soft_refusals, toolchain=NODE) in (
        integration.system_prompt or ""
    )
    assert MAVEN_WHOLE_TREE not in (integration.system_prompt or "")
    assert _guardrail_of(node.developer).toolchain is NODE
    assert _developer_build_steps(None, True, toolchain=NODE) in (
        node.developer.system_prompt or ""
    )
    assert node.test_preflight is not None
    assert _guardrail_of(node.test_preflight.agent).toolchain is NODE

    maven_settings = _settings(tmp_path / "maven", AA_IMPLEMENT_CODE="1")
    assert maven_settings.toolchain == "maven"
    maven = build_roles(
        maven_settings,
        lorekeeper_tools=[],
        ledger=new_run(maven_settings, "m1"),
        sandbox=_docker_sandbox(),
    )
    child = maven.developer_factory("S-1", writes_under=["ts-x/src/main/java"])
    prompt = child.system_prompt or ""
    assert _developer_build_steps("S-1", True) in prompt and MAVEN_CHILD_COMMAND in prompt
    assert "npm" not in prompt
    guard = _guardrail_of(child)
    assert guard.toolchain is MAVEN
    scoped = "mvn -o -q -pl ts-x -am test"
    assert guard.check_call("sandbox_shell", {"command": scoped}) == {"command": scoped}
    with pytest.raises(GuardrailViolation, match="-pl") as unscoped:
        guard.check_call("sandbox_shell", {"command": "mvn -o -q test"})
    assert unscoped.value.rule == RULE_SCOPE
    # A Node line is not scoped under Maven.
    assert guard.check_call("sandbox_shell", {"command": "cd scratch && npm test"}) == {
        "command": "cd scratch && npm test"
    }
    integration = maven.integration
    assert integration is not None
    assert _guardrail_of(integration).toolchain is MAVEN
    assert integration_brief(maven_settings.max_soft_refusals) in (integration.system_prompt or "")
    assert _guardrail_of(maven.developer).toolchain is MAVEN
    assert maven.test_preflight is not None
    assert _guardrail_of(maven.test_preflight.agent).toolchain is MAVEN
