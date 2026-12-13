"""The Node test preflight builds before it measures.

In a yarn workspace whose private shared library has no `dist/` until it is built,
`yarn install && yarn run test:unit` fails suites with `Cannot find module`; the children and the
integration pass build first, so an unbuilt baseline would count failures nobody caused.
The prompt also names test commands, so it carries the toolchain's bounded-command rule.
"""

from __future__ import annotations

from autonomous_agent.nodes.test_preflight import (
    NODE_PREFLIGHT_TASK,
    NODE_TEST_PREFLIGHT_PROMPT,
    TEST_PREFLIGHT_PROMPT,
    preflight_prompt,
)
from autonomous_agent.toolchain import MAVEN, NODE


def test_node_preflight_prompt_names_the_build_script() -> None:
    prompt = NODE_TEST_PREFLIGHT_PROMPT
    assert "`build` script" in prompt
    assert "workspace" in prompt and "root build" in prompt
    # install -> build -> tests, in that order
    install = prompt.index("npm ci")
    build = prompt.index("`build` script")
    tests = prompt.index("npm run test:unit")
    assert install < build < tests, (install, build, tests)
    # the build's output is allowed; tracked files still are not
    assert "Change no tracked file" in prompt
    assert (
        "build output" in NODE_PREFLIGHT_TASK
        and "Do not modify any tracked file" in NODE_PREFLIGHT_TASK
    )


def test_exit_criteria_node_preflight_builds_first() -> None:
    node = preflight_prompt(NODE)
    assert node == NODE_TEST_PREFLIGHT_PROMPT
    # the toolchain's own bounded-command sentence, verbatim (one source of truth)
    assert NODE.timeout_sentence and NODE.timeout_sentence in node
    assert "timeout -s KILL <N>" in node and "head`/`tail" in node
    # the Maven prompt carries no build sentence and no Node timeout sentence
    assert preflight_prompt(MAVEN) == TEST_PREFLIGHT_PROMPT
    assert "`build` script" not in TEST_PREFLIGHT_PROMPT
    assert "timeout -s KILL" not in TEST_PREFLIGHT_PROMPT
    # terse: the prompt stays within its word cap
    assert len(node.split()) <= 340, len(node.split())
