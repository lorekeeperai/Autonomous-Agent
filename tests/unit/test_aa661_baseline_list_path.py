"""The Developer family's input names where its logs go and how the baseline list is read.

The baseline block names the list as a page of the run's shared workspace, read with
`shared_read`, and no file of the tree. A child's line that writes its logs under `/tmp/<story>/`
is in scope: the scope rule accepts that directory and refuses only a module it cannot read.
"""

from __future__ import annotations

from autonomous_agent.guardrails.hooks import find_violation, scope_violation
from autonomous_agent.nodes.test_preflight import BASELINE_PAGE, Baseline, baseline_block
from autonomous_agent.roles.factory import _developer_build_steps, integration_brief
from autonomous_agent.toolchain import MAVEN, NODE


def _baseline() -> Baseline:
    return Baseline(
        failed=["com.x.FooTest#fails"],
        errors={"com.x.FooTest#fails": "expected 1 but was 2"},
        command="mvn -B -fae test",
        tests_total=4,
    )


def test_the_block_says_how_the_baseline_list_is_read() -> None:
    for audience in ("developer", "integration"):
        text = baseline_block(_baseline(), audience=audience)["text"]  # type: ignore[arg-type]
        last = text.rstrip().splitlines()[-1]
        # The page by its path in the shared workspace, and the tool that reads it.
        assert f"`shared/{BASELINE_PAGE}`" in last
        assert f"`shared_read` (path `{BASELINE_PAGE}`)" in last
        # Not a file of the tree: nothing to look for on the filesystem.
        assert "not a file in your workspace" in last and "do not search the filesystem" in last


def test_the_search_the_sentence_replaces_is_the_one_the_guard_refuses() -> None:
    command = f"find / -name {BASELINE_PAGE} -not -path '*/proc/*' 2>/dev/null | head"
    assert find_violation(command, storage_root="/mnt/store", workspace="/workspace") is not None


def test_the_briefs_name_a_scratch_directory_the_scope_rule_accepts() -> None:
    scope = ["svc-alpha/", "svc-beta/"]
    for toolchain in (MAVEN, NODE):
        steps = _developer_build_steps("S-7", True, toolchain)
        assert "`/tmp/S-7/`" in steps and "never into the workspace" in steps
    line = (
        "mkdir -p /tmp/S-7; mvn -o -q -pl svc-alpha test -Dtest=AlphaTest "
        "-DfailIfNoTests=false > /tmp/S-7/test.log 2>&1"
    )
    assert scope_violation(line, scope, MAVEN, cwd="/workspace") is None
    # A loop over modules: the module is a variable the rule has to resolve.
    looped = (
        "mkdir -p /tmp/S-7; for m in svc-alpha svc-beta; do c=AlphaTest; mvn -o -q -pl $m test "
        "-Dtest=$c > /tmp/S-7/$m.log 2>&1; done"
    )
    # A loop over values written on the line is judged per value: this one is in scope and runs;
    # the same loop over values that are not on the line is refused.
    assert scope_violation(looped, scope, MAVEN, cwd="/workspace") is None
    unknown = looped.replace("in svc-alpha svc-beta;", "in $MODULES;")
    why = scope_violation(unknown, scope, MAVEN, cwd="/workspace")
    assert why is not None and "`$m`" in why
    # The integration pass over several repositories is told where its own notes go.
    for toolchain in (MAVEN, NODE):
        assert "`.aa/` or `/tmp`" in integration_brief(toolchain=toolchain, multirepo=True)
