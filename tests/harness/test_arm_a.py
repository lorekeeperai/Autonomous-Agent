"""Arm A is arm B with the Lorekeeper server withheld, and *only* that. These pin the difference.

Arm A is the control: both arm B and arm X hold the same Lorekeeper MCP server, so no figure
either produces separates the **grounding** from the **orchestration**. Arm A supplies the
missing half - and arm A here is the sibling harness's arm A as well
("implementation cost **with and without** Lorekeeper"), whose own
design constraint is the thing these tests keep:

"Identical file access. Both arms get the same corpus and the same tool permissions. The only
difference is whether the Lorekeeper MCP server is configured, otherwise this measures 'can work'
vs 'cannot'."

Two of the differences that constraint forbids look like tidying up:

* dropping `--strict-mcp-config` from arm A, on the reasoning that an arm with no MCP config does not
  need MCP strictness - which would silently let arm A inherit the operator's own MCP servers, making
  the no-grounding arm grounded in something nobody recorded; and
* dropping the dead `mcp__lorekeeper` entry from arm A's `--allowedTools`, on the reasoning that
  granting a tool that cannot exist is pointless - which is true and which would make arm A differ
  from arm B in *two* flags instead of one.

Both arms carry `--bare`, the two refusal flags (`--disable-slash-commands`,
`--disallowedTools Skill Task`) and one explicit, sandboxed `ARM_SETTINGS` document, and both run
inside a per-trial container. Each of those is the same element in both argvs, so the tests pin
that nothing beyond the Lorekeeper-only elements separates arm A from arm B, and pin the flag set
in both directions. The launch itself is `test_contained_arms.py`'s subject.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autonomous_agent.harness.abx_harness import (
    AGENT_ARMS,
    ARM_SETTINGS,
    ARM_X_OVERHEAD_ALLOWANCE_S,
    CACHE_ALLOW_READ,
    DEFAULT_AGENT_TIMEOUT_S,
    KNOWN_ARMS,
    NO_LOREKEEPER_ARM,
    PIPELINE_ARM,
    SINGLE_AGENT_ARM,
    agent_arm_argv,
    arm_settings_document,
    declared_execution_ceiling_s,
    default_timeout_s,
)
from autonomous_agent.harness.arm_container import CONTAINER_WORKSPACE, bedrock_domains


def _argv(mcp_config: Path | None) -> list[str]:
    return agent_arm_argv(
        prompt="do the thing",
        worktree=Path("/tmp/wt"),
        mcp_config=mcp_config,
        model="us.anthropic.claude-opus-5",
    )


ARM_B = _argv(Path("/tmp/mcp.json"))
ARM_A = _argv(None)


def test_arm_a_is_arm_b_minus_the_lorekeeper_only_elements() -> None:
    """The whole design in one assertion: arm A is arm B minus the Lorekeeper-only elements,
    element for element and in order.

    `--bare` and the `ARM_SETTINGS` document are the same two elements in both argvs - an isolation
    flag on one arm only would be a second difference, and `B ÷ A` would stop measuring the
    grounding.

    Arm A may use any tool or MCP server *other than* Lorekeeper, so it also carries
    `mcp__lorekeeper` in `--disallowedTools` (a belt: an ambient Lorekeeper can never reach it even
    if strict were dropped), and both arms receive the other servers' config when there is one
    (none here). Remove the Lorekeeper config from B and the deny rule from A and the two are
    identical. If this fails, arm A is not a Lorekeeper-only control and `B ÷ A` is not a
    measurement of the grounding - whatever else the diff looks like.
    """
    index = ARM_B.index("--mcp-config")
    b_without_config = ARM_B[:index] + ARM_B[index + 2 :]
    deny = ARM_A.index("--disallowedTools")
    assert ARM_A[deny + 1 : deny + 4] == ["Skill", "Task", "mcp__lorekeeper"]
    a_without_deny = ARM_A[: deny + 3] + ARM_A[deny + 4 :]
    assert b_without_config == a_without_deny
    assert "--mcp-config" not in ARM_A
    b_disallowed = ARM_B[ARM_B.index("--disallowedTools") + 1 : ARM_B.index("--permission-mode")]
    assert "mcp__lorekeeper" not in b_disallowed


def test_both_arms_carry_the_same_sandboxed_settings_document() -> None:
    """The settings document is `arm_settings_document()` plus Claude Code's own sandbox - and it
    is the **same** element in both argvs, so the sandbox is given to the control and the treatment
    alike and `B ÷ A` still measures the grounding. Every key of the base document keeps its value;
    added is the `sandbox` block that is on, fails closed, allows the workspace and the cache
    mounts, and reaches Bedrock and STS for the document's own region."""
    a, b = ARM_A[ARM_A.index("--settings") + 1], ARM_B[ARM_B.index("--settings") + 1]
    assert a == b == ARM_SETTINGS
    doc, base = json.loads(a), json.loads(arm_settings_document())
    for key in ("disableAllHooks", "env", "model"):
        assert doc[key] == base[key], key
    assert doc["permissions"]["defaultMode"] == base["permissions"]["defaultMode"]
    # The container is the read boundary - no CLI read block, no `Read` rule.
    assert "blockReadsOutsideWorkingDirectories" not in doc["permissions"]
    assert not {"Read(//)", "Read(~/)"} & set(doc["permissions"].get("deny") or [])
    sandbox = doc["sandbox"]
    assert sandbox["enabled"] is True and sandbox["failIfUnavailable"] is True
    assert sandbox["allowUnsandboxedCommands"] is False
    assert sandbox["filesystem"]["allowRead"] == [CONTAINER_WORKSPACE, *CACHE_ALLOW_READ]
    assert sandbox["network"]["allowedDomains"] == list(bedrock_domains(doc["env"]["AWS_REGION"]))


def test_arm_a_keeps_strict_mcp_config() -> None:
    """Strict with no config is not the same as no strictness.

    Without `--strict-mcp-config`, arm A inherits whatever MCP servers the operator's own config
    defines - so the arm whose defining property is *no grounding* would acquire some, from a source
    the journal does not record. The sibling passes it to its no-Lorekeeper arm too (`ab.py:872-873`).
    """
    assert "--strict-mcp-config" in ARM_A


def test_arm_a_keeps_the_dead_lorekeeper_grant() -> None:
    """`mcp__lorekeeper` stays in arm A's `--allowedTools` even though nothing can serve it.

    It is a grant for a tool that cannot exist, which is exactly why it stays: removing it would make
    arm A differ from arm B in two flags rather than one. `ab.py:878-881` keeps it for the same
    reason, in as many words: "Passed to both arms, so the only difference stays `--mcp-config`".
    """
    allowed = ARM_A[ARM_A.index("--allowedTools") + 1 :]
    # The tool list runs to the next flag; for arm A that is `--model`, since `--mcp-config` - which
    # terminates it in arm B - is absent.
    tools = allowed[: allowed.index("--model")]
    assert "mcp__lorekeeper" in tools


def test_arm_a_keeps_the_refusal_flags_and_not_the_setting_sources_flag() -> None:
    """The refusal flags and the absent `--setting-sources`, pinned in both directions.

    `--disable-slash-commands` and `--disallowedTools Skill Task` refuse an instruction injected
    by an operator's hook at the tool boundary - a recoverable denial, not a derailment.
    `--setting-sources` is absent: `--bare` cuts the sources outright, so a source *list* would say
    less than the flag already does. The settings document that arrives with it is what keeps the
    arm routed (`test_arm_b.py::test_the_settings_document_keeps_the_provider_routing`).
    """
    assert "--disable-slash-commands" in ARM_A
    disallowed = ARM_A[ARM_A.index("--disallowedTools") + 1 :]
    assert "Skill" in disallowed and "Task" in disallowed
    assert "--setting-sources" not in ARM_A
    assert "--bare" in ARM_A
    assert "--settings" in ARM_A


def test_arm_a_carries_the_whole_shell_and_no_ceiling() -> None:
    """Blanket `Bash` and no dollar ceiling.

    A scoped shell grant would stop arm A running Maven to check its own change
    (`mvn --version` -> "requires approval"). Edits flow through `--permission-mode acceptEdits`;
    the only per-trial guard is the 1,800 s clock.
    """
    allowed = ARM_A[ARM_A.index("--allowedTools") + 1 :]
    tools = allowed[: allowed.index("--model")]
    assert tools == ["mcp__lorekeeper", "Bash"]
    assert "--max-budget-usd" not in ARM_A


def test_arm_a_shares_arm_bs_cap_and_it_is_a_decision() -> None:
    """1,800 s for both agent arms, and an unknown arm raises rather than borrowing it.

    An arm id that is not a known arm must not inherit the agent arms' cap: it is the right
    number for arm A - the same subprocess with one flag fewer - but a cap nobody chose is how a
    trial gets invalidated by the instrument.
    """
    assert default_timeout_s(NO_LOREKEEPER_ARM) == DEFAULT_AGENT_TIMEOUT_S
    assert default_timeout_s(SINGLE_AGENT_ARM) == DEFAULT_AGENT_TIMEOUT_S
    # arm X's cap is derived from the pipeline's budget, not ordered against the agent arms' constant
    assert (
        default_timeout_s(PIPELINE_ARM)
        == declared_execution_ceiling_s() + ARM_X_OVERHEAD_ALLOWANCE_S
    )
    with pytest.raises(ValueError, match="unknown arm"):
        default_timeout_s("q")


def test_the_arm_vocabulary_is_named_rather_than_spelled_at_each_branch() -> None:
    """`AGENT_ARMS` is the two CLI arms and `KNOWN_ARMS` is every arm `run_trial` can run.

    An arm id this harness does not know must never be dispatched as arm X - it would spend the
    ~10x pipeline's money, demand a container, and write under arm X's own run id. The names are
    what let the guard be exhaustive; this test is what stops a fourth arm being added to one
    tuple and not the other.
    """
    assert AGENT_ARMS == (NO_LOREKEEPER_ARM, SINGLE_AGENT_ARM)
    assert set(KNOWN_ARMS) == set(AGENT_ARMS) | {PIPELINE_ARM}
    assert PIPELINE_ARM not in AGENT_ARMS, "the pipeline is not a CLI subprocess arm"


def test_arm_b_is_byte_unchanged_by_arm_a_existing() -> None:
    """`--mcp-config` keeps its position: nothing moved, reordered or dropped.

    `test_arm_b.py::test_the_tool_grants_are_the_whole_server_and_a_whole_shell` slices
    `allowed[: allowed.index("--mcp-config")]` to find where arm B's tool list ends, so with no
    extra dirs the flag has to stay immediately after the `--allowedTools` values (extra
    `--add-dir`s, then `--mcp-config`, then `--model`). That test would catch its absence; this
    one catches it *moving*, which would silently change what that slice contains.
    """
    allowed = ARM_B[ARM_B.index("--allowedTools") + 1 :]
    assert allowed[: allowed.index("--mcp-config")] == ["mcp__lorekeeper", "Bash"]
    assert ARM_B[ARM_B.index("--mcp-config") + 1] == "/tmp/mcp.json"


def test_run_trial_routes_arm_a_to_the_agent_and_never_to_the_pipeline(
    tmp_path: Path,
) -> None:
    """The dispatch itself, because getting it wrong is the expensive failure rather than a wrong cell.

    An arm id the module does not know must not become arm X: it would spend the pipeline's
    money - roughly ten times an agent arm - demand a container, and write under the pipeline's
    own run id (`f"{task.id}-{PIPELINE_ARM}-{trial}"`), colliding with a real pipeline-arm
    directory. So this asserts three things a reading of the code cannot: arm A reaches
    `run_agent_arm` with `mcp_config=None`, arm A never reaches `run_arm_x` at all, and an unknown
    arm is refused before anything is spent.
    """
    from unittest import mock

    from autonomous_agent.harness import abx_harness
    from autonomous_agent.harness.accounting import Metrics
    from autonomous_agent.harness.scoring import Score
    from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK

    seen: dict[str, object] = {}

    def fake_agent_arm(task, worktree, stream, mcp_config, model, timeout_s, **kw):  # type: ignore[no-untyped-def]
        seen["mcp_config"] = mcp_config
        seen["stream"] = Path(stream).name
        return Metrics(wall_clock_s=1.0), "ok", ""

    def fake_arm_x(*a: object, **k: object):  # type: ignore[no-untyped-def]
        raise AssertionError("arm A must never reach the pipeline")

    task, corpus = SAMPLE_TASK, SAMPLE_CORPUS
    with (
        mock.patch.object(abx_harness, "run_agent_arm", fake_agent_arm),
        mock.patch.object(abx_harness, "run_arm_x", fake_arm_x),
        # The dispatcher clones (`make_clone`); it adds no worktree.
        mock.patch.object(abx_harness, "make_clone", lambda *a, **k: None),
        mock.patch.object(abx_harness, "capture_diff", lambda *a, **k: ""),
        mock.patch.object(abx_harness, "touched_services", lambda *a, **k: []),
        mock.patch.object(abx_harness, "score_diff", lambda *a, **k: Score()),
        mock.patch.object(abx_harness, "remove_clone", lambda *a, **k: None),
    ):
        common = {
            "run_dir": tmp_path,
            "corpus": corpus,
            "root": tmp_path,
            "gate": abx_harness.Gate(enabled=False),
            "model": "us.anthropic.claude-opus-5",
            "timeout_s": 60,
        }
        control = abx_harness.run_trial(
            task, NO_LOREKEEPER_ARM, 1, artifacts_dir=tmp_path / "art", **common  # type: ignore[arg-type]
        )
        assert seen["mcp_config"] is None, "arm A was handed an MCP config"
        assert seen["stream"] == "stream-a-1.jsonl", "arm A overwrote another arm's transcript"
        assert control.arm == NO_LOREKEEPER_ARM

        seen.clear()
        abx_harness.run_trial(
            task, SINGLE_AGENT_ARM, 1, artifacts_dir=tmp_path / "art", **common  # type: ignore[arg-type]
        )
        assert seen["mcp_config"] is not None, "arm B lost its Lorekeeper server"
        assert seen["stream"] == "stream-b-1.jsonl"

        with pytest.raises(ValueError, match="unknown arm"):
            abx_harness.run_trial(
                task, "q", 1, artifacts_dir=tmp_path / "art", **common  # type: ignore[arg-type]
            )


def test_summarise_reports_arm_a_without_moving_an_existing_run_s_shape() -> None:
    """An arm nobody aggregates is money spent for nothing.

    `summarise` must emit arm A when it ran: otherwise an arm-A trial is written to
    `trials.jsonl`, paid for, and then absent from the dict that gets printed to stdout, written
    into `trials.json` and quoted in a report, so "arm A ran and cost $2" reads identically to
    "arm A never ran".

    The second half: **a b+x run's keys must not move.** Iterating "the arms present" would drop
    the `x` key from an arm-B-only run, and every consumer of `trials.json` may assume both are
    always there.
    """
    from autonomous_agent.harness.abx_harness import Trial, summarise
    from autonomous_agent.harness.accounting import Metrics

    def t(arm: str) -> Trial:
        return Trial(task_id="t", arm=arm, trial=1, status="ok", metrics=Metrics(wall_clock_s=1.0))

    # additive: arm A appears when it ran
    assert set(summarise([t("a"), t("b"), t("x")])) == {"a", "b", "x"}
    assert summarise([t("a")])["a"]["trials"] == 1
    # and nothing existing moves: both always-present keys are emitted, present or not
    assert set(summarise([t("b"), t("x")])) == {"b", "x"}
    assert set(summarise([t("b")])) == {"b", "x"}
    assert set(summarise([])) == {"b", "x"}
    assert summarise([t("b")])["x"]["trials"] == 0
