"""Exit-criteria test for the blast-radius rule of arm B.

One test, four numbered assertion groups:

1. `BLAST_RADIUS_RULE` is the product's mandatory step re-stated for one agent;
2. `run_agent_arm` sends arm B `GROUNDED_ARM_SYSTEM_PROMPT` and arm A nothing;
3. arm X's preamble is the Lorekeeper-first rule alone, and the product's two role prompts carry
   the step themselves;
4. `BLAST_RADIUS_DEVIATION` is dated and recorded by every entry point before its run-meta write.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    ARM_A_SYSTEM_PROMPT,
    ARM_B_SYSTEM_PROMPT,
    BLAST_RADIUS_DEVIATION,
    BLAST_RADIUS_RULE,
    GROUNDED_ARM_SYSTEM_PROMPT,
    LOREKEEPER_FIRST_DEVIATION,
    LOREKEEPER_FIRST_RULE,
)
from autonomous_agent.harness.task import Task
from autonomous_agent.roles.factory import load_prompt
from tests.harness.arm_x_pipeline_support import (  # noqa: F401 - a fixture
    _one_arm_x,
    stubbed_pipeline,
)

CLOSING = "You may change any existing code. You may not leave what depends on it broken."


def _main_body(module: Any) -> str:
    tree = ast.parse(inspect.getsource(module))
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    return ast.unparse(main)


def test_exit_criteria_arm_b_blast_radius(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stubbed_pipeline: Any  # noqa: F811
) -> None:
    # --- 1. The rule is the mandatory step for one agent ---------------------------------------
    words = len(BLAST_RADIUS_RULE.split())
    assert 100 <= words <= 220, f"criterion 1: the rule must stay concise, got {words} words"
    for needle in ("trace_dependencies", "find_call_chain", "get_file_components", "final message"):
        assert needle in BLAST_RADIUS_RULE, f"criterion 1: the rule must name {needle!r}"
    assert BLAST_RADIUS_RULE.rstrip().endswith(CLOSING), "criterion 1: the closing sentence"
    assert "read-only" not in BLAST_RADIUS_RULE.lower(), "criterion 1: the removed rule stays gone"

    # --- 2. Arm B is sent the composed prompt; arm A nothing -----------------------------------
    seen: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        seen.append(list(argv))
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    # The arm launches in a container; the runtime, the trial's credentials, the store key and
    # the store identity are injected so nothing here reaches a daemon or a credential chain.
    contained: dict[str, Any] = {
        "runtime": "docker",
        "credentials": {"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret"},
        "env": {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket"},
        "store_credentials": {
            "LOREKEEPER_AWS_ACCESS_KEY_ID": "ASIASTOREEXAMPLE",
            "LOREKEEPER_AWS_SECRET_ACCESS_KEY": "store-secret",
        },
    }
    with pytest.MonkeyPatch.context() as scoped:
        scoped.setattr(abx_harness.subprocess, "run", fake_run)
        abx_harness.run_agent_arm(
            task, tmp_path, tmp_path / "b.jsonl", tmp_path / "mcp.json", "m", 5, **contained
        )
        abx_harness.run_agent_arm(task, tmp_path, tmp_path / "a.jsonl", None, "m", 5, **contained)
    b_argv, a_argv = seen
    sent = b_argv[b_argv.index("--append-system-prompt") + 1]
    # The composed prompt leads the value and the test-repair rule follows it; arm A carries that
    # rule alone - told nothing about Lorekeeper.
    assert sent.startswith(
        GROUNDED_ARM_SYSTEM_PROMPT
    ), "criterion 2: arm B receives the composed prompt"
    assert sent == ARM_B_SYSTEM_PROMPT, "criterion 2"
    assert sent.startswith(LOREKEEPER_FIRST_RULE) and BLAST_RADIUS_RULE in sent, "criterion 2"
    assert (
        a_argv[a_argv.index("--append-system-prompt") + 1] == ARM_A_SYSTEM_PROMPT
    ), "criterion 2: arm A is told nothing about Lorekeeper (the test-repair rule alone, 28/09/2026)"
    joined = " ".join(a_argv)
    assert LOREKEEPER_FIRST_RULE not in joined and BLAST_RADIUS_RULE not in joined, "criterion 2"

    # --- 3. Arm X: the Lorekeeper-first preamble alone; the product's prompts carry the step ----
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    x_dir = tmp_path / "x"
    x_dir.mkdir()
    _one_arm_x(x_dir, stubbed_pipeline, require_sandbox=False)
    preamble = stubbed_pipeline.build_roles[-1]["system_prompt_preamble"]
    assert preamble == LOREKEEPER_FIRST_RULE, "criterion 3: arm X's preamble is unchanged"
    for role in ("architect_design", "developer"):
        assert "## Blast radius — a mandatory step" in load_prompt(
            role
        ), f"criterion 3: the product's {role} prompt carries the step itself"

    # --- 4. The deviation is dated and recorded by every entry point ---------------------------
    assert "19/09/2026" in BLAST_RADIUS_DEVIATION, "criterion 4: dated"
    assert "not comparable" in BLAST_RADIUS_DEVIATION, "criterion 4: the bound is stated"
    smoke = abx_benchmark._deviations_for(
        arms=("a", "b", "x"),
        scheduling="concurrent",
        layout="mono",
        no_sandbox=False,
        skip_maven=False,
        dry_run=False,
    )
    i = smoke.index(BLAST_RADIUS_DEVIATION)
    assert (
        smoke[i - 1] == LOREKEEPER_FIRST_DEVIATION and i < len(smoke) - 1
    ), "criterion 4: after the Lorekeeper-first sentence, before the scheduling sentence"
    for module in (abx_harness,):
        body = _main_body(module)
        assert "BLAST_RADIUS_DEVIATION" in body, f"criterion 4: {module.__name__}.main records it"
        assert body.index("BLAST_RADIUS_DEVIATION") < body.index(
            "write_run_meta("
        ), f"criterion 4: {module.__name__} records it before its run-meta write"
