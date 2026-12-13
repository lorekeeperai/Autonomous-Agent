"""End-to-end test of the distributed Architect research.

One test, six claims: (1) the four settings, (2) `build_roles` and `research_factory`, (3) `dispatch`
over stand-in
researchers, (4) `overlap` and `render_result`, (5) the trace, the ledger and `status.md`, (6) the prompts and
the docs. The mechanics live in `test_config_distributed_research.py`, `test_research_digest.py`,
`test_research_dispatch.py`, `test_research_role.py`, `test_research_report.py` and
`test_distributed_research_docs.py`; this file holds the summary claim and reuses their fixtures rather than
restating them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from autonomous_agent.config import (
    DEFAULT_DISTRIBUTED_RESEARCH,
    DEFAULT_MAX_CONCURRENT_RESEARCHERS,
    DEFAULT_RESEARCH_RETRIES,
    DEFAULT_RESEARCH_TIMEOUT_S,
    DISTRIBUTED_RESEARCH_ENV,
    MAX_CONCURRENT_RESEARCHERS_ENV,
    RESEARCH_RETRIES_ENV,
    RESEARCH_TIMEOUT_ENV,
    Settings,
    role_family,
)
from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.grounding.research import (
    JOB_DONE,
    JOB_FAILED,
    JOB_NOT_STARTED,
    PHASE_ATTEMPT,
    PHASE_DISPATCH,
    PHASE_DONE,
    PHASE_JOB,
    RESEARCH_KEY,
    RESEARCH_NODE,
    RESEARCH_TOOL,
    ResearchDigest,
    overlap,
    render_result,
)
from autonomous_agent.guardrails.hooks import GuardrailViolation
from autonomous_agent.nodes.terminal import RESEARCH_HEADING
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import load_prompt, research_factory
from autonomous_agent.shared_workspace import SHARED_TOOLS
from tests.unit import test_blast_radius
from tests.unit.test_research_dispatch import Lab, research_events, run, trace_events
from tests.unit.test_research_dispatch import _ledger as _dispatch_ledger
from tests.unit.test_research_report import _section, _status
from tests.unit.test_research_role import HEADING, ROUTE, _build, _eight, _guardrail_of
from tests.unit.test_terminal_nodes import _ledger as _report_ledger

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = ("README.md", "docs/architecture.md", "docs/gotchas.md")
ORDER = "ts-order-service@master::order.service.OrderServiceImpl.getOrderById#1:3f2a1c"
CANCEL = "ts-cancel-service@master::cancel.service.CancelServiceImpl.cancelOrder#1:9b1e00"
PAY = "ts-payment-service@master::payment.service.PaymentServiceImpl.pay#1:77aa00"


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    """Both configuration sources pinned, so the checkout's own `autonomous_agent.toml` decides nothing."""
    return {
        "LOREKEEPER_PYTHON": "/x",
        "AA_CONFIG": str(tmp_path / "absent.toml"),
        "AA_RUNS_DIR": str(tmp_path / "runs"),
        "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        "AA_AUTHORITY_MODEL": "a",
        "AA_IMPLEMENTER_MODEL": "i",
        **extra,
    }


def _digest(query: str, **lists: list[str]) -> ResearchDigest:
    return ResearchDigest(query=query, notes="", **lists)


async def test_exit_criteria_distributed_research(tmp_path: Path) -> None:
    # --- 1. Settings: defaults on / 10 / 1 / 900, env over file, the refusals ---
    defaults = Settings.from_env(_env(tmp_path / "defaults"))
    assert (
        defaults.distributed_research,
        defaults.max_concurrent_researchers,
        defaults.research_retries,
        defaults.research_timeout,
    ) == (True, 10, 1, 900), "criterion 1: the four defaults"
    assert (
        DEFAULT_DISTRIBUTED_RESEARCH,
        DEFAULT_MAX_CONCURRENT_RESEARCHERS,
        DEFAULT_RESEARCH_RETRIES,
        DEFAULT_RESEARCH_TIMEOUT_S,
    ) == (True, 10, 1, 900), "criterion 1: the constants are the documented defaults"
    cfg = tmp_path / "research.toml"
    cfg.write_text(
        'lorekeeper_python = "/x"\ndistributed_research = false\nmax_concurrent_researchers = 2\n'
        "research_retries = 3\nresearch_timeout = 30\n",
        encoding="utf-8",
    )
    from_file = Settings.from_env(_env(tmp_path / "file", AA_CONFIG=str(cfg)))
    assert (
        from_file.distributed_research,
        from_file.max_concurrent_researchers,
        from_file.research_retries,
        from_file.research_timeout,
    ) == (False, 2, 3, 30), "criterion 1: the config file is read"
    overridden = Settings.from_env(
        _env(
            tmp_path / "env",
            AA_CONFIG=str(cfg),
            **{
                DISTRIBUTED_RESEARCH_ENV: "true",
                MAX_CONCURRENT_RESEARCHERS_ENV: "7",
                RESEARCH_RETRIES_ENV: "0",
                RESEARCH_TIMEOUT_ENV: "120",
            },
        )
    )
    assert (
        overridden.distributed_research,
        overridden.max_concurrent_researchers,
        overridden.research_retries,
        overridden.research_timeout,
    ) == (True, 7, 0, 120), "criterion 1: the environment wins over the file"
    for variable, bad in (
        (MAX_CONCURRENT_RESEARCHERS_ENV, "0"),
        (RESEARCH_RETRIES_ENV, "-1"),
        (RESEARCH_TIMEOUT_ENV, "0"),
        (DISTRIBUTED_RESEARCH_ENV, "treu"),
    ):
        with pytest.raises(ValueError, match=variable):
            Settings.from_env(_env(tmp_path / "bad", **{variable: bad}))
    cfg.write_text(
        'lorekeeper_python = "/x"\nmax_concurrent_researchers = true\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="max_concurrent_researchers in the config file"):
        Settings.from_env(_env(tmp_path / "bool", AA_CONFIG=str(cfg)))

    # --- 2. build_roles on/off, and the researcher ---------------------------------------------------
    on = _build(tmp_path / "on", switch="1", implement_code=True)
    architect = on.roles.architect_design
    assert RESEARCH_TOOL in architect.tool_registry.registry, "criterion 2: the tool is registered"
    guard = _guardrail_of(architect)
    guard.check_tool_name(RESEARCH_TOOL)
    assert RESEARCH_TOOL in guard.read_only_tools, "criterion 2: path-exempt (an authority role)"
    # A query naming a path is a question, not an access: the exemption is what lets it through.
    guard.check_call(RESEARCH_TOOL, {"queries": ["What reaches ts-order-service/src/A.java?"]})
    assert on.roles.integration is not None, "criterion 2: an implementing build has an Executer"
    # The Business Agent dispatches too; the
    # roles that never research are the Developer and the Executer.
    for other in (on.roles.developer, on.roles.integration):
        assert (
            RESEARCH_TOOL not in other.tool_registry.registry
        ), "criterion 2: the Developer and the Executer never research"
        with pytest.raises(GuardrailViolation, match="not permitted"):
            _guardrail_of(other).check_tool_name(RESEARCH_TOOL)
    off = _build(tmp_path / "off", switch="0", implement_code=True)
    plain = off.roles.architect_design
    # Plus the three shared tools, which do not move with this switch - every authoring role holds
    # them (`tests/unit/test_roles.py`).
    assert set(plain.tool_registry.registry) == set(LOREKEEPER_READ_TOOLS) | set(
        SHARED_TOOLS
    ), "criterion 2: off, the Architect holds exactly the eight read tools and the shared three"
    assert plain.system_prompt == factory._authoring_prompt(
        "architect_design", toolchain=factory.MAVEN
    ), "criterion 2: off, the Architect's prompt is byte-identical to the composed role prompt"
    assert HEADING not in plain.system_prompt
    assert set(architect.tool_registry.registry) == (
        set(LOREKEEPER_READ_TOOLS) | set(SHARED_TOOLS) | {RESEARCH_TOOL}
    )
    assert architect.system_prompt == factory._authoring_prompt(
        "architect_design", between=factory._architect_research_section(), toolchain=factory.MAVEN
    ), "criterion 2: on, the section sits between the role file and the guidance"
    # Rendered: the `{{shape_*}}` placeholders filled.
    assert plain.system_prompt == factory.fill_shape_limits(
        load_prompt("architect_design")
    ) + "\n\n" + factory.guidance_section(
        # The guidance reproduces the fallback that names the run's toolchain.
        "architect_design",
        steering=factory.fallback_guidelines("architect_design", factory.MAVEN),
    ), "criterion 2: off, the composition is the role file then the guidance, byte for byte"
    build = research_factory(
        on.settings,
        family="architect_design",
        prompt="architect_research",
        lorekeeper_tools=_eight(),
        ledger=on.ledger,
    )
    researcher = build(1, 1)
    assert set(researcher.tool_registry.registry) == set(
        LOREKEEPER_READ_TOOLS
    ), "criterion 2: a researcher holds exactly the eight Lorekeeper read tools"
    assert (
        researcher._default_structured_output_model is ResearchDigest
    ), "criterion 2: the forced output"
    researcher_guard = _guardrail_of(researcher)
    researcher_guard.check_tool_name("ResearchDigest")
    for refused in ("file_editor", "bash", RESEARCH_TOOL):
        with pytest.raises(GuardrailViolation, match="not permitted"):
            researcher_guard.check_tool_name(refused)
    assert role_family(researcher.name) == "architect_design", "criterion 2: the label folds"
    assert build(1, 2) is not researcher and build(1, 2).model is not researcher.model

    # --- 3. dispatch over stand-in researchers: cap, retry, fail-and-stop, timeout, usage ---------------
    _, ledger = _dispatch_ledger(tmp_path / "dispatch")
    seven = [f"What reaches component {i} upstream?" for i in range(1, 8)]
    lab = Lab(fails_first={2: 1}, usage={2: {"inputTokens": 10, "outputTokens": 5}})
    capped = await run(lab, ledger, seven, cap=3, retries=1, dispatch_number=1)
    assert lab.peak() <= 3, f"criterion 3: at most three in flight, saw {lab.peak()}"
    assert [job.status for job in capped.jobs] == [
        JOB_DONE
    ] * 7, "criterion 3: every job an outcome"
    retried = capped.jobs[1]
    assert (
        retried.attempts == 2 and (2, 1) in lab.built and (2, 2) in lab.built
    ), "criterion 3: a job that fails once is re-run as a fresh researcher and recorded done"
    assert retried.usage == {
        "inputTokens": 20,
        "outputTokens": 10,
    }, "criterion 3: the usage of the failed attempt is reported beside the successful one"
    boom = RuntimeError("Lorekeeper returned no component by that name")
    stopping = Lab(raises={2: boom}, steps={1: 30})
    five = [f"Trace service {i} upstream" for i in range(1, 6)]
    stopped = await run(stopping, ledger, five, cap=1, retries=1, dispatch_number=2)
    failed = stopped.jobs[1]
    assert (
        failed.status == JOB_FAILED and failed.attempts == 2
    ), "criterion 3: failed after the retry"
    assert failed.query == five[1] and "no component by that name" in (
        failed.why or ""
    ), "criterion 3: the failed job carries its query and reason verbatim"
    assert stopped.stopped and stopped.stopped_after == 2, "criterion 3: the dispatch stopped"
    assert [job.status for job in stopped.jobs[2:]] == [JOB_NOT_STARTED] * 3
    assert all(
        job.why == "dispatch stopped after job 2 failed" for job in stopped.jobs[2:]
    ), "criterion 3: the later jobs name the stop"
    assert stopped.jobs[0].status == JOB_DONE, "criterion 3: the running job finished"
    hanging = Lab(hangs={1})
    timed_out = await run(hanging, None, ["Trace pay() upstream"], cap=1, retries=1, timeout=0.01)
    assert timed_out.jobs[0].status == JOB_FAILED and timed_out.jobs[0].attempts == 2
    assert (timed_out.jobs[0].why or "").startswith("timed out after"), "criterion 3: timed out"

    # --- 4. overlap and render_result -----------------------------------------------------------------
    shared = overlap(
        [
            (
                1,
                _digest(
                    "q1",
                    components=[ORDER],
                    services=["ts-order-service", "ts-common"],
                    files=["a/Order.java"],
                    shared_resources=["OrderStatus"],
                ),
            ),
            (
                2,
                _digest(
                    "q2",
                    components=[CANCEL],
                    services=["ts-cancel-service", "ts-common"],
                    files=["b/Cancel.java", "c/Shared.java"],
                    shared_resources=["OrderStatus"],
                ),
            ),
            (
                3,
                _digest(
                    "q3",
                    components=[ORDER, PAY],
                    services=["ts-payment-service", "ts-common"],
                    files=["c/Shared.java"],
                    shared_resources=["PaymentToken"],
                ),
            ),
        ]
    )
    assert shared.components == {ORDER: [1, 3]}, "criterion 4: the component two jobs share"
    assert shared.services == {"ts-common": [1, 2, 3]}, "criterion 4: the service three jobs share"
    assert shared.files == {"c/Shared.java": [2, 3]}, "criterion 4: the file two jobs share"
    assert shared.shared_resources == {"OrderStatus": [1, 2]}, "criterion 4: the resource two share"
    rendered = json.loads(render_result(stopped))
    assert {"jobs", "overlap", "stopped", "instructions"} <= set(rendered), "criterion 4: the keys"
    assert rendered["stopped"] is True and "not-started" in rendered["instructions"]
    assert [job["status"] for job in rendered["jobs"]] == [job.status for job in stopped.jobs]

    # --- 5. the trace, the ledger, status.md ------------------------------------------------------------
    phases = {event["phase"] for event in research_events(ledger)}
    assert phases == {
        PHASE_DISPATCH,
        PHASE_ATTEMPT,
        PHASE_JOB,
        PHASE_DONE,
    }, "criterion 5: four phases"
    assert not [
        e
        for e in trace_events(ledger)
        if e.get("node") == RESEARCH_NODE and e.get("phase") == "exit"
    ]
    opened = research_events(ledger, PHASE_DISPATCH)
    assert {"dispatch", "jobs", "cap", "retries", "timeout_s", "queries"} <= set(opened[0])
    job_events = research_events(ledger, PHASE_JOB)
    assert len(job_events) == 12 and {"status", "attempts", "elapsed_s", "query"} <= set(
        job_events[0]
    )
    closed = research_events(ledger, PHASE_DONE)
    assert {"done", "failed", "not_started", "stopped", "overlap", "elapsed_s"} <= set(closed[-1])
    assert closed[-1]["stopped"] is True and closed[-1]["failed"] == 1
    assert isinstance(ledger[RESEARCH_KEY], list) and len(ledger[RESEARCH_KEY]) == 2
    report_ledger = _report_ledger(tmp_path / "report")
    report_ledger[RESEARCH_KEY] = list(ledger[RESEARCH_KEY])
    status = await _status(report_ledger)
    section = _section(status, RESEARCH_HEADING)
    assert "**Dispatches:** 2" in section and "**jobs:** 12" in section, "criterion 5: the counts"
    assert "done 8" in section and "failed 1" in section and "not-started 3" in section
    assert "cap 3, 1" in section or "cap 3" in section, "criterion 5: the cap applied"
    assert (
        five[1] in section and "no component by that name" in section
    ), "criterion 5: the failed job's query and reason"
    assert "Nothing here is verified" in section, "criterion 5: the unverified sentence"
    bare = _report_ledger(tmp_path / "bare")
    assert "**not recorded**" in _section(
        await _status(bare), RESEARCH_HEADING
    ), "criterion 5: without the key the section says so"

    # --- 6. the prompts and the docs ---------------------------------------------------------------------
    prompt_section = architect.system_prompt.split(HEADING, 1)[1].split(
        "# Authoring guidance for", 1
    )[0]
    assert (
        f"`{RESEARCH_TOOL}`" in prompt_section and "`overlap`" in prompt_section
    ), "criterion 6: the Architect's section names the tool and the overlap rule"
    assert (
        "do not" in prompt_section.lower() and "`trace_dependencies`" in prompt_section
    ), "criterion 6: the section is a rule against tracing several components directly"
    assert architect.system_prompt.index(HEADING) < architect.system_prompt.index(
        "# Authoring guidance for"
    ), "criterion 6: the section sits before the guidance, beside the step"
    assert f"`{RESEARCH_TOOL}`" in test_blast_radius._section(
        load_prompt("architect_design")
    ), "criterion 6: the blast-radius step itself points at the tool"
    test_blast_radius.test_the_step_is_concise()
    researcher_prompt = load_prompt("architect_research")
    cited = {
        name
        for name in re.findall(r"`([a-z_]+)`", researcher_prompt)
        if name in LOREKEEPER_READ_TOOLS
    }
    assert cited == set(
        ROUTE
    ), f"criterion 6: the researcher prompt names the four tools, saw {cited}"
    for name in OPERATOR_DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert DISTRIBUTED_RESEARCH_ENV in text, f"criterion 6: {name} names the switch"
