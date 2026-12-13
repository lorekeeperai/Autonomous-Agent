"""End-to-end test of the design backlog: the flow from Architect to Developers.

One test, eight claims:
(1) the two renderings, (2) `ready`, (3) `design_gate` on accept, (4) the dispatcher over seven stand-in
stories with a cap of five and a story that fails three times, (5) `task_gate` on both paths, (6) `status.md`
and a `PARTIAL_FAN_OUT` `HALT.md`, (7) the three settings, (8) the four documents. The mechanics live in
`test_design_backlog.py`, `test_design_gate_backlog.py`, `test_dev_pool_node.py`, `test_design_backlog_report.py`
and `test_config.py`; this file holds the summary claim and reuses their fixtures rather than restating them.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.config import Settings
from autonomous_agent.contracts import Unfinished
from autonomous_agent.ledger import read_trace, write_artifact
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.delivery import DELIVERY_KEY, delivery_schedule
from autonomous_agent.nodes.design_backlog import (
    DESIGN_BACKLOG_DOCUMENT,
    DESIGN_BACKLOG_KEY,
    DESIGN_TASKS_DIR,
    DONE,
    ERROR,
    NOT_STARTED,
    design_backlog,
    ready,
    render_design_backlog,
    render_design_task,
    set_status,
)
from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate
from autonomous_agent.nodes.dev_pool import DevPool
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import (
    DESIGN_BACKLOG_HEADING,
    HALT_REASON_KEY,
    PARTIAL_FAN_OUT,
    build_run_report,
    halt_body,
)
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_design_gate_backlog import RUN_ID, _subject
from tests.unit.test_design_gate_backlog import _ledger as _design_gate_ledger
from tests.unit.test_dev_pool_node import (
    Pool,
    _settings_retrying,
    fan_out_of,
    node_input,
    only_result,
    plan_for,
    writes,
)
from tests.unit.test_dev_pool_node import (
    _ledger as _pool_ledger,
)
from tests.unit.test_task_gate import _ledger as _gate_ledger
from tests.unit.test_task_gate import _write, implementation, plan, task
from tests.unit.test_terminal_nodes import _ledger as _report_ledger
from tests.unit.test_terminal_nodes import _req_gate

ROOT = Path(__file__).resolve().parents[2]
SETTING_ENV = ("AA_FAN_OUT_DEVELOPERS", "AA_MAX_CONCURRENT_DEVELOPERS", "AA_DEVELOPER_RETRIES")
NINE_COLUMNS = (
    "| ID | Task | Description | Priority | Dependencies | Effort | Status | Date | Comment |"
)
TEMPLATE_HEADINGS = (
    "## Goal",
    "## Depends-On",
    "## Context",
    "## Steps",
    "## Files",
    "## Log",
)


def _now() -> str:
    return "22/09/2026 16:00"


async def test_exit_criteria_design_backlog(tmp_path: Path) -> None:
    # (1) a Design whose stories carry priorities renders the nine-column table, one row per story in
    # schedule order, dependencies struck through once done, one task file per story with the headings.
    p0 = story_of("S1").model_copy(update={"priority": "P0", "effort": "~1h"})
    dependent = story_of("S2", depends_on=["S1"]).model_copy(update={"priority": "P1"})
    design = design_of(dependent, p0)
    backlog = design_backlog(design, delivery_schedule(design), now=_now)
    table = render_design_backlog(backlog, run_id="r1")
    assert NINE_COLUMNS in table
    rows = [line for line in table.splitlines() if line.startswith("| S")]
    assert [row.split(" | ")[0].lstrip("| ") for row in rows] == ["S1", "S2"], "schedule order"
    assert "| S2 | [S2](design_tasks/S2.md) | S2 | P1 | S1 |" in table
    done_first = set_status(backlog, "S1", DONE, note="built", now=_now)
    assert "| S2 | [S2](design_tasks/S2.md) | S2 | P1 | ~~S1~~ |" in render_design_backlog(
        done_first, run_id="r1"
    )
    for item in design.stories:
        text = render_design_task(backlog, item, design.blast_radius.impacts)
        assert all(f"\n{heading}\n" in text for heading in TEMPLATE_HEADINGS), item.id

    # (2) `ready` offers only not-started rows whose dependencies are done and, while a P0 is open, P0 only.
    assert ready(backlog) == ["S1"], "S2 waits on S1, and S1 is the open P0"
    assert ready(done_first) == ["S2"]
    gated = design_backlog(
        design_of(story_of("S1"), story_of("S3").model_copy(update={"priority": "P0"})),
        None,
        now=_now,
    )
    assert ready(gated) == ["S3"], "an open P0 hides the P1 row that depends on nothing"

    # (3) `design_gate` on accept writes both artifacts, the ledger key and the trace event.
    gate_led = _design_gate_ledger(tmp_path / "gate")
    accepted = await build_design_gate(gate_led).invoke_async(
        _subject().model_dump_json(), gate_led
    )
    gate_dir = Path(gate_led["run_dir"])
    assert (
        (gate_dir / DESIGN_BACKLOG_DOCUMENT)
        .read_text(encoding="utf-8")
        .startswith(f"# Design backlog — run `{RUN_ID}`")
    )
    assert sorted(p.name for p in (gate_dir / DESIGN_TASKS_DIR).iterdir()) == [
        "S-1.md",
        "S-2.md",
        "S-3.md",
    ]
    assert DESIGN_BACKLOG_KEY in gate_led
    recorded = [
        e
        for e in read_trace(gate_led)
        if e["node"] == "design_gate" and e["phase"] == "design_backlog"
    ]
    assert len(recorded) == 1 and recorded[0]["tasks"] == 3
    # The accept payload is a hand-off note; the design is on the ledger.
    payload = payload_of(accepted.results["design_gate"])
    assert HALT_REASON_KEY not in payload and "# Hand-off from design_gate" in payload
    assert DESIGN_KEY in gate_led and DELIVERY_KEY in gate_led and REQUIREMENTS_KEY in gate_led

    # (4a) seven stand-in stories, cap 5: never more than five in flight; a dependent starts the moment its
    # dependency's plan lands; two stories writing under one path run one after the other.
    names = [f"S{i}" for i in range(1, 8)]
    seven = [
        writes(story_of("S1"), "src/S1"),
        writes(story_of("S2"), "src/S2"),
        writes(story_of("S3"), "src/shared"),
        writes(story_of("S4"), "src/shared"),
        writes(story_of("S5"), "src/S5"),
        writes(story_of("S6"), "src/S6"),
        writes(story_of("S7", depends_on=["S1"]), "src/S7"),
    ]
    pool = Pool(plans={sid: plan_for(sid) for sid in names}, steps={"S1": 1, "S2": 12})
    scheduled = await DevPool(pool, None, settings=_settings_retrying(2, cap=5)).invoke_async(
        node_input(design_of(*seven))
    )
    assert pool.peak() == 5, pool.order()
    order = pool.order()
    assert order.index("exit:S1") < order.index("enter:S7") < order.index("exit:S2")
    assert pool.together("S2", "S7"), "the dependent ran beside the unrelated long story"
    assert not pool.together("S3", "S4"), "one path, one child at a time"
    assert fan_out_of(scheduled)["complete"] is True
    assert sorted(fan_out_of(scheduled)["produced"]) == names

    # (4b) a failing child is re-run exactly twice more, its row reads `error` after the third failure, no
    # new child starts, the record carries failed/attempts/stopped, and the document on disk says so.
    pool_led = _pool_ledger(tmp_path / "pool")
    failing = Pool(
        plans={"S2": plan_for("S2"), "S3": plan_for("S3")},
        fails_first={"S1": 3},
        steps={"S1": 1, "S2": 40, "S3": 1},
    )
    stop_design = design_of(
        writes(story_of("S1"), "src/s1"),
        writes(story_of("S2"), "src/s2"),
        writes(story_of("S3", depends_on=["S2"]), "src/s3"),
    )
    stopped = await DevPool(failing, pool_led, settings=_settings_retrying(2)).invoke_async(
        node_input(stop_design)
    )
    record = fan_out_of(stopped)
    assert failing.built.count("S1") == 3, "one attempt, then exactly two more"
    assert "S3" not in failing.built, "no new child after the last failure"
    assert record["failed"] == ["S1"] and record["attempts"] == {"S1": 3, "S2": 1}
    assert record["stopped"] is True and record["complete"] is False
    statuses = {row["id"]: row["status"] for row in pool_led[DESIGN_BACKLOG_KEY]["rows"]}
    assert statuses == {"S1": ERROR, "S2": DONE, "S3": NOT_STARTED}
    pool_dir = Path(pool_led["run_dir"])
    on_disk = (pool_dir / DESIGN_BACKLOG_DOCUMENT).read_text(encoding="utf-8")
    assert "| error |" in on_disk and "| done |" in on_disk and "| not-started |" in on_disk
    s1_log = (pool_dir / DESIGN_TASKS_DIR / "S1.md").read_text(encoding="utf-8").split("## Log")[1]
    assert "attempt 1 of 3 failed" in s1_log and "attempt 2 of 3 failed" in s1_log
    assert "— error — " in s1_log
    assert all(" — " in line for line in s1_log.strip().splitlines()), "every log line is dated"

    # (5) `task_gate` refuses that run under PARTIAL_FAN_OUT naming the story and its three attempts …
    pool_led["requirement_ids"] = ["R-1"]
    pool_led["story_ids"] = ["S1", "S2", "S3"]
    refused = build_task_gate(pool_led, _settings_retrying(2)).func(only_result(stopped), pool_led)
    assert refused[HALT_REASON_KEY] == PARTIAL_FAN_OUT
    assert "`S1` (3 attempts)" in refused["detail"]
    assert "no new Developer was started" in refused["detail"]
    # … and on a single-Developer run fills the statuses from the delivery account.
    single_led, single_settings = _gate_ledger(
        tmp_path / "single", implement_code=True, story_ids=["S1", "S2"]
    )
    single_design = design_of(story_of("S1"), story_of("S2"))
    write_artifact(single_led, "design.json", single_design.model_dump_json(indent=2))
    schedule = delivery_schedule(single_design)
    single_led[DELIVERY_KEY] = schedule.as_dict()
    single_led[DESIGN_BACKLOG_KEY] = design_backlog(single_design, schedule, now=_now).as_dict()
    _write(Path(single_led["workspace"]), "src/a.py", "tests/test_a.py")
    subject = plan(
        task("T-1", stories=["S1"], done=True),
        task("T-2", stories=["S2"]),
        implementation=implementation(files_added=["src/a.py"]),
        unfinished=[Unfinished(story_id="S2", reason="waits on the schema")],
    )
    await build_task_gate(single_led, single_settings).invoke_async(
        subject.model_dump_json(), single_led
    )
    single_rows = {row["id"]: row for row in single_led[DESIGN_BACKLOG_KEY]["rows"]}
    assert single_rows["S1"]["status"] == DONE
    # The account's `not built` is the row's `not-built`.
    assert single_rows["S2"]["status"] == "not-built"
    assert "waits on the schema" in single_rows["S2"]["comment"]
    assert "| done |" in (Path(single_led["run_dir"]) / DESIGN_BACKLOG_DOCUMENT).read_text()

    # (6) `status.md` carries `## Design backlog` and a PARTIAL_FAN_OUT `HALT.md` carries the summary.
    report_led = _report_ledger(tmp_path / "report")
    _req_gate(report_led, "R-1")
    report_led[DESIGN_BACKLOG_KEY] = pool_led[DESIGN_BACKLOG_KEY]
    await build_run_report(report_led).invoke_async("{}", report_led)
    status = (Path(report_led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    section = status.split(DESIGN_BACKLOG_HEADING, 1)[1].split("\n## ", 1)[0]
    assert "done 1" in section and "error 1" in section and "not-started 1" in section
    assert "`S1`" in section and "failed after 3 attempts" in section
    halt = halt_body(report_led, PARTIAL_FAN_OUT, "the dispatcher stopped")
    assert DESIGN_BACKLOG_HEADING in halt and "`S1`" in halt and "failed after 3 attempts" in halt

    # (7) `Settings` resolves the three with no environment, and each from its variable.
    defaults = Settings.from_env({"LOREKEEPER_PYTHON": "/x"})
    assert defaults.fan_out_developers is True
    assert defaults.max_concurrent_developers == 10
    assert defaults.developer_retries == 2
    configured = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_FAN_OUT_DEVELOPERS": "false",
            "AA_MAX_CONCURRENT_DEVELOPERS": "3",
            "AA_DEVELOPER_RETRIES": "0",
        }
    )
    assert configured.fan_out_developers is False
    assert configured.max_concurrent_developers == 3
    assert configured.developer_retries == 0

    # (8) README, docs/architecture.md, docs/gotchas.md and docs/operator-guide.md carry the three setting names.
    for document in (
        "README.md",
        "docs/architecture.md",
        "docs/gotchas.md",
        "docs/operator-guide.md",
    ):
        text = (ROOT / document).read_text(encoding="utf-8")
        for name in SETTING_ENV:
            assert name in text, (document, name)

    # (9) The status vocabulary has a fifth member, `not-built`, between `done` and `error`, and the
    # legend names it.
    from autonomous_agent.nodes.design_backlog import STATUSES

    assert STATUSES == ("not-started", "started", "done", "not-built", "error")
    assert "`not-started → started → done | not-built | error`" in table
