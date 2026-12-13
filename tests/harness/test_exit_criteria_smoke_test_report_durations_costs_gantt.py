"""The smoke-test report: durations, price-list costs, gantt.

Three claims and their documentation, verified in one test with numbered groups: (1) durations
fold into hours with no leading zero (`wall_clock_text`, and the smoke-test report that prints it); (2) every
arm's row carries a Bedrock-priced cost and the rate card's source — the Price List Query API when a client
answers, the static table when none does — and the two fields round-trip through the journal; (3) the flow
document holds one mermaid gantt per arm, each with the init directive, the date format that survives
midnight, the sections and a colour legend; (4) the operator's document names the price-list call.

Every figure is synthetic — a fake pricing client, a `tmp_path` run directory — never a recorded run.
"""

from __future__ import annotations

from pathlib import Path

from botocore.exceptions import NoCredentialsError  # type: ignore[import-untyped]

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_flow import GANTT_INIT, collect, render
from autonomous_agent.harness.abx_harness import Trial, record_bedrock_cost
from autonomous_agent.harness.accounting import (
    STATIC_TABLE_SOURCE,
    Metrics,
    ModelUsage,
    Usage,
    clear_installed_rate_cards,
)
from autonomous_agent.harness.durations import wall_clock_text
from tests.harness.test_abx_flow_gantt import SWATCHES, _gantts, _legends, _synthetic_run
from tests.harness.test_bedrock_pricing_api import (
    FABLE,
    FABLE_SERVICENAME,
    REGION,
    FakePricingClient,
    _fable_per_1k,
)
from tests.harness.test_wall_clock_format import _smoke_report, _smoke_trial

ROOT = Path(__file__).resolve().parents[2]


def _usage() -> Usage:
    usage = Usage(input_tokens=1_000_000, output_tokens=20_000, cache_read_tokens=500_000)
    usage.models = [
        ModelUsage(
            model_id=FABLE,
            input_tokens=1_000_000,
            output_tokens=20_000,
            cache_read_tokens=500_000,
            cache_creation_tokens=0,
        )
    ]
    return usage


def _trial(arm: str) -> Trial:
    return Trial(task_id="t", arm=arm, trial=1, status="ok", metrics=Metrics(usage=_usage()))


def test_exit_criteria_smoke_test_report_durations_costs_gantt(tmp_path: Path) -> None:
    # --- 1. durations fold into hours, and the report prints them ---------------------------------
    assert wall_clock_text(23698.7) == "6:34:59 (23,699 s)"
    assert wall_clock_text(5690) == "1:34:50 (5,690 s)"
    assert wall_clock_text(3599.4) == "59:59 (3,599 s)"
    assert wall_clock_text(3600) == "1:00:00 (3,600 s)"
    report = _smoke_report(tmp_path / "report", {"x": _smoke_trial("x", 23698.7)})
    assert (
        "6:34:59 (23,699 s)" in report
    ), "criterion 1: the smoke-test report prints the folded hours"
    assert "394:59" not in report

    # --- 2. a Bedrock-priced cost and its source on every arm, API first, static table as the fallback
    clear_installed_rate_cards()
    try:
        client = FakePricingClient(_fable_per_1k())
        installed = abx_benchmark.install_price_list_rates(
            [FABLE], REGION, client_factory=lambda: client, cache_dir=tmp_path / "cache"
        )
        assert client.calls == 1 and installed[FABLE]["source"].startswith("price-list-api")
        assert FABLE_SERVICENAME in {f["Value"] for f in client.filters}
        rows = {arm: _trial(arm) for arm in ("a", "b", "x")}
        for t in rows.values():
            record_bedrock_cost(t)
            assert t.bedrock_cost_usd is not None and t.bedrock_cost_usd > 0, t.arm
            assert t.pricing_source.startswith("price-list-api"), t.arm
            back = Trial.from_dict(t.as_dict())
            assert (back.bedrock_cost_usd, back.pricing_source) == (
                t.bedrock_cost_usd,
                t.pricing_source,
            ), "criterion 2: the two fields round-trip through the journal"
        api_cost = rows["x"].bedrock_cost_usd
        clear_installed_rate_cards()
        refused = FakePricingClient(raises=NoCredentialsError())
        fallback = abx_benchmark.install_price_list_rates(
            [FABLE], REGION, client_factory=lambda: refused, cache_dir=tmp_path / "cache-none"
        )
        assert fallback[FABLE]["source"] == STATIC_TABLE_SOURCE
        static = _trial("x")
        record_bedrock_cost(static)
        assert static.bedrock_cost_usd is not None and static.pricing_source == STATIC_TABLE_SOURCE
        assert (
            api_cost is not None and abs(static.bedrock_cost_usd - api_cost) < 1e-6
        ), "criterion 2: Fable 5.1's fake per-1K column equals the static table, so the two agree"
    finally:
        clear_installed_rate_cards()

    # --- 3. one gantt per arm with the directive, the format, the sections and a legend ------------
    text = render(collect(_synthetic_run(tmp_path / "flow")))
    gantts = _gantts(text)
    assert len(gantts) == 3, "criterion 3: one gantt per arm"
    for g in gantts:
        assert g.startswith(GANTT_INIT + "\ngantt\n")
        assert "    dateFormat YYYY-MM-DD HH:mm" in g and "    axisFormat %H:%M" in g
    assert all(
        f"    section {s}\n" in gantts[2] for s in ("Roles", "Research", "P0 chain", "P1/P2 waves")
    )
    assert all(f"    section {s}\n" in gantts[0] for s in ("Session", "Activity", "Gate"))
    legends = _legends(text)
    assert len(legends) == 3 and all(all(sw in lg for sw in SWATCHES) for lg in legends)

    # --- 4. the operator's document names the price-list call ------------------------------------
    body = (ROOT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    assert "pricing:GetProducts" in body, "criterion 4: docs/gotchas.md does not name it"
