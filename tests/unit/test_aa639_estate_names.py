"""A host-readable listing of the estate's repository names.

On the local multirepo layout the harness names the estate by its in-container path, which the
host-side design gate cannot read. The harness writes the estate's repository names, one per line,
into a file on the host and names it in the trial's settings (`AA_ESTATE_NAMES_FILE`); `run_corpus`
prefers it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.config import ESTATE_NAMES_FILE_ENV, Settings
from autonomous_agent.contracts import BlastRadius, Design, UserStory
from autonomous_agent.grounding.consumers import CONSUMERS_PHASE, run_corpus
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from tests.unit.test_design_gate import GUIDANCE

REPO = Path(__file__).resolve().parents[2]
HITS = "beta-reports@main::handlers.onPaid#2\nzeta-foreign@main::other.Thing#3\n"


def _members_root(root: Path) -> Path:
    (root / "alpha-service" / ".git").mkdir(parents=True)
    (root / "alpha-service" / "src").mkdir()
    (root / "alpha-service" / "src" / "a.js").write_text("paid_event", encoding="utf-8")
    return root


def _names(path: Path, *names: str) -> Path:
    path.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    return path


def test_run_corpus_prefers_the_names_file(tmp_path: Path) -> None:
    root = _members_root(tmp_path / "trial")
    names = _names(
        tmp_path / "estate-names.txt", "alpha-service", "beta-reports.git", "", " gamma-ui "
    )
    # The estate source is an in-container path this process cannot read: the listing answers.
    assert run_corpus(str(root), "/estate", str(names)) == {
        "alpha-service",
        "beta-reports",
        "gamma-ui",
    }
    # The workspace's own clones join it, as with a readable estate source.
    (root / "scratch" / "delta-lib" / ".git").mkdir(parents=True)
    assert "delta-lib" in (run_corpus(str(root), None, str(names)) or set())
    # A missing or empty listing falls back to the estate source - here, unknown.
    assert run_corpus(str(root), "/estate", str(tmp_path / "absent.txt")) is None
    assert run_corpus(str(root), "/estate", str(_names(tmp_path / "empty.txt"))) is None
    assert run_corpus(str(root), "/estate") is None


def test_the_setting_reads_the_environment_and_the_file(tmp_path: Path) -> None:
    base = {"LOREKEEPER_PYTHON": "/x"}
    assert ESTATE_NAMES_FILE_ENV == "AA_ESTATE_NAMES_FILE"
    assert Settings.from_env(base).estate_names_file is None
    assert Settings.from_env({**base, ESTATE_NAMES_FILE_ENV: "/r/names.txt"}).estate_names_file == (
        "/r/names.txt"
    )


async def test_the_gate_keeps_the_lookup_inside_the_listed_estate(tmp_path: Path) -> None:
    names = _names(tmp_path / "estate-names.txt", "alpha-service", "beta-reports")
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ESTATE_SOURCE": "/estate",
            ESTATE_NAMES_FILE_ENV: str(names),
        }
    )
    led = new_run(settings, "r1")
    led["requirement_ids"] = ["R1"]
    led[REQUIREMENTS_KEY] = [{"id": "R1", "statement": "s", "acceptance_criteria": ["R1.1 so"]}]
    led["workspace"] = str(_members_root(tmp_path / "trial"))
    story: dict[str, Any] = {
        "id": "S-1",
        "requirement_ids": ["R1"],
        "title": "t",
        "description": "d",
        "test_plan": ["one"],
        "measurable_done": "done",
        "writes_under": ["alpha-service/src/"],
        "emits": ["paid_event"],
    }
    design = Design(
        markdown="# d",
        stories=[UserStory(**story)],
        guidance=GUIDANCE,
        blast_radius=BlastRadius(summary="purely additive"),
    )
    gate = build_design_gate(led, search_caller=lambda _t: HITS, settings=settings)
    await gate.invoke_async(design.model_dump_json(), led)
    event = next(
        e
        for e in read_trace(led)
        if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    )
    assert sorted(event["consumers"]) == ["beta-reports"]
    assert event["consumers_outside_corpus"] == 1


def test_the_harness_writes_the_listing_and_names_it_in_the_settings(tmp_path: Path) -> None:
    from autonomous_agent.harness import abx_harness

    estate = tmp_path / "bare"
    for name in ("beta-reports.git", "alpha-service.git"):
        (estate / name).mkdir(parents=True)
    (estate / "notes.txt").write_text("x", encoding="utf-8")
    runs = tmp_path / "aa-runs"
    keyword = abx_harness._estate_names_keyword(estate, runs)
    listing = Path(keyword["estate_names_file"])
    assert listing.parent == runs
    assert listing.read_text(encoding="utf-8") == "alpha-service\nbeta-reports\n"
    # No estate on the host (a mono trial, AgentCore): nothing is written, nothing is passed.
    assert abx_harness._estate_names_keyword(None, runs) == {}
    assert abx_harness._estate_names_keyword(tmp_path / "missing", runs) == {}
    settings = abx_harness.arm_x_settings(
        runs,
        tmp_path / "artifacts",
        {"LOREKEEPER_PYTHON": "/x"},
        toolchain="node",
        estate_source="/estate",
        **keyword,
    )
    assert settings.estate_names_file == str(listing)
    assert run_corpus(None, settings.estate_source, settings.estate_names_file) == {
        "alpha-service",
        "beta-reports",
    }
    # `run_arm_x` hands it over beside the estate source.
    source = (REPO / "autonomous_agent" / "harness" / "abx_harness.py").read_text(encoding="utf-8")
    assert "**_estate_names_keyword(estate, runs_dir)" in source


def test_the_listing_is_documented() -> None:
    example = (REPO / "autonomous_agent.example.toml").read_text(encoding="utf-8")
    assert "#   estate_names_file = " in example and ESTATE_NAMES_FILE_ENV in example
    # The guide's sentence is pinned by `test_exit_criteria_scope_resolution.py`, one of its readers.
