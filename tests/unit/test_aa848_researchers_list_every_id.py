"""A researcher is told to list every id the trace returned, and no bound drops an id from a
digest.

The dispatching role reads the digest in place of the tool results, so every id left out is a
component of the estate it never sees.

* Both prompts and the schema ask for every id the trace returned;
* no sentence narrows the lists to "the ids the question is about"; the digest's purpose sentence
  says only that the digest is read in place of the tool results and that the lists carry every id
  the trace returned;
* nothing cuts a list: there is no `DIGEST_LIST_BOUNDS`, no cut, and no `lists_cut` /
  `digest_list_bounds` event key, so a digest reaches the dispatching role whole.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

import pytest
from strands import Agent

from autonomous_agent.grounding import research
from autonomous_agent.grounding.research import (
    DIGEST_PURPOSE,
    PHASE_DISPATCH,
    PHASE_JOB,
    ResearchDigest,
    render_result,
)
from autonomous_agent.roles.factory import load_prompt
from tests.harness.recorded_runs import measure, run_dirs
from tests.unit.test_research_dispatch import (
    Lab,
    _ledger,
    queries_of,
    research_events,
    run,
)
from tests.unit.test_segment_description_cap import ScriptedModel

#: A median `components` list of a recorded digest, and the longest one.
MEDIAN, LONGEST = 83, 193
#: Words that narrow what a researcher lists: in neither the prompts nor the schema.
NARROWING = (
    "the question is about into",
    "ids the question is about",
    "that the answer rests on",
    "not a log of what you looked at",
    "index of ids",
    "matter most first",
    "is cut to",
    "At most",
    "at most 50",
)


def _ids(n: int) -> list[str]:
    return [f"svc-a@main::pkg.Thing.method{i}#1:00" for i in range(n)]


def _files(n: int) -> list[str]:
    return [f"svc-a/src/pkg/File{i}.java" for i in range(n)]


def _raw(components: int, files: int = 2) -> dict[str, Any]:
    return {
        "query": "What reaches the thing upstream?",
        "components": _ids(components),
        "files": _files(files),
        "notes": "",
    }


def test_nothing_bounds_a_digest_list_any_more() -> None:
    for gone in (
        "DIGEST_LIST_BOUNDS",
        "DIGEST_LIST_PAST_THE_BOUND",
        "DIGEST_BOUND_RECORD",
    ):
        assert not hasattr(research, gone), gone
    assert "lists_cut" not in ResearchDigest.model_fields


@pytest.mark.parametrize(("components", "files"), [(MEDIAN, 24), (LONGEST, 55), (1000, 400)])
def test_a_digest_keeps_every_id_it_was_written_with(components: int, files: int) -> None:
    digest = ResearchDigest.model_validate(_raw(components, files))
    assert digest.components == _ids(components)
    assert digest.files == _files(files)
    dumped = digest.model_dump(mode="json")
    assert "lists_cut" not in dumped
    # What a contained researcher wrote is validated again on the host: whole.
    assert ResearchDigest.model_validate(dumped).components == _ids(components)


def test_the_schema_asks_for_every_id_the_trace_returned_and_states_no_bound() -> None:
    properties = ResearchDigest.model_json_schema()["properties"]
    components = properties["components"]["description"]
    # The wording, verbatim.
    assert components == (
        "Lorekeeper component ids this question reached - the one you were asked about and every "
        "one the trace returned - copied verbatim from the tool output."
    )
    assert properties["files"]["description"] == (
        "Repository-relative paths of the files the components live in."
    )
    for name in ("components", "files"):
        for words in NARROWING:
            assert words not in properties[name]["description"], (name, words)
        assert "maxItems" not in properties[name]
    assert "lists_cut" not in properties


#: The first digest bullet of each prompt, verbatim (folded to one line).
RESTORED_BULLET = {
    "architect_research": (
        "- Copy every id verbatim from the tool output — into your next call, `components`, and "
        "the `component` of every dependent; never compose one (no guessed branch, arity or hash)."
    ),
    "business_research": (
        "- Copy every id verbatim from the tool output into your next call and into `components`; "
        "never compose one (no guessed branch, arity or hash)."
    ),
}


@pytest.mark.parametrize("prompt", ["architect_research", "business_research"])
def test_each_researcher_prompt_asks_for_every_id_and_narrows_nothing(prompt: str) -> None:
    text = " ".join(load_prompt(prompt).split())
    assert RESTORED_BULLET[prompt] in text
    for words in NARROWING:
        assert words not in text, words
    # The purpose sentence: who reads the digest, and that the lists hold every id.
    assert DIGEST_PURPOSE in text
    assert DIGEST_PURPOSE.startswith(
        "The digest is what the role that asked reads in place of your tool results"
    )
    assert "every id the trace returned" in DIGEST_PURPOSE
    for words in NARROWING:
        assert words not in DIGEST_PURPOSE, words
    assert not any(ch.isdigit() for ch in DIGEST_PURPOSE), "the sentence states no bound"
    assert len(load_prompt(prompt).strip().splitlines()) <= 30


async def test_a_digest_of_the_median_size_reaches_the_dispatching_role_whole(
    tmp_path: Path,
) -> None:
    _, ledger = _ledger(tmp_path)
    lab = Lab(digests={1: ResearchDigest.model_validate(_raw(MEDIAN, 40))})
    record = await run(lab, ledger, queries_of(2))

    # What the dispatching role reads in place of the tool results: every id, nothing about a cut.
    result = render_result(record)
    for ident in _ids(MEDIAN) + _files(40):
        assert json.dumps(ident) in result, ident
    assert "lists_cut" not in result
    # The events carry no bound and no cut: there is none.
    assert "digest_list_bounds" not in research_events(ledger, PHASE_DISPATCH)[0]
    for job in research_events(ledger, PHASE_JOB):
        assert "lists_cut" not in job


async def test_a_real_researcher_with_the_longest_list_is_accepted_whole(tmp_path: Path) -> None:
    """Through the SDK's own forced-output tool: one call, every id kept."""
    model = ScriptedModel([("ResearchDigest", _raw(LONGEST)), ("ResearchDigest", _raw(3))])
    agent = Agent(model=model, structured_output_model=ResearchDigest, callback_handler=None)
    _, ledger = _ledger(tmp_path)
    record = await run(lambda job, attempt: agent, ledger, queries_of(1))  # type: ignore[arg-type]

    assert len(model.calls) == 1, "no refusal, no re-ask"
    digest = record.jobs[0].digest
    assert digest is not None and digest.components == _ids(LONGEST)


def _recorded_digests() -> list[dict[str, Any]]:
    """Every whole digest the recorded runs kept: a hosted researcher's `output.json` (a session's
    record is held twice in a run directory, so one per query and run)."""
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for recorded in run_dirs():
        for aa_run in recorded.aa_runs():
            for output in sorted(aa_run.glob("agents/researcher-*/output.json")):
                try:
                    payload = json.loads(output.read_text(encoding="utf-8"))
                except OSError, ValueError:
                    continue
                artifact = payload.get("artifact") if isinstance(payload, dict) else None
                if payload.get("model") == "ResearchDigest" and isinstance(artifact, dict):
                    found.setdefault((recorded.id, str(artifact.get("query"))), artifact)
    return list(found.values())


def test_every_recorded_digest_is_accepted_with_every_id_it_holds() -> None:
    """The whole digests on the record (lists of up to 193 components): each is
    accepted as it was written."""
    digests = _recorded_digests()
    if not digests:
        pytest.skip("no recorded run holds a researcher's whole digest")
    lengths: dict[str, list[int]] = {"components": [], "files": []}
    for raw in digests:
        digest = ResearchDigest.model_validate(raw)
        for name, seen in lengths.items():
            written = [str(item) for item in raw.get(name) or []]
            assert getattr(digest, name) == written, (name, len(written))
            seen.append(len(written))
    measure(
        "AA-848 recorded research digests",
        digests=len(digests),
        components_median=median(lengths["components"]),
        components_max=max(lengths["components"]),
        files_median=median(lengths["files"]),
        files_max=max(lengths["files"]),
    )
