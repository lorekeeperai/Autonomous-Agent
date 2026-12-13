"""Sketch round-trip ranks.

`assemble_design` takes each story's `priority` and `effort` from the sketch's skeleton, and the
round-trip sweep in `test_segments.py` rebuilds that sketch with `_sketch_of`, which must copy the two
fields. These tests pin the round-trip on a synthetic ranked design, so the property holds without the
recorded runs too, and on the `rewards-programme-v2-x-1` recording (P0/P2 stories with efforts).
"""

from __future__ import annotations

import json

from autonomous_agent.contracts import Design, UserStory
from autonomous_agent.nodes.segments import DEFAULT_SEGMENT_BATCH, assemble_design, batch
from tests.harness.recorded_runs import pinned_run
from tests.unit.test_segments import (
    BLAST_RADIUS,
    GUIDANCE,
    _recorded_before_blast_radius,
    _sketch_of,
    story,
)

PINNED_RUN = "smoketest-rewards-programme-v2-22092026T1617"
PINNED_DESIGN = "aa-runs/rewards-programme-v2-x-1/design.json"


def _round_trip(design: Design) -> Design:
    """Exactly what the sweep does: the sketch, the real batches, the assembly."""
    sketch = _sketch_of(design)
    by_id = {s.id: s for s in design.stories}
    batches = [
        [by_id[s.id] for s in group] for group in batch(sketch.stories, DEFAULT_SEGMENT_BATCH)
    ]
    return assemble_design(sketch, batches)


def _ranked(ident: str, **ranks: str) -> UserStory:
    return UserStory.model_validate({**story(ident).model_dump(), **ranks})


def _ranked_design() -> Design:
    return Design(
        markdown="## Overview\n\nOne service.\n",
        stories=[_ranked("S-1", priority="P0", effort="~1h"), _ranked("S-2", priority="P2")],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


def _recorded_design() -> Design:
    path = pinned_run(PINNED_RUN).artifact(PINNED_DESIGN)
    return Design.model_validate(_recorded_before_blast_radius(json.loads(path.read_text())))


def test_a_ranked_design_round_trips_byte_equal() -> None:
    """A P0 `~1h` story and a P2 story come back as they went in, not as P1/None."""
    design = _ranked_design()
    assert [s.priority for s in design.stories] == ["P0", "P2"], "the fixture must be ranked"
    assert _round_trip(design).model_dump_json() == design.model_dump_json()


def test_the_first_ranked_recorded_design_round_trips() -> None:
    """The recorded ranked design round-trips. Skips when the recording is not present."""
    design = _recorded_design()
    assert {s.priority for s in design.stories} > {"P1"}, "this recording is ranked"
    assert _round_trip(design).model_dump_json() == design.model_dump_json()


def test_exit_criteria_sketch_round_trip_ranks() -> None:
    """The round-trip keeps the ranks, on the synthetic design and on the recording."""
    design = _ranked_design()
    assert _round_trip(design).model_dump_json() == design.model_dump_json()
    recorded = _recorded_design()  # last: it skips when the recording is absent
    assert _round_trip(recorded).model_dump_json() == recorded.model_dump_json()
