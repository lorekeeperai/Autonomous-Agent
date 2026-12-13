"""What the design gate does with a dependency cycle.

The gate does not refuse a cycle (`UserStory.depends_on` has no validator): a cycle is an ordering
claim on a finished design. Before any child starts the gate names the members of the cycle in the
schedule's `findings`, counts the finding on its `delivery` event, places the members in the last
level so every story is still built, and accepts the design. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.delivery import DELIVERY_KEY
from autonomous_agent.nodes.design_gate import build_design_gate, design_ready, design_rejected
from tests.unit.test_design_gate import _ledger, _state, design, story


async def test_the_gate_names_a_dependency_cycle_before_the_fan_out_and_does_not_refuse(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path)
    subject = design(story("S-1"), story("S-2", ["S-3"]), story("S-3", ["S-2"]))
    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)
    text = payload_of(result.results["design_gate"])

    # Accepted: the cycle is not one of the gate's refusals.
    assert design_ready(_state(text), invocation_state={}) is True
    assert design_rejected(_state(text), invocation_state={}) is False
    # Named, where the fan-out and a reader find it before a child starts.
    assert led[DELIVERY_KEY]["findings"] == ["S-2, S-3 form a cycle"]
    event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == "delivery"
    )
    assert event["findings"] == 1
    # Every story is still in the order; the members of the cycle are the last level.
    assert led[DELIVERY_KEY]["order"] == ["S-1", "S-2", "S-3"]
    assert led[DELIVERY_KEY]["waves"] == [["S-1"], ["S-2", "S-3"]]
    assert led["story_ids"] == ["S-1", "S-2", "S-3"]
