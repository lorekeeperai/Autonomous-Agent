"""The estate's repository list appears once in a child's first message.

The line naming the run's spaces - one id per repository of the estate - is carried by the task's
environment text, the design gate's hand-off note and the child's story note. The first copy
stays; the later ones are dropped from the child's copy of the blocks and the drop is counted on
the `first_message` event.
"""

from typing import Any

from autonomous_agent.grounding.run_spaces import space_ids_lines
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.dev_pool import child_first_message, lines_once

_SPACES = {"space_ids": [f"svc-{n:03d}@main" for n in range(40)]}


def _line() -> str:
    lines = space_ids_lines(_SPACES)
    assert len(lines) == 1 and len(lines[0]) > 600
    return lines[0]


def test_a_line_carried_earlier_is_not_repeated() -> None:
    line = _line()
    blocks = [
        {"text": f"Original Task: do it\n\n{line}\n\nmore"},
        {"text": f"# Hand-off\n\n- Build every story\n- {line}\n\n## Files\n\n- `delivery.md`"},
        {"text": f"# Hand-off for story S-1\n\n- Plan only S-1\n- {line}\n- You have 30 minutes"},
    ]
    out, dropped, chars = lines_once(blocks, [line])
    assert out[0] == blocks[0], "the first copy stays where it was"
    assert out[1]["text"] == "# Hand-off\n\n- Build every story\n\n## Files\n\n- `delivery.md`"
    assert out[2]["text"] == "# Hand-off for story S-1\n\n- Plan only S-1\n- You have 30 minutes"
    assert dropped == 2 and chars == 2 * (len(line) + 3)
    assert sum(block["text"].count(line) for block in out) == 1
    assert (
        line in blocks[1]["text"] and line in blocks[2]["text"]
    ), "the node's blocks are not edited"

    # Nothing to drop: the same objects back, nothing counted.
    same, none, zero = lines_once(blocks[:1], [line])
    assert same == blocks[:1] and (none, zero) == (0, 0)
    assert lines_once(blocks, []) == (blocks, 0, 0)


def test_the_first_message_names_the_spaces_once_and_records_it(tmp_path: Any) -> None:
    line = _line()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ledger: dict[str, Any] = {"run_dir": str(run_dir)}
    # The product's shape: the hand-off note carries the line, and so does the story note.
    blocks = [{"text": "Original Task: do it"}, {"text": f"# Hand-off\n\n- {line}"}]
    note = f"# Hand-off for story S-3\n\n- Plan only S-3\n- {line}"
    task = child_first_message(
        blocks,
        None,
        note,
        story="S-3",
        baseline=None,
        writes_under=[],
        ledger=ledger,  # type: ignore[arg-type]
        once=[line],
    )
    text = "\n".join(block["text"] for block in task)
    assert text.count(line) == 1 and line in task[1]["text"]
    assert task[2]["text"] == "# Hand-off for story S-3\n\n- Plan only S-3"
    events = [e for e in read_trace(ledger) if e.get("phase") == "first_message"]  # type: ignore[arg-type]
    assert len(events) == 1
    event = events[0]
    assert event["repeated_lines_dropped"] == 1
    assert event["repeated_chars_dropped"] == len(line) + 3
    assert event["chars"] == sum(len(block["text"]) for block in task)
