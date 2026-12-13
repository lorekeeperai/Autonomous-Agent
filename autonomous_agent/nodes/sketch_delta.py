"""What an answer to a scope ask changed of the sketch the ask was put to.

Every scope round answers with the whole sketch. An answer form carrying only the stories and
decisions it adds or changes would hold the same information **only if** a round changes nothing
else: no story removed, merged, renumbered or moved, no decision withdrawn, no other part of the
sketch rewritten. This module measures that. `answer_changes` is carried by every answered
`scope_reask` event under `changed` (`segments.dropped_stories`):

* `stories_added` - the ids the answer has and the sketch had not;
* `stories_changed` - `{id, fields}` for each story of both whose fields differ;
* `decisions_added`, `decisions_changed` - counts, a decision being its `term`;
* `beside_entries` - what an answer of changed entries could **not** have carried:
  `stories_removed`, `stories_reordered` (the stories of both, in another order),
  `decisions_removed`, and the name of every other field of the sketch that differs.

An empty `beside_entries` is a round an answer of changed entries would have carried whole; one
entry in it is a round that form could not carry. A record, never a refusal.
"""

from __future__ import annotations

from typing import Any

#: The key of the record on a `scope_reask` event.
CHANGED_KEY = "changed"
#: At most this many ids under `stories_added` and rows under `stories_changed`; then `«n more»`.
CHANGED_LISTED_MAX = 12
BESIDE_STORIES_REMOVED = "stories_removed"
BESIDE_STORIES_REORDERED = "stories_reordered"
BESIDE_DECISIONS_REMOVED = "decisions_removed"
#: The two lists of a sketch an answer of changed entries would carry.
_ENTRY_FIELDS = ("stories", "scope_decisions")


def _bounded(rows: list[Any]) -> list[Any]:
    if len(rows) <= CHANGED_LISTED_MAX:
        return rows
    return [*rows[:CHANGED_LISTED_MAX], f"«{len(rows) - CHANGED_LISTED_MAX} more»"]


def answer_changes(previous: Any, answer: Any) -> dict[str, Any]:
    """The record the module docstring lists, of `answer` against `previous` (two sketches).
    `{}` for a pair this cannot read. Never raises."""
    try:
        was, now = previous.model_dump(mode="json"), answer.model_dump(mode="json")
        before = {str(s["id"]): s for s in was["stories"]}
        after = {str(s["id"]): s for s in now["stories"]}
        changed = [
            {
                "id": sid,
                "fields": sorted(
                    k for k in {*story, *before[sid]} if story.get(k) != before[sid].get(k)
                ),
            }
            for sid, story in after.items()
            if sid in before and story != before[sid]
        ]
        decided = {str(d["term"]): d for d in was["scope_decisions"]}
        decides = {str(d["term"]): d for d in now["scope_decisions"]}
        kept_before = [sid for sid in before if sid in after]
        kept_after = [sid for sid in after if sid in before]
        beside = [
            *([BESIDE_STORIES_REMOVED] if len(kept_before) < len(before) else []),
            *([BESIDE_STORIES_REORDERED] if kept_before != kept_after else []),
            *([BESIDE_DECISIONS_REMOVED] if any(t not in decides for t in decided) else []),
            *sorted(k for k in {*was, *now} if k not in _ENTRY_FIELDS and was.get(k) != now.get(k)),
        ]
        return {
            "stories_added": _bounded([sid for sid in after if sid not in before]),
            "stories_changed": _bounded(changed),
            "decisions_added": sum(1 for t in decides if t not in decided),
            "decisions_changed": sum(
                1 for t, d in decides.items() if t in decided and d != decided[t]
            ),
            "beside_entries": beside,
        }
    except Exception:  # noqa: BLE001 - a record on the path of a paid call
        return {}
