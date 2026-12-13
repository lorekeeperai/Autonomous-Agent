"""A story keeps the surface its skeleton declared.

The sketch states each story's `writes_under` while it sees every story at once; the detail call
writes the story out and states the field again. A detail answer that omits or empties the field
would leave the story with **no declared surface** - and for a story the follow-up ask added
(`nodes/scope_followup.py`) that surface is the one the ask was about: the scope gate would read
it unwritten again.

`kept_writes` is the assembly's rule: a story whose detail answer states no path and whose
skeleton declared some takes the skeleton's paths. Paths the detail answer states win
- the detail call saw the code. The rule only ever **adds** declared surface, for
every story, added or not; it never removes or narrows one.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

#: The key of the record on the assembly's `segment`/`reconciled` event: the ids of the stories
#: whose paths are the skeleton's.
WRITES_FROM_SKELETON_KEY = "writes_from_skeleton"
#: The kind of the assembly's finding for one such story, and its text.
WRITES_KIND = "writes"
WRITES_FINDING = (
    "{story}'s detail call stated no `writes_under`: the paths its skeleton declared are kept"
)


def _paths(item: Any) -> list[str]:
    return [str(p) for p in getattr(item, "writes_under", None) or () if str(p).strip()]


def kept_writes(skeletons: Iterable[Any], stories: Sequence[Any]) -> tuple[list[Any], list[str]]:
    """`(stories, ids)`: each story of `stories` as it is, or - when it states no path and the
    skeleton of its id declared some - a copy with the skeleton's paths; `ids` names those, in
    the stories' order. A story of no skeleton, and one this cannot read, is left as it is.
    Never raises."""
    try:
        declared = {str(s.id): _paths(s) for s in skeletons}
    except Exception:  # noqa: BLE001 - skeletons this cannot read declare nothing
        return list(stories), []
    out: list[Any] = []
    ids: list[str] = []
    for story in stories:
        kept = _with_declared(story, declared)
        if kept is not story:
            ids.append(str(kept.id))
        out.append(kept)
    return out, ids


def _with_declared(story: Any, declared: dict[str, list[str]]) -> Any:
    """`story`, or its copy with the paths its skeleton declared when it states none."""
    try:
        paths = declared.get(str(story.id)) or []
        if paths and not _paths(story):
            return story.model_copy(update={"writes_under": list(paths)})
    except Exception:  # noqa: BLE001 - the story stands as the detail call wrote it
        return story
    return story
