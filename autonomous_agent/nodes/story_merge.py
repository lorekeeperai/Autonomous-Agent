"""A dependency chain inside one module is one story.

The design sketch often cuts one piece of work in one repository or module into stories that can
only be built one after another: each rests on the previous one and all of them write under the same
tree. Such a chain gains nothing from being several stories - no two of them can be built at the
same time - and costs a detail call, a Developer child and a build per member. `merge_module_chains`
folds a chain into its first story on the sketch's skeletons, before any story is written out, so
the merged story is authored once as one story.

A chain is merged only when

- each member depends on the previous one and is the only story that rests directly on it,
- every member writes under one and the same tree (`dev_pool.tree_of`'s reading of a write path),
  and states at least one path,
- no story outside the chain depends on a member other than the chain's last.

Stories that can be built at the same time are therefore never merged. The merged story keeps the
first member's id and title and carries every member's requirement ids, write paths and intent; a
dependency on a merged story becomes a dependency on the surviving one. Nothing here raises for a
sketch it cannot read: such a sketch is returned as it is.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from autonomous_agent.activity import log_audit_event
from autonomous_agent.contracts import PRIORITIES
from autonomous_agent.ledger import RunLedger

if TYPE_CHECKING:
    from autonomous_agent.nodes.segments import DesignSketch, StorySkeleton

#: The trace event of one merged chain: `{node, phase, merged: [[ids]], kept: id}`.
STORY_MERGE_NODE = "design"
STORY_MERGE_PHASE = "story_merge"
#: Where the merges of a run are kept on the ledger: one `{"merged": [ids], "kept": id}` per chain.
STORY_MERGE_KEY = "story_merge"
#: What joins the members' intents in the merged story, in build order.
INTENT_JOIN = " Then: "

_EFFORT = re.compile(
    r"^\s*~?\s*(\d+(?:\.\d+)?)\s*(m|min|mins|minutes|h|hr|hrs|hours)\s*$", re.IGNORECASE
)


@dataclass(frozen=True)
class MergedChains:
    """The skeletons after the merge, the chains that were merged (each in build order, the
    surviving id first) and the surviving id of every id that is gone."""

    skeletons: list[StorySkeleton]
    merged: list[list[str]] = field(default_factory=list)
    renamed: dict[str, str] = field(default_factory=dict)

    def record(self) -> list[dict[str, Any]]:
        """What the ledger keeps: one entry per chain."""
        return [{"merged": list(chain), "kept": chain[0]} for chain in self.merged]


def merge_module_chains(skeletons: Sequence[StorySkeleton], limit: int) -> MergedChains:
    """`skeletons` with every in-module dependency chain folded into its first story, at most
    `limit` stories per merged story; a longer chain is merged in runs of `limit`. A `limit` below
    two merges nothing. The input is not changed."""
    stories = list(skeletons)
    if limit < 2 or len(stories) < 2:
        return MergedChains(stories)
    by_id = {story.id: story for story in stories}
    if len(by_id) != len(stories):
        return MergedChains(stories)  # ambiguous ids: nothing can be renamed safely
    trees = {story.id: _single_tree(story.writes_under) for story in stories}
    dependents: dict[str, list[str]] = {story.id: [] for story in stories}
    for story in stories:
        for dep in dict.fromkeys(story.depends_on):
            if dep in dependents and dep != story.id:
                dependents[dep].append(story.id)
    following = {
        story.id: nxt
        for story in stories
        if (nxt := _next_in_chain(story.id, by_id, dependents, trees)) is not None
    }
    followers = set(following.values())
    chains: list[list[str]] = []
    taken: set[str] = set()
    for story in stories:
        if story.id in followers or story.id in taken:
            continue
        path = [story.id]
        while (nxt := following.get(path[-1])) is not None and nxt not in taken | set(path):
            path.append(nxt)
        chains.extend(_runs(path, dependents, limit))
        taken.update(path)
    if not chains:
        return MergedChains(stories)
    renamed = {member: chain[0] for chain in chains for member in chain[1:]}
    merged_by_head = {chain[0]: _merged([by_id[i] for i in chain]) for chain in chains}
    out: list[StorySkeleton] = []
    for story in stories:
        if story.id in renamed:
            continue
        current = merged_by_head.get(story.id, story)
        after = _renamed_ids(current.depends_on, renamed, own=current.id)
        out.append(
            current
            if after == current.depends_on
            else current.model_copy(update={"depends_on": after})
        )
    return MergedChains(out, chains, renamed)


def merged_sketch(sketch: DesignSketch, limit: int) -> tuple[DesignSketch, MergedChains]:
    """The sketch with its chains merged and every story id it names rewritten to the surviving
    one: the stories' `depends_on` and the blast radius' `repaired_by`. A sketch without a chain is
    returned as it is."""
    result = merge_module_chains(sketch.stories, limit)
    if not result.merged:
        return sketch, result
    radius = sketch.blast_radius.model_copy(
        update={
            "impacts": [
                impact.model_copy(
                    update={
                        "repaired_by": result.renamed.get(impact.repaired_by, impact.repaired_by)
                    }
                )
                for impact in sketch.blast_radius.impacts
            ]
        }
    )
    return (
        sketch.model_copy(update={"stories": result.skeletons, "blast_radius": radius}),
        result,
    )


def merge_sketch_chains(
    sketch: DesignSketch, limit: int, ledger: RunLedger | None = None
) -> DesignSketch:
    """`merged_sketch` for the design authoring: one `story_merge` trace event per merged chain and
    the merges under `ledger[STORY_MERGE_KEY]`. Never raises - a sketch that cannot be merged is
    the sketch."""
    try:
        merged, result = merged_sketch(sketch, limit)
    except Exception:  # noqa: BLE001 - the accepted sketch stands
        return sketch
    if not result.merged:
        return sketch
    for chain in result.merged:
        log_audit_event(
            ledger,
            {
                "node": STORY_MERGE_NODE,
                "phase": STORY_MERGE_PHASE,
                "merged": [list(chain)],
                "kept": chain[0],
            },
        )
    if ledger is not None:
        ledger[STORY_MERGE_KEY] = result.record()
    return merged


def _single_tree(paths: Sequence[str]) -> str:
    """The one tree every path lies in, or `""` - no path, an empty path, or more than one tree."""
    # Imported here: the developer pool imports the segmented authoring, which imports this module.
    from autonomous_agent.nodes.dev_pool import tree_of

    found = {tree_of(str(path)) for path in paths}
    if len(found) != 1:
        return ""
    return next(iter(found))


def _next_in_chain(
    ident: str,
    by_id: Mapping[str, StorySkeleton],
    dependents: Mapping[str, Sequence[str]],
    trees: Mapping[str, str],
) -> str | None:
    """The one story that rests directly on `ident` - every other dependent of `ident` waits on it
    too - when both write under the same single tree; `None` when two stories can start once
    `ident` is done, or the trees differ."""
    waiting = dependents[ident]
    direct = [d for d in waiting if not any(o in by_id[d].depends_on for o in waiting if o != d)]
    if len(direct) != 1:
        return None
    nxt = direct[0]
    if not trees[ident] or trees[ident] != trees[nxt]:
        return None
    return nxt


def _runs(
    path: Sequence[str], dependents: Mapping[str, Sequence[str]], limit: int
) -> list[list[str]]:
    """`path` cut into the chains that may be merged: each of two to `limit` stories, the longest
    first, none with a story outside it resting on a member other than its last."""
    runs: list[list[str]] = []
    start = 0
    while start < len(path) - 1:
        for end in range(min(len(path), start + limit), start + 1, -1):
            run = list(path[start:end])
            inside = set(run)
            if all(set(dependents[member]) <= inside for member in run[:-1]):
                runs.append(run)
                start = end
                break
        else:
            start += 1
    return runs


def _merged(chain: Sequence[StorySkeleton]) -> StorySkeleton:
    """The chain as one story: the first member's id and title, every member's requirement ids and
    write paths, the intents joined in build order, the dependencies on stories outside the chain,
    the highest priority and the summed effort."""
    first = chain[0]
    inside = {story.id for story in chain}
    return first.model_copy(
        update={
            "requirement_ids": _union(story.requirement_ids for story in chain),
            "writes_under": _union(story.writes_under for story in chain),
            "depends_on": [
                dep for dep in _union(story.depends_on for story in chain) if dep not in inside
            ],
            "intent": INTENT_JOIN.join(story.intent.strip() for story in chain),
            "priority": min((story.priority for story in chain), key=_rank),
            "effort": _summed([story.effort for story in chain]),
        }
    )


def _union(lists: Any) -> list[str]:
    """Every entry once, in order of first appearance."""
    return list(dict.fromkeys(entry for entries in lists for entry in entries))


def _renamed_ids(ids: Sequence[str], renamed: Mapping[str, str], *, own: str) -> list[str]:
    """`ids` with every merged id replaced by the surviving one, once each, never `own`."""
    return [i for i in dict.fromkeys(renamed.get(i, i) for i in ids) if i != own]


def _rank(priority: str) -> int:
    return PRIORITIES.index(priority) if priority in PRIORITIES else len(PRIORITIES)  # type: ignore[arg-type]


def _summed(efforts: Sequence[str | None]) -> str | None:
    """The stated efforts added up, as `~Nh` for whole hours and `~Nm` otherwise; `None` when no
    member states one that can be read."""
    minutes = 0.0
    stated = False
    for effort in efforts:
        match = _EFFORT.match(effort or "")
        if match is None:
            continue
        stated = True
        amount = float(match.group(1))
        minutes += amount * 60 if match.group(2).lower().startswith("h") else amount
    if not stated:
        return None
    total = round(minutes)
    return f"~{total // 60}h" if total and total % 60 == 0 else f"~{total}m"
