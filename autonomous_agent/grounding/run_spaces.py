"""The run's space ids, resolved once and handed to every role.

One Lorekeeper store may hold more than the estate a run works in, and a `search_code` call without
`space_ids` reads every space of it. The roles are told to name their spaces, but only a
role whose input lists the estate can derive the ids. So the pipeline resolves the ids
itself - `consumers.corpus_space_ids` over `consumers.run_corpus` and the store's
`list_repositories`, the resolver the design gate uses - **once per run**
(`resolve_run_spaces`, called when the graph is built), stashes the record on the ledger
(`RUN_SPACES_KEY`, a key every contained agent is handed) and

* names the list in every role's input (`space_ids_lines`): the Business Agent's prompt
  (`with_space_ids`), the hand-off notes to the Architect, the Developer and each child, and the
  preamble of every researcher's question - the route the pre-fetched blast-radius pages take;
* makes a researcher's `search_code` call that names no `space_ids` carry them
  (`SearchScopeDefault`): one `search_scope`/`defaulted` event per such call, so the record reads
  scoped (the agent named spaces), defaulted (the pipeline did) and unscoped apart. A list the
  agent wrote is never touched; a call the server refuses for an unknown space is asked again
  without the ids and nothing is defaulted afterwards (`refused`), as `consumers.scoped_caller`
  does.

No corpus, no listing, no listed space of the corpus, or a listing that does not cover the run
(`covers_run`) is no list: no input names spaces and no call is defaulted.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookProvider, HookRegistry

from autonomous_agent.activity import log_audit_event
from autonomous_agent.grounding.consumers import (
    SEARCH_TOOL,
    SPACE_IDS_PARAM,
    advertised_parameters,
    corpus_space_ids,
    refuses_spaces,
    run_corpus,
    spaces_cover,
)
from autonomous_agent.grounding.prefetch import RepositoriesCaller
from autonomous_agent.ledger import RunLedger
from autonomous_agent.nodes.scope import multirepo_start_repository, surface_of

#: The ledger key of the run's record: `{"space_ids": [...], "unmatched": [...], "skipped": why}`.
RUN_SPACES_KEY = "run_spaces"
#: The one event of the resolution, and the events of the researchers' default.
RUN_SPACES_NODE = "run_spaces"
PHASE_RESOLVED = "resolved"
SEARCH_SCOPE_NODE = "search_scope"
PHASE_DEFAULTED = "defaulted"
PHASE_REFUSED = "refused"
#: Past this many ids the list is not written into an input (a note names files, it does not grow
#: with the estate); the researchers' default still carries every id.
SPACE_IDS_BLOCK_MAX = 120

SKIPPED_NO_CORPUS = "no corpus"
SKIPPED_NO_LISTING = "no list_repositories caller"
SKIPPED_NONE_LISTED = "no space of the corpus is listed"
SKIPPED_NOT_COVERED = "the listed spaces do not cover the run"


def covers_run(space_ids: Sequence[str], corpus: Collection[str], workspace: str | None) -> bool:
    """The run-level coverage guard, before a design exists (`spaces_cover`, one step
    earlier). On a members root the resolved ids hold a space of the start repository. Anywhere
    else at least half of the corpus's names are listed: a corpus read from a repository's
    directories can share one name with a foreign space by coincidence, and a filter built on that
    would hide the estate."""
    start = multirepo_start_repository(workspace)
    if start is not None:
        return spaces_cover(space_ids, [start])
    matched = {surface_of(s).lower() for s in space_ids} - {""}
    return bool(matched) and 2 * len(matched) >= len({surface_of(n).lower() for n in corpus})


def resolve_run_spaces(
    ledger: RunLedger,
    repositories: RepositoriesCaller | None,
    *,
    estate_source: str | None = None,
    estate_names_file: str | None = None,
) -> dict[str, Any]:
    """The run's record, resolved on the first call and read back on every later one. The store's
    listing is read at most once, and only when a corpus is known; one `run_spaces`/`resolved`
    event says what came of it (none for a run with no corpus). Never raises."""
    existing = ledger.get(RUN_SPACES_KEY)
    if isinstance(existing, dict):
        return existing
    workspace = str(ledger.get("workspace") or "")
    corpus = run_corpus(workspace, estate_source, estate_names_file)
    ids: list[str] = []
    unmatched: list[str] = []
    skipped: str | None = None
    if not corpus:
        skipped = SKIPPED_NO_CORPUS
    elif repositories is None:
        skipped = SKIPPED_NO_LISTING
    else:
        try:
            listed = list(repositories())
        except Exception as exc:  # noqa: BLE001 - a listing that fails is no list, never a lost run
            skipped = f"listing failed: {type(exc).__name__}: {exc}"
        else:
            ids, unmatched = corpus_space_ids(corpus, listed)
            if not ids:
                skipped = SKIPPED_NONE_LISTED
            elif not covers_run(ids, corpus, workspace):
                ids, skipped = [], SKIPPED_NOT_COVERED
    record: dict[str, Any] = {"space_ids": ids, "unmatched": unmatched}
    if skipped:
        record["skipped"] = skipped
    ledger[RUN_SPACES_KEY] = record
    if not corpus:
        # Nothing to resolve against: no event is written.
        return record
    event: dict[str, Any] = {
        "node": RUN_SPACES_NODE,
        "phase": PHASE_RESOLVED,
        "role": "pipeline",
        "corpus": len(corpus or ()),
        "space_ids": len(ids),
        "spaces_unmatched": len(unmatched),
    }
    if skipped:
        event["skipped"] = skipped
    log_audit_event(ledger, event)
    return record


def run_space_ids(stash: Any) -> list[str]:
    """The ids of a ledger (or of its `RUN_SPACES_KEY` record); `[]` when the run has none."""
    record = stash.get(RUN_SPACES_KEY, stash) if isinstance(stash, Mapping) else None
    ids = record.get("space_ids") if isinstance(record, Mapping) else None
    if not isinstance(ids, (list, tuple)):
        return []
    return [s for s in ids if isinstance(s, str) and s.strip()]


def space_ids_lines(stash: Any, *, defaulted: bool = False) -> list[str]:
    """The sentence every role's input carries, as one line - `[]` without ids or past
    `SPACE_IDS_BLOCK_MAX`. `defaulted` adds what only a researcher is promised."""
    ids = run_space_ids(stash)
    if not ids or len(ids) > SPACE_IDS_BLOCK_MAX:
        return []
    listed = ", ".join(f"`{s}`" for s in ids)
    tail = (
        " A `search_code` call of yours that names no `space_ids` is sent with exactly these."
        if defaulted
        else ""
    )
    lead = (
        "The spaces of this run in Lorekeeper, as `list_repositories` spells them — pass them, or "
        "the ones among them you need, as `space_ids` on every `search_code` call, copied verbatim; "
        "search wider only after a scoped search found nothing"
    )
    return [f"{lead}: {listed}.{tail}"]


def space_ids_block(stash: Any, *, defaulted: bool = False) -> str:
    """`space_ids_lines` as one text; `""` when the run has no list."""
    return "\n".join(space_ids_lines(stash, defaulted=defaulted))


def research_preamble(prefetched: str, stash: Any) -> str:
    """What stands before a researcher's question: the pre-fetched pages' block, then the run's
    spaces - either may be empty."""
    parts = [prefetched.strip(), space_ids_block(stash, defaulted=True)]
    return "\n\n".join(p for p in parts if p)


def with_space_ids(prompt: Any, ledger: Mapping[str, Any] | None) -> Any:
    """The entry prompt with the run's spaces appended - the Business Agent's input, which no gate
    writes. A prompt that is not text (interrupt responses, content blocks) or a run without a list
    is returned as it came."""
    block = space_ids_block(ledger)
    if not block or not isinstance(prompt, str):
        return prompt
    return f"{prompt.rstrip()}\n\n{block}\n"


def _names_spaces(args: Mapping[str, Any]) -> bool:
    ids = args.get(SPACE_IDS_PARAM)
    return isinstance(ids, (list, tuple)) and any(isinstance(s, str) and s.strip() for s in ids)


class SearchScopeDefault(HookProvider):
    """A researcher's `search_code` call that names no `space_ids` is sent with the run's.

    Registered after the recorder and the Guardrail, so the `tool`/`attempt` event keeps the
    arguments as the agent wrote them and a refused call is never rewritten. The call's `tool_use`
    is replaced by a copy carrying the ids - the conversation's own block is left as written. Only
    when the tool advertises the parameter; an explicit list is never overridden. **No callback
    here may raise** (the recorder's rule: observers on the path of a paid call).
    """

    def __init__(self, role: str, ledger: RunLedger | None) -> None:
        self.role = role
        self.ledger = ledger
        #: Set by the first call the server refused for an unknown space: nothing is defaulted after.
        self.refused = False
        self._sent: set[str] = set()

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self._before_tool_call)
        registry.add_callback(AfterToolCallEvent, self._after_tool_call)

    def _before_tool_call(self, event: BeforeToolCallEvent) -> None:
        try:
            tool_use = event.tool_use
            if not _is_search(tool_use.get("name")) or self.refused or self.ledger is None:
                return
            use_id = str(tool_use.get("toolUseId"))
            args = tool_use.get("input")
            if use_id in self._sent or not isinstance(args, Mapping) or _names_spaces(args):
                return
            ids = run_space_ids(self.ledger)
            if not ids or SPACE_IDS_PARAM not in advertised_parameters(event.selected_tool):
                return
            event.tool_use = {  # type: ignore[typeddict-item]
                **tool_use,
                "input": {**args, SPACE_IDS_PARAM: list(ids)},
            }
            self._sent.add(use_id)
            self._log(PHASE_DEFAULTED, space_ids=len(ids))
        except Exception:  # noqa: BLE001 - a default that fails is the call as written
            return

    def _after_tool_call(self, event: AfterToolCallEvent) -> None:
        try:
            tool_use = event.tool_use
            if str(tool_use.get("toolUseId")) not in self._sent or self.refused:
                return
            if not _refused(event.result):
                return
            self.refused = True
            args = tool_use.get("input")
            if isinstance(args, dict):
                args.pop(SPACE_IDS_PARAM, None)
            event.retry = True
            self._log(PHASE_REFUSED)
        except Exception:  # noqa: BLE001 - see `_before_tool_call`
            return

    def _log(self, phase: str, **fields: Any) -> None:
        log_audit_event(
            self.ledger,
            {
                "node": SEARCH_SCOPE_NODE,
                "phase": phase,
                "role": self.role,
                "tool": SEARCH_TOOL,
                **fields,
            },
        )


def _is_search(name: Any) -> bool:
    return isinstance(name, str) and (name == SEARCH_TOOL or name.endswith(f"__{SEARCH_TOOL}"))


def _refused(result: Any) -> bool:
    """An error result whose text says the server does not hold a space the call named."""
    if not isinstance(result, Mapping) or result.get("status") != "error":
        return False
    text = "".join(
        str(block.get("text"))
        for block in result.get("content") or []
        if isinstance(block, Mapping) and block.get("text") is not None
    )
    return refuses_spaces(text)
