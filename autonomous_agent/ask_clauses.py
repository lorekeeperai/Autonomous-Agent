"""Acceptance criteria per clause of the ask.

A requirement set that carries many more criteria than the ask has statements has grown past the ask:
each criterion no clause supports is work nobody asked for. `clauses` splits the ask into its
statements, `ratio` divides the set's criteria by them, and inside a Business run `RequirementSet`'s
validator refuses the **first** answer whose ratio is above `criteria_per_clause_max` (one re-ask in the
same conversation) and accepts the next whatever its ratio, marking the set `ask_ratio_reasked`.
Outside a Business run nothing refuses - a recorded `requirements.json`, the gates' own parse.

The ask is the text the operator gave, never what was put around it: `run_ask` reads the run's seed
record, else the ask section of the run's prompt document, else the text it is handed; `bare_ask`
strips one text - a rendered prompt document to its ask section, a prompt to what precedes a setup
section appended after a rule. The validator strips the text the Business run was armed with
(`scope_basis.SCOPE_BASIS_STATE`, which keeps the whole prompt for the scope-basis check); the re-ask
budget rides that state, so one run has one budget. The check counts criteria and removes nothing:
surfaces, scope terms and criteria are the role's own.

This module imports nothing from `contracts` at runtime (contracts imports it from inside the validator).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The trace phase of the gate's record, and the kind of its standing finding.
ASK_RATIO_PHASE = "ask_ratio"
#: The attribute of the armed scope-basis state that holds this check's budget.
_STATE_ATTRIBUTE = "ask_ratio"

_DONE_WHEN = re.compile(r"\bdone[\s-]+when\b\s*:?\s*", re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_HEADING = re.compile(r"^\s*#{1,6}\s")
#: A sentence ends at `.`, `!` or `?` followed by white space; the abbreviations are protected first.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_ABBREVIATIONS = re.compile(
    r"\b(e\.g|i\.e|etc|vs|cf|approx|incl|no)\.(?=\s+(?-i:[^A-Z\s]))", re.IGNORECASE
)
_DOT = "\x00"
#: The run's seed record and the key of the operator's text in it.
SEED_RECORD = "seed.json"
_SEED_PROMPT = "prompt"
#: The line-map row of a prompt document that declares where the ask is: its first and last line.
_ASK_ROW = re.compile(r"^\| (\d+)–(\d+) \| \*\*the ask\*\*", re.MULTILINE)
#: A rule on its own line after a blank line: where a caller's appended setup section starts.
_SETUP_RULE = re.compile(r"\n[ \t]*\n-{3,}[ \t]*\n")


@dataclass
class AskRatioState:
    """One Business run's re-ask budget for this check: `rejections` is 0 or 1."""

    rejections: int = 0


def _statement(text: str) -> str:
    cleaned = " ".join(text.replace(_DOT, ".").split()).strip(" .!?;:")
    return cleaned if any(ch.isalnum() for ch in cleaned) else ""


def clauses(ask: str) -> list[str]:
    """The ask's statements, in order: its sentences (a line break ends one, a heading line is none),
    and for a done-when sentence its `;`-separated parts. Pure, never raises; `[]` for an empty ask.
    """
    found: list[str] = []
    for line in str(ask or "").splitlines():
        if _HEADING.match(line):
            continue
        line = _ABBREVIATIONS.sub(lambda m: m.group(1) + _DOT, _BULLET.sub("", line))
        for sentence in _SENTENCE_END.split(line):
            marker = _DONE_WHEN.search(sentence)
            if marker is None:
                parts = [sentence]
            else:
                parts = [sentence[: marker.start()], *sentence[marker.end() :].split(";")]
            found += [s for s in (_statement(part) for part in parts) if s]
    return found


def _declared_ask(document: str) -> str | None:
    """The section a rendered prompt document's line map calls the ask; `None` when the map declares
    none (all of the prompt is the ask) or the text is no prompt document."""
    from autonomous_agent.ledger import PROMPT_BEGIN, prompt_from_document

    prompt = prompt_from_document(document)
    if prompt is None:
        return None
    row = _ASK_ROW.search(document.split(PROMPT_BEGIN, 1)[0])
    if row is None:
        return None
    count = int(row.group(2)) - int(row.group(1)) + 1
    lines = prompt.splitlines(keepends=True)
    return "".join(lines[:count]) if 0 < count <= len(lines) else None


def document_ask(text: str) -> str | None:
    """The ask out of a rendered prompt document: the section its line map declares, else the whole
    prompt between the markers. `None` when `text` is not a prompt document. Never raises."""
    try:
        from autonomous_agent.ledger import prompt_from_document

        document = str(text or "")
        declared = _declared_ask(document)
        return declared if declared is not None else prompt_from_document(document)
    except Exception:  # noqa: BLE001 - an unreadable document is "not a document"
        return None


def bare_ask(text: str) -> str:
    """The ask in one text: a rendered prompt document's ask section; else the text before its last
    appended setup section (a rule on its own line after a blank line, with text under it); else the
    text as given. Pure, never raises."""
    given = str(text or "")
    found = document_ask(given)
    if found is not None:
        return found
    cut = None
    for cut in _SETUP_RULE.finditer(given):
        pass
    if cut is not None and given[: cut.start()].strip() and given[cut.end() :].strip():
        return given[: cut.start()] + "\n"
    return given


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001 - a missing or unreadable file is "nothing recorded"
        return ""


def _seed_prompt(run_dir: Path) -> str:
    try:
        prompt = json.loads(_read(run_dir / SEED_RECORD) or "{}").get(_SEED_PROMPT)
    except Exception:  # noqa: BLE001 - a malformed record is "nothing recorded"
        return ""
    return prompt if isinstance(prompt, str) and prompt.strip() else ""


def run_ask(run_dir: Any, fallback: str = "") -> str:
    """The operator's text of the run in `run_dir`. Never raises.

    The seed record's prompt comes first: cut to the ask section when the run's prompt document declares
    one that opens it, whole when the document declares none, cut by `bare_ask` when there is no
    document. Without a seed record the prompt document's ask section; without either, `fallback`
    through `bare_ask`.
    """
    try:
        from autonomous_agent.ledger import RUN_INPUT_DOCUMENT, prompt_from_document

        root = Path(run_dir)
        seed = _seed_prompt(root)
        document = _read(root / RUN_INPUT_DOCUMENT)
        declared = _declared_ask(document)
        whole = prompt_from_document(document)
        if seed:
            if declared is not None and seed.startswith(declared.rstrip("\n")):
                return declared
            return seed if whole is not None else bare_ask(seed)
        if whole is not None:
            return declared if declared is not None else whole
    except Exception:  # noqa: BLE001, S110 - no run record to read: the text given is the ask
        pass
    return bare_ask(fallback)


def criteria_count(requirement_set: Any) -> int:
    """Every acceptance criterion of the set, an `Assumed:` one included."""
    return sum(
        len(getattr(req, "acceptance_criteria", None) or ())
        for req in getattr(requirement_set, "requirements", None) or ()
    )


def ratio(requirement_set: Any, ask: str) -> float:
    """Criteria per clause of the ask; `0.0` when the ask has no clause (nothing is judged)."""
    count = len(clauses(ask))
    return criteria_count(requirement_set) / count if count else 0.0


def threshold() -> float:
    """`Settings.criteria_per_clause_max` of this process's environment; the project file's default
    when the settings cannot be read. Never raises."""
    from autonomous_agent.config import DEFAULT_CRITERIA_PER_CLAUSE_MAX, Settings

    try:
        return float(Settings.from_env().criteria_per_clause_max)
    except Exception:  # noqa: BLE001 - an unreadable configuration never costs the answer
        return float(DEFAULT_CRITERIA_PER_CLAUSE_MAX)


def above(value: float, maximum: float) -> bool:
    """Whether `value` is over `maximum`; a `maximum` of 0 or less switches the check off."""
    return maximum > 0 and value > maximum


def state_of(scope_state: Any) -> AskRatioState:
    """This check's budget on one armed Business run, created on first use."""
    state = getattr(scope_state, _STATE_ATTRIBUTE, None)
    if not isinstance(state, AskRatioState):
        state = AskRatioState()
        setattr(scope_state, _STATE_ATTRIBUTE, state)
    return state


def reask_message(criteria: int, clause_count: int, maximum: float) -> str:
    """The one refusal: the ratio, the threshold, and what to do with an unsupported criterion."""
    value = criteria / clause_count
    return (
        f"The requirements carry {criteria} acceptance criteria for the {clause_count} clauses of the "
        f"ask: {value:.2f} criteria per clause, above the threshold of {maximum}. For every criterion "
        "no clause of the ask supports, drop it or mark it as an assumption (its text starts "
        "`Assumed:`); keep every criterion a clause does support. Do not remove an existing surface "
        "or a scope term for this. If you still judge every criterion supported, answer again "
        "unchanged - this is asked once."
    )


def check_requirement_set(requirement_set: Any) -> None:
    """`RequirementSet`'s after-validator body. Inert outside a Business run, where the set keeps the
    mark it was loaded with. Inside one the mark is this run's: the first validated answer above the
    threshold raises (the refusal the SDK hands back to the model), a later one is accepted."""
    from autonomous_agent.scope_basis import SCOPE_BASIS_STATE

    scope_state = SCOPE_BASIS_STATE.get()
    if scope_state is None:
        return
    state = state_of(scope_state)
    if getattr(requirement_set, "status", None) == "validated" and state.rejections < 1:
        clause_count = len(clauses(bare_ask(scope_state.ask)))
        criteria = criteria_count(requirement_set)
        maximum = threshold()
        if clause_count and above(criteria / clause_count, maximum):
            state.rejections += 1
            raise ValueError(reask_message(criteria, clause_count, maximum))
    requirement_set.ask_ratio_reasked = bool(state.rejections)


def gate_record(requirement_set: Any, ask: str) -> dict[str, Any]:
    """The requirements gate's event for one validated set. Pure, never raises on a validated set."""
    return {
        "node": "req_gate",
        "phase": ASK_RATIO_PHASE,
        "clauses": len(clauses(ask)),
        "criteria": criteria_count(requirement_set),
        "ratio": round(ratio(requirement_set, ask), 2),
        "reasked": bool(getattr(requirement_set, "ask_ratio_reasked", False)),
    }
