"""An exclusion with an estate surface must be grounded in the ask.

One sentence of an ask can be read as naming a surface or not, and an exclusion on an assumption
can drop a surface the ask asks for; an exclusion the ask itself states (*"never by card"*) is
legitimate, so the finding alone cannot refuse.

So an excluded `ScopeTerm` states its `basis` - `ask` (with the ask's words in `basis_quote`) or
`assumption` - and the term's `ask_phrase` (the ask's words it answers). `exclusion_issues` is the pure
check; inside a Business run `RequirementSet`'s validator refuses the **first** answer with issues (one
re-ask in the same conversation) and accepts the second, writing what was re-asked and
what is still unresolved onto the set. Outside a Business run nothing is armed and nothing refuses - a
recorded `requirements.json`, the gates' own parse.

This module imports nothing from `contracts` at runtime (contracts imports it from inside the validator),
so the check stays a function of plain attributes.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

#: The issue kinds.
MISSING_BASIS = "missing_basis"
QUOTE_NOT_IN_ASK = "quote_not_in_ask"
ASSUMED_EXCLUSION = "assumed_exclusion"


@dataclass
class ScopeBasisState:
    """One Business run's re-ask budget: armed by `ScopeBasisHook`, read by `RequirementSet`'s validator.
    `rejections` is 0 or 1; `reasked` names `"<requirement> <term>"` for every term the refusal named.
    """

    ask: str
    rejections: int = 0
    reasked: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)


#: `None` outside a Business run, where the validator never refuses.
SCOPE_BASIS_STATE: ContextVar[ScopeBasisState | None] = ContextVar(
    "scope_basis_state", default=None
)


@dataclass(frozen=True)
class BasisIssue:
    """One excluded term the ask does not ground: its kind, where it is, and one sentence naming it."""

    kind: str
    requirement: str
    term: str
    surfaces: tuple[str, ...]
    ask_phrase: str
    basis_quote: str

    @property
    def label(self) -> str:
        return f"{self.requirement} {self.term}"

    @property
    def text(self) -> str:
        where = f"{self.requirement} '{self.term}'"
        if self.kind == MISSING_BASIS:
            return f"{where} is excluded with no basis: say whether the ask forbids it or you assumed it"
        if self.kind == QUOTE_NOT_IN_ASK:
            return (
                f"{where} is excluded on the ask's words, but the ask does not contain "
                f"'{self.basis_quote}'"
            )
        return (
            f"{where} is excluded on an assumption although the ask asks for '{self.ask_phrase}' and the "
            f"estate delivers it on {', '.join(self.surfaces)}"
        )


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())


def in_ask(phrase: str, ask: str) -> bool:
    """`phrase` occurs in `ask`, ignoring case and whitespace; an empty phrase never does."""
    p = _norm(phrase)
    return bool(p) and p in _norm(ask)


def _surfaces(evidence: Iterable[str]) -> tuple[str, ...]:
    # Imported here, not at the top: `nodes.scope` imports `contracts`, which imports this module.
    from autonomous_agent.nodes.scope import surface_of

    return tuple(dict.fromkeys(s for s in (surface_of(str(e)) for e in evidence) if s))


def exclusion_issues(requirements: Iterable[Any], ask: str) -> list[BasisIssue]:
    """Every excluded scope term the ask does not ground, in requirement order. Pure, never raises.

    * no `basis` -> `missing_basis`;
    * `basis: ask` whose `basis_quote` is not in the ask -> `quote_not_in_ask`;
    * `basis: assumption` with evidence (a surface in the estate) whose `ask_phrase` is in the ask ->
      `assumed_exclusion` - the agent excluded the surface that delivers an outcome the ask names.

    An empty ask judges nothing: a run whose `prompt.md` could not be read is never refused for it.
    """
    if not (ask or "").strip():
        return []
    issues: list[BasisIssue] = []
    for req in requirements or ():
        for t in getattr(req, "scope_terms", None) or ():
            if getattr(t, "resolution", None) != "excluded":
                continue
            basis = getattr(t, "basis", None)
            evidence = list(getattr(t, "evidence", None) or ())
            kind: str | None = None
            if basis is None:
                kind = MISSING_BASIS
            elif basis == "ask":
                if not in_ask(getattr(t, "basis_quote", ""), ask):
                    kind = QUOTE_NOT_IN_ASK
            elif evidence and in_ask(getattr(t, "ask_phrase", ""), ask):
                kind = ASSUMED_EXCLUSION
            if kind is not None:
                issues.append(
                    BasisIssue(
                        kind=kind,
                        requirement=str(getattr(req, "id", "?")),
                        term=str(getattr(t, "term", "")),
                        surfaces=_surfaces(evidence),
                        ask_phrase=str(getattr(t, "ask_phrase", "") or ""),
                        basis_quote=str(getattr(t, "basis_quote", "") or ""),
                    )
                )
    return issues


def reask_message(issues: Iterable[BasisIssue]) -> str:
    """The one refusal: each term named, then the two ways to resolve it. Asked once; the next answer is
    accepted whatever it says."""
    lines = [
        (
            "Some excluded scope terms are not grounded in the ask. For each, either set its resolution to "
            "in_scope (the surface delivers the outcome the ask names), or keep it excluded with basis 'ask' "
            "and a basis_quote copied verbatim from the ask that rules it out. If you still judge the "
            "exclusion right on an assumption, answer again unchanged - this is asked once:"
        )
    ]
    lines += [f"- {issue.text}" for issue in issues]
    return "\n".join(lines)


def arm(ask: str) -> tuple[ScopeBasisState, Token[ScopeBasisState | None]]:
    """Arm a fresh state for one Business run; `disarm(token)` when the run ends."""
    state = ScopeBasisState(ask=ask)
    return state, SCOPE_BASIS_STATE.set(state)


def disarm(token: Token[ScopeBasisState | None]) -> None:
    try:
        SCOPE_BASIS_STATE.reset(token)
    except ValueError:  # a token from another context: leave the var to that context
        SCOPE_BASIS_STATE.set(None)


def check_requirement_set(requirement_set: Any) -> None:
    """`RequirementSet`'s after-validator body. Inert outside a Business run and on a blocked set. Inside
    one: the first answer with issues raises (the refusal the SDK hands back to the model); a later answer
    is accepted, and the terms re-asked and the issues left are written onto the set."""
    state = SCOPE_BASIS_STATE.get()
    if state is None or getattr(requirement_set, "status", None) != "validated":
        return
    issues = exclusion_issues(requirement_set.requirements, state.ask)
    if issues and state.rejections < 1:
        state.rejections += 1
        state.reasked = list(dict.fromkeys(i.label for i in issues))
        raise ValueError(reask_message(issues))
    state.unresolved = [i.text for i in issues]
    requirement_set.scope_reasked = list(state.reasked)
    requirement_set.scope_unresolved_basis = list(state.unresolved)


# --- the hook: arm the check for one Business run, record the re-ask ----------------------------

#: The trace event a Business run writes when its one scope re-ask fired.
SCOPE_REASK_PHASE = "scope_reask"


def _invocation_text(event: Any) -> str:
    """The text the agent was given for this invocation: every `text` block of the event's messages,
    else of the agent's last user message. `""` when there is none."""
    messages = getattr(event, "messages", None) or []
    if not messages:
        agent_messages = getattr(getattr(event, "agent", None), "messages", None) or []
        messages = [m for m in agent_messages if isinstance(m, dict) and m.get("role") == "user"][
            -1:
        ]
    parts: list[str] = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        for block in content or ():
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
    return "\n".join(parts)


class ScopeBasisHook:
    """Arms `SCOPE_BASIS_STATE` on `BeforeInvocationEvent` with the run's ask (`prompt.md`, else the text
    of the invocation) and disarms it on `AfterInvocationEvent`, writing one `<role>`/`scope_reask` event
    when the re-ask fired. Registered on the Business agent only. Never raises: a hook that failed would
    lose the role's run for a record."""

    def __init__(self, role: str, ledger: Any) -> None:
        self.role = role
        self.ledger = ledger
        self._armed: tuple[ScopeBasisState, Token[ScopeBasisState | None]] | None = None

    def register_hooks(self, registry: Any, **kwargs: Any) -> None:
        from strands.hooks import AfterInvocationEvent, BeforeInvocationEvent

        registry.add_callback(BeforeInvocationEvent, self._before)
        registry.add_callback(AfterInvocationEvent, self._after)

    def _ask(self, event: Any) -> str:
        try:
            from autonomous_agent.nodes.scope import ask_text

            ask = ask_text(self.ledger) if self.ledger is not None else ""
        except Exception:  # noqa: BLE001 - no ask from the document; fall back to the invocation
            ask = ""
        return ask or _invocation_text(event)

    def _before(self, event: Any) -> None:
        try:
            self._armed = arm(self._ask(event))
        except Exception:  # noqa: BLE001 - unarmed means "no re-ask", never a failed role
            self._armed = None

    def _after(self, event: Any) -> None:
        armed, self._armed = self._armed, None
        if armed is None:
            return
        state, token = armed
        disarm(token)
        if not state.rejections:
            return
        try:
            from autonomous_agent.activity import log_audit_event

            log_audit_event(
                self.ledger,
                {
                    "node": self.role,
                    "phase": SCOPE_REASK_PHASE,
                    "role": self.role,
                    "reasked": list(state.reasked),
                    "unresolved": len(state.unresolved),
                    "unresolved_issues": list(state.unresolved),
                },
            )
        except Exception:  # noqa: BLE001, S110 - a record, never the role's outcome
            pass
