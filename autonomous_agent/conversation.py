"""`conversation`: a role's conversation stays whole between its invocations.

**What it answers.** `Agent._run_loop` ends every invocation - a failed one too - with
`self.conversation_manager.apply_management(self)` (`strands/agent/agent.py`), and an Agent built
without a manager gets `SlidingWindowConversationManager(window_size=40)`, which then drops the
oldest messages beyond its window, in place. Within one invocation that never runs (`per_turn` is
off); when a role is invoked a **second** time on the same conversation, a re-ask
(`agent_main._reask_until`, the validator and scope re-asks, the segmented sketch's, the
integration pass's report re-ask) would run on a tail that has lost the task, can open with an
assistant message, and replays reasoning blocks the provider refuses once anything before them
changed (`Invalid signature in thinking block ... bound to a different conversation`).

**What it does.** `whole_conversation()` returns the manager every role Agent is built with
(`roles/factory.py`, every `Agent(...)` there): the SDK's sliding window with its end-of-invocation
management a no-op. Nothing else is taken away: a real context overflow still reaches
`reduce_context(agent, e=...)`, which truncates the oldest tool results first and trims after - and,
because either edit changes what precedes every reasoning block that is left, drops those blocks in
the same step (`drop_reasoning`), which is the valid form of a rewrite for the provider ("drop
thinking blocks from the rewritten point onward").

One instance per Agent, never shared: the manager counts what it removed.
"""

from __future__ import annotations

from typing import Any

from strands.agent.conversation_manager import SlidingWindowConversationManager

#: What an assistant message that held nothing but reasoning keeps, so the roles still alternate.
REASONING_OMITTED = "(reasoning omitted)"


def drop_reasoning(messages: Any, *, start: int = 0) -> int:
    """Drop every `reasoningContent` block of `messages[start:]`, in place; return how many.

    A message left empty keeps one text block (`REASONING_OMITTED`). Anything that is not shaped like
    a message is skipped. Never raises.
    """
    dropped = 0
    if not isinstance(messages, list):
        return 0
    for message in messages[max(int(start), 0) :]:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        kept = [b for b in content if not (isinstance(b, dict) and "reasoningContent" in b)]
        if len(kept) == len(content):
            continue
        dropped += len(content) - len(kept)
        message["content"] = kept or [{"text": REASONING_OMITTED}]
    return dropped


class WholeConversationManager(SlidingWindowConversationManager):
    """The SDK's sliding window, minus the trim at the end of every invocation.

    `apply_management` is what `Agent._run_loop` calls in its `finally`; here it does nothing, so a
    second invocation on the same Agent sees the conversation the first one left. `reduce_context`
    is the SDK's own - the overflow recovery the event loop calls with the provider's error - and
    after a reduction that changed the history the reasoning blocks left are dropped, counted in
    `reasoning_dropped`.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        #: Reasoning blocks dropped by overflow reductions on this Agent, in total.
        self.reasoning_dropped = 0

    def apply_management(self, agent: Any, **kwargs: Any) -> None:
        return None

    def reduce_context(self, agent: Any, e: Exception | None = None, **kwargs: Any) -> None:
        super().reduce_context(agent, e, **kwargs)
        # Reached only when the reduction did not raise. A reduction that found nothing to do
        # (`e is None`, no trim point) left the history as it was; dropping then is still a valid
        # removal ("removing all of them"), and the next request cannot be refused for it.
        self.reasoning_dropped += drop_reasoning(getattr(agent, "messages", None))


def whole_conversation() -> WholeConversationManager:
    """A new manager for one role Agent (`conversation_manager=whole_conversation()`)."""
    return WholeConversationManager()
