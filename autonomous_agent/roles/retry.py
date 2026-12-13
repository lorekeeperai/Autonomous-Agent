"""Bounded retry around a role's model call, for provider failures that are not decisions.

A transient provider error - a read timeout, a 5xx, a throttle - is not a decision the pipeline can
make and there is nothing for a human to resolve, so it gets a bounded retry rather than a halt.

Three properties this module holds:

- **It is the SDK's own retry policy, widened by exactly one predicate.** Strands already retries
  model calls through a hook (`ModelRetryStrategy`, registered on every `Agent`), and it
  invites `is_retryable` to be overridden. Its default answers True for `ModelThrottledException`
  only, so a read timeout would reach run level with nothing having tried again. Reusing the SDK's
  ladder keeps throttling behaving as the SDK intends.
- **Retries are bounded, and the bound is configurable** (`config.RETRY_ATTEMPTS_ENV`). A retry is
  **one model call re-issued**, to the same role, with the same input, in
  place. It buys no second opinion and no second pass — each role still runs exactly once, which the
  acyclic graph enforces and no configuration here can reach — and it must never become a way to
  obtain one. Two guards: this module reads **no** environment (the value arrives as a
  parameter from `config.py`), and `MIN_MODEL_RETRY_ATTEMPTS` stops a misconfiguration meaning "never
  call the model at all".
- **What a retry spends is visible.** A retried call bills a second full request, so each retry
  appends a `trace.jsonl` event and increments `ledger["model_retries"][role]`. A silent retry would
  leave the run's own record claiming one call where two were paid for.

The allowlist of retryable failures is deliberately a list of types and codes rather than a bare
`except`: a `ValidationException`, a `MaxTokensReachedException`, a schema `ValidationError` and a
`GuardrailViolation` are all deterministic, and retrying one pays again for the identical answer.

**The policy has two branches, and a call that finally fails leaves the request behind.**

- **An `unclear` failure** — the provider said nothing about *these bytes*: a 5xx, an event-stream
  error, a throttle, a dropped socket — takes the bounded ladder: by default one call retried once,
  and a deployment that meets longer outages raises the bound.
- **A `clear` failure** — the provider refused the request and would refuse it identically — gets
  **one** attempt at changing the request (`MAX_REQUEST_FIXES`) and then one more paid call. With no
  repair available it is not retried at all.
- **Either way, when nothing will try again, the request is written down**: sizes and classification to
  `trace.jsonl` under `phase: "exhausted"`, and the prompt itself to `failed-request-<role>.md`. The
  split is forced rather than chosen — `trace.jsonl` masks by key and truncates at 512 characters a
  string and 8 KB an event, and three consumers depend on those bounds, so a prompt cannot go in it.
  Stopping needs no code here: the exception is already on its way to `cli._drive_or_halt`.

**Read `_RETRYABLE_CODES_FOLDED` before touching the classification:** a Bedrock 5xx raised inside
a `converse_stream` arrives with a lower-cased code and **no HTTP status at all**, so the code
comparison is case-insensitive.
"""

from __future__ import annotations

import json
import logging
import random
import re
from typing import Any

# botocore ships no py.typed marker, so mypy cannot see these classes. Ignored at the import rather
# than by relaxing the project's mypy configuration for every module: the names are load-bearing here
# and nowhere else, and botocore is a transitive dependency this package does not declare.
from botocore.exceptions import (  # type: ignore[import-untyped]
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
    ResponseStreamingError,
)
from strands.event_loop._retry import ModelRetryStrategy
from strands.hooks.events import AfterModelCallEvent
from strands.types.exceptions import ModelThrottledException
from urllib3.exceptions import ProtocolError
from urllib3.exceptions import TimeoutError as Urllib3TimeoutError

from autonomous_agent import project_config
from autonomous_agent.activity import truncate
from autonomous_agent.conversation import REASONING_OMITTED, drop_reasoning
from autonomous_agent.history import find_orphaned_tool_uses, repair_orphaned_tool_uses
from autonomous_agent.ledger import RunLedger, append_trace, write_artifact
from autonomous_agent.retry_budget import (
    MODEL_RETRY_ATTEMPTS,
    MODEL_RETRY_INITIAL_DELAY,
    MODEL_RETRY_MAX_DELAY,
    RETRY_BACKOFF_RECORD,
    SERVICE_RETRY_ATTEMPTS,
    SERVICE_RETRY_INITIAL_DELAY,
    SERVICE_RETRY_JITTER,
    SERVICE_RETRY_MAX_DELAY,
    SERVICE_RETRY_MAX_WAIT_S,
    retry_budget_record,
    service_wait_ceiling_s,
)

#: Debug-level only, and never a raise: every failure in this module is a note about a failure, and
#: the run's `HALT.md` is the record that must survive.
logger = logging.getLogger(__name__)

__all__ = [
    "MODEL_RETRY_ATTEMPTS",
    "MODEL_RETRY_INITIAL_DELAY",
    "MODEL_RETRY_MAX_DELAY",
    "RETRY_BACKOFF_RECORD",
    "SERVICE_RETRY_ATTEMPTS",
    "SERVICE_RETRY_INITIAL_DELAY",
    "SERVICE_RETRY_JITTER",
    "SERVICE_RETRY_MAX_DELAY",
    "SERVICE_RETRY_MAX_WAIT_S",
    "TransientModelRetry",
    "build_model_retry",
    "classify",
    "client_retries",
    "failure_record",
    "retry_budget_record",
    "service_wait_ceiling_s",
]

#: The **default** total attempts for one model call, retries included — one call, retried once.
#: The resolved value arrives as `max_attempts` from `config.RoleModel.retry_attempts`;
#: **this module reads no environment of its own**.
#:
#: Worst-case backoff at the default is a single 4 s wait;
#: any value set high enough to matter should be checked against `AA_EXECUTION_TIMEOUT`, since the
#: graph's budget bounds the whole run and not one call.
#: The three figures live in `autonomous_agent.retry_budget`, beside the
#: model-service ladder (`SERVICE_RETRY_*`), so a settings record can name them without importing
#: this package; they are re-exported here.

#: Transport failures, which cost nothing to have happened and everything to abort a run over.
#:
#: Both spellings of a read timeout are here on purpose. botocore's `ReadTimeoutError` is what a
#: timeout on the *request* raises; a read timeout *inside* a `converse_stream` event stream is
#: urllib3's, whose message is `AWSHTTPSConnectionPool(host=…): Read timed out.` rather than
#: botocore's "Read timeout on endpoint URL" — it is raised while iterating the raw response,
#: which never passes through the wrapper that would translate it.
TRANSIENT_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
    ReadTimeoutError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ConnectionClosedError,
    ResponseStreamingError,
    Urllib3TimeoutError,
    ProtocolError,
)

#: Bedrock error codes that mean "not now" rather than "not ever". Throttling normally arrives as a
#: `ModelThrottledException` (the SDK translates it) but is listed anyway, because a throttle raised
#: from inside an event stream arrives as an `EventStreamError`, which is a `ClientError` and is not
#: translated. Any 5xx is retried in addition to these, since a server-side failure is by definition
#: not a statement about the request.
RETRYABLE_ERROR_CODES = frozenset(
    {
        "InternalFailure",
        "InternalServerException",
        "ModelNotReadyException",
        "ModelStreamErrorException",
        "ModelTimeoutException",
        "RequestTimeout",
        "RequestTimeoutException",
        "ServiceUnavailable",
        "ServiceUnavailableException",
        "ThrottlingException",
        "TooManyRequestsException",
    }
)

#: The set above, case-folded: the comparison is case-insensitive.
#:
#: Bedrock spells the *same* condition two ways depending on where it is raised. A failure of the HTTP
#: request arrives as `InternalServerException`; the identical failure raised **inside** a
#: `converse_stream` event stream arrives as an `EventStreamError` whose `Code` is
#: `internalServerException`, lower-cased on the first letter. The `>= 500` fallback cannot catch
#: the second spelling: an event-stream error carries **no `ResponseMetadata` at all** —
#: `EventStreamError.response` is `{"Error": {...}}` and nothing else — because the HTTP response
#: had already returned 200 before the stream failed, so its status reads `0`.
_RETRYABLE_CODES_FOLDED = frozenset(code.casefold() for code in RETRYABLE_ERROR_CODES)

#: What a failure is, for the two-branch policy. `UNCLEAR` means the
#: provider did not tell us anything about *this request* — a 5xx, a throttle, a dropped socket — so
#: the same bytes may well succeed and the bounded ladder applies. `CLEAR` means the provider refused
#: the request and would refuse it identically, so retrying unchanged buys nothing and pays twice; it
#: is retried **only** if something here can first change the request, and then only once.
CLASS_UNCLEAR = "unclear"
CLASS_CLEAR = "clear"
#: The part of "unclear" that is the model service saying "not now" - a 503
#: "service unavailable" or a throttle (429). Retried like `CLASS_UNCLEAR`, on `SERVICE_RETRY_*`.
CLASS_TRANSIENT = "transient"
TRANSIENT_SERVICE_CODES = frozenset(
    code.casefold()
    for code in (
        "ServiceUnavailable",
        "ServiceUnavailableException",
        "ThrottlingException",
        "TooManyRequestsException",
        "ModelNotReadyException",
    )
)
TRANSIENT_SERVICE_STATUSES = frozenset({429, 503})

#: How many times one role's request may be *repaired* and re-issued in a single invocation. One.
#: A second repair would mean the first was wrong, and a repair loop is how a bounded retry becomes an
#: unbounded one — the property this module's docstring exists to protect.
MAX_REQUEST_FIXES: int = project_config.default("retry.max_request_fixes")

#: Substrings that identify the one deterministic failure this module can actually repair: a
#: `ValidationException` naming a `tool_use` with no answering `tool_result`.
#: `history.py` already prevents it on the way out
#: (`BeforeModelCallEvent`); this is the same repair applied **reactively**, for the case where the
#: request went out malformed anyway and the provider is the thing that noticed.
_FIXABLE_VALIDATION_MARKERS = ("tool_use", "tooluse")

#: The document a run leaves when a model call has finally failed, one per role so two roles' failures
#: in one run directory cannot overwrite each other.
#:
#: **One per *recorder*.** A role that runs as several instances records under
#: `config.role_label(role, slice)`, so this becomes `failed-request-developer[S1].md`: two
#: instances failing in one run each keep their document. Nothing here folds a label:
#: `ledger["model_retries"]` gains a key per instance. The attempt counter lives on the strategy
#: instance, not in a role-keyed record, so instances never share a strategy: one per Agent.
FAILED_REQUEST_ARTIFACT = "failed-request-{role}.md"

#: `trace.jsonl` phase for "this call is not being retried and the exception is about to propagate".
#: Not `error`: that is a *key* on a tool result. Not `retry`: that is the opposite outcome.
PHASE_EXHAUSTED = "exhausted"

#: The two phases of a turn re-sent without a reasoning block the provider
#: rejected, and the `reason` the first carries. `node: "model"`, like `retry` and `exhausted`, and
#: like them neither `attempt` nor `result` nor `call`, so `recount_events` counts nothing for them.
PHASE_RESEND = "resend"
PHASE_RESEND_RESULT = "resend_result"
RESEND_REASON = "rejected_block"

#: Characters per token, this repo's own calibration. Every token figure derived from it is an
#: **estimate** and is labelled one wherever it is written; nothing here calls `count_tokens`.
_CHARS_PER_TOKEN = 4


def _is_transient_client_error(exception: ClientError) -> bool:
    """Whether a botocore client error is the provider saying "not now" rather than "not ever".

    Both tests are needed and neither is redundant. The code test catches an event-stream error, which
    carries no HTTP status; the status test catches a 5xx whose code is not in the set. See
    `_RETRYABLE_CODES_FOLDED` for why the code test is case-insensitive.
    """
    error = exception.response.get("Error", {}) or {}
    status = (exception.response.get("ResponseMetadata", {}) or {}).get("HTTPStatusCode") or 0
    code = str(error.get("Code") or "").casefold()
    return code in _RETRYABLE_CODES_FOLDED or int(status) >= 500


def _is_service_error(exception: ClientError) -> bool:
    """Whether the failure is "service unavailable" or throttling, by code (an event-stream error carries no
    status) or by status (a 503 or 429 under any code)."""
    error = exception.response.get("Error", {}) or {}
    status = (exception.response.get("ResponseMetadata", {}) or {}).get("HTTPStatusCode") or 0
    code = str(error.get("Code") or "").casefold()
    return code in TRANSIENT_SERVICE_CODES or int(status) in TRANSIENT_SERVICE_STATUSES


def classify(exception: BaseException) -> str:
    """`CLASS_TRANSIENT`, `CLASS_UNCLEAR` or `CLASS_CLEAR` for one model-call failure. Never raises.

    This is the *whole* of the two-branch policy's judgement, in one place, so that the branch a
    failure took is a thing a test can assert and a reader can look up rather than a shape spread
    across two predicates. `is_retryable` is a consequence of this rather than a second opinion.

    Deliberately **not** a guess: anything this cannot positively identify as provider-side is
    `CLASS_CLEAR`, which is the conservative answer because it costs a retry rather than spending one.
    """
    try:
        if isinstance(exception, ModelThrottledException):
            return CLASS_TRANSIENT
        if isinstance(exception, ClientError):
            if _is_service_error(exception):
                return CLASS_TRANSIENT
            return CLASS_UNCLEAR if _is_transient_client_error(exception) else CLASS_CLEAR
        if isinstance(exception, TRANSIENT_TRANSPORT_ERRORS):
            return CLASS_UNCLEAR
    # Blind on purpose: a classification that raises would abort the run it is judging.
    except Exception:  # noqa: BLE001
        return CLASS_CLEAR
    return CLASS_CLEAR


#: The classes of a failure record - a model-call failure's three
#: (`classify`) and three a session can end on that are no provider's answer.
CLASS_VALIDATION = "validation"
CLASS_GUARD = "guard"
CLASS_TIMEOUT = "timeout"
FAILURE_CLASSES: tuple[str, ...] = (
    CLASS_TRANSIENT,
    CLASS_CLEAR,
    CLASS_UNCLEAR,
    CLASS_VALIDATION,
    CLASS_GUARD,
    CLASS_TIMEOUT,
)
#: By name: the guard's and the session's refusals live in packages that import this one.
_GUARD_NAMES = frozenset({"GuardrailViolation", "WorkspaceNotMapped", "DeveloperWithoutShell"})
_VALIDATION_NAMES = frozenset(
    {"ValidationError", "StructuredOutputException", "MissingStructuredOutput"}
)
_CHAIN_LIMIT = 12
_MAX_RETRIES_WORDED = re.compile(r"reached max retries: (\d+)")


def _failure_chain(exception: BaseException) -> list[BaseException]:
    """`exception`, then what it wraps - a group's members, an event loop's
    `original_exception`, `__cause__`, `__context__` - each once, at most `_CHAIN_LIMIT`."""
    seen: list[BaseException] = []
    todo: list[Any] = [exception]
    while todo and len(seen) < _CHAIN_LIMIT:
        current = todo.pop(0)
        if not isinstance(current, BaseException) or any(current is known for known in seen):
            continue
        seen.append(current)
        if isinstance(current, BaseExceptionGroup):
            todo.extend(current.exceptions)
        todo.extend(
            [
                getattr(current, "original_exception", None),
                current.__cause__,
                current.__context__,
            ]
        )
    return seen


def _is_provider_failure(exception: BaseException) -> bool:
    return isinstance(
        exception, (ModelThrottledException, ClientError, *TRANSIENT_TRANSPORT_ERRORS)
    )


def failure_record(exception: BaseException) -> dict[str, Any]:
    """`{class, error_name, status_code}` for the failure that ended a session - what
    `agent_main` writes beside the failure's text (`output.json`'s `failure_record`) and the host
    reads instead of matching names in that text. The first link of the chain that is a provider
    failure decides (`classify`; `error_name` is the service's error code when it gave one,
    `status_code` its HTTP status); without one, the first guard refusal, timeout or validation
    failure; anything else is `clear` under the outermost exception's name. Never raises."""
    try:
        chain = _failure_chain(exception)
        for link in chain:
            if not _is_provider_failure(link):
                continue
            name, status = type(link).__name__, None
            if isinstance(link, ClientError):
                response = link.response if isinstance(link.response, dict) else {}
                code = (response.get("Error") or {}).get("Code")
                name = str(code) if code else name
                found = (response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
                status = (
                    int(found) if isinstance(found, int) and not isinstance(found, bool) else None
                )
            return {"class": classify(link), "error_name": name, "status_code": status}
        for link in chain:
            name = type(link).__name__
            if name in _GUARD_NAMES:
                return {"class": CLASS_GUARD, "error_name": name, "status_code": None}
            if isinstance(link, TimeoutError):
                return {"class": CLASS_TIMEOUT, "error_name": name, "status_code": None}
            if name in _VALIDATION_NAMES:
                return {"class": CLASS_VALIDATION, "error_name": name, "status_code": None}
        return {"class": CLASS_CLEAR, "error_name": type(exception).__name__, "status_code": None}
    except Exception:  # noqa: BLE001 - a record of a failure must not become one
        return {"class": CLASS_CLEAR, "error_name": "unknown", "status_code": None}


def client_retries(exception: BaseException) -> int | None:
    """How many times the provider client's own retry layer re-sent the request under
    the attempt that ended in `exception` (requests made = this + 1), or `None` when the failure
    does not say: botocore's `ResponseMetadata.RetryAttempts` on an error response, else the
    `reached max retries: n` of its message. Never raises."""
    try:
        chain = _failure_chain(exception)
        for link in chain:
            response = getattr(link, "response", None)
            meta = response.get("ResponseMetadata") if isinstance(response, dict) else None
            found = meta.get("RetryAttempts") if isinstance(meta, dict) else None
            if isinstance(found, int) and not isinstance(found, bool):
                return found
        for link in chain:
            worded = _MAX_RETRIES_WORDED.search(str(link))
            if worded:
                return int(worded.group(1))
    except Exception:  # noqa: BLE001
        return None
    return None


def prompt_size(system_prompt: Any, messages: Any) -> tuple[int, int]:
    """`(characters, estimated tokens)` of the request that failed. Never raises.

    Characters are counted, tokens are **estimated** at this repo's ~4-chars/token calibration and
    labelled as such everywhere they are written. The alternative — a real `count_tokens` call — would
    mean a network request on the failure path of a network request, which is the wrong place to need
    the provider to be healthy.

    Messages are serialised with `json.dumps(..., default=str)` so a payload holding bytes or an
    exotic block still yields a size rather than raising: an approximate size beats no size, and this
    runs while a run is already dying.
    """
    try:
        system = system_prompt if isinstance(system_prompt, str) else ""
        body = json.dumps(messages, default=str) if messages is not None else ""
        chars = len(system) + len(body)
    except Exception:  # noqa: BLE001 - see above; a lost figure must not become a lost halt
        return (0, 0)
    return (chars, chars // _CHARS_PER_TOKEN)


def _repair_request(agent: Any) -> str | None:
    """Apply the one repair this module has, in place, and say what it did. `None` if it did nothing.

    The repair is `history.repair_orphaned_tool_uses` — the same function the preventive
    `BeforeModelCallEvent` hook uses, called here against the conversation the provider has just
    refused. Reused rather than reimplemented on purpose: it already branches on the shape of the
    message after the orphan (insert / fold / decline), and a second implementation of that reasoning
    is how the two would drift into disagreeing about the same conversation.

    Reaching `agent.messages` is unsanctioned by the SDK's own hook contract and is the same reach
    `history.py` documents and pins against `strands-agents 1.52.0`.
    """
    try:
        messages = getattr(agent, "messages", None)
        if not isinstance(messages, list):
            return None
        orphans = find_orphaned_tool_uses(messages)
        if not orphans:
            return None
        outcome = repair_orphaned_tool_uses(messages, orphans)
        if not outcome.repaired:
            return None
        return f"answered {len(outcome.repaired)} orphaned toolUse block(s)"
    except Exception:  # noqa: BLE001 - a failed repair must leave the original failure intact
        return None


def _is_fixable(exception: BaseException) -> bool:
    """Whether the one registered repair could plausibly apply to this failure.

    Two lookups, because **a Bedrock `ValidationException` is not a Python type of that name** — it
    arrives as a `ClientError` whose error *code* is `ValidationException`. The SDK may also surface
    a translated exception class, so the type name is consulted too.

    Then matched on the provider's **message**, because the code is `ValidationException` for a dozen
    unrelated refusals and only the message says which one this is. Kept deliberately narrow: a false
    positive spends a paid call on a request nothing changed.
    """
    name = type(exception).__name__.casefold()
    code = ""
    if isinstance(exception, ClientError):
        code = str((exception.response.get("Error") or {}).get("Code") or "").casefold()
    if "validationexception" not in f"{name} {code}":
        return False
    text = str(exception).casefold()
    return any(marker in text for marker in _FIXABLE_VALIDATION_MARKERS)


#: The path the provider names in a refusal of one block: `messages.<i>.content.<j>`.
_BLOCK_PATH = re.compile(r"messages\.(\d+)\.content\.(\d+)")
#: The key of a reasoning block in a stored message (the provider's word for it is `thinking`).
_REASONING_KEY = "reasoningContent"


def rejected_reasoning_path(exception: BaseException) -> tuple[int, int] | None:
    """The `(message, block)` path of a validation refusal that rejects a **reasoning** block of
    the request's history, or `None` for every other failure.

    Three things must hold, each narrow on purpose (a re-send spends a paid call): the failure is
    the provider's `ValidationException` (the error code of a `ClientError`, or the class name -
    `_is_fixable`'s two lookups); its message says the block is a reasoning one whose signature it
    does not accept (`thinking` / `reasoning` and `signature`); and it names a block path. Never
    raises."""
    try:
        name = type(exception).__name__.casefold()
        code = ""
        if isinstance(exception, ClientError):
            code = str((exception.response.get("Error") or {}).get("Code") or "").casefold()
        if "validationexception" not in f"{name} {code}":
            return None
        text = str(exception)
        folded = text.casefold()
        if "signature" not in folded or not ("thinking" in folded or "reasoning" in folded):
            return None
        match = _BLOCK_PATH.search(text)
        if match is None:
            return None
        return int(match.group(1)), int(match.group(2))
    except Exception:  # noqa: BLE001 - an unreadable failure is not this one
        return None


def _is_reasoning(block: Any) -> bool:
    return isinstance(block, dict) and _REASONING_KEY in block


def locate_reasoning_block(messages: Any, path: tuple[int, int]) -> tuple[int, int] | None:
    """Where the block a refusal names sits in the stored conversation, or `None` when the path
    reaches no reasoning block.

    Two readings, in this order. **As written**: `messages[i]["content"][j]`. **Counted along the
    tool loop**: the provider's view of a turn that called tools is one assistant message holding
    every block of the loop - a refusal can name `messages.1.content.11` in a request
    whose message 1 holds three blocks, where block 11 counted from message 1 across the messages
    after it is the reasoning block of message 9 - so `j` is counted from the first block of
    message `i` over the content of every message from `i` on. A path that reaches something
    other than a reasoning block under both readings is not located. Never raises."""
    try:
        i, j = path
        if not isinstance(messages, list) or not 0 <= i < len(messages):
            return None
        direct = messages[i].get("content") if isinstance(messages[i], dict) else None
        if isinstance(direct, list) and 0 <= j < len(direct) and _is_reasoning(direct[j]):
            return i, j
        seen = 0
        for index in range(i, len(messages)):
            message = messages[index]
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            if j < seen + len(content):
                at = j - seen
                return (index, at) if _is_reasoning(content[at]) else None
            seen += len(content)
        return None
    except Exception:  # noqa: BLE001 - a conversation that cannot be read holds no located block
        return None


def drop_rejected_reasoning(messages: Any, path: tuple[int, int]) -> tuple[str, int]:
    """Remove the reasoning block a refusal names, in place: `(located, dropped)`.

    The named block goes, and with it every reasoning block **after** it: each of those was
    created with the removed block before it, and the provider refuses a block whose prefix
    changed (`conversation.drop_reasoning`'s rule, from the rewritten point onward). Reasoning
    blocks before it are kept - the request they were accepted in is unchanged up to them. When
    the path reaches no reasoning block (`located` is then `"unresolved"`), every reasoning block
    of the conversation goes: the form the provider's documentation names for a request whose
    prefix cannot be restored, and the one a forced request already sends
    (`roles/model.without_bound_reasoning`). **Only reasoning blocks are ever removed** - never a
    tool-use or tool-result block, whose removal would break the pairing; a message left empty
    keeps `conversation.REASONING_OMITTED`. `dropped` is 0 when there was nothing to remove.
    Never raises."""
    try:
        if not isinstance(messages, list):
            return "unresolved", 0
        found = locate_reasoning_block(messages, path)
        if found is None:
            return "unresolved", drop_reasoning(messages)
        index, at = found
        content = messages[index]["content"]
        kept = [
            block
            for position, block in enumerate(content)
            if position < at or not _is_reasoning(block)
        ]
        dropped = len(content) - len(kept)
        messages[index]["content"] = kept or [{"text": REASONING_OMITTED}]
        dropped += drop_reasoning(messages, start=index + 1)
        return f"messages.{index}.content.{at}", dropped
    except Exception:  # noqa: BLE001 - a failed rewrite must leave the original failure intact
        return "unresolved", 0


#: Delimiters around the two verbatim blocks, spelled the way `ledger.PROMPT_BEGIN`/`PROMPT_END` are
#: and for the same reason: a rule (`---`) does not mark a boundary once anything else in the
#: file uses one, and an end marker says where the prompt *stops*.
_PROMPT_BEGIN = "<!-- BEGIN VERBATIM -->"
_PROMPT_END = "<!-- END VERBATIM -->"


def failed_request_document(
    role: str,
    exception: BaseException,
    *,
    classification: str,
    attempts: int,
    of: int,
    chars: int,
    tokens: int,
    fixes: int,
    system_prompt: Any,
    messages: Any,
) -> str:
    """The `failed-request-<role>.md` body: what failed, how big the request was, and the request.

    **Why this document exists and `trace.jsonl` is not enough:** that log masks by key and truncates
    at 512 characters a string and 8 KB an event, and three consumers depend on those bounds. A prompt
    is the one thing that cannot be recorded there without breaking a guarantee, so the sizes go in the
    log and the bytes go here — which also means the log stays greppable and this file stays the only
    large thing a failure produces.

    The prompt is written **verbatim and unfenced**, for `ledger.prompt_document`'s reason: a request
    may contain a fence of its own, and a document that renders as a lie is worse than one that renders
    oddly. Markers delimit it instead.
    """
    head = "\n".join(
        [
            f"# Failed request — {role}",
            "",
            (
                f"**Role:** `{role}` · **Classification:** `{classification}` · "
                f"**Attempts:** {attempts} of {of} · **Repairs applied:** {fixes}"
            ),
            "",
            (
                f"**Request size:** {chars:,} characters, ~{tokens:,} tokens *(estimated at ~"
                f"{_CHARS_PER_TOKEN} chars/token, this repo's calibration — not measured with "
                "`count_tokens`)*"
            ),
            "",
            "## The error",
            "",
            f"`{type(exception).__name__}`",
            "",
            f"{exception}",
            "",
            "## What this document is, and is not",
            "",
            (
                "It is the request as this process held it when the call finally failed, kept so the "
                "failure can be reproduced without re-running the pipeline. It is **not** evidence of "
                "a defect in the request: an `unclear` classification means the provider said nothing "
                "about these bytes at all. Nothing here was masked — unlike `trace.jsonl`, which "
                "redacts by key — so treat it as sensitive if the request was."
            ),
            "",
            "## System prompt",
            "",
            _PROMPT_BEGIN,
            "",
            system_prompt if isinstance(system_prompt, str) else "(none recorded)",
            _PROMPT_END,
            "",
            "## Messages",
            "",
            _PROMPT_BEGIN,
            "",
        ]
    )
    try:
        body = json.dumps(messages, indent=2, default=str)
    except Exception:  # noqa: BLE001 - see `prompt_size`; a document beats a raise here
        body = "(the messages could not be serialised)"
    return f"{head}{body}\n{_PROMPT_END}\n"


class TransientModelRetry(ModelRetryStrategy):
    """The SDK's retry strategy, widened to transport failures and made visible in the run record.

    One instance per `Agent`, never shared: the base class keeps the attempt counter on itself, so a
    strategy shared between two roles' Agents would have one role's transport failures spending the
    other's budget. `roles.factory` builds one per role for that reason.
    """

    def __init__(
        self,
        role: str,
        ledger: RunLedger | None = None,
        *,
        max_attempts: int = MODEL_RETRY_ATTEMPTS,
        initial_delay: int = MODEL_RETRY_INITIAL_DELAY,
        max_delay: int = MODEL_RETRY_MAX_DELAY,
        service_attempts: int = SERVICE_RETRY_ATTEMPTS,
        service_initial_delay: int = SERVICE_RETRY_INITIAL_DELAY,
        service_max_delay: int = SERVICE_RETRY_MAX_DELAY,
        rng: random.Random | None = None,
    ) -> None:
        # Floored here as well as in `config.py` so a caller that
        # bypasses `Settings` cannot configure a strategy that never calls the model. Every figure this
        # class reports reads `self._max_attempts` rather than the module constant, so a configured
        # bound and the `of` in the trace cannot disagree.
        super().__init__(
            max_attempts=max(int(max_attempts), 1),
            initial_delay=initial_delay,
            max_delay=max_delay,
        )
        self.role = role
        self.ledger = ledger
        #: The two ladders - `(attempts, initial delay, ceiling)` - of which `_use_budget`
        #: installs one per failure: the service one for `CLASS_TRANSIENT`, the general one otherwise.
        self._general_budget = (self._max_attempts, initial_delay, max_delay)
        self._service_budget = (
            max(int(service_attempts), self._max_attempts),
            service_initial_delay,
            service_max_delay,
        )
        self._on_service_budget = False
        self._rng = rng if rng is not None else random.Random()
        #: One jitter draw per step of a ladder, so the wait slept is the wait recorded.
        self._jittered: dict[int, int] = {}
        #: Seconds this call's ladder has waited; bounded by `SERVICE_RETRY_MAX_WAIT_S`.
        self._waited = 0
        #: Repairs spent in this invocation, bounded by `MAX_REQUEST_FIXES`.
        self._fixes_applied = 0
        #: Set by `_handle_after_model_call` when a repair has just changed the request, and consumed
        #: by `is_retryable`. It exists because the SDK's ladder asks the predicate *whether* to retry
        #: but gives no seam for "retry because I have altered the request" — so the repair happens
        #: first and this flag is how the predicate learns it did. One retry per repair, by
        #: construction: the flag is cleared the moment it is read.
        self._repair_pending = False
        #: A turn re-sent without a rejected reasoning block is waiting for its outcome
        #: (`_resend_pending`); `_resend_spent` holds until a call succeeds, so one call is re-sent
        #: once and a later call of the same invocation may be re-sent again.
        self._resend_pending = False
        self._resend_spent = False

    def is_retryable(self, exception: Exception) -> bool:
        """True for an `unclear` failure, and for a `clear` one **only when a repair just landed**.

        `classify` is where the judgement of the two branches
        lives, so this reads as a consequence rather than a second opinion:

        - **`CLASS_UNCLEAR`** — a 5xx, an event-stream error, a throttle, a dropped socket. The
          provider said nothing about *these bytes*, so the same request may succeed and the bounded
          ladder applies unchanged. See `_RETRYABLE_CODES_FOLDED` for the case-insensitive
          comparison that makes this branch fire for an event-stream 5xx.
        - **`CLASS_CLEAR`** — deterministic. Retrying unchanged pays twice for the identical refusal,
          so the answer is False *unless* `_repair_pending` says the request is no longer identical.
          A clear failure with no registered repair still gets no retry, and is still left to the layer
          that can route it: a gate's named `halt_reason`, or `_drive_or_halt`'s HALT.md.

        `super().is_retryable` is consulted first so throttling keeps behaving exactly as the SDK
        intends, which is the property this class was built to preserve.
        """
        kind = classify(exception)
        if kind == CLASS_TRANSIENT:
            # Retried until the attempts or the total wait are spent.
            return not self._wait_spent()
        if super().is_retryable(exception):
            return True
        if kind == CLASS_UNCLEAR:
            return True
        pending, self._repair_pending = self._repair_pending, False
        return pending

    async def _handle_after_model_call(self, event: AfterModelCallEvent) -> None:
        """Delegate the decision, then record the retries this strategy asked for.

        The base class owns the policy — the attempt counter, the backoff, the reset on success — and
        reimplementing any of it here to get a hook for the trace would be duplicating the thing this
        class is deliberately inheriting. `event.retry` is checked before and after so that only the
        retries *this* strategy caused are recorded, not one another hook already requested.

        The event is written after the backoff has been slept, because the base class sleeps inside
        this callback. Predicting its decision in order to log earlier would mean restating the
        policy, which is the trade this method exists to avoid.
        """
        already_retrying = event.retry
        exception = event.exception
        # The outcome of a re-sent turn, then - on a refusal of a reasoning block of the
        # history - the one re-send. It is not a step of the ladder: no attempt, no wait, no repair.
        self._settle_resend(exception)
        if exception is None:
            self._resend_spent = False
        elif not already_retrying and self._maybe_resend(exception, event.agent):
            event.retry = True
            return
        # **Before the decision, because the decision reads the result.** A clear failure gets exactly
        # one chance to become a different request; the repair runs here rather than inside
        # `is_retryable` so that a predicate stays a predicate, and `_repair_pending` carries the
        # outcome across. Bounded by `MAX_REQUEST_FIXES`, so a repair that does not help cannot loop.
        repair: str | None = None
        if exception is not None and not already_retrying:
            self._use_budget(exception)
            repair = self._maybe_repair(exception, event.agent)
        await super()._handle_after_model_call(event)
        if event.retry and not already_retrying and exception is not None:
            self._waited += self._calculate_delay(self._current_attempt - 1)
            self._record(exception, repair=repair)
        elif exception is not None and not event.retry:
            # Nothing above this will try again, so the exception is about to leave the role and end
            # the run. This is the only place that knows both *that* and *what the request was*.
            self._document_exhaustion(event, exception)

    def _reset_retry_state(self) -> None:
        """Reset the SDK's attempt counter **and this class's repair budget** together.

        Overridden rather than left alone because the two are one policy: a fresh invocation gets a
        fresh ladder, so it must also get a fresh repair. Leaving the repair counter behind would make
        a role that succeeded after a repair unable to repair again on a later invocation — invisible
        today, since each role runs exactly once, and wrong the moment that stops being true.
        """
        super()._reset_retry_state()
        self._fixes_applied = 0
        self._repair_pending = False
        self._resend_pending = False
        self._resend_spent = False
        self._jittered = {}
        self._waited = 0

    def budget(self) -> dict[str, Any]:
        """This strategy's budget as a settings record carries it (`retry_budget_record`)."""
        return retry_budget_record(self._general_budget[0], self._service_budget[0])

    def _use_budget(self, exception: BaseException) -> None:
        """Install the ladder this failure is retried on - attempts, first wait, ceiling.
        The attempt counter is one: a call that met both kinds is bounded by the current kind's."""
        self._on_service_budget = classify(exception) == CLASS_TRANSIENT
        budget = self._service_budget if self._on_service_budget else self._general_budget
        self._max_attempts, self._initial_delay, self._max_delay = budget

    def _calculate_delay(self, attempt: int) -> int:
        """The SDK's doubling wait; on the service ladder lengthened by one random draw per step of
        up to `SERVICE_RETRY_JITTER` of it."""
        delay = super()._calculate_delay(attempt)
        if not self._on_service_budget:
            return delay
        if attempt not in self._jittered:
            self._jittered[attempt] = delay + self._rng.randint(
                0, int(delay * SERVICE_RETRY_JITTER)
            )
        return self._jittered[attempt]

    def _wait_spent(self) -> bool:
        """True when the next wait of the service ladder would pass `SERVICE_RETRY_MAX_WAIT_S`."""
        if not self._on_service_budget:
            return False
        upcoming = self._calculate_delay(self._current_attempt)
        return self._waited + upcoming > SERVICE_RETRY_MAX_WAIT_S

    def _maybe_resend(self, exception: Exception, agent: Any) -> bool:
        """Drop the reasoning block this refusal names and say the turn is re-sent.

        `True` only when a block was removed from `agent.messages` (the request is then another
        request); once per call - a second refusal of the re-sent turn is the failure it was.
        One `model`/`resend` event. Never raises."""
        try:
            if self._resend_spent:
                return False
            path = rejected_reasoning_path(exception)
            if path is None:
                return False
            located, dropped = drop_rejected_reasoning(getattr(agent, "messages", None), path)
            if not dropped:
                return False
            self._resend_spent = True
            self._resend_pending = True
            if self.ledger is not None:
                append_trace(
                    self.ledger,
                    {
                        "node": "model",
                        "phase": PHASE_RESEND,
                        "role": self.role,
                        "reason": RESEND_REASON,
                        "path": f"messages.{path[0]}.content.{path[1]}",
                        "block": _REASONING_KEY,
                        "located": located,
                        "dropped": dropped,
                        "error": truncate(f"{type(exception).__name__}: {exception}"),
                    },
                )
            return True
        except Exception:  # noqa: BLE001 - a re-send that cannot be prepared is not made
            return False

    def _settle_resend(self, exception: BaseException | None) -> None:
        """One `model`/`resend_result` event for a re-sent turn - `ok`, or `failed` with
        the second error. Nothing when no re-send is waiting. Never raises."""
        if not self._resend_pending:
            return
        self._resend_pending = False
        try:
            if self.ledger is None:
                return
            event: dict[str, Any] = {
                "node": "model",
                "phase": PHASE_RESEND_RESULT,
                "role": self.role,
                "result": "ok" if exception is None else "failed",
            }
            if exception is not None:
                event["error"] = truncate(f"{type(exception).__name__}: {exception}")
            append_trace(self.ledger, event)
        except Exception:  # noqa: BLE001 - a lost note, never a lost call
            logger.debug("could not record the re-sent call of %r", self.role)

    def _maybe_repair(self, exception: Exception, agent: Any) -> str | None:
        """Spend at most one repair on a clear, recognised failure. Returns what it did, or `None`.

        Three guards, each load-bearing: the failure must be `CLASS_CLEAR` (an unclear one needs no
        repair and the ladder already covers it), it must be one `_is_fixable` recognises (a repair
        aimed at the wrong refusal spends a paid call for nothing), and the budget must be unspent.
        """
        if self._fixes_applied >= MAX_REQUEST_FIXES:
            return None
        if classify(exception) != CLASS_CLEAR or not _is_fixable(exception):
            return None
        repair = _repair_request(agent)
        if repair is None:
            return None
        self._fixes_applied += 1
        self._repair_pending = True
        return repair

    def _record(self, exception: Exception, *, repair: str | None = None) -> None:
        """One trace event and one counter per retry, or nothing when there is no run to record to.

        Both are JSON-serializable: the ledger is Strands' graph checkpoint and is persisted across
        interrupt/resume, so a counter it cannot serialize would fail the run it is accounting for.

        `classification` and `repair` are recorded because a retry of an `unclear` failure and a retry
        of a `clear` one that was repaired first are two different events — and the second's `repair` is
        the only evidence that a repair happened at all.
        """
        if self.ledger is None:
            return
        counts: dict[str, int] = self.ledger.setdefault("model_retries", {})
        counts[self.role] = int(counts.get(self.role, 0)) + 1
        event: dict[str, Any] = {
            "node": "model",
            "phase": "retry",
            "role": self.role,
            "attempt": self._current_attempt,
            "of": self._max_attempts,
            "delay_seconds": self._calculate_delay(self._current_attempt - 1),
            "waited_s": self._waited,
            "classification": classify(exception),
            "error": truncate(f"{type(exception).__name__}: {exception}"),
        }
        # The requests the client's own retry layer made under this attempt, when said.
        resent = client_retries(exception)
        if resent is not None:
            event["client_retries"] = resent
        if repair is not None:
            event["repair"] = truncate(repair)
        append_trace(self.ledger, event)

    def _document_exhaustion(self, event: AfterModelCallEvent, exception: Exception) -> None:
        """Record a model call that will not be retried, and write the request out. **Never raises.**

        This is the "document and stop" half of the policy. *Stopping* needs no code — the
        exception is already on its way to `cli._drive_or_halt`, which writes `HALT.md` — so all this
        adds is the evidence, and it must not be able to take the run's halt down with it. Hence the
        outermost `except BaseException`: a failure to describe a failure is a lost note, never a lost
        document.

        **Two records, deliberately split.** `trace.jsonl` gets the classification, the attempt count
        and the request's **size**, all bounded and greppable, obeying the log's 512-character and 8 KB
        guarantees that three consumers depend on. The request itself goes to
        `failed-request-<role>.md`, because it is the one thing that cannot be bounded and still be
        useful. The trace names the artifact so the two are joinable.

        The phase is `exhausted` rather than `error` or `retry`: `error` is a *key* on a tool result,
        and `retry` is the opposite outcome. It reads `node: "model"`, so
        `recount_events` sees it — and counts nothing, because it matches neither `attempt` nor
        `result` nor `call`; the counters move only for calls that happened.
        """
        try:
            agent = event.agent
            system_prompt = getattr(agent, "system_prompt", None)
            messages = getattr(agent, "messages", None)
            chars, tokens = prompt_size(system_prompt, messages)
            classification = classify(exception)
            artifact = FAILED_REQUEST_ARTIFACT.format(role=self.role)
            # Clamped, because the counter can exceed the bound and "**Attempts:** 7 of 6" reads as a
            # defect in the report rather than a fact about the run. On the shipped path it cannot
            # happen — the SDK raises once the ladder is spent — but the strategy is a public object a
            # caller can drive again after exhaustion.
            attempts = min(self._current_attempt, self._max_attempts)
            # A service ladder the total wait ended before its attempts were spent; the
            # failure that ended it was not counted by the SDK's ladder.
            by_wait = classification == CLASS_TRANSIENT and self._wait_spent()
            if by_wait and self._current_attempt < self._max_attempts:
                attempts = self._current_attempt + 1
            else:
                by_wait = False
            if self.ledger is not None:
                append_trace(
                    self.ledger,
                    {
                        "node": "model",
                        "phase": PHASE_EXHAUSTED,
                        "role": self.role,
                        "classification": classification,
                        "attempts": attempts,
                        "of": self._max_attempts,
                        "waited_s": self._waited,
                        **({"stopped_by": "wait_budget"} if by_wait else {}),
                        "repairs_applied": self._fixes_applied,
                        "prompt_chars": chars,
                        "prompt_tokens_estimate": tokens,
                        "artifact": artifact,
                        "error": truncate(f"{type(exception).__name__}: {exception}"),
                        **(
                            {"client_retries": resent}
                            if (resent := client_retries(exception)) is not None
                            else {}
                        ),
                    },
                )
                write_artifact(
                    self.ledger,
                    artifact,
                    failed_request_document(
                        self.role,
                        exception,
                        classification=classification,
                        attempts=attempts,
                        of=self._max_attempts,
                        chars=chars,
                        tokens=tokens,
                        fixes=self._fixes_applied,
                        system_prompt=system_prompt,
                        messages=messages,
                    ),
                )
        except BaseException:  # noqa: BLE001 - see the docstring; the halt must survive this
            logger.debug("could not document the exhausted model call for %r", self.role)


def build_model_retry(
    role: str,
    ledger: RunLedger | None = None,
    *,
    max_attempts: int = MODEL_RETRY_ATTEMPTS,
    initial_delay: int = MODEL_RETRY_INITIAL_DELAY,
    max_delay: int = MODEL_RETRY_MAX_DELAY,
    service_attempts: int = SERVICE_RETRY_ATTEMPTS,
    service_initial_delay: int = SERVICE_RETRY_INITIAL_DELAY,
    service_max_delay: int = SERVICE_RETRY_MAX_DELAY,
) -> TransientModelRetry:
    """One retry strategy for one role's Agent.

    A factory rather than a bare constructor so every role in `roles.factory` is wired the same way.

    `max_attempts` is the bound: `MODEL_RETRY_ATTEMPTS` is the default, and `roles.factory` passes
    each role's resolved value (`config.RETRY_ATTEMPTS_ENV`). Omitting it yields the default.

    The two delay parameters are here for tests, which must not sleep out a real backoff ladder; they
    change how long a bounded retry waits and never how many paid attempts it makes.

    `ledger` is optional because roles are built against a run and not every caller has one — a
    strategy without a ledger still retries, it just cannot account for it.

    `service_attempts` is the role's `RoleModel.service_retry_attempts`, the
    budget of a model-service error (`CLASS_TRANSIENT`, `SERVICE_RETRY_*`); its two delays are here
    for tests as the general ones are.
    """
    return TransientModelRetry(
        role,
        ledger,
        max_attempts=max_attempts,
        initial_delay=initial_delay,
        max_delay=max_delay,
        service_attempts=service_attempts,
        service_initial_delay=service_initial_delay,
        service_max_delay=service_max_delay,
    )
