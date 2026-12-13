"""The figures of a role's model-call retry budget, in a module that imports nothing of the agent
stack - `roles.retry` applies them, the `role`/`settings` event and `run-meta.json` record them.
"""

from __future__ import annotations

from typing import Any

from autonomous_agent import project_config

#: The general ladder: total attempts, first wait, ceiling.
MODEL_RETRY_ATTEMPTS: int = project_config.default("models.retry_attempts")
MODEL_RETRY_INITIAL_DELAY: int = project_config.default("retry.initial_delay_s")
MODEL_RETRY_MAX_DELAY: int = project_config.default("retry.max_delay_s")

#: The ladder of a **model-service error** - "service unavailable" or throttling,
#: `CLASS_TRANSIENT`. Such an outage lasts tens of seconds to minutes and a refused request costs
#: nothing to re-issue, so the ladder is longer than the general one:
#: 6 attempts (`config.DEFAULT_MODEL_SERVICE_RETRY_ATTEMPTS`; the resolved value arrives as
#: `service_attempts`), waits of 8, 16, 32, 64 and 120 s (doubling to the ceiling), each lengthened
#: by a random 0-25% so concurrent sessions of one run do not return together, and never more than
#: 300 s waited on one call whatever the attempts are set to - 240 s nominal and 300 s at full jitter
#: with the default, a twelfth of the default hour of execution. Every other failure keeps
#: `MODEL_RETRY_*` above.
SERVICE_RETRY_ATTEMPTS: int = project_config.default("models.service_retry_attempts")
SERVICE_RETRY_INITIAL_DELAY: int = project_config.default("retry.service_initial_delay_s")
SERVICE_RETRY_MAX_DELAY: int = project_config.default("retry.service_max_delay_s")
SERVICE_RETRY_JITTER: float = project_config.default("retry.service_jitter")
SERVICE_RETRY_MAX_WAIT_S: int = project_config.default("retry.service_max_wait_s")

#: What a settings record says of the waits (`role`/`settings`, `run-meta.json`).
RETRY_BACKOFF_RECORD: dict[str, Any] = {
    "initial_s": MODEL_RETRY_INITIAL_DELAY,
    "ceiling_s": MODEL_RETRY_MAX_DELAY,
    "service_initial_s": SERVICE_RETRY_INITIAL_DELAY,
    "service_ceiling_s": SERVICE_RETRY_MAX_DELAY,
    "service_jitter": SERVICE_RETRY_JITTER,
    "service_max_wait_s": SERVICE_RETRY_MAX_WAIT_S,
}


def retry_budget_record(attempts: int, service_attempts: int) -> dict[str, Any]:
    """The three keys a settings record carries for one role's retry budget."""
    return {
        "retry_attempts": int(attempts),
        "service_retry_attempts": int(service_attempts),
        "retry_backoff": dict(RETRY_BACKOFF_RECORD),
    }


def service_wait_ceiling_s(attempts: int) -> int:
    """The longest one call can wait on model-service errors with `attempts` attempts: every wait
    at full jitter, cut at `SERVICE_RETRY_MAX_WAIT_S`."""
    total = 0.0
    for step in range(max(int(attempts), 1) - 1):
        nominal = min(SERVICE_RETRY_INITIAL_DELAY * 2**step, SERVICE_RETRY_MAX_DELAY)
        total += nominal * (1 + SERVICE_RETRY_JITTER)
    return int(min(total, SERVICE_RETRY_MAX_WAIT_S))
