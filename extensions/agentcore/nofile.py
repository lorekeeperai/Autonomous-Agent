"""The soft-to-hard open-files raise, spelled once for both servers.

`raise_nofile_limit()` reads `RLIMIT_NOFILE`, sets the soft limit to the hard one when it is lower and
answers `{"before", "after", "hard"}` - plus `"error"` with the exception's text when `setrlimit`
refused; it never raises. The agent server calls it for a building kind before `run_agent` and records
a `container`/`limits` trace event; the arm server calls it before the CLI's
`Popen` and records `nofile` in `arm-exit.json`. Limits are inherited by `fork`/`exec`, so one raise in
the server reaches every process the session spawns without rewriting the model's command text.

Only the soft limit is raised: raising a hard limit needs `CAP_SYS_RESOURCE`, which neither the
`agent` user nor a container's root holds. Under docker the soft limit sits below the hard one; an
AgentCore microVM's hard limit is 1024, so there `before == after == hard == 1024` is the platform's
ceiling, not a defect.

Standard library only, Python 3.12 syntax only: the arm image runs this on its `/usr/bin/python3.12`
(pinned by `tests/unit/test_agentcore_agent_server.py`). No tuple `except` clause here: black's py314
target may unparenthesise it into syntax 3.12 cannot parse - the refusals are named once instead.
"""

from __future__ import annotations

import resource
from typing import Any

#: What `setrlimit` raises when it refuses: `ValueError` for a pair the kernel rejects (a soft limit
#: above the hard one, a runtime's policy), `OSError` (`EPERM`) for a raise the process may not make.
#: Named here, not written as a tuple in the `except` clause (module docstring).
SETRLIMIT_REFUSALS: tuple[type[BaseException], ...] = (ValueError, OSError)


def raise_nofile_limit() -> dict[str, Any]:
    """Raise the process's soft `RLIMIT_NOFILE` to its hard limit and say what happened: `{"before",
    "after", "hard"}`, plus `"error"` with the exception's text when `setrlimit` refused - the limit is
    then left where it was and the caller goes on. **Never raises.** A soft limit already at the hard
    one (the AgentCore session's 1024/1024) sets nothing: the three numbers agree."""
    before, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    record: dict[str, Any] = {"before": before, "after": before, "hard": hard}
    if before == hard:
        return record
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    except SETRLIMIT_REFUSALS as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record
    record["after"] = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    return record
