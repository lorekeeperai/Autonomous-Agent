"""The runtime app the in-session servers are built on.

`AppLike` is the surface of the SDK's `bedrock_agentcore.runtime.BedrockAgentCoreApp` the servers use -
`entrypoint`, `ping`, `add_async_task`/`complete_async_task`, `run` - and nothing else; `build_app`
returns the real one when the SDK is importable and names the missing extra when it is not; `FakeApp`
implements the same surface in memory for the host suite, which runs without the SDK.
`ping_result` turns the servers' plain `"Healthy"`/`"HealthyBusy"` into the SDK's `PingStatus` when the
SDK is there, so the same handler serves both apps.

Standard library and `bedrock_agentcore` only, Python 3.12 syntax only: the arm image runs
`arm_server` - and so this module - on its own `/usr/bin/python3.12` (pinned by
`tests/unit/test_agentcore_agent_server.py`). No multi-exception `except` clause here: black's py314
target may unparenthesise it into syntax 3.12 cannot parse.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, Protocol

from extensions.agentcore.constants import PORT

#: The two `/ping` answers the servers give (the SDK's `PingStatus.HEALTHY`/`HEALTHY_BUSY` values).
PING_HEALTHY = "Healthy"
PING_HEALTHY_BUSY = "HealthyBusy"
#: The platform's default port; `run()` listens on it.
DEFAULT_PORT = PORT

MISSING_SDK_MESSAGE = (
    "bedrock_agentcore is not importable: the runtime app needs the 'agentcore' extra "
    "(pip install -e '.[agentcore]'), which the images install and the host suite does without - "
    "run the servers inside their images, or use runtime_app.FakeApp in a test"
)


class AppLike(Protocol):
    """What a server asks of its app - the SDK's `BedrockAgentCoreApp` and `FakeApp` both answer."""

    def entrypoint(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Register `fn(payload, context)` as the `POST /invocations` handler; returns `fn`."""
        ...

    def ping(self, fn: Callable[[], Any]) -> Callable[[], Any]:
        """Register `fn()` as the `/ping` status handler; returns `fn`."""
        ...

    def add_async_task(self, name: str, metadata: dict[str, Any] | None = None) -> int:
        """Open a background task; while one is open the platform reads `HealthyBusy`."""
        ...

    def complete_async_task(self, task_id: int) -> bool:
        """Close the task; `False` when it was not open."""
        ...

    def run(self, port: int = DEFAULT_PORT, host: str | None = None) -> None:
        """Serve until the process ends."""
        ...


def _takes_context(fn: Callable[..., Any]) -> bool:
    """The SDK's rule: a handler with two or more positional parameters receives the context."""
    try:
        parameters = inspect.signature(fn).parameters
    except TypeError:  # a C callable: no signature to read
        return True
    except ValueError:  # a builtin without one
        return True
    return len(parameters) >= 2


class FakeApp:
    """`AppLike` in memory: records the handlers, the tasks and the `run` calls, and lets a test call
    the registered entrypoint (`invoke`) and ping handler (`ping_value`) directly."""

    def __init__(self) -> None:
        self._entrypoint: Callable[..., Any] | None = None
        self._ping: Callable[[], Any] | None = None
        self.tasks: dict[int, dict[str, Any]] = {}
        self.completed: list[int] = []
        self.run_calls: list[int] = []
        self._next_task_id = 1

    def entrypoint(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        self._entrypoint = fn
        return fn

    def ping(self, fn: Callable[[], Any]) -> Callable[[], Any]:
        self._ping = fn
        return fn

    def add_async_task(self, name: str, metadata: dict[str, Any] | None = None) -> int:
        task_id = self._next_task_id
        self._next_task_id += 1
        self.tasks[task_id] = {
            "name": name,
            "metadata": dict(metadata) if metadata is not None else None,
            "active": True,
        }
        return task_id

    def complete_async_task(self, task_id: int) -> bool:
        task = self.tasks.get(task_id)
        if task is None or not task["active"]:
            return False
        task["active"] = False
        self.completed.append(task_id)
        return True

    def run(self, port: int = DEFAULT_PORT, host: str | None = None) -> None:
        self.run_calls.append(port)

    @property
    def active_tasks(self) -> list[int]:
        """The ids of the tasks still open, in the order they were added."""
        return [task_id for task_id, task in self.tasks.items() if task["active"]]

    def invoke(self, payload: Any, context: Any = None) -> Any:
        """Call the registered entrypoint as the SDK would (`context` only when the handler takes it)."""
        if self._entrypoint is None:
            raise RuntimeError("FakeApp: no entrypoint registered")
        if _takes_context(self._entrypoint):
            return self._entrypoint(payload, context)
        return self._entrypoint(payload)

    def ping_value(self) -> Any:
        """What the registered ping handler answers; `Healthy` with none, as the SDK's default."""
        if self._ping is None:
            return PING_HEALTHY
        return self._ping()


def build_app() -> AppLike:
    """The SDK's `BedrockAgentCoreApp`, or a `RuntimeError` naming the `agentcore` extra."""
    try:
        from bedrock_agentcore.runtime import BedrockAgentCoreApp
    except ImportError as exc:
        raise RuntimeError(f"{MISSING_SDK_MESSAGE} ({exc})") from exc
    app: AppLike = BedrockAgentCoreApp()
    return app


def ping_result(status: str) -> Any:
    """`status` as the SDK's `PingStatus` member when the SDK is importable, else the string itself."""
    try:
        from bedrock_agentcore.runtime.models import PingStatus
    except ImportError:
        return status
    return PingStatus(status)
