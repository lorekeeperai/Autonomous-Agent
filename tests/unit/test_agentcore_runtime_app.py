"""The `AppLike` protocol matches the SDK: `add_async_task`'s `metadata` is `dict[str, Any] | None` on
the protocol and on `FakeApp`, the type the real `BedrockAgentCoreApp` takes - a protocol parameter is
contravariant, so a wider `Mapping` would make `build_app()` a mypy error wherever the `agentcore`
extra is installed. The SDK half of
the check skips where the extra is absent; the suite never imports the SDK otherwise.
"""

from __future__ import annotations

import inspect
import typing
from typing import Any

import pytest

from extensions.agentcore import runtime_app
from extensions.agentcore.runtime_app import AppLike, FakeApp

PROTOCOL_MEMBERS = ("entrypoint", "ping", "add_async_task", "complete_async_task", "run")


def _metadata_hint(fn: Any) -> Any:
    return typing.get_type_hints(fn)["metadata"]


def test_add_async_task_metadata_is_a_dict_on_the_protocol_and_the_fake() -> None:
    for owner in (AppLike, FakeApp):
        hint = _metadata_hint(owner.add_async_task)
        assert hint == dict[str, Any] | None, (owner.__name__, hint)
        parameter = inspect.signature(owner.add_async_task).parameters["metadata"]
        assert parameter.default is None
    app = FakeApp()
    first = app.add_async_task("aa.run_agent", {"launch": "l1"})
    second = app.add_async_task("aa.run_agent", None)
    third = app.add_async_task("aa.run_agent")
    assert app.active_tasks == [first, second, third]
    assert app.complete_async_task(second) is True and app.complete_async_task(second) is False


def test_the_sdk_app_satisfies_the_protocol_when_installed() -> None:
    sdk = pytest.importorskip("bedrock_agentcore.runtime")
    real = sdk.BedrockAgentCoreApp
    for member in PROTOCOL_MEMBERS:
        assert callable(getattr(real, member)), member
    parameters = inspect.signature(real.add_async_task).parameters
    assert list(parameters)[:3] == ["self", "name", "metadata"]
    assert parameters["metadata"].default is None
    app = runtime_app.build_app()
    assert isinstance(app, real)
    assert all(callable(getattr(app, member)) for member in PROTOCOL_MEMBERS)


def test_exit_criteria_applike_protocol_matches_the_sdk() -> None:
    """The protocol and `FakeApp` take the SDK's `metadata` type."""
    assert _metadata_hint(AppLike.add_async_task) == dict[str, Any] | None
    assert _metadata_hint(FakeApp.add_async_task) == dict[str, Any] | None
    try:
        import bedrock_agentcore.runtime as sdk
    except ImportError:
        pytest.skip(
            "the agentcore extra is not installed; the annotation half above is the criterion"
        )
    app = runtime_app.build_app()
    assert isinstance(app, sdk.BedrockAgentCoreApp)
    assert all(callable(getattr(app, member)) for member in PROTOCOL_MEMBERS)
    assert "metadata" in inspect.signature(app.add_async_task).parameters
