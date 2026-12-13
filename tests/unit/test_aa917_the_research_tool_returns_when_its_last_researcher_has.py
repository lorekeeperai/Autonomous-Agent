"""The research tool returns when its last researcher has.

The role session waits for `digest-<n>.txt` in a directory of a network file system. Asking
whether that one name exists is answered from the client's cache - a name looked up and not found
stays "absent" until the directory's cached attributes expire, up to a minute - while listing the
directory re-reads it. So the wait loop looks for the name in a listing. Nothing of the digest is
touched.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.grounding import research_dispatch
from autonomous_agent.grounding.research_dispatch import (
    broker_digest_path,
    broker_request,
    broker_request_path,
)


def test_a_digest_the_cached_lookup_does_not_see_is_found_by_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stale negative lookup, modelled: asking for the one name says "absent" for ever."""
    directory = tmp_path / "research"
    directory.mkdir()
    digest = broker_digest_path(directory, 1)
    digest.write_text('{"jobs": [1, 2, 3]}', encoding="utf-8")
    real_exists = Path.exists

    def stale(self: Path, **kwargs: Any) -> bool:
        return False if self == digest else real_exists(self, **kwargs)

    monkeypatch.setattr(Path, "exists", stale)
    clock = iter(range(0, 1000, 10))

    text = asyncio.run(
        broker_request(directory, 1, ["q"], timeout_s=30, poll_s=0, now=lambda: next(clock))
    )

    assert text == '{"jobs": [1, 2, 3]}', "the digest whole, at the first look"
    assert json.loads(broker_request_path(directory, 1).read_text())["queries"] == ["q"]


def test_every_look_lists_the_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = tmp_path / "research"
    listed: list[str] = []
    real = os.listdir

    def listing(path: Any) -> list[str]:
        listed.append(str(path))
        if len(listed) == 3:
            broker_digest_path(directory, 2).write_text("the digests", encoding="utf-8")
        return real(path)

    monkeypatch.setattr(research_dispatch.os, "listdir", listing)
    text = asyncio.run(broker_request(directory, 2, ["q"], timeout_s=30, poll_s=0))
    assert text == "the digests"
    assert listed == [str(directory)] * 3


def test_an_unanswered_request_still_ends_as_a_tool_error(tmp_path: Path) -> None:
    clock = iter([0.0, 0.0, 31.0, 31.0])
    text = asyncio.run(
        broker_request(tmp_path / "r", 3, ["q"], timeout_s=30, poll_s=0, now=lambda: next(clock))
    )
    assert text.startswith("error: the research broker did not answer request 3")
