"""`publish-corpus` asks before it sends: the finish request goes first, and a corpus the
orchestrator holds from this archive and registration is not uploaded again."""

from __future__ import annotations

import io
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.corpus_registry import registry
from extensions.agentcore import corpus_publish
from extensions.agentcore.constants import (
    ACTION_PUBLISH_CORPUS_CHUNK,
    ACTION_PUBLISH_CORPUS_FINISH,
)
from tests.unit.corpus_estate import Estate
from tests.unit.test_corpus_publish import _orchestrator, estate

__all__ = ["estate"]

CHUNK = ACTION_PUBLISH_CORPUS_CHUNK
FINISH = ACTION_PUBLISH_CORPUS_FINISH


def _recording(invoke: Any) -> tuple[list[str], Any]:
    """`invoke` and the list of the actions it was asked, in order."""
    actions: list[str] = []

    def recorded(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        actions.append(str(payload["action"]))
        answer: Mapping[str, Any] = invoke(payload)
        return answer

    return actions, recorded


def _publish(document: Mapping[str, Any], estate: Estate, invoke: Any) -> list[str]:
    out = io.StringIO()
    code = corpus_publish.publish(document, estate.env, out=out, invoke=invoke, chunk_bytes=4096)
    assert code == corpus_publish.EXIT_OK
    return out.getvalue().splitlines()


def test_a_first_publish_asks_then_sends_the_chunks_then_finishes(
    estate: Estate, tmp_path: Path
) -> None:
    document = registry.load("Front")
    _, state, invoke = _orchestrator(tmp_path)
    actions, recorded = _recording(invoke)

    lines = _publish(document, estate, recorded)

    assert len(actions) > 3
    assert actions == [FINISH, *[CHUNK] * (len(actions) - 2), FINISH]
    installed = Path(state.root) / "corpora" / "Front"
    assert len(lines) == 3
    assert lines[0].startswith("publish Front: 2 repositories, ")
    assert lines[0].endswith(f"{len(actions) - 2} chunks …")
    assert lines[1].startswith("publish Front: ") and "minutes" in lines[1]
    assert lines[2].startswith(f"publish Front: installed {installed} digest ")
    assert (installed / "web" / ".git").is_dir()


def test_a_second_publish_of_the_same_corpus_sends_no_chunk(estate: Estate, tmp_path: Path) -> None:
    document = registry.load("Front")
    _, state, invoke = _orchestrator(tmp_path)
    _publish(document, estate, invoke)
    installed = Path(state.root) / "corpora" / "Front"
    marker = installed / "untouched-by-a-second-publish"
    marker.write_text("x", encoding="utf-8")
    actions, recorded = _recording(invoke)

    lines = _publish(document, estate, recorded)

    assert actions == [FINISH]
    assert len(lines) == 1
    prefix = f"publish Front: already installed at {installed} digest "
    assert lines[0].startswith(prefix) and len(lines[0].removeprefix(prefix)) == 8
    assert marker.is_file(), "nothing is installed a second time"


def test_a_changed_registration_is_uploaded_again(estate: Estate, tmp_path: Path) -> None:
    document = registry.load("Front")
    _, state, invoke = _orchestrator(tmp_path)
    _publish(document, estate, invoke)
    changed = {**document, "needle": "another registration of the same clones"}
    assert registry.validate(changed) == []
    actions, recorded = _recording(invoke)

    lines = _publish(changed, estate, recorded)

    assert actions[0] == FINISH and actions[-1] == FINISH and actions.count(CHUNK) >= 1
    assert lines[-1].startswith("publish Front: installed ")
    mount = {
        registry.REGISTRY_DIR_ENV: str(Path(state.root) / "corpora" / "_registry"),
    }
    assert registry.load("Front", mount) == changed


def test_a_refusal_other_than_missing_chunks_stops_the_publish(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = registry.load("Front")
    _, state, invoke = _orchestrator(tmp_path)
    corpora = Path(state.root) / "corpora"
    corpus_publish._lock_path(corpora, "Front").mkdir(parents=True)
    monkeypatch.setattr(corpus_publish, "_sleep", lambda seconds: None)
    monkeypatch.setattr(corpus_publish, "INSTALL_WAIT_S", 4.0)
    actions, recorded = _recording(invoke)
    out = io.StringIO()

    with pytest.raises(
        corpus_publish.PublishRefusal,
        match="the orchestrator refused the corpus: .*another install of Front",
    ):
        corpus_publish.publish(document, estate.env, out=out, invoke=recorded, chunk_bytes=4096)

    assert actions == [FINISH]
    assert out.getvalue() == ""
    assert not (corpora / "Front").exists()


def test_a_count_that_only_ends_like_a_missing_upload_is_a_refusal(
    estate: Estate,
) -> None:
    document = registry.load("Front")
    actions: list[str] = []

    def refusing(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        actions.append(str(payload["action"]))
        return {"error": f"{FINISH} refused: the digest of Front is not one of 0 of them"}

    with pytest.raises(corpus_publish.PublishRefusal, match="refused the corpus"):
        corpus_publish.publish(document, estate.env, out=io.StringIO(), invoke=refusing)
    assert actions == [FINISH]
