"""`publish-corpus` - the pinned clones of a registered corpus onto the shared mount, over
an in-process orchestrator and a temp mount; the invoke call is a seam."""

from __future__ import annotations

import ast
import io
import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.corpus_registry import commands, registry
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.corpus import corpus_present, corpus_root, ensure_corpus, get_corpus
from extensions.agentcore import corpus_publish, orchestrator_server
from extensions.agentcore.constants import (
    ACTION_PUBLISH_CORPUS_CHUNK,
    ACTION_PUBLISH_CORPUS_FINISH,
)
from tests.unit.corpus_estate import Estate, make_estate
from tests.unit.test_agentcore_orchestrator import INVOCATION_A, _ctx, _passing_report, _server

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def estate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Estate:
    made = make_estate(tmp_path, monkeypatch)
    for key, value in made.env.items():
        monkeypatch.setenv(key, value)
    assert made.run("add-corpus", "--hyperspace", "Front")[0] == 0
    return made


def _orchestrator(tmp_path: Path) -> tuple[Any, Any, Any]:
    app, state, _ = _server(
        tmp_path,
        run_task=_passing_report,
        preflight=lambda **facts: SimpleNamespace(ok=True, refusal=""),
    )

    def invoke(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        answer: Mapping[str, Any] = app.invoke(dict(payload), _ctx(INVOCATION_A))
        return answer

    return app, state, invoke


def _mount_env(state: Any) -> dict[str, str]:
    return {
        "AA_CORPUS_CACHE": str(Path(state.root) / "corpora"),
        registry.REGISTRY_DIR_ENV: str(orchestrator_server.corpus_registry_dir(state.root)),
    }


def test_a_published_corpus_is_present_at_its_pins_and_nothing_is_fetched(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = registry.load("Front")
    _, state, invoke = _orchestrator(tmp_path)
    out = io.StringIO()
    assert (
        corpus_publish.publish(document, estate.env, out=out, invoke=invoke, chunk_bytes=4096) == 0
    )
    mount = _mount_env(state)
    assert registry.load("Front", mount) == document, "the registration is installed with it"
    corpus = get_corpus("Front", mount)
    root = corpus_root(corpus, mount)
    assert root == Path(state.root) / "corpora" / "Front" and corpus_present(corpus, root)

    def no_fetch(*args: object, **kwargs: object) -> None:
        raise AssertionError("a published corpus is not fetched")

    monkeypatch.setattr(corpus_module, "_fetch_member", no_fetch)
    assert ensure_corpus(corpus, mount) == root
    for member in corpus.members:
        assert (root / member.name / ".git").is_dir()
    assert not [p.name for p in root.parent.iterdir() if p.name.startswith(".")]


def test_the_archive_is_refused_when_the_cache_is_absent_or_off_its_pins(
    estate: Estate, tmp_path: Path
) -> None:
    document = registry.load("Front")
    sent: list[Any] = []
    target = tmp_path / "x.tar"
    (estate.cache / "Front" / "pins.json").write_text("{}", encoding="utf-8")
    with pytest.raises(
        corpus_publish.PublishRefusal, match="not at its pins.*refresh-corpus Front"
    ):
        corpus_publish.publish(document, estate.env, out=io.StringIO(), invoke=sent.append)  # type: ignore[arg-type]
    assert estate.run("refresh-corpus", "Front")[0] == 0
    corpus_publish.archive(document, estate.env, target)
    moved = {**document, "members": [dict(m) for m in document["members"]]}
    moved["members"][0]["pinned_sha"] = "f" * 40
    with pytest.raises(corpus_publish.PublishRefusal, match="not at its pins"):
        corpus_publish.archive(moved, estate.env, target)
    import shutil

    shutil.rmtree(estate.cache / "Front")
    with pytest.raises(corpus_publish.PublishRefusal, match="is absent"):
        corpus_publish.archive(document, estate.env, target)
    assert sent == []


def test_a_git_configuration_holding_a_credential_is_refused_and_not_printed(
    estate: Estate, tmp_path: Path
) -> None:
    document = registry.load("Front")
    config = estate.cache / "Front" / "web" / ".git" / "config"
    original = config.read_text(encoding="utf-8")
    for addition in (
        '[remote "origin"]\n\turl = https://bob:s3cr3t-token@git.example/anycompany/web\n',
        "[credential]\n\thelper = store\n",
        '[http "https://git.example/"]\n\textraheader = Authorization: Basic czNjcjN0\n',
    ):
        config.write_text(original + addition, encoding="utf-8")
        with pytest.raises(corpus_publish.PublishRefusal) as caught:
            corpus_publish.archive(document, estate.env, tmp_path / "x.tar")
        message = str(caught.value)
        assert message.startswith("web:") and "nothing was sent" in message
        assert "s3cr3t" not in message and "czNjcjN0" not in message
    config.write_text(original, encoding="utf-8")
    corpus_publish.archive(document, estate.env, tmp_path / "x.tar")


def test_a_chunk_out_of_order_or_a_wrong_digest_installs_nothing(
    estate: Estate, tmp_path: Path
) -> None:
    document = registry.load("Front")
    _, state, invoke = _orchestrator(tmp_path)
    tar_path = tmp_path / "corpus.tar"
    digest, _size = corpus_publish.archive(document, estate.env, tar_path)
    parts = list(corpus_publish.chunks("Front", tar_path, digest, 2048))
    assert len(parts) > 2 and parts[0]["action"] == ACTION_PUBLISH_CORPUS_CHUNK
    answer = invoke(parts[1])
    assert "out of order" in answer["error"] and ACTION_PUBLISH_CORPUS_CHUNK in answer["error"]
    assert invoke(parts[0])["received"] == 1
    answer = invoke(corpus_publish.finish_payload(document, digest, len(parts)))
    assert "1 of" in answer["error"] and ACTION_PUBLISH_CORPUS_FINISH in answer["error"]
    # Every part, one of them altered: the digest does not reproduce.
    for index, part in enumerate(parts):
        sent = dict(part)
        if index == 1:
            sent["data"] = parts[2]["data"]
        assert "error" not in invoke(sent)
    answer = invoke(corpus_publish.finish_payload(document, digest, len(parts)))
    assert "differs after transport" in answer["error"]
    corpora = Path(state.root) / "corpora"
    assert not (corpora / "Front").exists()
    assert not orchestrator_server.corpus_registry_dir(state.root).exists()
    assert not [
        p.name for p in corpora.iterdir() if p.name.startswith(".")
    ], "the parts are removed"
    for bad in ({"digest": "xyz"}, {"total": 0}, {"index": 99}, {"data": "***"}, {"name": ""}):
        assert "error" in invoke({**parts[0], **bad}), bad


def test_an_install_replaces_the_corpus_atomically(estate: Estate, tmp_path: Path) -> None:
    _, state, invoke = _orchestrator(tmp_path)
    first = registry.load("Front")
    corpus_publish.publish(first, estate.env, out=io.StringIO(), invoke=invoke)
    final = Path(state.root) / "corpora" / "Front"
    (final / "stale-marker").write_text("old", encoding="utf-8")
    new_sha = estate.commit("web")
    assert estate.run("refresh-corpus", "Front")[0] == 0
    # The orchestrator pointed this process at its own registry: the operator's is named.
    second = registry.load("Front", estate.env)
    assert second != first
    corpus_publish.publish(second, estate.env, out=io.StringIO(), invoke=invoke)
    assert not (final / "stale-marker").exists(), "the earlier tree is replaced whole"
    pins = json.loads((final / "pins.json").read_text(encoding="utf-8"))
    assert pins["web"] == new_sha
    assert registry.load("Front", _mount_env(state)) == second
    assert sorted(p.name for p in final.parent.iterdir()) == ["Front", "_registry"]
    # A tree that is not at the registration's pins is not installed over a good one.
    wrong = {**second, "members": [dict(m) for m in second["members"]]}
    wrong["members"][0]["pinned_sha"] = "e" * 40
    tar_path = tmp_path / "c.tar"
    digest, _ = corpus_publish.archive(second, estate.env, tar_path)
    for part in corpus_publish.chunks("Front", tar_path, digest):
        invoke(part)
    answer = invoke(corpus_publish.finish_payload(wrong, digest, 1))
    assert "not at its pins" in answer["error"]
    assert json.loads((final / "pins.json").read_text(encoding="utf-8"))["web"] == new_sha


def test_publish_corpus_prints_the_installed_path_and_digest(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, state, invoke = _orchestrator(tmp_path)
    monkeypatch.setattr(corpus_publish, "_default_invoke", lambda env: invoke)
    code, out, err = estate.run("publish-corpus", "Front")
    assert (code, err) == (0, "")
    lines = out.splitlines()
    assert lines[0].startswith("publish Front: 2 repositories, ") and lines[0].endswith(" chunks …")
    installed = Path(state.root) / "corpora" / "Front"
    assert lines[1].startswith("publish Front: ") and "installing" in lines[1]
    assert lines[2].startswith(f"publish Front: installed {installed} digest ")
    assert len(lines[2].rsplit(" ", 1)[1]) == 8 and len(lines) == 3
    code, _, err = estate.run("publish-corpus", "Nope")
    assert code == 2 and err.startswith("publish-corpus: no registered corpus Nope")
    (estate.cache / "Front" / "pins.json").unlink()
    code, _, err = estate.run("publish-corpus", "Front")
    assert code == 2 and "not at its pins" in err and err.count("\n") == 1


def test_the_product_cli_imports_extensions_only_inside_the_subcommand() -> None:
    for module in ("commands.py", "registry.py", "sources.py", "probe.py", "__init__.py"):
        tree = ast.parse(
            (REPO / "autonomous_agent" / "corpus_registry" / module).read_text("utf-8")
        )
        top = [node.module or "" for node in tree.body if isinstance(node, ast.ImportFrom)] + [
            alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names
        ]
        assert not [
            name for name in top if name.split(".")[0] in ("extensions", "bench" + "marks")
        ], module
    source = (REPO / "autonomous_agent" / "corpus_registry" / "commands.py").read_text("utf-8")
    body = source[source.index("def publish_corpus(") :]
    assert "from extensions.agentcore import corpus_publish" in body[: body.index("_HANDLERS")]
    assert "publish-corpus" in commands.COMMANDS


def _archive(path: Path, links: dict[str, str]) -> Path:
    """A tar holding `repo/tool/bin/tool` and one symbolic link per entry of `links`."""
    import io
    import tarfile

    with tarfile.open(path, "w") as tar:
        data = b"#!/bin/sh\n"
        info = tarfile.TarInfo("repo/tool/bin/tool")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        for name, target in links.items():
            link = tarfile.TarInfo(name)
            link.type = tarfile.SYMTYPE
            link.linkname = target
            tar.addfile(link)
    return path


def test_a_link_that_stays_inside_the_corpus_is_extracted_and_one_that_leaves_is_refused(
    tmp_path: Path,
) -> None:
    inside = _archive(tmp_path / "inside.tar", {"repo/.bin/tool": "../tool/bin/tool"})
    target = tmp_path / "out"
    corpus_publish._extract(inside, target)
    link = target / "repo" / ".bin" / "tool"
    assert link.is_symlink() and link.resolve() == (target / "repo/tool/bin/tool").resolve()

    for name, where in (
        ("repo/.bin/up", "../../../elsewhere"),
        ("repo/.bin/root", "/etc/passwd"),
        ("top", "../outside"),
    ):
        leaving = _archive(tmp_path / f"{Path(name).name}.tar", {name: where})
        with pytest.raises(corpus_publish.PublishRefusal, match="a link outside the corpus"):
            corpus_publish._extract(leaving, tmp_path / f"out-{Path(name).name}")


def _finish(document: Mapping[str, Any], estate: Estate, invoke: Any) -> dict[str, Any]:
    """Send every chunk of the corpus and return the finish request, unsent."""
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        tar_path = Path(scratch) / "corpus.tar"
        digest, _ = corpus_publish.archive(document, estate.env, tar_path)
        total = 0
        for payload in corpus_publish.chunks(document["name"], tar_path, digest, 4096):
            assert "error" not in invoke(payload)
            total = payload["total"]
    return corpus_publish.finish_payload(document, digest, total)


def test_a_finish_sent_again_answers_as_the_first_and_installs_nothing(
    estate: Estate, tmp_path: Path
) -> None:
    document = registry.load("Front")
    _, state, invoke = _orchestrator(tmp_path)
    request = _finish(document, estate, invoke)
    first = invoke(request)
    assert "error" not in first and first["repositories"] == len(document["members"])
    corpora = Path(state.root) / "corpora"
    installed = corpora / "Front"
    marker = installed / "untouched-by-a-second-finish"
    marker.write_text("x", encoding="utf-8")

    again = invoke(request)

    assert again == first, "the request that arrives twice is answered as the first"
    assert marker.is_file(), "nothing is installed a second time"
    assert not [p.name for p in corpora.iterdir() if p.name.startswith(".")]

    # Removing the corpus forgets the record: a later finish without parts is a refusal again.
    assert "error" not in invoke({"action": "unpublish_corpus", "name": "Front"})
    assert "0 of" in invoke(request)["error"]


def test_a_finish_waits_for_an_install_in_progress_and_gives_up_by_name(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = registry.load("Front")
    _, state, invoke = _orchestrator(tmp_path)
    request = _finish(document, estate, invoke)
    corpora = Path(state.root) / "corpora"
    lock = corpus_publish._lock_path(corpora, "Front")
    lock.mkdir(parents=True)
    pauses: list[float] = []

    def another_install_ends(seconds: float) -> None:
        pauses.append(seconds)
        if len(pauses) == 3:
            lock.rmdir()

    monkeypatch.setattr(corpus_publish, "_sleep", another_install_ends)
    answer = invoke(request)
    assert "error" not in answer and len(pauses) == 3, "it waited, then installed"
    assert not lock.exists()

    # A lock that outlives the wait: one refusal that names the corpus; the parts stay for the
    # install that holds it.
    request = _finish(document, estate, invoke)
    assert "error" not in invoke({"action": "unpublish_corpus", "name": "Front"})
    lock.mkdir()
    monkeypatch.setattr(corpus_publish, "_sleep", lambda seconds: None)
    monkeypatch.setattr(corpus_publish, "INSTALL_WAIT_S", 4.0)
    refused = invoke(request)["error"]
    assert "another install of Front has held the corpus" in refused
    assert corpus_publish._parts(corpus_publish._incoming(state.root, "Front", request["digest"]))
    assert not (corpora / "Front").exists()
