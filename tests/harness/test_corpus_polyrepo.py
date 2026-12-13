"""The corpus model, and a many-repository corpus on disk.

`Corpus` carries `kind`, `toolchain`, `members` and `needle`; `Member` is one repository of a
polyrepo corpus; `load_polyrepo_corpus` reads a pin document `<name>.json`.

The corpus on disk: `ensure_corpus` over a polyrepo corpus is one shallow clone per pin under
`<cache>/<name>/<repo>/` plus `pins.json` written last, a directory already at its pin is skipped,
a stale one is moved, a failed fetch names the repository and the URL and leaves no `pins.json`;
`corpus_present` is the entry points' test for both kinds. The fixtures are tiny repositories in
`tmp_path` served over `file://` with two commits each and the pin on the *first*, so a clone that
landed on the branch tip would be caught; `uploadpack.allowAnySHA1InWant` is set on the fakes because
a local upload-pack does not serve a non-tip sha by default (GitHub serves any reachable one).

The model speaks the sibling harness's vocabulary (`../Lorekeeper/tests/corpus/corpora.py`):
`Member(name, clone_url, branch, pinned_sha, kind, languages=(), notes="")`, `Corpus.members`,
`member_checkout(corpus, member, env)` names the nested clone `<cache>/<corpus>/<member>/`
that `ensure_corpus` writes, and the module docstring relates the two models.
"""

from __future__ import annotations

import dataclasses
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.corpus import (
    CORPUS_CACHE_ENV,
    PINS_FILENAME,
    Corpus,
    Member,
    cache_dir,
    corpus_present,
    corpus_root,
    elapsed_text,
    ensure_corpus,
    load_polyrepo_corpus,
    member_checkout,
    service_names_of,
)
from autonomous_agent.harness.task import foreign_corpus_refusal
from tests.harness.launch_support import (
    SAMPLE_CORPUS,
    SAMPLE_NODE_CORPUS,
    SAMPLE_NODE_TASK,
    SAMPLE_TASK,
)

PROJECT = Path(__file__).resolve().parents[2]


def _two_pin_document(name: str = "tiny") -> dict[str, Any]:
    """A polyrepo document whose pins are deliberately out of name order."""
    return {
        "name": name,
        "kind": "polyrepo",
        "toolchain": "node",
        "needle": "tiny-needle",
        "generated_at": "2026-11-02T10:00:00+00:00",
        "source": "a hand-written test document",
        "members": [
            {
                "name": "zeta",
                "clone_url": "https://example.test/org/zeta",
                "branch": "main",
                "pinned_sha": "f" * 40,
                "kind": "code",
            },
            {
                "name": "alpha",
                "clone_url": "https://example.test/org/alpha",
                "branch": "develop",
                "pinned_sha": "a" * 40,
                "kind": "infra",
            },
        ],
    }


def test_member_has_the_sibling_fields_and_defaults() -> None:
    member = Member(
        name="n",
        clone_url="https://example.test/org/n",
        branch="main",
        pinned_sha="0" * 40,
        kind="code",
    )
    assert member.languages == () and member.notes == ""
    with pytest.raises(dataclasses.FrozenInstanceError):
        member.pinned_sha = "1" * 40  # type: ignore[misc]
    assert [f.name for f in dataclasses.fields(Member)] == [
        "name",
        "clone_url",
        "branch",
        "pinned_sha",
        "kind",
        "languages",
        "notes",
        # a registered corpus's member carries its own toolchain; "" otherwise.
        "toolchain",
    ]
    assert member.toolchain == ""
    spelled = Member(
        name="n",
        clone_url="https://example.test/org/n",
        branch="main",
        pinned_sha="0" * 40,
        kind="code",
        languages=(),
        notes="",
    )
    assert member == spelled
    # The field is `Corpus.members`, never `Corpus.repos`, and every member of the registry entry
    # is a `Member`.
    fields = {f.name for f in dataclasses.fields(Corpus)}
    assert "members" in fields and "repos" not in fields
    assert all(type(m) is Member for m in SAMPLE_NODE_CORPUS.members)


def test_load_polyrepo_corpus_reads_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(corpus_module, "CORPORA_DIR", tmp_path)
    (tmp_path / "tiny.json").write_text(json.dumps(_two_pin_document()), encoding="utf-8")

    loaded = load_polyrepo_corpus("tiny")

    assert isinstance(loaded, Corpus)
    assert loaded.name == "tiny"
    assert loaded.kind == "polyrepo"
    assert loaded.toolchain == "node"
    assert loaded.needle == "tiny-needle"
    assert [p.name for p in loaded.members] == ["alpha", "zeta"]
    assert all(isinstance(p, Member) for p in loaded.members)
    assert loaded.members[0] == Member(
        name="alpha",
        clone_url="https://example.test/org/alpha",
        branch="develop",
        pinned_sha="a" * 40,
        kind="infra",
    )
    # The mono-only fields are unread for a polyrepo corpus and left empty.
    assert (loaded.clone_url, loaded.branch, loaded.pinned_sha) == ("", "", "")


def test_load_polyrepo_corpus_names_a_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(corpus_module, "CORPORA_DIR", tmp_path)
    with pytest.raises(FileNotFoundError) as excinfo:
        load_polyrepo_corpus("nowhere")
    assert str(tmp_path / "nowhere.json") in str(excinfo.value)


def test_service_names_of() -> None:
    assert service_names_of(SAMPLE_NODE_CORPUS) == tuple(p.name for p in SAMPLE_NODE_CORPUS.members)
    assert list(service_names_of(SAMPLE_NODE_CORPUS)) == sorted(
        service_names_of(SAMPLE_NODE_CORPUS)
    )
    assert service_names_of(SAMPLE_CORPUS) == ()


def test_foreign_corpus_refusal_refuses_both_directions() -> None:
    node_task, mono_task = SAMPLE_NODE_TASK, SAMPLE_TASK
    node, mono = SAMPLE_NODE_CORPUS.name, SAMPLE_CORPUS.name

    one_way = foreign_corpus_refusal([node_task], mono)
    other_way = foreign_corpus_refusal([mono_task], node)

    assert one_way is not None and node_task.id in one_way
    assert f"corpus '{node}'" in one_way and f"'{mono}'" in one_way
    assert other_way is not None and mono_task.id in other_way
    assert f"corpus '{mono}'" in other_way and f"'{node}'" in other_way
    # And neither is refused under its own corpus.
    assert foreign_corpus_refusal([node_task], node) is None
    assert foreign_corpus_refusal([mono_task], mono) is None


# --- the corpus on disk -----------------------------------------------------------------------------

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    "HOME": "/tmp",
}


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout.strip()


def _remote(path: Path, name: str) -> tuple[str, str]:
    """A repository with two commits on `main`, served over `file://`; returns `(first, second)`."""
    path.mkdir(parents=True)
    _git("init", "-q", "-b", "main", ".", cwd=path)
    (path / "package.json").write_text(
        json.dumps({"name": f"@tiny/{name}", "v": 1}), encoding="utf-8"
    )
    _git("add", "package.json", cwd=path)
    _git("commit", "-q", "-m", "one", cwd=path)
    first = _git("rev-parse", "HEAD", cwd=path)
    (path / "package.json").write_text(
        json.dumps({"name": f"@tiny/{name}", "v": 2}), encoding="utf-8"
    )
    _git("commit", "-q", "-am", "two", cwd=path)
    second = _git("rev-parse", "HEAD", cwd=path)
    # A local upload-pack serves a non-tip sha only when told to; GitHub serves any reachable one.
    _git("config", "uploadpack.allowAnySHA1InWant", "true", cwd=path)
    return first, second


@dataclasses.dataclass(frozen=True)
class Remotes:
    corpus: Corpus
    cache: Path
    env: dict[str, str]
    second: dict[str, str]

    @property
    def root(self) -> Path:
        return self.cache / self.corpus.name


@pytest.fixture
def remotes(tmp_path: Path) -> Remotes:
    """Two tiny repositories (`alpha`, `beta`) pinned at their *first* commit, and a cache dir."""
    pins: list[Member] = []
    second: dict[str, str] = {}
    for name in ("alpha", "beta"):
        first, later = _remote(tmp_path / "remotes" / name, name)
        pins.append(
            Member(
                name=name,
                clone_url=f"file://{tmp_path / 'remotes' / name}",
                branch="main",
                pinned_sha=first,
                kind="code",
            )
        )
        second[name] = later
    corpus = Corpus(
        name="tiny",
        clone_url="",
        branch="",
        pinned_sha="",
        kind="polyrepo",
        toolchain="node",
        members=tuple(pins),
        needle="@tiny/",
    )
    cache = tmp_path / "cache"
    return Remotes(corpus=corpus, cache=cache, env={CORPUS_CACHE_ENV: str(cache)}, second=second)


def _pins_of(root: Path) -> dict[str, str]:
    data = json.loads((root / PINS_FILENAME).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _clone_at(dest: Path, url: str, sha: str) -> None:
    """A clone of `url` detached at `sha` - the recipe `ensure_corpus` uses, applied by the test."""
    dest.mkdir(parents=True)
    _git("init", "-q", cwd=dest)
    _git("remote", "add", "origin", url, cwd=dest)
    _git("fetch", "-q", "--depth", "1", "origin", sha, cwd=dest)
    _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)


def test_ensure_corpus_polyrepo_clones_every_repo_at_its_pin(remotes: Remotes) -> None:
    root = ensure_corpus(remotes.corpus, remotes.env)

    assert root == remotes.root
    for pin in remotes.corpus.members:
        clone = root / pin.name
        assert (clone / ".git").is_dir()
        assert _git("rev-parse", "HEAD", cwd=clone) == pin.pinned_sha, pin.name
        assert _git("rev-parse", "--abbrev-ref", "HEAD", cwd=clone) == "HEAD", "detached"
        assert _git("rev-list", "--count", "HEAD", cwd=clone) == "1", "shallow: one commit"
        assert _git("remote", "get-url", "origin", cwd=clone) == pin.clone_url
        assert json.loads((clone / "package.json").read_text(encoding="utf-8"))["v"] == 1
    assert _pins_of(root) == {p.name: p.pinned_sha for p in remotes.corpus.members}
    assert corpus_present(remotes.corpus, root)


def test_ensure_corpus_polyrepo_skips_a_repo_already_at_its_pin(
    remotes: Remotes, monkeypatch: pytest.MonkeyPatch
) -> None:
    ensure_corpus(remotes.corpus, remotes.env)
    before = _pins_of(remotes.root)

    real_git = corpus_module._git
    calls: list[tuple[str, ...]] = []

    def recording(*args: str, **kwargs: Any) -> str:
        calls.append(args)
        return real_git(*args, **kwargs)

    monkeypatch.setattr(corpus_module, "_git", recording)
    root = ensure_corpus(remotes.corpus, remotes.env)

    assert root == remotes.root
    assert calls, "the second call still asks each clone where it is"
    assert {call[0] for call in calls} == {"rev-parse"}, calls
    assert not any(call[0] == "fetch" for call in calls)
    assert _pins_of(root) == before


def test_ensure_corpus_polyrepo_moves_a_stale_clone_to_the_pin(remotes: Remotes) -> None:
    alpha = remotes.corpus.members[0]
    stale_sha = remotes.second["alpha"]
    _clone_at(remotes.root / "alpha", alpha.clone_url, stale_sha)
    assert _git("rev-parse", "HEAD", cwd=remotes.root / "alpha") == stale_sha
    stale_pins = {p.name: p.pinned_sha for p in remotes.corpus.members} | {"alpha": stale_sha}
    (remotes.root / PINS_FILENAME).write_text(json.dumps(stale_pins), encoding="utf-8")
    assert not corpus_present(remotes.corpus, remotes.root), "a differing pins.json is stale"

    ensure_corpus(remotes.corpus, remotes.env)

    clone = remotes.root / "alpha"
    assert _git("rev-parse", "HEAD", cwd=clone) == alpha.pinned_sha
    assert _git("rev-parse", "--abbrev-ref", "HEAD", cwd=clone) == "HEAD"
    assert _git("remote", cwd=clone).splitlines() == ["origin"], "remote added once"
    assert (
        _git("rev-parse", "HEAD", cwd=remotes.root / "beta") == remotes.corpus.members[1].pinned_sha
    )
    assert _pins_of(remotes.root) == {p.name: p.pinned_sha for p in remotes.corpus.members}
    assert corpus_present(remotes.corpus, remotes.root)


def test_ensure_corpus_polyrepo_failure_names_the_repo_and_url_and_writes_no_pins(
    remotes: Remotes,
) -> None:
    alpha, beta = remotes.corpus.members
    broken_beta = dataclasses.replace(beta, pinned_sha="0" * 40)
    corpus = dataclasses.replace(remotes.corpus, members=(alpha, broken_beta))

    with pytest.raises(RuntimeError) as excinfo:
        ensure_corpus(corpus, remotes.env)

    message = str(excinfo.value)
    assert message.startswith("corpus tiny: beta could not be fetched at 000000000000 from ")
    assert beta.clone_url in message
    assert "not our ref" in message or "fatal" in message, "the git stderr tail is carried"
    assert not (remotes.root / PINS_FILENAME).exists(), "pins.json is written last, so never here"
    assert (
        _git("rev-parse", "HEAD", cwd=remotes.root / "alpha") == alpha.pinned_sha
    ), "first clone kept"
    assert not corpus_present(corpus, remotes.root)


def test_ensure_corpus_polyrepo_prints_progress_and_elapsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pins = tuple(
        Member(
            name=f"r{i:02d}",
            clone_url=f"https://example.test/org/r{i:02d}",
            branch="main",
            pinned_sha=f"{i:040x}",
            kind="code",
        )
        for i in range(1, 22)
    )
    corpus = Corpus(
        name="x",
        clone_url="",
        branch="",
        pinned_sha="",
        kind="polyrepo",
        toolchain="node",
        members=pins,
    )
    by_name = {p.name: p.pinned_sha for p in pins}
    calls: list[tuple[str, ...]] = []

    def fake_git(*args: str, cwd: Path | None = None, check: bool = True) -> str:
        calls.append(args)
        if args[0] == "rev-parse":
            assert cwd is not None
            return by_name[cwd.name] + "\n"
        return ""

    monkeypatch.setattr(corpus_module, "_git", fake_git)
    cache = tmp_path / "cache"

    root = ensure_corpus(corpus, {CORPUS_CACHE_ENV: str(cache)})

    err = capsys.readouterr().err
    lines = [line for line in err.splitlines() if line.startswith("corpus x:")]
    assert "corpus x: 10/21 repositories…" in lines
    assert "corpus x: 20/21 repositories…" in lines
    closing = [line for line in lines if " repositories at their pins in " in line]
    assert len(closing) == 1
    assert re.fullmatch(
        r"corpus x: 21 repositories at their pins in (\d+ s|\d{2}:\d{2}|\d+:\d{2}:\d{2})",
        closing[0],
    ), closing[0]
    assert len([line for line in lines if line.endswith("repositories…")]) == 2
    # Every pin was fetched at its sha through the recipe, and pins.json names them all.
    assert [c for c in calls if c[0] == "fetch"] == [
        ("fetch", "-q", "--depth", "1", "origin", p.pinned_sha) for p in pins
    ]
    assert [c for c in calls if c[0] == "remote"] == [
        ("remote", "add", "origin", p.clone_url) for p in pins
    ]
    assert _pins_of(root) == by_name


def test_elapsed_text_follows_the_duration_rule() -> None:
    assert elapsed_text(0.4) == "0 s"
    assert elapsed_text(12.4) == "12 s"
    assert elapsed_text(59.4) == "59 s"
    assert elapsed_text(59.6) == "01:00"
    assert elapsed_text(83) == "01:23"
    assert elapsed_text(486) == "08:06"
    assert elapsed_text(3599) == "59:59"
    assert elapsed_text(3725) == "1:02:05"


def test_corpus_present_mono_and_polyrepo(tmp_path: Path) -> None:
    mono_root = tmp_path / "mono"
    mono_root.mkdir()
    assert not corpus_present(SAMPLE_CORPUS, mono_root)
    (mono_root / ".git").mkdir()
    assert corpus_present(SAMPLE_CORPUS, mono_root)

    pins = (
        Member(
            name="a",
            clone_url="https://example.test/o/a",
            branch="main",
            pinned_sha="a" * 40,
            kind="code",
        ),
        Member(
            name="b",
            clone_url="https://example.test/o/b",
            branch="main",
            pinned_sha="b" * 40,
            kind="code",
        ),
    )
    poly = Corpus(
        name="p",
        clone_url="",
        branch="",
        pinned_sha="",
        kind="polyrepo",
        toolchain="node",
        members=pins,
    )
    poly_root = tmp_path / "p"
    assert not corpus_present(poly, poly_root), "no directory"
    poly_root.mkdir()
    (poly_root / "a" / ".git").mkdir(parents=True)
    (poly_root / "b" / ".git").mkdir(parents=True)
    assert not corpus_present(poly, poly_root), "clones but no pins.json"
    pins_path = poly_root / PINS_FILENAME
    pins_path.write_text(json.dumps({"a": "a" * 40, "b": "b" * 40}), encoding="utf-8")
    assert corpus_present(poly, poly_root)
    pins_path.write_text(json.dumps({"a": "a" * 40, "b": "c" * 40}), encoding="utf-8")
    assert not corpus_present(poly, poly_root), "one moved pin"
    pins_path.write_text(json.dumps({"a": "a" * 40}), encoding="utf-8")
    assert not corpus_present(poly, poly_root), "one missing pin"
    pins_path.write_text("not json", encoding="utf-8")
    assert not corpus_present(poly, poly_root), "a malformed pins.json is stale, not a crash"
    # A registry entry is asked the same question with the same answer.
    assert not corpus_present(SAMPLE_NODE_CORPUS, tmp_path / "nowhere")


def test_ensure_corpus_mono_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second = _remote(tmp_path / "remotes" / "mono", "mono")
    corpus = Corpus(
        name="mono-tiny",
        clone_url=f"file://{tmp_path / 'remotes' / 'mono'}",
        branch="main",
        pinned_sha=first,
    )
    assert corpus.kind == "mono"
    real_git = corpus_module._git
    calls: list[tuple[str, ...]] = []

    def recording(*args: str, **kwargs: Any) -> str:
        calls.append(args)
        return real_git(*args, **kwargs)

    monkeypatch.setattr(corpus_module, "_git", recording)
    cache = tmp_path / "cache"

    root = ensure_corpus(corpus, {CORPUS_CACHE_ENV: str(cache)})

    assert root == cache / "mono-tiny"
    assert calls[0] == ("clone", "--branch", "main", corpus.clone_url, str(root))
    assert _git("rev-parse", "HEAD", cwd=root) == first, "checkout_pinned forced the pin"
    assert _git("rev-parse", f"{second}^{{commit}}", cwd=root) == second, "a full clone, as before"
    assert not (root / PINS_FILENAME).exists(), "pins.json is the polyrepo layout's"
    assert corpus_present(corpus, root)
    assert "corpus mono-tiny:" not in capsys.readouterr().err, "no progress lines on the mono path"


# --- the sibling's vocabulary ---------------------------------------------------------------------


def test_member_checkout_names_the_nested_cache_directory(
    remotes: Remotes, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = {CORPUS_CACHE_ENV: "/elsewhere/cache"}
    sample = SAMPLE_NODE_CORPUS
    for member in sample.members[:3]:
        path = member_checkout(sample, member, env)
        assert path == cache_dir(env) / sample.name / member.name
        assert path == corpus_root(sample, env) / member.name
        assert path == Path("/elsewhere/cache") / sample.name / member.name
    # `env=None` reads the process environment, as `cache_dir` does.
    monkeypatch.setenv(CORPUS_CACHE_ENV, "/from/the/environment")
    first = sample.members[0]
    assert (
        member_checkout(sample, first) == Path("/from/the/environment") / sample.name / first.name
    )
    # It is the directory `ensure_corpus` writes: a real fetch lands every member there, at its pin.
    root = ensure_corpus(remotes.corpus, remotes.env)
    for member in remotes.corpus.members:
        path = member_checkout(remotes.corpus, member, remotes.env)
        assert path == root / member.name
        assert (path / ".git").is_dir()
        assert _git("rev-parse", "HEAD", cwd=path) == member.pinned_sha


def test_the_docstring_relates_the_model_to_the_sibling() -> None:
    doc = corpus_module.__doc__ or ""
    for needle in (
        "tests/corpus/corpora.py",
        "`Member`",
        "`Corpus.members`",
        "`member_checkout`",
        "`kind`",
        "`mojaloop`",
        "<cache>/mojaloop/<member>/",
        "`checkout_pinned`",
        "`documentation`",
        "`ml-api-adapter`",
        "`tpp-api-svc`",
    ):
        assert needle in doc, needle
