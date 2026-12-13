"""The harness owns its estate directory. The estate is built in
`<corpus root's parent>/<name>-abx-multirepo` - never in the `<name>-multirepo` another tool may share -
and a bare repository in it that is not a service is refused by name before anything is served.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from autonomous_agent.harness import multirepo

_IDENTITY = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
}
_ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, **_IDENTITY},
    ).stdout


def _mono(cache: Path) -> tuple[Path, str]:
    root = cache / "tiny"
    root.mkdir(parents=True)
    _git("init", "-q", "-b", "master", ".", cwd=root)
    for name in ("svc-a", "svc-b"):
        (root / name).mkdir()
        (root / name / "README.md").write_text(name + "\n", encoding="utf-8")
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "one", cwd=root)
    return root, _git("rev-parse", "HEAD", cwd=root).strip()


def test_estate_dir_is_owned_and_beside_the_corpus(tmp_path: Path) -> None:
    root = tmp_path / "cache" / "tiny"
    assert multirepo.estate_dir(root, "tiny") == tmp_path / "cache" / "tiny-abx-multirepo"
    assert multirepo.estate_dir(root, "tiny").name.endswith(multirepo.ESTATE_SUFFIX)


def test_a_stray_in_the_shared_directory_is_neither_served_nor_touched(tmp_path: Path) -> None:
    root, sha = _mono(tmp_path / "cache")
    shared = tmp_path / "cache" / "tiny-multirepo" / "bare" / "other-tool.git"
    shared.mkdir(parents=True)
    (shared / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    bare, services = multirepo.build_layout(
        root, sha, multirepo.estate_dir(root, "tiny"), prefix="svc-", branch="master"
    )

    assert services == ["svc-a", "svc-b"]
    assert sorted(p.name for p in bare.glob("*.git")) == ["svc-a.git", "svc-b.git"]
    assert multirepo.stray_repositories(bare, services) == []
    assert (shared / "HEAD").read_text(encoding="utf-8") == "ref: refs/heads/main\n"


def test_a_stray_in_the_owned_directory_is_named(tmp_path: Path) -> None:
    root, sha = _mono(tmp_path / "cache")
    dest = multirepo.estate_dir(root, "tiny")
    bare, services = multirepo.build_layout(root, sha, dest, prefix="svc-", branch="master")
    (bare / "intruder.git").mkdir()

    assert multirepo.stray_repositories(bare, services) == ["intruder"]
    refusal = multirepo.stray_refusal(bare, services)
    assert refusal is not None and "intruder" in refusal and str(bare) in refusal
    assert multirepo.stray_refusal(bare, services + ["intruder"]) is None


@pytest.mark.parametrize(
    "module", ["autonomous_agent/harness/arm_run.py", "autonomous_agent/harness/abx_harness.py"]
)
def test_no_entry_point_composes_the_estate_directory_by_hand(module: str) -> None:
    text = (_ROOT / module).read_text(encoding="utf-8")
    assert not re.search(r'f"\{corpus\.name\}-multirepo"', text)
    assert "estate_dir(" in text


def test_the_benchmark_refuses_a_stray_before_serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autonomous_agent.harness import arm_run as abx_benchmark
    from tests.harness import polyrepo_support as poly

    fixture = poly.polyrepo.__wrapped__(tmp_path)  # type: ignore[attr-defined]
    poly._prepare_benchmark(tmp_path, monkeypatch, cache=fixture.cache, corpus=fixture.corpus)
    assert abx_benchmark.main(poly._benchmark_argv(tmp_path, "--dry-run")) == 4
    (fixture.dest / multirepo.BARE_DIRNAME / "intruder.git").mkdir()
    capsys.readouterr()

    assert abx_benchmark.main(poly._benchmark_argv(tmp_path, "--dry-run")) == 2
    assert "intruder" in capsys.readouterr().err
