"""The Node gate runs both sides with a test-results folder.

A test script can end ``| tap-xunit > ./test/results/xunit.xml`` while ``test/results/`` is
git-ignored: a clone at the pin has no such folder, the redirection fails with ``cannot create
./test/results/xunit.xml: Directory nonexistent`` and the run falls back to the exit-code
pseudo-test, while an arm's copy that carries the folder writes a parseable report - so no arm test
could meet a baseline ``pass``. The gate therefore creates the folder on both sides, and the baseline
record carries a version so that a record written without the folder is never read.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from autonomous_agent.harness import node_gate
from autonomous_agent.harness.corpus import Member
from autonomous_agent.harness.maven import LOCAL_RUNTIME
from autonomous_agent.harness.node_gate import (
    NODE_BASELINE_VERSION,
    REPORT_DIR,
    RunPlan,
    baseline_cache_path,
    baseline_outcomes_node,
    outcomes,
    run_repo,
)

REPO = "central-services-shared"

#: What ``npx tape … | tap-xunit > ./test/results/xunit.xml`` leaves behind, written by the shell's
#: own redirection - the step that needs the folder - so the test needs neither npm nor tape.
WRITE_XUNIT = (
    "printf '%s\\n' '<?xml version=\"1.0\"?><testsuites>"
    '<testsuite name="test/unit/util/networks.test.js" tests="2">'
    '<testcase name="#1 resolves the network of a participant"/>'
    '<testcase name="#2 refuses a foreign network"><failure message="expected 400"/></testcase>'
    "</testsuite></testsuites>' > ./test/results/xunit.xml"
)


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def _pinned_repo(root: Path) -> Member:
    """``root/<REPO>`` at one commit: a manifest and the repositories' own ignore rule, no folder."""
    path = root / REPO
    path.mkdir(parents=True)
    _git("init", "-q", "-b", "main", ".", cwd=path)
    manifest = {"name": REPO, "scripts": {"test:xunit": WRITE_XUNIT}}
    (path / "package.json").write_text(json.dumps(manifest), encoding="utf-8")
    (path / ".gitignore").write_text("**/test/results/*\n", encoding="utf-8")
    _git("add", "package.json", ".gitignore", cwd=path)
    _git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "commit",
        "-q",
        "-m",
        "pin",
        cwd=path,
    )
    return Member(
        name=REPO,
        clone_url=f"https://example.invalid/{REPO}",
        branch="main",
        pinned_sha=_git("rev-parse", "HEAD", cwd=path),
        kind="code",
    )


def _assert_junit(result: dict[str, str]) -> None:
    assert sorted(result.values()) == ["fail", "pass"], result
    assert not any(key.endswith("::test::exit") for key in result), result
    assert all(key.startswith(f"{REPO}::") for key in result), result


def test_exit_criteria_node_gate_report_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert REPORT_DIR == Path("test/results")
    assert NODE_BASELINE_VERSION == 4  # the stdout summary source
    npm = tmp_path / ".npm"

    # --- 1. a real run from a tree without the folder writes its report and parses as JUnit --------
    tree = tmp_path / "gate" / REPO
    tree.mkdir(parents=True)
    (tree / "package.json").write_text(json.dumps({"name": REPO}), encoding="utf-8")
    assert not (tree / "test").exists()
    since = 0.0
    run = run_repo(tree, RunPlan(None, WRITE_XUNIT, "npm"), LOCAL_RUNTIME, npm, timeout_s=60)
    assert run.exit_code == 0, run.stdout
    assert "Directory nonexistent" not in run.stdout
    assert (tree / REPORT_DIR / "xunit.xml").is_file()
    found, source = outcomes(REPO, tree, run.stdout, run.exit_code, since)
    assert source == "junit"
    _assert_junit(found)

    # --- 2. the baseline at the pin gets the same folder; an unversioned record is never read -----
    corpus = tmp_path / "corpus"
    member = _pinned_repo(corpus)
    cache_dir = tmp_path / "_baselines"
    cache_dir.mkdir()
    stale = cache_dir / f"node-baseline-{REPO}-{member.pinned_sha[:12]}.json"
    stale_body = json.dumps({f"{REPO}::test::exit": "fail"})
    stale.write_text(stale_body, encoding="utf-8")
    monkeypatch.setattr(node_gate, "plan", lambda _wt: RunPlan(None, WRITE_XUNIT, "npm"))

    result = baseline_outcomes_node(corpus, member, cache_dir, LOCAL_RUNTIME, npm, 60)

    _assert_junit(result)
    record = baseline_cache_path(cache_dir, member)
    assert record == cache_dir / f"node-baseline-{REPO}-{member.pinned_sha[:12]}-v4.json"
    assert json.loads(record.read_text(encoding="utf-8")) == result
    assert stale.read_text(encoding="utf-8") == stale_body, "the old record is left where it is"
    assert not (cache_dir / f"node-baseline-wt-{REPO}-{member.pinned_sha[:12]}").exists()

    # --- 3. the versioned record is the cache from then on ----------------------------------------
    monkeypatch.setattr(node_gate, "run_repo", lambda *a, **k: pytest.fail("ran again"))
    assert baseline_outcomes_node(corpus, member, cache_dir, LOCAL_RUNTIME, npm, 60) == result
