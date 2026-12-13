"""End-to-end test of a many-repository Node corpus, in one test and seven commented groups, on
the suite's sample estates:

1. `foreign_corpus_refusal` refuses in both directions: the Node task under the Maven estate, the
   Maven task under the Node estate.
2. `arm_run.main(["--corpus", <node corpus>, "--tasks", <its task>, "--arm", "a+b+x", "--dry-run",
   …])` with the pre-spend probes stubbed, a fixture polyrepo corpus of three tiny repositories
   served over `file://` and an empty tmp cache (`AA_CORPUS_CACHE`) exits 4 after fetching the
   corpus itself (the first run clones the corpus), prints `layout: 3 services on port` and the
   `gate: … node` line, and leaves the three clones at their pins plus `pins.json`.
3. The dry run of the Maven task on a corpus root holding `.git` keeps the Maven lines: no
   `gate: … node` line, run-meta `toolchain: maven`, no Node deviation.
4. `client.build_payload` for `abx --corpus <node corpus> --tasks <its task> --arm B` carries the
   corpus, `overrides.harness.corpus` and no `expected_m2_digest` even with
   `AA_ARM_CACHE_BASELINE` naming nothing usable (a Node corpus never reads it).
5. `run_node_gate` over the Node gate suite's fixture (one TAP repository, one jest-junit
   repository, baselines from a fake `baseline_for`) reports one regression and one newly passing
   test with ids `<repo>::<suite>::<name>`.
6. A Node run's rendered report contains no `mvn`.
7. `docs/operator-guide.md` names the npm cache variable.

Hermetic: no network (the fixture remotes are local `file://` repositories), no docker (every
pre-spend seam is faked by `stub_pre_spend_probes`; the Node runner is `FakeRunner`), no image build;
`git` on the box only.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness import multirepo, node_gate
from autonomous_agent.harness.abx_harness import NODE_GATE_DEVIATION
from autonomous_agent.harness.corpus import (
    CORPUS_CACHE_ENV,
    PINS_FILENAME,
    Corpus,
    Member,
    get_corpus,
)
from autonomous_agent.harness.maven import LOCAL_RUNTIME
from autonomous_agent.harness.node_gate import NODE_IMAGE, run_node_gate
from autonomous_agent.harness.task import foreign_corpus_refusal
from extensions.agentcore import client
from extensions.agentcore.constants import ACTION_ABX
from tests.harness.launch_support import (
    SAMPLE_CORPUS,
    SAMPLE_NODE_CORPUS,
    register_sample_node_task,
    register_samples,
)
from tests.harness.preflight_fakes import stub_pre_spend_probes
from tests.harness.test_node_gate_gate import (
    ALPHA_TRUTHY,
    BASELINES,
    BETA_202,
    TWO_REPOS,
    FakeRunner,
    _polyrepo,
)
from tests.harness.test_report_toolchain_label import MAVEN_WORDS, _node_run, _render

ROOT = Path(__file__).resolve().parents[2]
NODE = SAMPLE_NODE_CORPUS.name
MAVEN = SAMPLE_CORPUS.name
#: The fixture's three repositories: the task's start repository and two more of its reference set,
#: on three branch names.
FIXTURE_REPOS: tuple[tuple[str, str], ...] = (
    ("quote-api", "main"),
    ("ledger-api", "master"),
    ("settlement-api", "develop"),
)
#: The `gate: … node` line, for the runtime the pre-spend stub answers.
NODE_GATE_LINE = (
    "gate: docker node — baselines per touched repository at gate time "
    "(runs/_baselines/node-baseline-*.json)"
)
_GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
}


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, **_GIT_IDENTITY},
    ).stdout


class _Stop(Exception):
    """Raised by a re-faked step that must not be reached."""


def _stop(*args: object, **kwargs: object) -> None:
    raise _Stop


def _fixture_corpus(tmp_path: Path) -> Corpus:
    """Three tiny repositories under `<tmp>/src/`, one commit each with a `package.json` naming an
    `@sample/` package (the needle) and a `test:unit` script, served over `file://`; the sample
    Node corpus in the registry's shape - `kind polyrepo`, `toolchain node`."""
    members: list[Member] = []
    for name, branch in FIXTURE_REPOS:
        origin = tmp_path / "src" / name
        origin.mkdir(parents=True)
        _git("init", "-q", "-b", branch, ".", cwd=origin)
        manifest = {
            "name": f"@sample/{name}",
            "version": "1.0.0",
            "scripts": {"test:unit": "tape 'test/unit/**/*.test.js' | tap-xunit > xunit.xml"},
        }
        (origin / "package.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
        _git("add", "package.json", cwd=origin)
        _git("commit", "-q", "-m", f"{name}: pin", cwd=origin)
        sha = _git("rev-parse", "HEAD", cwd=origin).strip()
        members.append(
            Member(name=name, clone_url=origin.as_uri(), branch=branch, pinned_sha=sha, kind="code")
        )
    return Corpus(
        name=NODE,
        clone_url="",
        branch="",
        pinned_sha="",
        kind="polyrepo",
        toolchain="node",
        members=tuple(members),
        needle=SAMPLE_NODE_CORPUS.needle,
    )


def _argv(tmp_path: Path, corpus: str, task: str, report: str) -> list[str]:
    return [
        "--corpus",
        corpus,
        "--tasks",
        task,
        "--arm",
        "a+b+x",
        "--dry-run",
        "--run-id",
        "t",
        "--report",
        str(tmp_path / report),
    ]


def _run_meta(runs: Path) -> dict[str, object]:
    meta = json.loads((runs / "t" / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8"))
    assert isinstance(meta, dict)
    return meta


def test_exit_criteria_mojaloop_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    maven_task, node_task = register_samples(monkeypatch)

    # --- 1. the refusal, both directions ---------------------------------------------------------
    assert foreign_corpus_refusal([node_task], NODE) is None
    assert foreign_corpus_refusal([maven_task], MAVEN) is None
    refused = foreign_corpus_refusal([node_task], MAVEN)
    assert refused is not None and refused.startswith(
        f"task {node_task.id} is written against corpus '{NODE}', not the selected '{MAVEN}'"
    )
    refused = foreign_corpus_refusal([maven_task], NODE)
    assert refused is not None and refused.startswith(
        f"task {maven_task.id} is written against corpus '{MAVEN}', not the selected '{NODE}'"
    )

    # --- 2. the Node dry run over the fixture polyrepo: fetched on first use, the Node gate -------
    fixture = _fixture_corpus(tmp_path)
    cache = tmp_path / "cache"
    runs = tmp_path / "runs"
    with monkeypatch.context() as mp:
        mp.setenv(CORPUS_CACHE_ENV, str(cache))
        mp.setitem(corpus_module.REGISTRY, NODE, fixture)
        mp.setattr(abx_benchmark, "RUNS_DIR", runs)
        mp.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
        mp.delenv("AA_ARM_CACHE_BASELINE", raising=False)
        stub_pre_spend_probes(mp)
        # A Node corpus never computes a Maven baseline, sweeps a `.m2` or builds the mono layout.
        mp.setattr(abx_benchmark, "baseline_outcomes", _stop)
        mp.setattr(abx_benchmark, "sweep_gate_residue", _stop)
        mp.setattr(multirepo, "build_layout", _stop)
        assert not cache.exists(), "the first run starts from no corpus at all"

        code = abx_benchmark.main(_argv(tmp_path, NODE, node_task.id, "r.md"))

        assert code == 4
        err = capsys.readouterr().err
        assert f"corpus {NODE}: fetching 3 repositories into {cache / NODE}" in err
        assert f"corpus {NODE}: 3 repositories at their pins in" in err
        assert "layout: 3 services on port" in err
        assert "['quote-api'] reachable from the start repo" in err
        assert NODE_GATE_LINE in err
        assert re.search(r"^gate: .*\bnode\b", err, re.MULTILINE)
        assert "computing the baseline" not in err
        assert "dry run: preflight passed, no model invoked, no trial run" in err
        root = cache / NODE
        for member in fixture.members:
            clone = root / member.name
            assert _git("rev-parse", "HEAD", cwd=clone).strip() == member.pinned_sha, member.name
            assert fixture.needle in (clone / "package.json").read_text(encoding="utf-8")
        assert json.loads((root / PINS_FILENAME).read_text(encoding="utf-8")) == {
            m.name: m.pinned_sha for m in fixture.members
        }
        assert (cache / ".npm").is_dir(), "gate.npm = <cache>/.npm, created"
        meta = _run_meta(runs)
        assert meta["corpus"] == NODE and meta["toolchain"] == "node"
        assert meta["layout"] == "multirepo" and meta["gate_baseline"] == {}
        deviations = meta["deviations"]
        assert isinstance(deviations, list) and NODE_GATE_DEVIATION in deviations
    assert get_corpus(NODE) is SAMPLE_NODE_CORPUS, "the registry is restored"

    # --- 3. the Maven dry run keeps the Maven lines -----------------------------------------------
    corpus_dir = tmp_path / MAVEN
    (corpus_dir / ".git").mkdir(parents=True)
    runs_tt = tmp_path / "runs-tt"
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", runs_tt)
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    stub_pre_spend_probes(monkeypatch)
    # The mono corpus keeps its refusal: the harness never fetches the mono clone itself.
    monkeypatch.setattr(abx_benchmark, "ensure_corpus", _stop)

    code = abx_benchmark.main(_argv(tmp_path, MAVEN, maven_task.id, "tt.md"))

    assert code == 4
    err = capsys.readouterr().err
    assert "lorekeeper: ok" in err
    assert "dry run: preflight passed, no model invoked, no trial run" in err
    assert not re.search(r"^gate: .*\bnode\b", err, re.MULTILINE), "no Node gate line"
    assert f"corpus {NODE}" not in err and "node-baseline" not in err
    meta = _run_meta(runs_tt)
    assert meta["corpus"] == MAVEN and meta["toolchain"] == "maven"
    assert meta["layout"] == "mono"
    deviations = meta["deviations"]
    assert isinstance(deviations, list) and NODE_GATE_DEVIATION not in deviations

    # --- 4. the AgentCore client: a Node corpus carries no Maven digest ---------------------------
    args = client.build_parser().parse_args(
        ["abx", "--corpus", NODE, "--tasks", node_task.id, "--arm", "B"]
    )
    # A Maven corpus would refuse this variable (it names no directory); a Node corpus never reads it.
    payload = client.build_payload(
        args, env={"AA_ARM_CACHE_BASELINE": str(tmp_path / "no-such-snapshot")}
    )
    assert payload["action"] == ACTION_ABX
    assert payload["corpus"] == NODE
    assert payload["overrides"]["harness"]["corpus"] == NODE
    assert payload["tasks"] == [node_task.id] and payload["arm"] == "B"
    assert "expected_m2_digest" not in payload

    # --- 5. the Node gate over the fixture: one regression, one newly passing, `::` ids -----------
    repos, pins = _polyrepo(tmp_path / "gate")
    monkeypatch.setattr(node_gate, "run_repo", FakeRunner(dict(TWO_REPOS)))

    def baseline_for(name: str) -> dict[str, str]:
        return dict(BASELINES[name])

    result = run_node_gate(
        repos,
        pins,
        baseline_for,
        tmp_path / "gate" / "gate-a-1",
        LOCAL_RUNTIME,
        tmp_path / "gate" / ".npm",
        90,
    )
    assert result.ran is True and result.compiled is True
    assert result.regressions == [ALPHA_TRUTHY] == ["alpha::tap::pause bank > should be truthy"]
    assert result.newly_passing == [BETA_202] == ["beta::quotes handlers POST::returns 202"]
    for test_id in (*result.regressions, *result.newly_passing):
        repo, suite, name = test_id.split("::")
        assert repo in repos and suite and name, test_id
    assert result.by_service["alpha"]["source"] == "tap"
    assert result.by_service["beta"]["source"] == "junit"
    assert result.summary == "2 repositories; 5 tests; 1 failing; 1 regressions"

    # --- 6. a Node run's rendered report carries no `mvn` -----------------------------------------
    register_sample_node_task(monkeypatch)
    run_dir = _node_run(tmp_path / "node-run")
    report, flow = _render(run_dir, tmp_path / "node-report.md")
    text = report.decode("utf-8")
    assert "mvn" not in text
    assert not MAVEN_WORDS.search(text), sorted({m.group(0) for m in MAVEN_WORDS.finditer(text)})
    assert NODE_IMAGE in text and "Node gate" in text
    assert not MAVEN_WORDS.search(flow.decode("utf-8"))

    # --- 7. the operator guide names the npm cache variable --------------------------------------
    assert "AA_NPM_CACHE_DIR" in (ROOT / "docs" / "operator-guide.md").read_text(encoding="utf-8")
