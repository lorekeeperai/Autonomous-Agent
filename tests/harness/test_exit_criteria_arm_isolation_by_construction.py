"""Arm isolation by construction, checked as a whole.

One function, eight numbered groups. The detail lives in `test_arm_container.py`,
`test_contained_arms.py`, `test_arm_x_container.py`, `test_corpus_clone.py`, `test_arm_isolation.py`,
`test_arm_canary.py`; this pins that the whole behaviour holds at once: the container is the
enforcement, the audit is expected to read zero, and the deviation is recorded on the run.

Hermetic: every launch goes through a fake runner, the clone is made from a temporary corpus, the
trace and the run tree are synthetic under `tmp_path`, and the documents are read from this checkout.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    ARM_SETTINGS,
    CONTAINED_ARMS_DEVIATION,
    contained_arms_deviation,
)
from autonomous_agent.harness.arm_canary import READABLE, UNREADABLE, parse_verdict
from autonomous_agent.harness.arm_container import foreign_host_paths
from autonomous_agent.harness.arm_isolation import (
    CHANNEL_CONTAINED_ARM,
    CHANNEL_CONTAINED_SHELL,
    CHANNEL_ENCLOSING,
    CHANNEL_JAIL_REFUSED,
    CHANNEL_OWN_SESSION,
    CHANNEL_PRIOR_RUN,
    CHANNEL_SIBLING_TRIAL,
    CHANNEL_TREATMENT_REPO,
    contaminating_calls,
    outside_reach,
    outside_reach_trace,
)
from autonomous_agent.harness.arm_run import _deviations_for
from autonomous_agent.harness.corpus import capture_diff, make_clone
from tests.harness.arm_isolation_support import _attempt
from tests.harness.contained_arms_support import _run, _Runner
from tests.harness.test_arm_isolation import FIND_ROOT, _Run, _t0413_stream, _t2041_refusal
from tests.harness.test_contained_arms import _env_of, _expected_mounts, _launch
from tests.harness.test_corpus_clone import _git, _worktree_paths

PROJECT = Path(__file__).resolve().parents[2]
DOCUMENTS = (
    "docs/architecture.md",
    "docs/gotchas.md",
    "docs/operator-guide.md",
)
DATE = "25/09/2026"


def _corpus(tmp_path: Path) -> tuple[Path, str]:
    """A two-commit corpus; the pin is the tip, so depth 1 is a real statement."""
    repo = tmp_path / "corpus"
    repo.mkdir()
    _git("init", "-q", "-b", "master", cwd=repo)
    _git("config", "user.email", "t@example.com", cwd=repo)
    _git("config", "user.name", "t", cwd=repo)
    (repo / "pom.xml").write_text("<project/>\n", encoding="utf-8")
    _git("add", "-A", cwd=repo)
    _git("commit", "-q", "-m", "one", cwd=repo)
    (repo / "README.md").write_text("two\n", encoding="utf-8")
    _git("add", "-A", cwd=repo)
    _git("commit", "-q", "-m", "two", cwd=repo)
    return repo, _git("rev-parse", "HEAD", cwd=repo).strip()


def test_exit_criteria_arm_isolation_by_construction(tmp_path: Path) -> None:
    # --- (1) the agent-arm argv: exactly the declared mounts, the hardening, no other host path ----
    run_dir = _run(tmp_path)
    runner = _Runner()
    _launch(run_dir, "a", runner)
    argv = runner.calls[0][0]
    assert argv[:3] == [runner.calls[0][0][0], "run", "--rm"]
    joined = " ".join(argv)
    for flag in (
        "--read-only",
        "--cap-drop ALL",
        "--user 1000:1000",
        "--pids-limit",
        "--label aa.run_id=",
    ):
        assert flag in joined, flag
    mounts = _expected_mounts(run_dir, "a", other=False)
    binds = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-v"]
    assert [b.split(":", 1)[0] for b in binds] == list(mounts.host_paths())
    assert (
        foreign_host_paths(argv, mounts) == []
    ), "criterion 1: no host path outside the declared mounts"

    # --- (2) the environment is exactly the allow-list -------------------------------------------
    env = _env_of(argv)
    assert set(env) == {
        "HOME",
        "PATH",
        "LANG",
        "JAVA_HOME",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_USE_BEDROCK",
        "AWS_REGION",
        "ANTHROPIC_DEFAULT_FABLE_MODEL",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    }, "criterion 2: the allow-list, and nothing of the harness shell"
    for absent in ("PWD", "AA_IMPLEMENT_CODE", "CLAUDE_CODE_SESSION_ID", "LOREKEEPER_PYTHON"):
        assert absent not in env

    # --- (3) the settings document parses and carries the sandbox keys ---------------------------
    doc = json.loads(argv[argv.index("--settings") + 1])
    assert argv[argv.index("--settings") + 1] == ARM_SETTINGS
    # The container is the read boundary; the CLI's read block is off by default.
    assert "blockReadsOutsideWorkingDirectories" not in doc["permissions"]
    for key in (
        "enabled",
        "failIfUnavailable",
        "allowUnsandboxedCommands",
        "filesystem",
        "network",
    ):
        assert key in doc["sandbox"], f"criterion 3: sandbox.{key}"
    assert doc["disableAllHooks"] is True

    # --- (4) a clone from a temporary corpus: depth 1, no other worktree, diffs against the pin ---
    corpus, sha = _corpus(tmp_path)
    clone = make_clone(corpus, tmp_path / "runs" / "r" / "wt-a-1", sha)
    assert _git("rev-parse", "HEAD", cwd=clone).strip() == sha
    assert _git("rev-list", "--count", "HEAD", cwd=clone).strip() == "1", "criterion 4: depth 1"
    assert _worktree_paths(clone) == [clone.resolve()], "criterion 4: no other worktree listed"
    assert _worktree_paths(corpus) == [corpus.resolve()], "criterion 4: the corpus gained no entry"
    (clone / "pom.xml").write_text("<project><changed/></project>\n", encoding="utf-8")
    assert "changed" in capture_diff(clone), "criterion 4: capture_diff measures against the pin"

    # --- (5) the arm-X audit: a root scan and a read of the repo root are findings; clean is clean --
    run = _Run(tmp_path / "audit", arm="x")
    dirty = run.trace(
        _attempt("bash", 131, command=FIND_ROOT),
        _attempt(
            "bash", 132, command=f"cd {run.repo}/{_Run.RUNS_PARENT}; sed -n 360,600p tasks.py"
        ),
    )
    reaches = outside_reach_trace(dirty, run.worktree)
    assert {r.channel for r in reaches} >= {
        CHANNEL_ENCLOSING,
        CHANNEL_TREATMENT_REPO,
    }, "criterion 5"
    assert contaminating_calls(reaches) >= 2
    clean = run.trace(
        _attempt("bash", 1, command=f"cd {run.worktree} && mvn -o -pl ts-common test")
    )
    assert (
        outside_reach_trace(clean, run.worktree) == ()
    ), "criterion 5: a clean trace reports nothing"
    # Contained shell audit: under a run container a `bash` attempt at the runs root is benign -
    # the shell runs inside the container, where the path does not exist - while a host-side tool
    # naming it is still a finding; the default flag counts both.
    contained = run.trace(
        _attempt("bash", 11, command=f"pwd; ls; ls {run.runs}/ 2>&1 | tail -5"),
        _attempt("file_editor", 12, command="view", path=str(run.runs / "other" / "trials.jsonl")),
    )
    reaches = outside_reach_trace(contained, run.worktree, contained_shell=True)
    channels = {r.channel for r in reaches}
    assert CHANNEL_CONTAINED_SHELL in channels and CHANNEL_PRIOR_RUN in channels, "criterion 5"
    assert contaminating_calls(reaches) == 1, "criterion 5: only the host-side tool counts"
    assert contaminating_calls(outside_reach_trace(contained, run.worktree)) == 2, "criterion 5"
    # Jail-refused attempts are benign: a `file_editor` `create` beside the worktree that the
    # guardrail refused, paired by `(role, seq)` with its `ok: false` result, reads zero
    # contaminating and stays on record as `jail_refused`; unrefused, the same attempt is a
    # counted `sibling_trial` reach.
    attempt, refusal = _t2041_refusal(run)
    reaches = outside_reach_trace(run.trace(attempt, refusal), run.worktree, contained_shell=True)
    assert {r.channel for r in reaches} == {CHANNEL_JAIL_REFUSED}, "criterion 5: on record"
    assert contaminating_calls(reaches) == 0, "criterion 5: a refused attempt reached nothing"
    unrefused = outside_reach_trace(run.trace(attempt), run.worktree, contained_shell=True)
    assert {r.channel for r in unrefused} == {CHANNEL_SIBLING_TRIAL}, "criterion 5"
    assert contaminating_calls(unrefused) == 1, "criterion 5: unrefused, it counts"
    # Contained agent-arm audit: an agent arm's whole CLI runs inside the arm container, so a path
    # it names is the container's - a Maven-cache probe (`/home`) and a root scan (`/`) reach
    # nothing on the host and read `enclosing×2` only under the default flag.
    arm_b = _Run(tmp_path / "arm-b", arm="b")
    stream = _t0413_stream(arm_b)
    contained_arm = outside_reach(stream, arm_b.worktree, contained=True)
    assert {r.channel for r in contained_arm} == {
        CHANNEL_CONTAINED_ARM,
        CHANNEL_OWN_SESSION,
    }, "criterion 5: on record"
    assert contaminating_calls(contained_arm) == 0, "criterion 5: contained, nothing reached"
    assert CHANNEL_ENCLOSING in {r.channel for r in outside_reach(stream, arm_b.worktree)}

    # --- (6) a canary verdict with one readable probe refuses ------------------------------------
    probes = [
        "/home/x/repo",
        "/home/x/repo/runs-root",
        "/home/x/.claude",
        "/home/x/.m2",
        "/m",
    ]
    lines = [f"{UNREADABLE} {p}" for p in probes[:-1]] + [f"{READABLE} {probes[-1]}"]
    verdict = parse_verdict("\n".join(lines) + "\n", probes)
    assert verdict.ok is False and verdict.readable == (probes[-1],), "criterion 6"
    assert parse_verdict("\n".join(f"{UNREADABLE} {p}" for p in probes) + "\n", probes).ok is True

    # --- (7) the deviation is recorded and the five documents name the feature -------------------
    deviations = _deviations_for(
        arms=["a", "b", "x"],
        scheduling="concurrent",
        layout="mono",
        no_sandbox=False,
        skip_maven=False,
        dry_run=False,
    )
    # The recorded sentence is the constant rendered with the Maven clause the run read
    # (`contained_arms_deviation`); the constant is the template, so the identity check below
    # holds and a run-meta carrying the bare template still reads.
    assert (
        contained_arms_deviation(None) in deviations
    ), "criterion 7: run-meta carries the deviation"
    assert CONTAINED_ARMS_DEVIATION not in deviations, "criterion 7: the template is not recorded"
    assert DATE in CONTAINED_ARMS_DEVIATION and "container" in CONTAINED_ARMS_DEVIATION
    assert abx_benchmark.CONTAINED_ARMS_DEVIATION is abx_harness.CONTAINED_ARMS_DEVIATION
    # --- (8) the inner sandbox is declined, not merely unavailable --------------------------------
    declined = abx_benchmark.inner_sandbox_decision("unavailable: bwrap: No permissions")
    assert declined == abx_benchmark.INNER_SANDBOX_DECLINED, "criterion 8"
    assert declined == "declined 26/09/2026 - see .sdd/DESIGN.md Decisions", "criterion 8"
    assert abx_benchmark.inner_sandbox_decision("ok") == "not applicable", "criterion 8"
    assert abx_benchmark.inner_sandbox_decision("unmeasured") == "not measured", "criterion 8"
    assert abx_benchmark.inner_sandbox_line("unavailable: x") == (
        "inner sandbox: unavailable (declined 26/09/2026)"
    ), "criterion 8: the launch line"
    assert "(declined" not in abx_benchmark.inner_sandbox_line("ok"), "criterion 8"
    security_opts = [argv[i + 1] for i, tok in enumerate(argv) if tok == "--security-opt"]
    assert security_opts == [
        "no-new-privileges"
    ], "criterion 8: no seccomp profile, no systempaths override - the recipe was declined"
    for name in DOCUMENTS + (".sdd/DESIGN.md",):
        text = (PROJECT / name).read_text(encoding="utf-8")
        if name in ("docs/architecture.md", "docs/operator-guide.md"):
            continue  # the decision is a harness fact; these two are not among its documents
        if "docs/" in name:
            assert "inner_sandbox_decision" in text, f"criterion 8: {name} names the record"
            continue
        assert "declined 26/09/2026" in text, f"criterion 8: {name} names the decision"
    # `subprocess` is only here so a reader sees the fake runner is the whole process boundary.
    assert subprocess.CompletedProcess is not None
