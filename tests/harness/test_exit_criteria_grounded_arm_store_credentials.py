"""A grounded arm's store credentials and the frozen credential horizon, end to end.

One function, twelve numbered groups. The detail lives in `test_arm_credentials.py`,
`test_arm_mcp.py`, `test_arm_store_probe.py`, `test_contained_arms.py`, `test_tool_usage.py` and
`test_arm_container.py`; this pins that the whole behaviour holds at once: a grounded arm's
container holds two identities under two prefixes (the trial's Bedrock session and the store's,
which lives in another account), no secret reaches a file, the store is probed before the first
trial is paid for and guarded after (a failed Lorekeeper init is an `error`, never a scored `ok`),
the cache tmpfs is the user's, `uv` is in the image, the module is there, and the documents say so.

Hermetic: every launch goes through the fake runner and the injected sessions
`test_contained_arms.py` defines, the probe is built and parsed without a daemon, the run tree is
under `tmp_path`, and the documents are read from this checkout. No credential value here is real:
every one is the fixture the detail tests already use.

Groups 9 to 12, the credential horizon: a frozen session shorter than the cap is refused before any
container starts, an expired-token stream is an `error` naming the expired session,
`run-meta.json` carries `credential_horizon`, and the gotchas name the remedy. The drive hands
the real `credential_preflight` fake sessions through `test_abx_benchmark._horizon_drive`, so
nothing here builds a boto3 session or reaches IMDS.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.arm_container import (
    CACHE_TMPFS_OPTIONS,
    CONTAINER_HOME,
    TMP_TMPFS_OPTIONS,
    TMPFS_OPTIONS,
    foreign_host_paths,
)
from autonomous_agent.harness.arm_credentials import (
    REFRESH_COMMAND,
    STORE_CREDENTIAL_KEYS,
    STORE_PROFILE_ENV,
)
from autonomous_agent.harness.arm_mcp import SERVER_CREDENTIAL_EXPANSIONS
from autonomous_agent.harness.arm_run import RUN_META_NAME
from autonomous_agent.harness.arm_store_probe import REDACTED, parse_probe, store_probe_argv
from autonomous_agent.harness.tool_usage import ToolUsage, usage_from_stream
from tests.harness.contained_arms_support import CREDS, _run, _Runner
from tests.harness.launch_support import register_sample_task
from tests.harness.test_abx_benchmark import (
    _assert_no_horizon_secret,
    _bedrock_session,
    _horizon_drive,
    _Spent,
)
from tests.harness.test_arm_credentials import T2041_EXPIRY
from tests.harness.test_arm_store_probe import (
    RESULT_LINE,
    SERVER_LOGS,
    STORE_SECRET,
    STORE_TOKEN,
    TOOLS_LINE,
    _assert_no_secret,
    _grounded_env,
    _traceback,
)
from tests.harness.test_contained_arms import (
    EXPIRED_RESULT,
    EXPIRED_SENTENCE,
    STORE_CREDS,
    STORE_IDENTITY,
    _env_of,
    _expected_mounts,
    _init,
    _launch,
    _StoreSession,
    _turn,
)

PROJECT = Path(__file__).resolve().parents[2]
DOCKERFILE = PROJECT / "autonomous_agent" / "harness" / "arm_image" / "Dockerfile"
#: The product's documents the feature touches.
DOCUMENTS = ("docs/gotchas.md", "docs/operator-guide.md")
#: The two identities on this box, named by role - never by key - in every document: the trial's
#: Bedrock session and the store's profile role (the host's `LOREKEEPER_AWS_PROFILE=lorekeeper`).
BEDROCK_ROLE = "EdoAdmin"
STORE_ROLE = "EdoLorekeeper"
#: The instance role the documents name.
INSTANCE_ROLE = "Lorekeeper-EC2-Admin"
#: What a real long-lived or session key id looks like; a doc must hold none.
KEY_SHAPED = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")


def test_exit_criteria_grounded_arm_store_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    register_sample_task(monkeypatch)

    # --- (1) the arm-B argv carries the store identity beside the trial identity, and they differ ---
    run_dir = _run(tmp_path)
    session = _StoreSession(STORE_IDENTITY)
    runner = _Runner("")
    _launch(run_dir, "b", runner, store_session=session)
    ((argv, _),) = runner.calls
    assert argv[1:3] == ["run", "--rm"], "criterion 1: the trial is a `docker run`"
    env = _env_of(argv)
    assert session.asked == 1, "criterion 1: the store identity is the injected session's, frozen"
    assert env["LOREKEEPER_AWS_ACCESS_KEY_ID"] == STORE_IDENTITY.access_key
    assert env["LOREKEEPER_AWS_SECRET_ACCESS_KEY"] == STORE_IDENTITY.secret_key
    assert env["AWS_ACCESS_KEY_ID"] == CREDS["AWS_ACCESS_KEY_ID"]
    assert env["AWS_SECRET_ACCESS_KEY"] == CREDS["AWS_SECRET_ACCESS_KEY"]
    for key in ("ACCESS_KEY_ID", "SECRET_ACCESS_KEY"):
        assert env[f"AWS_{key}"] != env[f"LOREKEEPER_AWS_{key}"], f"criterion 1: {key} differs"
    assert STORE_CREDENTIAL_KEYS <= set(env), "criterion 1: all three store keys ride in the env"

    # --- (2) the written server document holds the expansions and no literal credential value -----
    path = run_dir / "mcp-b-1.json"
    text = path.read_text(encoding="utf-8")
    block = json.loads(text)["mcpServers"]["lorekeeper"]["env"]
    for aws_key, expansion in SERVER_CREDENTIAL_EXPANSIONS.items():
        assert block[aws_key] == expansion, f"criterion 2: {aws_key} is an expansion"
        assert expansion.startswith("${LOREKEEPER_AWS_")
    assert not set(block) & STORE_CREDENTIAL_KEYS, "criterion 2: no literal store key in the file"
    for value in (*STORE_CREDS.values(), *CREDS.values()):
        assert value not in text, "criterion 2: a credential value reached the run directory"

    # --- (3) a failed lorekeeper init is an error with the stated reason; connected leaves ok ------
    failed = _init({"lorekeeper": "failed", "aws-mcp": "failed"}) + "\n" + _turn()
    _, status, reason = _launch(run_dir, "b", _Runner(failed))
    assert (status, reason) == (
        "error",
        "lorekeeper MCP server failed inside the container",
    ), "criterion 3: never a scored ok"
    stream = (run_dir / "stream-b-1.jsonl").read_text(encoding="utf-8").splitlines()
    usage = usage_from_stream(stream)
    assert usage.server_status == {"lorekeeper": "failed", "aws-mcp": "failed"}
    record = usage.as_dict()  # the payload `tools-b-1.json` is written from
    assert record["server_status"] == {"lorekeeper": "failed", "aws-mcp": "failed"}
    assert ToolUsage.from_dict(json.loads(json.dumps(record))).server_status == usage.server_status
    connected = _init({"lorekeeper": "connected", "aws-mcp": "failed"}) + "\n" + _turn()
    _, status, reason = _launch(run_dir, "b", _Runner(connected))
    assert (status, reason) == ("ok", ""), "criterion 3: connected leaves the verdict alone"

    # --- (4) the probe argv is the hardening plus exactly the grounded env; the verdict redacts -----
    grounded = _grounded_env()
    probe = store_probe_argv(runtime=argv[0], image="aa-arm:test", env=grounded, run_id="t")
    assert probe[1:3] == ["run", "--rm"]
    joined = " ".join(probe)
    for flag in ("--read-only", "--cap-drop ALL", "--user 1000:1000", "--pids-limit"):
        assert flag in joined, f"criterion 4: {flag}"
    assert "-v" not in probe, "criterion 4: no worktree, config, cache or MCP mount"
    assert _env_of(probe) == grounded, "criterion 4: exactly the grounded environment"
    assert STORE_CREDENTIAL_KEYS <= set(grounded) and "AWS_ACCESS_KEY_ID" not in grounded
    secrets = (STORE_SECRET, STORE_TOKEN)
    assert parse_probe(RESULT_LINE + "\n" + TOOLS_LINE + "\n", SERVER_LOGS, 0, secrets).ok is True
    refused = parse_probe("", _traceback(filler_lines=30), 1, secrets)
    assert refused.ok is False and refused.reason.startswith("exited 1")
    assert REDACTED in refused.reason and "AccessDenied" in refused.reason
    _assert_no_secret(refused.reason)

    # --- (5) the cache tmpfs is the unprivileged user's -------------------------------------------
    cache = f"{CONTAINER_HOME}/.cache"
    assert TMPFS_OPTIONS[cache] == CACHE_TMPFS_OPTIONS
    assert "uid=1000,gid=1000" in CACHE_TMPFS_OPTIONS, "criterion 5"
    tmpfs = [argv[i + 1] for i, tok in enumerate(argv) if tok == "--tmpfs"]
    assert f"{cache}:{CACHE_TMPFS_OPTIONS}" in tmpfs, "criterion 5: mounted on the trial"
    assert f"/tmp:{TMP_TMPFS_OPTIONS}" in tmpfs and "exec" in TMP_TMPFS_OPTIONS, "/tmp unchanged"
    assert f"{cache}:{CACHE_TMPFS_OPTIONS}" in probe, "criterion 5: and on the probe"
    assert foreign_host_paths(argv, _expected_mounts(run_dir, "b", other=False)) == []

    # --- (6) the image installs uv and verifies uvx, after the Lorekeeper layer -------------------
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    assert "pip install --no-cache-dir uv" in dockerfile, "criterion 6"
    assert "test -x /usr/local/bin/uvx" in dockerfile, "criterion 6: verified at build"
    assert dockerfile.index("/opt/src/lorekeeper") < dockerfile.index("--no-cache-dir uv")

    # --- (7) the probe module is the harness's ----------------------------------------------------
    assert (PROJECT / "autonomous_agent" / "harness" / "arm_store_probe.py").is_file()

    # --- (8) the documents name the two identities and hold no key --------------------------------
    for name in DOCUMENTS:
        doc = (PROJECT / name).read_text(encoding="utf-8")
        if name != "docs/operator-guide.md":
            for role in (BEDROCK_ROLE, STORE_ROLE):
                assert role in doc, f"criterion 8: {name} names the {role} identity"
            assert (
                STORE_PROFILE_ENV in doc
            ), f"criterion 8: {name} names the store's profile variable"
        assert not KEY_SHAPED.search(doc), f"criterion 8: {name} holds a key-shaped literal"
    assert INSTANCE_ROLE in (PROJECT / "docs/gotchas.md").read_text(encoding="utf-8"), "IMDS"

    # --- (9) a frozen session shorter than the cap is refused before any container starts ---------
    # The default session 0:29:41 from expiry under an 8 h cap. `EXIT_PREFLIGHT` after the store
    # probe and before the gate, the expiry and the remedy named, no value printed, no run-meta
    # written, `run_arms` never reached (it would have raised `_Spent`).
    code = _horizon_drive(
        tmp_path, monkeypatch, "--agent-timeout", "28800", bedrock=_bedrock_session(T2041_EXPIRY)
    )
    err = capsys.readouterr().err
    assert code == abx_benchmark.EXIT_PREFLIGHT, f"criterion 9: refused pre-spend: {err}"
    assert "frozen credentials: REFUSED before any container started" in err, "criterion 9"
    assert "expires at 21:11:00Z, 0:29:41 from now" in err, "criterion 9: the expiry is named"
    assert "capped at 8:00:00 (--agent-timeout 28800)" in err, "criterion 9: the cap is named"
    assert REFRESH_COMMAND in err, "criterion 9: the remedy is named"
    assert err.index("store probe: ok") < err.index("frozen credentials: REFUSED"), "criterion 9"
    assert not (tmp_path / "runs" / "t" / RUN_META_NAME).exists(), "criterion 9: before run-meta"
    _assert_no_horizon_secret(err)
    assert not KEY_SHAPED.search(err), "criterion 9: no key-shaped value on stderr"

    # --- (10) a stream carrying an expired-token result is an error naming the session ------------
    _, status, reason = _launch(run_dir, "a", _Runner((1, _turn() + "\n" + EXPIRED_RESULT)))
    assert (status, reason) == ("error", EXPIRED_SENTENCE.format(n=1)), "criterion 10"
    assert "expired" in reason and "outlived its session" in reason, "criterion 10: named"

    # --- (11) run-meta carries credential_horizon for a launch whose sessions cover the cap ------
    with pytest.raises(_Spent):
        _horizon_drive(tmp_path, monkeypatch, "--agent-timeout", "28800")
    assert "frozen credentials: ok" in capsys.readouterr().err, "criterion 11: the line"
    meta_text = (tmp_path / "runs" / "t" / RUN_META_NAME).read_text(encoding="utf-8")
    horizon = json.loads(meta_text)["credential_horizon"]
    assert horizon["ok"] is True and horizon["horizon_s"] == 28_800, "criterion 11"
    assert set(horizon["sessions"]) == {"bedrock", "store"}, "criterion 11: both labels"
    assert horizon["sessions"]["store"]["identity"] == "profile 'lorekeeper'", "criterion 11"
    assert all(s["expires_at"] for s in horizon["sessions"].values()), "criterion 11: expiries"
    _assert_no_horizon_secret(meta_text)
    assert not KEY_SHAPED.search(meta_text), "criterion 11: no key-shaped value in run-meta"

    # --- (12) the gotchas name the remedy ---------------------------------------------------------
    assert REFRESH_COMMAND in (PROJECT / "docs/gotchas.md").read_text(encoding="utf-8"), "remedy"
