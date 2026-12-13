"""Tests for `autonomous_agent/harness/arm_store_probe.py` - the store preflight probe.

Before the first grounded trial is paid for, the harness starts the arm image with the trial's
hardening and the grounded trial's environment, runs the in-image Lorekeeper server
(`LOREKEEPER_SERVER_COMMAND`) with one JSON-RPC `initialize` request on stdin, and requires a
JSON-RPC `result` line and a clean exit. A server that dies at startup (for example with
`AccessDenied` on the store bucket) would otherwise leave an ungrounded trial journalled `ok`; the
probe refuses the run in seconds and for no Bedrock call.

Most tests need no daemon: the argv is pure, the verdict is parsed from text, and `run_store_probe`
is driven through an injected runner (the canary's `Runner` seam). Every fixture secret is a
recognisable dummy so the assertion that no message carries it is a real one. One test is `live`:
it starts the real image on this box with the real store keys and the real store session and asserts
the server answered.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import secrets as _secrets
import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from autonomous_agent import processes
from autonomous_agent.containers import launch_env_of
from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.harness.arm_canary import Runner
from autonomous_agent.harness.arm_container import (
    TMPFS_OPTIONS,
    ArmMounts,
    arm_image,
    container_env,
    container_run_argv,
    foreign_host_paths,
)
from autonomous_agent.harness.arm_credentials import STORE_CREDENTIAL_KEYS, STORE_PROFILE_ENV
from autonomous_agent.harness.arm_mcp import LOREKEEPER_SERVER_COMMAND, SERVER_CREDENTIAL_EXPANSIONS
from autonomous_agent.harness.arm_store_probe import (
    INITIALIZE_REQUEST,
    PROBE_MOUNTS,
    PROBE_REQUESTS,
    REDACTED,
    REQUIRED_TOOLS,
    STDERR_TAIL_CHARS,
    STORE_PROBE_NAME_PREFIX,
    STORE_PROBE_TIMEOUT_S,
    StoreProbeVerdict,
    advertised_tools,
    identity_source,
    missing_tools,
    parse_probe,
    redact,
    run_process,
    run_store_probe,
    secret_values,
    store_probe_argv,
    store_probe_command,
)

# --- fixtures: recognisable dummies, never real ---------------------------------------------------


def _dummy(*parts: str) -> str:
    """A fixture value from its parts: recognisable in a message, never a credential."""
    return "-".join(parts)


#: Every value is a dummy with a distinctive core, so `in` on a message is a meaningful check.
STORE_KEY_ID = "AKIAFIXTURESTOREKEYID"
STORE_SECRET = _dummy("fixture", "store", "secret", "0123456789abcdefghijklmnopqrstuvwxyz")
STORE_TOKEN = "fixture-store-token-" + "T" * 200
BUCKET = "lorekeeper-000000000000-kb"
IDENTITY = f"profile 'lorekeeper' ({STORE_PROFILE_ENV})"
#: The result line as the real server prints it (one line, exit 0).
RESULT_LINE = json.dumps(
    {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "capabilities": {"experimental": {}, "tools": {"listChanged": False}},
            "instructions": "Lorekeeper exposes a code knowledge graph ...",
            "protocolVersion": "2024-11-05",
            "serverInfo": {"name": "lorekeeper", "version": "0"},
        },
    },
    separators=(",", ":"),
)
#: The tool names a current Lorekeeper advertises (`tools/list`, 11 tools) and the list of a
#: stale image (10: built from a checkout without `space_blast_radius`).
HOST_TOOLS: tuple[str, ...] = (
    "find_call_chain",
    "get_component",
    "get_document",
    "get_file_components",
    "get_space_overview",
    "list_repositories",
    "search_code",
    "search_docs",
    "search_spaces",
    "space_blast_radius",
    "trace_dependencies",
)
STALE_TOOLS: tuple[str, ...] = tuple(n for n in HOST_TOOLS if n != "space_blast_radius")


def _tools_line(names: Sequence[str]) -> str:
    """A `tools/list` result line as the server prints it: `result.tools[].name`."""
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "result": {
                "tools": [
                    {"name": n, "description": "…", "inputSchema": {"type": "object"}}
                    for n in names
                ]
            },
        },
        separators=(",", ":"),
    )


TOOLS_LINE = _tools_line(HOST_TOOLS)
STALE_TOOLS_LINE = _tools_line(STALE_TOOLS)
#: What a healthy probe prints on stdout: the initialize result, then the tools/list result.
ANSWERED = RESULT_LINE + "\n" + TOOLS_LINE + "\n"
SERVER_LOGS = (
    "INFO lorekeeper.storage.s3_storage: Found 52 spaces\n"
    "INFO lorekeeper.mcp_server.server: Serving MCP over stdio: 10 tools, 52 spaces queryable\n"
    "INFO lorekeeper.mcp_server.server: Transport closed, shutting down\n"
)
LAST_TRACEBACK_LINE = (
    "botocore.exceptions.ClientError: An error occurred (AccessDenied) when calling the "
    f"ListObjectsV2 operation: User: arn:aws:sts::000000000000:assumed-role/{STORE_KEY_ID} "
    f"is not authorized to perform: s3:ListBucket on resource: arn:aws:s3:::{BUCKET}"
)


def _grounded_env() -> dict[str, str]:
    """What `container_env` builds for a grounded trial: region, model id, the store keys and the
    store credentials - the environment the probe must carry exactly."""
    return container_env(
        credentials=None,
        region="eu-west-1",
        model_id="model-under-test",
        lorekeeper={
            "LOREKEEPER_S3_KB_BUCKET": BUCKET,
            "LOREKEEPER_AWS_REGION": "eu-west-1",
            "LOREKEEPER_AWS_ACCESS_KEY_ID": STORE_KEY_ID,
            "LOREKEEPER_AWS_SECRET_ACCESS_KEY": STORE_SECRET,
            "LOREKEEPER_AWS_SESSION_TOKEN": STORE_TOKEN,
        },
    )


def _traceback(*, filler_lines: int) -> str:
    """A server traceback longer than the tail, the secret in an early frame (cut away with the
    head) and the whole token in the last frames (inside the tail, so it must be redacted)."""
    lines = [
        "Traceback (most recent call last):",
        '  File "/usr/lib/python3.12/site-packages/lorekeeper/cli.py", line 12, in <module>',
        f"    serve(secret={STORE_SECRET!r})",
    ]
    lines += [
        f'  File "/usr/lib/python3.12/site-packages/lorekeeper/storage/s3_storage.py", line {i}'
        for i in range(filler_lines)
    ]
    lines += [
        f'  File "boto.py", line 1, in _send  # token={STORE_TOKEN}',
        LAST_TRACEBACK_LINE,
    ]
    return "\n".join(lines) + "\n"


def _completed(
    argv: Sequence[str], stdout: str, *, returncode: int = 0, stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return processes.completed(list(argv), returncode, stdout=stdout, stderr=stderr)


def _assert_no_secret(text: str) -> None:
    for secret in (STORE_SECRET, STORE_TOKEN):
        assert secret not in text, "a credential value reached a message"
        assert secret[:24] not in text and secret[-24:] not in text, "a credential fragment did"


# --- the argv -------------------------------------------------------------------------------------


def test_the_probe_argv_is_the_trials_hardening_with_no_host_mount_and_exactly_the_given_environment(
    tmp_path: Path,
) -> None:
    env = _grounded_env()
    argv = store_probe_argv(runtime="docker", image="aa-arm:test", env=env, run_id="smoke t/1")

    # The trial's own `docker run`: throwaway, read-only, unprivileged, the same tmpfs set.
    assert argv[:3] == ["docker", "run", "--rm"]
    # `-i`, right before the image: stdin stays open for the handshake.
    assert argv[argv.index("aa-arm:test") - 1] == "-i"
    for flag in ("--read-only", "--cap-drop", "--security-opt", "--pids-limit", "--user"):
        assert flag in argv, flag
    assert argv[argv.index("--cap-drop") + 1] == "ALL"
    assert argv[argv.index("--security-opt") + 1] == "no-new-privileges"
    assert argv[argv.index("--user") + 1] == "1000:1000"
    tmpfs = [argv[i + 1] for i, tok in enumerate(argv) if tok == "--tmpfs"]
    assert tmpfs == [f"{target}:{options}" for target, options in TMPFS_OPTIONS.items()]
    assert "--detach" not in argv, "a one-shot container, never kept alive"

    # No worktree, config, cache or MCP mount: no `-v` at all, and no host path anywhere.
    assert "-v" not in argv
    assert isinstance(PROBE_MOUNTS, ArmMounts), "the shape `container_run_argv` takes"
    assert PROBE_MOUNTS.pairs() == [] and PROBE_MOUNTS.bind_args() == []
    assert PROBE_MOUNTS.host_paths() == ()
    assert foreign_host_paths(argv, PROBE_MOUNTS) == []
    assert str(tmp_path) not in " ".join(argv), "nothing here spells a host directory"

    # Named and labelled for the run, sanitised as the canary sanitises.
    assert STORE_PROBE_NAME_PREFIX == "aa-store-probe-"
    assert argv[argv.index("--name") + 1] == f"{STORE_PROBE_NAME_PREFIX}smoke-t-1"
    assert argv[argv.index("--label") + 1] == "aa.run_id=smoke t/1"
    assert "aa-arm:test" in argv

    # `-e` names exactly the environment given - every key, no other - and no value: the values
    # travel beside the argv, verbatim, for the runtime's client.
    passed = [argv[i + 1].partition("=")[0] for i, tok in enumerate(argv) if tok == "-e"]
    assert sorted(passed) == sorted(env)
    assert len(passed) == len(env)
    assert launch_env_of(argv) == dict(env)
    assert launch_env_of(argv)["LOREKEEPER_AWS_SECRET_ACCESS_KEY"] == STORE_SECRET, "it rides"
    assert STORE_SECRET not in " ".join(argv), "and never in the argument vector"
    assert "AWS_ACCESS_KEY_ID" not in passed, "no Bedrock identity here"

    # The command: the server run under the document's own `AWS_*` expansions (`sh` and Claude
    # Code expand `${VAR:-default}` alike). Nothing is piped into it: the handshake writes the
    # requests to the container's stdin and reads each answer first.
    command = store_probe_command()
    assert argv[-3:] == ["sh", "-c", command]
    assert "printf" not in command and " | " not in command
    server = command
    assert server.endswith("exec " + shlex.join(LOREKEEPER_SERVER_COMMAND))
    for key, expansion in SERVER_CREDENTIAL_EXPANSIONS.items():
        assert f'{key}="{expansion}"' in server, key
    assert STORE_SECRET not in command, "the command names variables, never values"

    # The request is one JSON-RPC 2.0 `initialize` line naming the harness.
    assert "\n" not in INITIALIZE_REQUEST
    body = json.loads(INITIALIZE_REQUEST)
    assert body["jsonrpc"] == "2.0" and body["method"] == "initialize"
    assert body["id"] is not None
    assert body["params"]["protocolVersion"] == "2024-11-05"
    assert body["params"]["clientInfo"]["name"] and body["params"]["clientInfo"]["version"]
    assert "capabilities" in body["params"]

    # The expansions really expand: `sh` run on the host with the store variables set (and the
    # server replaced by `env`) shows the server's `AWS_*` as the container would.
    prefix = server[: -len("exec " + shlex.join(LOREKEEPER_SERVER_COMMAND))]
    shown = processes.run(
        ["sh", "-c", f"{prefix}env"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "LOREKEEPER_AWS_ACCESS_KEY_ID": "id-under-test",
            "LOREKEEPER_AWS_SECRET_ACCESS_KEY": "secret-under-test",
        },
    ).stdout.splitlines()
    assert "AWS_ACCESS_KEY_ID=id-under-test" in shown
    assert "AWS_SECRET_ACCESS_KEY=secret-under-test" in shown
    assert "AWS_SESSION_TOKEN=" in shown, "an absent token expands to empty, as the document says"
    assert "AWS_REGION=us-east-1" in shown, "the document's default region"

    # The same argv `container_run_argv` builds with the probe's mounts and the probe's command,
    # plus `-i` right before the image.
    plain = container_run_argv(
        runtime="docker",
        image="aa-arm:test",
        name=f"{STORE_PROBE_NAME_PREFIX}smoke-t-1",
        run_id="smoke t/1",
        mounts=PROBE_MOUNTS,
        env=env,
        command=["sh", "-c", command],
    )
    at = plain.index("aa-arm:test")
    assert argv == plain[:at] + ["-i"] + plain[at:]


# --- the verdict ----------------------------------------------------------------------------------


def test_a_json_rpc_result_line_is_ok() -> None:
    secrets = (STORE_SECRET, STORE_TOKEN)
    # The tools/list result must be there too - the tool-list tests below.
    verdict = parse_probe("WARNING: noise\n" + ANSWERED, SERVER_LOGS, 0, secrets)
    assert isinstance(verdict, StoreProbeVerdict)
    assert verdict == StoreProbeVerdict(
        ok=True, reason="", identity="", tools=tuple(sorted(HOST_TOOLS))
    )
    assert verdict.refusal() == ""
    assert verdict.line().startswith("store probe: ok")

    # `line()` and `refusal()` name the identity and the bucket when given.
    told = StoreProbeVerdict(ok=True, identity=IDENTITY, tools=verdict.tools)
    assert IDENTITY in told.line() and BUCKET not in told.line()
    assert IDENTITY in told.line(bucket=BUCKET) and BUCKET in told.line(bucket=BUCKET)
    assert told.refusal(bucket=BUCKET) == "", "nothing to refuse"

    # A result line with a non-zero exit is not ok: the server answered, then died.
    died = parse_probe(RESULT_LINE + "\n", "Transport closed\n", 1, secrets)
    assert died.ok is False and died.reason.startswith("exited 1")
    assert "without a JSON-RPC result" not in died.reason

    # Through `run_store_probe`: one container start, the probe's argv, the identity it was told.
    env = _grounded_env()
    seen: list[list[str]] = []

    def answering_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        seen.append(argv if isinstance(argv, list) else list(argv))
        return _completed(argv, ANSWERED, stderr=SERVER_LOGS)

    verdict = run_store_probe(
        answering_runner,
        runtime="docker",
        image="aa-arm:test",
        env=env,
        run_id="t",
        identity=IDENTITY,
    )
    assert verdict.ok is True and verdict.reason == "" and verdict.identity == IDENTITY
    assert len(seen) == 1, "one container start"
    assert seen[0] == store_probe_argv(runtime="docker", image="aa-arm:test", env=env, run_id="t")
    assert IDENTITY in verdict.line() and BUCKET in verdict.line(bucket=BUCKET)


def test_a_failed_server_is_refused_with_its_stderr_tail_redacted() -> None:
    secrets = (STORE_SECRET, STORE_TOKEN)
    stderr = _traceback(filler_lines=30)
    assert len(stderr) > STDERR_TAIL_CHARS, "the fixture exercises the tail"
    verdict = parse_probe("", stderr, 1, secrets)

    assert verdict.ok is False
    assert verdict.reason.startswith("exited 1")
    assert REDACTED == "[REDACTED]" and REDACTED in verdict.reason
    _assert_no_secret(verdict.reason)
    assert LAST_TRACEBACK_LINE in verdict.reason, "the traceback's last line is kept"
    assert "ListObjectsV2" in verdict.reason and "AccessDenied" in verdict.reason
    # Bounded: the tail, the words before it, and nothing more.
    assert len(verdict.reason) <= STDERR_TAIL_CHARS + 120
    assert STDERR_TAIL_CHARS == 600

    # `line()` and `refusal()` carry the redacted reason, the identity and the bucket - no value.
    told = StoreProbeVerdict(ok=False, reason=verdict.reason, identity=IDENTITY)
    line = told.line(bucket=BUCKET)
    refusal = told.refusal(bucket=BUCKET)
    assert line.startswith("store probe: REFUSED") and IDENTITY in line and BUCKET in line
    assert "exited 1" in line and "AccessDenied" in line
    assert IDENTITY in refusal and BUCKET in refusal and "AccessDenied" in refusal
    assert shlex.join(LOREKEEPER_SERVER_COMMAND) in refusal, "the refusal names the server"
    assert "no trial starts" in refusal
    for text in (line, refusal, told.line(), told.refusal()):
        _assert_no_secret(text)

    # `redact`: every secret, longest first, an empty secret ignored, the text otherwise intact.
    assert redact(f"a {STORE_SECRET} b {STORE_TOKEN} c", secrets) == f"a {REDACTED} b {REDACTED} c"
    assert redact("nothing here", secrets) == "nothing here"
    assert redact("keep", ("", "keep")) == REDACTED
    assert redact("x", ()) == "x"
    nested = redact(f"{STORE_SECRET}", (STORE_SECRET[:10], STORE_SECRET))
    assert nested == REDACTED, "the longer secret wins; no fragment of the shorter remains"

    # Redaction happens before the tail is cut: a secret straddling the cut leaves no fragment.
    straddle = "x" * 20 + STORE_TOKEN + "\n" + "y" * (STDERR_TAIL_CHARS - 100)
    cut = parse_probe("", straddle, 2, secrets)
    _assert_no_secret(cut.reason)
    assert REDACTED in cut.reason and cut.reason.startswith("exited 2")

    # Through `run_store_probe`: the secrets are the environment's credential values.
    env = _grounded_env()
    assert set(secret_values(env)) == {STORE_KEY_ID, STORE_SECRET, STORE_TOKEN}
    assert set(secret_values({})) == set()
    assert STORE_CREDENTIAL_KEYS <= set(_grounded_env()), "the fixture carries every store key"

    def dying_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return _completed(argv, "", returncode=1, stderr=_traceback(filler_lines=2))

    refused = run_store_probe(
        dying_runner, runtime="docker", image="i", env=env, run_id="t", identity=IDENTITY
    )
    assert refused.ok is False and refused.identity == IDENTITY
    assert refused.reason.startswith("exited 1") and "AccessDenied" in refused.reason
    _assert_no_secret(refused.reason)
    assert STORE_KEY_ID not in refused.reason, "the key id is a credential value too"
    _assert_no_secret(refused.refusal(bucket=BUCKET))


def test_no_result_and_a_timeout_are_refused_with_their_own_reasons() -> None:
    secrets = (STORE_SECRET, STORE_TOKEN)

    # Exit 0 and no result line: refused, the stdout that was printed named (redacted).
    error_line = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "error": {"code": -32603, "message": f"bad {STORE_SECRET}"}}
    )
    no_result = parse_probe("hello\n" + error_line + "\n", "", 0, secrets)
    assert no_result.ok is False
    assert no_result.reason.startswith("no JSON-RPC result")
    assert "-32603" in no_result.reason, "what stdout held is named"
    _assert_no_secret(no_result.reason)
    # A `result` key inside a non-object or a non-JSON line is not a result.
    assert parse_probe('"result"\n[1, 2]\nresult: yes\n', "", 0, secrets).ok is False
    # A bare result object is a result (the reason moves on to the tools), not "no result".
    bare = parse_probe('{"jsonrpc": "2.0", "id": 1, "result": {}}\n', "", 0, secrets)
    assert bare.ok is False and bare.reason.startswith("the server advertises 0 tools")
    # Nothing at all: refused, and the reason says so rather than trailing off.
    silent = parse_probe("", "", 0, secrets)
    assert silent.ok is False and silent.reason.startswith("no JSON-RPC result")
    assert silent.reason.strip().endswith(")") and "nothing" in silent.reason
    # Non-zero exit and no result: the exit is the fact, the missing result rides beside it.
    both = parse_probe("", "boom\n", 3, secrets)
    assert both.reason.startswith("exited 3 without a JSON-RPC result") and "boom" in both.reason

    # A timeout raised by the runner is the timeout verdict, its stderr tail redacted.
    env = _grounded_env()

    def hanging_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        raise processes.timed_out(
            list(argv),
            STORE_PROBE_TIMEOUT_S,
            output=b"",
            stderr=f"INFO connecting as {STORE_SECRET}\n".encode(),
        )

    timed_out = run_store_probe(
        hanging_runner, runtime="docker", image="i", env=env, run_id="t", identity=IDENTITY
    )
    assert STORE_PROBE_TIMEOUT_S == 90
    assert timed_out.ok is False and timed_out.identity == IDENTITY
    assert timed_out.reason.startswith(f"timed out after {STORE_PROBE_TIMEOUT_S} s")
    assert "connecting as" in timed_out.reason and REDACTED in timed_out.reason
    _assert_no_secret(timed_out.reason)
    assert "timed out" in timed_out.line() and "timed out" in timed_out.refusal(bucket=BUCKET)

    # The bound stated is the one the caller gave; a runner that raises without stderr still refuses.
    def bare_timeout(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        raise processes.timed_out(list(argv), 5)

    brief = run_store_probe(
        bare_timeout, runtime="docker", image="i", env=env, run_id="t", timeout_s=5
    )
    assert brief.ok is False and brief.reason == "timed out after 5 s"
    assert brief.identity == "", "no identity was told, none is claimed"

    # The real runner is a `Runner` (argv alone) whose default bound is the module's constant and
    # which lets the timeout propagate - `run_store_probe` is where it becomes a verdict.
    runner: Runner = run_process
    assert callable(runner)
    parameters = inspect.signature(run_process).parameters
    assert parameters["timeout_s"].default == STORE_PROBE_TIMEOUT_S

    # The identity source the benchmark names: the profile, or the harness session.
    assert identity_source({STORE_PROFILE_ENV: "lorekeeper"}) == IDENTITY
    assert identity_source({STORE_PROFILE_ENV: ""}) == "the harness session"
    assert identity_source({}) == "the harness session"


# --- live -----------------------------------------------------------------------------------------


@pytest.mark.live
def test_live_store_probe_reaches_the_store() -> None:
    """The real probe against `arm_image(os.environ)` with the real store keys and the store
    session's frozen credentials: the in-image server answers `initialize`. Skipped without a
    runtime, the image, a configured store or store credentials; a refusal fails with the redacted
    reason and never a value."""
    from autonomous_agent.harness.abx_harness import (
        ARM_PROVIDER_ENV,
        DEFAULT_MODEL_ID,
        lorekeeper_store_env,
    )
    from autonomous_agent.harness.arm_credentials import CredentialsUnavailable, store_credentials
    from autonomous_agent.harness.maven import find_container_runtime

    runtime = find_container_runtime()
    if not runtime:
        pytest.skip("no container runtime answers `images` on this box")
    image = arm_image(os.environ)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/:@-]*", image):
        pytest.fail(f"{image!r} is not an image reference")
    inspect_run = processes.run(
        [runtime, "image", "inspect", image],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if inspect_run.returncode != 0:
        pytest.skip(
            f"{image} is not built on this box (autonomous_agent/harness/arm_image/build.sh)"
        )
    store = lorekeeper_store_env(os.environ)
    bucket = store.get("LOREKEEPER_S3_KB_BUCKET", "")
    if not bucket:
        pytest.skip("LOREKEEPER_S3_KB_BUCKET is not exported (source .env)")
    try:
        credentials = store_credentials(os.environ)
    except CredentialsUnavailable as exc:
        pytest.skip(f"no store credentials: {exc}")

    env = container_env(
        credentials=None,
        region=os.environ.get("AWS_REGION") or ARM_PROVIDER_ENV["AWS_REGION"],
        model_id=DEFAULT_MODEL_ID,
        lorekeeper={**store, **credentials},
    )
    identity = identity_source(os.environ)
    verdict = run_store_probe(
        run_process,
        runtime=runtime,
        image=image,
        env=env,
        run_id=f"test-live-{_secrets.token_hex(4)}",
        identity=identity,
    )
    for value in secret_values(env):
        assert value not in verdict.reason and value not in verdict.refusal(bucket=bucket)
    print(f"note: {verdict.line(bucket=bucket)}")
    assert verdict.ok, verdict.refusal(bucket=bucket)
    assert verdict.identity == identity


# --- the tool list --------------------------------------------------------------------------------


def test_the_probe_sends_three_messages_and_parses_the_tool_names() -> None:
    """The probe asks the in-image server what it serves, not only whether it starts: initialize,
    the `initialized` notification, `tools/list` - three lines on stdin, in that order - and the
    verdict carries the advertised names. The server answers both requests with one result line
    each and exits 0 at EOF, store or no store."""
    assert PROBE_REQUESTS[0] == INITIALIZE_REQUEST
    assert len(PROBE_REQUESTS) == 3
    bodies = [json.loads(r) for r in PROBE_REQUESTS]
    assert all("\n" not in r for r in PROBE_REQUESTS), "one line each"
    assert bodies[1]["method"] == "notifications/initialized" and "id" not in bodies[1]
    assert bodies[2]["method"] == "tools/list" and bodies[2]["id"] not in (None, bodies[0]["id"])
    # The three lines are written by the handshake, one at a time, each after the previous
    # answer; the command carries the server alone.
    assert "printf" not in store_probe_command()
    assert store_probe_command().endswith("exec " + shlex.join(LOREKEEPER_SERVER_COMMAND))

    # The names, sorted, from the `tools/list` result - other lines and shapes ignored.
    assert advertised_tools(ANSWERED) == tuple(sorted(HOST_TOOLS))
    assert advertised_tools(RESULT_LINE + "\n") == ()
    assert advertised_tools('{"result": {"tools": "nope"}}\n[1]\nplain\n') == ()

    # A healthy probe: ok, the tools on the verdict, the count on the line.
    secrets = (STORE_SECRET, STORE_TOKEN)
    verdict = parse_probe(ANSWERED, SERVER_LOGS, 0, secrets)
    assert verdict.ok is True and verdict.reason == ""
    assert verdict.tools == tuple(sorted(HOST_TOOLS)) and missing_tools(verdict) == []
    assert verdict.line().startswith("store probe: ok")
    assert "answered initialize; 11 tools" in verdict.line()
    assert verdict.refusal() == ""

    env = _grounded_env()

    def answering_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return _completed(argv, ANSWERED, stderr=SERVER_LOGS)

    told = run_store_probe(
        answering_runner, runtime="docker", image="i", env=env, run_id="t", identity=IDENTITY
    )
    assert told.ok is True and told.tools == verdict.tools and told.identity == IDENTITY
    assert "11 tools" in told.line(bucket=BUCKET) and BUCKET in told.line(bucket=BUCKET)


def test_a_missing_read_tool_is_a_refusal_naming_build_sh() -> None:
    """The required names are the product's read scope, so an image whose Lorekeeper lacks
    `space_blast_radius` is refused before any trial is paid for - the missing names, the count
    it did advertise and the remedy (`build.sh`, the toml-derived source) in the reason."""
    assert REQUIRED_TOOLS == LOREKEEPER_READ_TOOLS and "space_blast_radius" in REQUIRED_TOOLS
    secrets = (STORE_SECRET, STORE_TOKEN)
    stale = parse_probe(RESULT_LINE + "\n" + STALE_TOOLS_LINE + "\n", SERVER_LOGS, 0, secrets)
    assert stale.ok is False
    assert stale.tools == tuple(sorted(STALE_TOOLS)) and len(stale.tools) == 10
    assert missing_tools(stale) == ["space_blast_radius"]
    assert stale.reason.startswith("the server advertises 10 tools")
    assert "space_blast_radius" in stale.reason
    assert "autonomous_agent/images/build.sh" in stale.reason
    line = stale.line(bucket=BUCKET)
    assert (
        line.startswith("store probe: REFUSED") and "space_blast_radius" in line and BUCKET in line
    )
    refusal = stale.refusal(bucket=BUCKET)
    assert "space_blast_radius" in refusal and "autonomous_agent/images/build.sh" in refusal
    assert "autonomous_agent.toml" in refusal and "AA_LOREKEEPER_SRC" in refusal
    assert "no trial starts" in refusal and shlex.join(LOREKEEPER_SERVER_COMMAND) in refusal
    assert "did not answer initialize" not in refusal, "it answered; the tools are what is missing"
    for text in (line, refusal, stale.line(), stale.refusal()):
        _assert_no_secret(text)

    # Initialize answered, `tools/list` not: every required tool is missing and the reason says why.
    only_init = parse_probe(RESULT_LINE + "\n", SERVER_LOGS, 0, secrets)
    assert only_init.ok is False and only_init.tools == ()
    assert only_init.reason.startswith("the server advertises 0 tools")
    assert "no tools/list result" in only_init.reason
    assert missing_tools(only_init) == sorted(LOREKEEPER_READ_TOOLS)

    # A dying server is still the exit verdict, whatever it advertised first.
    died = parse_probe(ANSWERED, "Transport closed\n", 1, secrets)
    assert died.ok is False and died.reason.startswith("exited 1")
    assert died.tools == tuple(sorted(HOST_TOOLS)), "what it said before dying is kept"

    # Through the runner seam the refusal is the same verdict, the identity told.
    env = _grounded_env()

    def stale_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return _completed(argv, RESULT_LINE + "\n" + STALE_TOOLS_LINE + "\n", stderr=SERVER_LOGS)

    refused = run_store_probe(
        stale_runner, runtime="docker", image="i", env=env, run_id="t", identity=IDENTITY
    )
    assert refused.ok is False and refused.identity == IDENTITY
    assert missing_tools(refused) == ["space_blast_radius"] and IDENTITY in refused.line()
