"""Checks the IMDS preflight end to end.

One function, seven numbered groups. The detail lives in `test_abx_benchmark.py` (the drivers,
the verdict table, the parser) and `test_arm_container.py` (the probe argv); this pins that the whole
behaviour holds at once: an open instance refuses before the store probe and before run-meta, a
closed one proceeds and is recorded, an unknown one is decided by the container probe alone, the
override is recorded as a deviation, the probe requests no token, the pre-spend order is pinned, and
the documents say so.

What the preflight guards: a container with no credentials in its environment can obtain the
instance role through the instance metadata service - a third, administrative identity beside the
two frozen ones the harness hands a trial, invisible to `arm_isolation.py`, which audits paths and
not network. The instance's metadata options close it (IMDSv2 required, hop limit 1); the preflight
proves on every launch that they hold.

Hermetic: the EC2 client and the container runner are the fakes `test_abx_benchmark.py` defines, the
instance id and region are read from files under `tmp_path`, the run tree is under `tmp_path`, and
the documents are read from this checkout. Nothing here reaches AWS, a daemon or the box's own
metadata files. **No test here requests a token, and group 5 pins that the probe command never will.**
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.arm_run import RUN_META_NAME
from tests.harness.launch_support import register_sample_task
from tests.harness.test_abx_benchmark import (
    _HTTP_200,
    _HTTP_401,
    _IMDS_INSTANCE,
    _IMDS_PROFILE,
    _IMDS_REGION,
    _TIMEOUT,
    _FakeClientError,
    _FakeEc2,
    _imds_drive,
    _metadata_options,
    _probe_runner,
    _Spent,
)

PROJECT = Path(__file__).resolve().parents[2]
#: The product's documents the feature touches.
DOCUMENTS = ("docs/gotchas.md", "docs/operator-guide.md")
INSTANCE_ROLE = "Lorekeeper-EC2-Admin"
#: The sentence every document carries, in one of its two spellings.
NO_TOKEN = re.compile(r"never a token request|no token request anywhere")
#: What a real long-lived or session key id looks like; a document must hold none.
KEY_SHAPED = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")
#: The nine keys `ImdsVerdict.record` writes into `run-meta.json`.
RECORD_KEYS = {
    "options",
    "http_tokens",
    "hop_limit",
    "profile",
    "probe",
    "probe_status",
    "ok",
    "allowed",
    "detail",
}


def _meta(root: Path) -> dict[str, object]:
    return json.loads((root / "runs" / "t" / RUN_META_NAME).read_text(encoding="utf-8"))


def test_exit_criteria_imds_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    register_sample_task(monkeypatch)

    # (1) Options `open` refuse with EXIT_PREFLIGHT before the store probe and before run-meta; the
    # refusal names the remedy, the instance id and the profile. Arms a+b with the store keys set, so
    # the store probe *would* run next - and must not.
    def store_ran(*args: object, **kwargs: object) -> None:
        raise AssertionError("the store probe ran after an IMDS refusal")

    monkeypatch.setattr(abx_benchmark, "store_preflight", store_ran)
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", "lorekeeper-000000000000-kb")
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")
    open_client = _FakeEc2(_metadata_options("optional", 2))
    code = _imds_drive(
        tmp_path / "open",
        monkeypatch,
        arms="a+b",
        client=open_client,
        runner=_probe_runner(_HTTP_401),
    )
    assert code == abx_benchmark.EXIT_PREFLIGHT, "criterion 1: an open instance refuses"
    err = capsys.readouterr().err
    assert "imds: REFUSED before any container was paid for" in err
    assert abx_benchmark.IMDS_REMEDY.format(instance_id=_IMDS_INSTANCE) in err, "criterion 1"
    assert f"--profile {_IMDS_PROFILE}" in err and f"--region {_IMDS_REGION}" in err
    assert not (tmp_path / "open" / "runs" / "t" / RUN_META_NAME).exists(), "before run-meta"
    assert open_client.calls == [{"InstanceIds": [_IMDS_INSTANCE]}], "one read-only describe"
    monkeypatch.delenv("LOREKEEPER_S3_KB_BUCKET", raising=False)

    # (2) Options `closed` proceed and run-meta `imds` carries the nine keys.
    with pytest.raises(_Spent):
        _imds_drive(tmp_path / "closed", monkeypatch, runner=_probe_runner(_HTTP_401))
    err = capsys.readouterr().err
    assert "imds: closed at the instance (IMDSv2 required, hop limit 1)" in err, "criterion 2"
    imds = _meta(tmp_path / "closed")["imds"]
    assert isinstance(imds, dict) and set(imds) == RECORD_KEYS, "criterion 2: nine keys"
    assert imds["ok"] is True and imds["allowed"] is False and imds["options"] == "closed"

    # (3) Options `unknown`: a probe that answers refuses; a silent probe proceeds.
    unknown = _FakeEc2(error=_FakeClientError("InvalidInstanceID.NotFound"))
    code = _imds_drive(
        tmp_path / "unknown-answers", monkeypatch, client=unknown, runner=_probe_runner(_HTTP_200)
    )
    assert code == abx_benchmark.EXIT_PREFLIGHT, "criterion 3: unknown + answers refuses"
    assert "the hop limit cannot be confirmed from here" in capsys.readouterr().err
    with pytest.raises(_Spent):
        _imds_drive(
            tmp_path / "unknown-silent", monkeypatch, client=unknown, runner=_probe_runner(_TIMEOUT)
        )
    silent = _meta(tmp_path / "unknown-silent")["imds"]
    assert isinstance(silent, dict)
    assert silent["options"] == "unknown" and silent["probe"] == "silent" and silent["ok"] is True

    # (4) The override proceeds with `allowed` true and the deviation on the run.
    with pytest.raises(_Spent):
        _imds_drive(tmp_path / "allow", monkeypatch, client=open_client, allow="allow")
    meta = _meta(tmp_path / "allow")
    allowed = meta["imds"]
    assert isinstance(allowed, dict) and allowed["ok"] is False and allowed["allowed"] is True
    deviations = meta["deviations"]
    assert isinstance(deviations, list) and abx_benchmark.IMDS_ALLOWED_DEVIATION in deviations
    assert f"allowed by {abx_benchmark.IMDS_REACHABLE_ENV}=allow" in capsys.readouterr().err

    # (5) The probe command holds no PUT, no token path, no token header; the argv carries the
    # hardening, no `-v` and no credential variable.
    command = abx_benchmark.imds_probe_command()
    for forbidden in ("PUT", "api/token", "X-aws-ec2-metadata-token"):
        assert forbidden not in command, f"criterion 5: {forbidden!r} in the probe command"
    assert command.count("GET /latest/meta-data/ HTTP/1.0") == 1
    argv = abx_benchmark.imds_probe_argv(runtime="docker", image="aa-arm:test", run_id="t")
    assert "-v" not in argv and "--read-only" in argv and "--cap-drop" in argv
    assert argv[argv.index("--security-opt") + 1] == "no-new-privileges"
    assert argv[argv.index("--user") + 1] == "1000:1000"
    passed = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-e"]
    assert not any(
        p.startswith(("AWS_ACCESS_KEY_ID=", "AWS_SECRET_ACCESS_KEY=", "AWS_SESSION_TOKEN="))
        for p in passed
    ), "criterion 5: no credential variable"

    # (6) The pre-spend order: canary < imds < store < credential horizon < Gate < run-meta.
    tree = ast.parse(Path(str(abx_benchmark.__file__)).read_text(encoding="utf-8"))
    run_task = next(
        fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name == "_run_task"
    )
    names = (
        "canary_preflight",
        "imds_preflight",
        "store_preflight",
        "credential_preflight",
        "Gate",
        "_write_run_meta",
    )
    calls = {
        node.func.id: node.lineno
        for node in ast.walk(run_task)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names
    }
    assert [calls[n] for n in names] == sorted(calls[n] for n in names), "criterion 6: the order"

    # (7) The documents hold no key-shaped value; `docs/gotchas.md` says that no token is requested
    # and names the instance role.
    for name in DOCUMENTS:
        text = (PROJECT / name).read_text(encoding="utf-8")
        assert not KEY_SHAPED.search(text), f"criterion 7: a key-shaped value in {name}"
        if name == "docs/operator-guide.md":
            continue  # the guide does not describe the preflight
        assert NO_TOKEN.search(text), f"criterion 7: {name} does not say no token is asked"
    assert INSTANCE_ROLE in (PROJECT / "docs/gotchas.md").read_text(encoding="utf-8")
