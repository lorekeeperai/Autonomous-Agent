"""The arm launcher:
how arms A and B run under the `agentcore` backend - one session of the `arm` runtime per trial
in place of `run_agent_arm`'s per-trial `docker run`.

`ArmLauncher.launch` writes the launch file the arm server reads (`arm_server.ArmLaunch`: the exact
`claude` argv `abx_harness.agent_arm_argv` built, the worktree as cwd, the allow-listed environment
without the three static credential keys - the session's execution role is the arm's Bedrock
identity - the stream path, the cap, the invocation id, the arm and the trial), invokes the arm
runtime with `{"action": "run", "launch_file": …}`, and waits on EFS: the server's `arm-exit.json`
beside the launch file, a `status` probe on the session every `status_probe_s` (`none` twice = a
fresh microVM answered for a dead one - the dispatcher's rule), `stop` at the cap plus a grace. Every
trial gets its own `launch-<arm>-<trial>/` directory beside the worktree because the exit file's name
is fixed, and two arms of one run must not share it.

Once the probe has said `finished` the exit file is given `SETTLE_S` to become visible (the
orchestrator's NFS view of the directory can hold a cached negative lookup for tens of seconds
after the server wrote the file);
every poll inside the window lists the directory first, and the lag between
`finished` and the read is recorded on `ArmResult.exit_lag_s` and the `session.<arm>` end mark.

`observer(arm, step, phase, data)` is how the benchmark writes its `launch.<arm>` mark and the
`session.<arm>` span into the activity log; `None` writes nothing.

With `origin` (`local_tree.
TreeOrigin`'s JSON - the corpus root, the pin, the origin patches) the document also carries `tree`
(`wt-<arm>-<trial>`), `tree_placeholder` (the EFS path string the harness built argv, env and the
settings document against) and `diff_path` (where the server publishes `tree_patch(tree, base)`);
the server materialises the tree on its local disk, substitutes the placeholder and publishes the
diff at `diff_path`. `cwd` is always written - the placeholder - so a
server that knows no `origin` still reads the document. Without `origin` none of these keys is written.

With `origin` and
`cache` the document also carries `cache` (`{placeholder, snapshot}`: the EFS `cache-<arm>-<trial>`
path string the harness built `MAVEN_ARGS` / `NPM_CONFIG_CACHE` / `GOMODCACHE` against, and the Maven
snapshot to chain as `-Dmaven.repo.local.tail`, or `None`); the server seeds the cache on its local
disk and substitutes the placeholder as it does `tree_placeholder`. Without `cache` no key is written.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent.config import DEFAULT_OBSERVABILITY_DETAIL, parse_observability_detail
from autonomous_agent.containers import CREDENTIAL_KEYS
from extensions.agentcore.constants import (
    ARM_EXIT_FILE,
    ARM_LAUNCH_FILE,
    STATUS_PROBE_S,
    tunable,
)
from extensions.agentcore.dispatcher import SessionClient, session_id_for

#: The kind the arm sessions are numbered under (`session_id_for`).
ARM_KIND = "arm"
#: The per-trial directory the launch and exit files live in, beside the worktree.
LAUNCH_DIR_TEMPLATE = "launch-{arm}-{trial}"
#: How long past the cap the launcher waits for the server's own kill before stopping the session.
DEFAULT_GRACE_S: float = tunable("arm_grace_s")
#: How often the launcher looks at the exit file and the clock.
DEFAULT_POLL_S: float = tunable("arm_poll_s")
#: How long after a `finished` status the exit file is waited for before the launch is called dead.
#: The orchestrator's NFS directory cache (`acdirmax` 60 s) can hold the negative lookup of
#: `arm-exit.json` that long after the server wrote it; the window sits above that ceiling.
SETTLE_S: float = tunable("arm_exit_settle_s")
#: The statuses `arm-exit.json` carries (`arm_server.STATUS_*`) and the two the launcher adds.
STATUS_EXITED = "exited"
STATUS_TIMEOUT = "timeout"
STATUS_KILLED = "killed"
DEAD_TAIL = "the arm session died without writing arm-exit.json"
#: What a launch the harness stopped (`should_stop`) says.
STOPPED_TAIL = "the harness stopped the arm session"
#: The identifier of the preflight session (`session_id_for`) and its payload.
PREFLIGHT_IDENT = "preflight"
PREFLIGHT_PAYLOAD: Mapping[str, str] = {"action": "preflight"}

Observer = Callable[[str, str, str, Mapping[str, str]], None]


@dataclass(frozen=True)
class ArmResult:
    """What one launch came back with: the exit's shape, where the stream is, which session ran it."""

    returncode: int
    stdout_path: Path
    status: str
    stderr_tail: str
    session_id: str
    launch_file: Path
    exit: dict[str, Any] = field(default_factory=dict)
    #: Seconds between the probe's `finished` and the read of the exit file;
    #: `0.0` when the file came before any `finished`, `None` when no exit record was read at all
    #: (dead, timeout, refused). Last and defaulted, so a constructor call may omit it.
    exit_lag_s: float | None = None


def launch_dir_for(run_dir: Path, arm: str, trial: int | str) -> Path:
    return Path(run_dir) / LAUNCH_DIR_TEMPLATE.format(arm=arm, trial=trial)


def arm_environment(env: Mapping[str, str]) -> dict[str, str]:
    """`env` without the static credential keys: the execution role is the arm's identity, and the
    arm server drops them again on its side."""
    return {k: str(v) for k, v in env.items() if k not in CREDENTIAL_KEYS}


class ArmLauncher:
    """See the module docstring. Constructing one touches nothing."""

    def __init__(
        self,
        client: SessionClient,
        runtime_arn: str,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], object] = time.sleep,
        poll_s: float = DEFAULT_POLL_S,
        status_probe_s: float = STATUS_PROBE_S,
        grace_s: float = DEFAULT_GRACE_S,
        observer: Observer | None = None,
        observability_detail: str = DEFAULT_OBSERVABILITY_DETAIL,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self._client = client
        # Asked on every poll of a running launch; true stops the session and
        # ends the launch `killed`. `None` never stops.
        self._should_stop = should_stop
        self.runtime_arn = runtime_arn
        # The run's detail word, written into every launch document so the arm runtime
        # emits at the level the harness runs at; a word outside the three is refused here, before any
        # session is started.
        self.observability_detail = (
            parse_observability_detail(observability_detail, "ArmLauncher observability_detail")
            or DEFAULT_OBSERVABILITY_DETAIL
        )
        self._clock = clock
        self._sleep = sleep
        self.poll_s = poll_s
        self.status_probe_s = status_probe_s
        self.grace_s = grace_s
        self._observer = observer

    def _mark(self, arm: str, step: str, phase: str, **data: str) -> None:
        if self._observer is not None:
            # A record must never cost the trial.
            with contextlib.suppress(Exception):
                self._observer(arm, step, phase, data)

    def launch(
        self,
        *,
        run_dir: Path,
        arm: str,
        trial: int | str,
        argv: Sequence[str],
        cwd: Path,
        env: Mapping[str, str],
        stream_path: Path,
        timeout_s: float,
        invocation_id: str,
        origin: Mapping[str, Any] | None = None,
        tree_placeholder: str | None = None,
        diff_path: Path | None = None,
        cache: Mapping[str, Any] | None = None,
    ) -> ArmResult:
        launch_dir = launch_dir_for(run_dir, arm, trial)
        launch_dir.mkdir(parents=True, exist_ok=True)
        launch_file = launch_dir / ARM_LAUNCH_FILE
        exit_file = launch_dir / ARM_EXIT_FILE
        if exit_file.exists():
            exit_file.unlink()
        Path(stream_path).parent.mkdir(parents=True, exist_ok=True)
        document: dict[str, Any] = {
            "argv": [str(a) for a in argv],
            "cwd": str(cwd),
            "env": arm_environment(env),
            "stream_path": str(stream_path),
            "timeout_s": timeout_s,
            "invocation_id": invocation_id,
            "arm": arm,
            "trial": trial,
            "observability_detail": self.observability_detail,
        }
        if origin is not None:
            # The four local-first keys, only when the harness hands an origin.
            document["origin"] = dict(origin)
            document["tree"] = f"wt-{arm}-{trial}"
            document["tree_placeholder"] = str(tree_placeholder if tree_placeholder else cwd)
            document["diff_path"] = str(diff_path) if diff_path is not None else None
            if cache is not None:
                # The cache placeholder and the snapshot to chain, local-first only.
                snapshot = cache.get("snapshot")
                document["cache"] = {
                    "placeholder": str(cache.get("placeholder") or ""),
                    "snapshot": str(snapshot) if snapshot else None,
                }
                overrides = cache.get("m2_overrides")
                if overrides:
                    # The multirepo Maven overrides, only when non-empty.
                    document["cache"]["m2_overrides"] = {
                        str(rel): str(text) for rel, text in overrides.items()
                    }
        launch_file.write_text(json.dumps(document, indent=2), encoding="utf-8")
        session_id = session_id_for(Path(run_dir).name, ARM_KIND, f"{arm}-{trial}", 1)
        self._mark(arm, "launch", "mark", session_id=session_id, runtime_arn=self.runtime_arn)
        answer = self._client.invoke(
            self.runtime_arn,
            session_id,
            {
                "action": "run",
                "launch_file": str(launch_file),
                "launch_id": f"arm-{arm}-{trial}",
                "invocation_id": invocation_id,
            },
        )
        if not (isinstance(answer, Mapping) and answer.get("accepted")):
            tail = (
                f"the arm runtime refused the launch: {json.dumps(dict(answer), default=str)[:400]}"
            )
            self._mark(arm, "session", "end", session_id=session_id, status="refused")
            return ArmResult(-1, Path(stream_path), "error", tail, session_id, launch_file)
        self._mark(arm, "session", "start", session_id=session_id)
        started = self._clock()
        deadline = started + float(timeout_s) + self.grace_s
        last_probe = started
        misses = 0
        finished_at: float | None = None
        exit_lag_s: float | None = None
        status, returncode, tail, record = STATUS_EXITED, -1, "", {}
        while True:
            if finished_at is not None:
                # The server has written the file by now; a listing drops the directory
                # cache's negative lookup of it, which a bare read would keep hitting.
                _refresh_directory(launch_dir)
            exit_record = _read_exit(exit_file)
            if exit_record is not None:
                record = exit_record
                # The observed lag, from `finished` to this read; 0.0 if the file came
                # first.
                exit_lag_s = (
                    round(self._clock() - finished_at, 1) if finished_at is not None else 0.0
                )
                status = str(record.get("status") or STATUS_EXITED)
                returncode = (
                    int(record.get("returncode", -1) or 0) if status == STATUS_EXITED else -1
                )
                if status != STATUS_EXITED and "returncode" in record:
                    returncode = int(record.get("returncode") or -1)
                tail = str(record.get("stderr_tail") or "")
                break
            now = self._clock()
            if finished_at is not None and now - finished_at >= SETTLE_S:
                tail = DEAD_TAIL
                break
            if now >= deadline:
                self._stop(session_id)
                status, tail = STATUS_TIMEOUT, f"the arm session outlived its cap of {timeout_s} s"
                break
            if self._should_stop is not None and finished_at is None and self._should_stop():
                self._stop(session_id)
                status, tail = STATUS_KILLED, STOPPED_TAIL
                break
            if now - last_probe >= self.status_probe_s:
                last_probe = now
                state = self._probe(session_id)
                if state == "none":
                    misses += 1
                    if misses >= 2:
                        self._stop(session_id)
                        tail = DEAD_TAIL
                        break
                elif state == "finished":
                    finished_at = finished_at or now
                    misses = 0
                else:
                    misses = 0
            self._sleep(self.poll_s)
        end = {"session_id": session_id, "status": status, "returncode": str(returncode)}
        if exit_lag_s is not None:
            # Only a measured lag is a datum; a dead or timed-out session read nothing.
            end["exit_lag_s"] = str(exit_lag_s)
        self._mark(arm, "session", "end", **end)
        return ArmResult(
            returncode, Path(stream_path), status, tail, session_id, launch_file, record, exit_lag_s
        )

    def cli_version(self, run_id: str) -> str:
        """The arm runtime's `claude --version` line, asked of one throwaway session that is stopped
        afterwards - no launch, no model call. `""` when the runtime does not
        answer the action or the call fails; never raises."""
        session_id = session_id_for(run_id, ARM_KIND, PREFLIGHT_IDENT, 1)
        try:
            answer = self._client.invoke(self.runtime_arn, session_id, dict(PREFLIGHT_PAYLOAD))
        except Exception:  # noqa: BLE001 - a probe that failed measured nothing
            answer = {}
        finally:
            self._stop(session_id)
        version = answer.get("cli_version") if isinstance(answer, Mapping) else None
        return version.strip() if isinstance(version, str) else ""

    def cli_flags(self, run_id: str, flags: Sequence[str]) -> tuple[str, ...] | None:
        """Those of `flags` the arm runtime's `claude --help` names, asked of one throwaway session that
        is stopped afterwards - no launch, no model call. `None` when the runtime
        does not answer for flags (it has no such action, or a help it could not read) or the
        call fails; never raises."""
        session_id = session_id_for(run_id, ARM_KIND, PREFLIGHT_IDENT, 1)
        try:
            answer = self._client.invoke(
                self.runtime_arn, session_id, {**PREFLIGHT_PAYLOAD, "flags": list(flags)}
            )
        except Exception:  # noqa: BLE001 - a probe that failed measured nothing
            answer = {}
        finally:
            self._stop(session_id)
        known = answer.get("cli_flags") if isinstance(answer, Mapping) else None
        if not isinstance(known, list):
            return None
        return tuple(flag for flag in flags if flag in known)

    def _probe(self, session_id: str) -> str | None:
        try:
            answer = self._client.invoke(self.runtime_arn, session_id, {"action": "status"})
        except Exception:  # noqa: BLE001 - a throttled probe is not a dead session
            return None
        return str(answer.get("state")) if isinstance(answer, Mapping) else None

    def _stop(self, session_id: str) -> None:
        # Best effort: the record says what happened either way.
        with contextlib.suppress(Exception):
            self._client.stop(self.runtime_arn, session_id)


def _refresh_directory(path: Path) -> None:
    """List `path` and drop the result: on NFS a `readdir` refreshes the
    client's cached view of the directory, so a negative lookup of `arm-exit.json` cached before the
    server wrote it does not outlive the listing. A failure here is the next read's to report."""
    with contextlib.suppress(OSError):
        os.listdir(path)


def _read_exit(exit_file: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(exit_file.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    return data if isinstance(data, dict) else None
