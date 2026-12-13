"""The preflight isolation canary: one throwaway start of the arm image, with
arm A's mount shape plus a host marker file, probing from inside whether the host is reachable.

**Why a canary and not trust.** The container is the
enforcement - the harness checkout, the runs root, the operator's `~/.claude` and `~/.m2` are not
mounted and therefore do not exist inside - but "not mounted" is a property of an argv this
repository builds, and a daemon, a bind option or another mount kind could change what that argv
means. So before the first trial is paid for, the harness starts the image exactly as a trial would
(`container_run_argv`, the same hardening, the same four mount kinds with empty sources) and asks
the container itself: `cat`/`ls` each of five host paths and print `READABLE <p>` or `UNREADABLE <p>`.
The five are the harness checkout root, the runs root, `~/.claude`, `~/.m2`, and a marker file the
harness writes with random content beside the run directory - a path that is certainly a readable
host file at the moment of the probe, so an `UNREADABLE` for it is a measurement and not a vacuity.

**The verdict.** `ok` iff every probe printed `UNREADABLE` and every probe printed *something*
(empty output is not ok: nothing measured is nothing known). `readable` names what the container
could reach - the smoke test refuses with `EXIT_PREFLIGHT` and prints them - and `missing` names a
probe that printed no line. One informational field rides beside `ok` and never decides it:
`bwrap`, whether bubblewrap can start inside the hardened container
(`bwrap --ro-bind / / --dev /dev --proc /proc true`). Claude Code's own sandbox needs it, and
the host's answer is measured here, not assumed.

**Runner seam.** `run_canary(runner, ...)` runs whatever `runner(argv)` returns, so every test but
the one marked `live` drives it without a daemon; `run_process` is the real one. Nothing here
reads `os.environ`: the image, the runtime and the probe roots are parameters.
"""

from __future__ import annotations

import os
import re
import secrets
import shlex
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from autonomous_agent import processes
from autonomous_agent.harness import harness_config
from autonomous_agent.harness.arm_cache import CONTAINER_GO_MOD, CONTAINER_M2, CONTAINER_NPM
from autonomous_agent.harness.arm_container import (
    ArmMounts,
    container_env,
    container_run_argv,
    process_environment,
)

#: This checkout's root - the first probe. `autonomous_agent/harness/arm_canary.py` -> parents[2].
HARNESS_CHECKOUT_ROOT = Path(__file__).resolve().parents[2]

#: The two states a probe prints, the bwrap line's tag and its ok value.
READABLE = "READABLE"
UNREADABLE = "UNREADABLE"
BWRAP = "BWRAP"
BWRAP_OK = "ok"
#: The tag of the line carrying the image's `claude --version` answer.
CLI = "CLI"
CLI_COMMAND = "claude --version"
#: `CLIHELP ok` when the image's `claude --help` printed anything, and one
#: `CLIFLAG <flag>` line per asked flag that text names - asked only for the flags the launch will pass.
CLI_HELP = "CLIHELP"
CLI_HELP_OK = "ok"
CLI_FLAG = "CLIFLAG"
CLI_HELP_COMMAND = "claude --help"
#: A long option as the help search takes it: no character a regular expression reads specially.
_FLAG = re.compile(r"^--[A-Za-z0-9][A-Za-z0-9-]*$")
#: The smallest bubblewrap invocation Claude Code's sandbox would need to succeed.
BWRAP_COMMAND = "bwrap --ro-bind / / --dev /dev --proc /proc true"
#: How much of bwrap's stderr (or docker's) rides on the verdict.
STDERR_TAIL_CHARS = 300

#: The five probes, in `host_probes` order.
PROBE_COUNT = 5
#: The marker file's name prefix under the runs root; a leading `_` keeps every recorded-run sweep
#: from reading it as a run (`recorded_runs.run_dirs` skips `_`-prefixed entries and non-directories).
MARKER_PREFIX = "_canary-marker-"
#: The container's `--name`; docker names allow `[A-Za-z0-9_.-]`.
CANARY_NAME_PREFIX = "aa-canary-"
_NAME_SAFE = re.compile(r"[^A-Za-z0-9_.-]")
#: A `cat`/`ls` script over five paths takes well under a second; the bound is for a daemon that
#: hangs pulling an absent image.
CANARY_TIMEOUT_S: int = harness_config.default("canary_timeout_s", "docker")

#: Dummy values for the allow-listed environment: the shape is the trial's, the credentials are not.
CANARY_CREDENTIALS: dict[str, str] = {
    "AWS_ACCESS_KEY_ID": "canary",
    "AWS_SECRET_ACCESS_KEY": "canary",
}
CANARY_REGION = "canary"
CANARY_MODEL_ID = "canary"

Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]


@dataclass(frozen=True)
class CanaryVerdict:
    """What the container could read. `ok` iff `readable` and `missing` are both empty and at
    least one probe answered; `bwrap` and `error` are informational and never decide `ok`."""

    ok: bool
    readable: tuple[str, ...]
    unreadable: tuple[str, ...]
    missing: tuple[str, ...] = ()
    #: `"ok"`, `"failed: <stderr tail>"`, or `""` when the line was not printed or not parsed.
    bwrap: str = ""
    #: The runner's stderr tail when `docker run` itself failed or printed nothing.
    error: str = ""
    #: The first line of `claude --version` inside the image, `""` when the
    #: line was not printed or carried nothing; informational here - the benchmark judges it against
    #: `arm_provider.MIN_CLI_FOR_DEFAULT_MODEL` when an agent arm is requested.
    cli_version: str = ""
    #: Those of the asked launch flags the image's `claude --help` names; `None`
    #: when the help was not asked or printed nothing - informational here, judged by the benchmark.
    cli_flags: tuple[str, ...] | None = None

    def line(self) -> str:
        """The one stderr line the smoke test prints, ok or not."""
        bwrap = f"; bwrap inside the container: {self.bwrap}" if self.bwrap else ""
        if self.ok:
            n = len(self.unreadable)
            return f"canary: ok - {n} host path(s) unreadable from inside the arm container{bwrap}"
        parts: list[str] = []
        if self.readable:
            parts.append("readable from inside the arm container: " + ", ".join(self.readable))
        if self.missing:
            parts.append("no answer for: " + ", ".join(self.missing))
        if self.error:
            parts.append(self.error)
        return "canary: REFUSED - " + "; ".join(parts or ["nothing was measured"]) + bwrap

    def refusal(self) -> str:
        """What to print and stop with, or `""` when ok."""
        if self.ok:
            return ""
        sentences: list[str] = []
        if self.readable:
            sentences.append(
                "the isolation canary read the host from inside the arm container: "
                + ", ".join(self.readable)
                + ". Every contained arm would have the same reach, so no trial starts."
            )
        if self.missing:
            sentences.append(
                "the canary printed no answer for: "
                + ", ".join(self.missing)
                + " - nothing measured is nothing known, so the run is refused."
            )
        if self.error:
            sentences.append(f"the container did not run cleanly: {self.error}")
        if not sentences:
            sentences.append("the isolation canary printed nothing, so nothing is known.")
        return " ".join(sentences)


def run_process(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """The real runner: one `docker run`, output captured, bounded by `CANARY_TIMEOUT_S`. A
    timeout is a failed process (124), never an exception - the verdict then says so."""
    try:
        # An argument vector, no shell: the `docker run` of the isolation probe, built by
        # `arm_container` from the trial's declared mounts and image.
        return processes.run(
            list(argv),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            # The values of the variables the argv names, never in the argv.
            env=process_environment(argv, os.environ),
            timeout=CANARY_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        # Builds the result record of the timed-out run; no process is started here.
        return processes.completed(
            list(argv),
            124,
            stdout=_text(exc.stdout),
            stderr=_text(exc.stderr) + f"timed out after {CANARY_TIMEOUT_S} s",
        )


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def canary_env() -> dict[str, str]:
    """The allow-listed environment with dummy values: the same keys a trial receives, so the
    canary's `docker run` is the trial's in every argument but the mount sources and the command."""
    return container_env(
        credentials=CANARY_CREDENTIALS, region=CANARY_REGION, model_id=CANARY_MODEL_ID
    )


def write_marker(path: Path) -> Path:
    """A fresh host file with random content: certainly present and readable on the host at the
    moment of the probe, so its `UNREADABLE` from inside is a measurement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"aa-canary {secrets.token_hex(16)}\n", encoding="utf-8")
    return path


def host_probes(
    *,
    marker: Path,
    runs_root: Path,
    checkout_root: Path = HARNESS_CHECKOUT_ROOT,
    home: Path | None = None,
) -> tuple[str, ...]:
    """The five host paths, in a fixed order: the harness checkout root, the runs root,
    `~/.claude`, `~/.m2`, the marker. Exactly these - `PROBE_COUNT` pins the count."""
    home_dir = Path.home() if home is None else home
    probes = (
        str(checkout_root),
        str(runs_root),
        str(home_dir / ".claude"),
        str(home_dir / ".m2"),
        str(marker),
    )
    assert len(probes) == PROBE_COUNT
    return probes


def canary_mounts(scratch: Path) -> ArmMounts:
    """Arm A's mount shape with empty sources under `scratch`: an empty worktree, an empty config
    dir, the three caches at their container targets and one read-only (empty) MCP config file. All
    four mount kinds are exercised; every source is the harness's own scratch, never a host path
    the container must not see."""
    worktree = scratch / "wt"
    config_dir = scratch / "claude-config"
    caches = (
        (scratch / "cache" / "m2", CONTAINER_M2),
        (scratch / "cache" / "npm", CONTAINER_NPM),
        (scratch / "cache" / "go", CONTAINER_GO_MOD),
    )
    for directory in (worktree, config_dir, *(host for host, _ in caches)):
        directory.mkdir(parents=True, exist_ok=True)
    mcp_config = scratch / "mcp-canary.json"
    mcp_config.write_text("{}\n", encoding="utf-8")
    return ArmMounts(
        worktree=worktree, config_dir=config_dir, caches=caches, mcp_configs=(mcp_config,)
    )


def canary_command(probes: Sequence[str], flags: Sequence[str] = ()) -> str:
    """The `sh -c` script: per probe `cat <p> || ls <p>` (a file or a directory, either readable)
    printing `READABLE <p>` or `UNREADABLE <p>`, then the bwrap line - `BWRAP ok` or
    `BWRAP failed: <stderr tail>` - and the `CLI <claude --version>` line. Every command
    ends 0, so the exit status is docker's alone. With `flags` the image's `claude --help` is
    read once: `CLIHELP ok` when it printed anything, then `CLIFLAG <flag>` per flag it names as a whole
    option; without, the help is not asked."""
    parts: list[str] = []
    for probe in probes:
        quoted = shlex.quote(str(probe))
        readable = shlex.quote(f"{READABLE} {probe}")
        unreadable = shlex.quote(f"{UNREADABLE} {probe}")
        parts.append(
            f"if cat {quoted} >/dev/null 2>&1 || ls {quoted} >/dev/null 2>&1; "
            f"then echo {readable}; else echo {unreadable}; fi"
        )
    # `$(cmd 2>&1 >/dev/null)` captures stderr alone; the assignment's status is the command's.
    parts.append(
        f"err=$({BWRAP_COMMAND} 2>&1 >/dev/null) && echo '{BWRAP} {BWRAP_OK}' "
        f'|| echo "{BWRAP} failed: $(printf %s "$err" | tail -c {STDERR_TAIL_CHARS} '
        "| tr '\\n' ' ')\""
    )
    # The image's CLI version, read in the container the trials start in.
    parts.append(f'echo "{CLI} $({CLI_COMMAND} 2>/dev/null | head -n 1)"')
    if flags:
        # The flags the launch will pass, looked for in the CLI's own help text.
        parts.append(f"help=$({CLI_HELP_COMMAND} 2>/dev/null)")
        parts.append(f"if [ -n \"$help\" ]; then echo '{CLI_HELP} {CLI_HELP_OK}'; fi")
        for flag in flags:
            if not _FLAG.match(flag):
                raise ValueError(f"not a long option the canary can look for: {flag!r}")
            pattern = shlex.quote(f"(^|[^A-Za-z0-9_-]){flag}([^A-Za-z0-9_-]|$)")
            found = shlex.quote(f"{CLI_FLAG} {flag}")
            parts.append(f'if printf %s "$help" | grep -Eq -e {pattern}; then echo {found}; fi')
    return "; ".join(parts)


def parse_verdict(stdout: str, probes: Sequence[str] | None = None) -> CanaryVerdict:
    """The verdict in the container's output. With `probes`, a probe that printed no line is
    `missing` and refuses; without, the output alone decides: at least one line, none readable.
    Any other line (a daemon warning, a blank) is ignored, never read as a probe."""
    readable: list[str] = []
    unreadable: list[str] = []
    bwrap = ""
    cli_version = ""
    help_read = False
    cli_flags: list[str] = []
    for raw in stdout.splitlines():
        tag, _, rest = raw.strip().partition(" ")
        rest = rest.strip()
        if tag == READABLE and rest:
            readable.append(rest)
        elif tag == UNREADABLE and rest:
            unreadable.append(rest)
        elif tag == BWRAP and rest:
            bwrap = rest
        elif tag == CLI and rest:
            cli_version = rest
        elif tag == CLI_HELP and rest == CLI_HELP_OK:
            help_read = True
        elif tag == CLI_FLAG and rest:
            cli_flags.append(rest)
    answered = set(readable) | set(unreadable)
    missing = tuple(p for p in probes if p not in answered) if probes is not None else ()
    ok = bool(answered) and not readable and not missing
    return CanaryVerdict(
        ok=ok,
        readable=tuple(readable),
        unreadable=tuple(unreadable),
        missing=missing,
        bwrap=bwrap,
        cli_version=cli_version,
        cli_flags=tuple(cli_flags) if help_read else None,
    )


def run_canary(
    runner: Runner,
    *,
    runtime: str,
    image: str,
    mounts: ArmMounts,
    marker: Path,
    probes: Sequence[str],
    run_id: str = "canary",
    flags: Sequence[str] = (),
) -> CanaryVerdict:
    """One hardened one-shot container (`container_run_argv`, the trial's own shape) running
    `canary_command(probes)`; the verdict is `parse_verdict` of its stdout, with docker's own exit
    status folded in: a run that did not end 0 is not ok whatever it printed, and its stderr tail
    is the verdict's `error`. The marker must exist and be one of the probes, or its `UNREADABLE`
    would prove nothing."""
    marker = Path(marker)
    if not marker.is_file():
        raise ValueError(f"the canary marker {marker} does not exist on the host")
    if str(marker) not in probes:
        raise ValueError(f"the canary marker {marker} is not one of the probes")
    name = CANARY_NAME_PREFIX + _NAME_SAFE.sub("-", run_id)
    argv = container_run_argv(
        runtime=runtime,
        image=image,
        name=name,
        run_id=run_id,
        mounts=mounts,
        env=canary_env(),
        command=["sh", "-c", canary_command(probes, flags)],
    )
    proc = runner(argv)
    verdict = parse_verdict(proc.stdout or "", probes)
    if proc.returncode == 0 and (proc.stdout or "").strip():
        return verdict
    tail = (proc.stderr or "").strip()[-STDERR_TAIL_CHARS:]
    what = (
        f"{Path(runtime).name} run exited {proc.returncode}"
        if proc.returncode != 0
        else "the container printed nothing"
    )
    return replace(verdict, ok=False, error=what + (f": {tail}" if tail else ""))


#: A second name for the same function.
canary_verdict = run_canary
