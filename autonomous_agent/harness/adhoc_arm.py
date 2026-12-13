"""An arm run from a typed prompt: the benchmark's arm with no expected set.

`local_arm_run.py` (the checkout root) and the orchestrator's `arm` action
(`python -m extensions.agentcore.client arm`) both come here. Nothing in this module launches
anything: `prepare` turns the benchmark parser's own namespace into an ad hoc one - a task built
from the prompt, the request beside it - and the caller hands it to `abx_benchmark._run_task`,
the function every registered task runs through. So the image or runtime, the grounding, the CLI
settings, the system-prompt rules, the containment and every default are the benchmark's, and
cannot drift from it.

What differs is what is measured. An ad hoc task has no expected set (`scoring.NoExpectedSet`):
the row carries `recall: null` with `trial_outcome.RECALL_REASON_ADHOC`, no overreach and no exit
criteria; its id starts `adhoc-` and its run id `arm-`, and no collector counts it (`is_adhoc`).

The task registry is not read here (the parser's own default aside, which `prepare` replaces): a
new prompt needs no registration and no rebuild.

`--start-repo auto` asks the store once, before any arm starts, which repository of the selected
corpus the prompt is about (`resolve_start`): the store's space search over the prompt, kept to
the corpus's repositories. No answer is a refusal, never a guessed repository. `auto` is the
default for a many-repository corpus: the option is
omitted when the store is to choose, a typed name overrides; a mono corpus needs none.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autonomous_agent.harness import arm_repeat
from autonomous_agent.harness.corpus import Corpus, get_corpus, pin_document_name
from autonomous_agent.harness.scoring import NoExpectedSet
from autonomous_agent.harness.task import Task

#: The prefix of an ad hoc task's id; the rest is the first eight hex digits of the prompt's SHA-1.
ADHOC_PREFIX = "adhoc-"
#: The prefix of an ad hoc run's id: `arm-<arms>-<stamp>`, never the benchmark's.
RUN_ID_PREFIX = "arm-"
#: The report of an ad hoc run, inside its run directory (the benchmark's report file is not its).
REPORT_NAME = "ARM_REPORT.md"
#: `--start-repo auto`.
AUTO = "auto"
SOURCE_AUTO = "auto"
SOURCE_CLI = "cli"
#: The corpus holds one repository: nothing was asked.
SOURCE_ONLY = "only"
#: The store tool `auto` calls, once, and how many spaces it asks for: the store holds more than
#: one estate, so the answers of other estates are dropped and the list must be long enough.
SEARCH_TOOL = "search_spaces"
SEARCH_LIMIT = 50
#: How many runners-up the console line names.
NEXT_SHOWN = 2
EXIT_PREFLIGHT = 2
#: The report's one line for an ad hoc run.
REPORT_NOTE = (
    "> **Ad hoc prompt, not a registered task.** Recall, overreach and exit criteria are not "
    "scored - there is no expected set; cost, wall, diff, tool usage and the gate are measured as "
    "for a benchmark arm, and no mean or insight counts this run."
)


def is_adhoc(task_id: object) -> bool:
    """Whether `task_id` is an ad hoc task's - a run no collector counts."""
    return isinstance(task_id, str) and task_id.startswith(ADHOC_PREFIX)


def adhoc_task(prompt: str, *, corpus: str, start_repo: str = "") -> Task:
    """The task of a typed prompt: the prompt verbatim, the corpus, the start repository, and no
    expected set, modules, invariant or artifacts."""
    digest = hashlib.sha1(prompt.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
    return Task(
        id=f"{ADHOC_PREFIX}{digest}",
        title="Ad hoc prompt (not a registered task)",
        prompt=prompt,
        hypothesis="None: an ad hoc prompt registers no prediction.",
        expect_touched=NoExpectedSet(),
        start_repo=start_repo,
        corpus=corpus,
        notes="Built from a typed prompt (AA-959); recall, overreach and exit criteria not scored.",
    )


def task_from_record(task_id: str, meta: dict[str, Any]) -> Task:
    """The ad hoc task of a recorded run (`run-meta.json`), for a re-render."""
    recorded = meta.get("adhoc") or {}
    task = adhoc_task(
        str(recorded.get("prompt") or ""),
        corpus=str(meta.get("corpus") or ""),
        start_repo=str(meta.get("start_repo") or ""),
    )
    return dataclasses.replace(task, id=task_id)


def report_note(task: Task) -> str | None:
    """The report's line for an ad hoc task; `None` for a registered one."""
    return REPORT_NOTE if is_adhoc(task.id) else None


@dataclasses.dataclass
class Adhoc:
    """The request of one ad hoc run, carried on the harness namespace as `args.adhoc`.

    `start_repo` is what the run asks for (a name, `auto`, or nothing) and `typed` what the
    operator typed - empty when `auto` is the many-repository default; `source` and `candidates`
    are filled by `resolve_start`."""

    prompt: str
    start_repo: str = ""
    typed: str = ""
    arms: tuple[str, ...] = ()
    source: str | None = None
    candidates: list[str] = dataclasses.field(default_factory=list)

    def record(self, task: Task) -> dict[str, Any]:
        """What `run-meta.json` keeps of the request, over the resolved task."""
        return {
            "adhoc": {"prompt": self.prompt, "start_repo_typed": self.typed or None},
            "start_repo": task.start_repo or None,
            "start_repo_source": self.source,
            "start_repo_candidates": list(self.candidates),
        }


def how_to_list(corpus: Corpus) -> str:
    """Where the repositories of `corpus` are listed, for a refusal."""
    if corpus.dir_name:
        # A registered corpus's repositories are its registration's.
        return f"autonomous-agent show-corpus {corpus.name}"
    if corpus.kind == "polyrepo":
        return f"the member names of {pin_document_name(corpus.name)}"
    return f"the {corpus.service_glob} directories of the corpus checkout"


def start_repo_requirement_refusal(request: Adhoc, corpus: Corpus) -> str | None:
    """A polyrepo corpus has no mono layout: a request without a start repository is refused.
    `prepare` never builds one - it defaults to `auto` there - so this guards a namespace made by
    hand."""
    if request.start_repo or corpus.kind != "polyrepo":
        return None
    return (
        f"--start-repo is required for the corpus {corpus.name} (many repositories, no mono "
        f"layout): name a repository - {how_to_list(corpus)} - or pass --start-repo {AUTO} to let "
        "the store choose from the prompt"
    )


def layout_for(request: Adhoc, corpus: Corpus) -> str | None:
    """`multirepo` when a start repository was asked for, else `None` - the corpus's default."""
    del corpus
    return "multirepo" if request.start_repo else None


def _open_store() -> Any:
    """The Lorekeeper MCP client the harness's health check opens. The tests' seam."""
    from autonomous_agent.harness.abx_harness import _preflight_mcp_client

    return _preflight_mcp_client(False)


def _spaces_of(result: Any) -> list[Any]:
    """The spaces of one `search_spaces` result, in rank order; `[]` for anything else."""
    blocks = result.get("content") if isinstance(result, dict) else None
    for block in blocks or ():
        text = block.get("text") if isinstance(block, dict) else None
        if not isinstance(text, str):
            continue
        try:
            payload = json.loads(text)
        except ValueError:
            continue
        if isinstance(payload, dict):
            payload = payload.get("results") or payload.get("spaces") or []
        if isinstance(payload, list):
            return payload
    return []


def ranked_repositories(spaces: Sequence[Any], candidates: Sequence[str]) -> list[str]:
    """The corpus's repositories among the store's answers, in the store's order, each once. A
    space is `<repository>@<branch>`; another estate's is dropped."""
    known = set(candidates)
    ranked: list[str] = []
    for entry in spaces:
        space_id = entry.get("space_id") if isinstance(entry, dict) else None
        repo = str(space_id or "").split("@", 1)[0]
        if repo in known and repo not in ranked:
            ranked.append(repo)
    return ranked


def _holders(space_id: str, hyperspaces: Sequence[Any]) -> list[str]:
    """The ids of the hyperspaces that hold `space_id`, sorted; a hyperspace may list a space
    with or without its branch."""
    bare = space_id.split("@", 1)[0]
    return sorted(
        str(record.get("id"))
        for record in hyperspaces
        if any(str(listed) in (space_id, bare) for listed in record.get("space_ids") or [])
    )


def store_choice(
    prompt: str,
    seams: Any,
    *,
    open_store: Callable[[], Any] | None = None,
    out: Any = None,
) -> tuple[str, str]:
    """`("hyperspace", id)` or `("space", space id)`: the source of a launch that names none.

    The store is asked once - `search_spaces` over the prompt. The hyperspace that holds the
    first-ranked space is the source; a space no hyperspace holds is launched alone. The choice
    is printed with the next candidates. A `ValueError` is a refusal: the store cannot be asked,
    it names no repository, or several hyperspaces hold the first-ranked space."""
    hyperspaces = list(seams.read_hyperspaces())
    known = ", ".join(sorted(str(record.get("id")) for record in hyperspaces)) or "none"
    typed = (
        f"name the source: --hyperspace <id> (the store holds: {known}) | "
        "--space <space id> | --corpus <name>"
    )
    try:
        client = (open_store or _open_store)()
        with client:
            client.list_tools_sync()
            result = client.call_tool_sync(
                "adhoc-source", SEARCH_TOOL, {"query": prompt, "limit": SEARCH_LIMIT}
            )
    except Exception as exc:  # noqa: BLE001 - any store failure is one refusal, before spend
        reason = " ".join(str(exc).split())[:200]
        raise ValueError(
            f"the store could not be asked ({type(exc).__name__}: {reason}); {typed}"
        ) from None
    ranked: list[str] = []
    for entry in _spaces_of(result):
        space_id = str(entry.get("space_id") or "") if isinstance(entry, dict) else ""
        if space_id and space_id not in ranked:
            ranked.append(space_id)
    if not ranked:
        raise ValueError(f"the store named no repository for this prompt; {typed}")
    first, following = ranked[0], ranked[1 : 1 + NEXT_SHOWN]
    holders = _holders(first, hyperspaces)
    if len(holders) > 1:
        options = " | ".join(f"--hyperspace {identifier}" for identifier in holders)
        raise ValueError(
            f"the store's first repository for this prompt, {first}, is held by several "
            f"hyperspaces ({', '.join(holders)}); name one: {options}"
        )
    kind, identifier = ("hyperspace", holders[0]) if holders else ("space", first)
    after = f"; next: {', '.join(following)}" if following else ""
    print(
        f"source: {kind} {identifier} (chosen by the store from the prompt: {first}{after})",
        file=sys.stdout if out is None else out,
    )
    return kind, identifier


def resolve_start(
    task: Task,
    request: Adhoc,
    candidates: Sequence[str],
    *,
    open_store: Callable[[], Any] | None = None,
) -> tuple[Task, str | None]:
    """The task with its start repository, or `(task, refusal)`.

    A typed name must be one of `candidates` (the benchmark's own refusal otherwise). `auto` asks
    the store once - `search_spaces` over the prompt - keeps the corpus's repositories, takes the
    first and prints the choice with its runners-up; an unreachable store or no answer is a
    refusal that names `--start-repo`. No start repository leaves the task alone."""
    if not request.start_repo:
        return task, None
    corpus = get_corpus(task.corpus)
    if request.start_repo != AUTO:
        from autonomous_agent.harness.arm_run import start_repo_refusal

        refusal = start_repo_refusal(request.start_repo, candidates)
        if refusal:
            return task, refusal
        request.source = SOURCE_CLI
        return dataclasses.replace(task, start_repo=request.start_repo), None

    if len(candidates) == 1:
        # An estate of one (`add-corpus --space`) has one place to start; nothing is asked.
        request.source = SOURCE_ONLY
        request.candidates = list(candidates)
        print(f"start repository: {candidates[0]} (the corpus's only repository)", file=sys.stderr)
        return dataclasses.replace(task, start_repo=candidates[0]), None
    hint = f"name one with --start-repo ({how_to_list(corpus)})"
    try:
        client = (open_store or _open_store)()
        with client:
            client.list_tools_sync()
            result = client.call_tool_sync(
                "adhoc-start-repo", SEARCH_TOOL, {"query": request.prompt, "limit": SEARCH_LIMIT}
            )
    except Exception as exc:  # noqa: BLE001 - any store failure is one refusal, before spend
        reason = " ".join(str(exc).split())[:200]
        return task, (
            f"--start-repo {AUTO}: the store could not be asked ({type(exc).__name__}: {reason}); "
            f"{hint}"
        )
    ranked = ranked_repositories(_spaces_of(result), candidates)
    if not ranked:
        return task, (
            f"--start-repo {AUTO}: the store named no repository of the corpus {corpus.name} for "
            f"this prompt; {hint}"
        )
    request.source = SOURCE_AUTO
    request.candidates = ranked
    chosen, runners_up = ranked[0], ranked[1 : 1 + NEXT_SHOWN]
    following = f"; next: {', '.join(runners_up)}" if runners_up else ""
    print(
        f"start repository: {chosen} (chosen by the store from the prompt{following})",
        file=sys.stderr,
    )
    if "a" in request.arms:
        print(
            "start repository: arm A starts there too - a starting point chosen with the store's "
            "knowledge (run-meta: start_repo_source auto)",
            file=sys.stderr,
        )
    return dataclasses.replace(task, start_repo=chosen), None


def read_prompt(value: str) -> str:
    """`--prompt TEXT|@file`: the text itself, or the file's content, verbatim; empty is refused."""
    if value.startswith("@"):
        path = Path(value[1:])
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"--prompt: cannot read the file {path}: {exc}") from exc
    else:
        text = value
    if not text.strip():
        raise ValueError("--prompt must not be empty")
    return text


def prepare(
    args: argparse.Namespace,
    *,
    prompt: str,
    start_repo: str | None = None,
    no_gate: bool = False,
) -> Task:
    """Make the benchmark's namespace an ad hoc one, in place, and return its task - the one entry
    of the local script and the orchestrator's `arm` action. `args.arm` and `args.corpus` are
    already the benchmark's (parsed arms, a corpus name); a `ValueError` is a refusal."""
    if not prompt.strip():
        raise ValueError("--prompt must not be empty")
    try:
        corpus = get_corpus(str(args.corpus))
    except KeyError as exc:
        raise ValueError(f"--corpus: {exc.args[0] if exc.args else exc}") from exc
    typed = (start_repo or "").strip()
    # A many-repository corpus starts where the store
    # says unless a repository is typed; a mono corpus runs mono unless one is typed.
    wanted = typed or (AUTO if corpus.kind == "polyrepo" else "")
    request = Adhoc(prompt=prompt, start_repo=wanted, typed=typed, arms=tuple(args.arm))
    task = adhoc_task(prompt, corpus=corpus.name)
    args.tasks = (task,)
    args.adhoc = request
    # The start repository is the ad hoc request's (resolved in `_run_task`), never an override of
    # a registered task: the benchmark's `--start-repo` and `--layout` stay unset.
    args.start_repo = None
    args.layout = None
    if no_gate:
        args.skip_maven = True
    return task


def builtin_repositories(corpus: Corpus) -> set[str] | None:
    """The repositories of a built-in corpus in its many-repository layout: a polyrepo corpus's
    members, a single-tree corpus's service directories at its pin. `None` when the tree is not
    on this machine."""
    if corpus.kind == "polyrepo":
        return {member.name for member in corpus.members}
    from autonomous_agent.harness import arm_run as abx_benchmark
    from autonomous_agent.harness.corpus import corpus_root

    try:
        return set(abx_benchmark.start_repo_candidates(corpus, corpus_root(corpus)))
    except Exception:  # noqa: BLE001 - no clone, or a clone git cannot read: not known here
        return None


def _builtin_estate(identifier: str, seams: Any, out: Any) -> bool:
    """Whether a launch on the hyperspace `identifier` runs on the built-in corpus of that name:
    the hyperspace has spaces the store knows by a local address, and every one of its spaces is a
    repository of the built-in corpus. Prints the line that says
    so."""
    from autonomous_agent.corpus_registry import sources
    from autonomous_agent.harness.corpus import REGISTRY

    builtin = REGISTRY.get(identifier)
    if builtin is None or builtin.dir_name:
        return False
    record = next((h for h in seams.read_hyperspaces() if str(h.get("id")) == identifier), None)
    space_ids = [str(s) for s in (record or {}).get("space_ids") or []]
    if not space_ids:
        return False
    urls = {str(row.get("space_id")): str(row.get("repo_url") or "") for row in seams.list_spaces()}
    if all(sources.is_remote(urls.get(space_id, "")) for space_id in space_ids):
        return False
    names = {space_id.rsplit("@", 1)[0] for space_id in space_ids}
    known = builtin_repositories(builtin)
    if known is None:
        prefix = builtin.service_glob.rstrip("*")
        known = {name for name in names if prefix and name.startswith(prefix)}
    if not names <= known:
        return False
    print(
        f"hyperspace {identifier}: its spaces were ingested from local paths; using the built-in "
        f"corpus {identifier} (many-repository layout)",
        file=out,
    )
    return True


def store_corpus(
    corpus: str | None,
    hyperspaces: Sequence[str],
    spaces: Sequence[str],
    *,
    url_base: str = "",
    env: Any = None,
    seams: Any = None,
    out: Any = None,
) -> tuple[str, bool] | None:
    """`(corpus name, whether it is a built-in corpus run as a many-repository estate)` of a launch
    on `--hyperspace` or `--space`; `None` when the launch names neither. The corpus is registered
    on first use from the addresses the store records. A hyperspace named like a built-in corpus
    whose repositories cannot be cloned from those addresses runs on that built-in corpus. A
    `ValueError` is a refusal."""
    from autonomous_agent.corpus_registry import commands
    from autonomous_agent.corpus_registry.sources import SourceRefusal

    stream = sys.stdout if out is None else out
    try:
        source = commands.launch_source(corpus, hyperspaces, spaces)
        if source is None:
            return None
        kind, identifier = source
        reader = seams or commands.default_seams(env)
        registered = commands.registered_from(kind, identifier, env)
        try:
            return (
                commands.launch_corpus(kind, identifier, env, reader, stream, url_base=url_base),
                False,
            )
        except SourceRefusal:
            # The store's repositories cannot be cloned here: a corpus registered in code under
            # the hyperspace's name, holding every one of its repositories, stands in.
            if (
                kind == "hyperspace"
                and not url_base
                and not registered
                and _builtin_estate(identifier, reader, stream)
            ):
                return identifier, True
            raise
    except (commands.Refusal, SourceRefusal) as refusal:
        raise ValueError(" ".join(str(refusal).split())) from None


def run_id_for(arms: Sequence[str], now: datetime | None = None) -> str:
    stamp = (now or datetime.now(tz=UTC)).strftime("%d%m%YT%H%M%S")
    return f"{RUN_ID_PREFIX}{'+'.join(arms)}-{stamp}"


def arm_lines(trials: Sequence[Any], run_dir: Path) -> list[str]:
    """The console's last lines: one per arm row - status, wall, list cost, diff size, gate."""
    from autonomous_agent.harness.durations import wall_clock_text

    lines = []
    for trial in trials:
        cost = getattr(trial, "bedrock_cost_usd", None)
        price = f"${cost:.2f}" if isinstance(cost, (int, float)) else "not recorded"
        try:
            patch = (run_dir / f"diff-{trial.arm}-{trial.trial}.patch").read_text(
                encoding="utf-8", errors="replace"
            )
            files = str(sum(1 for line in patch.splitlines() if line.startswith("diff --git ")))
        except OSError:
            files = "0"
        gate = (getattr(trial.score, "gate_summary", "") or "not run").removeprefix("gate: ")
        lines.append(
            f"arm {trial.arm}: {trial.status} in "
            f"{wall_clock_text(getattr(trial.metrics, 'wall_clock_s', None))}, "
            f"list cost {price}, diff {files} files, gate: {gate}"
        )
    return lines


ARM_LETTERS = ("A", "B", "X")


def add_arm_options(parser: Any) -> None:
    """The arm of a typed-prompt launch: `-A`, `-B`, `-X` (several may be given), or `--arm`."""
    parser.add_argument("-A", dest="arm_a", action="store_true", help="arm A: one agent, no store")
    parser.add_argument(
        "-B", dest="arm_b", action="store_true", help="arm B: one agent with the store"
    )
    parser.add_argument(
        "-X",
        dest="arm_x",
        action="store_true",
        help="arm X: the pipeline. Several of -A, -B, -X run those arms together",
    )
    parser.add_argument(
        "--arm",
        default=None,
        metavar="A|B|X",
        help="the long form of -A, -B, -X: one arm, or several joined with + (A+B)",
    )


def arm_value(typed: argparse.Namespace) -> str:
    """The arms a typed-prompt launch names, as `--arm` spells them (`B`, `A+B+X`). A `ValueError`
    when the short flags and `--arm` are both given, or neither is."""
    short = [letter for letter in ARM_LETTERS if getattr(typed, f"arm_{letter.lower()}", False)]
    if short and typed.arm:
        flags = " ".join(f"-{letter}" for letter in short)
        raise ValueError(f"--arm and {flags} are not combined: name the arms one way")
    if not short and not typed.arm:
        raise ValueError(
            "name the arm: -A, -B or -X (several may be given), or the long form --arm A|B|X"
        )
    return "+".join(short) if short else str(typed.arm)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local_arm_run.py",
        description=(
            "Run arm A, B or X exactly as the benchmark launches it, from a typed prompt. Every "
            "value not listed here is the project file's or the operator file's. A paid run "
            "unless --dry-run."
        ),
    )
    add_arm_options(parser)
    parser.add_argument("--prompt", required=True, metavar="TEXT|@file")
    parser.add_argument(
        "--hyperspace",
        action="append",
        default=[],
        metavar="ID",
        help=(
            "run on the repositories of this hyperspace of the store; the corpus is registered "
            "on first use, as add-corpus registers it"
        ),
    )
    parser.add_argument(
        "--space",
        action="append",
        default=[],
        metavar="SPACE_ID",
        help="run on the one repository of this space of the store; registered on first use",
    )
    parser.add_argument(
        "--corpus",
        default=None,
        metavar="NAME",
        help="a built-in corpus or a registration made with add-corpus; default: the harness's",
    )
    parser.add_argument(
        "--url-base",
        default="",
        metavar="URL",
        help="with --hyperspace or --space: where the repositories ingested from a local path are",
    )
    parser.add_argument(
        "--start-repo",
        default=None,
        metavar="REPO|auto",
        help=(
            "the repository the arm starts in (many-repository layout). Default for a "
            "many-repository corpus: auto - the store is asked once which repository the prompt "
            "is about; name a repository to override. A single-tree corpus needs none"
        ),
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--agent-timeout", type=int, default=None, metavar="SECONDS")
    parser.add_argument("--run-id", default=None, help="default arm-<arms>-<stamp>")
    parser.add_argument("--no-gate", action="store_true", help="skip the build-and-test gate")
    parser.add_argument(
        "--dry-run", action="store_true", help="every preflight, no model call, no spend"
    )
    arm_repeat.add_repeat_option(parser)
    return parser


def source_from_the_store(
    typed: argparse.Namespace,
    prompt: str,
    seams: Any = None,
    open_store: Callable[[], Any] | None = None,
    *,
    env: Any = None,
    out: Any = None,
) -> None:
    """Give a launch that names no source the one the store chooses for its prompt: `typed`
    leaves with `hyperspace` or `space` set. A launch that names `--corpus`, `--hyperspace` or
    `--space`, or runs where a default corpus is configured, is left as it is. A `ValueError` is a
    refusal."""
    from autonomous_agent.corpus_registry import commands
    from autonomous_agent.harness import harness_config

    if typed.corpus or typed.hyperspace or typed.space or harness_config.value("corpus", None, env):
        return
    kind, identifier = store_choice(
        prompt, seams or commands.default_seams(env), open_store=open_store, out=out
    )
    setattr(typed, kind, [identifier])


#: The exit codes of a launch that started no arm: a refusal, and a dry run.
EXIT_DRY_RUN = 4
NOT_LAUNCHED_EXITS = (EXIT_PREFLIGHT, EXIT_DRY_RUN)


def figures_of(run_dir: Path) -> tuple[arm_repeat.ArmFigures, ...]:
    """Each arm's figures in the run at `run_dir`, from the last journalled row of the arm; nothing
    for a run directory that cannot be read."""
    from autonomous_agent.harness.abx_harness import load_journal
    from autonomous_agent.harness.run_closing import gate_coverage_note

    try:
        last = {str(trial.arm): trial for trial in load_journal(run_dir)}
    except Exception:  # noqa: BLE001 - a summary line never costs the runs that follow
        return ()
    found = []
    for arm, trial in last.items():
        cost = getattr(trial, "bedrock_cost_usd", None)
        took = getattr(trial.metrics, "wall_clock_s", None)
        found.append(
            arm_repeat.ArmFigures(
                arm=arm.upper() if len(arm) == 1 else arm,
                status=str(trial.status),
                duration_s=float(took) if isinstance(took, (int, float)) else None,
                cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
                gate_passed=bool(trial.score.no_regressions) if trial.score.gate_ran else None,
                coverage=gate_coverage_note(trial.score) or "",
                reason=" ".join(str(trial.reason or "").split())[:120],
            )
        )
    return tuple(found)


def main(argv: Sequence[str] | None = None, **clients: Any) -> int:
    """`local_arm_run.py`: parse, refuse what can be refused in one line, hand the benchmark's
    namespace and the ad hoc task to `abx_benchmark._run_task`. `clients` are the benchmark's
    injected client factories (`cli` passes the real ones; a programmatic call reaches no network).
    `--repeat N` over 1 does so N times in sequence, each run under its own id (`<run id>-<i>`),
    and prints `arm_repeat.summary_lines` on stderr after the last.
    """
    typed = build_parser().parse_args(argv)
    if typed.repeat == 1:
        return _launch(typed, clients)[0]

    def once(index: int) -> arm_repeat.RunRecord:
        code, run_dir = _launch(copy.copy(typed), clients, suffix=f"-{index}")
        if code in NOT_LAUNCHED_EXITS or run_dir is None:
            what = "dry run, nothing launched" if code == EXIT_DRY_RUN else "refused before launch"
            return arm_repeat.RunRecord(
                run_id="", exit_code=code, reason=f"{what} (exit code {code})", launched=False
            )
        return arm_repeat.RunRecord(
            run_id=run_dir.name,
            exit_code=code,
            arms=figures_of(run_dir),
            reason="" if code == 0 else f"exit code {code}",
        )

    records, exit_code = arm_repeat.run_repeated(typed.repeat, once)
    for line in arm_repeat.summary_lines(records):
        print(line, file=sys.stderr)
    return exit_code


def _launch(
    typed: argparse.Namespace, clients: dict[str, Any], suffix: str = ""
) -> tuple[int, Path | None]:
    """One launch of the typed command: its exit code and its run directory, `None` for a launch
    refused before the harness was reached."""
    from autonomous_agent.harness import arm_run as abx_benchmark

    try:
        typed.arm = arm_value(typed)
        prompt = read_prompt(typed.prompt)
        source_from_the_store(typed, prompt, clients.get("corpus_seams"), clients.get("open_store"))
        named = store_corpus(
            typed.corpus,
            typed.hyperspace,
            typed.space,
            url_base=typed.url_base,
            seams=clients.get("corpus_seams"),
        )
        if named is not None:
            typed.corpus, estate = named
            if estate and not typed.start_repo:
                typed.start_repo = AUTO
        try:
            arms = abx_benchmark.parse_arms(typed.arm)
        except argparse.ArgumentTypeError as exc:
            raise ValueError(f"--arm: {' '.join(str(exc).split())}") from exc
        forwarded = ["--arm", typed.arm]
        if typed.corpus:
            forwarded += ["--corpus", typed.corpus]
        if typed.model:
            forwarded += ["--model", typed.model]
        if typed.agent_timeout is not None:
            forwarded += ["--agent-timeout", str(typed.agent_timeout)]
        if typed.dry_run:
            forwarded += ["--dry-run"]
        args = abx_benchmark.build_parser().parse_args(forwarded)
        args.arm = arms
        task = prepare(args, prompt=prompt, start_repo=typed.start_repo, no_gate=typed.no_gate)
    except ValueError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_PREFLIGHT, None
    args.bedrock_client = clients.get("bedrock_client")
    args.bedrock_runtime_client = clients.get("bedrock_runtime_client")
    args.price_list_client = clients.get("price_list_client")
    args.run_id = (typed.run_id or run_id_for(arms)) + suffix
    backend = str(getattr(args, "backend", None) or abx_benchmark.BACKEND_DOCKER)
    runs_dir = Path(getattr(args, "runs_dir", None) or abx_benchmark.configured_runs_dir(backend))
    run_dir = runs_dir / args.run_id
    return abx_benchmark._run_task(args, task, run_dir / REPORT_NAME), run_dir


def cli() -> int:
    """The command line: `main` with the benchmark's real client factories, after naming the
    plugins of the checkout that are not installed."""
    from autonomous_agent.harness import arm_run as abx_benchmark
    from autonomous_agent.harness import plugin_hint

    plugin_hint.print_once()
    return main(
        price_list_client=abx_benchmark.price_list_client,
        bedrock_client=abx_benchmark.bedrock_client,
        bedrock_runtime_client=abx_benchmark.bedrock_runtime_client,
    )
