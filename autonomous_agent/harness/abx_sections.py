"""The final section of the benchmark report: what this execution left behind.

`ABX_BENCHMARK_REPORT.md` ends with `## Artifacts of this execution`: the
prompt every arm received, verbatim; per arm and trial the worktree and the patch as links with
their state and the commands to inspect and apply them; arm X's documents with what each holds and
how to read it; the tools and MCP servers each arm used (`autonomous_agent/harness/tool_usage.py`), with whether
the trial stayed inside its own worktree (`autonomous_agent/harness/arm_isolation.py`); and what the
pre-spend look at Lorekeeper found.

**Two halves.** `collect` does every filesystem read - presence, sizes, the timestamp in a
`RESTORED.md`, run-meta - and tolerates absence; `render` is a pure function of the collected
inventory (no I/O, no clock), so it takes the *inventory* as an argument and its callers collect.

**Links are absolute markdown links.** The report is written to two places - the report directory and
the run directory - so no relative link is right in both.

**Nothing here is a figure.** A re-render reads the same tree and produces the same section; a
run whose trials carry no `tool_usage`, or whose run-meta carries no health check, renders
*not recorded* rather than an invented value.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent.harness import run_record
from autonomous_agent.harness.arm_isolation import reach_cell
from autonomous_agent.harness.tool_usage import ToolUsage, first_cell, hooks_cell, server_cells

HEADING = "## Artifacts of this execution"
RESTORED_NOTE = "RESTORED.md"
_ARM_LABELS = {"a": "arm A", "b": "arm B", "x": "arm X"}
_ARM_RANK = {"a": 0, "b": 1, "x": 2}

#: Arm X's documents, in reading order: where each lives (`artifacts_dir` = the deliverable copy,
#: `aa_run_dir` = the pipeline's working record) and what a reader should know about it.
ARM_X_DOCUMENTS: tuple[tuple[str, str, str], ...] = (
    (
        "business_to_sa.md",
        "artifacts_dir",
        (
            "what the Business Agent handed the Solutions-Architect - the verbatim content blocks the "
            "architect's model received, the task prompt inside them - read it to see what the design "
            "was authored against"
        ),
    ),
    (
        "sa_to_dev.md",
        "artifacts_dir",
        (
            "what the Solutions-Architect handed the Developer - the design, and the requirements "
            "carried forward with it - read it to see what the code was authored against"
        ),
    ),
    (
        "requirements.md",
        "artifacts_dir",
        (
            "the requirements document the Business Agent wrote, re-issued at the end of the run with a "
            "fulfilment marker per requirement; a marker is the Developer's self-report, nothing verified"
        ),
    ),
    (
        "design.md",
        "artifacts_dir",
        (
            "the Solutions-Architect's design: integration points, the per-service API, the stories the "
            "Developer planned against"
        ),
    ),
    (
        "tasks.md",
        "artifacts_dir",
        (
            "the Developer's task plan; a ticked task is the Developer's self-report of having done it - "
            "the diff and the gate verdict above are the evidence, not the tick"
        ),
    ),
    (
        "prompt.md",
        "artifacts_dir",
        (
            "the run's input document - the prompt as the pipeline received it, with its line map; not "
            "a deliverable and not a system prompt"
        ),
    ),
    (
        "status.md",
        "aa_run_dir",
        (
            "the run's status: mode, the integration pass's build line (a self-report - nothing inspects the "
            "container), the guidance table (Lorekeeper or steering file, per role) and traceability"
        ),
    ),
    (
        "trace.jsonl",
        "aa_run_dir",
        (
            "one record per tool call (attempt and result, with the role) and per model call - the audit "
            "trail the tool counts and the *tools used* table are recounted from"
        ),
    ),
)


@dataclass(frozen=True)
class TrialArtifacts:
    """One trial's artifacts as found on disk, every field tolerant of absence."""

    arm: str
    trial: int
    status: str
    worktree_name: str | None
    worktree_path: str | None
    worktree_state: str
    patch_path: str | None
    patch_bytes: int | None
    files_changed: int | None
    tools_record_path: str | None
    tool_usage: dict[str, Any] = field(default_factory=dict)
    #: Calls into a context outside the trial's worktree (`autonomous_agent/harness/arm_isolation.py`).
    #: `None` is *not recorded* - a row without the scan, or an arm X, which has no transcript to
    #: scan - never a claimed zero.
    outside_reach: int | None = None
    aa_run_dir: str | None = None
    artifacts_dir: str | None = None
    documents: tuple[tuple[str, str, bool, int], ...] = ()  # (name, abs path, present, bytes)

    @property
    def label(self) -> str:
        return _ARM_LABELS.get(self.arm, f"arm {self.arm}")


#: The file that holds what the agent arms' prompt ended with, and the line
#: the section introduces it with when it differs from the text shown above it.
ARMS_TEXT_FILE = "environment-preamble-arms.txt"
ARMS_TEXT_LEAD = (
    "The agent arms' prompt ended with this text instead (`environment-preamble-arms.txt`):"
)


@dataclass(frozen=True)
class ArtifactsInventory:
    """Everything `render` needs, collected once from the run directory."""

    run_dir: str
    prompt: str
    prompt_suffix: str
    corpus_root: str | None
    pinned_sha: str | None
    health: str
    mcp_surface: tuple[tuple[str, str], ...]  # (arm, sentence)
    trials: tuple[TrialArtifacts, ...]
    #: What the agent arms' prompt ended with (`environment-preamble-arms.txt`), when the
    #: run recorded it and it is not `prompt_suffix`; `""` otherwise.
    arms_prompt_suffix: str = ""


def health_line(run_meta: Mapping[str, Any]) -> str:
    """`lorekeeper: ok — N repositories, M tools` / `lorekeeper: DOWN — …` / `not recorded`."""
    health = run_meta.get("lorekeeper_health") if isinstance(run_meta, Mapping) else None
    if not isinstance(health, Mapping):
        return "Lorekeeper at run start: not recorded (a run from before 18/09/2026)"
    if health.get("ok"):
        return (
            f"Lorekeeper at run start: lorekeeper: ok — {health.get('repositories')} repositories, "
            f"{health.get('tools_advertised')} tools"
        )
    return f"Lorekeeper at run start: lorekeeper: DOWN — {health.get('detail', '')}"


def _surface_sentences(run_meta: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    surface = run_meta.get("mcp_surface") if isinstance(run_meta, Mapping) else None
    if not isinstance(surface, Mapping):
        return ()
    out = []
    for arm in sorted(surface, key=lambda a: (_ARM_RANK.get(a, 9), a)):
        entry = surface[arm] or {}
        granted = ", ".join(entry.get("granted") or []) or "none"
        # `not_granted` is the key; `denied` is read as its fallback, the same list.
        withheld = entry.get("not_granted") if "not_granted" in entry else entry.get("denied")
        not_granted = ", ".join(withheld or []) or "none"
        sentence = f"{_ARM_LABELS.get(arm, arm)}: granted {granted}; not granted {not_granted}"
        # The Lorekeeper-like servers the harness left out of the other set.
        excluded = entry.get("excluded") or []
        if excluded:
            sentence += f"; excluded {', '.join(excluded)}"
        out.append((arm, sentence))
    return tuple(out)


def _read_meta(run_dir: Path) -> dict[str, Any]:
    # The one run record; a recorded run's second file is read with it.
    return run_record.read_run_record(run_dir)


def _worktree_state(path: Path | None, artifacts: Mapping[str, str]) -> str:
    if path is None:
        return "not recorded"
    if not path.exists():
        return (
            "removed (--remove-worktrees)"
            if artifacts.get("worktree_kept") == "removed"
            else "removed at teardown"
        )
    if not (path / ".git").exists():
        return "residue only (container output, no source)"
    note = path / RESTORED_NOTE
    if note.is_file():
        try:
            text = note.read_text(encoding="utf-8")
        except OSError:
            text = ""
        m = re.search(r"Reconstructed on ([^\n]*?) by", text)
        return f"reconstructed {m.group(1).strip()}" if m else "reconstructed"
    return "kept"


def _files_changed(patch: Path) -> int | None:
    try:
        text = patch.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return sum(1 for ln in text.splitlines() if ln.startswith("diff --git "))


def _documents(
    artifacts_dir: str | None, aa_run_dir: str | None
) -> tuple[tuple[str, str, bool, int], ...]:
    out = []
    for name, where, _ in ARM_X_DOCUMENTS:
        base = artifacts_dir if where == "artifacts_dir" else aa_run_dir
        if not base:
            out.append((name, "", False, 0))
            continue
        path = Path(base).resolve() / name
        present = path.is_file()
        out.append((name, str(path), present, path.stat().st_size if present else 0))
    return tuple(out)


def collect(
    run_dir: Path,
    task: Any,
    trials: Sequence[Any],
    *,
    run_meta: Mapping[str, Any] | None = None,
    prompt_suffix: str | None = None,
) -> ArtifactsInventory:
    """Every filesystem read the section needs. Never raises on an absent or partial run."""
    root = run_dir.resolve()
    meta = dict(run_meta) if run_meta is not None else _read_meta(run_dir)
    if prompt_suffix is None:
        preamble = run_dir / "environment-preamble.txt"
        try:
            prompt_suffix = preamble.read_text(encoding="utf-8") if preamble.is_file() else ""
        except OSError:
            prompt_suffix = ""
    arms_suffix = ""
    try:
        arms_file = run_dir / ARMS_TEXT_FILE
        arms_suffix = arms_file.read_text(encoding="utf-8") if arms_file.is_file() else ""
    except OSError:
        arms_suffix = ""
    if arms_suffix.strip() == (prompt_suffix or "").strip():
        arms_suffix = ""
    rows: list[TrialArtifacts] = []
    for t in sorted(trials, key=lambda t: (_ARM_RANK.get(t.arm, 9), t.arm, t.trial)):
        artifacts: Mapping[str, str] = getattr(t, "artifacts", {}) or {}
        name = artifacts.get("worktree") or artifacts.get("trial_root")
        wt = root / name if name else None
        patch = root / f"diff-{t.arm}-{t.trial}.patch"
        tools_name = artifacts.get("tools")
        aa_run = artifacts.get("aa_run_dir") or None
        art_dir = artifacts.get("artifacts_dir") or None
        rows.append(
            TrialArtifacts(
                arm=t.arm,
                trial=t.trial,
                status=getattr(t, "status", ""),
                worktree_name=name,
                worktree_path=str(wt) if wt is not None else None,
                worktree_state=_worktree_state(wt, artifacts),
                patch_path=str(patch) if patch.is_file() else None,
                patch_bytes=patch.stat().st_size if patch.is_file() else None,
                files_changed=_files_changed(patch) if patch.is_file() else None,
                tools_record_path=(
                    str(root / tools_name) if tools_name and (root / tools_name).is_file() else None
                ),
                tool_usage=dict(getattr(t, "tool_usage", {}) or {}),
                outside_reach=getattr(t, "outside_reach", None),
                aa_run_dir=aa_run,
                artifacts_dir=art_dir,
                documents=_documents(art_dir, aa_run) if t.arm == "x" else (),
            )
        )
    return ArtifactsInventory(
        run_dir=str(root),
        prompt=str(getattr(task, "prompt", "") or ""),
        prompt_suffix=prompt_suffix or "",
        corpus_root=str(meta["corpus_root"]) if meta.get("corpus_root") else None,
        pinned_sha=str(meta["pinned_sha"]) if meta.get("pinned_sha") else None,
        health=health_line(meta),
        mcp_surface=_surface_sentences(meta),
        trials=tuple(rows),
        arms_prompt_suffix=arms_suffix,
    )


def _link(text: str, path: str | None) -> str:
    return f"[{text}]({path})" if path else f"`{text}`"


def tools_table(trials: Sequence[TrialArtifacts]) -> list[str]:
    """`| arm | trial | tools (top 8) | servers | lorekeeper-first | hooks | outside reach |`,
    *not recorded* where absent. *hooks* is how many times an operator hook spoke into an
    agent arm's context - `none` when the arms run hook-free; arm X is in-process and structurally 0.
    *outside reach* is how many calls reached a context outside the trial's worktree -
    the operator's auto-memory, another run's directory, this repository's own tree - which is the
    reading of isolation, as the hooks cell is the reading of the hook settings. `not recorded` for a
    row without the scan and for arm X, which has no transcript to scan; a non-zero count marks
    the trial an `error`, so the status column says so too. The *MCP servers* cell
    carries the status the transcript's `init` event reported beside a count whenever it
    is not `connected` - e.g. `lorekeeper×0 (failed)` - through the same `server_cells` the stderr
    line prints, so the two cannot disagree; a row without the field shows the plain cell."""
    lines = [
        (
            "| arm | trial | tools used (top 8, ×calls) | MCP servers (×calls) "
            "| Lorekeeper first? | hooks | outside reach |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for t in trials:
        if not t.tool_usage:
            lines.append(
                f"| {t.label} | {t.trial} | not recorded | not recorded | not recorded "
                f"| not recorded | {reach_cell(t.outside_reach)} |"
            )
            continue
        usage = ToolUsage.from_dict(t.tool_usage)
        top = sorted(usage.by_tool.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        tools = ", ".join(f"{n}×{c}" for n, c in top) or "none"
        servers = server_cells(usage)
        lines.append(
            f"| {t.label} | {t.trial} | {tools} | {', '.join(servers) or 'none'} "
            f"| {first_cell(usage)} | {hooks_cell(usage)} | {reach_cell(t.outside_reach)} |"
        )
    return lines


def render(inventory: ArtifactsInventory | None, *, prompt: str | None = None) -> list[str]:
    """The section, pure over `inventory`. `None` renders the prompt (if given) and says the
    inventory was not collected - the shape of a render without a run directory."""
    lines = [HEADING, ""]
    lines += ["### The prompt every arm received", ""]
    text = inventory.prompt if inventory is not None else (prompt or "")
    lines += ["```text", text, "```", ""]
    if inventory is not None and inventory.prompt_suffix.strip():
        lines += [
            "The multirepo layout appended this environment preamble to the prompt:",
            "",
            "```text",
            inventory.prompt_suffix.strip(),
            "```",
            "",
        ]
    if inventory is not None and inventory.arms_prompt_suffix.strip():
        lines += [
            ARMS_TEXT_LEAD,
            "",
            "```text",
            inventory.arms_prompt_suffix.strip(),
            "```",
            "",
        ]
    if inventory is None:
        lines += [
            (
                "_Artifact inventory not collected: this report was rendered without a run directory. "
                "A re-render from the run directory produces the code, patch and document links._"
            ),
            "",
        ]
        return lines

    lines += ["### Code and patches, per arm", ""]
    lines += [
        f"Run directory: `{inventory.run_dir}`"
        + (f" · corpus: `{inventory.corpus_root}`" if inventory.corpus_root else "")
        + (f" · pin: `{inventory.pinned_sha}`" if inventory.pinned_sha else ""),
        "",
        "| arm | trial | worktree (the actual code) | state | patch | files changed | tools record |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in inventory.trials:
        wt = (
            _link(f"{t.worktree_name}/", f"{t.worktree_path}/")
            if t.worktree_name
            and t.worktree_path
            and t.worktree_state in ("kept",)
            or (t.worktree_state or "").startswith("reconstructed")
            else (f"`{t.worktree_name}/`" if t.worktree_name else "not recorded")
        )
        patch = (
            _link(Path(t.patch_path).name, t.patch_path) + f" ({t.patch_bytes:,} B)"
            if t.patch_path and t.patch_bytes is not None
            else "not recorded"
        )
        files = str(t.files_changed) if t.files_changed is not None else "not recorded"
        tools = (
            _link(Path(t.tools_record_path).name, t.tools_record_path)
            if t.tools_record_path
            else "not recorded"
        )
        lines.append(
            f"| {t.label} | {t.trial} | {wt} | {t.worktree_state} | {patch} | {files} | {tools} |"
        )
    pin = inventory.pinned_sha or "<pinned-sha>"
    short = pin[:8] if inventory.pinned_sha else pin
    corpus = inventory.corpus_root or "<corpus-root>"
    lines += [
        "",
        (
            "**How to inspect a kept or reconstructed tree.** Each is a registered git worktree of the "
            "corpus, detached at the pin, holding exactly what the arm left (a *reconstructed* one: the "
            "pin plus the patch plus the containers' output - see its `RESTORED.md`):"
        ),
        "",
        "```bash",
        "git -C <tree> status --short          # every path the arm changed or created",
        f"git -C <tree> diff {short}            # the tracked changes against the pin",
        "```",
        "",
        (
            "**How to apply a patch to a fresh tree** (the patch is what scoring read; since "
            "18/09/2026 every section of it is `git apply`-able):"
        ),
        "",
        "```bash",
        f"git -C {corpus} worktree add --detach /tmp/review-<arm>-<n> {pin}",
        "git -C /tmp/review-<arm>-<n> apply --3way <run-dir>/diff-<arm>-<n>.patch",
        "```",
        "",
        (
            "**A patch captured before 18/09/2026** carries new-file sections `git apply` refuses; "
            "rebuild the tree with the harness's own command instead, which normalises them:"
        ),
        "",
        "```bash",
        (
            f"./.venv/bin/python -m autonomous_agent.harness.restore_worktree --run-dir {inventory.run_dir} "
            "--trial <arm>-<n> [--chown /usr/bin/docker]"
        ),
        "```",
        "",
        (
            "A tree marked *removed at teardown* was deleted by the harness (every run until 18/09/2026); "
            "*residue only* is a directory the containers wrote into that the teardown could not remove, "
            "with no source in it - both are what `restore_worktree` rebuilds."
        ),
        "",
    ]

    lines += ["### Arm X's documents, and how to read them", ""]
    x_rows = [t for t in inventory.trials if t.arm == "x"]
    if not x_rows:
        lines += ["_arm X did not run in this execution._", ""]
    for t in x_rows:
        if len(x_rows) > 1:
            lines += [f"**Trial {t.trial}**", ""]
        lines += [
            "The pipeline writes its deliverable to `"
            + (t.artifacts_dir or "<artifacts_dir: not recorded>")
            + "` (the copy a human is handed, beside the two role-to-role handoffs) and its working "
            "record to `"
            + (t.aa_run_dir or "<aa_run_dir: not recorded>")
            + "` (what the next gate read back). Read them in this order:",
            "",
        ]
        explanations = {name: what for name, _, what in ARM_X_DOCUMENTS}
        for name, path, present, size in t.documents:
            link = _link(name, path) if present else f"`{name}` **not present**"
            size_note = f" ({size:,} B)" if present else ""
            lines.append(f"- {link}{size_note} — {explanations[name]}")
        lines.append("")

    lines += ["### Tools and MCP servers used", ""]
    lines += [
        (
            "An observation from each arm's own record (the transcript for arms A and B, `trace.jsonl` "
            "for arm X), never a score. *Lorekeeper first?* is whether the arm's first tool call - for "
            "arm X, every role's first call - reached Lorekeeper, the rule arms B and X carry since "
            "18/09/2026; *n/a (not granted)* is arm A, which was not granted Lorekeeper - nothing "
            "was refused, because nothing was called."
        ),
        "",
    ]
    lines += tools_table(inventory.trials)
    lines.append("")

    lines += ["### Lorekeeper and the MCP surface at run start", ""]
    lines.append(inventory.health)
    if inventory.mcp_surface:
        lines.append("")
        lines.append("MCP servers per arm (`mcp_surface`, from run-meta):")
        lines.append("")
        lines += [f"- {sentence}" for _, sentence in inventory.mcp_surface]
    else:
        lines.append("")
        lines.append("MCP surface per arm: not recorded (a run from before 18/09/2026).")
    lines.append("")
    return lines


def artifacts_section(
    *,
    task: Any,
    run_dir: Path,
    trials: Sequence[Any],
    run_meta: Mapping[str, Any] | None = None,
    prompt_suffix: str | None = None,
) -> list[str]:
    """`render(collect(...))` - for the benchmark's renderer, which reads the run directory anyway."""
    return render(collect(run_dir, task, trials, run_meta=run_meta, prompt_suffix=prompt_suffix))
