"""The pure bounding functions: what a role's context keeps of a tool call.

Tool results are the largest share of a role's context growth: a `trace_dependencies` result is a
JSON tree of ~12 lines per node for one component id and one edge label each, and a build log is
hundreds of lines of which a few matter.

One function per shape, and every one is **pure and never raises**: no I/O, no import from the
roles or nodes packages, and an input the function does not understand - prose where JSON was expected, a
JSON shape the tool never returns, text already under its cap, a value that is not a string - comes back
unchanged, the same object. The hook that calls them (`context_hook.py`) runs after a paid tool call, so a
fault here may cost the compaction and nothing else.

- `compact_lorekeeper_result(tool, text)` re-renders the JSON a Lorekeeper read tool returned as one line
  per node or hit and drops the scaffolding around it (`name`, `space_id`, `confidence`, `evidence`,
  `resolved`, `children: []`, the indentation). **Every component id is kept verbatim**, because `traced`,
  `evidence` and `changed` on the Design and the TaskPlan must still copy them. This is why a hook and not
  a conversation manager: summarisation loses ids; compaction loses only JSON.
- `cap_shell_output(text, *, head_lines, tail_lines, max_chars)` keeps the head and the tail of a build
  log with one `… N lines / M chars omitted …` marker between them - what a developer reads of a Maven
  run too. Text that fits both caps is returned unchanged, and the result is never longer than the input.
- `compact_shell_result(text)` is what the hook runs on a shell result, and `cap_shell_output` runs
  inside it. `sandbox_shell` (`strands.vended_tools.shell`) returns
  `{"output": stdout, "error": stderr}` and Strands' `@tool` serialises that dict as one
  `{"text": json.dumps(...)}` block - one physical line with escaped newlines - on which a head/tail
  *line* cap alone would fall to the character cap and cut the JSON string mid-way.
  The function decodes the envelope (anything else is stdout whole), filters a stdout
  that is over the caps *and* holds a level line by level rather than position - `ERROR`, `WARN`,
  `FAIL`, `Exception`, `Error:`, `Traceback`, `Caused by`, stack frames, pytest's `E ` and `>` lines,
  the `Tests run:` / `BUILD ` / `passed` / `failed` summaries, each with `SHELL_CONTEXT_LINES` of
  context; the first `SHELL_MAX_TRACE_FRAMES` frames of each trace; three or more consecutive lines
  of one template collapsed to the first plus ` [×N]`; every other gap `… N lines omitted …` - runs
  `cap_shell_output` on the filtered stdout, keeps stderr whole up to `SHELL_STDERR_MAX_CHARS`, and
  re-encodes the two keys in their order so the model keeps reading the shape it knows. A stdout under
  the caps, or over them without a level line (`cat`, `ls`, `git diff`), is not filtered: head and tail
  of the decoded lines. Never longer than the input; the same object when nothing changed; on any
  exception `cap_shell_output(text)`.
- **No function rewrites a shell command.** The Developer's heredoc bodies - the largest of its own
  outputs - stay in its history as it wrote them. An elision marker in place of a body is imitated
  by the model as a file body, and a note in the model's own tool input reads as tampering with its
  transcript and can end the turn with `stopReason=content_filtered`; prompt caching pays for the
  body, and a filtered turn costs the role.
- `cap_text(text, max_chars)` keeps the head of a document (`get_document`, `search_docs`) with an
  `… M chars omitted …` marker.
- `cap_shared_read(text)` does the same for a `shared_read` result (the shared agents workspace)
  under `SHARED_READ_MAX_CHARS`, with one difference: the bound is on what lands in the
  context, marker included, so a result one character over the cap is cut and marked rather than
  returned whole.

**Constants.** `LOREKEEPER_COMPACT_TOOLS`, `SHELL_TOOLS`, `DOCUMENT_TOOLS` and
`SHARED_READ_TOOLS` name the tool families the hook routes to each function; `SHELL_HEAD_LINES`,
`SHELL_TAIL_LINES`, `SHELL_MAX_CHARS`, `SHELL_CONTEXT_LINES`, `SHELL_MAX_TRACE_FRAMES`,
`SHELL_STDERR_MAX_CHARS`, `DOCUMENT_MAX_CHARS` and `SHARED_READ_MAX_CHARS` are the caps, and
`SUMMARY_MAX_CHARS` bounds the first sentence of a summary on a hit line. The one switch that
exists is `Settings.bound_context`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from autonomous_agent import project_config

#: The Lorekeeper read tools whose JSON is re-rendered one line per node or hit.
LOREKEEPER_COMPACT_TOOLS: tuple[str, ...] = (
    "trace_dependencies",
    "get_component",
    "get_file_components",
    "search_code",
)
#: The shell tools whose result goes through `compact_shell_result` (level lines kept, then the head
#: and tail caps); their command is never rewritten.
SHELL_TOOLS: tuple[str, ...] = ("bash", "sandbox_shell")
#: The Lorekeeper document tools whose text is capped by `cap_text`.
DOCUMENT_TOOLS: tuple[str, ...] = ("get_document", "search_docs")
#: The shared agents workspace's read tool, whose text is capped by `cap_shared_read`.
#: Spelled here rather than imported from `shared_workspace.SHARED_TOOLS[0]` because this module
#: imports nothing of the product's. The
#: other two shared tools are not a family: a listing and a write acknowledgement are short by
#: construction.
SHARED_READ_TOOLS: tuple[str, ...] = ("shared_read",)
#: The blast-radius family: the product's `blast_radius_of` aggregate and the raw Lorekeeper
#: `space_blast_radius` markdown report, both capped like a shared read - the pages under
#: `shared/blast_radius/` stay whole on disk and the aggregate's header names them.
#: Spelled here for the reason `SHARED_READ_TOOLS` is.
BLAST_RADIUS_TOOLS: tuple[str, ...] = ("blast_radius_of", "space_blast_radius")

#: Lines of a shell result kept at the head and at the tail; characters kept in total.
SHELL_HEAD_LINES: int = project_config.default("context.shell_head_lines")
SHELL_TAIL_LINES: int = project_config.default("context.shell_tail_lines")
SHELL_MAX_CHARS: int = project_config.default("context.shell_max_chars")
#: Level-aware shell compaction: lines kept before and after each level line; frames
#: kept of each stack trace before `… N frames omitted …`; characters of stderr kept whole.
SHELL_CONTEXT_LINES: int = project_config.default("context.shell_context_lines")
SHELL_MAX_TRACE_FRAMES: int = project_config.default("context.shell_max_trace_frames")
SHELL_STDERR_MAX_CHARS: int = project_config.default("context.shell_stderr_max_chars")
#: Characters of a document kept.
DOCUMENT_MAX_CHARS: int = project_config.default("context.document_max_chars")
#: Characters of a `shared_read` result kept, marker included. Above the document cap because the
#: pages the roles leave one another - a story, a requirement, a note - are what the tool exists to
#: read whole, and below the size at which one read is a design in itself.
SHARED_READ_MAX_CHARS: int = project_config.default("context.shared_read_max_chars")
#: Characters of a summary's first sentence kept on a hit line.
SUMMARY_MAX_CHARS: int = project_config.default("context.summary_max_chars")

# The first sentence: up to the first `.`, `!` or `?` that ends a word.
_SENTENCE_RE = re.compile(r"(.+?[.!?])(?:\s|$)")


# --- compact_lorekeeper_result -------------------------------------------------------------------


def compact_lorekeeper_result(tool: str, text: str) -> str:
    """Re-render one Lorekeeper read result one line per node or hit, every component id verbatim.

    `tool` may be the MCP name (`trace_dependencies`) or a client-prefixed one
    (`mcp__lorekeeper__trace_dependencies`). A tool outside `LOREKEEPER_COMPACT_TOOLS`, text that is
    not JSON, or JSON in a shape the tool does not return is handed back as the same object.
    """
    try:
        return _compact(tool, text)
    except Exception:  # noqa: BLE001 - see the module docstring; the raw result is the fallback
        return text


def _compact(tool: Any, text: Any) -> Any:
    if not isinstance(tool, str) or not isinstance(text, str):
        return text
    name = tool.rsplit("__", 1)[-1]
    renderer = _RENDERERS.get(name)
    if renderer is None:
        return text
    try:
        data = json.loads(text)
    except ValueError, TypeError:
        return text
    lines = renderer(data)
    if lines is None:
        return text
    return "\n".join(lines)


def _trace_lines(data: Any) -> list[str] | None:
    """`trace_dependencies`: a header, then a depth-first walk of `tree`, one line per node."""
    if not isinstance(data, dict):
        return None
    tree = data.get("tree")
    if not isinstance(tree, dict):
        return None
    nodes: list[str] = []
    counted_nodes = 0
    counted_edges = 0
    stack: list[tuple[Any, int]] = [(tree, 0)]
    while stack:
        node, fallback_depth = stack.pop()
        if not isinstance(node, dict):
            continue
        counted_nodes += 1
        if isinstance(node.get("edge"), dict):
            counted_edges += 1
        depth = node.get("depth")
        depth = depth if isinstance(depth, int) and not isinstance(depth, bool) else fallback_depth
        nodes.append(_node_line(node, depth))
        children = node.get("children")
        if isinstance(children, list):
            stack.extend((child, depth + 1) for child in reversed(children))
    node_count = _count(data.get("node_count"), counted_nodes)
    edge_count = _count(data.get("edge_count"), counted_edges)
    header = [
        f"root: {_text(data.get('root', tree.get('id')))}",
        f"direction: {_text(data.get('direction'))} · nodes {node_count} · edges {edge_count}",
    ]
    if data.get("truncated"):
        header.append("truncated: true")
    for key in ("limits_hit", "unresolved_endpoints"):
        labels = _labels(data.get(key))
        if labels:
            header.append(f"{key}: {', '.join(labels)}")
    return header + nodes


def _node_line(node: dict[str, Any], depth: int) -> str:
    parts = [str(depth), _text(node.get("id"))]
    edge_label = _edge_label(node.get("edge"))
    if edge_label:
        parts.append(edge_label)
    location = _location(node.get("file"), node.get("line"))
    if location:
        parts.append(location)
    if node.get("resolved") is False:
        parts.append("(unresolved)")
    return "  ".join(parts)


def _component_lines(data: Any) -> list[str] | None:
    """`get_component`: the component line, then `callers:` / `callees:` one line each."""
    if not isinstance(data, dict) or "id" not in data:
        return None
    if "callers" not in data and "callees" not in data:
        return None
    lines = [_hit_line(data)]
    for key in ("callers", "callees"):
        entries = data.get(key)
        if not isinstance(entries, list) or not entries:
            lines.append(f"{key}: none")
            continue
        lines.append(f"{key} ({len(entries)}):")
        lines.extend("  " + _edge_line(entry) for entry in entries)
    for key in ("unresolved_callers", "unresolved_callees"):
        labels = _labels(data.get(key))
        if labels:
            lines.append(f"{key}: {', '.join(labels)}")
    return lines


def _edge_line(entry: Any) -> str:
    if not isinstance(entry, dict):
        return _label(entry)
    parts = [_text(entry.get("id"))]
    edge_label = _edge_label(entry)
    if edge_label:
        parts.append(edge_label)
    location = _location(_first(entry, "file", "file_path"), _first(entry, "line", "start_line"))
    if location:
        parts.append(location)
    if entry.get("resolved") is False:
        parts.append("(unresolved)")
    return "  ".join(parts)


def _hit_lines(data: Any) -> list[str] | None:
    """`search_code` / `get_file_components`: a count, one line per hit, `truncated` when set."""
    hits: Any = None
    key = "components"
    if isinstance(data, list):
        hits = data
    elif isinstance(data, dict):
        for key in ("results", "components", "hits", "matches"):
            if isinstance(data.get(key), list):
                hits = data[key]
                break
    if hits is None:
        return None
    lines = [f"{key}: {len(hits)}"]
    lines.extend(_hit_line(hit) if isinstance(hit, dict) else _label(hit) for hit in hits)
    if isinstance(data, dict) and data.get("truncated"):
        lines.append("truncated: true")
    return lines


def _hit_line(hit: dict[str, Any]) -> str:
    """`<id>  <type>  <file>:<line>  <first sentence of the summary, else the signature>`."""
    parts = [_text(hit.get("id"))]
    kind = hit.get("type")
    if kind:
        parts.append(_text(kind))
    location = _location(_first(hit, "file", "file_path"), _first(hit, "line", "start_line"))
    if location:
        parts.append(location)
    summary = hit.get("summary")
    sentence = _first_sentence(summary) if isinstance(summary, str) else ""
    if not sentence and isinstance(hit.get("signature"), str):
        sentence = _first_sentence(hit["signature"])
    if sentence:
        parts.append(sentence)
    return "  ".join(parts)


def _edge_label(edge: Any) -> str:
    if not isinstance(edge, dict) or not edge.get("edge_type"):
        return ""
    label = _text(edge["edge_type"])
    if edge.get("source"):
        label += f"/{_text(edge['source'])}"
    return label


def _location(file: Any, line: Any) -> str:
    has_line = line is not None and line != ""
    if file:
        return f"{_text(file)}:{_text(line)}" if has_line else _text(file)
    return f"line {_text(line)}" if has_line else ""


def _first_sentence(summary: str) -> str:
    flat = " ".join(summary.split())
    match = _SENTENCE_RE.match(flat)
    sentence = match.group(1) if match else flat
    if len(sentence) > SUMMARY_MAX_CHARS:
        sentence = sentence[: SUMMARY_MAX_CHARS - 1] + "…"
    return sentence


def _first(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if mapping.get(key) is not None:
            return mapping[key]
    return None


def _count(declared: Any, counted: int) -> int:
    return declared if isinstance(declared, int) and not isinstance(declared, bool) else counted


def _labels(value: Any) -> list[str]:
    if isinstance(value, list):
        return [_label(item) for item in value]
    if value in (None, "", {}, [], False):
        return []
    return [_label(value)]


def _label(value: Any) -> str:
    """One item of a list the server wrote: its id or name when it has one, else the value itself."""
    if isinstance(value, dict):
        for key in ("id", "name"):
            if value.get(key):
                return _text(value[key])
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    return _text(value)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


_RENDERERS: dict[str, Callable[[Any], list[str] | None]] = {
    "trace_dependencies": _trace_lines,
    "get_component": _component_lines,
    "get_file_components": _hit_lines,
    "search_code": _hit_lines,
}


# --- cap_shell_output ----------------------------------------------------------------------------


def cap_shell_output(
    text: str,
    *,
    head_lines: int = SHELL_HEAD_LINES,
    tail_lines: int = SHELL_TAIL_LINES,
    max_chars: int = SHELL_MAX_CHARS,
) -> str:
    """Keep the head and the tail of a shell result with one `… N lines / M chars omitted …` marker.

    Unchanged when the text fits both caps (at most `head_lines + tail_lines` lines **and** at most
    `max_chars` characters). Over the line cap, the first `head_lines` and the last `tail_lines` lines
    are kept; if what is kept is still over `max_chars`, the head and the tail are cut by characters
    instead (half the budget each). The result is never longer than the input: when the marker would
    not pay for itself the input is returned as it is.
    """
    try:
        return _cap_shell(text, head_lines, tail_lines, max_chars)
    except Exception:  # noqa: BLE001 - see the module docstring; the uncapped text is the fallback
        return text


def _cap_shell(text: Any, head_lines: int, tail_lines: int, max_chars: int) -> Any:
    if not isinstance(text, str):
        return text
    head_lines, tail_lines, max_chars = max(head_lines, 0), max(tail_lines, 0), max(max_chars, 0)
    lines = text.splitlines(keepends=True)
    fits_lines = len(lines) <= head_lines + tail_lines
    if fits_lines and len(text) <= max_chars:
        return text
    if fits_lines:
        head, tail = text, ""
    else:
        head = "".join(lines[:head_lines])
        tail = "".join(lines[len(lines) - tail_lines :]) if tail_lines else ""
    if len(head) + len(tail) > max_chars:
        head_budget = max_chars // 2
        tail_budget = max_chars - head_budget
        head = text[:head_budget]
        tail = text[len(text) - tail_budget :] if tail_budget else ""
    omitted = text[len(head) : len(text) - len(tail)]
    if not omitted:
        return text
    omitted_lines = omitted.count("\n")
    marker = f"… {omitted_lines} lines / {len(omitted)} chars omitted …\n"
    if head and not head.endswith("\n"):
        marker = "\n" + marker
    capped = head + marker + tail
    return capped if len(capped) < len(text) else text


# --- compact_shell_result ------------------------------------------------------------------------

#: A level line: what a developer scrolls a build log to. Upper-case `ERROR` / `FAIL…` / `WARN…` (Maven,
#: Gradle, Go, log4j), `Exception` and a `…Error` class name (JVM, Python, JS), `Error:` and the
#: lower-case `error:` / `warning:` of gcc, clang, rustc and node, `Traceback` and `Caused by`, a stack
#: frame, pytest's `E ` and `>` lines, the summary lines `Tests run:`, `BUILD `, `passed`, `failed`,
#: and (for a Node toolchain) jest's `Tests:` / `Test Suites:` summaries, its `✕` test
#: and `●` failure-header lines, and TAP's `not ok` assertions and `# tests` / `# pass` / `# fail`
#: footer. The elision below stays Surefire's shape only, so jest's green `Tests:` summary is kept.
_SHELL_KEEP_RE = re.compile(
    r"ERROR|FAIL|WARN|Exception|[Ee]rror:|[Ww]arning:|[A-Za-z]+Error\b|Traceback|Caused by"
    r"|Tests run:|BUILD |passed|failed"
    r"|Tests:|Test Suites:|✕|●|^not ok\b|^# (?:tests|pass|fail)\b"
    r'|^\s+at \S.*\(|^\s*File "|^E\s|^>'
)
#: Surefire's per-class line for a green class - `Tests run: 6, Failures: 0, Errors: 0, Skipped: 0,
#: Time elapsed: 0.031 s -- in order.service.OrderServiceTest3` - is a summary of nothing: one per
#: class, crowding the failure into the character cut. Not a level line; the `<<< FAILURE!` line and the aggregate
#: `Tests run: 246, Failures: 1, …` (no `in <class>`) still are.
_GREEN_CLASS_RE = re.compile(r"Tests run: \d+, Failures: 0, Errors: 0, .*\bin\b")
#: A stack frame: a JVM / JS `\tat …(…)` line or a Python `File "…"` line.
_SHELL_FRAME_RE = re.compile(r'^\s+at \S.*\(|^\s*File "')
#: The tokens that vary between lines of one kind, in the order they are replaced by `<*>`: URLs,
#: paths (anything with a slash), hex runs, digit runs. Whitespace runs then collapse to one space.
_TEMPLATE_RES = (
    re.compile(r"\w+://\S+"),
    re.compile(r"\S*/\S+"),
    re.compile(r"\b[0-9a-fA-F]{6,}\b"),
    re.compile(r"\d+"),
)
#: Three or more consecutive lines of one template collapse to the first plus ` [×N]`.
_TEMPLATE_RUN_MIN = 3


def compact_shell_result(text: str) -> str:
    """Bound one shell result by level, not position - the `sandbox_shell` JSON envelope included.

    `text` that is a JSON object with exactly the string keys `output` and `error` (what Strands'
    `@tool` makes of `strands.vended_tools.shell`'s return) is decoded; anything else is stdout whole.
    A stdout over `cap_shell_output`'s caps that holds at least one level line keeps every line
    `_SHELL_KEEP_RE` matches with `SHELL_CONTEXT_LINES` of context on each side, the first
    `SHELL_MAX_TRACE_FRAMES` frames of each stack trace (`… N frames omitted …`), three or more
    consecutive lines of one template as the first plus ` [×N]`, and every other gap as
    `… N lines omitted …` with the real count. `cap_shell_output` then runs on the filtered stdout -
    its line caps apply to lines at last - and, for an envelope, stderr is kept whole up to
    `SHELL_STDERR_MAX_CHARS` (`cap_text`) and the two keys are re-encoded in their order. A stdout
    under the caps, or over them without a level line, is not filtered: `cap_shell_output` on the
    decoded lines. Never longer than the input; the same object when nothing changed; any exception
    falls back to `cap_shell_output(text)`.
    """
    try:
        return _compact_shell_result(text)
    except Exception:  # noqa: BLE001 - see the module docstring; the plain cap is the fallback
        return cap_shell_output(text)


def _compact_shell_result(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    envelope = _decode_envelope(text)
    stdout, stderr = envelope if envelope is not None else (text, None)
    capped = cap_shell_output(_filter_by_level(stdout))
    if stderr is None:
        return capped if len(capped) < len(text) else text
    error = cap_text(stderr, SHELL_STDERR_MAX_CHARS)
    if capped is stdout and error is stderr:
        return text
    encoded = json.dumps({"output": capped, "error": error})
    return encoded if len(encoded) < len(text) else text


def _decode_envelope(text: str) -> tuple[str, str] | None:
    """`(stdout, stderr)` of a `{"output": str, "error": str}` object and nothing else; else `None`."""
    if text[:1] != "{":
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict) or set(data) != {"output", "error"}:
        return None
    output, error = data["output"], data["error"]
    if not isinstance(output, str) or not isinstance(error, str):
        return None
    return output, error


def _filter_by_level(stdout: str) -> str:
    """The level lines with context, traces capped, gaps collapsed - or `stdout` itself when it is
    under the caps or has no level line (then `cap_shell_output` decides, on lines)."""
    if (
        len(stdout.splitlines()) <= SHELL_HEAD_LINES + SHELL_TAIL_LINES
        and len(stdout) <= SHELL_MAX_CHARS
    ):
        return stdout
    trailing = stdout.endswith("\n")
    lines = (stdout[:-1] if trailing else stdout).split("\n")
    level = [_is_level_line(line) for line in lines]
    if not any(level):
        return stdout
    keep = [False] * len(lines)
    for i, hit in enumerate(level):
        if hit:
            low, high = max(0, i - SHELL_CONTEXT_LINES), min(
                len(lines), i + SHELL_CONTEXT_LINES + 1
            )
            keep[low:high] = [True] * (high - low)
    out: list[str] = []
    gap: list[str] = []
    # A trace is a run of frame lines; an indented non-frame line right under a frame - the source
    # line of a Python `File "…"` frame, a JVM `\t... 12 more` - rides with that frame.
    frames = omitted_frames = 0
    under_frame = dropped = False
    for line, kept in zip(lines, keep):
        if not kept:
            if omitted_frames:
                out.append(_frames_marker(omitted_frames))
            frames = omitted_frames = 0
            under_frame = dropped = False
            gap.append(line)
            continue
        if gap:
            out.extend(_render_gap(gap))
            gap = []
        if _SHELL_FRAME_RE.search(line):
            frames += 1
            dropped = frames > SHELL_MAX_TRACE_FRAMES
            under_frame = True
            if dropped:
                omitted_frames += 1
                continue
        elif under_frame and line[:1].isspace():
            under_frame = False
            if dropped:
                continue
        else:
            if omitted_frames:
                out.append(_frames_marker(omitted_frames))
            frames = omitted_frames = 0
            under_frame = dropped = False
        out.append(line)
    if omitted_frames:
        out.append(_frames_marker(omitted_frames))
    if gap:
        out.extend(_render_gap(gap))
    return "\n".join(out) + ("\n" if trailing else "")


def _is_level_line(line: str) -> bool:
    return bool(_SHELL_KEEP_RE.search(line)) and not _GREEN_CLASS_RE.search(line)


def _render_gap(gap: list[str]) -> list[str]:
    """A gap of non-kept lines: each run of `_TEMPLATE_RUN_MIN` or more same-template lines as its first
    line plus ` [×N]`, every other stretch as `… N lines omitted …`."""
    templates = [_template(line) for line in gap]
    out: list[str] = []
    pending = 0
    start = 0
    while start < len(gap):
        end = start + 1
        while end < len(gap) and templates[end] == templates[start]:
            end += 1
        run = end - start
        if run >= _TEMPLATE_RUN_MIN:
            if pending:
                out.append(_lines_marker(pending))
                pending = 0
            out.append(f"{gap[start]} [×{run}]")
        else:
            pending += run
        start = end
    if pending:
        out.append(_lines_marker(pending))
    return out


def _template(line: str) -> str:
    for pattern in _TEMPLATE_RES:
        line = pattern.sub("<*>", line)
    return " ".join(line.split())


def _lines_marker(count: int) -> str:
    return f"… {count} line{'' if count == 1 else 's'} omitted …"


def _frames_marker(count: int) -> str:
    return f"… {count} frame{'' if count == 1 else 's'} omitted …"


# --- cap_text ------------------------------------------------------------------------------------


def cap_text(text: str, max_chars: int = DOCUMENT_MAX_CHARS) -> str:
    """Keep the first `max_chars` characters of a document with an `… M chars omitted …` marker.

    Text under the cap is returned as the same object; the result is never longer than the input.
    """
    try:
        if not isinstance(text, str) or len(text) <= max_chars:
            return text
        head = text[: max(max_chars, 0)]
        marker = f"… {len(text) - len(head)} chars omitted …"
        if head and not head.endswith("\n"):
            marker = "\n" + marker
        capped = head + marker
        return capped if len(capped) < len(text) else text
    except Exception:  # noqa: BLE001 - see the module docstring; the uncapped text is the fallback
        return text


def cap_shared_read(text: str, max_chars: int = SHARED_READ_MAX_CHARS) -> str:
    """Keep the head of a `shared_read` result so that head plus marker fit in `max_chars`.

    `cap_text` with one difference: the bound is on what lands in the context, marker included, so a
    result one character over the cap is cut and marked rather than returned whole (`cap_text` returns
    a document one character over its cap unchanged, because the marker would make it longer). Text
    within the cap is returned as the same object; the result is never longer than `max_chars`.

    The head is shortened by the marker's own length, estimated from the whole text's length so the
    digits of the omitted count can never exceed the estimate - one pass, no fixed point to find.
    """
    try:
        if not isinstance(text, str) or len(text) <= max_chars:
            return text
        reserve = len(_omitted_marker(len(text)))
        return cap_text(text, max(max_chars - reserve, 0))
    except Exception:  # noqa: BLE001 - see the module docstring; the uncapped text is the fallback
        return text


def _omitted_marker(omitted: int) -> str:
    """The marker `cap_text` appends, at its longest: a leading newline and `omitted` characters."""
    return f"\n… {omitted} chars omitted …"
