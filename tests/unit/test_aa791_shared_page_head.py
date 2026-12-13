"""A Developer child is handed an oversize shared page as its head plus the way to the rest.

A child's `shared_read` returns the first part of a page over `SHARED_PAGE_HEAD_CHARS` - cut
at a heading or a paragraph end - with a closing note naming the page and the `part` to ask for next;
the child's own story page is whole; every other role's `shared_read` returns whole pages; each
part handed is one trace event (`shared_read` / `head`).
"""

from pathlib import Path

from autonomous_agent.ledger import read_trace
from autonomous_agent.roles.factory import child_shared_tools
from autonomous_agent.shared_workspace import (
    SHARED_PAGE_HEAD_CHARS,
    build_shared_tools,
    page_parts,
)


def _page(sections: int = 6) -> str:
    return "# Impacts\n\n" + "".join(
        f"## Section {n}\n\nFirst paragraph of section {n}, " + "word " * 30 + "\n\n"
        f"Second paragraph of section {n}, " + "word " * 30 + "\n\n"
        for n in range(1, sections + 1)
    )


def _read(tools: list[object]) -> object:
    return next(t for t in tools if t.tool_name == "shared_read")  # type: ignore[attr-defined]


def test_oversize_page_is_handed_as_head_and_recorded(tmp_path: Path) -> None:
    root = tmp_path / "shared"
    (root / "design").mkdir(parents=True)
    (root / "stories").mkdir()
    big = _page()
    (root / "design" / "impacts.md").write_text(big, encoding="utf-8")
    (root / "design" / "small.md").write_text("# Small\n\nshort\n", encoding="utf-8")
    (root / "stories" / "S-2.md").write_text(big, encoding="utf-8")
    handed: list[dict[str, object]] = []
    read = _read(
        build_shared_tools(root, head_chars=600, whole=("stories/S-2.md",), on_head=handed.append)
    )

    parts = page_parts(big, 600)
    assert len(parts) > 2 and "".join(parts) == big, "the parts are the page, nothing dropped"
    assert all(len(part) <= 600 for part in parts)
    assert all(part.endswith("\n\n") for part in parts[:-1]), "cut at a paragraph end or a heading"

    head = read("design/impacts.md")
    assert head.startswith(parts[0]) and len(head) < len(big)
    note = head[len(parts[0]) :]
    assert "design/impacts.md" in note and f"part 1 of {len(parts)}" in note and "part=2" in note
    assert f"{len(big)} characters" in note
    assert handed == [
        {
            "path": "design/impacts.md",
            "part": 1,
            "parts": len(parts),
            "chars": len(big),
            "handed_chars": len(parts[0]),
        }
    ]

    # The rest is read on demand, part by part, through the same tool; the last part closes the page.
    second = read("design/impacts.md", part=2)
    assert second.startswith(parts[1]) and "part=3" in second
    last = read("design/impacts.md", part=len(parts))
    assert last.startswith(parts[-1]) and "part=" not in last[len(parts[-1]) :]
    assert read("design/impacts.md", part=len(parts) + 1).startswith("error:")
    assert [e["part"] for e in handed] == [1, 2, len(parts)]

    # Under the bound: whole, no note, no event. The child's own story page: whole at any size.
    assert read("design/small.md") == "# Small\n\nshort\n"
    assert read("stories/S-2.md") == big
    assert len(handed) == 3
    # The whole page stays where every agent's tools read it.
    assert (root / "design" / "impacts.md").read_text(encoding="utf-8") == big


def test_default_tools_read_whole_pages(tmp_path: Path) -> None:
    """Every role but a story child: the page whole, whatever its size."""
    root = tmp_path / "shared"
    root.mkdir()
    big = _page(60)
    assert len(big) > SHARED_PAGE_HEAD_CHARS
    (root / "big.md").write_text(big, encoding="utf-8")
    assert _read(build_shared_tools(root))("big.md") == big


def test_a_page_without_a_break_is_cut_at_the_bound() -> None:
    """One paragraph longer than the bound: cut at a line end, else at the bound - never dropped."""
    lines = "".join(f"| row {n} | " + "x" * 40 + " |\n" for n in range(40))
    parts = page_parts(lines, 500)
    assert "".join(parts) == lines and all(0 < len(p) <= 500 for p in parts)
    assert all(p.endswith("\n") for p in parts)
    solid = "y" * 1300
    assert page_parts(solid, 500) == ["y" * 500, "y" * 500, "y" * 300]
    assert page_parts("short", 500) == ["short"]


def test_child_tools_head_the_shared_pages_and_trace_them(tmp_path: Path) -> None:
    """The factory's wiring: a story child's `shared_read` heads an oversize page under the default
    bound, leaves its own story page whole and writes one `shared_read`/`head` event naming the child.
    """
    run_dir = tmp_path / "run"
    shared = run_dir / "shared"
    (shared / "stories").mkdir(parents=True)
    big = _page(60)
    (shared / "impacts.md").write_text(big, encoding="utf-8")
    (shared / "stories" / "S-3.md").write_text(big, encoding="utf-8")
    ledger = {"run_dir": str(run_dir), "shared": str(shared)}
    run_tools = build_shared_tools(shared)

    tools = child_shared_tools(run_tools, ledger, "S-3")  # type: ignore[arg-type]
    assert [t.tool_name for t in tools] == [t.tool_name for t in run_tools]
    read = _read(tools)
    head = read("impacts.md")
    assert len(head) < len(big) and len(head) <= SHARED_PAGE_HEAD_CHARS + 600
    assert read("stories/S-3.md") == big
    events = [e for e in read_trace(ledger) if e.get("node") == "shared_read"]  # type: ignore[arg-type]
    assert len(events) == 1
    assert events[0]["phase"] == "head" and events[0]["role"] == "developer[S-3]"
    assert events[0]["path"] == "impacts.md" and events[0]["chars"] == len(big)
    assert events[0]["bound"] == SHARED_PAGE_HEAD_CHARS

    # No shared workspace on the ledger, or no shared tools: the list comes back unchanged.
    assert child_shared_tools(run_tools, None, "S-3") is run_tools
    assert child_shared_tools([], ledger, "S-3") == []  # type: ignore[arg-type]
