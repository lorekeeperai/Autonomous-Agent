"""The shared agents workspace: one `shared/` directory per run, reached through three self-jailed tools.

`shared_read`, `shared_write` and `shared_list` are Strands tools closing over the run's shared root
(`build_shared_tools`). Every path is run-relative (`stories/S-7.md`) and must resolve inside the root;
an escape is refused as text, never raised, so a misaimed call costs the model one turn and nothing
else. `overwrite` is a temporary file plus `os.replace`, so a concurrent reader sees the old file or the
new one and never a torn one; `append` opens with `O_APPEND`, so concurrent appends interleave whole.
Those two properties are what the threaded test at the end measures rather than takes on trust.
"""

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from autonomous_agent.shared_workspace import (
    SHARED_TOOLS,
    SharedPathError,
    build_shared_tools,
    resolve_inside,
)


def _tools(root: Path) -> dict[str, object]:
    tools = build_shared_tools(root)
    by_name = {t.tool_name: t for t in tools}
    assert tuple(by_name) == SHARED_TOOLS == ("shared_read", "shared_write", "shared_list")
    return by_name


def test_round_trip_append_list_and_refusals(tmp_path: Path) -> None:
    """In one pass: write then read round-trips, append appends, list lists with sizes, and the
    three ways out of the root - `..`, an absolute path, a symlink pointing outside - come back as
    `error:` text.

    The nested `stories/S-7.md` is the documented convention (a directory named `<dir>/` holds one
    file per item), so its parents must be created on write rather than demanded up front.
    """
    root = tmp_path / "shared"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("not yours", encoding="utf-8")
    tools = _tools(root)
    read, write, listing = tools["shared_read"], tools["shared_write"], tools["shared_list"]

    assert listing() == "(empty)"

    # Round trip, nested path, parents created.
    assert write("stories/S-7.md", "# Title: S-7\n") == "wrote 13 bytes to stories/S-7.md"
    assert read("stories/S-7.md") == "# Title: S-7\n"
    assert (root / "stories" / "S-7.md").is_file()

    # Overwrite replaces the whole file; append adds to it.
    assert write("stories/S-7.md", "v2\n") == "wrote 3 bytes to stories/S-7.md"
    assert read("stories/S-7.md") == "v2\n"
    assert write("stories/S-7.md", "more\n", mode="append") == "wrote 5 bytes to stories/S-7.md"
    assert read("stories/S-7.md") == "v2\nmore\n"
    # Append to a file that does not exist yet creates it.
    assert write("log.md", "first\n", mode="append") == "wrote 6 bytes to log.md"
    assert read("log.md") == "first\n"

    # The listing: one line per file, relative path and size, sorted; a prefix narrows it.
    lines = listing().splitlines()
    assert lines == ["log.md (6 bytes)", "stories/S-7.md (8 bytes)"]
    assert listing("stories/").splitlines() == ["stories/S-7.md (8 bytes)"]
    assert listing("nothing-here/") == "(empty)"

    # Refusals are text, never a raise, and nothing outside the root is touched or revealed.
    for bad in ("../x", "stories/../../x", str(outside / "secret.md"), "/etc/passwd", ""):
        assert read(bad).startswith("error:"), bad
        assert write(bad, "x").startswith("error:"), bad
    assert (outside / "secret.md").read_text(encoding="utf-8") == "not yours"
    assert not (tmp_path / "x").exists()

    # A symlink inside the root that resolves outside is an escape too.
    (root / "link.md").symlink_to(outside / "secret.md")
    assert read("link.md").startswith("error:")
    assert write("link.md", "x").startswith("error:")
    assert (outside / "secret.md").read_text(encoding="utf-8") == "not yours"
    (root / "dirlink").symlink_to(outside, target_is_directory=True)
    assert write("dirlink/new.md", "x").startswith("error:")
    assert not (outside / "new.md").exists()

    # A missing file, a directory and an unknown mode are errors in text as well.
    assert read("stories/S-8.md").startswith("error:")
    assert read("stories").startswith("error:")
    assert write("stories/S-7.md", "x", mode="truncate").startswith("error:")
    assert read("stories/S-7.md") == "v2\nmore\n"


def test_resolve_inside_is_the_jail(tmp_path: Path) -> None:
    """The one function the three tools share: a run-relative path resolved inside the root, or
    `SharedPathError` naming why - which the tools turn into the `error:` text above."""
    root = tmp_path / "shared"
    root.mkdir()
    assert resolve_inside(root, "stories/S-7.md") == (root / "stories" / "S-7.md").resolve()
    assert resolve_inside(root, "./a/./b.md") == (root / "a" / "b.md").resolve()
    for bad in ("../x", "a/../../x", "/abs", "", "   "):
        with pytest.raises(SharedPathError):
            resolve_inside(root, bad)
    assert issubclass(SharedPathError, ValueError)


def test_the_tool_descriptions_say_what_the_model_needs(tmp_path: Path) -> None:
    """The docstrings are the tool descriptions Strands advertises, so they are asserted like an
    interface: run-relative paths with the `stories/S-7.md` example, the `<dir>/` convention, and
    the two write modes."""
    tools = _tools(tmp_path)
    descriptions = {name: t.tool_spec["description"] for name, t in tools.items()}
    for text in descriptions.values():
        assert "run-relative" in text
    assert "stories/S-7.md" in descriptions["shared_read"]
    assert "one file per item" in descriptions["shared_write"]
    assert "overwrite" in descriptions["shared_write"] and "append" in descriptions["shared_write"]
    schema = tools["shared_write"].tool_spec["inputSchema"]["json"]
    assert schema["required"] == ["path", "content"]
    assert schema["properties"]["mode"]["type"] == "string"
    assert tools["shared_list"].tool_spec["inputSchema"]["json"].get("required", []) == []


def test_concurrent_appends_and_overwrites_keep_files_whole(tmp_path: Path) -> None:
    """16 threads x 100 appends leave exactly 1,600 whole lines, and concurrent overwrites of one
    file leave a whole file: a reader in flight sees one writer's content or another's, never a mix,
    and nothing but the file remains (no temporary file leaks into the listing)."""
    root = tmp_path / "shared"
    root.mkdir()
    tools = _tools(root)
    read, write, listing = tools["shared_read"], tools["shared_write"], tools["shared_list"]
    threads, appends = 16, 100
    barrier = threading.Barrier(threads)

    def appender(n: int) -> None:
        barrier.wait()
        for i in range(appends):
            result = write("log.md", f"thread {n:02d} line {i:03d}\n", mode="append")
            assert result.startswith("wrote ")

    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(appender, range(threads)))

    lines = read("log.md").splitlines()
    assert len(lines) == threads * appends == 1_600
    assert set(lines) == {
        f"thread {n:02d} line {i:03d}" for n in range(threads) for i in range(appends)
    }

    # Concurrent overwrites: every observed content is one whole payload.
    payloads = {n: f"writer {n}\n" * 2_000 for n in range(8)}
    seen: list[str] = []
    stop = threading.Event()

    def overwriter(n: int) -> None:
        for _ in range(25):
            assert write("state.md", payloads[n]).startswith("wrote ")

    def reader() -> None:
        while not stop.is_set():
            text = read("state.md")
            if not text.startswith("error:"):
                seen.append(text)

    write("state.md", payloads[0])
    watcher = threading.Thread(target=reader)
    watcher.start()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(overwriter, range(8)))
    stop.set()
    watcher.join()

    assert seen, "the reader never observed the file"
    assert set(seen) <= set(payloads.values()), "a torn read: neither the old file nor the new one"
    assert read("state.md") in payloads.values()
    assert [line.split(" (")[0] for line in listing().splitlines()] == ["log.md", "state.md"]
    assert not [p for p in os.listdir(root) if p.endswith(".tmp")]
