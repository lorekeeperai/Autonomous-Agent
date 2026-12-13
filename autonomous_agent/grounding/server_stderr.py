"""The store server's stderr, with one recurring warning counted, not repeated.

The store server logs `Connection pool is full, discarding connection` many times in one run:
it runs each tool call on a
thread of its own against one object-store client whose connection pool holds 10, so a burst of
calls discards the connections past the pool and logs each. Neither the pool nor the threads can
be set from here (no environment variable reaches either), and the warning is harmless - a
discarded connection is reopened.

So the server's stderr is handed a pipe instead of this process's stderr: a reader thread writes
every line through unchanged, except that after the first line carrying `REPEATED_TEXT` the
repeats are counted, and one `summary_line` is written when the server's stderr closes. The run's
dump reads the count from that line (`autonomous_agent.harness.flow_facts.harness_log_counts`).

The pipe is never a reason to lose the server: `filtered_stderr` yields the plain stream when a
pipe or a thread cannot be had, the reader survives a failing write by dropping the line, and the
thread is a daemon the exit of the block waits for at most `JOIN_S`.
"""

from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Iterator
from typing import Any

#: The text of the line that recurs, and the head of the line that sums its repeats.
REPEATED_TEXT = "Connection pool is full"
SUMMARY_TEXT = "store server: connection-pool warnings:"
#: The store server's warning when it cannot embed a query (on the hosted side:
#: the role lacked the embedding model) and searches by substring instead. The first is printed - it
#: carries the cause - the repeats are counted, and `fallback_line` sums the session.
FALLBACK_TEXT = "falling back to substring"
FALLBACK_SUMMARY_TEXT = "store search: substring fallback"
#: How long the end of the block waits for the reader to drain the pipe.
JOIN_S = 2.0


def summary_line(count: int) -> str:
    """The one line that stands for `count` warnings of a server session (the first was printed)."""
    return f"{SUMMARY_TEXT} {count} in this session, 1 printed, {count - 1} counted here"


def fallback_line(count: int) -> str:
    """The one line that says a store-server session searched by substring `count` times."""
    return f"{FALLBACK_SUMMARY_TEXT} {count} times in this session"


class RepeatCounter:
    """Writes lines through to `out`; a line carrying `REPEATED_TEXT` is written once and counted
    after that. `close` writes the summary when anything was held back. Never raises."""

    def __init__(self, out: Any) -> None:
        self.out = out
        self.count = 0
        self.fallbacks = 0
        self._closed = False

    def feed(self, line: str) -> None:
        if REPEATED_TEXT in line:
            self.count += 1
            if self.count > 1:
                return
        if FALLBACK_TEXT in line:
            self.fallbacks += 1
            if self.fallbacks > 1:
                return
        self._write(line)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.count > 1:
            self._write(summary_line(self.count) + "\n")
        if self.fallbacks:
            self._write(fallback_line(self.fallbacks) + "\n")

    def _write(self, text: str) -> None:
        # A stream that cannot be written to loses the line, never the reader.
        with contextlib.suppress(Exception):
            self.out.write(text)
            self.out.flush()


def _drain(read_fd: int, counter: RepeatCounter) -> None:
    try:
        with os.fdopen(read_fd, "r", encoding="utf-8", errors="replace") as lines:
            for line in lines:
                counter.feed(line)
    except Exception:  # noqa: BLE001, S110 - a reader that fails stops reading, nothing more
        pass
    finally:
        counter.close()


@contextlib.contextmanager
def filtered_stderr(out: Any) -> Iterator[Any]:
    """A writable stream with a file descriptor for a child process's stderr; what the child
    writes reaches `out` through a `RepeatCounter`. Yields `out` itself when no pipe can be had."""
    try:
        read_fd, write_fd = os.pipe()
    except OSError:
        yield out
        return
    counter = RepeatCounter(out)
    try:
        writer = os.fdopen(write_fd, "w", encoding="utf-8")
        reader = threading.Thread(
            target=_drain, args=(read_fd, counter), name="store-server-stderr", daemon=True
        )
        reader.start()
    except Exception:  # noqa: BLE001 - no thread, no filter
        for fd in (read_fd, write_fd):
            with contextlib.suppress(OSError):
                os.close(fd)
        yield out
        return
    try:
        yield writer
    finally:
        # This process's copy of the write end: the child's own keeps the pipe open while it runs.
        with contextlib.suppress(Exception):
            writer.close()
        reader.join(JOIN_S)
