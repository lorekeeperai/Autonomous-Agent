"""A fake stdio MCP server for the store probe's handshake tests.

Speaks just enough JSON-RPC 2.0 over stdin/stdout to stand in for `python -m lorekeeper.cli serve`
in the store probe's handshake: it answers `initialize` (id 1) and `tools/list` (id 2, the names in
`TOOLS`), ignores notifications, and logs to stderr the way the real server does. `sys.argv[1]`
selects the shape under test:

- `ok` — answers both requests at once; exits 0 at EOF.
- `slow-tools` — answers `initialize` at once and `tools/list` 0.3 s later from a thread, and exits
  the moment stdin hits EOF, whether or not the answer went out. This is the real server's shape
  (`lorekeeper/mcp_server/server.py::serve_stdio` returns when the read stream ends with requests
  still queued): under a `printf … |` pipe the EOF comes first and the list is lost; under the
  handshake stdin stays open until the list is read.
- `exit-before-tools` — answers `initialize`, then exits 0 as soon as it has read `tools/list`,
  without answering it (`the server advertises 0 tools (no tools/list result on
  stdout)`).
- `flaky` — `exit-before-tools` on its first run, `ok` on the second; the run counter lives in the
  file `$FAKE_MCP_STATE` (the test sets it to a path in its temp dir).
- `silent` — answers `initialize`, then reads stdin to EOF without ever answering `tools/list`, and
  exits 0: the handshake's per-read bound trips.
- `hang` — answers nothing and ignores EOF (sleeps until killed): the bound kills the process.

Always spawned by a test, never collected as one.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time

TOOLS = (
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


def _write(message: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(message, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _initialize_result(request_id: object) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": {
            "capabilities": {"experimental": {}, "tools": {"listChanged": False}},
            "instructions": "fake Lorekeeper",
            "protocolVersion": "2024-11-05",
            "serverInfo": {"name": "fake-lorekeeper", "version": "0"},
        },
    }


def _tools_result(request_id: object) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": {
            "tools": [
                {"name": name, "description": "…", "inputSchema": {"type": "object"}}
                for name in TOOLS
            ]
        },
    }


def _mode() -> str:
    mode = sys.argv[1] if len(sys.argv) > 1 else "ok"
    if mode != "flaky":
        return mode
    state = os.environ.get("FAKE_MCP_STATE")
    if not state:
        return "exit-before-tools"
    os.makedirs(os.path.dirname(os.path.abspath(state)), exist_ok=True)
    runs = 0
    if os.path.exists(state):
        with open(state, encoding="utf-8") as fh:
            runs = int(fh.read().strip() or "0")
    with open(state, "w", encoding="utf-8") as fh:
        fh.write(str(runs + 1))
    return "exit-before-tools" if runs == 0 else "ok"


def main() -> int:
    mode = _mode()
    print(f"INFO fake_mcp_server: mode {mode}", file=sys.stderr, flush=True)
    if mode == "hang":
        while True:
            time.sleep(3600)
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        method = message.get("method")
        request_id = message.get("id")
        if method == "initialize":
            _write(_initialize_result(request_id))
        elif method == "tools/list":
            if mode == "ok":
                _write(_tools_result(request_id))
            elif mode == "slow-tools":

                def answer_later(rid: object = request_id) -> None:
                    time.sleep(0.3)
                    _write(_tools_result(rid))

                threading.Thread(target=answer_later, daemon=True).start()
            elif mode == "exit-before-tools":
                print("INFO fake_mcp_server: Transport closed, shutting down", file=sys.stderr)
                return 0
            # `silent`: read on, answer nothing.
    print("INFO fake_mcp_server: Transport closed, shutting down", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
