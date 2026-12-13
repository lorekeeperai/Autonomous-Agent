"""A stdio MCP server that forwards to a hosted MCP server, signing every request with SigV4.

The file is self-contained - the standard library and `botocore` - so it runs as a module where
the package is installed and as a plain file anywhere else:

    python hosted_mcp_bridge.py --url URL [--name NAME] [--region R] [--service S]
           [--tool-prefix P]... [--tool NAME]... [--profile-env VAR]
           [--action A --resource ARN] [--timeout SECONDS]

It reads newline-delimited JSON-RPC on stdin, POSTs each message to the URL and writes each answer
on stdout. Tool names are shown without the listed prefixes and mapped back on a call. A request
that fails is answered with a JSON-RPC error that names the cause and the fix.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import IO, Any

import botocore.session
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.exceptions import BotoCoreError

DEFAULT_SERVICE = "bedrock-agentcore"
DEFAULT_TIMEOUT = 300.0
PROTOCOL_VERSION = "2025-06-18"
CLIENT_NAME = "hosted-mcp-bridge"
#: JSON-RPC codes: a failed request, a refused parameter, a line that is not JSON.
SERVER_ERROR = -32000
INVALID_PARAMS = -32602
PARSE_ERROR = -32700
WORKERS = 8
#: Handled in arrival order, before anything runs on the pool.
ORDERED_METHODS = frozenset({"initialize", "notifications/initialized"})
REGION_IN_HOST = re.compile(r"\.([a-z]{2}(?:-[a-z]+)+-\d+)\.amazonaws\.com(?:\.cn)?$")
EXCERPT = 300

Message = dict[str, Any]


class BridgeError(Exception):
    """A request the hosted server did not answer; `status` is the HTTP status when there is one."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


def region_of(url: str) -> str:
    """The AWS region in the URL's host; empty when the host names none."""
    host = urllib.parse.urlsplit(url).hostname or ""
    found = REGION_IN_HOST.search(host)
    return found.group(1) if found else ""


def split_prefix(name: str, prefixes: Iterable[str]) -> tuple[str, str]:
    """`(prefix, bare name)`; the longest listed prefix the name starts with, else none."""
    matching = [prefix for prefix in prefixes if prefix and name.startswith(prefix)]
    if not matching:
        return "", name
    prefix = max(matching, key=len)
    return prefix, name[len(prefix) :]


def strip_prefix(name: str, prefixes: Iterable[str]) -> str:
    """The tool name without the listed prefix it carries."""
    return split_prefix(name, prefixes)[1]


def credentials_of(profile: str | None) -> Any:
    """The credentials of this process, of `profile` when given; `None` when there are none."""
    try:
        return botocore.session.Session(profile=profile).get_credentials()
    except BotoCoreError as error:
        raise BridgeError(f"no AWS credentials were found: {error}") from error


def error_message(
    identifier: Any, text: str, status: int | None = None, code: int = SERVER_ERROR
) -> Message:
    error: Message = {"code": code, "message": text}
    if status is not None:
        error["data"] = {"status": status}
    return {"jsonrpc": "2.0", "id": identifier, "error": error}


def is_request(message: Message) -> bool:
    return "method" in message and message.get("id") is not None


class Bridge:
    """One hosted MCP server: `handle` forwards a message and returns what goes back.

    `credentials` is a botocore credentials object, a callable that returns one (or `None`), or
    nothing: the credentials of the process. `opener` is a `urllib.request.OpenerDirector`.
    `name`, `action` and `resource` only word the error messages.
    """

    def __init__(
        self,
        url: str,
        *,
        region: str = "",
        service: str = DEFAULT_SERVICE,
        prefixes: Iterable[str] = (),
        allowed: Iterable[str] = (),
        credentials: Any = None,
        opener: urllib.request.OpenerDirector | None = None,
        name: str = "",
        action: str = "",
        resource: str = "",
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.url = url
        self.region = (
            region
            or region_of(url)
            or os.environ.get("AWS_REGION", "")
            or os.environ.get("AWS_DEFAULT_REGION", "")
        )
        self.service = service or DEFAULT_SERVICE
        self.prefixes = tuple(prefixes)
        self.allowed = frozenset(allowed)
        self.name = name
        self.action = action
        self.resource = resource
        self.timeout = timeout
        self.host = urllib.parse.urlsplit(url).hostname or url
        self._send = (opener or urllib.request.build_opener()).open
        self._credentials = credentials
        self._resolved = credentials is not None and not callable(credentials)
        self._session_id = ""
        self._protocol_version = ""
        self._names: dict[str, str] | None = None
        self._state = threading.Lock()
        self._listing = threading.Lock()

    @property
    def table(self) -> str:
        return f"[mcp_servers.{self.name or '<name>'}]"

    @property
    def label(self) -> str:
        return f"hosted MCP server {self.name!r}" if self.name else "the hosted MCP server"

    def handle(self, message: Message) -> list[Message]:
        """The messages to write back for one client message; a failure of a request is one of
        them, a failure of anything else is a line on stderr."""
        try:
            return self._forward(message)
        except BridgeError as error:
            text, status = error.message, error.status
        except Exception as error:  # noqa: BLE001 - an unanswered request hangs the client
            text, status = f"{self.label}: {type(error).__name__}: {error}", None
        if is_request(message):
            return [error_message(message["id"], text, status)]
        what = message.get("method") or "a response"
        print(f"hosted_mcp_bridge: {what} was not delivered: {text}", file=sys.stderr, flush=True)
        return []

    def _forward(self, message: Message) -> list[Message]:
        method = message.get("method")
        requested = is_request(message)
        if requested and method == "tools/call":
            refusal = self._refusal(message)
            if refusal is not None:
                return [refusal]
            message = self._mapped_call(message)
        answers = self._post(message, awaited=message["id"] if requested else None)
        if not requested:
            return answers
        if method == "initialize":
            self._remember_protocol(message["id"], answers)
        elif method == "tools/list":
            fresh = not (message.get("params") or {}).get("cursor")
            return [self._listed(answer, message["id"], fresh) for answer in answers]
        return answers

    def _remember_protocol(self, identifier: Any, answers: list[Message]) -> None:
        for answer in answers:
            result = answer.get("result")
            if answer.get("id") == identifier and isinstance(result, dict):
                version = result.get("protocolVersion")
                if isinstance(version, str):
                    with self._state:
                        self._protocol_version = version

    def _listed(self, answer: Message, identifier: Any, fresh: bool) -> Message:
        """A `tools/list` answer with bare names, the allow-list applied; a clash is an error."""
        result = answer.get("result")
        if answer.get("id") != identifier or not isinstance(result, dict):
            return answer
        tools = result.get("tools")
        if not isinstance(tools, list):
            return answer
        with self._state:
            names = {} if fresh or self._names is None else dict(self._names)
        prefix_of: dict[str, str] = {
            bare: split_prefix(full, self.prefixes)[0] for bare, full in names.items()
        }
        shown: list[Any] = []
        for entry in tools:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                shown.append(entry)
                continue
            prefix, bare = split_prefix(entry["name"], self.prefixes)
            if names.get(bare, entry["name"]) != entry["name"]:
                first, second = (repr(p) if p else "no prefix" for p in (prefix_of[bare], prefix))
                return error_message(
                    identifier,
                    f"{self.label} serves the tool {bare!r} under two listed prefixes "
                    f"({first} and {second}): keep one of them in `tool_prefixes` of {self.table}",
                )
            names[bare] = entry["name"]
            prefix_of[bare] = prefix
            if not self.allowed or bare in self.allowed:
                shown.append({**entry, "name": bare})
        with self._state:
            self._names = names
        return {**answer, "result": {**result, "tools": shown}}

    def _known_names(self) -> dict[str, str]:
        """Bare name → the server's name, listing every page first when nothing was listed."""
        with self._listing:
            if self._names is None:
                for _ in self.list_tools():
                    pass
            with self._state:
                return dict(self._names or {})

    def list_tools(self) -> Iterator[str]:
        """The bare names the server lists, through every page."""
        cursor: str | None = None
        serial = 0
        while True:
            serial += 1
            identifier = f"{CLIENT_NAME}-list-{serial}"
            request: Message = {"jsonrpc": "2.0", "id": identifier, "method": "tools/list"}
            if cursor:
                request["params"] = {"cursor": cursor}
            result = answer_of(self._forward(request), identifier)
            for entry in result.get("tools") or []:
                yield entry["name"]
            cursor = result.get("nextCursor")
            if not cursor:
                return

    def _refusal(self, message: Message) -> Message | None:
        name = (message.get("params") or {}).get("name")
        if self.allowed and isinstance(name, str) and name not in self.allowed:
            return error_message(
                message["id"],
                f"the tool {name!r} is not among the tools granted on {self.label}: "
                f"add it to `tools` of {self.table}",
                code=INVALID_PARAMS,
            )
        return None

    def _mapped_call(self, message: Message) -> Message:
        params = message.get("params")
        if not isinstance(params, dict) or not isinstance(params.get("name"), str):
            return message
        name = params["name"]
        return {**message, "params": {**params, "name": self._known_names().get(name, name)}}

    def _frozen_credentials(self) -> Any:
        with self._state:
            if not self._resolved:
                resolve: Callable[[], Any] = self._credentials or (lambda: credentials_of(None))
                self._credentials = resolve()
                self._resolved = True
            credentials = self._credentials
        if credentials is None:
            raise BridgeError(
                f"no AWS credentials were found to sign the requests to {self.label}: the bridge "
                "signs with the credentials of its own process (environment, profile, container "
                "or instance role)"
            )
        freeze = getattr(credentials, "get_frozen_credentials", None)
        return freeze() if callable(freeze) else credentials

    def _signed(self, body: bytes) -> urllib.request.Request:
        if not self.region:
            raise BridgeError(
                f"no region to sign the requests to {self.label}: set `region` in {self.table}"
            )
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        with self._state:
            if self._session_id:
                headers["Mcp-Session-Id"] = self._session_id
            if self._protocol_version:
                headers["MCP-Protocol-Version"] = self._protocol_version
        signed = AWSRequest(method="POST", url=self.url, data=body, headers=headers)
        SigV4Auth(self._frozen_credentials(), self.service, self.region).add_auth(signed)
        return urllib.request.Request(
            self.url, data=body, headers=dict(signed.headers.items()), method="POST"
        )

    def _post(self, message: Message, awaited: Any) -> list[Message]:
        """The server's answers to one message; an event stream is read up to the answer to
        `awaited`, or to its end."""
        request = self._signed(json.dumps(message, ensure_ascii=False).encode("utf-8"))
        try:
            with self._send(request, timeout=self.timeout) as response:
                session_id = response.headers.get("Mcp-Session-Id")
                if session_id:
                    with self._state:
                        self._session_id = session_id
                if response.status in (202, 204):
                    return []
                content_type = (response.headers.get("Content-Type") or "").lower()
                if content_type.startswith("text/event-stream"):
                    return self._events(response, awaited)
                return self._messages(response.read())
        except urllib.error.HTTPError as error:
            return self._refused(error)
        except (urllib.error.URLError, OSError) as error:
            reason = getattr(error, "reason", None) or error
            raise BridgeError(
                f"{self.label} cannot be reached at {self.host} ({reason}): the caller needs a "
                f"VPC endpoint or NAT egress to {self.host}"
            ) from error

    def _refused(self, error: urllib.error.HTTPError) -> list[Message]:
        status = error.code
        body = error.read() or b""
        said = " ".join(body.decode("utf-8", "replace").split())[:EXCERPT]
        detail = f" The server said: {said}" if said else ""
        if status in (401, 403):
            grant = (
                f"{self.action or 'the invoke action'} on {self.resource or 'the server'}"
                " to the calling identity"
            )
            raise BridgeError(
                f"{self.label} refused the caller (HTTP {status}): grant {grant}; "
                f"`autonomous-agent mcp-access` prints the statement and applies it to the "
                f"deployed roles.{detail}",
                status,
            )
        if status == 404:
            raise BridgeError(
                f"{self.label} was not found at {self.url} (HTTP 404): correct the `url` key "
                f"of {self.table}.{detail}",
                status,
            )
        try:
            answers = self._messages(body)
        except BridgeError:
            answers = []
        if answers and all("jsonrpc" in answer for answer in answers):
            return answers
        raise BridgeError(f"{self.label} answered HTTP {status}.{detail}", status)

    def _messages(self, body: bytes) -> list[Message]:
        """The JSON-RPC messages of a JSON body: one object or a batch."""
        if not body.strip():
            return []
        try:
            parsed = json.loads(body)
        except ValueError as error:
            said = " ".join(body.decode("utf-8", "replace").split())[:EXCERPT]
            raise BridgeError(
                f"{self.label} answered something that is not JSON: {said}"
            ) from error
        batch = parsed if isinstance(parsed, list) else [parsed]
        return [entry for entry in batch if isinstance(entry, dict)]

    def _events(self, response: IO[bytes], awaited: Any) -> list[Message]:
        found: list[Message] = []
        data: list[str] = []

        def close_event() -> bool:
            if data:
                found.extend(self._messages("\n".join(data).encode("utf-8")))
                data.clear()
            return awaited is not None and any(
                entry.get("id") == awaited and "method" not in entry for entry in found
            )

        for raw in response:
            line = raw.decode("utf-8").rstrip("\r\n")
            if not line:
                if close_event():
                    return found
            elif line.startswith("data:"):
                data.append(line[5:].removeprefix(" "))
        close_event()
        return found


def answer_of(answers: list[Message], identifier: Any) -> Message:
    """The result of the answer to `identifier`; its error, or its absence, is a `BridgeError`."""
    for answer in answers:
        if answer.get("id") != identifier or "method" in answer:
            continue
        error = answer.get("error")
        if isinstance(error, dict):
            data = error.get("data")
            status = data.get("status") if isinstance(data, dict) else None
            raise BridgeError(str(error.get("message", "")), status)
        result = answer.get("result")
        return result if isinstance(result, dict) else {}
    raise BridgeError("the hosted MCP server gave no answer to the request")


def probe(bridge: Bridge) -> list[str]:
    """Initialize the server and list its tools: the bare names it grants."""
    initialize: Message = {
        "jsonrpc": "2.0",
        "id": f"{CLIENT_NAME}-initialize",
        "method": "initialize",
        "params": {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": CLIENT_NAME, "version": "1"},
        },
    }
    answer_of(bridge.handle(initialize), initialize["id"])
    bridge.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
    try:
        names = list(bridge.list_tools())
    except BridgeError:
        raise
    except Exception as error:
        raise BridgeError(f"{bridge.label}: {type(error).__name__}: {error}") from error
    return [name for name in names if not bridge.allowed or name in bridge.allowed]


def serve(bridge: Bridge, stdin: IO[bytes], stdout: IO[bytes]) -> int:
    """Forward every line of `stdin` until its end; 0 once every answer is written."""
    writing = threading.Lock()

    def write(answers: list[Message]) -> None:
        with writing:
            for answer in answers:
                line = json.dumps(answer, ensure_ascii=False, separators=(",", ":"))
                stdout.write(line.encode("utf-8") + b"\n")
            stdout.flush()

    def forward(message: Message) -> None:
        write(bridge.handle(message))

    with ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="bridge") as pool:
        for raw in stdin:
            if not raw.strip():
                continue
            try:
                parsed = json.loads(raw)
            except ValueError as error:
                write([error_message(None, f"not a JSON-RPC message: {error}", code=PARSE_ERROR)])
                continue
            for message in parsed if isinstance(parsed, list) else [parsed]:
                if not isinstance(message, dict):
                    continue
                if message.get("method") in ORDERED_METHODS:
                    forward(message)
                else:
                    pool.submit(forward, message)
    return 0


def parser() -> argparse.ArgumentParser:
    made = argparse.ArgumentParser(
        prog="hosted_mcp_bridge",
        description="Serve a hosted MCP server over stdio, signing every request with SigV4.",
    )
    made.add_argument("--url", required=True, help="the hosted server's streamable HTTP URL")
    made.add_argument("--name", default="", help="the server's name in [mcp_servers.<name>]")
    made.add_argument("--region", default="", help="signing region (default: the URL's)")
    made.add_argument("--service", default=DEFAULT_SERVICE, help="signing service name")
    made.add_argument(
        "--tool-prefix",
        action="append",
        default=[],
        dest="prefixes",
        metavar="PREFIX",
        help="a prefix the server puts on tool names; removed from every name shown",
    )
    made.add_argument(
        "--tool",
        action="append",
        default=[],
        dest="allowed",
        metavar="NAME",
        help="a bare tool name to grant; every tool when none is given",
    )
    made.add_argument(
        "--profile-env",
        default="",
        metavar="VAR",
        help="the environment variable that names the AWS profile to sign with, when set",
    )
    made.add_argument("--action", default="", help="the IAM action a refusal names")
    made.add_argument("--resource", default="", help="the resource ARN a refusal names")
    made.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="seconds per request")
    return made


def main(argv: Sequence[str] | None = None) -> int:
    options = parser().parse_args(argv)
    profile = os.environ.get(options.profile_env) or None if options.profile_env else None
    bridge = Bridge(
        options.url,
        region=options.region,
        service=options.service,
        prefixes=options.prefixes,
        allowed=options.allowed,
        credentials=lambda: credentials_of(profile),
        name=options.name,
        action=options.action,
        resource=options.resource,
        timeout=options.timeout,
    )
    return serve(bridge, sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    sys.exit(main())
