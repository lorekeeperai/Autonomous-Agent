"""`x.profile.cold_calls`: what a wait over the cache's lifetime costs each
pipeline role, on every run.

A cached prefix lives `CACHE_TTL_S` seconds after its last use. An agent that waits longer than
that on a tool - a build, a test suite, its researchers - writes the whole prefix again on its
next call. `design_reads` lists the design agents' calls that read nothing; this reader
covers every role of the pipeline and prices the rewrite:

* `ttl_s`, `calls`, `cache_write_tokens`, `cost_usd` - over the run: the calls an agent made
  more than `ttl_s` after its previous call ended, the tokens they wrote to the cache and those
  tokens at the cache-write price (`None` when the run names no priced model);
* `roles` - the same per profile role (`ROLES`, the names of `x.profile.roles`: the detail
  agents count under `architect`), each with `tools`: the tool waited on -> calls;
* `rows` - up to `ROWS_MAX`, in the order the run made them: `role` (the agent's label), `group`,
  `call` (its number for that agent), `wait_s`, `tool` and `tool_s` (the agent's longest tool
  result inside the wait when it took at least half of it; `None` otherwise - a role waiting
  for agents of its own, not for a tool), `cache_read_tokens`,
  `cache_write_tokens`, `cost_usd`.

An agent is a label in a container: a second launch under one label starts its own count, and an
agent's first call follows no wait. Reads the events it is given and changes nothing a run does;
imports nothing of the harness. Never raises.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from itertools import pairwise
from typing import Any

Json = dict[str, Any]

#: The provider's default lifetime of a cached prefix, in seconds.
CACHE_TTL_S = 300
ROWS_MAX = 12
#: The profile's roles, as `x.profile.roles` names them.
ROLES: tuple[str, ...] = (
    "test_preflight",
    "business",
    "architect",
    "researchers",
    "developer_children",
    "integration",
)
NO_TIMED_CALLS = "the trace holds no model/call event that carries its usage and its time"
_RESEARCHER = re.compile(r"\[research-[^\]]*\]$")
_SEGMENT = re.compile(r"\[segment-[^\]]*\]$")


def group_of(label: str) -> str | None:
    """The profile role of an agent's label; `None` for a label of no pipeline role."""
    base, _, rest = label.partition("[")
    if _RESEARCHER.search(label):
        return "researchers"
    if base == "business":
        return "business"
    if base.startswith("architect"):
        return "architect" if not rest or _SEGMENT.search(label) else None
    if base == "developer":
        if rest == "integration]":
            return "integration"
        if rest == "test_preflight]":
            return "test_preflight"
        return "developer_children" if rest else None
    return None


def _number(value: Any) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return None


def _count(usage: Mapping[str, Any], key: str) -> int:
    return int(_number(usage.get(key)) or 0)


def cold_calls(
    events: Iterable[Any],
    price: Callable[[Mapping[str, Any]], float | None] | None = None,
    group: Callable[[str], str | None] = group_of,
) -> Json:
    """`x.profile.cold_calls` from a run's trace events; the module docstring lists the keys.
    `price` prices `{"cache_creation_tokens": n}` at the run's model. Never raises."""
    try:
        return _cold_calls(events, price, group)
    except Exception:  # noqa: BLE001 - a figure on a record
        return {"not_applicable": NO_TIMED_CALLS}


def _cold_calls(
    events: Iterable[Any],
    price: Callable[[Mapping[str, Any]], float | None] | None,
    group: Callable[[str], str | None],
) -> Json:
    calls: dict[tuple[str, str], list[Json]] = {}
    tools: dict[tuple[str, str], list[tuple[float, float, str]]] = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        role, at = event.get("role"), _number(event.get("at"))
        if not isinstance(role, str) or at is None:
            continue
        agent = (role, str(event.get("container") or ""))
        took = _number(event.get("elapsed_s")) or 0.0
        if event.get("node") == "model" and event.get("phase") == "call":
            usage = event.get("usage")
            if isinstance(usage, dict) and usage:
                calls.setdefault(agent, []).append({"at": at, "took": took, "usage": usage})
        elif (
            event.get("node") == "tool"
            and event.get("phase") == "result"
            and isinstance(event.get("tool"), str)
        ):
            tools.setdefault(agent, []).append((at, took, event["tool"]))
    if not calls:
        return {"not_applicable": NO_TIMED_CALLS}

    def dollars(tokens: int) -> float | None:
        if price is None:
            return None
        cost = price({"cache_creation_tokens": tokens})
        return round(cost, 4) if isinstance(cost, int | float) else None

    met: list[tuple[float, Json]] = []
    for agent, made in calls.items():
        name = group(agent[0])
        if name is None:
            continue
        made.sort(key=lambda call: call["at"])
        for number, (before, call) in enumerate(pairwise(made), start=2):
            began = call["at"] - call["took"]
            wait = round(max(began - before["at"], 0.0), 1)
            if wait <= CACHE_TTL_S:
                continue
            inside = [
                (took, tool)
                for at, took, tool in tools.get(agent, [])
                if before["at"] <= at <= call["at"]
            ]
            longest = max(inside, default=None)
            if longest is not None and longest[0] * 2 < wait:
                longest = None  # the wait was not that tool's: a pool of other agents, a lock
            written = _count(call["usage"], "cache_write")
            met.append(
                (
                    call["at"],
                    {
                        "role": agent[0],
                        "group": name,
                        "call": number,
                        "wait_s": wait,
                        "tool": longest[1] if longest else None,
                        "tool_s": round(longest[0], 1) if longest else None,
                        "cache_read_tokens": _count(call["usage"], "cache_read"),
                        "cache_write_tokens": written,
                        "cost_usd": dollars(written),
                    },
                )
            )
    rows = [row for _at, row in sorted(met, key=lambda pair: pair[0])]
    roles: Json = {}
    for name in ROLES:
        own = [row for row in rows if row["group"] == name]
        waited: dict[str, int] = {}
        for row in own:
            if row["tool"] is not None:
                waited[row["tool"]] = waited.get(row["tool"], 0) + 1
        tokens = sum(row["cache_write_tokens"] for row in own)
        roles[name] = {
            "calls": len(own),
            "cache_write_tokens": tokens,
            "cost_usd": dollars(tokens),
            "tools": waited,
        }
    total = sum(row["cache_write_tokens"] for row in rows)
    return {
        "ttl_s": CACHE_TTL_S,
        "calls": len(rows),
        "cache_write_tokens": total,
        "cost_usd": dollars(total),
        "roles": roles,
        "rows": rows[:ROWS_MAX],
    }
