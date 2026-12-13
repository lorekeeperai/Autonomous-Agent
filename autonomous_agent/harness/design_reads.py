"""`x.profile.design.reads`: what the design stage reads, per call.

`flow_facts.design_profile` adds a phase's calls up; these are the figures per call or per agent:

* `per_call` - per phase of the profile: `calls`, `cache_read_tokens_per_call` and
  `cost_usd_per_call` (`None` where the phase is not priced). A call made with the research
  digests in the role's context reads two to eight times the cached tokens of one made before.
* `segments` - the detail agents: `agents`, `model_calls`, `model_calls_per_agent`, `tool_calls`
  by kind (`shell`, `store`, `shared`, `files`; an answer is not a read) and
  `shell_calls_per_agent` / `store_calls_per_agent`.
* `repeats` - exact repeats among the detail agents' reads, a repeat being the same tool with the
  same recorded arguments and the same result size: `within_agent` (an agent that read what it
  already held), `across_agents` (a read another detail agent also made: each holds its own
  conversation, so each copy is that agent's only one) and `held_by_role` (a read the design role
  itself had made). Each `{calls, result_chars, by_tool}`.
* `first_calls.segment` - the detail agents' first calls: `agents`, how many read any cached
  token (`read_some`), `cache_read_tokens`, `cache_write_tokens`.
* `cold_calls` - every call of a design agent, its first aside, that read no cached token:
  `calls`, `cache_write_tokens`, `over_ttl` (the wait before it was over `ttl_s`, the cache's
  lifetime) and up to `COLD_ROWS_MAX` `rows` - `role`, `call` (its number for that agent),
  `wait_s`, `previous_request_tokens`, `cache_write_tokens`, `previous_output_tool` and
  `output_tool` (a call that asks for another output tool than the one before sends another
  tools list, and the tools list is the head of what is cached).

Reads the events it is given; imports nothing of the harness. Never raises.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from itertools import pairwise
from typing import Any

Json = dict[str, Any]

#: The provider's default lifetime of a cached prefix, in seconds.
CACHE_TTL_S = 300
COLD_ROWS_MAX = 12
NO_DESIGN_USAGE = "the trace holds no model/call event of a design role that carries its usage"
_DESIGN_BASE = "architect"
_SEGMENT = re.compile(r"\[segment-[^\]]*\]$")
_OUTPUT_TOOL = re.compile(r"^[A-Z][A-Za-z]+$")
_SHELL = frozenset({"bash", "shell", "sandbox_shell"})
_FILES = frozenset({"file_editor", "sandbox_file_editor"})
_REQUEST_KEYS = ("input", "cache_read", "cache_write")


def _kind(tool: str) -> str | None:
    if _OUTPUT_TOOL.match(tool):
        return None
    if tool in _SHELL:
        return "shell"
    if tool in _FILES:
        return "files"
    return "shared" if tool.startswith("shared_") else "store"


def _count(usage: Mapping[str, Any], key: str) -> int:
    value = usage.get(key)
    return int(value) if isinstance(value, int | float) and not isinstance(value, bool) else 0


def _repeat() -> Json:
    return {"calls": 0, "result_chars": 0, "by_tool": {}}


def _add(into: Json, tool: str, chars: int, times: int = 1) -> None:
    into["calls"] += times
    into["result_chars"] += chars * times
    into["by_tool"][tool] = into["by_tool"].get(tool, 0) + times


def _per_call(phases: Mapping[str, Any] | None) -> Json:
    out: Json = {}
    for name, figures in (phases or {}).items():
        if not isinstance(figures, Mapping) or not figures.get("calls"):
            continue
        calls, cost = int(figures["calls"]), figures.get("cost_usd")
        out[str(name)] = {
            "calls": calls,
            "cache_read_tokens_per_call": round(_count(figures, "cache_read_tokens") / calls),
            "cost_usd_per_call": (
                round(cost / calls, 4) if isinstance(cost, int | float) else None
            ),
        }
    return out


def reads(events: Iterable[Any], phases: Mapping[str, Any] | None = None) -> Json:
    """`x.profile.design.reads` from a run's trace events (each read once) and the profile's
    `phases`; the module docstring lists the keys. `not_applicable` without a design role's call
    that carries its usage. Never raises."""
    try:
        return _reads(events, phases)
    except Exception:  # noqa: BLE001 - a figure on a record
        return {"not_applicable": NO_DESIGN_USAGE}


def _reads(events: Iterable[Any], phases: Mapping[str, Any] | None) -> Json:
    calls: dict[str, list[Json]] = {}  # per agent: its calls, each with the output tool it emitted
    attempts: dict[tuple[str, Any], Any] = {}
    read_by: dict[str, list[tuple[str, str, int]]] = {}
    by_kind = {"shell": 0, "store": 0, "shared": 0, "files": 0}
    for event in events:
        if not isinstance(event, dict):
            continue
        role, node, phase = event.get("role"), event.get("node"), event.get("phase")
        if not isinstance(role, str) or not role.split("[", 1)[0].startswith(_DESIGN_BASE):
            continue
        segment = bool(_SEGMENT.search(role))
        if "[" in role and not segment:
            continue  # a researcher: its reads are its own question's
        if node == "model" and phase == "call":
            usage = event.get("usage")
            if isinstance(usage, dict) and usage:
                calls.setdefault(role, []).append({"event": event, "usage": usage, "tool": None})
        elif node == "tool" and isinstance(event.get("tool"), str):
            tool = event["tool"]
            if phase == "attempt":
                attempts[(role, event.get("seq"))] = event.get("args")
                if _OUTPUT_TOOL.match(tool) and calls.get(role):
                    calls[role][-1]["tool"] = tool
            elif phase == "result" and event.get("ok") is not False:
                kind = _kind(tool)
                if kind is None:
                    continue
                args = json.dumps(attempts.get((role, event.get("seq"))), sort_keys=True)
                read_by.setdefault(role, []).append((tool, args, _count(event, "chars")))
                if segment:
                    by_kind[kind] += 1
    if not calls:
        return {"not_applicable": NO_DESIGN_USAGE}

    segments = [role for role in calls if _SEGMENT.search(role)]
    agents = len(segments)
    model_calls = sum(len(calls[role]) for role in segments)
    within, across, held = _repeat(), _repeat(), _repeat()
    role_reads = {
        key for role, keys in read_by.items() if not _SEGMENT.search(role) for key in keys
    }
    seen: dict[tuple[str, str, int], int] = {}
    for role, keys in read_by.items():
        if not _SEGMENT.search(role):
            continue
        own: dict[tuple[str, str, int], int] = {}
        for key in keys:
            own[key] = own.get(key, 0) + 1
        for key, times in own.items():
            if times > 1:
                _add(within, key[0], key[2], times - 1)
            if key in role_reads:
                _add(held, key[0], key[2])
            seen[key] = seen.get(key, 0) + 1
    for key, times in seen.items():
        if times > 1:
            _add(across, key[0], key[2], times - 1)

    first = {"agents": agents, "read_some": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
    met: list[tuple[float, Json]] = []  # in the order the run made them
    for role, made in calls.items():
        if _SEGMENT.search(role):
            usage = made[0]["usage"]
            first["read_some"] += 1 if _count(usage, "cache_read") else 0
            first["cache_read_tokens"] += _count(usage, "cache_read")
            first["cache_write_tokens"] += _count(usage, "cache_write")
        for number, (before, call) in enumerate(pairwise(made), start=2):
            if _count(call["usage"], "cache_read"):
                continue
            event, earlier = call["event"], before["event"]
            wait: Any = None
            if isinstance(event.get("at"), int | float) and isinstance(
                earlier.get("at"), int | float
            ):
                took = event.get("elapsed_s")
                took = took if isinstance(took, int | float) else 0.0
                wait = round(max(event["at"] - took - earlier["at"], 0.0), 1)
            stamp = event.get("at")
            met.append(
                (
                    float(stamp) if isinstance(stamp, int | float) else 0.0,
                    {
                        "role": role,
                        "call": number,
                        "wait_s": wait,
                        "previous_request_tokens": sum(
                            _count(before["usage"], key) for key in _REQUEST_KEYS
                        ),
                        "cache_write_tokens": _count(call["usage"], "cache_write"),
                        "previous_output_tool": before["tool"],
                        "output_tool": call["tool"],
                    },
                )
            )
    cold = [row for _at, row in sorted(met, key=lambda pair: pair[0])]
    return {
        "per_call": _per_call(phases),
        "segments": {
            "agents": agents,
            "model_calls": model_calls,
            "model_calls_per_agent": round(model_calls / agents, 1) if agents else None,
            "tool_calls": by_kind,
            "shell_calls_per_agent": round(by_kind["shell"] / agents, 1) if agents else None,
            "store_calls_per_agent": round(by_kind["store"] / agents, 1) if agents else None,
        },
        "repeats": {"within_agent": within, "across_agents": across, "held_by_role": held},
        "first_calls": {"segment": first},
        "cold_calls": {
            "ttl_s": CACHE_TTL_S,
            "calls": len(cold),
            "cache_write_tokens": sum(row["cache_write_tokens"] for row in cold),
            "over_ttl": sum(1 for row in cold if (row["wait_s"] or 0) > CACHE_TTL_S),
            "rows": cold[:COLD_ROWS_MAX],
        },
    }
