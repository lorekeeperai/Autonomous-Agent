"""The completed model calls of a pipeline trial, read from its directory on disk.

A pipeline trial a stop cuts in its session returns what it harvested when its session ends
within the settle time. One that does not returns no harvest, although every model call it
completed is on disk: each agent writes `{"node": "model", "phase": "call", "usage": {input,
output, cache_read, cache_write}}` to its own `agents/<agent>/trace.jsonl` as the call returns,
and the run's `trace.jsonl` holds the calls of in-process roles plus every agent's events as
they are merged in (`container`: `…-<agent>`, on a hosted run `…-<agent>-<session id>`).

`harvest` sums them once per agent - the agent's own trace or its events in the run's trace,
whichever holds more calls (the merge trails the agent) - and `estimate_usd` prices the sum at
one named model's card. It is a **floor and an estimate**: a call in flight when the stop came
is in no trace, so the figure goes to `bedrock_cost_estimate_usd` under `pricing_basis:
trace_harvest`, never to `bedrock_cost_usd`. On a completed trial the sum
equals the ledger harvest the row is priced over, token for token. A pure reader; imports
nothing of the harness.

**Each call is counted under the
model its role ran with** (`by_model`): the `role/settings` event every agent writes names it
(`model_id`), else the run's record of the role (`role_models_of`: `run-meta.json` →
`role_settings`), else the run's model (the key `""`); `estimate_by_model_usd` prices each
model's counters at its own card and adds them. **A call in flight is said** (`in_flight`): no
event marks a call's start, so it is read from what an agent wrote last - it was launched and
no call returned yet, or every tool of its last call had returned and the agent had not
closed (an agent that ends writes one `model/context` event per call; one still running is
one behind). The count is itself a floor: an agent between two segments is not in it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from autonomous_agent.harness.accounting import Usage, aggregate_cost_usd, rate_source_for

#: `Trial.pricing_basis` and `Usage.token_source` of a row priced this way.
PRICING_BASIS_TRACE = "trace_harvest"
#: The report's words beside such a figure.
ESTIMATE_LABEL = "estimate: the trial's directory, completed model calls only"
#: A trace event's usage key -> the row's counter.
_COUNTERS = {
    "input": "input_tokens",
    "output": "output_tokens",
    "cache_read": "cache_read_tokens",
    "cache_write": "cache_creation_tokens",
}


#: The run's record of what each role runs with, beside the run's journal.
RUN_META_NAME = "run-meta.json"
_BASE_ROLE = re.compile(r"\[.*$")


def _events(path: Path) -> Iterator[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    yield event
    except OSError:
        return


def _is_call(event: Mapping[str, Any]) -> bool:
    return (
        event.get("node") == "model"
        and event.get("phase") == "call"
        and isinstance(event.get("usage"), dict)
    )


def _add(into: dict[str, int], event: Mapping[str, Any]) -> None:
    usage = event["usage"]
    for key, counter in _COUNTERS.items():
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            into[counter] = into.get(counter, 0) + value
    into["model_calls"] = into.get("model_calls", 0) + 1


def role_models_of(run_dir: Path) -> dict[str, str]:
    """`{role: model id}` from the run's own record (`run-meta.json` → `role_settings`), `{}`
    when there is none. Never raises."""
    try:
        meta = json.loads((run_dir / RUN_META_NAME).read_text(encoding="utf-8"))
        settings = meta.get("role_settings") if isinstance(meta, dict) else None
        return {
            str(role): str(held["model_id"])
            for role, held in (settings.items() if isinstance(settings, dict) else ())
            if isinstance(held, dict) and held.get("model_id")
        }
    except Exception:  # noqa: BLE001 - a reading aid
        return {}


class _Agent:
    """What one agent's events say: its calls per role, and whether a call was out at the end."""

    def __init__(self) -> None:
        self.calls: dict[str, dict[str, int]] = {}  # role -> counters
        self.turns: dict[str, list[int]] = {}  # role -> [calls, closed, tools open, tools done]
        self.launched: set[str] = set()

    def read(self, event: Mapping[str, Any]) -> None:
        node, phase, role = event.get("node"), event.get("phase"), str(event.get("role") or "")
        turn = self.turns.setdefault(role, [0, 0, 0, 0])
        if _is_call(event):
            _add(self.calls.setdefault(role, {}), event)
            turn[0] += 1
            turn[2] = turn[3] = 0
        elif node == "model" and phase == "context":
            turn[1] += 1
        elif node == "tool" and phase == "attempt":
            turn[2] += 1
        elif node == "tool" and phase == "result":
            turn[2] -= 1
            turn[3] += 1
        elif node == "role" and phase == "settings":
            self.launched.add(role)

    @property
    def model_calls(self) -> int:
        return sum(counts.get("model_calls", 0) for counts in self.calls.values())

    def in_flight(self) -> int:
        out = 0
        for role, (calls, closed, tools_open, tools_done) in self.turns.items():
            if not calls:
                out += role in self.launched
            elif closed < calls and tools_open <= 0 and tools_done > 0:
                out += 1
        return out


def harvest(
    trial_dir: Path, *, role_models: Mapping[str, str] | None = None
) -> dict[str, Any] | None:
    """`{input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens, model_calls,
    agents, by_model, in_flight}` over the model calls recorded under a pipeline trial's
    directory, or `None` when it holds none. `by_model` is the same counters per model
    id - a role's own `role/settings` event, else `role_models` by the role's base name, else
    `""` (the run's model); `in_flight` the calls that had started and not returned (module
    docstring). Never raises."""
    try:
        models: dict[str, str] = {}

        def read(path: Path, into: dict[str, _Agent], *, key: str | None = None) -> None:
            for event in _events(path):
                settings = event.get("node") == "role" and event.get("phase") == "settings"
                if settings and event.get("model_id"):
                    models[str(event.get("role") or "")] = str(event["model_id"])
                name = str(event.get("container") or "") if key is None else key
                into.setdefault(name, _Agent()).read(event)

        merged: dict[str, _Agent] = {}
        read(trial_dir / "trace.jsonl", merged)
        groups = {name: agent for name, agent in merged.items() if agent.model_calls}
        waiting = {name: agent for name, agent in merged.items() if not agent.model_calls}
        agents = trial_dir / "agents"
        for directory in sorted(agents.iterdir()) if agents.is_dir() else ():
            held: dict[str, _Agent] = {}
            read(directory / "trace.jsonl", held, key="own")
            own = held.get("own")
            if own is None:
                continue
            named = re.compile(rf"(?:^|-){re.escape(directory.name)}(?:-[0-9a-f]{{16,}})?$")
            name = next((key for key in merged if named.search(key)), f"agents/{directory.name}")
            if own.model_calls > (groups[name].model_calls if name in groups else 0):
                groups[name] = own
                waiting.pop(name, None)
            elif not own.model_calls and name not in groups:
                waiting[name] = own
        if not groups:
            return None
        total = dict.fromkeys((*_COUNTERS.values(), "model_calls"), 0)
        by_model: dict[str, dict[str, int]] = {}
        for agent in groups.values():
            for role, counts in agent.calls.items():
                base = _BASE_ROLE.sub("", role)
                model = models.get(role) or models.get(base) or (role_models or {}).get(base) or ""
                into = by_model.setdefault(model, dict.fromkeys(total, 0))
                for key in total:
                    total[key] += counts.get(key, 0)
                    into[key] += counts.get(key, 0)
        in_flight = sum(agent.in_flight() for agent in (*groups.values(), *waiting.values()))
        return {**total, "agents": len(groups), "by_model": by_model, "in_flight": in_flight}
    except Exception:  # noqa: BLE001 - a stop never fails on its own accounting
        return None


def harvest_note(found: Mapping[str, Any]) -> str:
    """The row's words for a harvest: what was counted and, when a call was out at the cut,
    that the figure is a floor."""
    said = f"{found.get('model_calls', 0)} model calls of {found.get('agents', 0)} agents"
    out = int(found.get("in_flight") or 0)
    if out:
        said += (
            f"; {out} call{'' if out == 1 else 's'} in flight at the cut "
            f"{'is' if out == 1 else 'are'} in no trace: a floor"
        )
    return said


def usage_of(found: Mapping[str, Any], model: str | None) -> Usage:
    """The harvested counters as a row's usage: a floor (`partial`), named by its source; the
    models are the ones the calls were counted under, `model` for the unnamed."""
    held = found.get("by_model")
    named = sorted(
        {str(key or model or "") for key in (held if isinstance(held, Mapping) else {"": 0})} - {""}
    )
    return Usage(
        input_tokens=int(found.get("input_tokens", 0)),
        output_tokens=int(found.get("output_tokens", 0)),
        cache_read_tokens=int(found.get("cache_read_tokens", 0)),
        cache_creation_tokens=int(found.get("cache_creation_tokens", 0)),
        models_configured=named,
        partial=True,
        token_source=PRICING_BASIS_TRACE,
    )


def estimate_usd(usage: Usage, model: str | None) -> tuple[float | None, str]:
    """`(usd, the list that priced it)` for the counters at `model`'s card; `(None, source)`
    when no model is named, nothing was billed or the model has no card - never another
    model's price."""
    source = rate_source_for(model) if model else ""
    try:
        if not model or usage.billed_tokens <= 0:
            return None, source
        return round(aggregate_cost_usd(usage, model), 4), source
    except Exception:  # noqa: BLE001 - an unknown model is not priced as another one
        return None, source


def estimate_by_model_usd(found: Mapping[str, Any], model: str | None) -> tuple[float | None, str]:
    """`(usd, the lists that priced it)` for a harvest priced **per model**: each entry
    of `by_model` at its own card (`""` at `model`, the run's), added. `(None, source)` when any
    model with billed tokens has no card or no name - never another model's price, and never
    a sum that leaves calls out."""
    held = found.get("by_model")
    parts = dict(held) if isinstance(held, Mapping) and held else {"": found}
    total, sources, priced = 0.0, [], False
    for name, counts in sorted(parts.items()):
        usage = Usage(
            input_tokens=int(counts.get("input_tokens", 0) or 0),
            output_tokens=int(counts.get("output_tokens", 0) or 0),
            cache_read_tokens=int(counts.get("cache_read_tokens", 0) or 0),
            cache_creation_tokens=int(counts.get("cache_creation_tokens", 0) or 0),
        )
        if usage.billed_tokens <= 0:
            continue
        usd, source = estimate_usd(usage, str(name) or model)
        if source and source not in sources:
            sources.append(source)
        if usd is None:
            return None, "; ".join(sources)
        total, priced = total + usd, True
    return (round(total, 4) if priced else None), "; ".join(sources)
