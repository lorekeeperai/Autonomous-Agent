"""Jira trigger: a new ticket in the MVP project is a new run.

The search callable is injected so the poller is testable and so the Jira transport (MCP tool,
REST client) can change without touching the trigger logic.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from autonomous_agent.triggers.base import Seed

Search = Callable[[str], Awaitable[list[dict[str, Any]]]]


def seed_from_issue(issue: dict[str, Any]) -> Seed:
    fields = issue.get("fields", {})
    summary = (fields.get("summary") or "").strip()
    description = (fields.get("description") or "").strip()
    prompt = f"{summary}\n\n{description}".strip()
    return Seed(prompt=prompt, source="jira", reference=issue.get("key"))


class JiraPoller:
    def __init__(self, project_key: str, search: Search, seen: set[str] | None = None) -> None:
        self.project_key = project_key
        self.search = search
        self.seen = set(seen or ())

    async def poll(self) -> list[Seed]:
        jql = f"project = {self.project_key} ORDER BY created ASC"
        seeds = []
        for issue in await self.search(jql):
            key = issue.get("key")
            if not key or key in self.seen:
                continue
            seed = seed_from_issue(issue)
            if not seed.prompt:
                continue  # skip without marking seen—can deliver if content added later
            self.seen.add(key)
            seeds.append(seed)
        return seeds
