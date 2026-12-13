from __future__ import annotations

from autonomous_agent.triggers.base import Seed


class CliTrigger:
    """A single prompt supplied on the command line."""

    def __init__(self, prompt: str) -> None:
        self.prompt = prompt
        self._delivered = False

    async def poll(self) -> list[Seed]:
        if self._delivered:
            return []
        self._delivered = True
        return [Seed(prompt=self.prompt, source="cli", reference=None)]
