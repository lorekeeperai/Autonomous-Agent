"""One seam for both entry points in the requirements document."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Seed:
    prompt: str
    source: str
    reference: str | None


class Trigger(Protocol):
    async def poll(self) -> list[Seed]:
        """Return seeds that have not been seen before. May return an empty list."""
