"""The deployment state: `extensions/agentcore/deployment.json` as a `DeploymentState` - one state
file, no CDK or CloudFormation stack.

`apply` is idempotent over this document: every resource it creates is recorded here by section and
key, and a later `apply`, `update`, `rollback` or `destroy` reads what exists instead of asking AWS to
remember. The sections, and what each records:

- `ecr`: runtime -> repository ARN (one repository per image)
- `efs`: `file_system_id`, `mount_targets` (subnet -> mount target id), `security_groups`
  (`runtime`, `mount_target`)
- `access_points`: name (`aa-shared`, `aa-config-<type>`, `aa-config-admin`) -> `{arn, id}`
- `roles`: runtime -> execution role ARN
- `memory`: `id`, `arn`
- `transaction_search`: whatever the one-time enablement answered (`enabled`, ...)
- `runtimes`: runtime -> `{arn, id, version, previous_version, digest, endpoint_arn, endpoint_version}`
- `images`: runtime -> `{uri, digest}`
- `config_digests`: config type -> digest of the directory last published

The file is git-ignored. `save` replaces it whole - a temporary file beside the target and
`os.replace`, the way `ledger` and `shared_workspace` write - with sorted keys so two saves of the same
state are byte-identical and a diff shows only what changed. `load` refuses a malformed document by
name: a hand-edited typo must not be read as "nothing deployed yet" and create everything twice.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

STATE_FILENAME = "deployment.json"
STATE_PATH = Path(__file__).resolve().with_name(STATE_FILENAME)

#: The sections of the document, in the order `apply` fills them.
SECTIONS: tuple[str, ...] = (
    "ecr",
    "efs",
    "access_points",
    "roles",
    "memory",
    "transaction_search",
    "runtimes",
    "images",
    "config_digests",
)


def _fresh_sections() -> dict[str, dict[str, Any]]:
    return {section: {} for section in SECTIONS}


@dataclasses.dataclass
class DeploymentState:
    """The document in memory. Equality is by content; `as_dict` is a deep copy for the writers."""

    _sections: dict[str, dict[str, Any]] = dataclasses.field(default_factory=_fresh_sections)

    @classmethod
    def empty(cls) -> DeploymentState:
        return cls()

    @classmethod
    def load(cls, path: str | Path) -> DeploymentState:
        """Read `path`; an absent file is the empty state. A malformed document is a `ValueError`
        naming the path and the offending section."""
        source = Path(path)
        if not source.exists():
            return cls.empty()
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}: not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(  # noqa: TRY004 - malformed file data, not a bad argument (config.resolve_models' rule)
                f"{source}: the document must be a JSON object, not {type(data).__name__}"
            )
        sections = _fresh_sections()
        for name, body in data.items():
            if name not in SECTIONS:
                raise ValueError(
                    f"{source}: unknown section {name!r}; the sections are {', '.join(SECTIONS)}"
                )
            if not isinstance(body, dict):
                raise ValueError(  # noqa: TRY004 - malformed file data, not a bad argument (config.resolve_models' rule)
                    f"{source}: section {name!r} must be a JSON object, not {type(body).__name__}"
                )
            sections[name] = dict(body)
        return cls(sections)

    def save(self, path: str | Path) -> Path:
        """Write the document to `path` atomically (parents created, keys sorted, trailing newline)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.as_dict(), indent=2, sort_keys=True) + "\n"
        fd, temp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(temp, target)
        except BaseException:
            Path(temp).unlink(missing_ok=True)
            raise
        return target

    def record(self, section: str, key: str, value: Any) -> None:
        """Set `section[key] = value`. The section must be one of `SECTIONS`, the key a non-empty
        string, the value JSON-serialisable; the stored value is a JSON round-trip copy, so a caller's
        later mutation of its own dict does not reach the state."""
        body = self._body(section)
        if not isinstance(key, str) or not key:
            raise ValueError(f"deployment state: key must be a non-empty string, got {key!r}")
        try:
            encoded = json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"deployment state: {section}.{key} is not JSON-serialisable: {exc}"
            ) from exc
        body[key] = json.loads(encoded)

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """`section[key]`, or `default` when absent; an unknown section is refused."""
        return self._body(section).get(key, default)

    def forget(self, section: str, key: str) -> bool:
        """Drop `section[key]` (what `destroy` does after deleting a resource); False when absent."""
        return self._body(section).pop(key, None) is not None

    def section(self, name: str) -> Mapping[str, Any]:
        """A read-only view of one section."""
        return MappingProxyType(self._body(name))

    def as_dict(self) -> dict[str, dict[str, Any]]:
        """A deep copy of the whole document, every section present."""
        return copy.deepcopy(self._sections)

    @property
    def is_empty(self) -> bool:
        return not any(self._sections.values())

    def _body(self, section: str) -> dict[str, Any]:
        if section not in SECTIONS:
            raise ValueError(
                f"deployment state: unknown section {section!r}; the sections are {', '.join(SECTIONS)}"
            )
        return self._sections[section]
