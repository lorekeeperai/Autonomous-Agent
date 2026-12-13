"""The overrides document an invocation carries.

A `run` or `abx` request may carry a JSON object with six optional sections, every key of which is
checked here before anything is spent:

* `settings` - `Settings` field names in `agent_protocol.settings_to_json` shape; an unknown key is
  refused with `settings_from_json`'s wording, a value of the wrong JSON type by its key;
* `models` - role -> the configurable `RoleModel` fields (`ROLE_MODEL_FIELDS`: `unset_reason` is the
  resolver's carry-over, not configuration, and is refused like an unknown field);
* `env` - `AA_*`/`LOREKEEPER_*` strings, never a credential, the store profile or the interpreter
  path (`REFUSED_ENV_KEYS`, built from the product's own constants); the orchestrator holds them in
  its process environment for that invocation's flow and puts back what was there
  (`orchestrator_server.invocation_environment`, `state.json` `env_applied`), a session
  merges them into its child environment;
* `harness` - `autonomous_agent.harness.arm_run.build_parser`'s options by `dest`, read from the parser, never
  listed here; `harness_args` runs each value through the option's own `type` and `choices`;
* `memory` - `{"cross_invocation": bool}`;
* `project` - the operator's overlay of the project file as `project_config.forwardable` returns it
  for `agentcore`: the lowest layer, read through the one loader (the
  orchestrator writes it beside the invocation's state and holds `AA_CONFIG` on it for the flow, a
  session reads its input's copy). A host-only key, the deploy input and a `[local]` table are
  refused by name; every other section still wins over it.

`merge_settings` stacks the three layers a session sees - the image's `Settings`, the type's
`/mnt/aa-config/<type>/settings.json`, the invocation's overrides - and names the layer every field
came from (`MergedSettings.sources`, `models` as `models.<role>.<field>`), which the ledger,
`run-meta.json` and the `status` action echo. `schema.generate` builds `overrides.schema.json` from
the same tables (`SETTINGS_SHAPES`, `ROLE_MODEL_SHAPES`, `harness_shapes`), so the schema and this
parser cannot disagree about a key or a type.

Pure: no I/O, no AWS; `autonomous_agent.harness.arm_run` is imported lazily and only when a `harness` section
has to be checked without a parser in hand.
"""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import re
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from autonomous_agent import project_config
from autonomous_agent.agent_protocol import settings_from_json, settings_to_json
from autonomous_agent.config import RoleModel, Settings
from autonomous_agent.containers import CREDENTIAL_KEYS, HOST_ONLY_LOREKEEPER_KEYS
from autonomous_agent.credentials import STORE_CREDENTIAL_KEYS, STORE_PROFILE_ENV

SECTION_SETTINGS = "settings"
SECTION_MODELS = "models"
SECTION_ENV = "env"
SECTION_HARNESS = "harness"
SECTION_MEMORY = "memory"
SECTION_PROJECT = "project"
SECTIONS: tuple[str, ...] = (
    SECTION_SETTINGS,
    SECTION_MODELS,
    SECTION_ENV,
    SECTION_HARNESS,
    SECTION_MEMORY,
    SECTION_PROJECT,
)
#: The environment a `project` section is resolved for, and the scope table it may not carry.
PROJECT_ENVIRONMENT = "agentcore"

#: The layers, lowest first, and the words `MergedSettings.sources` uses for them.
SOURCE_IMAGE = "image"
SOURCE_CONFIG = "config"
SOURCE_OVERRIDES = "overrides"
#: The word for a field whose value the invocation's `env` section set - read from the
#: environment like the image's own.
SOURCE_ENV = f"{SOURCE_OVERRIDES}.env"

#: The one `memory` key: widen recall from the invocation's namespaces to `/aa/`.
MEMORY_CROSS_INVOCATION = "cross_invocation"
MEMORY_KEYS: tuple[str, ...] = (MEMORY_CROSS_INVOCATION,)

#: What an `env` key must start with, and the names refused whatever their prefix: the Bedrock
#: credential triple, the store's frozen triple, the store profile and the interpreter path (the
#: last two are `containers.HOST_ONLY_LOREKEEPER_KEYS`; `STORE_PROFILE_ENV` is named again so the
#: refusal survives a change to that set).
ENV_KEY_PATTERN = "^(AA_|LOREKEEPER_)"
REFUSED_ENV_KEYS: frozenset[str] = (
    CREDENTIAL_KEYS | STORE_CREDENTIAL_KEYS | HOST_ONLY_LOREKEEPER_KEYS | {STORE_PROFILE_ENV}
)
_ENV_KEY = re.compile(ENV_KEY_PATTERN)

#: The `RoleModel` field an operator does not set: why no model resolved, carried by `resolve_models`.
UNSET_REASON_FIELD = "unset_reason"
#: The `RoleModel` fields the resolver carries rather than an operator sets: `unset_reason`,
#: `effort_note` (why a global effort was dropped on a model that takes none) and
#: `thinking_note` (the same for a thinking display). Refused in an overrides document,
#: tolerated in a `settings_to_json` dump.
RESOLVER_FIELDS: frozenset[str] = frozenset(
    {UNSET_REASON_FIELD, "effort_note", "thinking_note", "max_tokens_note"}
)
#: The `harness` options whose value is a list in the parser's own syntax, with the separator the
#: option's `type` splits on: an array in the document is joined with it before the `type` runs.
LIST_OPTIONS: dict[str, str] = {"arm": "+", "tasks": ","}

#: The JSON shapes a value can have. `kind` is the JSON Schema type (`enum` for a `Literal`, `object`
#: for a mapping whose `values` are `"string"` or `"RoleModel"`); `also_array` admits a list of
#: strings beside a string (the two `LIST_OPTIONS`).
KIND_STRING = "string"
KIND_BOOLEAN = "boolean"
KIND_INTEGER = "integer"
KIND_NUMBER = "number"
KIND_ENUM = "enum"
KIND_OBJECT = "object"
VALUES_STRING = "string"
VALUES_ROLE_MODEL = "RoleModel"


@dataclass(frozen=True)
class JsonType:
    kind: str
    nullable: bool = False
    enum: tuple[Any, ...] = ()
    values: str = ""
    also_array: bool = False

    @property
    def words(self) -> str:
        """How a refusal names the expected shape."""
        if self.kind == KIND_ENUM:
            base = "one of " + ", ".join(repr(v) for v in self.enum)
        elif self.kind == KIND_OBJECT:
            base = f"an object of {self.values} values"
        else:
            base = {
                KIND_STRING: "a string",
                KIND_BOOLEAN: "a boolean",
                KIND_INTEGER: "an integer",
                KIND_NUMBER: "a number",
            }[self.kind]
        if self.also_array:
            base += " or an array of strings"
        return base + (" or null" if self.nullable else "")


def json_type(hint: Any) -> JsonType:
    """The JSON shape of one `Settings`/`RoleModel` field's type hint.

    `Path` and `str` are strings, `bool`/`int`/`float` their JSON kinds, `X | None` is nullable, a
    `Literal` an enum, `dict[str, RoleModel]` an object of RoleModels and `Mapping[str, str]` an
    object of strings. Anything else is a `TypeError` here - a new field type needs a shape before
    the schema can describe it, and this is where it gets one.
    """
    origin = typing.get_origin(hint)
    if origin is types.UnionType or origin is typing.Union:
        inner = [arg for arg in typing.get_args(hint) if arg is not type(None)]
        if len(inner) != 1:
            raise TypeError(f"no JSON shape for the union {hint!r}")
        return dataclasses.replace(json_type(inner[0]), nullable=True)
    if origin is Literal:
        return JsonType(KIND_ENUM, enum=tuple(typing.get_args(hint)))
    if origin in (dict, collections.abc.Mapping, collections.abc.MutableMapping):
        key_type, value_type = typing.get_args(hint)
        if key_type is not str:
            raise TypeError(f"no JSON shape for a mapping keyed by {key_type!r}")
        if value_type is RoleModel:
            return JsonType(KIND_OBJECT, values=VALUES_ROLE_MODEL)
        if value_type is str:
            return JsonType(KIND_OBJECT, values=VALUES_STRING)
        raise TypeError(f"no JSON shape for a mapping of {value_type!r}")
    if hint is bool:
        return JsonType(KIND_BOOLEAN)
    if hint is int:
        return JsonType(KIND_INTEGER)
    if hint is float:
        return JsonType(KIND_NUMBER)
    if hint is str or hint is Path:
        return JsonType(KIND_STRING)
    raise TypeError(f"no JSON shape for {hint!r}")


def _shapes(cls: type, names: tuple[str, ...]) -> dict[str, JsonType]:
    hints = typing.get_type_hints(cls)
    return {name: json_type(hints[name]) for name in names}


SETTINGS_FIELDS: tuple[str, ...] = tuple(f.name for f in dataclasses.fields(Settings))
ROLE_MODEL_FIELDS: tuple[str, ...] = tuple(
    f.name for f in dataclasses.fields(RoleModel) if f.name not in RESOLVER_FIELDS
)
#: Field -> shape, in dataclass order: the tables `parse_overrides` checks against and
#: `schema.generate` renders.
SETTINGS_SHAPES: dict[str, JsonType] = _shapes(Settings, SETTINGS_FIELDS)
ROLE_MODEL_SHAPES: dict[str, JsonType] = _shapes(RoleModel, ROLE_MODEL_FIELDS)


@dataclass(frozen=True)
class Overrides:
    """The parsed document: six mappings, each empty when its section was absent."""

    settings: Mapping[str, Any] = field(default_factory=dict)
    models: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    env: Mapping[str, str] = field(default_factory=dict)
    harness: Mapping[str, Any] = field(default_factory=dict)
    memory: Mapping[str, bool] = field(default_factory=dict)
    project: Mapping[str, Any] = field(default_factory=dict)

    @property
    def cross_invocation(self) -> bool:
        return bool(self.memory.get(MEMORY_CROSS_INVOCATION, False))

    def to_json(self) -> dict[str, Any]:
        """The document back, the five first sections always present, so `input/overrides.json`
        has one shape; `project` only when the launch carried one."""
        document: dict[str, Any] = {
            SECTION_SETTINGS: dict(self.settings),
            SECTION_MODELS: {role: dict(fields) for role, fields in self.models.items()},
            SECTION_ENV: dict(self.env),
            SECTION_HARNESS: dict(self.harness),
            SECTION_MEMORY: dict(self.memory),
        }
        if self.project:
            document[SECTION_PROJECT] = project_config.deep_merge({}, self.project)
        return document


@dataclass(frozen=True)
class MergedSettings:
    """`merge_settings`' answer: the `Settings` a session runs under and, per field, the layer it
    came from (`image` | `config` | `overrides`; `models` expanded to `models.<role>.<field>`)."""

    settings: Settings
    sources: dict[str, str]


def parse_overrides(
    document: Mapping[str, Any] | None, *, parser: argparse.ArgumentParser | None = None
) -> Overrides:
    """Check every key and value of `document`; `None` and `{}` are the empty overrides.

    Every refusal is a `ValueError` naming the key (`settings.nope`, `env.AWS_SECRET_ACCESS_KEY`,
    `harness.layout`, ...). `parser` is the harness parser to check `harness` keys against; absent, it
    is built from `autonomous_agent.harness.arm_run` only when the document has a `harness` section.
    """
    if document is None:
        return Overrides()
    if not isinstance(document, Mapping):
        raise ValueError(  # noqa: TRY004 - a malformed document, not a wrong argument type
            f"the overrides document must be a JSON object, got {type(document).__name__}"
        )
    unknown = sorted(set(document) - set(SECTIONS))
    if unknown:
        raise ValueError(
            f"overrides: unknown top-level key(s) {unknown}; the sections are {', '.join(SECTIONS)}"
        )
    harness = _section(document, SECTION_HARNESS)
    return Overrides(
        settings=parse_settings_section(
            _section(document, SECTION_SETTINGS), where=SECTION_SETTINGS
        ),
        models=parse_models_section(_section(document, SECTION_MODELS), where=SECTION_MODELS),
        env=_parse_env_section(_section(document, SECTION_ENV)),
        harness=_parse_harness_section(harness, parser_or_build(parser) if harness else None),
        memory=_parse_memory_section(_section(document, SECTION_MEMORY)),
        project=parse_project_section(_section(document, SECTION_PROJECT)),
    )


def merge_settings(
    base: Settings, config: Mapping[str, Any] | None, overrides: Overrides
) -> MergedSettings:
    """`base` (the image's `Settings.from_env`) under the type config's `settings.json` mapping under
    `overrides.settings` then `overrides.models`; a `models.<role>` entry at any layer overlays that
    role's named fields only (a role the base does not have needs its `id`).

    All three layers are checked the way `parse_overrides` checks a document, so a hand-built
    `Overrides` or a config dump is refused with the same words; a config written by
    `settings_to_json` carries `unset_reason` per model, which is ignored there and nowhere else.
    """
    current = settings_to_json(base)
    models: dict[str, RoleModel] = dict(base.models)
    sources = {name: SOURCE_IMAGE for name in SETTINGS_FIELDS if name != SECTION_MODELS}
    model_sources: dict[str, dict[str, str]] = {
        role: dict.fromkeys(ROLE_MODEL_FIELDS, SOURCE_IMAGE) for role in base.models
    }

    def apply_model(role: str, fields: Mapping[str, Any], source: str) -> None:
        named = {k: v for k, v in fields.items() if k not in RESOLVER_FIELDS}
        if role in models:
            models[role] = dataclasses.replace(models[role], **named)
        elif "id" not in named:
            raise ValueError(
                f"{source}: models.{role} is not a configured role and names no id; configured: "
                f"{', '.join(sorted(models)) or 'none'}"
            )
        else:
            models[role] = RoleModel(**named)
            model_sources[role] = dict.fromkeys(ROLE_MODEL_FIELDS, source)
        for name in named:
            model_sources[role][name] = source

    def apply_settings(section: Mapping[str, Any], source: str) -> None:
        for key, value in section.items():
            if key == SECTION_MODELS:
                for role, fields in value.items():
                    apply_model(role, fields, source)
            else:
                current[key] = value
                sources[key] = source

    if config:
        apply_settings(
            parse_settings_section(config, where=SOURCE_CONFIG, tolerate_unset_reason=True),
            SOURCE_CONFIG,
        )
    apply_settings(
        parse_settings_section(overrides.settings, where=f"{SOURCE_OVERRIDES}.{SECTION_SETTINGS}"),
        SOURCE_OVERRIDES,
    )
    for role, fields in parse_models_section(
        overrides.models, where=f"{SOURCE_OVERRIDES}.{SECTION_MODELS}"
    ).items():
        apply_model(role, fields, SOURCE_OVERRIDES)

    current[SECTION_MODELS] = {role: dataclasses.asdict(m) for role, m in models.items()}
    flat = dict(sources)
    for role, per_field in model_sources.items():
        for name, source in per_field.items():
            flat[f"{SECTION_MODELS}.{role}.{name}"] = source
    return MergedSettings(settings=settings_from_json(current), sources=dict(sorted(flat.items())))


def env_sources(
    sources: Mapping[str, str], with_env: Settings, without_env: Settings
) -> dict[str, str]:
    """`sources` with `SOURCE_ENV` on every key labelled `SOURCE_IMAGE` whose value the
    invocation's `env` section changed: `with_env` is `Settings.from_env` of
    the environment the flow reads, `without_env` the same without the section's names. A key a
    higher layer set (the type's configuration, the `settings` or `models` section) keeps its
    word, and a variable that left its field as it was changes no label."""
    seen, plain = settings_to_json(with_env), settings_to_json(without_env)

    def flat(document: Mapping[str, Any]) -> dict[str, Any]:
        out = {key: value for key, value in document.items() if key != SECTION_MODELS}
        for role, fields in (document.get(SECTION_MODELS) or {}).items():
            for name, value in fields.items():
                out[f"{SECTION_MODELS}.{role}.{name}"] = value
        return out

    before, after = flat(plain), flat(seen)
    missing = object()
    return {
        key: (
            SOURCE_ENV
            if source == SOURCE_IMAGE and key in after and after[key] != before.get(key, missing)
            else source
        )
        for key, source in sources.items()
    }


def harness_args(
    overrides: Overrides, parser: argparse.ArgumentParser | None = None
) -> argparse.Namespace:
    """The parser's defaults with `overrides.harness` applied through each option's own `type` and
    `choices`: `arm` goes through `parse_arms`, `tasks` through `parse_tasks`, an `int` option through
    `int`, a flag takes a boolean, an array joins into the option's syntax (`LIST_OPTIONS`). A value
    the parser would refuse is a `ValueError` naming `harness.<dest>` - never `SystemExit`, never a
    usage line on stderr: this runs inside a server."""
    parser = parser_or_build(parser)
    namespace = parser.parse_args([])
    actions = actions_by_dest(parser)
    shapes = harness_shapes(parser)
    for dest, value in overrides.harness.items():
        if dest not in actions:
            raise ValueError(_unknown_harness_key(dest, shapes))
        _check(value, shapes[dest], f"{SECTION_HARNESS}.{dest}")
        setattr(namespace, dest, _through_parser(actions[dest], dest, value))
    return namespace


def harness_shapes(parser: argparse.ArgumentParser | None = None) -> dict[str, JsonType]:
    """`dest` -> JSON shape for every option of the harness parser, help excluded: a flag is a
    boolean, `type=int` an integer, `type=float` a number, `choices` an enum, a `LIST_OPTIONS` entry
    a string or an array of strings, anything else a string."""
    shapes: dict[str, JsonType] = {}
    for action in actions_by_dest(parser_or_build(parser)).values():
        if action.nargs == 0:
            shapes[action.dest] = JsonType(KIND_BOOLEAN)
        elif action.type is int:
            shapes[action.dest] = JsonType(KIND_INTEGER)
        elif action.type is float:
            shapes[action.dest] = JsonType(KIND_NUMBER)
        elif action.choices is not None:
            shapes[action.dest] = JsonType(KIND_ENUM, enum=tuple(action.choices))
        else:
            shapes[action.dest] = JsonType(KIND_STRING, also_array=action.dest in LIST_OPTIONS)
    return shapes


def parse_settings_section(
    section: Mapping[str, Any], *, where: str, tolerate_unset_reason: bool = False
) -> dict[str, Any]:
    """A `settings_to_json`-shaped mapping, checked: unknown keys refused with `settings_from_json`'s
    wording, every value against its field's shape, `models` entries against `ROLE_MODEL_FIELDS`, and
    the whole built once over the dataclass defaults so a path or a model that cannot be constructed
    is refused here rather than in the session."""
    if not isinstance(section, Mapping):
        raise ValueError(  # noqa: TRY004 - a malformed document, not a wrong argument type
            f"{where} must be a JSON object, got {type(section).__name__}"
        )
    unknown = sorted(set(section) - set(SETTINGS_FIELDS))
    if unknown:
        raise ValueError(f"{where} carries unknown keys {unknown}")
    out: dict[str, Any] = {}
    for key, value in section.items():
        shape = SETTINGS_SHAPES[key]
        if key == SECTION_MODELS:
            out[key] = parse_models_section(
                value, where=f"{where}.{key}", tolerate_unset_reason=tolerate_unset_reason
            )
            continue
        _check(value, shape, f"{where}.{key}")
        out[key] = dict(value) if shape.kind == KIND_OBJECT else value
    _probe_settings(out, where)
    return out


def parse_models_section(
    section: Mapping[str, Any], *, where: str, tolerate_unset_reason: bool = False
) -> dict[str, dict[str, Any]]:
    """Role -> the configurable `RoleModel` fields, each checked against its shape."""
    if not isinstance(section, Mapping):
        raise ValueError(  # noqa: TRY004 - a malformed document, not a wrong argument type
            f"{where} must be a JSON object of roles, got {type(section).__name__}"
        )
    out: dict[str, dict[str, Any]] = {}
    for role, fields in section.items():
        key = f"{where}.{role}"
        if not isinstance(fields, Mapping):
            raise ValueError(  # noqa: TRY004 - a malformed document, not a wrong argument type
                f"{key} must be a JSON object of RoleModel fields, got {type(fields).__name__}"
            )
        named = dict(fields)
        if tolerate_unset_reason:
            for carried in RESOLVER_FIELDS:
                named.pop(carried, None)
        unknown = sorted(set(named) - set(ROLE_MODEL_FIELDS))
        if unknown:
            raise ValueError(
                f"{key} carries unknown RoleModel fields {unknown}; the fields are "
                f"{', '.join(ROLE_MODEL_FIELDS)}"
            )
        for name, value in named.items():
            _check(value, ROLE_MODEL_SHAPES[name], f"{key}.{name}")
        out[str(role)] = named
    return out


def _parse_env_section(section: Mapping[str, Any]) -> dict[str, str]:
    if not isinstance(section, Mapping):
        raise ValueError(  # noqa: TRY004 - a malformed document, not a wrong argument type
            f"{SECTION_ENV} must be a JSON object, got {type(section).__name__}"
        )
    out: dict[str, str] = {}
    for key, value in section.items():
        name = f"{SECTION_ENV}.{key}"
        if key in REFUSED_ENV_KEYS:
            raise ValueError(
                f"{name}: refused by name - a credential, the store profile or the host's own"
            )
        if not isinstance(key, str) or not _ENV_KEY.match(key):
            raise ValueError(f"{name}: an env key must match {ENV_KEY_PATTERN}")
        if not isinstance(value, str):
            raise ValueError(  # noqa: TRY004 - a malformed document, not a wrong argument type
                f"{name} must be a string, got {type(value).__name__}"
            )
        out[key] = value
    return out


def _parse_harness_section(
    section: Mapping[str, Any], parser: argparse.ArgumentParser | None
) -> dict[str, Any]:
    if not isinstance(section, Mapping):
        raise ValueError(  # noqa: TRY004 - a malformed document, not a wrong argument type
            f"{SECTION_HARNESS} must be a JSON object, got {type(section).__name__}"
        )
    if not section:
        return {}
    shapes = harness_shapes(parser)
    out: dict[str, Any] = {}
    for dest, value in section.items():
        if dest not in shapes:
            raise ValueError(_unknown_harness_key(dest, shapes))
        _check(value, shapes[dest], f"{SECTION_HARNESS}.{dest}")
        out[dest] = list(value) if isinstance(value, list) else value
    return out


def _parse_memory_section(section: Mapping[str, Any]) -> dict[str, bool]:
    if not isinstance(section, Mapping):
        raise ValueError(  # noqa: TRY004 - a malformed document, not a wrong argument type
            f"{SECTION_MEMORY} must be a JSON object, got {type(section).__name__}"
        )
    unknown = sorted(set(section) - set(MEMORY_KEYS))
    if unknown:
        raise ValueError(
            f"{SECTION_MEMORY}: unknown key(s) {unknown}; the keys are {', '.join(MEMORY_KEYS)}"
        )
    out: dict[str, bool] = {}
    for key, value in section.items():
        _check(value, JsonType(KIND_BOOLEAN), f"{SECTION_MEMORY}.{key}")
        out[key] = bool(value)
    return out


def parse_project_section(section: Any) -> dict[str, Any]:
    """The `project` section: the operator's overlay for `agentcore`. A mapping; a key that
    names a path or an identity of the operator's machine, the deploy input and the other
    environment's scope table are each refused by name. Keys the image's project file does not know
    are let through: the loader on the other side ignores them, as it does in an operator's file."""
    if not isinstance(section, Mapping):
        raise ValueError(  # noqa: TRY004 - a malformed document, not a wrong argument type
            f"{SECTION_PROJECT} must be a JSON object, got {type(section).__name__}"
        )
    refused = [f"{SECTION_PROJECT}.{path}" for path in project_config.host_only_paths(section)]
    refused += [
        f"{SECTION_PROJECT}.{scope}"
        for scope in project_config.SCOPE_TABLES
        if scope != PROJECT_ENVIRONMENT and scope in section
    ]
    if refused:
        raise ValueError(
            f"{', '.join(sorted(refused))}: a path or an identity of the operator's machine, the "
            "deploy input and another environment's table never travel - send what "
            "project_config.forwardable returns for agentcore"
        )
    return project_config.deep_merge({}, section)


def _check(value: Any, shape: JsonType, key: str) -> None:
    """`value` has `shape`, or a `ValueError` naming `key` and the shape expected."""
    if value is None:
        if shape.nullable:
            return
        raise ValueError(f"{key} must be {shape.words}, got null")
    ok: bool
    if shape.kind == KIND_STRING:
        ok = isinstance(value, str) or (
            shape.also_array
            and isinstance(value, list)
            and all(isinstance(item, str) for item in value)
        )
    elif shape.kind == KIND_BOOLEAN:
        ok = isinstance(value, bool)
    elif shape.kind == KIND_INTEGER:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif shape.kind == KIND_NUMBER:
        ok = isinstance(value, int | float) and not isinstance(value, bool)
    elif shape.kind == KIND_ENUM:
        ok = value in shape.enum
    elif shape.kind == KIND_OBJECT:
        ok = isinstance(value, Mapping) and all(isinstance(k, str) for k in value)
        if ok and shape.values == VALUES_STRING:
            ok = all(isinstance(v, str) for v in value.values())
        elif ok and shape.values == VALUES_ROLE_MODEL:
            parse_models_section(value, where=key)
    else:  # pragma: no cover - every kind above is spelled by `json_type`
        raise ValueError(f"{key}: no check for shape {shape.kind!r}")
    if not ok:
        raise ValueError(f"{key} must be {shape.words}, got {type(value).__name__} {value!r}")


def _probe_settings(section: Mapping[str, Any], where: str) -> None:
    """Build a `Settings` from the dataclass defaults overlaid with `section`, so what
    `settings_from_json` would refuse in the session is refused here."""
    probe = settings_to_json(Settings(lorekeeper_python=Path("python3")))
    probe.update(section)
    stub = dataclasses.asdict(RoleModel(id=""))
    probe[SECTION_MODELS] = {
        role: {**stub, **fields} for role, fields in section.get(SECTION_MODELS, {}).items()
    }
    try:
        settings_from_json(probe)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: {exc}") from None


def _through_parser(action: argparse.Action, dest: str, value: Any) -> Any:
    """`value` as the parser would have it: a flag's boolean as is; otherwise the argv text (an array
    joined with the option's separator) through `action.type`, then `action.choices`."""
    if action.nargs == 0:
        return value
    key = f"{SECTION_HARNESS}.{dest}"
    if isinstance(value, list):
        text = LIST_OPTIONS[dest].join(value)
    else:
        text = str(value)
    convert = action.type
    try:
        parsed = convert(text) if callable(convert) else text
    except (argparse.ArgumentTypeError, TypeError, ValueError) as exc:
        raise ValueError(f"{key}: {exc}") from None
    if action.choices is not None and parsed not in action.choices:
        choices = ", ".join(repr(c) for c in action.choices)
        raise ValueError(f"{key}: invalid choice {parsed!r} (choose from {choices})")
    return parsed


def _section(document: Mapping[str, Any], name: str) -> Any:
    value = document.get(name)
    return {} if value is None else value


def parser_or_build(parser: argparse.ArgumentParser | None) -> argparse.ArgumentParser:
    if parser is not None:
        return parser
    from autonomous_agent.harness.arm_run import build_parser  # heavy: only when a parser is needed

    return build_parser()


def actions_by_dest(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    """The parser's options by `dest`, the help action left out."""
    return {
        action.dest: action
        for action in parser._actions
        if action.option_strings and not isinstance(action, argparse._HelpAction)
    }


def _unknown_harness_key(dest: str, shapes: Mapping[str, JsonType]) -> str:
    return (
        f"{SECTION_HARNESS}.{dest}: not an option of autonomous_agent.harness.arm_run; the options are "
        f"{', '.join(shapes)}"
    )
