"""The project configuration file and its scopes.

`autonomous_agent/defaults.toml` is the one place a default of the pipeline, its agents, the benchmark
harness and the AgentCore extension is written. It ships in the wheel, so every image has it. Two
layers make the document a run reads, lowest first (the AgentCore deploy's input is
`[agentcore.deploy]` here):

    autonomous_agent/defaults.toml            the project file (committed)
    autonomous_agent.toml  (or AA_CONFIG)     the operator's sparse overlay, same schema

and one rule resolves it for an environment: keys outside `[local]` and `[agentcore]` are global; a key
written in a scope table replaces the global key of the same path in that environment only, and a key
that exists in one environment only is written in its table alone. The rule is applied to the merged
document, so a scope key of the project file beats an operator's global key there - `origin` says where
a value came from. Environment variables, CLI flags and launch overrides are the callers' and still win.

This module is a leaf: standard library only, nothing imported from the package, and no syntax newer
than Python 3.12 - the arm image runs it under the system interpreter. TOML has no null, so an unset
string is `""` and an unset number `0` where the key's comment says so.

    python -m autonomous_agent.project_config show [--env local|agentcore] [--origin]
    python -m autonomous_agent.project_config check [--file PATH]
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import importlib
import json
import os
import sys
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

#: The two environments a run resolves the document for, which are also the scope tables' names.
ENVIRONMENTS: tuple[str, ...] = ("local", "agentcore")
SCOPE_TABLES: tuple[str, ...] = ENVIRONMENTS
#: The backend word each environment is selected by (`agent_backend`, `--backend`).
BACKEND_ENVIRONMENTS: dict[str, str] = {"docker": "local", "agentcore": "agentcore"}

PACKAGE_DIR = Path(__file__).resolve().parent
#: The project file: every default, with the `[local]` and `[agentcore]` scope tables.
DEFAULTS_PATH = PACKAGE_DIR / "defaults.toml"
#: The operator's overlay: this name in the working directory, or the path `AA_CONFIG` names.
CONFIG_FILENAME = "autonomous_agent.toml"
CONFIG_PATH_ENV = "AA_CONFIG"
#: Where the operator's file is looked for when `AA_CONFIG` names none: the name in the working
#: directory. Read at call time, so a test session can name a file that does not exist for
#: every reader - also the ones handed their own environment mapping.
DEFAULT_OPERATOR_FILE = CONFIG_FILENAME
#: The variable that names the backend, and with it the scope a reader resolves for.
BACKEND_ENV = "AA_AGENT_BACKEND"
#: Must-haves: keys the project file holds no value for, because the value is
#: a machine's or an account's - `(dotted key, the environment variable that may stand in)`. The
#: `run` ones are refused by name when a run resolves them empty; the `deploy` ones by the deploy.
MUST_HAVE_KEYS: dict[str, tuple[tuple[str, str], ...]] = {
    "run": (
        ("lorekeeper_python", "LOREKEEPER_PYTHON"),
        ("aws_region", "AWS_REGION"),
        ("artifacts_dir", "AA_ARTIFACTS_DIR"),
    ),
    "deploy": (
        ("agentcore.deploy.region", ""),
        ("agentcore.deploy.account", ""),
        ("agentcore.deploy.vpc_id", ""),
        ("agentcore.deploy.subnets", ""),
        ("agentcore.deploy.image_tag", ""),
        ("agentcore.deploy.store.LOREKEEPER_S3_KB_BUCKET", ""),
    ),
}
#: The store key that stands in for the bucket: a local store directory.
STORE_LOCAL_KEY = "agentcore.deploy.store.LOREKEEPER_LOCAL_KB_DIR"
#: The table of the AgentCore deploy's input, `[agentcore.deploy]`, and the most words a key's
#: comment may have.
DEPLOY_TABLE = "deploy"
#: The suffix of an operator file read as JSON, the form the overlay travels in.
JSON_SUFFIX = ".json"
COMMENT_MAX_WORDS = 10

#: Keys that name a path or an identity of the operator's machine: they never travel to AgentCore.
HOST_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "lorekeeper_python",
        "aws_profile",
        "orchestrator_runtime_arn",
        "agent_backend",
        "runs_dir",
        "artifacts_dir",
        "sandbox_container",
        "sandbox_image",
        "sandbox_cache_mount",
        "maven_cache_dir",
        "npm_cache_dir",
        "estate_source",
        "estate_names_file",
        "harness.runs_dir",
        "harness.corpus_dir",
        "harness.corpus_registry_dir",
        "harness.arm_cache_baseline",
    }
)

#: Tables an operator may add keys or sub-tables to that the project file does not list: a `*` segment
#: matches any name. `models.<role>` additionally takes `id` and every `[models]` key (checked apart).
OPEN_TABLES: tuple[tuple[str, ...], ...] = (
    ("role_images", "*"),
    ("pricing", "*", "*"),
    ("model_families", "*", "*"),
    ("mcp_servers", "*", "*"),
    ("agents", "*", "system_prompt"),
    ("deploy", "tags", "*"),
)

Path_ = str | Sequence[str]

_defaults_cache: dict[str, Any] | None = None
_defaults_overlays: list[dict[str, Any]] = []
_resolved_cache: dict[str | None, dict[str, Any]] = {}


# --- loading ------------------------------------------------------------------------------------


def _run_variable(key: str) -> str:
    return dict(MUST_HAVE_KEYS["run"]).get(key, "")


def must_have_refusal(key: str, env: Mapping[str, str] | None = None) -> str:
    """The sentence a reader raises when a must-have resolves empty: the key, the operator's file
    and the variable that may stand in."""
    variable = _run_variable(key)
    stand_in = f", or export {variable}" if variable else ""
    return (
        f"{key} is not set, and it is a must-have: the project file holds no value for it "
        f"because it is this machine's or this account's - set {key} in {operator_path(env)}"
        f"{stand_in} ({CONFIG_FILENAME.replace('.toml', '.example.toml')} lists the must-haves)"
    )


def _operator_value(key: str, env: Mapping[str, str] | None) -> Any:
    """`key` as the operator's file and the project file's scope give it for this process's backend
    - never an alias, never a session value."""
    environ = os.environ if env is None else env
    document = merged(env)
    backend = environ.get(BACKEND_ENV) or document.get("agent_backend") or ""
    try:
        environment: str | None = environment_for(str(backend))
    except ValueError:
        environment = None
    try:
        return lookup(resolve(document, environment), key)
    except KeyError:
        return None


def must_have(key: str, env: Mapping[str, str] | None = None, *, fallback: str = "") -> str:
    """A run must-have as a reader takes it: the variable, else the operator's file (resolved for
    the backend, so a hosted scope value counts), else `fallback` (the caller's alias); empty
    everywhere is a `ValueError` naming the key, the file and the variable - before any spend."""
    environ = os.environ if env is None else env
    variable = _run_variable(key)
    value = (variable and environ.get(variable)) or _operator_value(key, env) or fallback
    if not value or not isinstance(value, str):
        raise ValueError(must_have_refusal(key, env))
    return value


def missing_must_haves(
    env: Mapping[str, str] | None = None,
) -> tuple[list[tuple[str, str]], list[str]]:
    """`(run, deploy)`: the run must-haves neither the environment nor the operator's file gives
    (`(key, variable)`), and the deploy keys the operator's file leaves empty."""
    environ = os.environ if env is None else env
    run = [
        (key, variable)
        for key, variable in MUST_HAVE_KEYS["run"]
        if not (environ.get(variable) or _operator_value(key, env))
    ]
    document = resolve(merged(env), "agentcore")
    deploy = []
    for key, _variable in MUST_HAVE_KEYS["deploy"]:
        path = key.split(".")[1:]
        try:
            value = lookup(document, path)
        except KeyError:
            value = None
        if value:
            continue
        if key.endswith("LOREKEEPER_S3_KB_BUCKET"):
            try:
                if lookup(document, STORE_LOCAL_KEY.split(".")[1:]):
                    continue
            except KeyError:
                pass
        deploy.append(key)
    return run, deploy


def _load_json(path: Path) -> dict[str, Any]:
    """A `.json` operator file: the overlay as it travels into a container or a session."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        # ValueError like every other unreadable-file refusal of the loader: callers catch one class.
        raise ValueError(  # noqa: TRY004
            f"{path} must hold a JSON object, not {type(document).__name__}"
        )
    return document


def _load(path: Path) -> dict[str, Any]:
    if path.suffix == JSON_SUFFIX:
        return _load_json(path)
    try:
        # Binary and no `encoding=`: `tomllib.load` takes a binary file and decodes UTF-8 itself.
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path} is not valid TOML: {exc}") from exc


def load_defaults() -> dict[str, Any]:
    """The project file, parsed once per process; every caller gets its own copy."""
    global _defaults_cache
    if _defaults_cache is None:
        document = _load(DEFAULTS_PATH)
        for overlay in _defaults_overlays:
            document = deep_merge(document, overlay)
        _defaults_cache = document
    return copy.deepcopy(_defaults_cache)


@contextlib.contextmanager
def packaged_defaults_only() -> Iterator[None]:
    """The project file alone for the length of the block: registered overlays are set aside and
    put back, so a reader inside sees what the package ships."""
    global _defaults_cache
    held = list(_defaults_overlays)
    _defaults_overlays.clear()
    _defaults_cache = None
    _resolved_cache.clear()
    try:
        yield
    finally:
        _defaults_overlays[:] = held
        _defaults_cache = None
        _resolved_cache.clear()


def register_defaults_overlay(document: Mapping[str, Any]) -> None:
    """Lay `document` over the project file for this process, under the operator's overlay.

    For a package that ships its own defaults of keys the project file declares. Registering the
    same document again changes nothing; every value read afterwards sees the overlay.
    """
    global _defaults_cache
    overlay = copy.deepcopy(dict(document))
    if overlay in _defaults_overlays:
        return
    _defaults_overlays.append(overlay)
    _defaults_cache = None
    _resolved_cache.clear()


def operator_path(env: Mapping[str, str] | None = None) -> Path:
    """Where the operator's overlay is looked for: `AA_CONFIG`, else the name in the cwd."""
    environ = os.environ if env is None else env
    return Path(environ.get(CONFIG_PATH_ENV) or DEFAULT_OPERATOR_FILE)


def load_operator(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The operator's overlay, or `{}` when there is none. A malformed file is a `ValueError`."""
    path = operator_path(env)
    if not path.exists():
        return {}
    return _load(path)


def deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """`over` laid on `base`: tables merge key by key, anything else is replaced. New objects."""
    out = {key: copy.deepcopy(value) for key, value in base.items()}
    for key, value in over.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def merged(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The project file under the operator's overlay - scopes unresolved."""
    return deep_merge(load_defaults(), load_operator(env))


# --- scopes -------------------------------------------------------------------------------------


def environment_for(backend: str) -> str:
    """`docker` -> `local`, `agentcore` -> `agentcore`; any other word is a `ValueError`."""
    try:
        return BACKEND_ENVIRONMENTS[backend]
    except KeyError:
        raise ValueError(
            f"unknown backend {backend!r}: expected one of {sorted(BACKEND_ENVIRONMENTS)}"
        ) from None


def resolve(document: Mapping[str, Any], environment: str | None) -> dict[str, Any]:
    """The document one environment reads: the global tree with that scope table merged over it.

    Both scope tables are removed from the result. `environment=None` is the global tree alone.
    """
    if environment is not None and environment not in ENVIRONMENTS:
        raise ValueError(f"unknown environment {environment!r}: expected one of {ENVIRONMENTS}")
    base = {key: value for key, value in document.items() if key not in SCOPE_TABLES}
    scope = document.get(environment, {}) if environment is not None else {}
    return deep_merge(base, scope if isinstance(scope, Mapping) else {})


def _parts(path: Path_) -> tuple[str, ...]:
    return tuple(path.split(".")) if isinstance(path, str) else tuple(path)


def lookup(document: Mapping[str, Any], path: Path_) -> Any:
    """The value at a dotted path (or a sequence of keys); `KeyError` naming the path when absent."""
    node: Any = document
    for part in _parts(path):
        if not isinstance(node, Mapping) or part not in node:
            raise KeyError(f"no key {'.'.join(_parts(path))!r} in the configuration")
        node = node[part]
    return node


def default(path: Path_, environment: str | None = None) -> Any:
    """The project file's value at `path` for an environment (`None` = the global value).

    What the code's `DEFAULT_*` aliases read: the packaged file only, never the operator's overlay.
    """
    if environment not in _resolved_cache:
        _resolved_cache[environment] = resolve(load_defaults(), environment)
    return copy.deepcopy(lookup(_resolved_cache[environment], path))


def _has(document: Mapping[str, Any], path: tuple[str, ...]) -> bool:
    try:
        lookup(document, path)
    except KeyError:
        return False
    return True


def origin(
    path: Path_,
    environment: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Which layer the resolved value at `path` comes from.

    `operator[<env>]`, `defaults[<env>]` for a scope key; `operator` or `defaults` for a global
    one. `KeyError` when no layer has the path.
    """
    parts = _parts(path)
    operator, defaults = load_operator(env), load_defaults()
    if environment is not None:
        scoped = (environment, *parts)
        if _has(operator, scoped):
            return f"operator[{environment}]"
        if _has(defaults, scoped):
            return f"defaults[{environment}]"
    if parts[0] not in SCOPE_TABLES:
        if _has(operator, parts):
            return "operator"
        if _has(defaults, parts):
            return "defaults"
    raise KeyError(f"no key {'.'.join(parts)!r} in the configuration")


# --- checks -------------------------------------------------------------------------------------


def leaf_paths(
    document: Mapping[str, Any], prefix: tuple[str, ...] = ()
) -> dict[tuple[str, ...], Any]:
    """Every key that holds a value (not a table), by its path, in document order."""
    out: dict[tuple[str, ...], Any] = {}
    for key, value in document.items():
        if isinstance(value, Mapping):
            out.update(leaf_paths(value, (*prefix, key)))
        else:
            out[(*prefix, key)] = value
    return out


class _ValueScanner:
    """Tracks whether a TOML value is still open at the end of a line: brackets and `\"\"\"` strings."""

    def __init__(self) -> None:
        self.depth = 0
        self.multiline: str | None = None

    @property
    def open(self) -> bool:
        return self.depth > 0 or self.multiline is not None

    def feed(self, text: str) -> None:
        i = 0
        while i < len(text):
            if self.multiline is not None:
                if self.multiline == '"""' and text[i] == "\\":
                    i += 2
                    continue
                if text.startswith(self.multiline, i):
                    self.multiline = None
                    i += 3
                    continue
                i += 1
                continue
            char = text[i]
            if text.startswith(('"""', "'''"), i):
                self.multiline = text[i : i + 3]
                i += 3
            elif char == '"':
                i += 1
                while i < len(text) and text[i] != '"':
                    i += 2 if text[i] == "\\" else 1
                i += 1
            elif char == "'":
                end = text.find("'", i + 1)
                i = len(text) if end < 0 else end + 1
            elif char == "#":
                return
            else:
                self.depth += (char in "[{") - (char in "]}")
                i += 1


def _comment_findings(text: str) -> list[str]:
    """A comment line of at most `COMMENT_MAX_WORDS` words directly above every key and table."""
    findings: list[str] = []
    scanner = _ValueScanner()
    comment: str | None = None
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if scanner.open:
            scanner.feed(raw)
            continue
        if not line:
            comment = None
            continue
        if line.startswith("#"):
            comment = line.lstrip("#").strip()
            continue
        if line.startswith("["):
            name = line.split("#", 1)[0].strip()
        else:
            key, _, value = raw.partition("=")
            name = key.strip()
            scanner.feed(value)
        shown = f"`{name}`"
        if comment is None:
            findings.append(f"line {number}: {shown} has no comment line directly above it")
        elif len(comment.split()) > COMMENT_MAX_WORDS:
            findings.append(
                f"line {number}: the comment above {shown} has {len(comment.split())} words "
                f"(at most {COMMENT_MAX_WORDS})"
            )
        comment = None
    return findings


def _kind(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return type(value).__name__


def _article(value: Any) -> str:
    name = type(value).__name__
    return f"an {name}" if name[0] in "aeiou" else f"a {name}"


def _scope_findings(document: Mapping[str, Any]) -> list[str]:
    """A scope key never repeats the global value; one value in both scopes is a global."""
    findings: list[str] = []
    global_leaves = leaf_paths(resolve(document, None))
    scoped = {
        scope: leaf_paths(document[scope])
        for scope in SCOPE_TABLES
        if isinstance(document.get(scope), Mapping)
    }
    for scope, leaves in scoped.items():
        for path, value in leaves.items():
            if path not in global_leaves:
                continue
            dotted = ".".join(path)
            if _kind(value) != _kind(global_leaves[path]):
                findings.append(
                    f"`{scope}.{dotted}` is {_article(value)} where the global `{dotted}` is "
                    f"{_article(global_leaves[path])}"
                )
            elif value == global_leaves[path]:
                findings.append(f"`{scope}.{dotted}` repeats the global value of `{dotted}`")
    if len(scoped) == len(SCOPE_TABLES):
        first, second = (scoped[scope] for scope in SCOPE_TABLES)
        for path, value in first.items():
            if path in second and path not in global_leaves and second[path] == value:
                findings.append(
                    f"`{'.'.join(path)}` has the same value in [{SCOPE_TABLES[0]}] and "
                    f"[{SCOPE_TABLES[1]}] and no global: write it once, globally"
                )
    return findings


def check_document(text: str) -> list[str]:
    """Every rule the project file keeps that `text` breaks; `[]` when it keeps them all."""
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return [f"not valid TOML: {exc}"]
    return [*_comment_findings(text), *_scope_findings(document)]


def _open(path: tuple[str, ...]) -> bool:
    for pattern in OPEN_TABLES:
        if len(path) >= len(pattern) and all(
            want in ("*", got) for want, got in zip(pattern, path, strict=False)
        ):
            return True
    return False


def unknown_keys(operator: Mapping[str, Any]) -> list[str]:
    """The operator file's keys the project file does not know, sorted. Named, never refused."""
    defaults = load_defaults()
    model_keys = {"id", *(k for k, v in defaults["models"].items() if not isinstance(v, Mapping))}
    unknown: list[str] = []

    def visit(tree: Mapping[str, Any], known: Mapping[str, Any], label: str) -> None:
        for path in leaf_paths(tree):
            if _has(known, path) or _open(path):
                continue
            if len(path) == 3 and path[0] == "models" and path[2] in model_keys:
                continue
            unknown.append(label + ".".join(path))

    visit(resolve(operator, None), resolve(defaults, None), "")
    for scope in SCOPE_TABLES:
        if isinstance(operator.get(scope), Mapping):
            visit(operator[scope], resolve(defaults, scope), f"{scope}.")
    return sorted(unknown)


# --- readers ------------------------------------------------------------------------------------
#
# Every key of the project file is read by code: a key nothing reads is
# decoration, and a file that documents a setting the code decides by itself misleads its reader.
# `unread_keys` finds each leaf's reader in the scanned packages' sources, two ways:
#
# * a call of one of `PATH_READERS` whose first argument spells the key's path as string literals
#   (`project_config.default("containers.home")`, `harness_config.value("gate.width", ...)`,
#   `tunable("status_probe_s")`, a tuple path whose names are module-level string constants);
# * a table in `TABLE_READERS`, read whole by the function named there - the key's own name must
#   then be a string literal inside that function (or the function reads every key of the table by
#   iteration, `every_key`, and names the table).

#: The packages whose sources are scanned, beside this file's own directory.
SOURCE_PACKAGES: tuple[str, ...] = ("autonomous_agent", "extensions")
#: Directories of those packages that hold no reader: tests and recorded runs.
_UNSCANNED_DIRS: frozenset[str] = frozenset({"tests", "runs", "__pycache__"})

#: Call names whose first argument is a path of the project file, and the prefix the reader adds.
#: `(module the name is imported from or accessed on, attribute)` -> prefix.
PATH_READERS: dict[tuple[str, str], str] = {
    ("project_config", "default"): "",
    ("project_config", "lookup"): "",
    ("harness_config", "default"): "harness.",
    ("harness_config", "value"): "harness.",
    ("constants", "tunable"): "",
}
#: Local helpers that read a path built from their own arguments, per source file: the helper's
#: name -> the path templates it reads (`{0}` the first positional argument, `{name}` a keyword).
LOCAL_PATH_READERS: dict[str, dict[str, tuple[str, ...]]] = {
    "autonomous_agent/config.py": {
        "_default": ("{0}",),
        "scoped": ("{0}",),
        "scoped_default": ("{0}",),
        "_family_table": ("model_families.*.{0}",),
        "_role_default": ("models.{1}", "models.*.{1}", "models.{global_key}"),
        "code_default": ("models.{1}", "models.*.{1}"),
        "text": ("{1}",),
    },
    "autonomous_agent/roles/factory.py": {"agent_section": ("agents.*.{1}_file",)},
    "autonomous_agent/harness/arm_run.py": {"cfg": ("harness.{0}",)},
    "autonomous_agent/harness/gate_slots.py": {"_limit": ("harness.{2}",)},
    "autonomous_agent/toolchain.py": {"_configured": ("toolchains.{0}.{1}",)},
    "autonomous_agent/guardrails/hooks.py": {"_configured": ("guardrails.{0}",)},
    "autonomous_agent/guardrails/answers.py": {"_configured": ("guardrails.{0}",)},
    "autonomous_agent/build_commands.py": {"_configured": ("guardrails.commands.{0}",)},
    "extensions/agentcore/constants.py": {"tunable": ("{0}",)},
}
#: Module-level dictionaries whose values name keys a loop then reads, per source file: the
#: dictionary's name -> the template each value (or a tuple value's first element) fills as `{0}`.
DICT_PATH_READERS: dict[str, dict[str, str]] = {
    "autonomous_agent/guardrails/hooks.py": {"CONFIGURED_TABLES": "guardrails.{0}"},
    "autonomous_agent/build_commands.py": {"CONFIGURED_TABLES": "guardrails.commands.{0}"},
}


class TableReader:
    """One table of the project file read whole: `pattern` (a `*` segment matches any name), the
    `readers` (`package/module.py:function`, `:<module>` for module-level code) and whether the
    reader takes every key by iteration (`every_key`) rather than naming each."""

    def __init__(
        self, pattern: tuple[str, ...], readers: tuple[str, ...], *, every_key: bool = False
    ) -> None:
        self.pattern = pattern
        self.readers = readers
        self.every_key = every_key

    def matches(self, table: tuple[str, ...]) -> bool:
        return len(table) == len(self.pattern) and all(
            want in ("*", got) for want, got in zip(self.pattern, table, strict=True)
        )


#: The tables read whole, each with the function that reads it.
TABLE_READERS: tuple[TableReader, ...] = (
    TableReader(
        (),
        (
            "extensions/agentcore/aws_profile.py:<module>",
            "extensions/agentcore/client.py:<module>",
        ),
    ),
    TableReader(("role_images",), ("autonomous_agent/config.py:_role_images",), every_key=True),
    TableReader(("pricing", "*"), ("autonomous_agent/pricing.py:_card",)),
    TableReader(
        ("mcp_servers", "lorekeeper"),
        (
            "autonomous_agent/grounding/lorekeeper.py:lorekeeper_server_parameters",
            "autonomous_agent/grounding/mcp_servers.py:declaration",
        ),
    ),
    TableReader(
        ("agents", "*"),
        (
            "autonomous_agent/roles/factory.py:agent_prompt",
            "autonomous_agent/roles/factory.py:approved_tools",
            "autonomous_agent/roles/factory.py:agent_soft",
        ),
    ),
    TableReader(
        ("agents", "developer_test_preflight"),
        ("autonomous_agent/nodes/test_preflight.py:preflight_template",),
        every_key=True,
    ),
    TableReader(
        ("harness", "arms"),
        (
            "autonomous_agent/harness/abx_harness.py:arm_settings_document",
            "autonomous_agent/harness/abx_harness.py:agent_arm_argv",
        ),
    ),
    TableReader(
        ("harness", "arms", "*"), ("autonomous_agent/harness/abx_harness.py:agent_arm_argv",)
    ),
    TableReader(
        ("harness", "arms", "x"), ("autonomous_agent/harness/abx_harness.py:arm_x_surface",)
    ),
    TableReader(("deploy",), ("extensions/agentcore/deploy_config.py:DeployConfig.from_mapping",)),
    TableReader(
        ("deploy", "store"), ("extensions/agentcore/deploy_config.py:_store",), every_key=True
    ),
)


def _scannable(root: Path) -> Iterator[Path]:
    for package in SOURCE_PACKAGES:
        for path in sorted((root / package).rglob("*.py")):
            if not _UNSCANNED_DIRS.intersection(path.relative_to(root).parts):
                yield path


def _path_argument(node: Any, constants: Mapping[str, str]) -> tuple[str, ...] | None:
    """A call's first argument as a path: a dotted string literal, or a tuple of string literals and
    module-level string constants (an unresolved name is the wildcard `*`)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return tuple(node.value.split("."))
    if isinstance(node, ast.JoinedStr):
        text = "".join(
            part.value if isinstance(part, ast.Constant) and isinstance(part.value, str) else "*"
            for part in node.values
        )
        return tuple(text.split("."))
    if isinstance(node, ast.Tuple):
        parts: list[str] = []
        for element in node.elts:
            if isinstance(element, ast.Constant) and isinstance(element.value, str):
                parts.append(element.value)
            elif isinstance(element, ast.Name):
                parts.append(constants.get(element.id, "*"))
            else:
                return None
        return tuple(parts)
    return None


def _fill(template: str, call: Any, constants: Mapping[str, str]) -> tuple[str, ...] | None:
    """A local helper's path template with the call's literal arguments filled in, or `None` when
    an argument the template needs is not a literal."""
    values: dict[str, str] = {}
    for index, argument in enumerate(call.args):
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            values[str(index)] = argument.value
        elif isinstance(argument, ast.Name) and argument.id in constants:
            values[str(index)] = constants[argument.id]
    for keyword in call.keywords:
        if (
            keyword.arg
            and isinstance(keyword.value, ast.Constant)
            and isinstance(keyword.value.value, str)
        ):
            values[keyword.arg] = keyword.value.value
    parts: list[str] = []
    for part in template.split("."):
        opened, closed = part.find("{"), part.find("}")
        if opened < 0:
            parts.append(part)
            continue
        name = part[opened + 1 : closed]
        if name not in values:
            return None
        parts.extend((part[:opened] + values[name] + part[closed + 1 :]).split("."))
    return tuple(parts)


def literal_reads(root: Path | None = None) -> dict[tuple[str, ...], str]:
    """Every path a `PATH_READERS` call names in the sources, with the first place that reads it
    (`file:line`). Scope-free: a path is what the reader asks for, whatever the environment."""
    base = PACKAGE_DIR.parent if root is None else root
    reads: dict[tuple[str, ...], str] = {}
    for path in _scannable(base):
        relative = path.relative_to(base).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported: dict[str, tuple[str, str]] = {}
        constants: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    imported[alias.asname or alias.name] = (node.module.split(".")[-1], alias.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = node.value
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    for target in targets:
                        if isinstance(target, ast.Name):
                            constants[target.id] = value.value
        local = LOCAL_PATH_READERS.get(relative, {})
        for name, template in DICT_PATH_READERS.get(relative, {}).items():
            for node in tree.body:
                value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
                targets = (
                    node.targets
                    if isinstance(node, ast.Assign)
                    else [node.target] if isinstance(node, ast.AnnAssign) else []
                )
                if not isinstance(value, ast.Dict) or not any(
                    isinstance(target, ast.Name) and target.id == name for target in targets
                ):
                    continue
                for item in value.values:
                    first = item.elts[0] if isinstance(item, ast.Tuple) and item.elts else item
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        full = tuple(template.format(first.value).split("."))
                        reads.setdefault(full, f"{relative}:{item.lineno}")
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call):
                continue
            function = call.func
            if isinstance(function, ast.Name) and function.id in local:
                for template in local[function.id]:
                    filled = _fill(template, call, constants)
                    if filled is not None and filled[-1] != "*":
                        reads.setdefault(filled, f"{relative}:{call.lineno}")
                continue
            if not call.args:
                continue
            prefix: str | None = None
            if isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name):
                prefix = PATH_READERS.get((function.value.id, function.attr))
            elif isinstance(function, ast.Name) and function.id in imported:
                prefix = PATH_READERS.get(imported[function.id])
            if prefix is None:
                continue
            parts = _path_argument(call.args[0], constants)
            if parts is None:
                continue
            full = (*(prefix.rstrip(".").split(".") if prefix else ()), *parts)
            # A path whose last segment is not spelled (a forwarding helper's own call) names no key.
            if full[-1] != "*":
                reads.setdefault(full, f"{relative}:{call.lineno}")
    return reads


def _function_strings(root: Path, reader: str) -> set[str] | None:
    """The string literals inside one reader (`package/module.py:qualified.name`, `:<module>` for
    the module's top level), or `None` when the file or the function is not there."""
    file, _, name = reader.partition(":")
    path = root / file
    if not path.exists():
        return None
    tree = ast.parse(path.read_text(encoding="utf-8"))
    scope: Any = tree
    if name != "<module>":
        for part in name.split("."):
            for node in ast.walk(scope):
                if (
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and node.name == part
                ):
                    scope = node
                    break
            else:
                return None
    return {
        node.value
        for node in ast.walk(scope)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def _matches_read(path: tuple[str, ...], read: tuple[str, ...]) -> bool:
    return len(path) == len(read) and all(
        want in ("*", got) for want, got in zip(read, path, strict=True)
    )


def reader_of(
    path: tuple[str, ...],
    reads: Mapping[tuple[str, ...], str],
    root: Path | None = None,
) -> str | None:
    """Where the leaf at `path` (scope table stripped) is read, or `None` when nothing reads it."""
    base = PACKAGE_DIR.parent if root is None else root
    for read, place in reads.items():
        if _matches_read(path, read):
            return place
    table, key = path[:-1], path[-1]
    for entry in TABLE_READERS:
        if not entry.matches(table):
            continue
        for reader in entry.readers:
            strings = _function_strings(base, reader)
            if strings is None:
                continue
            if key in strings or (entry.every_key and strings.intersection(table)):
                return reader
    return None


def sources_present(root: Path | None = None) -> bool:
    """Whether the scanned packages' sources sit beside this file (not so in an agent image)."""
    base = PACKAGE_DIR.parent if root is None else root
    return all((base / package).is_dir() for package in SOURCE_PACKAGES)


def unread_keys(document: Mapping[str, Any] | None = None, root: Path | None = None) -> list[str]:
    """The project file's keys no code reads, as dotted paths with their scope table, sorted."""
    tree = load_defaults() if document is None else document
    reads = literal_reads(root)
    unread: list[str] = []
    for path in leaf_paths(tree):
        bare = path[1:] if path[0] in SCOPE_TABLES else path
        if reader_of(bare, reads, root) is None:
            unread.append(".".join(path))
    return sorted(unread)


# --- the overlay that travels -------------------------------------------------------------------


def _without(tree: Mapping[str, Any], dropped: set[tuple[str, ...]]) -> dict[str, Any]:
    """`tree` without the paths of `dropped` (a leaf or a whole table); emptied tables go too."""

    def visit(node: Mapping[str, Any], prefix: tuple[str, ...]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in node.items():
            path = (*prefix, key)
            if path in dropped:
                continue
            if isinstance(value, Mapping):
                kept = visit(value, path)
                if kept:
                    out[key] = kept
            else:
                out[key] = copy.deepcopy(value)
        return out

    return visit(tree, ())


def host_only_paths(document: Mapping[str, Any]) -> list[str]:
    """The paths of `document` that may not leave the operator's machine, sorted: a
    `HOST_ONLY_KEYS` key, globally or under a scope table, and a `deploy` table (the deploy's input
    is read on the operator's machine only)."""
    found: set[str] = set()

    def visit(tree: Mapping[str, Any], label: str) -> None:
        if DEPLOY_TABLE in tree:
            found.add(f"{label}{DEPLOY_TABLE}")
        for path in leaf_paths(tree):
            dotted = ".".join(path)
            for key in HOST_ONLY_KEYS:
                if dotted == key or dotted.startswith(f"{key}."):
                    found.add(f"{label}{key}")

    visit({key: value for key, value in document.items() if key not in SCOPE_TABLES}, "")
    for scope in SCOPE_TABLES:
        if isinstance(document.get(scope), Mapping):
            visit(document[scope], f"{scope}.")
    return sorted(found)


def forwardable(document: Mapping[str, Any], environment: str) -> dict[str, Any]:
    """What of an operator's overlay travels to where a role runs in `environment`.

    The operator's own keys resolved for that environment - the operator's scope table over the
    operator's global keys, the other scope table dropped - without `HOST_ONLY_KEYS`, the deploy
    input and the keys nothing reads (`unknown_keys`). The scope table rides beside the resolved
    keys, so on the receiving side an operator's scope key still replaces the project file's. `{}`
    when nothing is left: the caller then writes no file and names none. Applying it to its own
    answer changes nothing.
    """
    if environment not in ENVIRONMENTS:
        raise ValueError(f"unknown environment {environment!r}: expected one of {ENVIRONMENTS}")
    dropped = {
        tuple(path.split(".")) for path in (*host_only_paths(document), *unknown_keys(document))
    }
    kept = _without(document, dropped)
    scope = kept.get(environment)
    scope = dict(scope) if isinstance(scope, Mapping) else {}
    out = deep_merge({k: v for k, v in kept.items() if k not in SCOPE_TABLES}, scope)
    if scope:
        out[environment] = scope
    return out


def forwarded_keys(document: Mapping[str, Any]) -> list[str]:
    """The dotted names of what `forwardable` returned, sorted, each once (scope table apart)."""
    return sorted(".".join(path) for path in leaf_paths(resolve(document, None)))


# --- command line -------------------------------------------------------------------------------


def _flat(document: Mapping[str, Any]) -> Iterator[tuple[str, Any]]:
    for path, value in leaf_paths(document).items():
        yield ".".join(path), value


def _show(environment: str | None, with_origin: bool) -> int:
    for dotted, value in _flat(resolve(merged(), environment)):
        line = f"{dotted} = {json.dumps(value, ensure_ascii=False)}"
        if with_origin:
            line += f"  # {origin(dotted.split('.'), environment)}"
        print(line)
    return 0


def _server_findings(document: Mapping[str, Any]) -> list[str]:
    """What the `[mcp_servers.*]` declarations get wrong; `[]` where this file runs alone."""
    try:
        servers = importlib.import_module("autonomous_agent.grounding.mcp_servers")
    except ImportError:
        return []
    return list(servers.findings(document))


def _plugin_hints() -> list[str]:
    """The plugins of the checkout that are not installed; `[]` where this file runs alone."""
    try:
        hint = importlib.import_module("autonomous_agent.harness.plugin_hint")
    except ImportError:
        return []
    return list(hint.hint_lines(hint.checkout_root()))


def _check(path: Path | None) -> int:
    """Validate the project file (or `path`); without a file, name the uninstalled plugins too."""
    code = _checked(path)
    if path is None:
        for line in _plugin_hints():
            print(line)
    return code


def _checked(path: Path | None) -> int:
    target = DEFAULTS_PATH if path is None else path
    findings = check_document(target.read_text(encoding="utf-8"))
    if findings:
        for finding in findings:
            print(f"{target}: {finding}", file=sys.stderr)
        return 1
    # Without a file the operator's overlay is read with the project file.
    servers = _server_findings(merged() if path is None else _load(target))
    if servers:
        for finding in servers:
            print(f"{target}: {finding}", file=sys.stderr)
        return 1
    if path is None and sources_present():
        unread = unread_keys()
        if unread:
            for key in unread:
                print(f"{target}: `{key}` is read by no code", file=sys.stderr)
            return 1
    print(f"project file ok: {target}")
    if path is not None:
        return 0
    for key in unknown_keys(load_operator()):
        print(f"unknown key in {operator_path()}: {key} (not read)")
    # The must-haves. A run one that neither the operator's file nor the environment gives
    # fails the check; the deploy ones are named and leave the exit code alone (not every box deploys).
    run, deploy = missing_must_haves()
    for key, variable in run:
        print(f"must-have not set: {key} (set it in {operator_path()} or {variable})")
    for key in deploy:
        print(f"must-have for a deploy not set: {key} (set it in {operator_path()})")
    return 1 if run else 0


def main(argv: Sequence[str] | None = None) -> int:
    """`show` prints the effective configuration; `check` validates the project file. 0 or 1."""
    parser = argparse.ArgumentParser(
        prog="python -m autonomous_agent.project_config",
        description="Show or check the project configuration file (autonomous_agent/defaults.toml).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("show", help="print every effective key as `path = value`")
    show.add_argument(
        "--env", choices=ENVIRONMENTS, default=None, help="resolve for this environment"
    )
    show.add_argument("--origin", action="store_true", help="append the layer each value came from")
    check = commands.add_parser("check", help="validate the project file's comment and scope rules")
    check.add_argument("--file", type=Path, default=None, help="a file to check instead")
    args = parser.parse_args(argv)
    if args.command == "show":
        return _show(args.env, args.origin)
    return _check(args.file)


if __name__ == "__main__":
    raise SystemExit(main())
