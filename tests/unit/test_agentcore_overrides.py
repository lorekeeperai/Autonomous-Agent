"""The overrides
document, its precedence over the image defaults and the type's config, and the generated schema.

Four refusal classes (an unknown `Settings` key, an unknown `RoleModel` field, a secret or host-only
`env` name, a `harness` key the parser does not know - plus `memory` and the top level), the
precedence `image < config < overrides` with a source per field, `harness` values that go through
the parser's own `type`/`choices`, and a committed `overrides.schema.json` that equals a fresh
generation and validates the same documents the parser accepts and refuses.

Hermetic: no AWS, no docker; `autonomous_agent.harness.arm_run.build_parser` is imported inside a helper
because it is heavy. `jsonschema` is a transitive dependency of the venv, so the validation half is
`importorskip`-guarded and the modules under test never import it.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import RoleModel, Settings
from autonomous_agent.containers import CREDENTIAL_KEYS
from autonomous_agent.credentials import STORE_CREDENTIAL_KEYS
from extensions.agentcore import overrides as ov
from extensions.agentcore import schema as sc
from tests.harness.launch_support import SAMPLE_TASK, register_sample_task

ROOT = Path(__file__).resolve().parents[2]
DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"
#: The registered task a `harness.tasks` override of these tests names.
TASK_ID = SAMPLE_TASK.id


@pytest.fixture(autouse=True)
def _sample_task(monkeypatch: pytest.MonkeyPatch) -> None:
    register_sample_task(monkeypatch)


#: Each refused document with the key its `ValueError` must name - one per refusal class plus
#: the other secret names, a non-prefixed env key and a wrong type.
REFUSED: dict[str, tuple[dict[str, Any], str]] = {
    "unknown settings key": ({"settings": {"nope": 1}}, "nope"),
    "unknown model field": ({"models": {"developer": {"nope": 1}}}, "nope"),
    "env credential": ({"env": {"AWS_SECRET_ACCESS_KEY": "x"}}, "AWS_SECRET_ACCESS_KEY"),
    "env store profile": ({"env": {"LOREKEEPER_AWS_PROFILE": "p"}}, "LOREKEEPER_AWS_PROFILE"),
    "env interpreter": ({"env": {"LOREKEEPER_PYTHON": "/x"}}, "LOREKEEPER_PYTHON"),
    "env store key": (
        {"env": {"LOREKEEPER_AWS_SECRET_ACCESS_KEY": "x"}},
        "LOREKEEPER_AWS_SECRET_ACCESS_KEY",
    ),
    "env foreign prefix": ({"env": {"HOME": "/tmp"}}, "HOME"),
    "env non-string": ({"env": {"AA_SEGMENT_BATCH": 3}}, "AA_SEGMENT_BATCH"),
    "harness unknown": ({"harness": {"nope": 1}}, "nope"),
    "harness bad choice": ({"harness": {"layout": "flat"}}, "layout"),
    "harness flag not bool": ({"harness": {"dry_run": "yes"}}, "dry_run"),
    "memory other": ({"memory": {"other": True}}, "other"),
    "memory not bool": ({"memory": {"cross_invocation": "yes"}}, "cross_invocation"),
    "unknown top-level": ({"other": {}}, "other"),
    "settings wrong type": ({"settings": {"segment_batch": "3"}}, "segment_batch"),
    "settings bad mode": ({"settings": {"mode": "loud"}}, "mode"),
    "settings path not string": ({"settings": {"runs_dir": 5}}, "runs_dir"),
    "models role not object": ({"models": {"developer": "fast"}}, "developer"),
}

VALID: dict[str, Any] = {
    "settings": {
        "segment_batch": 7,
        "mode": "interactive",
        "runs_dir": "/mnt/aa/runs",
        "maven_cache_dir": None,
        "role_images": {"developer": "aa-developer:2026-09"},
        "models": {"business": {"id": "us.anthropic.claude-fable-5-1", "temperature": None}},
    },
    "models": {"developer": {"max_tokens": 64000, "temperature": 0.2}},
    "env": {"AA_SEGMENT_WIDTH": "4", "LOREKEEPER_S3_KB_BUCKET": "kb"},
    "harness": {
        "arm": "a+x",
        "tasks": [TASK_ID],
        "agent_timeout": 1200,
        "dry_run": True,
    },
    "memory": {"cross_invocation": False},
}


def _parser() -> argparse.ArgumentParser:
    from autonomous_agent.harness.arm_run import build_parser

    return build_parser()


def _base() -> Settings:
    return Settings(
        lorekeeper_python=Path("/opt/lk/bin/python"),
        models={
            "business": RoleModel(id="b"),
            "architect_design": RoleModel(id="a", read_timeout=900),
            "developer": RoleModel(id="d", max_tokens=1000),
        },
    )


def _settings_field_names() -> set[str]:
    return {f.name for f in dataclasses.fields(Settings)}


def _imported_modules(source: str) -> set[str]:
    """The top-level package of every import in `source`, at any depth."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_parse_refuses_unknown_and_secret_keys() -> None:
    parser = _parser()
    for name, (document, key) in REFUSED.items():
        with pytest.raises(ValueError, match=re.escape(key)):
            ov.parse_overrides(document, parser=parser)
        print(f"refused: {name}")

    # The refused env names are the product's own constants, not a list typed here.
    assert CREDENTIAL_KEYS <= ov.REFUSED_ENV_KEYS
    assert STORE_CREDENTIAL_KEYS <= ov.REFUSED_ENV_KEYS
    assert {"LOREKEEPER_AWS_PROFILE", "LOREKEEPER_PYTHON"} <= ov.REFUSED_ENV_KEYS
    # `unset_reason` is the resolver's carry-over, not configuration: refused like an unknown field.
    with pytest.raises(ValueError, match="unset_reason"):
        ov.parse_overrides({"models": {"developer": {"unset_reason": "x"}}})
    # A document that is not an object, and sections that are not objects.
    with pytest.raises(ValueError, match="object"):
        ov.parse_overrides(["settings"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="settings"):
        ov.parse_overrides({"settings": 3})

    # The valid document parses into the five sections; `None` and `{}` are the empty overrides.
    parsed = ov.parse_overrides(VALID, parser=parser)
    assert parsed.settings["segment_batch"] == 7
    assert parsed.models == {"developer": {"max_tokens": 64000, "temperature": 0.2}}
    assert parsed.env == {"AA_SEGMENT_WIDTH": "4", "LOREKEEPER_S3_KB_BUCKET": "kb"}
    assert parsed.harness["arm"] == "a+x" and parsed.harness["tasks"] == [TASK_ID]
    assert parsed.memory == {"cross_invocation": False} and parsed.cross_invocation is False
    assert ov.parse_overrides(None) == ov.parse_overrides({}) == ov.Overrides()
    assert ov.parse_overrides(None).cross_invocation is False
    assert json.loads(json.dumps(parsed.to_json())) == parsed.to_json()
    assert ov.parse_overrides(parsed.to_json(), parser=parser) == parsed
    # Every `Settings` field is an admitted `settings` key; the `models` fields are the RoleModel's.
    assert set(ov.SETTINGS_SHAPES) == _settings_field_names()
    assert set(ov.ROLE_MODEL_FIELDS) == {
        "id",
        "temperature",
        "max_tokens",
        "prompt_cache",
        "read_timeout",
        "thinking_display",
        "effort",
        "retry_attempts",
        "service_retry_attempts",
    }


def test_merge_precedence_and_sources() -> None:
    base = _base()
    config = {
        "segment_batch": 5,
        "max_concurrent_developers": 4,
        "aws_region": "eu-west-1",
        "models": {"business": {"id": "b-config", "max_tokens": 2000, "unset_reason": ""}},
    }
    overrides = ov.parse_overrides(
        {
            "settings": {"segment_batch": 7, "runs_dir": "/mnt/aa/runs"},
            "models": {"developer": {"max_tokens": 64000}},
        }
    )
    merged = ov.merge_settings(base, config, overrides)
    settings, sources = merged.settings, merged.sources

    # The override wins; the config beats the image; the image is what nobody touched.
    assert settings.segment_batch == 7 and sources["segment_batch"] == "overrides"
    assert (
        settings.max_concurrent_developers == 4 and sources["max_concurrent_developers"] == "config"
    )
    assert settings.aws_region == "eu-west-1" and sources["aws_region"] == "config"
    assert (
        settings.execution_timeout_seconds == 3600
        and sources["execution_timeout_seconds"] == "image"
    )
    assert settings.runs_dir == Path("/mnt/aa/runs") and sources["runs_dir"] == "overrides"
    assert (
        settings.lorekeeper_python == base.lorekeeper_python
        and sources["lorekeeper_python"] == "image"
    )
    assert isinstance(settings, Settings) and isinstance(settings.runs_dir, Path)

    # A `models.<role>` override replaces that role's named fields only.
    developer = settings.models["developer"]
    assert developer.max_tokens == 64000 and developer.id == "d"
    assert developer.read_timeout == base.models["developer"].read_timeout
    assert sources["models.developer.max_tokens"] == "overrides"
    assert sources["models.developer.id"] == "image"
    assert sources["models.developer.read_timeout"] == "image"
    # The config's `settings.models` is the same per-role overlay, one layer lower; `unset_reason`
    # rides along in a `settings_to_json` dump and is ignored there.
    business = settings.models["business"]
    assert business.id == "b-config" and business.max_tokens == 2000
    assert (
        sources["models.business.id"] == "config"
        and sources["models.business.max_tokens"] == "config"
    )
    assert sources["models.business.read_timeout"] == "image"
    assert settings.models["architect_design"] == base.models["architect_design"]
    assert sources["models.architect_design.read_timeout"] == "image"

    # Every `Settings` field has a source, `models` as `models.<role>.<field>`.
    assert set(sources) >= _settings_field_names() - {"models"}
    assert "models" not in sources
    for role in settings.models:
        for name in ov.ROLE_MODEL_FIELDS:
            assert sources[f"models.{role}.{name}"] in {"image", "config", "overrides"}
    assert set(sources.values()) <= {"image", "config", "overrides"}
    assert list(sources) == sorted(sources)

    # No config and empty overrides: the image settings, byte for byte, every source `image`.
    untouched = ov.merge_settings(base, None, ov.Overrides())
    assert untouched.settings == base
    assert set(untouched.sources.values()) == {"image"}

    # A new role needs its id; the config layer is validated like the overrides' `settings`.
    with pytest.raises(ValueError, match="models.researcher"):
        ov.merge_settings(base, None, ov.Overrides(models={"researcher": {"max_tokens": 1}}))
    added = ov.merge_settings(base, None, ov.Overrides(models={"researcher": {"id": "r"}}))
    assert added.settings.models["researcher"] == RoleModel(id="r")
    assert added.sources["models.researcher.id"] == "overrides"
    with pytest.raises(ValueError, match="nope"):
        ov.merge_settings(base, {"nope": 1}, ov.Overrides())
    with pytest.raises(ValueError, match="segment_batch"):
        ov.merge_settings(base, {"segment_batch": "5"}, ov.Overrides())


def test_harness_args_go_through_the_parser() -> None:
    parser = _parser()
    defaults = parser.parse_args([])
    overrides = ov.parse_overrides(
        {
            "harness": {
                "arm": "a+x",
                "tasks": TASK_ID,
                "agent_timeout": 1200,
            }
        },
        parser=parser,
    )
    ns = ov.harness_args(overrides, parser)
    assert isinstance(ns, argparse.Namespace)
    assert ns.arm == ("a", "x")
    assert tuple(task.id for task in ns.tasks) == (TASK_ID,)
    assert ns.agent_timeout == 1200 and type(ns.agent_timeout) is int
    # Everything else is the parser's own default, already through its `type`.
    for dest, value in vars(defaults).items():
        if dest not in overrides.harness:
            assert getattr(ns, dest) == value, dest
    assert ns.maven_timeout == defaults.maven_timeout and ns.dry_run is False

    # Arrays join into the option's own syntax; flags take booleans; ints may arrive as JSON numbers.
    arrays = ov.parse_overrides(
        {
            "harness": {
                "arm": ["x", "a"],
                "tasks": [TASK_ID],
                "dry_run": True,
            }
        },
        parser=parser,
    )
    ns2 = ov.harness_args(arrays, parser)
    assert ns2.arm == ("a", "x") and ns2.dry_run is True
    assert tuple(task.id for task in ns2.tasks) == (TASK_ID,)

    # The parser's refusals surface as `ValueError`s naming the key: an unknown choice, a bad arm, an
    # unknown task, a non-integer, an unknown dest on a hand-built `Overrides`.
    with pytest.raises(ValueError, match="layout"):
        ov.harness_args(ov.Overrides(harness={"layout": "flat"}), parser)
    with pytest.raises(ValueError, match="arm"):
        ov.harness_args(ov.Overrides(harness={"arm": "q"}), parser)
    with pytest.raises(ValueError, match="tasks"):
        ov.harness_args(ov.Overrides(harness={"tasks": "no-such-task"}), parser)
    with pytest.raises(ValueError, match="agent_timeout"):
        ov.harness_args(ov.Overrides(harness={"agent_timeout": "soon"}), parser)
    with pytest.raises(ValueError, match="nope"):
        ov.harness_args(ov.Overrides(harness={"nope": 1}), parser)
    with pytest.raises(ValueError, match="corpus"):
        ov.harness_args(ov.Overrides(harness={"corpus": ["a", "b"]}), parser)
    # An empty harness section is the parser's defaults.
    assert vars(ov.harness_args(ov.Overrides(), parser)) == vars(defaults)
    # The admitted keys are the parser's dests, read live, help excluded.
    dests = {a.dest for a in parser._actions if a.option_strings and a.dest != "help"}
    assert set(ov.harness_shapes(parser)) == dests
    assert {"arm", "tasks", "agent_timeout", "maven_timeout", "layout", "dry_run"} <= dests


def test_schema_cannot_drift_and_validates_samples() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    # The committed file is the project file's: no operator file and no registered overlay.
    parser = sc.project_file_parser()
    committed_path = ROOT / "extensions" / "agentcore" / "overrides.schema.json"
    assert committed_path == sc.SCHEMA_PATH
    committed = committed_path.read_text(encoding="utf-8")
    generated = sc.generate(parser)
    assert json.loads(committed) == generated
    assert committed == sc.render(generated), "python -m extensions.agentcore.schema is stale"
    assert generated["$schema"] == DRAFT_2020_12
    validator_cls = jsonschema.Draft202012Validator
    validator_cls.check_schema(generated)
    validator = validator_cls(generated)

    # Every `Settings` field is a property of `settings`; the RoleModel fields are the def's.
    settings_props = generated["properties"]["settings"]["properties"]
    assert set(settings_props) == _settings_field_names()
    assert generated["properties"]["settings"]["additionalProperties"] is False
    assert set(generated["$defs"]["RoleModel"]["properties"]) == set(ov.ROLE_MODEL_FIELDS)
    assert settings_props["models"]["additionalProperties"] == {"$ref": "#/$defs/RoleModel"}
    assert generated["properties"]["models"]["additionalProperties"] == {
        "$ref": "#/$defs/RoleModel"
    }
    assert settings_props["mode"]["enum"] == ["autonomous", "interactive"]
    assert settings_props["runs_dir"] == {"type": "string"}
    assert settings_props["implement_code"]["type"] == "boolean"
    assert settings_props["segment_batch"]["type"] == "integer"
    assert settings_props["maven_cache_dir"]["type"] == ["string", "null"]
    assert settings_props["role_images"]["additionalProperties"] == {"type": "string"}
    assert generated["$defs"]["RoleModel"]["properties"]["temperature"]["type"] == [
        "number",
        "null",
    ]
    # The harness properties are the parser's dests; `tasks`/`arm` take a string or an array.
    harness_props = generated["properties"]["harness"]["properties"]
    assert set(harness_props) == set(ov.harness_shapes(parser))
    assert harness_props["dry_run"] == {"type": "boolean", "default": False}
    assert harness_props["agent_timeout"]["type"] == "integer"
    assert harness_props["layout"]["enum"] == ["mono", "multirepo"]
    assert harness_props["arm"]["type"] == ["string", "array"]
    assert harness_props["tasks"]["items"] == {"type": "string"}
    # `env`: the prefix pattern, the refused names excluded, nothing else.
    env = generated["properties"]["env"]
    assert list(env["patternProperties"]) == ["^(AA_|LOREKEEPER_)"]
    assert set(env["propertyNames"]["not"]["enum"]) == ov.REFUSED_ENV_KEYS
    assert env["additionalProperties"] is False
    assert generated["properties"]["memory"]["properties"] == {
        "cross_invocation": {"type": "boolean"}
    }
    assert generated["additionalProperties"] is False

    # The valid sample validates and parses; every refused sample fails validation.
    validator.validate(VALID)
    ov.parse_overrides(VALID, parser=parser)
    validator.validate({})
    for name, (document, _key) in REFUSED.items():
        assert not validator.is_valid(document), name

    # The modules never import jsonschema (the venv has it transitively, the images may not).
    for module in ("overrides.py", "schema.py"):
        source = (ROOT / "extensions" / "agentcore" / module).read_text(encoding="utf-8")
        assert "jsonschema" not in _imported_modules(source), module


def test_schema_main_rewrites_the_same_bytes(tmp_path: Path) -> None:
    out = tmp_path / "overrides.schema.json"
    assert sc.main(["--out", str(out)]) == 0
    assert out.read_bytes() == sc.SCHEMA_PATH.read_bytes()
    assert out.read_text(encoding="utf-8").endswith("}\n")
