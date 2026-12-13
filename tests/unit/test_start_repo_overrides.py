"""AgentCore overrides accept `harness.start_repo`. The `harness` section maps to
`autonomous_agent.harness.arm_run`'s options, so the `--start-repo` launch option reaches an AgentCore run
through `harness.start_repo`; a non-string is refused naming the key.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autonomous_agent.harness.arm_run import build_parser
from extensions.agentcore import overrides as ov


def test_harness_start_repo_reaches_the_namespace() -> None:
    parser = build_parser()
    parsed = ov.parse_overrides({"harness": {"start_repo": "svc-a"}}, parser=parser)
    ns = ov.harness_args(parsed, parser)
    assert ns.start_repo == "svc-a"
    assert ov.harness_args(ov.Overrides(), parser).start_repo is None


def test_a_non_string_start_repo_is_refused_naming_the_key() -> None:
    with pytest.raises(ValueError, match=r"harness\.start_repo"):
        ov.parse_overrides({"harness": {"start_repo": 7}}, parser=build_parser())


def test_the_committed_schema_lists_start_repo() -> None:
    schema = json.loads(
        (Path(ov.__file__).parent / "overrides.schema.json").read_text(encoding="utf-8")
    )
    assert schema["properties"]["harness"]["properties"]["start_repo"]["type"] == "string"
