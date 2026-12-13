"""Tests that do not depend on each other, and a source reader that parses.

(a) A test that drives an orchestrator worker leaves the worker's process defaults in `os.environ`
(the worker writes them there on purpose, the way the server's `main()` does). The root
`conftest.py` puts the process environment back after every test of both suites.

(b) `role_factory_source.hook_lists` parses the factory's source with `ast`, so a `],` inside a
`hooks=[` list does not end the list.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

from tests.unit.role_factory_source import FACTORY, hook_lists

ROOT = Path(__file__).resolve().parents[2]
LEAKED = "AA_844_LEFT_BY_AN_EARLIER_TEST"
HOME_BEFORE = "AA_844_HOME_BEFORE"

# ---------------------------------------------------------------- (a) the process environment


def test_a_first_test_writes_the_process_environment_without_monkeypatch() -> None:
    """What a worker does: a plain write, a plain removal, a plain overwrite - no `monkeypatch`."""
    os.environ[LEAKED] = "/a/path/under/an/earlier/tmp_path"
    os.environ[HOME_BEFORE] = os.environ.get("HOME", "")
    os.environ["HOME"] = "/nowhere"
    os.environ.pop("PATH", None)
    assert os.environ[LEAKED]


def test_b_the_next_test_finds_the_process_environment_as_it_was() -> None:
    """Passes alone trivially; after the test above it passes only because the root conftest put
    the environment back: the written key is gone, the removed one is back, the overwritten one
    holds its own value again."""
    assert LEAKED not in os.environ
    assert HOME_BEFORE not in os.environ
    assert os.environ.get("HOME") != "/nowhere"
    assert "PATH" in os.environ


def test_the_isolation_is_the_root_conftests_and_applies_to_every_test() -> None:
    tree = ast.parse((ROOT / "conftest.py").read_text(encoding="utf-8"))
    fixtures = {
        node.name: ast.unparse(node.decorator_list[0])
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.decorator_list
    }
    assert "autouse=True" in fixtures.get("_process_environment_restored", ""), fixtures


# -------------------------------------------------------------------- (b) the factory's source

SYNTHETIC = """
def build(label, ledger, tools):
    return Agent(
        name=label,
        tools=[*tools],
        hooks=[
            # The Guardrail is named in this comment, before the recorder.
            RoleActivityRecorder(label, ledger),
            Bounder(label, limits=[1, 2], names=["a", "b"]),
            hooks_module.Guardrail(role=label, allowed=[t for t in tools], nested=[[1], [2]]),
            *extra_hooks(label),
        ],
        other=[1, 2],
    )


def second(label):
    return Agent(hooks=[Recorder(label)], tools=[])
"""


def test_a_list_literal_inside_a_hook_constructor_does_not_end_the_hook_list() -> None:
    assert hook_lists(SYNTHETIC) == [
        ["RoleActivityRecorder", "Bounder", "Guardrail", "*extra_hooks(label)"],
        ["Recorder"],
    ]
    # A cut at the first `],` ends inside the second hook, and the Guardrail - the
    # hook whose position matters - is not in it.
    block = SYNTHETIC.split("hooks=[")[1]
    code = "\n".join(
        line for line in block[: block.index("],")].splitlines() if not line.strip().startswith("#")
    )
    assert "Guardrail" not in code


def test_the_factorys_hook_lists_are_read_whole() -> None:
    lists = hook_lists()
    source = FACTORY.read_text(encoding="utf-8")
    assert len(lists) == source.count("hooks=[") > 0
    for names in lists:
        assert names.index("RoleActivityRecorder") < names.index("Guardrail"), names


def test_no_test_cuts_a_hook_list_at_the_first_closing_bracket() -> None:
    cut = 'index("],")'
    offenders = [
        path.name
        for path in sorted((ROOT / "tests").rglob("test_*.py"))
        if path != Path(__file__).resolve() and cut in path.read_text(encoding="utf-8")
    ]
    assert offenders == [], offenders
