"""The Guardrail rule `clone`.

On a workspace with an estate (`Settings.estate_source`: the directory of the organisation's bare
repositories) the brief names one clone shape - `git clone <estate>/<name>.git scratch/<name>` from the
workspace root. The rule refuses a `git clone` whose origin is not under the estate (naming the local
path to clone from) or whose target is not `scratch/<name>`. Without an estate the rule is off.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.guardrails import hooks
from autonomous_agent.guardrails.hooks import (
    RULE_CLONE,
    Guardrail,
    GuardrailViolation,
    clone_violation,
)
from autonomous_agent.ledger import read_trace

ROOT = "/workspace"
ESTATE = "/srv/estate/mirrors"


def _why(command: str, estate: str | None = ESTATE) -> str | None:
    return clone_violation(command, estate_source=estate, cwd=ROOT)


@pytest.mark.parametrize(
    "command",
    [
        f"git clone {ESTATE}/peer-lib.git scratch/peer-lib",
        f"git clone -q --depth 1 {ESTATE}/peer-lib.git scratch/peer-lib",
        f"git clone file://{ESTATE}/peer-lib.git scratch/peer-lib",
        f"cd /workspace && git clone {ESTATE}/peer-lib.git scratch/peer-lib && ls scratch",
        f"cd scratch && git clone {ESTATE}/peer-lib.git",
        f"mkdir -p scratch; git -C scratch clone {ESTATE}/peer-lib.git",
        f"git clone {ESTATE}/peer-lib.git /workspace/scratch/peer-lib",
        f"git clone {ESTATE}/peer-lib scratch/other-name",
        "git status",
        "git log --oneline -3",
        "echo git clone https://example.invalid/org/peer-lib.git",
        "",
    ],
)
def test_the_briefs_clone_and_other_lines_are_allowed(command: str) -> None:
    assert _why(command) is None, command


@pytest.mark.parametrize(
    "command",
    [
        "git clone https://example.invalid/org/peer-lib.git scratch/peer-lib",
        "git clone https://example.invalid/org/peer-lib.git",
        "git clone --depth 1 git@example.invalid:org/peer-lib.git scratch/peer-lib",
        "cd /workspace && git clone ssh://git@example.invalid/org/peer-lib scratch/peer-lib",
        "git clone /tmp/elsewhere/peer-lib.git scratch/peer-lib",
        f"git clone {ESTATE}/../other/peer-lib.git scratch/peer-lib",
    ],
)
def test_an_origin_outside_the_estate_is_refused_with_the_local_path(command: str) -> None:
    why = _why(command)
    assert why is not None, command
    assert "rule `clone`" in why
    assert f"`git clone {ESTATE}/peer-lib.git scratch/peer-lib`" in why


@pytest.mark.parametrize(
    ("command", "target"),
    [
        (f"git clone {ESTATE}/peer-lib.git", "peer-lib"),
        (f"git clone {ESTATE}/peer-lib.git peer-lib", "peer-lib"),
        (f"git clone {ESTATE}/peer-lib.git /tmp/peer-lib", "/tmp/peer-lib"),
        (f"git clone {ESTATE}/peer-lib.git scratch", "scratch"),
        (f"git clone {ESTATE}/peer-lib.git scratch/a/peer-lib", "scratch/a/peer-lib"),
        (f"cd scratch/first && git clone {ESTATE}/peer-lib.git", "scratch/first/peer-lib"),
        (f"git clone {ESTATE}/peer-lib.git ../peer-lib", "../peer-lib"),
    ],
)
def test_a_target_other_than_scratch_name_is_refused(command: str, target: str) -> None:
    why = _why(command)
    assert why is not None, command
    assert "rule `clone`" in why and f"`{target}`" in why
    assert f"`git clone {ESTATE}/peer-lib.git scratch/peer-lib`" in why


def test_without_an_estate_the_rule_is_off() -> None:
    assert _why("git clone https://example.invalid/org/peer-lib.git", None) is None
    assert _why("git clone https://example.invalid/org/peer-lib.git", "") is None


def _guard(estate: str | None, ledger: dict[str, Any] | None = None) -> Guardrail:
    return Guardrail(
        role="developer[S-2]",
        allowed_tools={"sandbox_shell"},
        workspace=Path("/tmp/ws"),
        container_tools={"sandbox_shell"},
        container_root=ROOT,
        build_scope=("scratch/peer-lib/src/",),
        soft=True,
        max_soft_refusals=3,
        ledger=ledger,
        estate_source=estate,
    )


def test_the_guard_refuses_softly_and_records_the_rule(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    ledger = {"run_dir": str(run)}
    guard = _guard(ESTATE, ledger)
    command = "git clone https://example.invalid/org/peer-lib.git"
    with pytest.raises(GuardrailViolation, match="rule `clone`") as raised:
        guard.check_call("sandbox_shell", {"command": command})
    assert raised.value.rule == RULE_CLONE == "clone"
    event = SimpleNamespace(
        tool_use={"name": "sandbox_shell", "input": {"command": command}}, cancel_tool=None
    )
    guard._before_tool_call(event)
    assert isinstance(event.cancel_tool, str) and "refusal 1 of 3" in event.cancel_tool
    assert f"{ESTATE}/peer-lib.git scratch/peer-lib" in event.cancel_tool
    (record,) = read_trace(ledger)
    assert record["phase"] == hooks.PHASE_REFUSED and record["rule"] == "clone"
    assert record["command"] == command
    good = f"git clone {ESTATE}/peer-lib.git scratch/peer-lib"
    assert guard.check_call("sandbox_shell", {"command": good}) == {"command": good}


def test_a_guard_without_an_estate_admits_any_clone() -> None:
    command = "git clone https://example.invalid/org/peer-lib.git"
    assert _guard(None).check_call("sandbox_shell", {"command": command}) == {"command": command}


def test_the_developer_family_guard_is_built_with_the_runs_estate() -> None:
    """The builder hands `Settings.estate_source` to the guard (the same fact as `multirepo`)."""
    source = Path(hooks.__file__).parents[1].joinpath("roles", "factory.py").read_text("utf-8")
    assert "estate_source=settings.estate_source," in source
