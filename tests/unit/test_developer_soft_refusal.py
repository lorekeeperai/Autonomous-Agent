"""A refused command costs a Developer-family role a turn, not its stage.

A workspace git guard refusal - for example of a `sandbox_shell` command chaining
`git stash -u -q && … mvn … test` to measure the baseline without its change - is **soft** for every
Developer-family guard (the whole-run Developer, each story child, the integration pass
`developer[integration]` of `roles.integration`, and the test preflight): the call is cancelled with the
message and the role keeps its turn. It is **bounded** (`AA_MAX_SOFT_REFUSALS`, default 3, the N-th raises
hard), **recorded** (one `guardrail`/`refused` event per refusal, `cause: "GuardrailViolation"` so a count
of that name sees it), and the role is told the rule (`implementer_tree_rule`, the one text the child's
run section and the integration brief both carry). The authority roles keep the hard refusal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import MagicMock

import pytest
from strands.agent import Agent
from strands.hooks import BeforeToolCallEvent

from autonomous_agent import activity
from autonomous_agent.config import (
    DEFAULT_MAX_SOFT_REFUSALS,
    INTEGRATION_LABEL,
    MAX_SOFT_REFUSALS_ENV,
    Settings,
)
from autonomous_agent.guardrails import hooks
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation, tree_mutating_git
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.roles.factory import build_roles, implementer_tree_rule, integration_brief

ROOT = Path(__file__).resolve().parents[2]

#: A recorded shell command that moves the tree before a test run (the recorder capped its tail).
RECORDED_T0019_EXECUTER_LINE = (
    "cd /workspace && git status --short ts-contacts-service/src/test/java/contacts/controller/ ; "
    'echo "--- per-class (this run):"; grep -h "Tests run:" '
    'ts-contacts-service/target/surefire-reports/*.txt; echo "--- baseline experiment:"; '
    "git stash -u -q && git status --short | wc -l && (mvn -o -q -pl ts-contacts-service -am test "
    '-Dtest=ContactsServiceImplTest -DfailIfNoTests=false > /tmp/base.log 2>&1; echo "BASE_EXIT=$?"); '
    'grep -E "Tests run:.*in contacts|ERROR\\].*(Exception|error:)|Mockito cannot mock|Java.*ver…(+69 more chars)'
)

SANDBOX = {"sandbox_shell", "sandbox_file_editor"}


def _ledger(
    tmp_path: Path, *, role: str = INTEGRATION_LABEL, attempted: int = 10
) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return {
        "run_dir": str(run),
        activity.ACTIVITY_KEY: {role: {activity.TOOL_CALLS_ATTEMPTED: attempted}},
    }


def _integration(ledger: dict[str, Any] | None = None, **extra: Any) -> Guardrail:
    """The integration pass's shape: the sandbox tools as `container_tools`,
    soft, bounded at 3."""
    options: dict[str, Any] = {"soft": True, "max_soft_refusals": 3}
    options.update(extra)
    return Guardrail(
        role=INTEGRATION_LABEL,
        allowed_tools=set(SANDBOX),
        workspace=Path("/workspace"),
        container_tools=set(SANDBOX),
        ledger=ledger,
        **options,
    )


def _developer(tmp_path: Path, **extra: Any) -> Guardrail:
    return Guardrail(
        role="developer[S-1]", allowed_tools={"bash", "file_editor"}, workspace=tmp_path, **extra
    )


def _event(command: str, tool: str = "sandbox_shell") -> MagicMock:
    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {"name": tool, "input": {"command": command}}
    return event


def _settings(tmp_path: Path, **extra: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_FAN_OUT_DEVELOPERS": "0",
            **extra,
        }
    )


def _guardrail_of(agent: Agent) -> Guardrail:
    entries = agent.hooks._registered_callbacks.get(BeforeToolCallEvent, [])  # type: ignore[attr-defined]
    guards = [
        provider
        for entry in entries
        if isinstance(provider := getattr(entry.callback, "__self__", None), Guardrail)
    ]
    assert len(guards) == 1, guards
    return guards[0]


class Built(NamedTuple):
    settings: Settings
    ledger: dict[str, Any]
    roles: Any


@pytest.fixture(scope="module")
def implementing(tmp_path_factory: pytest.TempPathFactory) -> Built:
    """One implementing `build_roles` (every role's model is a boto3 client, ~1 s each) with the bound
    set to 2 so the wiring test can tell the setting from the default."""
    tmp_path = tmp_path_factory.mktemp("implementing")
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="1", **{MAX_SOFT_REFUSALS_ENV: "2"})
    ledger = new_run(settings, "r1")
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False)
    return Built(settings, ledger, roles)


# --- the refused command, through a soft guard ---------------------------------------------


def test_the_recorded_t0019_line_is_cancelled_twice_and_raised_the_third_time() -> None:
    """The refusal still happens (`check_call` raises, the tree is never touched); what changes is what
    it costs the role: one turn, twice, and the stage only on the third."""
    assert tree_mutating_git(RECORDED_T0019_EXECUTER_LINE) == "stash"
    guard = _integration()
    with pytest.raises(GuardrailViolation, match=r"may not rewind the run workspace: `git stash`"):
        guard.check_call("sandbox_shell", {"command": RECORDED_T0019_EXECUTER_LINE})

    first = _event(RECORDED_T0019_EXECUTER_LINE)
    guard._before_tool_call(first)
    assert isinstance(first.cancel_tool, str)
    assert "may not rewind the run workspace: `git stash`" in first.cancel_tool
    assert "git show HEAD:<path>" in first.cancel_tool
    assert "refusal 1 of 3" in first.cancel_tool
    assert "3rd refused call ends this stage" in first.cancel_tool

    second = _event(RECORDED_T0019_EXECUTER_LINE)
    guard._before_tool_call(second)
    assert "refusal 2 of 3" in str(second.cancel_tool)

    third = _event(RECORDED_T0019_EXECUTER_LINE)
    with pytest.raises(GuardrailViolation, match="refusal 3 of 3"):
        guard._before_tool_call(third)
    assert third.cancel_tool is False, "the third is raised, not cancelled"
    assert guard.soft_refusals == 3


# --- recorded -------------------------------------------------------------------------------------


def test_every_soft_refusal_is_one_refused_trace_event(tmp_path: Path) -> None:
    """Three refusals, three `guardrail`/`refused` events through the audit log's writer, the recorder's
    attempt number on each, `hard` only on the one that raised, and the type name as `cause` so the
    operator's `grep -c GuardrailViolation trace.jsonl` still counts them."""
    ledger = _ledger(tmp_path, attempted=10)
    guard = _integration(ledger)
    guard._before_tool_call(_event(RECORDED_T0019_EXECUTER_LINE))
    guard._before_tool_call(_event("git reset --hard"))
    with pytest.raises(GuardrailViolation):
        guard._before_tool_call(_event("git checkout -- ."))

    events = read_trace(ledger)
    assert len(events) == 3
    assert events[0] == {
        "node": hooks.TRACE_NODE_GUARDRAIL,
        "phase": hooks.PHASE_REFUSED,
        "role": INTEGRATION_LABEL,
        "tool": "sandbox_shell",
        # The whole line (heredoc bodies elided, capped at `REFUSED_COMMAND_CHARS`).
        "command": RECORDED_T0019_EXECUTER_LINE,
        "sub": "stash",
        "path": None,
        "rule": "git",
        "count": 1,
        "of": 3,
        "hard": False,
        "cause": "GuardrailViolation",
        "seq": 10,
    }
    assert [e["sub"] for e in events] == ["stash", "reset", "checkout"]
    assert [e["count"] for e in events] == [1, 2, 3]
    assert [e["hard"] for e in events] == [False, False, True]
    assert all(e["phase"] != "exit" and e["node"] != "guidance" for e in events)
    assert hooks.PHASE_REFUSED == activity.PHASE_REFUSED == "refused"

    assert len(guard.refusals) == 3
    assert guard.refusals[0] == hooks.Refusal(
        tool="sandbox_shell",
        command=RECORDED_T0019_EXECUTER_LINE,
        sub="stash",
        path=None,
        count=1,
        of=3,
        hard=False,
        rule="git",
    )
    assert guard.refusals[2].hard is True


def test_a_path_refusal_is_recorded_with_its_path(tmp_path: Path) -> None:
    """The event shape is the guard's, not the git scan's: a jail refusal carries `path`, no `sub`."""
    ws = tmp_path / "ws"
    ws.mkdir()
    ledger = _ledger(tmp_path, role="developer[S-1]", attempted=4)
    guard = _developer(ws, soft=True, max_soft_refusals=3, ledger=ledger)
    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {
        "name": "file_editor",
        "input": {"command": "create", "path": "/etc/passwd", "file_text": "x"},
    }
    guard._before_tool_call(event)
    assert "outside the run workspace" in str(event.cancel_tool)
    (record,) = read_trace(ledger)
    assert record["sub"] is None and record["path"] == "/etc/passwd"
    assert record["command"] == "create" and record["tool"] == "file_editor"
    assert record["seq"] == 4


# --- the unchanged shapes ----------------------------------------------------------------------------


def test_an_unbounded_soft_guard_keeps_cancelling_and_a_hard_guard_raises_at_once(
    tmp_path: Path,
) -> None:
    """`max_soft_refusals=None` is the harness's acceptEdits parity (unbounded); the default
    `soft=False` is every other role — and a hard guard keeps nothing on the object, because the role's
    own failure path (`HALT.md`, `integration/unfinished`) already quotes the message. It writes one
    `guardrail`/`refused` event with `hard: true` before it raises.
    """
    unbounded = _integration(max_soft_refusals=None)
    for _ in range(4):
        event = _event("git stash")
        unbounded._before_tool_call(event)
        assert "may not rewind" in str(event.cancel_tool)
        assert "refusal" not in str(event.cancel_tool), "no count without a bound"
    assert unbounded.soft_refusals == 4

    ledger = _ledger(tmp_path, role="developer[S-1]")
    hard = _developer(tmp_path / "ws", ledger=ledger)
    event = _event(RECORDED_T0019_EXECUTER_LINE, tool="bash")
    with pytest.raises(GuardrailViolation, match="may not rewind") as excinfo:
        hard._before_tool_call(event)
    assert "refusal" not in str(excinfo.value)
    assert event.cancel_tool is False
    (refused,) = read_trace(ledger)
    assert (refused["node"], refused["phase"], refused["hard"]) == ("guardrail", "refused", True)
    assert (refused["count"], refused["of"], refused["rule"]) == (1, None, "git")
    assert hard.refusals == []


# --- through build_roles ----------------------------------------------------------------------


def test_build_roles_makes_every_developer_family_guard_soft_and_bounded(
    implementing: Built,
) -> None:
    """The integration pass, its preflight instance, the whole-run Developer and every story child carry
    the soft, bounded, ledger-wired guard; the Architect and the Business Agent keep the hard
    one."""
    roles = implementing.roles
    for agent in (
        roles.integration,
        roles.test_preflight.agent,
        roles.developer,
        roles.developer_factory("S-1"),
    ):
        guard = _guardrail_of(agent)
        assert guard.soft is True, agent.name
        assert guard.max_soft_refusals == implementing.settings.max_soft_refusals == 2
        assert guard.ledger is implementing.ledger
    for agent in (roles.architect_design, roles.business):
        assert _guardrail_of(agent).soft is False


def test_the_integration_pass_and_every_child_are_told_the_rule_and_where_the_baseline_is(
    implementing: Built,
) -> None:
    """One text for the whole family: the rule, the cost of a refusal, and the
    sentence that removes the motive — the preflight list is the baseline and it is in the input, so
    moving the tree buys nothing — in the integration brief and in every Developer's run section."""
    rule = implementer_tree_rule(implementing.settings.max_soft_refusals)
    assert "refusal 2 of 2" in rule and "refusal 3 of 3" in implementer_tree_rule()
    assert "Never rewind the working tree" in rule
    assert "`git show HEAD:<path>`" in rule and "`git diff`" in rule
    assert "refused before they run" in rule
    assert "already in your input" in rule and "PREFLIGHT_FAILED_TESTS" in rule
    assert rule in integration_brief(implementing.settings.max_soft_refusals)
    roles = implementing.roles
    for agent in (roles.integration, roles.developer, roles.developer_factory("S-1")):
        assert rule in (agent.system_prompt or ""), agent.name
    assert "rewind" not in (roles.test_preflight.agent.system_prompt or "")


# --- the setting ------------------------------------------------------------------------------------


def test_max_soft_refusals_is_a_counted_setting(tmp_path: Path) -> None:
    """`research_retries`' shape at a minimum of 1: env over the file, a `bool` and zero refused naming
    the source, the dataclass default and the constant agreeing."""
    base = {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}
    assert MAX_SOFT_REFUSALS_ENV == "AA_MAX_SOFT_REFUSALS"
    assert DEFAULT_MAX_SOFT_REFUSALS == 3
    assert Settings(lorekeeper_python=Path("/x")).max_soft_refusals == 3
    assert Settings.from_env(base).max_soft_refusals == 3
    assert Settings.from_env({**base, MAX_SOFT_REFUSALS_ENV: "1"}).max_soft_refusals == 1
    with pytest.raises(ValueError, match=MAX_SOFT_REFUSALS_ENV):
        Settings.from_env({**base, MAX_SOFT_REFUSALS_ENV: "0"})
    with pytest.raises(ValueError, match=MAX_SOFT_REFUSALS_ENV):
        Settings.from_env({**base, MAX_SOFT_REFUSALS_ENV: "three"})
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nmax_soft_refusals = 2\n', encoding="utf-8")
    assert Settings.from_env({"AA_CONFIG": str(cfg)}).max_soft_refusals == 2
    assert (
        Settings.from_env({"AA_CONFIG": str(cfg), MAX_SOFT_REFUSALS_ENV: "5"}).max_soft_refusals
        == 5
    ), "env wins over the file"
    bad = tmp_path / "b.toml"
    bad.write_text('lorekeeper_python = "/x"\nmax_soft_refusals = true\n', encoding="utf-8")
    with pytest.raises(ValueError, match="max_soft_refusals in the config file"):
        Settings.from_env({"AA_CONFIG": str(bad)})


# --- end to end -------------------------------------------------------------------------------------------


def test_exit_criteria_developer_survives_a_refused_command(
    tmp_path: Path, implementing: Built
) -> None:
    """The soft refusal end to end: the guard, `build_roles`, the prompts, the setting and the docs."""
    # (1) the recorded line through a soft guard bounded at 3
    ledger = _ledger(tmp_path, attempted=10)
    guard = _integration(ledger)
    with pytest.raises(GuardrailViolation, match=r"`git stash`"):
        guard.check_call("sandbox_shell", {"command": RECORDED_T0019_EXECUTER_LINE})
    for n in (1, 2):
        event = _event(RECORDED_T0019_EXECUTER_LINE)
        guard._before_tool_call(event)
        assert f"refusal {n} of 3" in str(event.cancel_tool)
    with pytest.raises(GuardrailViolation):
        guard._before_tool_call(_event(RECORDED_T0019_EXECUTER_LINE))
    events = read_trace(ledger)
    assert [(e["node"], e["phase"]) for e in events] == [("guardrail", "refused")] * 3
    assert all(e["sub"] == "stash" and e["of"] == 3 and e["seq"] == 10 for e in events)
    assert [e["count"] for e in events] == [1, 2, 3]
    assert [e["hard"] for e in events] == [False, False, True]
    assert all(e["cause"] == "GuardrailViolation" for e in events)
    assert len(guard.refusals) == 3
    # (2) a hard guard raises at once; an unbounded soft one cancels a fourth time
    with pytest.raises(GuardrailViolation):
        _developer(tmp_path / "ws")._before_tool_call(
            _event(RECORDED_T0019_EXECUTER_LINE, tool="bash")
        )
    unbounded = _integration(max_soft_refusals=None)
    for _ in range(4):
        event = _event("git stash")
        unbounded._before_tool_call(event)
        assert "may not rewind" in str(event.cancel_tool)
    # (3) build_roles: every Developer-family guard is soft and bounded at the setting
    roles = implementing.roles
    for agent in (
        roles.integration,
        roles.test_preflight.agent,
        roles.developer,
        roles.developer_factory("S-1"),
    ):
        assert _guardrail_of(agent).soft is True
        assert _guardrail_of(agent).max_soft_refusals == implementing.settings.max_soft_refusals
    for agent in (roles.architect_design, roles.business):
        assert _guardrail_of(agent).soft is False
    # (4) the integration pass's and the children's prompts carry the one rule
    for agent in (roles.integration, roles.developer_factory("S-1")):
        prompt = agent.system_prompt or ""
        for words in (
            "Never rewind the working tree",
            "`git show HEAD:<path>`",
            "`git diff`",
            "already in your input",
        ):
            assert words in prompt, (agent.name, words)
    assert "rewind" not in (roles.test_preflight.agent.system_prompt or "")
    # (5) the setting
    base = {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}
    assert (
        Settings(lorekeeper_python=Path("/x")).max_soft_refusals == 3 == DEFAULT_MAX_SOFT_REFUSALS
    )
    assert Settings.from_env({**base, MAX_SOFT_REFUSALS_ENV: "1"}).max_soft_refusals == 1
    with pytest.raises(ValueError, match=MAX_SOFT_REFUSALS_ENV):
        Settings.from_env({**base, MAX_SOFT_REFUSALS_ENV: "0"})
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nmax_soft_refusals = 2\n', encoding="utf-8")
    assert Settings.from_env({"AA_CONFIG": str(cfg)}).max_soft_refusals == 2
    assert (
        Settings.from_env({"AA_CONFIG": str(cfg), MAX_SOFT_REFUSALS_ENV: "4"}).max_soft_refusals
        == 4
    )
    bad = tmp_path / "b.toml"
    bad.write_text('lorekeeper_python = "/x"\nmax_soft_refusals = true\n', encoding="utf-8")
    with pytest.raises(ValueError, match="config file"):
        Settings.from_env({"AA_CONFIG": str(bad)})
    # (6) the docs
    assert "AA_MAX_SOFT_REFUSALS" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "max_soft_refusals = 3" in (ROOT / "autonomous_agent.example.toml").read_text(
        encoding="utf-8"
    )
    assert '"phase": "refused"' in (ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    gotchas = (ROOT / "docs/gotchas.md").read_text(encoding="utf-8")
    assert "AA_MAX_SOFT_REFUSALS" in gotchas
