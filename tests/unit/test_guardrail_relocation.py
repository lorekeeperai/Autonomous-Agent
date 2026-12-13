"""Relocated reads: a read outside the run workspace is corrected to the file's
location inside the worktree instead of refused; a write outside stays refused; the correction is
recorded on the guardrail and in `trace.jsonl`.

A read reaching outside the worktree is not a failure: its path is corrected to the matching
location inside. It is refused only when the worktree holds neither the file or directory nor an
alternative.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from strands.models import BedrockModel

from autonomous_agent import activity
from autonomous_agent.guardrails import hooks
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation
from autonomous_agent.ledger import read_trace
from autonomous_agent.roles.factory import build_developer

JAIL = "resolves outside the run workspace"
A_JAVA = Path("ts-order-service") / "src" / "main" / "java" / "order" / "A.java"


def _workspace(tmp_path: Path, *, twins: bool = False) -> Path:
    """`<tmp>/run/wt-x-1/` with the harness's worktree name, one `A.java` (two when `twins`) and a
    `target/` decoy that a basename search must skip."""
    ws = tmp_path / "run" / "wt-x-1"
    (ws / A_JAVA).parent.mkdir(parents=True)
    (ws / A_JAVA).write_text("class A {}\n", encoding="utf-8")
    if twins:
        twin = ws / "ts-order-other-service" / "src" / "main" / "java" / "other" / "A.java"
        twin.parent.mkdir(parents=True)
        twin.write_text("class A {}\n", encoding="utf-8")
    decoy = ws / "ts-order-service" / "target" / "classes" / "A.java"
    decoy.parent.mkdir(parents=True)
    decoy.write_text("", encoding="utf-8")
    return ws


def _ledger(tmp_path: Path, *, role: str = "developer[S-6]", attempted: int = 7) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return {
        "run_dir": str(run),
        activity.ACTIVITY_KEY: {role: {activity.TOOL_CALLS_ATTEMPTED: attempted}},
    }


def _guard(ws: Path, ledger: dict[str, Any] | None = None, **extra: Any) -> Guardrail:
    return Guardrail(
        role="developer[S-6]",
        allowed_tools={"file_editor", "file_read", "file_stat"},
        workspace=ws,
        ledger=ledger,
        **extra,
    )


def _view(raw: str) -> dict[str, Any]:
    return {"command": "view", "path": raw}


# --- (a)–(d): the three relocation rules -----------------------------------------------------------


def test_a_container_path_is_relocated_by_its_anchor_tail(tmp_path: Path) -> None:
    """(a) `/workspace/<tail>` — the container anchor the prompt names — is the tail under the worktree."""
    ws = _workspace(tmp_path)
    guard = _guard(ws)

    out = guard.check_call("file_editor", _view(f"/workspace/{A_JAVA.as_posix()}"))

    assert out["path"] == str(ws / A_JAVA)
    assert out["command"] == "view"


def test_a_sibling_trial_path_is_relocated_by_the_worktree_name(tmp_path: Path) -> None:
    """(b) another run's `wt-x-1/<tail>`: the parts after the LAST `wt-x-1`, under this worktree."""
    ws = _workspace(tmp_path)
    raw = f"/home/x/other-run/wt-x-1/{A_JAVA.as_posix()}"

    out = _guard(ws).check_call("file_editor", _view(raw))

    assert out["path"] == str(ws / A_JAVA)


def test_a_parent_hop_that_lands_inside_is_accepted_without_relocation(tmp_path: Path) -> None:
    """(c) `wt-x-1/../<tail>` anchored to the workspace resolves inside it: `_anchor`'s rule —
    no relocation. The `..` is normalised first, which is the one event.
    """
    ws = _workspace(tmp_path)
    ledger = _ledger(tmp_path)
    guard = _guard(ws, ledger)

    out = guard.check_call("file_editor", _view(f"wt-x-1/../{A_JAVA.as_posix()}"))

    assert out["path"] == str(ws / A_JAVA)
    assert guard.relocations == []
    assert [e["phase"] for e in read_trace(ledger)] == ["path_normalised"]


def test_an_unknown_prefix_is_relocated_by_a_unique_basename(tmp_path: Path) -> None:
    """(d) no anchor and no existing suffix, but exactly one `A.java` in the tree (the `target/` copy
    is skipped) — that one."""
    ws = _workspace(tmp_path)

    out = _guard(ws).check_call("file_editor", _view("/nowhere/src/A.java"))

    assert out["path"] == str(ws / A_JAVA)


def test_relocate_is_the_pure_function_behind_the_rewrite(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    guard = _guard(ws)
    assert guard.relocate("/workspace/" + A_JAVA.as_posix()) == (ws / A_JAVA).resolve()
    assert guard.relocate("/nowhere/Missing.java") is None


# --- (e)–(h): what is still refused -----------------------------------------------------------------


def test_two_candidates_are_refused_naming_both(tmp_path: Path) -> None:
    """(e) two `A.java` files and no better rule: refused, both named workspace-relative, and NOT with
    the jail's words — this is a different refusal, one the model can answer."""
    ws = _workspace(tmp_path, twins=True)

    with pytest.raises(GuardrailViolation) as caught:
        _guard(ws).check_call("file_editor", _view("/nowhere/src/A.java"))

    message = str(caught.value)
    assert "matches 2 files inside it" in message
    assert A_JAVA.as_posix() in message
    assert "ts-order-other-service/src/main/java/other/A.java" in message
    assert "name one of them" in message
    assert JAIL not in message
    assert caught.value.path == "/nowhere/src/A.java"
    assert caught.value.tool == "file_editor"


def test_no_candidate_is_refused_with_the_jails_words(tmp_path: Path) -> None:
    """(f) nothing inside matches: the jail's refusal, in the jail's words."""
    ws = _workspace(tmp_path)
    ledger = _ledger(tmp_path)
    guard = _guard(ws, ledger)

    with pytest.raises(GuardrailViolation, match=JAIL):
        guard.check_call("file_editor", _view("/nowhere/src/Missing.java"))

    assert guard.relocations == []
    assert read_trace(ledger) == []


def test_a_create_outside_is_refused_even_when_a_same_named_file_exists(tmp_path: Path) -> None:
    """(g) a WRITE outside the workspace is refused, whatever exists inside."""
    ws = _workspace(tmp_path)
    guard = _guard(ws, _ledger(tmp_path))

    with pytest.raises(GuardrailViolation, match=JAIL):
        guard.check_call(
            "file_editor",
            {"command": "create", "path": f"/workspace/{A_JAVA.as_posix()}", "file_text": "x"},
        )
    assert guard.relocations == []


def test_a_str_replace_outside_is_refused(tmp_path: Path) -> None:
    """(h) likewise for an edit."""
    ws = _workspace(tmp_path)

    with pytest.raises(GuardrailViolation, match=JAIL):
        _guard(ws).check_call(
            "file_editor",
            {
                "command": "str_replace",
                "path": f"/home/x/other-run/wt-x-1/{A_JAVA.as_posix()}",
                "old_str": "a",
                "new_str": "b",
            },
        )


def test_a_relocated_target_must_itself_be_inside_the_workspace(tmp_path: Path) -> None:
    """A suffix that exists only through a symlink pointing out of the worktree is not a relocation."""
    ws = _workspace(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("s", encoding="utf-8")
    (ws / "link").symlink_to(outside, target_is_directory=True)

    with pytest.raises(GuardrailViolation, match=JAIL):
        _guard(ws).check_call("file_editor", _view("/elsewhere/link/secret.txt"))


# --- (i)–(k): the record and the opt-in -------------------------------------------------------------


def test_one_relocated_trace_event_per_relocation(tmp_path: Path) -> None:
    """(i) the event, through the audit log's shared writer, with the documented keys and the
    recorder's own attempt number."""
    ws = _workspace(tmp_path)
    ledger = _ledger(tmp_path, attempted=7)
    guard = _guard(ws, ledger)

    guard.check_call("file_editor", _view(f"/workspace/{A_JAVA.as_posix()}"))
    guard.check_call("file_editor", _view("/nowhere/src/A.java"))

    events = read_trace(ledger)
    assert len(events) == 2
    assert events[0] == {
        "node": hooks.TRACE_NODE_GUARDRAIL,
        "phase": hooks.PHASE_RELOCATED,
        "role": "developer[S-6]",
        "tool": "file_editor",
        "command": "view",
        "from": f"/workspace/{A_JAVA.as_posix()}",
        "to": A_JAVA.as_posix(),
        "seq": 7,
    }
    assert events[1]["from"] == "/nowhere/src/A.java"
    assert events[1]["to"] == A_JAVA.as_posix()
    assert hooks.TRACE_NODE_GUARDRAIL == "guardrail"
    assert hooks.PHASE_RELOCATED == "relocated"


def test_the_event_is_invisible_to_the_recount_and_never_an_exit(tmp_path: Path) -> None:
    """`trace.jsonl` is shared: a `guardrail` node moves no counter and is never `phase == "exit"`."""
    ws = _workspace(tmp_path)
    ledger = _ledger(tmp_path)
    _guard(ws, ledger).check_call("file_editor", _view(f"/workspace/{A_JAVA.as_posix()}"))

    events = read_trace(ledger)
    assert events and all(e["phase"] != "exit" for e in events)
    counted = activity.recount_events(events)
    assert all(v == 0 for v in counted.values()), counted


def test_relocations_are_kept_on_the_guardrail(tmp_path: Path) -> None:
    """(j) the same facts on the object, for a caller without a ledger."""
    ws = _workspace(tmp_path)
    guard = _guard(ws)

    guard.check_call("file_editor", _view(f"/workspace/{A_JAVA.as_posix()}"))

    assert guard.relocations == [
        hooks.Relocation(
            tool="file_editor",
            command="view",
            raw=f"/workspace/{A_JAVA.as_posix()}",
            to=A_JAVA.as_posix(),
        )
    ]


def test_relocatable_read_tools_opt_a_tool_in(tmp_path: Path) -> None:
    """(k) a tool named in `relocatable_read_tools` relocates its declared path; an unlisted tool with
    no read-only command is refused."""
    ws = _workspace(tmp_path)
    guard = _guard(ws, relocatable_read_tools={"file_read"})

    out = guard.check_call("file_read", {"path": f"/workspace/{A_JAVA.as_posix()}"})
    assert out["path"] == str(ws / A_JAVA)

    with pytest.raises(GuardrailViolation, match=JAIL):
        guard.check_call("file_stat", {"path": f"/workspace/{A_JAVA.as_posix()}"})
    assert hooks.READ_ONLY_COMMANDS == {"file_editor": frozenset({"view"})}


def test_a_path_inside_the_workspace_is_untouched_by_the_relocation_rules(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    guard = _guard(ws, _ledger(tmp_path))
    out = guard.check_call("file_editor", _view(str(ws / A_JAVA)))
    assert out["path"] == str(ws / A_JAVA)
    assert guard.relocations == []


def test_build_developer_hands_the_guardrail_the_ledger(tmp_path: Path) -> None:
    """The Developer's guardrail can write the event: `build_developer` passes it the run ledger."""
    from strands.hooks import BeforeToolCallEvent

    from autonomous_agent.config import Settings
    from autonomous_agent.ledger import new_run

    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_FAN_OUT_DEVELOPERS": "0",
            "AA_IMPLEMENT_CODE": "1",
        }
    )
    ledger = new_run(settings, "r1")
    developer = build_developer(
        settings=settings,
        model=BedrockModel(model_id="i", region_name="us-east-1"),
        lorekeeper_tools=[],
        workspace=Path(ledger["workspace"]),
        ledger=ledger,
    )
    entries = developer.hooks._registered_callbacks.get(BeforeToolCallEvent, [])  # type: ignore[attr-defined]
    guards = [
        p for e in entries if isinstance(p := getattr(e.callback, "__self__", None), Guardrail)
    ]
    assert len(guards) == 1
    assert guards[0].ledger is ledger
