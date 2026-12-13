from pathlib import Path

import pytest

from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation
from autonomous_agent.shared_workspace import SHARED_TOOLS, build_shared_tools


def _guard(tmp_path: Path) -> Guardrail:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return Guardrail(
        role="developer", allowed_tools={"lk_search_code", "file_write"}, workspace=workspace
    )


def test_an_allowed_tool_passes(tmp_path: Path) -> None:
    _guard(tmp_path).check_tool_name("lk_search_code")


def test_a_tool_outside_the_role_allowlist_is_refused(tmp_path: Path) -> None:
    with pytest.raises(GuardrailViolation, match="not permitted for role developer"):
        _guard(tmp_path).check_tool_name("jira_create_issue")


def test_a_write_inside_the_workspace_passes(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    guard.check_paths({"path": str(tmp_path / "workspace" / "src" / "new.py")})


def test_parent_traversal_out_of_the_workspace_is_refused(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    with pytest.raises(GuardrailViolation, match="outside the run workspace"):
        guard.check_paths({"path": str(tmp_path / "workspace" / ".." / "escape.py")})


def test_an_absolute_path_elsewhere_is_refused(tmp_path: Path) -> None:
    with pytest.raises(GuardrailViolation, match="outside the run workspace"):
        _guard(tmp_path).check_paths({"path": "/etc/passwd"})


def test_a_symlink_escape_is_refused(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "workspace" / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(GuardrailViolation, match="outside the run workspace"):
        guard.check_paths({"path": str(tmp_path / "workspace" / "link" / "escape.py")})


def test_nested_path_arguments_are_checked(tmp_path: Path) -> None:
    with pytest.raises(GuardrailViolation, match="outside the run workspace"):
        _guard(tmp_path).check_paths({"edits": [{"file_path": "/etc/hosts"}]})


def test_a_role_with_no_workspace_refuses_every_path(tmp_path: Path) -> None:
    guard = Guardrail(role="business", allowed_tools={"lk_search_code"}, workspace=None)
    with pytest.raises(GuardrailViolation, match="may not touch the filesystem"):
        guard.check_paths({"path": str(tmp_path / "anything.txt")})


def test_a_role_may_call_its_own_structured_output_tool() -> None:
    """Strands delivers structured output as a tool named after the model.

    An allowlist holding only Lorekeeper tools refuses it - `tool 'RequirementSet' is not
    permitted for role business` - and the role cannot emit the artifact it
    exists to produce. So the role's own output model is admitted by name.
    """
    from autonomous_agent.contracts import RequirementSet

    guard = Guardrail(
        role="business",
        allowed_tools={"search_code"},
        workspace=None,
        output_model=RequirementSet,
    )
    guard.check_tool_name("RequirementSet")  # must not raise
    guard.check_tool_name("search_code")
    with pytest.raises(GuardrailViolation, match="not permitted"):
        guard.check_tool_name("Design")  # another role's output model stays refused


def test_without_an_output_model_the_allowlist_is_unchanged() -> None:
    guard = Guardrail(role="x", allowed_tools={"a"}, workspace=None)
    assert guard.allowed_tools == {"a"}
    with pytest.raises(GuardrailViolation):
        guard.check_tool_name("RequirementSet")


def test_the_output_artifact_may_name_a_path_without_touching_one() -> None:
    """A role's structured output is an artifact; naming a path is not accessing one.

    A RequirementSet that quotes the workspace path the role was told to build in is a
    correct requirement, so it is not refused with `role business may not touch the
    filesystem`.
    """
    from unittest.mock import MagicMock

    from autonomous_agent.contracts import RequirementSet

    guard = Guardrail(
        role="business", allowed_tools=set(), workspace=None, output_model=RequirementSet
    )
    event = MagicMock()
    event.tool_use = {
        "name": "RequirementSet",
        "input": {"requirements": [{"logic": "write under /Users/x/ws and nowhere else"}]},
    }
    guard._before_tool_call(event)  # must not raise


def test_a_non_output_tool_is_still_path_checked() -> None:
    """The exemption is for the artifact only - a real tool call stays guarded."""
    from unittest.mock import MagicMock

    from autonomous_agent.contracts import RequirementSet

    guard = Guardrail(
        role="business",
        allowed_tools={"search_code"},
        workspace=None,
        output_model=RequirementSet,
    )
    event = MagicMock()
    event.tool_use = {"name": "search_code", "input": {"nested": {"p": "/etc/passwd"}}}
    with pytest.raises(GuardrailViolation, match="may not touch the filesystem"):
        guard._before_tool_call(event)


def test_a_lorekeeper_file_query_is_not_a_filesystem_access(tmp_path: Path) -> None:
    """A Lorekeeper file query is a key into the knowledge graph, not a filesystem access.

    `get_file_components` takes a `file_path` - a key into the knowledge graph, naming a file
    in a remote repository the pipeline has no checkout of. `_PATH_KEYS` contains `file_path`,
    so without the exemption the architect's first grounding query trips the path check, and
    because authority roles carry no workspace it raises `role architect may not touch the
    filesystem`.

    A read-only query is not refused for *looking* like an
    access. The guardrail still checks by default - a tool is exempt only by being named.
    """
    guard = Guardrail(
        role="architect",
        allowed_tools={"get_file_components", "search_code"},
        workspace=None,
        read_only_tools={"get_file_components", "search_code"},
    )
    guard.check_call("get_file_components", {"file_path": "ts-station-service/src/main/A.java"})
    guard.check_call("search_code", {"query": "station/name", "space_id": "ts-station@master"})


def test_an_unnamed_tool_is_still_path_checked(tmp_path: Path) -> None:
    """The exemption is an allowlist, so a tool nobody classified is still refused.

    A guardrail that defaulted to *not* checking would silently stop covering the next
    file-touching tool someone adds.
    """
    guard = Guardrail(
        role="architect",
        allowed_tools={"some_new_tool"},
        workspace=None,
        read_only_tools={"get_file_components"},
    )
    with pytest.raises(GuardrailViolation, match="may not touch the filesystem"):
        guard.check_call("some_new_tool", {"path": "/etc/passwd"})


def test_a_violation_names_the_tool_and_the_path_as_data(tmp_path: Path) -> None:
    """A refusal has to be machine-readable, because something downstream records it.

    The message is for a human; the attributes are for the record, which has to stay machine-readable.
    A record built by re-parsing an English sentence would break the first time the sentence changed.

    A violation propagates out of the Developer node to
    `cli._drive_or_halt`, which writes a `HALT.md` naming this exception, its `tool` and its `path`:
    the run stops, and the fields are what is read.
    """
    workspace = tmp_path / "ws"
    workspace.mkdir()
    guard = Guardrail(role="developer", allowed_tools={"file_editor"}, workspace=workspace)

    with pytest.raises(GuardrailViolation) as escape:
        guard.check_call("file_editor", {"path": "/etc/passwd"})
    assert escape.value.tool == "file_editor"
    assert escape.value.path == "/etc/passwd"

    with pytest.raises(GuardrailViolation) as unlisted:
        guard.check_call("bash", {"command": "ls"})
    assert unlisted.value.tool == "bash"
    assert unlisted.value.path is None, "an unlisted tool was refused before any path was read"


def test_a_workspace_relative_write_is_accepted(tmp_path: Path) -> None:
    """A path is interpreted relative to the run workspace, not to the process cwd.

    An absolute path means reproducing a ~90-character prefix on every write, and a prefix
    with one wrong word (`runs/<id>/` with a word added) is a path outside the workspace that
    the guardrail refuses correctly, with no repair path in an acyclic graph.

    Anchoring a relative path to the workspace removes the prefix from the model's job
    entirely. It widens what is *accepted*; it does not widen where a write may *land* -
    every path is still resolved and still contained, which the tests below pin.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    guard = Guardrail(role="developer", allowed_tools={"file_editor"}, workspace=workspace)
    guard.check_call("file_editor", {"path": "ts-station-service/src/main/java/A.java"})


def test_a_relative_path_is_rewritten_to_an_absolute_one_before_the_tool_runs(
    tmp_path: Path,
) -> None:
    """Accepting a relative path is only safe if the tool receives the anchored form.

    `file_editor` is the SDK's own tool and resolves a relative path against the *process*
    cwd, which for a benchmark run is the checkout root - so approving `src/A.java` while
    passing it through unchanged would write outside the workspace the guardrail just
    checked. Strands lists `tool_use` in `BeforeToolCallEvent._can_write`, so the hook
    rewrites the argument in place and the tool only ever sees an absolute path under the
    workspace.
    """
    from unittest.mock import MagicMock

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    guard = Guardrail(role="developer", allowed_tools={"file_editor"}, workspace=workspace)
    event = MagicMock()
    event.tool_use = {"name": "file_editor", "input": {"command": "create", "path": "src/A.java"}}

    guard._before_tool_call(event)

    assert event.tool_use["input"]["path"] == str(workspace / "src" / "A.java")
    assert event.tool_use["input"]["command"] == "create", "non-path arguments are untouched"


def test_a_relative_path_may_not_escape_the_workspace(tmp_path: Path) -> None:
    """A relative path is contained by the same boundary as an absolute one.

    `..` is the obvious way to turn a permitted relative path into an escape, so anchoring
    must happen *before* resolution and containment is still checked afterwards.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    guard = Guardrail(role="developer", allowed_tools={"file_editor"}, workspace=workspace)
    for escape in ("../escape.py", "../../etc/passwd", "src/../../escape.py"):
        with pytest.raises(GuardrailViolation, match="outside the run workspace"):
            guard.check_call("file_editor", {"path": escape})


def test_an_absolute_path_that_nearly_matches_the_workspace_is_still_refused(
    tmp_path: Path,
) -> None:
    """A near-miss of the workspace prefix is refused, **not** fuzzy-matched.

    Accepting a path within an edit distance of one of the
    jail root would make the guardrail guess at intent: `runs/<id>/` differing by a word
    is indistinguishable, to a matcher, from a genuinely different run's workspace - and
    approving a write into *another run's* directory is precisely the thing being guarded.
    This pins the near-miss as refused.
    """
    workspace = tmp_path / "runs" / "local-validation-v1" / "workspace"
    workspace.mkdir(parents=True)
    guard = Guardrail(role="developer", allowed_tools={"file_editor"}, workspace=workspace)
    near_miss = str(tmp_path / "runs" / "local-javascript-validation-v1" / "workspace" / "A.java")
    with pytest.raises(GuardrailViolation, match="outside the run workspace"):
        guard.check_call("file_editor", {"path": near_miss})


def test_the_write_tool_is_still_jailed_to_the_workspace(tmp_path: Path) -> None:
    """The check that matters most must survive the exemption."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    guard = Guardrail(
        role="developer",
        allowed_tools={"file_editor", "get_file_components"},
        workspace=workspace,
        read_only_tools={"get_file_components"},
    )
    guard.check_call("file_editor", {"path": str(workspace / "src" / "a.py")})
    with pytest.raises(GuardrailViolation, match="outside the run workspace"):
        guard.check_call("file_editor", {"path": "/etc/passwd"})


def test_a_shared_workspace_tool_is_admitted_by_name_and_jails_itself(tmp_path: Path) -> None:
    """The three shared-workspace tools are named in `read_only_tools`.

    Not because they cannot write - `shared_write` does - but because the path they take is one this
    check cannot judge: it is relative to the run's `shared/`, a sibling of the workspace jail, and the
    tool resolves and refuses it itself (`shared_workspace.resolve_inside`). So for a `workspace=None`
    role the guardrail admits an outside-looking `path` on a shared tool unchanged, still refuses the
    same path on any tool it has not named, and the tool's own `error:` text is what the model sees.
    """
    guard = Guardrail(
        role="business",
        allowed_tools=set(SHARED_TOOLS) | {"search_code"},
        workspace=None,
        read_only_tools=set(SHARED_TOOLS),
    )
    escape = {"path": "../../etc/passwd"}
    assert guard.check_call("shared_read", escape) == escape
    write = {"path": str(tmp_path / "elsewhere.md"), "content": "x", "mode": "append"}
    assert guard.check_call("shared_write", write) == write
    assert guard.check_call("shared_list", {"prefix": "../"}) == {"prefix": "../"}
    with pytest.raises(GuardrailViolation, match="may not touch the filesystem"):
        guard.check_call("search_code", escape)
    with pytest.raises(GuardrailViolation, match="not permitted"):
        guard.check_call("file_editor", escape)
    # The jail the exemption defers to: the tool refuses the same path, as text, never a raise.
    root = tmp_path / "shared"
    root.mkdir()
    read, _write, _list = build_shared_tools(root)
    assert read("../../etc/passwd").startswith("error:")


def test_a_soft_guardrail_cancels_the_call_instead_of_ending_the_run() -> None:
    """`soft=True`: the refusal reaches the
    model as a cancelled tool call with the violation's own message, via the SDK's sanctioned
    `BeforeToolCallEvent.cancel_tool`, and the event loop continues. The default stays a raise;
    the benchmark harness asks for the soft shape, under which a `file_editor` call aimed outside
    the jail costs the role one refused call - as a permission denial costs a CLI arm - instead
    of halting the whole run.
    """
    from unittest.mock import MagicMock

    guard = Guardrail(
        role="architect",
        allowed_tools={"file_editor"},
        workspace=None,
        soft=True,
    )
    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {"name": "file_editor", "input": {"path": "/etc/passwd"}}
    guard._before_tool_call(event)  # must not raise
    assert isinstance(event.cancel_tool, str)
    assert "may not touch the filesystem" in event.cancel_tool

    hard = Guardrail(role="architect", allowed_tools={"file_editor"}, workspace=None)
    hard_event = MagicMock()
    hard_event.tool_use = {"name": "file_editor", "input": {"path": "/etc/passwd"}}
    with pytest.raises(GuardrailViolation):
        hard._before_tool_call(hard_event)


def test_every_output_model_given_is_admitted_and_not_path_checked() -> None:
    """A segmented role is asked for more than one output model, and every one is its artifact.

    `nodes/segments.py` forces `DesignSketch` and then `StoryDetails` per invocation, while the
    role's registered model is `Design`; admitting only the registered name would refuse the
    sketch - `tool 'DesignSketch' is not permitted for role architect`. So `Guardrail` takes the
    whole set, admits each name, and exempts each from the path check exactly as for the one
    registered model.
    """
    from autonomous_agent.contracts import Design
    from autonomous_agent.nodes.segments import DesignSketch, StoryDetails

    guard = Guardrail(
        role="architect",
        allowed_tools={"lk_search_code"},
        workspace=None,
        output_model=Design,
        output_models=(DesignSketch, StoryDetails),
    )
    assert guard.output_tools == {"Design", "DesignSketch", "StoryDetails"}
    payload = {"markdown": "the service writes under /etc/passwd"}
    for name in ("Design", "DesignSketch", "StoryDetails"):
        guard.check_tool_name(name)  # must not raise
        assert guard.check_call(name, payload) == payload  # the artifact is not an access
    # Every other tool is still refused by name, and still path-checked when admitted.
    with pytest.raises(GuardrailViolation, match="not permitted"):
        guard.check_tool_name("TaskDetails")
    with pytest.raises(GuardrailViolation, match="may not touch the filesystem"):
        guard.check_call("lk_search_code", {"path": "/etc/passwd"})
    # Without the models the sketch is refused: the widening is what these tests are about.
    bare = Guardrail(role="architect", allowed_tools=set(), workspace=None, output_model=Design)
    with pytest.raises(GuardrailViolation, match="not permitted for role architect"):
        bare.check_tool_name("DesignSketch")
