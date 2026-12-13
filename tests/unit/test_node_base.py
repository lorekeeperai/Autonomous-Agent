import json

import pytest
from strands.multiagent.base import Status
from strands.types.content import ContentBlock

from autonomous_agent.contracts import Task
from autonomous_agent.nodes.base import (
    FunctionNode,
    extract_json_object,
    node_result,
    payload_of,
    task_text,
)


async def test_function_node_runs_the_function_and_wraps_the_payload() -> None:
    node = FunctionNode(lambda task, state: {"seen": str(task)}, name="probe")
    result = await node.invoke_async("hello", {})
    assert result.status == Status.COMPLETED
    assert '"seen": "hello"' in payload_of(result.results["probe"])


async def test_function_node_receives_invocation_state() -> None:
    """The ledger reaches a node this way, which is how a gate records anything at all."""
    node = FunctionNode(lambda task, state: {"run_id": state["run_id"]}, name="probe")
    result = await node.invoke_async("x", {"run_id": "r1"})
    assert '"run_id": "r1"' in payload_of(result.results["probe"])


async def test_function_node_marks_failure_status_on_exception() -> None:
    def boom(task: object, state: dict) -> None:
        raise ValueError("nope")

    node = FunctionNode(boom, name="probe")
    with pytest.raises(ValueError, match="nope"):
        await node.invoke_async("x", {})


def test_task_text_passes_a_plain_string_through() -> None:
    assert task_text("build me a thing") == "build me a thing"


def test_task_text_concatenates_the_upstream_sections_of_a_content_block_list() -> None:
    task = [
        ContentBlock(text="Original Task: build me a thing"),
        ContentBlock(text="\nInputs from previous nodes:"),
        ContentBlock(text="\nFrom business:"),
        ContentBlock(text='  - Agent: {"status": "validated"}'),
    ]
    assert task_text(task) == '\nFrom business:\n  - Agent: {"status": "validated"}'


def test_task_text_drops_the_stakeholder_prompt_from_the_parse_surface() -> None:
    """A deterministic node parses artifacts, and the prompt is not one.

    Prose as ordinary as *make it return {"status": "ok"} on success* puts a decodable,
    RequirementSet-shaped object ahead of the real artifact, on which `req_gate` would raise a
    ValidationError and the run die on a traceback with no HALT.md. Narrowing removes the shadow at source.
    """
    task = [
        ContentBlock(text='Original Task: make it return {"status": "ok"} on success'),
        ContentBlock(text="\nInputs from previous nodes:"),
        ContentBlock(text="\nFrom business:"),
        ContentBlock(text='  - Agent: {"status": "validated", "requirements": []}'),
    ]
    text = task_text(task)
    assert '{"status": "ok"}' not in text
    assert '{"status": "validated", "requirements": []}' in text


def test_task_text_keeps_everything_when_there_is_no_upstream_section() -> None:
    """An entry point invoked with raw content blocks has no `From <node>:` header to narrow to."""
    task = [ContentBlock(text="Original Task: build me a thing")]
    assert task_text(task) == "Original Task: build me a thing"


def test_task_text_keeps_a_dependency_artifact_parseable() -> None:
    """The regression this helper exists for: str() of a block list is a dict repr, not JSON."""
    artifact = {"status": "validated", "requirements": []}
    task = [ContentBlock(text=f"  - Agent: {json.dumps(artifact)}")]
    assert json.loads(task_text(task).split("Agent: ", 1)[1]) == artifact
    assert "{'text'" in str(task), "str() would have captured the dict repr instead"


def test_task_text_ignores_blocks_that_carry_no_text() -> None:
    task = [
        ContentBlock(image={"format": "png", "source": {"bytes": b""}}),
        ContentBlock(text="the payload"),
    ]
    assert task_text(task) == "the payload"


def test_task_text_of_a_textless_task_is_empty_so_the_parser_can_complain() -> None:
    assert task_text([{"interruptResponse": {"interruptId": "i-1"}}]) == ""
    assert task_text([]) == ""


def test_task_text_falls_back_to_str_for_any_other_shape() -> None:
    assert task_text(42) == "42"


async def test_function_node_normalizes_a_content_block_task_before_calling_the_function() -> None:
    node = FunctionNode(lambda task, state: {"seen": task}, name="probe")
    result = await node.invoke_async([ContentBlock(text="hello")], {})
    assert '"seen": "hello"' in payload_of(result.results["probe"])


def test_extract_json_object_takes_the_artifact_out_of_surrounding_prose() -> None:
    text = 'Here you go:\n{"status": "validated"}\nHope that helps.'
    assert extract_json_object(text) == {"status": "validated"}


def test_extract_json_object_ignores_braces_that_are_not_json() -> None:
    """The SDK prepends the stakeholder's prompt, and a greedy regex would span from a brace in that
    prompt to the last brace in the artifact."""
    text = (
        "Original Task: rebuild the {placeholder} report so it returns {reach, frequency}\n"
        'From business:\n  - Agent: {"status": "validated", "requirements": []}'
    )
    assert extract_json_object(text) == {"status": "validated", "requirements": []}


def test_extract_json_object_handles_nesting_and_trailing_text() -> None:
    text = 'prefix {"a": {"b": [1, 2]}} suffix }'
    assert extract_json_object(text) == {"a": {"b": [1, 2]}}


def test_extract_json_object_returns_none_when_nothing_decodes() -> None:
    assert extract_json_object("I could not decide.") is None
    assert extract_json_object("a {broken: payload") is None
    assert extract_json_object("") is None


def test_extract_json_object_skips_valid_json_the_caller_does_not_recognise() -> None:
    """Decoding is not enough: a prompt may quote a perfectly valid object ahead of the artifact."""
    text = (
        'Original Task: the endpoint should return {"reach": 123}\n'
        'From business:\n  - Agent: {"status": "validated", "requirements": []}'
    )
    assert extract_json_object(text) == {"reach": 123}, "no predicate: document order still wins"
    assert extract_json_object(text, lambda d: "status" in d) == {
        "status": "validated",
        "requirements": [],
    }


def test_extract_json_object_returns_none_when_the_predicate_matches_nothing() -> None:
    text = 'a {"reach": 123} and a {"frequency": 4} but no artifact'
    assert extract_json_object(text, lambda d: "stories" in d) is None


def test_extract_json_object_offers_nested_objects_to_the_predicate() -> None:
    """The outer object is offered first; an inner one can still be recognised."""
    text = '{"wrapper": {"stories": ["S-1"]}}'
    assert extract_json_object(text, lambda d: "stories" in d) == {"stories": ["S-1"]}


def _artifact() -> Task:
    """A small validated artifact, standing in for whatever a role emits.

    `Task` is the smallest thing a role's `structured_output` really carries.
    """
    return Task(id="T-1", title="Add the guard", requirement_ids=["R-1"], steps=["write it"])


def test_payload_of_prefers_the_validated_structured_output_over_the_prose() -> None:
    """A role Agent carries its artifact in structured_output; the message text is commentary."""
    from strands.agent.agent_result import AgentResult
    from strands.multiagent.base import NodeResult
    from strands.telemetry.metrics import EventLoopMetrics
    from strands.types.content import Message

    artifact = _artifact()
    agent_result = AgentResult(
        stop_reason="end_turn",
        message=Message(role="assistant", content=[ContentBlock(text="Looks good to me!")]),
        metrics=EventLoopMetrics(),
        state={},
        structured_output=artifact,
    )
    text = payload_of(NodeResult(result=agent_result, status=Status.COMPLETED))
    assert json.loads(text) == artifact.model_dump()
    assert "Looks good" not in text


def test_node_result_round_trips_a_pydantic_payload() -> None:
    artifact = _artifact()
    text = payload_of(node_result("task_gate", artifact).results["task_gate"])
    assert '"id":"T-1"' in text.replace(" ", "")


def test_node_result_reports_zero_usage_when_a_node_made_no_model_calls() -> None:
    usage = node_result("probe", {}).accumulated_usage
    assert usage == {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}


def test_node_result_fills_in_a_counter_a_model_omitted() -> None:
    """`Usage` requires three counters; a partial report must not produce a partial Usage.

    The Graph sums with `.get(key, 0)`, so the filled-in zero is the number it would have
    used anyway - but a consumer that indexes the key directly would raise on a
    dict passed through untouched.
    """
    usage = node_result("task_gate", {}, usage={"inputTokens": 100}).accumulated_usage
    assert usage == {"inputTokens": 100, "outputTokens": 0, "totalTokens": 0}


def test_node_result_carries_the_optional_cache_counters_only_when_reported() -> None:
    reported = {
        "inputTokens": 10,
        "outputTokens": 2,
        "totalTokens": 12,
        "cacheReadInputTokens": 7,
    }
    usage = node_result("task_gate", {}, usage=reported).accumulated_usage
    assert usage["cacheReadInputTokens"] == 7
    assert "cacheWriteInputTokens" not in usage, "an unreported cache counter is absent, not zero"
