"""The nested-field sweep reads a message built before the raise.

Besides a message constructed inside the `raise` statement, the sweep reads two ways of writing
the same refusal:

1. the message is built in a variable first (`message = f"..."` then `raise ValueError(message)`,
   or only its opening: `opening = nested_field_opening("lid")`);
2. the exception object is built first (`error = ValueError(...)` then `raise error`).

The sweep follows a name to what the function assigns to it - every assignment when a name
is assigned in more than one branch, each read as its own refusal. A name the function does not
assign (a parameter, a caught exception that is raised again) is not followed: a message is
then not readable and fails, a re-raised exception builds no refusal here.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, ValidationError, field_validator, model_validator

from autonomous_agent.contracts import nested_field_named, nested_field_opening, whole_list_refusal
from tests.unit.test_aa725_nested_field_refusals_open_through_the_helper import Box, sweep

# --- 1. a message built in a variable -----------------------------------------------------------


class CrateWithABuiltMessage(BaseModel):
    """Correct: the whole message, then only the opening, are built before the raise."""

    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        if any(box.lid == "open" for box in v):
            message = f"{nested_field_opening('lid')}a box is open"
            raise ValueError(message)
        if any(box.lid == "ajar" for box in v):
            opening = nested_field_opening("lid")
            raise ValueError(f"{opening}a box is ajar")
        if any(box.weight < 0 for box in v):
            text: str = nested_field_opening("weight") + "a box weighs less than nothing"
            text += " (weigh it again)"
            raise ValueError(text)
        if len(v) > 3:
            whole = whole_list_refusal(f"at most 3 boxes fit, {len(v)} were packed")
            raise ValueError(whole)
        return v


class CrateWithAWrongBuiltMessage(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        if any(box.lid == "open" for box in v):
            message = "`lid` entries must be closed"
            raise ValueError(message)
        return v


class CrateWithABuiltMessageNamingNoEntryField(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        if any(box.lid == "open" for box in v):
            message = nested_field_opening("hinge") + "a box is open"
            raise ValueError(message)
        return v


class CrateWithAMessageBuiltInTwoBranches(BaseModel):
    """One branch is correct, the other is not: each assignment is its own refusal."""

    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        if any(box.lid == "open" for box in v):
            if len(v) == 1:
                message = f"{nested_field_opening('lid')}the box is open"
            else:
                message = "a box is open"
            raise ValueError(message)
        return v


class CrateWithAMessageItDoesNotBuild(BaseModel):
    """The message comes from outside the function: not readable, so it fails."""

    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box], info: Any) -> list[Box]:
        if any(box.lid == "open" for box in v):
            raise ValueError(info)
        return v


class ShipmentWithABuiltMessage(BaseModel):
    """A root model: the built message names its field, without the helper."""

    carrier: str = ""
    sealed: bool = False

    @model_validator(mode="after")
    def _sealed_has_a_carrier(self) -> ShipmentWithABuiltMessage:
        if self.sealed and not self.carrier:
            message = "`carrier` is required when the shipment is sealed"
            raise ValueError(message)
        return self


class ShipmentWithABuiltMessageThroughHelper(BaseModel):
    carrier: str = ""
    sealed: bool = False

    @model_validator(mode="after")
    def _sealed_has_a_carrier(self) -> ShipmentWithABuiltMessageThroughHelper:
        if self.sealed and not self.carrier:
            message = f"{nested_field_opening('carrier')}a sealed shipment is required"
            raise ValueError(message)
        return self


# --- 2. a pre-built exception object ------------------------------------------------------------


class CrateRaisingAPreBuiltException(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        if any(box.lid == "open" for box in v):
            error = ValueError("a box is open")
            raise error
        return v


class CrateRaisingAPreBuiltExceptionWithABuiltMessage(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        if any(box.lid == "open" for box in v):
            message = "a box is open"
            error = ValueError(message)
            raise error from None
        return v


class CrateRaisingAPreBuiltExceptionThroughHelper(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        if any(box.lid == "open" for box in v):
            message = f"{nested_field_opening('lid')}a box is open"
            error = ValueError(message)
            raise error
        return v


class CrateRaisingAgainWhatItCaught(BaseModel):
    """A caught exception raised again builds no refusal here; the one in the `try` is read."""

    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        try:
            if any(box.lid == "open" for box in v):
                raise ValueError(f"{nested_field_opening('lid')}a box is open")
        except ValueError as caught:  # noqa: TRY203 - the shape under test
            raise caught  # noqa: TRY201
        return v


# --- the tests -----------------------------------------------------------------------------------


def _message(model: type[BaseModel], data: dict[str, Any]) -> str:
    with pytest.raises(ValidationError) as caught:
        model.model_validate(data)
    (error,) = caught.value.errors()
    return str(error["msg"])


def test_a_correct_message_built_in_a_variable_passes_the_sweep() -> None:
    assert sweep([Box, CrateWithABuiltMessage]) == []
    assert sweep([ShipmentWithABuiltMessageThroughHelper]) == []
    for lid in ("open", "ajar"):
        message = _message(CrateWithABuiltMessage, {"boxes": [{"lid": lid}]})
        assert nested_field_named(message) == "lid", message


def test_a_wrong_message_built_in_a_variable_fails_the_sweep() -> None:
    found = sweep([Box, CrateWithAWrongBuiltMessage])
    assert len(found) == 1 and "_lids_are_closed" in found[0], found
    wrong_field = sweep([Box, CrateWithABuiltMessageNamingNoEntryField])
    assert len(wrong_field) == 1 and "`hinge`" in wrong_field[0], wrong_field
    assert len(sweep([Box, CrateWithAMessageBuiltInTwoBranches])) == 1
    assert len(sweep([Box, CrateWithAMessageItDoesNotBuild])) == 1
    root = sweep([ShipmentWithABuiltMessage])
    assert len(root) == 1 and "`carrier`" in root[0], root


def test_a_pre_built_exception_is_read() -> None:
    found = sweep([Box, CrateRaisingAPreBuiltException])
    assert len(found) == 1 and "_lids_are_closed" in found[0], found
    assert len(sweep([Box, CrateRaisingAPreBuiltExceptionWithABuiltMessage])) == 1
    assert sweep([Box, CrateRaisingAPreBuiltExceptionThroughHelper]) == []
    assert sweep([Box, CrateRaisingAgainWhatItCaught]) == []
    message = _message(CrateRaisingAPreBuiltExceptionThroughHelper, {"boxes": [{"lid": "open"}]})
    assert nested_field_named(message) == "lid", message
