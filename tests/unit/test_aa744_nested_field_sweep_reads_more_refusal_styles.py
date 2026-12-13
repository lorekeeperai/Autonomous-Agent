"""The nested-field sweep reads more than one refusal style.

Besides `raise ValueError(...)` in a validator and in the functions it calls by a bare name, the
sweep reads four refusals; each has a counter-example here that fails the sweep and a repaired
form that passes:

1. a refusal through another exception type (`TypeError`, `AssertionError`, pydantic's custom
   error) or a bare `assert`;
2. a refusal raised in a function reached through an attribute - a method of the model
   (`cls._check(...)`), a function of a namespace or of a module (`checks.heavy(...)`);
3. a root model's validator naming one of its own fields: no container path exists, so the helper
   opening is the only way a reader gets the field;
4. a list validator that refuses the list as a whole: it says so through the marker
   `contracts.whole_list_refusal(...)`, which the sweep recognises and a reader reads as naming
   no nested field.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, ValidationError, field_validator, model_validator
from pydantic_core import PydanticCustomError

from autonomous_agent import contracts
from autonomous_agent.contracts import nested_field_named, nested_field_opening, whole_list_refusal
from tests.unit import test_aa725_nested_field_refusals_open_through_the_helper as swept
from tests.unit.test_aa725_nested_field_refusals_open_through_the_helper import Box, sweep

# --- 1. another exception type, an assert -----------------------------------------------------


class CrateRaisingATypeError(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        if any(box.lid == "open" for box in v):
            raise TypeError("`lid` entries must be closed")
        return v


#: A `TypeError` is read for its wording and named as well, since validation does not
#: catch it - two findings, where every other style gives one.
_FINDINGS = {CrateRaisingATypeError: 2}


class CrateRaisingAnAssertionError(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        if any(box.lid == "open" for box in v):
            raise AssertionError("a box is open")
        return v


class CrateRaisingACustomError(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        if any(box.lid == "open" for box in v):
            raise PydanticCustomError("box_open", "a box is open")
        return v


class CrateAsserting(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        assert all(box.lid != "open" for box in v), "a box is open"
        return v


class CrateAssertingWithoutAMessage(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        assert all(box.lid != "open" for box in v)
        return v


class CrateOfEveryStyleThroughHelper(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        assert all(box.lid != "open" for box in v), f"{nested_field_opening('lid')}a box is open"
        if any(box.lid == "ajar" for box in v):
            raise PydanticCustomError("box_ajar", nested_field_opening("lid") + "a box is ajar")
        if any(box.lid == "lost" for box in v):
            raise AssertionError(f"{nested_field_opening('lid')}a box is lost")
        return v  # a `TypeError` is no refusal style: it escapes validation


# --- 2. a function reached through an attribute -------------------------------------------------


class CrateThroughAMethod(BaseModel):
    boxes: list[Box] = []

    @staticmethod
    def _refuse_open(boxes: list[Box]) -> None:
        if any(box.lid == "open" for box in boxes):
            raise ValueError("a box is open")

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        cls._refuse_open(v)
        return v


class Checks:
    """A namespace of checks, as a class holds them."""

    @staticmethod
    def heavy(boxes: list[Box]) -> None:
        if any(box.weight > 9 for box in boxes):
            raise ValueError("a box is too heavy")

    @staticmethod
    def heavy_through_helper(boxes: list[Box]) -> None:
        if any(box.weight > 9 for box in boxes):
            raise ValueError(f"{nested_field_opening('weight')}a box is too heavy")


class CrateThroughANamespace(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _boxes_are_light(cls, v: list[Box]) -> list[Box]:
        Checks.heavy(v)
        return v


class CrateThroughAModule(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _boxes_are_light(cls, v: list[Box]) -> list[Box]:
        swept._refuse_heavy(v)
        return v


class CrateThroughAttributesAndHelper(BaseModel):
    boxes: list[Box] = []

    @staticmethod
    def _refuse_open(boxes: list[Box]) -> None:
        if any(box.lid == "open" for box in boxes):
            raise ValueError(f"{nested_field_opening('lid')}a box is open")

    @field_validator("boxes", mode="after")
    @classmethod
    def _checked(cls, v: list[Box]) -> list[Box]:
        cls._refuse_open(v)
        Checks.heavy_through_helper(v)
        return v


# --- 3. a root model's validator ----------------------------------------------------------------


class Shipment(BaseModel):
    """No model holds it: its refusal has no path at all."""

    carrier: str = ""
    sealed: bool = False

    @model_validator(mode="after")
    def _sealed_has_a_carrier(self) -> Shipment:
        if self.sealed and not self.carrier:
            raise ValueError("`carrier` is required when the shipment is sealed")
        return self


class ShipmentThroughHelper(BaseModel):
    carrier: str = ""
    sealed: bool = False

    @model_validator(mode="after")
    def _sealed_has_a_carrier(self) -> ShipmentThroughHelper:
        if self.sealed and not self.carrier:
            raise ValueError(f"{nested_field_opening('carrier')}a sealed shipment is required")
        if self.carrier == "nobody":
            raise ValueError("a shipment nobody carries is no shipment")  # the whole model
        return self


# --- 4. the list as a whole ---------------------------------------------------------------------


class CrateRefusingTheList(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _few(cls, v: list[Box]) -> list[Box]:
        if len(v) > 3:
            raise ValueError(f"at most 3 boxes fit, {len(v)} were packed")
        return v


class CrateRefusingTheListByTheMarker(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _few(cls, v: list[Box]) -> list[Box]:
        if len(v) > 3:
            raise ValueError(whole_list_refusal(f"at most 3 boxes fit, {len(v)} were packed"))
        return v


# --- the tests -----------------------------------------------------------------------------------


def _message(model: type[BaseModel], data: dict[str, Any]) -> str:
    with pytest.raises(ValidationError) as caught:
        model.model_validate(data)
    (error,) = caught.value.errors()
    return str(error["msg"])


@pytest.mark.parametrize(
    "model",
    [
        CrateRaisingATypeError,
        CrateRaisingAnAssertionError,
        CrateRaisingACustomError,
        CrateAsserting,
        CrateAssertingWithoutAMessage,
    ],
)
def test_a_refusal_through_another_exception_type_or_an_assert_is_read(
    model: type[BaseModel],
) -> None:
    found = sweep([Box, model])
    assert len(found) == _FINDINGS.get(model, 1), found
    assert all("_lids_are_closed" in problem for problem in found), found


def test_every_refusal_style_passes_through_the_helper_and_is_read_back() -> None:
    assert sweep([Box, CrateOfEveryStyleThroughHelper]) == []
    for lid in ("open", "ajar", "lost"):
        message = _message(CrateOfEveryStyleThroughHelper, {"boxes": [{"lid": lid}]})
        assert nested_field_named(message) == "lid", message


@pytest.mark.parametrize(
    "model", [CrateThroughAMethod, CrateThroughANamespace, CrateThroughAModule]
)
def test_a_refusal_in_a_function_reached_through_an_attribute_is_read(
    model: type[BaseModel],
) -> None:
    found = sweep([Box, model])
    assert len(found) == 1, found
    assert sweep([Box, CrateThroughAttributesAndHelper]) == []


def test_a_root_model_validator_naming_its_own_field_opens_with_the_helper() -> None:
    found = sweep([Shipment])
    assert len(found) == 1 and "`carrier`" in found[0], found
    assert sweep([ShipmentThroughHelper]) == []
    assert nested_field_named(_message(ShipmentThroughHelper, {"sealed": True})) == "carrier"


def test_a_list_validator_refuses_the_list_as_a_whole_by_the_marker() -> None:
    assert len(sweep([Box, CrateRefusingTheList])) == 1
    assert sweep([Box, CrateRefusingTheListByTheMarker]) == []
    assert whole_list_refusal("at most 3 boxes fit") == "at most 3 boxes fit"
    message = _message(CrateRefusingTheListByTheMarker, {"boxes": [{"lid": "a"}] * 4})
    assert "at most 3 boxes fit, 4 were packed" in message
    assert nested_field_named(message) is None, "the list is the refused field: its path names it"


def test_the_marker_stands_beside_the_helper() -> None:
    assert swept.WHOLE_LIST_MARKER == contracts.whole_list_refusal.__name__
    assert swept.HELPER == contracts.nested_field_opening.__name__


def test_the_root_model_refusal_the_widened_sweep_found_names_its_field() -> None:
    """One of the root-model refusals of the tree names its field."""
    message = _message(contracts.RequirementSet, {"status": "blocked", "requirements": []})
    assert nested_field_named(message) == "blocked_reason" and "status is blocked" in message
