"""A validator that raises an exception validation does not catch is named by the sweep.

Validation turns a `ValueError`, an `AssertionError` (an `assert`) and pydantic's own errors into
a refusal with a path and a message. Any other exception raised in a validator - a `TypeError`
is the usual one - is not a refusal at all: it leaves validation as a crash, with no field named
and nothing for the author of the value to answer, however it is worded.

The sweep names it, in every validator - of a nested field or not, since the crash is the
same - and in the functions of the swept modules the validator calls. It goes by the exception
class the raise names, resolved in the function's module: a class it cannot resolve (an object
built by a call it does not know) is left alone.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError, field_validator, model_validator
from pydantic_core import PydanticCustomError

from autonomous_agent.contracts import nested_field_opening
from tests.unit.test_aa725_nested_field_refusals_open_through_the_helper import (
    Box,
    models_of,
    sweep,
    validator_modules,
)


class Unweighable(TypeError):
    """A type error by inheritance."""


class Unpacked(ValueError):
    """A value error by inheritance: validation catches it."""


class CrateRaisingATypeErrorThroughHelper(BaseModel):
    """Worded as the sweep asks, and still a crash."""

    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _weighed(cls, v: list[Box]) -> list[Box]:
        if any(box.weight < 0 for box in v):
            raise TypeError(f"{nested_field_opening('weight')}a box weighs less than nothing")
        return v


class CrateRaisingATypeErrorOnItsOwnField(BaseModel):
    """No nested field at all: the crash is the same."""

    name: str = ""

    @field_validator("name", mode="after")
    @classmethod
    def _named(cls, v: str) -> str:
        if v == "-":
            raise TypeError("write a name")
        return v


def _refuse_unweighable(boxes: list[Box]) -> None:
    if any(box.weight < 0 for box in boxes):
        raise Unweighable(f"{nested_field_opening('weight')}a box weighs less than nothing")


class CrateRaisingASubclassInAFunction(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _weighed(cls, v: list[Box]) -> list[Box]:
        _refuse_unweighable(v)
        return v


class ShipmentRaisingAPreBuiltTypeError(BaseModel):
    carrier: str = ""

    @model_validator(mode="after")
    def _carried(self) -> ShipmentRaisingAPreBuiltTypeError:
        if self.carrier == "nobody":
            error = TypeError("a shipment nobody carries is no shipment")
            raise error
        return self


class ShipmentRaisingABareClass(BaseModel):
    carrier: str = ""

    @model_validator(mode="after")
    def _carried(self) -> ShipmentRaisingABareClass:
        if self.carrier == "nobody":
            raise LookupError
        return self


class CrateRefusingAsValidationCatches(BaseModel):
    boxes: list[Box] = []
    name: str = ""

    @field_validator("boxes", mode="after")
    @classmethod
    def _weighed(cls, v: list[Box]) -> list[Box]:
        assert all(box.weight < 99 for box in v), f"{nested_field_opening('weight')}too heavy"
        if any(box.weight < 0 for box in v):
            raise Unpacked(f"{nested_field_opening('weight')}a box weighs less than nothing")
        if any(box.lid == "ajar" for box in v):
            raise PydanticCustomError("box_ajar", nested_field_opening("lid") + "a box is ajar")
        return v

    @field_validator("name", mode="after")
    @classmethod
    def _named(cls, v: str) -> str:
        if v == "-":
            raise ValueError("write a name")
        if v == "?":
            raise AssertionError("ask no name")
        return v


def test_the_premise_a_type_error_in_a_validator_leaves_validation_as_a_crash() -> None:
    with pytest.raises(TypeError):
        CrateRaisingATypeErrorOnItsOwnField(name="-")
    with pytest.raises(ValidationError):
        CrateRefusingAsValidationCatches(name="-")
    with pytest.raises(ValidationError):
        CrateRefusingAsValidationCatches(boxes=[Box(lid="a", weight=-1)])


@pytest.mark.parametrize(
    ("models", "raised"),
    [
        ([Box, CrateRaisingATypeErrorThroughHelper], "TypeError"),
        ([CrateRaisingATypeErrorOnItsOwnField], "TypeError"),
        ([Box, CrateRaisingASubclassInAFunction], "Unweighable"),
        ([ShipmentRaisingAPreBuiltTypeError], "TypeError"),
        ([ShipmentRaisingABareClass], "LookupError"),
    ],
)
def test_a_validator_raising_a_type_error_fails_the_sweep(
    models: list[type[BaseModel]], raised: str
) -> None:
    found = sweep(models)
    assert len(found) == 1, found
    assert f"raises {raised}" in found[0] and "crash" in found[0], found


def test_a_refusal_validation_catches_passes() -> None:
    assert sweep([Box, CrateRefusingAsValidationCatches]) == []


def test_the_tree_holds_no_validator_that_raises_a_type_error() -> None:
    models = models_of(validator_modules())
    assert [problem for problem in sweep(models) if "crash" in problem] == []
