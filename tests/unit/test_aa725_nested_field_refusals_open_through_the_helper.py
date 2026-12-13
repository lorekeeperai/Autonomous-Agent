"""Every validator that refuses a nested field opens its message through the shared helper,
enforced by a sweep.

A refusal's path ends at the container - the list a validator stands on, or the field that holds
the sub-model whose validator raised - so the message is the only place the nested field is named.
The wording has one place (`authoring.nested_field_opening` writes it,
`authoring.nested_field_named` reads it); a validator that does not use it is counted under its
container.

The sweep is **static**: it finds the validators through pydantic's own registry of the models,
reads each validator's source and looks at every `raise ValueError(...)` in it and in the
functions of the swept modules it calls. Two kinds of validator refuse a nested field:

* a field validator on a field that holds sub-models (`boxes: list[Box]`): every refusal opens
  with `nested_field_opening(<a field of the sub-model>)`;
* a model validator of a model another model holds (`Crate.label: Label`): a refusal that names
  one of the model's own fields - as its first word, or in backticks - opens with the helper. A
  refusal that names none speaks for the whole model and stays as it is.

A refusal is any `raise <Error>(...)` - a `TypeError`, an `AssertionError`, pydantic's custom error
(its message is the second argument) - or an `assert`, with or without a message; the functions
followed are also those reached through an attribute (`cls._check(...)`, `checks.heavy(...)`); a
**root** model's validator that names one of its own fields opens with the helper too, since its
refusal has no path at all; and a list validator that refuses the list as a whole says so with
`whole_list_refusal(...)`, which passes. The counter-examples of those four stand in `test_aa744_*`.

The sweep follows a name to what the function assigns to it: a message built in a variable before
the raise is read as if written in it, and so is a pre-built exception object
(`error = ValueError(...)` then `raise error`). The counter-examples stand in `test_aa762_*`.

The sweep names a validator - any validator, of a nested field or not - that raises an
exception validation does not catch (a `TypeError`, say): that is no refusal but a crash, however
it is worded. The counter-examples stand in `test_aa763_*`.

Static rather than driven with bad values, so a new validator is covered with no bad value to
invent for it; some validators of the tree are driven as well, below.
"""

from __future__ import annotations

import ast
import builtins
import copy
import importlib
import inspect
import re
import textwrap
import typing
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError, field_validator, model_validator
from pydantic_core import PydanticCustomError, PydanticKnownError, PydanticOmit, PydanticUseDefault

import autonomous_agent
from autonomous_agent.authoring import nested_field_named, nested_field_opening
from autonomous_agent.contracts import BlastRadius, GuidanceRecord, whole_list_refusal

HELPER = nested_field_opening.__name__
#: How a list validator says it refuses the list as a whole.
WHOLE_LIST_MARKER = whole_list_refusal.__name__
#: Where an exception type carries its message when not first: `(type, message, ...)`.
_MESSAGE_ARGUMENT = {"PydanticCustomError": 1, "PydanticKnownError": 1}
#: What validation turns into a refusal, or reads as its own signal. Anything else a
#: validator raises leaves validation as a crash.
_CAUGHT_BY_VALIDATION: tuple[type[BaseException], ...] = (
    ValueError,
    AssertionError,
    PydanticCustomError,
    PydanticKnownError,
    PydanticOmit,
    PydanticUseDefault,
)
_VALIDATOR_DECORATORS = re.compile(r"\b(?:field_validator|model_validator)\b")
_BACKTICKED = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`")
_FIRST_WORD = re.compile(r"^\s*(?:(?:the|a|an)\s+)?`?([A-Za-z_][A-Za-z0-9_]*)")


# --- the sweep -------------------------------------------------------------------------------


def validator_modules() -> list[ModuleType]:
    """Every module of the package whose source names a pydantic validator decorator."""
    root = Path(autonomous_agent.__file__).parent
    names = []
    for path in sorted(root.rglob("*.py")):
        if _VALIDATOR_DECORATORS.search(path.read_text(encoding="utf-8")):
            relative = path.relative_to(root).with_suffix("")
            names.append(".".join((autonomous_agent.__name__, *relative.parts)))
    return [importlib.import_module(name) for name in names]


def models_of(modules: Iterable[ModuleType]) -> list[type[BaseModel]]:
    """The pydantic models the modules define, each once."""
    found: dict[str, type[BaseModel]] = {}
    for module in modules:
        for value in vars(module).values():
            if (
                isinstance(value, type)
                and issubclass(value, BaseModel)
                and value.__module__ == module.__name__
            ):
                found.setdefault(f"{value.__module__}.{value.__qualname__}", value)
    return list(found.values())


def _held(annotation: Any) -> Iterator[type[BaseModel]]:
    """The models an annotation holds, at any depth (`list[Box]`, `Box | None`, `dict[str, Box]`)."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
    for argument in typing.get_args(annotation):
        yield from _held(argument)


def _leading_call(message: ast.expr | None) -> tuple[str | None, str | None]:
    """The function a message expression opens by calling, and its literal first argument."""
    if message is None:
        return None, None
    first = message
    while True:
        if isinstance(first, ast.JoinedStr) and first.values:
            first = first.values[0]
        elif isinstance(first, ast.FormattedValue):
            first = first.value
        elif isinstance(first, ast.BinOp) and isinstance(first.op, ast.Add):
            first = first.left
        else:
            break
    if not isinstance(first, ast.Call):
        return None, None
    argument = first.args[0] if first.args else None
    literal = argument.value if isinstance(argument, ast.Constant) else None
    return _called_name(first.func), literal if isinstance(literal, str) else None


def _called_name(called: ast.expr) -> str | None:
    return called.attr if isinstance(called, ast.Attribute) else getattr(called, "id", None)


def _leading_helper_field(message: ast.expr | None) -> tuple[bool, str | None]:
    """Whether a message expression opens with a call of the helper, and its literal argument."""
    name, literal = _leading_call(message)
    return (True, literal) if name == HELPER else (False, None)


def _literal_text(message: ast.expr | None) -> str:
    """The text a message expression spells out itself, in order."""
    if message is None:
        return ""
    return "".join(
        node.value
        for node in ast.walk(message)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    )


def _leading_text(message: ast.expr | None) -> str:
    first = message
    while isinstance(first, ast.BinOp) and isinstance(first.op, ast.Add):
        first = first.left
    if isinstance(first, ast.JoinedStr) and first.values:
        first = first.values[0]
    return first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else ""


def _function_tree(function: Any) -> ast.AST | None:
    try:
        return ast.parse(textwrap.dedent(inspect.getsource(function)))
    except OSError, TypeError, SyntaxError:
        return None


#: How many names deep a built message is followed: `raise E(a)`, `a = f"{b}..."`, ...
_NAME_DEPTH = 4
#: What a name inside a message is replaced by: text, or a call that may write the opening.
_MESSAGE_PARTS = (ast.JoinedStr, ast.Constant, ast.BinOp, ast.Call)


def _mentions(expression: ast.expr, name: str) -> bool:
    return any(isinstance(node, ast.Name) and node.id == name for node in ast.walk(expression))


def _assignments(tree: ast.AST) -> dict[str, list[ast.expr]]:
    """What a function assigns to each of its plain names, in source order. An
    assignment that extends the name (`message = message + ...`, `message += ...`) is left out:
    the first one wrote the opening."""
    found: dict[str, list[ast.expr]] = {}
    for node in ast.walk(tree):
        target: ast.expr | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            target = node.target
        value = getattr(node, "value", None)
        if isinstance(target, ast.Name) and value is not None and not _mentions(value, target.id):
            found.setdefault(target.id, []).append(value)
    return found


class _Inlined(ast.NodeTransformer):
    """A message expression with each name the function assigns once replaced by its value."""

    def __init__(self, assigned: dict[str, list[ast.expr]], depth: int) -> None:
        self.assigned = assigned
        self.depth = depth

    def visit_Name(self, node: ast.Name) -> ast.AST:
        values = self.assigned.get(node.id, [])
        if self.depth <= 0 or len(values) != 1 or not isinstance(values[0], _MESSAGE_PARTS):
            return node
        return _Inlined(self.assigned, self.depth - 1).visit(copy.deepcopy(values[0]))


def _built(
    expression: ast.expr | None, assigned: dict[str, list[ast.expr]], depth: int = _NAME_DEPTH
) -> list[ast.expr | None]:
    """The expressions a message or an exception stands for: itself when written in
    place, what the function assigns to it when it is a name - one per assignment, since a name
    assigned in two branches is two refusals. A name the function never assigns stays a name."""
    if expression is None:
        return [None]
    if isinstance(expression, ast.Name) and depth > 0 and assigned.get(expression.id):
        return [
            built
            for value in assigned[expression.id]
            for built in _built(value, assigned, depth - 1)
        ]
    return [_Inlined(assigned, depth).visit(copy.deepcopy(expression))]


def _resolved(called: ast.expr, scope: dict[str, Any], owner: type | None) -> Any:
    """What a call's function expression names: a bare name of the function's module, or an
    attribute of one - of the validator's own model through `self` / `cls`, of a class or a
    module otherwise. `None` when it cannot be told statically."""
    if isinstance(called, ast.Name):
        return scope.get(called.id)
    if not isinstance(called, ast.Attribute):
        return None
    base = called.value
    if isinstance(base, ast.Name) and base.id in ("self", "cls") and base.id not in scope:
        target: Any = owner
    else:
        target = _resolved(base, scope, owner)
    if target is None:
        return None
    try:
        found = getattr(target, called.attr, None)
    except Exception:  # noqa: BLE001 - a property that raises names no function
        return None
    return getattr(found, "__func__", found)


def _exception_class(
    raised: ast.expr, scope: dict[str, Any], owner: type | None
) -> type[BaseException] | None:
    """The exception class a raise names, resolved in the function's module and among
    the builtins; `None` when it cannot be told statically."""
    found = _resolved(raised, scope, owner)
    if found is None and isinstance(raised, ast.Name):
        found = getattr(builtins, raised.id, None)
    return found if isinstance(found, type) and issubclass(found, BaseException) else None


def _refusals(
    function: Any, modules: frozenset[str], owner: type | None = None
) -> Iterator[tuple[str, ast.expr | None]]:
    """`(where, message)` of every refusal `_raised` reads that is written as one - a constructed
    exception or an `assert`."""
    for where, _, message, constructed in _raised(function, modules, owner):
        if constructed:
            yield where, message


def _escapes(function: Any, modules: frozenset[str], owner: type | None) -> Iterator[str]:
    """The raises of a validator that validation does not catch, as problems."""
    for where, raised, _, _ in _raised(function, modules, owner):
        if raised is not None and not issubclass(raised, _CAUGHT_BY_VALIDATION):
            yield (
                f"{where}: raises {raised.__name__}, which validation does not catch - it "
                "escapes as a crash and names no field; refuse with ValueError"
            )


def _raised(
    function: Any, modules: frozenset[str], owner: type | None = None
) -> Iterator[tuple[str, type[BaseException] | None, ast.expr | None, bool]]:
    """`(where, exception class, message, constructed)` of every refusal of a validator and of
    the functions of the swept modules it calls, at any depth (the class is `None` when it cannot
    be told, `constructed` false for a class raised bare): a `raise <Error>(...)` of any exception
    type - its message the first argument, or where `_MESSAGE_ARGUMENT` says - and an `assert`.
    The message is `None` where the refusal carries none. A
    called function is followed by its bare name or through an attribute (`_resolved`). A message
    built in a variable and an exception object built before its `raise` are read through the
    function's assignments (`_built`); a raised name the function never assigns - a
    caught exception raised again - builds no refusal here."""
    seen: set[Any] = set()
    queue = [inspect.unwrap(getattr(function, "__func__", function))]
    while queue:
        current = queue.pop()
        if current in seen:
            continue
        seen.add(current)
        tree = _function_tree(current)
        if tree is None:
            continue
        scope = getattr(current, "__globals__", {})
        where = f"{current.__module__}.{current.__qualname__}"
        assigned = _assignments(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Raise):
                raised = [node.exc] if isinstance(node.exc, ast.Call) else []
                if isinstance(node.exc, ast.Name):  # a pre-built exception object
                    raised = [v for v in assigned.get(node.exc.id, []) if isinstance(v, ast.Call)]
                if node.exc is not None and not raised:  # a class raised bare
                    bare = _exception_class(node.exc, scope, owner)
                    if bare is not None:
                        yield where, bare, None, False
                for built in raised:
                    kind = _exception_class(built.func, scope, owner)
                    index = _MESSAGE_ARGUMENT.get(_called_name(built.func) or "", 0)
                    arguments = built.args
                    message = arguments[index] if len(arguments) > index else None
                    for alternative in _built(message, assigned):
                        yield where, kind, alternative, True
            elif isinstance(node, ast.Assert):
                for alternative in _built(node.msg, assigned):
                    yield where, AssertionError, alternative, True
            elif isinstance(node, ast.Call):
                called = _resolved(node.func, scope, owner)
                called = inspect.unwrap(called) if callable(called) else called
                if inspect.isfunction(called) and called.__module__ in modules:
                    queue.append(called)


def sweep(models: Iterable[type[BaseModel]]) -> list[str]:
    """The refusals of a nested field that do not open through the helper - `[]` when all do."""
    models = list(models)
    modules = frozenset(model.__module__ for model in models)
    nested = {
        held
        for model in models
        for field in model.model_fields.values()
        for held in _held(field.annotation)
    }
    problems: dict[str, None] = {}
    for model in models:
        decorators = model.__pydantic_decorators__
        # A raise validation does not catch is a crash in any validator.
        for decorator in (
            *decorators.field_validators.values(),
            *decorators.model_validators.values(),
        ):
            problems.update(dict.fromkeys(_escapes(decorator.func, modules, model)))
        for decorator in decorators.field_validators.values():
            entry_fields = {
                name
                for field in decorator.info.fields
                if field in model.model_fields
                for held in _held(model.model_fields[field].annotation)
                for name in held.model_fields
            }
            if not entry_fields:
                continue
            for where, message in _refusals(decorator.func, modules, model):
                if _leading_call(message)[0] == WHOLE_LIST_MARKER:
                    continue  # the list as a whole: its path names it
                opened, named = _leading_helper_field(message)
                if not opened:
                    problems[
                        f"{where}: a refusal on a field that holds sub-models does not open "
                        f"with {HELPER}(...), nor says it refuses the whole list with "
                        f"{WHOLE_LIST_MARKER}(...)"
                    ] = None
                elif named is not None and named not in entry_fields:
                    problems[f"{where}: `{named}` is no field of the entries"] = None
        # A root model's validator is swept too - its refusal has no path at all.
        held_by_another = any(issubclass(model, held) for held in nested)
        own = set(model.model_fields)
        for decorator in decorators.model_validators.values():
            for where, message in _refusals(decorator.func, modules, model):
                opened, named = _leading_helper_field(message)
                if opened:
                    if named is not None and named not in own:
                        problems[f"{where}: `{named}` is no field of {model.__name__}"] = None
                    continue
                first = _FIRST_WORD.match(_leading_text(message))
                names = set(_BACKTICKED.findall(_literal_text(message)))
                if first is not None:
                    names.add(first.group(1))
                for name in sorted(names & own):
                    problems[
                        f"{where}: names `{name}`, a field of "
                        f"{'a model another model holds' if held_by_another else 'a root model'}"
                        f", without {HELPER}(...)"
                    ] = None
    return list(problems)


# --- synthetic models: the counter-examples and their repaired forms ---------------------------


class Box(BaseModel):
    lid: str
    weight: int = 0


class Label(BaseModel):
    """A sub-model whose own validator names its field another way."""

    owner: str = ""
    stamped: bool = False

    @model_validator(mode="after")
    def _stamped_has_an_owner(self) -> Label:
        if self.stamped and not self.owner:
            raise ValueError("owner is required when stamped is true")
        return self


class LabelThroughHelper(BaseModel):
    owner: str = ""
    stamped: bool = False

    @model_validator(mode="after")
    def _stamped_has_an_owner(self) -> LabelThroughHelper:
        if self.stamped and not self.owner:
            raise ValueError(f"{nested_field_opening('owner')}a stamped label is required")
        if self.owner == "nobody":
            raise ValueError("a label nobody owns is no label")  # speaks for the whole model
        return self


class Crate(BaseModel):
    """A container whose validator names the entries' field another way."""

    boxes: list[Box] = []
    label: Label | None = None

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        if any(box.lid == "open" for box in v):
            raise ValueError("`lid` entries must be closed")
        return v


def _refuse_heavy(boxes: list[Box]) -> None:
    if any(box.weight > 9 for box in boxes):
        raise ValueError("a box is too heavy")


class CrateThroughAFunction(BaseModel):
    """The refusal is raised by a function the validator calls."""

    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _boxes_are_light(cls, v: list[Box]) -> list[Box]:
        _refuse_heavy(v)
        return v


class CrateThroughHelper(BaseModel):
    boxes: list[Box] = []
    label: LabelThroughHelper | None = None
    name: str = ""

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        bad = [box for box in v if box.lid == "open"]
        if bad:
            raise ValueError(f"{nested_field_opening('lid')}{len(bad)} boxes is open")
        return v

    @field_validator("name", mode="after")
    @classmethod
    def _named(cls, v: str) -> str:
        if v == "-":
            raise ValueError("write a name")  # its own field: the path names it
        return v


class CrateNamingNoEntryField(BaseModel):
    boxes: list[Box] = []

    @field_validator("boxes", mode="after")
    @classmethod
    def _lids_are_closed(cls, v: list[Box]) -> list[Box]:
        if any(box.lid == "open" for box in v):
            raise ValueError(f"{nested_field_opening('hinge')}a box is open")
        return v


# --- the tests -----------------------------------------------------------------------------------


def test_a_validator_message_naming_a_nested_field_another_way_fails_the_sweep() -> None:
    """Each counter-example is found, and its repaired form is not."""
    container = sweep([Box, Crate])
    assert len(container) == 1 and "_lids_are_closed" in container[0], container
    sub_model = sweep([Label, Crate])
    assert any("_stamped_has_an_owner" in p and "`owner`" in p for p in sub_model), sub_model
    assert len(sweep([Box, CrateThroughAFunction])) == 1, "a refusal in a called function is read"
    wrong_field = sweep([Box, CrateNamingNoEntryField])
    assert len(wrong_field) == 1 and "`hinge`" in wrong_field[0]
    assert sweep([Box, LabelThroughHelper, CrateThroughHelper]) == []
    # A model no other model holds is swept as well - its refusal has no path at all.
    assert any("a root model" in p and "`owner`" in p for p in sweep([Label]))
    # What the helper opens is what its reader gets back, as pydantic words the refusal.
    with pytest.raises(ValidationError) as caught:
        CrateThroughHelper(boxes=[Box(lid="open")])
    assert nested_field_named(caught.value.errors()[0]["msg"]) == "lid"
    with pytest.raises(ValidationError) as caught:
        Crate(boxes=[Box(lid="open")])
    assert nested_field_named(caught.value.errors()[0]["msg"]) is None


def test_the_tree_passes_the_sweep() -> None:
    modules = validator_modules()
    names = {module.__name__ for module in modules}
    assert {"autonomous_agent.authoring", "autonomous_agent.contracts"} <= names
    models = models_of(modules)
    assert len(models) > 20, "the sweep reads the artifact models"
    assert sweep(models) == []


def _message(model: type[BaseModel], data: dict[str, Any]) -> str:
    with pytest.raises(ValidationError) as caught:
        model.model_validate(data)
    (error,) = caught.value.errors()
    return str(error["msg"])


def test_the_validators_the_sweep_found_name_their_field_through_the_helper() -> None:
    """Driven: the refusals of a model another model holds are read back by the helper's reader."""
    guidance = {"queries": ["templates"], "sources": [], "fallback_used": True, "summary": "read"}
    assert nested_field_named(_message(GuidanceRecord, guidance)) == "fallback_file"
    assert nested_field_named(_message(GuidanceRecord, {**guidance, "fallback_used": False})) == (
        "sources"
    )
    untraced = _message(
        BlastRadius, {"changed": ["orders@main::Order.settle"], "traced": [], "summary": "s"}
    )
    assert nested_field_named(untraced) == "changed" and "not traced" in untraced
