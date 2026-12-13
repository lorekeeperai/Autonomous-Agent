"""Compare the keys of a dump block a test is about.

A test that pins a whole block of the `flow_facts` dump by equality fails whenever another row adds
a key to that block, although nothing the test is about changed. `named` cuts a block down to the
keys the expectation names, at every depth of nested mappings, so `assert named(block, expected) ==
expected` fails on a named key that is missing or different and on nothing else.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: What `named` puts under an expected key the block does not hold: equal to nothing a dump holds.
MISSING = "«missing»"


def named(block: Any, expected: Any) -> Any:
    """`block` cut down to the keys `expected` names, recursively through mappings; anything that
    is not a mapping on both sides - a list, a number, `None` - is returned whole. An expected
    empty mapping names no key: pin a block that must stay empty with `==`."""
    if not isinstance(block, Mapping) or not isinstance(expected, Mapping):
        return block
    return {
        key: named(block[key], want) if key in block else MISSING for key, want in expected.items()
    }
