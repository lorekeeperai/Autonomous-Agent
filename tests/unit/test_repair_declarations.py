"""Repair declarations reconciled — the product side: one splitting rule, applied where the
model writes test ids and where the classifier reads them.

The shapes: one `Verification.repaired` entry whose `test` is a class followed by comma-joined
method names, and one `REPAIRED_TEST` line naming several ids in the `A#m1, #m2` shorthand.
"""

from __future__ import annotations

from autonomous_agent.contracts import (
    Implementation,
    RepairedTest,
    Verification,
    VerifiedRepair,
    split_test_ids,
)
from autonomous_agent.nodes.test_preflight import _declared_pairs, classify_repairs

S9 = (
    "order.service.OrderServiceImplTest#testGetOrderById1, testGetOrderById2, testSaveChanges2, "
    "testUpdateOrder2, testDeleteOrder1, testDeleteOrder2, testModifyOrder1, testModifyOrder2, "
    "testFindOrderById1, testFindOrderById2, testCancelOrder1, testCancelOrder2, testInitOrder2, "
    "testGetOrderPrice1, testGetOrderPrice2, testPayOrder1, testPayOrder2"
)
ARM_A = (
    "UserServiceImplTest#testFindByUserId1, #testFindByUserId2, #testDeleteUser1, #testDeleteUser2, "
    "#testUpdateUser1"
)


def test_split_test_ids_expands_shorthand_and_keeps_full_ids() -> None:
    assert split_test_ids("A#m1, #m2, m3") == ["A#m1", "A#m2", "A#m3"]
    assert split_test_ids("p.A#m1, q.B#m2") == ["p.A#m1", "q.B#m2"]
    assert split_test_ids("A#m1") == ["A#m1"]
    # Backticks and trailing punctuation are stripped; empty pieces dropped; duplicates kept once.
    assert split_test_ids(" `A#m1`, `#m2`., ,A#m1") == ["A#m1", "A#m2"]
    # No class anywhere: the pieces stay as written (the caller decides what `none` means).
    assert split_test_ids("none") == ["none"]
    assert split_test_ids("m1, m2") == ["m1", "m2"]
    assert split_test_ids("") == []
    # A later full id changes the class the shorthand after it takes.
    assert split_test_ids("A#m1, #m2, B#n1, n2") == ["A#m1", "A#m2", "B#n1", "B#n2"]
    s9 = split_test_ids(S9)
    assert len(s9) == 17 and all(t.startswith("order.service.OrderServiceImplTest#") for t in s9)
    assert s9[0] == "order.service.OrderServiceImplTest#testGetOrderById1"
    arm_a = split_test_ids(ARM_A)
    assert arm_a == [
        "UserServiceImplTest#testFindByUserId1",
        "UserServiceImplTest#testFindByUserId2",
        "UserServiceImplTest#testDeleteUser1",
        "UserServiceImplTest#testDeleteUser2",
        "UserServiceImplTest#testUpdateUser1",
    ]


def test_verification_and_implementation_split_comma_joined_ids() -> None:
    v = Verification.model_validate(
        {
            "built": True,
            "tests_run": 146,
            "tests_failed": 6,
            "failing": ["other.service.OrderOtherServiceImplTest#testA, testB", "x.YTest#z"],
            "repaired": [
                {"test": S9, "reason": "class under test in this change", "related_file": "f.java"}
            ],
        }
    )
    assert len(v.repaired) == 17
    assert all(isinstance(r, VerifiedRepair) for r in v.repaired)
    assert {r.reason for r in v.repaired} == {"class under test in this change"}
    assert {r.related_file for r in v.repaired} == {"f.java"}
    assert v.repaired[-1].test == "order.service.OrderServiceImplTest#testPayOrder2"
    assert v.failing == [
        "other.service.OrderOtherServiceImplTest#testA",
        "other.service.OrderOtherServiceImplTest#testB",
        "x.YTest#z",
    ]
    # A model instance in the list splits too.
    v2 = Verification(repaired=[VerifiedRepair(test="A#m1, #m2", reason="r")])
    assert [r.test for r in v2.repaired] == ["A#m1", "A#m2"]
    # Without commas nothing changes, and `None` still reads as `[]`.
    plain = [{"test": "a.T#m", "reason": "r", "related_file": "f"}]
    assert (
        Verification.model_validate({"repaired": plain}).model_dump()
        == Verification(repaired=[VerifiedRepair(**plain[0])]).model_dump()
    )
    assert Verification.model_validate({"repaired": None, "failing": None}).repaired == []
    impl = Implementation.model_validate(
        {
            "requirement_ids": ["R1"],
            "tests_added": ["t"],
            "test_command": "mvn -o test",
            "repaired_tests": [{"test": "A#m1, #m2", "related_file": "f", "reason": "r"}],
        }
    )
    assert [r.test for r in impl.repaired_tests] == ["A#m1", "A#m2"]
    assert all(isinstance(r, RepairedTest) and r.related_file == "f" for r in impl.repaired_tests)
    none_shaped = {"requirement_ids": ["R1"], "tests_added": ["t"], "test_command": "c"}
    assert (
        Implementation.model_validate({**none_shaped, "repaired_tests": None}).repaired_tests == []
    )


def test_declared_pairs_expands_every_shape() -> None:
    pairs = _declared_pairs(
        [
            {"test": "A#m1, #m2", "file": "f", "reason": "r"},  # the stream's other key spelling
            RepairedTest(test="B#x, y", related_file="g"),
            "C#p, q",
            {"test": "", "related_file": "h"},
            7,
        ]
    )
    assert pairs == [
        {"test": "A#m1", "related_file": "f", "reason": "r"},
        {"test": "A#m2", "related_file": "f", "reason": "r"},
        {"test": "B#x", "related_file": "g", "reason": ""},
        {"test": "B#y", "related_file": "g", "reason": ""},
        {"test": "C#p", "related_file": "", "reason": ""},
        {"test": "C#q", "related_file": "", "reason": ""},
    ]


def test_classify_repairs_credits_an_expanded_declaration() -> None:
    repaired = ["a.FooTest#m1", "a.FooTest#m2", "a.FooTest#m3"]
    changed = ["svc/src/main/java/a/Other.java"]
    plain = classify_repairs(repaired, changed, declared=())
    assert plain.incidental == sorted(repaired)
    verdict = classify_repairs(
        repaired,
        changed,
        declared=[
            {"test": "a.FooTest#m1, m2", "related_file": changed[0], "reason": "covers Other"}
        ],
    )
    assert verdict.related == ["a.FooTest#m1", "a.FooTest#m2"]
    assert verdict.incidental == ["a.FooTest#m3"]
    assert [d["test"] for d in verdict.declared] == ["a.FooTest#m1", "a.FooTest#m2"]
