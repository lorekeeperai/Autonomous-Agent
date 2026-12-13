"""REPAIRED_TEST annotation before the dash.

An arm can write `REPAIRED_TEST: A#m1, #m2, … (ts-user-service) — related
to <file>: …`: a parenthetical between the ids and the dash. The comma-list reader skips
bracketed groups there and counts every id. No Bedrock, no docker.
"""

from __future__ import annotations

import json

from autonomous_agent.harness.test_repairs import (
    repaired_tests_of_stream,
)

USER_SERVICE_IMPL = "ts-user-service/src/main/java/user/service/impl/UserServiceImpl.java"
ARM_B_LINE = (
    "`REPAIRED_TEST: UserServiceImplTest#testSaveUser, #testGetAllUsers1, #testFindByUserId1, "
    "#testFindByUserId2, #testDeleteUser1, #testDeleteUser2, #testUpdateUser1, #testUpdateUser2 "
    f"(ts-user-service) — related to {USER_SERVICE_IMPL}: misplaced Mockito matchers "
    "(`any(UUID.class).toString()`), unmocked `DiscoveryClient`"
)
ARM_B_IDS = [
    "UserServiceImplTest#testSaveUser",
    "UserServiceImplTest#testGetAllUsers1",
    "UserServiceImplTest#testFindByUserId1",
    "UserServiceImplTest#testFindByUserId2",
    "UserServiceImplTest#testDeleteUser1",
    "UserServiceImplTest#testDeleteUser2",
    "UserServiceImplTest#testUpdateUser1",
    "UserServiceImplTest#testUpdateUser2",
]


def _assistant(text: str) -> str:
    return json.dumps(
        {
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
        }
    )


def test_an_annotation_between_the_ids_and_the_dash_is_skipped() -> None:
    declared = repaired_tests_of_stream([_assistant("Summary.\n" + ARM_B_LINE)])
    assert [d["test"] for d in declared] == ARM_B_IDS
    assert {d["related_file"] for d in declared} == {USER_SERVICE_IMPL}
    assert all(d["reason"].startswith("misplaced Mockito matchers") for d in declared)
    # Square brackets, two groups, and a group after a single id behave the same; the groups never become ids.
    lines = [
        _assistant(
            "REPAIRED_TEST: a.T#m [ts-a] - related to svc/src/main/java/a/T.java: covers it"
        ),
        _assistant(
            "REPAIRED_TEST: b.V#v, #w (ts-b) (2 tests) – related to svc/src/main/java/b/V.java"
        ),
        _assistant("REPAIRED_TEST: c.X#x — related to svc/src/main/java/c/X.java"),
        _assistant("REPAIRED_TEST: none"),
    ]
    declared = repaired_tests_of_stream(lines)
    assert declared == [
        {"test": "a.T#m", "related_file": "svc/src/main/java/a/T.java", "reason": "covers it"},
        {"test": "b.V#v", "related_file": "svc/src/main/java/b/V.java", "reason": ""},
        {"test": "b.V#w", "related_file": "svc/src/main/java/b/V.java", "reason": ""},
        {"test": "c.X#x", "related_file": "svc/src/main/java/c/X.java", "reason": ""},
    ]


def test_exit_criteria_repaired_test_annotation_before_the_dash() -> None:
    """Every clause of the annotation reader's contract."""
    assert len(repaired_tests_of_stream([_assistant(ARM_B_LINE)])) == 8
    assert (
        len(
            repaired_tests_of_stream([_assistant("REPAIRED_TEST: a.T#m [ts-a] (x) — related to f")])
        )
        == 1
    )
    assert repaired_tests_of_stream([_assistant("REPAIRED_TEST: none")]) == []
    assert repaired_tests_of_stream([_assistant("REPAIRED_TEST: a.T#m — related to f: r")]) == [
        {"test": "a.T#m", "related_file": "f", "reason": "r"}
    ]
