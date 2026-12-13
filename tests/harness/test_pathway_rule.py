"""The pathway rule for arm B.

An arm that reads the candidate repositories' code for the *mechanism* by which the start
repository's data reaches them changes
them; an arm that searches them for the *feature* excludes them. One harness constant, `PATHWAY_RULE`,
tells arm B to ask the pathway question before resolving a scope, to treat graph answers as a lower bound
and to read a candidate's code before excluding it - then the order of work, *Lorekeeper to find, code to
understand, Lorekeeper to confirm*. It rides last in `GROUNDED_ARM_SYSTEM_PROMPT`; arm A - the control -
is told nothing; `LOREKEEPER_FIRST_RULE` (also every arm-X role's preamble) and `BLAST_RADIUS_RULE` are
byte-identical; a dated `PATHWAY_DEVIATION` lands in run-meta.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import re
from pathlib import Path
from typing import Any, cast

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    ARM_A_SYSTEM_PROMPT,
    ARM_B_SYSTEM_PROMPT,
    BLAST_RADIUS_DEVIATION,
    BLAST_RADIUS_RULE,
    GROUNDED_ARM_SYSTEM_PROMPT,
    LOREKEEPER_FIRST_RULE,
    PATHWAY_DEVIATION,
    PATHWAY_RULE,
    SEARCH_SCOPE_RULE,
    TEST_REPAIR_RULE,
)
from autonomous_agent.harness.multirepo import RepoDaemon, contained_preamble, environment_preamble
from tests.harness.arm_prompt_support import _argvs_seen

#: sha256 of every text the rule must leave byte-identical.
#: A change to any of them is a change to the control or to arm X's preamble.
PINNED_DIGESTS: dict[str, str] = {
    "LOREKEEPER_FIRST_RULE": "57dcd1c4c9637f20cbe8e8fb1af4cf8c4c253641196179f2f1b6b832d262fa00",
    "BLAST_RADIUS_RULE": "a8fda1637c24ca5868138acb35433f21f6251a5380c5a492804735369f79726c",
    "ARM_A_SYSTEM_PROMPT": "9c90346431192ddb793b25b4c1ffc5bcf756d329b4873b5ccda30cbccefec7ac",
    "contained_preamble": "a73c1e0ee374b76a0ebee93b50e764350ded86ff4fc63ade4513d25f62affa95",
    "environment_preamble": "2fd30a2edcc49105eade340eed6dcb74f7dc0785633b11b017dd90111cbd3797",
}

#: The imperative the rule may not carry: after "every/each/a repository|service|consumer|surface
#: that …" no "change", "modify", "edit" or "add a story" inside the same sentence. The sentences say
#: search, read, record.
NO_IMPERATIVE = re.compile(
    r"\b(every|each|any|all|a)\s+(repository|repositories|service|services|consumer|consumers|surface|surfaces)\b"
    r"[^.;]*\b(change|modify|edit|touch|rewrite)\s+(it|them|that|those|these|the|every|each|all)\b"
    r"|\badd (a|one) (story|task)\b",
    re.IGNORECASE,
)

#: Service, repository and event names of a recorded run - evidence, never vocabulary.
CORPUS_NOUNS: tuple[str, ...] = (
    "sdk-scheme-adapter",
    "mojaloop",
    "central-ledger",
    "ml-api-adapter",
    "quoting-service",
    "reporting-hub",
    "reporting-events-processor",
    "reporting-aggregator",
    "central-event-processor",
    "ml-notification",
    "api-snippets",
    "transferUI",
    "thirdparty-sdk",
    "account-lookup-service",
    "transaction-requests-service",
    "train-ticket",
    "ts-travel",
)


def shipped_texts() -> dict[str, str]:
    """Every text an arm is told that this feature may have touched, rendered with neutral arguments."""

    class _Daemon:
        port = 40000

    services = ["alpha-service", "beta-service"]
    return {
        "LOREKEEPER_FIRST_RULE": LOREKEEPER_FIRST_RULE,
        "BLAST_RADIUS_RULE": BLAST_RADIUS_RULE,
        "ARM_A_SYSTEM_PROMPT": ARM_A_SYSTEM_PROMPT,
        "contained_preamble": contained_preamble(
            "alpha-service", services, estate="/home/agent/estate", scratch="/workspace/scratch"
        ),
        "environment_preamble": environment_preamble(
            "alpha-service", cast(RepoDaemon, _Daemon()), services, Path("/tmp/x/wt-a-1/scratch")
        ),
    }


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_the_rule_says_floor_pathway_and_absence_proves_nothing() -> None:
    rule = PATHWAY_RULE
    lowered = rule.lower()
    # (a) the graph tools answer who calls what; an empty answer is a lower bound.
    for tool in ("trace_dependencies", "find_call_chain", "space_blast_radius"):
        assert f"`{tool}`" in rule, tool
    for phrase in ("events", "queues", "shared tables", "files", "configuration", "lower bound"):
        assert phrase in lowered, phrase
    # (b) the pathway question, names across the estate, read the candidate's code.
    for phrase in ("out of scope", "reaches it today", "names", "clone", "in scope until"):
        assert phrase in lowered, phrase
    assert "`search_code`" in rule and "`search_spaces`" in rule
    # (c) absence of the feature proves nothing; the pathway decides.
    assert "proves nothing" in lowered and "pathway" in lowered
    # The order of work, numbered, with its name.
    assert "lorekeeper to find, code to understand, lorekeeper to confirm" in lowered
    for step in ("(1)", "(2)", "(3)", "(4)"):
        assert step in rule, step
    assert "both directions" in lowered
    assert "record" in lowered and "exclude" in lowered
    assert 120 <= len(rule.split()) <= 260, len(rule.split())
    # The text names neither a read-only mode nor existing infrastructure.
    assert "read-only" not in lowered and "existing infrastructure" not in lowered


def test_the_rule_orders_no_change() -> None:
    assert NO_IMPERATIVE.search(PATHWAY_RULE) is None, NO_IMPERATIVE.search(PATHWAY_RULE)


def test_no_corpus_noun_is_shipped() -> None:
    texts = {**shipped_texts(), "PATHWAY_RULE": PATHWAY_RULE, "TEST_REPAIR_RULE": TEST_REPAIR_RULE}
    for name, text in texts.items():
        lowered = text.lower()
        hits = [noun for noun in CORPUS_NOUNS if noun.lower() in lowered]
        assert not hits, f"{name} names a corpus noun: {hits}"


def test_the_grounded_arm_prompt_is_the_three_rules_in_order() -> None:
    assert GROUNDED_ARM_SYSTEM_PROMPT.startswith(LOREKEEPER_FIRST_RULE)
    # The search-scope rule rides after the pathway rule, last.
    assert GROUNDED_ARM_SYSTEM_PROMPT.endswith(f"{PATHWAY_RULE}\n\n{SEARCH_SCOPE_RULE}")
    assert (
        GROUNDED_ARM_SYSTEM_PROMPT
        == f"{LOREKEEPER_FIRST_RULE}\n\n{BLAST_RADIUS_RULE}\n\n{PATHWAY_RULE}\n\n{SEARCH_SCOPE_RULE}"
    )
    # Arm B's sent text: the three Lorekeeper rules, then the test-repair rule every arm carries.
    assert ARM_B_SYSTEM_PROMPT == f"{GROUNDED_ARM_SYSTEM_PROMPT}\n\n{TEST_REPAIR_RULE}"


def test_arm_b_receives_it_and_arm_a_none_of_it(tmp_path: Path, monkeypatch: Any) -> None:
    b_argv, a_argv = _argvs_seen(tmp_path, monkeypatch)
    sent = b_argv[b_argv.index("--append-system-prompt") + 1]
    assert PATHWAY_RULE in sent and sent == ARM_B_SYSTEM_PROMPT
    assert a_argv[a_argv.index("--append-system-prompt") + 1] == ARM_A_SYSTEM_PROMPT
    joined_a = " ".join(a_argv)
    for sentence in re.split(r"(?<=[.;])\s+", PATHWAY_RULE):
        if len(sentence) > 40:
            assert sentence not in joined_a, sentence


def test_the_earlier_rules_and_the_shared_preambles_are_byte_identical() -> None:
    for name, text in shipped_texts().items():
        assert _digest(text) == PINNED_DIGESTS[name], f"{name} changed"


def _main_body(module: Any) -> str:
    tree = ast.parse(inspect.getsource(module))
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    return ast.unparse(main)


def _deviations_fn_body() -> str:
    """The benchmark entry point builds its list in `smoke_deviations` (or the function that appends
    `BLAST_RADIUS_DEVIATION`); its source is the record to scan."""
    source = inspect.getsource(abx_benchmark)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and "BLAST_RADIUS_DEVIATION" in ast.unparse(node):
            return ast.unparse(node)
    raise AssertionError("abx_benchmark records BLAST_RADIUS_DEVIATION in no function")


def test_the_deviation_is_dated_and_recorded_by_every_entry_point() -> None:
    assert "06/11/2026" in PATHWAY_DEVIATION
    lowered = PATHWAY_DEVIATION.lower()
    for phrase in ("arm b", "arm a", "pathway", "not comparable", "pathway_rule"):
        assert phrase in lowered, phrase
    assert PATHWAY_DEVIATION != BLAST_RADIUS_DEVIATION
    harness = _main_body(abx_harness)
    assert "PATHWAY_DEVIATION" in harness
    assert harness.index("BLAST_RADIUS_DEVIATION") < harness.index("PATHWAY_DEVIATION")
    assert harness.index("PATHWAY_DEVIATION") < harness.index("write_run_meta(")
    benchmark = _deviations_fn_body()
    assert "PATHWAY_DEVIATION" in benchmark
    assert benchmark.index("BLAST_RADIUS_DEVIATION") < benchmark.index("PATHWAY_DEVIATION")
