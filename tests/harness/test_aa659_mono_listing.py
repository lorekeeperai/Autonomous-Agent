"""The mono layout's working environment lists its repositories by name.

Every arm of a mono trial reads the same names-only listing the multi-repository preambles end
with, and the search-scope rule keys on the listing alone.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import subprocess
from pathlib import Path

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import multirepo as multirepo_mod


def test_the_mono_preamble_lists_the_names_and_nothing_else() -> None:
    text = multirepo_mod.mono_preamble(["svc-alpha", "svc-beta", "svc-gamma"])
    assert text.startswith("\n\n---\nWorking environment. ")
    # The listing is the multi-repository preambles' own: one heading, one name per line.
    assert text.endswith(
        "The organisation's repositories are:\n- svc-alpha\n- svc-beta\n- svc-gamma\n"
    )
    assert "3 " in text
    # Names only: no path, no clone instruction, no tool and no store is named.
    lowered = text.lower()
    for word in ("clone", "git", "lorekeeper", "space", "search_code", "/"):
        assert word not in lowered.replace("\n\n---\n", ""), word
    # Nothing to list is no block.
    assert multirepo_mod.mono_preamble([]) == ""


def test_the_multirepo_preambles_end_with_the_same_listing() -> None:
    listing = "The organisation's repositories are:\n- svc-alpha\n- svc-beta\n"
    contained = multirepo_mod.contained_preamble(
        "svc-alpha", ["svc-alpha", "svc-beta"], estate="/e", scratch="/s"
    )
    assert contained.endswith(listing)
    assert multirepo_mod.mono_preamble(["svc-alpha", "svc-beta"]).endswith(listing)
    # The contained preamble's own text is pinned by its digest.
    digest = hashlib.sha256(
        inspect.getsource(multirepo_mod.contained_preamble).encode()
    ).hexdigest()
    digest_env = hashlib.sha256(
        inspect.getsource(multirepo_mod.environment_preamble).encode()
    ).hexdigest()
    assert digest == "0f81e7c5b1b21ef115c14fa6d7973232ed7e22b1bf16ef1a4009b3054cf9f275"
    assert digest_env == "c1524e792dc016ad1252549acd54cc3ed4b6fb2eaba879c7e67e0eefb5fdf9fb"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def test_the_services_are_the_pins_top_level_directories_matching_the_glob(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    for name in ("svc-beta", "svc-alpha", "docs"):
        (root / name).mkdir(parents=True)
        (root / name / "f.txt").write_text("x", encoding="utf-8")
    (root / "svc-notes.txt").write_text("a file, not a directory", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "pin")
    pin = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    # A directory added after the pin is not part of the trial's tree.
    (root / "svc-later").mkdir()
    assert abx_harness.mono_services(root, pin, "svc-*") == ["svc-alpha", "svc-beta"]
    # An unreadable pin falls back to the checkout's directories; no root is no names.
    assert abx_harness.mono_services(root, "0" * 40, "svc-*") == [
        "svc-alpha",
        "svc-beta",
        "svc-later",
    ]
    assert abx_harness.mono_services(tmp_path / "absent", pin, "svc-*") == []


def test_every_arm_of_a_mono_trial_is_sent_the_block() -> None:
    # The mono trial body (`run_trial` drives it).
    tree = ast.parse(inspect.getsource(abx_harness._mono_trial_phases))
    sent = {
        getattr(call.func, "id", ""): ast.unparse(keyword.value)
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and getattr(call.func, "id", "") in ("run_agent_arm", "run_arm_x")
        for keyword in call.keywords
        if keyword.arg == "prompt_suffix"
    }
    # Both branches carry the block. The agent arms' value is the block plus their cost brief
    # (`multirepo.arms_text(preamble)`); the pipeline's is the block alone.
    assert sent == {"run_agent_arm": "arms_preamble", "run_arm_x": "preamble"}
    assert "arms_preamble = multirepo_mod.arms_text(preamble)" in ast.unparse(tree)
    body = ast.unparse(tree)
    assert "mono_preamble(" in body and "environment-preamble.txt" in body


def test_the_scope_rule_keys_on_the_listing_only() -> None:
    rule = abx_harness.SEARCH_SCOPE_RULE
    assert "the repositories your working environment lists" in rule
    for clause in ("where it lists none", "top-level directories", "the repository you are in"):
        assert clause not in rule, clause
    assert "(" not in rule and ")" not in rule
    assert abx_harness.GROUNDED_ARM_SYSTEM_PROMPT.endswith(rule)


def test_the_deviation_is_dated_and_recorded_by_every_entry_point() -> None:
    deviation = abx_harness.MONO_LISTING_DEVIATION
    lowered = deviation.lower()
    for phrase in ("10/11/2026", "mono", "every arm", "names", "not comparable"):
        assert phrase in lowered, phrase
    tree = ast.parse(inspect.getsource(abx_harness))
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    harness = ast.unparse(main)
    assert harness.index("SEARCH_SCOPE_DEVIATION") < harness.index("MONO_LISTING_DEVIATION")
    assert harness.index("MONO_LISTING_DEVIATION") < harness.index("write_run_meta(")
    functions = [
        ast.unparse(n)
        for n in ast.walk(ast.parse(inspect.getsource(abx_benchmark)))
        if isinstance(n, ast.FunctionDef) and "BLAST_RADIUS_DEVIATION" in ast.unparse(n)
    ]
    assert functions
    assert functions[0].index("SEARCH_SCOPE_DEVIATION") < functions[0].index(
        "MONO_LISTING_DEVIATION"
    )
