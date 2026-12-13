"""Exit-criteria test for the Run report and halt documents feature.

Asserts the vocabulary the feature is grounded in:
- halt reasons: exactly ten, split six routed (KEPT_THROUGH_COMPLETION) / four run-level
  (SUPERSEDED_BY_COMPLETION)
- build states: exactly eight BUILD_* string constants in nodes.terminal
- terminal artifact names: status.md and HALT.md
"""

import autonomous_agent.nodes.terminal as _term


def test_exit_criteria_run_report_vocabularies() -> None:
    """10 = 6 + 4 halt reasons, 8 build states, artifact names status.md and HALT.md."""

    # --- halt vocabulary ---
    routed = set(_term.KEPT_THROUGH_COMPLETION)
    run_level = set(_term.SUPERSEDED_BY_COMPLETION)

    # The union is all ten; the two sets are disjoint
    every_reason = routed | run_level
    assert (
        len(every_reason) == 10
    ), f"expected 10 halt reasons, got {len(every_reason)}: {sorted(every_reason)}"
    assert (
        len(routed) == 6
    ), f"expected 6 routed (kept) reasons, got {len(routed)}: {sorted(routed)}"
    assert (
        len(run_level) == 4
    ), f"expected 4 run-level (superseded) reasons, got {len(run_level)}: {sorted(run_level)}"
    assert not (
        routed & run_level
    ), f"routed and run-level sets must be disjoint, overlap: {routed & run_level}"

    # --- build states: derive from the module namespace, same approach as the reason derivation ---
    build_states = {
        name: value
        for name, value in vars(_term).items()
        if name.startswith("BUILD_") and isinstance(value, str)
    }
    assert len(build_states) == 8, (
        f"expected exactly 8 BUILD_* string constants in nodes.terminal, got {len(build_states)}: "
        f"{sorted(build_states)}"
    )

    # --- artifact names ---
    assert (
        _term.STATUS_DOCUMENT == "status.md"
    ), f"STATUS_DOCUMENT should be 'status.md', got {_term.STATUS_DOCUMENT!r}"
    assert (
        _term.HALT_DOCUMENT == "HALT.md"
    ), f"HALT_DOCUMENT should be 'HALT.md', got {_term.HALT_DOCUMENT!r}"
