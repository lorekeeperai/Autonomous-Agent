"""A name that joins two surfaces is read as both.

`surface_of("a-service / b-service")` is the string as written. The readers split such a name on
` / ` and `,` - only when every part is a surface named on its own elsewhere (by a term, an
integration point or a write path); anything else stays one string.
"""

from __future__ import annotations

from autonomous_agent.nodes.scope import (
    design_scope_findings,
    design_surfaces,
    in_scope_surfaces,
    joined_surfaces,
    term_surfaces,
    unwritten_event,
)
from tests.unit.test_scope_reads_writes import LEDGER, SLOT, _point, _story, _term, design, stash

KNOWN = {"ledger-service", "slot-service"}


def test_a_joined_name_is_both_surfaces_when_both_are_known() -> None:
    assert joined_surfaces("ledger-service / slot-service", KNOWN) == [
        "ledger-service",
        "slot-service",
    ]
    assert joined_surfaces("ledger-service, slot-service", KNOWN) == [
        "ledger-service",
        "slot-service",
    ]
    assert joined_surfaces("ledger-service / ledger-service", KNOWN) == ["ledger-service"]
    assert joined_surfaces("ledger-service", KNOWN) == ["ledger-service"]
    assert joined_surfaces("  ", KNOWN) == []


def test_a_name_with_a_slash_that_is_not_two_surfaces_stays_one() -> None:
    # One half is not a surface anything names.
    assert joined_surfaces("ledger-service / the nightly job", KNOWN) == [
        "ledger-service / the nightly job"
    ]
    assert joined_surfaces("ledger-service / slot-service", {"ledger-service"}) == [
        "ledger-service / slot-service"
    ]
    # A path, a component id and a signature's argument list are not split.
    assert joined_surfaces("ledger-service/src/main/java/", KNOWN) == ["ledger-service"]
    assert joined_surfaces(LEDGER, KNOWN) == ["ledger-service"]
    assert joined_surfaces("slot-service@main::Slots.reserve(int a, int b)", KNOWN) == [
        "slot-service"
    ]


def test_a_term_citing_two_services_counts_two_surfaces() -> None:
    record = stash(
        _term("account", "in_scope", LEDGER),
        _term("seat", "excluded", SLOT),
        _term("booking", "in_scope", "ledger-service / slot-service"),
    )
    assert in_scope_surfaces(record) == ["ledger-service", "slot-service"]
    assert sorted(term_surfaces(record)) == ["ledger-service", "slot-service"]
    # Both halves are written, so nothing is unwritten and no finding names the joined string.
    d = design(_story("S1", writes=["ledger-service/src/", "slot-service/src/"]))
    assert unwritten_event(record, d) is None
    assert design_scope_findings(record, d) == []


def test_a_term_whose_other_half_nothing_names_stays_one_surface() -> None:
    record = stash(
        _term("account", "in_scope", LEDGER),
        _term("booking", "in_scope", "ledger-service / the nightly job"),
    )
    assert in_scope_surfaces(record) == ["ledger-service", "ledger-service / the nightly job"]


def test_an_integration_point_naming_two_services_is_both() -> None:
    d = design(
        _story("S1", writes=["ledger-service/src/"]),
        _story("S2", writes=["slot-service/src/"]),
        _story(
            "S3",
            writes=["gateway-service/src/"],
            calls=[_point("ledger-service / slot-service", "")],
        ),
    )
    surfaces = design_surfaces(d)
    assert sorted(surfaces) == ["gateway-service", "ledger-service", "slot-service"]
    assert surfaces["ledger-service"] == {"S1", "S3"} and surfaces["slot-service"] == {"S2", "S3"}
    # The terms' surfaces as the known names (the design gate's own call) read the same.
    assert sorted(design_surfaces(d, None, {"ledger-service"})) == sorted(surfaces)
    lone = design(_story("S3", writes=["gateway-service/src/"], calls=[_point("alpha / beta", "")]))
    assert sorted(design_surfaces(lone)) == ["alpha / beta", "gateway-service"]
