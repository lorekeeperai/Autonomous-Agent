"""`deploy plan` reports a missing Interface endpoint only when a configured
subnet has no `0.0.0.0/0` route to a NAT gateway.

The warning names NAT as the alternative, so the plan reads the route tables: a subnet whose
route table sends its default route to a NAT gateway needs no Interface endpoint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from extensions.agentcore.builders_storage import REQUIRED_ENDPOINT_SERVICES, nat_egress
from extensions.agentcore.deploy_state import DeploymentState
from tests.unit.test_agentcore_deploy_commands import REGION, FakeAccount, Harness

VPC = "vpc-0123456789abcdef0"
SUBNET_A, SUBNET_B = "subnet-0123456789abcdef0", "subnet-0123456789abcdef1"
NAT = "nat-11fa93316100441fa"
ALL_BUT_S3 = [s for s in REQUIRED_ENDPOINT_SERVICES(REGION) if not s.endswith(".s3")]


def _table(
    table_id: str,
    subnets: list[str],
    *,
    nat: str | None = None,
    igw: str | None = None,
    main: bool = False,
) -> dict[str, Any]:
    routes: list[dict[str, Any]] = [{"DestinationCidrBlock": "172.31.0.0/16", "GatewayId": "local"}]
    if nat:
        routes.append({"DestinationCidrBlock": "0.0.0.0/0", "NatGatewayId": nat})
    if igw:
        routes.append({"DestinationCidrBlock": "0.0.0.0/0", "GatewayId": igw})
    associations: list[dict[str, Any]] = [
        {"RouteTableId": table_id, "SubnetId": s, "Main": False} for s in subnets
    ]
    if main:
        associations.append({"RouteTableId": table_id, "Main": True})
    return {"RouteTableId": table_id, "VpcId": VPC, "Routes": routes, "Associations": associations}


def _plan(tmp_path: Path, **account: Any) -> tuple[Any, Harness]:
    harness = Harness(FakeAccount(vpc_endpoints=[], **account), tmp_path)
    return harness.deployer(DeploymentState.empty()).plan(), harness


def test_nat_on_every_subnet_reports_no_missing_endpoint(tmp_path: Path) -> None:
    tables = [_table("rtb-private", [SUBNET_A, SUBNET_B], nat=NAT)]

    plan, harness = _plan(tmp_path, route_tables=tables)

    assert plan.missing_endpoints == ()
    assert plan.egress_nat == (NAT,)
    text = harness.text()
    assert "missing VPC endpoint" not in text
    assert f"plan: egress via NAT ({NAT}) for every subnet in {VPC}" in text
    calls = harness.account.calls("ec2", "describe_route_tables")
    assert [c.kwargs for c in calls] == [{"Filters": [{"Name": "vpc-id", "Values": [VPC]}]}]


def test_one_subnet_without_nat_keeps_the_missing_endpoints(tmp_path: Path) -> None:
    tables = [
        _table("rtb-private", [SUBNET_A], nat=NAT),
        _table("rtb-public", [SUBNET_B], igw="igw-0000f6630ef772ca4"),
    ]

    plan, harness = _plan(tmp_path, route_tables=tables)

    assert {name for name, _ in plan.missing_endpoints} >= set(ALL_BUT_S3)
    assert plan.egress_nat == ()
    text = harness.text()
    assert "egress via NAT" not in text
    assert f"plan: missing VPC endpoint com.amazonaws.{REGION}.sts (Interface)" in text


def test_unassociated_subnet_uses_the_main_route_table(tmp_path: Path) -> None:
    # SUBNET_B has no explicit association: the VPC's main table (NAT) decides for it.
    with_main_nat = [
        _table("rtb-a", [SUBNET_A], nat=NAT),
        _table("rtb-main", [], nat="nat-0000000000000000b", main=True),
    ]
    assert nat_egress(with_main_nat, [SUBNET_A, SUBNET_B]) == {
        SUBNET_A: NAT,
        SUBNET_B: "nat-0000000000000000b",
    }
    plan, _ = _plan(tmp_path / "nat", route_tables=with_main_nat)
    assert plan.missing_endpoints == ()
    assert plan.egress_nat == (NAT, "nat-0000000000000000b")

    # The main table routes to an internet gateway: SUBNET_B has no NAT, the warnings stay.
    with_main_igw = [
        _table("rtb-a", [SUBNET_A], nat=NAT),
        _table("rtb-main", [], igw="igw-0000f6630ef772ca4", main=True),
    ]
    assert nat_egress(with_main_igw, [SUBNET_A, SUBNET_B]) == {SUBNET_A: NAT, SUBNET_B: None}
    plan, _ = _plan(tmp_path / "igw", route_tables=with_main_igw)
    assert plan.missing_endpoints and plan.egress_nat == ()


def test_route_tables_unauthorized_keeps_the_warnings(tmp_path: Path) -> None:
    plan, harness = _plan(tmp_path, route_tables_error="UnauthorizedOperation")

    assert {name for name, _ in plan.missing_endpoints} >= set(ALL_BUT_S3)
    assert plan.egress_nat == ()
    assert "describe_route_tables refused (UnauthorizedOperation)" in harness.text()


def test_exit_criteria_plan_nat_aware_endpoints(tmp_path: Path) -> None:
    """Two private subnets on one NAT table, two public tables
    unassociated beside it, only the S3 gateway endpoint present -> no missing endpoint line."""
    tables = [
        _table("rtb-0256276528cf2762c", [SUBNET_A, SUBNET_B], nat=NAT),
        _table("rtb-0d6c5f464f72a4c93", [], igw="igw-0000f6630ef772ca4", main=True),
        _table("rtb-0c40a846aee28b76a", [], igw="igw-0000f6630ef772ca4"),
    ]
    harness = Harness(
        FakeAccount(vpc_endpoints=[f"com.amazonaws.{REGION}.s3"], route_tables=tables), tmp_path
    )

    plan = harness.deployer(DeploymentState.empty()).plan()

    assert plan.missing_endpoints == ()
    assert plan.egress_nat == (NAT,)
    assert harness.text().count("missing VPC endpoint") == 0
