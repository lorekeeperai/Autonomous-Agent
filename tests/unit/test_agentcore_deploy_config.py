"""The deploy
configuration and the deployment state.

The `[agentcore.deploy]` table of the project configuration is the operator's input to
`python -m extensions.agentcore.deploy`: region, account, an existing VPC and at least two private
subnets, the ECR prefix and image tag, the Lorekeeper store keys, the model ids, an optional KMS
key, tags and the session lifecycle. `DeployConfig.load` reads it strictly from the operator's
`autonomous_agent.toml` over the project file's defaults - every refusal is a `ValueError` naming
the key and the file. `extensions/agentcore/deployment.json` (git-ignored) is the
one state file: `DeploymentState` records every created resource by section and saves atomically.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import tomllib
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.credentials import STORE_KEYS, STORE_LOCAL_KEY
from extensions.agentcore import deploy_config, deploy_state
from extensions.agentcore.constants import IMAGE_NAMES, MAX_LIFETIME_S, RUNTIMES
from extensions.agentcore.deploy_config import DeployConfig, Lifecycle
from extensions.agentcore.deploy_state import SECTIONS, DeploymentState

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "extensions" / "agentcore"
EXAMPLE = ROOT / "autonomous_agent.example.toml"


def _example_document() -> str:
    """The commented `[agentcore.deploy]` section of the example, uncommented: an operator file."""
    lines = EXAMPLE.read_text(encoding="utf-8").splitlines()
    begin = next(
        i for i, line in enumerate(lines) if line.startswith("# --- AgentCore deploy input")
    )
    end = next(i for i in range(begin + 1, len(lines)) if lines[i].startswith("# --- end of"))
    return "\n".join(line.removeprefix("#     ") for line in lines[begin + 1 : end])


def _example_mapping() -> dict[str, Any]:
    table: dict[str, Any] = tomllib.loads(_example_document())["agentcore"]["deploy"]
    return table


def _minimal() -> dict[str, Any]:
    """The smallest mapping `from_mapping` accepts: every required key, no optional one."""
    return {
        "region": "us-east-1",
        "account": "123456789012",
        "vpc_id": "vpc-0123456789abcdef0",
        "subnets": ["subnet-0123456789abcdef0", "subnet-0123456789abcdef1"],
        "ecr_prefix": "aa",
        "image_tag": "2026-10-abc1234",
        "store": {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket", "LOREKEEPER_AWS_REGION": "us-east-1"},
        "model_ids": ["us.anthropic.claude-fable-5-1"],
    }


_TOML_TEMPLATE = """\
[agentcore.deploy]
region = "us-east-1"
account = "123456789012"
vpc_id = "vpc-0123456789abcdef0"
subnets = {subnets}
ecr_prefix = "aa"
image_tag = "2026-10-abc1234"
model_ids = ["us.anthropic.claude-fable-5-1"]

[agentcore.deploy.store]
LOREKEEPER_S3_KB_BUCKET = "kb-bucket"
"""


# ---------------------------------------------------------------------------------------------------
# The committed example
# ---------------------------------------------------------------------------------------------------


def test_example_toml_loads_and_documents_every_key(tmp_path: Path) -> None:
    """The committed example's `[agentcore.deploy]` section, uncommented, parses into a
    `DeployConfig`, and every dataclass field (and every lifecycle field) appears as a key or table
    in it - an operator copying it sees every choice."""
    assert EXAMPLE.is_file(), f"{EXAMPLE} is the committed example and must exist"
    operator_file = tmp_path / "autonomous_agent.toml"
    operator_file.write_text(_example_document(), encoding="utf-8")
    config = DeployConfig.load(operator_file, env={})
    assert isinstance(config, DeployConfig)

    mapping = _example_mapping()
    field_names = {f.name for f in dataclasses.fields(DeployConfig)}
    missing = sorted(field_names - set(mapping))
    assert not missing, f"the example does not document {missing}"
    unknown = sorted(set(mapping) - field_names)
    assert not unknown, f"the example carries keys the config refuses: {unknown}"

    lifecycle_fields = {f.name for f in dataclasses.fields(Lifecycle)}
    assert isinstance(mapping["lifecycle"], dict)
    assert lifecycle_fields <= set(mapping["lifecycle"])

    # The store table documents every store key an in-image Lorekeeper server reads (the local
    # directory as a comment is enough: it rides only when no bucket is named).
    text = EXAMPLE.read_text(encoding="utf-8")
    for key in (*STORE_KEYS, STORE_LOCAL_KEY):
        assert key in text, f"the example does not mention {key}"

    # The operator's choices are spelled out: an existing VPC, private subnets, egress by endpoints
    # or NAT, which `deploy plan` lists but never creates.
    lowered = text.lower()
    for phrase in ("existing", "private", "endpoint", "nat", "plan", "git-ignored"):
        assert phrase in lowered, f"the example does not spell out {phrase!r}"

    # The parsed example is a sane deployment: two subnets, a bucket, a model, the two lifecycle
    # figures within the platform ceiling.
    assert len(config.subnets) >= 2
    assert config.store_buckets
    assert config.model_ids
    assert (
        60 <= config.lifecycle.idle_timeout_s <= config.lifecycle.max_lifetime_s <= MAX_LIFETIME_S
    )


def test_the_state_file_and_the_retired_input_stay_git_ignored() -> None:
    """The state file sits in the package; it and a deploy-only configuration file (which must
    never be committed) are git-ignored. The example is the checkout root's."""
    assert deploy_config.EXAMPLE_NAME == EXAMPLE.name
    assert deploy_state.STATE_PATH == PACKAGE / "deployment.json"
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "extensions/agentcore/agentcore.toml" in ignored
    assert "extensions/agentcore/deployment.json" in ignored


# ---------------------------------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------------------------------


_ABSENT = object()


def _mutate(**changes: Any) -> dict[str, Any]:
    mapping = _minimal()
    for key, value in changes.items():
        if value is _ABSENT:
            mapping.pop(key, None)
        else:
            mapping[key] = value
    return mapping


REFUSALS: list[tuple[str, dict[str, Any], tuple[str, ...]]] = [
    ("one subnet", _mutate(subnets=["subnet-0123456789abcdef0"]), ("subnets", "2")),
    ("duplicate subnets", _mutate(subnets=["subnet-0123456789abcdef0"] * 2), ("subnets",)),
    ("subnet shape", _mutate(subnets=["subnet-0123456789abcdef0", "sn-1"]), ("subnets", "sn-1")),
    ("account digits", _mutate(account="12345"), ("account", "12 digits")),
    ("account unquoted", _mutate(account=123456789012), ("account", "quote")),
    ("vpc shape", _mutate(vpc_id="vpc_0123"), ("vpc_id", "vpc-")),
    ("non-store key", _mutate(store={"LOREKEEPER_PYTHON": "/x"}), ("store", "LOREKEEPER_PYTHON")),
    ("store without a bucket", _mutate(store={"LOREKEEPER_AWS_REGION": "us-east-1"}), ("store",)),
    ("store value type", _mutate(store={"LOREKEEPER_S3_KB_BUCKET": 1}), ("store", "KB_BUCKET")),
    (
        "max lifetime above the ceiling",
        _mutate(lifecycle={"max_lifetime_s": 30_000}),
        ("max_lifetime_s", str(MAX_LIFETIME_S)),
    ),
    (
        "idle above max",
        _mutate(lifecycle={"idle_timeout_s": 7_200, "max_lifetime_s": 3_600}),
        ("idle_timeout_s", "3600"),
    ),
    ("idle below 60", _mutate(lifecycle={"idle_timeout_s": 30}), ("idle_timeout_s", "60")),
    ("idle is a bool", _mutate(lifecycle={"idle_timeout_s": True}), ("idle_timeout_s",)),
    (
        "lifecycle unknown key",
        _mutate(lifecycle={"idle_timeout": 900}),
        ("lifecycle", "idle_timeout"),
    ),
    ("lifecycle not a table", _mutate(lifecycle=900), ("lifecycle", "table")),
    ("unknown top-level key", _mutate(vpc="vpc-0123456789abcdef0"), ("vpc", "unknown")),
    ("missing region", _mutate(region=_ABSENT), ("region", "missing")),
    ("region shape", _mutate(region="nowhere"), ("region",)),
    ("no model ids", _mutate(model_ids=[]), ("model_ids", "1")),
    ("model id blank", _mutate(model_ids=[" "]), ("model_ids",)),
    ("model ids not a list", _mutate(model_ids="us.anthropic.claude-fable-5-1"), ("model_ids",)),
    ("ecr prefix case", _mutate(ecr_prefix="Upper"), ("ecr_prefix",)),
    ("ecr prefix trailing slash", _mutate(ecr_prefix="aa/"), ("ecr_prefix",)),
    ("image tag empty", _mutate(image_tag=""), ("image_tag",)),
    ("kms not a key arn", _mutate(kms_key_arn="alias/aa"), ("kms_key_arn", "arn:aws")),
    ("tags value type", _mutate(tags={"team": 1}), ("tags", "team")),
    ("tags not a table", _mutate(tags=["team"]), ("tags", "table")),
    ("memory expiry zero", _mutate(memory_expiry_days=0), ("memory_expiry_days", "3")),
    ("memory expiry over a year", _mutate(memory_expiry_days=400), ("memory_expiry_days", "365")),
    ("name prefix shape", _mutate(name_prefix="AA-"), ("name_prefix",)),
]


@pytest.mark.parametrize(("label", "mapping", "fragments"), REFUSALS, ids=[r[0] for r in REFUSALS])
def test_refusals_name_the_key(
    label: str, mapping: dict[str, Any], fragments: tuple[str, ...]
) -> None:
    """One subnet, a bad account, a non-store key under `[store]`, `max_lifetime_s` 30,000, an unknown
    top-level key (and the rest of the shape rules) are `ValueError`s whose message carries the key and
    the file the mapping came from."""
    source = Path("/deploy/agentcore.toml")
    with pytest.raises(ValueError) as excinfo:
        DeployConfig.from_mapping(mapping, source=source)
    message = str(excinfo.value)
    assert str(source) in message, f"{label}: the file is not named: {message}"
    for fragment in fragments:
        assert fragment in message, f"{label}: {fragment!r} not in {message!r}"


def test_load_refusals_name_the_file(tmp_path: Path) -> None:
    """Through the file: an absent file, invalid TOML and a shape refusal all name the path."""
    absent = tmp_path / "autonomous_agent.toml"
    with pytest.raises(ValueError, match=r"autonomous_agent\.toml") as excinfo:
        DeployConfig.load(absent, env={})
    assert "autonomous_agent.example.toml" in str(excinfo.value)

    broken = tmp_path / "broken.toml"
    broken.write_text("[agentcore.deploy]\nregion = \n", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.toml"):
        DeployConfig.load(broken, env={})

    one_subnet = tmp_path / "one.toml"
    one_subnet.write_text(
        _TOML_TEMPLATE.format(subnets='["subnet-0123456789abcdef0"]'), encoding="utf-8"
    )
    with pytest.raises(ValueError) as excinfo:
        DeployConfig.load(one_subnet, env={})
    assert "subnets" in str(excinfo.value)
    assert str(one_subnet) in str(excinfo.value)

    not_a_table = tmp_path / "list.toml"
    not_a_table.write_text("[agentcore]\ndeploy = 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"agentcore\.deploy"):
        DeployConfig.load(not_a_table, env={})


def test_from_mapping_refuses_a_non_mapping() -> None:
    with pytest.raises(ValueError, match="table"):
        DeployConfig.from_mapping(["region"], source="x.toml")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------------
# Defaults and derived values
# ---------------------------------------------------------------------------------------------------


def test_defaults() -> None:
    """Idle 900 s, max lifetime 28,800 s (the platform ceiling), memory expiry 30 days, prefix `aa`,
    no KMS key, no tags; an empty `kms_key_arn` is the same as an absent one."""
    config = DeployConfig.from_mapping(_minimal(), source="agentcore.toml")
    assert config.lifecycle == Lifecycle(idle_timeout_s=900, max_lifetime_s=28_800)
    assert config.lifecycle.max_lifetime_s == MAX_LIFETIME_S
    assert config.memory_expiry_days == 30
    assert config.name_prefix == "aa"
    assert config.kms_key_arn is None
    assert dict(config.tags) == {}
    assert deploy_config.DEFAULT_IDLE_TIMEOUT_S == 900
    assert deploy_config.DEFAULT_MEMORY_EXPIRY_DAYS == 30
    assert deploy_config.DEFAULT_NAME_PREFIX == "aa"

    blank_kms = DeployConfig.from_mapping(_mutate(kms_key_arn=""), source="agentcore.toml")
    assert blank_kms.kms_key_arn is None

    explicit = DeployConfig.from_mapping(
        _mutate(
            lifecycle={"idle_timeout_s": 600, "max_lifetime_s": 7_200},
            memory_expiry_days=7,
            name_prefix="aa2",
            kms_key_arn="arn:aws:kms:us-east-1:123456789012:key/0123abcd-0123-4567-89ab-0123456789ab",
            tags={"team": "aa", "env": "smoke"},
        ),
        source="agentcore.toml",
    )
    assert explicit.lifecycle == Lifecycle(idle_timeout_s=600, max_lifetime_s=7_200)
    assert explicit.memory_expiry_days == 7
    assert explicit.name_prefix == "aa2"
    assert explicit.kms_key_arn is not None and explicit.kms_key_arn.startswith("arn:aws:kms:")
    assert dict(explicit.tags) == {"env": "smoke", "team": "aa"}


def test_config_is_frozen_and_derives_names() -> None:
    """The dataclass is frozen (its mappings read-only), and the names the builders need are derived
    here once: the ECR repository per runtime, the image URI, the store buckets the roles read."""
    config = DeployConfig.from_mapping(
        _mutate(
            store={
                "LOREKEEPER_S3_KB_BUCKET": "kb-bucket",
                "LOREKEEPER_S3_VECTOR_BUCKET": "vec-bucket",
                "LOREKEEPER_AWS_REGION": "us-east-1",
            }
        ),
        source="agentcore.toml",
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.region = "eu-west-1"  # type: ignore[misc]
    with pytest.raises(TypeError):
        config.store["LOREKEEPER_PYTHON"] = "/x"  # type: ignore[index]
    with pytest.raises(TypeError):
        config.tags["x"] = "y"  # type: ignore[index]
    assert isinstance(config.subnets, tuple)
    assert isinstance(config.model_ids, tuple)

    assert config.store_buckets == ("kb-bucket", "vec-bucket")
    for runtime in RUNTIMES:
        assert config.repository_name(runtime) == f"aa/{IMAGE_NAMES[runtime]}"
        assert config.image_uri(runtime) == (
            f"123456789012.dkr.ecr.us-east-1.amazonaws.com/aa/{IMAGE_NAMES[runtime]}:2026-10-abc1234"
        )
    with pytest.raises(ValueError, match="unknown runtime"):
        config.repository_name("gateway")
    assert dict(config.store) == {
        "LOREKEEPER_AWS_REGION": "us-east-1",
        "LOREKEEPER_S3_KB_BUCKET": "kb-bucket",
        "LOREKEEPER_S3_VECTOR_BUCKET": "vec-bucket",
    }


def test_local_store_without_a_bucket_is_accepted() -> None:
    """`LOREKEEPER_LOCAL_KB_DIR` alone is a store (the local-directory shape `credentials.store_environment`
    admits when no bucket is named): accepted, and then there is no bucket to grant."""
    config = DeployConfig.from_mapping(
        _mutate(store={STORE_LOCAL_KEY: "/mnt/aa/corpora/kb"}), source="agentcore.toml"
    )
    assert config.store_buckets == ()
    assert config.store[STORE_LOCAL_KEY] == "/mnt/aa/corpora/kb"


# ---------------------------------------------------------------------------------------------------
# Deployment state
# ---------------------------------------------------------------------------------------------------


def test_state_round_trip_and_atomic_save(tmp_path: Path) -> None:
    """`record`/`get`, `save`/`load` round-trip, sorted keys on disk, no `.tmp` left behind, an absent
    file is the empty state, an unknown section is refused by name."""
    path = tmp_path / "deploy" / "deployment.json"
    state = DeploymentState.load(path)
    assert state.is_empty
    assert set(state.as_dict()) == set(SECTIONS)
    assert SECTIONS == (
        "ecr",
        "efs",
        "access_points",
        "roles",
        "memory",
        "transaction_search",
        "runtimes",
        "images",
        "config_digests",
    )

    assert state.get("efs", "file_system_id") is None
    assert state.get("efs", "file_system_id", "fs-none") == "fs-none"
    state.record("efs", "file_system_id", "fs-0123456789abcdef0")
    state.record("efs", "mount_targets", {"subnet-a": "fsmt-1", "subnet-b": "fsmt-2"})
    state.record("efs", "security_groups", {"runtime": "sg-1", "mount_target": "sg-2"})
    state.record(
        "access_points", "aa-shared", {"arn": "arn:aws:efs:...:access-point/fsap-1", "id": "fsap-1"}
    )
    state.record("roles", "business", "arn:aws:iam::123456789012:role/aa-business")
    state.record("memory", "id", "aa_memory-abc")
    state.record(
        "memory", "arn", "arn:aws:bedrock-agentcore:us-east-1:123456789012:memory/aa_memory-abc"
    )
    state.record("transaction_search", "enabled", True)
    state.record(
        "runtimes",
        "orchestrator",
        {
            "arn": "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/aa_orchestrator-xyz",
            "id": "aa_orchestrator-xyz",
            "version": "2",
            "previous_version": "1",
            "digest": "sha256:" + "0" * 64,
            "endpoint_arn": "arn:...:runtime-endpoint/live",
            "endpoint_version": "2",
        },
    )
    state.record(
        "images",
        "orchestrator",
        {"uri": "x.dkr.ecr/aa/aa-agentcore-orchestrator:t", "digest": "sha256:1"},
    )
    state.record("config_digests", "developer", "sha256:" + "f" * 64)
    assert not state.is_empty
    assert state.get("efs", "file_system_id") == "fs-0123456789abcdef0"
    assert state.get("runtimes", "orchestrator")["version"] == "2"
    assert dict(state.section("roles")) == {
        "business": "arn:aws:iam::123456789012:role/aa-business"
    }

    written = state.save(path)
    assert written == path and path.is_file()
    leftovers = [p for p in path.parent.iterdir() if p != path]
    assert leftovers == [], f"the atomic save left {leftovers}"
    raw = path.read_text(encoding="utf-8")
    assert raw == json.dumps(json.loads(raw), indent=2, sort_keys=True) + "\n"
    assert json.loads(raw)["efs"]["file_system_id"] == "fs-0123456789abcdef0"

    loaded = DeploymentState.load(path)
    assert loaded == state
    assert loaded.as_dict() == state.as_dict()
    before = copy.deepcopy(loaded.as_dict())
    loaded.record(
        "ecr", "business", "arn:aws:ecr:us-east-1:123456789012:repository/aa/aa-agentcore-business"
    )
    assert loaded != state and before != loaded.as_dict()

    # `forget` drops a key (what `destroy` does after deleting a resource); unknown keys are no-ops.
    assert loaded.forget("ecr", "business") is True
    assert loaded.forget("ecr", "business") is False
    assert loaded == state

    for bad in ("vpc", "", "RUNTIMES"):
        with pytest.raises(ValueError, match="section") as excinfo:
            state.record(bad, "k", "v")
        assert repr(bad) in str(excinfo.value)
        with pytest.raises(ValueError, match="section"):
            state.get(bad, "k")
        with pytest.raises(ValueError, match="section"):
            state.section(bad)
    with pytest.raises(ValueError, match="key"):
        state.record("efs", "", "v")
    with pytest.raises(ValueError, match="JSON"):
        state.record("efs", "bad", object())
    # A refused record changes nothing.
    assert state.get("efs", "bad") is None


def test_state_load_refuses_a_malformed_file(tmp_path: Path) -> None:
    """A hand-edited state with an unknown section, a non-object section or a non-object top level is
    refused by name - a typo must not be read as "nothing deployed yet"."""
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps({"efs": {}, "vpc": {"id": "vpc-1"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="vpc") as excinfo:
        DeploymentState.load(path)
    assert str(path) in str(excinfo.value)

    path.write_text(json.dumps({"efs": ["fs-1"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="efs"):
        DeploymentState.load(path)

    path.write_text(json.dumps(["efs"]), encoding="utf-8")
    with pytest.raises(ValueError, match="object"):
        DeploymentState.load(path)

    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON"):
        DeploymentState.load(path)

    # A partial file (sections missing) loads with the missing sections empty.
    path.write_text(json.dumps({"efs": {"file_system_id": "fs-1"}}), encoding="utf-8")
    partial = DeploymentState.load(path)
    assert partial.get("efs", "file_system_id") == "fs-1"
    assert dict(partial.section("runtimes")) == {}


def test_state_save_creates_parents_and_replaces_whole(tmp_path: Path) -> None:
    """`save` creates the parent directory and replaces the file whole: a reader sees the old document
    or the new one, never a torn one, and a second save leaves exactly one file."""
    path = tmp_path / "a" / "b" / "deployment.json"
    state = DeploymentState.empty()
    state.record("memory", "id", "m-1")
    state.save(path)
    state.record("memory", "id", "m-2")
    state.save(path)
    assert sorted(p.name for p in path.parent.iterdir()) == ["deployment.json"]
    assert DeploymentState.load(path).get("memory", "id") == "m-2"
