"""The operator's deploy configuration: the `[agentcore.deploy]` table of the project's one
configuration, read strictly into a frozen `DeployConfig`.

**One operator file.** The table is
read from the merged document: the project file's defaults (`autonomous_agent/defaults.toml`
`[agentcore.deploy]` - region, ECR prefix, name prefix, memory expiry, KMS key, the default model,
the lifecycle) under the operator's git-ignored `autonomous_agent.toml` (`AA_CONFIG`, else the working
directory), which must name what has no sensible default: `account`, `vpc_id`, `subnets`,
`image_tag` and a store bucket or directory. A separate deploy-only file (`RETIRED_PATH`) is not
read: one found there is refused before any AWS call
rather than ignored. `autonomous_agent.example.toml` documents every key with the operator's
choices spelled out. The table carries what `python -m extensions.agentcore.deploy`
needs and nothing a session could misuse: the region and account, an **existing** VPC and at least two
private subnets (the egress - endpoints or NAT - is the operator's, `plan` lists what is missing and
`apply` never creates it), the ECR prefix and image tag, the Lorekeeper store keys (restricted to
`credentials.STORE_KEYS` plus the local-directory key; the bucket names are what the roles' S3 read is
granted on), the model ids the roles' Bedrock invoke is granted on, an optional KMS key, tags, the
session lifecycle (`max_lifetime_s` is capped at `constants.MAX_LIFETIME_S`), the memory expiry and a
name prefix. Never a credential: the deploy runs on the operator's session, the runtimes on their roles.

**Every refusal is a `ValueError` naming the key, its table and the file** - the shape `config.load_config_file`
has for the product's own TOML, applied here to every key rather than to the parse alone, because a
deploy that reads a mistyped key as absent would create resources nobody chose. The bounds are the
botocore model's where the platform has one (lifecycle floor 60 s, memory expiry 3-365
days, the KMS key ARN pattern) and stricter where the product is (the 28,800 s lifetime ceiling).
"""

from __future__ import annotations

import dataclasses
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, NoReturn

from autonomous_agent import project_config
from autonomous_agent.credentials import STORE_KEYS, STORE_LOCAL_KEY
from extensions.agentcore.constants import (
    ENVIRONMENT,
    IMAGE_NAMES,
    MAX_LIFETIME_S,
    RUNTIMES,
    tunable,
)

#: The path of a separate deploy-only file, which no layer reads. One found there
#: is refused by `DeployConfig.load` - a deploy that ignored it would run on other values than the
#: operator believes - with the mapping of its keys onto the operator file's table.
RETIRED_PATH = Path(__file__).resolve().with_name("agentcore.toml")
#: The committed example that documents every key of the table, at the checkout root.
EXAMPLE_NAME = "autonomous_agent.example.toml"

#: Defaults. The lifetime default is the ceiling itself: a run is bounded by its declared
#: budget under `LIFETIME_MARGIN_S`, not by a shorter session.
#: The four are aliases
#: of the project file's `[agentcore.deploy]` table (`autonomous_agent/defaults.toml`), which
#: also hosts `region`, `ecr_prefix` and `model_ids` (empty = the default model).
DEFAULT_IDLE_TIMEOUT_S: int = tunable("deploy.lifecycle.idle_timeout_s")
DEFAULT_MAX_LIFETIME_S: int = tunable("deploy.lifecycle.max_lifetime_s")
DEFAULT_MEMORY_EXPIRY_DAYS: int = tunable("deploy.memory_expiry_days")
DEFAULT_NAME_PREFIX: str = tunable("deploy.name_prefix")
#: The model the store server embeds a query with (its semantic search). The
#: default is the store server's own default; every runtime role is granted `bedrock:InvokeModel` on
#: it (`builders_runtime.store_model_arns`) - without the grant the store searches by substring.
DEFAULT_STORE_MODEL_IDS: tuple[str, ...] = tuple(tunable("deploy.store_model_ids"))
#: Where the deploy input lives: `[agentcore.deploy]` of the project file and of the operator's
#: `autonomous_agent.toml`.
OPERATOR_TABLE: tuple[str, str] = ("agentcore", project_config.DEPLOY_TABLE)
TABLE_NAME = ".".join(OPERATOR_TABLE)
#: The keys with no sensible default: empty in the project file, the operator's to write.
REQUIRED_KEYS: tuple[str, ...] = ("region", "account", "vpc_id", "subnets", "image_tag")
#: Platform bounds of the botocore model (`bedrock-agentcore-control`): both
#: lifecycle members are integers of at least 60; `CreateMemory.eventExpiryDuration` is 3-365 days.
LIFECYCLE_FLOOR_S = 60
MEMORY_EXPIRY_MIN_DAYS = 3
MEMORY_EXPIRY_MAX_DAYS = 365

#: What `[store]` may carry: the keys an in-image Lorekeeper server reads (`credentials.STORE_KEYS`)
#: and the local-directory key that rides only when no bucket is named.
STORE_CONFIG_KEYS: tuple[str, ...] = (*STORE_KEYS, STORE_LOCAL_KEY)
#: The store keys whose values are S3 bucket names - the roles' S3 read is granted on exactly these.
STORE_BUCKET_KEYS: tuple[str, ...] = ("LOREKEEPER_S3_KB_BUCKET", "LOREKEEPER_S3_VECTOR_BUCKET")
STORE_REGION_KEY = "LOREKEEPER_AWS_REGION"
STORE_KB_BUCKET_KEY = "LOREKEEPER_S3_KB_BUCKET"

#: The keys the table admits, in the order the example documents them.
TOP_LEVEL_KEYS: tuple[str, ...] = (
    "region",
    "account",
    "vpc_id",
    "subnets",
    "ecr_prefix",
    "image_tag",
    "extra_dists",
    "model_ids",
    "store_model_ids",
    "kms_key_arn",
    "memory_expiry_days",
    "name_prefix",
    "store",
    "tags",
    "lifecycle",
)
LIFECYCLE_KEYS: tuple[str, ...] = ("idle_timeout_s", "max_lifetime_s")

_REGION = re.compile(r"^[a-z]{2}(?:-[a-z]+)+-\d$")
_ACCOUNT = re.compile(r"^\d{12}$")
_VPC_ID = re.compile(r"^vpc-[0-9a-f]{8,17}$")
_SUBNET_ID = re.compile(r"^subnet-[0-9a-f]{8,17}$")
#: An ECR repository namespace: lowercase components joined by `.`, `_` or `-`, levels by `/`, no
#: trailing slash - the full repository name is `<prefix>/<IMAGE_NAMES[runtime]>`.
_ECR_PREFIX = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)*(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)*$")
_ECR_REPOSITORY_MAX = 256
_IMAGE_TAG = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$")
#: The botocore `KmsKeyArn` shape, anchored: a key ARN, not an alias and not a bare key id.
_KMS_KEY_ARN = re.compile(
    r"^arn:aws(?:-cn|-us-gov)?:kms:[a-zA-Z0-9-]*:[0-9]{12}:key/[a-zA-Z0-9-]{36}$"
)
#: Short and lowercase alphanumeric so it fits both name grammars the deploy composes with it
#: (`aa_memory`-style `[a-zA-Z][a-zA-Z0-9_]{0,47}` and `aa-shared`-style dashed names).
_NAME_PREFIX = re.compile(r"^[a-z][a-z0-9]{0,11}$")
_MODEL_ID = re.compile(r"^\S+$")
#: A directory the image script takes: not empty, and no `:`, which separates the entries of the
#: script's environment variable.
_EXTRA_DIST = re.compile(r"^[^:\s][^:]*$")
_BUCKET = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")
_TAG_KEY_MAX = 128
_TAG_VALUE_MAX = 256

_UNSET: Any = object()
_EMPTY: Mapping[str, str] = MappingProxyType({})


@dataclasses.dataclass(frozen=True)
class Lifecycle:
    """The `[lifecycle]` table: what `lifecycleConfiguration` carries on every runtime."""

    idle_timeout_s: int = DEFAULT_IDLE_TIMEOUT_S
    max_lifetime_s: int = DEFAULT_MAX_LIFETIME_S


@dataclasses.dataclass(frozen=True)
class DeployConfig:
    """One parsed `[agentcore.deploy]` table. Frozen; the two mappings are read-only views."""

    region: str
    account: str
    vpc_id: str
    subnets: tuple[str, ...]
    ecr_prefix: str
    image_tag: str
    store: Mapping[str, str]
    model_ids: tuple[str, ...]
    kms_key_arn: str | None = None
    store_model_ids: tuple[str, ...] = DEFAULT_STORE_MODEL_IDS
    tags: Mapping[str, str] = _EMPTY
    lifecycle: Lifecycle = Lifecycle()
    memory_expiry_days: int = DEFAULT_MEMORY_EXPIRY_DAYS
    name_prefix: str = DEFAULT_NAME_PREFIX
    #: Directories, relative to the checkout or absolute, each holding its own `pyproject.toml`,
    #: that a build installs into the orchestrator image.
    extra_dists: tuple[str, ...] = ()

    @classmethod
    def load(
        cls, path: str | Path | None = None, *, env: Mapping[str, str] | None = None
    ) -> DeployConfig:
        """The deploy input: `[agentcore.deploy]` of the merged document - the project file's
        defaults under the operator's file, which is
        `path` when given, else `AA_CONFIG`, else `autonomous_agent.toml` in the working directory.

        An empty value of the project file is "not set", never a value: a required key the operator
        left out is refused naming the key, the table, the operator's file and the example; an
        empty `model_ids` is the default model (`[models] default`, written once). A leftover
        deploy-only file at `RETIRED_PATH` is refused first, before anything is read."""
        if RETIRED_PATH.exists():
            raise ValueError(retired_file_refusal(RETIRED_PATH))
        environ = dict(os.environ if env is None else env)
        if path is not None:
            environ[project_config.CONFIG_PATH_ENV] = str(path)
        operator_file = project_config.operator_path(environ)
        document = project_config.resolve(project_config.merged(environ), ENVIRONMENT)
        table = document.get(project_config.DEPLOY_TABLE, {})
        if not isinstance(table, Mapping):
            raise ValueError(  # noqa: TRY004 - malformed file data, not a bad argument
                f"{operator_file}: [{TABLE_NAME}] must be a table, not {type(table).__name__}"
            )
        data = _set_values(table)
        hint = (
            f"write it under [{TABLE_NAME}] of the operator's file (the [{TABLE_NAME}] section of "
            f"{EXAMPLE_NAME} documents every key; the file is git-ignored, never commit it)"
        )
        for key in REQUIRED_KEYS:
            if key not in data:
                raise ValueError(f"{operator_file}: [{TABLE_NAME}] {key} is missing; {hint}")
        store = data.get("store")
        if isinstance(store, Mapping) and not (
            STORE_KB_BUCKET_KEY in store or STORE_LOCAL_KEY in store
        ):
            raise ValueError(
                f"{operator_file}: [{TABLE_NAME}.store] names neither {STORE_KB_BUCKET_KEY} nor "
                f"{STORE_LOCAL_KEY}; a Lorekeeper server needs a knowledge-base bucket or a local "
                f"store directory - {hint}"
            )
        if "model_ids" not in data:
            data["model_ids"] = [document["models"]["default"]]
        return cls.from_mapping(data, source=operator_file, table=TABLE_NAME)

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, Any], *, source: str | Path = TABLE_NAME, table: str = ""
    ) -> DeployConfig:
        """Validate an already-parsed table; `source` is what every refusal names, and `table` -
        the table's name in that file, when it is read from one - prefixes each key there
        (`[agentcore.deploy] account`, `[agentcore.deploy.store] KEY`)."""
        label = str(source)
        if not isinstance(data, Mapping):
            raise ValueError(  # noqa: TRY004 - malformed file data, not a bad argument (config.resolve_models' rule)
                f"{label}: the document must be a table of keys, not {type(data).__name__}"
            )
        top = _Reader(data, label, table)
        top.refuse_unknown(TOP_LEVEL_KEYS)
        sub = f"{table}." if table else ""

        region = top.string("region", _REGION, "an AWS region such as us-east-1")
        account = top.account("account")
        vpc_id = top.string("vpc_id", _VPC_ID, "an existing VPC id, vpc-<hex>")
        subnets = top.strings("subnets", minimum=2, pattern=_SUBNET_ID, hint="subnet-<hex>")
        ecr_prefix = top.string(
            "ecr_prefix", _ECR_PREFIX, "a lowercase ECR namespace such as aa or team/aa"
        )
        image_tag = top.string("image_tag", _IMAGE_TAG, "an image tag such as 2026-10-abc1234")
        model_ids = top.strings(
            "model_ids", minimum=1, pattern=_MODEL_ID, hint="a Bedrock model id"
        )
        extra_dists = (
            top.strings(
                "extra_dists",
                minimum=0,
                pattern=_EXTRA_DIST,
                hint="a directory of the checkout holding a pyproject.toml",
            )
            if "extra_dists" in data
            else ()
        )
        # Absent = the project file's default; an explicit empty list grants none.
        store_model_ids = (
            top.strings(
                "store_model_ids",
                minimum=0,
                pattern=_MODEL_ID,
                hint="a Bedrock embedding model id",
            )
            if "store_model_ids" in data
            else DEFAULT_STORE_MODEL_IDS
        )
        kms_key_arn = top.optional_string(
            "kms_key_arn", _KMS_KEY_ARN, "a KMS key ARN, arn:aws:kms:<region>:<account>:key/<id>"
        )
        memory_expiry_days = top.integer(
            "memory_expiry_days",
            default=DEFAULT_MEMORY_EXPIRY_DAYS,
            floor=MEMORY_EXPIRY_MIN_DAYS,
            ceiling=MEMORY_EXPIRY_MAX_DAYS,
        )
        name_prefix = top.string(
            "name_prefix",
            _NAME_PREFIX,
            "1-12 lowercase letters and digits, letter first",
            default=DEFAULT_NAME_PREFIX,
        )
        store = _store(top.table("store"), label, f"{sub}store")
        tags = _tags(top.table("tags", default={}), label, f"{sub}tags")
        lifecycle = _lifecycle(top.table("lifecycle", default={}), label, f"{sub}lifecycle")

        longest = max(len(f"{ecr_prefix}/{name}") for name in IMAGE_NAMES.values())
        if longest > _ECR_REPOSITORY_MAX:
            top.refuse(
                "ecr_prefix",
                f"makes a repository name longer than {_ECR_REPOSITORY_MAX} characters",
            )

        return cls(
            region=region,
            account=account,
            vpc_id=vpc_id,
            subnets=subnets,
            ecr_prefix=ecr_prefix,
            image_tag=image_tag,
            store=store,
            model_ids=model_ids,
            store_model_ids=store_model_ids,
            kms_key_arn=kms_key_arn,
            tags=tags,
            lifecycle=lifecycle,
            memory_expiry_days=memory_expiry_days,
            name_prefix=name_prefix,
            extra_dists=extra_dists,
        )

    @property
    def store_buckets(self) -> tuple[str, ...]:
        """The bucket names under `[store]`, in `STORE_BUCKET_KEYS` order - the roles' S3 read grant."""
        return tuple(self.store[key] for key in STORE_BUCKET_KEYS if key in self.store)

    def repository_name(self, runtime: str) -> str:
        """`<ecr_prefix>/<IMAGE_NAMES[runtime]>` for one of `constants.RUNTIMES`."""
        if runtime not in RUNTIMES:
            raise ValueError(f"unknown runtime {runtime!r}; one of {', '.join(RUNTIMES)}")
        return f"{self.ecr_prefix}/{IMAGE_NAMES[runtime]}"

    def image_uri(self, runtime: str) -> str:
        """The `containerUri` of a runtime's image at `image_tag` in this account's registry."""
        registry = f"{self.account}.dkr.ecr.{self.region}.amazonaws.com"
        return f"{registry}/{self.repository_name(runtime)}:{self.image_tag}"


# ---------------------------------------------------------------------------------------------------
# Typed reads, each refusal naming the key and the file
# ---------------------------------------------------------------------------------------------------


class _Reader:
    """Typed reads over one table; `section` prefixes the key in messages (`[store] KEY`)."""

    def __init__(self, data: Mapping[str, Any], source: str, section: str = "") -> None:
        self.data = data
        self.source = source
        self.section = section

    def _label(self, key: str) -> str:
        return f"[{self.section}] {key}" if self.section else key

    def refuse(self, key: str, why: str) -> NoReturn:
        raise ValueError(f"{self.source}: {self._label(key)} {why}")

    def refuse_unknown(self, known: Sequence[str]) -> None:
        for key in self.data:
            if key not in known:
                where = f"[{self.section}] " if self.section else ""
                raise ValueError(
                    f"{self.source}: {where}unknown key {key!r}; the keys are {', '.join(known)}"
                )

    def _present(self, key: str, default: Any) -> Any:
        if key in self.data:
            return self.data[key]
        if default is _UNSET:
            self.refuse(key, "is missing")
        return default

    def string(
        self, key: str, pattern: re.Pattern[str], hint: str, *, default: Any = _UNSET
    ) -> str:
        value = self._present(key, default)
        if not isinstance(value, str):
            self.refuse(key, f"must be a string ({hint}), not {type(value).__name__}")
        if not pattern.match(value):
            self.refuse(key, f"must be {hint}, got {value!r}")
        return value

    def optional_string(self, key: str, pattern: re.Pattern[str], hint: str) -> str | None:
        """Absent or the empty string is `None`; anything else must match."""
        value = self.data.get(key, "")
        if value == "":
            return None
        return self.string(key, pattern, hint)

    def account(self, key: str) -> str:
        value = self._present(key, _UNSET)
        if isinstance(value, int) and not isinstance(value, bool):
            self.refuse(
                key,
                "must be a quoted string of 12 digits (a TOML integer would lose a leading zero); quote it",
            )
        if not isinstance(value, str) or not _ACCOUNT.match(value):
            self.refuse(key, f"must be exactly 12 digits, got {value!r}")
        return value

    def integer(self, key: str, *, default: int, floor: int, ceiling: int) -> int:
        value = self._present(key, default)
        if isinstance(value, bool) or not isinstance(value, int):
            self.refuse(key, f"must be an integer, not {type(value).__name__}")
        if not floor <= value <= ceiling:
            self.refuse(key, f"{value} is outside {floor}..{ceiling}")
        return value

    def strings(
        self, key: str, *, minimum: int, pattern: re.Pattern[str], hint: str
    ) -> tuple[str, ...]:
        value = self._present(key, _UNSET)
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            self.refuse(key, f"must be an array of strings ({hint})")
        if len(value) < minimum:
            self.refuse(key, f"must list at least {minimum} ({hint}), got {len(value)}")
        for item in value:
            if not pattern.match(item):
                self.refuse(key, f"entries must be {hint}, got {item!r}")
        if len(set(value)) != len(value):
            self.refuse(key, "must not repeat an entry")
        return tuple(value)

    def table(self, key: str, *, default: Any = _UNSET) -> Mapping[str, Any]:
        value = self._present(key, default)
        if not isinstance(value, Mapping):
            name = f"{self.section}.{key}" if self.section else key
            raise ValueError(  # noqa: TRY004 - malformed file data, not a bad argument (config.resolve_models' rule)
                f"{self.source}: [{name}] must be a table, not {type(value).__name__}"
            )
        return value


def _store(data: Mapping[str, Any], source: str, section: str = "store") -> Mapping[str, str]:
    reader = _Reader(data, source, section)
    reader.refuse_unknown(STORE_CONFIG_KEYS)
    if STORE_KB_BUCKET_KEY not in data and STORE_LOCAL_KEY not in data:
        raise ValueError(
            f"{source}: [{section}] names neither {STORE_KB_BUCKET_KEY} nor {STORE_LOCAL_KEY}; "
            "a Lorekeeper server needs a knowledge-base bucket or a local store directory"
        )
    out: dict[str, str] = {}
    for key in STORE_CONFIG_KEYS:
        if key not in data:
            continue
        value = data[key]
        if not isinstance(value, str) or not value:
            reader.refuse(key, f"must be a non-empty string, got {value!r}")
        if key in STORE_BUCKET_KEYS and not _BUCKET.match(value):
            reader.refuse(
                key,
                f"must be an S3 bucket name (3-63 lowercase letters, digits, . or -), got {value!r}",
            )
        if key == STORE_REGION_KEY and not _REGION.match(value):
            reader.refuse(key, f"must be an AWS region such as us-east-1, got {value!r}")
        out[key] = value
    return MappingProxyType(out)


def _tags(data: Mapping[str, Any], source: str, section: str = "tags") -> Mapping[str, str]:
    reader = _Reader(data, source, section)
    out: dict[str, str] = {}
    for key, value in data.items():
        if not key or len(key) > _TAG_KEY_MAX:
            reader.refuse(key, f"must be a tag key of 1-{_TAG_KEY_MAX} characters")
        if not isinstance(value, str):
            reader.refuse(key, f"must be a string, not {type(value).__name__}")
        if len(value) > _TAG_VALUE_MAX:
            reader.refuse(key, f"must be a tag value of at most {_TAG_VALUE_MAX} characters")
        out[key] = value
    return MappingProxyType(out)


def _lifecycle(data: Mapping[str, Any], source: str, section: str = "lifecycle") -> Lifecycle:
    reader = _Reader(data, source, section)
    reader.refuse_unknown(LIFECYCLE_KEYS)
    max_lifetime_s = reader.integer(
        "max_lifetime_s",
        default=DEFAULT_MAX_LIFETIME_S,
        floor=LIFECYCLE_FLOOR_S,
        ceiling=MAX_LIFETIME_S,
    )
    idle_timeout_s = reader.integer(
        "idle_timeout_s",
        default=DEFAULT_IDLE_TIMEOUT_S,
        floor=LIFECYCLE_FLOOR_S,
        ceiling=MAX_LIFETIME_S,
    )
    if idle_timeout_s > max_lifetime_s:
        reader.refuse(
            "idle_timeout_s", f"{idle_timeout_s} is above max_lifetime_s {max_lifetime_s}"
        )
    return Lifecycle(idle_timeout_s=idle_timeout_s, max_lifetime_s=max_lifetime_s)


# ---------------------------------------------------------------------------------------------------
# The merged table: unset values, and the refused deploy-only file
# ---------------------------------------------------------------------------------------------------


def _set_values(table: Mapping[str, Any]) -> dict[str, Any]:
    """The table without its unset values. TOML has no null, so the project file writes an unset
    string as `""` and an unset list as `[]`; neither is a value the deploy may act on (an empty
    `kms_key_arn` already reads as none)."""
    out: dict[str, Any] = {}
    for key, value in table.items():
        if isinstance(value, Mapping) and key == "store":
            out[key] = {name: entry for name, entry in value.items() if entry != ""}
        elif isinstance(value, (str, list)) and not value:
            continue
        else:
            out[key] = value
    return out


def retired_file_refusal(path: Path) -> str:
    """What a deploy command says of a deploy-only file left at `path`: where its keys go."""
    return (
        f"{path}: this deploy-only file is retired (17/11/2026) and is no longer read - move its "
        f"keys into the operator's {project_config.CONFIG_FILENAME}: the top-level keys under "
        f"[{TABLE_NAME}], [store] under [{TABLE_NAME}.store], [tags] under [{TABLE_NAME}.tags], "
        f"[lifecycle] under [{TABLE_NAME}.lifecycle] (region, ecr_prefix, name_prefix, "
        "memory_expiry_days, kms_key_arn and the lifecycle have defaults in the project file and "
        f"may be left out; {EXAMPLE_NAME} documents every key) - then delete the file"
    )
