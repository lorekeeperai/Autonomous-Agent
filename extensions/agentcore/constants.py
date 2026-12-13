"""The names, limits and file names every module of the AgentCore backend agrees on.

Standard library only, Python 3.12 syntax only: the arm image runs `arm_server` on its own
`/usr/bin/python3.12` and imports this module (pinned by
`tests/unit/test_agentcore_agent_server.py`). Every figure below is an AgentCore platform fact
(docs.aws.amazon.com/bedrock-agentcore and the botocore model in `.venv`).
"""

from __future__ import annotations

from typing import Any

# The one import from outside `extensions/` on the arm side: the loader is a
# standard-library-only leaf that parses under Python 3.12, and `arm.Dockerfile` copies it and the project file beside `extensions/`.
from autonomous_agent.project_config import default as project_default

#: The scope of the project file (`autonomous_agent/defaults.toml`) this package reads.
ENVIRONMENT = "agentcore"


def tunable(path: str) -> Any:
    """The project file's value at `path` in the `agentcore` scope - what every tunable of this
    package is an alias of, so a default is written once."""
    return project_default(path, ENVIRONMENT)


#: The two words `AA_AGENT_BACKEND` admits (`autonomous_agent.config.AGENT_BACKENDS` is the product's
#: copy; `tests/unit/test_agentcore_backend_switch.py` keeps them equal).
BACKEND_DOCKER = "docker"
BACKEND_AGENTCORE = "agentcore"

#: The five runtimes, in the order `deploy apply` creates them (the orchestrator last: its
#: environment carries the other four's ARNs).
RUNTIMES: tuple[str, ...] = ("business", "architect", "developer", "arm", "orchestrator")
#: The AgentCore name of each runtime. The API pattern is `[a-zA-Z][a-zA-Z0-9_]{0,47}` - no dash
#: (the botocore model's `CreateAgentRuntime.agentRuntimeName`).
RUNTIME_NAMES: dict[str, str] = {runtime: f"aa_{runtime}" for runtime in RUNTIMES}
#: Which runtime a role family runs in (`config.role_family` folds a label to one of these three):
#: a child, a researcher, the integration pass and the test preflight follow their family.
RUNTIME_FOR_ROLE: dict[str, str] = {
    "business": "business",
    "architect_design": "architect",
    "developer": "developer",
}
#: The image each AgentCore image is layered on (`extensions/agentcore/images/<runtime>.Dockerfile`).
PARENT_IMAGES: dict[str, str] = {
    "business": "aa-business:2026-09",
    "architect": "aa-architect:2026-09",
    "developer": "aa-developer:2026-09",
    "arm": "aa-arm:2026-09",
    "orchestrator": "aa-developer:2026-09",
}
#: The image names `build.sh` tags (`<name>:<YYYY-MM>-<git short sha>` and `:latest`).
IMAGE_NAMES: dict[str, str] = {runtime: f"aa-agentcore-{runtime}" for runtime in RUNTIMES}
#: The `CMD` of each image, verbatim (pinned against the Dockerfiles): the server under
#: `opentelemetry-instrument`. The role and orchestrator images run on `/opt/aa/venv`; the arm image
#: has no Python 3.14 venv and runs its server on the image's Python 3.12.
_VENV_SERVER: tuple[str, ...] = (
    "/opt/aa/venv/bin/opentelemetry-instrument",
    "/opt/aa/venv/bin/python",
    "-m",
)
SERVER_COMMANDS: dict[str, tuple[str, ...]] = {
    "business": (*_VENV_SERVER, "extensions.agentcore.agent_server"),
    "architect": (*_VENV_SERVER, "extensions.agentcore.agent_server"),
    "developer": (*_VENV_SERVER, "extensions.agentcore.agent_server"),
    "arm": (
        "/usr/local/bin/opentelemetry-instrument",
        "/usr/bin/python3.12",
        "-m",
        "extensions.agentcore.arm_server",
    ),
    "orchestrator": (*_VENV_SERVER, "extensions.agentcore.orchestrator_server"),
}

#: Platform limits. The image cap is asserted by `build.sh` on the uncompressed size,
#: conservatively in decimal bytes; the lifetime is a session's `maxLifetime` ceiling; the synchronous
#: cap is why no invocation carries agent work; the margin is what the orchestrator keeps between a
#: declared budget and the lifetime.
IMAGE_SIZE_LIMIT_BYTES: int = tunable("image_size_limit_bytes")
MAX_LIFETIME_S: int = tunable("max_lifetime_s")
SYNC_CAP_S: int = tunable("sync_cap_s")
LIFETIME_MARGIN_S: int = tunable("lifetime_margin_s")
#: `InvokeAgentRuntime.runtimeSessionId` is at least 33 characters (the model: min 33, max 256).
SESSION_ID_MIN = 33
SESSION_ID_MAX = 256
#: How often the dispatcher asks a live session for its `status` while waiting on EFS.
STATUS_PROBE_S: int = tunable("status_probe_s")
#: The mounts (`efs.py` re-exports them), the endpoint and port, and the arm side's tunables - read
#: here because `constants` is the arm side's one reader of the project file.
EFS_ROOT: str = tunable("efs_root")
CONFIG_ROOT: str = tunable("config_root")
CONFIG_ADMIN_ROOT: str = tunable("config_admin_root")
ENDPOINT_NAME: str = tunable("endpoint_name")
PORT: int = tunable("port")
WORK_ROOTS: tuple[str, ...] = tuple(tunable("work_roots"))
WORK_MIN_FREE_BYTES: int = tunable("work_min_free_bytes")
MAX_NEW_FILE_BYTES: int = tunable("max_new_file_bytes")
ARM_CLI_VERSION_TIMEOUT_S: int = tunable("arm_cli_version_timeout_s")
ARM_TERM_GRACE_S: float = tunable("arm_term_grace_s")
ARM_STREAM_POLL_S: float = tunable("arm_stream_poll_s")

#: What the deploy sets on every runtime so the process starts instrumented.
OTEL_ENV: dict[str, str] = {
    "AGENT_OBSERVABILITY_ENABLED": "true",
    "OTEL_PYTHON_DISTRO": "aws_distro",
    "OTEL_PYTHON_CONFIGURATOR": "aws_configurator",
    "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
}

#: The orchestrator's actions and an invocation's states (`state.json`).
ACTION_RUN = "run"
ACTION_ABX = "abx"
#: An arm run from a typed prompt - the harness flow of `abx` over an ad hoc task.
ACTION_ARM = "arm"
ACTION_STATUS = "status"
ACTION_REPORT = "report"
ACTION_CANCEL = "cancel"
ACTION_LIST = "list"
ACTION_PUBLISH_CONFIG = "publish_config"
ACTIONS: tuple[str, ...] = (
    ACTION_RUN,
    ACTION_ABX,
    ACTION_ARM,
    ACTION_STATUS,
    ACTION_REPORT,
    ACTION_CANCEL,
    ACTION_LIST,
    ACTION_PUBLISH_CONFIG,
)
#: The two actions `deploy publish-m2-snapshot` drives: a chunk of the operator's Maven snapshot `{digest, index, total, data}` and the
#: finish `{digest, total}`. The orchestrator's own, like `list_runs` - in
#: `orchestrator_server.ALL_ACTIONS`, not in `ACTIONS` (one client subcommand per action there).
ACTION_PUBLISH_M2_CHUNK = "publish_m2_chunk"
ACTION_PUBLISH_M2_FINISH = "publish_m2_finish"
#: `publish-corpus` - the pinned clones of a registered corpus, in chunks.
ACTION_PUBLISH_CORPUS_CHUNK = "publish_corpus_chunk"
ACTION_PUBLISH_CORPUS_FINISH = "publish_corpus_finish"
#: `unpublish-corpus`: a published corpus removed from the shared mount.
ACTION_UNPUBLISH_CORPUS = "unpublish_corpus"
#: The `abx` / `arm` payload key that carries the registration document of a
#: corpus the operator registered from the store.
CORPUS_REGISTRATION_KEY = "corpus_registration"
#: Under the corpus cache on the shared mount: the orchestrator's registry of such documents.
CORPUS_REGISTRY_DIRNAME = "_registry"
STATE_ACCEPTED = "accepted"
STATE_PREFLIGHT = "preflight"
STATE_RUNNING = "running"
STATE_COMPLETED = "completed"
STATE_FAILED = "failed"
STATE_CANCELLED = "cancelled"
STATES: tuple[str, ...] = (
    STATE_ACCEPTED,
    STATE_PREFLIGHT,
    STATE_RUNNING,
    STATE_COMPLETED,
    STATE_FAILED,
    STATE_CANCELLED,
)
TERMINAL_STATES: tuple[str, ...] = (STATE_COMPLETED, STATE_FAILED, STATE_CANCELLED)

#: File names on the shared file system. `launches.jsonl` is where the docker backend writes
#: `containers.jsonl`; the others exist on this backend only.
LAUNCHES_FILE = "launches.jsonl"
OVERRIDES_FILE = "overrides.json"
LAUNCH_FILE = "launch.json"
STATE_FILE = "state.json"
ARM_LAUNCH_FILE = "arm-launch.json"
ARM_EXIT_FILE = "arm-exit.json"
SETTINGS_SOURCES_FILE = "settings_sources.json"
#: Where the developer image's `/workspace` link points: an empty directory owned by uid 1000, the one place the session's
#: server can re-point at the launch's workspace without privileges (`agent_server.link_workspace`).
WORKSPACE_LINK_TARGET: str = tunable("workspace_link_target")

#: Local-first sessions: the trace node of the three storage events (`efs/materialised`, `efs/published`,
#: `efs/landed`), the one file a Developer-family session publishes to its agent directory, the two
#: ways a publish ends, and the refusal reason of a session with no local disk to work on.
EFS_NODE = "efs"
PHASE_MATERIALISED = "materialised"
PHASE_PUBLISHED = "published"
PHASE_LANDED = "landed"
#: A story whose landing failed, found present after a later landing.
PHASE_RECOVERED = "recovered"
STORY_PATCH = "story.patch"
PUBLISH_PATCH = "patch"
PUBLISH_DISCARDED = "discarded"
REASON_DISK = "disk"

#: Environment the deploy sets on the runtimes and the servers read (never a credential).
RUNTIME_ARN_ENV_PREFIX = "AA_AGENTCORE_RUNTIME_ARN_"
MEMORY_ID_ENV = "AA_AGENTCORE_MEMORY_ID"
MAX_LIFETIME_ENV = "AA_AGENTCORE_MAX_LIFETIME_S"
REGION_ENV = "AA_AGENTCORE_REGION"
#: The arm image's `claude --version` line as the deploy recorded it - the
#: label `images/build.sh` puts on the arm image, read at push time into `deployment.json`
#: (`images.arm.cli_version`) and set on the orchestrator, so a launch judges the arm CLI with no
#: arm session.
ARM_CLI_VERSION_ENV = "AA_AGENTCORE_ARM_CLI_VERSION"
ARM_CLI_LABEL = "aa.arm_cli_version"
#: Every long option the arm image's `claude --help` names, on one line - the
#: label `images/build.sh` puts on the arm image beside the version's, read at push time into
#: `deployment.json` (`images.arm.cli_flags`) and set on the orchestrator, so a launch checks the
#: flags it will pass to the arm CLI with no arm session.
ARM_CLI_FLAGS_ENV = "AA_AGENTCORE_ARM_CLI_FLAGS"
ARM_CLI_FLAGS_LABEL = "aa.arm_cli_flags"


def runtime_arn_env(runtime: str) -> str:
    """`AA_AGENTCORE_RUNTIME_ARN_<RUNTIME>` for one of `RUNTIMES`."""
    if runtime not in RUNTIMES:
        raise ValueError(f"unknown runtime {runtime!r}; one of {', '.join(RUNTIMES)}")
    return RUNTIME_ARN_ENV_PREFIX + runtime.upper()
