#!/usr/bin/env bash
# Builds, smokes, size-checks and tags the five AgentCore images - one AgentCore layer each on the
# images the two parent
# builders made: `autonomous_agent/images/build.sh` (aa-business, aa-architect, aa-developer) and
# `autonomous_agent/harness/arm_image/build.sh` (aa-arm). Nothing is rebuilt from the distribution here; a missing
# parent is refused by name before any docker build.
#
#   extensions/agentcore/images/build.sh [--print-plan] [--extra-dist <dir>]...
#       [extra docker build arguments, e.g. --no-cache, or
#       --build-arg REMOVE_PACKAGES="bubblewrap socat golang"]
#
# Tags: aa-agentcore-<runtime>:<YYYY-MM>-<git short sha> (`constants.IMAGE_NAMES`; the month and
# `git rev-parse --short HEAD` of this checkout) for business, architect, developer, arm and
# orchestrator, in that order (`constants.RUNTIMES`). `:latest` moves only after an image passed its
# smoke and its size assertion, so a `deploy` that reads `:latest` never pushes an unverified image.
# Platform: linux/arm64 only (the sessions run on arm64; the parents are arm64).
# `--print-plan` lists each runtime's
# tag, `:latest`, parent and Dockerfile on stdout and exits without looking for docker.
#
# The build context is staged in a temporary directory exactly as `autonomous_agent/images/build.sh`
# stages it - `aa/`: this repository's pyproject.toml, README.md and autonomous_agent/ - plus
# `extensions/`, so the wheel the role images
# re-install carries the harness and this extension whatever the parent's build date, and the arm
# image copies `aa/extensions/` alone. No `.remember/`, nothing of the operator's home, no dotenv file
# enters the context; it is removed on every exit path. No Lorekeeper source: the parents carry the
# server, and the smoke below asks it what it advertises.
#
# Extra distributions. `--extra-dist <dir>` (repeatable; also `AA_IMAGE_EXTRA_DISTS`, a
# colon-separated list read before the options) names a directory of this checkout that holds its
# own `pyproject.toml` - a path relative to the checkout root, or an absolute one. Each is staged
# under `extras/<basename>/` without its `runs`, `.pricing-cache`, `tests`, `__pycache__` and
# `.claude`, and installed with `--no-deps` into the orchestrator image only, after this
# repository's wheel; the package it installs is importable as `<basename>`. A directory without a
# `pyproject.toml`, or two different ones with one basename, are refused by name before anything is
# built; one named twice counts once. With no extra distribution `extras/` is staged empty and the
# orchestrator's install step does nothing.
#
# The smoke, per image (a build never ends with an unstartable image tagged):
#   1. the image started detached as uid 1000 under the dispatcher's hardening flags
#      (`autonomous_agent.containers.container_run_argv`, verbatim below - keep them in step) with
#      `-p 127.0.0.1::8080`; `GET /ping` must answer a body containing "Healthy" within 60 s - the
#      AgentCore runtime contract the platform itself polls - then the container is stopped;
#   1b. per extra distribution, `python -c "import <basename>"`: it succeeds in the orchestrator
#       image and fails under every interpreter of business, architect, developer and arm;
#   2. `autonomous_agent.harness.arm_store_probe --smoke-image <tag> --require <LOREKEEPER_READ_TOOLS>
#      --server-python /usr/bin/python3.12`: the in-image Lorekeeper server (every parent carries it on
#      Python 3.12) handshakes and advertises every tool the roles are scoped to;
#   3. `java -version` (Corretto 21) and `mvn -v` (3.9.9) on developer, arm and orchestrator, the
#      images whose sessions build the corpus;
#   4. on the orchestrator, `python -c "import autonomous_agent.harness.arm_run,
#      extensions.agentcore.orchestrator_server"`: the harness entry the session runs and the server.
# Then the size assertion: `docker image inspect --format '{{.Size}}'` (the uncompressed size, in
# bytes) must be under `constants.IMAGE_SIZE_LIMIT_BYTES` = 2,000,000,000 - AgentCore's image cap,
# conservatively in decimal bytes - and the script prints `build.sh: size <tag> <bytes> (margin
# <bytes>)`. On failure it names the lever: `--build-arg REMOVE_PACKAGES="<dnf packages>"`, which the
# three two-stage Dockerfiles (developer, arm, orchestrator) honour by removing those packages in the
# layer before the squash into `scratch` (a child layer cannot shrink its parent);
# the arm's default is "bubblewrap socat", the other two default to nothing. A build-arg
# passed to the single-stage business and architect images is reported unconsumed by docker and does
# nothing. The first image that fails names itself and the script exits 1.
#
# The registry. Each parent is pulled from the deployment's own ECR registry before its layer is
# built, the Dockerfiles name it there (`ARG AA_REGISTRY`), and each layer is pushed after its
# smoke as `<registry>/<prefix>/<local name>` (`extensions.agentcore.image_registry`:
# `AA_IMAGE_REGISTRY`, else `[harness.images] registry`, else `[agentcore.deploy] account` and
# `region`). With no registry configured, or a parent the registry does not hold, the script stops
# before anything is built. `--print-plan` needs no registry.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"

# `extensions/agentcore/constants.py` spelled out for bash - RUNTIMES, PARENT_IMAGES, IMAGE_NAMES
# (`aa-agentcore-<runtime>`) and IMAGE_SIZE_LIMIT_BYTES; tests/unit/test_agentcore_images.py fails
# when the two drift.
runtimes=(business architect developer arm orchestrator)
declare -A parents=(
    [business]=aa-business:2026-09
    [architect]=aa-architect:2026-09
    [developer]=aa-developer:2026-09
    [arm]=aa-arm:2026-09
    [orchestrator]=aa-developer:2026-09
)
declare -A images=(
    [business]=aa-agentcore-business
    [architect]=aa-agentcore-architect
    [developer]=aa-agentcore-developer
    [arm]=aa-agentcore-arm
    [orchestrator]=aa-agentcore-orchestrator
)
size_limit=2000000000

print_plan=0
args=()
extra_dists=()
if [ -n "${AA_IMAGE_EXTRA_DISTS:-}" ]; then
    IFS=: read -r -a from_env <<<"$AA_IMAGE_EXTRA_DISTS"
    for dist in "${from_env[@]}"; do
        if [ -n "$dist" ]; then extra_dists+=("$dist"); fi
    done
fi
while [ "$#" -gt 0 ]; do
    case "$1" in
        --print-plan) print_plan=1 ;;
        --extra-dist)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo "build.sh: --extra-dist needs a directory" >&2
                exit 2
            fi
            extra_dists+=("$2")
            shift
            ;;
        --extra-dist=*) extra_dists+=("${1#--extra-dist=}") ;;
        *) args+=("$1") ;;
    esac
    shift
done

# Every extra distribution resolved to "<basename><TAB><absolute directory>" and refused by name
# when it is not a directory holding a pyproject.toml, or when its basename is already taken.
extras=()
for dist in "${extra_dists[@]+"${extra_dists[@]}"}"; do
    case "$dist" in /*) dist_dir="$dist" ;; *) dist_dir="$repo/$dist" ;; esac
    if [ ! -f "$dist_dir/pyproject.toml" ]; then
        echo "build.sh: --extra-dist $dist: $dist_dir is not a directory holding a pyproject.toml" >&2
        exit 2
    fi
    dist_dir="$(cd "$dist_dir" && pwd)"
    dist_name="$(basename "$dist_dir")"
    known=0
    for entry in "${extras[@]+"${extras[@]}"}"; do
        if [ "$entry" = "$dist_name"$'\t'"$dist_dir" ]; then
            known=1
        elif [ "${entry%%$'\t'*}" = "$dist_name" ]; then
            echo "build.sh: --extra-dist $dist: the name $dist_name is already taken by ${entry#*$'\t'}" >&2
            exit 2
        fi
    done
    if [ "$known" = 0 ]; then extras+=("$dist_name"$'\t'"$dist_dir"); fi
done

for runtime in "${runtimes[@]}"; do
    if [ ! -f "$here/$runtime.Dockerfile" ]; then
        echo "build.sh: $here/$runtime.Dockerfile is missing" >&2
        exit 2
    fi
done

stamp="$(date +%Y-%m)-$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo nogit)"
tag_of() { printf '%s:%s' "${images[$1]}" "$stamp"; }
latest_of() { printf '%s:latest' "${images[$1]}"; }

if [ "$print_plan" = 1 ]; then
    for runtime in "${runtimes[@]}"; do
        printf '%s %s <- %s (%s.Dockerfile)\n' \
            "$(tag_of "$runtime")" "$(latest_of "$runtime")" "${parents[$runtime]}" "$runtime"
    done
    for entry in "${extras[@]+"${extras[@]}"}"; do
        printf 'extra distribution %s <- %s (orchestrator only)\n' \
            "${entry%%$'\t'*}" "${entry#*$'\t'}"
    done
    exit 0
fi

for tool in docker curl; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "build.sh: $tool not found on PATH; install it first" >&2
        exit 2
    fi
done

# The registry the layers build on and are pushed to; resolved before anything is built, and
# refused in one line when none is configured.
registry_python="$repo/.venv/bin/python"
[ -x "$registry_python" ] || registry_python="python3"
image_registry() {
    (cd "$repo" && "$registry_python" -m extensions.agentcore.image_registry "$@")
}
registry_base="$(image_registry base)" || exit 2
echo "build.sh: registry: $registry_base" >&2
image_registry login

# Every parent is pulled from the registry: a layer is built on what the registry holds.
pulled=()
for runtime in "${runtimes[@]}"; do
    parent="${parents[$runtime]}"
    case " ${pulled[*]-} " in *" $parent "*) continue ;; esac
    if ! image_registry pull "$parent"; then
        echo "build.sh: parent image $parent is not in the registry $registry_base: build and push it first with autonomous_agent/images/build.sh (aa-business, aa-architect, aa-developer) or autonomous_agent/harness/arm_image/build.sh (aa-arm)" >&2
        exit 2
    fi
    pulled+=("$parent")
done

# Pushes a built layer under its registry name.
publish() {
    image_registry push "$1"
}

context="$(mktemp -d)"
smoke_cid=""
cleanup() {
    if [ -n "$smoke_cid" ]; then docker rm -f "$smoke_cid" >/dev/null 2>&1 || true; fi
    rm -rf "$context"
}
trap cleanup EXIT

mkdir -p "$context/aa"
cp "$repo/pyproject.toml" "$context/aa/"
[ -f "$repo/README.md" ] && cp "$repo/README.md" "$context/aa/"
tar -C "$repo" --exclude=__pycache__ --exclude='*.pyc' --exclude=.remember \
    -cf - autonomous_agent extensions \
    | tar -xf - -C "$context/aa"

# The extra distributions, each under `extras/<basename>/`; the directory exists when there is none.
mkdir -p "$context/extras"
for entry in "${extras[@]+"${extras[@]}"}"; do
    dist_name="${entry%%$'\t'*}"
    dist_dir="${entry#*$'\t'}"
    tar -C "$(dirname "$dist_dir")" --exclude=__pycache__ --exclude='*.pyc' --exclude=.remember \
        --exclude="$dist_name/runs" --exclude="$dist_name/.pricing-cache" \
        --exclude="$dist_name/tests" --exclude="$dist_name/.claude" \
        -cf - "$dist_name" \
        | tar -xf - -C "$context/extras"
    echo "build.sh: extra distribution $dist_name staged from $dist_dir (orchestrator only)" >&2
done

# The arm image is labelled with the `claude --version` line of its parent (the
# layer installs no CLI of its own) - `deploy` reads the label at push time into deployment.json and
# sets it on the orchestrator, so a launch judges the arm CLI without an arm session. `smoke_cli`
# proves the built image answers the same line.
arm_cli_version() {
    docker run --rm "${parents[arm]}" claude --version 2>/dev/null | head -n 1
}

# The arm image is also labelled with every long option its parent's
# `claude --help` names, on one line (`aa.arm_cli_flags`) - `deploy` reads it at push time into
# deployment.json (`images.arm.cli_flags`) and sets it on the orchestrator, so a launch checks the
# flags it will pass to the arm CLI without an arm session. A help that cannot be read records no
# label: the launch then asks the arm runtime.
flags_of_help() {
    { grep -oE -- '--[A-Za-z0-9][A-Za-z0-9_-]*' || true; } | LC_ALL=C sort -u | tr '\n' ' ' | sed 's/ $//'
}

arm_cli_flags() {
    docker run --rm "${parents[arm]}" claude --help 2>/dev/null | flags_of_help
}

build() {
    local runtime="$1" tag="$2" labels=() cli="" flags=""
    if [ "$runtime" = arm ]; then
        cli="$(arm_cli_version || true)"
        if [ -z "$cli" ]; then
            echo "build.sh: ${parents[arm]} answers no \`claude --version\`; rebuild it with autonomous_agent/harness/arm_image/build.sh" >&2
            exit 1
        fi
        labels=(--label aa.arm_cli_version="$cli")
        flags="$(arm_cli_flags || true)"
        if [ -n "$flags" ]; then
            labels+=(--label aa.arm_cli_flags="$flags")
        else
            echo "build.sh: ${parents[arm]} answers no \`claude --help\`; no aa.arm_cli_flags label (a launch asks the arm runtime)" >&2
        fi
    fi
    echo "build.sh: building $tag from $runtime.Dockerfile on $registry_base/${parents[$runtime]} (linux/arm64)" >&2
    docker build --platform linux/arm64 -f "$here/$runtime.Dockerfile" -t "$tag" \
        --build-arg AA_REGISTRY="$registry_base" \
        "${labels[@]+"${labels[@]}"}" "${extra[@]+"${extra[@]}"}" "$context"
}

smoke_cli() {
    local tag="$1" label="" answered=""
    label="$(docker inspect --format '{{ index .Config.Labels "aa.arm_cli_version" }}' "$tag")"
    answered="$(docker run "${hardening[@]}" "$tag" claude --version 2>/dev/null | head -n 1)"
    if [ -z "$label" ] || [ "$label" != "$answered" ]; then
        echo "build.sh: smoke $tag failed: the label aa.arm_cli_version ($label) is not the image's \`claude --version\` ($answered)" >&2
        exit 1
    fi
    echo "build.sh: smoke $tag: arm CLI $label (label aa.arm_cli_version)" >&2
    # The flags label, when the build recorded one, is the image's own `claude --help`.
    label="$(docker inspect --format '{{ index .Config.Labels "aa.arm_cli_flags" }}' "$tag")"
    if [ -n "$label" ] && [ "$label" != "<no value>" ]; then
        answered="$(docker run "${hardening[@]}" "$tag" claude --help 2>/dev/null | flags_of_help)"
        if [ "$label" != "$answered" ]; then
            echo "build.sh: smoke $tag failed: the label aa.arm_cli_flags is not what the image's \`claude --help\` names" >&2
            exit 1
        fi
        echo "build.sh: smoke $tag: $(wc -w <<<"$label") launch flags known to the arm CLI (label aa.arm_cli_flags)" >&2
    fi
}

# The dispatcher's hardening, verbatim from `autonomous_agent.containers.container_run_argv`
# (`TMPFS_OPTIONS`, `CONTAINER_USER`, `PIDS_LIMIT`): what every agent container runs under, and what
# `autonomous_agent/images/build.sh` smokes with.
hardening=(
    --rm
    --read-only
    --tmpfs /tmp:rw,exec,nosuid,size=4g
    --tmpfs /home/agent/.cache:rw,nosuid,uid=1000,gid=1000,mode=0755
    --user 1000:1000
    --cap-drop ALL
    --security-opt no-new-privileges
    --pids-limit 512
)
# The same flags without `--rm`, for the detached server: its logs must survive a failed ping.
detached=()
for flag in "${hardening[@]}"; do
    [ "$flag" = "--rm" ] || detached+=("$flag")
done

# The tools the roles are scoped to - `autonomous_agent.grounding.lorekeeper.LOREKEEPER_READ_TOOLS`,
# name for name, as `autonomous_agent/images/build.sh` lists them (tests/unit/test_space_blast_radius.py
# fails when that list drifts) - handed to
# `autonomous_agent.harness.arm_store_probe --smoke-image --require`.
required_tools=(
    find_call_chain
    get_component
    get_file_components
    get_space_overview
    list_repositories
    search_code
    search_spaces
    space_blast_radius
    trace_dependencies
)

smoke_ping() {
    local tag="$1" port="" body="" deadline
    echo "build.sh: smoke $tag - the server as uid 1000 under the dispatcher's flags, GET /ping" >&2
    smoke_cid="$(docker run -d "${detached[@]}" -p 127.0.0.1::8080 "$tag")"
    port="$(docker port "$smoke_cid" 8080/tcp | head -n 1 | sed 's/.*://')"
    deadline=$((SECONDS + 60))
    while [ "$SECONDS" -lt "$deadline" ]; do
        if body="$(curl -sf "http://127.0.0.1:$port/ping" 2>/dev/null)" \
                && [[ "$body" == *'"Healthy"'* ]]; then
            echo "build.sh: smoke $tag: GET /ping answered $body" >&2
            docker rm -f "$smoke_cid" >/dev/null 2>&1 || true
            smoke_cid=""
            return 0
        fi
        if [ "$(docker inspect --format '{{.State.Running}}' "$smoke_cid" 2>/dev/null)" != "true" ]; then
            break
        fi
        sleep 1
    done
    echo "build.sh: smoke $tag failed: GET /ping gave no body containing \"Healthy\" within 60 s; the server's last lines:" >&2
    docker logs --tail 40 "$smoke_cid" >&2 2>&1 || true
    docker rm -f "$smoke_cid" >/dev/null 2>&1 || true
    smoke_cid=""
    exit 1
}

smoke_store() {
    local tag="$1" parent="$2"
    local probe_python="$repo/.venv/bin/python"
    [ -x "$probe_python" ] || probe_python="python3"
    if ! (cd "$repo" && "$probe_python" -m autonomous_agent.harness.arm_store_probe --smoke-image "$tag" \
            --require "${required_tools[@]}" --server-python /usr/bin/python3.12 \
            --source "$parent" --provenance "the parent image; rebuild it with its own build.sh"); then
        exit 1
    fi
}

smoke_java() {
    local tag="$1" java_out mvn_out
    if ! java_out="$(docker run "${hardening[@]}" "$tag" java -version 2>&1)"; then
        echo "build.sh: smoke $tag failed: java -version: $java_out" >&2
        exit 1
    fi
    case "$java_out" in
        *'version "21.'*) ;;
        *) echo "build.sh: smoke $tag failed: java is not Corretto 21: $java_out" >&2; exit 1 ;;
    esac
    if ! mvn_out="$(docker run "${hardening[@]}" "$tag" mvn -v 2>&1)"; then
        echo "build.sh: smoke $tag failed: mvn -v: $mvn_out" >&2
        exit 1
    fi
    case "$mvn_out" in
        *"Apache Maven 3.9.9"*) ;;
        *) echo "build.sh: smoke $tag failed: maven is not 3.9.9: $mvn_out" >&2; exit 1 ;;
    esac
    echo "build.sh: smoke $tag: Corretto 21 and Maven 3.9.9 present" >&2
}

smoke_native() {
    local tag="$1"
    if ! docker run -i "${hardening[@]}" "$tag" sh -s < "$repo/autonomous_agent/harness/native_module_smoke.sh" >&2; then
        echo "build.sh: smoke $tag failed: native_module_smoke.sh (a minimal native module does not build)" >&2
        exit 1
    fi
}

smoke_workspace() {
    # The developer image's
    # `/workspace` is a link to an empty `/home/agent/workspace` owned by uid 1000 - the one place the
    # session's server can re-point at the launch's workspace (`agent_server.link_workspace`). The shape
    # is what a read-only root can prove; the re-point itself happens live, at launch.
    local tag="$1" out
    if ! out="$(docker run "${hardening[@]}" "$tag" sh -c \
            'test -L /workspace && target="$(readlink /workspace)" && [ "$target" = /home/agent/workspace ] \
             && test -d /home/agent/workspace && [ "$(stat -c %u /home/agent/workspace)" = 1000 ] \
             && [ -z "$(ls -A /home/agent/workspace)" ] \
             && echo "/workspace -> $target (uid $(stat -c %u /home/agent/workspace), empty)"' 2>&1)"; then
        echo "build.sh: smoke $tag failed: /workspace is not a link to an empty /home/agent/workspace owned by uid 1000: $out" >&2
        exit 1
    fi
    echo "build.sh: smoke $tag: $out" >&2
}

smoke_orchestrator() {
    local tag="$1"
    if ! docker run "${hardening[@]}" "$tag" /opt/aa/venv/bin/python \
            -c "import autonomous_agent.harness.arm_run, extensions.agentcore.orchestrator_server" >/dev/null; then
        echo "build.sh: smoke $tag failed: autonomous_agent.harness.arm_run or extensions.agentcore.orchestrator_server does not import as uid 1000" >&2
        exit 1
    fi
    echo "build.sh: smoke $tag: the harness entry and the orchestrator server import" >&2
}

# An extra distribution is in the orchestrator image only: its package imports there as uid 1000
# under the image's venv interpreter, and under no interpreter of any other image. A mismatch names
# the image and the package and exits 1 before the tag.
smoke_extras() {
    local tag="$1" runtime="$2" entry name
    for entry in "${extras[@]+"${extras[@]}"}"; do
        name="${entry%%$'\t'*}"
        if [ "$runtime" = orchestrator ]; then
            if ! docker run "${hardening[@]}" "$tag" /opt/aa/venv/bin/python -c "import $name" >/dev/null; then
                echo "build.sh: smoke $tag failed: the extra distribution $name does not import as uid 1000" >&2
                exit 1
            fi
            echo "build.sh: smoke $tag: the extra distribution $name imports" >&2
        else
            if docker run "${hardening[@]}" "$tag" sh -c \
                    'for python in /opt/aa/venv/bin/python /usr/bin/python3.12; do
                         if [ -x "$python" ] && "$python" -c "import $0" 2>/dev/null; then exit 0; fi
                     done
                     exit 1' "$name" >/dev/null; then
                echo "build.sh: smoke $tag failed: the extra distribution $name imports here - it belongs in the orchestrator image only" >&2
                exit 1
            fi
            echo "build.sh: smoke $tag: the extra distribution $name is absent" >&2
        fi
    done
}

assert_size() {
    local tag="$1" size margin
    size="$(docker image inspect --format '{{.Size}}' "$tag")"
    if [ "$size" -ge "$size_limit" ]; then
        echo "build.sh: size $tag $size bytes is not under $size_limit (IMAGE_SIZE_LIMIT_BYTES, AgentCore's image cap): the lever is --build-arg REMOVE_PACKAGES=\"<dnf packages>\" on the two-stage images (developer, arm, orchestrator; the arm already drops bubblewrap and socat), e.g. build.sh --build-arg REMOVE_PACKAGES=\"bubblewrap socat golang\"" >&2
        exit 1
    fi
    margin=$((size_limit - size))
    echo "build.sh: size $tag $size (margin $margin)" >&2
}

extra=("${args[@]+"${args[@]}"}")
built=()
for runtime in "${runtimes[@]}"; do
    tag="$(tag_of "$runtime")"
    latest="$(latest_of "$runtime")"
    build "$runtime" "$tag"
    smoke_ping "$tag"
    smoke_store "$tag" "${parents[$runtime]}"
    smoke_extras "$tag" "$runtime"
    case "$runtime" in
        developer | arm | orchestrator) smoke_java "$tag" ;;
    esac
    if [ "$runtime" = developer ]; then smoke_workspace "$tag"; fi
    if [ "$runtime" = orchestrator ]; then smoke_orchestrator "$tag"; fi
    if [ "$runtime" = arm ]; then smoke_cli "$tag"; fi
    # The images a Node install runs in - the orchestrator runs the Node gate
    # in-process, the developer and arm layers run the sessions' and the arms' installs - still compile
    # and load a minimal native module after the layer's `dnf remove` (`node_gate.NATIVE_BUILD_PACKAGES`).
    case "$runtime" in
        developer | arm | orchestrator) smoke_native "$tag" ;;
    esac
    assert_size "$tag"
    docker tag "$tag" "$latest"
    echo "build.sh: smoke $tag ok, tagged $latest" >&2
    publish "$tag"
    built+=("$tag")
done
echo "build.sh: built, smoked and size-checked ${built[*]} (each also :latest)" >&2
