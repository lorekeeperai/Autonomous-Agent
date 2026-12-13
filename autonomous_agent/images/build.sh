#!/usr/bin/env bash
# Builds and tags the four images the contained roles run in: the base first, then the three role
# images layered on it - and starts every image it built the way the
# dispatcher will start it, so a build never ends with an unstartable image tagged. The
# integration pass and the test preflight run in the developer image.
#
#   autonomous_agent/images/build.sh [extra docker build arguments, e.g. --no-cache]
#
# Tags: aa-base:2026-09, then ${AA_ROLE_IMAGE_BUSINESS:-aa-business:2026-09},
# ${AA_ROLE_IMAGE_ARCHITECT_DESIGN:-aa-architect:2026-09}, ${AA_ROLE_IMAGE_DEVELOPER:-aa-developer:2026-09}
# - the same resolution `Settings.role_image` makes, so
# the dispatcher starts exactly what this script built. Platform: linux/arm64 only. Never run by the
# test suite; `autonomous-agent run` refuses before any spend when an image is missing
# (`containers.missing_images`). Fails fast when docker is absent.
#
# The build context is staged in a temporary directory - the Dockerfile, `aa/` (this repository's
# pyproject.toml, README.md and autonomous_agent/) and
# `lorekeeper/` (the Lorekeeper checkout, see below) - and removed on every exit path. Nothing under
# .env, ~/.aws or the operator's home enters an image.
#
# The Lorekeeper source is the
# checkout the operator runs, resolved in this order and printed with its provenance
# (`build.sh: lorekeeper source: <path> (<provenance>)`): `$AA_LOREKEEPER_SRC`; else the checkout
# `autonomous_agent.toml`'s `lorekeeper_python` belongs to (`<checkout>/.venv/bin/python`, `~`
# expanded, a commented line ignored); else the sibling `../Lorekeeper` found by walking up from this
# file. A source without pyproject.toml and lorekeeper/ is refused with exit 2 before docker is looked
# for. `build.sh --print-source` stops after that line, so the derivation runs without docker. An
# image built from another checkout than the host's server may advertise a different tool set.
#
# The smoke. The suite builds and runs no container, so a build-time defect - a base
# without `dnf`, an interpreter store the run-time user cannot read - is caught here.
# After every `docker build`, `smoke` runs the
# image with exactly the flags `autonomous_agent.containers.container_run_argv` passes (`--read-only`,
# the two tmpfs mounts, `--user 1000:1000`, `--cap-drop ALL`, `--security-opt no-new-privileges`,
# `--pids-limit 512`; keep them in step with that module) and runs the dispatcher's own command -
# `/opt/aa/venv/bin/python -m autonomous_agent.agent_main` (`containers.AGENT_COMMAND`) - with `--help`.
# Never through an entry point: the images declare CMD only, because docker appends a
# `docker run` command to an ENTRYPOINT and replaces only CMD - an entry point would
# receive the dispatcher's whole command as its arguments. For the toolchain image the smoke
# also reads `java -version` (21, the
# gate image's Corretto major) and `mvn -v` (3.9.9, the gate image's Maven) as plain commands, and
# `/opt/node24/bin/node --version` (24, the Node a
# Node corpus runs on, off the image's PATH until the toolchain puts it first at run time) and
# `node --version` (20, what the image's own PATH resolves). The first image that fails names
# itself and the script exits 1. The smoke also sends initialize,
# initialized and tools/list to the in-image Lorekeeper server, the way the roles spawn it
# (`/usr/bin/python3.12 -m lorekeeper.cli serve`, `containers.CONTAINER_LOREKEEPER_PYTHON`; no store
# configured, so it warns and answers over an empty store), and fails the image
# when a name in `required_tools` (= `LOREKEEPER_READ_TOOLS`, pinned by
# tests/unit/test_space_blast_radius.py) is not advertised.
# The registry. Every image is pushed to the deployment's own ECR registry after its smoke, as
# `<registry>/<prefix>/<local name>`, and a child is built on the pushed parent, named there by its
# Dockerfile (`ARG AA_REGISTRY`): no parent can resolve to another registry. The registry is
# `AA_IMAGE_REGISTRY`, else `[harness.images] registry`, else `[agentcore.deploy] account` and
# `region` of the operator's file (`extensions.agentcore.image_registry`); with none configured the
# script stops before anything is built. The local names stay, so containers start by them.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
base_image="aa-base:2026-09"
business_image="${AA_ROLE_IMAGE_BUSINESS:-aa-business:2026-09}"
architect_image="${AA_ROLE_IMAGE_ARCHITECT_DESIGN:-aa-architect:2026-09}"
developer_image="${AA_ROLE_IMAGE_DEVELOPER:-aa-developer:2026-09}"

print_source=0
args=()
for arg in "$@"; do
    if [ "$arg" = "--print-source" ]; then print_source=1; else args+=("$arg"); fi
done

find_lorekeeper() {
    local dir="$1"
    while [ "$dir" != "/" ]; do
        if [ -f "$dir/../Lorekeeper/pyproject.toml" ]; then
            (cd "$dir/../Lorekeeper" && pwd)
            return 0
        fi
        dir="$(dirname "$dir")"
    done
    return 1
}

# Prints "<path><TAB><provenance>" - env, toml, sibling, in that order - or nothing at all.
lorekeeper_source() {
    if [ -n "${AA_LOREKEEPER_SRC:-}" ]; then
        printf '%s\t%s\n' "$AA_LOREKEEPER_SRC" "AA_LOREKEEPER_SRC"
        return 0
    fi
    local toml="$repo/autonomous_agent.toml" python="" checkout=""
    if [ -f "$toml" ]; then
        python="$(sed -n -E 's/^[[:space:]]*lorekeeper_python[[:space:]]*=[[:space:]]*"([^"]*)".*$/\1/p' "$toml" | tail -n 1)"
    fi
    if [ -n "$python" ]; then
        case "$python" in "~" | "~/"*) python="${HOME}${python#\~}" ;; esac
        checkout="$(cd "$(dirname "$python")/../.." 2>/dev/null && pwd)" \
            || checkout="$(dirname "$(dirname "$(dirname "$python")")")"
        printf '%s\t%s\n' "$checkout" "autonomous_agent.toml lorekeeper_python"
        return 0
    fi
    local sibling
    sibling="$(find_lorekeeper "$here" || true)"
    if [ -n "$sibling" ]; then
        printf '%s\t%s\n' "$sibling" "sibling checkout"
    fi
}

source_line="$(lorekeeper_source)"
lorekeeper_src="${source_line%%$'\t'*}"
provenance="${source_line#*$'\t'}"
if [ -z "$lorekeeper_src" ]; then
    echo "build.sh: no Lorekeeper checkout: autonomous_agent.toml names no lorekeeper_python and none sits beside this repository (set AA_LOREKEEPER_SRC=<checkout>)" >&2
    exit 2
fi
if [ ! -f "$lorekeeper_src/pyproject.toml" ] || [ ! -d "$lorekeeper_src/lorekeeper" ]; then
    echo "build.sh: $lorekeeper_src ($provenance) is not a Lorekeeper checkout: it needs pyproject.toml and lorekeeper/ (set AA_LOREKEEPER_SRC=<checkout>)" >&2
    exit 2
fi
echo "build.sh: lorekeeper source: $lorekeeper_src ($provenance)" >&2
if [ "$print_source" = 1 ]; then
    exit 0
fi

# The registry the images are pushed to and the children build on; resolved before anything is
# built, and refused in one line when none is configured.
registry_python="$repo/.venv/bin/python"
[ -x "$registry_python" ] || registry_python="python3"
image_registry() {
    (cd "$repo" && "$registry_python" -m extensions.agentcore.image_registry "$@")
}
registry_base="$(image_registry base)" || exit 2
echo "build.sh: registry: $registry_base" >&2

if ! command -v docker >/dev/null 2>&1; then
    echo "build.sh: docker not found on PATH; install a container runtime first" >&2
    exit 2
fi
image_registry login

context="$(mktemp -d)"
trap 'rm -rf "$context"' EXIT

mkdir -p "$context/lorekeeper" "$context/aa"
cp "$lorekeeper_src/pyproject.toml" "$lorekeeper_src/README.md" "$context/lorekeeper/"
[ -f "$lorekeeper_src/LICENSE" ] && cp "$lorekeeper_src/LICENSE" "$context/lorekeeper/"
tar -C "$lorekeeper_src" --exclude=__pycache__ --exclude='*.pyc' -cf - lorekeeper \
    | tar -xf - -C "$context/lorekeeper"
cp "$repo/pyproject.toml" "$context/aa/"
[ -f "$repo/README.md" ] && cp "$repo/README.md" "$context/aa/"
tar -C "$repo" --exclude=__pycache__ --exclude='*.pyc' -cf - autonomous_agent \
    | tar -xf - -C "$context/aa"

build() {
    local tag="$1" dockerfile="$2"
    cp "$here/$dockerfile" "$context/Dockerfile"
    echo "build.sh: building $tag from $dockerfile (linux/arm64)" >&2
    docker build --platform linux/arm64 -t "$tag" "${extra[@]}" "$context"
}

# A role image: built on the base the registry holds.
build_child() {
    local tag="$1" dockerfile="$2"
    cp "$here/$dockerfile" "$context/Dockerfile"
    echo "build.sh: building $tag from $dockerfile on $registry_base/$base_image (linux/arm64)" >&2
    docker build --platform linux/arm64 --build-arg AA_REGISTRY="$registry_base" -t "$tag" \
        "${extra[@]}" "$context"
}

# Pushes an image under its registry name and pulls it back, so that a child built next is built
# on what the registry holds.
publish() {
    image_registry push "$1"
    image_registry pull "$1"
}

# The dispatcher's hardening, verbatim from `autonomous_agent.containers.container_run_argv`
# (`TMPFS_OPTIONS`, `CONTAINER_USER`, `PIDS_LIMIT`): what every agent container runs under.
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

# The tools the roles are scoped to - `autonomous_agent.grounding.lorekeeper.LOREKEEPER_READ_TOOLS`,
# name for name (tests/unit/test_space_blast_radius.py fails when the two drift) - handed to
# `autonomous_agent.harness.arm_store_probe --smoke-image --require`, so the smoke and the pre-spend store probe ask
# the server the same thing (its `PROBE_REQUESTS`: initialize, initialized, tools/list).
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

smoke() {
    local tag="$1" toolchain="${2:-}"
    echo "build.sh: smoke $tag - the dispatcher's command as uid 1000 under the dispatcher's flags" >&2
    if ! docker run "${hardening[@]}" "$tag" /opt/aa/venv/bin/python -m autonomous_agent.agent_main --help >/dev/null; then
        echo "build.sh: smoke $tag failed: the dispatcher's command does not start as uid 1000" >&2
        exit 1
    fi
    # The wheel carries the package's runtime data files - the role prompts and
    # the guidance files - only because pyproject.toml declares them; the check names each missing path.
    if ! docker run "${hardening[@]}" "$tag" /opt/aa/venv/bin/python -m autonomous_agent.package_data >/dev/null; then
        echo "build.sh: smoke $tag failed: the package's runtime data files are missing from the image" >&2
        exit 1
    fi
    # The in-image Lorekeeper server advertises every required tool.
    # The check is `autonomous_agent.harness.arm_store_probe --smoke-image`: a request/response
    # handshake (initialize, initialized, tools/list) that keeps stdin open until the tools/list
    # result is read, with one retry - a `printf … |` pipe would close stdin before
    # the server could answer. The module prints the
    # smoke lines itself (the count, or the missing names with the source and the remedy).
    local probe_python="$repo/.venv/bin/python"
    [ -x "$probe_python" ] || probe_python="python3"
    if ! (cd "$repo" && "$probe_python" -m autonomous_agent.harness.arm_store_probe --smoke-image "$tag" \
            --require "${required_tools[@]}" --source "$lorekeeper_src" --provenance "$provenance"); then
        exit 1
    fi
    if [ "$toolchain" = "java" ]; then
        local java_out mvn_out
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
        # Node 24 at /opt/node24 serves a
        # Node corpus - the toolchain puts it first on the session PATH at run time - while the image's
        # own PATH keeps Node 20; both majors are read so neither can silently replace the other.
        local node24_out node_out
        if ! node24_out="$(docker run "${hardening[@]}" "$tag" /opt/node24/bin/node --version 2>&1)"; then
            echo "build.sh: smoke $tag failed: /opt/node24/bin/node --version: $node24_out" >&2
            exit 1
        fi
        case "$node24_out" in
            'v24.'*) ;;
            *) echo "build.sh: smoke $tag failed: /opt/node24 is not Node 24: $node24_out" >&2; exit 1 ;;
        esac
        if ! node_out="$(docker run "${hardening[@]}" "$tag" node --version 2>&1)"; then
            echo "build.sh: smoke $tag failed: node --version: $node_out" >&2
            exit 1
        fi
        case "$node_out" in
            'v20.'*) ;;
            *) echo "build.sh: smoke $tag failed: node on the image's PATH is not Node 20: $node_out" >&2; exit 1 ;;
        esac
        # The toolchain
        # image compiles and loads a minimal native Node module under the dispatcher's flags - the
        # AgentCore orchestrator is a layer on this image and runs the Node gate in-process, so the gate
        # can make the installs the arm image can (`node_gate.NATIVE_BUILD_PACKAGES`).
        if ! docker run -i "${hardening[@]}" "$tag" sh -s < "$repo/autonomous_agent/harness/native_module_smoke.sh" >&2; then
            echo "build.sh: smoke $tag failed: native_module_smoke.sh (a minimal native module does not build)" >&2
            exit 1
        fi
    fi
    echo "build.sh: smoke $tag ok" >&2
}

extra=("${args[@]+"${args[@]}"}")
build "$base_image" base.Dockerfile
smoke "$base_image"
publish "$base_image"
build_child "$business_image" business.Dockerfile
smoke "$business_image"
publish "$business_image"
build_child "$architect_image" architect.Dockerfile
smoke "$architect_image"
publish "$architect_image"
build_child "$developer_image" developer.Dockerfile
smoke "$developer_image" java
publish "$developer_image"
echo "build.sh: built and smoked $base_image $business_image $architect_image $developer_image" >&2
