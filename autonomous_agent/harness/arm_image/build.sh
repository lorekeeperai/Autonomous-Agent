#!/usr/bin/env bash
# Builds and tags the one image the contained benchmark arms run in.
#
#   autonomous_agent/harness/arm_image/build.sh [extra docker build arguments, e.g. --no-cache]
#
# Tag: ${AA_ARM_IMAGE:-aa-arm:2026-09} - the same resolution `autonomous_agent.harness.arm_container.arm_image`
# makes, so the harness starts exactly what this script built. Platform: linux/arm64 only (a
# multi-arch build is out of scope). Fails fast when docker is absent.
#
# The Lorekeeper package is installed from a checkout, not from a git URL: the checkout is what the
# host's MCP server runs, so arm B's in-container server is the same code. It is resolved exactly as
# `autonomous_agent/images/build.sh` resolves it, and printed with its provenance
# (`build.sh: lorekeeper source: <path> (<provenance>)`): `$AA_LOREKEEPER_SRC`; else the checkout
# `autonomous_agent.toml`'s `lorekeeper_python` belongs to (`<checkout>/.venv/bin/python`, `~`
# expanded, a commented line ignored); else the sibling `../Lorekeeper` found by walking up from this
# file. A source without pyproject.toml and lorekeeper/ is refused with exit 2 before docker is looked
# for; `build.sh --print-source` stops after the line. The pre-spend store probe
# (`autonomous_agent/harness/arm_store_probe.py`) refuses a run whose image advertises fewer tools than the roles
# are scoped to. The build context is staged in a temporary directory (the Dockerfile plus a
# `lorekeeper/` copy of the checkout's pyproject.toml, README.md, LICENSE and package), so nothing
# lands beside the Dockerfile, nothing needs git-ignoring, and the staging is removed on every exit path.
# The registry. The image is pushed to the deployment's own ECR registry after its smoke, as
# `<registry>/<prefix>/<local name>` (`extensions.agentcore.image_registry`: `AA_IMAGE_REGISTRY`, else
# `[harness.images] registry`, else `[agentcore.deploy] account` and `region`); with none configured
# the script stops before anything is built. The local name stays, so the arm starts by it.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
image="${AA_ARM_IMAGE:-aa-arm:2026-09}"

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

cp "$here/Dockerfile" "$context/Dockerfile"
mkdir -p "$context/lorekeeper"
cp "$lorekeeper_src/pyproject.toml" "$lorekeeper_src/README.md" "$context/lorekeeper/"
[ -f "$lorekeeper_src/LICENSE" ] && cp "$lorekeeper_src/LICENSE" "$context/lorekeeper/"
tar -C "$lorekeeper_src" --exclude=__pycache__ --exclude='*.pyc' -cf - lorekeeper \
    | tar -xf - -C "$context/lorekeeper"

echo "build.sh: building $image (linux/arm64); Lorekeeper from $lorekeeper_src ($provenance)" >&2
docker build --platform linux/arm64 -t "$image" "${args[@]+"${args[@]}"}" "$context"

# Smoke, as the arm's uid: the CLI under the
# image's own PATH (Node 20), Node 24 at /opt/node24, and the CLI again under the PATH
# `autonomous_agent.harness.arm_container.container_path("node")` hands a Node corpus. A failure names the
# command and exits 1 before the `built` line, so a half-good image is never reported as built.
smoke() {
    if ! docker run --rm --user 1000:1000 "$image" bash -c "$1"; then
        echo "build.sh: smoke failed in $image: $1" >&2
        exit 1
    fi
}
smoke 'claude --version'
smoke "/opt/node24/bin/node --version | grep '^v24\.'"
smoke 'PATH=/opt/node24/bin:$PATH claude --version'
# `ps` from `procps-ng`, so a child's process check runs.
smoke 'ps --version'
# The image compiles
# and loads a minimal native Node module - the toolchain an install with a native dependency needs
# (`node_gate.NATIVE_BUILD_PACKAGES`), the same check the developer image and the pulled gate image get.
if ! docker run --rm -i --user 1000:1000 "$image" sh -s < "$repo/autonomous_agent/harness/native_module_smoke.sh"; then
    echo "build.sh: smoke failed in $image: native_module_smoke.sh (a minimal native module does not build)" >&2
    exit 1
fi
# Pushes an image under its registry name and pulls it back, so that a child built next is built
# on what the registry holds.
publish() {
    image_registry push "$1"
    image_registry pull "$1"
}
publish "$image"
echo "build.sh: built $image" >&2
