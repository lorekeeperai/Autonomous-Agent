#!/usr/bin/env bash
# Post-build image cleanup: removes what `build.sh` + `deploy update` leave behind - the superseded
# `aa-agentcore-<runtime>:2026-*` tags (local names and the ECR-named copies `deploy` tags before
# pushing), the dangling layers under them and the build cache older than a day. It refuses to run
# while a harness, a deploy or (under --live-check) an invocation is live.
#
#
#   extensions/agentcore/images/cleanup.sh [--dry-run] [--live-check] --keep <tag> [--keep <tag>…]
#
#   --keep        a stamp (`[agentcore.deploy] image_tag`, e.g. 2026-11-868b1d8) or a full tag never
#                 deleted; repeatable; at least one - the tag just built and every tag `deploy status`
#                 shows live.
#   --dry-run     print the plan and the `docker system df` lines; prune nothing, remove nothing.
#   --live-check  also ask the orchestrator (`python -m extensions.agentcore.client list`, needs the
#                 `lorekeeper` credentials) and refuse when an invocation is accepted/preflight/running.
#                 Off by default: the pid checks below need no credentials.
#
# Refusals (exit 2, one line naming the process): a harness - the module
# `autonomous_agent.harness.arm_run`, the checkout's `local_arm_run.py` or an entry module that wraps
# the harness under the name `abx_benchmark` (`pgrep -f`, each alternative in the bracketed form -
# the script's own shell and its parent are excluded) - a `deploy` in progress
# (`pgrep -f '[e]xtensions.agentcore.deploy'`), a live invocation under --live-check.
#
# Then: `docker system df` (before), `docker image prune -f` (dangling layers only; skipped and said so
# under --dry-run), `docker builder prune -f --filter until=24h` (build cache older than a day; skipped
# and said so under --dry-run - deleted tags otherwise stay on disk as build cache), the Python plan
# (`extensions.agentcore.image_cleanup`: delete / keep / skip per tag; `aa-*:2026-09`,
# `node:24-bookworm`, `:latest`, `<none>` are always skipped), `docker system df` (after). Never
# `docker system prune`: that would take the stopped containers of a killed run and every unused
# volume with it, and the whole build cache including the last day's layers.
#
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
python="$repo/.venv/bin/python"
[ -x "$python" ] || python="python3"

dry_run=0
live_check=0
keeps=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) dry_run=1; shift ;;
        --live-check) live_check=1; shift ;;
        --keep)
            [ $# -ge 2 ] || { echo "cleanup.sh: --keep needs a tag" >&2; exit 2; }
            keeps+=("$2"); shift 2 ;;
        --keep=*) keeps+=("${1#--keep=}"); shift ;;
        -h | --help) sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "cleanup.sh: unknown argument $1" >&2; exit 2 ;;
    esac
done
if [ "${#keeps[@]}" -eq 0 ]; then
    echo "cleanup.sh: at least one --keep <tag> is required (the image_tag just built, plus every tag deploy status shows live)" >&2
    exit 2
fi
if ! command -v docker >/dev/null 2>&1; then
    echo "cleanup.sh: docker not found on PATH" >&2
    exit 2
fi

# A process matching `pattern`, other than this shell and the shell that invoked it (whose command
# line may spell the pattern).
live_pids() {
    local pattern="$1" pid
    for pid in $(pgrep -f "$pattern" 2>/dev/null || true); do
        [ "$pid" = "$$" ] || [ "$pid" = "$PPID" ] || echo "$pid"
    done
}

refuse_if_live() {
    local what="$1" pattern="$2" pids
    pids="$(live_pids "$pattern" | tr '\n' ' ')"
    if [ -n "${pids// /}" ]; then
        echo "cleanup.sh: refused - $what is live (pid ${pids% }); run the cleanup when nothing is live" >&2
        ps -o pid,etime,args -p "${pids// /,}" >&2 2>/dev/null || true
        exit 2
    fi
}

refuse_if_live "a harness (autonomous_agent.harness.arm_run)" \
    '[a]utonomous_agent\.harness\.arm_run |[l]ocal_arm_run\.py |[a]bx_benchmark '
refuse_if_live "a deploy (extensions.agentcore.deploy)" '[e]xtensions.agentcore.deploy'

if [ "$live_check" = 1 ]; then
    listing="$(cd "$repo" && "$python" -m extensions.agentcore.client list 2>&1)" || {
        echo "cleanup.sh: refused - client list failed, cannot prove no invocation is live:" >&2
        printf '%s\n' "$listing" | tail -n 5 >&2
        exit 2
    }
    if printf '%s\n' "$listing" | grep -Eq '"state": "(accepted|preflight|running)"'; then
        echo "cleanup.sh: refused - a live invocation (client list shows accepted/preflight/running); run the cleanup when nothing is live" >&2
        printf '%s\n' "$listing" | grep -E '"(invocation_id|state)":' >&2 || true
        exit 2
    fi
    echo "cleanup.sh: client list shows no live invocation"
fi

echo "cleanup.sh: docker system df (before)"
docker system df

if [ "$dry_run" = 1 ]; then
    echo "cleanup.sh: dry run - docker image prune -f skipped (would remove dangling layers only)"
    dangling="$(docker images -f dangling=true -q | wc -l | tr -d ' ')"
    echo "cleanup.sh: dangling images now: $dangling"
    echo "cleanup.sh: dry run - docker builder prune -f --filter until=24h skipped (would remove build cache older than 24h)"
else
    echo "cleanup.sh: docker image prune -f (dangling layers only)"
    docker image prune -f
    # Deleted tags stay on disk as build cache until the builder is pruned.
    echo "cleanup.sh: docker builder prune -f --filter until=24h (build cache older than 24h)"
    docker builder prune -f --filter until=24h
fi

keep_args=()
for tag in "${keeps[@]}"; do keep_args+=(--keep "$tag"); done
plan_args=("${keep_args[@]}")
[ "$dry_run" = 1 ] && plan_args+=(--dry-run)
echo "cleanup.sh: plan (keep: ${keeps[*]})"
(cd "$repo" && "$python" -m extensions.agentcore.image_cleanup "${plan_args[@]}")

echo "cleanup.sh: docker system df (after)"
docker system df
