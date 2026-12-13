# syntax=docker/dockerfile:1
# The Solutions-Architect's image: the base and
# nothing else - it reads Lorekeeper, dispatches research through the host broker and writes only the
# shared pages. Tag `aa-architect:2026-09`. Its researchers run in this image too (`role_image` folds
# `architect_design[research-<job>.<attempt>]` to its family).
# Command: the base's CMD, `python -m autonomous_agent.agent_main --agent-dir /agent` - no ENTRYPOINT
# anywhere in these images: the dispatcher sends the whole command to `docker run`.
# The parent is named by the registry it is pulled from: `AA_REGISTRY` is
# `<account-id>.dkr.ecr.<region>.amazonaws.com/<prefix>`, passed by the build script. It has no
# default, so a build without it fails instead of resolving the name elsewhere.
ARG AA_REGISTRY
FROM ${AA_REGISTRY}/aa-base:2026-09
LABEL aa.role="architect_design"
