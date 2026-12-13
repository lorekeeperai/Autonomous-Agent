# syntax=docker/dockerfile:1
# The Business Agent's image: the base and nothing
# else - an authority role holds the shared tools and Lorekeeper, no toolchain, and mounts no
# workspace. Tag `aa-business:2026-09` (`autonomous_agent.config.DEFAULT_ROLE_IMAGES`).
# Command: the base's CMD, `python -m autonomous_agent.agent_main --agent-dir /agent` - no ENTRYPOINT
# anywhere in these images: the dispatcher sends the whole command to `docker run`.
# The parent is named by the registry it is pulled from: `AA_REGISTRY` is
# `<account-id>.dkr.ecr.<region>.amazonaws.com/<prefix>`, passed by the build script. It has no
# default, so a build without it fails instead of resolving the name elsewhere.
ARG AA_REGISTRY
FROM ${AA_REGISTRY}/aa-base:2026-09
LABEL aa.role="business"
