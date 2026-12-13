# syntax=docker/dockerfile:1
# The Architect runtime's AgentCore image: one layer on `aa-architect:2026-09`
# (`constants.PARENT_IMAGES`), built by `build.sh` next to this file and tagged
# `aa-agentcore-architect:<YYYY-MM>-<git short sha>` plus `:latest` (`constants.IMAGE_NAMES`). The
# Architect's researchers run in this image too (`Settings.role_image`).
#
# The layer: this repository re-installed into the parent's `/opt/aa/venv` from the build context
# (`aa/`: pyproject.toml, README.md, autonomous_agent/, extensions/), so
# `extensions` is in the wheel whatever the parent's build date - plus
# `bedrock-agentcore` (the runtime SDK the server is built on) and `aws-opentelemetry-distro` (the
# `opentelemetry-instrument` the command starts under). The import check runs as uid 1000, the
# user the session runs as, so a build cannot succeed with an image its own user cannot start.
# One stage: an authority image carries no toolchain to slim, and a child layer cannot shrink its
# parent anyway.
#
# The command is a JSON CMD and never an entry point: the platform starts the image's command as
# is. Keep the literal equal to `constants.SERVER_COMMANDS["architect"]` - the suite pins the
# equality (tests/unit/test_agentcore_images.py). No credential, no operator path and no dotenv
# file enters the image: Bedrock and the store are reached through the runtime's execution role.
# The parent is named by the registry it is pulled from: `AA_REGISTRY` is
# `<account-id>.dkr.ecr.<region>.amazonaws.com/<prefix>`, passed by the build script. It has no
# default, so a build without it fails instead of resolving the name elsewhere.
ARG AA_REGISTRY
FROM ${AA_REGISTRY}/aa-architect:2026-09
LABEL aa.runtime="architect"

USER root
COPY aa/ /opt/src/aa/
RUN uv pip install --python /opt/aa/venv/bin/python --no-cache /opt/src/aa \
        bedrock-agentcore aws-opentelemetry-distro \
    && rm -rf /opt/src/aa /opt/uv/cache \
    && test -x /opt/aa/venv/bin/opentelemetry-instrument \
    && /opt/aa/venv/bin/python -c "import autonomous_agent.agent_main"

# As uid 1000: the server module and the product it wraps import for the user that runs them.
USER agent
RUN /opt/aa/venv/bin/python -c "import extensions.agentcore.agent_server, autonomous_agent.agent_main"

EXPOSE 8080
CMD ["/opt/aa/venv/bin/opentelemetry-instrument", "/opt/aa/venv/bin/python", "-m", "extensions.agentcore.agent_server"]
