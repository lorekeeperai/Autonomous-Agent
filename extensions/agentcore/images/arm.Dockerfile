# syntax=docker/dockerfile:1
# The arm runtime's AgentCore image: the AgentCore layer on `aa-arm:2026-09`
# (`constants.PARENT_IMAGES`), the image the contained benchmark arms A and B run in. Built by
# `build.sh` next to this file and tagged `aa-agentcore-arm:<YYYY-MM>-<git short sha>` plus
# `:latest` (`constants.IMAGE_NAMES`).
#
# No second Python. The parent is close to the platform's 2 GB image cap, so a uv-made Python 3.14
# venv with this package, `strands` and `boto3` does not fit - and the arm server only has to run
# the argv the harness computed on the orchestrator and wrote to `arm-launch.json`. So the layer
# installs `bedrock-agentcore` (the runtime SDK) and `aws-opentelemetry-distro` (the
# `opentelemetry-instrument` the command starts under) into the image's own Python 3.12 beside
# Lorekeeper's packages, copies `extensions/` - pure Python that parses under 3.12 and imports only
# the stdlib and `bedrock_agentcore`, pinned by the suite - to `/opt/aa/extensions` and puts
# `/opt/aa` on `PYTHONPATH`. The import checks run as uid 1000, the user the session runs as: the
# server module, and Lorekeeper's CLI once more because the two installs share one site-packages
# (a build cannot succeed with an image its user cannot start).
#
# Two stages. A child layer cannot shrink its parent: a `dnf remove` in a layer on `aa-arm` frees
# nothing, the removed files stay in the parent's layers below. So the layer is built on the parent
# as `layer`, then copied whole into `scratch` - one layer, the parent's `ENV`, `WORKDIR` and
# `USER` restated because `scratch` inherits none of them - and `ARG REMOVE_PACKAGES` drops
# `bubblewrap socat` by default: bubblewrap is unusable inside the hardened container and a microVM
# session is no more permissive, socat serves only the inner sandbox. The default also removes Go
# (`golang golang-bin golang-src`, 174 MB): with Node 24 and the native-module compilers the parent
# is over the cap, `deploy update` passes no build argument, and an AgentCore arm runs no Go
# service. `--build-arg REMOVE_PACKAGES="<dnf packages>"` is the lever `build.sh` names when the
# squashed image is not under `constants.IMAGE_SIZE_LIMIT_BYTES`. The restated `ENV` below is the
# parent's, key for key and value for value (autonomous_agent/harness/arm_image/Dockerfile; the suite compares
# them), plus `PYTHONPATH`.
#
# The command is a JSON CMD and never an entry point: the platform starts the image's command as
# is. Keep the literal equal to `constants.SERVER_COMMANDS["arm"]` - the suite pins the equality
# (tests/unit/test_agentcore_images.py). No credential, no operator path and no dotenv file enters
# the image: Bedrock is reached through the runtime's execution role (`CLAUDE_CODE_USE_BEDROCK=1`
# travels in `arm-launch.json`'s allow-listed environment, never a static key).
# The parent is named by the registry it is pulled from: `AA_REGISTRY` is
# `<account-id>.dkr.ecr.<region>.amazonaws.com/<prefix>`, passed by the build script. It has no
# default, so a build without it fails instead of resolving the name elsewhere.
ARG AA_REGISTRY
FROM ${AA_REGISTRY}/aa-arm:2026-09 AS layer
ARG REMOVE_PACKAGES="bubblewrap socat golang golang-bin golang-src"

USER root
RUN python3.12 -m pip install --no-cache-dir bedrock-agentcore aws-opentelemetry-distro \
    && test -x /usr/local/bin/opentelemetry-instrument
COPY aa/extensions/ /opt/aa/extensions/
# `constants` reads its tunables from the project file and the arm server starts its process
# through the launcher - the loader, the launcher (both standard library only, Python 3.12 syntax)
# and the file ride beside `extensions/`, nothing else of the package.
COPY aa/autonomous_agent/__init__.py aa/autonomous_agent/processes.py aa/autonomous_agent/project_config.py aa/autonomous_agent/defaults.toml /opt/aa/autonomous_agent/
ENV PYTHONPATH=/opt/aa
RUN if [ -n "$REMOVE_PACKAGES" ]; then dnf -y remove $REMOVE_PACKAGES; fi \
    && dnf clean all \
    && rm -rf /var/cache/dnf

# As uid 1000, on the image's Python 3.12: the server module, and Lorekeeper's CLI again.
USER agent
RUN /usr/bin/python3.12 -c "import extensions.agentcore.arm_server" \
    && /usr/bin/python3.12 -c "import lorekeeper.cli"

FROM scratch
COPY --from=layer / /
LABEL aa.runtime="arm"
# /opt/node24 is deliberately not on PATH: the toolchain decides at run time (arm_container.container_path, agent_main's session PATH).
ENV HOME=/home/agent \
    JAVA_HOME=/usr/lib/jvm/java-21-amazon-corretto \
    MAVEN_HOME=/opt/maven \
    LANG=C.UTF-8 \
    PATH=/home/agent/.local/bin:/opt/maven/bin:/usr/local/go/bin:/usr/local/bin:/usr/bin:/bin \
    PYTHONPATH=/opt/aa
WORKDIR /workspace
EXPOSE 8080
USER agent
CMD ["/usr/local/bin/opentelemetry-instrument", "/usr/bin/python3.12", "-m", "extensions.agentcore.arm_server"]
