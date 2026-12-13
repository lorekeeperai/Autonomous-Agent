# syntax=docker/dockerfile:1
# The orchestrator runtime's AgentCore image: the AgentCore layer on `aa-developer:2026-09`
# (`constants.PARENT_IMAGES`) - Corretto 21, Maven 3.9.9 and git for the gate and the corpus, plus
# this package and the harness, because the orchestrator session runs `cli.run_pipeline` or
# the harness entry and the local Maven gate itself. Built by `build.sh` next to this
# file and tagged `aa-agentcore-orchestrator:<YYYY-MM>-<git short sha>` plus `:latest`
# (`constants.IMAGE_NAMES`).
#
# Two stages. A child layer cannot shrink its parent: a `dnf remove` in a layer on `aa-developer`
# frees nothing, the removed files stay in the parent's layers below. So the layer is built on the
# parent as `layer`, then copied whole into `scratch` - one layer, the parent's `ENV`, `WORKDIR`
# and `USER` restated because `scratch` inherits none of them - and `ARG REMOVE_PACKAGES`
# (`--build-arg REMOVE_PACKAGES="<dnf packages>"`) is the lever `build.sh` names when the squashed
# image is not under `constants.IMAGE_SIZE_LIMIT_BYTES`. Its default removes Go
# (`golang golang-bin golang-src`, 174 MB): with Node 24 and the native-module compilers the
# squashed image is over the cap otherwise, `deploy update` passes no build argument, so only a
# default is reproducible, and an AgentCore session runs no Go service.
#
# The layer: this repository re-installed into the parent's `/opt/aa/venv` from the build context
# (`aa/`: pyproject.toml, README.md, autonomous_agent/, extensions/), so
# `extensions` and the harness are in the wheel whatever the parent's build date, plus
# `bedrock-agentcore` (the runtime SDK the server is built on), `aws-opentelemetry-distro` (the
# `opentelemetry-instrument` the command starts under) and `defusedxml` - the gate's surefire
# reader (`autonomous_agent/harness/maven.py`) imports it unconditionally, and this is the one image that runs the
# gate. The import check runs as uid 1000, the user the session runs as, and covers the harness
# entry the session runs (`autonomous_agent.harness.arm_run`) as well as the server, so a build cannot
# succeed with an image its own user cannot start. After the wheel, every extra distribution the
# build script staged under `extras/<name>/` (`build.sh --extra-dist <dir>`) is installed with
# `--no-deps`; `extras/` is empty otherwise and the step installs nothing. The restated `ENV` below is the parent's,
# key for key and value for value (autonomous_agent/images/base.Dockerfile + developer.Dockerfile;
# the suite compares them).
#
# The command is a JSON CMD and never an entry point: the platform starts the image's command as
# is. Keep the literal equal to `constants.SERVER_COMMANDS["orchestrator"]` - the suite pins the
# equality (tests/unit/test_agentcore_images.py). No credential, no operator path and no dotenv
# file enters the image: Bedrock and the store are reached through the runtime's execution role,
# the operator's configuration through the read-only `/mnt/aa-config` mount.
# The parent is named by the registry it is pulled from: `AA_REGISTRY` is
# `<account-id>.dkr.ecr.<region>.amazonaws.com/<prefix>`, passed by the build script. It has no
# default, so a build without it fails instead of resolving the name elsewhere.
ARG AA_REGISTRY
FROM ${AA_REGISTRY}/aa-developer:2026-09 AS layer
ARG REMOVE_PACKAGES="golang golang-bin golang-src"

USER root
COPY aa/ /opt/src/aa/
RUN uv pip install --python /opt/aa/venv/bin/python --no-cache /opt/src/aa \
        bedrock-agentcore aws-opentelemetry-distro defusedxml \
    && rm -rf /opt/src/aa /opt/uv/cache \
    && test -x /opt/aa/venv/bin/opentelemetry-instrument
COPY extras/ /opt/src/extras/
RUN for d in /opt/src/extras/*/; do \
        if [ -f "$d/pyproject.toml" ]; then \
            uv pip install --python /opt/aa/venv/bin/python --no-cache --no-deps "$d" || exit 1; \
        fi; \
    done; \
    rm -rf /opt/src/extras /opt/uv/cache
RUN if [ -n "$REMOVE_PACKAGES" ]; then dnf -y remove $REMOVE_PACKAGES; fi \
    && dnf clean all \
    && rm -rf /var/cache/dnf

# As uid 1000: the server, the harness entry the session runs and the product import for the user
# that runs them.
USER agent
RUN /opt/aa/venv/bin/python -c "import extensions.agentcore.orchestrator_server, autonomous_agent.harness.arm_run, autonomous_agent.cli"

FROM scratch
COPY --from=layer / /
LABEL aa.runtime="orchestrator"
# /opt/node24 is deliberately not on PATH: the toolchain decides at run time (arm_container.container_path, agent_main's session PATH).
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_CACHE_DIR=/opt/uv/cache \
    HOME=/home/agent \
    LANG=C.UTF-8 \
    LOREKEEPER_PYTHON=/usr/bin/python3.12 \
    MAVEN_CONFIG=/home/agent/.m2 \
    JAVA_HOME=/usr/lib/jvm/java-21-amazon-corretto \
    MAVEN_HOME=/opt/maven \
    PATH=/opt/aa/venv/bin:/home/agent/.local/bin:/opt/maven/bin:/usr/local/go/bin:/usr/local/bin:/usr/bin:/bin
WORKDIR /workspace
EXPOSE 8080
USER agent
CMD ["/opt/aa/venv/bin/opentelemetry-instrument", "/opt/aa/venv/bin/python", "-m", "extensions.agentcore.orchestrator_server"]
