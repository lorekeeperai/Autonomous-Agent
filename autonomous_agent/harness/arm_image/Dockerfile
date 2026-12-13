# syntax=docker/dockerfile:1
# The one image the contained benchmark arms run in. Built by `build.sh` next to this file - never by
# the test suite - and selected by `AA_ARM_IMAGE` (default `aa-arm:2026-09`,
# `autonomous_agent.harness.arm_container.DEFAULT_ARM_IMAGE`); `AA_SANDBOX_IMAGE` may point at the same image.
#
# What the layout must agree with: `autonomous_agent/harness/arm_container.py` *builds* the arm's environment from
# constants rather than inheriting it, so `CONTAINER_HOME` (/home/agent), `CONTAINER_JAVA_HOME`
# (/usr/lib/jvm/java-21-amazon-corretto), `CONTAINER_PATH` (Maven at /opt/maven, Go at /usr/local/go,
# Node and the CLI under /usr/local) and `CONTAINER_WORKSPACE` (/workspace) are pinned here and read
# back by the suite. Amazon Linux 2023 on linux/arm64: the same base as the
# host, Corretto 21 and Maven 3.9.9 as `autonomous_agent.harness.maven.MAVEN_IMAGE` (docs/gotchas.md, Sandbox).
# Node 24 sits side by side at /opt/node24 and is on no ENV line:
# `autonomous_agent.harness.arm_container.container_path("node")` puts /opt/node24/bin first for a Node corpus
# only, so a Maven run's container never sees it.
#
# The build context is staged by build.sh: this Dockerfile plus `lorekeeper/` - a copy of the sibling
# Lorekeeper checkout's pyproject.toml, README.md, LICENSE and package - so `docker build` on this
# directory alone fails at the COPY below by design.
FROM public.ecr.aws/amazonlinux/amazonlinux:2023

# Pinned downloads. Node 20 is the CLI's supported major; Node 24 is the 24.x LTS a Node corpus's
# `.nvmrc` names, installed side by side at /opt/node24; Maven matches MAVEN_IMAGE; the Claude Code
# CLI pin follows `arm_provider.MIN_CLI_FOR_DEFAULT_MODEL`, the oldest CLI that accepts the arms'
# default model.
ARG NODE_VERSION=20.20.2
ARG NODE24_VERSION=24.22.2
ARG MAVEN_VERSION=3.9.9
ARG CLAUDE_CODE_VERSION=2.1.322

# One layer, every package named once. Python is 3.12, not the base image's 3.9: the Lorekeeper
# package depends on `mcp>=2.0`, which needs 3.10+ (its README says 3.11+). `/usr/local/bin` precedes
# `/usr/bin` on CONTAINER_PATH, so `python3` resolves to 3.12 for the arm while dnf's own
# `/usr/bin/python3` (3.9) is untouched. Go comes from the distribution; `/usr/local/go` is the
# path CONTAINER_PATH names, linked to where the package puts it. `python3 make gcc-c++` are
# node-gyp's toolchain for the native modules a Node corpus compiles at install (e.g.
# `node-rdkafka`); `python3` is dnf's own interpreter and stays at /usr/bin. `which`: node-rdkafka's
# librdkafka configure (`mklove`) calls `which install`, so an arm without it cannot build the
# module; the AgentCore arm layer removes only `REMOVE_PACKAGES` and inherits it.
# `procps-ng` (`ps`, `pgrep`, `free`): the process checks an arm runs, also inherited by the
# AgentCore arm layer (`FROM aa-arm`).
RUN dnf -y install \
        git \
        java-21-amazon-corretto-devel \
        python3.12 \
        python3.12-pip \
        python3 \
        make \
        gcc-c++ \
        golang \
        bubblewrap \
        socat \
        tar \
        gzip \
        xz \
        shadow-utils \
        which \
        procps-ng \
    && dnf clean all \
    && rm -rf /var/cache/dnf \
    && test -x /usr/lib/jvm/java-21-amazon-corretto/bin/javac \
    && ln -s /usr/lib/golang /usr/local/go \
    && ln -s /usr/bin/python3.12 /usr/local/bin/python3 \
    && ln -s /usr/bin/pip3.12 /usr/local/bin/pip3 \
    && /usr/local/go/bin/go version \
    && bwrap --version \
    && socat -V >/dev/null

# Node 20 from the official arm64 tarball into /usr/local, checksum-verified against the release's
# SHASUMS256.txt; then the Claude Code CLI, globally, so `claude` is /usr/local/bin/claude.
RUN curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-arm64.tar.xz" \
        -o /tmp/node.tar.xz \
    && curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/SHASUMS256.txt" -o /tmp/SHASUMS256.txt \
    && grep " node-v${NODE_VERSION}-linux-arm64.tar.xz\$" /tmp/SHASUMS256.txt \
        | sed 's#  node-.*#  /tmp/node.tar.xz#' | sha256sum -c - \
    && tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1 --no-same-owner \
    && rm -f /tmp/node.tar.xz /tmp/SHASUMS256.txt \
        /usr/local/CHANGELOG.md /usr/local/LICENSE /usr/local/README.md \
    && node --version | grep -q '^v20\.' \
    && npm install -g "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" \
    && npm cache clean --force \
    && claude --version

# Node 24 side by side at /opt/node24: the same
# official arm64 tarball and SHASUMS256.txt verification as Node 20 above, on no ENV line -
# `autonomous_agent.harness.arm_container.container_path("node")` puts /opt/node24/bin first for a Node corpus
# only, and Claude Code (Node 18+) then runs on it; build.sh smokes `claude --version` under both.
RUN curl -fsSL "https://nodejs.org/dist/v${NODE24_VERSION}/node-v${NODE24_VERSION}-linux-arm64.tar.xz" \
        -o /tmp/node.tar.xz \
    && curl -fsSL "https://nodejs.org/dist/v${NODE24_VERSION}/SHASUMS256.txt" -o /tmp/SHASUMS256.txt \
    && grep " node-v${NODE24_VERSION}-linux-arm64.tar.xz\$" /tmp/SHASUMS256.txt \
        | sed 's#  node-.*#  /tmp/node.tar.xz#' | sha256sum -c - \
    && mkdir -p /opt/node24 \
    && tar -xJf /tmp/node.tar.xz -C /opt/node24 --strip-components=1 --no-same-owner \
    && rm -f /tmp/node.tar.xz /tmp/SHASUMS256.txt \
        /opt/node24/CHANGELOG.md /opt/node24/LICENSE /opt/node24/README.md \
    && /opt/node24/bin/node --version | grep -q '^v24\.'

# `yarn` beside Node 24: the same shim as the Developer image's
# (`autonomous_agent/images/developer.Dockerfile`), for the arms and the AgentCore arm layer.
# The shim is the Node gate's own command, `corepack yarn` - never `corepack enable`, which
# writes into the read-only image - with `COREPACK_HOME` under the npm cache when that is writable,
# else under /tmp, and a home under the same directory when the image's is read-only (yarn keeps its
# cache and global folder there). A repository that vendors its yarn (`.yarnrc.yml` `yarnPath`) runs
# that file with `node`, as the gate does. /opt/node24/bin is on the PATH exactly when the toolchain is
# Node, so no Maven run sees it. One single-quoted `printf` argument per line: no build-context file.
RUN printf '%s\n' \
        '#!/bin/sh' \
        '# yarn where Node work runs (AA-628): corepack yarn, as the gate runs it, with a writable home;' \
        '# a repository that vendors its release (.yarnrc.yml yarnPath) runs that file.' \
        'base="${npm_config_cache:-${HOME:-/nonexistent}/.npm}"' \
        'mkdir -p "$base/_corepack" 2>/dev/null && [ -w "$base/_corepack" ] || base="${TMPDIR:-/tmp}/aa-yarn"' \
        'mkdir -p "$base/_corepack" || exit 1' \
        '[ -n "${HOME:-}" ] && [ -w "$HOME" ] || { mkdir -p "$base/_home" && export HOME="$base/_home"; }' \
        'export COREPACK_HOME="${COREPACK_HOME:-$base/_corepack}"' \
        'export COREPACK_DEFAULT_TO_LATEST="${COREPACK_DEFAULT_TO_LATEST:-0}" COREPACK_ENABLE_DOWNLOAD_PROMPT=0' \
        'dir="$PWD"' \
        'while [ -n "$dir" ]; do' \
        '  if [ -f "$dir/.yarnrc.yml" ]; then' \
        '    rel="$(sed -n "s/^[[:space:]]*yarnPath[[:space:]]*:[[:space:]]*//p" "$dir/.yarnrc.yml" | sed -n 1p | tr -d "\"\047" | sed "s/[[:space:]]*#.*$//; s/[[:space:]]*$//")"' \
        '    if [ -n "$rel" ] && [ -f "$dir/$rel" ]; then exec node "$dir/$rel" "$@"; fi' \
        '    break' \
        '  fi' \
        '  [ "$dir" = / ] && break' \
        '  dir="$(dirname "$dir")"' \
        'done' \
        'exec corepack yarn "$@"' \
        > /opt/node24/bin/yarn \
    && chmod 0755 /opt/node24/bin/yarn \
    && sh -n /opt/node24/bin/yarn

# Maven 3.9 at /opt/maven, checksum-verified against the published .sha512 (sources below).
# Maven Central first (it serves every release with its .sha512), the Apache archive as the
# fallback; the checksum is verified whichever host answered.
RUN (curl -fsSL "https://repo.maven.apache.org/maven2/org/apache/maven/apache-maven/${MAVEN_VERSION}/apache-maven-${MAVEN_VERSION}-bin.tar.gz" -o /tmp/maven.tar.gz \
        || curl -fsSL "https://archive.apache.org/dist/maven/maven-3/${MAVEN_VERSION}/binaries/apache-maven-${MAVEN_VERSION}-bin.tar.gz" -o /tmp/maven.tar.gz) \
    && (curl -fsSL "https://repo.maven.apache.org/maven2/org/apache/maven/apache-maven/${MAVEN_VERSION}/apache-maven-${MAVEN_VERSION}-bin.tar.gz.sha512" -o /tmp/maven.sha512 \
        || curl -fsSL "https://archive.apache.org/dist/maven/maven-3/${MAVEN_VERSION}/binaries/apache-maven-${MAVEN_VERSION}-bin.tar.gz.sha512" -o /tmp/maven.sha512) \
    && echo "$(cat /tmp/maven.sha512)  /tmp/maven.tar.gz" | sha512sum -c - \
    && mkdir -p /opt/maven \
    && tar -xzf /tmp/maven.tar.gz -C /opt/maven --strip-components=1 --no-same-owner \
    && rm -f /tmp/maven.tar.gz /tmp/maven.sha512 \
    && JAVA_HOME=/usr/lib/jvm/java-21-amazon-corretto /opt/maven/bin/mvn -v

# The Lorekeeper package, so arm B spawns its MCP server inside the container
# (`python3 -m lorekeeper.cli serve`, as this repository's .mcp.json does). Copied in by build.sh from
# the sibling checkout; installed non-editable and the source removed, so the image carries the
# package and nothing of the checkout's layout.
COPY lorekeeper/ /opt/src/lorekeeper/
RUN python3.12 -m pip install --no-cache-dir /opt/src/lorekeeper \
    && rm -rf /opt/src \
    && python3 -c "import lorekeeper.cli" \
    && test -x /usr/local/bin/lorekeeper

# `uv`, so the `aws-mcp` server the harness grants (`uvx mcp-proxy-for-aws-cli`) can start in the
# container: without `uvx` in the image the server fails with ENOENT.
RUN python3.12 -m pip install --no-cache-dir uv \
    && test -x /usr/local/bin/uvx

# The unprivileged user the harness runs as (`--user 1000:1000`), and every directory a mount or a
# tmpfs lands on, pre-created and owned: the root filesystem is read-only at run time
# (`container_run_argv`), so nothing can create them then.
RUN useradd -u 1000 -m -d /home/agent -s /bin/bash agent \
    && mkdir -p /workspace /etc/arm \
        /home/agent/.local/bin /home/agent/.m2 /home/agent/.npm /home/agent/.cache \
        /home/agent/claude-config /home/agent/go/pkg/mod \
    && chown -R agent:agent /workspace /home/agent

# The environment the image ends with is the one `container_env` hands in (HOME, PATH, LANG,
# JAVA_HOME); MAVEN_HOME is the image's own.
ENV HOME=/home/agent \
    JAVA_HOME=/usr/lib/jvm/java-21-amazon-corretto \
    MAVEN_HOME=/opt/maven \
    LANG=C.UTF-8 \
    PATH=/home/agent/.local/bin:/opt/maven/bin:/usr/local/go/bin:/usr/local/bin:/usr/bin:/bin
WORKDIR /workspace
USER agent
CMD ["bash"]
