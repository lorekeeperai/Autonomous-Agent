# syntax=docker/dockerfile:1
# The Developer's image - the single Developer,
# every fan-out child,
# the integration pass (`developer[integration]`) and the test preflight (`developer[test_preflight]`):
# the base plus the toolchain the pinned corpora build
# with, as in the arm image (`autonomous_agent/harness/arm_image/Dockerfile`): Corretto 21, Maven 3.9.9
# (`autonomous_agent.harness.maven.MAVEN_IMAGE`'s version), Node 20, and `MAVEN_CONFIG` so a
# mounted `/home/agent/.m2` (`containers.CONTAINER_M2`, the seeded repository) is the local repository
# Maven reads. Tag `aa-developer:2026-09`. `/workspace` is mounted read-write at run time; the Developers'
# `mvn` calls run one at a time per run under `/workspace/.aa-build.lock`.
# Node 24 also sits at /opt/node24, off the image's PATH - see its block below.
# Command: the base's CMD, `python -m autonomous_agent.agent_main --agent-dir /agent` - no ENTRYPOINT
# anywhere in these images: the dispatcher sends the whole command to `docker run`.
# The parent is named by the registry it is pulled from: `AA_REGISTRY` is
# `<account-id>.dkr.ecr.<region>.amazonaws.com/<prefix>`, passed by the build script. It has no
# default, so a build without it fails instead of resolving the name elsewhere.
ARG AA_REGISTRY
FROM ${AA_REGISTRY}/aa-base:2026-09

ARG NODE_VERSION=20.20.2
ARG NODE24_VERSION=24.22.2
ARG MAVEN_VERSION=3.9.9

USER root
RUN dnf -y install java-21-amazon-corretto-devel golang python3 make gcc-c++ \
    && dnf clean all && rm -rf /var/cache/dnf \
    && test -x /usr/lib/jvm/java-21-amazon-corretto/bin/javac \
    && ln -s /usr/lib/golang /usr/local/go

RUN curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-arm64.tar.xz" \
        -o /tmp/node.tar.xz \
    && curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/SHASUMS256.txt" -o /tmp/SHASUMS256.txt \
    && grep " node-v${NODE_VERSION}-linux-arm64.tar.xz\$" /tmp/SHASUMS256.txt \
        | sed 's#  node-.*#  /tmp/node.tar.xz#' | sha256sum -c - \
    && tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1 --no-same-owner \
    && rm -f /tmp/node.tar.xz /tmp/SHASUMS256.txt \
        /usr/local/CHANGELOG.md /usr/local/LICENSE /usr/local/README.md \
    && node --version | grep -q '^v20\.'

# Node 24:
# the Node a Node corpus builds and tests with (every Mojaloop pin's `.nvmrc` is 24.x), side by side at
# /opt/node24 - the Node 20 block's shape, version and destination apart. Deliberately off the image's
# PATH, which keeps Node 20 so every Maven run's image is byte-for-byte in behaviour: `agent_main`
# puts /opt/node24/bin first on the session's shell PATH when `Settings.toolchain` is node, and
# `arm_container.container_path` does the same for the arms. `python3 make gcc-c++` on the dnf line
# above are what node-gyp needs to compile native modules (node-rdkafka) at install time.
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

# `yarn` beside Node 24: without it a session has no `yarn`
# (`yarn: command not found`) and would install a yarn repository with npm, another resolver than the gate's.
# The shim is the Node gate's own command, `corepack yarn` - never `corepack enable`, which
# writes into the read-only image - with `COREPACK_HOME` under the npm cache when that is writable,
# else under /tmp, and a home under the same directory when the image's is read-only (yarn keeps its
# cache and global folder there). A repository that vendors its yarn (`.yarnrc.yml` `yarnPath`) runs
# that file with `node`, as the gate does. /opt/node24/bin is on the PATH exactly when the toolchain is
# Node, so no Maven run sees it. One single-quoted `printf` argument per line: no build-context file,
# and `tests/unit/test_aa628_yarn_shim.py` reads the text back, runs it, and pins both images equal.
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

# Maven Central first (it serves every release with its .sha512), the Apache
# archive as the fallback - dlcdn redirects a
# superseded release back to the archive; the checksum is verified whichever host answered.
RUN (curl -fsSL "https://repo.maven.apache.org/maven2/org/apache/maven/apache-maven/${MAVEN_VERSION}/apache-maven-${MAVEN_VERSION}-bin.tar.gz" -o /tmp/maven.tar.gz \
        || curl -fsSL "https://archive.apache.org/dist/maven/maven-3/${MAVEN_VERSION}/binaries/apache-maven-${MAVEN_VERSION}-bin.tar.gz" -o /tmp/maven.tar.gz) \
    && (curl -fsSL "https://repo.maven.apache.org/maven2/org/apache/maven/apache-maven/${MAVEN_VERSION}/apache-maven-${MAVEN_VERSION}-bin.tar.gz.sha512" -o /tmp/maven.sha512 \
        || curl -fsSL "https://archive.apache.org/dist/maven/maven-3/${MAVEN_VERSION}/binaries/apache-maven-${MAVEN_VERSION}-bin.tar.gz.sha512" -o /tmp/maven.sha512) \
    && echo "$(cat /tmp/maven.sha512)  /tmp/maven.tar.gz" | sha512sum -c - \
    && mkdir -p /opt/maven \
    && tar -xzf /tmp/maven.tar.gz -C /opt/maven --strip-components=1 --no-same-owner \
    && rm -f /tmp/maven.tar.gz /tmp/maven.sha512 \
    && JAVA_HOME=/usr/lib/jvm/java-21-amazon-corretto /opt/maven/bin/mvn -v \
    && mkdir -p /home/agent/.m2 /home/agent/.npm /home/agent/go/pkg/mod \
    && chown -R agent:agent /home/agent

ENV MAVEN_CONFIG=/home/agent/.m2 \
    JAVA_HOME=/usr/lib/jvm/java-21-amazon-corretto \
    MAVEN_HOME=/opt/maven \
    PATH=/opt/aa/venv/bin:/home/agent/.local/bin:/opt/maven/bin:/usr/local/go/bin:/usr/local/bin:/usr/bin:/bin
LABEL aa.role="developer"
USER agent
