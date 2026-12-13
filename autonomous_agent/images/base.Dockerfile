# syntax=docker/dockerfile:1
# The base every role image is layered on. Built by `build.sh` next to this file - never by the
# test suite - and tagged `aa-base:2026-09` (`autonomous_agent.containers.BASE_IMAGE`).
#
# What the layout must agree with: `autonomous_agent/containers.py` *builds* a container's environment
# from constants rather than inheriting it, so `CONTAINER_HOME` (/home/agent), `AGENT_PYTHON`
# (/opt/aa/venv/bin/python, a uv-made Python 3.14 venv holding this package),
# `CONTAINER_LOREKEEPER_PYTHON` (/usr/bin/python3.12, the in-image Lorekeeper server's interpreter, as
# the arm image does it), `CONTAINER_WORKSPACE` (/workspace), `/agent` and `/shared` are pinned here
# and read back by `tests/unit/test_containers.py`. Amazon Linux 2023 on linux/arm64, the host's base.
#
# The build context is staged by build.sh: this Dockerfile, `aa/` (this repository's pyproject.toml,
# README.md and autonomous_agent/) and `lorekeeper/` (the sibling checkout's
# pyproject.toml, README.md, LICENSE and package), so `docker build` on this directory alone fails at
# the COPYs below by design. No credential, no operator path, no `.env` enters the image.
#
# uv's default interpreter store is `/root/.local/share/uv/python`, and `/root` is mode 0550 - a
# venv whose `home` is there is unreadable by the run-time user `agent` (uid 1000) and dies at
# interpreter start (`Could not find platform independent libraries`, `No module named 'encodings'`)
# while a root-run import check passes. So the interpreter lives under `/opt/uv/python`
# (`UV_PYTHON_INSTALL_DIR`), readable by every user, and the import checks run once more as uid 1000
# after `USER agent`, so a `docker build` cannot succeed with an image its own user cannot start.
# `build.sh` then starts every built image the way the dispatcher does (its smoke).
#
# The wheel carries the product's packages only (`autonomous_agent`, `extensions`); every image
# layered on this one inherits that.
FROM public.ecr.aws/amazonlinux/amazonlinux:2023

ARG PYTHON_VERSION=3.14

# One layer, every package named once. Python 3.12 from dnf is the Lorekeeper server's (its `mcp>=2.0`
# needs 3.10+); this package needs 3.14 (PEP 758 syntax), which uv installs below. `procps-ng` (`ps`,
# `pgrep`, `free`) serves a child's process probe;
# `tests/unit/test_build_hygiene_prompts.py` pins the package in this layer. `which`:
# node-rdkafka's
# librdkafka configure (`mklove`) calls `which install`, and without it every `npm ci` of the Node
# gate running in-process in the orchestrator image fails (`which: command not found`);
# `tests/unit/test_images_carry_which.py` pins it here and in the arm image. `findutils`:
# `find` for the sessions' shells.
RUN dnf -y install \
        git \
        python3.12 \
        python3.12-pip \
        tar \
        gzip \
        xz \
        shadow-utils \
        procps-ng \
        which \
        findutils \
    && dnf clean all \
    && rm -rf /var/cache/dnf

# The Lorekeeper package, so every role's MCP server runs inside its own container
# (`/usr/bin/python3.12 -m lorekeeper.cli serve`, spawned by `grounding/lorekeeper.py` with
# `LOREKEEPER_PYTHON=/usr/bin/python3.12`). Installed non-editable and the source removed.
COPY lorekeeper/ /opt/src/lorekeeper/
RUN python3.12 -m pip install --no-cache-dir /opt/src/lorekeeper \
    && rm -rf /opt/src/lorekeeper \
    && python3.12 -c "import lorekeeper.cli"

# uv, a Python 3.14 venv at /opt/aa/venv and this package in it - the container's command is
# `python -m autonomous_agent.agent_main --agent-dir /agent` (`containers.AGENT_COMMAND`, the CMD at
# the end of this file). The managed interpreter is
# installed under /opt/uv/python, a fixed prefix every user can read (uv's default is the build
# user's home, /root, which uid 1000 cannot enter); the cache sits beside it and is removed.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_CACHE_DIR=/opt/uv/cache
COPY aa/ /opt/src/aa/
RUN python3.12 -m pip install --no-cache-dir uv \
    && uv python install "${PYTHON_VERSION}" \
    && uv venv --python "${PYTHON_VERSION}" /opt/aa/venv \
    && uv pip install --python /opt/aa/venv/bin/python --no-cache /opt/src/aa \
    && rm -rf /opt/src/aa /opt/uv/cache \
    && chmod -R a+rX /opt/uv/python \
    && /opt/aa/venv/bin/python -c "import autonomous_agent.agent_main"

# The unprivileged user the dispatcher runs as (`--user 1000:1000`), and every directory a mount or a
# tmpfs lands on, pre-created and owned: the root filesystem is read-only at run time
# (`container_run_argv`), so nothing can create them then.
RUN useradd -u 1000 -m -d /home/agent -s /bin/bash agent \
    && mkdir -p /workspace /agent /shared /home/agent/.local/bin /home/agent/.cache \
    && chown -R agent:agent /workspace /agent /shared /home/agent

ENV HOME=/home/agent \
    LANG=C.UTF-8 \
    LOREKEEPER_PYTHON=/usr/bin/python3.12 \
    PATH=/opt/aa/venv/bin:/home/agent/.local/bin:/usr/local/bin:/usr/bin:/bin
WORKDIR /workspace
USER agent

# The package and the Lorekeeper server
# import as the user the dispatcher runs the container as, not as root. And
# the wheel carries every data file the
# package reads relative to `__file__` - the role prompts and the guidance files - which it does only
# because `pyproject.toml` declares them as package data; `python -m autonomous_agent.package_data`
# exits 1 naming each missing path, so an image without its data is never tagged.
RUN /opt/aa/venv/bin/python -c "import autonomous_agent.agent_main" \
    && /usr/bin/python3.12 -c "import lorekeeper.cli" \
    && /opt/aa/venv/bin/python -m autonomous_agent.package_data

# The command - as CMD, never as ENTRYPOINT. The dispatcher passes the whole
# `containers.AGENT_COMMAND` to `docker run`; docker replaces CMD with a run command but *appends* it
# to an ENTRYPOINT, so an entry point would run `agent_main` with these five tokens
# as its arguments - `unrecognized arguments: /opt/aa/venv/bin/python -m autonomous_agent.agent_main`,
# exit 2.
# A bare `docker run <image>` still runs the agent; `build.sh` smokes the image with this same command
# plus `--help`. Keep this literal equal to `containers.AGENT_COMMAND` - the suite pins the equality.
CMD ["/opt/aa/venv/bin/python", "-m", "autonomous_agent.agent_main", "--agent-dir", "/agent"]
