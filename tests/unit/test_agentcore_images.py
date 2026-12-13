"""The five
AgentCore images and their `build.sh`, pinned as **text** - no daemon, no build, no network.

Each image is one layer on an existing role or arm image (`constants.PARENT_IMAGES`), starts its
server under `opentelemetry-instrument` (`constants.SERVER_COMMANDS`, the JSON `CMD`, never an
`ENTRYPOINT`), listens on 8080 as uid 1000 and carries no credential and no operator path.
The three heavy images (developer, arm, orchestrator) are two-stage - the layer on the parent, then
`COPY --from=layer / /` into `scratch` with the parent's `ENV`, `WORKDIR` and `USER` restated - so
`ARG REMOVE_PACKAGES` shrinks the image instead of adding a layer; the
arm image runs its server on the image's own Python 3.12, with `extensions/` copied, because
`aa-arm:2026-09` has no room for a second interpreter. `build.sh` names
the five tags, the two parent builders, the smokes and `IMAGE_SIZE_LIMIT_BYTES`; its `--print-plan`
lists tags and parents without docker, which is the only way this suite ever runs it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from autonomous_agent import processes
from extensions.agentcore.constants import (
    IMAGE_NAMES,
    IMAGE_SIZE_LIMIT_BYTES,
    PARENT_IMAGES,
    RUNTIMES,
    SERVER_COMMANDS,
)

ROOT = Path(__file__).resolve().parents[2]
IMAGES_DIR = ROOT / "extensions" / "agentcore" / "images"
BUILD_SH = IMAGES_DIR / "build.sh"
ROLE_IMAGES_DIR = ROOT / "autonomous_agent" / "images"
ARM_DOCKERFILE = ROOT / "autonomous_agent" / "harness" / "arm_image" / "Dockerfile"

TWO_STAGE: tuple[str, ...] = ("developer", "arm", "orchestrator")
SINGLE_STAGE: tuple[str, ...] = ("business", "architect")
#: `ARG REMOVE_PACKAGES` defaults: the arm drops bubblewrap and socat - unusable inside the hardened
#: container - and all three drop Go: with Node 24 and the native-module compilers the squashed
#: developer image would exceed `IMAGE_SIZE_LIMIT_BYTES`, and `deploy update` passes no build argument.
REMOVE_PACKAGES_DEFAULT: dict[str, str] = {
    "developer": "golang golang-bin golang-src",
    "arm": "bubblewrap socat golang golang-bin golang-src",
    "orchestrator": "golang golang-bin golang-src",
}
#: The Dockerfiles each parent image was built from, in layering order: the final `scratch` stage
#: must restate the `ENV` they set, key for key and value for value.
PARENT_DOCKERFILES: dict[str, tuple[Path, ...]] = {
    "developer": (ROLE_IMAGES_DIR / "base.Dockerfile", ROLE_IMAGES_DIR / "developer.Dockerfile"),
    "orchestrator": (ROLE_IMAGES_DIR / "base.Dockerfile", ROLE_IMAGES_DIR / "developer.Dockerfile"),
    "arm": (ARM_DOCKERFILE,),
}
#: What the arm layer adds to the parent's environment and nothing else.
ARM_EXTRA_ENV: dict[str, str] = {"PYTHONPATH": "/opt/aa"}
CREDENTIAL_ENV = re.compile(r"AWS_(ACCESS|SECRET|SESSION)|LOREKEEPER_AWS_")
ARM_IMPORT_CHECK = 'python3.12 -c "import extensions.agentcore.arm_server"'


def _read(path: Path) -> str:
    assert path.is_file(), path
    return path.read_text(encoding="utf-8")


def _instructions(text: str) -> list[tuple[str, str]]:
    """`(INSTRUCTION, arguments)` per Dockerfile instruction: comment lines dropped first (Docker
    allows them inside a continued `RUN`), then backslash continuations joined."""
    kept = [line for line in text.splitlines() if not line.strip().startswith("#")]
    joined = re.sub(r"\\\n\s*", " ", "\n".join(kept))
    out: list[tuple[str, str]] = []
    for line in joined.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        head, _, rest = stripped.partition(" ")
        out.append((head.upper(), rest.strip()))
    return out


def _stages(instructions: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    """The instructions split at every `FROM`, one list per build stage."""
    stages: list[list[tuple[str, str]]] = []
    for instruction in instructions:
        if instruction[0] == "FROM":
            stages.append([])
        if not stages and instruction[0] == "ARG":
            # An argument declared before the first stage names the parent's registry.
            continue
        assert stages, f"{instruction} before the first FROM"
        stages[-1].append(instruction)
    return stages


def _env(instructions: list[tuple[str, str]]) -> dict[str, str]:
    """Every `ENV KEY=VALUE ...` pair, later instructions winning, as the image would see them."""
    env: dict[str, str] = {}
    for name, args in instructions:
        if name != "ENV":
            continue
        for pair in args.split():
            key, _, value = pair.partition("=")
            env[key] = value.strip('"')
    return env


def _parent_env(runtime: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for path in PARENT_DOCKERFILES[runtime]:
        env.update(_env(_instructions(_read(path))))
    return env


def _dockerfile(runtime: str) -> tuple[str, list[tuple[str, str]]]:
    text = _read(IMAGES_DIR / f"{runtime}.Dockerfile")
    return text, _instructions(text)


def _only(instructions: list[tuple[str, str]], name: str) -> str:
    found = [args for head, args in instructions if head == name]
    assert len(found) == 1, f"expected one {name}, found {found}"
    return found[0]


def test_five_dockerfiles_pin_from_user_expose_cmd_and_no_entrypoint() -> None:
    """Per runtime: the first `FROM` is `PARENT_IMAGES[runtime]`, the last `USER` is `agent`, 8080 is
    exposed, the JSON `CMD` is `SERVER_COMMANDS[runtime]` verbatim, no `ENTRYPOINT`, no
    credential `ENV`, no operator path, no dotenv file."""
    assert set(PARENT_IMAGES) == set(RUNTIMES) == set(SERVER_COMMANDS)
    for runtime in RUNTIMES:
        text, instructions = _dockerfile(runtime)
        froms = [args for head, args in instructions if head == "FROM"]
        assert froms, runtime
        assert froms[0].split()[0] == "${AA_REGISTRY}/" + PARENT_IMAGES[runtime], (
            runtime,
            froms[0],
        )
        users = [args for head, args in instructions if head == "USER"]
        assert users and users[-1] == "agent", (runtime, users)
        assert ("EXPOSE", "8080") in instructions, runtime
        cmd = json.loads(_only(instructions, "CMD"))
        assert cmd == list(SERVER_COMMANDS[runtime]), (runtime, cmd)
        assert cmd[0].endswith("/opentelemetry-instrument"), runtime
        assert not any(head == "ENTRYPOINT" for head, _ in instructions), runtime
        for head, args in instructions:
            if head == "ENV":
                assert not CREDENTIAL_ENV.search(args), (runtime, args)
        assert "/home/ec2-user" not in text, runtime
        assert ".env" not in text, runtime
        assert "ENTRYPOINT" not in text, runtime


def test_heavy_images_are_two_stage_with_remove_packages() -> None:
    """developer/arm/orchestrator: `FROM <parent> AS layer`, `ARG REMOVE_PACKAGES` with its default
    and the conditional `dnf -y remove`, then `FROM scratch` + `COPY --from=layer / /` restating the
    parent's `ENV` (read from the parent Dockerfiles), `WORKDIR /workspace`, `USER agent`, `EXPOSE`
    and `CMD`. business/architect are one stage and know nothing of `REMOVE_PACKAGES`."""
    for runtime in TWO_STAGE:
        _, instructions = _dockerfile(runtime)
        stages = _stages(instructions)
        assert len(stages) == 2, (runtime, [s[0] for s in stages])
        layer, final = stages
        assert re.fullmatch(
            rf"{re.escape('${AA_REGISTRY}/' + PARENT_IMAGES[runtime])}\s+AS\s+layer",
            layer[0][1],
            re.IGNORECASE,
        ), (runtime, layer[0])
        assert final[0] == ("FROM", "scratch"), (runtime, final[0])
        assert ("COPY", "--from=layer / /") in final, runtime
        arg = _only(layer, "ARG")
        match = re.fullmatch(r'REMOVE_PACKAGES=(?:"([^"]*)"|(\S*))', arg)
        assert match, (runtime, arg)
        default = match.group(1) if match.group(1) is not None else match.group(2)
        assert default == REMOVE_PACKAGES_DEFAULT[runtime], (runtime, default)
        removes = [args for head, args in layer if head == "RUN" and "REMOVE_PACKAGES" in args]
        assert len(removes) == 1, (runtime, removes)
        assert "dnf -y remove $REMOVE_PACKAGES" in removes[0], runtime
        assert "dnf clean all" in removes[0], runtime
        assert '-n "$REMOVE_PACKAGES"' in removes[0], (runtime, "the remove is conditional")
        expected_env = _parent_env(runtime)
        if runtime == "arm":
            expected_env = {**expected_env, **ARM_EXTRA_ENV}
        assert _env(final) == expected_env, runtime
        assert ("WORKDIR", "/workspace") in final, runtime
        assert ("USER", "agent") in final, runtime
        assert ("EXPOSE", "8080") in final, runtime
        assert any(head == "CMD" for head, _ in final), runtime
        assert not any(head == "CMD" for head, _ in layer), (
            runtime,
            "the CMD is the final stage's",
        )
    for runtime in SINGLE_STAGE:
        text, instructions = _dockerfile(runtime)
        assert len(_stages(instructions)) == 1, runtime
        assert "scratch" not in text and "AS layer" not in text, runtime
        assert "REMOVE_PACKAGES" not in text, runtime


def test_arm_image_uses_python_312_and_copies_extensions() -> None:
    """The arm runtime's server runs on the image's Python 3.12: the two
    packages `pip install`ed under `python3.12`, `extensions/` copied to `/opt/aa/extensions`,
    `PYTHONPATH=/opt/aa`, the import check as uid 1000 - and no venv, no uv, no second Python."""
    text, instructions = _dockerfile("arm")
    layer, final = _stages(instructions)
    runs = [args for head, args in layer if head == "RUN"]
    installs = [
        args
        for args in runs
        if re.search(
            r"python3\.12 -m pip install --no-cache-dir "
            r"(bedrock-agentcore aws-opentelemetry-distro|aws-opentelemetry-distro bedrock-agentcore)",
            args,
        )
    ]
    assert len(installs) == 1, runs
    assert ("COPY", "aa/extensions/ /opt/aa/extensions/") in layer
    assert _env(layer).get("PYTHONPATH") == "/opt/aa"
    assert _env(final).get("PYTHONPATH") == "/opt/aa"
    checks = [
        i for i, (head, args) in enumerate(layer) if head == "RUN" and ARM_IMPORT_CHECK in args
    ]
    assert len(checks) == 1, runs
    users = [(i, args) for i, (head, args) in enumerate(layer) if head == "USER"]
    before = [args for i, args in users if i < checks[0]]
    assert before and before[-1] == "agent", (users, "the import check runs as uid 1000")
    assert "/opt/aa/venv" not in text, "no Python 3.14 venv in the arm image"
    assert not re.search(r"(?m)^\s*(RUN\s+)?uv\b", text), "no uv in the arm image"
    assert "/usr/local/bin/opentelemetry-instrument" in text


def test_build_sh_names_the_five_the_smokes_and_the_size_limit(tmp_path: Path) -> None:
    """`bash -n` passes; the script names the five tags, the two parent builders, the size limit's
    value, the ping, the store probe, the Java checks and the lever; `--print-plan` prints one line per
    runtime - tag, `:latest`, parent, Dockerfile - and never calls docker (a docker on PATH that
    fails loudly proves it)."""
    build = _read(BUILD_SH)
    assert os.access(BUILD_SH, os.X_OK), "chmod +x"
    syntax = subprocess.run(
        ["bash", "-n", str(BUILD_SH)],
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr
    assert "set -euo pipefail" in build
    for runtime in RUNTIMES:
        assert IMAGE_NAMES[runtime] in build, runtime
        assert PARENT_IMAGES[runtime] in build, runtime
    for needle in (
        "autonomous_agent/images/build.sh",
        "autonomous_agent/harness/arm_image/build.sh",
        str(IMAGE_SIZE_LIMIT_BYTES),
        "/ping",
        '"Healthy"',
        "arm_store_probe --smoke-image",
        "--server-python /usr/bin/python3.12",
        "java -version",
        "mvn -v",
        "REMOVE_PACKAGES",
        "--build-arg REMOVE_PACKAGES=",
        "{{.Size}}",
        "linux/arm64",
        "-cf - autonomous_agent extensions",
        "-p 127.0.0.1::8080",
        "autonomous_agent.harness.arm_run, extensions.agentcore.orchestrator_server",
        "--print-plan",
    ):
        assert needle in build, needle
    assert "/home/ec2-user" not in build
    # The context is staged as the role images' build.sh stages it: every `--exclude=` that script
    # names (the caches, the compiled files, the recorded runs) this one names too.
    model_excludes = set(re.findall(r"--exclude=\S+", _read(ROLE_IMAGES_DIR / "build.sh")))
    assert model_excludes, "the model script names its excludes"
    missing = model_excludes - set(re.findall(r"--exclude=\S+", build))
    assert not missing, missing
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_docker = fake_bin / "docker"
    fake_docker.write_text("#!/bin/sh\necho 'docker called' >&2\nexit 97\n", encoding="utf-8")
    fake_docker.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"}
    plan = processes.run(
        ["bash", str(BUILD_SH), "--print-plan"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert plan.returncode == 0, (plan.stdout, plan.stderr)
    assert "docker called" not in plan.stderr + plan.stdout
    lines = plan.stdout.splitlines()
    assert len(lines) == len(RUNTIMES) == 5, plan.stdout
    for line, runtime in zip(lines, RUNTIMES):
        assert re.search(
            rf"{re.escape(IMAGE_NAMES[runtime])}:\d{{4}}-\d{{2}}-[0-9a-f]{{7,}}\b", line
        ), line
        assert f"{IMAGE_NAMES[runtime]}:latest" in line, line
        assert PARENT_IMAGES[runtime] in line, line
        assert f"{runtime}.Dockerfile" in line, line


def _plan(*arguments: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return processes.run(
        ["bash", str(BUILD_SH), "--print-plan", *arguments],
        cwd=ROOT,
        env={**os.environ, "AA_IMAGE_EXTRA_DISTS": "", **(env or {})},
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )


def test_product_build_inputs_stage_the_product_only() -> None:
    """The three build scripts and every Dockerfile they build name no directory beside the
    product's: the role and AgentCore contexts are `autonomous_agent` (and `extensions`), nothing
    is removed from a wheel after its install, and no build input spells the name of the directory
    the project does not depend on."""
    outside = "bench" + "marks"
    inputs = (
        *sorted(ROLE_IMAGES_DIR.iterdir()),
        *sorted(ARM_DOCKERFILE.parent.iterdir()),
        *sorted(IMAGES_DIR.iterdir()),
    )
    assert len(inputs) >= 14, inputs
    for path in inputs:
        assert outside not in _read(path), path
    role_build = _read(ROLE_IMAGES_DIR / "build.sh")
    assert re.search(r"-cf - autonomous_agent \\\n\s+\| tar -xf - -C \"\$context/aa\"", role_build)
    assert re.search(
        r"-cf - autonomous_agent extensions \\\n\s+\| tar -xf - -C \"\$context/aa\"",
        _read(BUILD_SH),
    )
    for runtime in RUNTIMES:
        text = _read(IMAGES_DIR / f"{runtime}.Dockerfile")
        assert "site-packages/" not in text, (runtime, "nothing is removed from the wheel")
    assert "site-packages/" not in _read(ROLE_IMAGES_DIR / "base.Dockerfile")


def test_extra_distributions_go_into_the_orchestrator_image_only(tmp_path: Path) -> None:
    """`--extra-dist <dir>` and `AA_IMAGE_EXTRA_DISTS`: a directory holding a `pyproject.toml` is
    staged under `extras/<basename>/` without its runs, caches and suites and installed, with
    `--no-deps`, by the orchestrator Dockerfile alone, after the wheel; the smoke imports it there and
    refuses it everywhere else; a directory without a `pyproject.toml` is refused by name before
    docker is looked for; with none `extras/` is staged empty."""
    build = _read(BUILD_SH)
    for needle in (
        "--extra-dist)",
        "--extra-dist=*)",
        "${AA_IMAGE_EXTRA_DISTS:-}",
        'mkdir -p "$context/extras"',
        '--exclude="$dist_name/runs"',
        '--exclude="$dist_name/.pricing-cache"',
        '--exclude="$dist_name/tests"',
        '--exclude="$dist_name/.claude"',
        '| tar -xf - -C "$context/extras"',
        'smoke_extras "$tag" "$runtime"',
        '/opt/aa/venv/bin/python -c "import $name"',
        "it belongs in the orchestrator image only",
    ):
        assert needle in build, needle
    staging = build[build.index('mkdir -p "$context/extras"') :]
    staging = staging[: staging.index("\ndone\n")]
    assert "--exclude=__pycache__" in staging, staging
    # Refused before the plan, the registry and docker.
    assert build.index("is not a directory holding a pyproject.toml") < build.index(
        'if [ "$print_plan" = 1 ]'
    )
    # The smoke precedes the tag `deploy` reads and the push.
    loop = build[build.index('for runtime in "${runtimes[@]}"; do\n    tag=') :]
    assert (
        loop.index("smoke_extras")
        < loop.index('docker tag "$tag" "$latest"')
        < loop.index('publish "$tag"')
    )

    # The orchestrator Dockerfile installs what was staged, after the wheel, as root; no other does.
    _, instructions = _dockerfile("orchestrator")
    layer, _final = _stages(instructions)
    heads = [(head, args) for head, args in layer if head in ("COPY", "RUN", "USER")]
    copy_at = heads.index(("COPY", "extras/ /opt/src/extras/"))
    wheel_at = next(
        i for i, (head, args) in enumerate(heads) if head == "RUN" and "/opt/src/aa" in args
    )
    assert wheel_at < copy_at, "after the project's own wheel"
    head, install = heads[copy_at + 1]
    assert head == "RUN", heads[copy_at + 1]
    for needle in (
        "for d in /opt/src/extras/*/",
        '[ -f "$d/pyproject.toml" ]',
        'uv pip install --python /opt/aa/venv/bin/python --no-cache --no-deps "$d" || exit 1',
        "rm -rf /opt/src/extras",
    ):
        assert needle in install, needle
    assert [args for head, args in heads[:copy_at] if head == "USER"][-1] == "root"
    for runtime in RUNTIMES:
        if runtime != "orchestrator":
            assert "extras" not in _read(IMAGES_DIR / f"{runtime}.Dockerfile"), runtime

    # Driven through `--print-plan`: named, counted once, refused by name.
    dist = tmp_path / "extra_one"
    dist.mkdir()
    (dist / "pyproject.toml").write_text("[project]\nname = 'extra-one'\n", encoding="utf-8")
    bare = tmp_path / "no_project"
    bare.mkdir()
    none = _plan()
    assert none.returncode == 0 and len(none.stdout.splitlines()) == len(RUNTIMES), none.stdout
    named = _plan("--extra-dist", str(dist), f"--extra-dist={dist}", "--no-cache")
    assert named.returncode == 0, named.stderr
    lines = named.stdout.splitlines()
    assert len(lines) == len(RUNTIMES) + 1, named.stdout
    assert lines[-1] == f"extra distribution extra_one <- {dist} (orchestrator only)"
    from_env = _plan(env={"AA_IMAGE_EXTRA_DISTS": f"{dist}:"})
    assert from_env.returncode == 0 and from_env.stdout == named.stdout, from_env.stderr
    refused = _plan("--extra-dist", str(bare))
    assert refused.returncode == 2 and refused.stdout == "", (refused.stdout, refused.stderr)
    assert str(bare) in refused.stderr and "pyproject.toml" in refused.stderr
    missing = _plan("--extra-dist")
    assert missing.returncode == 2 and "--extra-dist needs a directory" in missing.stderr
    other = tmp_path / "elsewhere" / "extra_one"
    other.mkdir(parents=True)
    (other / "pyproject.toml").write_text("[project]\nname = 'other'\n", encoding="utf-8")
    clash = _plan("--extra-dist", str(dist), "--extra-dist", str(other))
    assert clash.returncode == 2 and "already taken" in clash.stderr, clash.stderr


def test_exit_criteria_developer_image_workspace_link() -> None:
    """The developer
    image's layer stage, as root, replaces the baked `/workspace` with a link to
    `WORKSPACE_LINK_TARGET` (`/home/agent/workspace`), an empty directory owned by agent, so the
    session's server can re-point it; the other four Dockerfiles do not; `build.sh` smokes the shape on
    the developer image only."""
    from extensions.agentcore.constants import WORKSPACE_LINK_TARGET

    assert WORKSPACE_LINK_TARGET == "/home/agent/workspace"
    _, instructions = _dockerfile("developer")
    layer, final = _stages(instructions)
    runs = [args for head, args in layer if head == "RUN" and "/workspace" in args]
    assert len(runs) == 1, runs
    (run,) = runs
    for needle in (
        "rmdir /workspace",
        f"mkdir -p {WORKSPACE_LINK_TARGET}",
        f"chown agent:agent {WORKSPACE_LINK_TARGET}",
        f"ln -s {WORKSPACE_LINK_TARGET} /workspace",
    ):
        assert needle in run, needle
    users_before = [args for head, args in layer[: layer.index(("RUN", run))] if head == "USER"]
    assert users_before == ["root"], (users_before, "the link is made as root, before `USER agent`")
    assert ("USER", "agent") in layer[
        layer.index(("RUN", run)) :
    ], "the import check follows as agent"
    assert ("WORKDIR", "/workspace") in final, "the final stage restates the working directory"
    for runtime in RUNTIMES:
        if runtime == "developer":
            continue
        text, _ = _dockerfile(runtime)
        assert "rmdir /workspace" not in text and WORKSPACE_LINK_TARGET not in text, runtime
    build = _read(BUILD_SH)
    for needle in (
        "smoke_workspace()",
        "test -L /workspace",
        WORKSPACE_LINK_TARGET,
        "stat -c %u",
        'if [ "$runtime" = developer ]; then smoke_workspace "$tag"; fi',
    ):
        assert needle in build, needle


#: The three Go packages the two-stage images remove by default - `golang` alone
#: leaves its two dependencies installed.
GO_PACKAGES = "golang golang-bin golang-src"


def test_exit_criteria_agentcore_images_without_go() -> None:
    """With Node 24 and the native-module compilers on top of Go, Corretto and the venv the developer
    image exceeds `IMAGE_SIZE_LIMIT_BYTES`. `deploy update` passes no build argument, so the lever
    lives in the Dockerfiles' defaults: the three two-stage images remove the three Go packages (the
    arm keeps `bubblewrap socat` in front), the comment does not say Go stays, business/architect know
    nothing of `REMOVE_PACKAGES`, and the gotchas say AgentCore sessions carry no Go."""
    assert REMOVE_PACKAGES_DEFAULT == {
        "developer": GO_PACKAGES,
        "arm": f"bubblewrap socat {GO_PACKAGES}",
        "orchestrator": GO_PACKAGES,
    }
    for runtime in TWO_STAGE:
        text, instructions = _dockerfile(runtime)
        layer, _ = _stages(instructions)
        arg = _only(layer, "ARG")
        match = re.fullmatch(r'REMOVE_PACKAGES="([^"]*)"', arg)
        assert match, (runtime, arg)
        assert match.group(1) == REMOVE_PACKAGES_DEFAULT[runtime], (runtime, arg)
        assert match.group(1).endswith(GO_PACKAGES), (runtime, arg)
        assert "Go stays" not in text, (runtime, "the comment says Go goes on AgentCore")
    for runtime in SINGLE_STAGE:
        text, _ = _dockerfile(runtime)
        assert "REMOVE_PACKAGES" not in text and "golang" not in text, runtime
    assert_names_the_removed_go_packages(ROOT / "docs" / "gotchas.md")


def assert_names_the_removed_go_packages(doc: Path) -> None:
    """`doc` names the three removed packages where it speaks of the AgentCore images."""
    text = _read(doc)
    at = text.find(GO_PACKAGES)
    assert at != -1, (doc, "the document names the three removed packages")
    window = text[max(0, at - 1500) : at + 1500]
    assert "AgentCore" in window and "v14" in window, doc


def _import_check(runtime: str) -> list[str]:
    """The modules the layer stage's import check names: the `RUN … python -c "import a, b"` that
    follows `USER agent` (the image must start for the user that runs it)."""
    _, instructions = _dockerfile(runtime)
    layer, _ = _stages(instructions)
    after_agent = layer[layer.index(("USER", "agent")) :]
    runs = [args for head, args in after_agent if head == "RUN" and '-c "import ' in args]
    assert len(runs) == 1, (runtime, runs)
    match = re.search(r'-c "import ([^"]+)"', runs[0])
    assert match, (runtime, runs[0])
    return [m.strip() for m in match.group(1).split(",")]


def test_exit_criteria_image_import_checks_resolve() -> None:
    """Every two-stage image's import check names modules this checkout resolves; the orchestrator's
    names the harness entry point; no image file names `abx_smoketest`, a module that
    does not exist."""
    import importlib.util

    for runtime in TWO_STAGE:
        for module in _import_check(runtime):
            assert importlib.util.find_spec(module) is not None, (runtime, module)
    assert _import_check("orchestrator") == [
        "extensions.agentcore.orchestrator_server",
        "autonomous_agent.harness.arm_run",
        "autonomous_agent.cli",
    ]
    for path in sorted(IMAGES_DIR.iterdir()):
        if path.suffix == ".Dockerfile" or path.name == "build.sh":
            assert "abx_smoketest" not in _read(path), (path.name, "a retired module name")
