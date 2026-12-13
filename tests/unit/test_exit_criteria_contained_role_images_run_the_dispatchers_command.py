"""Contained-role images run the dispatcher's command.

The dispatcher (`containers.agent_run_argv`) sends the whole `AGENT_COMMAND` after the image name, and
docker composes a container's process as ENTRYPOINT + (the command given to `run`, else CMD) - so an
image declaring `ENTRYPOINT ["/opt/aa/venv/bin/python", "-m", "autonomous_agent.agent_main"]` would run
the entry point with the dispatcher's five tokens as its arguments (`unrecognized arguments: …`). These
tests read the Dockerfiles and `build.sh` - no docker in the suite - and pin that the image declares
`CMD` equal to `AGENT_COMMAND` and never an `ENTRYPOINT`, and that the smoke runs the dispatcher's own
command line.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from autonomous_agent import containers
from autonomous_agent.containers import AGENT_COMMAND, AgentMounts, agent_env, agent_run_argv

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "autonomous_agent" / "images"
DOCKERFILES = (
    "base.Dockerfile",
    "business.Dockerfile",
    "architect.Dockerfile",
    "developer.Dockerfile",
)
ROLE_DOCKERFILES = DOCKERFILES[1:]
#: What a container of an image with that entry point executes: the entry point plus the dispatcher's
#: command as its arguments.
PRE_FIX_ENTRYPOINT = ["/opt/aa/venv/bin/python", "-m", "autonomous_agent.agent_main"]
PRE_FIX_CMD = ["--agent-dir", "/agent"]
#: The smoke's command line: the dispatcher's interpreter and module, then `--help`.
SMOKE_LITERAL = " ".join(AGENT_COMMAND[:3]) + " --help"
CREDS = {"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "s", "AWS_SESSION_TOKEN": "t"}


def _text(name: str) -> str:
    return (IMAGES / name).read_text()


def _uncommented(text: str) -> str:
    """The Dockerfile or script with comment lines dropped, so a `#` note never counts."""
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def _instruction(body: str, name: str) -> list[list[str]]:
    """Every `<NAME> [...]` exec-form instruction in a Dockerfile body, parsed as JSON."""
    return [json.loads(rest) for rest in re.findall(rf"(?m)^{name}\s+(\[.*\])\s*$", body)]


def _process(entrypoint: list[str] | None, cmd: list[str] | None, command: list[str]) -> list[str]:
    """Docker's rule for a container's process: ENTRYPOINT, then the command given to `run` when
    there is one, else CMD."""
    return list(entrypoint or []) + list(command or cmd or [])


def _smoke_block(build: str) -> str:
    match = re.search(r"(?ms)^smoke\(\)\s*\{\n(.*?)^\}", build)
    assert match, "build.sh defines smoke()"
    return match.group(1)


def test_no_dockerfile_declares_an_entrypoint() -> None:
    for name in DOCKERFILES:
        body = _uncommented(_text(name))
        assert not re.search(r"(?m)^ENTRYPOINT\b", body), f"{name} declares an ENTRYPOINT"


def test_the_base_cmd_is_the_dispatchers_command_and_the_roles_inherit_it() -> None:
    base = _uncommented(_text("base.Dockerfile"))
    cmds = _instruction(base, "CMD")
    assert len(cmds) == 1, "one CMD, exec form"
    assert cmds[0] == list(AGENT_COMMAND), "CMD is the literal containers.AGENT_COMMAND"
    assert not _instruction(base, "ENTRYPOINT")
    for name in ROLE_DOCKERFILES:
        body = _uncommented(_text(name))
        assert not re.search(r"(?m)^(CMD|ENTRYPOINT)\b", body), f"{name} inherits the base's CMD"


def test_dockers_composition_rule_yields_the_agent_command_once(tmp_path: Path) -> None:
    base = _uncommented(_text("base.Dockerfile"))
    entrypoints = _instruction(base, "ENTRYPOINT")
    cmds = _instruction(base, "CMD")
    entrypoint = entrypoints[0] if entrypoints else None
    cmd = cmds[0] if cmds else None
    argv = agent_run_argv(
        runtime="docker",
        image=containers.BASE_IMAGE,
        name="aa-run-role-business-1",
        run_id="run",
        mounts=AgentMounts(tmp_path / "agent", shared=tmp_path / "shared"),
        env=agent_env(region="us-east-1", credentials=CREDS),
    )
    command = argv[argv.index(containers.BASE_IMAGE) + 1 :]
    assert command == list(AGENT_COMMAND), "the dispatcher sends the whole command"
    assert _process(entrypoint, cmd, command) == list(
        AGENT_COMMAND
    ), "the image composes the dispatcher's command into itself, once"
    assert _process(entrypoint, cmd, []) == list(
        AGENT_COMMAND
    ), "a bare `docker run` runs the agent"
    assert _process(entrypoint, cmd, ["java", "-version"]) == ["java", "-version"]
    # The refused shape: the entry point runs with the dispatcher's tokens as its arguments, and
    # argparse refuses exactly the interpreter and module (`unrecognized arguments: …`).
    doubled = _process(PRE_FIX_ENTRYPOINT, PRE_FIX_CMD, command)
    assert doubled != list(AGENT_COMMAND)
    assert doubled[: len(PRE_FIX_ENTRYPOINT)] == PRE_FIX_ENTRYPOINT
    assert doubled[len(PRE_FIX_ENTRYPOINT) :] == list(AGENT_COMMAND)
    refused = [tok for tok in doubled[len(PRE_FIX_ENTRYPOINT) :] if tok not in PRE_FIX_CMD]
    assert " ".join(refused) == "/opt/aa/venv/bin/python -m autonomous_agent.agent_main"


def test_build_sh_smokes_with_the_dispatchers_literal_command() -> None:
    build = _uncommented((IMAGES / "build.sh").read_text())
    smoke = _smoke_block(build)
    assert "--entrypoint" not in build, "no entry point is left to override"
    assert re.search(
        r'"\$tag"\s+' + re.escape(SMOKE_LITERAL), smoke
    ), f"the smoke runs the image with `{SMOKE_LITERAL}`"
    assert re.search(r'"\$tag"\s+java -version', smoke), "java runs as a plain command"
    assert re.search(r'"\$tag"\s+mvn -v', smoke), "maven runs as a plain command"


def test_exit_criteria_contained_role_images_run_the_dispatchers_command(tmp_path: Path) -> None:
    # (1) No Dockerfile declares an ENTRYPOINT.
    test_no_dockerfile_declares_an_entrypoint()
    # (2)(3) The base's CMD is AGENT_COMMAND and the role images inherit it.
    test_the_base_cmd_is_the_dispatchers_command_and_the_roles_inherit_it()
    # (4) Docker's composition rule over the base and the dispatcher's argv yields AGENT_COMMAND once.
    test_dockers_composition_rule_yields_the_agent_command_once(tmp_path)
    # (5) build.sh smokes with the dispatcher's literal command, no --entrypoint.
    test_build_sh_smokes_with_the_dispatchers_literal_command()
    # (6) The three documents state the rule.
    docs = {
        "docs/gotchas.md": ("unrecognized arguments",),
        "docs/architecture.md": ("ENTRYPOINT",),
        "README.md": ("ENTRYPOINT", "`CMD`"),
    }
    for path, needles in docs.items():
        text = (ROOT / path).read_text()
        for needle in needles:
            assert needle in text, f"{path} lacks {needle!r}"
