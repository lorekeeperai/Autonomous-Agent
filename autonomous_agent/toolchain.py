"""The product's build toolchains.

Everything a build tool decides sits behind a `Toolchain`: the test commands the Developer briefs
carry, the scope and install rules the guardrails refuse on, the report files the preflight and
the integration pass read, the level lines the compaction keeps, the dependency cache the sandbox
mounts. `MAVEN` carries the Maven text, `NODE` the Node equivalents, and `Settings.toolchain`
(`AA_TOOLCHAIN`) picks one.

The product never imports the harness: the image names and cache directories below are values
that mirror `autonomous_agent.harness.maven.MAVEN_IMAGE`, `autonomous_agent.harness.node_gate.NODE_IMAGE` and
`autonomous_agent.harness.arm_cache.CONTAINER_NPM`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from autonomous_agent.build_commands import effective_document

#: `[toolchains.<name>]` of the effective configuration: the literals, report
#: globs, cache names, sandbox image, PATH prefix and output directories of each record below. The
#: sentences and the level-line patterns stay here - they are prose and code, not settings.
_TOOLCHAINS: dict[str, dict[str, Any]] = effective_document()["toolchains"]


def _configured(name: str, key: str) -> Any:
    """The `[toolchains.<name>]` value at `key`: a list as a tuple, anything else as written."""
    value = _TOOLCHAINS[name][key]
    return tuple(value) if isinstance(value, list) else value


@dataclass(frozen=True)
class Toolchain:
    """One build toolchain: the literals the briefs emit, the sentences the guardrails enforce, the
    report files the preflight reads, the level lines the compaction keeps, the cache the sandbox
    mounts, the default sandbox image and the PATH prefix the session's shell needs."""

    #: `maven` | `node`: the word `Settings.toolchain` carries and `TOOLCHAINS` is keyed by.
    name: str
    #: The per-story test command the child brief names, run inside the story's own module
    #: (Maven) or the repository's own directory (Node).
    test_literal: str
    #: The whole-tree test command the integration brief names: once over the reactor (Maven) or in
    #: every changed repository (Node).
    whole_literal: str
    #: The one-sentence scope rule the child brief states and the scope guardrail enforces.
    scope_sentence: str
    #: The one-sentence install rule every brief states and the install guardrail enforces.
    install_sentence: str
    #: Where the test reports land, relative to the workspace, for the preflight and the
    #: integration pass to read.
    report_globs: tuple[str, ...]
    #: A line of build output a developer scrolls to: the toolchain's own summaries, added to the
    #: compaction's generic pattern (`context_bounds.compact_shell_result`).
    level_line_re: re.Pattern[str]
    #: The `Settings` environment variable naming the host dependency cache to mount.
    cache_env: str
    #: Where that cache is mounted inside a building container.
    cache_container_dir: str
    #: The sandbox image when the operator names none (`AA_SANDBOX_IMAGE` wins).
    default_sandbox_image: str
    #: Put first on the session's shell `PATH`; empty when the image's own PATH is right.
    path_prefix: str
    #: The sentence the child and integration briefs append on how a test or install command bounds
    #: itself; empty when the toolchain needs none (Maven).
    timeout_sentence: str = ""
    #: The directories this toolchain's builds write inside a module or repository, by its own
    #: conventions: the scope guard reads a path under one as the module's
    #: (`guardrails.hooks.module_in_scope`). Never a per-project list.
    build_output_dirs: tuple[str, ...] = ()


#: The Maven reactor brief's sentence on `-pl` (`roles/factory` appends it and re-exports the
#: name). A module list in a shell variable (`-pl $m`) is one
#: `guardrails.hooks.maven_scope_violation` cannot read; its refusal of such a `-pl` ends
#: with this sentence, which is why it lives here - the guard cannot import the factory.
#: A `for` loop over values written on the line is read (and keyed per iteration by the lock):
#: the sentence names the loop that is read and the variable that is not.
MAVEN_LITERAL_MODULES_SENTENCE = (
    "Name every module literally after `-pl` (`-pl <module-a>,<module-b>`); a `for` loop over "
    "written-out values is read (`for m in <module-a> <module-b>; do … -pl $m …; done`), any "
    "other variable is not (`-pl $MODULES`): the check reads the command as written and refuses "
    "a module it cannot read."
)

#: The Maven path. The image mirrors `autonomous_agent.harness.maven.MAVEN_IMAGE`; the cache
#: variable is `config.MAVEN_CACHE_DIR_ENV`; the scope and install sentences state the rules
#: `guardrails.hooks.maven_scope_violation` and `maven_install_violation` refuse on.
#: The sentence on the exit status: `…; echo exit=$?` makes the line exit 0 whatever the run did.
#: The last sentence of `NODE.timeout_sentence`. The shell result states a status that is not zero
#: (`roles.sandbox.exit_status_line`), so the sentence names that form and keeps the one safe idiom
#: for a line that reads a log after the run. It names no toolchain, and the Maven child briefs
#: carry it too (`roles/factory._developer_build_steps`, both layouts).
STATUS_SENTENCE = (
    "Never print the status (`echo exit=$?` makes the line exit 0): the result shows a non-zero "
    "one (`[exit N]`), or save it (`rc=$?`) and end with `exit $rc`."
)
NODE_STATUS_SENTENCE = STATUS_SENTENCE

MAVEN = Toolchain(
    name="maven",
    test_literal=_configured("maven", "test_literal"),
    whole_literal=_configured("maven", "whole_literal"),
    scope_sentence=(
        "Never build the whole tree, never run the project's full test command, never build "
        "another story's module: a `mvn` without `-pl`, or with `-pl` naming a module outside your "
        "story's write set, is refused before it runs."
    ),
    install_sentence=(
        "Never `mvn install` or `deploy`, never `-Dmaven.repo.local=…`: this session resolves from "
        "the run's Maven snapshot and installs nothing into any repository."
    ),
    report_globs=_configured("maven", "report_globs"),
    level_line_re=re.compile(r"Tests run:|BUILD |<<< (?:FAILURE|ERROR)!"),
    cache_env=_configured("maven", "cache_env"),
    cache_container_dir=_configured("maven", "cache_container_dir"),
    default_sandbox_image=_configured(
        "maven", "sandbox_image"
    ),  # == autonomous_agent.harness.maven.MAVEN_IMAGE
    path_prefix=_configured("maven", "path_prefix"),
    build_output_dirs=_configured("maven", "build_output_dirs"),
)

#: The Node path for a polyrepo corpus:
#: `npm run test:unit` inside each cloned repository, JUnit/xunit reports under `test/results/`, jest
#: and TAP summaries as level lines, the npm cache at `CONTAINER_NPM`, Node 24 from `/opt/node24`
#: first on the PATH. The image mirrors `autonomous_agent.harness.node_gate.NODE_IMAGE`; the cache variable is
#: `config.NPM_CACHE_DIR_ENV`; the sentences state the rules `node_scope_violation` and
#: `node_install_violation` enforce: a command runs inside the start repository or inside
#: `scratch/<repo>` for a repository the story writes under (never `scratch/` itself, the whole
#: estate), and nothing is published, linked or installed globally.
NODE = Toolchain(
    name="node",
    test_literal=_configured("node", "test_literal"),
    whole_literal=_configured("node", "whole_literal"),
    scope_sentence=(
        "Never run `npm`/`yarn` over the whole estate (`scratch/` itself) or inside another story's "
        "repository: a test or install command runs inside the start repository or inside "
        "`scratch/<repo>` for a repository your story writes under, else it is refused before it "
        "runs."
    ),
    install_sentence=(
        "Never `npm publish`, `npm install -g`, `npm link`, `yarn global add`, `yarn link` or "
        "`yarn npm publish`: a session installs each repository's own dependencies into its "
        "`node_modules` and nothing into the image or any registry."
    ),
    # Re-spelled as `TEST_REPORT_GLOBS` by the diff writers (`multirepo`, `local_tree`), which exclude
    # these from every patch.
    report_globs=_configured("node", "report_globs"),
    level_line_re=re.compile(r"Tests:|Test Suites:|\bnot ok\b|# (?:tests|pass|fail|skip)\b|✕|●"),
    cache_env=_configured("node", "cache_env"),
    cache_container_dir=_configured(
        "node", "cache_container_dir"
    ),  # == autonomous_agent.harness.arm_cache.CONTAINER_NPM
    default_sandbox_image=_configured(
        "node", "sandbox_image"
    ),  # == autonomous_agent.harness.node_gate.NODE_IMAGE
    path_prefix=_configured("node", "path_prefix"),
    # In `timeout 60 npx tape … | head -20`, `timeout` stops `npx` while a node child that ignores
    # TERM holds the pipe to `head`, and only the sandbox's own limit ends the call. GNU `timeout`
    # signals the whole process group; with KILL it dies on time.
    timeout_sentence=(
        "Prefix every test or install command with `timeout -s KILL <N>` (KILL ends the whole "
        "process group; a plain `timeout` lets a node child hold the pipe open), redirect its output "
        "to a log under `/tmp/` and read that log; never pipe it into `head`/`tail`. "
        f"{NODE_STATUS_SENTENCE}"
    ),
    build_output_dirs=_configured("node", "build_output_dirs"),
)

#: How a session installs a yarn repository, as a clause the Node child brief embeds
#: (the Node test preflight says it in fewer words): the images write a `yarn` at `<NODE.path_prefix>/yarn` - the gate's
#: `corepack yarn` with a writable home, or the repository's own release when its `.yarnrc.yml` names a
#: `yarnPath` - so a session resolves a yarn repository as the gate does (`corepack enable` fails on the
#: read-only image).
NODE_YARN_SENTENCE = (
    "`yarn` is on the PATH - `yarn install --immutable` in a repository with a `yarn.lock`, never "
    "`corepack enable`"
)

#: Name -> toolchain, keyed by each value's own `name`; `config.TOOLCHAIN_NAMES` is the same tuple.
TOOLCHAINS: dict[str, Toolchain] = {MAVEN.name: MAVEN, NODE.name: NODE}


def toolchain_for(name: str) -> Toolchain:
    """The toolchain `name` names, exactly - the folding of case and space is `Settings.from_env`'s."""
    try:
        return TOOLCHAINS[name]
    except KeyError:
        raise ValueError(f"unknown toolchain {name!r}; one of {', '.join(TOOLCHAINS)}") from None
