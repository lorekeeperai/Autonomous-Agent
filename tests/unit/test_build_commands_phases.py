"""What a Maven command line *does*.

`build_commands.maven_phases` lists the lifecycle phases and plugin goals every Maven simple command of a
line names - the words after the `mvn`/`mvnw` word that are neither options nor the values of the
value-taking options (`VALUE_OPTIONS`) - and `is_install_command` is true when one of them is `install` or
`deploy`, as a phase or as the goal of the install/deploy plugins. The classification rides on the same
simple-command split `is_build_command` uses, so the prefixes `nohup`, `timeout 600` and `env X=1`, a
`cd … &&` and a backgrounding `&` are read the way the lock and the scope guard read them.

The build words also cover Node: `npm`,
`npx`, `yarn` and `pnpm` are builds, the publish/link/global-install forms are installs beside Maven's
`install`/`deploy`, and `build_scope_dir` names the directory a Node build runs in.
"""

from __future__ import annotations

from autonomous_agent.build_commands import (
    BUILD_WORDS,
    INSTALL_PHASES,
    MAVEN_WORDS,
    NODE_WORDS,
    VALUE_OPTIONS,
    build_scope_dir,
    is_build_command,
    is_install_command,
    is_maven_install_command,
    is_node_install_command,
    maven_phases,
)


def test_install_and_deploy_are_recognised_through_options_and_prefixes() -> None:
    """An `install`/`deploy` phase or goal is found behind every option and command
    prefix; a module named like the phase is the value of `-pl`, not a phase."""
    for command in (
        "mvn install",
        "mvn -T 2 -DskipTests install",
        "mvn clean install -pl x",
        "./mvnw deploy",
        "nohup mvn -q install &",
        "timeout 600 mvn install",
        "env FOO=1 mvn deploy:deploy",
        "cd /workspace && mvn -pl ts-common install:install",
        "mvn org.apache.maven.plugins:maven-install-plugin:3.1.2:install",
        "mvn -Dmaven.repo.local=/mnt/aa/corpora/.m2 -DskipTests -T 2 install",
        "mvn -o -q -pl a -am test && mvn -pl a install",
        "mvn -o test > /tmp/S-1/test.log 2>&1; mvn deploy",
    ):
        assert is_install_command(command), command
        assert is_build_command(command), command
    for command in (
        "mvn help:evaluate -Dexpression=project.version",
        "mvn -o -pl x test",
        "mvn dependency:go-offline",
        "echo mvn install",
        "grep install pom.xml",
        "mvn -pl install-service test",
        "mvn -o -q -f install/pom.xml test",
        "mvn -o test > /tmp/install 2>&1",
        "mvn -o test > install.log",
        "mvn -P install test",
        "mvn -o -q -pl ts-contacts-service -am test -Dtest=ContactsServiceImplTest",
        "mvn install:help",
        "mvn -v",
        "ls -la",
    ):
        assert not is_install_command(command), command
    assert INSTALL_PHASES == frozenset({"install", "deploy"})
    assert {
        "-pl",
        "--projects",
        "-f",
        "--file",
        "-T",
        "-D",
        "-P",
        "-rf",
        "-s",
        "-l",
    } <= VALUE_OPTIONS
    assert MAVEN_WORDS == frozenset({"mvn", "mvnw"})
    assert NODE_WORDS == frozenset({"npm", "npx", "yarn", "pnpm"})
    assert BUILD_WORDS == MAVEN_WORDS | NODE_WORDS


def test_maven_phases_lists_phases_and_goals() -> None:
    """Options and their values are skipped, phases and goals are kept, a line with no build names
    nothing, and every Maven simple command of a line contributes."""
    assert maven_phases("mvn -T 2 -pl a,b -am clean test") == frozenset({"clean", "test"})
    assert maven_phases("mvn -f x/pom.xml help:evaluate") == frozenset({"help:evaluate"})
    assert maven_phases("mvn -o -q -pl a -am test > /tmp/S-1/test.log 2>&1") == frozenset({"test"})
    assert maven_phases(
        "mvn -o -q --projects=a -DskipTests -D foo=bar -P prof verify"
    ) == frozenset({"verify"})
    assert maven_phases("cd ts-x && mvn clean; mvn -pl y install") == frozenset(
        {"clean", "install"}
    )
    assert maven_phases("nohup mvn -q install &") == frozenset({"install"})
    assert maven_phases("grep mvn pom.xml && echo mvn install") == frozenset()
    assert maven_phases("mvn -v") == frozenset()
    assert maven_phases("") == frozenset()
    assert isinstance(maven_phases("mvn test"), frozenset)


def test_node_commands_are_builds_and_other_commands_are_not() -> None:
    """`npm`/`npx`/`yarn`/`pnpm` at a command position - after `cd … &&`, under `timeout` - are builds; the
    same words as an argument, in an `echo` or in a file name are not. A Maven line is a build.
    """
    for command in (
        "npm test",
        "npm run test:unit",
        "npm ci",
        "npm install",
        "npx jest",
        "npx tape 'test/**/*.js'",
        "npx mocha",
        "npx vitest",
        "npx tap",
        "yarn test",
        "yarn run test:unit",
        "yarn install",
        "pnpm test",
        "cd scratch/x && npm run test:unit",
        "timeout 600 npm test",
        "/opt/node24/bin/npm run test:unit > /tmp/S-1/test.log 2>&1",
        "mvn -o -q -pl ts-x -am test",
    ):
        assert is_build_command(command), command
    for command in ("grep npm package.json", "echo npm test", "cat npm.log", "ls node_modules"):
        assert not is_build_command(command), command
    # A Node line names no Maven phase: the Maven readers do not see it.
    assert maven_phases("npm install") == frozenset()
    assert maven_phases("cd scratch/x && npm run test:unit; mvn -pl y install") == frozenset(
        {"install"}
    )


def test_node_install_forms_are_installs_and_local_installs_are_not() -> None:
    """The six publish/link/global forms are installs; a local install, `ci`, a script run and `npx` are not;
    the Maven forms are classified by `is_maven_install_command`, and `is_install_command`
    is the union."""
    node_installs = (
        "npm publish",
        "npm install -g @mojaloop/cli",
        "npm install --global @mojaloop/cli",
        "npm link",
        "yarn global add @mojaloop/cli",
        "yarn link",
        "yarn npm publish",
    )
    for command in node_installs:
        assert is_node_install_command(command), command
        assert is_install_command(command), command
        assert not is_maven_install_command(command), command
    for command in (
        "cd scratch/x && npm publish --access public",
        "timeout 600 npm -g install x",
        "npm i -g x",
        "npm --prefix scratch/x publish",
        "pnpm publish",
        "pnpm add -g x",
        "npm ci && npm publish",
    ):
        assert is_node_install_command(command), command
    for command in (
        "npm install",
        "npm ci --no-audit",
        "npm run build",
        "yarn install --immutable",
        "npm ci",
        "npm run test:unit",
        "npx jest",
        "npm run publish",
        "npm install --save-dev jest",
        "echo npm publish",
        "grep publish package.json",
        "npm link-check",
        "yarn global list",
        "npm test > /tmp/publish.log 2>&1",
    ):
        assert not is_node_install_command(command), command
        assert not is_install_command(command), command
    # Every Maven case of the two tests above, through both names.
    for command in (
        "mvn install",
        "./mvnw deploy",
        "cd /workspace && mvn -pl ts-common install:install",
    ):
        assert is_maven_install_command(command) and is_install_command(command), command
        assert not is_node_install_command(command), command
    for command in ("mvn -o -pl x test", "mvn -pl install-service test", "mvn install:help"):
        assert not is_maven_install_command(command) and not is_install_command(command), command


def test_build_scope_dir_reads_cd_prefix_and_C() -> None:
    """The directory of the first build simple command: a leading `cd <dir> &&`, `--prefix <dir>`,
    `--prefix=<dir>` or `-C <dir>`, else `.`; relative to `cwd`, normalised; an absolute path under `cwd`
    is made relative and any other path is returned as given."""
    assert build_scope_dir("cd scratch/ml-api-adapter && npm run test:unit", ".") == (
        "scratch/ml-api-adapter"
    )
    assert build_scope_dir("npm --prefix scratch/x test", ".") == "scratch/x"
    assert build_scope_dir("npm --prefix=scratch/x test", ".") == "scratch/x"
    assert build_scope_dir("npm -C scratch/y run test:unit", ".") == "scratch/y"
    assert build_scope_dir("npm test", ".") == "."
    assert build_scope_dir("cd /workspace/scratch/z && npm test", "/workspace") == "scratch/z"
    assert build_scope_dir("cd /workspace && npm test", "/workspace") == "."
    assert build_scope_dir("ls -la && cat package.json", ".") == "."
    assert build_scope_dir("", ".") == "."
    # Normalised like a module: no `./`, no trailing `/`, `..` folded.
    assert build_scope_dir("cd ./scratch/x/ && npm test", ".") == "scratch/x"
    assert build_scope_dir("cd scratch/x && cd ../y && npm test", ".") == "scratch/y"
    assert build_scope_dir("cd scratch && npm test", ".") == "scratch"
    assert build_scope_dir("cd scratch/x && npm --prefix ../y test", ".") == "scratch/y"
    # The first build decides, the prefixes and a `;` are read as `is_build_command` reads them.
    assert build_scope_dir("cd scratch/x; timeout 600 npm ci && cd ../y && npm test", ".") == (
        "scratch/x"
    )
    assert build_scope_dir("(cd scratch/x && npm test) | tail -5", ".") == "scratch/x"
    # Outside: a path that is not under `cwd` comes back as given.
    assert build_scope_dir("cd /tmp/elsewhere && npm test", "/workspace") == "/tmp/elsewhere"
    assert build_scope_dir("cd /workspace/scratch/z && npm test", ".") == "/workspace/scratch/z"
    assert build_scope_dir("cd .. && npm test", ".") == ".."
    # Maven lines read the same way (the lock's key is `maven_reactor`'s, not this).
    assert build_scope_dir("cd ts-x && mvn -o -q test", ".") == "ts-x"
