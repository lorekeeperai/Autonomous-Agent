"""The allowed operations are configuration.

The Guardrail's rule tables, the command parser's word tables and the toolchain records are read
from the project file (`autonomous_agent/defaults.toml`: `[guardrails]`, `[guardrails.commands]`,
`[toolchains.*]`), the operator's overlay merged over it; the code's names stay as aliases.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import build_commands, project_config, toolchain
from autonomous_agent.guardrails import answers, hooks, tool_breaker
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation

GUARDRAILS = project_config.default("guardrails")
COMMANDS = GUARDRAILS["commands"]

#: module, name -> the `[guardrails]` key it reads (order kept where the code keeps a tuple).
HOOK_TABLES = {
    "TREE_MUTATING_GIT": "tree_mutating_git",
    "_STASH_INSPECTION": "stash_inspection",
    "_PATH_KEYS": "path_keys",
    "_COMMAND_KEYS": "command_keys",
    "RELOCATION_ANCHOR": "relocation_anchor",
    "RELOCATION_SKIP_DIRS": "relocation_skip_dirs",
    "RELOCATION_CANDIDATES_NAMED": "relocation_candidates_named",
    "REFUSED_COMMAND_CHARS": "refused_command_chars",
    "BUILD_ROOT_DEPTH": "build_root_depth",
    "BUILD_ROOT_WALK_LIMIT": "build_root_walk_limit",
    "_BUILD_ROOT_SKIP_DIRS": "build_root_skip_dirs",
    "_EFS_NODE_PATH_OPTIONS": "efs_node_path_options",
    "_EFS_NPM_CACHE_VARIABLE": "efs_npm_cache_variable",
    "_EFS_MAVEN_VARIABLES": "efs_maven_variables",
    "_MAVEN_REPO_LOCAL": "maven_repo_local",
    "_EFS_DESTINATION_COMMANDS": "efs_destination_commands",
    "_EFS_EVERY_OPERAND_COMMANDS": "efs_every_operand_commands",
    "NEWLY_READ_RULES": "newly_read_rules",
    "SCRATCH_DIR": "scratch_dir",
    "ENABLED_RULES": "rules",
}
HOOK_COMMAND_TABLES = {
    "_MAVEN_MODULE_FLAGS": "maven_module_flags",
    "_MAVEN_FILE_FLAGS": "maven_file_flags",
    "_MAVEN_NO_BUILD": "maven_no_build",
    "_GIT_CLONE_VALUE_OPTIONS": "git_clone_value_options",
    "_GIT_GLOBAL_VALUE_OPTIONS": "git_global_value_options",
    "_PGREP_VALUE_OPTIONS": "pgrep_value_options",
    "_LOOP_OPENERS": "loop_openers",
    "_LISTING_LOOPS": "listing_loops",
    "_LIST_KEYWORDS": "list_keywords",
}
PARSER_TABLES = {
    "MAVEN_WORDS": "maven_words",
    "NODE_WORDS": "node_words",
    "_COMMAND_PREFIXES": "command_prefixes",
    "_WRAPPER_WORDS": "wrapper_words",
    "_BACKGROUND_WRAPPERS": "background_wrappers",
    "_SHELL_WORDS": "shell_words",
    "_INDIRECTION_WORDS": "indirection_words",
    "HEREDOC_DATA_COMMANDS": "heredoc_data_commands",
    "VALUE_OPTIONS": "maven_value_options",
    "INSTALL_PHASES": "install_phases",
    "_INSTALL_PLUGIN_PREFIXES": "install_plugin_prefixes",
    "_NODE_INSTALL_SUBCOMMANDS": "node_install_subcommands",
    "_NODE_GLOBAL_FLAGS": "node_global_flags",
    "_NODE_INSTALL_ALONE": "node_install_alone",
    "_NODE_OWN_SUBCOMMANDS": "node_own_subcommands",
    "TEST_RUNNER_WORDS": "test_runner_words",
    "FIND_SHALLOW_MAXDEPTH": "find_shallow_maxdepth",
}


#: The calls a table may be bound from: the modules' readers of the project file.
READERS = {"_configured", "_read_only_commands", "default"}


def _same(value: Any, configured: Any) -> bool:
    if isinstance(value, frozenset):
        return value == frozenset(configured) and len(value) == len(configured)
    if isinstance(value, tuple):
        return value == tuple(configured)
    return bool(value == configured)


@pytest.fixture
def configured() -> Iterator[None]:
    """Whatever a test configures is put back from the files on disk afterwards."""
    try:
        yield
    finally:
        hooks.configure()


def _document(**guardrails: Any) -> dict[str, Any]:
    document = project_config.resolve(project_config.load_defaults(), None)
    commands = guardrails.pop("commands", {})
    document["guardrails"].update(guardrails)
    document["guardrails"]["commands"].update(commands)
    return document


def _guard(tmp_path: Path) -> Guardrail:
    return Guardrail(role="developer[S-1]", allowed_tools={"bash"}, workspace=tmp_path)


def test_tables_equal_the_project_file() -> None:
    wrong = [
        f"hooks.{name}"
        for name, key in HOOK_TABLES.items()
        if not _same(getattr(hooks, name), GUARDRAILS[key])
    ]
    wrong += [
        f"hooks.{name}"
        for name, key in HOOK_COMMAND_TABLES.items()
        if not _same(getattr(hooks, name), COMMANDS[key])
    ]
    wrong += [
        f"build_commands.{name}"
        for name, key in PARSER_TABLES.items()
        if not _same(getattr(build_commands, name), COMMANDS[key])
    ]
    assert wrong == []
    assert hooks.READ_ONLY_COMMANDS == {
        "file_editor": frozenset(GUARDRAILS["read_only_file_editor_commands"])
    }
    assert answers.TEMPORARY_ROOTS == tuple(GUARDRAILS["temporary_roots"])
    assert answers.SHELL_TOOLS == tuple(GUARDRAILS["shell_tools"])
    # Every table of the two sections is read by a name above: nothing in the file is decoration.
    read = set(HOOK_TABLES.values()) | {
        "read_only_file_editor_commands",
        "temporary_roots",
        "shell_tools",
        "efs_root",
        "commands",
        "breaker_tools",
    }
    assert set(GUARDRAILS) == read
    assert tool_breaker.breaker_tools() == tuple(GUARDRAILS["breaker_tools"])
    assert set(COMMANDS) == set(HOOK_COMMAND_TABLES.values()) | set(PARSER_TABLES.values())
    # Derived tables follow their sources.
    assert build_commands.BUILD_WORDS == build_commands.MAVEN_WORDS | build_commands.NODE_WORDS
    assert hooks.MAVEN_WORDS is build_commands.MAVEN_WORDS


def test_every_rule_is_enabled_by_default_in_todays_order() -> None:
    assert GUARDRAILS["rules"] == [
        hooks.RULE_GIT,
        hooks.RULE_INSTALL,
        hooks.RULE_BACKGROUND,
        hooks.RULE_EFS,
        hooks.RULE_THREADS,
        hooks.RULE_FIND,
        hooks.RULE_WAIT,
        hooks.RULE_CLONE,
        hooks.RULE_SCOPE,
    ]


def test_rule_removed_from_the_enabled_list_is_not_applied(
    tmp_path: Path, configured: None
) -> None:
    guard = _guard(tmp_path)
    with pytest.raises(GuardrailViolation) as refused:
        guard.check_call("bash", {"command": "git stash"})
    assert refused.value.rule == hooks.RULE_GIT
    with pytest.raises(GuardrailViolation) as installed:
        guard.check_call("bash", {"command": "mvn -o -q -pl a install"})
    assert installed.value.rule == hooks.RULE_INSTALL

    rules = [rule for rule in GUARDRAILS["rules"] if rule != hooks.RULE_GIT]
    hooks.configure(_document(rules=rules))
    guard.check_call("bash", {"command": "git stash"})
    # The other rules are still applied.
    with pytest.raises(GuardrailViolation) as still:
        guard.check_call("bash", {"command": "mvn -o -q -pl a install"})
    assert still.value.rule == hooks.RULE_INSTALL

    hooks.configure()
    with pytest.raises(GuardrailViolation):
        guard.check_call("bash", {"command": "git stash"})


def test_an_unknown_rule_name_is_refused_by_name(configured: None) -> None:
    with pytest.raises(ValueError, match="no-such-rule"):
        hooks.configure(_document(rules=["git", "no-such-rule"]))


def test_git_verb_added_by_an_operator_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: None
) -> None:
    guard = _guard(tmp_path)
    guard.check_call("bash", {"command": "git rebase main"})

    operator = tmp_path / "operator.toml"
    verbs = [*GUARDRAILS["tree_mutating_git"], "rebase"]
    operator.write_text(f"[guardrails]\ntree_mutating_git = {verbs!r}\n", encoding="utf-8")
    monkeypatch.setenv(project_config.CONFIG_PATH_ENV, str(operator))
    hooks.configure()
    assert hooks.TREE_MUTATING_GIT == tuple(verbs)
    with pytest.raises(GuardrailViolation) as refused:
        guard.check_call("bash", {"command": "git rebase main"})
    assert refused.value.rule == hooks.RULE_GIT
    # The verbs the project file names are still refused.
    with pytest.raises(GuardrailViolation):
        guard.check_call("bash", {"command": "git checkout ."})


def test_parser_word_added_by_an_operator_is_read(configured: None) -> None:
    assert not build_commands.is_build_command("mvnd -o test")
    words = [*COMMANDS["maven_words"], "mvnd"]
    hooks.configure(_document(commands={"maven_words": words}))
    assert build_commands.is_build_command("mvnd -o test")
    assert "mvnd" in build_commands.BUILD_WORDS
    assert hooks.MAVEN_WORDS is build_commands.MAVEN_WORDS


def test_toolchain_records_equal_the_project_file() -> None:
    fields = (
        "test_literal",
        "whole_literal",
        "report_globs",
        "cache_env",
        "cache_container_dir",
        "path_prefix",
        "build_output_dirs",
    )
    assert set(toolchain.TOOLCHAINS) == set(project_config.default("toolchains"))
    for name, record in toolchain.TOOLCHAINS.items():
        table = project_config.default(f"toolchains.{name}")
        # The Node table also lists the majors an .nvmrc may select for the gate.
        gate_only = {"gate_majors"} if name == "node" else set()
        assert set(table) == {*fields, "sandbox_image", *gate_only}
        assert record.name == name
        assert record.default_sandbox_image == table["sandbox_image"]
        for field in fields:
            assert _same(getattr(record, field), table[field]), (name, field)
    assert hooks.BUILD_OUTPUT_DIRS == frozenset(
        d for t in toolchain.TOOLCHAINS.values() for d in t.build_output_dirs
    )


def test_efs_root_is_the_agentcore_scope_value(tmp_path: Path) -> None:
    assert hooks.DEFAULT_EFS_ROOT == project_config.default("guardrails.efs_root", "agentcore")
    assert hooks.DEFAULT_EFS_ROOT == "/mnt/aa"
    # No shared file system is named outside AgentCore.
    assert project_config.default("guardrails.efs_root") == ""
    assert project_config.default("guardrails.efs_root", "local") == ""
    assert _guard(tmp_path).efs_root == hooks.DEFAULT_EFS_ROOT


def test_tables_are_not_literals() -> None:
    """The names above are bound from the project file, not written in the modules."""
    import ast
    import inspect

    for module, names in (
        (hooks, {*HOOK_TABLES, *HOOK_COMMAND_TABLES, "READ_ONLY_COMMANDS", "DEFAULT_EFS_ROOT"}),
        (build_commands, set(PARSER_TABLES)),
        (answers, {"TEMPORARY_ROOTS", "SHELL_TOOLS"}),
    ):
        tree = ast.parse(Path(inspect.getsourcefile(module) or "").read_text(encoding="utf-8"))
        literal: list[str] = []
        for node in tree.body:
            targets: list[ast.expr] = []
            value: ast.expr | None = None
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign):
                targets, value = [node.target], node.value
            for target in targets:
                if isinstance(target, ast.Name) and target.id in names and value is not None:
                    read = isinstance(value, ast.Call) and (
                        (isinstance(value.func, ast.Name) and value.func.id in READERS)
                        or (isinstance(value.func, ast.Attribute) and value.func.attr in READERS)
                    )
                    if not read:
                        literal.append(f"{module.__name__}.{target.id}")
        assert literal == []
