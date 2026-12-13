"""The suite never reads the operator's own `autonomous_agent.toml` through the process
environment.

The wired modules bind tables from `project_config.merged()` at import, and readers that are
given no environment mapping read the process environment: with the operator's real file in the
working directory, an `[agents]`, `[guardrails]` or `[harness]` key written there tomorrow would
turn tests red on arithmetic - the class the pricing cache was isolated for at the root
`conftest.py`. The root `conftest.py` therefore names a file that does not exist in `AA_CONFIG`
before either package is imported. A test of an operator file writes its own and names it.
"""

from __future__ import annotations

import os
from pathlib import Path

from autonomous_agent import project_config


def test_the_session_names_an_operator_file_that_does_not_exist() -> None:
    named = os.environ.get(project_config.CONFIG_PATH_ENV)
    assert named, "the root conftest.py pins AA_CONFIG for the session"
    assert not Path(named).exists()
    assert project_config.operator_path() == Path(named)
    assert project_config.load_operator() == {}
    assert project_config.merged() == project_config.load_defaults()


def test_the_session_names_a_retired_deploy_file_that_does_not_exist() -> None:
    """An operator's checkout may hold a git-ignored deploy-only file that every deploy command
    refuses - so the session names a missing one, and no layer of the loader reads such a file at all.
    """
    from extensions.agentcore import deploy_config

    retired = deploy_config.RETIRED_PATH
    assert retired.name == ".aa-tests-no-agentcore-file.toml"
    assert not retired.exists()
    assert not hasattr(project_config, "LEGACY_AGENTCORE_PATH")


def test_import_bound_tables_are_the_project_files() -> None:
    from autonomous_agent.guardrails import hooks

    assert tuple(project_config.default("guardrails.tree_mutating_git")) == hooks.TREE_MUTATING_GIT
    assert set(project_config.default("guardrails.rules")) == set(hooks.ENABLED_RULES)
