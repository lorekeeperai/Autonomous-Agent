"""The children's Maven brief on a multirepo workspace. With `estate_source` set the workspace is
a trial root - the start repository as
`<start_repo>/`, every clone under `scratch/<repo>/`, each its own Maven project - so the brief says to
build inside the repository's own directory without `-pl`; the mono brief is the default one.
"""

from __future__ import annotations

from autonomous_agent.roles.factory import _developer_build_steps
from autonomous_agent.toolchain import MAVEN, NODE


def test_the_multirepo_maven_brief_builds_inside_the_repository() -> None:
    text = _developer_build_steps("S-1", True, MAVEN, multirepo=True)
    assert "cd <start_repo> && mvn -o -q test" in text
    assert "cd scratch/<repo> && mvn -o -q test" in text
    assert "without `-pl`" in text
    assert "aggregator" in text
    assert "-pl <module> -am" not in text


def test_the_mono_maven_brief_is_unchanged() -> None:
    assert _developer_build_steps("S-1", True, MAVEN) == _developer_build_steps(
        "S-1", True, MAVEN, multirepo=False
    )
    assert "mvn -o -q -pl <module> -am test" in _developer_build_steps("S-1", True, MAVEN)


def test_the_node_brief_ignores_the_flag() -> None:
    assert _developer_build_steps("S-1", True, NODE, multirepo=True) == _developer_build_steps(
        "S-1", True, NODE
    )
