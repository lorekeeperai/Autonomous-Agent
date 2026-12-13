"""Package data in the role images.

The image installs this package as a wheel, so the `.md` files the two `__file__`-relative loaders
(`roles/factory.load_prompt`, `grounding/guidance.read_repo_file`) read reach it only when
`pyproject.toml` declares them as package data; a missing one ends a role with
`FileNotFoundError: no prompt file for role …`. These tests pin, without building a wheel or running a
container: the declaration covers every data file on disk and nothing else, the runtime's own list
(`autonomous_agent.package_data`) equals the declared files, the self-check names a missing file, and
the image build and the smoke run that check.
"""

from __future__ import annotations

import re
import shutil
import tomllib
from pathlib import Path

import pytest

from autonomous_agent import package_data
from autonomous_agent.package_data import (
    HARNESS_PROMPT_FILES,
    PROMPT_NAMES,
    main,
    missing_data_files,
    runtime_data_files,
)

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "autonomous_agent"
IMAGES = PACKAGE / "images"
#: What an image is built from and nothing reads at run time.
IMAGE_BUILD_INPUTS = (
    IMAGES,
    PACKAGE / "harness" / "arm_image",
    PACKAGE / "harness" / "native_module_smoke.sh",
)
#: The self-check as the Dockerfile and `build.sh` spell it - the venv's interpreter, the module.
CHECK_LITERAL = "/opt/aa/venv/bin/python -m autonomous_agent.package_data"
DOCUMENTS = ("README.md", "docs/gotchas.md", "docs/architecture.md")


def _declared_patterns() -> list[str]:
    with (ROOT / "pyproject.toml").open("rb") as fh:
        data = tomllib.load(fh)
    patterns = data["tool"]["setuptools"]["package-data"]["autonomous_agent"]
    assert patterns, "pyproject.toml declares package data for autonomous_agent"
    return list(patterns)


def _declared_files() -> dict[str, set[Path]]:
    """Every file each declared pattern matches on disk, glob semantics (no `/` crossing)."""
    return {
        pattern: {p.resolve() for p in PACKAGE.glob(pattern)} for pattern in _declared_patterns()
    }


def _data_files_on_disk() -> set[Path]:
    """Every non-Python file under the package except the image build inputs and caches."""
    return {
        p.resolve()
        for p in PACKAGE.rglob("*")
        if p.is_file()
        and p.suffix not in (".py", ".pyc")
        and "__pycache__" not in p.parts
        and not any(p == entry or entry in p.parents for entry in IMAGE_BUILD_INPUTS)
    }


def _uncommented(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def _smoke_block(build: str) -> str:
    match = re.search(r"(?ms)^smoke\(\)\s*\{\n(.*?)^\}", build)
    assert match, "build.sh defines smoke()"
    return match.group(1)


def test_every_runtime_data_file_is_declared_package_data() -> None:
    declared = _declared_files()
    on_disk = _data_files_on_disk()
    assert on_disk, "the package carries data files"
    covered = set().union(*declared.values())
    undeclared = sorted(str(p.relative_to(PACKAGE)) for p in on_disk - covered)
    assert not undeclared, f"data files no package-data pattern matches: {undeclared}"
    for pattern, files in declared.items():
        assert files, f"pattern {pattern!r} matches no file"
    assert not any(
        p == entry.resolve() or entry.resolve() in p.parents
        for p in covered
        for entry in IMAGE_BUILD_INPUTS
    ), "an image build input is not runtime data"


def test_runtime_data_files_are_exactly_the_declared_files() -> None:
    declared = set().union(*_declared_files().values())
    resolved = {p.resolve() for p in runtime_data_files()}
    assert resolved == declared
    # The count includes the project configuration file, `defaults.toml`.
    assert len(runtime_data_files()) == len(resolved) == 22
    assert set(PROMPT_NAMES) == {p.stem for p in (PACKAGE / "grounding" / "prompts").glob("*.md")}
    assert {PACKAGE / "harness" / name for name in HARNESS_PROMPT_FILES} == set(
        (PACKAGE / "harness" / "prompts").glob("*.md")
    )
    assert missing_data_files() == []


def test_missing_data_files_names_a_removed_prompt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy = tmp_path / "autonomous_agent"
    shutil.copytree(PACKAGE / "grounding" / "prompts", copy / "grounding" / "prompts")
    shutil.copytree(PACKAGE / "guidance", copy / "guidance")
    shutil.copytree(PACKAGE / "harness" / "prompts", copy / "harness" / "prompts")
    shutil.copy(PACKAGE / "defaults.toml", copy / "defaults.toml")
    assert missing_data_files(copy) == []
    assert main(["--package-dir", str(copy)]) == 0
    assert "22 files present" in capsys.readouterr().out
    removed = copy / "grounding" / "prompts" / "business_research.md"
    removed.unlink()
    assert missing_data_files(copy) == [removed]
    assert main(["--package-dir", str(copy)]) == 1
    captured = capsys.readouterr()
    assert f"missing: {removed}" in captured.err
    assert main([]) == 0, "the checkout has every file"


def test_the_image_build_and_the_smoke_run_the_check() -> None:
    base = _uncommented((IMAGES / "base.Dockerfile").read_text())
    assert "USER agent" in base
    after_user = base.split("USER agent", 1)[1]
    assert CHECK_LITERAL in after_user, "the base image runs the self-check as uid 1000"
    assert "import autonomous_agent.agent_main" in after_user, "the import check stays"
    smoke = _smoke_block(_uncommented((IMAGES / "build.sh").read_text()))
    assert CHECK_LITERAL in smoke, "the smoke runs the self-check under the dispatcher's hardening"
    assert package_data.__doc__ and "self-check" in package_data.__doc__


def test_the_documents_name_the_rule() -> None:
    for name in DOCUMENTS:
        text = (ROOT / name).read_text()
        assert "package-data" in text or "package data" in text, f"{name} names the rule"


def test_exit_criteria_package_data_in_the_role_images(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """(1) every data file is declared and every pattern matches; (2) the runtime list equals the
    declared files; (3) the self-check names a missing file; (4) the build and the smoke run it;
    (5) the documents name the rule."""
    test_every_runtime_data_file_is_declared_package_data()
    test_runtime_data_files_are_exactly_the_declared_files()
    test_missing_data_files_names_a_removed_prompt(tmp_path, capsys)
    test_the_image_build_and_the_smoke_run_the_check()
    test_the_documents_name_the_rule()
