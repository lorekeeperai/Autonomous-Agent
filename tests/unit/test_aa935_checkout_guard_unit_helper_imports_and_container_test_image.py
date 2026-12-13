"""(a) A measurement script cannot silently read the recorded runs with another checkout's code -
run from a worktree without the path set it would import the main checkout's package; (b) a
harness test imports, from the suites, only a test module, a support module or a package - a
shared fixture lives in one of those, and an import of any other module fails naming the file and
the module; (c) the container test removes the helper image only when the test itself pulled it.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

import autonomous_agent
from tests.harness import recorded_runs
from tests.harness import (
    test_aa921_stop_against_the_real_loop_trace_harvest_and_module_list as container_test,
)

REPO = Path(__file__).resolve().parents[2]

# --- (a) the checkout guard -----------------------------------------------------------------------


def _checkout(root: Path) -> Path:
    (root / "autonomous_agent").mkdir(parents=True)
    (root / "autonomous_agent" / "__init__.py").write_text("")
    (root / "tests").mkdir()
    return root


def test_the_guard_is_silent_where_the_package_is_the_working_tree_s() -> None:
    # This run: pytest in a checkout (the main one or a worktree) imports that checkout's code.
    assert recorded_runs.checkout_guard() == Path(autonomous_agent.__file__).resolve().parents[1]
    assert recorded_runs.checkout_guard(cwd=REPO / "tests" / "harness") is not None


def test_the_guard_refuses_a_package_of_another_checkout(tmp_path: Path) -> None:
    main = _checkout(tmp_path / "main")
    worktree = _checkout(main / ".sdd" / "worktrees" / "unit-one")
    package = main / "autonomous_agent" / "__init__.py"

    assert recorded_runs.checkout_guard(cwd=main, package_file=package) == main
    with pytest.raises(recorded_runs.CheckoutMismatch) as caught:
        recorded_runs.checkout_guard(cwd=worktree / "tests", package_file=package)
    said = str(caught.value)
    assert str(worktree) in said and str(main) in said and "PYTHONPATH=." in said
    # The worktree's own package under the worktree is what a script there must import.
    own = worktree / "autonomous_agent" / "__init__.py"
    assert recorded_runs.checkout_guard(cwd=worktree, package_file=own) == worktree


def test_a_directory_in_no_checkout_claims_nothing(tmp_path: Path) -> None:
    package = _checkout(tmp_path / "main") / "autonomous_agent" / "__init__.py"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    assert recorded_runs.checkout_guard(cwd=elsewhere, package_file=package) is None


def test_the_reads_of_the_recorded_runs_call_the_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(recorded_runs, "checkout_guard", lambda: calls.append(1))
    (tmp_path / "run-one").mkdir()

    recorded_runs.run_dirs(tmp_path)
    recorded_runs.pinned_runs(("run-one",), root=tmp_path)
    recorded_runs.sweep_streams(root=tmp_path)
    assert len(calls) == 3
    gotchas = (REPO / "docs" / "gotchas.md").read_text(encoding="utf-8")
    assert "checkout_guard" in gotchas and "PYTHONPATH=." in gotchas


# --- (b) what a harness test imports from the suites ----------------------------------------------

#: The modules of the suites, beside the test modules and the `*_support` modules, that hold
#: shared fixtures and helpers.
SUPPORT_MODULES = frozenset(
    {
        "preflight_fakes",
        "_preflight_fakes",
        "recorded_runs",
        "insights_tool",
        "gate_rows_support",
        "corpus_estate",
        "dump_keys",
        "role_factory_source",
        "conftest",
    }
)
SUITES: tuple[str, ...] = ("tests",)


def _in_suites(module: str, suites: tuple[str, ...]) -> bool:
    return any(module == suite or module.startswith(f"{suite}.") for suite in suites)


def _is_module(root: Path, module: str) -> bool:
    path = root.joinpath(*module.split("."))
    return path.is_dir() or path.with_suffix(".py").is_file()


def suite_imports(
    directory: Path, suites: tuple[str, ...] = SUITES, root: Path = REPO
) -> set[tuple[str, str]]:
    """`(file name, module)` for every import from `suites` in the test files of `directory`.
    `from package import name` names the module `package.name` when `name` is a module under
    `root`, else the package itself."""
    found: set[tuple[str, str]] = set()
    for path in sorted(directory.glob("*.py")):
        package = ".".join(path.parent.relative_to(root).parts) if path.is_relative_to(root) else ""
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parent = package.split(".")[: len(package.split(".")) - node.level + 1]
                    base = ".".join([*parent, *([base] if base else [])])
                for alias in node.names:
                    inner = f"{base}.{alias.name}"
                    modules.append(inner if _is_module(root, inner) else base)
            found.update((path.name, module) for module in modules if _in_suites(module, suites))
    return found


def allowed_from_the_suites(module: str, root: Path = REPO) -> bool:
    """Whether a test file may import `module` of the suites: a test module, a support module
    or a package."""
    name = module.rsplit(".", 1)[-1]
    return (
        name.startswith("test_")
        or name.endswith("_support")
        or name in SUPPORT_MODULES
        or root.joinpath(*module.split(".")).is_dir()
    )


def assert_only_test_and_support_modules_are_imported(
    directory: Path, suites: tuple[str, ...] = SUITES, root: Path = REPO
) -> None:
    refused = sorted(
        f"{file} imports {module}"
        for file, module in suite_imports(directory, suites, root)
        if not allowed_from_the_suites(module, root)
    )
    assert refused == [], (
        "a test file imports, from the suites, a module that is neither a test module "
        "(test_*.py), a support module (*_support.py or one of SUPPORT_MODULES) nor a package: "
        + "; ".join(refused)
    )


def _suite(root: Path, files: dict[str, str]) -> Path:
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root / "tests" / "harness"


def test_the_scan_reads_every_spelling_of_the_import(tmp_path: Path) -> None:
    directory = _suite(
        tmp_path,
        {
            "tests/__init__.py": "",
            "tests/unit/__init__.py": "NAME = 1\n",
            "tests/unit/helper_c.py": "",
            "tests/harness/__init__.py": "",
            "tests/harness/recorded_runs.py": "",
            "tests/harness/test_one.py": (
                "from tests.unit.helper_a import x\n"
                "import tests.unit.helper_b\n"
                "def inner():\n"
                "    from tests.unit import helper_c, NAME\n"
                "from tests.unitary import nothing\n"
                "from tests.harness import (\n    recorded_runs as runs,\n)\n"
                "from . import recorded_runs\n"
                "from .launch_support import task\n"
                "from elsewhere.tests import other\n"
            ),
        },
    )
    assert suite_imports(directory, ("tests",), tmp_path) == {
        ("test_one.py", "tests.unit.helper_a"),
        ("test_one.py", "tests.unit.helper_b"),
        ("test_one.py", "tests.unit.helper_c"),
        ("test_one.py", "tests.unit"),
        ("test_one.py", "tests.unitary"),
        ("test_one.py", "tests.harness.recorded_runs"),
        ("test_one.py", "tests.harness.launch_support"),
    }
    assert suite_imports(directory, ("tests.unit",), tmp_path) == {
        ("test_one.py", "tests.unit.helper_a"),
        ("test_one.py", "tests.unit.helper_b"),
        ("test_one.py", "tests.unit.helper_c"),
        ("test_one.py", "tests.unit"),
    }


def test_a_test_module_a_support_module_and_a_package_may_be_imported(tmp_path: Path) -> None:
    directory = _suite(
        tmp_path,
        {
            "tests/unit/__init__.py": "",
            "tests/unit/test_shared.py": "",
            "tests/unit/new_support.py": "",
            "tests/harness/test_one.py": (
                "from tests.unit.test_shared import fixture_a\n"
                "from tests.unit.new_support import fixture_b\n"
                "from tests.unit import new_support\n"
                "import tests.unit\n"
                + "".join(f"from tests.unit.{name} import x\n" for name in sorted(SUPPORT_MODULES))
            ),
        },
    )
    assert_only_test_and_support_modules_are_imported(directory, ("tests",), tmp_path)


def test_an_import_of_another_module_of_the_suites_fails_naming_file_and_module(
    tmp_path: Path,
) -> None:
    directory = _suite(
        tmp_path,
        {
            "tests/unit/__init__.py": "",
            "tests/unit/helpers.py": "",
            "tests/harness/test_one.py": "from tests.unit.test_shared import fixture_a\n",
            "tests/harness/test_two.py": "from tests.unit import helpers\n",
            "tests/harness/test_three.py": "from tests.unit.support_of_mine import y\n",
        },
    )
    with pytest.raises(AssertionError) as caught:
        assert_only_test_and_support_modules_are_imported(directory, ("tests",), tmp_path)
    said = str(caught.value)
    assert "test_two.py imports tests.unit.helpers" in said
    assert "test_three.py imports tests.unit.support_of_mine" in said
    assert "test_one.py" not in said


def test_a_harness_test_imports_only_test_and_support_modules_of_the_suites() -> None:
    assert suite_imports(REPO / "tests" / "harness"), "the scan finds the suite's imports"
    assert_only_test_and_support_modules_are_imported(REPO / "tests" / "harness")


# --- (c) the container test's helper image --------------------------------------------------------


class _Runner:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **_: Any) -> Any:
        self.calls.append(list(argv))

        class Done:
            returncode = 0

        return Done()


def test_the_helper_image_is_removed_only_when_the_test_pulled_it() -> None:
    runner = _Runner()

    container_test._remove_pulled_image("docker", pulled=False, runner=runner)
    assert runner.calls == [], "an image that was already here is never removed"
    container_test._remove_pulled_image("docker", pulled=True, runner=runner)
    assert runner.calls == [["docker", "rmi", container_test.HELPER_IMAGE]]


def test_the_image_check_says_whether_it_pulled() -> None:
    present, absent = _Runner(), _Runner()
    assert container_test._image_ready("docker", runner=present) == (True, False)
    assert present.calls == [["docker", "image", "inspect", container_test.HELPER_IMAGE]]

    def missing_then_pulled(argv: list[str], **kw: Any) -> Any:
        done = absent(argv, **kw)
        done.returncode = 1 if argv[1] == "image" else 0
        return done

    assert container_test._image_ready("docker", runner=missing_then_pulled) == (True, True)
    assert absent.calls[-1] == ["docker", "pull", "-q", container_test.HELPER_IMAGE]
    source = Path(container_test.__file__).read_text(encoding="utf-8")
    body = source.split("def test_a_real_container_of_the_run_is_found_and_removed", 1)[1]
    assert "_remove_pulled_image(runtime, pulled=pulled)" in body.split("finally:", 1)[1]
