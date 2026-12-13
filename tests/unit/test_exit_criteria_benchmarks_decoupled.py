"""The project does not depend on its benchmark directory.

Nothing outside the benchmark directory imports, runs, reads or names anything under it, and the
project works with the directory removed. Each check compares what it finds with the entries of
`benchmarks_boundary_open.json` beside this file - the offenders still open. An offender that is
not listed fails, and so does a listed entry that is clean, so the list only shrinks; when the
file is absent every list is empty.

`python tests/unit/test_exit_criteria_benchmarks_decoupled.py --record` rewrites the list from
the tree.
"""

from __future__ import annotations

import ast
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from autonomous_agent import processes

ROOT = Path(__file__).resolve().parents[2]
OPEN_FILE = Path(__file__).with_name("benchmarks_boundary_open.json")
#: The directory, and the package, the project must not depend on.
NAME = "benchmarks"
#: Not rewritten: the development record, whose history names the directory, and the documents
#: of a recorded run, which name the directory the run was made in.
EXEMPT_DIRS = (".sdd", "docs/arm-x-deliverables")
#: The files that hold the rule itself.
EXEMPT_FILES = (
    "tests/unit/test_exit_criteria_benchmarks_decoupled.py",
    "tests/unit/benchmarks_boundary_open.json",
)
PRODUCT_PACKAGES = ("autonomous_agent", "extensions")
PRUNED = {".git", ".venv", "__pycache__", "runs", "artifacts", "node_modules"}

#: Python source that makes the package unimportable in the process that runs it, wherever a
#: copy of it sits on the import path.
#: The error is the one a missing package raises, so a plugin of the package that is installed
#: in the environment is left out by the harness as a plugin whose package is gone.
BLOCKER = f"""
import importlib.abc, sys
class BoundaryBlocked(ModuleNotFoundError):
    pass
class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == {NAME!r} or fullname.startswith({NAME + "."!r}):
            raise BoundaryBlocked(fullname, name=fullname)
        return None
sys.meta_path.insert(0, _Blocker())
"""

#: Imports every named module with the package blocked and prints, as JSON, the modules whose
#: import reached it.
IMPORT_PROBE = BLOCKER + """
import importlib, json
def reached(error):
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if type(error).__name__ == "BoundaryBlocked":
            return True
        error = error.__cause__ or error.__context__
    return False
blocked = []
for name in json.loads(sys.stdin.read()):
    try:
        importlib.import_module(name)
    except BaseException as error:
        if reached(error):
            blocked.append(name)
print("RESULT " + json.dumps(blocked))
"""

#: The commands that must print their usage with the directory removed: name -> (kind, target,
#: arguments); an `entry` is a module whose `main` is the console script.
COMMANDS = {
    "autonomous-agent --help": ("entry", "autonomous_agent.cli", ["--help"]),
    "local_arm_run.py --help": ("path", "local_arm_run.py", ["--help"]),
    "client --help": ("module", "extensions.agentcore.client", ["--help"]),
}


def tracked_files(root: Path = ROOT) -> list[str]:
    """The project's files, relative and posix: git's index, else a walk of the tree."""
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=False
    )
    if listed.returncode == 0 and listed.stdout:
        names = [name for name in listed.stdout.decode("utf-8").split("\0") if name]
        return sorted(name for name in names if (root / name).is_file())
    found: list[str] = []
    for directory, subdirs, files in os.walk(root):
        subdirs[:] = [d for d in subdirs if d not in PRUNED and not d.endswith(".egg-info")]
        for name in files:
            found.append((Path(directory) / name).relative_to(root).as_posix())
    return sorted(found)


def outside(names: list[str]) -> list[str]:
    """`names` without the directory itself and without the exempt paths."""
    skipped = tuple(f"{directory}/" for directory in (NAME, *EXEMPT_DIRS))
    return [n for n in names if not n.startswith(skipped) and n not in EXEMPT_FILES]


def files_naming_it(root: Path = ROOT) -> list[str]:
    """The files outside the directory whose content names it."""
    offenders = []
    needle = NAME.encode("utf-8")
    for name in outside(tracked_files(root)):
        if needle in (root / name).read_bytes():
            offenders.append(name)
    return offenders


def _imports_it(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name == NAME or a.name.startswith(NAME + ".") for a in node.names):
                return True
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and (node.module == NAME or node.module.startswith(NAME + "."))
        ):
            return True
    return False


def files_importing_it(root: Path = ROOT) -> list[str]:
    """The Python files outside the directory with an import of the package at any depth."""
    offenders = []
    for name in outside(tracked_files(root)):
        if name.endswith(".py"):
            tree = ast.parse((root / name).read_text(encoding="utf-8"), filename=name)
            if _imports_it(tree):
                offenders.append(name)
    return offenders


def product_modules(root: Path = ROOT) -> list[str]:
    """Every importable module of the product packages; entry modules are run, not imported."""
    modules = []
    for name in tracked_files(root):
        if not name.endswith(".py") or not name.startswith(
            tuple(f"{p}/" for p in PRODUCT_PACKAGES)
        ):
            continue
        parts = Path(name).with_suffix("").parts
        if parts[-1] == "__main__":
            continue
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if all(part.isidentifier() for part in parts):
            modules.append(".".join(parts))
    return sorted(modules)


def modules_reaching_it(root: Path = ROOT) -> list[str]:
    """The product modules whose import reaches the package, with the package unimportable."""
    done = processes.run(
        [sys.executable, "-c", IMPORT_PROBE],
        input=json.dumps(product_modules(root)),
        capture_output=True,
        text=True,
        cwd=root,
        check=False,
    )
    results = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert (
        results
    ), f"the import probe printed no result:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}"
    return sorted(json.loads(results[-1].removeprefix("RESULT ")))


def copy_without_it(destination: Path, root: Path = ROOT) -> Path:
    """The project's files, the directory and the exempt directories left out, under `destination`."""
    for name in outside(tracked_files(root)):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, target)
    return destination


def commands_failing_without_it(tree: Path) -> list[str]:
    """The commands that do not exit 0 in `tree`, a copy without the directory."""
    failing = []
    for label, (kind, target, arguments) in COMMANDS.items():
        if kind == "entry":
            call = (
                f"import importlib\nraise SystemExit(importlib.import_module({target!r}).main())\n"
            )
        else:
            runner = "run_module" if kind == "module" else "run_path"
            call = f"import runpy\nrunpy.{runner}({target!r}, run_name='__main__')\n"
        program = (
            BLOCKER
            + f"sys.path.insert(0, {str(tree)!r})\n"
            + f"sys.argv = [{target!r}, *{arguments!r}]\n"
            + call
        )
        done = processes.run(
            [sys.executable, "-c", program], capture_output=True, text=True, cwd=tree, check=False
        )
        if done.returncode != 0 or "usage:" not in done.stdout:
            failing.append(label)
    return failing


def wheel_packages_of_it(root: Path = ROOT) -> list[str]:
    """The packages of the directory that the root distribution's discovery would carry."""
    find = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"][
        "setuptools"
    ]["packages"]["find"]
    include, exclude = find.get("include", ["*"]), find.get("exclude", [])
    packages = [
        package
        for package in (
            ".".join(init.parent.relative_to(root).parts) for init in root.glob("*/**/__init__.py")
        )
        if any(fnmatch.fnmatchcase(package, pattern) for pattern in include)
        and not any(fnmatch.fnmatchcase(package, pattern) for pattern in exclude)
    ]
    found = [p for p in packages if p == NAME or p.startswith(NAME + ".")]
    return [NAME] if found else []


def still_open() -> dict[str, list[str]]:
    """The recorded offenders by check; nothing when the list is gone."""
    if not OPEN_FILE.is_file():
        return {}
    return {key: list(value) for key, value in json.loads(OPEN_FILE.read_text("utf-8")).items()}


def compare(check: str, found: list[str]) -> None:
    listed = set(still_open().get(check, []))
    new = sorted(set(found) - listed)
    cleaned = sorted(listed - set(found))
    assert not new, f"{check}: not on the open list and depending on {NAME}/: {new[:20]}"
    assert not cleaned, f"{check}: clean now, remove from {OPEN_FILE.name}: {cleaned[:20]}"


def test_exit_criteria_no_file_outside_benchmarks_names_it() -> None:
    compare("names", files_naming_it())


def test_exit_criteria_no_import_of_benchmarks_outside_it() -> None:
    compare("imports", files_importing_it())


def test_exit_criteria_product_imports_with_benchmarks_blocked() -> None:
    compare("blocked_imports", modules_reaching_it())


def test_exit_criteria_commands_answer_without_benchmarks(tmp_path: Path) -> None:
    compare("commands", commands_failing_without_it(copy_without_it(tmp_path / "tree")))


def test_exit_criteria_wheel_carries_no_benchmarks() -> None:
    compare("wheel", wheel_packages_of_it())


def record() -> dict[str, list[str]]:
    """Rewrite the open list from the tree; delete it when nothing is open."""
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        commands = commands_failing_without_it(copy_without_it(Path(scratch) / "tree"))
    found = {
        "names": files_naming_it(),
        "imports": files_importing_it(),
        "blocked_imports": modules_reaching_it(),
        "commands": commands,
        "wheel": wheel_packages_of_it(),
    }
    if any(found.values()):
        OPEN_FILE.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    elif OPEN_FILE.exists():
        OPEN_FILE.unlink()
    return found


if __name__ == "__main__":
    if sys.argv[1:] == ["--record"]:
        for check, entries in record().items():
            print(f"{check}: {len(entries)}")
    else:
        raise SystemExit("usage: test_exit_criteria_benchmarks_decoupled.py --record")


def test_exit_criteria_product_only_tests_with_a_plugin_installed(tmp_path: Path) -> None:
    """With a plugin of the blocked package installed the harness still imports, without it; a
    module that imports the package is still reported."""
    program = BLOCKER + f"""
import json
from importlib import metadata
real = metadata.entry_points
def entry_points(**selection):
    if selection.get("group") == "autonomous_agent.plugins":
        return [metadata.EntryPoint(name="blocked", value={NAME + ".plugin"!r}, group=selection["group"])]
    return real(**selection)
metadata.entry_points = entry_points
import autonomous_agent.harness as harness
print("RESULT " + json.dumps(list(harness.PLUGINS)))
"""
    done = processes.run(
        [sys.executable, "-c", program], capture_output=True, text=True, cwd=ROOT, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "RESULT []"

    (tmp_path / "reaches_it.py").write_text(f"import {NAME}\n", encoding="utf-8")
    (tmp_path / "stays_out.py").write_text("import json\n", encoding="utf-8")
    probe = processes.run(
        [
            sys.executable,
            "-c",
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n" + IMPORT_PROBE,
        ],
        input=json.dumps(["reaches_it", "stays_out"]),
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr[-2000:]
    assert probe.stdout.strip().splitlines()[-1] == 'RESULT ["reaches_it"]'
