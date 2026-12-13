"""A session builds against the estate's own libraries: what is planned, where the source is
found, what runs, what is recorded, and that a single reactor is left alone."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent import agent_main, estate_libraries
from autonomous_agent.corpus_registry.parents import read_pom
from autonomous_agent.nodes.test_preflight import recipe_document, recipe_page

GROUP = "org.example"


def _pom(
    artifact: str,
    dependencies: tuple[str, ...] = (),
    parent: str | None = None,
    packaging: str = "jar",
) -> str:
    parent_xml = (
        f"<parent><groupId>{GROUP}</groupId><artifactId>{parent}</artifactId>"
        "<version>1.0</version><relativePath/></parent>"
        if parent
        else ""
    )
    listed = "".join(
        f"<dependency><groupId>{GROUP}</groupId><artifactId>{name}</artifactId>"
        "<version>1.0</version></dependency>"
        for name in dependencies
    )
    return (
        '<?xml version="1.0"?><project xmlns="http://maven.apache.org/POM/4.0.0">'
        f"<modelVersion>4.0.0</modelVersion>{parent_xml}<groupId>{GROUP}</groupId>"
        f"<artifactId>{artifact}</artifactId><version>1.0</version>"
        f"<packaging>{packaging}</packaging><dependencies>{listed}</dependencies></project>"
    )


def _repository(root: Path, name: str, **pom: Any) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "pom.xml").write_text(_pom(name, **pom), encoding="utf-8")
    return directory


class Runner:
    """Stands in for the process launcher: records each call, answers `git` from a table of
    bare repositories and fails the installs of the libraries named in `failing`."""

    def __init__(self, bare: dict[str, str] | None = None, failing: tuple[str, ...] = ()) -> None:
        self.calls: list[tuple[list[str], str]] = []
        self.bare = bare or {}
        self.failing = failing

    def __call__(self, argv: list[str], **options: Any) -> Any:
        cwd = str(options.get("cwd") or "")
        self.calls.append((list(argv), cwd))
        if argv[0] == "git" and "show" in argv:
            name = Path(argv[1].split("=", 1)[1]).name.removesuffix(".git")
            return SimpleNamespace(returncode=0, stdout=self.bare[name], stderr="")
        if argv[0] == "git" and "clone" in argv:
            name = Path(argv[-2]).name.removesuffix(".git")
            Path(argv[-1]).mkdir(parents=True)
            (Path(argv[-1]) / "pom.xml").write_text(self.bare[name], encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        assert argv[0] == "mvn"
        assert (Path(cwd) / "pom.xml").is_file()
        failed = Path(cwd).name in self.failing
        return SimpleNamespace(
            returncode=1 if failed else 0, stdout="", stderr="cannot find symbol" if failed else ""
        )

    def installs(self) -> list[tuple[str, list[str]]]:
        return [(Path(cwd).name, argv) for argv, cwd in self.calls if argv[0] == "mvn"]


def _estate(tmp_path: Path) -> dict[str, Any]:
    root = tmp_path / "estate"
    names = {
        "billing-service": {
            "dependencies": ("shared-lib", "spring-core"),
            "parent": "estate-parent",
        },
        "shared-lib": {"dependencies": ("base-lib",)},
        "base-lib": {},
        "estate-parent": {"packaging": "pom"},
        "orders": {},
    }
    for name, pom in names.items():
        _repository(root, name, **pom)
    return {name: read_pom(root / name / "pom.xml") for name in names}


def test_the_plan_lists_the_estates_libraries_in_dependency_order_with_the_recipe_properties(
    tmp_path: Path,
) -> None:
    estate = _estate(tmp_path)
    installs, skipped = estate_libraries.plan(
        "billing-service",
        estate["billing-service"],
        estate,
        {"lombok.version": "1.18.34", "maven.repo.local": "/elsewhere", "bad name": "x"},
    )
    assert [i.library for i in installs] == ["estate-parent", "base-lib", "shared-lib"]
    assert skipped == []
    by_library = {i.library: i for i in installs}
    assert list(by_library["shared-lib"].argv) == [
        "mvn",
        "-B",
        "-o",
        "-q",
        "-Dlombok.version=1.18.34",
        "-DskipTests",
        "install",
    ]
    assert by_library["estate-parent"].pom_only and "-N" in by_library["estate-parent"].argv
    assert not by_library["base-lib"].pom_only and "-N" not in by_library["base-lib"].argv


def test_a_library_of_the_estate_without_readable_source_is_skipped_with_the_reason(
    tmp_path: Path,
) -> None:
    estate = _estate(tmp_path)
    reachable = {k: v for k, v in estate.items() if k not in ("shared-lib", "estate-parent")}
    installs, skipped = estate_libraries.plan(
        "billing-service",
        estate["billing-service"],
        reachable,
        names=["shared-lib", "estate-parent", "orders", "billing-service"],
    )
    assert installs == []
    assert skipped == [
        {"library": "estate-parent", "why": estate_libraries.WHY_NO_SOURCE},
        {"library": "shared-lib", "why": estate_libraries.WHY_NO_SOURCE},
    ]


def test_a_dependency_outside_the_estate_is_neither_installed_nor_skipped(tmp_path: Path) -> None:
    estate = _estate(tmp_path)
    installs, skipped = estate_libraries.plan(
        "orders", estate["orders"], estate, names=list(estate)
    )
    assert (installs, skipped) == ([], [])


def test_the_session_installs_each_library_once_from_the_workspace_and_the_estate_source(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    _repository(workspace, "billing-service", dependencies=("shared-lib",))
    _repository(workspace / "scratch", "orders", dependencies=("shared-lib", "base-lib"))
    changed = _repository(workspace / "scratch", "base-lib")
    (changed / "target").mkdir()
    source = tmp_path / "corpus" / "bare"
    for name in ("shared-lib", "base-lib", "billing-service"):
        (source / f"{name}.git").mkdir(parents=True)
    run = Runner(
        bare={
            "shared-lib": _pom("shared-lib", ("base-lib",)),
            "base-lib": _pom("base-lib"),
            "billing-service": _pom("billing-service", ("shared-lib",)),
        }
    )
    records = estate_libraries.prepare(
        workspace, estate_source=source, properties={"jacoco.skip": "true"}, run=run
    )
    assert records == [
        {"repository": "billing-service", "installed": ["base-lib", "shared-lib"], "skipped": []},
        {"repository": "orders", "installed": ["base-lib", "shared-lib"], "skipped": []},
    ]
    assert [name for name, _ in run.installs()] == ["base-lib", "shared-lib"]
    assert all("-Djacoco.skip=true" in argv for _, argv in run.installs())
    # The workspace's clone is the source of a library the run holds there; the bare repository
    # is cloned for the other; nothing is built inside the workspace.
    cloned = [Path(argv[-2]).name for argv, _ in run.calls if argv[:2] == ["git", "clone"]]
    assert cloned == ["shared-lib.git"]
    assert all(not cwd.startswith(str(workspace)) for _, cwd in run.calls if cwd)
    assert sorted(p.name for p in changed.iterdir()) == ["pom.xml", "target"]


def test_a_corpus_directory_beside_the_bare_repositories_is_a_source(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    _repository(workspace, "billing-service", dependencies=("shared-lib",))
    corpus = tmp_path / "corpus"
    _repository(corpus, "shared-lib")
    (corpus / "bare").mkdir()
    run = Runner()
    records = estate_libraries.prepare(workspace, estate_source=corpus / "bare", run=run)
    assert records[0]["installed"] == ["shared-lib"]
    assert not [argv for argv, _ in run.calls if argv[0] == "git"]


def test_a_failed_install_is_recorded_and_nothing_raises(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    _repository(workspace, "billing-service", dependencies=("shared-lib",))
    _repository(workspace / "scratch", "shared-lib")
    records = estate_libraries.prepare(workspace, run=Runner(failing=("shared-lib",)))
    assert records[0]["installed"] == []
    assert records[0]["skipped"][0]["library"] == "shared-lib"
    assert records[0]["skipped"][0]["why"].startswith(estate_libraries.WHY_FAILED)
    assert "cannot find symbol" in records[0]["skipped"][0]["why"]
    block = estate_libraries.failure_block(records)
    assert block is not None
    assert block["text"].startswith(estate_libraries.BLOCK_HEADING)
    assert "`billing-service` needs `shared-lib`" in block["text"]

    def broken(argv: list[str], **options: Any) -> Any:
        raise OSError("no such program")

    again = estate_libraries.prepare(workspace, run=broken)
    assert again[0]["skipped"][0]["why"].startswith(estate_libraries.WHY_FAILED)
    assert estate_libraries.prepare(tmp_path / "absent", run=broken) == []


def test_a_skip_for_want_of_source_is_no_failure_block() -> None:
    records = [
        {
            "repository": "billing-service",
            "installed": [],
            "skipped": [{"library": "shared-lib", "why": estate_libraries.WHY_NO_SOURCE}],
        }
    ]
    assert estate_libraries.failure_block(records) is None


def test_a_single_reactor_is_never_touched(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "pom.xml").write_text(_pom("reactor", packaging="pom"), encoding="utf-8")
    _repository(workspace, "module-a", dependencies=("module-b",))
    _repository(workspace, "module-b")
    run = Runner()
    assert estate_libraries.prepare(workspace, run=run) == []
    assert run.calls == []


def test_the_session_records_one_event_per_repository_and_hands_the_failure_on(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    shared = tmp_path / "shared"
    shared.mkdir()
    _repository(workspace, "billing-service", dependencies=("shared-lib", "base-lib"))
    _repository(workspace / "scratch", "shared-lib")
    _repository(workspace / "scratch", "base-lib")
    names = tmp_path / "names.txt"
    names.write_text("billing-service.git\nshared-lib\nbase-lib\n", encoding="utf-8")
    document, dropped = recipe_document(
        [
            SimpleNamespace(
                repository=".",
                command="mvn -B -o test -Dlombok.version=1.18.34",
                properties={"lombok.version": "1.18.34"},
                observed="",
            )
        ]
    )
    (shared / "build_recipe.md").write_text(recipe_page(document, dropped), encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ledger: Any = {"run_dir": str(run_dir), "run_id": "r"}
    settings = SimpleNamespace(estate_source=None, estate_names_file=str(names))
    run = Runner(failing=("base-lib",))
    block = agent_main.prepare_estate_libraries(
        settings, workspace, shared, ledger=ledger, run=run  # type: ignore[arg-type]
    )
    assert block is not None and "`base-lib`" in block["text"]
    assert all("-Dlombok.version=1.18.34" in argv for _, argv in run.installs())
    events = [
        json.loads(line)
        for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    mine = [e for e in events if e.get("phase") == "estate_libraries"]
    assert len(mine) == 1
    assert (mine[0]["node"], mine[0]["repository"]) == ("build", "billing-service")
    assert mine[0]["installed"] == ["shared-lib"]
    assert mine[0]["skipped"][0]["library"] == "base-lib"


def test_every_building_maven_session_prepares_the_libraries_before_the_agent_is_built() -> None:
    source = inspect.getsource(agent_main.run_agent)
    assert source.index("prepare_maven_snapshot(") < source.index("prepare_estate_libraries(")
    assert source.index("prepare_estate_libraries(") < source.index("build_agent_and_factory(")


def test_a_failed_install_never_changes_the_task_a_session_is_given() -> None:
    source = inspect.getsource(agent_main.run_agent)
    assert "with_block(task" not in source
    assert "task = " not in source.split("prepare_estate_libraries(")[1].split("client_factory(")[0]


def test_the_preflight_session_installs_nothing_before_a_recipe_exists() -> None:
    source = inspect.getsource(agent_main.run_agent)
    guard = source.split("prepare_maven_snapshot(")[1].split("prepare_estate_libraries(")[0]
    assert "KIND_PREFLIGHT" in guard


def test_the_recipe_page_says_one_line_per_repository() -> None:
    document = {"repositories": {".": {"command": "mvn test", "properties": {}, "observed": ""}}}
    record = {
        "repository": "billing-service",
        "installed": ["shared-lib"],
        "skipped": [{"library": "base-lib", "why": estate_libraries.WHY_NO_SOURCE}],
    }
    page = recipe_page(document, (), [record])
    lines = [line for line in page.splitlines() if "Estate libraries" in line]
    expected = (
        "- Estate libraries of `billing-service` installed from source: `shared-lib`; "
        f"skipped: `base-lib` ({estate_libraries.WHY_NO_SOURCE})"
    )
    assert lines == [expected]
    assert recipe_page(document) == recipe_page(document, (), [])
    assert estate_libraries.page_properties(page) == {}
