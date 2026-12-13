"""`autonomous_agent.harness.corpus_overlay`: the pinned corpus built for JDK 21 by an overlay, not a new pin.

The corpus (`FudanSELab/train-ticket` at `313886e`, Spring Boot 2.3.12 parent) inherits Lombok
1.18.12, Byte Buddy 1.10.x and jacoco 0.8.2, none of which run on JDK 17+. `apply_build_overlay`
edits the root `pom.xml` only - a `<properties>` block with `lombok.version` and
`byte-buddy.version`, and the jacoco plugin's `<version>` - idempotently, and reports what it
changed. The fixture below is the corpus root pom's shape (parent, no `<properties>`, Lombok and
Mockito without versions, the jacoco plugin at 0.8.2 with its three executions), trimmed; the
module poms are `ts-order-service`'s (a `<properties>` block carrying `java.version` 1.8) and
`ts-common`'s (none). The language level and every module pom must come out byte-identical.

Hermetic: `make_worktree` is exercised against a `git init` repository in `tmp_path`, the way
`test_corpus.py` does it, and the harness call sites are checked by a source scan.
"""

from __future__ import annotations

import ast
import dataclasses
import difflib
import subprocess
import threading
from pathlib import Path

import pytest

from autonomous_agent.harness import corpus
from autonomous_agent.harness.corpus import make_worktree
from autonomous_agent.harness.corpus_overlay import (
    JAVA21_OVERLAY,
    BuildOverlay,
    OverlayReport,
    apply_build_overlay,
)

HARNESS = Path(__file__).resolve().parents[2] / "autonomous_agent" / "harness"

#: Every harness module that makes a trial worktree. `maven.py`'s baseline worktree is not a trial
#: worktree (its cache key carries the overlay id), so it is deliberately not in this list.
HARNESS_CALL_SITE_MODULES = ("abx_harness.py", "restore_worktree.py")

ROOT_POM = """\
<project xmlns="http://maven.apache.org/POM/4.0.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 http://maven.apache.org/xsd/maven-4.0.0.xsd">
    <modelVersion>4.0.0</modelVersion>

    <groupId>org.services</groupId>
    <artifactId>ts-service</artifactId>
    <version>0.1.0</version>
    <packaging>pom</packaging>
    <name>ts-service-cluster</name>

    <parent>
        <groupId>org.springframework.boot</groupId>
        <artifactId>spring-boot-starter-parent</artifactId>
        <version>2.3.12.RELEASE</version>
    </parent>

    <modules>
        <module>ts-common</module>
        <module>ts-order-service</module>
    </modules>


    <dependencies>
        <dependency>
            <groupId>org.springframework.boot</groupId>
            <artifactId>spring-boot-starter-web</artifactId>
            <version>2.3.12.RELEASE</version>
        </dependency>

        <dependency>
            <groupId>org.projectlombok</groupId>
            <artifactId>lombok</artifactId>
        </dependency>

        <dependency>
            <groupId>junit</groupId>
            <artifactId>junit</artifactId>
            <version>4.12</version>
            <scope>test</scope>
        </dependency>
        <dependency>
            <groupId>org.mockito</groupId>
            <artifactId>mockito-core</artifactId>
            <scope>test</scope>
        </dependency>
    </dependencies>


    <!--    依赖版本管理-->
    <dependencyManagement>
        <dependencies>
            <dependency>
                <groupId>org.springframework.cloud</groupId>
                <artifactId>spring-cloud-dependencies</artifactId>
                <version>Hoxton.SR12</version>
                <type>pom</type>
                <scope>import</scope>
            </dependency>
        </dependencies>
    </dependencyManagement>

    <build>
        <plugins>
            <plugin>
                <groupId>org.jacoco</groupId>
                <artifactId>jacoco-maven-plugin</artifactId>
                <version>0.8.2</version>
                <executions>
                    <execution>
                        <id>prepare-agent</id>
                        <goals>
                            <goal>prepare-agent</goal>
                        </goals>
                    </execution>
                    <execution>
                        <id>post-unit-test</id>
                        <phase>test</phase>
                        <goals>
                            <goal>report</goal>
                        </goals>
                        <configuration>
                            <dataFile>target/jacoco.exec</dataFile>
                            <outputDirectory>target/jacoco-ut</outputDirectory>
                        </configuration>
                    </execution>
                </executions>
            </plugin>

        </plugins>
    </build>

    <distributionManagement>
        <repository>
            <id>github</id>
            <name>GitHub Packages</name>
            <url>https://maven.pkg.github.com/FudanSELab/train-ticket</url>
        </repository>
    </distributionManagement>

</project>
"""

ORDER_SERVICE_POM = """\
<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 http://maven.apache.org/xsd/maven-4.0.0.xsd">
    <modelVersion>4.0.0</modelVersion>

    <groupId>fdse.microservice</groupId>
    <artifactId>ts-order-service</artifactId>
    <version>1.0</version>
    <packaging>jar</packaging>

    <parent>
        <groupId>org.services</groupId>
        <artifactId>ts-service</artifactId>
        <version>0.1.0</version>
        <relativePath>../pom.xml</relativePath>
    </parent>

    <properties>
        <project.build.sourceEncoding>UTF-8</project.build.sourceEncoding>
        <java.version>1.8</java.version>
    </properties>

    <dependencies>
        <dependency>
            <groupId>org.projectlombok</groupId>
            <artifactId>lombok</artifactId>
        </dependency>
    </dependencies>
</project>
"""

COMMON_POM = """\
<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 http://maven.apache.org/xsd/maven-4.0.0.xsd">
    <parent>
        <artifactId>ts-service</artifactId>
        <groupId>org.services</groupId>
        <version>0.1.0</version>
    </parent>
    <modelVersion>4.0.0</modelVersion>

    <artifactId>ts-common</artifactId>
</project>
"""

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    "HOME": "/tmp",
}


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


def _write_corpus_shape(root: Path) -> None:
    """The corpus root's shape in miniature: a root pom and two module poms."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "pom.xml").write_text(ROOT_POM, encoding="utf-8")
    (root / "ts-order-service").mkdir()
    (root / "ts-order-service" / "pom.xml").write_text(ORDER_SERVICE_POM, encoding="utf-8")
    (root / "ts-common").mkdir()
    (root / "ts-common" / "pom.xml").write_text(COMMON_POM, encoding="utf-8")


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "tree"
    _write_corpus_shape(root)
    return root


@pytest.fixture
def pinned(tmp_path: Path) -> tuple[Path, str]:
    """The corpus shape committed once in a `git init` repository: the stand-in for the pin."""
    root = tmp_path / "corpus"
    _write_corpus_shape(root)
    _git("init", "-q", "-b", "master", ".", cwd=root)
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "init", cwd=root)
    return root, _git("rev-parse", "HEAD", cwd=root).strip()


def _changed_lines(before: str, after: str) -> tuple[list[str], list[str]]:
    """`(removed, added)` - the stripped lines a unified diff would print, header lines excluded."""
    removed, added = [], []
    for line in difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0):
        if line.startswith(("---", "+++", "@@")):
            continue
        if line.startswith("-"):
            removed.append(line[1:].strip())
        elif line.startswith("+"):
            added.append(line[1:].strip())
    return removed, added


# --- the constant -------------------------------------------------------------


def test_the_java21_overlay_names_the_three_versions_and_is_frozen() -> None:
    assert JAVA21_OVERLAY.id == "java21"
    assert dict(JAVA21_OVERLAY.properties) == {
        "lombok.version": "1.18.34",
        "byte-buddy.version": "1.15.10",
    }
    assert JAVA21_OVERLAY.jacoco_version == "0.8.12"
    assert isinstance(JAVA21_OVERLAY, BuildOverlay)
    with pytest.raises(dataclasses.FrozenInstanceError):
        JAVA21_OVERLAY.id = "java8"  # type: ignore[misc]


# --- apply ----------------------------------------------------------------------


def test_the_overlay_pins_the_three_versions_and_nothing_else(tree: Path) -> None:
    before = (tree / "pom.xml").read_text(encoding="utf-8")
    report = apply_build_overlay(tree)
    after = (tree / "pom.xml").read_text(encoding="utf-8")

    assert report == OverlayReport(
        changed=True,
        properties={"lombok.version": "1.18.34", "byte-buddy.version": "1.15.10"},
        jacoco_version="0.8.12",
    )
    removed, added = _changed_lines(before, after)
    assert removed == ["<version>0.8.2</version>"], removed
    assert [line for line in added if line] == [
        "<properties>",
        "<lombok.version>1.18.34</lombok.version>",
        "<byte-buddy.version>1.15.10</byte-buddy.version>",
        "</properties>",
        "<version>0.8.12</version>",
    ], added
    # The block lands after `</parent>`, indented like its siblings.
    parent_end = after.index("</parent>")
    assert after.index("    <properties>") > parent_end
    assert after.index("    <properties>") < after.index("<modules>")
    # The language level is not this overlay's business: the corpus stays 1.8 by inheritance.
    assert "java.version" not in after
    assert "maven.compiler" not in after
    # Parent, dependency versions and the versionless Lombok/Mockito are as they were.
    assert after.count("2.3.12.RELEASE") == before.count("2.3.12.RELEASE") == 2
    assert "<version>4.12</version>" in after
    assert "<artifactId>lombok</artifactId>\n        </dependency>" in after


def test_the_overlay_is_idempotent(tree: Path) -> None:
    first = apply_build_overlay(tree)
    once = (tree / "pom.xml").read_text(encoding="utf-8")
    second = apply_build_overlay(tree)
    twice = (tree / "pom.xml").read_text(encoding="utf-8")
    assert first.changed is True
    assert second == OverlayReport(changed=False, properties={}, jacoco_version=None)
    assert once == twice
    assert once.count("<properties>") == 1
    assert once.count("<version>0.8.12</version>") == 1


def test_module_poms_and_the_language_level_are_untouched(tree: Path) -> None:
    apply_build_overlay(tree)
    assert (tree / "ts-order-service" / "pom.xml").read_text(encoding="utf-8") == ORDER_SERVICE_POM
    assert (tree / "ts-common" / "pom.xml").read_text(encoding="utf-8") == COMMON_POM
    assert "<java.version>1.8</java.version>" in ORDER_SERVICE_POM, "the fixture carries the level"


def test_an_existing_properties_block_gains_or_replaces_the_pins(tmp_path: Path) -> None:
    """A pom that already has `<properties>` gets the two pins inside it - one replaced, one
    added - with its other properties kept and no second block opened."""
    pom = ROOT_POM.replace(
        "    <modules>",
        "    <properties>\n"
        "        <project.build.sourceEncoding>UTF-8</project.build.sourceEncoding>\n"
        "        <lombok.version>1.18.12</lombok.version>\n"
        "    </properties>\n\n"
        "    <modules>",
        1,
    )
    (tmp_path / "pom.xml").write_text(pom, encoding="utf-8")
    report = apply_build_overlay(tmp_path)
    after = (tmp_path / "pom.xml").read_text(encoding="utf-8")
    assert report.changed is True
    assert report.properties == {"lombok.version": "1.18.34", "byte-buddy.version": "1.15.10"}
    assert after.count("<properties>") == 1
    assert "<project.build.sourceEncoding>UTF-8</project.build.sourceEncoding>" in after
    assert "<lombok.version>1.18.34</lombok.version>" in after
    assert "<lombok.version>1.18.12</lombok.version>" not in after
    assert "<byte-buddy.version>1.15.10</byte-buddy.version>" in after
    assert apply_build_overlay(tmp_path).changed is False


def test_a_pin_already_in_place_is_not_reported_as_changed(tmp_path: Path) -> None:
    """Only what moved is reported: a pom already at jacoco 0.8.12 reports the properties alone."""
    (tmp_path / "pom.xml").write_text(
        ROOT_POM.replace("<version>0.8.2</version>", "<version>0.8.12</version>"), encoding="utf-8"
    )
    report = apply_build_overlay(tmp_path)
    assert report.changed is True
    assert report.jacoco_version is None
    assert report.properties == {"lombok.version": "1.18.34", "byte-buddy.version": "1.15.10"}


def test_a_pom_without_the_jacoco_plugin_gets_the_properties_only(tmp_path: Path) -> None:
    head, _, tail = ROOT_POM.partition("    <build>")
    pom = head + "    <build>" + tail[tail.index("    </build>") :]
    (tmp_path / "pom.xml").write_text(pom, encoding="utf-8")
    report = apply_build_overlay(tmp_path)
    after = (tmp_path / "pom.xml").read_text(encoding="utf-8")
    assert report.changed is True and report.jacoco_version is None
    assert "jacoco" not in after, "the overlay pins a plugin the pom declares; it adds none"
    assert "<lombok.version>1.18.34</lombok.version>" in after


def test_a_tree_without_a_root_pom_reports_nothing(tmp_path: Path) -> None:
    """A stand-in repository with no root pom (every `test_restore_worktree` fixture) has nothing to
    overlay: the report says so and no file is created."""
    report = apply_build_overlay(tmp_path)
    assert report == OverlayReport(changed=False, properties={}, jacoco_version=None)
    assert not (tmp_path / "pom.xml").exists()


def test_a_root_pom_that_is_not_a_pom_is_refused_and_left_alone(tmp_path: Path) -> None:
    """A present `pom.xml` with no `<project>` is refused with a typed error naming the file: there
    is nowhere to put a `<properties>` block, and silently doing nothing would hide a wrong tree."""
    (tmp_path / "pom.xml").write_text("<html/>\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pom.xml"):
        apply_build_overlay(tmp_path)
    assert (tmp_path / "pom.xml").read_text(encoding="utf-8") == "<html/>\n"


def test_a_different_overlay_is_honoured(tree: Path) -> None:
    other = BuildOverlay("java8", {"lombok.version": "1.18.12"}, "0.8.2")
    report = apply_build_overlay(tree, other)
    after = (tree / "pom.xml").read_text(encoding="utf-8")
    assert report == OverlayReport(
        changed=True, properties={"lombok.version": "1.18.12"}, jacoco_version=None
    )
    assert "<lombok.version>1.18.12</lombok.version>" in after
    assert "byte-buddy" not in after
    assert "<version>0.8.2</version>" in after


# --- make_worktree ------------------------------------------------------------


def test_make_worktree_applies_the_overlay_when_asked(
    pinned: tuple[Path, str], tmp_path: Path
) -> None:
    root, sha = pinned
    wt = make_worktree(root, tmp_path / "wt-x-1", sha, overlay=JAVA21_OVERLAY)
    pom = (wt / "pom.xml").read_text(encoding="utf-8")
    assert "<lombok.version>1.18.34</lombok.version>" in pom
    assert "<byte-buddy.version>1.15.10</byte-buddy.version>" in pom
    assert "<version>0.8.12</version>" in pom and "<version>0.8.2</version>" not in pom
    # The overlay is the only departure from the pin, and it is the root pom alone.
    assert _git("status", "--porcelain", cwd=wt).splitlines() == [" M pom.xml"]
    assert (wt / "ts-order-service" / "pom.xml").read_text(encoding="utf-8") == ORDER_SERVICE_POM
    # The pin itself is untouched: the overlay lives in the worktree, never in the corpus.
    assert _git("status", "--porcelain", cwd=root) == ""
    assert (root / "pom.xml").read_text(encoding="utf-8") == ROOT_POM


def test_make_worktree_without_an_overlay_is_byte_identical_to_the_pin(
    pinned: tuple[Path, str], tmp_path: Path
) -> None:
    root, sha = pinned
    wt = make_worktree(root, tmp_path / "wt-b-1", sha)
    assert (wt / "pom.xml").read_text(encoding="utf-8") == ROOT_POM
    assert _git("status", "--porcelain", cwd=wt) == ""
    assert _git("diff", sha, cwd=wt) == ""


def _held_by_another_thread(lock: threading.RLock) -> bool:
    """True when `lock` cannot be acquired from a fresh thread, i.e. the caller's thread holds it."""
    result: list[bool] = []

    def probe() -> None:
        got = lock.acquire(timeout=0.05)
        result.append(not got)
        if got:
            lock.release()

    t = threading.Thread(target=probe)
    t.start()
    t.join()
    return result[0]


def test_make_worktree_applies_the_overlay_under_the_worktree_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Applied inside `WORKTREE_LOCK`, after `git worktree add`, so a concurrent trial never
    sees a half-patched tree."""
    order: list[str] = []

    def fake_git(*args: str, cwd: Path | None = None, check: bool = True) -> str:
        order.append(
            f"git:{args[0]}:{'locked' if _held_by_another_thread(corpus.WORKTREE_LOCK) else 'free'}"
        )
        return ""

    def fake_apply(worktree: Path, overlay: BuildOverlay = JAVA21_OVERLAY) -> OverlayReport:
        locked = _held_by_another_thread(corpus.WORKTREE_LOCK)
        order.append(f"overlay:{overlay.id}:{worktree.name}:{'locked' if locked else 'free'}")
        return OverlayReport(changed=True, properties={}, jacoco_version=None)

    monkeypatch.setattr(corpus, "_git", fake_git)
    monkeypatch.setattr(corpus, "apply_build_overlay", fake_apply)
    corpus.make_worktree(tmp_path, tmp_path / "wt-x-1", "deadbeef", overlay=JAVA21_OVERLAY)
    assert order == ["git:worktree:locked", "overlay:java21:wt-x-1:locked"]
    assert not _held_by_another_thread(corpus.WORKTREE_LOCK), "released afterwards"

    order.clear()
    corpus.make_worktree(tmp_path, tmp_path / "wt-x-2", "deadbeef")
    assert order == ["git:worktree:locked"], "no overlay asked for, none applied"


# --- the harness call sites -----------------------------------------------------


def _make_worktree_calls(source: Path) -> list[tuple[int, str | None]]:
    """`(line, overlay argument source)` for every `make_worktree(...)` call in `source`."""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    calls: list[tuple[int, str | None]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name != "make_worktree":
            continue
        overlay = next((ast.unparse(k.value) for k in node.keywords if k.arg == "overlay"), None)
        calls.append((node.lineno, overlay))
    return calls


@pytest.mark.parametrize("module", HARNESS_CALL_SITE_MODULES)
def test_every_harness_call_site_passes_the_java21_overlay(module: str) -> None:
    """`grep -n "make_worktree(" autonomous_agent/harness/*.py`: every trial worktree outside `maven.py` is made
    with the overlay, so arms A, B and X (and a restored tree) start from identical trees."""
    calls = _make_worktree_calls(HARNESS / module)
    assert calls, f"{module} makes no worktree - the call-site list is stale"
    without = [line for line, overlay in calls if overlay != "JAVA21_OVERLAY"]
    assert not without, f"{module}: make_worktree without overlay=JAVA21_OVERLAY at {without}"
