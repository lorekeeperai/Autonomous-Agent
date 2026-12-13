"""A build overlay for the pinned corpus: the root pom edited so JDK 21 builds it.

**Why an overlay and not a new pin.** The corpus (`FudanSELab/train-ticket` at `313886e`, Spring
Boot 2.3.12 parent) declares no Java level of its own beyond the parent's 1.8 and inherits Lombok
1.18.12, Byte Buddy 1.10.x and jacoco 0.8.2 - build tooling that predates JDK 17, let alone 21.
One module's test sources use `InputStream.readAllBytes()` (Java 9+) and cannot compile on
Java 8, and the 0.8.2 jacoco agent cannot instrument for Java 17, so a surefire fork crashes
under it. Moving the pin would change the code under test and every
reference set computed from it; this overlay changes only what JDK 21 rejects, and every worktree -
arms A, B and X, a restored tree, the gate's baseline - gets the same edit, so the arms still start
from identical trees.

**What it edits.** The root `pom.xml` only, by plain text edits - no XML library, because the corpus
pom is hand-written and stable and a serialiser would rewrite every line it did not mean to touch:

- a `<properties>` block, inserted after `</parent>` when the pom has none, carrying the overlay's
  properties (the Spring Boot parent resolves Lombok and Byte Buddy from `lombok.version` and
  `byte-buddy.version`), each added or replaced;
- the `<version>` of the `<plugin>` stanza whose artifactId is `jacoco-maven-plugin`, at the plugin's
  own level - a plugin's `<dependencies>` carry versions too, and those are not the plugin's.

Idempotent: a second application changes nothing and reports so. Module poms, the language level
(`java.version`, `maven.compiler.*`) and everything else in the root pom are never touched. A tree
with no root pom has nothing to overlay and reports nothing changed (the stand-in repositories the
tests make); a pom without the jacoco plugin gets the properties only - the overlay pins what the
pom declares and adds no plugin; a `pom.xml` with no `<project>` in it is refused.

A leaf: it imports no other harness module, so `corpus.make_worktree` applies it under
`WORKTREE_LOCK` and the harness names the constant without a cycle.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The file the overlay edits, relative to the worktree. Module poms are never touched.
ROOT_POM = "pom.xml"

#: The plugin whose `<version>` the overlay pins.
JACOCO_ARTIFACT_ID = "jacoco-maven-plugin"

#: One indentation level of the corpus pom, as the file is written.
_INDENT = "    "

_PROPERTIES_BLOCK = re.compile(r"<properties>(?P<body>.*?)</properties>", re.DOTALL)
_PLUGIN_STANZA = re.compile(r"<plugin>.*?</plugin>", re.DOTALL)
_PARENT_END = re.compile(r"</parent>")
_PROJECT_END = re.compile(r"</project>")


@dataclass(frozen=True)
class BuildOverlay:
    """What a build environment needs the corpus root pom to say.

    `id` keys caches and records (`run-meta.json`'s `corpus_overlay`; the baseline cache key)
    so a tree built under one overlay is never mistaken for another's; `properties` are the Maven
    properties the parent resolves dependency versions from; `jacoco_version` is the jacoco plugin's.
    """

    id: str
    properties: Mapping[str, str]
    jacoco_version: str


#: JDK 21. Lombok 1.18.34 (the inherited 1.18.12 predates JDK 21's javac), Byte Buddy 1.15.10
#: (Mockito's engine; the inherited 1.10.x predates JDK 21 class files) and jacoco 0.8.12 (the 0.8.2
#: agent predates JDK 17 and crashes the surefire fork). The language level stays the
#: parent's 1.8: the code under test is unchanged, only the tooling JDK 21 rejects moves.
JAVA21_OVERLAY = BuildOverlay(
    "java21",
    {"lombok.version": "1.18.34", "byte-buddy.version": "1.15.10"},
    "0.8.12",
)


@dataclass(frozen=True)
class OverlayReport:
    """What one application changed - nothing, when the pom already said it all.

    `properties` holds the properties this call wrote (added or replaced) and `jacoco_version` the
    plugin version it wrote; a pin already in place, or a plugin the pom does not declare, is absent
    from the report. `changed` is whether the file was rewritten.
    """

    changed: bool
    properties: dict[str, str]
    jacoco_version: str | None


def apply_build_overlay(worktree: Path, overlay: BuildOverlay = JAVA21_OVERLAY) -> OverlayReport:
    """Apply `overlay` to `worktree / "pom.xml"` and report what that changed.

    The one file the overlay touches; module poms are never read. A worktree without a root pom
    has nothing to overlay and reports nothing changed. Raises `ValueError` for a `pom.xml` that
    is not a Maven pom (no `<project>` to put a `<properties>` block in).
    """
    pom = worktree / ROOT_POM
    if not pom.is_file():
        return OverlayReport(changed=False, properties={}, jacoco_version=None)
    before = pom.read_text(encoding="utf-8")
    after, report = overlay_pom_text(before, overlay)
    if report.changed:
        pom.write_text(after, encoding="utf-8")
    return report


def overlay_pom_text(
    text: str, overlay: BuildOverlay = JAVA21_OVERLAY
) -> tuple[str, OverlayReport]:
    """The pom `text` with `overlay` applied, and what that changed. Pure; the file is the caller's."""
    if _PROJECT_END.search(text) is None:
        raise ValueError(
            f"{ROOT_POM} has no </project>: not a Maven pom, so the {overlay.id!r} overlay cannot "
            "place its <properties> block"
        )
    after, written = _pin_properties(text, overlay.properties)
    after, jacoco = _pin_jacoco(after, overlay.jacoco_version)
    return after, OverlayReport(changed=after != text, properties=written, jacoco_version=jacoco)


# --- the edits ------------------------------------------------------------------


def _indent_of(text: str, at: int) -> str:
    """The leading whitespace of the line `at` sits on - the indentation of a tag at that offset."""
    line_start = text.rfind("\n", 0, at) + 1
    return text[line_start:at] if text[line_start:at].strip() == "" else ""


def _pin_properties(text: str, properties: Mapping[str, str]) -> tuple[str, dict[str, str]]:
    """Add or replace each property in the pom's `<properties>` block, opening one after `</parent>`
    (or, failing that, before `</project>`) when the pom has none. Returns the text and what it wrote.
    """
    written: dict[str, str] = {}
    if not properties:
        return text, written
    block = _PROPERTIES_BLOCK.search(text)
    if block is None:
        return _insert_properties_block(text, properties), dict(properties)

    indent = _indent_of(text, block.start())
    body = block.group("body")
    for name, value in properties.items():
        prop = re.compile(rf"<{re.escape(name)}>(?P<value>[^<]*)</{re.escape(name)}>")
        found = prop.search(body)
        if found is None:
            body = _append_property(body, indent, name, value)
            written[name] = value
        elif found.group("value") != value:
            body = body[: found.start("value")] + value + body[found.end("value") :]
            written[name] = value
    if not written:
        return text, written
    return text[: block.start("body")] + body + text[block.end("body") :], written


def _append_property(body: str, indent: str, name: str, value: str) -> str:
    """`body` (the text between `<properties>` and `</properties>`) with one more property line,
    indented one level in from the block and leaving the closing tag on its own line."""
    trimmed = body.rstrip(" \t")
    if not trimmed.endswith("\n"):
        trimmed += "\n"
    return f"{trimmed}{indent}{_INDENT}<{name}>{value}</{name}>\n{indent}"


def _properties_block(indent: str, properties: Mapping[str, str]) -> str:
    lines = "".join(f"{indent}{_INDENT}<{n}>{v}</{n}>\n" for n, v in properties.items())
    return f"{indent}<properties>\n{lines}{indent}</properties>"


def _insert_properties_block(text: str, properties: Mapping[str, str]) -> str:
    parent = _PARENT_END.search(text)
    if parent is not None:
        indent = _indent_of(text, parent.start()) or _INDENT
        block = _properties_block(indent, properties)
        return f"{text[: parent.end()]}\n\n{block}{text[parent.end() :]}"
    project = _PROJECT_END.search(text)
    assert project is not None, "checked by overlay_pom_text"
    block = _properties_block(_INDENT, properties)
    return f"{text[: project.start()].rstrip()}\n\n{block}\n\n{text[project.start() :]}"


def _pin_jacoco(text: str, version: str) -> tuple[str, str | None]:
    """Set the jacoco plugin's own `<version>` in every `<plugin>` stanza that declares it, adding
    the element beside the artifactId when the stanza inherits its version. Returns the text and the
    version written, or `None` when nothing moved (already pinned, or no such plugin)."""
    written: str | None = None
    artifact = re.compile(rf"<artifactId>{re.escape(JACOCO_ARTIFACT_ID)}</artifactId>")

    def pin(match: re.Match[str]) -> str:
        nonlocal written
        stanza = match.group(0)
        found = artifact.search(stanza)
        if found is None:
            return stanza
        indent = _indent_of(stanza, found.start())
        # The plugin's own version sits at the artifactId's indentation; a nested `<dependency>`
        # version does not. An inline stanza (no indentation to go by) takes the first version.
        own = (
            re.compile(rf"^{re.escape(indent)}<version>(?P<value>[^<]*)</version>", re.MULTILINE)
            if indent
            else re.compile(r"<version>(?P<value>[^<]*)</version>")
        )
        current = own.search(stanza)
        if current is None:
            written = version
            element = (
                f"\n{indent}<version>{version}</version>"
                if indent
                else f"<version>{version}</version>"
            )
            return stanza[: found.end()] + element + stanza[found.end() :]
        if current.group("value") == version:
            return stanza
        written = version
        return stanza[: current.start("value")] + version + stanza[current.end("value") :]

    return _PLUGIN_STANZA.sub(pin, text), written


def parent_pom_override(
    root_pom_text: str, overlay: BuildOverlay = JAVA21_OVERLAY
) -> tuple[str, str] | None:
    """The overlaid root pom as a Maven-cache entry: `(path under the cache's m2/, text)`, or
    `None` when the pom names no coordinates.

    A repository split out of the reactor inherits from the root pom by coordinates (its `<parent>`'s
    `../pom.xml` is not in the clone), so Maven resolves the parent from the local repository - the
    snapshot's copy, without the build overlay. The path is the pom's **own** coordinates
    (`repository/<groupId as dirs>/<artifactId>/<version>/<artifactId>-<version>.pom`; a missing
    `groupId`/`version` is inherited from its `<parent>`, Maven's rule); the text is
    `overlay_pom_text(root_pom_text, overlay)`.
    """
    from defusedxml import ElementTree
    from defusedxml.common import DefusedXmlException

    try:
        project = ElementTree.fromstring(root_pom_text)
    except ElementTree.ParseError, DefusedXmlException:
        return None

    def child(node: Any, name: str) -> str:
        for element in node:
            if element.tag.rsplit("}", 1)[-1] == name and element.text:
                return element.text.strip()
        return ""

    parent = next((e for e in project if e.tag.rsplit("}", 1)[-1] == "parent"), None)
    group = child(project, "groupId") or (child(parent, "groupId") if parent is not None else "")
    artifact = child(project, "artifactId")
    version = child(project, "version") or (child(parent, "version") if parent is not None else "")
    if not (group and artifact and version):
        return None
    text, _report = overlay_pom_text(root_pom_text, overlay)
    path = "/".join(
        ["repository", *group.split("."), artifact, version, f"{artifact}-{version}.pom"]
    )
    return path, text
