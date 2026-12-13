"""Every relative markdown link in the scanned docs resolves.

Scans: README.md, docs/*.md (docs/operator-guide.md among them), .sdd/DESIGN.md.

Rules:
- Parse [text](target) links; skip http://, https://, mailto://, pure #anchor targets.
- Strip a trailing #fragment before resolving.
- Resolve each target relative to the file that contains it.
- Links whose resolved path escapes the repo root (e.g. references to sibling checkouts such as
  ../Lorekeeper) are excluded from the assertion — they cannot be verified by a test that lives
  in this repo.
- Inline dated-correction brackets of the form ``*[Corrected/corrected …]*`` (and ``*[…]*``
  more generally — README.md uses them for retroactive corrections) are excluded because
  docs/editing-docs.md forbids editing dated records; the links inside them reference historical
  file paths that no longer exist and cannot be changed.
- The Appendix A section of .sdd/DESIGN.md (everything from the line starting "## Appendix A")
  is excluded because it is a verbatim copy of an external spec that is out of scope to edit; if
  it contains dangling links they are noted here but do not fail the test.
"""

import re
from pathlib import Path

# Repo root is three levels above this file: tests/unit/<file> → tests → repo-root
REPO_ROOT = Path(__file__).resolve().parents[2]

_LINK_RE = re.compile(r"\[(?:[^\]]*)\]\(([^)]+)\)")
_SKIP_SCHEMES = ("http://", "https://", "mailto:")

# Matches inline dated-correction brackets: *[…]* (possibly spanning multiple lines, but we
# strip them per line to keep the regex simple; a bracket whose [ is not on the same line as its
# ] is handled by the multi-line strip below).
_CORRECTION_BRACKET_RE = re.compile(r"\*\[.*?\]\*", re.DOTALL)


def _strip_correction_brackets(text: str) -> str:
    """Remove *[…]* inline correction brackets so their links are not checked."""
    return _CORRECTION_BRACKET_RE.sub("", text)


def _collect_links(file_path: Path, text: str) -> list[tuple[str, Path]]:
    """Return (raw_target, resolved_path) for every in-scope relative link."""
    results: list[tuple[str, Path]] = []
    for m in _LINK_RE.finditer(text):
        raw = m.group(1)
        # Skip external schemes and pure anchors.
        if any(raw.startswith(s) for s in _SKIP_SCHEMES) or raw.startswith("#"):
            continue
        # Strip fragment.
        target = raw.split("#")[0] if "#" in raw else raw
        if not target:
            continue
        resolved = (file_path.parent / target).resolve()
        # Skip links that escape the repo root (e.g. ../sibling-repo).
        try:
            resolved.relative_to(REPO_ROOT)
        except ValueError:
            continue
        results.append((raw, resolved))
    return results


def _text_up_to_appendix(text: str) -> str:
    """Return text with Appendix A and everything after it removed."""
    idx = text.find("\n## Appendix A")
    return text[:idx] if idx >= 0 else text


def _scanned_files() -> list[Path]:
    files: list[Path] = []
    files.append(REPO_ROOT / "README.md")
    files.extend(sorted((REPO_ROOT / "docs").glob("*.md")))
    files.append(REPO_ROOT / ".sdd" / "DESIGN.md")
    return [f for f in files if f.exists()]


def test_exit_criteria_docs_links_resolve() -> None:
    """Every in-scope relative markdown link in the scanned docs resolves to an existing path."""
    broken: list[str] = []

    for file_path in _scanned_files():
        raw_text = file_path.read_text(encoding="utf-8")
        # Exclude Appendix A from .sdd/DESIGN.md.
        if file_path == REPO_ROOT / ".sdd" / "DESIGN.md":
            text = _text_up_to_appendix(raw_text)
        else:
            text = raw_text
        # Exclude inline dated-correction brackets (docs/editing-docs.md: dated records are
        # never rewritten; links inside them reference historical paths that no longer exist).
        text = _strip_correction_brackets(text)

        for raw, resolved in _collect_links(file_path, text):
            if not resolved.exists():
                rel_file = file_path.relative_to(REPO_ROOT)
                broken.append(f"{rel_file}: [{raw}] -> {resolved}")

    assert not broken, f"{len(broken)} broken link(s) found:\n" + "\n".join(
        f"  {b}" for b in broken
    )
