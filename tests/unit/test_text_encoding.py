r"""One rule: no text read or write in the product package may inherit the ambient locale.

`Path.write_text` and `Path.read_text` default to `locale.getpreferredencoding()`, so a call site
that omits `encoding=` produces different bytes on different boxes, and the documents the package
writes are not ASCII: `status.md`, `HALT.md` and `requirements.md` carry model-authored prose with em
dashes, arrows and quoted non-Latin text.

What that makes conditional on the environment is the pipeline's hard floor: *a run ends in
`status.md` or `HALT.md`, and there is no silent third outcome*. PEP 538 locale coercion hides
it - `LC_ALL=C` alone still yields a coerced `utf-8` - so the failure needs an explicit opt-out of
the coercion to see. It fails in both directions:

    $ LC_ALL=C PYTHONCOERCECLOCALE=0 PYTHONUTF8=0 python
    >>> locale.getpreferredencoding(False)
    'ANSI_X3.4-1968'
    >>> Path("status.md").write_text("# Run report \u2014 aa \xb7 ok")
    UnicodeEncodeError: 'ascii' codec can't encode character '\u2014' in position 13:
        ordinal not in range(128)
    >>> Path("status.md").read_text()          # the same file, written with encoding="utf-8"
    UnicodeDecodeError: 'ascii' codec can't decode byte 0xe2 in position 13:
        ordinal not in range(128)

(Spelled with escapes rather than the characters themselves, which is how Python prints them in
the traceback.)

**The rule is derived from the package's own AST on every run:** find every text read
or write under `autonomous_agent/`, and require an `encoding` keyword on each. A new call site fails
this test rather than shipping.

**`open()` is in scope too.** `ledger.append_trace`'s `.open("a")` is the single writer of the
run's audit record. `json.dumps` defaults to `ensure_ascii=True`, so every byte it writes is ASCII,
but that safety rests on a library default, one `ensure_ascii=False` away from a locale-dependent
write - and that write sits inside `activity.log_audit_event`'s never-raise wrapper, which would
swallow the `UnicodeEncodeError` and leave the audit log losing lines unreported. The encoding is
stated at that site and the scan reaches it.

**Mode is what makes `open()` harder to scan than the two methods**, and the scan tells three cases
apart rather than two:

- **Binary mode is skipped, not exempted.** `open(p, "rb")` cannot take an `encoding` at all -
  `ValueError: binary mode doesn't take an encoding argument`, pinned below as a characterisation
  test because the skip depends on it. `config.py`'s `path.open("rb")` is the package's one binary
  site and must *stay* unencoded, `tomllib.load` requiring a binary stream.
- **An absent mode is text mode.** Both spellings default to `"r"`, so a call with no mode argument
  at all is in scope. That is `nodes/terminal.py`'s one `open()`, which already states its encoding.
- **A mode the AST cannot read is a finding, not a verdict.** It is left out of the rule - demanding
  an encoding of a call that may be binary is a rule nobody can satisfy - but it is *counted*, and
  the count is asserted to be zero, so the skip is never silent.

**One bound:** the rule requires the keyword and says nothing about its
value. A site passing `encoding=some_var` satisfies it. Checking the value would mean constant-
folding an expression, and the defect being closed is the *absent* argument, which is the one that
silently varies per box.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[2] / "autonomous_agent"

#: The two `pathlib` conveniences that default to `locale.getpreferredencoding()`. Matched on the
#: attribute name alone, so `path.read_text()`, `(root / name).read_text()` and
#: `Path(x).read_text()` are all caught without this test having to know what the receiver is.
LOCALE_DEPENDENT_METHODS = frozenset({"read_text", "write_text"})

#: Where the mode sits among an `open()` call's positional arguments - and it is **not the same slot
#: for the two spellings**, which is the one detail a careless version of this scan gets wrong. The
#: builtin is `open(file, mode, ...)`; the bound method is `Path.open(mode, ...)`, because the
#: receiver *is* the file. Which one a call is comes off the AST node type: an `ast.Name` func is the
#: builtin, an `ast.Attribute` func is the method. Pinned by
#: `test_the_mode_is_read_from_a_different_slot_for_open_and_path_open`, because reading the wrong
#: slot yields a scan that still runs, still finds sites and still passes, while judging every one of
#: them on the wrong argument.
MODE_SLOT_BUILTIN = 1
MODE_SLOT_METHOD = 0

#: The characters a real mode string is built from (`open`'s own documented set). Used to tell a mode
#: from something that merely occupies its slot, which matters because the method shape is matched on
#: the attribute name alone: a module-level `io.open("f.toml", "rb")` carries the *builtin's*
#: signature behind the *method's* AST shape, so slot 0 would hand this scan `"f.toml"`, which
#: contains no `b` and would be reported as an unencoded text open. `"f.toml"` is not a subset of this
#: set, so that call is reported as unclassifiable instead - a red test naming the line, rather than
#: either a silent pass or a confident wrong answer.
MODE_CHARS = frozenset("rwxabt+")

#: What `_open_mode` returns when the AST cannot say which mode a call requests. Kept as a distinct
#: third answer rather than folded into either verdict, because both foldings are wrong: calling it
#: text mode demands an `encoding` that a binary open would raise `ValueError` on, and calling it
#: binary mode is a silent skip. It is neither verdict; it is a finding, and
#: `test_no_open_call_has_a_mode_this_scan_cannot_classify` is where it surfaces.
UNCLASSIFIED_MODE = "<unclassifiable>"


def _package_calls() -> Iterator[tuple[Path, ast.Call]]:
    """Every `ast.Call` under `autonomous_agent/`, paired with the file it was found in.

    One walk, five readers - the two rules and the three self-checks - so that "which files does the
    scan look at" is answered in one place and cannot drift between them.

    Located from this file rather than from the working directory, on `test_config.py`'s and
    `test_terminal_nodes.py`'s precedent: a test that reads source must not depend on where pytest
    was invoked from.
    """
    for source_file in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(source_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                yield source_file, node


def _site(source_file: Path, node: ast.Call, why: str) -> str:
    """`path:line (why)` - so a failure names the site an operator has to go and fix, not an object."""
    return f"{source_file.relative_to(PACKAGE.parent)}:{node.lineno} ({why})"


def _is_open_call(node: ast.Call) -> bool:
    """Whether this call opens a file, under either spelling.

    `open(...)` is matched as a bare `ast.Name`; `something.open(...)` on the attribute name alone -
    the same way `LOCALE_DEPENDENT_METHODS` is matched and for the same reason, the receiver being
    `path`, `(root / name)` or `Path(x)` at different sites and none of that being this scan's
    business.

    **The bound that leaves** is a receiver that is not a `Path`. Every `.open()` in this package
    today is on one, which the self-checks keep true by counting the sites; a `webbrowser.open(url)`
    or an `io.open(f, "rb")` arriving later is misjudged rather than understood. `MODE_CHARS` is what
    keeps that from being silent: neither a URL nor a filename is a plausible mode, so such a call
    lands in the unclassifiable bucket and fails a test that names its line. The direction is chosen
    deliberately - a false positive here costs a reader a minute, and a false negative is the entire
    defect class this file exists to close.
    """
    func = node.func
    if isinstance(func, ast.Name):
        return func.id == "open"
    return isinstance(func, ast.Attribute) and func.attr == "open"


def _mode_literal(value: ast.expr) -> str:
    """A mode argument's value when the AST can read it as one, else `UNCLASSIFIED_MODE`.

    Three ways to fail: not a constant (a variable, a call, an f-string), a constant that is not a
    `str`, or a string that is not built from `MODE_CHARS` - which includes `""`, itself a runtime
    `ValueError` and so not a mode this scan should pretend to understand.
    """
    if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
        return UNCLASSIFIED_MODE
    if not value.value or not set(value.value) <= MODE_CHARS:
        return UNCLASSIFIED_MODE
    return value.value


def _open_mode(node: ast.Call) -> str:
    """The mode an `open()` call requests: the literal, `"r"` when absent, or `UNCLASSIFIED_MODE`.

    Four shapes, of which only the first two can be judged:

    - **A string literal**, positional or keyword, returned as written so the caller can look for
      `b`. `ledger.py`'s `"a"` and `config.py`'s `"rb"` are this shape.
    - **Absent** - `"r"`, the documented default of both the builtin and `Path.open`. That is text
      mode and does need an encoding, which is the shape `nodes/terminal.py`'s
      `path.open(encoding="utf-8", errors="replace")` already satisfies.
    - **`*args` or `**kwargs`** - `UNCLASSIFIED_MODE`, and checked **before** `mode=` on purpose. A
      starred positional invalidates the slot index, and a `**kwargs` could be carrying `mode` *or*
      `encoding*` - so neither half of the rule can be evaluated, and a scan that read only the
      explicit keywords would call such a site an offender on evidence it does not have.
    - **Anything else** - `UNCLASSIFIED_MODE`; see that constant for why it is not folded away.
    """
    if any(keyword.arg is None for keyword in node.keywords):
        return UNCLASSIFIED_MODE
    if any(isinstance(arg, ast.Starred) for arg in node.args):
        return UNCLASSIFIED_MODE
    for keyword in node.keywords:
        if keyword.arg == "mode":
            return _mode_literal(keyword.value)
    slot = MODE_SLOT_BUILTIN if isinstance(node.func, ast.Name) else MODE_SLOT_METHOD
    if len(node.args) <= slot:
        return "r"
    return _mode_literal(node.args[slot])


def _states_encoding(node: ast.Call) -> bool:
    """Whether the call passes an `encoding` keyword at all. The value is deliberately not read."""
    return any(keyword.arg == "encoding" for keyword in node.keywords)


def _unencoded_text_io() -> list[str]:
    """Every `write_text`/`read_text` call under `autonomous_agent/` with no `encoding` keyword."""
    return [
        _site(source_file, node, f"{node.func.attr} with no encoding=")
        for source_file, node in _package_calls()
        if isinstance(node.func, ast.Attribute)
        and node.func.attr in LOCALE_DEPENDENT_METHODS
        and not _states_encoding(node)
    ]


def _unencoded_open() -> list[str]:
    """Every **text-mode** `open()` under `autonomous_agent/` with no `encoding` keyword.

    Binary sites are skipped rather than reported, because they cannot comply; unclassifiable ones
    are skipped here and reported by `_unclassifiable_open_modes` instead. See the module docstring.
    """
    offenders = []
    for source_file, node in _package_calls():
        if not _is_open_call(node) or _states_encoding(node):
            continue
        mode = _open_mode(node)
        if mode == UNCLASSIFIED_MODE or "b" in mode:
            continue
        offenders.append(_site(source_file, node, f"open({mode!r}) with no encoding="))
    return offenders


def _unclassifiable_open_modes() -> list[str]:
    """Every `open()` whose mode this scan cannot read - the count that keeps the skip honest."""
    return [
        _site(source_file, node, "mode is not a readable literal")
        for source_file, node in _package_calls()
        if _is_open_call(node) and _open_mode(node) == UNCLASSIFIED_MODE
    ]


def _text_io_sites() -> dict[str, int]:
    """Every `write_text`/`read_text` call under the package, by module - the instrument's self-check.

    Separate from `_unencoded_text_io` because a scanner that finds nothing passes the rule
    vacuously. A green run has to mean "the scan looked and found them all
    encoded", never "the scan found nothing to look at".
    """
    found: dict[str, int] = {}
    for source_file, node in _package_calls():
        if isinstance(node.func, ast.Attribute) and node.func.attr in LOCALE_DEPENDENT_METHODS:
            key = str(source_file.relative_to(PACKAGE))
            found[key] = found.get(key, 0) + 1
    return found


def _open_sites() -> dict[str, int]:
    """Every `open()` call under the package, by module - the same self-check for the `open()` shape.

    Needed in its own right rather than inherited: the `write_text`/`read_text` scan finding plenty
    of sites says nothing about whether the `open()` half of the rule is looking at anything, and the
    `open()` half is the half with an off-by-one slot index in it.
    """
    found: dict[str, int] = {}
    for source_file, node in _package_calls():
        if _is_open_call(node):
            key = str(source_file.relative_to(PACKAGE))
            found[key] = found.get(key, 0) + 1
    return found


def test_every_text_read_and_write_in_the_package_states_its_encoding() -> None:
    """No `write_text`/`read_text` under `autonomous_agent/` may inherit `LANG`. See module docstring.

    The three guards before the assertion are the instrument checking itself: it parsed real files,
    it found real call sites, and it still reaches `ledger.py`, which holds `write_artifact` - the
    single writer of `status.md` and `HALT.md`, and therefore the one call site the pipeline's hard
    floor rests on. If `ledger.py` ever has no text I/O in it, the rule's subject has moved and this
    test needs re-aiming rather than leaving green.
    """
    modules = sorted(p.name for p in PACKAGE.rglob("*.py"))
    assert modules, f"no Python file under {PACKAGE}; the scan is aimed at the wrong place"

    sites = _text_io_sites()
    assert sites, (
        "found no write_text/read_text call anywhere in the package. Either the whole product "
        "stopped doing text I/O, or this scan is broken; a vacuous pass is not a pass."
    )
    assert "ledger.py" in sites, (
        "ledger.py carries no write_text/read_text call any more, so this rule no longer covers "
        f"the writer of status.md and HALT.md. Sites found: {sites}"
    )

    offenders = _unencoded_text_io()
    assert not offenders, (
        "these calls default to locale.getpreferredencoding(), and the documents they carry are "
        "not ASCII (33/33 status.md, 4/4 HALT.md, 74/74 requirements.md measured non-ASCII). "
        'Pass encoding="utf-8":\n  ' + "\n  ".join(offenders)
    )


def test_every_text_mode_open_in_the_package_states_its_encoding() -> None:
    """Same rule, `open()` shape - the half that reaches `ledger.append_trace`.

    The three guards mirror the ones above and are not decoration. The `open()` scan has a slot index
    in it, so it is the half that can silently stop finding anything; and the file it must keep
    reaching is `ledger.py` again, for a different call - `append_trace`, the single writer of
    `trace.jsonl`. That is the run's whole audit record: node boundaries, guidance reports, one event
    per tool call and per model turn, and the source the traceability matrix is computed from. If it
    ever holds no `open()`, this rule has lost its subject and needs re-aiming rather than passing.
    """
    modules = sorted(p.name for p in PACKAGE.rglob("*.py"))
    assert modules, f"no Python file under {PACKAGE}; the scan is aimed at the wrong place"

    sites = _open_sites()
    assert sites, (
        "found no open() call anywhere in the package, which was not true when this rule was "
        "written (ledger.py, config.py, nodes/terminal.py). Either every file open moved to "
        "pathlib, or _is_open_call has stopped matching; a vacuous pass is not a pass."
    )
    assert "ledger.py" in sites, (
        "ledger.py carries no open() call any more, so this rule no longer covers append_trace, "
        f"the single writer of the run's trace.jsonl. Sites found: {sites}"
    )

    offenders = _unencoded_open()
    assert not offenders, (
        "these text-mode opens default to locale.getpreferredencoding(), so the bytes they write "
        "depend on the box's LANG. append_trace was one of them until 2026-08-24 and was safe only "
        'because json.dumps happens to default to ensure_ascii=True. Pass encoding="utf-8":\n  '
        + "\n  ".join(offenders)
    )


def test_no_open_call_has_a_mode_this_scan_cannot_classify() -> None:
    """The skip above is only honest if nothing is currently being skipped. Assert the count is zero.

    `_unencoded_open` leaves an unreadable mode out of the rule, which is the right call - a call
    whose mode is a variable may be binary, and demanding `encoding=` of it would be a rule nobody
    can satisfy. But an uncounted skip can hide a text-mode site,
    so the residue gets its own assertion rather than a comment. Zero today: the package's three
    `open()` calls pass `"a"`, `"rb"` and no mode at all.

    A failure here is not "add an encoding". It is "this scan cannot judge that line", and the two
    ways out are to make the mode a literal, or - if the call is not a file open at all - to re-aim
    `_is_open_call`, whose docstring records that non-`Path` receivers are the bound it accepts.
    """
    unreadable = _unclassifiable_open_modes()
    assert not unreadable, (
        "these open() calls are being silently skipped by the encoding rule because their mode "
        "cannot be read off the AST, which is the same gap that let ledger.append_trace through:"
        "\n  " + "\n  ".join(unreadable)
    )


def _call(source: str) -> ast.Call:
    """The one `ast.Call` in a one-expression snippet, so the classifiers can be tested directly."""
    expression = ast.parse(source, mode="eval").body
    assert isinstance(expression, ast.Call)
    return expression


def test_the_mode_is_read_from_a_different_slot_for_open_and_path_open() -> None:
    """`open(file, mode)` against `Path.open(mode)`. Getting this backwards passes silently.

    Tested against synthetic snippets rather than against the package, because the package has one
    call of each shape and neither would notice the slots being swapped: `open(p, "a")` read at slot
    0 gives a bare `Name` and `path.open("a")` read at slot 1 gives "no mode", so a swapped scan
    reports "unclassifiable" and "r" - two wrong answers, no crash, and one of them still text mode.
    """
    assert _open_mode(_call('open(p, "a")')) == "a"
    assert _open_mode(_call('path.open("a")')) == "a"
    assert _open_mode(_call('open(p, mode="a")')) == "a"
    assert _open_mode(_call('path.open(mode="a")')) == "a"

    # No mode at either shape is text mode, spelled as the documented default rather than as a
    # separate sentinel - so `nodes/terminal.py`'s `path.open(encoding=...)` is in scope by the same
    # branch that judges a literal, not by an exception to it.
    assert _open_mode(_call("open(p)")) == "r"
    assert _open_mode(_call("path.open()")) == "r"
    assert _open_mode(_call('path.open(encoding="utf-8", errors="replace")')) == "r"


def test_a_binary_mode_open_is_skipped_because_it_cannot_take_an_encoding(tmp_path: Path) -> None:
    """The `ValueError` the skip rests on, pinned - then the skip itself.

    The first half is a characterisation test of the standard library, not of this package: the whole
    reason binary sites are skipped instead of required to comply is that complying is impossible,
    and that is a fact about `open()` which a Python release could in principle change. If it ever
    did, this file would want to know, because the rule would become uniform.

    The second half: `config.py`'s `path.open("rb")` must not be an
    offender. `tomllib.load` takes a binary stream, so that site is required to stay unencoded, and a
    rule that demanded an encoding there would be a rule the package cannot satisfy.
    """
    target = tmp_path / "x.bin"
    target.write_bytes(b"\x00")
    with pytest.raises(ValueError, match="binary mode doesn't take an encoding"):
        open(target, "rb", encoding="utf-8").close()
    with pytest.raises(ValueError, match="binary mode doesn't take an encoding"):
        target.open("rb", encoding="utf-8").close()

    for source in ('open(p, "rb")', 'path.open("rb")', 'open(p, mode="w+b")', 'path.open("br")'):
        assert "b" in _open_mode(_call(source)), source
    assert not [site for site in _unencoded_open() if "config.py" in site], (
        "config.py's path.open('rb') is being reported as an unencoded text open. It is binary and "
        "must stay so; tomllib.load rejects a text stream."
    )


def test_a_mode_this_scan_cannot_read_is_reported_rather_than_judged() -> None:
    """Every shape that must reach `UNCLASSIFIED_MODE` instead of a confident wrong verdict.

    The `*args`/`**kwargs` rows are the subtle ones and are why the two `any()` checks in `_open_mode`
    come first. A starred positional shifts every later argument, so the slot index means nothing; and
    a `**kwargs` can supply `encoding` as easily as `mode`, so a scan that trusted only the explicit
    keywords would report an offender on evidence it does not have.

    The last row is the `io.open`-shaped false positive `MODE_CHARS` exists to convert into a finding:
    a filename in the mode slot is not a mode, and saying so out loud beats guessing "text".
    """
    for source in (
        "open(p, mode_var)",  # a variable: could be binary, cannot be assumed text
        "path.open(mode_var)",
        'open(p, "r" + suffix)',  # not a constant at all
        "open(p, *args)",  # slot index invalidated
        "path.open(*args)",
        'open(p, "r", **kwargs)',  # could be supplying encoding
        'path.open("r", **kwargs)',
        'open(p, "")',  # a runtime ValueError, not a mode
        'io.open("f.toml", "rb")',  # builtin signature behind the method AST shape
    ):
        assert _open_mode(_call(source)) == UNCLASSIFIED_MODE, source
