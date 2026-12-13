"""The summary claim of the CLI and its triggers.

`main(['--help'])` exits 0 and names exactly the expected subcommands; `main(['run', '--prompt', '   '])`
returns 2 without touching the filesystem; `CliTrigger` and `seed_from_issue` produce `Seed`s with the
same field set. The detailed mechanics are covered in `tests/integration/test_cli.py`.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from autonomous_agent.cli import main
from autonomous_agent.triggers.base import Seed
from autonomous_agent.triggers.cli_trigger import CliTrigger
from autonomous_agent.triggers.jira_poller import seed_from_issue

pytestmark = pytest.mark.integration


async def test_exit_criteria_cli_surface_exit_codes_and_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The subcommand set, exit 2 before spend, one Seed shape for both triggers."""
    monkeypatch.chdir(tmp_path)

    # 1. `--help` exits 0 and the subcommand set is exactly {run, resume} plus the corpus subcommands and
    # the access command.
    with pytest.raises(SystemExit) as stop:
        main(["--help"])
    assert stop.value.code == 0
    help_text = capsys.readouterr().out
    choices = re.search(r"\{([a-z,-]+)\}", help_text)
    assert choices is not None, help_text
    assert set(choices.group(1).split(",")) == {
        "run",
        "resume",
        "list-corpus",
        "add-corpus",
        "show-corpus",
        "check-corpus",
        "refresh-corpus",
        "remove-corpus",
        "publish-corpus",
        "unpublish-corpus",
        "mcp-access",
    }

    # 2. An empty prompt is refused with exit 2 before anything is created on disk.
    assert main(["run", "--prompt", "   "]) == 2
    assert "--prompt must not be empty" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [], "the refusal must not create a run directory"

    # 3. Both triggers produce the same Seed shape.
    cli_seeds = await CliTrigger("unify reach").poll()
    assert len(cli_seeds) == 1
    assert await _second_poll("unify reach") == []
    jira_seed = seed_from_issue(
        {"key": "MVP-1", "fields": {"summary": "Unify reach", "description": "across brands"}}
    )
    field_names = {f.name for f in dataclasses.fields(Seed)}
    for seed, source in ((cli_seeds[0], "cli"), (jira_seed, "jira")):
        assert isinstance(seed, Seed)
        assert (
            {f.name for f in dataclasses.fields(seed)}
            == field_names
            == {
                "prompt",
                "source",
                "reference",
            }
        )
        assert seed.source == source
        assert seed.prompt
    assert cli_seeds[0].reference is None
    assert jira_seed.reference == "MVP-1"


async def _second_poll(prompt: str) -> list[Seed]:
    """A CLI trigger delivers its prompt exactly once."""
    trigger = CliTrigger(prompt)
    await trigger.poll()
    return await trigger.poll()
