"""Exit-criteria test: run ledger, directories, prompt document and trace round-trip.

Asserts:
- `new_run` creates the run directory and the execution artifacts directory; `write_artifact`
  writes `ledger.json` to the run directory (as the CLI does immediately after `new_run`).
- `write_prompt_document` writes an identical `prompt.md` to both roots with the prompt verbatim
  between the markers.
- A trace event appended is read back unchanged.
"""

from pathlib import Path

from autonomous_agent.config import Settings
from autonomous_agent.ledger import (
    PROMPT_BEGIN,
    PROMPT_END,
    append_trace,
    ledger_document,
    new_run,
    prompt_from_document,
    read_trace,
    write_artifact,
    write_prompt_document,
)


def _settings(tmp_path: Path) -> Settings:
    """Both output roots pinned into `tmp_path`, matching the pattern in `test_ledger.py`."""
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        }
    )


def test_exit_criteria_run_ledger_directories_prompt_and_trace(tmp_path: Path) -> None:
    """Checks that directories exist, prompt identical in both roots, trace round-trips.

    Three properties in one test:
    1. `new_run` creates the run directory and the execution artifacts directory; `write_artifact`
       writes `ledger.json` to the run directory (the pattern the CLI uses immediately after
       `new_run`).
    2. `write_prompt_document` writes an identical `prompt.md` to both roots, with the prompt
       verbatim between `PROMPT_BEGIN` and `PROMPT_END`.
    3. An event appended with `append_trace` is read back unchanged by `read_trace`.
    """
    settings = _settings(tmp_path)
    led = new_run(settings, "exit-criteria-run")

    # 1a. Run directory exists.
    run_dir = Path(led["run_dir"])
    assert run_dir.is_dir(), "new_run must create the run directory"

    # 1b. The execution artifacts directory exists.
    artifacts_dir = Path(led["artifacts_dir"])
    assert artifacts_dir.is_dir(), "new_run must create the execution artifacts directory"

    # 1c. ledger.json can be written to the run directory (as the CLI does after new_run).
    write_artifact(led, "ledger.json", ledger_document(led))
    ledger_file = run_dir / "ledger.json"
    assert ledger_file.exists(), "write_artifact must write ledger.json to the run directory"

    # 2. write_prompt_document writes identical prompt.md to both roots, verbatim between markers.
    prompt = "Ship the feature.\n\nWith full test coverage."
    run_copy, artifacts_copy = write_prompt_document(led, prompt)

    assert run_copy is not None, "run copy of prompt.md must be written"
    assert artifacts_copy is not None, "artifacts copy of prompt.md must be written"
    assert run_copy.name == "prompt.md"
    assert artifacts_copy.name == "prompt.md"

    run_text = run_copy.read_text(encoding="utf-8")
    artifacts_text = artifacts_copy.read_text(encoding="utf-8")

    # Both copies are identical.
    assert run_text == artifacts_text, "prompt.md must be identical in both roots"

    # The prompt is verbatim between the markers.
    assert PROMPT_BEGIN in run_text, "PROMPT_BEGIN marker must be present"
    assert PROMPT_END in run_text, "PROMPT_END marker must be present"
    recovered = prompt_from_document(run_text)
    assert (
        recovered == prompt + "\n"
    ), "prompt must be recoverable verbatim (plus one closing newline)"

    # 3. Trace event round-trip: append then read back unchanged.
    event = {"node": "business", "phase": "exit", "data": "ok"}
    append_trace(led, event)
    events = read_trace(led)
    assert len(events) == 1, "one event should be present"
    assert events[0] == event, "trace event must round-trip unchanged"
