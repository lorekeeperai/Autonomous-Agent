"""Arm X's Developers learn the estate's clone source on AgentCore.

On AgentCore a Developer child is its own session: the seed prompt's preamble reaches only the
Business role, and the harness's `clone_repository` tool reaches no session, so the child's brief must
name where the estate's bare repositories are. `AA_ESTATE_SOURCE` carries it; unset, no brief names it.
"""

from __future__ import annotations

import json
from pathlib import Path

from autonomous_agent.config import ESTATE_SOURCE_ENV, Settings
from autonomous_agent.roles.factory import _developer_run_section
from autonomous_agent.toolchain import MAVEN, NODE

ROOT = Path(__file__).resolve().parents[2]


def _settings(tmp_path: Path, **extra: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            **extra,
        }
    )


def test_exit_criteria_estate_source(tmp_path: Path) -> None:
    # --- 1. the setting: env, file, absent ---------------------------------------------------------
    assert ESTATE_SOURCE_ENV == "AA_ESTATE_SOURCE"
    bare = "/mnt/aa/corpora/mojaloop-multirepo/bare"
    assert _settings(tmp_path, AA_ESTATE_SOURCE=bare).estate_source == bare
    assert _settings(tmp_path).estate_source is None
    toml = tmp_path / "cfg.toml"
    toml.write_text(f'estate_source = "{bare}"\n', encoding="utf-8")
    assert _settings(tmp_path, AA_CONFIG=str(toml)).estate_source == bare

    # --- 2. the brief: one bullet when set, byte-identical when not ----------------------------------
    for toolchain in (MAVEN, NODE):
        # `shell` is a keyword of the prompt builder in the three calls; no process starts.
        plain = _developer_run_section(  # nosec B604
            Path("/w"), True, shell=True, story="S-1", toolchain=toolchain
        )
        assert plain == _developer_run_section(  # nosec B604
            Path("/w"), True, shell=True, story="S-1", toolchain=toolchain, estate_source=None
        )
        told = _developer_run_section(  # nosec B604
            Path("/w"), True, shell=True, story="S-1", toolchain=toolchain, estate_source=bare
        )
        assert f"`git clone {bare}/<name>.git scratch/<name>`" in told
        assert told.startswith(plain.rstrip("\n")[:200])
        assert len(told) > len(plain)
        assert bare not in plain
    # Plan-only runs implement nothing and are told nothing.
    assert _developer_run_section(None, False, estate_source=bare) == _developer_run_section(
        None, False
    )

    # --- 3. the schema names the key ----------------------------------------------------------------
    schema = json.loads(
        (ROOT / "extensions" / "agentcore" / "overrides.schema.json").read_text(encoding="utf-8")
    )
    assert schema["properties"]["settings"]["properties"]["estate_source"] == {
        "type": ["string", "null"],
        "default": None,
    }

    # --- 4. the docs -------------------------------------------------------------------------------------
    for rel in (
        "docs/operator-guide.md",
        "autonomous_agent.example.toml",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "AA_ESTATE_SOURCE" in text or "estate_source" in text, rel
