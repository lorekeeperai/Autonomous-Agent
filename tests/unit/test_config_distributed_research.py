"""The four settings of distributed Architect research.

`distributed_research` is **on** by default. The switch, the cap, the retry count and a wall-clock
timeout per job have these shapes:
the switch through `_flag` (`segment_authoring`'s shape — a misspelt value raises rather than
falling through to the default, because two trials that differ in nothing while claiming to differ
in this is the failure that matters) and the three counts through `_count`
(`max_concurrent_developers`'s and `developer_retries`' shape — env over `autonomous_agent.toml`, a
`bool` refused because `isinstance(True, int)` is True, a value below the minimum refused rather
than clamped, and the message naming its source).

What this file pins is that the settings exist, resolve and refuse as documented, and that
the example config documents each with its default and the environment variable that wins.
"""

from pathlib import Path

import pytest

from autonomous_agent.config import (
    DEFAULT_DISTRIBUTED_RESEARCH,
    DEFAULT_MAX_CONCURRENT_RESEARCHERS,
    DEFAULT_RESEARCH_RETRIES,
    DEFAULT_RESEARCH_TIMEOUT_S,
    DISTRIBUTED_RESEARCH_ENV,
    MAX_CONCURRENT_RESEARCHERS_ENV,
    RESEARCH_RETRIES_ENV,
    RESEARCH_TIMEOUT_ENV,
    Settings,
)

EXAMPLE_CONFIG = Path(__file__).resolve().parents[2] / "autonomous_agent.example.toml"


def _base(tmp_path: Path) -> dict[str, str]:
    """Both configuration sources pinned: this checkout carries an `autonomous_agent.toml`."""
    return {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}


def _toml(tmp_path: Path, line: str) -> dict[str, str]:
    """An environment whose config file carries `line` and nothing else but the required key."""
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'lorekeeper_python = "/x"\n{line}\n', encoding="utf-8")
    return {"AA_CONFIG": str(cfg)}


def test_distributed_research_defaults_on_and_parses_both_sources(tmp_path: Path) -> None:
    """On with no environment and no file; `false` from either source turns it off; env wins.

    The dataclass default, the constant and `from_env`'s resolution are asserted separately because
    they are three places the same fact lives (`test_config_design_backlog.py`'s argument). A
    misspelt value raises **naming the variable** — `AA_DISTRIBUTED_RESEARCH=treu` falling through
    to the default would run the distributed shape for an operator measuring the single-conversation
    one.
    """
    base = _base(tmp_path)
    assert DEFAULT_DISTRIBUTED_RESEARCH is True
    assert DISTRIBUTED_RESEARCH_ENV == "AA_DISTRIBUTED_RESEARCH"
    assert Settings(lorekeeper_python=Path("/x")).distributed_research is True
    assert Settings.from_env(base).distributed_research is True
    for off in ("false", "0", "no", "off"):
        assert (
            Settings.from_env({**base, DISTRIBUTED_RESEARCH_ENV: off}).distributed_research is False
        )
    assert Settings.from_env({**base, DISTRIBUTED_RESEARCH_ENV: ""}).distributed_research is True
    from_file = _toml(tmp_path, "distributed_research = false")
    assert Settings.from_env(from_file).distributed_research is False
    assert (
        Settings.from_env({**from_file, DISTRIBUTED_RESEARCH_ENV: "1"}).distributed_research is True
    ), "env wins over the file"
    on_file = _toml(tmp_path, "distributed_research = true")
    assert (
        Settings.from_env({**on_file, DISTRIBUTED_RESEARCH_ENV: "false"}).distributed_research
        is False
    ), "env wins over the file in both directions"
    with pytest.raises(ValueError, match=DISTRIBUTED_RESEARCH_ENV):
        Settings.from_env({**base, DISTRIBUTED_RESEARCH_ENV: "treu"})
    with pytest.raises(ValueError, match="distributed_research in the config file"):
        Settings.from_env(_toml(tmp_path, 'distributed_research = "treu"'))


def test_max_concurrent_researchers_defaults_to_five_and_refuses_zero(tmp_path: Path) -> None:
    """Ten researchers at once by default — and at least one.

    Zero is refused rather than clamped for `max_concurrent_developers`' reason: a cap of zero is
    not a smaller pool but no pool, a dispatch that starts no researcher while every query stays
    unanswered. A `bool` is refused because `max_concurrent_researchers = true` in a config file
    would otherwise resolve to a cap of one.
    """
    base = _base(tmp_path)
    assert DEFAULT_MAX_CONCURRENT_RESEARCHERS == 10
    assert MAX_CONCURRENT_RESEARCHERS_ENV == "AA_MAX_CONCURRENT_RESEARCHERS"
    assert Settings(lorekeeper_python=Path("/x")).max_concurrent_researchers == 10
    assert Settings.from_env(base).max_concurrent_researchers == 10
    env = MAX_CONCURRENT_RESEARCHERS_ENV
    assert Settings.from_env({**base, env: "7"}).max_concurrent_researchers == 7
    assert Settings.from_env({**base, env: "1"}).max_concurrent_researchers == 1
    assert Settings.from_env({**base, env: ""}).max_concurrent_researchers == 10
    for raw in ("0", "-1", "five", "2.5"):
        with pytest.raises(ValueError, match=env):
            Settings.from_env({**base, env: raw})
    with pytest.raises(ValueError, match="max_concurrent_researchers in the config file"):
        Settings.from_env(_toml(tmp_path, "max_concurrent_researchers = 0"))
    with pytest.raises(ValueError, match="max_concurrent_researchers in the config file"):
        Settings.from_env(_toml(tmp_path, "max_concurrent_researchers = true"))
    from_file = _toml(tmp_path, "max_concurrent_researchers = 7")
    assert Settings.from_env(from_file).max_concurrent_researchers == 7
    assert (
        Settings.from_env({**from_file, env: "2"}).max_concurrent_researchers == 2
    ), "env wins over the file"


def test_research_retries_defaults_to_one_and_refuses_negative(tmp_path: Path) -> None:
    """One more attempt after the first — and at least zero.

    Zero is a *legal* value, as it is for `developer_retries`: no retry is a coherent policy (fail
    on the first failure), whereas no cap is no dispatch. A negative count means nothing, and a
    `bool` is refused for the same reason it is on the cap.
    """
    base = _base(tmp_path)
    assert DEFAULT_RESEARCH_RETRIES == 1
    assert RESEARCH_RETRIES_ENV == "AA_RESEARCH_RETRIES"
    assert Settings(lorekeeper_python=Path("/x")).research_retries == 1
    assert Settings.from_env(base).research_retries == 1
    assert Settings.from_env({**base, RESEARCH_RETRIES_ENV: "0"}).research_retries == 0
    assert Settings.from_env({**base, RESEARCH_RETRIES_ENV: "3"}).research_retries == 3
    assert Settings.from_env({**base, RESEARCH_RETRIES_ENV: ""}).research_retries == 1
    for raw in ("-1", "one", "1.5"):
        with pytest.raises(ValueError, match=RESEARCH_RETRIES_ENV):
            Settings.from_env({**base, RESEARCH_RETRIES_ENV: raw})
    with pytest.raises(ValueError, match="research_retries in the config file"):
        Settings.from_env(_toml(tmp_path, "research_retries = -1"))
    with pytest.raises(ValueError, match="research_retries in the config file"):
        Settings.from_env(_toml(tmp_path, "research_retries = false"))
    from_file = _toml(tmp_path, "research_retries = 0")
    assert Settings.from_env(from_file).research_retries == 0
    assert (
        Settings.from_env({**from_file, RESEARCH_RETRIES_ENV: "2"}).research_retries == 2
    ), "env wins over the file"


def test_research_timeout_defaults_to_900_seconds_and_refuses_zero(tmp_path: Path) -> None:
    """Fifteen minutes per research attempt by default, and at least one second.

    900 s is the read timeout of the Architect's design call. Zero is refused rather than
    clamped: a timeout of zero seconds is not a shorter wait but no wait, every attempt failing
    before its first Lorekeeper call while the dispatch reports each as timed out. A `bool` is
    refused for the cap's reason.
    """
    base = _base(tmp_path)
    assert DEFAULT_RESEARCH_TIMEOUT_S == 900
    assert RESEARCH_TIMEOUT_ENV == "AA_RESEARCH_TIMEOUT"
    assert Settings(lorekeeper_python=Path("/x")).research_timeout == 900
    assert Settings.from_env(base).research_timeout == 900
    assert Settings.from_env({**base, RESEARCH_TIMEOUT_ENV: "1"}).research_timeout == 1
    assert Settings.from_env({**base, RESEARCH_TIMEOUT_ENV: "1800"}).research_timeout == 1800
    assert Settings.from_env({**base, RESEARCH_TIMEOUT_ENV: ""}).research_timeout == 900
    for raw in ("0", "-5", "15m", "1.5"):
        with pytest.raises(ValueError, match=RESEARCH_TIMEOUT_ENV):
            Settings.from_env({**base, RESEARCH_TIMEOUT_ENV: raw})
    with pytest.raises(ValueError, match="research_timeout in the config file"):
        Settings.from_env(_toml(tmp_path, "research_timeout = 0"))
    with pytest.raises(ValueError, match="research_timeout in the config file"):
        Settings.from_env(_toml(tmp_path, "research_timeout = true"))
    from_file = _toml(tmp_path, "research_timeout = 1")
    assert Settings.from_env(from_file).research_timeout == 1
    assert (
        Settings.from_env({**from_file, RESEARCH_TIMEOUT_ENV: "600"}).research_timeout == 600
    ), "env wins over the file"


def test_the_example_config_documents_the_four_research_keys() -> None:
    """The template names each key with its default and the variable that wins, and counts its keys.

    The defaults are asserted as the literal `#   key = value` lines an operator uncomments, built
    from the constants so the template cannot say one number while the code says another; the count
    sentence is the part of a template that goes stale first, which is why `test_config.py` holds it
    normative.
    """
    text = EXAMPLE_CONFIG.read_text(encoding="utf-8")
    default_switch = "true" if DEFAULT_DISTRIBUTED_RESEARCH else "false"
    for line in (
        f"distributed_research = {default_switch}",
        f"max_concurrent_researchers = {DEFAULT_MAX_CONCURRENT_RESEARCHERS}",
        f"research_retries = {DEFAULT_RESEARCH_RETRIES}",
        f"research_timeout = {DEFAULT_RESEARCH_TIMEOUT_S}",
    ):
        assert f"#   {line}" in text, f"{line!r} must be documented in the template's shape"
    for env_var in (
        DISTRIBUTED_RESEARCH_ENV,
        MAX_CONCURRENT_RESEARCHERS_ENV,
        RESEARCH_RETRIES_ENV,
        RESEARCH_TIMEOUT_ENV,
    ):
        assert env_var in text, f"{env_var} wins over the file and must be documented"
    assert "All forty-one keys above are top level" in text, (
        "the file's own count of its top-level keys moves with the keys; a new key with a sentence "
        "still saying the old number is the drift the pin in test_config.py exists to catch"
    )
    assert (
        "All eleven keys above are top level" not in text
    ), "the pre-23/09/2026 count must not linger"
