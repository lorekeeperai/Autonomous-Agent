"""The three settings of the design-backlog flow.

`fan_out_developers` is **on** by default: the flow is the fan-out plus a cap, a retry count and a
backlog document. `AA_FAN_OUT_DEVELOPERS=false` restores the single Developer exactly. The cap and the
retry count are two int settings modelled on `segment_batch`: env over `autonomous_agent.toml`,
a `bool` refused because `isinstance(True, int)` is True, and a value below the minimum refused
rather than clamped — a cap of zero would start no child while every gate reported success, and a
negative retry count means nothing at all.

What this file pins is that the settings exist, resolve and refuse as documented, and that
`build_roles` supplies the `developer_factory` a default-on fan-out needs, so `graph.py`'s guard is
unreachable from `build_roles` output whichever way the setting is set.
"""

from pathlib import Path

import pytest

from autonomous_agent.config import (
    DEFAULT_DEVELOPER_RETRIES,
    DEFAULT_FAN_OUT_DEVELOPERS,
    DEFAULT_MAX_CONCURRENT_DEVELOPERS,
    DEVELOPER_RETRIES_ENV,
    FAN_OUT_DEVELOPERS_ENV,
    MAX_CONCURRENT_DEVELOPERS_ENV,
    Settings,
)


def _base(tmp_path: Path) -> dict[str, str]:
    """Both configuration sources pinned: this checkout carries an `autonomous_agent.toml`."""
    return {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}


def test_the_fan_out_is_on_by_default_and_off_by_env(tmp_path: Path) -> None:
    """On with no environment and no file; `false` or `0` from either source turns it off.

    The dataclass default, the constant and `from_env`'s resolution are asserted separately because
    they are three places the same fact lives, and a flip that reached two of them would be a
    `Settings()` built by hand disagreeing with every production `Settings.from_env`.
    """
    base = _base(tmp_path)
    assert DEFAULT_FAN_OUT_DEVELOPERS is True
    assert Settings(lorekeeper_python=Path("/x")).fan_out_developers is True
    assert Settings.from_env(base).fan_out_developers is True
    for off in ("false", "0", "no", "off"):
        assert Settings.from_env({**base, FAN_OUT_DEVELOPERS_ENV: off}).fan_out_developers is False
    assert Settings.from_env({**base, FAN_OUT_DEVELOPERS_ENV: ""}).fan_out_developers is True
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nfan_out_developers = false\n', encoding="utf-8")
    assert Settings.from_env({"AA_CONFIG": str(cfg)}).fan_out_developers is False
    assert (
        Settings.from_env({"AA_CONFIG": str(cfg), FAN_OUT_DEVELOPERS_ENV: "1"}).fan_out_developers
        is True
    ), "env wins over the file in both directions"


def test_max_concurrent_developers_defaults_to_five_and_refuses_zero_and_bool(
    tmp_path: Path,
) -> None:
    """Ten children at once by default — `dev_pool.WAVE_LIMIT`'s number as a setting — and ≥ 1.

    Zero is refused rather than clamped for `segment_batch`'s reason: a cap of zero is not a smaller
    pool but no pool, a dispatcher that starts no child while every story stays `not-started` and no
    gate says why. A `bool` is refused because `max_concurrent_developers = true` in a config file would
    otherwise resolve to a cap of one.
    """
    base = _base(tmp_path)
    assert DEFAULT_MAX_CONCURRENT_DEVELOPERS == 10
    assert MAX_CONCURRENT_DEVELOPERS_ENV == "AA_MAX_CONCURRENT_DEVELOPERS"
    assert Settings(lorekeeper_python=Path("/x")).max_concurrent_developers == 10
    assert Settings.from_env(base).max_concurrent_developers == 10
    assert (
        Settings.from_env({**base, MAX_CONCURRENT_DEVELOPERS_ENV: "3"}).max_concurrent_developers
        == 3
    )
    assert (
        Settings.from_env({**base, MAX_CONCURRENT_DEVELOPERS_ENV: "1"}).max_concurrent_developers
        == 1
    )
    assert (
        Settings.from_env({**base, MAX_CONCURRENT_DEVELOPERS_ENV: ""}).max_concurrent_developers
        == 10
    )
    # 0 is the unbounded width (the `[agentcore]` scope's default), on every backend; a negative
    # number, a word and a fraction are refused.
    unbounded = Settings.from_env({**base, MAX_CONCURRENT_DEVELOPERS_ENV: "0"})
    assert unbounded.max_concurrent_developers == 0 and unbounded.developer_concurrency is None
    for raw in ("-1", "five", "2.5"):
        with pytest.raises(ValueError, match=MAX_CONCURRENT_DEVELOPERS_ENV):
            Settings.from_env({**base, MAX_CONCURRENT_DEVELOPERS_ENV: raw})
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nmax_concurrent_developers = -1\n', encoding="utf-8")
    with pytest.raises(ValueError, match="max_concurrent_developers in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})
    cfg.write_text('lorekeeper_python = "/x"\nmax_concurrent_developers = true\n', encoding="utf-8")
    with pytest.raises(ValueError, match="max_concurrent_developers in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})
    cfg.write_text('lorekeeper_python = "/x"\nmax_concurrent_developers = "2"\n', encoding="utf-8")
    assert Settings.from_env({"AA_CONFIG": str(cfg)}).max_concurrent_developers == 2


def test_developer_retries_defaults_to_two_and_refuses_negative(tmp_path: Path) -> None:
    """Two more attempts after the first — three in all — and ≥ 0.

    Zero is a *legal* value here, unlike the cap: no retry is a coherent policy (fail on the first
    failure), whereas no cap is no dispatcher. A negative count means nothing, and a `bool` is refused
    for the same reason it is on the cap.
    """
    base = _base(tmp_path)
    assert DEFAULT_DEVELOPER_RETRIES == 2
    assert DEVELOPER_RETRIES_ENV == "AA_DEVELOPER_RETRIES"
    assert Settings(lorekeeper_python=Path("/x")).developer_retries == 2
    assert Settings.from_env(base).developer_retries == 2
    assert Settings.from_env({**base, DEVELOPER_RETRIES_ENV: "0"}).developer_retries == 0
    assert Settings.from_env({**base, DEVELOPER_RETRIES_ENV: "5"}).developer_retries == 5
    assert Settings.from_env({**base, DEVELOPER_RETRIES_ENV: ""}).developer_retries == 2
    for raw in ("-1", "two", "1.5"):
        with pytest.raises(ValueError, match=DEVELOPER_RETRIES_ENV):
            Settings.from_env({**base, DEVELOPER_RETRIES_ENV: raw})
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\ndeveloper_retries = -1\n', encoding="utf-8")
    with pytest.raises(ValueError, match="developer_retries in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})
    cfg.write_text('lorekeeper_python = "/x"\ndeveloper_retries = false\n', encoding="utf-8")
    with pytest.raises(ValueError, match="developer_retries in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})
    cfg.write_text('lorekeeper_python = "/x"\ndeveloper_retries = 0\n', encoding="utf-8")
    assert Settings.from_env({"AA_CONFIG": str(cfg)}).developer_retries == 0


def test_env_wins_over_the_toml_for_both(tmp_path: Path) -> None:
    """Highest-wins, the same order as `segment_batch`, and it matters for `implement_code`'s reason.

    Both are per-run knobs an operator turns on the machine that configured them: a file that beat the
    environment would make `AA_MAX_CONCURRENT_DEVELOPERS=1` a no-op exactly where a run is being
    throttled, and `AA_DEVELOPER_RETRIES=0` a no-op exactly where a failure should stop the flow at
    once.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        'lorekeeper_python = "/x"\nmax_concurrent_developers = 2\ndeveloper_retries = 0\n',
        encoding="utf-8",
    )
    from_file = Settings.from_env({"AA_CONFIG": str(cfg)})
    assert from_file.max_concurrent_developers == 2
    assert from_file.developer_retries == 0
    overridden = Settings.from_env(
        {"AA_CONFIG": str(cfg), MAX_CONCURRENT_DEVELOPERS_ENV: "7", DEVELOPER_RETRIES_ENV: "4"}
    )
    assert overridden.max_concurrent_developers == 7
    assert overridden.developer_retries == 4
    # One overridden, the other from the file: the two ladders are independent.
    mixed = Settings.from_env({"AA_CONFIG": str(cfg), DEVELOPER_RETRIES_ENV: "1"})
    assert mixed.max_concurrent_developers == 2
    assert mixed.developer_retries == 1


def test_build_roles_always_supplies_a_developer_factory(tmp_path: Path) -> None:
    """`roles/factory.py` builds the factory unconditionally, so the default-on fan-out cannot hit
    `graph.py`'s guard — asserted, because a default that reaches a refusal on every ordinary run is
    the most expensive shape a default can take.

    Both configurations are built and both are handed to `build_graph`: the on shape is the one that
    reads the factory, the off shape is the one that must still carry it (a closure costs nothing,
    and the asymmetry with the Executer is deliberate).
    """
    from autonomous_agent.graph import build_graph
    from autonomous_agent.ledger import new_run
    from autonomous_agent.roles.factory import build_roles

    env = {
        "LOREKEEPER_PYTHON": "/x",
        "AA_CONFIG": str(tmp_path / "absent.toml"),
        "AA_RUNS_DIR": str(tmp_path / "runs"),
        "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        "AA_AUTHORITY_MODEL": "a",
        "AA_IMPLEMENTER_MODEL": "i",
        "AA_IMPLEMENT_CODE": "0",
    }
    default = Settings.from_env(env)
    assert default.fan_out_developers is True, "the default under test is the on shape"
    single = Settings.from_env({**env, FAN_OUT_DEVELOPERS_ENV: "0"})
    assert single.fan_out_developers is False

    for settings, run_id in ((default, "default-on"), (single, "pinned-off")):
        ledger = new_run(settings, run_id)
        roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False)
        assert callable(roles.developer_factory), run_id
        # The guard at `graph.py` raises `ValueError` naming `developer_factory` when the setting is
        # on and the factory is None; a graph built from `build_roles` output must never see it.
        graph = build_graph(roles, ledger, settings)
        assert graph is not None, run_id
