"""`configured_model_ids` reads only model ids.

The Price List step prices model ids and nothing else: a scan over every `AA_MODEL_*` variable would
price `AA_MODEL_RETRY_ATTEMPTS=6` as a model (`bedrock rates: 6 us-east-1 — static table`). Three
groups: (1) an environment carrying that variable yields the run's model only; (2) the offline
pricing payload over that list has no numeric-only key; (3) every `ROLE_TIERS` role's
`AA_MODEL_<ROLE>` is read. Every figure is synthetic; no network, no recorded run.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.config import ROLE_TIERS
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.accounting import clear_installed_rate_cards


def test_exit_criteria_configured_model_ids(tmp_path: Path) -> None:
    model = "us.anthropic.claude-fable-5-1"
    env = {
        "AA_MODEL_RETRY_ATTEMPTS": "6",
        "AA_MODEL_MAX_TOKENS": "80000",
        **{f"AA_MODEL_{role.upper()}": model for role in ROLE_TIERS},
    }
    # (1)
    ids = abx_benchmark.configured_model_ids(model, env)
    assert ids == [model]
    # (2)
    clear_installed_rate_cards()
    try:
        payload = abx_benchmark.install_price_list_rates(
            ids, "us-east-1", client_factory=None, cache_dir=tmp_path
        )
    finally:
        clear_installed_rate_cards()
    assert list(payload) == [model] and not any(k.isdigit() for k in payload)
    # (3)
    per_role = {f"AA_MODEL_{role.upper()}": f"id-{role}" for role in ROLE_TIERS}
    assert set(abx_benchmark.configured_model_ids(None, per_role)) == set(per_role.values())
    assert all(key in abx_benchmark.MODEL_ID_KEYS for key in per_role)
    assert "AA_MODEL_RETRY_ATTEMPTS" not in abx_benchmark.MODEL_ID_KEYS
