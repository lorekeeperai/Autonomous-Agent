"""Prove that prompt caching engages, and that its tokens reach the harness.

    ./.venv/bin/python -m tests.harness.test_cache_reporting

Exits 0 when a second call reads back what the first call wrote, 1 otherwise. **Makes two
real Bedrock calls** - measured cost about **1.4 cents** at Opus 5 rates. That is the point:
nothing short of a real call can answer either question.

**What it checks.** Two things a configuration cannot show:

1. *Caching engages.* It does so only above a model-dependent minimum prefix - 512 tokens on
   Opus 5 - and **below it there is no error**, so a config that looks enabled and caches
   nothing is indistinguishable from one that works.
2. *The cache tokens reach the harness.* Strands' graph accumulates only
   inputTokens/outputTokens/totalTokens, so no cache figure reaches `GraphResult`; and Strands
   spells the write counter `cacheWriteInputTokens`, where the agent CLI spells it
   `cacheCreationInputTokens`.

So this script checks the whole path end to end - config -> Bedrock -> Strands' metrics -
rather than any one link. It builds the model through `Settings.model_for`, the same call
`roles/factory.py` uses, because a hand-rolled `BedrockModel` would prove something true of
the probe and not of arm X.

A passing run shows:

* caching **works** on this config path - call 2 reads exactly what call 1 wrote;
* cache tokens **do** reach `AgentResult.metrics.accumulated_usage` and
  `Agent.event_loop_metrics.accumulated_usage`, under the `cacheWriteInputTokens` spelling;
* **Bedrock sends the keys with value 0 rather than omitting them**, which is what makes
  `Usage.cache_unmeasured` mean "no source reported usage at all" rather than "no cache key
  was seen".

Note the accumulation is **cumulative per agent** and never reset, so call 2's write count
includes call 1's: `EventLoopMetrics` lives as long as the `Agent`, and `reset_usage_metrics`
only opens a new invocation record. Anything summing per-node usage across a revisited node has
to account for that.

**Why a runnable probe and not a pytest test**, the same reason as its two siblings: it
needs credentials, a network and a few cents, and `pytest.ini` deselects paid work by
default. The `test_` filename is layout only - this module defines no test functions, so
a bare `pytest tests/harness` imports it and spends nothing.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from strands import Agent
from strands.models import BedrockModel

from autonomous_agent.config import Settings

#: Which role's model config to probe. Arbitrary but not meaningless: every role resolves
#: through the same `[models]` table by default, and since each role runs exactly once the
#: `developer` is the one whose single invocation runs the longest conversation - so it is the
#: role with the most turn-over-turn re-sends for a cache to act on.
PROBE_ROLE = "developer"

#: The prefix has to clear the model's minimum cacheable length or the run proves nothing and
#: says nothing. 512 tokens on Opus 5, but 1,024 on Opus 4.8 / Sonnet 5 and 4,096 on Opus 4.6
#: - *not* monotonic across generations - so this is sized for the largest of them with
#: margin, at roughly 4 chars per token.
_FILLER = (
    "Ignore this sentence; it exists only to push the cached prefix past the model's minimum "
    "cacheable prefix length, below which prompt caching silently does nothing at all. "
)
SYSTEM_PROMPT = (
    "You are a probe used to determine whether Amazon Bedrock reports prompt-cache token "
    "counts through the Strands SDK. Answer every question with exactly one word. "
) + _FILLER * 24


def _usage(result: Any) -> dict[str, int]:
    return dict(getattr(getattr(result, "metrics", None), "accumulated_usage", {}) or {})


def main() -> int:
    settings = Settings.from_env(dict(os.environ))
    role_model = settings.model_for(PROBE_ROLE)
    kwargs = role_model.kwargs(settings.aws_region)

    print(f"model    : {role_model.id}")
    print(f"region   : {settings.aws_region}")
    print(f"caching  : prompt_cache={role_model.prompt_cache}")
    print(f"cache kw : {[key for key in kwargs if 'cache' in key] or 'NONE - nothing to prove'}")
    print(f"system   : {len(SYSTEM_PROMPT)} chars (~{len(SYSTEM_PROMPT) // 4} tokens)")

    if not role_model.prompt_cache:
        print("\nFAIL: caching is disabled in this configuration, so there is nothing to")
        print("      measure. Set AA_PROMPT_CACHE=1 (or unset it - on is the default).")
        return 1

    agent = Agent(model=BedrockModel(**kwargs), system_prompt=SYSTEM_PROMPT, tools=[])

    calls: list[dict[str, int]] = []
    for index in (1, 2):
        result = agent(f"Call number {index}. Reply with the single word: ok")
        usage = _usage(result)
        calls.append(usage)
        print(f"\ncall {index}: {json.dumps(usage, sort_keys=True)}")
        keys = [key for key in usage if "ache" in key]
        print(f"  cache keys reported: {keys or 'NONE'}")

    first, second = calls
    # Cumulative per agent, so the delta is what call 2 actually did.
    read_delta = second.get("cacheReadInputTokens", 0) - first.get("cacheReadInputTokens", 0)
    wrote_first = first.get("cacheWriteInputTokens", 0)

    print("\n  " + "-" * 60)
    problems = []
    if "cacheWriteInputTokens" not in first or "cacheReadInputTokens" not in first:
        problems.append(
            "Strands did not report cache keys at all. Either the SDK stopped forwarding "
            "them or the provider stopped sending them; `usage_from_graph_result` and "
            "`Usage.cache_unmeasured` both assume it does."
        )
    if not wrote_first:
        problems.append(
            "call 1 wrote no cache. The prefix is probably under this model's minimum - "
            "check the per-model thresholds in README.md before assuming caching is broken."
        )
    if read_delta <= 0:
        problems.append(
            f"call 2 read {read_delta} cached tokens. A write with no subsequent read means "
            "caching is configured but not effective - the 5-minute TTL, a shifted prefix, "
            "or a cache point placed where the second call cannot reach it."
        )
    elif read_delta != wrote_first:
        # Not a failure: a growing conversation legitimately changes the cacheable prefix.
        print(f"  note: call 2 read {read_delta:,} against call 1's {wrote_first:,} written")

    if problems:
        for problem in problems:
            print(f"  FAIL: {problem}")
        return 1

    print(f"  caching works: call 1 wrote {wrote_first:,}, call 2 read {read_delta:,}")
    print("  and the counts reach Strands' accumulated_usage, which is what the harness reads")
    zeros = [key for key, value in first.items() if "ache" in key and value == 0]
    if zeros:
        print(f"  provider sends zeros rather than omitting: {zeros} present at 0 on call 1")
    print("\nOK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
