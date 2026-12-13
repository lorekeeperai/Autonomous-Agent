"""Run arm A, B or X from a typed prompt, exactly as the benchmark launches it.

    ./.venv/bin/python local_arm_run.py -B --hyperspace <id> --prompt "<your prompt>"
    ./.venv/bin/python local_arm_run.py -B --prompt "<your prompt>"
    ./.venv/bin/python local_arm_run.py -A -B --prompt @prompt.md --corpus mojaloop

Options: -A, -B, -X (or --arm A|B|X), --prompt TEXT|@file, one of --hyperspace ID, --space SPACE_ID (a hyperspace or a
space of the store, registered as a corpus on first use) or --corpus NAME, --url-base,
--start-repo REPO (default for a many-repository corpus: auto, the store chooses), --model,
--agent-timeout, --run-id, --no-gate, --dry-run, --repeat N (the same launch N times, one after
another, then the spread of duration and list cost per arm). A paid run unless --dry-run; recall is
not scored.

A thin script, in no package and no image: the parser, the ad hoc task and the launch are
`autonomous_agent.harness.adhoc_arm`'s, which hands the benchmark's own namespace to the benchmark's own
`_run_task`. The AgentCore twin is `python -m extensions.agentcore.client arm`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from autonomous_agent.harness.adhoc_arm import cli

if __name__ == "__main__":
    raise SystemExit(cli())
