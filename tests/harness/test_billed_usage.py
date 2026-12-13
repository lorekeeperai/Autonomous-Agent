"""Ask AWS which pricing column it metered this account's Claude traffic on.

    ./.venv/bin/python -m tests.harness.test_billed_usage [--start YYYY-MM-DD] [--end YYYY-MM-DD]

Exits 0 when the metered usage types agree with the constants `accounting.py` prices
with, 1 otherwise, printing what it found either way.

**Why this exists.** `test_bedrock_pricing.py` checks that the *rates* in
`accounting.py` match AWS's published price list. It cannot check that they are the
right *column*: AWS publishes an in-region "Standard" column ($5.50/$27.50) and a
cross-region "Standard, Global" one ($5.00/$25.00), and nothing in the price list says
which a `us.`-prefixed geo inference profile bills against.

Cost Explorer settles it, because a usage type names the dimension AWS actually metered:

    USE1-anthropic.claude-opus-5-...-input-tokens-standard          <- in-region Standard
    USE1-CohereEmbedV4-input-tokens-cross-region-global             <- the other column

Both shapes appear in this account, so the absence of `-global` on the Claude dimensions
is evidence and not just an absence of evidence.

**Why this is a runnable probe and not a pytest test** (the `test_` filename is layout
only - it defines no test functions, so collection runs nothing), for the same two
reasons as its sibling: it needs network and credentials, and `GetCostAndUsage` is
billed per request. It also reads an
account, so its answer is about *where this ran*, not about the code - a checkout on
another account should expect different output and must not be told its constants are
wrong.

**What it deliberately does not do: corroborate token counts.** The `UsageQuantity` values
come back with `Unit: N/A`, at day granularity, mixing every workload on the account. They
cannot be reconciled against a run's recorded tokens and this script does not try - it
reads usage-type *names* only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

from autonomous_agent.harness.accounting import (
    BEDROCK_GLOBAL_INPUT_USD_PER_MTOK,
    INPUT_USD_PER_MTOK,
    OUTPUT_USD_PER_MTOK,
)

#: The Bedrock service as Cost Explorer names it. Not "Amazon Bedrock" - the dimension
#: value carries the "Service" suffix and a wrong value returns zero groups rather than an
#: error, which would read as "no Claude usage" instead of "wrong filter".
CE_SERVICE = "Amazon Bedrock Service"

#: Usage types for the model this pipeline runs. Matched loosely on the model name because
#: AWS embeds an internal segment between the model and the dimension
#: (`anthropic.claude-opus-5-mantle-input-tokens-standard`) that is not documented and has
#: no reason to be stable.
MODEL_RE = re.compile(r"anthropic\.claude-opus-5", re.IGNORECASE)

#: What the suffix has to be for `INPUT_USD_PER_MTOK` to be the right constant.
IN_REGION_SUFFIX = "-standard"
#: What it would be if the geo profile billed on the cross-region column instead, in which
#: case every arm-X figure in the report is 10% high and `BEDROCK_GLOBAL_*` is the right set.
GLOBAL_MARKER = "global"


def usage_types(start: str, end: str) -> dict[str, float]:
    """`{usage type: USD}` for Bedrock over `[start, end)`, via the AWS CLI.

    Shelling out rather than importing boto3: this harness does not depend on boto3 at all
    (the pipeline reaches Bedrock through Strands), and adding the dependency for one
    read-only diagnostic that already needs the CLI's credential resolution is a poor
    trade.
    """
    proc = subprocess.run(
        [
            "aws",
            "ce",
            "get-cost-and-usage",
            "--time-period",
            f"Start={start},End={end}",
            "--granularity",
            "DAILY",
            "--metrics",
            "UnblendedCost",
            "--filter",
            json.dumps({"Dimensions": {"Key": "SERVICE", "Values": [CE_SERVICE]}}),
            "--group-by",
            "Type=DIMENSION,Key=USAGE_TYPE",
            "--output",
            "json",
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "aws ce get-cost-and-usage failed")
    out: dict[str, float] = {}
    for period in json.loads(proc.stdout)["ResultsByTime"]:
        for group in period["Groups"]:
            key = group["Keys"][0]
            out[key] = out.get(key, 0.0) + float(group["Metrics"]["UnblendedCost"]["Amount"])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-08-15", help="inclusive, YYYY-MM-DD")
    parser.add_argument("--end", default="2026-08-18", help="exclusive, YYYY-MM-DD")
    args = parser.parse_args()

    print(f"querying Cost Explorer for {CE_SERVICE}, {args.start}..{args.end}")
    try:
        found = usage_types(args.start, args.end)
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"FAIL: {exc}")
        return 1

    claude = {key: usd for key, usd in found.items() if MODEL_RE.search(key)}
    if not claude:
        print(
            "FAIL: no Claude Opus 5 usage types in this window. Either the account did not "
            "run this model, or Cost Explorer has not processed the window yet (it lags "
            "~24h and marks recent periods Estimated). This is not a verdict on the "
            "constants - re-run over a settled window."
        )
        return 1

    print(f"\n  {'metered usage type':68s} {'USD':>12s}")
    for key in sorted(claude):
        print(f"  {key:68s} {claude[key]:12.6f}")

    ok = True
    in_region = [key for key in claude if key.endswith(IN_REGION_SUFFIX)]
    global_col = [key for key in claude if GLOBAL_MARKER in key.lower()]

    print("\n  which column AWS metered:")
    if in_region and not global_col:
        print(
            f"    in-region 'Standard' on {len(in_region)} dimension(s), no '{GLOBAL_MARKER}' "
            f"anywhere -> INPUT_USD_PER_MTOK={INPUT_USD_PER_MTOK} is the right constant"
        )
    elif global_col:
        print(
            f"    MISMATCH: {len(global_col)} dimension(s) carry '{GLOBAL_MARKER}'. If this "
            f"account's traffic bills cross-region, the report is priced 10% high and "
            f"BEDROCK_GLOBAL_* ({BEDROCK_GLOBAL_INPUT_USD_PER_MTOK}) is the right set:"
        )
        for key in sorted(global_col):
            print(f"      {key}")
        ok = False
    else:
        print(f"    INCONCLUSIVE: no dimension ends in '{IN_REGION_SUFFIX}' and none says global")
        ok = False

    # The contrast case, which is what makes the absence above meaningful. Without it,
    # "no -global suffix" could just mean this account never emits one.
    others = [key for key in found if GLOBAL_MARKER in key.lower() and key not in claude]
    print("\n  control - does this account emit cross-region usage types at all?")
    if others:
        # `min`, not `sorted(...)[0]`: one example, deterministically chosen, without sorting
        # the whole list to throw it away (ruff FURB192).
        print(f"    yes, {len(others)} on other models, e.g. {min(others)}")
        print("    so the absence of one on Claude Opus 5 is evidence, not a gap in the data")
    else:
        print(
            "    none found. The absence on Claude cannot be read as in-region billing on "
            "its own - weaken the claim in the report to match."
        )
        ok = False

    print(f"\n  (output priced at {OUTPUT_USD_PER_MTOK}/MTok on the same column)")
    print(
        "\nOK: metered usage types agree with accounting.py"
        if ok
        else "\nFAIL: see above; ABX_REPORT.md section 10 states the claim this checks"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
