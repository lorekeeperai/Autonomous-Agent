"""The agent process needs no benchmark module.

`ARM_PROVIDER_ENV` and `DEFAULT_MODEL_ID` live in `autonomous_agent/arm_provider.py`, so no agent-side
module imports the harness and the role images need not carry the benchmark directory (and with it
the benchmark's answer key); the harness imports the two constants from there under the names
every test and extension uses.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from autonomous_agent import processes

ROOT = Path(__file__).resolve().parents[2]
PRODUCT = ROOT / "autonomous_agent"

#: The package whose absence is asserted, spelled in parts so this file does not name it.
BLOCKED = "bench" + "marks"

IMPORT_RE = re.compile(rf"(?m)^\s*(?:from\s+{BLOCKED}(?:\.|\s)|import\s+{BLOCKED}(?:\.|\s|$))")

BLOCKER = f"""
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name == {BLOCKED!r} or name.startswith({BLOCKED + "."!r}):
            raise ImportError(f"blocked: {{name}}")
        return None
sys.meta_path.insert(0, Block())
import autonomous_agent.agent_main
import autonomous_agent.credentials
import extensions.agentcore.agent_server
print("ok")
"""


def test_autonomous_agent_imports_no_benchmark_module() -> None:
    """Every `.py` under the product, statically: no import of the benchmark package."""
    offenders = [
        str(p.relative_to(ROOT))
        for p in sorted(PRODUCT.rglob("*.py"))
        if IMPORT_RE.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == [], offenders


def test_agent_server_imports_with_the_benchmark_package_blocked() -> None:
    """The AgentCore agent server and the product's entry import with the benchmark package refused on
    `sys.meta_path` - what an image without the package does."""
    proc = processes.run(
        [sys.executable, "-c", BLOCKER],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert proc.stdout.strip() == "ok"


def test_harness_re_exports_the_product_constants() -> None:
    """`autonomous_agent.harness.abx_harness.ARM_PROVIDER_ENV` / `DEFAULT_MODEL_ID` are the product's objects."""
    from autonomous_agent import arm_provider
    from autonomous_agent.credentials import _region
    from autonomous_agent.harness import abx_harness

    assert abx_harness.ARM_PROVIDER_ENV is arm_provider.ARM_PROVIDER_ENV
    assert abx_harness.DEFAULT_MODEL_ID is arm_provider.DEFAULT_MODEL_ID
    assert (
        arm_provider.ARM_PROVIDER_ENV["ANTHROPIC_DEFAULT_FABLE_MODEL"]
        == arm_provider.DEFAULT_MODEL_ID
    )
    assert _region({}) == arm_provider.ARM_PROVIDER_ENV["AWS_REGION"]
    assert _region({"AWS_REGION": "eu-west-1"}) == "eu-west-1"
