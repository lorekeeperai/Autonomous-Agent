"""The insights tool, loaded by path.

The tool is a script, not a module of a package: the tests that exercise it import
`insights` from here, the one place that knows where it lives."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

TOOL = Path(__file__).resolve().parents[2] / ".sdd" / "insights.py"
MODULE_NAME = "sdd_insights_tool"


def load() -> ModuleType:
    """The tool as a module, executed once per interpreter."""
    loaded = sys.modules.get(MODULE_NAME)
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(MODULE_NAME, TOOL)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {TOOL}")
    module = importlib.util.module_from_spec(spec)
    # Registered before execution: its dataclasses resolve their annotations through sys.modules.
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


insights = load()
