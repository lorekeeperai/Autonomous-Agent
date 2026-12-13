"""The benchmark's name for `autonomous_agent.credentials`. One module object under two names: after
the import below `autonomous_agent.harness.arm_credentials` *is* `autonomous_agent.credentials`, so a test that
patches `arm_credentials._default_session` (the credential guard of a test suite's `conftest.py`)
patches the one the product and the harness both call - a copy of the names would leave the product
building real sessions under the guard.
The explicit imports are for the type checker, which does not follow the swap.
"""

from __future__ import annotations

import sys

from autonomous_agent import credentials as _credentials
from autonomous_agent.credentials import *
from autonomous_agent.credentials import _default_session, _region  # noqa: F401

sys.modules[__name__] = _credentials
