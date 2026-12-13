"""An early baseline that proved unusable is not computed a second time.

``--early-baselines`` gives every early baseline a package cache of its own. The ``BaselineMemory``
key (``environment_fingerprint``) leaves the package cache's path out - the runtime, ``NODE_BIN``,
the ``PATH`` and ``which`` stay - so a verdict the worker remembered under the early cache is the
one the gate reads when it asks under the shared cache, and the same failing install is not run
once more.

Hermetic: git on a tiny repository, a canned runner.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness.maven import LOCAL_RUNTIME, BaselineUnusable
from autonomous_agent.harness.node_gate import BaselineMemory, environment_fingerprint
from tests.harness.test_node_gate_gate import Canned, _ask, _corpus_repo, _install


def test_the_fingerprint_leaves_the_cache_path_out(tmp_path: Path) -> None:
    env = {"PATH": "/usr/bin:/bin"}
    shared = environment_fingerprint("docker", tmp_path / ".npm", env)
    early = environment_fingerprint("docker", tmp_path / "early-cache" / "alpha", env)
    assert shared == early
    assert shared != environment_fingerprint(LOCAL_RUNTIME, tmp_path / ".npm", env)
    assert shared != environment_fingerprint("docker", tmp_path / ".npm", {"PATH": "/opt/bin"})


def test_an_early_unusable_baseline_is_read_from_memory_by_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_root = tmp_path / "corpus"
    alpha = _corpus_repo(corpus_root, "alpha")
    cache_dir = tmp_path / "_baselines"
    fake = _install(
        monkeypatch,
        {
            "alpha": Canned(
                stdout="npm ERR! code ERESOLVE\n",
                exit_code=1,
                installed=False,
                make_node_modules=False,
            )
        },
    )
    memory = BaselineMemory()
    # The worker's request: its own package cache.
    with pytest.raises(BaselineUnusable) as early:
        _ask(corpus_root, alpha, cache_dir, tmp_path / "early-cache" / "alpha", memory)
    # The gate's request: the shared package cache.
    with pytest.raises(BaselineUnusable) as gate:
        _ask(corpus_root, alpha, cache_dir, tmp_path / ".npm", memory)
    assert fake.names == ["alpha"], "the install is not run a second time"
    assert str(gate.value).startswith("remembered")
    assert str(early.value) in str(gate.value)
    assert len(memory) == 1
