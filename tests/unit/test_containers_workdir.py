"""`container_run_argv` takes the container's working directory. The default is
`CONTAINER_WORKSPACE`; a multirepo agent arm runs with the trial root mounted at the
workspace and the start clone as its working directory, `-w /workspace/<start>`."""

from __future__ import annotations

from autonomous_agent.containers import CONTAINER_WORKSPACE, container_run_argv


class _NoMounts:
    def bind_args(self) -> list[str]:
        return []

    def host_paths(self) -> tuple[str, ...]:
        return ()


def _argv(**kw: object) -> list[str]:
    return container_run_argv(
        runtime="docker",
        image="img:1",
        name="n",
        run_id="r",
        mounts=_NoMounts(),
        env={},
        command=["true"],
        **kw,  # type: ignore[arg-type]
    )


def test_container_run_argv_workdir_default_and_given() -> None:
    default = _argv()
    assert default[default.index("-w") + 1] == CONTAINER_WORKSPACE
    assert default == _argv(workdir=CONTAINER_WORKSPACE), "the default spelled out is the same argv"
    given = _argv(workdir=f"{CONTAINER_WORKSPACE}/central-ledger")
    assert given[given.index("-w") + 1] == f"{CONTAINER_WORKSPACE}/central-ledger"
    assert given.count("-w") == 1
    assert [t for t in given if t != f"{CONTAINER_WORKSPACE}/central-ledger"] == [
        t for t in default if t != CONTAINER_WORKSPACE
    ], "only the -w value differs"
