"""`autonomous_agent/harness/gate_slots.py`: the gate's serialisation as a recorded, resizable width. `GateSlots(1)` behaves as
a `threading.Lock` (`acquire(blocking, timeout)`, `release`, `locked`, the context manager),
`slot()` yields a `Slot` with the seconds waited and the width, `resize` refuses while a slot is held,
and `gate_width` reads `AA_GATE_WIDTH` (default 1; `0` or a non-integer raises)."""

from __future__ import annotations

import threading

import pytest

from autonomous_agent.harness.gate_slots import (
    DEFAULT_GATE_WIDTH,
    GATE_WIDTH_ENV,
    GateSlots,
    Slot,
    gate_width,
)


def test_width_one_is_a_lock_and_slot_records_the_wait() -> None:
    slots = GateSlots(1)
    assert slots.width == 1
    assert slots.locked() is False
    assert slots.acquire() is True
    assert slots.locked() is True
    # The second taker waits and gives up - exactly what `threading.Lock.acquire(timeout=)` says.
    assert slots.acquire(timeout=0.05) is False
    assert slots.acquire(blocking=False) is False
    slots.release()
    assert slots.locked() is False
    with pytest.raises(RuntimeError):
        slots.release()

    # The context manager holds one slot for the block.
    with slots:
        assert slots.locked() is True
    assert slots.locked() is False

    # `slot()` records how long the taker waited: nothing when the slot was free ...
    with slots.slot() as free:
        assert isinstance(free, Slot)
        assert free.width == 1 and free.waited_s == 0.0
    # ... and the wait when another thread held it.
    holder_done = threading.Event()
    held = threading.Event()

    def hold() -> None:
        with slots:
            held.set()
            holder_done.wait(2.0)

    holder = threading.Thread(target=hold)
    holder.start()
    assert held.wait(2.0)
    timer = threading.Timer(0.2, holder_done.set)
    timer.start()
    with slots.slot() as waited:
        assert waited.waited_s >= 0.15, waited
        assert waited.width == 1
    holder.join()


def test_width_two_admits_two_and_resize_refuses_while_held() -> None:
    slots = GateSlots(2)
    assert slots.acquire() and slots.acquire()
    assert slots.locked() is True
    assert slots.acquire(timeout=0.05) is False
    with pytest.raises(RuntimeError):
        slots.resize(1)
    slots.release()
    assert slots.locked() is False
    slots.release()
    slots.resize(1)
    assert slots.width == 1
    with pytest.raises(ValueError):
        slots.resize(0)
    with pytest.raises(ValueError):
        GateSlots(0)


def test_gate_width_reads_the_environment_and_refuses_zero() -> None:
    assert GATE_WIDTH_ENV == "AA_GATE_WIDTH"
    assert DEFAULT_GATE_WIDTH == 1
    assert gate_width({}) == 1
    assert gate_width({GATE_WIDTH_ENV: "2"}) == 2
    assert gate_width({GATE_WIDTH_ENV: " 3 "}) == 3
    for bad in ("0", "-1", "x", "1.5", ""):
        with pytest.raises(ValueError, match=GATE_WIDTH_ENV):
            gate_width({GATE_WIDTH_ENV: bad})
