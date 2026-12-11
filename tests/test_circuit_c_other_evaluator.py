"""A circuit the C kernel compiled must run under any simulator.

generate_static_rule shares one circuit per instruction, and the compiled
circuit keeps the cell handles of the simulator that compiled it.  A simulator
with another evaluator (None under Unicorn, or the Cython kernel) then got the
fast cell path, which took that object for the C evaluator: the process
crashed or wrote past the object.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import pytest

from microtaint.instrumentation.ast import EvalContext, LogicCircuit
from microtaint.simulator import CellSimulator
from microtaint.sleigh.engine import generate_static_rule
from microtaint.types import Architecture, ImplicitTaintPolicy, Register

if TYPE_CHECKING:
    from microtaint.instrumentation.ast import CellLike
    from microtaint.instrumentation.cell import PCodeCellEvaluator
    from microtaint.instrumentation.cell_c.cell_c import PCodeCellEvaluatorC

RV = Architecture.RISCV64
ADD = bytes.fromhex('b3027300')  # add t0, t1, t2
STATE = [Register(name=n, bits=64) for n in ('T0', 'T1', 'T2', 'PC')]
VALUES = {'T1': 0x12345678ABCDEF01, 'T2': 0x10}
TAINT = {'T1': 0xFFFF0000FFFF0000}


class _Recorder:
    """Another simulator's evaluator: counts the cells it is asked for, then runs the C kernel."""

    def __init__(self, inner: PCodeCellEvaluator | PCodeCellEvaluatorC) -> None:
        self.inner = inner
        self.calls = 0

    def evaluate_concrete(self, cell: CellLike, flat_inputs: dict[str, int]) -> int:
        self.calls += 1
        return self.inner.evaluate_concrete(cell, flat_inputs)


def _evaluate(circuit: LogicCircuit, sim: CellSimulator) -> dict[str, int]:
    ctx = EvalContext(input_values=VALUES, input_taint=TAINT, simulator=sim,
                      implicit_policy=ImplicitTaintPolicy.KEEP)
    return circuit.evaluate(ctx)


@pytest.fixture
def add_circuit() -> Iterator[LogicCircuit]:
    circuit = generate_static_rule(RV, ADD, STATE)
    circuit._compiled = None  # the next evaluate compiles it
    yield circuit
    circuit._compiled = None


def test_unicorn_runs_a_circuit_the_c_kernel_compiled(add_circuit: LogicCircuit) -> None:
    unicorn = CellSimulator(RV, use_unicorn=True)
    expected = _evaluate(add_circuit, unicorn)
    add_circuit._compiled = None
    _evaluate(add_circuit, CellSimulator(RV, use_unicorn=False))
    assert _evaluate(add_circuit, unicorn) == expected


def test_another_evaluator_gets_the_cells(add_circuit: LogicCircuit) -> None:
    expected = _evaluate(add_circuit, CellSimulator(RV, use_unicorn=False))
    other = CellSimulator(RV, use_unicorn=False)
    assert other._pcode is not None
    recorder = _Recorder(other._pcode)
    other._pcode = recorder  # type: ignore[assignment]
    assert _evaluate(add_circuit, other) == expected
    assert recorder.calls > 0
