"""Loads whose loaded bits do not stay in place must still carry their taint.

The load-like shortcut ORs the taint of the loaded bytes into the target, which
is the whole answer only while loaded bit i stays output bit i.  Three shapes
broke it, each an under-taint:

  * sign extension copies the loaded sign bit into every fill bit (RISC-V `lb`,
    AArch64 `ldrsw`, x86 `movsx r, m`);
  * `rorx r, m, imm8` moves the loaded bits to other positions;
  * a later load read the taint of the first load's word: the second register
    of AArch64 `ldp`, or any load after the first in a lifted sequence, because
    every LOAD pointer was resolved where the first LOAD fires.

Each case fixes the instruction, an untainted pointer and the memory taint, and
asserts that the output taint covers every bit the tainted memory bits reach
(`need & ~got == 0`), the bits being read off the ISA semantics.  Over-taint is
allowed.  The last case guards the other side: a zero-extending load keeps the
exact taint of its byte.
"""
from __future__ import annotations

import pytest

from microtaint.emulator import archregs
from microtaint.instrumentation.ast import EvalContext
from microtaint.simulator import CellSimulator
from microtaint.sleigh.engine import generate_static_rule
from microtaint.types import Architecture, ImplicitTaintPolicy, Register

M64 = (1 << 64) - 1
P = 0x20000          # the pointer: untainted, so no address avalanche hides a miss
RV_ABI = ['ZERO', 'RA', 'SP', 'GP', 'TP', 'T0', 'T1', 'T2', 'S0', 'S1', 'A0', 'A1', 'A2', 'A3', 'A4', 'A5',
          'A6', 'A7', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10', 'S11', 'T3', 'T4', 'T5', 'T6']


def _fmt(arch: Architecture) -> list[Register]:
    if arch == Architecture.RISCV64:
        return [Register(n, 64) for n in RV_ABI] + [Register('PC', 64)]
    return archregs.state_format(arch)


def _taint(arch: Architecture, code_hex: str, ptr: str, dest: str,
           mem_taint: dict[tuple[int, int], int]) -> int:
    """Taint of `dest` with `ptr` = P and memory word (address, size) tainted as given."""
    fmt = _fmt(arch)
    names = {r.name.upper(): r.name for r in fmt}
    rule = generate_static_rule(arch, bytes.fromhex(code_hex), fmt)
    vals = dict.fromkeys(names.values(), 0)
    tnt = dict.fromkeys(names.values(), 0)
    vals[names[ptr]] = P
    for (addr, size), t in mem_taint.items():
        vals[f'MEM_{hex(addr)}_{size}'] = 0
        tnt[f'MEM_{hex(addr)}_{size}'] = t
    ctx = EvalContext(input_taint=tnt, input_values=vals, simulator=CellSimulator(arch),
                      implicit_policy=ImplicitTaintPolicy.IGNORE)
    return int(rule.evaluate(ctx).get(names[dest], 0) or 0)


def _ror64(x: int, n: int) -> int:
    return ((x >> n) | (x << (64 - n))) & M64


# (id, arch, bytes, pointer register, destination, memory taint, bits that must be tainted)
CASES = [
    ('rv64 lb a0, 0(a1)', Architecture.RISCV64, '03850500', 'A1', 'A0',
     {(P, 1): 0x80}, M64 & ~0x7F),
    ('arm64 ldrsw x0, [x1]', Architecture.ARM64, '200080b9', 'X1', 'X0',
     {(P, 4): 0x8000_0000}, M64 & ~0x7FFF_FFFF),
    ('x86 movsx rax, byte ptr [rbx]', Architecture.AMD64, '480fbe03', 'RBX', 'RAX',
     {(P, 1): 0x80}, M64 & ~0x7F),
    ('x86 rorx rax, qword ptr [rbx], 8', Architecture.AMD64, 'c4e3fbf00308', 'RBX', 'RAX',
     {(P, 8): 0xFF}, _ror64(0xFF, 8)),
    ('arm64 ldp x0, x1, [x2]', Architecture.ARM64, '400440a9', 'X2', 'X1',
     {(P, 8): 0, (P + 8, 8): 0xFF}, 0xFF),
    ('arm64 ldp x29, x30, [sp], #16', Architecture.ARM64, 'fd7bc1a8', 'SP', 'X30',
     {(P, 8): 0, (P + 8, 8): 0xFF}, 0xFF),
    ('arm64 ldr x0, [x1]; ldr x2, [x1, #8]', Architecture.ARM64, '200040f9220440f9', 'X1', 'X2',
     {(P, 8): 0, (P + 8, 8): 0xFF}, 0xFF),
]


@pytest.mark.parametrize(('arch', 'code', 'ptr', 'dest', 'mem', 'need'),
                         [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_loaded_taint_reaches_every_dependent_bit(arch: Architecture, code: str, ptr: str, dest: str,
                                                  mem: dict[tuple[int, int], int], need: int) -> None:
    got = _taint(arch, code, ptr, dest, mem)
    assert need & ~got == 0, (
        f'{dest} misses taint on bits {need & ~got:#018x} (got {got:#018x}, need {need:#018x})')


def test_zero_extended_load_keeps_exact_taint() -> None:
    """`lbu a0, 0(a1)`: bits 8-63 are zero whatever memory holds."""
    assert _taint(Architecture.RISCV64, '03c50500', 'A1', 'A0', {(P, 1): 0xFF}) == 0xFF
