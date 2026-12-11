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
allowed.  One case guards the other side: a zero-extending load keeps the exact
taint of its byte.

A fourth shape needs memory rather than taint keys: a lifted sequence that loads
through a pointer it loaded (`ldr x0, [x1]; ldr x2, [x0]`).  The monolithic rule
read the second word at the input x0 or at x1, never where the loaded pointer
points, so those cases run against a `TaintMemory`.  Such a sequence is split
into steps, and the last cases check what the steps hand each other: flags,
the instruction's own address, pointers from the stack or from a constant.
"""
from __future__ import annotations

import pytest

from microtaint.emulator import archregs
from microtaint.instrumentation.ast import EvalContext
from microtaint.simulator import CellSimulator
from microtaint.sleigh.engine import generate_static_rule
from microtaint.taint_memory import TaintMemory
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


Q = P + 0x100        # where the pointer word at P points
R = P + 0x200        # where the first destination points before the sequence runs
S = P + 0x300        # a second pointer, for a three-level chase
MASK = 0x00FF_0000_F000_000F


def _words() -> dict[int, int]:
    """8-byte memory: the pointer word P -> Q, then distinct words from Q and from R."""
    words = {P: Q}
    for k in range(8):
        words[Q + 8 * k] = 0x1111_1111_1111_1111 * (k + 1)
        words[R + 8 * k] = 0x0101_0101_0101_0101 * (k + 1)
    return words


def _run(arch: Architecture, code_hex: str, regs: dict[str, int], words: dict[int, int],
         word_taint: dict[int, int], reg_taint: dict[str, int] | None = None, pc: int | None = None,
         keys: bool = False) -> dict[str, int]:
    """Output taint per register (upper-case name) of `code_hex` on `regs` and 8-byte `words`.

    Memory is a `TaintMemory` read through `mem_reader` or, with `keys`, the
    MEM_<addr>_8 entries of the value and taint dicts.  `pc` is the address of
    the first instruction.
    """
    fmt = _fmt(arch)
    names = {r.name.upper(): r.name for r in fmt}
    rule = generate_static_rule(arch, bytes.fromhex(code_hex), fmt)
    vals = dict.fromkeys(names.values(), 0)
    tnt = dict.fromkeys(names.values(), 0)
    vals.update({names[n]: v for n, v in regs.items()})
    tnt.update({names[n]: t for n, t in (reg_taint or {}).items()})
    if pc is not None:
        vals[names['RIP' if 'RIP' in names else 'PC']] = pc
    mem = None
    if keys:
        vals.update({f'MEM_{hex(a)}_8': v for a, v in words.items()})
        tnt.update({f'MEM_{hex(a)}_8': t for a, t in word_taint.items()})
    else:
        mem = TaintMemory()
        for a, v in words.items():
            mem.write(a, v, 8)
        for a, t in word_taint.items():
            mem.write_mask(a, t, 8)
    ctx = EvalContext(input_taint=tnt, input_values=vals, simulator=CellSimulator(arch),
                      implicit_policy=ImplicitTaintPolicy.IGNORE, shadow_memory=mem,
                      mem_reader=mem.read if mem is not None else None)
    out = rule.evaluate(ctx)
    return {n: int(out.get(name, 0) or 0) for n, name in names.items()}


def _chase_taint(arch: Architecture, code_hex: str, ptr: str, first: str, dest: str,
                 regs: dict[str, int], ptr_word_taint: int, word_taint: dict[int, int]) -> int:
    """Taint of `dest` with `ptr` = P, the word at P = Q, `first` = R and memory tainted as given."""
    taint = {P: ptr_word_taint, **word_taint}
    return _run(arch, code_hex, {ptr: P, first: R, **regs}, _words(), taint)[dest]


# (id, arch, bytes, pointer, first destination, destination, other registers, address read)
CHASES = [
    ('arm64 ldr x0, [x1]; ldr x2, [x0]', Architecture.ARM64, '200040f9020040f9', 'X1', 'X0', 'X2', {}, Q),
    ('arm64 ldr w0, [x1]; ldr x2, [x0, #8]', Architecture.ARM64, '200040b9020440f9', 'X1', 'X0', 'X2', {}, Q + 8),
    ('x86 mov rax, [rbx]; mov rcx, [rax]', Architecture.AMD64, '488b03488b08', 'RBX', 'RAX', 'RCX', {}, Q),
    ('x86 mov rax, [rbx]; mov rcx, [rax + rdx*8]', Architecture.AMD64, '488b03488b0cd0', 'RBX', 'RAX', 'RCX',
     {'RDX': 2}, Q + 16),
    ('rv64 ld a0, 0(a1); ld a2, 0(a0)', Architecture.RISCV64, '03b5050003360500', 'A1', 'A0', 'A2', {}, Q),
    ('rv64 ld a0, 0(a1); ld a2, 24(a0)', Architecture.RISCV64, '03b5050003368501', 'A1', 'A0', 'A2', {}, Q + 24),
    # The pointer passes through an add between the two loads: the add must see
    # the loaded value.
    ('rv64 lw a0, 0(a1); add a0, a0, a3; ld a2, 0(a0)', Architecture.RISCV64, '03a505003305d50003360500', 'A1', 'A0',
     'A2', {'A3': 8}, Q + 8),
    ('arm64 ldrsw x0, [x1]; add x0, x3, x0; ldr x2, [x0]', Architecture.ARM64, '200080b96000008b020040f9', 'X1', 'X0',
     'X2', {'X3': 8}, Q + 8),
]
_CHASE_ARGS = [c[1:7] for c in CHASES]
_CHASE_IDS = [c[0] for c in CHASES]


@pytest.mark.parametrize(('arch', 'code', 'ptr', 'first', 'dest', 'regs', 'addr'),
                         [c[1:] for c in CHASES], ids=_CHASE_IDS)
def test_load_through_loaded_pointer_reads_the_pointed_word(arch: Architecture, code: str, ptr: str, first: str,
                                                            dest: str, regs: dict[str, int], addr: int) -> None:
    """Only the word the loaded pointer points to is tainted; the pointer itself is clean."""
    got = _chase_taint(arch, code, ptr, first, dest, regs, 0, {addr: MASK})
    assert MASK & ~got == 0, (
        f'{dest} misses taint on bits {MASK & ~got:#018x} (got {got:#018x}, need {MASK:#018x})')


@pytest.mark.parametrize(('arch', 'code', 'ptr', 'first', 'dest', 'regs'), _CHASE_ARGS, ids=_CHASE_IDS)
def test_tainted_loaded_pointer_taints_the_whole_load(arch: Architecture, code: str, ptr: str, first: str,
                                                      dest: str, regs: dict[str, int]) -> None:
    """A tainted pointer word means an unknown address: every loaded bit may differ."""
    got = _chase_taint(arch, code, ptr, first, dest, regs, 0x8, {})
    assert got == M64, f'{dest} taint {got:#018x} for a tainted pointer word'


@pytest.mark.parametrize(('arch', 'code', 'ptr', 'first', 'dest', 'regs', 'addr'),
                         [c[1:] for c in CHASES], ids=_CHASE_IDS)
def test_clean_pointer_chase_stays_clean(arch: Architecture, code: str, ptr: str, first: str,
                                         dest: str, regs: dict[str, int], addr: int) -> None:
    """Every word near Q and R is tainted except the one the chase reads."""
    decoys = {a: M64 for k in range(8) for a in (Q + 8 * k, R + 8 * k) if a != addr}
    assert _chase_taint(arch, code, ptr, first, dest, regs, 0, decoys) == 0


A64, X64, RV = Architecture.ARM64, Architecture.AMD64, Architecture.RISCV64

# A chase among other instructions.  The steps run one by one, so each must see
# what the earlier ones left: a flag, the instruction's own address, a pointer
# from a constant or the stack.  (id, arch, bytes, registers, extra words,
# tainted words, tainted registers, address of the first instruction,
# destination, bits that must be tainted)
SHAPES = [
    ('x86 cmp; chase; cmovb takes the tainted source', X64, '4839fe488b03488b08490f42d0',
     {'RSI': 1, 'RDI': 2, 'RBX': P, 'RDX': 0x5555, 'R8': 0x1234}, {}, {}, {'R8': 0xFFFF}, None, 'RDX', 0xFFFF),
    ('x86 add; chase; adc adds the carry', X64, '4801fe488b03488b084d11c8',
     {'RSI': M64, 'RDI': 1, 'RBX': P, 'R8': 0xFE}, {}, {}, {'R9': 1}, None, 'R8', 0x1FF),
    ('x86 chase; mov rdx, [rip + 0x100] at 0x7000', X64, '488b03488b08488b1500010000',
     {'RBX': P}, {0x710D: 0x99AA_BBCC_DDEE_FF00}, {0x710D: MASK}, {}, 0x7000, 'RDX', MASK),
    ('x86 chase; lea rsi, [rip + 0x100]; mov rdx, [rsi] at 0x7000', X64, '488b03488b08488d3500010000488b16',
     {'RBX': P}, {0x710D: 0x99AA_BBCC_DDEE_FF00}, {0x710D: MASK}, {}, 0x7000, 'RDX', MASK),
    ('arm64 chase; ldr x3, literal at 0x7000', A64, '200040f9020040f9c3070058',
     {'X1': P}, {0x7100: 0x99AA_BBCC_DDEE_FF00}, {0x7100: MASK}, {}, 0x7000, 'X3', MASK),
    ('x86 mov rax, [rip + 0xff9]; mov rcx, [rax] at 0x7000', X64, '488b05f90f0000488b08',
     {}, {0x8000: Q}, {Q: MASK}, {}, 0x7000, 'RCX', MASK),
    ('arm64 adrp x0, 0x20000; ldr x0, [x0]; ldr x1, [x0] at 0x7000', A64, 'c00000b0000040f9010040f9',
     {}, {}, {Q: MASK}, {}, 0x7000, 'X1', MASK),
    ('rv64 lui a0, 0x20; ld a0, 0(a0); ld a1, 0(a0)', RV, '370502000335050083350500',
     {}, {}, {Q: MASK}, {}, None, 'A1', MASK),
    # An instruction longer than 8 bytes.
    ('x86 movabs rax, [0x20000]; mov rcx, [rax]', X64, '48a10000020000000000488b08',
     {}, {}, {Q: MASK}, {}, None, 'RCX', MASK),
    ('x86 pop rax; mov rcx, [rax]', X64, '58488b08', {'RSP': P}, {}, {Q: MASK}, {}, None, 'RCX', MASK),
    ('arm64 ldp x0, x1, [x2]; ldr x3, [x1]', A64, '400440a9230040f9', {'X2': P - 8}, {}, {Q: MASK}, {}, None,
     'X3', MASK),
    ('arm64 three loads, each through the last', A64, '200040f9020040f9430040f9',
     {'X1': P}, {Q: S, S: 0x5555}, {S: MASK}, {}, None, 'X3', MASK),
    ('x86 three loads, each through the last', X64, '488b03488b08488b11',
     {'RBX': P}, {Q: S, S: 0x5555}, {S: MASK}, {}, None, 'RDX', MASK),
    ('rv64 three loads, each through the last', RV, '03b505000336050083360600',
     {'A1': P}, {Q: S, S: 0x5555}, {S: MASK}, {}, None, 'A3', MASK),
    # A jump over `mov rdx, rdi`, taken when RSI is 0, keeps RDX: the chain runs
    # every step, so such a sequence stays one circuit.
    ('x86 chase; test rsi, rsi; je over mov rdx, rdi', X64, '488b03488b084885f674034889fa',
     {'RBX': P, 'RSI': 0, 'RDX': 0x77}, {}, {}, {'RDX': MASK}, None, 'RDX', MASK),
]


@pytest.mark.parametrize(('arch', 'code', 'regs', 'words', 'word_taint', 'reg_taint', 'pc', 'dest', 'need'),
                         [c[1:] for c in SHAPES], ids=[c[0] for c in SHAPES])
def test_chase_among_other_instructions(arch: Architecture, code: str, regs: dict[str, int],
                                        words: dict[int, int], word_taint: dict[int, int],
                                        reg_taint: dict[str, int], pc: int | None, dest: str, need: int) -> None:
    got = _run(arch, code, regs, {**_words(), **words}, word_taint, reg_taint, pc)[dest]
    assert need & ~got == 0, (
        f'{dest} misses taint on bits {need & ~got:#018x} (got {got:#018x}, need {need:#018x})')


def test_chase_reads_mem_keys() -> None:
    """Without a memory reader, the words come from the MEM_<addr>_<size> entries."""
    got = _run(A64, '200040f9020040f9', {'X1': P}, _words(), {Q: MASK}, keys=True)['X2']
    assert MASK & ~got == 0, f'X2 taint {got:#018x}'


def test_delay_slot_chase_stays_one_circuit() -> None:
    """MIPS `ld v0, 0(a0); beqz a1, ...; ld v1, 0(v0)`: the branch and its delay slot share one IMARK."""
    arch = Architecture.MIPS64BE
    rule = generate_static_rule(arch, bytes.fromhex('dc82000010a00002dc4300000000000000000000'), _fmt(arch))
    assert not getattr(rule, 'load_words', False)


# Chases with a step the native kernel would get wrong: a float op it refuses,
# a division (zero divisor, x86's 128-bit dividend), a REP loop past its budget,
# an XMM register it reads as 0, SPARC's register-pair load.
_MISRUN = {
    'cvttsd2si': (Architecture.AMD64, 'f2480f2c03488b0cc2'),
    'div': (Architecture.AMD64, '488b0348f7f6488b08'),
    'repne_scasb': (Architecture.AMD64, '488b3bf2ae488b17'),
    'movq_xmm': (Architecture.AMD64, '488b0366480f6ec066480f7ec1488b11'),
    'divuw': (Architecture.RISCV64, '033505003b55b50283350500'),
    'ldd': (Architecture.SPARC32BE, 'd41a0000d8028000'),
}


@pytest.mark.parametrize(('arch', 'code'), list(_MISRUN.values()), ids=list(_MISRUN))
def test_chase_the_kernel_misruns_stays_one_circuit(arch: Architecture, code: str) -> None:
    rule = generate_static_rule(arch, bytes.fromhex(code), _fmt(arch))
    assert not getattr(rule, 'load_words', False)


# The same kind of step last: the chain never runs its last step in the kernel,
# so these still split.  Dividing the chased word by 1 keeps its taint.
# (id, arch, bytes, registers, destination, bits that must be tainted)
_MISRUN_LAST = [
    ('x86 chase; cvttsd2si rcx, [rax]', X64, '488b03f2480f2c08', {'RBX': P}, 'RCX', 0),
    ('x86 chase; movdqu xmm0, [rax]', X64, '488b03f30f6f00', {'RBX': P}, 'RAX', 0),
    ('arm64 chase; ldr q0, [x0]', A64, '200040f90000c03d', {'X1': P}, 'X0', 0),
    ('x86 chase; div rcx', X64, '488b03488b0048f7f1', {'RBX': P, 'RCX': 1}, 'RAX', MASK),
    ('arm64 chase; udiv x3, x2, x4', A64, '200040f9020040f94308c49a', {'X1': P, 'X4': 1}, 'X3', MASK),
    ('rv64 chase; divu a3, a2, a4', RV, '03b5050003360500b356e602', {'A1': P, 'A4': 1}, 'A3', MASK),
]


@pytest.mark.parametrize(('arch', 'code', 'regs', 'dest', 'need'), [c[1:] for c in _MISRUN_LAST],
                         ids=[c[0] for c in _MISRUN_LAST])
def test_chase_the_kernel_misruns_last_still_splits(arch: Architecture, code: str, regs: dict[str, int],
                                                    dest: str, need: int) -> None:
    rule = generate_static_rule(arch, bytes.fromhex(code), _fmt(arch))
    assert getattr(rule, 'load_words', False)
    got = _run(arch, code, regs, _words(), {Q: MASK})[dest]
    assert need & ~got == 0, f'{dest} misses taint on bits {need & ~got:#x} (got {got:#x})'
