# cython: language_level=3
# cython: profile=False
# cython: boundscheck=False
# cython: wraparound=False
# cython: nonecheck=False
# cython: infer_types=True
# cython: cdivision=True
"""
microtaint.instrumentation.cell  (Cython)
==========================================
Native P-code differential evaluator — fast Cython port of cell.py.

Performance architecture
------------------------
The bottleneck in a pure Python pcode evaluator is Python attribute access
inside the hot loop: `vn.space.name`, `vn.offset`, `vn.size` and
`op.opcode.name` are all Python attr lookups, costing ~50 ns each.
For a typical instruction with 12 pcode ops and 3 varnodes per op, that is
~1800 ns of pure attribute-access overhead before any arithmetic is done.

This file eliminates that overhead with a **pre-decode** step:
  _predecode_ops(arch, bytestring) → list[tuple]
  Each tuple is (oid, out_space, out_off, out_sz, inputs)
  where inputs = ((space0, off0, sz0), (space1, off1, sz1), …)
  All fields are C ints pre-extracted from the pypcode objects.
  This list is cached with the same LRU as the translation itself.

The inner loop in execute_decoded() unpacks plain Python tuples into typed
Cython `cdef int` locals — zero attribute access, zero Python object creation
for the common arithmetic operations.

Frame storage uses Python dicts (identical to cell.py) so the AH/BH
sub-register fallback is preserved exactly.
"""

from libc.stdint cimport uint64_t, int64_t, uint8_t

import functools
import logging

from microtaint.sleigh.lifter import get_context
from microtaint.types import Architecture

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sentinel
# ---------------------------------------------------------------------------

class PCodeFallbackNeeded(Exception):
    """Raised when the native evaluator encounters an unsupported opcode."""


# ---------------------------------------------------------------------------
# Space ID constants  (avoids 'register'/'unique'/'const' string comparison)
# ---------------------------------------------------------------------------

cdef int SP_CONST    = 0
cdef int SP_REGISTER = 1
cdef int SP_UNIQUE   = 2
cdef int SP_RAM      = 3
cdef int SP_OTHER    = -1

cdef int NO_OUT_SPACE = -2   # sentinel for "no output varnode"

_SPACE_IDS = {
    'const':    SP_CONST,
    'register': SP_REGISTER,
    'unique':   SP_UNIQUE,
    'ram':      SP_RAM,
}


# ---------------------------------------------------------------------------
# Mask helpers (pure C, no GIL)
# ---------------------------------------------------------------------------

cdef uint64_t _MASK_TABLE[9]
_MASK_TABLE[0] = 0
_MASK_TABLE[1] = 0xFF
_MASK_TABLE[2] = 0xFFFF
_MASK_TABLE[3] = 0xFFFFFF
_MASK_TABLE[4] = 0xFFFFFFFF
_MASK_TABLE[5] = 0xFFFFFFFFFF
_MASK_TABLE[6] = 0xFFFFFFFFFFFF
_MASK_TABLE[7] = 0xFFFFFFFFFFFFFF
_MASK_TABLE[8] = 0xFFFFFFFFFFFFFFFF

cdef uint64_t _SEXT_TABLE[9]
_SEXT_TABLE[0] = 0xFFFFFFFFFFFFFFFF
_SEXT_TABLE[1] = 0xFFFFFFFFFFFFFF00
_SEXT_TABLE[2] = 0xFFFFFFFFFFFF0000
_SEXT_TABLE[3] = 0xFFFFFFFFFF000000
_SEXT_TABLE[4] = 0xFFFFFFFF00000000
_SEXT_TABLE[5] = 0xFFFFFF0000000000
_SEXT_TABLE[6] = 0xFFFF000000000000
_SEXT_TABLE[7] = 0xFF00000000000000
_SEXT_TABLE[8] = 0x0000000000000000


cdef inline uint64_t _mask64(uint64_t val, int sz) noexcept nogil:
    if sz <= 0 or sz > 8:
        return val
    return val & _MASK_TABLE[sz]


cdef inline int64_t _signed64(uint64_t val, int sz) noexcept nogil:
    cdef uint64_t msb
    val = _mask64(val, sz)
    msb = <uint64_t>1 << (sz * 8 - 1)
    if val & msb:
        return <int64_t>(val | _SEXT_TABLE[sz])
    return <int64_t>val


# ---------------------------------------------------------------------------
# Opcode integer IDs
# ---------------------------------------------------------------------------

cdef enum _OpcodeID:
    OP_UNKNOWN = 0
    OP_COPY
    OP_LOAD
    OP_STORE
    OP_MULTIEQUAL
    OP_INDIRECT
    OP_INT_ADD
    OP_INT_SUB
    OP_INT_MULT
    OP_INT_DIV
    OP_INT_SDIV
    OP_INT_REM
    OP_INT_SREM
    OP_INT_2COMP
    OP_INT_NEGATE
    OP_INT_AND
    OP_INT_OR
    OP_INT_XOR
    OP_INT_LEFT
    OP_INT_RIGHT
    OP_INT_SRIGHT
    OP_INT_EQUAL
    OP_INT_NOTEQUAL
    OP_INT_LESS
    OP_INT_LESSEQUAL
    OP_INT_SLESS
    OP_INT_SLESSEQUAL
    OP_INT_CARRY
    OP_INT_SCARRY
    OP_INT_SBORROW
    OP_INT_ZEXT
    OP_INT_SEXT
    OP_INT_TRUNC
    OP_CAST
    OP_POPCOUNT
    OP_LZCOUNT
    OP_PIECE
    OP_SUBPIECE
    OP_PTRADD
    OP_PTRSUB
    OP_BOOL_AND
    OP_BOOL_OR
    OP_BOOL_XOR
    OP_BOOL_NEGATE
    OP_BRANCH
    OP_CBRANCH
    OP_BRANCHIND
    OP_CALL
    OP_CALLIND
    OP_CALLOTHER
    OP_RETURN
    OP_IMARK
    OP_UNIMPLEMENTED
    OP_SEGMENT
    OP_CPOOLREF
    OP_NEW
    OP_INSERT
    OP_EXTRACT
    OP_FLOAT_ANY
    OP_TRUNC_FLOAT


_OPCODE_ID = {
    'COPY': OP_COPY, 'LOAD': OP_LOAD, 'STORE': OP_STORE,
    'MULTIEQUAL': OP_MULTIEQUAL, 'INDIRECT': OP_INDIRECT,
    'INT_ADD': OP_INT_ADD, 'INT_SUB': OP_INT_SUB, 'INT_MULT': OP_INT_MULT,
    'INT_DIV': OP_INT_DIV, 'INT_SDIV': OP_INT_SDIV,
    'INT_REM': OP_INT_REM, 'INT_SREM': OP_INT_SREM,
    'INT_2COMP': OP_INT_2COMP, 'INT_NEGATE': OP_INT_NEGATE,
    'INT_AND': OP_INT_AND, 'INT_OR': OP_INT_OR, 'INT_XOR': OP_INT_XOR,
    'INT_LEFT': OP_INT_LEFT, 'INT_RIGHT': OP_INT_RIGHT, 'INT_SRIGHT': OP_INT_SRIGHT,
    'INT_EQUAL': OP_INT_EQUAL, 'INT_NOTEQUAL': OP_INT_NOTEQUAL,
    'INT_LESS': OP_INT_LESS, 'INT_LESSEQUAL': OP_INT_LESSEQUAL,
    'INT_SLESS': OP_INT_SLESS, 'INT_SLESSEQUAL': OP_INT_SLESSEQUAL,
    'INT_CARRY': OP_INT_CARRY, 'INT_SCARRY': OP_INT_SCARRY, 'INT_SBORROW': OP_INT_SBORROW,
    'INT_ZEXT': OP_INT_ZEXT, 'INT_SEXT': OP_INT_SEXT, 'INT_TRUNC': OP_INT_TRUNC,
    'CAST': OP_CAST, 'POPCOUNT': OP_POPCOUNT, 'LZCOUNT': OP_LZCOUNT,
    'PIECE': OP_PIECE, 'SUBPIECE': OP_SUBPIECE,
    'PTRADD': OP_PTRADD, 'PTRSUB': OP_PTRSUB,
    'BOOL_AND': OP_BOOL_AND, 'BOOL_OR': OP_BOOL_OR,
    'BOOL_XOR': OP_BOOL_XOR, 'BOOL_NEGATE': OP_BOOL_NEGATE,
    'BRANCH': OP_BRANCH, 'CBRANCH': OP_CBRANCH, 'BRANCHIND': OP_BRANCHIND,
    'CALL': OP_CALL, 'CALLIND': OP_CALLIND, 'CALLOTHER': OP_CALLOTHER, 'RETURN': OP_RETURN,
    'IMARK': OP_IMARK, 'UNIMPLEMENTED': OP_UNIMPLEMENTED,
    'SEGMENT': OP_SEGMENT, 'CPOOLREF': OP_CPOOLREF, 'NEW': OP_NEW,
    'INSERT': OP_INSERT, 'EXTRACT': OP_EXTRACT,
    'TRUNC': OP_TRUNC_FLOAT, 'CEIL': OP_TRUNC_FLOAT,
    'FLOOR': OP_TRUNC_FLOAT, 'ROUND': OP_TRUNC_FLOAT,
}


cdef inline int _opcode_id(object name) noexcept:
    cdef object r = _OPCODE_ID.get(name)
    if r is None:
        if (<str>name).startswith('FLOAT_'):
            return OP_FLOAT_ANY
        return OP_UNKNOWN
    return <int>r


# ---------------------------------------------------------------------------
# Pre-decode: convert PcodeOp list to plain int tuples (cached)
#
# Each decoded op is a Python tuple:
#   (oid, out_space, out_off, out_sz, has_callother_output,
#    n_inputs, i0_sp, i0_off, i0_sz, i1_sp, i1_off, i1_sz,
#                                    i2_sp, i2_off, i2_sz)
# Fixed-width 15-int tuple so Cython can unpack with typed locals.
# i2_* is (0,0,0) when n_inputs < 3.
# has_callother_output is 1 when oid==OP_CALLOTHER and output is not None.
# ---------------------------------------------------------------------------

cdef int _sp_id(object vn):
    cdef object s = _SPACE_IDS.get(vn.space.name)
    return <int>s if s is not None else SP_OTHER



# Covers all normal x86-64 Sleigh register offsets (0 … 1103).
# Exotic registers (segment descriptors, BND, …) fall back to the dict.
DEF REGS_ARR_SIZE = 1104
# Pre-allocated frames for per-evaluate frame-sharing (frame-recycle). One instruction
# needs <=8 distinct frames; chains a few more. 32 covers all bank instructions;
# on exhaustion the shared path executes uncached (still correct).
DEF _FRAME_POOL_SIZE = 32

# Max pcode ops per instruction (empirically: BT ~44, SHR ~38, typical ~16).
DEF MAX_PCODE_OPS = 96

# The offsets are uint64_t, not `unsigned long`: a varnode offset in RAM space
# is a guest ADDRESS, and `unsigned long` is 32 bits on Windows (LLP64) where
# it is 64 on Linux and macOS (LP64).  Declared as `unsigned long` this raised
# "Python int too large to convert to C unsigned long" on Windows for any
# address above 4 GiB, which failed the decode rather than truncating it.
# Must stay in step with PCOp in cell_c/pcode_defs.h.
ctypedef struct PCodeOp:
    int      oid
    int      o_sp
    uint64_t o_off
    int      o_sz
    int      callother_out
    int      n_ins
    int      i0_sp
    uint64_t i0_off
    int      i0_sz
    int      i1_sp
    uint64_t i1_off
    int      i1_sz
    int      i2_sp
    uint64_t i2_off
    int      i2_sz


cdef class DecodedOps:
    """Cached pre-decoded pcode ops in a C struct array — no Python tuple overhead."""
    cdef PCodeOp buf[MAX_PCODE_OPS]
    cdef public int       n_ops
    cdef public bint      has_fallback
    # True when the instruction contains an opaque data op (CALLOTHER with
    # output, or FLOAT): its taint is AVALANCHED (any tainted input taints the
    # whole output) at the differential level instead of executing it concretely
    # via Unicorn.  Matches the static rule-gen AVALANCHE categorisation and
    # keeps the cell self-contained (no Unicorn dependency for shuffles etc).
    cdef public bint      avalanche_ok
    cdef public uint64_t  next_instr_addr  # 0x1000 + len(bytestring); used by CBRANCH to detect CMOVxx skip pattern
    cdef public uint64_t  imark_addr       # 0x1000 — base address used by IMARK; loop-back BRANCH targets this
    cdef public bint      has_loop         # True iff a backward BRANCH to imark_addr is present (rep stosb / movsb pattern)
    # Map from in-sequence x86 instruction address (= IMARK ram address) to
    # the pcode-op index where that IMARK lives.  Populated during predecode.
    # Used by BRANCH / CBRANCH evaluation to translate a ram-space target
    # back to a pcode pc.  Also includes ``next_instr_addr`` -> n_ops as a
    # synthetic "after the last op" entry so forward-skip-to-end works.
    cdef public dict      imark_to_pc
    cdef public object    input_reg_offsets  # set of SP_REGISTER input offsets
    cdef public object    _uc_arrays         # cached (ids_arr,vals_arr,ptrs_arr,names,needs_eflags)

    def get_buf_bytes(self):
        """Return the raw PCodeOp struct array as a bytes object.
        Used by cell_c.c to copy the pre-decoded ops into its own DecodedBundle."""
        return bytes((<unsigned char*>self.buf)[:sizeof(PCodeOp) * MAX_PCODE_OPS])


# Ops the execution block handles on >8-byte (128-bit) varnodes.  Anything not
# here that touches a wide varnode must fall back rather than truncate -- see the
# safety net in _predecode_ops.  INT_EQUAL/INT_NOTEQUAL/INT_LESS/INT_SLESS and the
# ...EQUAL variants are handled by the wide-comparison block.
cdef frozenset _WIDE_HANDLED_OPS = frozenset({
    OP_INT_SEXT, OP_INT_ZEXT, OP_SUBPIECE, OP_INT_LEFT, OP_INT_OR, OP_INT_AND,
    OP_INT_XOR, OP_INT_MULT, OP_COPY, OP_INT_DIV, OP_INT_REM, OP_INT_SDIV,
    OP_INT_SREM,
    OP_INT_EQUAL, OP_INT_NOTEQUAL, OP_INT_LESS, OP_INT_SLESS,
    OP_INT_LESSEQUAL, OP_INT_SLESSEQUAL,
})


def _predecode_ops(arch, bytestring, base=0x1000):
    """
    Translate bytestring into a DecodedOps C-struct buffer (cached by _get_decoded).
    Returns a DecodedOps instance with has_fallback, n_ops, and the struct array filled.
    All fields are C-typed — no Python tuples in the execution hot loop.

    `base` is the address the bytes sit at.  It matters only to an instruction
    that reads its own address (x86 RIP-relative operands, AArch64 adr/adrp and
    literal loads, RISC-V auipc).
    """
    sctx         = get_context(arch)
    translation = sctx.translate(bytestring, base)
    ops         = translation.ops
    cdef DecodedOps result = DecodedOps()
    result.n_ops = 0
    result.has_fallback = False
    # The next x86 instruction is right after the bytes.
    # CMOVxx CBRANCH targets exactly this address; a JL/JE targets a different address.
    result.next_instr_addr = <uint64_t>(base + len(bytestring))
    result.imark_addr = <uint64_t>base
    result.has_loop = False
    result.imark_to_pc = {}
    result.input_reg_offsets = set()
    has_fallback = False
    cdef bint _avalanche = False   # opaque data op (CALLOTHER-out / FLOAT) -> avalanche taint
    # Compact unique-space mapping: raw offset → sequential index 0,1,2,...
    cdef dict uniq_map = {}
    cdef int  uniq_next = 0
    cdef PCodeOp* op_ptr
    cdef int _ii, _oid, _cb_total
    cdef bint _ok
    cdef uint64_t _cb_dest

    for op in ops:
        oid    = _opcode_id(op.opcode.name)
        out    = op.output
        ins    = op.inputs

        # Check for fallback conditions
        if oid == OP_BRANCH:
            has_fallback = True  # may be cleared after full decode
        elif oid == OP_CBRANCH:
            has_fallback = True  # may be cleared after full decode
        elif oid == OP_CALLOTHER and out is not None:
            has_fallback = True
            _avalanche = True   # opaque data op (pshufb/aesenc/...) -> avalanche
        elif oid == OP_FLOAT_ANY or oid == OP_TRUNC_FLOAT:
            has_fallback = True
            _avalanche = True   # opaque float op -> avalanche (integer cell can't model it)
        elif oid == OP_UNKNOWN:
            has_fallback = True

        # WIDE-VARNODE SAFETY NET.  The execution block handles a specific set of
        # ops on >8-byte (128-bit) varnodes; any OTHER op touching a wide varnode
        # would fall through to the 64-bit dispatch and SILENTLY TRUNCATE.  That is
        # exactly how `imul rax,rbx,imm` under-tainted: its CF is
        # `sext(RAX) != full_128bit_product`, and INT_NOTEQUAL on 16-byte inputs
        # compared only the low halves -- which are always equal -- so CF read 0 in
        # both replicas and the differential was vacuous.  Route anything wide that
        # we do not explicitly handle to Unicorn instead of truncating it.
        if oid not in _WIDE_HANDLED_OPS:
            if (out is not None and out.size > 8) or any(iv.size > 8 for iv in ins):
                has_fallback = True

        # Encode output
        if out is None:
            o_sp, o_off, o_sz = NO_OUT_SPACE, 0, 0
        else:
            o_sp, o_off, o_sz = _sp_id(out), out.offset, out.size
            if o_sp == SP_UNIQUE:
                if o_off not in uniq_map:
                    uniq_map[o_off] = uniq_next; uniq_next += 1
                o_off = uniq_map[o_off]

        # Encode inputs (up to 3)
        n = len(ins)
        if n >= 1:
            i0_sp, i0_off, i0_sz = _sp_id(ins[0]), ins[0].offset, ins[0].size
            if i0_sp == SP_UNIQUE:
                if i0_off not in uniq_map:
                    uniq_map[i0_off] = uniq_next; uniq_next += 1
                i0_off = uniq_map[i0_off]
        else:
            i0_sp, i0_off, i0_sz = 0, 0, 0
        if n >= 2:
            i1_sp, i1_off, i1_sz = _sp_id(ins[1]), ins[1].offset, ins[1].size
            if i1_sp == SP_UNIQUE:
                if i1_off not in uniq_map:
                    uniq_map[i1_off] = uniq_next; uniq_next += 1
                i1_off = uniq_map[i1_off]
        else:
            i1_sp, i1_off, i1_sz = 0, 0, 0
        if n >= 3:
            i2_sp, i2_off, i2_sz = _sp_id(ins[2]), ins[2].offset, ins[2].size
            if i2_sp == SP_UNIQUE:
                if i2_off not in uniq_map:
                    uniq_map[i2_off] = uniq_next; uniq_next += 1
                i2_off = uniq_map[i2_off]
        else:
            i2_sp, i2_off, i2_sz = 0, 0, 0

        # has_callother_output flag (needed to raise the right fallback)
        callother_out = 1 if (oid == OP_CALLOTHER and out is not None) else 0

        if result.n_ops < MAX_PCODE_OPS:
            op_ptr = &result.buf[result.n_ops]
            op_ptr.oid = oid
            op_ptr.o_sp = o_sp; op_ptr.o_off = o_off; op_ptr.o_sz = o_sz
            op_ptr.callother_out = callother_out; op_ptr.n_ins = n
            op_ptr.i0_sp = i0_sp; op_ptr.i0_off = i0_off; op_ptr.i0_sz = i0_sz
            op_ptr.i1_sp = i1_sp; op_ptr.i1_off = i1_off; op_ptr.i1_sz = i1_sz
            op_ptr.i2_sp = i2_sp; op_ptr.i2_off = i2_off; op_ptr.i2_sz = i2_sz
            # Track IMARK ram-address → pc index so BRANCH/CBRANCH can map a
            # ram destination back to a pcode op.  IMARK input is the x86
            # instruction's start address in ram space.
            if oid == OP_IMARK and i0_sp == SP_RAM:
                result.imark_to_pc[<uint64_t>i0_off] = result.n_ops
            result.n_ops += 1

    # ── Decide whether this instruction can run in the pcode evaluator ──
    # without falling back to Unicorn.  The supported control-flow patterns:
    #
    #   (a) JL / JE / JNE etc.  — exactly one CBRANCH, the last op,
    #                             dest in ram space, dest != next_instr_addr.
    #                             The evaluator writes RIP = dest or dest+1 so
    #                             the differential XOR detects tainted control
    #                             flow as RIP taint.
    #   (b) CMOVZ / CMOVNZ etc. — CBRANCH (anywhere) with dest == next_instr_addr.
    #                             ``skip_remaining`` is set when the condition
    #                             is true; subsequent ops become no-ops.
    #   (c) BSF / BSR / RCL etc. — internal pcode-relative loops.  BRANCH and
    #                             CBRANCH with dest in const space — interpreter
    #                             follows them as signed relative jumps (capped
    #                             to a small iteration budget for safety).
    #   (d) REP STOSB / MOVSB    — a CBRANCH to next_instr_addr (loop exit) plus
    #                             a backward BRANCH to imark_addr (loop top).
    #                             Iteration count is bounded by the per-cell
    #                             iteration budget.
    #
    # Anything else stays has_fallback=True:
    #   - CALLOTHER with output, FLOAT, UNKNOWN (already flagged earlier)
    #   - BRANCH to ram[X] where X is neither imark_addr nor next_instr_addr.
    #
    # Note: BRANCHIND and CALLIND are NOT in this list.  They have no output
    # varnode and are treated as no-ops in execute_decoded (same as RETURN):
    # all register writes produced by the instruction appear in pcode ops that
    # precede the terminal CALLIND/BRANCHIND, and T_PC is handled by the
    # engine's map_outputs_to_targets → AVALANCHE floor path.  Routing to
    # Unicorn for these ops is never necessary and always slower (SimH with
    # extreme polarity inputs causes an immediate FETCH_UNMAPPED fault anyway).
    if has_fallback:
        _ok = 1
        _cb_total = 0
        for _ii in range(result.n_ops):
            _oid = result.buf[_ii].oid
            if _oid == OP_BRANCH:
                # const-space target: pcode-relative signed offset.  Always
                # supported — interpreter follows it as a relative jump.
                if result.buf[_ii].i0_sp == SP_CONST:
                    continue
                # ram-space target: valid iff it lands on an IMARK address
                # already in this sequence (loop-back or in-sequence jump),
                # or equals next_instr_addr (forward skip to the end).
                # Anything else is a real x86 jump out of the cell, which we
                # don't model — fall back.
                if result.buf[_ii].i0_sp == SP_RAM:
                    _cb_dest = <uint64_t>result.buf[_ii].i0_off
                    if _cb_dest == result.next_instr_addr:
                        continue
                    if _cb_dest in result.imark_to_pc:
                        # Backward jump => loop; flag for the iteration cap.
                        if (<int>result.imark_to_pc[_cb_dest]) <= _ii:
                            result.has_loop = True
                        continue
                _ok = 0; break
            if _oid == OP_CBRANCH:
                _cb_total += 1
                if result.buf[_ii].i0_sp == SP_CONST:
                    # const-space pcode-relative CBRANCH (BSF/BSR pattern) —
                    # interpreter follows it as a signed relative jump.
                    continue
                if result.buf[_ii].i0_sp != SP_RAM:
                    _ok = 0; break
                _cb_dest = <uint64_t>result.buf[_ii].i0_off
                # Forward skip to end of sequence (CMOVxx, rep-loop exit).
                if _cb_dest == result.next_instr_addr:
                    continue
                # Any in-sequence IMARK address — a forward or backward
                # conditional jump within this cell is fine.
                if _cb_dest in result.imark_to_pc:
                    if (<int>result.imark_to_pc[_cb_dest]) <= _ii:
                        result.has_loop = True
                    continue
                # Pattern (a): real x86 conditional branch out of cell —
                # only valid if this is the last op (exit pattern).
                if _ii != result.n_ops - 1:
                    _ok = 0; break
        if _ok:
            has_fallback = False

    for _ii in range(result.n_ops):
        if result.buf[_ii].n_ins >= 1 and result.buf[_ii].i0_sp == SP_REGISTER:
            result.input_reg_offsets.add(result.buf[_ii].i0_off)
        if result.buf[_ii].n_ins >= 2 and result.buf[_ii].i1_sp == SP_REGISTER:
            result.input_reg_offsets.add(result.buf[_ii].i1_off)
        if result.buf[_ii].n_ins >= 3 and result.buf[_ii].i2_sp == SP_REGISTER:
            result.input_reg_offsets.add(result.buf[_ii].i2_off)

    result.has_fallback = has_fallback
    result.avalanche_ok = _avalanche
    return result


@functools.lru_cache(maxsize=16384)
def _get_decoded(arch, bytestring, base=0x1000):
    # Returns a DecodedOps object (C struct array, has_fallback, input_reg_offsets)
    return _predecode_ops(arch, bytestring, base)


# ---------------------------------------------------------------------------
# Frame  — Python-dict storage (identical semantics to cell.py)
# ---------------------------------------------------------------------------

cdef class _PCodeFrame:
    # Hot-path registers: C arrays, no boxing
    cdef uint64_t regs_arr[REGS_ARR_SIZE]
    cdef uint8_t  regs_sz [REGS_ARR_SIZE]
    cdef uint8_t  regs_set[REGS_ARR_SIZE]
    # Dirty-slot tracker: only zero written slots in clear() instead of scanning all 1104
    cdef int dirty[48]   # offsets of written regs_arr slots (48 > max flags+regs written)
    cdef int dirty_count
    # Compact unique-space array: indices 0..31 for ≤8-byte unique varnodes.
    cdef uint64_t uniq_arr[32]
    cdef uint8_t  uniq_set[32]  # which slots are written
    # High-half companion for 16-byte (128-bit) unique varnodes.
    # uniq_arr[slot] holds the low 64 bits; uniq_hi[slot] holds bits 64..127.
    # Only populated for instructions with 16-byte pcode intermediates
    # (CQO/INT_SEXT, MUL/IMUL widening, DIV/IDIV 128-bit dividend).
    cdef uint64_t uniq_hi[32]
    cdef uint8_t  uniq_hi_set[32]
    # Overflow store for unique temps WIDER than 128 bits (AVX YMM/ZMM, RISC-V V:
    # a 32/64-byte INT_XOR/COPY/LOAD lands in a unique varnode).  slot -> Python
    # int of the full value.  uniq_arr/uniq_hi still mirror the low 128 bits so
    # the fast <=8B / 128-bit unique reads never consult this dict; only >16-byte
    # reads do.  Touched only by wide ops, so the LE fast path is unaffected.
    cdef public dict uniq_wide
    # Cold byte-addressable store for offsets >= REGS_ARR_SIZE (vector registers
    # x86 XMM/YMM/ZMM, ARM q/z, PPC vs + rare cold regs).  Endianness-neutral:
    # vecb[sleigh_offset] = one byte (0-255).  Scalar (<=8B) and wide (>8B)
    # accesses share it, so a scalar movq and a wide pxor to the same vector
    # register stay consistent; the target-endian integer is assembled and
    # decomposed only at the read/write boundary, exactly like self.mem.
    cdef public dict vecb
    # Fallback uniq dict (unused after compact-array migration, kept for safety)
    cdef public dict mem
    cdef public object _arch  # set by _load for CBRANCH PC lookup
    # Big-endian target: invert the sub-register byte->bit mapping and memory byte
    # order (SLEIGH emits BE-correct varnode offsets; only the register-file/memory
    # byte packing is LE-biased).  Set by PCodeCellEvaluator.__init__ from the arch;
    # False leaves every byte-math path byte-identical to the little-endian original.
    cdef bint _is_big_endian
    # None, or `(addr, size) -> word` that a memory read calls for bytes the frame
    # does not hold (see _fill_mem).  Set only around one execution.
    cdef public object mem_fill

    def __init__(self):
        cdef int i
        for i in range(REGS_ARR_SIZE):
            self.regs_set[i] = 0
        for i in range(32):
            self.uniq_set[i] = 0
            self.uniq_hi_set[i] = 0
        self.dirty_count = 0
        self.vecb      = {}
        self.uniq_wide = {}
        self.mem       = {}
        self._arch     = None
        self._is_big_endian = 0
        self.mem_fill  = None

    cdef inline void _write_reg(self, long off, int sz, uint64_t val) noexcept:
        cdef uint64_t masked = _mask64(val, sz)
        cdef uint64_t lo_mask
        cdef long invalidate_end, k
        cdef int be_wshift
        if off >= 0 and off < REGS_ARR_SIZE:
            if not self.regs_set[off]:   # only record first write to each slot
                if self.dirty_count < 48:
                    self.dirty[self.dirty_count] = <int>off
                    self.dirty_count += 1
                self.regs_set[off] = 1
                self.regs_arr[off] = masked
                self.regs_sz [off] = <uint8_t>sz
                # New write — also invalidate sub-writes within range.
                invalidate_end = off + sz
                if invalidate_end > off + 8:
                    invalidate_end = off + 8
                k = off + 1
                while k < invalidate_end and k < REGS_ARR_SIZE:
                    if self.regs_set[k] and <int>self.regs_sz[k] < sz:
                        self.regs_set[k] = 0
                    k += 1
                return
            # Same-offset narrower write (e.g. mov al, bl into a slot that
            # currently holds full RAX): overlay onto the existing wider value
            # rather than clobbering it.  See cell_c.c::frame_write_reg for the
            # full rationale.  A narrower write sharing the base offset targets the
            # LOW bytes under LE but the HIGH bytes under BE (the base offset is the
            # most-significant byte).
            if <int>self.regs_sz[off] > sz:
                if sz >= 8:
                    lo_mask = 0xFFFFFFFFFFFFFFFFULL
                else:
                    lo_mask = ((<uint64_t>1) << (sz * 8)) - 1
                if self._is_big_endian:
                    be_wshift = (<int>self.regs_sz[off] - sz) * 8
                    if 0 <= be_wshift < 64:
                        self.regs_arr[off] = (
                            (self.regs_arr[off] & ~(lo_mask << be_wshift))
                            | ((masked & lo_mask) << be_wshift)
                        )
                else:
                    self.regs_arr[off] = (self.regs_arr[off] & ~lo_mask) | (masked & lo_mask)
                # regs_sz stays at the wider size.
            else:
                self.regs_arr[off] = masked
                self.regs_sz [off] = <uint8_t>sz
                # Wider/equal write — invalidate sub-writes within range.
                # See cell_c.c::frame_write_reg for the full rationale: a
                # wider write logically subsumes any per-byte overlays
                # within its range, so we drop them here to prevent a
                # later read from re-merging the stale sub-byte values.
                invalidate_end = off + sz
                if invalidate_end > off + 8:
                    invalidate_end = off + 8
                k = off + 1
                while k < invalidate_end and k < REGS_ARR_SIZE:
                    if self.regs_set[k] and <int>self.regs_sz[k] < sz:
                        self.regs_set[k] = 0
                    k += 1
        else:
            # Cold vector region: decompose into the endianness-neutral byte
            # store so wide (>8B) reads of the same bytes stay consistent.
            k = 0
            while k < sz:
                be_wshift = (sz - 1 - <int>k) * 8 if self._is_big_endian else <int>k * 8
                self.vecb[off + k] = <int>((masked >> be_wshift) & 0xFF)
                k += 1

    cdef inline uint64_t _read_reg(self, long off, int sz) noexcept:
        cdef long     k, byte_off, end_off, be_shift
        cdef int      k_sz
        cdef uint64_t base, sub_val, sub_mask, lane_mask
        cdef object   kv, v
        cdef uint64_t uv

        if off >= 0 and off < REGS_ARR_SIZE:
            # Step 1 — establish the base value of this register slot.
            # If this exact slot was written, that's the base.  Otherwise look
            # backwards for a parent register that contains this offset (e.g.
            # reading AH after writing only RAX).  Otherwise base is zero.
            base = 0
            if self.regs_set[off]:
                base = self.regs_arr[off]
            else:
                k = off - 1
                while k >= 0 and off - k <= 8:
                    if self.regs_set[k] and k + <long>self.regs_sz[k] > off:
                        byte_off = off - k
                        if self._is_big_endian:
                            # BE: byte `byte_off` from the MSB of a `parent_sz`-byte
                            # register; the sub-value's low bit sits at
                            # (parent_sz - byte_off - sz)*8.
                            be_shift = (<long>self.regs_sz[k] - byte_off - sz) * 8
                            base = self.regs_arr[k] >> be_shift if 0 <= be_shift < 64 else 0
                        else:
                            base = self.regs_arr[k] >> (byte_off * 8)
                        break
                    k -= 1

            # Step 2 — merge in any sub-register writes whose range falls
            # inside our read range.  Critical for x86 partial-register
            # writes like `mov ah, bh`: after the COPY writes byte 1
            # (AH) we read RAX (offset 0, size 8) and must overlay the
            # written AH byte onto the original RAX value.  Without this
            # merge, the read returns the pre-write parent value alone
            # and the partial write is silently lost.
            #
            # We only overlay sub-writes whose start offset is within 8
            # bytes of `off` — beyond that, the overlay would shift past
            # the 64-bit width of `base` (uint64_t) and the SHL by ≥64
            # is undefined / masked-mod-64 on x86-64, which yields the
            # wrong lane_mask and zeroes the low bits.  This guard limits
            # overlay to the representable low-8-byte window, which is
            # all the GP partial-write fix needs.  XMM/YMM-wide reads are
            # handled in separate slots (XMM<n>_LO / XMM<n>_HI) by the
            # engine.
            end_off = off + sz
            k = off + 1
            while k < end_off and k < REGS_ARR_SIZE and (k - off) < 8:
                if self.regs_set[k]:
                    k_sz = <int>self.regs_sz[k]
                    if k_sz <= 0:
                        k += 1
                        continue
                    byte_off = k - off
                    if k_sz >= 8:
                        sub_mask = 0xFFFFFFFFFFFFFFFFULL
                    else:
                        sub_mask = ((<uint64_t>1) << (k_sz * 8)) - 1
                    sub_val = self.regs_arr[k] & sub_mask
                    if self._is_big_endian:
                        # BE: the sub-slot at `byte_off` from the MSB of this
                        # `sz`-byte read occupies bits (sz - byte_off - k_sz)*8..
                        be_shift = (<long>sz - byte_off - k_sz) * 8
                    else:
                        be_shift = byte_off * 8
                    if 0 <= be_shift < 64:
                        lane_mask = sub_mask << be_shift
                        base = (base & ~lane_mask) | (sub_val << be_shift)
                    k += k_sz
                else:
                    k += 1

            return _mask64(base, sz)

        # Cold path: endianness-neutral byte store (vector registers + rare cold
        # regs, offset >= REGS_ARR_SIZE).  Assemble ``sz`` bytes into the
        # target-endian integer -- byte off+i is the LSB under LE, the MSB under
        # BE -- exactly like _read_mem.  A missing byte is 0 (uninitialised).
        base = 0
        k = 0
        while k < sz:
            v = self.vecb.get(off + k)
            if v is not None:
                be_shift = (sz - 1 - k) * 8 if self._is_big_endian else k * 8
                if be_shift < 64:   # this uint64 read only holds the low 8 bytes;
                    base |= (<uint64_t><int>v) << be_shift  # a >8B varnode is read via _read_reg_wide
            k += 1
        return _mask64(base, sz)

    # ------------------------------------------------------------------
    # Arbitrary-width (>8-byte) register access for the cold vector region.
    # SIMD registers (x86 XMM/YMM/ZMM, ARM q/z, PPC vs) all live in the cold
    # byte store self.vecb (offset >= REGS_ARR_SIZE); the hot regs_arr fast path
    # (offset < REGS_ARR_SIZE, GP + flags) is never touched by these.  The store
    # is endianness-neutral (one byte per sleigh offset); the target-endian
    # integer value is assembled/decomposed only here, so scalar (<=8B) and wide
    # (>8B) accesses to the same register bytes stay consistent under LE and BE.
    # ------------------------------------------------------------------

    cdef object _read_reg_wide(self, long off, int sz):
        """Read ``sz`` bytes from the cold byte store as one target-endian Python
        int (byte off+i = LSB under LE, MSB under BE), no 64-bit truncation."""
        cdef object result = 0
        cdef object b
        cdef int i, shift
        for i in range(sz):
            b = self.vecb.get(off + i)
            if b is not None:
                shift = (sz - 1 - i) * 8 if self._is_big_endian else i * 8
                result = result | ((<object><int>b) << shift)
        return result

    cdef void _write_reg_wide(self, long off, int sz, object val):
        """Decompose a target-endian Python int into ``sz`` bytes in the cold
        store (byte off+i = LSB under LE, MSB under BE)."""
        cdef int i, shift
        cdef object full = ((<object>1) << (sz * 8)) - 1
        val = val & full
        for i in range(sz):
            shift = (sz - 1 - i) * 8 if self._is_big_endian else i * 8
            self.vecb[off + i] = <int>((val >> shift) & 0xFF)

    cdef object _read_wide(self, int sp, uint64_t off, int sz):
        """Arbitrary-width read of any operand space, as a Python int (no 64-bit
        cap).  Used by the wide (>8-byte) op handlers."""
        cdef object lo, hi, w
        if sp == SP_REGISTER:
            if sz <= 8:
                # <=8B register (incl. hot GP regs on regs_arr) -> the fast read.
                return <object>self.read_d(SP_REGISTER, off, sz)
            return self._read_reg_wide(<long>off, sz)
        if sp == SP_UNIQUE:
            if sz > 16:
                w = self.uniq_wide.get(off)
                if w is not None:
                    return w
            if off < 32:
                lo = (<object>self.uniq_arr[off]) if self.uniq_set[off] else <object>0
                hi = (<object>self.uniq_hi[off]) if self.uniq_hi_set[off] else <object>0
                return lo | (hi << 64)
            return <object>0
        if sp == SP_CONST:
            return (<object>off) & (((<object>1) << (sz * 8)) - 1)
        if sp == SP_RAM:
            return self._read_mem_wide(<uint64_t>off, sz)
        return <object>0

    cdef void _write_wide(self, int sp, uint64_t off, int sz, object val):
        """Arbitrary-width write of a Python int to a register or unique varnode
        (the wide COPY/LOAD/bitwise destinations).  Register uses the byte store;
        unique keeps the fast 128-bit low/high split and, for >128 bits, an
        overflow entry in uniq_wide."""
        if sp == SP_REGISTER:
            self._write_reg_wide(<long>off, sz, val)
        elif sp == SP_UNIQUE and off < 32:
            self.uniq_arr[off]    = <uint64_t>(val & 0xFFFFFFFFFFFFFFFF)
            self.uniq_set[off]    = 1
            self.uniq_hi[off]     = <uint64_t>((val >> 64) & 0xFFFFFFFFFFFFFFFF)
            self.uniq_hi_set[off] = 1
            if sz > 16:
                self.uniq_wide[off] = val & (((<object>1) << (sz * 8)) - 1)
            elif self.uniq_wide:
                self.uniq_wide.pop(off, None)   # a narrower write invalidates the stale wide value

    cdef inline void _write_mem(self, uint64_t addr, uint64_t val, int size) noexcept:
        cdef int i, shift
        val = _mask64(val, size)
        for i in range(size):
            # BE stores the most-significant byte at the lowest address.
            shift = (size - 1 - i) * 8 if self._is_big_endian else i * 8
            self.mem[addr + i] = (val >> shift) & 0xFF

    cdef void _fill_mem(self, uint64_t addr, int size) noexcept:
        """Fetch from `mem_fill` the bytes of [addr, addr + size) the frame lacks.

        `mem_fill(addr, size)` returns the word there in target byte order, the
        way a MEM_<addr>_<size> input holds it, or None for 0.  The bytes are
        stored, so a second read of them does not call it again.
        """
        cdef int i, shift
        cdef object word
        for i in range(size):
            if (addr + i) not in self.mem:
                break
        else:
            return
        try:
            word = self.mem_fill(addr, size)
            word = 0 if word is None else int(word)
        except Exception:
            word = 0
        for i in range(size):
            if (addr + i) not in self.mem:
                shift = (size - 1 - i) * 8 if self._is_big_endian else i * 8
                self.mem[addr + i] = (word >> shift) & 0xFF

    cdef inline uint64_t _read_mem(self, uint64_t addr, int size) noexcept:
        cdef uint64_t result = 0
        cdef int i, shift
        cdef object b
        if self.mem_fill is not None:
            self._fill_mem(addr, size)
        for i in range(size):
            b = self.mem.get(addr + i)
            if b is not None:
                shift = (size - 1 - i) * 8 if self._is_big_endian else i * 8
                result |= (<uint64_t><int>b) << shift
        return _mask64(result, size)

    cdef object _read_mem_wide(self, uint64_t addr, int size):
        """Arbitrary-width memory read as a target-endian Python int (wide vector
        LOAD).  Mirrors _read_mem but is not capped at 64 bits."""
        cdef object result = 0
        cdef object b
        cdef int i, shift
        if self.mem_fill is not None:
            self._fill_mem(addr, size)
        for i in range(size):
            b = self.mem.get(addr + i)
            if b is not None:
                shift = (size - 1 - i) * 8 if self._is_big_endian else i * 8
                result = result | ((<object><int>b) << shift)
        return result

    cdef void _write_mem_wide(self, uint64_t addr, object val, int size):
        """Arbitrary-width memory write from a target-endian Python int (wide
        vector STORE).  Mirrors _write_mem but is not capped at 64 bits."""
        cdef int i, shift
        cdef object full = ((<object>1) << (size * 8)) - 1
        val = val & full
        for i in range(size):
            shift = (size - 1 - i) * 8 if self._is_big_endian else i * 8
            self.mem[addr + i] = <int>((val >> shift) & 0xFF)

    cdef inline void clear(self) noexcept:
        cdef int i
        # Only zero the slots that were actually written (dirty list vs scanning all 1104)
        for i in range(self.dirty_count):
            self.regs_set[self.dirty[i]] = 0
        self.dirty_count = 0
        # Clear compact unique array (both low and high halves)
        for i in range(32):
            if self.uniq_set[i]:
                self.uniq_set[i] = 0
            if self.uniq_hi_set[i]:
                self.uniq_hi_set[i] = 0
        if self.vecb:
            self.vecb.clear()
        if self.uniq_wide:
            self.uniq_wide.clear()
        self.mem.clear()

    # ------------------------------------------------------------------
    # Fast read/write using pre-decoded space IDs (no string comparison)
    # ------------------------------------------------------------------

    cdef inline uint64_t read_d(self, int sp, uint64_t off, int sz) noexcept:
        """Read a varnode given pre-decoded (space_id, offset, size)."""
        if sp == SP_CONST:
            return _mask64(<uint64_t>off, sz)
        if sp == SP_REGISTER:
            return self._read_reg(off, sz)
        if sp == SP_UNIQUE:
            # off is now a compact index (0..31) — direct C array lookup, no dict
            if off < 32 and self.uniq_set[off]:
                return _mask64(self.uniq_arr[off], sz)
            return 0
        if sp == SP_RAM:
            return self._read_mem(off, sz)
        return 0

    cdef inline void write_d(self, int sp, uint64_t off, int sz, uint64_t val) noexcept:
        """Write a varnode given pre-decoded (space_id, offset, size)."""
        val = _mask64(val, sz)
        if sp == SP_REGISTER:
            self._write_reg(off, sz, val)
        elif sp == SP_UNIQUE:
            # off is a compact index (0..31) — direct C array write, no dict
            if off < 32:
                self.uniq_arr[off] = val
                self.uniq_set[off] = 1
        elif sp == SP_RAM:
            self._write_mem(off, val, sz)


# ---------------------------------------------------------------------------
# Core: execute a pre-decoded op list on a frame
# ---------------------------------------------------------------------------

cdef void _execute_decoded(
    _PCodeFrame frame,
    DecodedOps decoded,
) except *:
    """
    Execute all pre-decoded ops on frame using the C struct buffer.
    No Python tuple unpacking — all field access is direct C struct reads.
    Raises PCodeFallbackNeeded if any op requires Unicorn.
    """
    cdef int          oid, o_sp, o_sz, callother_out, n_ins
    cdef uint64_t     o_off
    cdef int          i0_sp, i0_sz
    cdef uint64_t     i0_off
    cdef int          i1_sp, i1_sz
    cdef uint64_t     i1_off
    cdef int          i2_sp, i2_sz
    cdef uint64_t     i2_off
    cdef uint64_t  a, b, c, result, u_result, dest, cond
    cdef int64_t   sa, sb, sresult, rel
    cdef int       sz, bits, i, pc, new_pc
    cdef PCodeOp*  op
    cdef PCodeOp*  ops_base
    cdef int       n_ops
    cdef bint      skip_remaining = 0   # set by an internal CBRANCH (CMOVxx skip)
    cdef uint64_t  next_instr_addr = decoded.next_instr_addr
    cdef uint64_t  imark_addr      = decoded.imark_addr
    cdef dict      imark_to_pc     = decoded.imark_to_pc
    cdef object    _pc_obj
    cdef object    _wide_val   # Python int (arbitrary precision) for 128-bit intermediates
    cdef object    _lo0, _hi0, _lo1, _hi1, _w0, _w1, _s0, _s1, _sbit, _cmp_res
    # Bound back-edges to keep wild differential-evaluator inputs (eg ECX
    # under V|T polarity could be huge) from running forever.  256 covers
    # every realistic ``rep stosb`` / ``rep movsb`` case in the benchmark
    # suite (bytes copied is bounded by stack scratch size, ≤ 64 in
    # practice).  Exceeding the budget triggers a Unicorn fallback —
    # which is also bounded by Unicorn's guest-fuel mechanism.
    cdef int       loop_iters       = 0
    cdef int       MAX_LOOP_ITERS   = 256

    # Hoist out of loop: one Python object access total, then pure C
    ops_base = decoded.buf
    n_ops    = decoded.n_ops
    pc = 0

    while pc < n_ops:
        op = ops_base + pc                    # pure C pointer arithmetic
        oid            = op.oid
        # CMOVxx skip: an internal CBRANCH (dest == next x86 instruction)
        # branched over the remaining ops in this cell.  Treat them as no-ops.
        # IMARK is allowed through (it has no semantic effect, and pcode never
        # contains another IMARK after the first).
        if skip_remaining and oid != OP_IMARK:
            pc += 1
            continue
        o_sp           = op.o_sp
        o_off          = op.o_off
        o_sz           = op.o_sz
        callother_out  = op.callother_out
        n_ins          = op.n_ins
        i0_sp          = op.i0_sp;  i0_off = op.i0_off;  i0_sz = op.i0_sz
        i1_sp          = op.i1_sp;  i1_off = op.i1_off;  i1_sz = op.i1_sz
        i2_sp          = op.i2_sp;  i2_off = op.i2_off;  i2_sz = op.i2_sz

        # ── Wide-op path: 16-byte (128-bit) unique intermediates ────────
        # Pcode lifts CQO, widening MUL/IMUL, DIV/IDIV with 16-byte unique
        # varnodes to represent 128-bit values.  The C-typed hot path below
        # only manipulates uint64_t, so we intercept these ops here.
        #
        # _wide_val is a cdef object (arbitrary-precision Python int) that
        # carries the full 128 bits without truncation.  Storage uses the
        # existing uniq_arr[slot] for the low 64 bits and the new
        # uniq_hi[slot] for the high 64 bits.
        #
        # fast-path guard: enter the wide block whenever ANY varnode exceeds 8
        # bytes.  Previously this only checked the OUTPUT (o_sz) plus wide-source
        # SUBPIECE, so a comparison of 128-bit operands -- 1-byte output, wide
        # inputs -- slipped straight to the 64-bit dispatch and truncated.  i2_sz
        # covers a wide STORE value (STORE has no output, and its value is input
        # 2).  Still False for >99.9% of ops, so no measurable hot-path cost.
        if o_sz > 8 or i0_sz > 8 or i1_sz > 8 or i2_sz > 8:

            # Wide vector LOAD: reg/unique = LOAD(space_const, addr).  Read o_sz
            # bytes from memory (target-endian) and store the full width, so a
            # 16/32/64-byte movdqu / ldr q / lvx keeps every byte's taint instead
            # of truncating to the low 8.
            if oid == OP_LOAD and o_sz > 8:
                frame._write_wide(o_sp, o_off, o_sz, frame._read_mem_wide(
                    frame.read_d(i1_sp, i1_off, i1_sz), o_sz))
                pc += 1
                continue

            # Wide vector STORE: STORE(space_const, addr, value) with a >8-byte
            # value (input 2).  Write the full width to memory (target-endian).
            if oid == OP_STORE and i2_sz > 8:
                frame._write_mem_wide(
                    frame.read_d(i1_sp, i1_off, i1_sz),
                    frame._read_wide(i2_sp, i2_off, i2_sz), i2_sz)
                pc += 1
                continue

            # Wide COPY across any space pair (reg<->reg, reg->unique for a store,
            # unique->reg for a load).  Reads/writes the full width, so the source
            # varnode's high lanes are never dropped.
            if oid == OP_COPY and o_sz > 8:
                frame._write_wide(o_sp, o_off, o_sz,
                    frame._read_wide(i0_sp, i0_off, i0_sz))
                pc += 1
                continue

            # Wide bitwise ops on ANY space pair (register vector file OR a wide
            # unique temp -- AVX/AVX-512 route vpxor/vpand through a 16/32/64-byte
            # unique).  Byte-parallel propagation at arbitrary width via Python-int
            # values, so the high lanes are exact instead of being truncated /
            # mirrored by the 64-bit cold path.  The value read (V) and the
            # differential's forced V|T / V&~T inputs each run through here, so the
            # taint (their XOR) is exact for free.
            if o_sz > 8:
                if oid == OP_INT_XOR:
                    frame._write_wide(o_sp, o_off, o_sz,
                        frame._read_wide(i0_sp, i0_off, i0_sz)
                        ^ frame._read_wide(i1_sp, i1_off, i1_sz))
                    pc += 1
                    continue
                if oid == OP_INT_AND:
                    frame._write_wide(o_sp, o_off, o_sz,
                        frame._read_wide(i0_sp, i0_off, i0_sz)
                        & frame._read_wide(i1_sp, i1_off, i1_sz))
                    pc += 1
                    continue
                if oid == OP_INT_OR:
                    frame._write_wide(o_sp, o_off, o_sz,
                        frame._read_wide(i0_sp, i0_off, i0_sz)
                        | frame._read_wide(i1_sp, i1_off, i1_sz))
                    pc += 1
                    continue

            # Wide register-output ops: byte store destinations only.
            if o_sp == SP_REGISTER and o_sz > 8:
                # INT_ZEXT / INT_SEXT into a wide register: the VEX upper-clear
                # (writing xmm/ymm zeroes the rest of the 512-bit ZMM).  ZEXT
                # zero-fills; SEXT sign-fills from bit i0_sz*8-1.
                if oid == OP_INT_ZEXT:
                    frame._write_reg_wide(o_off, o_sz,
                        frame._read_wide(i0_sp, i0_off, i0_sz)
                        & (((<object>1) << (i0_sz * 8)) - 1))
                    pc += 1
                    continue
                if oid == OP_INT_SEXT:
                    _wide_val = (frame._read_wide(i0_sp, i0_off, i0_sz)
                                 & (((<object>1) << (i0_sz * 8)) - 1))
                    if _wide_val >> (i0_sz * 8 - 1):
                        _wide_val = _wide_val | (
                            (((<object>1) << (o_sz * 8 - i0_sz * 8)) - 1) << (i0_sz * 8))
                    frame._write_reg_wide(o_off, o_sz, _wide_val)
                    pc += 1
                    continue
                if oid == OP_INT_NEGATE:
                    frame._write_reg_wide(o_off, o_sz,
                        (~frame._read_wide(i0_sp, i0_off, i0_sz))
                        & (((<object>1) << (o_sz * 8)) - 1))
                    pc += 1
                    continue
                # Whole-register byte shifts (x86 psrldq/pslldq lift to a single
                # >8-byte INT_RIGHT/INT_LEFT).  Position-sensitive, so they run on
                # the target-endian integer value (assembled by _read_wide); the
                # differential still yields exact per-byte taint.
                if oid == OP_INT_RIGHT:
                    frame._write_reg_wide(o_off, o_sz,
                        frame._read_wide(i0_sp, i0_off, i0_sz)
                        >> frame.read_d(i1_sp, i1_off, i1_sz))
                    pc += 1
                    continue
                if oid == OP_INT_LEFT:
                    frame._write_reg_wide(o_off, o_sz,
                        (frame._read_wide(i0_sp, i0_off, i0_sz)
                         << frame.read_d(i1_sp, i1_off, i1_sz))
                        & (((<object>1) << (o_sz * 8)) - 1))
                    pc += 1
                    continue
                if oid == OP_INT_SRIGHT:
                    _wide_val = frame._read_wide(i0_sp, i0_off, i0_sz)
                    if _wide_val >> (o_sz * 8 - 1):   # sign bit set
                        _wide_val = _wide_val - ((<object>1) << (o_sz * 8))
                    frame._write_reg_wide(o_off, o_sz,
                        (_wide_val >> frame.read_d(i1_sp, i1_off, i1_sz))
                        & (((<object>1) << (o_sz * 8)) - 1))
                    pc += 1
                    continue

            if oid == OP_INT_SEXT and o_sp == SP_UNIQUE and o_sz > 8:
                # Sign-extend source (≤8 bytes) to 16 bytes.
                a = frame.read_d(i0_sp, i0_off, i0_sz)
                if (a >> (i0_sz * 8 - 1)) & 1:
                    # Sign bit set: fill upper bits with 1s
                    _wide_val = a | ((((<object>1) << (o_sz * 8 - i0_sz * 8)) - 1) << (i0_sz * 8))
                else:
                    _wide_val = <object>a
                if o_off < 32:
                    frame.uniq_arr[o_off]    = _wide_val & 0xFFFFFFFFFFFFFFFF
                    frame.uniq_set[o_off]    = 1
                    frame.uniq_hi[o_off]     = (_wide_val >> 64) & 0xFFFFFFFFFFFFFFFF
                    frame.uniq_hi_set[o_off] = 1
                pc += 1
                continue

            if oid == OP_INT_ZEXT and o_sp == SP_UNIQUE and o_sz > 8:
                # Zero-extend: high half is always 0.
                a = frame.read_d(i0_sp, i0_off, i0_sz)
                if o_off < 32:
                    frame.uniq_arr[o_off]    = a
                    frame.uniq_set[o_off]    = 1
                    frame.uniq_hi[o_off]     = 0
                    frame.uniq_hi_set[o_off] = 1
                pc += 1
                continue

            if oid == OP_SUBPIECE and i0_sz > 8:
                # Extract o_sz bytes from a 128-bit unique source.
                b = frame.read_d(i1_sp, i1_off, i1_sz)  # byte offset (0 or 8)
                if b >= 8:
                    # Want high half: read uniq_hi[slot]
                    a = frame.uniq_hi[i0_off] if (i0_off < 32 and frame.uniq_hi_set[i0_off]) else 0
                    a = a >> ((b - 8) * 8)
                else:
                    # Want low half (or straddle): low half is uniq_arr[slot]
                    a = frame.uniq_arr[i0_off] if (i0_off < 32 and frame.uniq_set[i0_off]) else 0
                    a = a >> (b * 8)
                if o_sp != NO_OUT_SPACE:
                    frame.write_d(o_sp, o_off, o_sz, _mask64(a, o_sz))
                pc += 1
                continue

            if oid == OP_INT_LEFT and o_sp == SP_UNIQUE and o_sz > 8:
                # 128-bit left shift.  Build Python int from both halves.
                _wide_val = (<object>(frame.uniq_arr[i0_off] if (i0_off < 32 and frame.uniq_set[i0_off]) else 0))
                _wide_val = _wide_val | ((<object>(frame.uniq_hi[i0_off] if (i0_off < 32 and frame.uniq_hi_set[i0_off]) else 0)) << 64)
                b = frame.read_d(i1_sp, i1_off, i1_sz)
                _wide_val = (_wide_val << b) & (((<object>1) << (o_sz * 8)) - 1)
                if o_off < 32:
                    frame.uniq_arr[o_off]    = _wide_val & 0xFFFFFFFFFFFFFFFF
                    frame.uniq_set[o_off]    = 1
                    frame.uniq_hi[o_off]     = (_wide_val >> 64) & 0xFFFFFFFFFFFFFFFF
                    frame.uniq_hi_set[o_off] = 1
                pc += 1
                continue

            if oid == OP_INT_OR and o_sp == SP_UNIQUE and o_sz > 8:
                # 128-bit OR.
                if o_off < 32:
                    frame.uniq_arr[o_off] = (frame.uniq_arr[i0_off] if (i0_off < 32 and frame.uniq_set[i0_off]) else 0) | \
                                            (frame.uniq_arr[i1_off] if (i1_off < 32 and frame.uniq_set[i1_off]) else 0)
                    frame.uniq_set[o_off] = 1
                    frame.uniq_hi[o_off]  = (frame.uniq_hi[i0_off] if (i0_off < 32 and frame.uniq_hi_set[i0_off]) else 0) | \
                                            (frame.uniq_hi[i1_off] if (i1_off < 32 and frame.uniq_hi_set[i1_off]) else 0)
                    frame.uniq_hi_set[o_off] = 1
                pc += 1
                continue

            if oid == OP_INT_AND and o_sp == SP_UNIQUE and o_sz > 8:
                if o_off < 32:
                    frame.uniq_arr[o_off] = (frame.uniq_arr[i0_off] if (i0_off < 32 and frame.uniq_set[i0_off]) else 0) & \
                                            (frame.uniq_arr[i1_off] if (i1_off < 32 and frame.uniq_set[i1_off]) else 0)
                    frame.uniq_set[o_off] = 1
                    frame.uniq_hi[o_off]  = (frame.uniq_hi[i0_off] if (i0_off < 32 and frame.uniq_hi_set[i0_off]) else 0) & \
                                            (frame.uniq_hi[i1_off] if (i1_off < 32 and frame.uniq_hi_set[i1_off]) else 0)
                    frame.uniq_hi_set[o_off] = 1
                pc += 1
                continue

            if oid == OP_INT_XOR and o_sp == SP_UNIQUE and o_sz > 8:
                if o_off < 32:
                    frame.uniq_arr[o_off] = (frame.uniq_arr[i0_off] if (i0_off < 32 and frame.uniq_set[i0_off]) else 0) ^ \
                                            (frame.uniq_arr[i1_off] if (i1_off < 32 and frame.uniq_set[i1_off]) else 0)
                    frame.uniq_set[o_off] = 1
                    frame.uniq_hi[o_off]  = (frame.uniq_hi[i0_off] if (i0_off < 32 and frame.uniq_hi_set[i0_off]) else 0) ^ \
                                            (frame.uniq_hi[i1_off] if (i1_off < 32 and frame.uniq_hi_set[i1_off]) else 0)
                    frame.uniq_hi_set[o_off] = 1
                pc += 1
                continue

            if oid == OP_COPY and o_sp == SP_UNIQUE and o_sz > 8:
                if o_off < 32:
                    frame.uniq_arr[o_off]    = frame.uniq_arr[i0_off] if (i0_off < 32 and frame.uniq_set[i0_off]) else 0
                    frame.uniq_set[o_off]    = 1
                    frame.uniq_hi[o_off]     = frame.uniq_hi[i0_off] if (i0_off < 32 and frame.uniq_hi_set[i0_off]) else 0
                    frame.uniq_hi_set[o_off] = 1
                pc += 1
                continue

            if oid == OP_INT_MULT and o_sp == SP_UNIQUE and o_sz > 8:
                # 128-bit multiply (widening MUL/IMUL).
                _wide_val = (<object>(frame.uniq_arr[i0_off] if (i0_off < 32 and frame.uniq_set[i0_off]) else 0))
                _wide_val = _wide_val | ((<object>(frame.uniq_hi[i0_off] if (i0_off < 32 and frame.uniq_hi_set[i0_off]) else 0)) << 64)
                _wide_val = _wide_val * (<object>(frame.uniq_arr[i1_off] if (i1_off < 32 and frame.uniq_set[i1_off]) else 0) | \
                                        ((<object>(frame.uniq_hi[i1_off] if (i1_off < 32 and frame.uniq_hi_set[i1_off]) else 0)) << 64))
                _wide_val = _wide_val & (((<object>1) << (o_sz * 8)) - 1)
                if o_off < 32:
                    frame.uniq_arr[o_off]    = _wide_val & 0xFFFFFFFFFFFFFFFF
                    frame.uniq_set[o_off]    = 1
                    frame.uniq_hi[o_off]     = (_wide_val >> 64) & 0xFFFFFFFFFFFFFFFF
                    frame.uniq_hi_set[o_off] = 1
                pc += 1
                continue

            if (oid == OP_INT_EQUAL or oid == OP_INT_NOTEQUAL or oid == OP_INT_LESS
                    or oid == OP_INT_SLESS or oid == OP_INT_LESSEQUAL
                    or oid == OP_INT_SLESSEQUAL) and (i0_sz > 8 or i1_sz > 8):
                # Comparison of 128-bit operands.  The operands live in unique slots
                # as (low, high) halves; reading only the low half (the 64-bit
                # dispatch below) compares the wrong thing and, for the imul CF
                # idiom where the low halves are always equal, silently yields 0.
                _lo0 = <object>(frame.uniq_arr[i0_off] if (i0_off < 32 and frame.uniq_set[i0_off]) else 0)
                _hi0 = <object>(frame.uniq_hi[i0_off] if (i0_off < 32 and frame.uniq_hi_set[i0_off]) else 0)
                _lo1 = <object>(frame.uniq_arr[i1_off] if (i1_off < 32 and frame.uniq_set[i1_off]) else 0)
                _hi1 = <object>(frame.uniq_hi[i1_off] if (i1_off < 32 and frame.uniq_hi_set[i1_off]) else 0)
                _w0 = _lo0 | (_hi0 << 64)
                _w1 = _lo1 | (_hi1 << 64)
                _sbit = (<object>1) << (i0_sz * 8 - 1)
                if oid == OP_INT_EQUAL:
                    _cmp_res = 1 if _w0 == _w1 else 0
                elif oid == OP_INT_NOTEQUAL:
                    _cmp_res = 1 if _w0 != _w1 else 0
                elif oid == OP_INT_LESS:
                    _cmp_res = 1 if _w0 < _w1 else 0
                elif oid == OP_INT_LESSEQUAL:
                    _cmp_res = 1 if _w0 <= _w1 else 0
                else:
                    # signed: reinterpret both as two's complement of i0_sz*8 bits
                    _s0 = (_w0 - ((<object>1) << (i0_sz * 8))) if (_w0 & _sbit) else _w0
                    _s1 = (_w1 - ((<object>1) << (i0_sz * 8))) if (_w1 & _sbit) else _w1
                    if oid == OP_INT_SLESS:
                        _cmp_res = 1 if _s0 < _s1 else 0
                    else:
                        _cmp_res = 1 if _s0 <= _s1 else 0
                if o_sp != NO_OUT_SPACE:
                    frame.write_d(o_sp, o_off, o_sz, <uint64_t><object>_cmp_res)
                pc += 1
                continue

            if oid == OP_INT_DIV and o_sz <= 8:
                # 128-bit / 64-bit unsigned divide (DIV quotient).
                _wide_val = (<object>(frame.uniq_arr[i0_off] if (i0_off < 32 and frame.uniq_set[i0_off]) else 0))
                _wide_val = _wide_val | ((<object>(frame.uniq_hi[i0_off] if (i0_off < 32 and frame.uniq_hi_set[i0_off]) else 0)) << 64)
                b = frame.read_d(i1_sp, i1_off, i1_sz)
                if b == 0:
                    frame.write_d(o_sp, o_off, o_sz, 0)
                else:
                    frame.write_d(o_sp, o_off, o_sz, <uint64_t>(_wide_val // <object>b))
                pc += 1
                continue

            if oid == OP_INT_REM and o_sz <= 8:
                # 128-bit % 64-bit unsigned remainder (DIV remainder).
                _wide_val = (<object>(frame.uniq_arr[i0_off] if (i0_off < 32 and frame.uniq_set[i0_off]) else 0))
                _wide_val = _wide_val | ((<object>(frame.uniq_hi[i0_off] if (i0_off < 32 and frame.uniq_hi_set[i0_off]) else 0)) << 64)
                b = frame.read_d(i1_sp, i1_off, i1_sz)
                if b == 0:
                    frame.write_d(o_sp, o_off, o_sz, 0)
                else:
                    frame.write_d(o_sp, o_off, o_sz, <uint64_t>(_wide_val % <object>b))
                pc += 1
                continue

            if oid == OP_INT_SDIV and o_sz <= 8:
                # 128-bit signed / 64-bit signed divide (IDIV quotient).
                _wide_val = (<object>(frame.uniq_arr[i0_off] if (i0_off < 32 and frame.uniq_set[i0_off]) else 0))
                _wide_val = _wide_val | ((<object>(frame.uniq_hi[i0_off] if (i0_off < 32 and frame.uniq_hi_set[i0_off]) else 0)) << 64)
                if _wide_val >> (i0_sz * 8 - 1):  # sign bit set
                    _wide_val = _wide_val - ((<object>1) << (i0_sz * 8))
                _wide_val = _wide_val // <object><int64_t>_signed64(frame.read_d(i1_sp, i1_off, i1_sz), i1_sz)
                frame.write_d(o_sp, o_off, o_sz, <uint64_t>(_wide_val & 0xFFFFFFFFFFFFFFFF))
                pc += 1
                continue

            if oid == OP_INT_SREM and o_sz <= 8:
                # 128-bit signed % 64-bit signed remainder (IDIV remainder).
                _wide_val = (<object>(frame.uniq_arr[i0_off] if (i0_off < 32 and frame.uniq_set[i0_off]) else 0))
                _wide_val = _wide_val | ((<object>(frame.uniq_hi[i0_off] if (i0_off < 32 and frame.uniq_hi_set[i0_off]) else 0)) << 64)
                if _wide_val >> (i0_sz * 8 - 1):
                    _wide_val = _wide_val - ((<object>1) << (i0_sz * 8))
                _wide_val = _wide_val % <object><int64_t>_signed64(frame.read_d(i1_sp, i1_off, i1_sz), i1_sz)
                frame.write_d(o_sp, o_off, o_sz, <uint64_t>(_wide_val & 0xFFFFFFFFFFFFFFFF))
                pc += 1
                continue

            # Unrecognised wide op — fall through to normal (narrow) dispatch.

        # ── Hot path: most frequent pcode ops first ─────────────────
        if oid == OP_IMARK or oid == OP_RETURN or oid == OP_CALL:
            pass
        elif oid == OP_BRANCH:
            # Three accepted BRANCH patterns (others fall back during predecode):
            #   (1) const-space target: pcode-relative signed offset.
            #   (2) ram-space target == any in-sequence IMARK: jump to that op.
            #   (3) ram-space target == next_instr_addr: forward skip to end.
            if i0_sp == SP_CONST:
                # Sign-extend offset based on size (i0_sz bytes).
                rel = _signed64(<uint64_t>i0_off, i0_sz)
                pc = pc + <int>rel
                if pc < 0 or pc > n_ops:
                    raise PCodeFallbackNeeded('BRANCH out of pcode range')
                if rel <= 0:
                    loop_iters += 1
                    if loop_iters > MAX_LOOP_ITERS:
                        raise PCodeFallbackNeeded('iteration budget exceeded (const BRANCH)')
                continue
            if i0_sp == SP_RAM:
                dest = <uint64_t>i0_off
                if dest == next_instr_addr:
                    pc = n_ops  # exit the cell
                    continue
                _pc_obj = imark_to_pc.get(dest)
                if _pc_obj is not None:
                    new_pc = <int>_pc_obj
                    # Backward jump => loop iteration; cap to keep wild
                    # taint-polarity inputs from looping forever.
                    if new_pc <= pc:
                        loop_iters += 1
                        if loop_iters > MAX_LOOP_ITERS:
                            raise PCodeFallbackNeeded('iteration budget exceeded (rep loop)')
                    pc = new_pc
                    continue
                raise PCodeFallbackNeeded('BRANCH to unsupported ram target')
            raise PCodeFallbackNeeded('BRANCH to unsupported space')
        elif oid == OP_INT_XOR:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    frame.read_d(i0_sp, i0_off, i0_sz) ^ frame.read_d(i1_sp, i1_off, i1_sz))
        elif oid == OP_INT_AND:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    frame.read_d(i0_sp, i0_off, i0_sz) & frame.read_d(i1_sp, i1_off, i1_sz))
        elif oid == OP_INT_OR:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    frame.read_d(i0_sp, i0_off, i0_sz) | frame.read_d(i1_sp, i1_off, i1_sz))
        elif oid == OP_INT_ADD:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    frame.read_d(i0_sp, i0_off, i0_sz) + frame.read_d(i1_sp, i1_off, i1_sz))
        elif oid == OP_INT_SUB:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    frame.read_d(i0_sp, i0_off, i0_sz) - frame.read_d(i1_sp, i1_off, i1_sz))
        elif oid == OP_COPY or oid == OP_INT_ZEXT or oid == OP_INT_TRUNC or oid == OP_CAST:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz, frame.read_d(i0_sp, i0_off, i0_sz))
        elif oid == OP_INT_EQUAL:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    1 if frame.read_d(i0_sp, i0_off, i0_sz) == frame.read_d(i1_sp, i1_off, i1_sz) else 0)
        elif oid == OP_INT_NOTEQUAL:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    0 if frame.read_d(i0_sp, i0_off, i0_sz) == frame.read_d(i1_sp, i1_off, i1_sz) else 1)
        elif oid == OP_INT_LESS:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    1 if frame.read_d(i0_sp, i0_off, i0_sz) < frame.read_d(i1_sp, i1_off, i1_sz) else 0)
        elif oid == OP_INT_RIGHT:
            # P-code spec (Ghidra pcodedescription.html): "If input1 is larger
            # than the number of bits in output, the result is zero."  The
            # output-width threshold is `o_sz * 8` bits (input0/output have the
            # same size per the spec).  Using `& 0x3F` here was an x86-64-isa
            # mask that wrongly turned shifts ≥ width into 0-shifts: e.g. for
            # SHLD's lifted `RBX >> (0x40 - cl)` with cl=0, mask collapsed 64
            # to 0, so the cell returned RBX instead of 0 and the differential
            # lost the RAX-side taint (id=3252).
            if o_sp != NO_OUT_SPACE:
                b = frame.read_d(i1_sp, i1_off, i1_sz)
                if b >= <uint64_t>(o_sz * 8):
                    frame.write_d(o_sp, o_off, o_sz, 0)
                else:
                    frame.write_d(o_sp, o_off, o_sz, frame.read_d(i0_sp, i0_off, i0_sz) >> b)
        elif oid == OP_INT_LEFT:
            # Same rule as INT_RIGHT: shift ≥ output-width-in-bits → 0.
            # Without this, BEXTR's length-mask `(1 << length) - 1` with
            # length=92 wrapped to `(1 << 28) - 1` and dropped any source bit
            # that landed at result position ≥ 28 (id=5337).
            if o_sp != NO_OUT_SPACE:
                b = frame.read_d(i1_sp, i1_off, i1_sz)
                if b >= <uint64_t>(o_sz * 8):
                    frame.write_d(o_sp, o_off, o_sz, 0)
                else:
                    frame.write_d(o_sp, o_off, o_sz, frame.read_d(i0_sp, i0_off, i0_sz) << b)
        # ── Less frequent ops ────────────────────────────────────────
        elif oid == OP_CBRANCH:
            cond = frame.read_d(i1_sp, i1_off, i1_sz)
            # CBRANCH semantics: if cond is true, go to dest; else fall through.
            # Accepted dest patterns:
            #   (1) const-space: pcode-relative signed offset (BSF/BSR).
            #   (2) ram-space == next_instr_addr: forward skip-to-end (CMOVxx,
            #       rep-loop exit when ECX==0).
            #   (3) ram-space == any in-sequence IMARK address: in-cell jump
            #       (forward or backward).  Backward => loop iteration.
            #   (4) ram-space, other: real x86 conditional jump out of cell
            #       (JL/JE/JNE) — write RIP so the differential XOR sees the
            #       taken/not-taken decision as RIP taint.
            if i0_sp == SP_CONST:
                if cond:
                    rel = _signed64(<uint64_t>i0_off, i0_sz)
                    pc = pc + <int>rel
                    if pc < 0 or pc > n_ops:
                        raise PCodeFallbackNeeded('CBRANCH out of pcode range')
                    if rel <= 0:
                        loop_iters += 1
                        if loop_iters > MAX_LOOP_ITERS:
                            raise PCodeFallbackNeeded('iteration budget exceeded (const CBRANCH)')
                    continue
                # not taken: fall through (pc += 1 at the end)
            elif i0_sp == SP_RAM:
                dest = <uint64_t>i0_off
                if dest == next_instr_addr:
                    if cond:
                        skip_remaining = 1
                else:
                    _pc_obj = imark_to_pc.get(dest)
                    if _pc_obj is not None:
                        if cond:
                            new_pc = <int>_pc_obj
                            if new_pc <= pc:
                                loop_iters += 1
                                if loop_iters > MAX_LOOP_ITERS:
                                    raise PCodeFallbackNeeded('iteration budget exceeded (CBRANCH loop)')
                            pc = new_pc
                            continue
                        # not taken: fall through
                    else:
                        # Pattern (4): real x86 conditional branch.
                        result = dest if cond else dest + 1
                        pc_tup = _ARCH_PC.get(str(frame._arch))
                        if pc_tup is not None:
                            frame.write_d(SP_REGISTER, pc_tup[0], pc_tup[1], result)
            else:
                raise PCodeFallbackNeeded('CBRANCH to unsupported space')
        elif oid == OP_BRANCHIND or oid == OP_CALLIND:
            # Write the jump target into the architectural PC register so that
            # SimCell read-back gives the correct concrete value for the
            # differential: SimH and SimL will differ exactly when the target
            # varnode (i0) depends on a tainted register, which is what
            # map_outputs_to_targets expects to see via the AVALANCHE expression.
            #
            # Without this write PC stays at its pristine value (0), making
            # SimH = SimL = 0 and collapsing the differential to 0.  Then only
            # the AVALANCHE floor term (T_input) would cover taint, which is
            # sound but loses the bit-precise differential for BRANCHIND targets
            # that are simple register reads (e.g. JMP rax, BR x0).
            #
            # Note: all OTHER register writes for the instruction (link-register
            # save, RSP adjustment) are already emitted as pcode ops that precede
            # this terminal op and were executed above.
            pc_tup = _ARCH_PC.get(str(frame._arch))
            if pc_tup is not None:
                frame.write_d(SP_REGISTER, pc_tup[0], pc_tup[1],
                              frame.read_d(i0_sp, i0_off, i0_sz))
        elif oid == OP_CALLOTHER:
            if callother_out:
                raise PCodeFallbackNeeded('CALLOTHER with output')
        elif oid == OP_FLOAT_ANY or oid == OP_TRUNC_FLOAT:
            raise PCodeFallbackNeeded('Float opcode')
        elif oid == OP_UNKNOWN:
            raise PCodeFallbackNeeded('Unknown opcode')
        elif oid == OP_UNIMPLEMENTED or oid == OP_SEGMENT or oid == OP_CPOOLREF or oid == OP_NEW or oid == OP_INSERT or oid == OP_EXTRACT:
            pass


        elif oid == OP_LOAD:
            if o_sp != NO_OUT_SPACE:
                a = frame.read_d(i1_sp, i1_off, i1_sz)
                frame.write_d(o_sp, o_off, o_sz, frame._read_mem(a, o_sz))

        elif oid == OP_STORE:
            a = frame.read_d(i1_sp, i1_off, i1_sz)
            frame._write_mem(a, frame.read_d(i2_sp, i2_off, i2_sz), i2_sz)

        elif oid == OP_MULTIEQUAL or oid == OP_INDIRECT:
            if o_sp != NO_OUT_SPACE and n_ins > 0:
                frame.write_d(o_sp, o_off, o_sz, frame.read_d(i0_sp, i0_off, i0_sz))


        elif oid == OP_INT_MULT:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    frame.read_d(i0_sp, i0_off, i0_sz) * frame.read_d(i1_sp, i1_off, i1_sz))

        elif oid == OP_INT_DIV:
            if o_sp != NO_OUT_SPACE:
                b = frame.read_d(i1_sp, i1_off, i1_sz)
                frame.write_d(o_sp, o_off, o_sz,
                    0 if b == 0 else frame.read_d(i0_sp, i0_off, i0_sz) // b)

        elif oid == OP_INT_SDIV:
            if o_sp != NO_OUT_SPACE:
                sz = i0_sz
                sa = _signed64(frame.read_d(i0_sp, i0_off, i0_sz), sz)
                sb = _signed64(frame.read_d(i1_sp, i1_off, i1_sz), sz)
                if sb == 0:
                    frame.write_d(o_sp, o_off, o_sz, 0)
                else:
                    sresult = sa // sb
                    if (sa ^ sb) < 0 and sresult * sb != sa:
                        sresult += 1
                    frame.write_d(o_sp, o_off, o_sz, <uint64_t>sresult)

        elif oid == OP_INT_REM:
            if o_sp != NO_OUT_SPACE:
                b = frame.read_d(i1_sp, i1_off, i1_sz)
                frame.write_d(o_sp, o_off, o_sz,
                    0 if b == 0 else frame.read_d(i0_sp, i0_off, i0_sz) % b)

        elif oid == OP_INT_SREM:
            if o_sp != NO_OUT_SPACE:
                sz = i0_sz
                sa = _signed64(frame.read_d(i0_sp, i0_off, i0_sz), sz)
                sb = _signed64(frame.read_d(i1_sp, i1_off, i1_sz), sz)
                if sb == 0:
                    frame.write_d(o_sp, o_off, o_sz, 0)
                else:
                    sresult = sa - sb * (sa // sb)
                    frame.write_d(o_sp, o_off, o_sz, <uint64_t>sresult)

        elif oid == OP_INT_2COMP:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    <uint64_t>(-<int64_t>frame.read_d(i0_sp, i0_off, i0_sz)))

        elif oid == OP_INT_NEGATE:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz, ~frame.read_d(i0_sp, i0_off, i0_sz))



        elif oid == OP_INT_SRIGHT:
            # P-code spec: "If input1 is larger than the number of bits in
            # output, the result is zero or all 1-bits (-1), depending on the
            # original sign of input0."  Encode the all-1s case as a width-
            # mask so the result fits the output varnode.
            if o_sp != NO_OUT_SPACE:
                sz  = i0_sz
                sa  = _signed64(frame.read_d(i0_sp, i0_off, i0_sz), sz)
                b   = frame.read_d(i1_sp, i1_off, i1_sz)
                if b >= <uint64_t>(o_sz * 8):
                    if sa < 0:
                        # All 1-bits within the output width.
                        if o_sz >= 8:
                            frame.write_d(o_sp, o_off, o_sz, <uint64_t>0xFFFFFFFFFFFFFFFF)
                        else:
                            frame.write_d(o_sp, o_off, o_sz,
                                (<uint64_t>1 << (o_sz * 8)) - 1)
                    else:
                        frame.write_d(o_sp, o_off, o_sz, 0)
                else:
                    frame.write_d(o_sp, o_off, o_sz, <uint64_t>(sa >> b))


        elif oid == OP_INT_LESSEQUAL:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    1 if frame.read_d(i0_sp, i0_off, i0_sz) <= frame.read_d(i1_sp, i1_off, i1_sz) else 0)

        elif oid == OP_INT_SLESS:
            if o_sp != NO_OUT_SPACE:
                sz = i0_sz
                sa = _signed64(frame.read_d(i0_sp, i0_off, i0_sz), sz)
                sb = _signed64(frame.read_d(i1_sp, i1_off, i1_sz), sz)
                frame.write_d(o_sp, o_off, o_sz, 1 if sa < sb else 0)

        elif oid == OP_INT_SLESSEQUAL:
            if o_sp != NO_OUT_SPACE:
                sz = i0_sz
                sa = _signed64(frame.read_d(i0_sp, i0_off, i0_sz), sz)
                sb = _signed64(frame.read_d(i1_sp, i1_off, i1_sz), sz)
                frame.write_d(o_sp, o_off, o_sz, 1 if sa <= sb else 0)

        elif oid == OP_INT_CARRY:
            if o_sp != NO_OUT_SPACE:
                bits = i0_sz * 8
                a    = frame.read_d(i0_sp, i0_off, i0_sz)
                b    = frame.read_d(i1_sp, i1_off, i1_sz)
                if bits >= 64:
                    # uint64_t addition wraps mod 2^64; detect overflow by checking
                    # if the sum is smaller than either operand.
                    frame.write_d(o_sp, o_off, o_sz, 1 if (a + b) < a else 0)
                else:
                    frame.write_d(o_sp, o_off, o_sz,
                        1 if (a + b) >= (<uint64_t>1 << bits) else 0)

        elif oid == OP_INT_SCARRY:
            if o_sp != NO_OUT_SPACE:
                sz       = i0_sz
                sa       = _signed64(frame.read_d(i0_sp, i0_off, i0_sz), sz)
                sb       = _signed64(frame.read_d(i1_sp, i1_off, i1_sz), sz)
                # Unsigned add then re-sign: avoids C signed overflow UB.
                u_result = (<uint64_t>sa + <uint64_t>sb)
                sresult  = _signed64(u_result, sz)
                # Overflow: both inputs same sign, result has different sign.
                frame.write_d(o_sp, o_off, o_sz,
                    1 if ((sa < 0) == (sb < 0)) and ((sa < 0) != (sresult < 0)) else 0)

        elif oid == OP_INT_SBORROW:
            if o_sp != NO_OUT_SPACE:
                sz       = i0_sz
                sa       = _signed64(frame.read_d(i0_sp, i0_off, i0_sz), sz)
                sb       = _signed64(frame.read_d(i1_sp, i1_off, i1_sz), sz)
                # Unsigned sub then re-sign: avoids C signed overflow UB.
                u_result = (<uint64_t>sa - <uint64_t>sb)
                sresult  = _signed64(u_result, sz)
                # Overflow: inputs have different signs, result sign differs from dividend.
                frame.write_d(o_sp, o_off, o_sz,
                    1 if ((sa < 0) != (sb < 0)) and ((sa < 0) != (sresult < 0)) else 0)


        elif oid == OP_INT_SEXT:
            if o_sp != NO_OUT_SPACE:
                sz = i0_sz
                frame.write_d(o_sp, o_off, o_sz,
                    <uint64_t>_signed64(frame.read_d(i0_sp, i0_off, i0_sz), sz))


        elif oid == OP_POPCOUNT:
            if o_sp != NO_OUT_SPACE:
                a = frame.read_d(i0_sp, i0_off, i0_sz)
                result = 0
                while a:
                    a &= a - 1
                    result += 1
                frame.write_d(o_sp, o_off, o_sz, result)

        elif oid == OP_LZCOUNT:
            if o_sp != NO_OUT_SPACE:
                bits = i0_sz * 8
                a    = frame.read_d(i0_sp, i0_off, i0_sz)
                if a == 0:
                    frame.write_d(o_sp, o_off, o_sz, bits)
                else:
                    result = 0
                    while not (a & (<uint64_t>1 << (bits - 1))):
                        result += 1
                        a <<= 1
                    frame.write_d(o_sp, o_off, o_sz, result)

        elif oid == OP_PIECE:
            if o_sp != NO_OUT_SPACE:
                a = frame.read_d(i0_sp, i0_off, i0_sz)
                b = frame.read_d(i1_sp, i1_off, i1_sz)
                frame.write_d(o_sp, o_off, o_sz, (a << (i1_sz * 8)) | b)

        elif oid == OP_SUBPIECE:
            if o_sp != NO_OUT_SPACE:
                sz = <int>frame.read_d(i1_sp, i1_off, i1_sz)
                frame.write_d(o_sp, o_off, o_sz,
                    frame.read_d(i0_sp, i0_off, i0_sz) >> (sz * 8))

        elif oid == OP_PTRADD:
            if o_sp != NO_OUT_SPACE:
                a = frame.read_d(i0_sp, i0_off, i0_sz)
                b = frame.read_d(i1_sp, i1_off, i1_sz)
                c = frame.read_d(i2_sp, i2_off, i2_sz)
                frame.write_d(o_sp, o_off, o_sz, a + b * c)

        elif oid == OP_PTRSUB:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    frame.read_d(i0_sp, i0_off, i0_sz) - frame.read_d(i1_sp, i1_off, i1_sz))

        elif oid == OP_BOOL_AND:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    1 if (frame.read_d(i0_sp, i0_off, i0_sz) and frame.read_d(i1_sp, i1_off, i1_sz)) else 0)

        elif oid == OP_BOOL_OR:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    1 if (frame.read_d(i0_sp, i0_off, i0_sz) or frame.read_d(i1_sp, i1_off, i1_sz)) else 0)

        elif oid == OP_BOOL_XOR:
            if o_sp != NO_OUT_SPACE:
                a = frame.read_d(i0_sp, i0_off, i0_sz)
                b = frame.read_d(i1_sp, i1_off, i1_sz)
                frame.write_d(o_sp, o_off, o_sz, 1 if bool(a) ^ bool(b) else 0)

        elif oid == OP_BOOL_NEGATE:
            if o_sp != NO_OUT_SPACE:
                frame.write_d(o_sp, o_off, o_sz,
                    0 if frame.read_d(i0_sp, i0_off, i0_sz) else 1)

        # Default fall-through: advance to next pcode op.
        pc += 1

    # Note on end-of-cell RIP behavior:
    #
    # Unicorn's emu_start always advances RIP past the executed bytes.  For
    # the JL/JE pattern (Pattern (4) above), the CBRANCH handler already
    # writes a dest-dependent RIP so the differential XOR sees taken vs
    # not-taken as RIP taint.  For all other instructions the pcode
    # interpreter does not write RIP — the architectural register stays
    # whatever the caller loaded.  Static-rule generation handles
    # incrementing RIP through normal instruction sequencing.
    #
    # In particular, an in-cell loop (rep stosb/movsb, BSF/BSR) does NOT
    # produce RIP taint here — Unicorn's apparent RIP taint for these
    # instructions comes from a different layer of the rule generator,
    # not from per-cell evaluation, and is over-conservative.


# ---------------------------------------------------------------------------
# Register map cache
# ---------------------------------------------------------------------------

# PC register offset per arch — populated by _build_reg_maps on first call.
_ARCH_PC: dict = {}  # arch_str -> (reg_offset: long, reg_size: int)


@functools.lru_cache(maxsize=8)
def _build_reg_maps(arch):
    sctx = get_context(arch)
    offsets, sizes = {}, {}
    for name, vn in sctx.registers.items():
        key = name.upper()
        offsets[key] = vn.offset
        sizes[key]   = vn.size
    # The state_format uses OFFICIAL Sleigh register names; friendly aliases
    # (e.g. ARM64 N/Z/C/V for ng/zr/cy/ov) are translated to Sleigh names by the
    # debug/test RegisterAliases helper before reaching the kernel, so no per-ISA
    # alias table lives here.
    # x86 XMM/YMM/ZMM are addressed through the ISA-general geometry lanes
    # (VL_<hex>, resolved on demand in _resolve_off), exactly like every other
    # ISA's SIMD file -- no XMM<n>_LO/_HI aliases.
    arch_key = str(arch)
    for _pc_name in ('RIP', 'EIP', 'PC'):
        if _pc_name in offsets:
            _ARCH_PC[arch_key] = (offsets[_pc_name], sizes[_pc_name])
            break

    return offsets, sizes


# ---------------------------------------------------------------------------
# PCodeCellEvaluator
# ---------------------------------------------------------------------------

cdef class PCodeCellEvaluator:
    """
    Native P-code differential evaluator (Cython, pre-decoded hot path).
    Identical public interface to cell.py PCodeCellEvaluator.
    """
    cdef object      arch
    cdef bint        _is_big_endian
    cdef _PCodeFrame _frame_a
    cdef _PCodeFrame _frame_b
    cdef public dict _offsets
    cdef public dict _sizes
    cdef public int  native_calls
    cdef public int  fallback_calls
    # frame-recycle frame-sharing (opt-in): a per-evaluate cache of already-executed
    # frames keyed by (instruction, loaded register inputs).  A flag-setting
    # instruction's result + flags load the identical frame, so the second..Nth
    # output read their slice off the first execution instead of re-running the
    # whole p-code program.  None => sharing off (unchanged fast path).  Frames
    # are drawn from a pre-allocated pool so a cache hit costs no allocation.
    cdef public object _frame_cache      # dict[(str,tuple)-> _PCodeFrame] or None
    cdef list          _frame_pool
    cdef int           _pool_idx

    def __init__(self, arch):
        self.arch           = arch
        self._is_big_endian = str(arch).upper().endswith('BE')
        self._frame_a       = _PCodeFrame()
        self._frame_b       = _PCodeFrame()
        self._frame_a._is_big_endian = self._is_big_endian
        self._frame_b._is_big_endian = self._is_big_endian
        self._offsets, self._sizes = _build_reg_maps(arch)
        self.native_calls   = 0
        self.fallback_calls = 0
        self._frame_cache   = None
        self._frame_pool    = [_PCodeFrame() for _ in range(_FRAME_POOL_SIZE)]
        for _pf in self._frame_pool:
            (<_PCodeFrame>_pf)._is_big_endian = self._is_big_endian
        self._pool_idx      = 0

    def reset_frame_cache(self, bint enable):
        """Called once per top-level evaluate. enable=True arms per-evaluate frame
        sharing and empties the cache + pool; enable=False disables it (fast path)."""
        if enable:
            self._frame_cache = {}
            self._pool_idx = 0
        else:
            self._frame_cache = None

    def evaluate_concrete_state_shared(self, cell, dict regs, dict mem):
        """Frame-sharing variant of evaluate_concrete_state: execute the whole
        instruction ONCE per distinct (instruction, register inputs) and read each
        output's slice off the cached frame.  Bit-identical to evaluate_concrete_state
        (same load + execute + read); it only removes redundant re-executions."""
        # Sharing off, or memory inputs present (cache key would need mem too):
        # fall back to the unshared path -- always correct.
        if self._frame_cache is None or mem:
            return self.evaluate_concrete_state(cell, regs, mem)
        cdef tuple key = (cell.instruction, tuple(sorted(regs.items())))
        cdef _PCodeFrame frame = <_PCodeFrame>self._frame_cache.get(key)
        cdef int width = cell.out_bit_end - cell.out_bit_start + 1
        if frame is None:
            decoded = _get_decoded(self.arch, bytes.fromhex(cell.instruction))
            if decoded.has_fallback:
                raise PCodeFallbackNeeded('instruction requires Unicorn')
            if self._pool_idx < _FRAME_POOL_SIZE:
                frame = <_PCodeFrame>self._frame_pool[self._pool_idx]
                self._pool_idx += 1
                self._load_state(frame, regs, mem)
                _execute_decoded(frame, decoded)
                self.native_calls += 1
                self._frame_cache[key] = frame
            else:
                # pool exhausted (unusually many distinct frames this evaluate):
                # execute uncached -- still correct, just not shared.
                frame = self._frame_a
                self._load_state(frame, regs, mem)
                _execute_decoded(frame, decoded)
                self.native_calls += 1
        if width > 64:
            return self._read_output_wide(frame, cell.out_reg, cell.out_bit_start, width)
        return self._read_output(frame, cell.out_reg, cell.out_bit_start, cell.out_bit_end)

    cdef inline object _resolve_off(self, str key):
        """Sleigh byte offset for a register-name key, resolving synthetic vector
        lanes (VL_<hex>) on demand.  A VL_ lane carries its own absolute offset in
        the name (size 8), so any ISA's SIMD register file is byte-addressable in
        the native frame without a per-arch table.  The (offset, size) pair is
        cached into _offsets/_sizes on first use.  Returns None for unknown keys."""
        cdef object off_obj = self._offsets.get(key)
        cdef int _us
        if off_obj is not None:
            return off_obj
        # VW_<hex>_<size>: a whole wide vector varnode (native SIMD, no lane
        # split) -- carries both its absolute offset and byte size in the name.
        if key[:3] == 'VW_':
            try:
                _us = key.rfind('_')
                off_obj = int(key[3:_us], 16)
                self._sizes[key] = int(key[_us + 1:])
            except (ValueError, IndexError):
                return None
            self._offsets[key] = off_obj
            return off_obj
        if key[:3] == 'VL_':
            try:
                off_obj = int(key[3:], 16)
            except ValueError:
                return None
            self._offsets[key] = off_obj
            self._sizes[key] = 8
            return off_obj
        return None

    cdef object _mem_key_addr(self, _PCodeFrame frame, str regpart, int64_t signed_off):
        """Address for a Format-B/C cell key: base [+ index*scale] + offset.

        `regpart` is `RDI`, or `RDI+RAX*4` for a base+index operand.  Returns
        None when a register named in it is not in this state format, which the
        callers treat as "skip this key" -- exactly what they did before an index
        could appear.  Parsing it in one place keeps this in step with
        read_output_full/load_flat in cell_c.c, which must compute the same
        address from the same string.
        """
        cdef object off_obj, sz_obj
        cdef str base_name, idx_name
        cdef int plus, star, sz, scale
        cdef uint64_t addr, idx_val

        plus = regpart.find('+')
        base_name = regpart if plus < 0 else regpart[:plus]

        if base_name == '0':
            # An index with no base register: `[rcx*8]`.  The base contributes
            # nothing, and '0' is not a register to look up.
            addr = 0
        else:
            off_obj = self._offsets.get(base_name)
            if off_obj is None:
                return None
            sz_obj = self._sizes.get(base_name)
            sz     = <int>sz_obj if sz_obj is not None else 8
            addr   = frame._read_reg(<long>off_obj, sz)

        if plus >= 0:
            star = regpart.rfind('*')
            if star < plus:
                return None
            idx_name = regpart[plus + 1:star]
            try:
                scale = int(regpart[star + 1:])
            except ValueError:
                return None
            off_obj = self._offsets.get(idx_name)
            if off_obj is None:
                return None
            sz_obj  = self._sizes.get(idx_name)
            sz      = <int>sz_obj if sz_obj is not None else 8
            idx_val = frame._read_reg(<long>off_obj, sz)
            addr    = (addr + idx_val * <uint64_t>scale) & 0xFFFFFFFFFFFFFFFF

        return <object>((addr + <uint64_t>signed_off) & 0xFFFFFFFFFFFFFFFF)

    cdef void _load(self, _PCodeFrame frame, dict inputs):
        frame._arch = str(self.arch)  # for CBRANCH PC lookup
        cdef object   name, val, off_obj, sz_obj, addr_obj
        cdef str      key, body, head
        cdef long     off
        cdef uint64_t addr_u64
        cdef int      sz, size, sep, second_us
        cdef uint64_t v
        cdef int64_t  signed_off
        cdef list     deferred_mem

        frame.clear()

        # Two-pass: register/value writes FIRST so MEM_<reg>_<off>_<size>
        # entries (which need to look up <reg> from the frame) can resolve
        # the address register correctly. Memory writes are deferred and
        # executed after all register writes complete.
        deferred_mem = []

        for name, val in inputs.items():
            # Mask to 64-bit unsigned BEFORE casting: Python AND stays in Python
            # int domain (no overflow), then Cython casts the bounded value.
            v = <uint64_t>(val & 0xFFFFFFFFFFFFFFFF)
            # Fast prefix check — direct slice comparison is faster than
            # str.startswith(); benchmark-verified.
            if (<str>name)[:4] == 'MEM_':
                deferred_mem.append((<str>name, v))
            else:
                key     = (<str>name).upper()
                off_obj = self._resolve_off(key)
                if off_obj is not None:
                    off    = <long>off_obj
                    sz_obj = self._sizes.get(key)
                    sz     = <int>sz_obj if sz_obj is not None else 8
                    if sz > 8:
                        # Wide vector input: store the full value byte-wise (no
                        # 64-bit truncation).  Uses the original Python int, not v.
                        frame._write_reg_wide(off, sz, val & (((<object>1) << (sz * 8)) - 1))
                    else:
                        frame._write_reg(off, sz, _mask64(v, sz))

        # Pass 2: resolve MEM_<...> entries.
        # Format A:  MEM_<hex>_<size>           (static address)
        # Format B:  MEM_<reg>_<offset>_<size>  (dynamic register-relative)
        for name, val in deferred_mem:
            v = <uint64_t>(val & 0xFFFFFFFFFFFFFFFF)
            body = (<str>name)[4:]
            sep  = body.rfind('_')
            if sep < 0:
                continue

            # Try Format A: MEM_<hex>_<size>
            head = body[:sep]
            if head[:2] == '0x' or head[:3] == '-0x':
                try:
                    addr_u64 = <uint64_t>int(head, 16)
                    size = int(body[sep + 1:])
                    frame._write_mem(addr_u64, v, size)
                    continue
                except (ValueError, OverflowError):
                    pass

            # Format B: MEM_<reg>_<offset>_<size>
            # body looks like 'RBP_-16_8'.  rfind('_') gave us the size split,
            # so head='RBP_-16'. Find the next '_' between the reg name and
            # the signed integer offset.
            second_us = head.rfind('_')
            if second_us < 0:
                continue
            try:
                key = head[:second_us].upper()
                signed_off = <int64_t>int(head[second_us + 1:])
                size = int(body[sep + 1:])
            except (ValueError, OverflowError):
                continue

            addr_obj = self._mem_key_addr(frame, key, signed_off)
            if addr_obj is None:
                continue
            addr_u64 = <uint64_t>addr_obj
            frame._write_mem(addr_u64, v, size)

    cdef void _load_state(self, _PCodeFrame frame, dict regs, dict mem):
        """
        Load a frame directly from MachineState's `regs` and `mem` dicts.

        Avoids the (regs + MEM_<hex>_<size> string-keyed flat dict) round-trip
        that simulator.py's `evaluate_concrete` would otherwise build per call.
        Saves a dict copy and the MEM_ key parsing for every cell evaluation.
        """
        frame._arch = str(self.arch)  # for CBRANCH PC lookup
        cdef object   name, val, off_obj, sz_obj, addr, mval
        cdef str      key
        cdef long     off
        cdef uint64_t v, mv
        cdef int      sz, size

        frame.clear()
        # --- Registers ---
        for name, val in regs.items():
            v = <uint64_t>(val & 0xFFFFFFFFFFFFFFFF)
            key     = (<str>name).upper()
            off_obj = self._resolve_off(key)
            if off_obj is not None:
                off    = <long>off_obj
                sz_obj = self._sizes.get(key)
                sz     = <int>sz_obj if sz_obj is not None else 8
                frame._write_reg(off, sz, _mask64(v, sz))

        # --- Memory ---
        # mem is keyed by integer address; size derived from bit_length, like
        # simulator.py used to do when building the flat dict.
        for addr, mval in mem.items():
            mv = <uint64_t>(mval & 0xFFFFFFFFFFFFFFFF)
            if mval:
                size = ((<int>mval.bit_length()) + 7) // 8
                if size < 1:
                    size = 1
            else:
                size = 8
            frame._write_mem(<uint64_t>addr, mv, size)

    cdef uint64_t _read_output(self, _PCodeFrame frame, str out_reg,
                               int bit_start, int bit_end):
        cdef object   off_obj, sz_obj, addr_obj
        cdef str      key, body, head
        cdef long     off
        cdef uint64_t addr_u64
        cdef int      sz, size, sep, second_us, width
        cdef int64_t  signed_off
        cdef uint64_t val, mask

        width = bit_end - bit_start + 1

        # Direct slice comparison — faster than str.startswith.
        if out_reg[:4] == 'MEM_':
            body = out_reg[4:]
            sep  = body.rfind('_')
            if sep < 0:
                return 0

            # Format A: MEM_<hex>_<size> — static address
            head = body[:sep]
            if head[:2] == '0x' or head[:3] == '-0x':
                try:
                    addr_u64 = <uint64_t>int(head, 16)
                    size = int(body[sep + 1:])
                    val  = frame._read_mem(addr_u64, size)
                    if width >= 64:
                        return val >> bit_start
                    mask = (<uint64_t>1 << width) - 1
                    return (val >> bit_start) & mask
                except (ValueError, OverflowError):
                    return 0

            # Format B: MEM_<reg>_<offset>_<size> — register-relative.
            second_us = head.rfind('_')
            if second_us < 0:
                return 0
            try:
                key = head[:second_us].upper()
                signed_off = <int64_t>int(head[second_us + 1:])
                size = int(body[sep + 1:])
            except (ValueError, OverflowError):
                return 0

            addr_obj = self._mem_key_addr(frame, key, signed_off)
            if addr_obj is None:
                return 0
            addr_u64 = <uint64_t>addr_obj
            val = frame._read_mem(addr_u64, size)
            if width >= 64:
                return val >> bit_start
            mask = (<uint64_t>1 << width) - 1
            return (val >> bit_start) & mask

        key     = out_reg.upper()
        off_obj = self._resolve_off(key)
        if off_obj is None:
            return 0
        off    = <long>off_obj
        sz_obj = self._sizes.get(key)
        sz     = <int>sz_obj if sz_obj is not None else 8
        val    = frame._read_reg(off, sz)
        if width >= 64:
            return val >> bit_start
        mask   = (<uint64_t>1 << width) - 1
        return (val >> bit_start) & mask

    def evaluate_concrete(self, cell, flat_inputs):
        cdef _PCodeFrame frame = self._frame_a
        decoded = _get_decoded(self.arch, bytes.fromhex(cell.instruction))
        if decoded.has_fallback:
            raise PCodeFallbackNeeded('instruction requires Unicorn')
        self._load(frame, flat_inputs)
        _execute_decoded(frame, decoded)
        self.native_calls += 1
        if cell.out_bit_end - cell.out_bit_start + 1 > 64:
            return self._read_output_wide(frame, cell.out_reg, cell.out_bit_start,
                                          cell.out_bit_end - cell.out_bit_start + 1)
        return self._read_output(frame, cell.out_reg, cell.out_bit_start, cell.out_bit_end)

    def evaluate_concrete_state(self, cell, dict regs, dict mem):
        """
        Same as evaluate_concrete but takes MachineState's `regs` and `mem`
        dicts directly — no flat-dict copy, no MEM_<hex>_<size> key building.
        Hot path used by simulator.py for the use_unicorn=False configuration.
        """
        cdef _PCodeFrame frame = self._frame_a
        decoded = _get_decoded(self.arch, bytes.fromhex(cell.instruction))
        if decoded.has_fallback:
            raise PCodeFallbackNeeded('instruction requires Unicorn')
        self._load_state(frame, regs, mem)
        _execute_decoded(frame, decoded)
        self.native_calls += 1
        if cell.out_bit_end - cell.out_bit_start + 1 > 64:
            return self._read_output_wide(frame, cell.out_reg, cell.out_bit_start,
                                          cell.out_bit_end - cell.out_bit_start + 1)
        return self._read_output(frame, cell.out_reg, cell.out_bit_start, cell.out_bit_end)

    def evaluate_concrete_all(self, str instruction, dict flat_inputs, list out_specs,
                              object mem_fill=None, object base=None):
        """Execute `instruction` ONCE with flat_inputs, then read every requested
        output register off that single frame.  `out_specs` is a list of
        (name, bits).  Returns {name: post_value}.

        Bit-identical to calling evaluate_concrete once per (name, bits): the
        frame execution is deterministic and _read_output is a pure read, so N
        reads off one execution equal N separate executions.  Used to thread
        big-endian concrete state without O(#regs) re-executions.

        `base` is the instruction's address (default 0x1000).  `mem_fill`, if
        given, supplies memory the inputs do not hold (`_PCodeFrame._fill_mem`).
        """
        cdef _PCodeFrame frame = self._frame_a
        if base is None:
            decoded = _get_decoded(self.arch, bytes.fromhex(instruction))
        else:
            decoded = _get_decoded(self.arch, bytes.fromhex(instruction), base)
        if decoded.has_fallback:
            raise PCodeFallbackNeeded('instruction requires Unicorn')
        self._load(frame, flat_inputs)
        frame.mem_fill = mem_fill
        try:
            _execute_decoded(frame, decoded)
        finally:
            frame.mem_fill = None
        self.native_calls += 1
        cdef dict out = {}
        cdef str name
        cdef int bits
        for name, bits in out_specs:
            if bits > 64:
                out[name] = self._read_output_wide(frame, name, 0, bits)
            else:
                out[name] = self._read_output(frame, name, 0, bits - 1)
        return out

    cdef object _read_output_wide(self, _PCodeFrame frame, str out_reg,
                                  int bit_start, int width):
        """Read a WIDE (>64-bit) register output slice as one Python int -- the
        native-SIMD readout that replaces per-lane VL_ reads.  Byte-aligned."""
        cdef object off_obj = self._resolve_off(out_reg.upper())
        if off_obj is None:
            return <object>0
        return frame._read_reg_wide((<long>off_obj) + (bit_start // 8), width // 8)

    cdef object _avalanche_taint(self, cell, dict or_inputs, dict and_inputs):
        """Avalanche floor for an opaque data op (CALLOTHER/FLOAT): if ANY input
        is tainted (differs between the V|T and V&~T polarities) the whole output
        slice is tainted.  Sound over-approximation; no concrete execution, so no
        Unicorn dependency for shuffles / crypto / float SIMD.  Returns a
        Python int so an arbitrarily wide (>64-bit) output avalanches fully too."""
        cdef int width = cell.out_bit_end - cell.out_bit_start + 1
        cdef object k
        for k in or_inputs:
            if or_inputs[k] != and_inputs.get(k, 0):
                return (((<object>1) << width) - 1)
        return <object>0

    def evaluate_differential(self, cell, or_inputs, and_inputs):
        cdef _PCodeFrame fa = self._frame_a
        cdef _PCodeFrame fb = self._frame_b
        cdef uint64_t out_or, out_and
        cdef int width
        decoded = _get_decoded(self.arch, bytes.fromhex(cell.instruction))
        # Opaque data op (shuffle / crypto / float SIMD): avalanche its taint
        # instead of executing it via Unicorn.  Matches the static rule-gen
        # AVALANCHE categorisation and keeps the cell self-contained.
        if decoded.avalanche_ok:
            self.native_calls += 1
            return self._avalanche_taint(cell, or_inputs, and_inputs)
        if decoded.has_fallback:
            raise PCodeFallbackNeeded('instruction requires Unicorn')
        width = cell.out_bit_end - cell.out_bit_start + 1
        if width > 64:
            # Native wide SIMD output: run the whole wide op once per polarity and
            # read the full output width -- no per-8-byte-lane splitting.
            self._load(fa, or_inputs)
            _execute_decoded(fa, decoded)
            self._load(fb, and_inputs)
            _execute_decoded(fb, decoded)
            self.native_calls += 1
            return (self._read_output_wide(fa, cell.out_reg, cell.out_bit_start, width)
                    ^ self._read_output_wide(fb, cell.out_reg, cell.out_bit_start, width))
        self._load(fa, or_inputs)
        _execute_decoded(fa, decoded)
        out_or = self._read_output(fa, cell.out_reg, cell.out_bit_start, cell.out_bit_end)
        self._load(fb, and_inputs)
        _execute_decoded(fb, decoded)
        out_and = self._read_output(fb, cell.out_reg, cell.out_bit_start, cell.out_bit_end)
        self.native_calls += 1
        return out_or ^ out_and

    @property
    def fallback_rate(self):
        total = self.native_calls + self.fallback_calls
        return self.fallback_calls / total if total else 0.0

    def stats(self):
        return {
            'native_calls':   self.native_calls,
            'fallback_calls': self.fallback_calls,
            'fallback_rate':  self.fallback_rate,
        }
