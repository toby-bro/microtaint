from collections.abc import Callable
from enum import Enum
from typing import Protocol

# ast.pyx imports these modules back, so at runtime the import would be a
# cycle; in a stub it is only ever read by the checker.
from microtaint.instrumentation.cell_c.circuit_c import CompiledCircuit
from microtaint.simulator import CellSimulator, MachineState
from microtaint.types import Architecture, ImplicitTaintPolicy, Register

class ShadowLike(Protocol):
    """What an EvalContext needs of a taint memory: the mask at an address.

    Both BitPreciseShadowMemory (the emulator's) and TaintMemory (the
    standalone API's) are passed here, and ast.pyx reads only this.
    """

    def read_mask(self, address: int, size: int) -> int: ...

class CellLike(Protocol):
    """What the native evaluators need of a cell: an instruction and a slice.

    `InstructionCellExpr` is what the engine passes, but the C and Cython
    evaluators read these four attributes and nothing else, so tests that
    exercise the attribute parsing build a minimal stand-in.  Stating the
    contract as a Protocol keeps that legitimate and keeps a fifth attribute
    from being read without the stub saying so.
    """

    instruction: str
    out_reg: str
    out_bit_start: int
    out_bit_end: int

def _build_machine_state(input_dict: dict[str, int], context: EvalContext) -> MachineState: ...

class Op(str, Enum):
    AND = 'AND'
    OR = 'OR'
    XOR = 'XOR'
    NOT = 'NOT'
    LEFT = 'LEFT'
    RIGHT = 'RIGHT'
    ADD = 'ADD'  # Only for memory offset calculations, not for taint logic
    SUB = 'SUB'  # Only for memory offset calculations, not for taint logic

class EvalContext:
    input_taint: dict[str, int]
    input_values: dict[str, int]
    simulator: CellSimulator | None
    implicit_policy: ImplicitTaintPolicy
    shadow_memory: ShadowLike | None
    mem_reader: Callable[[int, int], int] | None
    #: `str(simulator.arch)`, cached for the TaintOperand fast path.
    arch_str: str
    #: Per-evaluate frame sharing is armed for this context.
    share_frames: bool

    def __init__(
        self,
        input_taint: dict[str, int],
        input_values: dict[str, int],
        simulator: CellSimulator | None = ...,
        implicit_policy: ImplicitTaintPolicy = ...,
        shadow_memory: ShadowLike | None = ...,
        mem_reader: Callable[[int, int], int] | None = ...,
    ) -> None: ...

class Expr:
    def evaluate(self, context: EvalContext) -> int: ...

class AvalancheExpr(Expr):
    expr: Expr
    size_bits: int

    def __init__(self, expr: Expr, size_bits: int) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...

class FullMaskAvalancheExpr(Expr):
    """Fires to 1 only when dep taint value equals the full mask for dep_bits."""

    dep: Expr
    full_mask: int

    def __init__(self, dep: Expr, dep_bits: int) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...

class SignedOverflowTaintExpr(Expr):
    """EXACT taint of signed overflow (INT_SBORROW / INT_SCARRY) via the sign
    decomposition OF = (a_s ^ b_s) & (b_s ^ Bor)  [sub] / ~(a_s ^ b_s) & (b_s ^ Car)
    [add], where Bor/Car is the monotone borrow/carry into the msb.

    The optional third operand c is the carry/borrow IN of adc/sbb/adcs/sbcs: it is
    zext of a 1-bit flag, so it sits wholly in the low part and shifts only Bor/Car,
    leaving the sign function unchanged.  c=None is the two-operand case.

    Proved in benchmark/soundness/prove_signed_overflow.py.
    """

    a_val: Expr
    a_taint: Expr
    b_val: Expr
    b_taint: Expr
    c_val: Expr | None
    c_taint: Expr | None
    width: int
    is_sub: bool

    def __init__(
        self,
        a_val: Expr,
        a_taint: Expr,
        b_val: Expr,
        b_taint: Expr,
        width: int,
        is_sub: bool,
        c_val: Expr | None = ...,
        c_taint: Expr | None = ...,
    ) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...

class VariableMultiplyTaintExpr(Expr):
    """Sound fill for the taint of a multiply with tainted operands.

    Fills bits [tz_lo(a)+tz_lo(b) .. highbit(max^min)] of the 2w-bit product (with
    a tainted sign bit smearing the high half to the top), then extracts the
    output window.  Proved in benchmark/soundness/prove_variable_multiply.py.
    """

    a_val: Expr
    a_taint: Expr
    b_val: Expr
    b_taint: Expr
    in_width: int
    is_signed: bool
    out_lo: int
    out_hi: int

    def __init__(
        self,
        a_val: Expr,
        a_taint: Expr,
        b_val: Expr,
        b_taint: Expr,
        in_width: int,
        is_signed: bool,
        out_lo: int,
        out_hi: int,
    ) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...

class VariableShiftTaintExpr(Expr):
    """EXACT taint of a shift by a data-dependent amount, in O(log w) steps.

    The reachable amount set is a subcube, so OR/AND over it is computed by
    log-fold doubling rather than enumeration:

        T_r = sm(T_x, OR) | (sm(x, OR) ^ sm(x, AND))

    Cost is 2*log2(w) steps, independent of how many bits are tainted or of their
    values.  Proved in benchmark/soundness/prove_variable_shift.py.
    """

    src_val: Expr
    src_taint: Expr
    amt_val: Expr
    amt_taint: Expr
    width: int
    kind: int  # 0 = left, 1 = logical right, 2 = arithmetic right
    amt_mask: int

    def __init__(
        self,
        src_val: Expr,
        src_taint: Expr,
        amt_val: Expr,
        amt_taint: Expr,
        width: int,
        kind: int,
        amt_mask: int,
    ) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...

class VariableBitSelectTaintExpr(Expr):
    """EXACT taint of a bit selected by a data-dependent index (`bt r,r` -> CF).

    Enumerates the reachable index set I (indices agreeing with the index operand on
    every untainted index bit); CF is tainted iff some i in I selects a tainted source
    bit, or two reachable indices select clean source bits with different values.

    Proved in benchmark/soundness/prove_variable_bit_select.py.
    """

    src_val: Expr
    src_taint: Expr
    idx_val: Expr
    idx_taint: Expr
    width: int

    def __init__(
        self,
        src_val: Expr,
        src_taint: Expr,
        idx_val: Expr,
        idx_taint: Expr,
        width: int,
    ) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...

class ComparisonTaintExpr(Expr):
    """EXACT taint of a comparison bit [a OP b] (OP in {<, <=}, signed/unsigned):
    (min(a) OP max(b)) XOR (max(a) OP min(b)) -- the cross-corner differential.

    Proved in benchmark/soundness/prove_comparison_taint.py.
    """

    a_val: Expr
    a_taint: Expr
    b_val: Expr
    b_taint: Expr
    width: int
    is_signed: bool
    or_equal: bool

    def __init__(
        self,
        a_val: Expr,
        a_taint: Expr,
        b_val: Expr,
        b_taint: Expr,
        width: int,
        is_signed: bool,
        or_equal: bool,
    ) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...

class EqualityTaintExpr(Expr):
    """EXACT taint of an equality bit [a == b] / [a != b]:
    ((a ^ b) & ~(Ta|Tb) == 0) AND (Ta|Tb != 0).

    Proved in benchmark/soundness/prove_equality_taint.py.
    """

    a_val: Expr
    a_taint: Expr
    b_val: Expr
    b_taint: Expr
    width: int

    def __init__(
        self,
        a_val: Expr,
        a_taint: Expr,
        b_val: Expr,
        b_taint: Expr,
        width: int,
    ) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...

class TaintOperand(Expr):
    name: str
    bit_start: int
    bit_end: int
    is_taint: bool

    def __init__(self, name: str, bit_start: int, bit_end: int, is_taint: bool = ...) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...

class MemoryOperand(Expr):
    address_expr: Expr
    size: int
    is_taint: bool

    def __init__(self, address_expr: Expr, size: int, is_taint: bool = ...) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...

class Constant(Expr):
    value: int
    size: int

    def __init__(self, value: int, size: int) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...

class UnaryExpr(Expr):
    op: Op
    expr: Expr

    def __init__(self, op: Op, expr: Expr) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...

class BinaryExpr(Expr):
    op: Op
    lhs: Expr
    rhs: Expr

    def __init__(self, op: Op, lhs: Expr, rhs: Expr) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...

class TaintAssignment:
    target: TaintOperand | MemoryOperand
    dependencies: list[Expr]
    expression: Expr | None
    expression_str: str
    #: Pre-tagged in __init__ from `hasattr(target, 'address_expr')`, so the
    #: hot path tests a C flag instead of probing an attribute per assignment.
    #: Declared in ast.pyx as `cdef public bint`.
    is_mem_target: bool

    def __init__(
        self,
        target: TaintOperand | MemoryOperand,
        dependencies: list[Expr],
        expression: Expr | None = ...,
        expression_str: str = ...,
    ) -> None: ...

class LogicCircuit:
    assignments: list[TaintAssignment]
    architecture: Architecture
    instruction: str
    state_format: list[Register]
    _compiled: CompiledCircuit | bool | None
    # Declared in ast.pxd and set by the circuit builder; the stub was missing
    # them, so every use read as an attribute error.
    _pc_target: str
    has_unicorn_cells: bool
    input_reg_names: set[str]
    #: True iff the taint output is a pure function of the input taints, so the
    #: instruction cache can key on the taint signature alone.
    value_independent: bool

    def __init__(
        self,
        assignments: list[TaintAssignment],
        architecture: Architecture,
        instruction: str,
        state_format: list[Register],
    ) -> None: ...
    def precompile(self, simulator: CellSimulator | None) -> None:
        """Build the compiled form now, so the first evaluate does not pay for it."""

    def evaluate(self, context: EvalContext) -> dict[str, int]: ...

class ChainedCircuit(LogicCircuit):
    sub_circuits: list[LogicCircuit]
    architecture: Architecture
    instruction: str
    state_format: list[Register]
    load_words: bool  # each step's loads read the caller's memory
    assignments: list[TaintAssignment]  # flattened view across all sub-circuits

    def __init__(
        self,
        sub_circuits: list[LogicCircuit],
        architecture: Architecture,
        instruction: str,
        state_format: list[Register],
        load_words: bool = False,
    ) -> None: ...
    # Declared here and not merely inherited: ChainedCircuit is a SEPARATE cdef
    # class at runtime, not a LogicCircuit subclass, so it inherits nothing. The
    # attribute was simply missing and every sequence raised AttributeError.
    def precompile(self, simulator: CellSimulator | None) -> None:
        """Precompile every step, so the first evaluate pays for none of them."""

    def evaluate(self, context: EvalContext) -> dict[str, int]: ...

class InstructionCellExpr(Expr):
    architecture: Architecture
    instruction: str
    out_reg: str
    out_bit_start: int
    out_bit_end: int
    inputs: dict[str, Expr]

    def __init__(
        self,
        architecture: Architecture,
        instruction: str,
        out_reg: str,
        out_bit_start: int,
        out_bit_end: int,
        inputs: dict[str, Expr],
    ) -> None: ...
    def evaluate(self, context: EvalContext) -> int: ...
