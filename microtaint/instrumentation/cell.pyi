import functools
from typing import Callable

from microtaint.emulator.wrapper import RegReadDescriptor
from microtaint.instrumentation.ast import CellLike
from microtaint.types import Architecture

class PCodeFallbackNeeded(Exception):
    """Raised when the native evaluator encounters an unsupported opcode."""

# Space and Opcode mapping dicts accessible from Python
_SPACE_IDS: dict[str, int]
_OPCODE_ID: dict[str, int]

def _predecode_ops(arch: Architecture, bytestring: bytes, base: int = 0x1000) -> DecodedOps:
    """
    Translate bytestring into a DecodedOps C-struct buffer (cached by _get_decoded).
    Returns a DecodedOps with has_fallback, n_ops and the struct array filled.
    """

class DecodedOps:
    """Pre-decoded p-code for one instruction, as a C struct array.

    Returned by `_get_decoded`; the fields below are the `cdef public` ones,
    which is everything reachable from Python.  The struct array itself is not,
    except through `get_buf_bytes`.
    """

    n_ops: int
    has_fallback: bool
    #: The instruction carries an opaque data op (CALLOTHER with an output, or
    #: FLOAT) whose taint is avalanched rather than executed concretely.
    avalanche_ok: bool
    next_instr_addr: int
    imark_addr: int
    #: A backward BRANCH to `imark_addr` is present (rep stosb / movsb).
    has_loop: bool
    #: IMARK ram address -> the p-code op index of that IMARK, plus a synthetic
    #: `next_instr_addr -> n_ops` entry so a forward skip to the end resolves.
    imark_to_pc: dict[int, int]
    #: The SP_REGISTER input offsets this instruction reads.
    input_reg_offsets: set[int]
    #: The cached uc_reg_read_batch descriptor for this instruction's
    #: inputs; see wrapper.RegReadDescriptor.
    _uc_arrays: RegReadDescriptor | None

    def get_buf_bytes(self) -> bytes: ...

@functools.lru_cache(maxsize=16384)
def _get_decoded(arch: Architecture, bytestring: bytes, base: int = 0x1000) -> DecodedOps:
    """
    Cached version of _predecode_ops.

    The decorator is part of the contract, not decoration: callers use
    ``.cache_clear()`` (tests, to isolate a rule) and ``.cache_info()``
    (``LogicCircuit.precompile``'s guard, to assert the decode was warmed
    rather than timing it).  Declaring it as a bare function hid both.
    """

class PCodeCellEvaluator:
    """
    Native P-code differential evaluator (Cython, pre-decoded hot path).
    """

    def reset_frame_cache(self, enable: bool) -> None:
        """Arm (or disarm) per-evaluate frame sharing, emptying the cache and
        pool.  Called once per top-level evaluate."""

    def evaluate_concrete_state_shared(self, cell: CellLike,
                                       regs: dict[str, int],
                                       mem: dict[int, int]) -> int:
        """Frame-sharing variant of evaluate_concrete_state: run the whole
        instruction once per distinct (instruction, register inputs) and read
        each output's slice off the cached frame."""

    def evaluate_concrete_all(self, instruction: str, flat_inputs: dict[str, int],
                              out_specs: list[tuple[str, int]],
                              mem_fill: Callable[[int, int], int | None] | None = None,
                              base: int | None = None) -> dict[str, int]:
        """Execute `instruction` once, then read every requested output off
        that single frame.  `out_specs` is [(name, bits)].  `base` is the
        instruction's address; `mem_fill(addr, size)` supplies memory the
        inputs do not hold."""

    # Publicly accessible C-typed fields
    native_calls: int
    fallback_calls: int
    _offsets: dict[str, int]
    _sizes: dict[str, int]

    def __init__(self, arch: Architecture) -> None: ...
    def evaluate_concrete(self, cell: CellLike, flat_inputs: dict[str, int]) -> int:
        """
        Evaluate a single concrete instruction.
        'cell' is expected to have attributes: instruction (hex), out_reg, out_bit_start, out_bit_end.
        """

    def evaluate_differential(
        self,
        cell: CellLike,
        or_inputs: dict[str, int],
        and_inputs: dict[str, int],
    ) -> int:
        """
        Evaluate the differential (XOR) of an instruction executed on two input states.
        """

    @property
    def fallback_rate(self) -> float:
        """Percentage of calls that required Unicorn fallback."""

    def stats(self) -> dict[str, int | float]:
        """Return performance statistics."""

    def evaluate_concrete_state(self, cell: CellLike, regs: dict[str, int], mem: dict[int, int]) -> int: ...

#: (offset, size) per SLEIGH register name, keyed by upper-case name.  Declared
#: here because the module is Cython and callers outside it -- the emulator's
#: register file, the block compiler -- read it as a normal import.
def _build_reg_maps(
    arch: Architecture | str,
) -> tuple[dict[str, int], dict[str, int]]: ...

